"""Agent-requested training jobs under frozen startup authority."""
from collections.abc import Mapping
from concurrent.futures import CancelledError, ThreadPoolExecutor, TimeoutError as FutureTimeout,Future
from dataclasses import replace,asdict
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import threading
import time
import traceback

from multivac_rsi.config_snapshot import freeze_json, thaw_json
from multivac_rsi.controller_stop import close_pool, stop_requested
from multivac_rsi.task_actions import TaskActionCapabilities, TaskActionError
from multivac_rsi.training import TrainingInputError, TrainingRecipePolicy, prepare_training_request
from multivac_rsi.workspace_inputs import workspace_relative, snapshot_workspace_input
from multivac_rsi.operation_evidence import OperationEvidence
from multivac_rsi.candidate import Candidate
from multivac_rsi.training import TrainingPlan
from multivac_rsi.evaluation_handoff import EvaluationHandoffs
from multivac_rsi.operation_jobs import OPERATION_ID_PATTERN, operation_submit_schema
from multivac_rsi.provider_errors import redact_provider_text
from multivac_rsi.compute.lease import LeaseState, lease_refusal
from multivac_rsi.adapters import permitted_adapters
from multivac_rsi import gate_ops

#: The ``train.*`` operations the gate forwards here (named in :mod:`multivac_rsi.gate_ops`).
OPERATIONS = gate_ops.TRAIN


def _digest(value):
    return hashlib.sha256(json.dumps(thaw_json(value),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


# What a failed job shows the Agent: only the failure code, or also a bounded,
# credential-redacted stderr tail of its own job (for tasks whose training
# lease runs Agent code on Agent and public inputs only).
FAILURE_FEEDBACK=('code','stderr_tail')


def _heldout_no_record() -> str:
    """Why no held-out check was performed (``multivac_rsi.heldout_guard.NO_RECORD``)."""
    from multivac_rsi.heldout_guard import NO_RECORD
    return NO_RECORD


_ABANDON_FORBIDDEN_PROTECTIONS = frozenset({
    "selected", "best", "designated", "reference", "unsettled_evaluation",
    "loaded_by_lease", "unfinished_training", "training_input", "base_snapshot",
})


class _TrainingCancelled(Exception):
    """Raised inside a training worker when the job is cancelled before execution."""


class _CancellableCompute:
    """Compute proxy tracking lease provisioning/execution phase for ``train.cancel``."""

    def __init__(self, inner, entry: dict, lock: threading.RLock):
        self._inner = inner
        self._entry = entry
        self._lock = lock

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def _check_cancelled(self) -> None:
        with self._lock:
            if self._entry.get("cancel_requested"):
                raise _TrainingCancelled()

    def _mark_executing(self) -> None:
        with self._lock:
            if self._entry.get("cancel_requested"):
                raise _TrainingCancelled()
            self._entry["phase"] = "executing"

    def _record_lease(self, lease):
        release_now = False
        with self._lock:
            if self._entry.get("cancel_requested"):
                release_now = True
            else:
                self._entry["active_lease"] = lease
                self._entry["phase"] = "provisioning"
                self._entry["cancel_compute"] = self._inner
        if release_now:
            try:
                self._inner.release(lease)
            except Exception:
                pass
            raise _TrainingCancelled()
        return lease

    def request(self, spec):
        self._check_cancelled()
        lease = self._inner.request(spec)
        return self._record_lease(lease)

    def request_observed(self, spec, observer):
        self._check_cancelled()
        lease = self._inner.request_observed(spec, observer)
        return self._record_lease(lease)

    def wait(self, lease, until="READY", timeout_s=3600):
        self._check_cancelled()
        result = self._inner.wait(lease, until, timeout_s)
        self._check_cancelled()
        return result

    def request_ready(self, spec, timeout_s=3600, *, retries=None):
        self._check_cancelled()
        if callable(getattr(self._inner, "request", None)) and callable(getattr(self._inner, "wait", None)):
            attempts = (int(retries) + 1) if retries is not None else 1
            for attempt in range(attempts):
                self._check_cancelled()
                lease = self._inner.request(spec)
                self._record_lease(lease)
                try:
                    self._inner.wait(lease, "READY", timeout_s)
                    self._check_cancelled()
                    return lease
                except Exception:
                    try:
                        self._inner.release(lease)
                    except Exception:
                        pass
                    self._check_cancelled()
                    if attempt + 1 >= attempts:
                        raise
        with self._lock:
            self._entry["phase"] = "provisioning"
        lease = self._inner.request_ready(spec, timeout_s=timeout_s, retries=retries)
        return self._record_lease(lease)

    def put(self, *args, **kwargs):
        self._mark_executing()
        return self._inner.put(*args, **kwargs)

    def exec(self, *args, **kwargs):
        self._mark_executing()
        return self._inner.exec(*args, **kwargs)

    def begin_execution(self, *args, **kwargs):
        self._mark_executing()
        return self._inner.begin_execution(*args, **kwargs)

    def begin_observed_execution(self, *args, **kwargs):
        self._mark_executing()
        return self._inner.begin_observed_execution(*args, **kwargs)

    def open_session(self, *args, **kwargs):
        self._mark_executing()
        return self._inner.open_session(*args, **kwargs)

    def session(self, *args, **kwargs):
        self._mark_executing()
        return self._inner.session(*args, **kwargs)


def _refuse_run_tree_removal(run_dir: Path, path: Path) -> str | None:
    """Verify ``path`` is a symlink-free direct product inside ``run_dir`` (not root or child run)."""
    root = Path(run_dir).resolve()
    target_path = Path(path)
    try:
        resolved = target_path.resolve()
    except OSError:
        return "the path cannot be resolved"
    if resolved == root or root not in resolved.parents:
        return "the path resolves outside this run directory"
    if target_path == root or root not in target_path.parents:
        return "the path is not under this run directory"
    from multivac_rsi.child_runs import CHILDREN_DIR
    if target_path.relative_to(root).parts[0] == CHILDREN_DIR:
        return "the path belongs to a child run"
    current = root
    for part in target_path.relative_to(root).parts:
        current = current / part
        try:
            if current.is_symlink() or getattr(current, "is_junction", lambda: False)():
                return "a path component is a symbolic link"
        except OSError:
            return "a path component cannot be read"
    return None


def _remove_run_tree_safely(path: Path) -> None:
    """Unlock ``0o555`` entries top-down without following symlinks and delete ``path``."""
    target = Path(path)
    if not target.exists() and not target.is_symlink():
        return
    if target.is_symlink():
        raise ValueError("cannot remove symlinked weight path")
    if target.is_file():
        os.chmod(target, stat.S_IMODE(target.lstat().st_mode) | 0o600)
        target.unlink()
        return
    os.chmod(target, stat.S_IMODE(target.lstat().st_mode) | 0o700)
    for walk_root, dirs, files in os.walk(target, topdown=True, followlinks=False):
        root_path = Path(walk_root)
        keep_dirs = []
        for d in dirs:
            dp = root_path / d
            st = dp.lstat()
            if stat.S_ISLNK(st.st_mode):
                continue
            if stat.S_ISDIR(st.st_mode):
                os.chmod(dp, stat.S_IMODE(st.st_mode) | 0o700)
                keep_dirs.append(d)
        dirs[:] = keep_dirs
        for f in files:
            fp = root_path / f
            st = fp.lstat()
            if not stat.S_ISLNK(st.st_mode):
                os.chmod(fp, stat.S_IMODE(st.st_mode) | 0o600)
    shutil.rmtree(target)


class TrainingAction:
    def __init__(self,*,adapter,adapters=None,service,artifacts,model,policy,policies=None,workroot,run_dir,journal,startup_authority,
                 data_roots=('data',),fixed_inputs=None,max_data_bytes=268435456,
                 max_request_bytes=65536,max_parallel=1,allow_model_evolution=False,max_manifest_bytes=4194304,
                 max_terminal_bytes=8388608,restore_terminal=False,ledger=None,restore_running=False,recovery_host=None,
                 failure_feedback='code',held_out_guard=None,sequence_bound=None):
        if sequence_bound is not None and (not isinstance(sequence_bound,Mapping)
                                           or type(sequence_bound.get('floor')) is not int
                                           or sequence_bound['floor']<=0):
            raise ValueError('training sequence bound must carry a positive integer floor')
        self.sequence_bound=dict(sequence_bound) if sequence_bound is not None else None
        if type(restore_terminal) is not bool:raise ValueError('terminal restore selection must be boolean')
        if type(restore_running) is not bool or restore_running and (ledger is None or recovery_host is None):
            raise ValueError('running restoration requires the original Host and ledger')
        if restore_running and not recovery_host.resumed:raise ValueError('running restoration requires a resumed Host')
        if not isinstance(policy,TrainingRecipePolicy):raise ValueError('training requires a recipe policy')
        if type(allow_model_evolution) is not bool:raise ValueError('model evolution flag must be boolean')
        if failure_feedback not in FAILURE_FEEDBACK:raise ValueError('training failure_feedback must be code or stderr_tail')
        self.failure_feedback=failure_feedback
        # multivac_rsi.heldout_guard: fingerprints of held-out evaluation instances,
        # recorded by the evaluation plugin; every submitted data snapshot is
        # checked against them before a training lease is requested.
        if held_out_guard is not None and not callable(getattr(held_out_guard,'check',None)):
            raise ValueError('held-out guard must provide check(path)')
        self.held_out_guard=held_out_guard
        if any(type(value) is not int or value<1 for value in (max_data_bytes,max_request_bytes,max_parallel)):
            raise ValueError('training limits must be positive integers')
        self.adapter,self.service,self.artifacts=adapter,service,artifacts
        self.adapters=permitted_adapters(adapter,adapters,kind='training')
        self.model,self.policy=model,policy
        # One recipe policy per permitted library: the parameter vocabulary is
        # the library's, so the startup authority over the recipe is too.
        self.policies=dict(policies) if policies is not None else {}
        if self.policies:
            if self.policies.get(adapter.capabilities().name) is not policy:
                raise ValueError('the configured default training recipe policy must be among the permitted policies')
            if set(self.policies)!=set(self.adapters):
                raise ValueError('every permitted training library requires a recipe policy')
        if any(not isinstance(item,TrainingRecipePolicy) for item in self.policies.values()):
            raise ValueError('training requires a typed recipe policy for every permitted library')
        artifacts.resolve(model)
        self.workroot=Path(workroot).resolve(strict=True)
        self.data_roots=tuple(workspace_relative(value) for value in data_roots)
        if not self.data_roots:raise ValueError('training data roots must be declared')
        self.fixed_inputs=dict(fixed_inputs or {})
        if {'model','data','recipe'}&set(self.fixed_inputs):raise ValueError('fixed input names cannot replace bound inputs')
        for ref in self.fixed_inputs.values():artifacts.resolve(ref)
        self.limits=(max_data_bytes,max_request_bytes)
        self.allow_model_evolution=allow_model_evolution
        self.root=Path(run_dir)
        if restore_terminal or restore_running:
            if not self.root.is_dir() or self.root.is_symlink():raise ValueError('retained training directory is missing or linked')
        else:self.root.mkdir(parents=True,exist_ok=False)
        self.journal=journal
        self.evidence=OperationEvidence(kind='training',root=self.root,authority=startup_authority,
            max_bytes=max_manifest_bytes,max_terminal_bytes=max_terminal_bytes)
        self._jobs={};self._lock=threading.RLock();self._closed=False
        self.evaluator=None
        self._restoring=restore_terminal or restore_running
        self._running_restore_selected=restore_running
        self.handoffs=EvaluationHandoffs(root=self.root.with_name(self.root.name+'_handoffs'),
            authority={'operation_authority_sha256':self.evidence.authority_sha256},artifacts=artifacts,journal=journal,
            restore=restore_terminal or restore_running,ledger=ledger,max_bytes=max_manifest_bytes,max_terminal_bytes=max_terminal_bytes,
            given_up=TrainingAction.released_outputs(self.root) if self._restoring else ())
        self._pool=ThreadPoolExecutor(max_workers=max_parallel,thread_name_prefix='agent-training')
        if restore_running:
            self._restore_running(recovery_host,ledger)
        elif restore_terminal:
            if ledger is None:raise ValueError('restored training requires the original ledger')
            self._restore_terminal(ledger)

    def _policy_for(self,name):
        """The recipe policy of one permitted library.

        self.policy is read live for the configured default, so that binding
        stays the single place the default is held.
        """
        if name==self.adapter.capabilities().name:return self.policy
        policy=self.policies.get(name)
        if policy is None:
            raise TaskActionError('training library has no configured recipe policy: '+str(name))
        return policy

    def _adapter_for(self,name):
        """The permitted training library by name.

        An unpermitted library is refused by name: a run must never report a
        result under a library it did not offer, so there is no fallback to the
        configured default here.
        """
        # The configured default is read from self.adapter, live, so that
        # binding stays the single place the default is held; the alternatives
        # come from the permitted set frozen at startup.
        if name==self.adapter.capabilities().name:return self.adapter
        adapter=self.adapters.get(name)
        if adapter is None:
            raise TaskActionError('training library is outside the configured permitted set: '+str(name)
                                  +'; permitted libraries are '+', '.join(sorted(self.adapters)))
        return adapter

    @staticmethod
    def released_outputs(root):
        """Artifact ids this run's weight budget gave up, from its own ledger.

        The proof a restore hands ``terminal_snapshots``: without it a resume
        of any run that used the budget dies on the first retained candidate
        the budget released. ``root`` is the operations directory, so the run
        directory is two levels up -- the same derivation ``_gone`` reads the
        ledger by.
        """
        from multivac_rsi.storage import evicted_artifacts
        return frozenset(evicted_artifacts(Path(root).parent.parent))

    @staticmethod
    def prepare_running_restore(*,evidence,adapter,adapters=None,policy,policies=None,model,artifacts,fixed_inputs,data_roots,allow_model_evolution,ledger,retention_journal):
        """Validate retained work without attaching resources or dispatching commands."""
        from multivac_rsi.operation_execution_recovery import OperationExecutionRecovery
        adapters=permitted_adapters(adapter,adapters,kind='training')
        if any(not callable(getattr(item,name,None)) for item in adapters.values()
               for name in ('collect','validate_plan','validate_authorized_recipe')):
            raise ValueError('training adapter does not implement original collection validation')
        inventory=evidence.state_inventory()
        terminal=[identifier for identifier,state in inventory.items() if state.get('state') in {'completed','failed'}]
        jobs=TrainingAction.validate_retained_snapshots(evidence.terminal_snapshots(artifacts=artifacts,ledger=ledger,identifiers=terminal,
            given_up=TrainingAction.released_outputs(evidence.root)),
            adapter=adapter,adapters=adapters,policy=policy,policies=policies,allow_model_evolution=allow_model_evolution)
        active=[]
        for identifier in inventory:
            if identifier in terminal:continue
            snapshot=evidence.active_snapshot(identifier,artifacts=artifacts)
            state=snapshot['state'];manifest=snapshot['manifest'];payload=manifest['payload'];body=payload['request']
            plan=TrainingPlan.from_dict(payload['plan'])
            job_policy=(policies or {}).get(plan.adapter,policy if plan.adapter==adapter.capabilities().name else None)
            if (plan.sha256!=state['plan_sha256'] or job_policy is None
                    or plan.metadata.get('recipe_policy_sha256')!=job_policy.sha256):
                raise ValueError('running training plan or permission policy differs')
            parent=Candidate.from_dict(payload['parent']) if payload['parent'] else None
            if body.get('base_job_id') is not None:
                previous=jobs.get(body['base_job_id'])
                if (not allow_model_evolution or previous is None or previous['candidate'] is None or parent is None
                    or parent.to_dict()!=previous['candidate'].to_dict()):raise ValueError('running training parent is not completed and owned')
                requested_model=parent.artifacts[0]
            else:
                if parent is not None:raise ValueError('running initial training cannot invent a parent')
                requested_model=model
            if plan.inputs['model'].sha256!=requested_model.sha256:raise ValueError('running training model source differs')
            relative=workspace_relative(body['data_path'])
            if not any(relative==root or root in relative.parents for root in data_roots):raise ValueError('running training data is outside configured roots')
            if any(plan.inputs.get(name)!=ref for name,ref in fixed_inputs.items()):
                raise ValueError('running training fixed inputs differ')
            expected=job_policy.apply(body.get('changes',{}))
            running=adapters.get(plan.adapter)
            if running is None:raise ValueError('running training library is not permitted by this run: '+str(plan.adapter))
            running.validate_authorized_recipe(plan,expected,artifacts=artifacts)
            if _digest({'request':body,'model':requested_model.sha256,'data':plan.inputs['data'].sha256,
                        'policy':job_policy.sha256,'adapter':plan.adapter})!=manifest['binding_sha256']:
                raise ValueError('running training semantic binding differs')
            running.validate_plan(plan,artifacts=artifacts)
            recovered=OperationExecutionRecovery(evidence=evidence,identifier=identifier,manifest_sha256=state['manifest_sha256'],
                artifacts=artifacts,ledger=ledger,retention_journal=retention_journal)
            if len(recovered.snapshots)!=1:raise ValueError('training plan collection requires one original resource')
            lid=next(iter(recovered.snapshots));request_id=recovered.command(lid)
            if thaw_json(recovered.snapshots[lid]['lease']['spec'])!={**asdict(plan.lease),'role':plan.lease.role.value}:
                raise ValueError('running training resource differs from its frozen plan')
            entry={'id':identifier,'state':'running','plan':plan,'binding':manifest['binding_sha256'],'candidate':None,
                'manifest_sha256':state['manifest_sha256'],'usage':None,'parent':parent,'request':body}
            active.append((entry,recovered,lid,request_id))
        return jobs,active

    def _load_abandoned_markers(self):
        for entry in self._jobs.values():
            job_dir=self.root/entry['id']
            marker=job_dir/'abandoned.json'
            if (job_dir.is_symlink() or marker.is_symlink()
                    or getattr(marker,'is_junction',lambda:False)()):
                raise ValueError('abandoned marker must not be a symbolic link')
            if marker.is_file():
                try:doc=json.loads(marker.read_text(encoding='utf-8'))
                except (OSError,ValueError):continue
                if isinstance(doc,dict) and doc.get('abandoned') is True:
                    entry['abandoned']=True
                    if isinstance(doc.get('abandoned_at'),(int,float)):
                        entry['abandoned_at']=float(doc['abandoned_at'])

    def _restore_running(self,host,ledger):
        self._jobs,active=self.prepare_running_restore(evidence=self.evidence,adapter=self.adapter,adapters=self.adapters,
            policy=self.policy,policies=self.policies or None,
            model=self.model,artifacts=self.artifacts,fixed_inputs=self.fixed_inputs,data_roots=self.data_roots,
            allow_model_evolution=self.allow_model_evolution,ledger=ledger,retention_journal=host.gateway.retention_journal)
        self._load_abandoned_markers()
        for entry,recovered,lid,request_id in active:
            compute=recovered.attach(host)[lid]
            service,capture=self.service.for_restored_compute(compute).with_receipt_capture()
            capture.restore_operation(self.evidence,entry['id'],entry['manifest_sha256'],ledger)
            self._jobs[entry['id']]=entry
            self.journal.append('training_execution_resumed',job_id=entry['id'],manifest_sha256=entry['manifest_sha256'],research_owner='agent')
            entry['future']=self._pool.submit(self._run,entry,(service,capture,lid,request_id))

    def _restore_terminal(self,ledger):
        self._jobs=self.validate_retained_snapshots(self.evidence.terminal_snapshots(artifacts=self.artifacts,ledger=ledger,
            given_up=self.released_outputs(self.evidence.root)),
            adapter=self.adapter,adapters=self.adapters,policy=self.policy,policies=self.policies or None,
            allow_model_evolution=self.allow_model_evolution)
        self._load_abandoned_markers()
        for entry in self._jobs.values():self.journal.append('training_restored',job_id=entry['id'],
            state=entry['state'],terminal_sha256=entry['terminal_sha256'],research_owner='agent',
            outputs_given_up=list(entry['outputs_given_up']))

    @staticmethod
    def validate_retained_snapshots(snapshots,*,adapter,adapters=None,policy,policies=None,allow_model_evolution):
        adapters=permitted_adapters(adapter,adapters,kind='training')
        restored={}
        for snapshot in snapshots:
            state=snapshot['state'];manifest=snapshot['manifest'];payload=manifest['payload']
            plan=TrainingPlan.from_dict(payload['plan'])
            expected=(policies or {}).get(plan.adapter,policy if plan.adapter==adapter.capabilities().name else None)
            if (plan.sha256!=state['plan_sha256'] or expected is None
                    or plan.metadata.get('recipe_policy_sha256')!=expected.sha256):
                raise ValueError('retained training plan or policy differs')
            retained=adapters.get(plan.adapter)
            if retained is None or plan.algorithm not in retained.capabilities().algorithms:
                raise ValueError('retained training adapter capability differs')
            candidate=Candidate.from_dict(state['candidate']) if state.get('candidate') is not None else None
            if (state['state']=='completed' and (candidate is None or candidate.meta.get('training_plan_sha256')!=plan.sha256)
                or state['state']=='failed' and candidate is not None):raise ValueError('retained training candidate differs')
            if snapshot['terminal']['outputs']!=([asdict(ref) for ref in candidate.artifacts] if candidate else []):
                raise ValueError('retained training output references differ')
            future=Future();future.set_result(None)
            restored[state['job_id']]={'id':state['job_id'],'state':state['state'],'plan':plan,'binding':manifest['binding_sha256'],
                'manifest_sha256':state['manifest_sha256'],'terminal_sha256':state['terminal_sha256'],
                'candidate':candidate,'parent':Candidate.from_dict(payload['parent']) if payload['parent'] else None,
                'usage':state['usage'],'resource_receipts':state['resource_receipts'],'compute_bindings':state['compute_bindings'],
                # Carried across the restore, because _project writes it only
                # when the entry has it: a restored job that dropped the field
                # would report no data_length_filter through train.status, and
                # the next persist would erase it from the state file that
                # still holds it. The same defect as the collected path, one
                # level up.
                'data_filter':state.get('data_length_filter'),
                # Which of this job's outputs the weight budget released, so a
                # restored run's journal says it and train.status can be asked.
                'outputs_given_up':tuple(snapshot.get('outputs_given_up') or ()),  # the entry's own copy
                'future':future,'request':payload['request']}
        for entry in restored.values():
            base=entry['request'].get('base_job_id')
            if base is not None:
                parent=restored.get(base)
                if (not allow_model_evolution or parent is None or parent['candidate'] is None or entry['parent'] is None
                    or entry['parent'].to_dict()!=parent['candidate'].to_dict()):raise ValueError('retained model evolution source differs')
        return restored

    def activity(self):
        """Training jobs still going and ended, as ``OperationJobs.activity`` counts them."""
        from multivac_rsi.operation_jobs import job_activity
        with self._lock:
            entries=list(self._jobs.values())
        return job_activity(entries)

    def describe(self):
        caps=TaskActionCapabilities('training',operations=frozenset({'submit','status','wait'}))
        available=(self.evaluator is not None and self.evaluator.evaluation_target.get('execution_mode')=='async'
                   and self.evaluator.evaluation_target.get('candidate_kind') in self.adapter.capabilities().candidate_kinds)
        evaluation={'enabled':available,
                    'operation':'train.evaluate','requires_completed_job':True}
        return {**caps.agent_projection(),'evaluation_handoff':evaluation,'adapter':self.adapter.capabilities().name,
            'submit_schema':operation_submit_schema(),
            'permitted_libraries':{name:{'algorithms':sorted(item.capabilities().algorithms),
                                         'input_contract':thaw_json(item.capabilities().input_contract),
                                         'candidate_kinds':sorted(item.capabilities().candidate_kinds),
                                         'mutable_fields':list(self._policy_for(name).mutable_fields),
                                         'base_recipe':thaw_json(self._policy_for(name).base_recipe),
                                         'recipe_policy_sha256':self._policy_for(name).sha256}
                                   for name,item in sorted(self.adapters.items())},
            'request_schema':{'type':'object','required':['data_path'],'additionalProperties':False,
                'properties':{'data_path':{'type':'string','minLength':1},
                    'adapter':{'type':'string','enum':sorted(self.adapters),
                        'description':'The training library to run this job. Omitted means the configured default; a library outside permitted_libraries is refused.'},
                    'changes':{'type':'object','propertyNames':{'pattern':'^/'},
                        'description':'Keys are canonical JSON pointers within mutable_fields. Omit fixed recipe fields; an empty object uses the base recipe.'},
                    'base_job_id':{'type':'string','minLength':1,
                        'description':'A completed owned training job, only when allow_model_evolution is true.'}}},
            'input_contract':thaw_json(self.adapter.capabilities().input_contract),
            'algorithms':sorted(self.adapter.capabilities().algorithms),
            'mutable_fields':list(self.policy.mutable_fields),'base_recipe':thaw_json(self.policy.base_recipe),
            'recipe_policy_sha256':self.policy.sha256,'initial_model_sha256':self.model.sha256,
            'data_roots':[str(path) for path in self.data_roots],'allow_model_evolution':self.allow_model_evolution,
            'held_out_check':(self.held_out_guard.describe()
                              if self.held_out_guard is not None
                              and callable(getattr(self.held_out_guard,'describe',None))
                              # Absent used to mean "no answer"; it means "no check".
                              else {'performed':False,'reason':_heldout_no_record()}),
            'failure_feedback':self.failure_feedback,
            'resume_terminal':True,'resume_running':self._running_restore_selected}

    def bind_evaluator(self,evaluator):
        if self.evaluator is not None and self.evaluator is not evaluator:
            raise ValueError('training evaluator binding cannot change')
        if self.evaluator is evaluator:return
        self.handoffs.bind_broker(evaluator)
        self.evaluator=evaluator
        if self._restoring:self.handoffs.reconcile(evaluator,lambda payload:self.validate_handoff_source(payload,self._jobs))

    @staticmethod
    def validate_handoff_source(payload,jobs):
        source=payload['provenance'];entry=jobs.get(source.get('job_id'))
        if (source.get('source')!='training' or entry is None or entry['candidate'] is None
            or source.get('candidate_id')!=entry['candidate'].id or source.get('training_plan_sha256')!=entry['plan'].sha256
            or payload['artifact_sha256']!=entry['candidate'].artifacts[0].sha256):
            raise ValueError('retained handoff is not a completed owned training candidate')

    def evaluate(self,payload):
        from multivac_rsi.candidate import CandidateArtifactBinding
        allowed={'job_id','attempt_id','rationale','changed_surface'}
        if set(payload)!=allowed:raise TaskActionError('training evaluation requires only job, attempt and Agent submission metadata')
        identifier=payload['attempt_id']
        if not isinstance(identifier,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}',identifier):
            raise TaskActionError('evaluation attempt identity is invalid')
        if self.evaluator is None:raise TaskActionError('training evaluation is not configured')
        kind=self.evaluator.evaluation_target.get('candidate_kind')
        if not any(kind in item.capabilities().candidate_kinds for item in self.adapters.values()):
            raise TaskActionError('evaluation candidate kind is not a declared training output')
        if self.evaluator.evaluation_target.get('execution_mode')!='async':
            raise TaskActionError('training artifact handoff requires configured asynchronous evaluation')
        with self._lock:
            entry=self._jobs.get(payload['job_id'])
            if entry is None or entry['state']!='completed' or entry['candidate'] is None or entry.get('abandoned'):
                raise TaskActionError('evaluation source is not a completed owned training job')
            candidate=entry['candidate']
            if len(candidate.artifacts)!=1:raise TaskActionError('training evaluation requires one complete artifact')
            source=CandidateArtifactBinding(candidate.artifacts[0],{'source':'training','job_id':entry['id'],
                'candidate_id':candidate.id,'training_plan_sha256':entry['plan'].sha256},
                source_path=Path(self.artifacts.resolve(candidate.artifacts[0])))
        request={key:payload[key] for key in ('attempt_id','rationale','changed_surface')}
        request.update({'kind':kind,'async':True})
        ack=self.handoffs.submit(self.evaluator,request,source)
        self.journal.append('training_evaluation_requested',job_id=entry['id'],attempt_id=identifier,
                            training_plan_sha256=entry['plan'].sha256,research_owner='agent')
        return ack

    def handoff_holds(self,attempt_id):
        """Whether a training evaluation handoff has claimed ``attempt_id``."""
        return self.handoffs.holds(attempt_id)

    def observe_handoff(self,attempt_id=None):
        """Reconcile an unresolved acknowledgment that the Agent is observing.

        Called from the gate when the Agent observes an attempt, because the
        registry cannot tell on its own whether a dispatch whose call raised
        reached the Broker -- and the Agent had no operation that would ask.
        """
        if self.evaluator is None:return {}
        return self.handoffs.observe(self.evaluator,
            lambda payload:self.validate_handoff_source(payload,self._jobs),attempt_id)

    def _snapshot(self,value,limit):
        ref=snapshot_workspace_input(self.artifacts,self.workroot,value,limit)
        if ref.size_bytes>limit:raise TaskActionError('training input exceeds configured size limit')
        return ref

    def _project(self,entry):
        # The library that produced this job, and the image it ran in: a reader
        # of control/training/<job>/state.json can tell which one without
        # re-deriving it from the plan.
        result={'job_id':entry['id'],'state':entry['state'],'plan_sha256':entry['plan'].sha256,
                'adapter':entry['plan'].adapter,'adapter_image':entry['plan'].lease.image}
        result['manifest_sha256']=entry['manifest_sha256']
        if entry.get('terminal_sha256') is not None:result['terminal_sha256']=entry['terminal_sha256']
        if entry.get('candidate') is not None:result['candidate']=entry['candidate'].to_dict()
        # How much of the Agent's dataset did not fit the trainer's sequence
        # length. Zero is the number this run expects, and a nonzero one is a
        # fact about the submitted data that no other field carries.
        if entry.get('data_filter') is not None:result['data_length_filter']=entry['data_filter']
        result['usage']=entry.get('usage')
        result['resource_receipts']=entry.get('resource_receipts',[])
        result['compute_bindings']=entry.get('compute_bindings',[])
        if entry['state']=='failed':result['failure']={'code':'training_failed','retryable':False}
        future=entry.get('future')
        if entry['state']=='running' and future is not None and future.done() and not future.cancelled() and future.exception() is not None:
            result['state']='unresolved';result['failure']={'code':'evidence_unresolved','retryable':False}
        return result

    def _agent_view(self,entry):
        """Status for the Agent: the sealed projection plus any configured failure feedback."""
        result=self._project(entry)
        if result.get('failure',{}).get('code')=='training_failed' and entry.get('failure_feedback'):
            result['failure']={**result['failure'],**entry['failure_feedback']}
        if entry.get('abandoned'):
            result['abandoned']=True
            if entry.get('abandoned_at') is not None:
                result['abandoned_at']=entry['abandoned_at']
        return result

    def _persist(self,entry):
        folder=self.root/entry['id'];folder.mkdir(exist_ok=True)
        body={**self._project(entry),'binding_sha256':entry['binding']}
        if entry['state'] in {'completed','failed'} and entry.get('terminal_sha256') is None:
            entry['terminal_sha256']=self.evidence.seal_terminal(entry['id'],entry['manifest_sha256'],body,
                entry['candidate'].artifacts if entry['candidate'] else ())
            body['terminal_sha256']=entry['terminal_sha256']
        temporary=folder/'state.tmp';temporary.write_text(json.dumps(body,indent=2,allow_nan=False),encoding='utf-8')
        temporary.replace(folder/'state.json')

    def submit(self,payload):
        if set(payload)!={'path','request_id'}:raise TaskActionError('training submit requires only path and a stable request_id')
        identifier=payload['request_id']
        if not isinstance(identifier,str) or not re.fullmatch(OPERATION_ID_PATTERN,identifier):
            raise TaskActionError('invalid training request identity; use request_id from train.describe.submit_schema: 1-128 letters/digits/underscore/dot/hyphen, starting with a letter or digit; put request JSON in the file named by path')
        request=self._snapshot(payload.get('path'),self.limits[1])
        if request.is_dir:raise TaskActionError('training request must be a JSON file')
        body=json.loads(self.artifacts.read_text(request))
        if not isinstance(body,dict) or set(body)-{'data_path','changes','base_job_id','adapter'}:
            raise TaskActionError('training request may only select data, recipe changes, a permitted training library and an authorized base job')
        if 'adapter' in body and not isinstance(body['adapter'],str):
            raise TaskActionError('training library must be named by one of train.describe permitted_libraries')
        adapter=self._adapter_for(body.get('adapter',self.adapter.capabilities().name))
        policy=self._policy_for(adapter.capabilities().name)
        try:policy.apply(body.get('changes',{}))
        except (ValueError,PermissionError):
            raise TaskActionError('changes must map allowed canonical JSON pointers to values; use mutable_fields from train.describe and omit fixed recipe fields') from None
        data_path=workspace_relative(body.get('data_path'))
        if not any(data_path==root or root in data_path.parents for root in self.data_roots):
            raise TaskActionError('training data is outside configured modification roots')
        data=self._snapshot(str(data_path),self.limits[0])
        # Whether the held-out check ran is part of this training's record, and
        # it used to be absent in both directions: a run whose evaluation
        # records no fingerprints trained with no check and said nothing about
        # it, and a run that did check said only that nothing was refused.
        from multivac_rsi.heldout_guard import COMPARES,NO_RECORD
        if self.held_out_guard is not None:
            from multivac_rsi.heldout_guard import HeldOutLeak
            try:self.held_out_guard.check(self.artifacts.resolve(data))
            except HeldOutLeak as leak:
                self.journal.append('training_data_refused',request_id=identifier,data_sha256=data.sha256,
                                    reason='held_out_fingerprint',match=leak.kind,path=leak.path,
                                    held_out_instance=leak.instance,held_out_split=leak.split,research_owner='agent')
                raise TaskActionError(leak.public_message) from None
            described=(self.held_out_guard.describe()
                       if callable(getattr(self.held_out_guard,'describe',None)) else {})
            self.journal.append('training_data_held_out_check',request_id=identifier,
                                data_sha256=data.sha256,performed=True,matched=False,
                                compares=str(described.get('compares') or COMPARES),
                                held_out_instances=described.get('held_out_instances'),
                                record_sha256=described.get('record_sha256'))
        else:
            self.journal.append('training_data_held_out_check',request_id=identifier,
                                data_sha256=data.sha256,performed=False,reason=NO_RECORD)
        with self._lock:
            if self._closed:raise TaskActionError('training service is closed')
            if stop_requested():raise TaskActionError('training service is stopping')
            model=self.model;parent=None
            if body.get('base_job_id') is not None:
                if not self.allow_model_evolution:raise TaskActionError('model evolution is not configured')
                previous=self._jobs.get(body['base_job_id'])
                if previous is None or previous['state']!='completed':raise TaskActionError('base job is not a completed authorized training job')
                # Through the resolver, not around it: ``base_job_id`` is a
                # field describe() offers the Agent, the budget does release
                # the middle generations of a chain (only the newest and the
                # ones the Broker holds are kept), and reading the candidate
                # directly handed the Agent a FileNotFoundError carrying a Host
                # absolute path and saying nothing about the budget.
                parent=self.candidate_for_job(body['base_job_id']);model=parent.artifacts[0]
            binding=_digest({'request':body,'model':model.sha256,'data':data.sha256,'policy':policy.sha256,
                             'adapter':adapter.capabilities().name})
            if identifier in self._jobs:
                existing=self._jobs[identifier]
                if existing['binding']!=binding:raise TaskActionError('training request identity already binds different inputs')
                return self._project(existing)
            try:
                plan=prepare_training_request(adapter,policy=policy,changes=body.get('changes',{}),
                                              sequence_bound=self.sequence_bound,
                    model=model,data=data,artifacts=self.artifacts)
            except TrainingInputError as error:
                raise TaskActionError('training data or recipe does not satisfy the adapter input contract: '+str(error)) from None
            plan=replace(plan,inputs={**plan.input_refs(),**self.fixed_inputs})
            entry={'id':identifier,'state':'queued','plan':plan,'binding':binding,'candidate':None,'usage':None,'parent':parent}
            entry['manifest_sha256']=self.evidence.commit(identifier,binding,
                {'request':body,'plan':plan.to_dict(),'parent':parent.to_dict() if parent else None},
                {'request':request,**{'plan.'+name:ref for name,ref in plan.input_refs().items()}})
            self._persist(entry);self._jobs[identifier]=entry
            self.journal.append('training_submitted',job_id=identifier,plan_sha256=plan.sha256,
                                manifest_sha256=entry['manifest_sha256'],
                                adapter=plan.adapter,adapter_image=plan.lease.image,
                                recipe_policy_sha256=policy.sha256,model_sha256=model.sha256,data_sha256=data.sha256,
                                research_owner='agent')
            entry['future']=self._pool.submit(self._run,entry)
            return self._project(entry)

    def _discard_rejected_artifacts(self,entry,refs,*,reason: str) -> None:
        """Remove sealed output artifacts from a failed/rejected training run so they never leak as unclaimed weight sets."""
        if not refs:
            return
        from multivac_rsi.artifacts import remove_tree
        store_root=Path(self.artifacts.root).resolve()
        for ref in refs:
            try:
                resolved=Path(self.artifacts.resolve(ref))
                target=resolved.parent if (resolved.parent.parent.resolve()==store_root and resolved.parent.name.startswith('art-')) else resolved
                real=target.resolve()
                if target.is_symlink() or real==store_root or store_root not in real.parents:
                    continue
                if target.exists():
                    remove_tree(target)
                    self.journal.append('training_rejected_output_discarded',job_id=entry['id'],
                                        artifact_id=getattr(ref,'id',None),reason=reason)
            except Exception:
                pass  # Best-effort cleanup never masks the training failure.

    def _retain_failure(self,entry,result):
        """Host-private command text for operators; Agent projections stay value-free."""
        execution=getattr(result,'exec',None)
        def tail(text):return str(text or '')[-16384:]
        body={'schema_version':'multivac_rsi.training_failure.v1',
              'exit_code':getattr(execution,'exit_code',None),'timed_out':getattr(execution,'timed_out',None),
              'stdout_tail':tail(getattr(execution,'stdout','')),'stderr_tail':tail(getattr(execution,'stderr','')),
              'log_tail':tail(getattr(result,'log_tail',''))}
        try:(self.root/entry['id']/'private_failure.json').write_text(json.dumps(body),encoding='utf-8')
        except OSError:pass  # Diagnostics never change the recorded training outcome.
        if self.failure_feedback=='stderr_tail':
            entry['failure_feedback']={'exit_code':body['exit_code'],'timed_out':body['timed_out'],
                                       'stderr_tail':redact_provider_text(body['stderr_tail'])}

    def _aborted_feedback(self):
        reason='training service is stopping' if stop_requested() else 'training service is closed'
        return {'cancelled':True,'reason':reason}

    def _prestart_aborted(self,entry):
        with self._lock:
            if not (self._closed or stop_requested()):return False
            if not entry.get('failure_feedback'):entry['failure_feedback']=self._aborted_feedback()
            return True

    def _finalize_terminal(self,entry,*,state,candidate=None,capture=None,failure_feedback=None):
        """Seal terminal state, evidence, and journal once per job."""
        with self._lock:
            if entry.get('terminal_sha256') is not None:return
            if failure_feedback is not None and not entry.get('failure_feedback'):
                entry['failure_feedback']=failure_feedback
            projected=capture.project() if capture is not None else {'usage':None,'resource_receipts':[]}
            terminal={**entry,**projected,'state':state,'candidate':candidate}
            self._persist(terminal);entry.update(terminal)
            if capture is not None:capture.note(self.journal,'training',entry['id'])
            self.journal.append('training_finished',job_id=entry['id'],state=entry['state'],
                                terminal_sha256=entry['terminal_sha256'],
                                adapter=entry['plan'].adapter,adapter_image=entry['plan'].lease.image,
                                plan_sha256=entry['plan'].sha256,usage=entry['usage'],research_owner='agent')

    def _run(self,entry,restored=None):
        if restored is None:
            with self._lock:
                if entry.get('cancel_requested'):
                    if not entry.get('failure_feedback'):
                        entry['failure_feedback']={'cancelled':True,'reason':'cancelled by Agent'}
                    self._finalize_terminal(entry,state='failed')
                    return
            if self._prestart_aborted(entry):
                self._finalize_terminal(entry,state='failed')
                return
            service,capture=self.service.with_receipt_capture()
            service._compute=_CancellableCompute(service._compute,entry,self._lock)
        else:
            service,capture,lid,request_id=restored
            with self._lock:
                entry['phase']='executing'
        candidate=None;state='failed'
        try:
            with self._lock:
                if restored is None:
                    if entry.get('cancel_requested'):
                        if not entry.get('failure_feedback'):
                            entry['failure_feedback']={'cancelled':True,'reason':'cancelled by Agent'}
                        return
                    if self._prestart_aborted(entry):return
                    entry.setdefault('phase','pending')
                entry['state']='running';self._persist(entry)
            adapter=self._adapter_for(entry['plan'].adapter)
            if restored is None:
                if entry.get('cancel_requested') or self._prestart_aborted(entry):return
                capture.bind_operation(self.evidence,entry['id'],entry['manifest_sha256'],self.journal)
                if entry.get('cancel_requested') or self._prestart_aborted(entry):return
                result=adapter.train(entry['plan'],service=service,artifacts=self.artifacts,parent=entry['parent'])
            else:
                try:result=adapter.collect(entry['plan'],service=service,artifacts=self.artifacts,parent=entry['parent'],lease=lid,request_id=request_id)
                finally:capture.compute.release(lid)
            candidate=result.candidate if result.ok else None
            # Read, not getattr with a default: every adapter's train and
            # collect return a TrainResult, which declares data_filter, so a
            # missing attribute means the field was renamed or dropped. With a
            # None default that rename lands in the receipt as "no filter ran",
            # which is the same shape as the collect_plan defect -- a value
            # that quietly went away -- and the whole point of this field is
            # that nobody has to take its absence on trust.
            entry['data_filter']=result.data_filter
            state='completed' if result.ok else 'failed'
            if not result.ok:
                self._retain_failure(entry,result)
                self._discard_rejected_artifacts(entry,getattr(service,'last_collected_artifacts',()) or (),reason='training_failed')
        except _TrainingCancelled:
            self._discard_rejected_artifacts(entry,getattr(service,'last_collected_artifacts',()) or (),reason='cancelled')
            with self._lock:
                if not entry.get('failure_feedback'):
                    entry['failure_feedback']={'cancelled':True,'reason':'cancelled by Agent'}
        except Exception as error:
            self._discard_rejected_artifacts(entry,getattr(service,'last_collected_artifacts',()) or (),reason=type(error).__name__)
            with self._lock:
                if entry.get('cancel_requested'):
                    if not entry.get('failure_feedback'):
                        entry['failure_feedback']={'cancelled':True,'reason':'cancelled by Agent'}
                else:
                    frames=[{'module':Path(frame.filename).name,'function':frame.name,'line':frame.lineno}
                            for frame in traceback.extract_tb(error.__traceback__)[-12:]]
                    (self.root/entry['id']/'diagnostic.json').write_text(
                        json.dumps({'error_type':type(error).__name__,'error':str(error)[:400],'frames':frames}),encoding='utf-8')
                    refusal=lease_refusal(error)
                    if refusal:
                        entry['failure_feedback']={**entry.get('failure_feedback',{}),**refusal}
                    elif isinstance(error,ValueError) and self.failure_feedback=='stderr_tail':
                        entry['failure_feedback']={**entry.get('failure_feedback',{}),
                            'validation_error':redact_provider_text(str(error))[:600]}
                # The count, for a job that raised instead of returning one.
                # Read off the per-request service, which fetched it before the
                # failure (``services.TrainService.last_data_filter``): the
                # assignment below this ``try`` never runs on this path, and a
                # receipt that says nothing about the data is what this field
                # exists against.
                note=getattr(service,'last_data_filter',None)
                if note is not None and entry.get('data_filter') is None:entry['data_filter']=note
        finally:
            with self._lock:
                entry['active_lease']=None
                entry['cancel_compute']=None
                feedback={'cancelled':True,'reason':'cancelled by Agent'} if entry.get('cancel_requested') else None
            self._finalize_terminal(entry,state=state,candidate=candidate,capture=capture,failure_feedback=feedback)

    def cancel(self,payload):
        """Cancel a ``queued``, ``pending``, or ``provisioning`` training job cleanly."""
        if not isinstance(payload,Mapping) or set(payload)!={'job_id'}:
            raise TaskActionError('training cancel requires only job_id')
        job_id=payload['job_id']
        if not isinstance(job_id,str) or not job_id:
            raise TaskActionError('training job_id must be a non-empty string')
        lease=None;cancel_compute=None;future=None
        with self._lock:
            entry=self._jobs.get(job_id)
            if entry is None:raise TaskActionError('training job is not registered')
            state=entry['state']
            if state=='completed':
                raise TaskActionError('completed training job cannot be cancelled; use train abandon to release an unused candidate')
            if state=='failed':
                raise TaskActionError('training job is already in terminal state failed and cannot be cancelled')
            if state=='queued':
                future=entry.get('future')
                if future is not None and future.cancel() and self._disk_still_queued(job_id):
                    entry['cancel_requested']=True
                    feedback={'cancelled':True,'reason':'cancelled by Agent'}
                    self._finalize_terminal(entry,state='failed',failure_feedback=feedback)
                    entry['_cancel_journaled']=True
                    self.journal.append('training_cancelled',job_id=job_id,phase='queued',research_owner='agent')
                    return {**self._agent_view(entry),'cancelled':True}
            if entry.get('phase')=='executing':
                raise TaskActionError('training job is already executing; only queued, pending, or provisioning jobs can be cancelled')
            lease=entry.get('active_lease')
            cancel_compute=entry.get('cancel_compute')
            future=entry.get('future')
        if lease is not None and cancel_compute is not None:
            state_fn=getattr(cancel_compute,'state',None)
            if callable(state_fn):
                try:live_state=state_fn(lease)
                except Exception:live_state=None
                if live_state in (LeaseState.READY,LeaseState.RUNNING) or getattr(live_state,'value',live_state) in {'READY','RUNNING'}:
                    raise TaskActionError('training job is already executing; only queued, pending, or provisioning jobs can be cancelled')
        with self._lock:
            entry=self._jobs.get(job_id)
            if entry is None:raise TaskActionError('training job is not registered')
            if entry['state']=='completed':
                raise TaskActionError('completed training job cannot be cancelled; use train abandon to release an unused candidate')
            if entry['state']=='failed' and not entry.get('cancel_requested'):
                raise TaskActionError('training job is already in terminal state failed and cannot be cancelled')
            if entry.get('phase')=='executing':
                raise TaskActionError('training job is already executing; only queued, pending, or provisioning jobs can be cancelled')
            entry['cancel_requested']=True
            if not entry.get('failure_feedback'):
                entry['failure_feedback']={'cancelled':True,'reason':'cancelled by Agent'}
            lease=entry.get('active_lease')
            cancel_compute=entry.get('cancel_compute')
            future=entry.get('future')
            phase=entry.get('phase','pending')
        if lease is not None and cancel_compute is not None:
            try:cancel_compute.release(lease)
            except Exception:pass
        if future is not None:
            try:future.result(timeout=2.0)
            except Exception:pass
        with self._lock:
            if not entry.get('_cancel_journaled'):
                entry['_cancel_journaled']=True
                self.journal.append('training_cancelled',job_id=job_id,phase=phase,research_owner='agent')
            view=self._agent_view(entry)
            return {**view,'cancelled':True}

    def abandon(self,payload):
        """Release a completed, unprotected candidate weight set so a slot can be reused."""
        from multivac_rsi import weight_sets
        from multivac_rsi.storage import EVICTION_RECORD
        if not isinstance(payload,Mapping) or set(payload)!={'job_id'}:
            raise TaskActionError('training abandon requires only job_id')
        job_id=payload['job_id']
        if not isinstance(job_id,str) or not job_id:
            raise TaskActionError('training job_id must be a non-empty string')
        with self._lock:
            entry=self._jobs.get(job_id)
            if entry is None:raise TaskActionError('training job is not registered')
            job_dir=self.root/job_id
            marker=job_dir/'abandoned.json'
            tmp_marker=job_dir/'abandoned.tmp'
            if (job_dir.is_symlink() or marker.is_symlink() or tmp_marker.is_symlink()
                    or getattr(marker,'is_junction',lambda:False)()
                    or getattr(tmp_marker,'is_junction',lambda:False)()):
                raise TaskActionError('abandoned marker must not be a symbolic link')
            if entry.get('abandoned') or marker.is_file():
                raise TaskActionError('training job is already abandoned')
            if entry['state']!='completed' or entry.get('candidate') is None:
                raise TaskActionError('only completed training jobs with a retained candidate can be abandoned')
            candidate=entry['candidate']
            artifact_ids={ref.id for ref in candidate.artifacts}
            run_dir=self.root.parent.parent
            census=weight_sets.census(run_dir)
            matching=[ws for ws in census.sets if set(weight_sets._artifact_ids(ws.paths))&artifact_ids]
            if matching:
                blocked=sorted({prot for ws in matching for prot in ws.protected if prot in _ABANDON_FORBIDDEN_PROTECTIONS})
                if blocked:
                    raise TaskActionError('cannot abandon protected training candidate: '+', '.join(blocked))
                paths_to_remove=[Path(p) for ws in matching for p in ws.paths]
                freed_bytes=sum(ws.frees_bytes for ws in matching)
            else:
                # Check if non-weight candidate artifacts still sit on disk
                resolved_paths=[]
                for ref in candidate.artifacts:
                    try:
                        resolved=self.artifacts.resolve(ref)
                        if resolved.exists():resolved_paths.append(resolved)
                    except (OSError,ValueError,KeyError):
                        pass
                if not resolved_paths:
                    raise TaskActionError('training candidate is no longer on disk')
                attempts=set()
                for aid in artifact_ids:
                    attempts.update(census.records.get('artifact_attempts',{}).get(aid,()))
                protected_checks=[]
                if any(a in census.records.get('selected',()) for a in attempts):protected_checks.append('selected')
                if any(a in census.records.get('best',()) for a in attempts):protected_checks.append('best')
                if any(a in census.records.get('references',()) for a in attempts):protected_checks.append('reference')
                if any(a in census.records.get('unsettled',()) for a in attempts):protected_checks.append('unsettled_evaluation')
                if any(aid in census.records.get('unfinished_training',()) for aid in artifact_ids):protected_checks.append('unfinished_training')
                if any(aid in census.records.get('training_inputs',()) and aid not in census.records.get('training_outputs',()) for aid in artifact_ids):
                    protected_checks.append('training_input')
                if protected_checks:
                    raise TaskActionError('cannot abandon protected training candidate: '+', '.join(sorted(protected_checks)))
                paths_to_remove=resolved_paths
                freed_bytes=0
            for path in paths_to_remove:
                reason=_refuse_run_tree_removal(run_dir,path)
                if reason is not None:
                    raise TaskActionError('cannot abandon training candidate path safely: '+reason)
            started=time.monotonic()
            for path in paths_to_remove:
                _remove_run_tree_safely(path)
            took_s=round(time.monotonic()-started,3)
            removed_paths=[weight_sets._relative(p,run_dir) for p in paths_to_remove]
            all_evicted_artifacts=sorted(artifact_ids|set(weight_sets._artifact_ids(paths_to_remove)))
            abandoned_at=time.time()
            abandoned_doc={'schema_version':'multivac_rsi.training_abandoned.v1','job_id':job_id,
                           'abandoned':True,'abandoned_at':abandoned_at,'artifacts':all_evicted_artifacts}
            if (job_dir.is_symlink() or marker.is_symlink() or tmp_marker.is_symlink()
                    or getattr(marker,'is_junction',lambda:False)()
                    or getattr(tmp_marker,'is_junction',lambda:False)()):
                raise TaskActionError('abandoned marker must not be a symbolic link')
            tmp_marker.write_text(json.dumps(abandoned_doc,indent=2,allow_nan=False)+'\n',encoding='utf-8')
            tmp_marker.replace(marker)
            entry['abandoned']=True
            entry['abandoned_at']=abandoned_at
            eviction_path=run_dir/EVICTION_RECORD
            eviction_path.parent.mkdir(parents=True,exist_ok=True)
            with eviction_path.open('a',encoding='utf-8') as stream:
                stream.write(json.dumps({'schema_version':'multivac_rsi.weight_eviction.v1',
                                         'paths':removed_paths,'artifacts':all_evicted_artifacts,
                                         'frees_bytes':freed_bytes,'took_s':took_s,
                                         'reason':'abandoned','job_id':job_id},sort_keys=True)+'\n')
            self.journal.append('training_abandoned',job_id=job_id,artifacts=all_evicted_artifacts,
                                freed_bytes=freed_bytes,removed_paths=removed_paths,took_s=took_s,
                                research_owner='agent')
            remaining=weight_sets.census(run_dir).count
            return {'job_id':job_id,'abandoned':True,'freed_bytes':freed_bytes,
                    'removed_paths':removed_paths,'weight_sets_remaining':remaining}

    def call(self,operation,payload):
        if operation not in OPERATIONS:raise TaskActionError('unsupported training operation or fields')
        if operation=='evaluate':return self.evaluate(payload)
        if operation=='cancel':return self.cancel(payload)
        if operation=='abandon':return self.abandon(payload)
        if operation=='describe':
            if payload:raise TaskActionError('training describe does not accept fields')
            return self.describe()
        if operation=='submit':return self.submit(payload)
        if operation not in {'status','wait'} or set(payload)-{'job_id','timeout_s'}:
            raise TaskActionError('unsupported training operation or fields')
        with self._lock:
            entry=self._jobs.get(payload.get('job_id'))
            if entry is None:raise TaskActionError('training job is not registered')
            future=entry['future']
        if operation=='wait':
            timeout=payload.get('timeout_s',30)
            if type(timeout) not in (int,float) or not 0<timeout<=120:raise TaskActionError('training observation timeout must be between zero and 120 seconds')
            try:future.result(timeout=timeout)
            except FutureTimeout:
                with self._lock:return {**self._agent_view(entry),'observation_timed_out':True}
            except CancelledError:
                pass
        with self._lock:return self._agent_view(entry)

    def _disk_still_queued(self,identifier):
        folder=self.root/identifier
        if (folder/'terminal.json').exists():return False
        state_path=folder/'state.json'
        if not state_path.is_file():return False
        try:body=json.loads(state_path.read_text(encoding='utf-8'))
        except (OSError,ValueError):return False
        return isinstance(body,dict) and body.get('state')=='queued'

    def close(self):
        with self._lock:
            self._closed=True
            feedback=self._aborted_feedback()
            for entry in self._jobs.values():
                if entry.get('terminal_sha256') is not None or entry.get('state')!='queued':continue
                future=entry.get('future')
                if future is not None and future.cancel() and self._disk_still_queued(entry['id']):
                    self._finalize_terminal(entry,state='failed',failure_feedback=feedback)
        close_pool(self._pool)

    def candidate_for_job(self,identifier):
        """Trusted source resolver for completed, run-owned training outputs.

        A candidate whose bytes the weight retention budget gave up is refused
        *by that name*. The budget evicts a candidate a later round has
        superseded (multivac_rsi.weight_sets), and before this the resolver
        raised a bare FileNotFoundError on the path -- which is what a run
        asking for an old generation saw, with nothing saying the platform had
        removed it on purpose or which row recorded that.

        KeyError is the one a resume raises. ``ArtifactStore`` starts with an
        empty index, so a store built by a restored run has never resolved the
        id and says ``unknown artifact`` rather than opening the path; the
        named refusal reached only a store that had resolved it earlier in the
        same process, which is the case that needs it least. Measured on the
        first cut: a resumed run asking for a given-up candidate got a bare
        KeyError, which says less than the FileNotFoundError it replaced.
        """
        with self._lock:
            entry=self._jobs.get(identifier)
            if entry is None or entry['state']!='completed' or entry['candidate'] is None:
                raise TaskActionError('model source is not a completed owned training job')
            candidate=entry['candidate']
            for ref in candidate.artifacts:
                try:
                    self.artifacts.resolve(ref)
                except (OSError,ValueError,KeyError) as error:
                    raise self._gone(ref,error) from None
            return candidate

    def _gone(self,ref,error):
        """The refusal for a candidate artifact the store will not hand back.

        A ValueError is not "gone": ``resolve`` raises it when the digest or
        the size differs, or when the path escaped the store, which is what
        that check exists for. The eviction ledger does not excuse it -- the
        same reading ``operation_evidence._resolve_retained`` takes when a
        restore offers proof -- so a tampered candidate that happens to be
        named in the ledger is reported as a mismatch and not as a generation
        the budget recovered.
        """
        from multivac_rsi.storage import evicted_artifacts
        identifier=getattr(ref,'id',None) or (ref.get('id') if isinstance(ref,dict) else str(ref))
        if isinstance(error,ValueError):
            return TaskActionError('this training candidate does not match what was sealed for it: %s (%s)'
                                   %(identifier,type(error).__name__))
        row=evicted_artifacts(self.root.parent.parent).get(identifier) if self.root else {}
        if row:
            return TaskActionError(
                'this training candidate was given up by the run weight retention budget: %s is no '
                'longer on disk (%s, %d bytes freed). The budget keeps the newest candidate, the '
                'selected one, the current best and anything an evaluation or a deployment lease '
                'still holds; a run that needs more generations on disk at once declares a larger '
                'max_concurrent_weight_sets'%(identifier,', '.join(row.get('paths') or ()),
                                              int(row.get('frees_bytes') or 0)))
        return TaskActionError('this training candidate is no longer on disk: %s (%s)'
                               %(identifier,type(error).__name__))

    def recipe_provenance(self,job_id):
        """How a completed training job produced its artifact: library and recipe.

        Read by the self-iteration promotion record, so that a promoted adapter
        says which recipe trained it and which adapter it continued from, not
        only which recipe the configuration authorized.
        """
        with self._lock:
            entry=self._jobs.get(job_id)
            if entry is None or entry['state']!='completed':
                return None
            plan=entry['plan'];metadata=dict(plan.metadata)
            return {'training_job_id':entry['id'],'training_plan_sha256':plan.sha256,
                    'training_library':plan.adapter,
                    'training_recipe_sha256':metadata.get('recipe_sha256'),
                    'recipe_policy_sha256':metadata.get('recipe_policy_sha256'),
                    'adapter_input':metadata.get('adapter_input'),
                    'base_job_id':entry['parent'].id if entry.get('parent') else None}

    def _authorize_fork_inherited_artifact(self,provenance,digest,*,require_gpu):
        """Cryptographically verify a pre-fork training artifact along control/fork_lineage.json.

        Fail-closed: walks at most 16 non-symlink ancestors, verifies the artifact is
        bound to an attempt kept at or before each fork cutoff, validates the ancestor's
        manifest/state/terminal SHA-256 seals against the same base model and a permitted
        recipe policy, and enforces the released GPU training receipt when required.
        """
        from multivac_rsi.operation_evidence import _digest as _ev_digest
        from multivac_rsi import legacy_identifiers
        if provenance.get('source')!='training':
            raise ValueError('retained handoff is not a completed owned training candidate')
        job_id=provenance.get('job_id')
        cand_id=provenance.get('candidate_id')
        plan_sha=provenance.get('training_plan_sha256')
        if not all(isinstance(v,str) and v for v in (job_id,cand_id,plan_sha)):
            raise ValueError('retained handoff is not a completed owned training candidate')
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}',job_id):
            raise ValueError('retained handoff is not a completed owned training candidate')

        cur_dir=self.root.parent.parent
        # Require that this run's own broker_state keeps an attempt carrying this exact digest.
        broker_path=cur_dir/'heval'/'broker_state.json'
        if broker_path.is_symlink() or not broker_path.is_file():
            raise ValueError('retained handoff is not a completed owned training candidate')
        try:
            cur_broker=json.loads(broker_path.read_text(encoding='utf-8'))
        except (OSError,ValueError):
            raise ValueError('retained handoff is not a completed owned training candidate')
        kept_attempt_ids=set()
        for item in (cur_broker.get('history') or ()):
            if not isinstance(item,dict):continue
            cref=item.get('candidate_ref')
            art=cref.get('artifact') if isinstance(cref,dict) else None
            if isinstance(art,dict) and art.get('sha256')==digest and isinstance(item.get('attempt_id'),str):
                kept_attempt_ids.add(item['attempt_id'])
        if not kept_attempt_ids:
            raise ValueError('retained handoff is not a completed owned training candidate')

        visited={cur_dir.resolve()}
        probe_dir=cur_dir
        for _ in range(16):
            lineage_path=probe_dir/'control'/'fork_lineage.json'
            if lineage_path.is_symlink() or not lineage_path.is_file():
                break
            try:
                lineage=json.loads(lineage_path.read_text(encoding='utf-8'))
            except (OSError,ValueError):
                break
            parent_raw=lineage.get('parent_run_dir') if isinstance(lineage,dict) else None
            cutoff=lineage.get('forked_after_attempt') if isinstance(lineage,dict) else None
            if not isinstance(parent_raw,str) or not parent_raw.strip():
                break
            anc_dir=Path(parent_raw)
            if anc_dir.is_symlink() or not anc_dir.is_dir():
                break
            anc_resolved=anc_dir.resolve()
            if anc_resolved in visited:
                break
            visited.add(anc_resolved)

            # Restrict kept_attempt_ids to those strictly at or before this fork's cutoff in anc_dir.
            anc_broker_path=anc_dir/'heval'/'broker_state.json'
            if anc_broker_path.is_symlink() or not anc_broker_path.is_file():
                break
            try:
                anc_broker=json.loads(anc_broker_path.read_text(encoding='utf-8'))
            except (OSError,ValueError):
                break
            anc_prefix_ids=set()
            cutoff_seen=False
            for item in (anc_broker.get('history') or ()):
                if not isinstance(item,dict):continue
                aid=item.get('attempt_id')
                if isinstance(aid,str):
                    anc_prefix_ids.add(aid)
                    if aid==cutoff:
                        cutoff_seen=True
                        break
            if not cutoff_seen:
                break
            kept_attempt_ids=kept_attempt_ids&anc_prefix_ids
            if not kept_attempt_ids:
                break

            job_dir=anc_dir/'control'/'training'/job_id
            if not job_dir.is_symlink() and job_dir.is_dir():
                # Verify handoff in ancestor binds one of kept_attempt_ids to this job & digest.
                handoff_ok=False
                for aid in sorted(kept_attempt_ids):
                    hm_path=anc_dir/'control'/'training_handoffs'/aid/'manifest.json'
                    if hm_path.is_symlink() or not hm_path.is_file():
                        continue
                    try:
                        hm_env=json.loads(hm_path.read_text(encoding='utf-8'))
                        hm_body=hm_env.get('manifest')
                        hm_sha=hm_env.get('manifest_sha256')
                        if (not isinstance(hm_body,dict) or not isinstance(hm_sha,str)
                                or _ev_digest(hm_body)!=hm_sha):
                            continue
                        h_payload=hm_body.get('payload') or {}
                        h_prov=h_payload.get('provenance') or {}
                        if (h_payload.get('artifact_sha256')==digest
                                and h_prov.get('source')=='training'
                                and h_prov.get('job_id')==job_id
                                and h_prov.get('candidate_id')==cand_id
                                and h_prov.get('training_plan_sha256')==plan_sha):
                            handoff_ok=True
                            break
                    except (OSError,ValueError):
                        continue
                if not handoff_ok:
                    raise ValueError('retained handoff is not a completed owned training candidate')

                mf_path=job_dir/'manifest.json'
                st_path=job_dir/'state.json'
                tm_path=job_dir/'terminal.json'
                if any(p.is_symlink() or not p.is_file() for p in (mf_path,st_path,tm_path)):
                    raise ValueError('retained handoff is not a completed owned training candidate')
                try:
                    mf_env=json.loads(mf_path.read_text(encoding='utf-8'))
                    state=json.loads(st_path.read_text(encoding='utf-8'))
                    tm_env=json.loads(tm_path.read_text(encoding='utf-8'))
                except (OSError,ValueError):
                    raise ValueError('retained handoff is not a completed owned training candidate')

                mf_body=mf_env.get('manifest') if isinstance(mf_env,dict) else None
                mf_sha=mf_env.get('manifest_sha256') if isinstance(mf_env,dict) else None
                tm_body=tm_env.get('terminal') if isinstance(tm_env,dict) else None
                tm_sha=tm_env.get('terminal_sha256') if isinstance(tm_env,dict) else None
                if (not isinstance(mf_body,dict) or not isinstance(mf_sha,str) or _ev_digest(mf_body)!=mf_sha
                        or legacy_identifiers.current(mf_body.get('schema_version'))!='multivac_rsi.operation_manifest.v1'
                        or mf_body.get('kind')!='training' or mf_body.get('request_id')!=job_id):
                    raise ValueError('retained handoff is not a completed owned training candidate')
                if (not isinstance(tm_body,dict) or not isinstance(tm_sha,str) or _ev_digest(tm_body)!=tm_sha
                        or legacy_identifiers.current(tm_body.get('schema_version'))!='multivac_rsi.operation_terminal.v1'
                        or tm_body.get('kind')!='training' or tm_body.get('request_id')!=job_id
                        or tm_body.get('manifest_sha256')!=mf_sha):
                    raise ValueError('retained handoff is not a completed owned training candidate')
                result=tm_body.get('result')
                if (not isinstance(state,dict) or not isinstance(result,dict)
                        or state.get('state')!='completed' or result.get('state')!='completed'
                        or state.get('job_id')!=job_id or result.get('job_id')!=job_id
                        or state.get('manifest_sha256')!=mf_sha or result.get('manifest_sha256')!=mf_sha
                        or state.get('terminal_sha256')!=tm_sha
                        or result!={k:v for k,v in state.items() if k!='terminal_sha256'}):
                    raise ValueError('retained handoff is not a completed owned training candidate')
                # Verify same base model and permitted adapter/recipe policy.
                inputs=mf_body.get('inputs') or {}
                plan_model=inputs.get('plan.model') if isinstance(inputs,dict) else None
                if not isinstance(plan_model,dict) or plan_model.get('sha256')!=self.model.sha256:
                    raise ValueError('retained handoff is not a completed owned training candidate')
                plan_doc=(mf_body.get('payload') or {}).get('plan')
                if not isinstance(plan_doc,dict):
                    raise ValueError('retained handoff is not a completed owned training candidate')
                plan_adapter=plan_doc.get('adapter')
                plan_meta=plan_doc.get('metadata') if isinstance(plan_doc.get('metadata'),dict) else {}
                expected_policy=self.policies.get(plan_adapter,self.policy if plan_adapter==self.adapter.capabilities().name else None)
                if (_ev_digest(plan_doc)!=plan_sha or state.get('plan_sha256')!=plan_sha
                        or expected_policy is None or plan_meta.get('recipe_policy_sha256')!=expected_policy.sha256
                        or plan_adapter not in self.adapters):
                    raise ValueError('retained handoff is not a completed owned training candidate')
                cand_doc=result.get('candidate')
                outputs=tm_body.get('outputs')
                if (not isinstance(cand_doc,dict) or cand_doc.get('id')!=cand_id
                        or not isinstance(outputs,list) or len(outputs)!=1
                        or outputs[0].get('sha256')!=digest
                        or cand_doc.get('artifacts')!=outputs):
                    raise ValueError('retained handoff is not a completed owned training candidate')
                receipts=result.get('resource_receipts') or []
                if require_gpu and not any(isinstance(r,dict) and r.get('role')=='train' and r.get('gpu_count',0)>0
                                           and r.get('final_state')=='RELEASED' for r in receipts):
                    raise TaskActionError('training artifact has no released GPU training receipt')
                return {'job_id':job_id,'candidate_id':cand_id,
                        'training_plan_sha256':plan_sha,'artifact_sha256':digest,
                        'terminal_sha256':tm_sha}

            probe_dir=anc_dir

        raise ValueError('retained handoff is not a completed owned training candidate')

    def authorize_artifact(self,provenance,path,*,require_gpu=False):
        """Host-only validation of a frozen copy against a completed owned job.

        Provenance must come from a trusted artifact handoff, not candidate files.
        Optional resource requirements belong to the task configuration.
        """
        from multivac_rsi.artifacts import path_identity
        if type(require_gpu) is not bool:raise ValueError('require_gpu must be boolean')
        if not isinstance(provenance,dict):raise TaskActionError('training artifact provenance is missing')
        digest=path_identity(Path(path))['sha256']
        with self._lock:
            if provenance.get('job_id') not in self._jobs:
                return self._authorize_fork_inherited_artifact(provenance,digest,require_gpu=require_gpu)
            self.validate_handoff_source({'provenance':provenance,'artifact_sha256':digest},self._jobs)
            entry=self._jobs[provenance['job_id']]
            if entry['state']!='completed' or not entry.get('terminal_sha256'):
                raise TaskActionError('training artifact has no completed terminal evidence')
            self.artifacts.resolve(entry['candidate'].artifacts[0])
            receipts=entry.get('resource_receipts',[])
            if require_gpu and not any(r.get('role')=='train' and r.get('gpu_count',0)>0
                                      and r.get('final_state')=='RELEASED' for r in receipts):
                raise TaskActionError('training artifact has no released GPU training receipt')
            return {'job_id':entry['id'],'candidate_id':entry['candidate'].id,
                    'training_plan_sha256':entry['plan'].sha256,'artifact_sha256':digest,
                    'terminal_sha256':entry['terminal_sha256']}
