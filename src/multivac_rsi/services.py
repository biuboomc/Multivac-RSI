"""Typed services the agent calls instead of touching compute directly:
``TrainService`` ([10]), ``InferService`` ([11]), ``EnvService`` ([14b]),
plus ``ArtifactClient`` (the agent-visible face of the artifact store).

All three services are thin, deliberately boring wrappers over
``ComputeClient``: they fix the lease role, the in-unit layout
(``/job/...``), and the artifact hand-off, so that the same agent code runs
unchanged on any backend.
"""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from multivac_rsi._util import subst_argv
from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.candidate import ArtifactRef, Candidate, CandidateKind
from multivac_rsi.compute.client import ComputeClient
from multivac_rsi.compute.lease import ExecResult, LeaseReceipt, LeaseSpec, Role
from multivac_rsi.spec import ComputeMode, TaskSpec


class ArtifactClient:
    """Agent-visible. Can create refs from its own content and read back refs it holds.
    Cannot resolve refs to host paths."""

    def __init__(self, store: ArtifactStore, workspace: Path | None = None):
        self._s = store
        self._ws = workspace

    def add_text(self, text: str, name: str) -> ArtifactRef:
        return self._s.add_text(text, name)

    def add_bytes(self, data: bytes, name: str) -> ArtifactRef:
        return self._s.add_bytes(data, name)

    def add_json(self, obj, name: str) -> ArtifactRef:
        return self._s.add_text(json.dumps(obj, ensure_ascii=False, indent=None), name)

    def add_path(self, path: str | Path, name: str | None = None) -> ArtifactRef:
        """Path must be inside the agent workspace (if one is configured)."""
        p = Path(path)
        if self._ws is not None:
            p = (self._ws / p).resolve() if not p.is_absolute() else p.resolve()
            if self._ws.resolve() not in p.parents and p != self._ws.resolve():
                raise PermissionError(f"{path} is outside the agent workspace")
        return self._s.add_path(p, name)

    def read_text(self, ref: ArtifactRef) -> str:
        return self._s.read_text(ref)

    def read_bytes(self, ref: ArtifactRef) -> bytes:
        return self._s.resolve(ref).read_bytes()

    def read_json(self, ref: ArtifactRef):
        return json.loads(self._s.read_text(ref))


def _compute_get_sealed(compute, lease, path):
    """Pull a training output as a sealed run-local snapshot when supported."""
    get_fn = compute.get
    try:
        params = inspect.signature(get_fn).parameters.values()
    except (TypeError, ValueError):
        params = ()
    accepts_sealed = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params) or (
        any(p.name == "share" and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY) for p in params)
        and any(p.name == "seal" and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY) for p in params)
    )
    if accepts_sealed:
        return get_fn(lease, path, share=False, seal=True)
    return get_fn(lease, path)


@dataclass(frozen=True)
class TrainResult:
    candidate: Candidate | None   # None if training failed
    exec: ExecResult
    receipt: LeaseReceipt | None
    log_tail: str
    #: What the plan's sequence-length filter recorded in the unit, when the
    #: plan declared one: how many samples did not fit the trainer's sequence
    #: length and were dropped rather than truncated. ``None`` when no filter
    #: ran, which is every adapter that does not declare one.
    data_filter: Mapping[str,object] | None = None

    @property
    def ok(self) -> bool:
        return self.candidate is not None


class TrainService:
    """Compute-mode aware:

    * FIXED_RECIPE: ``train(data, base_ref, config)`` runs the Task Spec recipe.
      ``submit_job`` is refused.
    * JOB / INTERACTIVE_WORKER: ``submit_job(script, data, base_ref, ...)`` runs
      the agent's own script; ``train`` still works if a recipe is configured.
    """

    def __init__(self, compute: ComputeClient, artifacts: ArtifactStore, task: TaskSpec):
        self._compute = compute
        self._artifacts = artifacts
        self._task = task
        from multivac_rsi.service_execution import ServiceExecutionPolicy
        self._execution=ServiceExecutionPolicy.from_task(task,'train')
        self._execution_observer=None
        self._collection_observer=None
        self._plan_preparation=None

    def with_plan_preparation(self,preparation):
        """Trusted environment setup after frozen inputs, before execution."""
        from copy import copy
        if not callable(preparation):raise TypeError('plan preparation must be callable')
        service=copy(self);service._plan_preparation=preparation;return service

    def with_execution_policy(self,policy):
        """Trusted assembly override, without mutating the task authority."""
        from copy import copy
        from multivac_rsi.service_execution import ServiceExecutionPolicy
        if not isinstance(policy,ServiceExecutionPolicy):raise TypeError('typed service execution policy required')
        service=copy(self);service._execution=policy;return service

    def with_execution_observer(self,observer):
        """Retain private command diagnostics before collection and release."""
        from copy import copy
        if not callable(observer):raise TypeError('execution observer must be callable')
        service=copy(self);service._execution_observer=observer;return service

    def with_collection_observer(self,observer):
        """Trusted output checkpoint after collection, before resource release."""
        from copy import copy
        if not callable(observer):raise TypeError('collection observer must be callable')
        service=copy(self);service._collection_observer=observer;return service

    @property
    def mode(self) -> ComputeMode:
        return self._task.compute_mode

    def for_restored_compute(self,compute):
        from copy import copy
        service=copy(self);service._compute=compute;return service

    #: The sequence-length filter note of the last plan this service ran, or
    #: None. ``with_receipt_capture`` copies the service per request, so this
    #: belongs to one job. It is here because the note is evidence about the
    #: Agent's data that is fetched before anything downstream can fail, while
    #: the only path that carried it was the returned ``TrainResult``: an
    #: adapter validates that result and may raise *after* the service returned
    #: (adapter.validate_result over a checkpoint that is not there), and
    #: the count went with the discarded result. A failed job whose dataset was
    #: largely dropped is the case the count explains best.
    _last_data_filter=None
    _last_collected_artifacts=()

    @property
    def last_data_filter(self):
        """What this service's last run measured, for a job that did not return one."""
        return self._last_data_filter

    @property
    def last_collected_artifacts(self):
        """Output artifacts sealed during the last run/collect, for cleanup if validation rejects them."""
        return self._last_collected_artifacts

    def with_receipt_capture(self):
        """Create an isolated recorder for one training request."""
        from multivac_rsi.service_receipts import ReceiptCapture
        from copy import copy
        capture=ReceiptCapture(self._compute)
        service=copy(self);service._compute=capture.compute
        return service,capture

    def run_plan(self, plan, *, parent: Candidate | None = None) -> TrainResult:
        """Execute a frozen library plan; this method never chooses a recipe."""
        from multivac_rsi.training import TrainingPlan, TRAINING_BOOTSTRAP
        import hashlib
        if not isinstance(plan,TrainingPlan):raise TypeError('training requires a typed TrainingPlan')
        if plan.executor_sha256!=hashlib.sha256(TRAINING_BOOTSTRAP.encode()).hexdigest():
            raise ValueError('training executor differs from the frozen plan')
        self._last_collected_artifacts=()
        if self.mode==ComputeMode.FIXED_RECIPE:
            raise PermissionError('fixed_recipe does not accept arbitrary library plans')
        # Resolve all inputs before allocation; identities are checked by the
        # artifact store again on transfer and by the worker around execution.
        for ref in plan.input_refs().values():self._artifacts.resolve(ref)
        self._execution.preflight(self._compute)
        request=self._artifacts.add_text(json.dumps(plan.to_dict(),ensure_ascii=False,allow_nan=False),'training_request.json')
        lease=self._compute.request(plan.lease)
        candidate=None
        try:
            self._execution.wait_ready(self._compute,lease,plan.lease.timeout_s)
            root='/job/training'
            for name,ref in plan.input_refs().items():self._compute.put(lease,ref,plan.input_path(name))
            self._compute.put(lease,request,root+'/request.json')
            if self._plan_preparation is not None:self._plan_preparation(plan=plan,lease=lease,compute=self._compute)
            result=self._execution.execute(self._compute,lease,[plan.python,'-c',TRAINING_BOOTSTRAP,root+'/request.json'],
                                      timeout_s=plan.lease.timeout_s,env=dict(plan.env))
            data_filter=self._length_filter_note(plan,lease)
            self._last_data_filter=data_filter
            if self._execution_observer is not None:self._execution_observer(plan=plan,lease=lease,result=result)
            candidate=self._collect_plan_output(plan,lease,result,parent)
            if self._collection_observer is not None:
                self._collection_observer(plan=plan,lease=lease,result=result,candidate=candidate)
            tail=self._log_tail(lease)
        finally:
            receipt=self._compute.release(lease)
        return TrainResult(candidate,result,receipt,tail,data_filter)

    def _log_tail(self,lease,*,lines=40):
        """The unit last log lines, or one line saying why they are missing.

        Never raises. The tail is evidence attached to a result, and the result
        is worth more than its tail: the two reasons a training command fails
        most often -- the unit went away, the connection to it broke -- are
        exactly the reasons reading its log fails too, so letting that second
        failure out replaced the real cause with it.

        Measured 2026-11-23: a 45-second cut of the controller connection
        during a sync training command ended as ``BackendError: unit handle
        ... does not exist`` raised from here, out of ``run_plan``, with no
        ``TrainResult`` produced at all and nothing in the receipt naming the
        connection. What a caller needs is the command result it already has;
        what it needs about the tail is that there is none, and why.
        """
        try:return chr(10).join(list(self._compute.logs(lease))[-lines:])
        except Exception as error:
            return 'log tail unavailable, because '+type(error).__name__+': '+str(error)[:400]

    def _length_filter_note(self,plan,lease):
        """What the plan's sequence-length filter recorded, or None.

        Fetched whether or not the training command succeeded, because the case
        the count explains best is the job that stopped early because too much
        of the dataset did not fit. It is evidence about the Agent's data and
        never decides the job, so a note that cannot be read leaves the receipt
        without it rather than failing a run that trained.
        """
        if not getattr(plan,'length_filter',None):return None
        from multivac_rsi.training import _FILTER_NOTE
        try:
            body=json.loads(self._artifacts.resolve(self._compute.get(lease,_FILTER_NOTE)).read_text(encoding='utf-8'))
        except Exception as error:
            # Not silence: the plan declared a filter, so a receipt without the
            # count is a receipt that cannot say whether the data was measured.
            # It still does not fail a job that trained -- the note is evidence
            # about the data, not the thing that decides the job -- so the
            # failure goes where the count would have been.
            return {'unreadable':type(error).__name__+': '+str(error)[:200],
                    'note_path':_FILTER_NOTE}
        if not isinstance(body,Mapping):
            return {'unreadable':'the filter note is not an object','note_path':_FILTER_NOTE}
        return body

    def _collect_plan_output(self,plan,lease,result,parent):
        if not result.ok:return None
        output_path=plan.output_artifact_path
        try:output=_compute_get_sealed(self._compute,lease,output_path)
        except FileNotFoundError:return None
        self._last_collected_artifacts=(output,)
        path=self._artifacts.resolve(output)
        if plan.output_type=='directory':
            if not output.is_dir or not any(p.is_file() for p in path.rglob('*')):
                raise ValueError('training output must be a nonempty directory')
        elif output.is_dir or not path.is_file() or path.stat().st_size==0:
            raise ValueError('training output must be a nonempty file')
        return Candidate.new(CandidateKind.WEIGHTS,[output],parent_ids=(parent.id,) if parent else (),
            base_ref=plan.inputs['model'].sha256 if 'model' in plan.inputs else None,
            meta={'training_plan_sha256':plan.sha256,'adapter':plan.adapter,'algorithm':plan.algorithm})

    def collect_plan(self,plan,lease,request_id,*,parent=None):
        """Trusted resumed service: collect original execution and release once."""
        from multivac_rsi.training import TrainingPlan
        if not isinstance(plan,TrainingPlan):raise TypeError('training collection requires a typed plan')
        self._last_collected_artifacts=()
        self._execution.preflight(self._compute)
        from multivac_rsi.service_execution import ServiceExecutionFailed,ServiceExecutionCancelled
        try:result=self._execution.collect(self._compute,lease,request_id)
        except (ServiceExecutionFailed,ServiceExecutionCancelled):
            self._compute.release(lease)
            raise
        # Query/observation failures above retain the lease. Only observed
        # command results enter artifact collection and final release.
        try:
            # Before collection, not after: the unit is still there either way,
            # and fetching it after meant a collection that found no checkpoint
            # took the count with it.
            data_filter=self._length_filter_note(plan,lease)
            self._last_data_filter=data_filter
            if self._execution_observer is not None:self._execution_observer(plan=plan,lease=lease,result=result)
            candidate=self._collect_plan_output(plan,lease,result,parent)
            if self._collection_observer is not None:
                self._collection_observer(plan=plan,lease=lease,result=result,candidate=candidate)
            tail=self._log_tail(lease)
        finally:receipt=self._compute.release(lease)
        # The collected path carries it too: a resumed job's receipt said
        # nothing about how much of the dataset did not fit, because this
        # computed the note and returned without it.
        return TrainResult(candidate,result,receipt,tail,data_filter)

    def train(self, data: ArtifactRef, base_ref: str, config: Mapping | None = None, *,
              gpu: int | None = None, timeout_s: int = 3600, parent: Candidate | None = None,
              image: str | None = None) -> TrainResult:
        if not self._task.fixed_recipe_cmd:
            raise ValueError("Task Spec has no fixed_recipe_cmd; use submit_job (if compute_mode allows)")
        argv_t = list(self._task.fixed_recipe_cmd)
        return self._run(argv_t, data=data, base_ref=base_ref, config=config, script=None, gpu=gpu,
                         timeout_s=timeout_s, parent=parent, image=image)

    def submit_job(self, script: ArtifactRef, data: ArtifactRef | None, base_ref: str, *,
                   args: Sequence[str] = (), gpu: int | None = None, timeout_s: int = 3600,
                   parent: Candidate | None = None, image: str | None = None,
                   mem_gb: int | None = None, cpu: float | None = None) -> TrainResult:
        if self._task.compute_mode == ComputeMode.FIXED_RECIPE:
            raise PermissionError("compute_mode=fixed_recipe: agent may not submit its own training script")
        argv_t = ["python", "{script}", "--data", "{data}", "--base", "{base}", "--out", "{out}", *args]
        return self._run(argv_t, data=data, base_ref=base_ref, config=None, script=script, gpu=gpu,
                         timeout_s=timeout_s, parent=parent, image=image, mem_gb=mem_gb, cpu=cpu)

    def _run(self, argv_t: list[str], *, data: ArtifactRef | None, base_ref: str, config: Mapping | None,
             script: ArtifactRef | None, gpu: int | None, timeout_s: int, parent: Candidate | None,
             image: str | None, mem_gb: int | None = None, cpu: float | None = None) -> TrainResult:
        gpu = self._task.roles[Role.TRAIN].max_gpu if gpu is None else gpu
        spec = LeaseSpec(role=Role.TRAIN, image=image or self._task.default_image, timeout_s=timeout_s + 120,
                         gpu=gpu, label="train",
                         mem_gb=int(mem_gb) if mem_gb is not None else 8,
                         cpu=float(cpu) if cpu is not None else 2.0)
        subst = {"data": "/job/data/" + (data.name if data else ""), "base": base_ref, "out": "/job/out",
                 "config": "/job/config.json", "script": "/job/train.py"}
        receipt = None
        cand: Candidate | None = None
        res = ExecResult(exit_code=-1, stdout="", stderr="lease never became READY", duration_s=0.0)
        tail = ""
        self._execution.preflight(self._compute)
        lid = self._compute.request(spec)
        try:
            self._execution.wait_ready(self._compute,lid,timeout_s)
            if data is not None:
                self._compute.put(lid, data, subst["data"])
            if script is not None:
                self._compute.put(lid, script, subst["script"])
            if config is not None:
                self._compute.put(lid, self._artifacts.add_text(json.dumps(dict(config)), "config.json"), subst["config"])
            argv = subst_argv(argv_t, subst)
            res = self._execution.execute(self._compute,lid,argv,timeout_s=timeout_s)
            if res.ok:
                try:
                    out = _compute_get_sealed(self._compute, lid, subst["out"])
                    cand = Candidate.new(CandidateKind.WEIGHTS, [out], parent_ids=(parent.id,) if parent else (),
                                         base_ref=base_ref, description=f"trained from {base_ref}",
                                         meta={"config": dict(config) if config else None, "data": data.sha256 if data else None,
                                               "script": script.sha256 if script else None})
                except FileNotFoundError:
                    pass
            tail = self._log_tail(lid)
        finally:
            receipt = self._compute.release(lid)
        return TrainResult(candidate=cand, exec=res, receipt=receipt, log_tail=tail)


@dataclass(frozen=True)
class InferResult:
    outputs: ArtifactRef | None
    exec: ExecResult
    receipt: LeaseReceipt | None

    @property
    def ok(self) -> bool:
        return self.outputs is not None


class InferService:
    """Run a candidate on a set of items. The runner is either the agent's script or the
    Task Spec default (``extra["infer_cmd"]`` template with {candidate} {items} {out})."""

    def __init__(self, compute: ComputeClient, task: TaskSpec):
        self._compute = compute
        self._task = task
        from multivac_rsi.service_execution import ServiceExecutionPolicy
        self._execution=ServiceExecutionPolicy.from_task(task,'infer')

    def with_receipt_capture(self):
        """Create an isolated recorder for one operation, including failed runs."""
        from multivac_rsi.service_receipts import ReceiptCapture
        from copy import copy
        capture=ReceiptCapture(self._compute)
        service=copy(self);service._compute=capture.compute
        return service,capture

    def for_restored_compute(self,compute):
        from copy import copy
        service=copy(self);service._compute=compute;return service

    def collect(self,lease,request_id):
        """Read original batch output without reconstructing or sending a command."""
        self._execution.preflight(self._compute)
        from multivac_rsi.service_execution import ServiceExecutionFailed,ServiceExecutionCancelled
        try:result=self._execution.collect(self._compute,lease,request_id)
        except (ServiceExecutionFailed,ServiceExecutionCancelled):
            self._compute.release(lease)
            raise
        output=None
        try:
            if result.ok:
                try:output=self._compute.get(lease,'/job/out')
                except FileNotFoundError:pass
        finally:receipt=self._compute.release(lease)
        return InferResult(output,result,receipt)

    def run(self, candidate: Candidate, items: ArtifactRef, *, runner: ArtifactRef | None = None,
            gpu: int = 0, timeout_s: int = 1800, image: str | None = None,
            cpu: float = 2.0, mem_gb: int = 8, disk_gb: int = 20,
            python: str = 'python', env: Mapping[str,str] | None = None,
            gpu_mem_gb: int | None = None) -> InferResult:
        tmpl = self._task.extra.get("infer_cmd")
        if runner is None and not tmpl:
            raise ValueError("no runner given and Task Spec has no default infer_cmd")
        spec = LeaseSpec(role=Role.INFER, image=image or self._task.default_image, timeout_s=timeout_s + 120,
                         gpu=gpu,gpu_mem_gb=gpu_mem_gb,cpu=cpu,mem_gb=mem_gb,disk_gb=disk_gb,label=f"infer:{candidate.id}")
        subst = {"items": f"/job/items/{items.name}", "out": "/job/out", "runner": "/job/runner.py",
                 "candidate": "/job/candidate" if len(candidate.artifacts) > 1 else f"/job/candidate/{candidate.artifacts[0].name}"}
        out: ArtifactRef | None = None
        res = ExecResult(exit_code=-1, stdout="", stderr="lease never became READY", duration_s=0.0)
        self._execution.preflight(self._compute)
        lid = self._compute.request(spec)
        try:
            self._execution.wait_ready(self._compute,lid,timeout_s)
            self._compute.put(lid, items, subst["items"])
            for a in candidate.artifacts:
                self._compute.put(lid, a, f"/job/candidate/{a.name}")
            if runner is not None:
                self._compute.put(lid, runner, subst["runner"])
                argv_t = [python, "{runner}", "--candidate", "{candidate}", "--items", "{items}", "--out", "{out}"]
            else:
                argv_t = list(tmpl)
            res = self._execution.execute(self._compute,lid,subst_argv(argv_t,subst),timeout_s=timeout_s,env=env)
            if res.ok:
                try:
                    out = self._compute.get(lid, subst["out"])
                except FileNotFoundError:
                    pass
        finally:
            receipt = self._compute.release(lid)
        return InferResult(outputs=out, exec=res, receipt=receipt)


@dataclass(frozen=True)
class EnvResult:
    exec: ExecResult
    outputs: ArtifactRef | None
    receipt: LeaseReceipt | None

    @property
    def ok(self) -> bool:
        return self.exec.ok


class EnvService:
    """Sandbox for agent-generated tasks / environments ([14b]). CPU only, no network.
    ``code`` may be source text (wrapped into an artifact) or an existing ref."""

    def __init__(self, compute: ComputeClient, artifacts: ArtifactStore, task: TaskSpec):
        self._compute = compute
        self._artifacts = artifacts
        self._task = task

    def exec(self, code: ArtifactRef | str, *, inputs: ArtifactRef | None = None, args: Sequence[str] = (),
             timeout_s: int = 300, cpu: float = 1.0, mem_gb: int = 2, image: str | None = None,
             collect: str | None = "/job/out") -> EnvResult:
        code_ref = code if isinstance(code, ArtifactRef) else self._artifacts.add_text(code, "task.py")
        spec = LeaseSpec(role=Role.ENV, image=image or self._task.default_image, timeout_s=timeout_s + 60,
                         cpu=cpu, mem_gb=mem_gb, disk_gb=1, label="env")
        out: ArtifactRef | None = None
        res = ExecResult(exit_code=-1, stdout="", stderr="lease never became READY", duration_s=0.0)
        lid = self._compute.request(spec)
        try:
            if self._compute.wait(lid, "READY", timeout_s).terminal:
                raise RuntimeError(f"env lease {lid} ended before READY")
            self._compute.put(lid, code_ref, f"/job/code/{code_ref.name}")
            argv = ["python", f"/job/code/{code_ref.name}", *args]
            if inputs is not None:
                self._compute.put(lid, inputs, f"/job/inputs/{inputs.name}")
                argv += ["--inputs", f"/job/inputs/{inputs.name}"]
            if collect:
                argv += ["--out", collect]
            res = self._compute.exec(lid, argv, timeout_s=timeout_s)
            if collect and res.ok:
                try:
                    out = self._compute.get(lid, collect)
                except FileNotFoundError:
                    pass
        finally:
            receipt = self._compute.release(lid)
        return EnvResult(exec=res, outputs=out, receipt=receipt)
