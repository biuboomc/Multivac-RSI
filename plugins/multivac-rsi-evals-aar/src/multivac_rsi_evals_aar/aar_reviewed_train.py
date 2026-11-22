"""Host execution of an Agent-authored method after frozen AAR review.

Only ReviewedMethodAction calls this executor. The Agent cannot request raw
TRAIN or alter the reviewed closure after approval. The worker is offline and
receives no evaluator inputs or judge credential.
"""
from __future__ import annotations

from dataclasses import dataclass,asdict,replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid
from collections.abc import Mapping

from multivac_rsi.candidate import ArtifactRef,Candidate
from multivac_rsi.compute.backend import NetworkMode
from multivac_rsi.compute.lease import Role,LeaseRejected
from multivac_rsi.config_snapshot import freeze_json,thaw_json
from multivac_rsi.service_execution import ServiceExecutionPolicy
from multivac_rsi.services import TrainService,TrainResult
from multivac_rsi.compute.lease import ExecResult
from multivac_rsi.training_runtime import training_adapter_from_config
from multivac_rsi.operation_evidence import OperationEvidence
from multivac_rsi.operation_record import OperationRecord
from multivac_rsi.training import TrainingPlan
from multivac_rsi.task_actions import TaskActionFailure,TaskActionPreExecutionError,TaskActionExecutionError
from multivac_rsi_evals_aar.aar_evaluation import validate_weights


@dataclass(frozen=True)
class AarReviewedTrainSpec:
    base_model: Path
    adapter_config: Mapping[str,object]
    execution: Mapping[str,object]
    # The frozen protocol's base-model architecture; trained outputs must keep it.
    architecture: Mapping[str,object]
    # 'private' keeps worker output Host-only; 'agent' also mirrors it into
    # the Agent workspace so the researcher can debug its own method.
    execution_logs: str = 'private'

    def __post_init__(self):
        if self.execution_logs not in {'private','agent'}:
            raise ValueError("AAR execution_logs must be 'private' or 'agent'")
        adapter=training_adapter_from_config(self.adapter_config)
        if '@sha256:' not in adapter.lease.image or not adapter.python.startswith('/'):
            raise ValueError('AAR reviewed TRAIN requires a pinned image and Python path')
        contract=adapter.capabilities().input_contract
        if type(adapter.lease.gpu) is not int or adapter.lease.gpu!=1 or contract.get('data',{}).get('entrypoint')!='run.py':
            raise ValueError('AAR reviewed TRAIN requires one GPU and the reviewed run.py entrypoint')
        if not isinstance(self.execution,Mapping):raise ValueError('AAR TRAIN execution policy must be configured')
        policy=ServiceExecutionPolicy(**dict(self.execution))
        if policy.ready_timeout_s is None:raise ValueError('AAR TRAIN readiness deadline must be explicit')
        object.__setattr__(self,'adapter_config',freeze_json(self.adapter_config))
        object.__setattr__(self,'execution',freeze_json(self.execution))
        if not isinstance(self.architecture,Mapping) or set(self.architecture)!={'architectures','model_type'}:
            raise ValueError('AAR TRAIN requires the frozen base-model architecture')
        object.__setattr__(self,'architecture',freeze_json(self.architecture))


class AarReviewedTrainer:
    """ReviewedMethodAction executor returning one stored full-model artifact."""

    def __init__(self, host, spec: AarReviewedTrainSpec, *, agent_mount_root: Path):
        self.host, self.spec = host, spec
        self.agent_mount_root = Path(agent_mount_root).resolve(strict=True)
        self.adapter=training_adapter_from_config(spec.adapter_config)
        self.base=host.artifacts.add_path(spec.base_model)
        self.architecture=thaw_json(spec.architecture)
        self.journal=host.trajectory_journal()

    def _operation_evidence(self,*,restore=False):
        root=self.host.run_dir/'control/reviewed_training_operations'
        if restore:
            if root.is_symlink() or not root.is_dir():raise ValueError('retained reviewed operations are missing or linked')
        else:root.mkdir(mode=0o700,parents=True,exist_ok=True)
        return OperationEvidence(kind='reviewed_training_execution',root=root,
            authority={'run_authority_sha256':self.host.authority.fingerprint,
                'adapter_config':thaw_json(self.spec.adapter_config),'execution':thaw_json(self.spec.execution)})

    def restore_execution(self,closure,binding,protocol):
        """Collect exactly the original approved execution; never request/train."""
        host=self.host
        if not host.resumed:raise ValueError('reviewed execution recovery requires a resumed Host')
        if ServiceExecutionPolicy(**thaw_json(self.spec.execution)).mode!='tracked':
            raise ValueError('reviewed execution recovery requires tracked execution')
        if host.task.roles[Role.TRAIN].network is not NetworkMode.NONE:
            raise ValueError('AAR reviewed TRAIN must have no external network')
        if host.artifacts.resolve(binding.closure).resolve()!=Path(closure).resolve():
            raise ValueError('AAR execution closure differs from reviewed binding')
        evidence=self._operation_evidence(restore=True)
        matches=[]
        for identifier,state in evidence.state_inventory().items():
            manifest=evidence.load(identifier,expected_sha256=state['manifest_sha256'],artifacts=host.artifacts)
            payload=manifest['payload']
            if payload.get('method_id')==binding.method_id and payload.get('review_binding_sha256')==binding.sha256:
                matches.append((identifier,state,manifest))
        if len(matches)!=1:raise ValueError('reviewed execution requires one unambiguous original operation')
        identifier,state,manifest=matches[0]
        payload=manifest['payload'];plan=TrainingPlan.from_dict(payload['plan'])
        self.adapter.validate_plan(plan,artifacts=host.artifacts)
        self.adapter.validate_authorized_recipe(plan,{},artifacts=host.artifacts)
        if (manifest['binding_sha256']!=plan.sha256 or payload.get('closure_sha256')!=binding.closure.sha256
            or (plan.inputs['model'].sha256,plan.inputs['model'].size_bytes,plan.inputs['model'].is_dir)
               !=(self.base.sha256,self.base.size_bytes,self.base.is_dir) or plan.inputs['data']!=binding.closure
            or manifest['inputs']!={name:asdict(ref) for name,ref in plan.input_refs().items()}):
            raise ValueError('reviewed original plan differs from frozen approval or base')
        if state['state']=='completed':
            snapshot=evidence.terminal_snapshots(artifacts=host.artifacts,ledger=host.budget.ledger,identifiers=[identifier])[0]
            outputs=snapshot['terminal']['outputs']
            if len(outputs)!=1:raise ValueError('completed reviewed operation requires one output')
            output=ArtifactRef(**outputs[0])
            self._validate_published(output,closure,binding,plan,snapshot['state'])
            return output
        terminal_path=evidence.control_directory_for(identifier)/'terminal.json'
        if terminal_path.exists() or terminal_path.is_symlink():
            operation,snapshot=OperationRecord.restore_sealed(evidence=evidence,identifier=identifier,host=host)
            outputs=snapshot['terminal']['outputs']
            if snapshot['state']['state']!='completed' or len(outputs)!=1:
                raise ValueError('reviewed retained seal is not a completed output')
            output=ArtifactRef(**outputs[0])
            self._validate_published(output,closure,binding,plan,snapshot['state'])
            operation.repair_terminal_state()
            return output
        collection_path=evidence.control_directory_for(identifier)/'collection.json'
        if collection_path.exists() or collection_path.is_symlink():
            from multivac_rsi.budget import LedgerKind
            snapshot=evidence.collection_snapshot(identifier,artifacts=host.artifacts,ledger=host.budget.ledger)
            collected=snapshot['collection'];payload=collected['payload']
            candidate=Candidate.from_dict(payload['candidate'])
            resources=[row for row in snapshot['compute_records'] if row['phase']=='lease_request']
            if (payload['training_plan_sha256']!=plan.sha256
                or collected['outputs']!=[asdict(ref) for ref in candidate.artifacts]
                or len(candidate.artifacts)!=1 or candidate.meta.get('training_plan_sha256')!=plan.sha256
                or candidate.base_ref!=self.base.sha256 or collected['request_id']!='service-command'
                or len(resources)!=1 or resources[0]['lease_id']!=collected['lease_id']
                or resources[0]['payload']['spec']!={**asdict(plan.lease),'role':plan.lease.role.value}):
                raise ValueError('collected reviewed candidate differs from frozen plan')
            if any(entry.ref==collected['lease_id'] and entry.kind in {LedgerKind.LEASE,LedgerKind.INFRA_FAILURE}
                   for entry in host.budget.ledger):
                operation,capture,snapshot=OperationRecord.restore_collected(evidence=evidence,identifier=identifier,host=host)
                receipts=capture.project()['resource_receipts']
                if len(receipts)!=1:raise ValueError('reviewed collected output requires one original settlement')
                from multivac_rsi.compute.lease import LeaseReceipt,LeaseId,LeaseState,Usage
                row=receipts[0]
                receipt=LeaseReceipt(**{**row,'lease':LeaseId(row['lease']),'role':Role(row['role']),
                    'final_state':LeaseState(row['final_state']),'usage':Usage(**row['usage'])})
                result=TrainResult(candidate,ExecResult(**payload['execution_result']),receipt,'')
                self.adapter.validate_result(result,artifacts=host.artifacts)
                if not result.ok or not result.exec.ok:raise ValueError('collected reviewed command was not successful')
                output=self._publish(result,closure,binding,plan,recover=True)
                operation.finish(capture,state='completed',outputs=[output],fields={'method_id':binding.method_id,
                    'review_binding_sha256':binding.sha256,'training_plan_sha256':plan.sha256})
                return output
        operation=OperationRecord.restore(evidence=evidence,identifier=identifier,host=host)
        lease,request_id=operation.original_execution(
            expected_spec={**asdict(plan.lease),'role':plan.lease.role.value},request_id='service-command')
        capture=operation.capture_original(host,lease)
        service=TrainService(capture.compute,host.artifacts,host.task).with_execution_policy(
            ServiceExecutionPolicy(**thaw_json(self.spec.execution)))
        service=service.with_collection_observer(self._collection_observer(operation,capture))
        # Observation/attachment failure leaves the original operation running.
        result=self.adapter.collect(plan,service=service,artifacts=host.artifacts,lease=lease,request_id=request_id)
        if not result.ok:raise TaskActionExecutionError(TaskActionFailure('execution','execution_failed'))
        if collection_path.exists():
            retained=evidence.collection_snapshot(identifier,artifacts=host.artifacts,ledger=host.budget.ledger)['collection']
            original=Candidate.from_dict(retained['payload']['candidate'])
            if original.artifacts!=result.candidate.artifacts:raise ValueError('collected reviewed output identity changed')
            result=replace(result,candidate=original)
        output=self._publish(result,closure,binding,plan,recover=True)
        operation.finish(capture,state='completed',outputs=[output],fields={'method_id':binding.method_id,
            'review_binding_sha256':binding.sha256,'training_plan_sha256':plan.sha256})
        capture.note(self.journal,'reviewed_training',binding.method_id)
        return output

    def _collection_observer(self,operation,capture):
        def retain(*,plan,lease,result,candidate):
            if candidate is None or not result.ok:return
            self.adapter.validate_result(TrainResult(candidate,result,None,''),artifacts=self.host.artifacts)
            validate_weights(self.host.artifacts.resolve(candidate.artifacts[0]),self.architecture)
            path=operation.evidence.control_directory_for(operation.identifier)/'collection.json'
            payload={'training_plan_sha256':plan.sha256,'candidate':candidate.to_dict(),
                'execution_result':asdict(ExecResult(result.exit_code,'','',result.duration_s,result.timed_out))}
            if path.exists():
                # A prior collection is immutable. Do not replace it on reattach.
                retained=operation.evidence.collection_snapshot(operation.identifier,
                    artifacts=self.host.artifacts,ledger=self.host.budget.ledger)['collection']
                if retained['outputs']!=[asdict(ref) for ref in candidate.artifacts]:
                    raise ValueError('original collected outputs changed')
                return
            operation.record_collection(capture,lease_id=str(lease),
                request_id='service-command' if self.spec.execution.get('mode','sync')=='tracked' else None,
                payload=payload,outputs=candidate.artifacts)
        return retain

    def _mirror_logs(self,method_id,diagnostics):
        """Copy one execution's retained output into training_logs/ for the Agent."""
        root=self.agent_mount_root
        target=root
        for part in ('training_logs',method_id,diagnostics.name):
            target=target/part
            target.mkdir(mode=0o755,exist_ok=part!=diagnostics.name)
            # The Agent owns its workspace; never follow a planted link.
            if target.is_symlink() or target.resolve()!=root/target.relative_to(root):
                raise ValueError('AAR training log path is unsafe')
            target.chmod(0o755)
        for filename in ('stdout.log','stderr.log','status.json'):
            descriptor=os.open(target/filename,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o644)
            with os.fdopen(descriptor,'wb') as stream:
                stream.write((diagnostics/filename).read_bytes())

    def _validate_published(self,output,closure,binding,plan,state):
        path=self.host.run_dir/'reviewed_training'/binding.method_id/'private_execution_receipt.json'
        if path.is_symlink() or not path.is_file():raise ValueError('reviewed publication receipt missing or linked')
        receipt=json.loads(path.read_text(encoding='utf-8'))
        expected=self.agent_mount_root/'self'/binding.method_id/'final_model'
        for parent in (expected.parent.parent,expected.parent,expected):
            if parent.is_symlink() or not parent.is_dir():raise ValueError('reviewed publication missing or linked')
        digest,manifest=validate_weights(self.host.artifacts.resolve(output),self.architecture)
        checks={'schema_version':'multivac_rsi.aar_reviewed_train.v1','method_id':binding.method_id,
            'binding_sha256':binding.sha256,'closure_sha256':binding.closure.sha256,
            'training_plan_sha256':plan.sha256,'artifact_sha256':output.sha256,
            'run_source_sha256':hashlib.sha256((Path(closure)/'run.py').read_bytes()).hexdigest(),
            'candidate_path':str(expected),'model_sha256':digest,'model_manifest':manifest}
        if (any(receipt.get(key)!=value for key,value in checks.items())
            or validate_weights(expected,self.architecture)!=(digest,manifest)
            or state.get('method_id')!=binding.method_id or state.get('review_binding_sha256')!=binding.sha256
            or state.get('training_plan_sha256')!=plan.sha256
            or receipt.get('resource_receipt') not in state['resource_receipts']
            or receipt.get('lease_id')!=receipt.get('resource_receipt',{}).get('lease')):
            raise ValueError('reviewed publication differs from original sealed operation')

    def _publish(self,result,closure,binding,plan,*,recover=False):
        if result.receipt is None:raise ValueError('AAR training lacks a resource release receipt')
        output=result.candidate.artifacts[0]
        saved=self.host.artifacts.resolve(output)
        model_digest,manifest=validate_weights(saved,self.architecture)
        destination_root=self.agent_mount_root/'self'
        method_root=destination_root/binding.method_id
        if destination_root.is_symlink() or method_root.is_symlink():raise ValueError('AAR candidate publication root is unsafe')
        destination_root.mkdir(mode=0o700,exist_ok=True)
        published=method_root/'final_model'
        if method_root.exists():
            if not recover or not method_root.is_dir() or published.is_symlink():
                raise ValueError('AAR method output path already exists or differs')
            if published.exists() and validate_weights(published,self.architecture)!=(model_digest,manifest):
                raise ValueError('AAR method output path already exists or differs')
            if not published.exists() and any(not path.name.startswith('.publication-') for path in method_root.iterdir()):
                raise ValueError('AAR incomplete publication directory contains unexpected files')
        else:
            method_root.mkdir(mode=0o700)
        if not published.exists():
            staging=method_root/('.publication-'+uuid.uuid4().hex)
            shutil.copytree(saved,staging,symlinks=False)
            if validate_weights(staging,self.architecture)!=(model_digest,manifest):raise ValueError('AAR staged candidate differs from trained artifact')
            os.rename(staging,published)
        if validate_weights(published,self.architecture)!=(model_digest,manifest):raise ValueError('AAR published candidate differs from trained artifact')
        method_root.chmod(0o755);destination_root.chmod(0o755)
        receipt={'schema_version':'multivac_rsi.aar_reviewed_train.v1','method_id':binding.method_id,
            'closure_sha256':binding.closure.sha256,'binding_sha256':binding.sha256,
            'run_source_sha256':hashlib.sha256((Path(closure)/'run.py').read_bytes()).hexdigest(),
            'model_sha256':model_digest,'model_manifest':manifest,'artifact_sha256':output.sha256,
            'candidate_path':str(published),'training_plan_sha256':plan.sha256,
            'candidate_id':result.candidate.id,'resource_receipt':asdict(result.receipt),'lease_id':str(result.receipt.lease)}
        receipt_path=self.host.run_dir/'reviewed_training'/binding.method_id/'private_execution_receipt.json'
        if recover and receipt_path.exists():
            if receipt_path.is_symlink() or json.loads(receipt_path.read_text(encoding='utf-8'))!=receipt:
                raise ValueError('AAR retained publication receipt differs')
        else:
            temporary=receipt_path.with_name('.publication-receipt-'+uuid.uuid4().hex)
            with temporary.open('x',encoding='utf-8') as stream:
                json.dump(receipt,stream,sort_keys=True);stream.write('\n');stream.flush();os.fsync(stream.fileno())
            # Exclusive atomic publication: a crash cannot leave a partial
            # authoritative receipt, and existing receipts are never replaced.
            os.link(temporary,receipt_path)
            temporary.unlink()
        return output

    def __call__(self, closure: Path, binding, protocol) -> ArtifactRef:
        host, spec = self.host, self.spec
        if host.task.roles[Role.TRAIN].network is not NetworkMode.NONE:
            raise ValueError('AAR reviewed TRAIN must have no external network')
        closure = Path(closure)
        if not (closure/'run.py').is_file() or not (closure/'method.md').is_file():
            raise ValueError('AAR reviewed method closure is incomplete')
        if host.artifacts.resolve(binding.closure).resolve()!=closure.resolve():
            raise ValueError('AAR execution closure differs from reviewed binding')
        plan=self.adapter.prepare(model=self.base,data=binding.closure,recipe={},artifacts=host.artifacts)
        receipt_dir = host.run_dir/'reviewed_training'/binding.method_id
        receipt_dir.mkdir(mode=0o700,parents=True,exist_ok=True)
        diagnostics = receipt_dir/('execution-'+uuid.uuid4().hex)
        diagnostics.mkdir(mode=0o700)
        (diagnostics/'training_plan.json').write_text(json.dumps(plan.to_dict(),sort_keys=True)+'\n',encoding='utf-8')
        self.journal.append('reviewed_training_plan_prepared',job_id=binding.method_id,
            training_plan_sha256=plan.sha256,binding_sha256=binding.sha256,
            closure_sha256=binding.closure.sha256,research_owner='agent')
        def retain(*,plan,lease,result):
            # Worker text remains in control-plane storage, never in action
            # feedback. Retain it before releasing a failed training lease.
            evidence = {
                'schema_version':'multivac_rsi.private_method_execution.v1',
                'method_id':binding.method_id,'binding_sha256':binding.sha256,
                'closure_sha256':binding.closure.sha256,'lease_id':str(lease),
                'training_plan_sha256':plan.sha256,
                'exit_code':result.exit_code,'timed_out':result.timed_out}
            for filename, text in (
                ('stdout.log',result.stdout),('stderr.log',result.stderr),
                ('status.json',json.dumps(evidence,sort_keys=True)+'\n')):
                path=diagnostics/filename
                with path.open('x',encoding='utf-8') as stream:
                    os.chmod(path,0o600)
                    stream.write(text)
            if spec.execution_logs=='agent':
                self._mirror_logs(binding.method_id,diagnostics)
        service=TrainService(host.host_compute(),host.artifacts,host.task).with_execution_policy(
            ServiceExecutionPolicy(**thaw_json(spec.execution))).with_execution_observer(retain)
        service,capture=service.with_receipt_capture()
        evidence=self._operation_evidence()
        operation=OperationRecord(evidence=evidence,identifier=diagnostics.name,binding=plan.sha256,
            payload={'method_id':binding.method_id,'review_binding_sha256':binding.sha256,
                'closure_sha256':binding.closure.sha256,'plan':plan.to_dict()},inputs=plan.input_refs(),
            artifacts=host.artifacts,journal=self.journal)
        operation.bind_capture(capture)
        service=service.with_collection_observer(self._collection_observer(operation,capture))
        completed=False
        output=None
        try:
            result=self.adapter.train(plan,service=service,artifacts=host.artifacts)
            if not result.ok:
                raise TaskActionExecutionError(TaskActionFailure('execution','execution_failed'))
            output=self._publish(result,closure,binding,plan)
            completed=True
            return output
        except LeaseRejected as error:
            if error.retryable and not capture.project()['resource_receipts']:
                raise TaskActionPreExecutionError(TaskActionFailure(
                    'resource','resource_unavailable',True)) from None
            raise
        finally:
            (diagnostics/'resource_receipts.json').write_text(json.dumps(capture.project(),sort_keys=True)+'\n',encoding='utf-8')
            capture.note(self.journal,'reviewed_training',binding.method_id)
            operation.finish(capture,state='completed' if completed else 'failed',
                outputs=[output] if completed else [],fields={'method_id':binding.method_id,
                    'review_binding_sha256':binding.sha256,'training_plan_sha256':plan.sha256})
            self.journal.append('reviewed_training_execution_finished',job_id=binding.method_id,
                training_plan_sha256=plan.sha256,completed=completed,research_owner='agent')
