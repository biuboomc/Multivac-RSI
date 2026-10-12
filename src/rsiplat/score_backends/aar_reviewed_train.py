"""Host execution of an Agent-authored method after frozen AAR review.

Only ReviewedMethodAction calls this executor. The Agent cannot request raw
TRAIN or alter the reviewed closure after approval. The worker is offline and
receives no evaluator inputs or judge credential.
"""
from __future__ import annotations

from dataclasses import dataclass,asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid
from collections.abc import Mapping

from rsiplat.candidate import ArtifactRef
from rsiplat.compute.backend import NetworkMode
from rsiplat.compute.lease import Role,LeaseRejected
from rsiplat.config_snapshot import freeze_json,thaw_json
from rsiplat.service_execution import ServiceExecutionPolicy
from rsiplat.services import TrainService
from rsiplat.training_runtime import training_adapter_from_config
from rsiplat.operation_evidence import OperationEvidence
from rsiplat.operation_record import OperationRecord
from rsiplat.task_actions import TaskActionFailure,TaskActionPreExecutionError,TaskActionExecutionError
from rsiplat.score_backends.aar_evaluation import validate_weights


@dataclass(frozen=True)
class AarReviewedTrainSpec:
    base_model: Path
    adapter_config: Mapping[str,object]
    execution: Mapping[str,object]

    def __post_init__(self):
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


class AarReviewedTrainer:
    """ReviewedMethodAction executor returning one stored full-model artifact."""

    def __init__(self, host, spec: AarReviewedTrainSpec, *, agent_mount_root: Path):
        self.host, self.spec = host, spec
        self.agent_mount_root = Path(agent_mount_root).resolve(strict=True)
        self.adapter=training_adapter_from_config(spec.adapter_config)
        self.base=host.artifacts.add_path(spec.base_model)
        self.journal=host.trajectory_journal()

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
                'schema_version':'rsiplat.private_method_execution.v1',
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
        service=TrainService(host.host_compute(),host.artifacts,host.task).with_execution_policy(
            ServiceExecutionPolicy(**thaw_json(spec.execution))).with_execution_observer(retain)
        service,capture=service.with_receipt_capture()
        operation_root=host.run_dir/'control/reviewed_training_operations'
        operation_root.mkdir(mode=0o700,parents=True,exist_ok=True)
        evidence=OperationEvidence(kind='reviewed_training_execution',root=operation_root,
            authority={'run_authority_sha256':host.authority.fingerprint,
                'adapter_config':thaw_json(spec.adapter_config),'execution':thaw_json(spec.execution)})
        operation=OperationRecord(evidence=evidence,identifier=diagnostics.name,binding=plan.sha256,
            payload={'method_id':binding.method_id,'review_binding_sha256':binding.sha256,
                'closure_sha256':binding.closure.sha256,'plan':plan.to_dict()},inputs=plan.input_refs(),
            artifacts=host.artifacts,journal=self.journal)
        operation.bind_capture(capture)
        completed=False
        output=None
        try:
            result=self.adapter.train(plan,service=service,artifacts=host.artifacts)
            if not result.ok:
                raise TaskActionExecutionError(TaskActionFailure('execution','execution_failed'))
            if result.receipt is None:raise ValueError('AAR training lacks a resource release receipt')
            output = result.candidate.artifacts[0]
            saved = host.artifacts.resolve(output)
            model_digest,manifest = validate_weights(saved)
            destination_root=self.agent_mount_root/'self'
            if destination_root.is_symlink():
                raise ValueError('AAR candidate publication root is unsafe')
            destination_root.mkdir(mode=0o700,exist_ok=True)
            method_root=destination_root/binding.method_id
            if method_root.exists() or method_root.is_symlink():
                raise ValueError('AAR method output path already exists')
            method_root.mkdir(mode=0o700)
            published=method_root/'final_model'
            shutil.copytree(saved,published,symlinks=False)
            if validate_weights(published)!=(model_digest,manifest):
                raise ValueError('AAR published candidate differs from trained artifact')
            method_root.chmod(0o755)
            destination_root.chmod(0o755)
            receipt = {'schema_version':'rsiplat.aar_reviewed_train.v1',
                       'method_id':binding.method_id,
                       'closure_sha256':binding.closure.sha256,
                       'binding_sha256':binding.sha256,
                       'run_source_sha256':hashlib.sha256((closure/'run.py').read_bytes()).hexdigest(),
                       'model_sha256':model_digest,
                       'model_manifest':manifest,
                       'artifact_sha256':output.sha256,
                       'candidate_path':str(published),
                       'training_plan_sha256':plan.sha256,
                       'candidate_id':result.candidate.id,
                       'resource_receipt':asdict(result.receipt),
                       'lease_id':str(result.receipt.lease)}
            with (receipt_dir/'private_execution_receipt.json').open('x',encoding='utf-8') as stream:
                json.dump(receipt,stream,sort_keys=True)
                stream.write('\n')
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
