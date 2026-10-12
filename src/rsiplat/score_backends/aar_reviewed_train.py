"""Host execution of an Agent-authored method after frozen AAR review.

Only ReviewedMethodAction calls this executor. The Agent cannot request raw
TRAIN or alter the reviewed closure after approval. The worker is offline and
receives no evaluator inputs or judge credential.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid

from rsiplat.candidate import ArtifactRef
from rsiplat.compute.backend import NetworkMode
from rsiplat.compute.lease import LeaseSpec, Role,LeaseRejected
from rsiplat.compute.readiness import wait_compute_ready
from rsiplat.task_actions import TaskActionFailure,TaskActionPreExecutionError,TaskActionExecutionError
from rsiplat.score_backends.aar_evaluation import validate_weights


@dataclass(frozen=True)
class AarReviewedTrainSpec:
    image: str
    python: str
    base_model: Path
    timeout_s: int = 1800
    queue_timeout_s: int = 7200
    cpu: int = 8
    mem_gb: int = 128

    def __post_init__(self):
        if '@sha256:' not in self.image or not self.python.startswith('/'):
            raise ValueError('AAR reviewed TRAIN requires a pinned image and Python path')
        if (type(self.timeout_s) is not int or self.timeout_s < 1
            or type(self.queue_timeout_s) is not int or self.queue_timeout_s < 1
            or type(self.cpu) is not int or self.cpu < 1
            or type(self.mem_gb) is not int or self.mem_gb < 1):
            raise ValueError('AAR reviewed TRAIN resources must be positive')


class AarReviewedTrainer:
    """ReviewedMethodAction executor returning one stored full-model artifact."""

    def __init__(self, host, spec: AarReviewedTrainSpec, *, agent_mount_root: Path):
        self.host, self.spec = host, spec
        self.agent_mount_root = Path(agent_mount_root).resolve(strict=True)

    def __call__(self, closure: Path, binding, protocol) -> ArtifactRef:
        host, spec = self.host, self.spec
        if host.task.roles[Role.TRAIN].network is not NetworkMode.NONE:
            raise ValueError('AAR reviewed TRAIN must have no external network')
        closure = Path(closure)
        if not (closure/'run.py').is_file() or not (closure/'method.md').is_file():
            raise ValueError('AAR reviewed method closure is incomplete')
        if not Path(spec.base_model).is_dir():
            raise ValueError('AAR fixed base model is unavailable')
        compute = host.host_compute()
        try:
            lease = compute.request(LeaseSpec(role=Role.TRAIN,image=spec.image,
                timeout_s=spec.timeout_s+spec.queue_timeout_s+1200,gpu=1,cpu=spec.cpu,mem_gb=spec.mem_gb,
                label='aar-reviewed-train'))
        except LeaseRejected as error:
            if error.retryable:
                raise TaskActionPreExecutionError(TaskActionFailure(
                    'resource','resource_unavailable',True)) from None
            raise
        try:
            wait_compute_ready(compute,lease,spec.queue_timeout_s)
            compute.put(lease,closure,'/job/method')
            compute.put(lease,spec.base_model,'/job/base')
            result = compute.exec(lease,[spec.python,'/job/method/run.py',
                '--base','/job/base','--out','/job/final_model'],
                timeout_s=spec.timeout_s,
                env={'PYTHONPATH':'/job/method','CUDA_VISIBLE_DEVICES':'0'})
            # Worker text remains in control-plane storage, never in action
            # feedback. Retain it before releasing a failed training lease.
            receipt_dir = host.run_dir/'reviewed_training'/binding.method_id
            receipt_dir.mkdir(mode=0o700,parents=True,exist_ok=True)
            diagnostics = receipt_dir/('execution-'+uuid.uuid4().hex)
            diagnostics.mkdir(mode=0o700)
            evidence = {
                'schema_version':'rsiplat.private_method_execution.v1',
                'method_id':binding.method_id,'binding_sha256':binding.sha256,
                'closure_sha256':binding.closure.sha256,'lease_id':str(lease),
                'exit_code':result.exit_code,'timed_out':result.timed_out}
            for filename, text in (
                ('stdout.log',result.stdout),('stderr.log',result.stderr),
                ('status.json',json.dumps(evidence,sort_keys=True)+'\n')):
                path=diagnostics/filename
                with path.open('x',encoding='utf-8') as stream:
                    os.chmod(path,0o600)
                    stream.write(text)
            if result.exit_code != 0 or result.timed_out:
                raise TaskActionExecutionError(TaskActionFailure('execution','execution_failed'))
            output = compute.get(lease,'/job/final_model')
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
                       'lease_id':str(lease)}
            with (receipt_dir/'private_execution_receipt.json').open('x',encoding='utf-8') as stream:
                json.dump(receipt,stream,sort_keys=True)
                stream.write('\n')
            return output
        finally:
            compute.release(lease)
