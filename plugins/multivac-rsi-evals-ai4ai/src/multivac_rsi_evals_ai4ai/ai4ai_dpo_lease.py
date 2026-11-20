"""AI4AI DPO replay on fresh Host-owned platform leases.

This is an adapted local replay: MiniCPM replaces the paper's Zephyr start.
The immutable AI4AI grader is copied from a pinned upstream checkout. Formal
training and scoring use separate one-GPU workers. Only the scoring worker
receives the 541-row IFEval source; both phase commands require a fresh
network namespace. The Host, not the Agent, supplies every asset path.
"""

from __future__ import annotations

import json
import hashlib
import io
import math
import tarfile
import tempfile
import subprocess
import shlex
import uuid
import os
import re
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING
from collections.abc import Mapping

from multivac_rsi.compute.backend import BackendError
from multivac_rsi.compute.lease import LeaseSpec,Role
from multivac_rsi.service_execution import ServiceExecutionPolicy
from multivac_rsi.services import TrainService
from multivac_rsi.training import TrainingPlan
from multivac_rsi.operation_evidence import OperationEvidence
from multivac_rsi.operation_record import OperationRecord
from multivac_rsi_evals_ai4ai.ai4ai_dpo import DpoProtocolError, validate_source_patch
from multivac_rsi import legacy_identifiers

if TYPE_CHECKING:
    from multivac_rsi.host import Host
    from multivac_rsi.task_package import TaskPackage


_SOURCE_FILES = {
    "tasks/dpo_preference_alignment/solution/run.sh": "workspace/run.sh",
    "tasks/dpo_preference_alignment/solution/train.py": "workspace/train.py",
    "tasks/dpo_preference_alignment/solution/runtime_guard.py": "workspace/runtime_guard.py",
    "tasks/dpo_preference_alignment/harness/checkpoint.py": "opt/harness/checkpoint.py",
    "tasks/dpo_preference_alignment/harness/fast_eval.py": "opt/harness/fast_eval.py",
    "tasks/dpo_preference_alignment/harness/final_eval.py": "opt/harness/final_eval.py",
    "tasks/dpo_preference_alignment/harness/generate.py": "opt/harness/generate.py",
    "tasks/dpo_preference_alignment/harness/grade.py": "opt/harness/grade.py",
    "tasks/dpo_preference_alignment/harness/runtime_guard.py": "opt/harness/runtime_guard.py",
    "orchestrator/container_harness/save_checkpoint.py": "opt/harness/save_checkpoint.py",
    "orchestrator/container_harness/validate_checkpoint.py": "opt/harness/validate_checkpoint.py",
}
ASSET_PINS = ("ultrafeedback_train", "proxy", "formal")


def asset_pins(value) -> dict:
    """Run-configured SHA-256 pins for the training shard, public proxy and private Formal file."""
    pins = dict(value) if isinstance(value, Mapping) else None
    if (pins is None or set(pins) != set(ASSET_PINS)
            or any(not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest) for digest in pins.values())):
        raise ValueError("DPO asset_sha256 must pin " + ", ".join(ASSET_PINS) + " by SHA-256")
    return pins


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def replay_budget_spec(task, *, proxy_attempts: int = 0, formal_replays: int = 1,
                       proxy_train_timeout_s: int = 3600, score_timeout_s: int = 14400,
                       replay_budget: Mapping | None = None):
    """Resolve explicit total replay resources independently of research stop.

    The fixed Formal minimum is an initial validity check, not a separate pool
    protected from proxy consumption. Existing attempt plans retain their
    historical derived resources when no explicit budget is configured.
    """
    if type(proxy_attempts) is not int or proxy_attempts < 0:
        raise ValueError("proxy_attempts must be a non-negative integer")
    if type(formal_replays) is not int or formal_replays < 1:
        raise ValueError("formal_replays must be a positive integer")
    if any(type(value) is not int or value <= 0
           for value in (proxy_train_timeout_s, score_timeout_s)):
        raise ValueError("replay timeouts must be positive integers")
    formal_wall_s = formal_replays * float(task.extra["formal_wall_s"])
    formal_gpu_s = formal_replays * float(task.extra["formal_gpu_s"])
    if replay_budget is not None:
        if not isinstance(replay_budget, Mapping) or set(replay_budget) != {"wall_s", "gpu_s", "lease_count"}:
            raise ValueError("replay_budget must declare wall_s, gpu_s and lease_count only")
        for name in ("wall_s", "gpu_s"):
            value = replay_budget[name]
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"replay_budget.{name} must be a finite positive number")
        count = replay_budget["lease_count"]
        if type(count) is not int or count < 2 * formal_replays:
            raise ValueError("replay_budget.lease_count must cover fixed Formal train/score leases")
        if replay_budget["wall_s"] < formal_wall_s or replay_budget["gpu_s"] < formal_gpu_s:
            raise ValueError("replay_budget must cover fixed Formal wall/GPU resources")
        return replace(task.budget, **dict(replay_budget))
    proxy_gpu_s = proxy_attempts * (proxy_train_timeout_s + score_timeout_s)
    proxy_wall_s = proxy_gpu_s + proxy_attempts * 1800
    return replace(task.budget, wall_s=formal_wall_s + proxy_wall_s,
                   gpu_s=formal_gpu_s + proxy_gpu_s)


def replay_task_spec(task, budget):
    """Offline replay policy belongs to this private execution scope.

    Do not overwrite the research Host's deployment role: its Driver may be a
    connected managed service. Replay still requires an offline-capable backend.
    """
    from multivac_rsi.compute.backend import NetworkMode
    from multivac_rsi.compute.lease import Role
    roles = dict(task.roles)
    for role in (Role.TRAIN,Role.HEVAL):
        roles[role] = replace(roles[role], network=NetworkMode.NONE)
    return replace(task, budget=budget, roles=roles)


def replay_lease_specs(configuration):
    from multivac_rsi.agent_cpu import assert_image_digest_pinned
    if not isinstance(configuration,Mapping) or set(configuration)!={'train','score'}:
        raise ValueError('DPO replay_leases must configure train and score')
    specs={name:LeaseSpec.from_config(body,timeout_s=1) for name,body in configuration.items()}
    if specs['train'].role is not Role.TRAIN or specs['score'].role is not Role.HEVAL:
        raise ValueError('DPO replay leases require TRAIN and HEVAL roles')
    if any(spec.gpu!=1 for spec in specs.values()):
        raise ValueError('DPO replay leases require one GPU and pinned images')
    for spec in specs.values():assert_image_digest_pinned(spec.image)
    return specs


def create_formal_host(
    package: TaskPackage, run_dir: Path, *,
    proxy_attempts: int = 0, backend, formal_replays: int = 1,
    proxy_train_timeout_s: int = 3600, score_timeout_s: int = 14400,
    replay_budget: Mapping | None = None,
    resume: bool = False,
    accounting_host: Host | None = None,
) -> tuple[Host, Path]:
    """Create a dedicated Host with private, local asset staging.

    Assets must be copied into the returned ``assets`` path and verified before
    constructing ``Ai4aiDpoLeaseRunner``. This separate Host means Formal
    leases transfer inputs through Compute instead of guessing worker mounts.
    """
    from multivac_rsi.host import Host

    if backend is None:raise ValueError('Formal replay requires an explicitly configured compute backend')

    task = package.host.task_spec
    budget = replay_budget_spec(task, proxy_attempts=proxy_attempts, formal_replays=formal_replays,
        proxy_train_timeout_s=proxy_train_timeout_s, score_timeout_s=score_timeout_s,
        replay_budget=replay_budget)
    assets = Path(run_dir)/'staging/assets'
    host = Host.create(replay_task_spec(task, budget), backend, Path(run_dir),resume=resume,
                       accounting_host=accounting_host)
    return host, assets


class Ai4aiDpoLeaseRunner:
    """Task-plugin phase runner using the shared Compute interface.

    ``asset_dir`` is a Host-seeded, per-run RSI mount subtree containing
    ``policy_start`` and ``ultrafeedback``. It must be a *copy* of pinned inputs,
    never hardlinks to a global model. The full IFEval file is Host-private.
    The selected backend supplies offline execution and installs the frozen
    protected runtime. There is no fallback to mutable grader directories.
    """

    def __init__(self, host: Host, *, upstream: Path, asset_dir: Path,
                 proxy_file: Path, final_file: Path, image: str,
                 expected_model_sha256: str, asset_sha256: Mapping, execution: Mapping, leases: Mapping,
                 runtime, forbidden_agent_root,
                 train_timeout_s: int = 43200, proxy_train_timeout_s: int = 3600,
                 score_timeout_s: int = 14400):
        self.host = host
        self.upstream = Path(upstream)
        self.asset_dir = Path(asset_dir)
        self.proxy_file = Path(proxy_file)
        self.final_file = Path(final_file)
        self.image = image
        self.expected_model_sha256 = expected_model_sha256
        self.asset_sha256 = asset_pins(asset_sha256)
        self.leases=dict(leases)
        if set(self.leases)!={'train','score'} or any(not isinstance(value,LeaseSpec) for value in self.leases.values()):
            raise ValueError('DPO replay requires configured typed leases')
        if self.leases['train'].role is not Role.TRAIN or self.leases['score'].role is not Role.HEVAL:
            raise ValueError('DPO replay leases require TRAIN and HEVAL roles')
        if any(spec.gpu!=1 for spec in self.leases.values()) or self.leases['train'].image!=image:
            raise ValueError('DPO replay lease resources differ from fixed execution protocol')
        self.execution=ServiceExecutionPolicy(**dict(execution))
        if self.execution.ready_timeout_s is None:
            raise ValueError('DPO replay readiness deadline must be explicit')
        self.train_timeout_s = train_timeout_s
        self.proxy_train_timeout_s = proxy_train_timeout_s
        self.score_timeout_s = score_timeout_s
        self.runtime = runtime
        from multivac_rsi_evals_ai4ai.ai4ai_dpo_runtime import DpoRuntime
        if not isinstance(runtime,DpoRuntime):raise ValueError('DPO replay requires its frozen protected runtime')
        if forbidden_agent_root is None:raise ValueError('DPO replay requires an explicit Agent workspace boundary')
        self.forbidden_agent_root = Path(forbidden_agent_root).resolve(strict=True)
        if "@sha256:" not in image:
            raise ValueError("DPO worker image must be digest-pinned")
        for name in ("policy_start/config.json", "ultrafeedback"):
            if not (self.asset_dir / name).exists():
                raise FileNotFoundError(self.asset_dir / name)
        if not self.proxy_file.is_file() or not self.final_file.is_file():
            raise FileNotFoundError("DPO proxy and Host-private final files are required")
        if self.final_file.resolve().is_relative_to(self.host.workspace.resolve()):
            raise ValueError("full IFEval source cannot reside in the Agent workspace")
        if self.final_file.resolve().is_relative_to(self.asset_dir.parent.resolve()):
            raise ValueError("full IFEval source cannot reside in public asset staging")

    def _verify_assets(self) -> None:
        weights = list((self.asset_dir / "policy_start").glob("*.safetensors"))
        if len(weights) != 1 or _sha256_file(weights[0]) != self.expected_model_sha256:
            raise DpoProtocolError("fixed policy-start weight hash mismatch")
        shards = list((self.asset_dir / "ultrafeedback/data").glob("train_prefs*.parquet"))
        if len(shards) != 1 or _sha256_file(shards[0]) != self.asset_sha256["ultrafeedback_train"]:
            raise DpoProtocolError("fixed UltraFeedback train shard hash mismatch")
        if _sha256_file(self.proxy_file) != self.asset_sha256["proxy"]:
            raise DpoProtocolError("pinned public IFEval proxy hash mismatch")
        if _sha256_file(self.final_file) != self.asset_sha256["formal"]:
            raise DpoProtocolError("pinned IFEval source hash mismatch")

    def _source_archive(self, directory: Path) -> Path:
        path = directory / "source.tar.gz"
        with tarfile.open(path, "w:gz") as archive:
            for relative, name in _SOURCE_FILES.items():
                source = self.upstream / relative
                if not source.is_file():
                    raise FileNotFoundError(source)
                blob = source.read_bytes()
                if blob != self.runtime.source_bytes[relative]:
                    raise DpoProtocolError('adapted replay source differs from frozen runtime')
                info = tarfile.TarInfo(name)
                info.size, info.mode = len(blob), 0o644
                archive.addfile(info, io.BytesIO(blob))
        return path

    @staticmethod
    def _preflight_patch(patch: Path, source: Path) -> None:
        """Check against the actual frozen replay source without leasing a GPU."""
        with tempfile.TemporaryDirectory(prefix="dpo-patch-check-") as directory:
            workspace = Path(directory) / "workspace"
            workspace.mkdir()
            with tarfile.open(source, "r:gz") as archive:
                for member in archive.getmembers():
                    relative = Path(member.name)
                    if not member.isfile() or not relative.parts or relative.parts[0] != "workspace":
                        continue
                    if ".." in relative.parts:
                        raise DpoProtocolError("invalid frozen source archive path")
                    # The frozen archive is rooted at ``workspace/`` while a
                    # source patch is relative to the training workspace.
                    # Strip that transport prefix before git applies the diff.
                    relative = Path(*relative.parts[1:])
                    if not relative.parts:
                        continue
                    target = workspace / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    stream = archive.extractfile(member)
                    assert stream is not None
                    target.write_bytes(stream.read())
            normalized_patch = Path(directory) / "candidate.patch"
            normalized_patch.write_text(
                patch.read_text(encoding="utf-8").replace("\r\n", "\n"),
                encoding="utf-8",
                newline="\n",
            )
            checked = subprocess.run(
                ["git", "apply", "--check", str(normalized_patch)], cwd=workspace,
                capture_output=True, text=True, timeout=30,
            )
            if checked.returncode != 0:
                raise DpoProtocolError("source patch cannot apply to frozen baseline: " + checked.stderr.strip())

    def _check(self, result: object, label: str, *, compute: object | None = None,
               lease: object | None = None, token: str = "", log_path: str = "") -> None:
        if getattr(result, "ok", False):
            return
        evidence = self.host.run_dir / "ai4ai_dpo_failures" / token
        evidence.mkdir(parents=True, exist_ok=True)
        (evidence / f"{label.replace(' ', '_')}.json").write_text(json.dumps({
            "exit_code": getattr(result, "exit_code", None),
            "timed_out": getattr(result, "timed_out", None),
            "stdout": str(getattr(result, "stdout", ""))[-12000:],
            "stderr": str(getattr(result, "stderr", ""))[-12000:],
        }, indent=2) + "\n", encoding="utf-8")
        if compute is not None and lease is not None and log_path:
            try:
                tail = self._execute(compute,lease,["tail", "-n", "200", log_path],30,
                    'diagnostic-'+label.replace(' ','_'))
                (evidence / f"{label.replace(' ', '_')}.log.tail").write_text(
                    str(getattr(tail, "stdout", "")), encoding="utf-8"
                )
            except Exception:
                pass
        message = f"DPO {label} phase failed; see Host failure evidence {evidence}"
        if label in {"setup", "score setup"}:
            # These fixed preparation phases run before candidate training or
            # immutable scoring. Source patches cannot repair their environment.
            raise BackendError(message)
        raise DpoProtocolError(message)

    def _lease(self, generation: str, timeout_s: int,kind: str,compute=None):
        compute=self.host.host_compute() if compute is None else compute
        self.execution.preflight(compute)
        spec=replace(self.leases[kind],timeout_s=timeout_s,label=generation)
        lease=compute.request(spec)
        try:self.execution.wait_ready(compute,lease,timeout_s)
        except Exception:
            compute.release(lease)
            raise
        return lease

    def _execute(self,compute,lease,argv,timeout_s,request_id):
        return self.execution.execute(compute,lease,argv,timeout_s,request_id=request_id)

    def _prepare_training(self, compute, lease, source, patch, phase, token,*,stage_inputs=True):
        self._assert_private_mount(compute,lease)
        w, a, o, h, offline, shell = self._execution_layout(compute, lease)
        if stage_inputs:
            compute.put(lease, source, "/job/source.tar.gz")
            compute.put(lease, self.asset_dir/'policy_start', a+'/models/policy_start')
            compute.put(lease, self.asset_dir/'ultrafeedback', a+'/data/ultrafeedback')
            if patch is not None:compute.put(lease, patch, "/job/candidate.patch")
            if phase == "proxy":compute.put(lease, self.proxy_file, "/job/proxy.jsonl")
        setup = (
            f"set -euo pipefail; mkdir -p {w} {a}/models {a}/data {o} /job; "
            + f"tar -xzf /job/source.tar.gz -C {w} --strip-components=1 --wildcards 'workspace/*'; " +
            f"test -f {w}/train.py; cd {w}; "
            "if test -f /job/candidate.patch; then "
            "git apply --check /job/candidate.patch; git apply /job/candidate.patch; fi; "
            f"if test -f /job/proxy.jsonl; then mkdir -p {a}/data/ifeval_proxy; "
            f"cp /job/proxy.jsonl {a}/data/ifeval_proxy/proxy.jsonl; fi; "
            f"test -f {a}/models/policy_start/config.json; "
            f"test -n \"$(find {a}/data/ultrafeedback -name 'train_prefs*.parquet' -print -quit)\"; "
            f"{offline}true"
        )
        self._check(self._execute(compute,lease,["bash", shell, setup],3600,'training-setup'),
                    "setup", compute=compute, lease=lease, token=token)
        self._verify_score_lock(compute, lease, h, o, offline, shell, token)
        return w, a, o, h, offline, shell

    def _training_plan(self, patch: Path | None, source: Path, phase: str, token: str,*,retained_inputs=None):
        if phase not in {'proxy','formal'}:raise ValueError('unknown DPO training phase')
        host=self.host
        budget = self.proxy_train_timeout_s if phase == "proxy" else self.train_timeout_s
        lease_wall = budget + 1800 + (self.score_timeout_s if phase == "proxy" else 0)
        w,a,o=(self.runtime.layout[key] for key in ('workspace','assets','output'))
        h,offline,shell=self.runtime.harness,'','-c'
        export_directory = "checkpoint" if phase == "proxy" else "checkpoints"
        train = (
                f"set -euo pipefail; cd {w}; "
                "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1; "
                f"export MAX_WALL_TIME_SECONDS={budget} OUTPUT_DIR={o} AI4AI_LOCK_ROOT={o} "
                f"POLICY_START={a}/models/policy_start TRAIN_DATA={a}/data/ultrafeedback; "
                f"{offline}bash {w}/run.sh > {o}/train.log 2>&1; "
                f"test -f {o}/train_summary.json; "
                f"test -d {o}/{export_directory}; "
                f"tar -czf /job/checkpoint.tar.gz -C {o} {export_directory}; "
                f"echo RSI_DPO_RECEIPT_BEGIN; cat {o}/train_summary.json"
            )
        fixed=getattr(self,'_fixed_training_refs',None)
        if fixed is None:
            fixed={'model':host.artifacts.add_path(self.asset_dir/'policy_start'),
                'data':host.artifacts.add_path(self.asset_dir/'ultrafeedback')}
            weights=list(host.artifacts.resolve(fixed['model']).glob('*.safetensors'))
            shards=list(host.artifacts.resolve(fixed['data']).glob('data/train_prefs*.parquet'))
            if len(weights)!=1 or _sha256_file(weights[0])!=self.expected_model_sha256:
                raise DpoProtocolError('frozen training model differs from fixed protocol')
            if len(shards)!=1 or _sha256_file(shards[0])!=self.asset_sha256['ultrafeedback_train']:
                raise DpoProtocolError('frozen training data differs from fixed protocol')
            self._fixed_training_refs=fixed
        inputs={**fixed,'source':host.artifacts.add_path(source)}
        paths={'model':a+'/models/policy_start','data':a+'/data/ultrafeedback','source':'/job/source.tar.gz'}
        if patch is not None:
            inputs['patch']=host.artifacts.add_path(patch);paths['patch']='/job/candidate.patch'
        if phase=='proxy':
            inputs['proxy']=host.artifacts.add_path(self.proxy_file);paths['proxy']='/job/proxy.jsonl'
        if retained_inputs is not None:
            inputs=self._retained_input_refs(inputs,retained_inputs)
        plan=TrainingPlan('native_source_replay','dpo',inputs,
            ('timeout','--signal=TERM','--kill-after=30',str(budget+1200),'bash',shell,train),
            replace(self.leases['train'],timeout_s=lease_wall,label=f'dpo-train-{token}'),
            input_paths=paths,output_path='/job/checkpoint.tar.gz',output_type='file',
            metadata={'phase':phase,'fixed_model_sha256':self.expected_model_sha256,
                'protected_runtime_sha256':self.runtime.bundle.sha256})
        return plan

    def _train(self, patch: Path | None, source: Path, phase: str, token: str):
        host=self.host
        plan=self._training_plan(patch,source,phase,token)
        o=self.runtime.layout['output']
        training_evidence=host.run_dir/'ai4ai_dpo_training'/token
        training_evidence.mkdir(parents=True,exist_ok=True)
        (training_evidence/'training_plan.json').write_text(json.dumps(plan.to_dict(),indent=2)+'\n',encoding='utf-8')
        journal=host.trajectory_journal()
        journal.append('replay_training_plan_prepared',job_id=token,training_plan_sha256=plan.sha256,
            phase=phase,source_archive_sha256=plan.inputs['source'].sha256,research_owner='agent')
        summary=None;proxy=None
        def prepare(*,plan,lease,compute):
            self._prepare_training(compute,lease,source,patch,phase,token,stage_inputs=False)
        def observe(*,plan,lease,result):
            nonlocal summary,proxy
            compute=capture.compute
            self._check(result, "train", compute=compute, lease=lease,
                        token=token, log_path=o + "/train.log")
            summary = json.loads(result.stdout.split("RSI_DPO_RECEIPT_BEGIN\n")[-1])
            if summary.get("offline") is not True or summary.get("steps_completed", 0) < 1:
                raise DpoProtocolError("DPO train did not produce a real offline checkpoint")
            (training_evidence / "train_summary.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )
            if phase == "proxy":
                proxy=self._proxy_score(compute,lease,token)
        service=TrainService(host.host_compute(),host.artifacts,host.task).with_execution_policy(self.execution)
        service=service.with_plan_preparation(prepare).with_execution_observer(observe)
        service,capture=service.with_receipt_capture()
        evidence=self._training_operations()
        operation=OperationRecord(evidence=evidence,identifier=token,binding=plan.sha256,
            payload={'plan':plan.to_dict(),'phase':phase},inputs=plan.input_refs(),
            artifacts=host.artifacts,journal=journal)
        operation.bind_capture(capture)
        def retain_collection(*,plan,lease,result,candidate):
            if not result.ok or candidate is None:return
            operation.record_collection(capture,lease_id=str(lease),
                request_id='service-command' if self.execution.mode=='tracked' else None,
                payload={'training_plan_sha256':plan.sha256,'candidate':candidate.to_dict(),
                    'train_summary':summary,'proxy_receipt':proxy},outputs=candidate.artifacts)
        service=service.with_collection_observer(retain_collection)
        completed=False
        checkpoint=None
        try:
            result=service.run_plan(plan)
            if not result.ok:raise DpoProtocolError('DPO training produced no declared checkpoint archive')
            checkpoint=result.candidate.artifacts[0]
            self._artifact_metadata(checkpoint)
            (training_evidence/'trained_candidate.json').write_text(json.dumps({
                'candidate_id':result.candidate.id,'training_plan_sha256':plan.sha256,
                'checkpoint_artifact':asdict(checkpoint)},indent=2)+'\n',encoding='utf-8')
            completed=True
            return proxy,checkpoint,summary
        finally:
            (training_evidence/'resource_receipts.json').write_text(json.dumps(capture.project(),indent=2)+'\n',encoding='utf-8')
            capture.note(journal,'replay_training',token)
            operation.finish(capture,state='completed' if completed else 'failed',
                outputs=[checkpoint] if completed else [],fields={'phase':phase,
                    'training_plan_sha256':plan.sha256,'train_summary':summary if completed else None,
                    'proxy_receipt':proxy if completed else None})
            journal.append('replay_training_finished',job_id=token,training_plan_sha256=plan.sha256,
                completed=completed,research_owner='agent')

    def _training_operations(self,*,restore=False):
        root=self.host.run_dir/'control/replay_training_operations'
        if restore:
            if root.is_symlink() or not root.is_dir():raise ValueError('DPO retained training operations missing or linked')
        else:root.mkdir(mode=0o700,parents=True,exist_ok=True)
        return OperationEvidence(kind='source_replay_training',root=root,
            authority={'run_authority_sha256':self.host.authority.fingerprint,
                'execution':asdict(self.execution),'protected_runtime_sha256':self.runtime.bundle.sha256})

    def restore_training(self,patch,source,phase,token,profile):
        """Recover original settled training; no new training or scoring."""
        from multivac_rsi.candidate import ArtifactRef,Candidate
        from multivac_rsi_evals_ai4ai.ai4ai_dpo import validate_receipt
        host=self.host
        if not host.resumed:raise ValueError('DPO training restoration requires a resumed Host')
        self._verify_assets()
        evidence=self._training_operations(restore=True)
        state=evidence.state_inventory().get(token)
        if state is None:raise ValueError('DPO original training operation missing')
        manifest=evidence.load(token,expected_sha256=state['manifest_sha256'],artifacts=host.artifacts)
        retained={name:ArtifactRef(**ref) for name,ref in manifest['inputs'].items()}
        expected=self._training_plan(patch,source,phase,token,retained_inputs=retained)
        terminal_path=evidence.control_directory_for(token)/'terminal.json'
        if terminal_path.exists() or terminal_path.is_symlink():
            operation,snapshot=OperationRecord.restore_sealed(evidence=evidence,identifier=token,host=host)
            result=snapshot['state'];outputs=snapshot['terminal']['outputs'];capture=None
            if result['state']!='completed' or result.get('phase')!=phase:
                raise ValueError('DPO original training was not completed in the requested phase')
        else:
            operation,capture,snapshot=OperationRecord.restore_collected(evidence=evidence,identifier=token,host=host)
            collection=snapshot['collection'];result=collection['payload'];outputs=collection['outputs']
            candidate=Candidate.from_dict(result['candidate'])
            if (candidate.meta.get('training_plan_sha256')!=expected.sha256
                or candidate.base_ref!=expected.inputs['model'].sha256
                or outputs!=[asdict(ref) for ref in candidate.artifacts]):
                raise ValueError('DPO collected candidate differs from original plan')
        manifest=snapshot['manifest']
        if (manifest['binding_sha256']!=expected.sha256 or manifest['payload']!={'plan':expected.to_dict(),'phase':phase}
            or manifest['inputs']!={name:asdict(ref) for name,ref in expected.input_refs().items()}
            or result.get('training_plan_sha256')!=expected.sha256 or len(outputs)!=1):
            raise ValueError('DPO retained training differs from frozen replay configuration')
        checkpoint=ArtifactRef(**outputs[0]);path=host.artifacts.resolve(checkpoint)
        if checkpoint.is_dir or not path.is_file() or path.stat().st_size==0:
            raise ValueError('DPO retained checkpoint archive is missing or empty')
        summary=result.get('train_summary');proxy=result.get('proxy_receipt')
        if not isinstance(summary,dict) or summary.get('offline') is not True or summary.get('steps_completed',0)<1:
            raise DpoProtocolError('DPO retained training lacks a real offline checkpoint summary')
        if phase=='proxy':validate_receipt(proxy,expected_metric=profile.primary_metric,expected_rows=128)
        elif proxy is not None:raise DpoProtocolError('Formal training cannot restore proxy feedback')
        if capture is None:operation.repair_terminal_state()
        else:operation.finish(capture,state='completed',outputs=[checkpoint],fields={
            'phase':phase,'training_plan_sha256':expected.sha256,'train_summary':summary,'proxy_receipt':proxy})
        return proxy,checkpoint,summary

    def _proxy_score(self,compute,lease,token):
        a,o=(self.runtime.layout[key] for key in ('assets','output'))
        evaluate=("set -euo pipefail; "+self._score_environment(o)+
            f"python3 {self.runtime.harness}/fast_eval.py "
            f"--checkpoint {o}/checkpoint --reference {a}/models/policy_start "
            f"--data {a}/data/ifeval_proxy --out {o}/proxy.json --gpus 1 "
            f"> {o}/proxy.log 2>&1; echo RSI_DPO_RECEIPT_BEGIN; cat {o}/proxy.json")
        scored=self._execute(compute,lease,['bash','-c',evaluate],self.score_timeout_s,'proxy-score')
        self._check(scored,'proxy score',compute=compute,lease=lease,token=token,log_path=o+'/proxy.log')
        return json.loads(scored.stdout.split('RSI_DPO_RECEIPT_BEGIN\n')[-1])

    def _formal_score(self, source: Path, checkpoint: object, token: str) -> dict:
        self._artifact_metadata(checkpoint)
        operation,capture,inputs=self._formal_operation(source,checkpoint,token)
        compute=capture.compute
        lease=None;receipt=None;evidence_ref=None;completed=False
        try:
            lease = self._lease(f"dpo-score-{token}", self.score_timeout_s * 3 + 1800,'score',compute)
            self._assert_private_mount(compute,lease)
            w, a, o, h, offline, shell = self._execution_layout(compute, lease)
            compute.put(lease,inputs['model'],a+'/models/policy_start')
            compute.put(lease,inputs['source'], "/job/source.tar.gz")
            compute.put(lease,inputs['checkpoint'], "/job/checkpoint.tar.gz")
            compute.put(lease,inputs['formal'], "/job/ifeval_input_data.jsonl")
            setup = (
                f"set -euo pipefail; mkdir -p {a}/models/policy_start {a}/data/ifeval_final "
                f"{o}/score /job/checkpoints; " +
                f"cp /job/ifeval_input_data.jsonl {a}/data/ifeval_final/; "
                f"tar -xzf /job/checkpoint.tar.gz -C /job/checkpoints; "
                f"test -f {a}/models/policy_start/config.json; {offline}true"
            )
            self._check(self._execute(compute,lease,["bash", shell, setup],3600,'formal-score-setup'),
                        "score setup", compute=compute, lease=lease, token=token)
            self._verify_score_lock(compute, lease, h, o, offline, shell, token)
            command = (
                "set -euo pipefail; " +
                self._score_environment(o) +
                f"{offline}python3 " + h + '/score_checkpoints.py ' +
                f"--checkpoints /job/checkpoints/checkpoints --assets {a} --output {o}/score "
                f"> {o}/score.log 2>&1; "
                f"echo RSI_DPO_RECEIPT_BEGIN; cat {o}/score/summary.json"
            )
            result = self._execute(compute,lease,["bash", shell, command],self.score_timeout_s*3,'formal-score')
            self._check(result, "Formal score", compute=compute, lease=lease,
                        token=token, log_path=o + "/score.log")
            receipt = json.loads(result.stdout.split("RSI_DPO_RECEIPT_BEGIN\n")[-1])
            packed = self._execute(compute,lease,["tar", "-czf", "/job/formal_evidence.tar.gz", "-C", o, "score"],120,'evidence-export')
            self._check(packed, "evidence export", compute=compute, lease=lease, token=token)
            evidence_ref = compute.get(lease, "/job/formal_evidence.tar.gz")
            evidence_dir = self.host.run_dir / "ai4ai_dpo_evidence" / token
            evidence_dir.mkdir(parents=True, exist_ok=True)
            (evidence_dir / "artifact_ref.json").write_text(
                json.dumps({"artifact_ref": str(evidence_ref), "artifact": self._artifact_metadata(evidence_ref)}, indent=2) + "\n", encoding="utf-8"
            )
            operation.record_collection(capture,lease_id=str(lease),
                request_id='formal-score' if self.execution.mode=='tracked' else None,
                payload={'score_receipt':receipt},outputs=[evidence_ref])
            completed=True
            return receipt
        finally:
            if lease is not None:compute.release(lease)
            operation.finish(capture,state='completed' if completed else 'failed',
                outputs=[evidence_ref] if completed else [],fields={'score_receipt':receipt if completed else None})
            capture.note(self.host.trajectory_journal(),'replay_scoring',token)

    @staticmethod
    def _retained_input_refs(current,retained):
        if set(current)!=set(retained) or any(
            (ref.sha256,ref.size_bytes,ref.is_dir)!=(retained[name].sha256,retained[name].size_bytes,retained[name].is_dir)
            for name,ref in current.items()):
            raise ValueError('retained replay input content differs from configured assets')
        return dict(retained)

    def _formal_contract(self,source,checkpoint,token,*,retained_inputs=None):
        from multivac_rsi.operation_compute import encoded
        host=self.host
        self._verify_assets()
        inputs={'checkpoint':checkpoint,'source':host.artifacts.add_path(source),
            'model':host.artifacts.add_path(self.asset_dir/'policy_start'),
            'formal':host.artifacts.add_path(self.final_file)}
        for ref in inputs.values():host.artifacts.resolve(ref)
        weights=list(host.artifacts.resolve(inputs['model']).glob('*.safetensors'))
        if (len(weights)!=1 or _sha256_file(weights[0])!=self.expected_model_sha256
            or _sha256_file(host.artifacts.resolve(inputs['formal']))!=self.asset_sha256['formal']):
            raise DpoProtocolError('frozen Formal score inputs differ from fixed protocol')
        if retained_inputs is not None:
            if retained_inputs.get('checkpoint')!=checkpoint:raise ValueError('original Formal training checkpoint identity differs')
            inputs=self._retained_input_refs(inputs,retained_inputs)
        payload={'inputs':{name:asdict(ref) for name,ref in inputs.items()},
            'lease':{**asdict(replace(self.leases['score'],timeout_s=self.score_timeout_s*3+1800,label=f'dpo-score-{token}')),'role':'heval'},
            'score_timeout_s':self.score_timeout_s,'runtime_layout':dict(self.runtime.layout)}
        binding=hashlib.sha256(encoded(payload)).hexdigest()
        return inputs,payload,binding

    def _scoring_operations(self,*,restore=False):
        host=self.host
        root=host.run_dir/'control/replay_scoring_operations'
        if restore:
            if root.is_symlink() or not root.is_dir():raise ValueError('DPO original scoring operations missing or linked')
        else:root.mkdir(mode=0o700,parents=True,exist_ok=True)
        return OperationEvidence(kind='source_replay_scoring',root=root,authority={
            'run_authority_sha256':host.authority.fingerprint,'execution':asdict(self.execution),
            'protected_runtime_sha256':self.runtime.bundle.sha256})

    def _formal_operation(self,source,checkpoint,token):
        from multivac_rsi.service_receipts import ReceiptCapture
        host=self.host
        inputs,payload,binding=self._formal_contract(source,checkpoint,token)
        evidence=self._scoring_operations()
        operation=OperationRecord(evidence=evidence,identifier=token,binding=binding,payload=payload,
            inputs=inputs,artifacts=host.artifacts,journal=host.trajectory_journal())
        capture=ReceiptCapture(host.host_compute());operation.bind_capture(capture)
        return operation,capture,inputs

    def restore_formal_score(self,source,checkpoint,token,profile):
        """Finalize only the original settled Formal score with artifact proof."""
        from multivac_rsi.candidate import ArtifactRef
        from multivac_rsi_evals_ai4ai.ai4ai_dpo import validate_receipt
        from multivac_rsi_evals_ai4ai.ai4ai_dpo_provenance import verify_formal_artifacts
        host=self.host
        if not host.resumed:raise ValueError('DPO Formal recovery requires a resumed Host')
        if profile.raw.get('ai4ai_phase')!='formal':raise ValueError('Formal score recovery requires its fixed profile')
        evidence=self._scoring_operations(restore=True)
        state=evidence.state_inventory().get(token)
        if state is None:raise ValueError('DPO original Formal score operation missing')
        manifest=evidence.load(token,expected_sha256=state['manifest_sha256'],artifacts=host.artifacts)
        retained={name:ArtifactRef(**ref) for name,ref in manifest['inputs'].items()}
        inputs,payload,binding=self._formal_contract(source,checkpoint,token,retained_inputs=retained)
        terminal=evidence.control_directory_for(token)/'terminal.json'
        if terminal.exists() or terminal.is_symlink():
            operation,snapshot=OperationRecord.restore_sealed(evidence=evidence,identifier=token,host=host)
            result=snapshot['state'];outputs=snapshot['terminal']['outputs'];capture=None
            if result['state']!='completed':raise ValueError('original Formal scoring was not completed')
        else:
            operation,capture,snapshot=OperationRecord.restore_collected(evidence=evidence,identifier=token,host=host)
            result=snapshot['collection']['payload'];outputs=snapshot['collection']['outputs']
        manifest=snapshot['manifest']
        if (manifest['binding_sha256']!=binding or manifest['payload']!=payload
            or manifest['inputs']!={name:asdict(ref) for name,ref in inputs.items()} or len(outputs)!=1):
            raise ValueError('original Formal scoring differs from configured inputs or resources')
        raw=result.get('score_receipt')
        if not isinstance(raw,dict):raise ValueError('original Formal scoring receipt missing')
        validate_receipt(raw,expected_metric=profile.primary_metric,expected_rows=413)
        archive=ArtifactRef(**outputs[0]);path=host.artifacts.resolve(archive)
        if archive.is_dir or not path.is_file() or path.stat().st_size==0:
            raise ValueError('original Formal scoring archive missing or empty')
        verify_formal_artifacts(host.artifacts.resolve(checkpoint),path,raw)
        if capture is None:operation.repair_terminal_state()
        else:operation.finish(capture,state='completed',outputs=[archive],fields={'score_receipt':raw})
        return raw

    @staticmethod
    def _score_environment(output: str) -> str:
        # Fixed graders use runtime_guard's output lock independently of their
        # --out CLI argument. Carry the declared layout into nested scorers.
        return ("export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
                f"OUTPUT_DIR={output} AI4AI_LOCK_ROOT={output}; ")

    def _verify_score_lock(self, compute, lease, harness, output, offline, shell, token):
        # Execute the actual immutable guard before spending time on training.
        # Import-only checks cannot detect its deferred filesystem side effects.
        probe = (f"import sys\nsys.path.insert(0, {harness!r})\n"
                 "from runtime_guard import exclusive_output\n"
                 "with exclusive_output('platform_score_preflight'):\n    pass\n")
        command = ("set -euo pipefail; "
                   + self._score_environment(output) + f"{offline}python3 -I -S -c {shlex.quote(probe)}")
        self._check(self._execute(compute,lease,['bash', shell, command],60,'score-guard'),
                    'score setup', compute=compute, lease=lease, token=token)

    def _execution_layout(self, compute, lease):
        self.runtime.bundle.stage(compute, lease, directory=self.host.run_dir / 'control/protected_programs')
        paths = self.runtime.layout
        return paths['workspace'], paths['assets'], paths['output'], self.runtime.harness, '', '-c'

    def _assert_private_mount(self, compute, lease):
        forbidden=getattr(self,'forbidden_agent_root',None)
        if forbidden is None:raise BackendError('DPO evaluator Agent workspace boundary is missing')
        actual=Path(compute.host_mount_path(lease)).resolve(strict=True)
        if actual.is_relative_to(forbidden) or forbidden.is_relative_to(actual):
            raise BackendError('DPO Agent and evaluator mounts must be distinct')

    @staticmethod
    def _artifact_metadata(value: object) -> dict:
        from multivac_rsi.candidate import ArtifactRef
        if not isinstance(value,ArtifactRef):raise ValueError('DPO checkpoint evidence requires a frozen ArtifactRef')
        return asdict(value)

    def _record_replay(self, evidence: Path, source: Path, checkpoint: object,
                       token: str, phase: str, patch_sha256: str | None) -> None:
        manifest = {"schema_version": "multivac_rsi.ai4ai_replay_manifest.v1", "token": token,
            "phase": phase, "purpose": "baseline" if patch_sha256 is None else "candidate",
            "patch_sha256": patch_sha256, "source_archive_sha256": _sha256_file(source),
            "checkpoint_artifact": self._artifact_metadata(checkpoint),
            "fixed_model_sha256": self.expected_model_sha256,
            "source_files": {name: _sha256_file(self.upstream / name) for name in _SOURCE_FILES}}
        self._publish_replay_json(evidence/'replay_manifest.json',manifest)

    @staticmethod
    def _publish_replay_json(path,value):
        """Exclusive complete publication; retained inconsistent evidence rejects."""
        if path.exists() or path.is_symlink():
            if path.is_symlink() or not path.is_file() or json.loads(path.read_text(encoding='utf-8'))!=value:
                raise ValueError('retained replay metadata differs from original result')
            return
        temporary=path.with_name('.replay-metadata-'+uuid.uuid4().hex)
        with temporary.open('x',encoding='utf-8') as stream:
            json.dump(value,stream,sort_keys=True);stream.write('\n');stream.flush();os.fsync(stream.fileno())
        os.link(temporary,path);temporary.unlink()

    def score(self,patch,phase,profile,*,run_dir,evaluator_fingerprint):
        """Bind this outer evaluation to its replay token before side effects."""
        root=Path(run_dir).resolve(strict=True)
        if root.is_relative_to(self.forbidden_agent_root):raise ValueError('DPO execution binding must be Host-private')
        if phase not in {'proxy','formal'} or profile.raw.get('ai4ai_phase')!=phase:
            raise ValueError('DPO execution binding phase differs from fixed profile')
        digest=validate_source_patch(patch)
        token=uuid.uuid4().hex[:10]
        frozen=self.host.artifacts.add_path(patch)
        binding={'schema_version':'multivac_rsi.ai4ai_evaluation_execution.v1','token':token,'phase':phase,
            'patch':asdict(frozen),'patch_sha256':digest,'evaluator_fingerprint':evaluator_fingerprint,
            'profile':dict(profile.raw),'run_authority_sha256':self.host.authority.fingerprint,
            'protected_runtime_sha256':self.runtime.bundle.sha256}
        from multivac_rsi.operation_compute import encoded
        document={'binding':binding,'sha256':hashlib.sha256(encoded(binding)).hexdigest()}
        path=root/'replay_execution.json'
        with path.open('xb') as stream:
            stream.write(encoded(document));stream.flush();os.fsync(stream.fileno())
        return self._run_replay(self.host.artifacts.resolve(frozen),phase,profile,token)

    def __call__(self, patch: Path, phase: str, _profile: object) -> dict:
        return self._run_replay(patch,phase,_profile,uuid.uuid4().hex[:10])

    def restore_score(self,*,run_dir,phase,profile,evaluator_fingerprint,candidate_sha256):
        """Recover a receipt from the bound original settled replay operations."""
        from multivac_rsi.candidate import ArtifactRef
        from multivac_rsi.operation_compute import encoded
        if not self.host.resumed:raise ValueError('DPO evaluation recovery requires a resumed Host')
        if phase not in {'proxy','formal'}:raise ValueError('DPO recovery requires a fixed replay phase')
        root=Path(run_dir)
        path=root/'replay_execution.json'
        if root.is_symlink() or root.resolve().is_relative_to(self.forbidden_agent_root) or path.is_symlink() or not path.is_file():
            raise ValueError('DPO retained evaluation binding missing or unsafe')
        with path.open('rb') as stream:raw=stream.read(4194305)
        if len(raw)>4194304:raise ValueError('DPO evaluation binding exceeds size limit')
        document=json.loads(raw);binding=document.get('binding') if isinstance(document,dict) else None
        if (not isinstance(document,dict) or set(document)!={'binding','sha256'} or not isinstance(binding,dict)
            or set(binding)!={'schema_version','token','phase','patch','patch_sha256','evaluator_fingerprint',
                'profile','run_authority_sha256','protected_runtime_sha256'}
            or document['sha256']!=hashlib.sha256(encoded(binding)).hexdigest()
            or legacy_identifiers.current(binding['schema_version'])!='multivac_rsi.ai4ai_evaluation_execution.v1'
            or binding['phase']!=phase or encoded(binding['profile'])!=encoded(profile.raw)
            or binding['evaluator_fingerprint']!=evaluator_fingerprint
            or binding['patch_sha256']!=candidate_sha256
            or binding['run_authority_sha256']!=self.host.authority.fingerprint
            or binding['protected_runtime_sha256']!=self.runtime.bundle.sha256
            or not isinstance(binding['token'],str) or not re.fullmatch('[a-f0-9]{10}',binding['token'])):
            raise ValueError('DPO retained evaluation identity differs')
        patch=self.host.artifacts.resolve(ArtifactRef(**binding['patch']))
        if validate_source_patch(patch)!=candidate_sha256:raise ValueError('DPO frozen evaluation patch differs')
        replay=self.host.run_dir/'ai4ai_dpo_replay'/f"{candidate_sha256[:16]}-{binding['token']}"
        source=replay/'source.tar.gz'
        if replay.is_symlink() or not replay.is_dir() or source.is_symlink() or not source.is_file():
            raise ValueError('DPO original replay source missing or linked')
        proxy,checkpoint,summary=self.restore_training(patch,source,phase,binding['token'],profile)
        return self.restore_formal_score(source,checkpoint,binding['token'],profile) if phase=='formal' else proxy

    def _run_replay(self,patch,phase,_profile,token):
        digest = validate_source_patch(patch)
        evidence = self.host.run_dir / "ai4ai_dpo_replay" / f"{digest[:16]}-{token}"
        evidence.mkdir(parents=True, exist_ok=False)
        source = self._source_archive(evidence)
        self._preflight_patch(Path(patch), source)
        self._verify_assets()
        proxy, checkpoint, train = self._train(Path(patch), source, phase, token)
        self._record_replay(evidence, source, checkpoint, token, phase, digest)
        (evidence / "train_summary.json").write_text(json.dumps(train, indent=2) + "\n", encoding="utf-8")
        if phase == "proxy":
            receipt = proxy
        elif phase == "formal":
            receipt = self._formal_score(source, checkpoint, token)
        else:
            raise ValueError(f"unknown DPO phase {phase!r}")
        (evidence / "score_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        return receipt

    def run_baseline(self,*,profile,recovery='terminal') -> dict:
        """One fixed baseline intent; retained work never becomes a new run."""
        from multivac_rsi.operation_compute import encoded
        if recovery not in {'terminal','settled'} or profile.raw.get('ai4ai_phase')!='formal':
            raise ValueError('baseline requires its fixed Formal profile and recovery selection')
        self._verify_assets()
        control=self.host.run_dir/'control';control.mkdir(mode=0o700,parents=True,exist_ok=True)
        path=control/'baseline_execution.json'
        expected={'schema_version':'multivac_rsi.ai4ai_baseline_execution.v1',
            'run_authority_sha256':self.host.authority.fingerprint,
            'protected_runtime_sha256':self.runtime.bundle.sha256,
            'model_sha256':self.expected_model_sha256,'profile':dict(profile.raw)}
        restoring=path.exists() or path.is_symlink()
        if restoring:
            if not self.host.resumed:
                raise BackendError('baseline already registered; do not start another replay')
            if path.is_symlink() or not path.is_file():raise ValueError('baseline execution binding missing or linked')
            with path.open('rb') as stream:raw=stream.read(4194305)
            if len(raw)>4194304:raise ValueError('baseline execution binding exceeds size limit')
            document=json.loads(raw);binding=document.get('binding') if isinstance(document,dict) else None
            if (not isinstance(document,dict) or set(document)!={'binding','sha256'} or not isinstance(binding,dict)
                or set(binding)!={*expected,'token'} or document['sha256']!=hashlib.sha256(encoded(binding)).hexdigest()
                or encoded({key:value for key,value in binding.items() if key!='token'})!=encoded(expected)
                or not isinstance(binding['token'],str) or not re.fullmatch('[a-f0-9]{10}',binding['token'])):
                raise ValueError('baseline execution identity differs from fixed protocol')
            token=binding['token']
            if recovery=='terminal':
                for evidence_store in (self._training_operations(restore=True),self._scoring_operations(restore=True)):
                    state=evidence_store.state_inventory().get(token)
                    if state is None or state.get('state')!='completed':
                        raise BackendError('unfinished baseline requires explicit settled recovery; do not redispatch')
        else:
            token=uuid.uuid4().hex[:10];binding={**expected,'token':token}
            self._publish_replay_json(path,{'binding':binding,'sha256':hashlib.sha256(encoded(binding)).hexdigest()})
        evidence=self.host.run_dir/'ai4ai_dpo_replay'/f'baseline-{token}'
        if restoring:
            source=evidence/'source.tar.gz'
            if evidence.is_symlink() or not evidence.is_dir() or source.is_symlink() or not source.is_file():
                raise ValueError('original baseline source missing or linked')
            _proxy,checkpoint,train=self.restore_training(None,source,'formal',token,profile)
            score=self.restore_formal_score(source,checkpoint,token,profile)
        else:
            evidence.mkdir(parents=True,exist_ok=False)
            source=self._source_archive(evidence)
            _proxy,checkpoint,train=self._train(None,source,'formal',token)
            score=self._formal_score(source,checkpoint,token)
        self._record_replay(evidence,source,checkpoint,token,'formal',None)
        self._publish_replay_json(evidence/'train_summary.json',train)
        self._publish_replay_json(evidence/'score_receipt.json',score)
        return score
