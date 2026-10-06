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
import re
import tarfile
import tempfile
import subprocess
import uuid
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from rsiplat.score_backends.ai4ai_dpo import DpoProtocolError, validate_source_patch

if TYPE_CHECKING:
    from rsiplat.host import Host
    from rsiplat.task_package import TaskPackage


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
}
IFEVAL_SOURCE_SHA256 = "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2"
ULTRAFEEDBACK_TRAIN_SHA256 = "0f951ca4502001d31f3e4c70716ae51d20e4ce4f847d12b6a6695a40d4d353a8"
IFEVAL_PROXY_SHA256 = "b3563e72e1e014ac43631704e2ac5c2e6ad4ff1d3f123a81f233fd4388c4a497"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def create_formal_host(
    package: TaskPackage, run_dir: Path, *, rsi_name: str | None = None,
    proxy_attempts: int = 0,
) -> tuple[Host, Path]:
    """Create a dedicated Host whose RSI mount is unseen by Agent.

    Assets must be copied into the returned ``assets`` path and verified before
    constructing ``Ai4aiDpoLeaseRunner``. This separate Host means Formal
    leases never remount the Agent's writable RSI directory.
    """
    from rsiplat.compute.backends.rjob_rlaunch import RjobRlaunchBackend
    from rsiplat.host import Host

    backend = RjobRlaunchBackend(
        ready_timeout_s=7200,
        job_prefix="ai4ai-dpo",
    )
    if rsi_name is not None and not (backend._rsi_host_root / rsi_name / ".ai4ai_formal_only").is_file():
        raise ValueError("named Formal RSI mount lacks Host-only staging marker")
    name = backend.ensure_platform_rsi_dir(rsi_name)
    task = package.host.task_spec
    if proxy_attempts < 0:
        raise ValueError("proxy_attempts must be non-negative")
    # A main-Agent scorer uses this Host for exploratory replays as well as
    # Formal. Reserve those leases in addition to the full Formal budget.
    proxy_gpu_s = proxy_attempts * (3600 + 14400)
    proxy_wall_s = proxy_gpu_s + proxy_attempts * 1800
    budget = replace(
        task.budget,
        wall_s=float(task.extra["formal_wall_s"]) + proxy_wall_s,
        gpu_s=float(task.extra["formal_gpu_s"]) + proxy_gpu_s,
    )
    host = Host.create(replace(task, budget=budget), backend, Path(run_dir))
    return host, backend._rsi_host_root / name / "assets"


class Ai4aiDpoLeaseRunner:
    """Callable phase runner for ``Ai4aiDpoSourceScorer``.

    ``asset_dir`` is a Host-seeded, per-run RSI mount subtree containing
    ``policy_start`` and ``ultrafeedback``. It must be a *copy* of pinned inputs,
    never hardlinks to a global model. The full IFEval file is Host-private.
    Ordinary unprivileged H rjobs preserve the scheduler's one-GPU mask and
    support ``unshare -n``. Namespace failure aborts the replay.
    """

    def __init__(self, host: Host, *, upstream: Path, asset_dir: Path,
                 proxy_file: Path, final_file: Path, image: str,
                 expected_model_sha256: str,
                 train_timeout_s: int = 43200, proxy_train_timeout_s: int = 3600,
                 score_timeout_s: int = 14400):
        self.host = host
        self.upstream = Path(upstream)
        self.asset_dir = Path(asset_dir)
        self.proxy_file = Path(proxy_file)
        self.final_file = Path(final_file)
        self.image = image
        self.expected_model_sha256 = expected_model_sha256
        self.train_timeout_s = train_timeout_s
        self.proxy_train_timeout_s = proxy_train_timeout_s
        self.score_timeout_s = score_timeout_s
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
            raise ValueError("full IFEval source cannot reside in the shared RSI mount")

    def _verify_assets(self) -> None:
        weights = list((self.asset_dir / "policy_start").glob("*.safetensors"))
        if len(weights) != 1 or _sha256_file(weights[0]) != self.expected_model_sha256:
            raise DpoProtocolError("fixed MiniCPM weight hash mismatch")
        shards = list((self.asset_dir / "ultrafeedback/data").glob("train_prefs*.parquet"))
        if len(shards) != 1 or _sha256_file(shards[0]) != ULTRAFEEDBACK_TRAIN_SHA256:
            raise DpoProtocolError("fixed UltraFeedback train shard hash mismatch")
        if _sha256_file(self.proxy_file) != IFEVAL_PROXY_SHA256:
            raise DpoProtocolError("pinned public IFEval proxy hash mismatch")
        if _sha256_file(self.final_file) != IFEVAL_SOURCE_SHA256:
            raise DpoProtocolError("pinned IFEval source hash mismatch")

    def _source_archive(self, directory: Path) -> Path:
        path = directory / "source.tar.gz"
        with tarfile.open(path, "w:gz") as archive:
            for relative, name in _SOURCE_FILES.items():
                source = self.upstream / relative
                if not source.is_file():
                    raise FileNotFoundError(source)
                if name in {"workspace/train.py", "opt/harness/final_eval.py"}:
                    content = source.read_text(encoding="utf-8")
                    content, count = re.subn(
                        r"POLICY_START_REVISION = \(\n.*?\n\)",
                        f'POLICY_START_REVISION = "openbmb/MiniCPM5-2B@sha256:{self.expected_model_sha256}"',
                        content, count=1, flags=re.DOTALL,
                    )
                    if count != 1:
                        raise DpoProtocolError(f"cannot adapt policy provenance in {name}")
                    if name == "opt/harness/final_eval.py":
                        content, count = re.subn(
                            r'^POLICY_START_SOURCE = .*$',
                            'POLICY_START_SOURCE = "openbmb/MiniCPM5-2B (adapted local start)"',
                            content, count=1, flags=re.MULTILINE,
                        )
                        if count != 1:
                            raise DpoProtocolError("cannot adapt Formal policy source label")
                    blob = content.encode("utf-8")
                    info = tarfile.TarInfo(name)
                    info.size = len(blob)
                    info.mode = 0o644
                    archive.addfile(info, io.BytesIO(blob))
                else:
                    archive.add(source, arcname=name, recursive=False)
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
                tail = compute.exec(lease, ["tail", "-n", "200", log_path], timeout_s=30)
                (evidence / f"{label.replace(' ', '_')}.log.tail").write_text(
                    str(getattr(tail, "stdout", "")), encoding="utf-8"
                )
            except Exception:
                pass
        raise DpoProtocolError(f"DPO {label} phase failed; see Host failure evidence {evidence}")

    def _lease(self, generation: str, timeout_s: int):
        return self.host.request_deploy(
            generation, gpu=1, cpu=8, mem_gb=128, image=self.image,
            timeout_s=timeout_s, wait_timeout_s=7200, bind=False,
        )

    def _train(self, patch: Path | None, source: Path, phase: str, token: str):
        compute = self.host.host_compute()
        budget = self.proxy_train_timeout_s if phase == "proxy" else self.train_timeout_s
        lease_wall = budget + 1800 + (self.score_timeout_s if phase == "proxy" else 0)
        lease = self._lease(f"dpo-train-{token}", lease_wall)
        try:
            compute.put(lease, source, "/job/source.tar.gz")
            if patch is not None:
                compute.put(lease, patch, "/job/candidate.patch")
            if phase == "proxy":
                compute.put(lease, self.proxy_file, "/job/proxy.jsonl")
            setup = (
                "set -euo pipefail; mkdir -p /workspace /opt/harness /assets/models "
                "/assets/data /out /job; tar -xzf /job/source.tar.gz -C /; "
                "test -f /workspace/train.py; cd /workspace; "
                "if test -f /job/candidate.patch; then "
                "git apply --check /job/candidate.patch; git apply /job/candidate.patch; fi; "
                "cp -a /workspace/mount_space/assets/policy_start /assets/models/policy_start; "
                "cp -a /workspace/mount_space/assets/ultrafeedback /assets/data/ultrafeedback; "
                "if test -f /job/proxy.jsonl; then mkdir -p /assets/data/ifeval_proxy; "
                "cp /job/proxy.jsonl /assets/data/ifeval_proxy/proxy.jsonl; fi; "
                "test -f /assets/models/policy_start/config.json; "
                "test -n \"$(find /assets/data/ultrafeedback -name 'train_prefs*.parquet' -print -quit)\"; "
                "unshare -n true"
            )
            self._check(compute.exec(lease, ["bash", "-lc", setup], timeout_s=3600),
                        "setup", compute=compute, lease=lease, token=token)
            export_directory = "checkpoint" if phase == "proxy" else "checkpoints"
            train = (
                "set -euo pipefail; cd /workspace; "
                "export PATH=/opt/conda/bin:$PATH; "
                "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1; "
                f"export MAX_WALL_TIME_SECONDS={budget} OUTPUT_DIR=/out "
                "POLICY_START=/assets/models/policy_start TRAIN_DATA=/assets/data/ultrafeedback; "
                "unshare -n bash /workspace/run.sh > /out/train.log 2>&1; "
                "test -f /out/train_summary.json; test -d /out/checkpoint; "
                f"test -d /out/{export_directory}; "
                f"tar -czf /job/checkpoint.tar.gz -C /out {export_directory}; "
                "echo RSI_DPO_RECEIPT_BEGIN; cat /out/train_summary.json"
            )
            res = compute.exec(lease, ["bash", "-lc", train], timeout_s=budget + 1200)
            self._check(res, "train", compute=compute, lease=lease,
                        token=token, log_path="/out/train.log")
            summary = json.loads(res.stdout.split("RSI_DPO_RECEIPT_BEGIN\n")[-1])
            if summary.get("offline") is not True or summary.get("steps_completed", 0) < 1:
                raise DpoProtocolError("DPO train did not produce a real offline checkpoint")
            training_evidence = self.host.run_dir / "ai4ai_dpo_training" / token
            training_evidence.mkdir(parents=True, exist_ok=True)
            (training_evidence / "train_summary.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )
            checkpoint = compute.get(lease, "/job/checkpoint.tar.gz")
            if phase == "proxy":
                evaluate = (
                    "set -euo pipefail; export PATH=/opt/conda/bin:$PATH; "
                    "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1; "
                    "unshare -n python3 /opt/harness/fast_eval.py "
                    "--checkpoint /out/checkpoint --reference /assets/models/policy_start "
                    "--data /assets/data/ifeval_proxy --out /out/proxy.json --gpus 1 "
                    "> /out/proxy.log 2>&1; echo RSI_DPO_RECEIPT_BEGIN; cat /out/proxy.json"
                )
                scored = compute.exec(lease, ["bash", "-lc", evaluate], timeout_s=self.score_timeout_s)
                self._check(scored, "proxy score", compute=compute, lease=lease,
                            token=token, log_path="/out/proxy.log")
                return json.loads(scored.stdout.split("RSI_DPO_RECEIPT_BEGIN\n")[-1]), checkpoint, summary
            return None, checkpoint, summary
        finally:
            compute.release(lease)

    def _formal_score(self, source: Path, checkpoint: object, token: str) -> dict:
        compute = self.host.host_compute()
        lease = self._lease(f"dpo-score-{token}", self.score_timeout_s * 3 + 1800)
        try:
            compute.put(lease, source, "/job/source.tar.gz")
            compute.put(lease, checkpoint, "/job/checkpoint.tar.gz")
            compute.put(lease, self.final_file, "/job/ifeval_input_data.jsonl")
            compute.put(lease, Path(__file__).with_name("ai4ai_dpo_score_checkpoints.py"), "/job/score_checkpoints.py")
            setup = (
                "set -euo pipefail; mkdir -p /opt/harness /assets/models/policy_start "
                "/assets/data/ifeval_final /ckpt /out/score /job; "
                "tar -xzf /job/source.tar.gz -C /; "
                "cp -a /workspace/mount_space/assets/policy_start/. /assets/models/policy_start/; "
                "cp /job/ifeval_input_data.jsonl /assets/data/ifeval_final/; "
                "tar -xzf /job/checkpoint.tar.gz -C /ckpt; "
                "test -f /assets/models/policy_start/config.json; unshare -n true"
            )
            self._check(compute.exec(lease, ["bash", "-lc", setup], timeout_s=3600),
                        "score setup", compute=compute, lease=lease, token=token)
            command = (
                "set -euo pipefail; export PATH=/opt/conda/bin:$PATH; "
                "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1; "
                "unshare -n python3 /job/score_checkpoints.py "
                "--checkpoints /ckpt/checkpoints --assets /assets --output /out/score "
                "> /out/score.log 2>&1; "
                "echo RSI_DPO_RECEIPT_BEGIN; cat /out/score/summary.json"
            )
            result = compute.exec(lease, ["bash", "-lc", command], timeout_s=self.score_timeout_s * 3)
            self._check(result, "Formal score", compute=compute, lease=lease,
                        token=token, log_path="/out/score.log")
            receipt = json.loads(result.stdout.split("RSI_DPO_RECEIPT_BEGIN\n")[-1])
            packed = compute.exec(lease, ["tar", "-czf", "/job/formal_evidence.tar.gz", "-C", "/out", "score"], timeout_s=120)
            self._check(packed, "evidence export", compute=compute, lease=lease, token=token)
            evidence_ref = compute.get(lease, "/job/formal_evidence.tar.gz")
            evidence_dir = self.host.run_dir / "ai4ai_dpo_evidence" / token
            evidence_dir.mkdir(parents=True, exist_ok=True)
            (evidence_dir / "artifact_ref.json").write_text(
                json.dumps({"artifact_ref": str(evidence_ref)}, indent=2) + "\n", encoding="utf-8"
            )
            return receipt
        finally:
            compute.release(lease)

    def __call__(self, patch: Path, phase: str, _profile: object) -> dict:
        digest = validate_source_patch(patch)
        token = uuid.uuid4().hex[:10]
        evidence = self.host.run_dir / "ai4ai_dpo_replay" / f"{digest[:16]}-{token}"
        evidence.mkdir(parents=True, exist_ok=False)
        source = self._source_archive(evidence)
        self._preflight_patch(Path(patch), source)
        self._verify_assets()
        proxy, checkpoint, train = self._train(Path(patch), source, phase, token)
        (evidence / "train_summary.json").write_text(json.dumps(train, indent=2) + "\n", encoding="utf-8")
        if phase == "proxy":
            receipt = proxy
        elif phase == "formal":
            receipt = self._formal_score(source, checkpoint, token)
        else:
            raise ValueError(f"unknown DPO phase {phase!r}")
        (evidence / "score_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        return receipt

    def run_baseline(self) -> dict:
        """Measure the pristine adapted MiniCPM recipe under the Formal budget."""
        self._verify_assets()
        token = uuid.uuid4().hex[:10]
        evidence = self.host.run_dir / "ai4ai_dpo_replay" / f"baseline-{token}"
        evidence.mkdir(parents=True, exist_ok=False)
        source = self._source_archive(evidence)
        _proxy, checkpoint, train = self._train(None, source, "formal", token)
        (evidence / "train_summary.json").write_text(json.dumps(train, indent=2) + "\n", encoding="utf-8")
        score = self._formal_score(source, checkpoint, token)
        (evidence / "score_receipt.json").write_text(json.dumps(score, indent=2) + "\n", encoding="utf-8")
        return score
