"""Layer 3: Decoupled multivac_rsi task-evaluation plugins for SpatialRT (Route 1 Nav3D & Route 2 Isaac Lab).

Key properties:
- Pure-CUDA compute ONLY: `REQUIRED_DEVICES = ()` (NO `egl` device required — runs on
  standard public compute GPU pools without opening graphics contexts or triggering Xid 109).
- Normal platform GPU lease dispatch: scores every candidate on a leased `Role.HEVAL`
  GPU unit (e.g. `rjob` H200) via `compute.request_ready` / `put` / `exec` / `get` / `release`,
  never running CUDA on the CPU control host.
- Mode A compatible: accepts `agent_harness` candidates containing `harness.py` plus optional
  self-trained PyTorch/VLA weights (`policy.pt` / `model.pt` / `checkpoint.pt`), as well as `weights`.
- Strict train vs held-out split separation: `collector.py` only allows `train`, while
  `evaluation.py` scores isolated `dev` / `validation` / `test` splits.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

from .unit_eval import evaluate_unit

CANDIDATE_KINDS = ("agent_harness", "weights")
REQUIRED_DEVICES: tuple[str, ...] = ()
FEEDBACK_MODES = ("aggregate", "per_task", "none")
PLUGIN_DIR = Path(__file__).resolve().parent
UNIT_ROOT = "/job"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def candidate_digest(path: str | Path) -> str:
    root = Path(path)
    if root.is_file():
        return _sha256_bytes(root.read_bytes())
    h = hashlib.sha256()
    for p in sorted(f for f in root.rglob("*") if f.is_file()):
        rel = p.relative_to(root).as_posix().encode("utf-8")
        h.update(rel + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def validate_candidate(
    path: str | Path,
    *,
    candidate_kind: str = "agent_harness",
    max_bytes: int = 2 * 1024 * 1024 * 1024,
) -> None:
    root = Path(path)
    if not root.exists():
        raise ValueError(f"SpatialRT candidate path does not exist: {root}")
    if root.is_dir():
        has_harness = (root / "harness.py").is_file()
        has_weights = any((root / n).is_file() for n in ("policy.pt", "model.pt", "checkpoint.pt"))
        if candidate_kind == "agent_harness" and not has_harness:
            raise ValueError(f"agent_harness candidate {root} must include harness.py")
        if candidate_kind == "weights" and not (has_weights or has_harness):
            raise ValueError(f"weights candidate {root} must include policy.pt/model.pt or harness.py")
        total = sum(f.stat().st_size for f in root.rglob("*") if f.is_file())
        if total > max_bytes:
            raise ValueError(f"SpatialRT candidate exceeds size limit ({total} > {max_bytes})")
    elif root.stat().st_size > max_bytes:
        raise ValueError("SpatialRT candidate exceeds size limit")


def evaluator_fingerprint(protocol: Mapping[str, Any]) -> str:
    payload = json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode("utf-8")
    adapter_id = protocol["adapter"]
    return f"{adapter_id}@sha256:{_sha256_bytes(payload)}"


def backend_capabilities(adapter_name: str):
    from multivac_rsi.evaluation_backend import EvaluationCapabilities

    return EvaluationCapabilities(
        name=adapter_name,
        modalities=frozenset({"embodied"}),
        candidate_kinds=frozenset(CANDIDATE_KINDS),
        feedback_modes=frozenset(FEEDBACK_MODES),
        asynchronous=True,
    )


@contextmanager
def _gpu_eval_lease(compute, unit: Mapping[str, Any], label: str):
    from multivac_rsi.compute.lease import LeaseSpec, Role

    lease = compute.request_ready(
        LeaseSpec(
            Role.HEVAL,
            str(unit["image"]),
            int(unit["wall_s"]),
            gpu=1,
            cpu=int(unit["cpu"]),
            mem_gb=int(unit["mem_gb"]),
            label=label,
        ),
        timeout_s=float(unit.get("ready_timeout_s", 7200)),
    )
    try:
        yield lease
    finally:
        compute.release(lease)


def _build_remote_runner_script(
    *,
    python_bin: str,
    keepalive_enabled: bool,
    keepalive_matmul_n: int,
    keepalive_sleep: float,
) -> str:
    ka_block = ""
    if keepalive_enabled:
        ka_block = f"""
cat << "KAEOF" > /job/keepalive.py
import os, signal, time, torch
stop = False
def _h(*_):
    global stop
    stop = True
signal.signal(signal.SIGTERM, _h)
signal.signal(signal.SIGINT, _h)
n = int(os.environ.get("KEEPALIVE_MATMUL_N", "{keepalive_matmul_n}"))
slp = float(os.environ.get("KEEPALIVE_SLEEP", "{keepalive_sleep}"))
a = torch.randn((n, n), device="cuda:0", dtype=torch.bfloat16)
b = torch.randn((n, n), device="cuda:0", dtype=torch.bfloat16)
torch.cuda.synchronize()
while not stop:
    _ = torch.matmul(a, b)
    torch.cuda.synchronize()
    if slp > 0:
        time.sleep(slp)
KAEOF
KEEPALIVE_MATMUL_N={keepalive_matmul_n} KEEPALIVE_SLEEP={keepalive_sleep} setsid "{python_bin}" -u /job/keepalive.py > /job/out/keepalive.log 2>&1 &
KA_PID=$!
sleep 3
"""
    return f"""#!/usr/bin/env bash
set -euo pipefail
_PID1_LD=""; if [ -r /proc/1/environ ]; then _PID1_LD=$(tr "\0" "\n" < /proc/1/environ 2>/dev/null | sed -n "s/^LD_LIBRARY_PATH=//p" | head -n 1 || true); fi
_BASE_LD="/usr/local/nvidia/lib64:/usr/local/nvidia/lib:${{LD_LIBRARY_PATH:-}}"
if [ -n "$_PID1_LD" ]; then
  _CAND_LDS=("$_PID1_LD" "/usr/local/cuda/compat/lib:/usr/local/cuda/compat/lib.real:$_BASE_LD" "$_BASE_LD")
else
  _CAND_LDS=("/usr/local/cuda/compat/lib:/usr/local/cuda/compat/lib.real:$_BASE_LD" "$_BASE_LD")
fi
export LD_LIBRARY_PATH="${{_CAND_LDS[0]}}"
for _ld in "${{_CAND_LDS[@]}}"; do
  if LD_LIBRARY_PATH="$_ld" "{python_bin}" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    export LD_LIBRARY_PATH="$_ld"
    break
  fi
done
if ! "{python_bin}" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  echo "[cuda-diag] LD_LIBRARY_PATH=$LD_LIBRARY_PATH" >&2
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader >&2 || true
  ls -la /usr/local/cuda/compat /usr/local/cuda/compat/lib /dev/nvidia* >&2 || true
  env | grep -iE "CUDA|NVIDIA|LD_" >&2 || true
fi
export NVIDIA_DRIVER_CAPABILITIES=compute,utility
export PYTHONPATH=/job/pkg:${{PYTHONPATH:-}}
mkdir -p /job/out
POWER_CSV=/job/out/power_samples.csv
: > "$POWER_CSV"
SMI=$(command -v nvidia-smi || echo /usr/local/nvidia/bin/nvidia-smi)
KA_PID=""
MON_PID=""
cleanup() {{
  if [ -n "$KA_PID" ]; then
    kill -TERM -"$KA_PID" 2>/dev/null || kill -TERM "$KA_PID" 2>/dev/null || true
    wait "$KA_PID" 2>/dev/null || true
  fi
  if [ -n "$MON_PID" ]; then
    kill -TERM "$MON_PID" 2>/dev/null || true
    wait "$MON_PID" 2>/dev/null || true
  fi
}}
trap cleanup EXIT
(
  while true; do
    "$SMI" --query-gpu=timestamp,power.draw,utilization.gpu,memory.used --format=csv,noheader,nounits >> "$POWER_CSV" 2>/dev/null || true
    sleep 1
  done
) &
MON_PID=$!
{ka_block}
"{python_bin}" -m multivac_rsi_evals_spatialrt.unit_eval /job/unit_spec.json
"""


class SpatialRTScorer:
    """Executes pure-CUDA SpatialRT evaluation inside a leased compute GPU unit (or local fallback in unit tests)."""

    def __init__(
        self,
        host: Any = None,
        eval_host: Any = None,
        *,
        track: str,
        adapter_name: str,
        protocol: Mapping[str, Any],
        unit: Mapping[str, Any],
        forbidden_agent_root: Path | None = None,
    ) -> None:
        self.host = host
        self.eval_host = eval_host
        self.track = track
        self.adapter_name = adapter_name
        self.protocol = dict(protocol)
        self.unit = dict(unit)
        self.forbidden_agent_root = forbidden_agent_root
        self.baseline_reference: Path | None = None
        self._baseline_scores: dict[str, float] = {}

    def _run_remote(self, compute_host, candidate: Path, *, split: str, run_dir: Path) -> dict[str, Any]:
        remote_spec = {
            "track": self.track,
            "split": split,
            "num_episodes": int(self.protocol["num_episodes"]),
            "num_envs": int(self.protocol["num_envs"]),
            "width": int(self.protocol["width"]),
            "height": int(self.protocol["height"]),
            "horizon": int(self.protocol["horizon"]),
            "evaluate_counterfactual": bool(self.protocol.get("evaluate_counterfactual", True)),
            "candidate_path": f"{UNIT_ROOT}/candidate",
            "capsule_path": self.protocol.get("capsule_path"),
            "device": str(self.protocol.get("device", "cuda:0")),
            "output_path": f"{UNIT_ROOT}/out/unit_result.json",
            "power_samples_path": f"{UNIT_ROOT}/out/power_samples.csv",
        }
        spec_path = run_dir / "unit_spec.json"
        spec_path.write_text(json.dumps(remote_spec, indent=2) + "\n", encoding="utf-8")

        runner_script = _build_remote_runner_script(
            python_bin=str(self.unit.get("python", "python3")),
            keepalive_enabled=bool(self.unit.get("keepalive_enabled", True)),
            keepalive_matmul_n=int(self.unit.get("keepalive_matmul_n", 16384)),
            keepalive_sleep=float(self.unit.get("keepalive_sleep", 0.001)),
        )
        runner_path = run_dir / "run_unit.sh"
        runner_path.write_text(runner_script, encoding="utf-8")

        compute = compute_host.host_compute()
        wall = int(self.unit.get("wall_s", 3600))
        with _gpu_eval_lease(compute, self.unit, f"{self.adapter_name}-{split}") as lease:
            compute.put(lease, str(PLUGIN_DIR), f"{UNIT_ROOT}/pkg/multivac_rsi_evals_spatialrt")
            compute.put(lease, str(candidate), f"{UNIT_ROOT}/candidate")
            compute.put(lease, str(spec_path), f"{UNIT_ROOT}/unit_spec.json")
            compute.put(lease, str(runner_path), f"{UNIT_ROOT}/run_unit.sh")
            exec_res = compute.exec(lease, ["bash", f"{UNIT_ROOT}/run_unit.sh"], timeout_s=wall)
            (run_dir / "unit_stdout.txt").write_text(exec_res.stdout[-65536:], encoding="utf-8")
            (run_dir / "unit_stderr.txt").write_text(exec_res.stderr[-65536:], encoding="utf-8")
            if not exec_res.ok:
                rc = getattr(exec_res, "exit_code", getattr(exec_res, "returncode", -1))
                raise RuntimeError(
                    f"SpatialRT GPU unit_eval failed (rc={rc}): "
                    f"{exec_res.stderr[-1000:] or exec_res.stdout[-1000:]}"
                )
            fetched = compute.get(lease, f"{UNIT_ROOT}/out/unit_result.json")
        result_path = Path(compute_host.artifacts.resolve(fetched))
        result = json.loads(result_path.read_text(encoding="utf-8"))
        (run_dir / "unit_result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return result

    def __call__(
        self,
        candidate: Path,
        *,
        split: str,
        run_dir: Path,
        reference: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        candidate = Path(candidate).resolve()
        if reference:
            if self.baseline_reference is not None and candidate != self.baseline_reference.resolve():
                raise ValueError("a reference score must be of the Host-bound reference harness")
        elif self.forbidden_agent_root is not None and candidate.is_relative_to(self.forbidden_agent_root):
            raise ValueError("score the Host-frozen candidate, never the live Agent tree")

        run_dir.mkdir(parents=True, exist_ok=True)
        compute_host = self.eval_host or self.host
        if compute_host is not None:
            result = self._run_remote(compute_host, candidate, split=split, run_dir=run_dir)
        else:
            local_spec = {
                "track": self.track,
                "split": split,
                "num_episodes": int(self.protocol["num_episodes"]),
                "num_envs": int(self.protocol["num_envs"]),
                "width": int(self.protocol["width"]),
                "height": int(self.protocol["height"]),
                "horizon": int(self.protocol["horizon"]),
                "evaluate_counterfactual": bool(self.protocol.get("evaluate_counterfactual", True)),
                "candidate_path": str(candidate),
                "capsule_path": self.protocol.get("capsule_path"),
                "device": str(self.protocol.get("device", "cuda:0")),
                "output_path": str(run_dir / "unit_result.json"),
            }
            (run_dir / "unit_spec.json").write_text(json.dumps(local_spec, indent=2) + "\n", encoding="utf-8")
            result = evaluate_unit(local_spec)

        metrics = dict(result["metrics"])
        if reference:
            self._baseline_scores[split] = float(metrics["success_rate"])
            metrics["success_rate_gain"] = 0.0
        elif split in self._baseline_scores:
            metrics["success_rate_gain"] = round(float(metrics["success_rate"]) - self._baseline_scores[split], 6)

        metadata = {
            "track": self.track,
            "split": split,
            "reference": reference,
            "pure_vision": bool(result.get("pure_vision", True)),
            "physics_backend": result.get("physics_backend"),
            "nominal": result.get("nominal"),
            "counterfactual": result.get("counterfactual"),
            "pure_compute_post": result.get("pure_compute_post"),
            "power_telemetry": result.get("power_telemetry"),
        }
        usage = {
            "wall_s": float((result.get("nominal") or {}).get("wall_s", 0.0))
            + float((result.get("counterfactual") or {}).get("wall_s", 0.0)),
            "fps": float((result.get("nominal") or {}).get("fps", 0.0)),
        }
        return metrics, metadata, usage



def _format_subpass_note(track: str, sub: Mapping[str, Any]) -> str:
    ep = int(sub.get("episodes", 0))
    err = float(sub.get("episode_error_rate", 0.0))
    if track == "nav3d":
        spl = float(sub.get("spl", 0.0))
        coll = float(sub.get("collision_rate", 0.0))
        note = f"ep={ep} spl={spl:.3f} coll={coll:.3f} err={err:.3f}"
    else:
        grasp = float(sub.get("grasp_rate", 0.0))
        note = f"ep={ep} grasp={grasp:.3f} err={err:.3f}"
    return note[:128]


def _build_per_task_table(
    *,
    track: str,
    nominal: Mapping[str, Any] | None,
    counterfactual: Mapping[str, Any] | None,
    fallback_sr: float = 0.0,
) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if isinstance(nominal, Mapping):
        rows["nominal"] = {
            "measured_value": round(float(nominal.get("success_rate", fallback_sr)), 6),
            "seconds": round(float(nominal.get("wall_s", 0.0)), 3),
            "note": _format_subpass_note(track, nominal),
        }
    if isinstance(counterfactual, Mapping):
        cf_key = "counterfactual" if track == "nav3d" else "elevated_goal"
        rows[cf_key] = {
            "measured_value": round(float(counterfactual.get("success_rate", fallback_sr)), 6),
            "seconds": round(float(counterfactual.get("wall_s", 0.0)), 3),
            "note": _format_subpass_note(track, counterfactual),
        }
    if not rows:
        rows["nominal"] = {
            "measured_value": round(float(fallback_sr), 6),
            "seconds": 0.0,
            "note": "aggregate",
        }
    return rows


class SpatialRTAdapter:
    """Evaluation adapter wiring SpatialRTScorer into multivac_rsi EvalBroker."""

    def __init__(
        self,
        scorer: SpatialRTScorer,
        *,
        adapter_name: str,
        candidate_kind: str,
        fingerprint: str,
        receipts_root: Path,
    ) -> None:
        self.name = adapter_name
        self.scorer = scorer
        self.adapter_name = adapter_name
        self.candidate_kind = candidate_kind
        self.fingerprint = fingerprint
        self.receipts_root = Path(receipts_root)
        self._last_receipt: Any = None

    def validate_target(self, target: Mapping[str, Any]) -> None:
        if target.get("adapter") != self.adapter_name:
            got = target.get("adapter")
            raise ValueError(f"target adapter {got!r} != {self.adapter_name!r}")

    def prepare(self, target: Mapping[str, Any], *, run_dir: Path) -> Path:
        self.validate_target(target)
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def _reference_path(self, split: str) -> Path:
        return self.receipts_root / f"reference_receipt_{split}.json"

    def score(self, candidate: Path, target: Mapping[str, Any], *, run_dir: Path):
        from multivac_rsi.adapters import EvaluationReceipt

        self.prepare(target, run_dir=Path(run_dir))
        validate_candidate(candidate, candidate_kind=self.candidate_kind)
        split = str(target.get("split", "dev"))
        exec_ctx = target.get("execution_context") or {}
        reference = isinstance(exec_ctx, Mapping) and exec_ctx.get("purpose") == "reference"

        metrics, metadata, usage = self.scorer(
            Path(candidate),
            split=split,
            run_dir=Path(run_dir),
            reference=reference,
        )
        if reference:
            metrics["success_rate_gain"] = 0.0
        else:
            ref_path = self._reference_path(split)
            if ref_path.is_file():
                baseline = json.loads(ref_path.read_text(encoding="utf-8"))
                ref_sr = float((baseline.get("metrics") or {}).get("success_rate", 0.0))
                metrics["success_rate_gain"] = round(float(metrics["success_rate"]) - ref_sr, 6)
            elif "success_rate_gain" not in metrics:
                metrics["success_rate_gain"] = 0.0

        clean_metrics = {k: float(v) for k, v in metrics.items()}
        if any(not math.isfinite(v) for v in clean_metrics.values()):
            raise ValueError(f"SpatialRT metrics must be finite: {clean_metrics}")

        digest = str(exec_ctx.get("candidate_sha256") or candidate_digest(candidate))
        receipt_path = Path(run_dir) / "receipt.json"
        receipt = EvaluationReceipt(
            adapter=self.adapter_name,
            evaluator_fingerprint=self.fingerprint,
            model_fingerprint=digest,
            metrics=clean_metrics,
            artifact=str(receipt_path),
            metadata={
                **metadata,
                "per_task": _build_per_task_table(
                    track=str(metadata.get("track", self.scorer.track)),
                    nominal=metadata.get("nominal"),
                    counterfactual=metadata.get("counterfactual"),
                    fallback_sr=clean_metrics.get("success_rate", 0.0),
                ),
                "usage": usage,
            },
        )
        text = json.dumps(asdict(receipt), indent=2) + "\n"
        receipt_path.write_text(text, encoding="utf-8")
        if reference:
            self.receipts_root.mkdir(parents=True, exist_ok=True)
            self._reference_path(split).write_text(text, encoding="utf-8")
        self._last_receipt = receipt
        return receipt

    def receipt(self):
        return self._last_receipt

    def project_feedback(self, receipt: Any, *, policy: Mapping[str, Any]) -> Mapping[str, Any]:
        mode = str(policy.get("feedback", "per_task"))
        metrics = dict(receipt.metrics) if hasattr(receipt, "metrics") else dict(receipt.get("metrics") or {})
        metadata = dict(receipt.metadata) if hasattr(receipt, "metadata") else dict(receipt.get("metadata") or {})
        if mode == "none":
            return {"metrics": {}}
        allowed = policy.get("metrics")
        disclose_measured = True
        if allowed is not None:
            names = set(allowed)
            metrics = {k: v for k, v in metrics.items() if k in names}
            if not names:
                disclose_measured = False
        pure_post = metadata.get("pure_compute_post") or {}
        out: dict[str, Any] = {
            "metrics": metrics,
            "pure_compute_verified": bool(pure_post.get("pure_compute_verified")),
            "physics_backend": metadata.get("physics_backend"),
            "nominal": metadata.get("nominal"),
            "counterfactual": metadata.get("counterfactual"),
        }
        if mode == "per_task":
            raw_per_task = metadata.get("per_task")
            if not isinstance(raw_per_task, Mapping) or not raw_per_task:
                raw_per_task = _build_per_task_table(
                    track=str(metadata.get("track", self.scorer.track)),
                    nominal=metadata.get("nominal"),
                    counterfactual=metadata.get("counterfactual"),
                    fallback_sr=float(metrics.get("success_rate", 0.0)),
                )
            per_task: dict[str, dict[str, Any]] = {}
            for name, row in raw_per_task.items():
                row_copy = dict(row)
                if not disclose_measured:
                    row_copy.pop("measured_value", None)
                per_task[str(name)] = row_copy
            out["per_task"] = per_task
        return out


def register_spatialrt_evaluation(
    registry,
    *,
    scorer: SpatialRTScorer,
    adapter_name: str,
    candidate_kind: str,
    fingerprint: str,
    receipts_root: Path,
) -> None:
    from multivac_rsi.evaluation_backend import ThreadedEvaluationBackend

    def adapter(target):
        inst = SpatialRTAdapter(
            scorer,
            adapter_name=adapter_name,
            candidate_kind=candidate_kind,
            fingerprint=fingerprint,
            receipts_root=receipts_root,
        )
        inst.validate_target(target)
        return inst

    def backend(target):
        adapter(target)
        return ThreadedEvaluationBackend(adapter, backend_capabilities(adapter_name))

    registry.register("evaluation", adapter_name, adapter)
    registry.register("evaluation_backend", adapter_name, backend)


class _BaseSpatialRTEvaluation:
    """Shared pure-compute SpatialRT task-evaluation plugin base (Route 1 & Route 2)."""

    TRACK: str = "nav3d"
    ADAPTER: str = "spatialrt_nav3d"
    DEFAULT_HORIZON: int = 45
    DEFAULT_LABEL: str = "SpatialRT pure-CUDA evaluation"

    def __init__(
        self,
        *,
        split: str = "dev",
        candidate_kind: str = "agent_harness",
        feedback: str = "per_task",
        num_episodes: int = 128,
        num_envs: int = 128,
        width: int = 128,
        height: int = 128,
        horizon: int | None = None,
        evaluate_counterfactual: bool = True,
        capsule_path: str | None = None,
        compute_unit: Mapping[str, Any] | None = None,
        evaluator_compute: Mapping[str, Any] | None = None,
        device: str = "cuda:0",
        package_root: str | Path | None = None,
    ) -> None:
        if candidate_kind not in CANDIDATE_KINDS:
            raise ValueError(f"candidate_kind must be one of {CANDIDATE_KINDS}")
        if feedback not in FEEDBACK_MODES:
            raise ValueError(f"feedback must be one of {FEEDBACK_MODES}")
        if split not in ("dev", "validation", "test"):
            raise ValueError("evaluation split must be a held-out split (dev, validation, or test)")
        self.split = split
        self.candidate_kind = candidate_kind
        self.feedback = feedback
        self.num_episodes = int(num_episodes)
        self.num_envs = int(num_envs)
        self.width = int(width)
        self.height = int(height)
        self.horizon = int(horizon if horizon is not None else self.DEFAULT_HORIZON)
        self.evaluate_counterfactual = bool(evaluate_counterfactual)
        self.capsule_path = capsule_path
        self.device = device
        self._package_root = Path(package_root) if package_root is not None else None
        cu = dict(compute_unit or {})
        self.unit = {
            "image": str(cu.get("image", "spatialrt-pure-cuda")),
            "python": str(cu.get("python", "python3")),
            "cpu": int(cu.get("cpu", 8)),
            "mem_gb": int(cu.get("mem_gb", 64)),
            "wall_s": int(cu.get("wall_s", 3600)),
            "ready_timeout_s": int(cu.get("ready_timeout_s", 7200)),
            "max_leases": int(cu.get("max_leases", 64)),
            "keepalive_enabled": bool(cu.get("keepalive_enabled", True)),
            "keepalive_matmul_n": int(cu.get("keepalive_matmul_n", 16384)),
            "keepalive_sleep": float(cu.get("keepalive_sleep", 0.001)),
        }
        self.evaluator_compute = dict(evaluator_compute) if evaluator_compute is not None else None
        self.resolver = None
        self.backend = None
        self.eval_host = None
        self.protocol: dict[str, Any] = {}
        self.fingerprint = ""
        self.scorer: SpatialRTScorer | None = None

    def configure_compute(self, resolver) -> None:
        self.resolver = resolver

    def required_gpu_leases(self) -> list[dict[str, Any]]:
        return [{"gpu": 1, "role": "heval", "label": self.DEFAULT_LABEL}]

    def evaluation_capabilities(self):
        return backend_capabilities(self.ADAPTER)

    def evaluation_fields(self) -> dict[str, Any]:
        return {
            "adapter": self.ADAPTER,
            "candidate_kind": self.candidate_kind,
            "feedback": self.feedback,
            "backend_api_version": "multivac_rsi.evaluation_backend.v1",
            "execution_mode": "async",
            "required_capabilities": ["asynchronous"],
        }

    def prepare(self, context) -> dict[str, Any]:
        if self.evaluator_compute is not None:
            from multivac_rsi.compute.resolver import ComputeBackendResolver

            self.backend = (self.resolver or ComputeBackendResolver()).create(self.evaluator_compute)

        self.protocol = {
            "adapter": self.ADAPTER,
            "track": self.TRACK,
            "split": self.split,
            "candidate_kind": self.candidate_kind,
            "num_episodes": self.num_episodes,
            "num_envs": self.num_envs,
            "width": self.width,
            "height": self.height,
            "horizon": self.horizon,
            "evaluate_counterfactual": self.evaluate_counterfactual,
            "capsule_path": self.capsule_path,
            "device": self.device,
            "image": self.unit["image"],
            "pure_compute_only": True,
            "pure_vision": True,
        }
        self.fingerprint = evaluator_fingerprint(self.protocol)
        evaluation = context.package.host.run_intent.evaluation
        metrics = [dict(m) for m in evaluation.get("metrics", ())] or self._default_metrics()
        return {
            **self.evaluation_fields(),
            "split": self.split,
            "metrics": metrics,
            "evaluator_runtime": {
                "fingerprint": self.fingerprint,
                "image": self.unit["image"],
                "pure_compute_only": True,
                "pure_vision": True,
            },
            "baseline": {
                "required": True,
                "reference_id": "generation_harness",
                "comparison": "generation_harness",
                "metric": "success_rate",
            },
        }

    def _default_metrics(self) -> list[dict[str, Any]]:
        return [
            {"id": "success_rate", "direction": "maximize", "public": True},
            {"id": "success_rate_gain", "direction": "maximize", "public": True},
            {"id": "episode_error_rate", "direction": "minimize", "public": True},
        ]

    def freeze(self, context) -> dict[str, Any]:
        private = Path(context.private_dir)
        (private / f"{self.ADAPTER}_protocol.json").write_text(
            json.dumps({"fingerprint": self.fingerprint, "protocol": self.protocol}, indent=2) + "\n",
            encoding="utf-8",
        )
        return {
            "candidate_kind": self.candidate_kind,
            "generation_reference": "generation_harness",
            "track": self.TRACK,
            "feedback_split": self.split,
            "num_episodes": self.num_episodes,
            "pure_compute_only": True,
            "pure_vision": True,
            "train_collector_cli": f"multivac-spatialrt-collect --track {self.TRACK} --split train",
        }

    def bind(self, context, registry, workspace) -> None:
        if self.backend is not None:
            from multivac_rsi.compute.lease import Role
            from multivac_rsi.execution_accounting import record_private_scope
            from multivac_rsi.host import Host

            task = context.package.task_spec
            roles = dict(task.roles)
            roles[Role.HEVAL] = replace(roles[Role.HEVAL], max_gpu=1, devices=REQUIRED_DEVICES)
            task = replace(
                task,
                roles=roles,
                budget=replace(
                    task.budget,
                    lease_count=int(self.unit["max_leases"]),
                    max_concurrent_leases=1,
                    max_gpu_per_lease=1,
                    max_cpu_per_lease=float(self.unit["cpu"]),
                ),
            )
            self.eval_host = Host.create(
                task,
                self.backend,
                context.host.run_dir / "spatialrt_eval_host",
                accounting_host=context.host,
            )
            record_private_scope(context.host, self.eval_host, purpose="evaluator_host")

        self.scorer = SpatialRTScorer(
            context.host,
            self.eval_host,
            track=self.TRACK,
            adapter_name=self.ADAPTER,
            protocol=self.protocol,
            unit=self.unit,
            forbidden_agent_root=Path(workspace).resolve() if workspace is not None else None,
        )
        register_spatialrt_evaluation(
            registry,
            scorer=self.scorer,
            adapter_name=self.ADAPTER,
            candidate_kind=self.candidate_kind,
            fingerprint=self.fingerprint,
            receipts_root=context.host.run_dir / "heval",
        )

    def reference_bound(self, reference_id: str, path: str | Path) -> None:
        if reference_id != "generation_harness" or self.scorer is None:
            raise ValueError(f"unexpected {self.ADAPTER} reference binding: {reference_id!r}")
        validate_candidate(path, candidate_kind=self.candidate_kind)
        self.scorer.baseline_reference = Path(path)

    def candidate_digest(self, path: str | Path) -> str:
        return candidate_digest(path)

    def close(self, context) -> None:
        if self.eval_host is not None:
            self.eval_host.close()


class SpatialRTNav3DEvaluation(_BaseSpatialRTEvaluation):
    """Route 1 plugin: pure-vision pure-CUDA SpatialRT 3D visual navigation."""

    TRACK = "nav3d"
    ADAPTER = "spatialrt_nav3d"
    DEFAULT_HORIZON = 45
    DEFAULT_LABEL = "SpatialRT Nav3D pure-CUDA evaluation"

    def _default_metrics(self) -> list[dict[str, Any]]:
        return [
            {"id": "success_rate", "direction": "maximize", "public": True},
            {"id": "nominal_success_rate", "direction": "maximize", "public": True},
            {"id": "counterfactual_sr", "direction": "maximize", "public": True},
            {"id": "spl", "direction": "maximize", "public": True},
            {"id": "collision_rate", "direction": "minimize", "public": True},
            {"id": "success_rate_gain", "direction": "maximize", "public": True},
            {"id": "episode_error_rate", "direction": "minimize", "public": True},
        ]


class SpatialRTIsaacLabEvaluation(_BaseSpatialRTEvaluation):
    """Route 2 plugin: pure-vision pure-CUDA SpatialRT + Headless Isaac Lab 3.0 Newton/Warp manipulation."""

    TRACK = "isaaclab"
    ADAPTER = "spatialrt_isaaclab"
    DEFAULT_HORIZON = 50
    DEFAULT_LABEL = "SpatialRT Isaac Lab pure-CUDA manipulation evaluation"

    def _default_metrics(self) -> list[dict[str, Any]]:
        return [
            {"id": "success_rate", "direction": "maximize", "public": True},
            {"id": "nominal_success_rate", "direction": "maximize", "public": True},
            {"id": "elevated_goal_sr", "direction": "maximize", "public": True},
            {"id": "grasp_rate", "direction": "maximize", "public": True},
            {"id": "success_rate_gain", "direction": "maximize", "public": True},
            {"id": "episode_error_rate", "direction": "minimize", "public": True},
        ]


__all__ = [
    "CANDIDATE_KINDS",
    "REQUIRED_DEVICES",
    "SpatialRTIsaacLabEvaluation",
    "SpatialRTNav3DEvaluation",
    "SpatialRTScorer",
    "backend_capabilities",
    "candidate_digest",
    "validate_candidate",
]
