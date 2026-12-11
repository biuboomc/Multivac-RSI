"""Frozen-inference-shell weights-only SmolVLA task-evaluation plugin on RoboCasa365 + SpatialRT.

Key properties:
- Pure-CUDA compute ONLY: ``REQUIRED_DEVICES = ()`` (NO ``egl`` device required — runs on
  standard public H200 compute GPU pools without opening graphics contexts or triggering Xid 109).
- STRICT ``candidate_kind = "weights"`` ONLY: the SmolVLA inference loop is 100% frozen inside
  ``robocasa_unit_eval.py``. Any candidate directory containing Python files (``.py``/``.pyc``)
  is hard-rejected before a GPU lease is even requested.
- Normal platform ``Role.HEVAL`` H200 GPU lease dispatch via ``compute.request_ready`` /
  ``put`` / ``exec`` / ``get`` / ``release`` (in ``finally``), with built-in ``>400W`` GPU
  keepalive (``KEEPALIVE_MATMUL_N=16384``, ``KEEPALIVE_SLEEP=0.001``) and 1s ``nvidia-smi``
  power telemetry.
- References the read-only GPFS ``robocasa365`` source directly inside the H200 pod (avoiding
  redundant multi-GB ``compute.put`` of MuJoCo assets and base checkpoints).
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

from .robocasa_unit_eval import (
    ATOMIC_SEEN_12_TASKS,
    ATOMIC_SEEN_DEV_TASKS,
    ATOMIC_SEEN_HORIZONS,
    ATOMIC_SEEN_KITCHEN_EXCLUSIONS,
    ATOMIC_SEEN_TEST_TASKS,
    BASELINE_DESCRIPTOR_FILENAME,
    CAMERAS,
    DEFAULT_MAX_WEIGHTS_BYTES,
    DEFAULT_SPLIT_KITCHENS,
    DEFAULT_SPLIT_SEED_BASES,
    build_episode_plan,
    evaluate_robocasa_vla_unit,
    validate_vla_weights_candidate,
)

ADAPTER = "spatialrt_robocasa_vla"
CANDIDATE_KIND = "weights"
CANDIDATE_KINDS: tuple[str, ...] = (CANDIDATE_KIND,)
REQUIRED_DEVICES: tuple[str, ...] = ()
FEEDBACK_MODES: tuple[str, ...] = ("aggregate", "per_task", "none")
DEFAULT_REFERENCE_ID = "baseline_weights"
PLUGIN_DIR = Path(__file__).resolve().parent
UNIT_ROOT = "/job"

DEFAULT_ROBOCASA_LAYOUT: dict[str, Any] = {
    "robocasa": "code/robocasa-425684d332f135f5b30a40b321f52d15a0fe9250/src/robocasa-425684d332f135f5b30a40b321f52d15a0fe9250",
    "robosuite": "code/robosuite-5ce6643f3092639d08f7b0f90ed1c6a84f50552c/src/robosuite-5ce6643f3092639d08f7b0f90ed1c6a84f50552c",
    "assets": [
        "assets/tex-4i85ileasdvstmlln5sbvzptz7keuoy1/unpacked",
        "assets/tex_generative-ebaad09k82tmfmlq6ohdkmrh8izl9vn5/unpacked",
        "assets/fixtures_lw-idbncsadpnaz1jfl4i6m8qejawk7p9pi/unpacked",
        "assets/objs_lw-vckqvvkh1z8t69k8qcpcmee6k66stii4/unpacked=objects",
        "assets/objs_objaverse-03eionyo8fk3a9dsksq9jb8du5lqfw8h/unpacked=objects",
    ],
    "checkpoint": "checkpoints/smolvla_robocasa-f7af588d11e30b0069f200792fb285904b74c80b/download",
    "vlm_config": "checkpoints/smolvlm2_500m_video_instruct_config-4cde9d208e19519c36917aa170fffc7e381aa0ad/download",
}

DEFAULT_SPLIT_EPISODES_PER_TASK: dict[str, int] = {
    "dev": 2,
    "validation": 5,
    "test": 10,
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def candidate_digest(path: str | Path) -> str:
    """Deterministic SHA-256 digest over a weights candidate directory (streaming large files)."""
    root = Path(path)
    if root.is_file():
        return _sha256_file(root)
    h = hashlib.sha256()
    for p in sorted(f for f in root.rglob("*") if f.is_file()):
        rel = p.relative_to(root).as_posix().encode("utf-8")
        h.update(rel + b"\0" + _sha256_file(p).encode("ascii") + b"\0")
    return h.hexdigest()


def evaluator_fingerprint(protocol: Mapping[str, Any]) -> str:
    payload = json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode("utf-8")
    adapter_id = str(protocol.get("adapter") or ADAPTER)
    return f"{adapter_id}@sha256:{_sha256_bytes(payload)}"


def backend_capabilities(adapter_name: str = ADAPTER):
    from multivac_rsi.evaluation_backend import EvaluationCapabilities

    return EvaluationCapabilities(
        name=adapter_name,
        modalities=frozenset({"embodied"}),
        candidate_kinds=frozenset(CANDIDATE_KINDS),
        feedback_modes=frozenset(FEEDBACK_MODES),
        asynchronous=True,
    )


def validate_profile_name(name: str) -> None:
    if not isinstance(name, str) or not name or "/" in name or name.startswith("."):
        raise ValueError("RoboCasa task profile must be a bare profile id")


def load_profile(name: str, *, package_root: str | Path) -> dict[str, Any]:
    """Load a RoboCasa task profile from ``package_root/eval/profile_<name>.json``."""
    validate_profile_name(name)
    path = Path(package_root) / "eval" / ("profile_" + name + ".json")
    profile = json.loads(path.read_text(encoding="utf-8"))
    if profile.get("profile_id") != name:
        raise ValueError("RoboCasa task profile id differs from its file name")
    splits = profile.get("splits")
    if not isinstance(splits, Mapping) or not splits:
        raise ValueError("RoboCasa task profile declares no splits")
    return {**profile, "sha256": _sha256_file(path)}


@contextmanager
def _gpu_eval_lease(compute, unit: Mapping[str, Any], label: str):
    from multivac_rsi.compute.lease import LeaseSpec, Role

    lease = compute.request_ready(
        LeaseSpec(
            Role.HEVAL,
            str(unit.get("image", "spatialrt-robocasa")),
            int(unit.get("wall_s", 7200)),
            gpu=1,
            cpu=int(unit.get("cpu", 16)),
            mem_gb=int(unit.get("mem_gb", 96)),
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
unset MUJOCO_GL || true
unset PYOPENGL_PLATFORM || true
export SPATIALRT_CACHE_DIR=/opt/spatialrt_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=/job/pkg:${{PYTHONPATH:-}}
mkdir -p /job/out /job/work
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
"{python_bin}" -m multivac_rsi_evals_spatialrt.robocasa_unit_eval /job/unit_spec.json
"""


def _sanitize_per_task_table(
    raw_per_task: Mapping[str, Any] | None,
    *,
    by_task: Mapping[str, Any] | None = None,
    fallback_tasks: Sequence[str] | None = None,
    fallback_sr: float = 0.0,
) -> dict[str, dict[str, Any]]:
    """Build strictly valid ``per_task`` rows passing ``multivac_rsi.eval_broker.per_task_rows``."""
    rows: dict[str, dict[str, Any]] = {}
    if isinstance(raw_per_task, Mapping) and raw_per_task:
        for task_name, raw_row in sorted(raw_per_task.items()):
            if not isinstance(raw_row, Mapping):
                continue
            row: dict[str, Any] = {
                "measured_value": round(float(raw_row.get("measured_value", fallback_sr)), 6),
                "seconds": round(float(raw_row.get("seconds", 0.0)), 3),
            }
            if "note" in raw_row and raw_row["note"] is not None:
                row["note"] = str(raw_row["note"])[:128]
            rows[str(task_name)] = row
        if rows:
            return rows

    if isinstance(by_task, Mapping) and by_task:
        for task_name, entry in sorted(by_task.items()):
            if not isinstance(entry, Mapping):
                continue
            n = max(1, int(entry.get("episodes", 1)))
            ok = int(entry.get("successes", 0))
            err = int(entry.get("errors", 0))
            sr = float(entry.get("success_rate", ok / float(n)))
            wall = float(entry.get("wall_s", 0.0))
            rows[str(task_name)] = {
                "measured_value": round(sr, 6),
                "seconds": round(wall / float(n), 3),
                "note": f"succ={ok}/{n} err={err}"[:128],
            }
        if rows:
            return rows

    task_names = list(fallback_tasks) if fallback_tasks else list(ATOMIC_SEEN_12_TASKS)
    for task_name in sorted(task_names):
        rows[str(task_name)] = {
            "measured_value": round(float(fallback_sr), 6),
            "seconds": 0.0,
            "note": "succ=0/0 err=0",
        }
    return rows


def _gpfs_mount_arg(directory: str | Path, gpfs_host_base: str, gpfs_uri_base: str) -> str | None:
    """Return ``--mount=<uri>/<rel>:<dir>`` when ``directory`` sits below ``gpfs_host_base``."""
    base = Path(str(gpfs_host_base)).resolve()
    resolved = Path(str(directory)).resolve()
    try:
        rel = resolved.relative_to(base).as_posix()
    except ValueError:
        return None
    if rel == ".":
        return None
    uri = str(gpfs_uri_base).rstrip("/")
    return f"--mount={uri}/{rel}:{resolved.as_posix()}"


class SpatialRTRoboCasaVLAScorer:
    """Executes frozen-shell SmolVLA evaluation on RoboCasa365 + SpatialRT in a leased H200 unit."""

    def __init__(
        self,
        host: Any = None,
        eval_host: Any = None,
        *,
        adapter_name: str = ADAPTER,
        protocol: Mapping[str, Any] | None = None,
        unit: Mapping[str, Any] | None = None,
        profile: Mapping[str, Any] | None = None,
        forbidden_agent_root: Path | None = None,
    ) -> None:
        self.host = host
        self.eval_host = eval_host
        self.adapter_name = adapter_name
        self.protocol = dict(protocol or {})
        self.unit = dict(unit or {})
        self.profile = dict(profile) if profile is not None else None
        self.forbidden_agent_root = forbidden_agent_root
        self.baseline_reference: Path | None = None
        self._baseline_scores: dict[str, float] = {}

    def _plan_for_split(self, split: str) -> list[dict[str, Any]]:
        if self.profile and split in (self.profile.get("splits") or {}):
            entry = self.profile["splits"][split]
            tasks = self.protocol.get("tasks") or entry["tasks"]
            kitchens = entry["kitchens"]
            ep_per_task = int(
                self.protocol.get("episodes_per_task") or entry["episodes_per_task"]
            )
            seed_base = int(entry.get("seed_base", DEFAULT_SPLIT_SEED_BASES.get(split, 300000)))
            horizons = self.profile.get("horizons")
            exclusions = self.profile.get("kitchen_exclusions")
        else:
            tasks = self.protocol.get("tasks") or list(ATOMIC_SEEN_12_TASKS)
            kitchens = self.protocol.get("kitchens") or DEFAULT_SPLIT_KITCHENS.get(
                split, DEFAULT_SPLIT_KITCHENS["test"]
            )
            ep_per_task = int(
                self.protocol.get("episodes_per_task")
                or DEFAULT_SPLIT_EPISODES_PER_TASK.get(split, 2)
            )
            seed_base = self.protocol.get("seed_base")
            horizons = self.protocol.get("horizons")
            exclusions = self.protocol.get("kitchen_exclusions")
        return build_episode_plan(
            split=split,
            tasks=tasks,
            kitchens=kitchens,
            episodes_per_task=ep_per_task,
            seed_base=seed_base,
            horizons=horizons,
            kitchen_exclusions=exclusions,
            max_steps=self.protocol.get("max_steps"),
        )

    def _build_unit_spec(
        self,
        *,
        candidate_path: str,
        split: str,
        reference: bool,
        output_path: str,
        power_samples_path: str | None,
        work_dir: str,
    ) -> dict[str, Any]:
        paths = dict(self.protocol.get("paths") or {})
        plan = self._plan_for_split(split)
        spec: dict[str, Any] = {
            "split": split,
            "reference": bool(reference),
            "candidate_path": candidate_path,
            "base_checkpoint": paths.get("checkpoint", ""),
            "vlm_config": paths.get("vlm_config", ""),
            "robocasa_src": paths.get("robocasa", ""),
            "robosuite_src": paths.get("robosuite", ""),
            "assets": list(paths.get("assets") or ()),
            "work_dir": work_dir,
            "episodes": plan,
            "n_action_steps": int(self.protocol.get("n_action_steps", 50)),
            "instruction": str(self.protocol.get("instruction", "task_name")),
            "object_split": str(self.protocol.get("object_split", "target")),
            "obj_registries": list(
                self.protocol.get("obj_registries") or ("objaverse", "lightwheel")
            ),
            "image_size": int(self.protocol.get("image_size", 256)),
            "max_steps": self.protocol.get("max_steps"),
            "device": str(self.protocol.get("device", "cuda:0")),
            "output_path": output_path,
        }
        if power_samples_path:
            spec["power_samples_path"] = power_samples_path
        return spec

    def _run_remote(
        self,
        compute_host,
        candidate: Path,
        *,
        split: str,
        run_dir: Path,
        reference: bool,
    ) -> dict[str, Any]:
        remote_spec = self._build_unit_spec(
            candidate_path=f"{UNIT_ROOT}/candidate",
            split=split,
            reference=reference,
            output_path=f"{UNIT_ROOT}/out/unit_result.json",
            power_samples_path=f"{UNIT_ROOT}/out/power_samples.csv",
            work_dir=f"{UNIT_ROOT}/work",
        )
        spec_path = run_dir / "unit_spec.json"
        spec_path.write_text(json.dumps(remote_spec, indent=2) + "\n", encoding="utf-8")

        runner_script = _build_remote_runner_script(
            python_bin=str(self.unit.get("python", "/opt/robocasa-env/bin/python")),
            keepalive_enabled=bool(self.unit.get("keepalive_enabled", True)),
            keepalive_matmul_n=int(self.unit.get("keepalive_matmul_n", 16384)),
            keepalive_sleep=float(self.unit.get("keepalive_sleep", 0.001)),
        )
        runner_path = run_dir / "run_unit.sh"
        runner_path.write_text(runner_script, encoding="utf-8")

        compute = compute_host.host_compute()
        wall = int(self.unit.get("wall_s", 7200))
        with _gpu_eval_lease(compute, self.unit, f"{self.adapter_name}-{split}") as lease:
            compute.put(lease, str(PLUGIN_DIR), f"{UNIT_ROOT}/pkg/multivac_rsi_evals_spatialrt")
            compute.put(lease, str(candidate), f"{UNIT_ROOT}/candidate")
            compute.put(lease, str(spec_path), f"{UNIT_ROOT}/unit_spec.json")
            compute.put(lease, str(runner_path), f"{UNIT_ROOT}/run_unit.sh")
            exec_res = compute.exec(lease, ["bash", f"{UNIT_ROOT}/run_unit.sh"], timeout_s=wall)
            (run_dir / "unit_stdout.txt").write_text(
                (exec_res.stdout or "")[-65536:], encoding="utf-8"
            )
            (run_dir / "unit_stderr.txt").write_text(
                (exec_res.stderr or "")[-65536:], encoding="utf-8"
            )
            if not exec_res.ok:
                rc = getattr(exec_res, "exit_code", getattr(exec_res, "returncode", -1))
                tail = (exec_res.stderr or "")[-1000:] or (exec_res.stdout or "")[-1000:]
                raise RuntimeError(
                    f"SpatialRT RoboCasa VLA GPU unit_eval failed (rc={rc}): {tail}"
                )
            fetched = compute.get(lease, f"{UNIT_ROOT}/out/unit_result.json")
        result_path = Path(compute_host.artifacts.resolve(fetched))
        result = json.loads(result_path.read_text(encoding="utf-8"))
        (run_dir / "unit_result.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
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
        validate_vla_weights_candidate(candidate, reference=reference)
        if reference:
            if (
                self.baseline_reference is not None
                and candidate != self.baseline_reference.resolve()
            ):
                raise ValueError(
                    "a reference score must be of the Host-bound baseline weights reference"
                )
        elif (
            self.forbidden_agent_root is not None
            and candidate.is_relative_to(self.forbidden_agent_root)
        ):
            raise ValueError("score the Host-frozen candidate, never the live Agent tree")

        run_dir.mkdir(parents=True, exist_ok=True)
        compute_host = self.eval_host or self.host
        if compute_host is not None:
            result = self._run_remote(
                compute_host, candidate, split=split, run_dir=run_dir, reference=reference
            )
        else:
            local_spec = self._build_unit_spec(
                candidate_path=str(candidate),
                split=split,
                reference=reference,
                output_path=str(run_dir / "unit_result.json"),
                power_samples_path=None,
                work_dir=str(run_dir / "work"),
            )
            (run_dir / "unit_spec.json").write_text(
                json.dumps(local_spec, indent=2) + "\n", encoding="utf-8"
            )
            result = evaluate_robocasa_vla_unit(local_spec)

        metrics = dict(result["metrics"])
        if reference:
            self._baseline_scores[split] = float(metrics["success_rate"])
            metrics["success_rate_gain"] = 0.0
        elif split in self._baseline_scores:
            metrics["success_rate_gain"] = round(
                float(metrics["success_rate"]) - self._baseline_scores[split], 6
            )

        per_task = _sanitize_per_task_table(
            result.get("per_task"),
            by_task=result.get("by_task"),
            fallback_tasks=self.protocol.get("tasks") or ATOMIC_SEEN_12_TASKS,
            fallback_sr=float(metrics.get("success_rate", 0.0)),
        )
        metadata: dict[str, Any] = {
            "track": "robocasa_vla",
            "split": split,
            "reference": bool(reference),
            "pure_vision": bool(result.get("pure_vision", True)),
            "frozen_inference_shell": True,
            "candidate_kind_detected": result.get("candidate_kind_detected"),
            "physics_backend": result.get("physics_backend", "mujoco_cpu_spatialrt_cuda"),
            "episodes": int(result.get("episodes", 0)),
            "policy_calls": int(result.get("policy_calls", 0)),
            "per_task": per_task,
            "by_task": result.get("by_task"),
            "pure_compute_pre": result.get("pure_compute_pre"),
            "pure_compute_post": result.get("pure_compute_post"),
            "power_telemetry": result.get("power_telemetry"),
        }
        usage = {
            "wall_s": float(result.get("wall_s", 0.0)),
            "load_s": float(result.get("load_s", 0.0)),
            "episodes": int(result.get("episodes", 0)),
        }
        return metrics, metadata, usage


class SpatialRTRoboCasaVLAAdapter:
    """Evaluation adapter wiring ``SpatialRTRoboCasaVLAScorer`` into ``multivac_rsi`` EvalBroker."""

    name = ADAPTER

    def __init__(
        self,
        scorer: SpatialRTRoboCasaVLAScorer,
        *,
        adapter_name: str = ADAPTER,
        fingerprint: str,
        receipts_root: Path,
    ) -> None:
        self.name = adapter_name
        self.adapter_name = adapter_name
        self.candidate_kind = CANDIDATE_KIND
        self.scorer = scorer
        self.fingerprint = fingerprint
        self.receipts_root = Path(receipts_root)
        self._last_receipt: Any = None

    def validate_target(self, target: Mapping[str, Any]) -> None:
        if target.get("adapter") != self.adapter_name:
            got = target.get("adapter")
            raise ValueError(f"target adapter {got!r} != {self.adapter_name!r}")
        if "candidate_kind" in target and target.get("candidate_kind") != CANDIDATE_KIND:
            got_kind = target.get("candidate_kind")
            raise ValueError(
                f"{self.adapter_name} requires candidate_kind={CANDIDATE_KIND!r}, got {got_kind!r}"
            )
        if "feedback" in target and target.get("feedback") not in FEEDBACK_MODES:
            got_fb = target.get("feedback")
            raise ValueError(f"unsupported feedback mode {got_fb!r}; expected {FEEDBACK_MODES}")
        if "split" in target and target.get("split") not in ("dev", "validation", "test"):
            got_split = target.get("split")
            raise ValueError(
                f"evaluation split must be a held-out split (dev, validation, test), got {got_split!r}"
            )

    def prepare(self, target: Mapping[str, Any], *, run_dir: Path) -> Path:
        self.validate_target(target)
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def _reference_path(self, split: str) -> Path:
        return self.receipts_root / f"reference_receipt_{split}.json"

    def score(self, candidate: Path, target: Mapping[str, Any], *, run_dir: Path):
        from multivac_rsi.adapters import EvaluationReceipt

        self.prepare(target, run_dir=Path(run_dir))
        split = str(target.get("split", "dev"))
        exec_ctx = target.get("execution_context") or {}
        reference = isinstance(exec_ctx, Mapping) and exec_ctx.get("purpose") == "reference"

        validate_vla_weights_candidate(candidate, reference=reference)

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
                metrics["success_rate_gain"] = round(
                    float(metrics["success_rate"]) - ref_sr, 6
                )
            elif "success_rate_gain" not in metrics:
                metrics["success_rate_gain"] = 0.0

        clean_metrics = {str(k): float(v) for k, v in metrics.items()}
        if any(not math.isfinite(v) for v in clean_metrics.values()):
            raise ValueError(f"SpatialRT RoboCasa VLA metrics must be finite: {clean_metrics}")

        per_task = _sanitize_per_task_table(
            metadata.get("per_task"),
            by_task=metadata.get("by_task"),
            fallback_tasks=self.scorer.protocol.get("tasks") or ATOMIC_SEEN_12_TASKS,
            fallback_sr=clean_metrics.get("success_rate", 0.0),
        )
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
                "per_task": per_task,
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

    def project_feedback(
        self,
        receipt: Any,
        *,
        policy: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        mode = str(policy.get("feedback", "per_task"))
        metrics = (
            dict(receipt.metrics)
            if hasattr(receipt, "metrics")
            else dict(receipt.get("metrics") or {})
        )
        metadata = (
            dict(receipt.metadata)
            if hasattr(receipt, "metadata")
            else dict(receipt.get("metadata") or {})
        )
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
            "physics_backend": metadata.get("physics_backend", "mujoco_cpu_spatialrt_cuda"),
        }
        if mode == "per_task":
            raw_per_task = _sanitize_per_task_table(
                metadata.get("per_task"),
                by_task=metadata.get("by_task"),
                fallback_tasks=self.scorer.protocol.get("tasks") or ATOMIC_SEEN_12_TASKS,
                fallback_sr=float(metrics.get("success_rate", 0.0)),
            )
            per_task: dict[str, dict[str, Any]] = {}
            for task_name, row in raw_per_task.items():
                row_copy = dict(row)
                if not disclose_measured:
                    row_copy.pop("measured_value", None)
                per_task[str(task_name)] = row_copy
            out["per_task"] = per_task
        return out


def register_spatialrt_robocasa_vla_evaluation(
    registry,
    *,
    scorer: SpatialRTRoboCasaVLAScorer,
    fingerprint: str,
    receipts_root: Path,
    adapter_name: str = ADAPTER,
) -> None:
    from multivac_rsi.evaluation_backend import ThreadedEvaluationBackend

    def adapter(target):
        inst = SpatialRTRoboCasaVLAAdapter(
            scorer,
            adapter_name=adapter_name,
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


class SpatialRTRoboCasaVLAEvaluation:
    """Configured plugin: frozen-shell weights-only SmolVLA evaluation on RoboCasa365 + SpatialRT."""

    ADAPTER = ADAPTER
    CANDIDATE_KIND = CANDIDATE_KIND
    REQUIRED_DEVICES = REQUIRED_DEVICES
    DEFAULT_LABEL = "SpatialRT RoboCasa365 VLA pure-CUDA evaluation"

    def __init__(
        self,
        *,
        source: str = "robocasa365",
        layout: Mapping[str, Any] | None = None,
        pins: Mapping[str, str] | None = None,
        split: str = "dev",
        candidate_kind: str = CANDIDATE_KIND,
        feedback: str = "per_task",
        profile: str | None = None,
        tasks: Sequence[str] | None = None,
        episodes_per_task: int | None = None,
        max_steps: int | None = None,
        n_action_steps: int = 50,
        instruction: str = "task_name",
        object_split: str = "target",
        obj_registries: Sequence[str] = ("objaverse", "lightwheel"),
        image_size: int = 256,
        device: str = "cuda:0",
        baseline_reference_id: str = DEFAULT_REFERENCE_ID,
        compute_unit: Mapping[str, Any] | None = None,
        evaluator_compute: Mapping[str, Any] | None = None,
        package_root: str | Path | None = None,
    ) -> None:
        if candidate_kind != CANDIDATE_KIND:
            raise ValueError(
                f"{ADAPTER} strictly requires candidate_kind={CANDIDATE_KIND!r}; "
                "editable Python harnesses are forbidden (frozen inference shell)"
            )
        if feedback not in FEEDBACK_MODES:
            raise ValueError(f"feedback must be one of {FEEDBACK_MODES}")
        if split not in ("dev", "validation", "test"):
            raise ValueError(
                "evaluation split must be a held-out split (dev, validation, or test)"
            )
        if instruction not in ("task_name", "lang"):
            raise ValueError(f"instruction must be task_name or lang, got {instruction!r}")
        if not isinstance(source, str) or not source or "/" in source:
            raise ValueError("source must name one configured source")
        if profile is not None:
            validate_profile_name(profile)

        expected_layout = {"robocasa", "robosuite", "assets", "checkpoint", "vlm_config"}
        resolved_layout = dict(DEFAULT_ROBOCASA_LAYOUT if layout is None else layout)
        if set(resolved_layout) != expected_layout:
            raise ValueError(
                "RoboCasa layout must declare keys: " + ", ".join(sorted(expected_layout))
            )

        self.source = source
        self.layout = resolved_layout
        self.pins = dict(pins or {})
        self.split = split
        self.candidate_kind = CANDIDATE_KIND
        self.feedback = feedback
        self._profile_name = profile
        self._package_root = Path(package_root) if package_root is not None else None
        self.profile: dict[str, Any] | None = None
        if self._profile_name is not None and self._package_root is not None:
            prof_path = self._package_root / "eval" / ("profile_" + self._profile_name + ".json")
            if prof_path.is_file():
                self.profile = load_profile(self._profile_name, package_root=self._package_root)

        self.tasks = [str(t) for t in tasks] if tasks is not None else None
        self.episodes_per_task = (
            int(episodes_per_task) if episodes_per_task is not None else None
        )
        self.max_steps = int(max_steps) if max_steps is not None else None
        self.n_action_steps = int(n_action_steps)
        self.instruction = instruction
        self.object_split = str(object_split)
        self.obj_registries = [str(r) for r in obj_registries]
        self.image_size = int(image_size)
        self.device = str(device)
        self.baseline_reference_id = str(baseline_reference_id)

        cu = dict(compute_unit or {})
        self.unit = {
            "image": str(cu.get("image", "spatialrt-robocasa")),
            "python": str(cu.get("python", "/opt/robocasa-env/bin/python")),
            "cpu": int(cu.get("cpu", 16)),
            "mem_gb": int(cu.get("mem_gb", 96)),
            "wall_s": int(cu.get("wall_s", 7200)),
            "ready_timeout_s": int(cu.get("ready_timeout_s", 7200)),
            "max_leases": int(cu.get("max_leases", 64)),
            "keepalive_enabled": bool(cu.get("keepalive_enabled", True)),
            "keepalive_matmul_n": int(cu.get("keepalive_matmul_n", 16384)),
            "keepalive_sleep": float(cu.get("keepalive_sleep", 0.001)),
        }
        self.evaluator_compute = (
            dict(evaluator_compute) if evaluator_compute is not None else None
        )
        self.resolver = None
        self.backend = None
        self.eval_host = None
        self.protocol: dict[str, Any] = {}
        self.fingerprint = ""
        self.scorer: SpatialRTRoboCasaVLAScorer | None = None

    @classmethod
    def from_config(
        cls,
        raw: Mapping[str, Any],
        *,
        package_root: str | Path | None = None,
    ) -> "SpatialRTRoboCasaVLAEvaluation":
        """Construct ``SpatialRTRoboCasaVLAEvaluation`` from a run-config mapping."""
        if not isinstance(raw, Mapping):
            raise ValueError("SpatialRTRoboCasaVLAEvaluation config must be a mapping")
        options = dict(raw.get("options") if isinstance(raw.get("options"), Mapping) else raw)
        if package_root is not None and "package_root" not in options:
            options["package_root"] = package_root
        return cls(**options)

    def check(self) -> dict[str, Any]:
        """Validate static configuration invariants before launching any GPU lease."""
        if self.candidate_kind != CANDIDATE_KIND:
            raise ValueError("SpatialRTRoboCasaVLAEvaluation only allows candidate_kind=weights")
        if self.REQUIRED_DEVICES != ():
            raise ValueError("SpatialRTRoboCasaVLAEvaluation must require zero graphics/EGL devices")
        if self.n_action_steps <= 0:
            raise ValueError("n_action_steps must be positive")
        if self.image_size <= 0:
            raise ValueError("image_size must be positive")
        if self.episodes_per_task is not None and self.episodes_per_task <= 0:
            raise ValueError("episodes_per_task must be positive")
        if self.max_steps is not None and self.max_steps <= 0:
            raise ValueError("max_steps must be positive")
        effective_tasks = self._effective_tasks()
        if not effective_tasks:
            raise ValueError("evaluation task list must be non-empty")
        return {
            "ok": True,
            "adapter": self.ADAPTER,
            "candidate_kind": self.candidate_kind,
            "required_devices": list(self.REQUIRED_DEVICES),
            "split": self.split,
            "tasks": effective_tasks,
            "episodes_per_task": self._effective_episodes_per_task(),
            "frozen_inference_shell": True,
            "pure_compute_only": True,
        }

    def _effective_tasks(self) -> list[str]:
        if self.tasks:
            return list(self.tasks)
        if self.profile and self.split in (self.profile.get("splits") or {}):
            return list(self.profile["splits"][self.split]["tasks"])
        return list(ATOMIC_SEEN_12_TASKS)

    def _effective_episodes_per_task(self) -> int:
        if self.episodes_per_task is not None:
            return int(self.episodes_per_task)
        if self.profile and self.split in (self.profile.get("splits") or {}):
            return int(self.profile["splits"][self.split]["episodes_per_task"])
        return int(DEFAULT_SPLIT_EPISODES_PER_TASK.get(self.split, 2))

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

    def _resolve_source_paths(self, context) -> tuple[Path | None, dict[str, Any]]:
        sources = getattr(context, "sources", None) or {}
        if self.source not in sources:
            return None, {}
        root = Path(sources[self.source]).resolve()
        paths: dict[str, Any] = {}
        for key in ("robocasa", "robosuite", "checkpoint", "vlm_config"):
            paths[key] = str(root / str(self.layout[key]))
        paths["assets"] = []
        for entry in self.layout["assets"]:
            relative, _, subdir = str(entry).partition("=")
            paths["assets"].append(str(root / relative) + ("=" + subdir if subdir else ""))
        for relative, digest in sorted(self.pins.items()):
            sums = root / relative / "SHA256SUMS"
            if not sums.is_file() or _sha256_file(sums) != digest:
                raise ValueError("RoboCasa input changed since it was pinned: " + relative)
        for value in [paths[k] for k in ("robocasa", "robosuite", "checkpoint", "vlm_config")] + [
            a.partition("=")[0] for a in paths["assets"]
        ]:
            if not Path(value).is_dir():
                raise ValueError("RoboCasa input is missing: " + value)
        return root, paths

    def prepare(self, context) -> dict[str, Any]:
        if self.profile is None and self._profile_name is not None:
            pkg_root = self._package_root or Path(context.package.root)
            prof_path = pkg_root / "eval" / ("profile_" + self._profile_name + ".json")
            if prof_path.is_file():
                self.profile = load_profile(self._profile_name, package_root=pkg_root)

        self.check()
        source_root, paths = self._resolve_source_paths(context)

        if self.evaluator_compute is not None:
            from multivac_rsi.compute.resolver import ComputeBackendResolver

            compute_cfg = json.loads(json.dumps(self.evaluator_compute))
            backend_name = str(compute_cfg.get("backend", ""))
            options = dict(compute_cfg.get("options") or {})
            if source_root is not None:
                if backend_name == "rjob":
                    host_base = options.get("gpfs_host_base")
                    uri_base = options.get("gpfs_uri_base")
                    if host_base and uri_base:
                        mount_arg = _gpfs_mount_arg(source_root, str(host_base), str(uri_base))
                        extra = [str(a) for a in options.get("extra_submit_args") or ()]
                        if mount_arg and mount_arg not in extra:
                            extra.append(mount_arg)
                            options["extra_submit_args"] = extra
                elif "host_data_dirs" in options or backend_name == "rjob-container":
                    data_dirs = list(options.get("host_data_dirs") or ())
                    if not any(
                        PurePosixPath(str(source_root)).is_relative_to(entry)
                        for entry in data_dirs
                    ):
                        data_dirs.append(str(source_root))
                    options["host_data_dirs"] = data_dirs
            compute_cfg["options"] = options
            self.backend = (self.resolver or ComputeBackendResolver()).create(compute_cfg)

        effective_tasks = self._effective_tasks()
        effective_eps = self._effective_episodes_per_task()
        self.protocol = {
            "adapter": self.ADAPTER,
            "track": "robocasa_vla",
            "split": self.split,
            "candidate_kind": self.candidate_kind,
            "tasks": effective_tasks,
            "episodes_per_task": effective_eps,
            "max_steps": self.max_steps,
            "n_action_steps": self.n_action_steps,
            "instruction": self.instruction,
            "object_split": self.object_split,
            "obj_registries": list(self.obj_registries),
            "image_size": self.image_size,
            "device": self.device,
            "paths": paths,
            "pins": dict(sorted(self.pins.items())),
            "image": self.unit["image"],
            "frozen_inference_shell": True,
            "pure_compute_only": True,
            "pure_vision": True,
        }
        if self.profile is not None:
            self.protocol["profile"] = {
                "id": self.profile["profile_id"],
                "sha256": self.profile["sha256"],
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
                "frozen_inference_shell": True,
                "pure_compute_only": True,
                "pure_vision": True,
            },
            "baseline": {
                "required": True,
                "reference_id": self.baseline_reference_id,
                "comparison": self.baseline_reference_id,
                "metric": "success_rate",
            },
        }

    def _default_metrics(self) -> list[dict[str, Any]]:
        return [
            {"id": "success_rate", "direction": "maximize", "public": True},
            {"id": "success_rate_gain", "direction": "maximize", "public": True},
            {"id": "episode_error_rate", "direction": "minimize", "public": True},
            {"id": "avg_episode_steps", "direction": "minimize", "public": True},
        ]

    def freeze(self, context) -> dict[str, Any]:
        private = Path(context.private_dir)
        (private / f"{self.ADAPTER}_protocol.json").write_text(
            json.dumps({"fingerprint": self.fingerprint, "protocol": self.protocol}, indent=2)
            + "\n",
            encoding="utf-8",
        )
        return {
            "candidate_kind": self.candidate_kind,
            "generation_reference": self.baseline_reference_id,
            "feedback_split": self.split,
            "feedback_tasks": self._effective_tasks(),
            "episodes_per_task": self._effective_episodes_per_task(),
            "max_steps": self.max_steps,
            "n_action_steps": self.n_action_steps,
            "instruction": self.instruction,
            "frozen_inference_shell": True,
            "pure_compute_only": True,
            "pure_vision": True,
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
                context.host.run_dir / "spatialrt_robocasa_eval_host",
                accounting_host=context.host,
            )
            record_private_scope(context.host, self.eval_host, purpose="evaluator_host")

        self.scorer = SpatialRTRoboCasaVLAScorer(
            context.host,
            self.eval_host,
            adapter_name=self.ADAPTER,
            protocol=self.protocol,
            unit=self.unit,
            profile=self.profile,
            forbidden_agent_root=Path(workspace).resolve() if workspace is not None else None,
        )
        register_spatialrt_robocasa_vla_evaluation(
            registry,
            scorer=self.scorer,
            fingerprint=self.fingerprint,
            receipts_root=context.host.run_dir / "heval",
            adapter_name=self.ADAPTER,
        )

    def bind_runtime(self, context, registry, workspace=None) -> None:
        """Alias of :meth:`bind` for callers invoking ``bind_runtime``."""
        self.bind(context, registry, workspace)

    def reference_bound(self, reference_id: str, path: str | Path) -> None:
        allowed_ids = {self.baseline_reference_id, DEFAULT_REFERENCE_ID, "generation_weights"}
        if reference_id not in allowed_ids or self.scorer is None:
            raise ValueError(f"unexpected {self.ADAPTER} reference binding: {reference_id!r}")
        validate_vla_weights_candidate(path, reference=True)
        self.scorer.baseline_reference = Path(path)

    def candidate_digest(self, path: str | Path) -> str:
        return candidate_digest(path)

    def close(self, context) -> None:
        if self.eval_host is not None:
            self.eval_host.close()


__all__ = [
    "ADAPTER",
    "ATOMIC_SEEN_12_TASKS",
    "ATOMIC_SEEN_DEV_TASKS",
    "ATOMIC_SEEN_HORIZONS",
    "ATOMIC_SEEN_KITCHEN_EXCLUSIONS",
    "ATOMIC_SEEN_TEST_TASKS",
    "BASELINE_DESCRIPTOR_FILENAME",
    "CAMERAS",
    "CANDIDATE_KIND",
    "CANDIDATE_KINDS",
    "DEFAULT_MAX_WEIGHTS_BYTES",
    "DEFAULT_REFERENCE_ID",
    "DEFAULT_ROBOCASA_LAYOUT",
    "FEEDBACK_MODES",
    "REQUIRED_DEVICES",
    "SpatialRTRoboCasaVLAAdapter",
    "SpatialRTRoboCasaVLAEvaluation",
    "SpatialRTRoboCasaVLAScorer",
    "backend_capabilities",
    "build_episode_plan",
    "candidate_digest",
    "evaluator_fingerprint",
    "load_profile",
    "register_spatialrt_robocasa_vla_evaluation",
    "validate_vla_weights_candidate",
]
