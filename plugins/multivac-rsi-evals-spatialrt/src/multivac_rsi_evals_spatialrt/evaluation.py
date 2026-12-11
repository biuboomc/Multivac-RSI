"""Layer 3: Decoupled multivac_rsi task-evaluation plugins for SpatialRT (Route 1 Nav3D & Route 2 Isaac Lab).

Key properties:
- Pure-CUDA compute ONLY: ``REQUIRED_DEVICES = ()`` (NO ``egl`` device required — runs on
  standard public compute GPU pools without opening graphics contexts or triggering Xid 109).
- Supports both ``agent_harness`` (policy/planner code) and ``weights`` (PyTorch/VLA checkpoint).
- Strict train vs held-out split separation: ``collector.py`` only allows ``train``, while
  ``evaluation.py`` scores isolated ``dev`` / ``validation`` / ``test`` splits.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from .unit_eval import evaluate_unit

CANDIDATE_KINDS = ("agent_harness", "weights")
REQUIRED_DEVICES: tuple[str, ...] = ()
FEEDBACK_MODES = ("aggregate", "per_task", "none")
HARNESS_SUFFIXES = (".py", ".json", ".md", ".pt", ".pth")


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


def validate_candidate(path: str | Path, *, candidate_kind: str = "agent_harness", max_bytes: int = 512 * 1024 * 1024) -> None:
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
        raise ValueError(f"SpatialRT candidate exceeds size limit")


def evaluator_fingerprint(protocol: Mapping[str, Any]) -> str:
    payload = json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"{protocol['adapter']}@sha256:{_sha256_bytes(payload)}"


def backend_capabilities(adapter_name: str):
    from multivac_rsi.evaluation_backend import EvaluationCapabilities

    return EvaluationCapabilities(
        name=adapter_name,
        modalities=frozenset({"embodied"}),
        candidate_kinds=frozenset(CANDIDATE_KINDS),
        feedback_modes=frozenset(FEEDBACK_MODES),
    )


class SpatialRTScorer:
    """Executes pure-CUDA SpatialRT evaluation locally on GPU or inside a leased compute GPU unit."""

    def __init__(
        self,
        *,
        track: str,
        adapter_name: str,
        protocol: Mapping[str, Any],
        unit: Mapping[str, Any],
        eval_host: Any = None,
    ) -> None:
        self.track = track
        self.adapter_name = adapter_name
        self.protocol = dict(protocol)
        self.unit = dict(unit)
        self.eval_host = eval_host
        self.baseline_reference: Path | None = None
        self._baseline_scores: dict[str, float] = {}

    def __call__(self, candidate: Path, *, split: str, run_dir: Path, reference: bool = False) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        run_dir.mkdir(parents=True, exist_ok=True)
        spec = {
            "track": self.track,
            "split": split,
            "num_episodes": int(self.protocol["num_episodes"]),
            "num_envs": int(self.protocol["num_envs"]),
            "width": int(self.protocol["width"]),
            "height": int(self.protocol["height"]),
            "horizon": int(self.protocol["horizon"]),
            "evaluate_counterfactual": bool(self.protocol.get("evaluate_counterfactual", True)),
            "candidate_path": str(Path(candidate).resolve()),
            "capsule_path": self.protocol.get("capsule_path"),
            "device": str(self.protocol.get("device", "cuda:0")),
            "output_path": str(run_dir / "unit_result.json"),
        }
        (run_dir / "unit_spec.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")

        result = evaluate_unit(spec)
        metrics = dict(result["metrics"])
        if reference:
            self._baseline_scores[split] = float(metrics["success_rate"])
            metrics["success_rate_gain"] = 0.0
        else:
            ref_sr = self._baseline_scores.get(split, 0.0)
            metrics["success_rate_gain"] = round(float(metrics["success_rate"]) - ref_sr, 6)

        metadata = {
            "track": self.track,
            "split": split,
            "reference": reference,
            "physics_backend": result.get("physics_backend"),
            "nominal": result.get("nominal"),
            "counterfactual": result.get("counterfactual"),
            "pure_compute_post": result.get("pure_compute_post"),
        }
        usage = {
            "wall_s": float((result.get("nominal") or {}).get("wall_s", 0.0))
            + float((result.get("counterfactual") or {}).get("wall_s", 0.0)),
            "fps": float((result.get("nominal") or {}).get("fps", 0.0)),
        }
        return metrics, metadata, usage


class SpatialRTAdapter:
    """Evaluation adapter wiring SpatialRTScorer into multivac_rsi EvalBroker."""

    def __init__(self, scorer: SpatialRTScorer, *, adapter_name: str, candidate_kind: str, fingerprint: str, receipts_root: Path) -> None:
        self.scorer = scorer
        self.adapter_name = adapter_name
        self.candidate_kind = candidate_kind
        self.fingerprint = fingerprint
        self.receipts_root = Path(receipts_root)
        self._last_receipt: dict[str, Any] | None = None

    def validate_target(self, target: Mapping[str, Any]) -> None:
        if target.get("adapter") != self.adapter_name:
            raise ValueError(f"target adapter {target.get('adapter')!r} != {self.adapter_name!r}")

    def prepare(self, target: Mapping[str, Any], *, run_dir: Path) -> Path:
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def score(self, candidate: Path, target: Mapping[str, Any], *, run_dir: Path) -> dict[str, Any]:
        validate_candidate(candidate, candidate_kind=self.candidate_kind)
        split = str(target.get("split", "dev"))
        reference = bool((target.get("execution_context") or {}).get("purpose") == "reference")
        metrics, metadata, usage = self.scorer(Path(candidate), split=split, run_dir=Path(run_dir), reference=reference)
        receipt = {
            "adapter": self.adapter_name,
            "evaluator_fingerprint": self.fingerprint,
            "candidate_sha256": candidate_digest(candidate),
            "metrics": metrics,
            "metadata": metadata,
            "usage": usage,
        }
        (Path(run_dir) / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        self._last_receipt = receipt
        return receipt

    def receipt(self) -> dict[str, Any] | None:
        return self._last_receipt

    def project_feedback(self, receipt: Mapping[str, Any], *, policy: Mapping[str, Any]) -> Mapping[str, Any]:
        mode = str(policy.get("feedback", "per_task"))
        if mode == "none":
            return {"metrics": {"success_rate": (receipt.get("metrics") or {}).get("success_rate")}}
        return {
            "metrics": receipt.get("metrics") or {},
            "pure_compute_verified": bool(((receipt.get("metadata") or {}).get("pure_compute_post") or {}).get("pure_compute_verified")),
        }


def register_spatialrt_evaluation(registry, *, scorer: SpatialRTScorer, adapter_name: str, candidate_kind: str, fingerprint: str, receipts_root: Path) -> None:
    from multivac_rsi.evaluation_backend import ThreadedEvaluationBackend

    def adapter(target):
        return SpatialRTAdapter(
            scorer,
            adapter_name=adapter_name,
            candidate_kind=candidate_kind,
            fingerprint=fingerprint,
            receipts_root=receipts_root,
        )

    def backend(target):
        return ThreadedEvaluationBackend(adapter(target), name=adapter_name)

    registry.register("evaluation", adapter_name, adapter)
    registry.register("evaluation_backend", adapter_name, backend)


class _BaseSpatialRTEvaluation:
    """Shared pure-compute SpatialRT task-evaluation plugin base (Route 1 & Route 2)."""

    TRACK: str = "nav3d"
    ADAPTER: str = "spatialrt_nav3d"
    DEFAULT_HORIZON: int = 40
    DEFAULT_LABEL: str = "SpatialRT pure-CUDA evaluation"

    def __init__(
        self,
        *,
        split: str = "dev",
        candidate_kind: str = "agent_harness",
        feedback: str = "per_task",
        num_episodes: int = 64,
        num_envs: int = 64,
        width: int = 128,
        height: int = 128,
        horizon: int | None = None,
        evaluate_counterfactual: bool = True,
        capsule_path: str | None = None,
        compute_unit: Mapping[str, Any] | None = None,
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
        self.unit = {
            "image": str((compute_unit or {}).get("image", "spatialrt-pure-cuda")),
            "cpu": int((compute_unit or {}).get("cpu", 8)),
            "mem_gb": int((compute_unit or {}).get("mem_gb", 64)),
            "wall_s": int((compute_unit or {}).get("wall_s", 3600)),
            "max_leases": int((compute_unit or {}).get("max_leases", 32)),
        }
        self.resolver = None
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
            "execution_mode": "asynchronous",
            "required_devices": list(REQUIRED_DEVICES),
        }

    def prepare(self, context) -> dict[str, Any]:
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
            "train_collector_cli": f"multivac-spatialrt-collect --track {self.TRACK} --split train",
        }

    def bind(self, context, registry, workspace) -> None:
        self.scorer = SpatialRTScorer(
            track=self.TRACK,
            adapter_name=self.ADAPTER,
            protocol=self.protocol,
            unit=self.unit,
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
        return None


class SpatialRTNav3DEvaluation(_BaseSpatialRTEvaluation):
    """Route 1 plugin: pure-CUDA SpatialRT 3D visual navigation (OpenFlyV2 + WorldMutator)."""

    TRACK = "nav3d"
    ADAPTER = "spatialrt_nav3d"
    DEFAULT_HORIZON = 40
    DEFAULT_LABEL = "SpatialRT Nav3D pure-CUDA evaluation"

    def _default_metrics(self) -> list[dict[str, Any]]:
        return [
            {"id": "success_rate", "direction": "maximize", "public": True},
            {"id": "counterfactual_sr", "direction": "maximize", "public": True},
            {"id": "spl", "direction": "maximize", "public": True},
            {"id": "collision_rate", "direction": "minimize", "public": True},
            {"id": "success_rate_gain", "direction": "maximize", "public": True},
            {"id": "episode_error_rate", "direction": "minimize", "public": True},
        ]


class SpatialRTIsaacLabEvaluation(_BaseSpatialRTEvaluation):
    """Route 2 plugin: pure-CUDA SpatialRT + Headless Isaac Lab 3.0 Newton/Warp manipulation."""

    TRACK = "isaaclab"
    ADAPTER = "spatialrt_isaaclab"
    DEFAULT_HORIZON = 45
    DEFAULT_LABEL = "SpatialRT Isaac Lab pure-CUDA manipulation evaluation"

    def _default_metrics(self) -> list[dict[str, Any]]:
        return [
            {"id": "success_rate", "direction": "maximize", "public": True},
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
