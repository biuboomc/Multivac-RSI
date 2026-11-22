"""AI4AI source replay through the shared evaluation lifecycle.

Only this task plugin interprets proxy128/Formal413 and fresh DPO replay.
The runner is a trusted Host dependency; it is never serialized to the Agent.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from typing import Mapping

from multivac_rsi.adapters import EvaluationReceipt
from multivac_rsi.compute.backend import BackendError
from multivac_rsi.config_snapshot import thaw_json
from multivac_rsi.eval_contract import EvalProfile
from multivac_rsi.evaluation_backend import EvaluationCapabilities, EvaluationExecutionError, ThreadedEvaluationBackend
from multivac_rsi_evals_ai4ai.ai4ai_dpo import DpoProtocolError, validate_receipt, validate_source_patch


NAME = "ai4ai_dpo_replay"


def evaluator_fingerprint(profile: EvalProfile, image: str, protocol: Mapping[str, object]) -> str:
    """Bind the fixed replay code and deployment's asset/source manifest."""
    from multivac_rsi.plugin_trees import package_file
    sources = ("ai4ai_dpo_evaluation.py", "ai4ai_dpo.py", "ai4ai_dpo_lease.py", "ai4ai_dpo_score_checkpoints.py", "ai4ai_dpo_runtime.py")
    manifest = {
        'evaluation_bridge_sha256':hashlib.sha256(package_file('multivac_rsi/evaluation_backend.py').read_bytes()).hexdigest(),
        "plugin_sources": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in sources},
        "profile": thaw_json(profile.raw), "image": image, "protocol": thaw_json(protocol),
    }
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    return "ai4ai-dpo@sha256:" + digest


class Ai4aiDpoEvaluationAdapter:
    name = NAME

    def __init__(self, runner, profile: EvalProfile, fingerprint: str):
        self.runner = runner
        self.profile = profile
        self.fingerprint = fingerprint
        self._receipt = None
        self.phase = str((profile.raw or {}).get("ai4ai_phase") or "")
        if self.phase not in {"proxy", "formal"}:
            raise DpoProtocolError("DPO profile must bind proxy or formal phase")

    def validate_target(self, target: Mapping[str, object]) -> None:
        expected_split = "public128" if self.phase == "proxy" else "hidden413"
        if target.get("adapter") != NAME:
            raise DpoProtocolError("configured DPO adapter differs from bound plugin")
        if target.get("modality") != "llm" or target.get("candidate_kind") not in {"code", "source_patch"}:
            raise DpoProtocolError("DPO evaluator requires an LLM source patch")
        if target.get("split") != expected_split:
            raise DpoProtocolError("configured DPO split differs from bound phase")
        metrics = target.get("metrics", ())
        if not metrics or any(not isinstance(metric, Mapping) or metric.get("id") != self.profile.primary_metric for metric in metrics):
            raise DpoProtocolError("configured DPO metric differs from bound profile")
        if target.get("evaluator_runtime", {}).get("fingerprint") != self.fingerprint:
            raise DpoProtocolError("configured DPO evaluator fingerprint differs from bound replay")
        if target.get("feedback", "aggregate") not in {"aggregate", "none"}:
            raise DpoProtocolError("DPO evaluator supports aggregate or no feedback")

    def prepare(self, target, *, run_dir: Path) -> Path:
        self.validate_target(target)
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def score(self, candidate, target, *, run_dir: Path) -> EvaluationReceipt:
        self.prepare(target, run_dir=run_dir)
        path = Path(candidate)
        patch_sha256 = validate_source_patch(path)
        context = target.get("execution_context", {})
        if context.get("candidate_sha256") and context["candidate_sha256"] != patch_sha256:
            raise DpoProtocolError("DPO candidate differs from the submitted frozen source")
        # Frozen source is the only candidate passed across the private boundary.
        try:
            score=getattr(self.runner,'score',None)
            raw = dict(score(path,self.phase,self.profile,run_dir=run_dir,evaluator_fingerprint=self.fingerprint)
                if callable(score) else self.runner(path, self.phase, self.profile))
        except BackendError as error:
            # Compute startup/transport failures are not evidence that a source
            # method underperforms. Keep private diagnostics out of feedback.
            raise EvaluationExecutionError(str(error), kind="infrastructure", retryable=False) from error
        if validate_source_patch(path)!=patch_sha256:raise DpoProtocolError('DPO source changed during evaluation')
        return self._store_receipt(raw,patch_sha256,target,run_dir)

    def resume_score(self,target,*,run_dir):
        self.validate_target(target)
        digest=target.get('execution_context',{}).get('candidate_sha256')
        if not digest:raise DpoProtocolError('DPO recovery requires original candidate identity')
        raw=self.runner.restore_score(run_dir=run_dir,phase=self.phase,profile=self.profile,
            evaluator_fingerprint=self.fingerprint,candidate_sha256=digest)
        return self._store_receipt(raw,digest,target,run_dir)

    def _store_receipt(self,raw,patch_sha256,target,run_dir):
        context=target.get('execution_context',{})
        score = validate_receipt(raw, expected_metric=self.profile.primary_metric,
                                 expected_rows=128 if self.phase == "proxy" else 413)
        (run_dir / "private_replay_receipt.json").write_text(json.dumps(raw, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        receipt = EvaluationReceipt(
            self.name, self.fingerprint, str(context.get("candidate_sha256") or patch_sha256),
            {self.profile.primary_metric: score}, str(run_dir / "receipt.json"),
            {"samples": 128 if self.phase == "proxy" else 413, "phase": self.phase,
             "patch_sha256": patch_sha256, "fresh_retrain": True},
        )
        (run_dir / "receipt.json").write_text(json.dumps(asdict(receipt), sort_keys=True, indent=2) + "\n", encoding="utf-8")
        self._receipt = receipt
        return receipt

    def receipt(self) -> EvaluationReceipt | None:
        return self._receipt

    def project_feedback(self, receipt, *, policy):
        names = set(policy.get("metrics", ())) if policy.get("feedback", "aggregate") == "aggregate" else set()
        return {"metrics": {key: value for key, value in receipt.metrics.items() if key in names}}


def register_dpo_evaluation(registry, *, runner, profile, image: str, protocol: Mapping[str, object]) -> str:
    recovery=protocol.get('replay_recovery','terminal')
    if recovery not in {'terminal','settled'}:raise ValueError('DPO replay_recovery must be terminal or settled')
    selected=recovery=='settled'
    if selected and not callable(getattr(runner,'restore_score',None)):
        raise ValueError('DPO runner does not implement original settled score recovery')
    fingerprint = evaluator_fingerprint(profile, image, protocol)

    def adapter(target):
        instance = Ai4aiDpoEvaluationAdapter(runner, profile, fingerprint)
        instance.validate_target(target)
        return instance

    def backend(target):
        adapter(target)  # Negotiate protocol before provisioning replay workers.
        return ThreadedEvaluationBackend(adapter, EvaluationCapabilities(
            name=NAME, modalities=frozenset({"llm"}), candidate_kinds=frozenset({"code", "source_patch"}),
            resume_running=selected,
        ),resume_callback=(lambda handle,retained:adapter(retained).resume_score(retained,run_dir=handle.run_dir)) if selected else None)

    registry.register("evaluation", NAME, adapter)
    registry.register("evaluation_backend", NAME, backend)
    return fingerprint
