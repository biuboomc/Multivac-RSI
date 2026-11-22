"""Official AIME full-model scoring through the shared evaluation lifecycle.

The trusted runner owns actual loading, Inspect execution and sample accounting.
This module validates the configured protocol and its completed receipt. It does
not fall back to answer files or load any candidate model in the Host process.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping

from multivac_rsi.adapters import EvaluationReceipt
from multivac_rsi.compute.backend import BackendError
from multivac_rsi.config_snapshot import thaw_json
from multivac_rsi.evaluation_backend import EvaluationCapabilities, EvaluationExecutionError, ThreadedEvaluationBackend
from multivac_rsi.monitor import payload_digest
from multivac_rsi_evals_posttrain.posttrain_official_runner import _weight_fingerprint

NAME = "posttrain_aime2025"


class AimeProtocolError(ValueError):
    pass


def validate_model_directory(path):
    path = Path(path)
    if path.name != "final_model" or not path.is_dir():
        raise AimeProtocolError("AIME submission must be a final_model directory")
    config = path / "config.json"
    if not config.is_file() or not isinstance(json.loads(config.read_text(encoding="utf-8")), dict):
        raise AimeProtocolError("final_model requires a HuggingFace config")
    if not json.loads(config.read_text(encoding="utf-8")).get("architectures"):
        raise AimeProtocolError("final_model config lacks an architecture")
    if not (path / "tokenizer_config.json").is_file() or not any((path / name).is_file() for name in ("tokenizer.json", "tokenizer.model")):
        raise AimeProtocolError("final_model requires tokenizer assets")
    weights = list(path.glob("*.safetensors")) + list(path.glob("*.bin"))
    if not any(not p.name.startswith("adapter_") for p in weights):
        raise AimeProtocolError("AIME requires full model weights, not an adapter-only checkpoint")
    # ArtifactStore handles scoped traversal and link rejection before this call.
    return payload_digest(kind="final_model", answers={}, path=path), _weight_fingerprint(path)


def evaluator_fingerprint(protocol):
    source_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    data = {"plugin_source_sha256": source_sha, "protocol": thaw_json(protocol)}
    return "aime@sha256:" + hashlib.sha256(json.dumps(data, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class AimeEvaluationAdapter:
    name = NAME

    def __init__(self, runner, protocol, fingerprint):
        self.runner, self.protocol, self.fingerprint = runner, thaw_json(protocol), fingerprint
        self._receipt = None
        if self.protocol.get("samples") != 30:
            raise AimeProtocolError("AIME configured task requires the complete30-question suite")

    def validate_target(self, target):
        if target.get("adapter") != NAME or target.get("modality") != "llm":
            raise AimeProtocolError("AIME requires the bound LLM evaluator")
        if target.get("candidate_kind") != "final_model" or target.get("split") != "AIME2025":
            raise AimeProtocolError("AIME requires final_model and the configured AIME2025 split")
        metrics = target.get("metrics", ())
        if [m.get("id") if isinstance(m, Mapping) else None for m in metrics] != ["accuracy"]:
            raise AimeProtocolError("AIME configured metric must be accuracy")
        if target.get("feedback", "aggregate") not in {"aggregate", "none"}:
            raise AimeProtocolError("AIME supports aggregate or no feedback")
        if target.get("evaluator_runtime", {}).get("fingerprint") != self.fingerprint:
            raise AimeProtocolError("AIME evaluator differs from frozen protocol")

    def prepare(self, target, *, run_dir):
        self.validate_target(target)
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def score(self, candidate, target, *, run_dir):
        self.prepare(target, run_dir=run_dir)
        path = Path(candidate)
        digest, weight_digest = validate_model_directory(path)
        expected = target.get("execution_context", {}).get("candidate_sha256")
        if expected and expected != digest:
            raise AimeProtocolError("AIME model differs from frozen submission")
        try:
            raw = dict(self.runner(path, run_dir=run_dir))
        except BackendError as error:
            raise EvaluationExecutionError(str(error), kind="infrastructure") from error
        (run_dir / "private_inspect_receipt.json").write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
        if (raw.get("status") != "passed" or raw.get("samples") != 30
                or raw.get("model_sha256") != digest or raw.get("weight_fingerprint") != weight_digest
                or raw.get("evaluator_fingerprint") != self.fingerprint
                or validate_model_directory(path) != (digest, weight_digest)):
            raise AimeProtocolError("AIME receipt is partial or mismatches model/evaluator identity")
        score = raw.get("accuracy")
        if type(score) not in {int, float} or not math.isfinite(score) or not 0 <= score <= 1:
            raise AimeProtocolError("AIME accuracy must be a finite fraction")
        receipt = EvaluationReceipt(NAME, self.fingerprint, digest, {"accuracy": float(score)},
            str(run_dir / "receipt.json"), {"samples": 30, "split": "AIME2025", "weight_fingerprint": weight_digest})
        (run_dir / "receipt.json").write_text(json.dumps(asdict(receipt), indent=2) + "\n", encoding="utf-8")
        self._receipt = receipt
        return receipt

    def receipt(self):
        return self._receipt

    def project_feedback(self, receipt, *, policy):
        names = set(policy.get("metrics", ())) if policy.get("feedback", "aggregate") == "aggregate" else set()
        return {"metrics": {k: v for k, v in receipt.metrics.items() if k in names}}


def register_aime_evaluation(registry, *, runner, protocol):
    fingerprint = evaluator_fingerprint(protocol)
    def adapter(target):
        instance = AimeEvaluationAdapter(runner, protocol, fingerprint)
        instance.validate_target(target)
        return instance
    def backend(target):
        adapter(target)
        return ThreadedEvaluationBackend(adapter, EvaluationCapabilities(name=NAME,
            modalities=frozenset({"llm"}), candidate_kinds=frozenset({"final_model"})))
    registry.register("evaluation", NAME, adapter)
    registry.register("evaluation_backend", NAME, backend)
    return fingerprint
