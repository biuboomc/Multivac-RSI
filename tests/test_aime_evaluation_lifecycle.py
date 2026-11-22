import hashlib
import json
from pathlib import Path

import pytest

from multivac_rsi.config_snapshot import thaw_json
from multivac_rsi.evaluation_runtime import default_evaluation_registry, evaluation_backend_from_config
from multivac_rsi.monitor import payload_digest
from multivac_rsi_evals_posttrain.posttrain_official_runner import _weight_fingerprint
from multivac_rsi_evals_posttrain.aime_evaluation import register_aime_evaluation


def model(tmp_path):
    path = tmp_path / "final_model"
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"architectures": ["MiniCPMForCausalLM"]}))
    (path / "tokenizer_config.json").write_text("{}")
    (path / "tokenizer.json").write_text("{}")
    (path / "model.safetensors").write_bytes(b"fixture-only-not-loadable")
    return path


def target(fingerprint):
    return {"adapter": "posttrain_aime2025", "modality": "llm", "suite": "AIME 2025",
            "split": "AIME2025", "candidate_kind": "final_model", "feedback": "aggregate",
            "metrics": [{"id": "accuracy", "direction": "maximize"}], "execution_mode": "async",
            "backend_api_version": "multivac_rsi.evaluation_backend.v1",
            "evaluator_runtime": {"fingerprint": fingerprint}}


def raw_result(path, fingerprint):
    return {"status": "passed", "samples": 30, "accuracy": .4,
            "model_sha256": payload_digest(kind="final_model", answers={}, path=path),
            "weight_fingerprint": _weight_fingerprint(path), "evaluator_fingerprint": fingerprint,
            "private_inspect_log": "sealed-aime-answer"}


def test_aime_reports_declared_accuracy_and_restores_completed_receipt(tmp_path):
    path = model(tmp_path)
    protocol = {"samples": 30, "image": "test@sha256:pinned", "inspect": "pinned", "template_sha256": "fixed"}
    observed = []
    registry = default_evaluation_registry()
    fingerprint = None
    def runner(candidate, *, run_dir):
        observed.append((candidate, run_dir))
        return raw_result(candidate, fingerprint)
    fingerprint = register_aime_evaluation(registry, runner=runner, protocol=protocol)
    backend = evaluation_backend_from_config(target(fingerprint), registry=registry)
    try:
        handle = backend.evaluate(path, target(fingerprint), run_dir=tmp_path / "eval")
        assert backend.wait(handle, timeout_s=10).state == "completed"
        receipt = backend.receipt(handle)
        assert dict(receipt.metrics) == {"accuracy": .4}
        assert receipt.model_fingerprint == payload_digest(kind="final_model", answers={}, path=path)
        assert "sealed-aime-answer" not in json.dumps(thaw_json(receipt.metadata))
        assert "sealed-aime-answer" in (tmp_path / "eval/private_inspect_receipt.json").read_text()
        assert len(observed) == 1
        assert backend.resume(handle) == handle
    finally:
        backend.close()


@pytest.mark.parametrize("change", [{"samples": 29}, {"status": "partial"}, {"accuracy": float("inf")},
    {"accuracy": True}, {"model_sha256": "wrong"}, {"weight_fingerprint": "wrong"},
    {"evaluator_fingerprint": "wrong"}])
def test_partial_or_mismatched_aime_receipts_rejected(tmp_path, change):
    from multivac_rsi_evals_posttrain.aime_evaluation import AimeEvaluationAdapter
    path = model(tmp_path)
    raw = raw_result(path, "fixed")
    raw.update(change)
    adapter = AimeEvaluationAdapter(lambda *a, **k: raw, {"samples": 30}, "fixed")
    with pytest.raises(ValueError):
        adapter.score(path, target("fixed"), run_dir=tmp_path / "eval")
    assert not (tmp_path / "eval/receipt.json").exists()


@pytest.mark.parametrize("change", [{"candidate_kind": "weights"}, {"split": "validation"},
    {"metrics": [{"id": "aime2025_accuracy"}]}, {"feedback": "per_item"}])
def test_target_mismatch_rejected_before_evaluator(change):
    calls = []
    registry = default_evaluation_registry()
    fingerprint = register_aime_evaluation(registry, runner=lambda *a, **k: calls.append(a), protocol={"samples": 30})
    with pytest.raises(ValueError):
        evaluation_backend_from_config({**target(fingerprint), **change}, registry=registry)
    assert calls == []


def test_adapter_only_checkpoint_rejected_before_runner(tmp_path):
    from multivac_rsi_evals_posttrain.aime_evaluation import AimeEvaluationAdapter
    path = model(tmp_path)
    (path / "model.safetensors").rename(path / "adapter_model.safetensors")
    calls = []
    adapter = AimeEvaluationAdapter(lambda *a, **k: calls.append(a), {"samples": 30}, "fixed")
    with pytest.raises(ValueError, match="full model"):
        adapter.score(path, target("fixed"), run_dir=tmp_path / "eval")
    assert calls == []
