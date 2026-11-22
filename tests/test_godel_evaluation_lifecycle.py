import json
from pathlib import Path

import pytest

from multivac_rsi.evaluation_runtime import default_evaluation_registry, evaluation_backend_from_config
from multivac_rsi.config_snapshot import thaw_json
from multivac_rsi_evals_solvers.godel_evaluation import register_godel_evaluation


def protocol():
    return {"upstream_commit": "test-pinned", "assets": {"gpqa": "a" * 64, "drop": "b" * 64},
            "model": {"model": "gemini-3.8-flash", "timeout_s": 7200},
            "validation_rows": {"gpqa": 32, "drop": 128},
            "test_rows": {"gpqa": 166, "drop": 800}, "test_repeats": {"gpqa": 5, "drop": 1}}


def target(fingerprint):
    return {"adapter": "godel_host_eval", "modality": "llm", "suite": "GPQA Diamond + DROP",
            "split": "validation", "candidate_kind": "source_solver", "feedback": "aggregate",
            "metrics": [{"id": "gpqa_accuracy"}, {"id": "drop_f1"}],
            "evaluator_runtime": {"fingerprint": fingerprint}, "execution_mode": "async",
            "backend_api_version": "multivac_rsi.evaluation_backend.v1"}


def test_one_source_reports_two_metrics_and_keeps_row_receipts_private(tmp_path):
    source = tmp_path / "solver.py"
    source.write_text("def solve(task, model_call): return model_call(task)\n")
    observed = []
    def run(path, *, split, run_dir):
        observed.append((path, split))
        return {"status": "passed", "solver_sha256": __import__("hashlib").sha256(path.read_bytes()).hexdigest(),
                "split": split, "rows": {"gpqa": 32, "drop": 128},
                "repeats": {"gpqa": 1, "drop": 1},
                "metrics": {"gpqa_accuracy": .5, "drop_f1": .625},
                "scores": {"gpqa": [1] * 16 + [0] * 16, "drop": [.625] * 128},
                "private_detail": "sealed-answer-marker"}
    registry = default_evaluation_registry()
    fingerprint = register_godel_evaluation(registry, runner=run, protocol=protocol())
    config = target(fingerprint)
    backend = evaluation_backend_from_config(config, registry=registry)
    try:
        handle = backend.evaluate(source, config, run_dir=tmp_path / "eval")
        assert backend.wait(handle, timeout_s=10).state == "completed"
        receipt = backend.receipt(handle)
        assert dict(receipt.metrics) == {"gpqa_accuracy": .5, "drop_f1": .625}
        assert "sealed-answer-marker" not in json.dumps(thaw_json(receipt.metadata))
        assert "sealed-answer-marker" in (tmp_path / "eval/private_solver_receipt.json").read_text()
        assert observed == [(source, "validation")]
        assert backend.resume(handle) == handle
    finally:
        backend.close()


@pytest.mark.parametrize("change", [
    {"candidate_kind": "code"}, {"split": "validation,test"},
    {"metrics": [{"id": "average_score"}]}, {"feedback": "per_item"},
    {"evaluator_runtime": {"fingerprint": "wrong"}},
])
def test_invalid_contract_rejected_before_runner(change):
    calls = []
    registry = default_evaluation_registry()
    fingerprint = register_godel_evaluation(registry, runner=lambda *a, **k: calls.append(a), protocol=protocol())
    config = {**target(fingerprint), **change}
    with pytest.raises(ValueError):
        evaluation_backend_from_config(config, registry=registry)
    assert calls == []


@pytest.mark.parametrize("change", [
    {"rows": {"gpqa": 1, "drop": 128}}, {"solver_sha256": "wrong"},
    {"metrics": {"gpqa_accuracy": float("nan"), "drop_f1": .5}},
    {"status": "partial"}, {"repeats": {"gpqa": 5, "drop": 1}},
])
def test_partial_mismatched_and_nonfinite_receipts_cannot_complete(tmp_path, change):
    from multivac_rsi_evals_solvers.godel_evaluation import GodelEvaluationAdapter
    source = tmp_path / "solver.py"
    source.write_text("def solve(task, model_call): return 'A'\n")
    raw = {"status": "passed", "solver_sha256": __import__("hashlib").sha256(source.read_bytes()).hexdigest(),
           "split": "validation", "rows": {"gpqa": 32, "drop": 128},
           "repeats": {"gpqa": 1, "drop": 1}, "metrics": {"gpqa_accuracy": .5, "drop_f1": .5}}
    raw.update(change)
    adapter = GodelEvaluationAdapter(lambda *a, **k: raw, protocol(), "fixed")
    with pytest.raises(ValueError):
        adapter.score(source, target("fixed"), run_dir=tmp_path / "eval")
    assert not (tmp_path / "eval/receipt.json").exists()
