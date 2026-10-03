from __future__ import annotations

from rsiplat.adapters import AdapterRegistry, EvaluationReceipt


def test_adapter_registry_is_explicit_and_metadata_is_host_side():
    registry = AdapterRegistry()
    registry.register("environment", "fake", lambda **kw: kw, metadata={"project": "test"})
    assert registry.names("environment") == ("fake",)
    assert registry.create("environment", "fake", seed=3) == {"seed": 3}
    assert registry.describe("environment", "fake").metadata["project"] == "test"


def test_evaluation_receipt_is_a_stable_cross_adapter_shape():
    receipt = EvaluationReceipt(
        adapter="fake",
        evaluator_fingerprint="eval@sha256:x",
        model_fingerprint="model@sha256:y",
        metrics={"accuracy": 0.5},
    )
    assert receipt.metrics["accuracy"] == 0.5
