from __future__ import annotations

from rsiplat.adapters import AdapterRegistry, ArtifactStoreAdapter, EvaluationReceipt
from rsiplat.artifacts import ArtifactStore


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


def test_artifact_store_adapter_freezes_fingerprints_and_restores(tmp_path):
    source = tmp_path / "candidate.txt"
    source.write_text("candidate", encoding="utf-8")
    adapter = ArtifactStoreAdapter(ArtifactStore(tmp_path / "store"))

    frozen = adapter.freeze(source, metadata={"kind": "source_patch"})
    token = adapter.store(source, name="candidate-copy.txt")
    restored = tmp_path / "restored.txt"
    adapter.restore(token, destination=restored)

    assert frozen["artifact"]["sha256"] == adapter.fingerprint(source)
    assert frozen["metadata"] == {"kind": "source_patch"}
    assert restored.read_text(encoding="utf-8") == "candidate"
