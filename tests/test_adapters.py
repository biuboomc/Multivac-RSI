from __future__ import annotations

from multivac_rsi.adapters import (
    AdapterRegistry,
    ArtifactStoreAdapter,
    EnvironmentAdapterBridge,
    EvaluationReceipt,
    ModelServingAdapterBridge,
)
from multivac_rsi.agent_driver import OpenAICompatibleDriver
from multivac_rsi.runner.harness import HarnessAdapterBridge, HarnessCapabilities, HarnessTurnResult
from multivac_rsi.artifacts import ArtifactStore


def test_adapter_registry_is_explicit_and_metadata_is_host_side():
    registry = AdapterRegistry()
    registry.register("environment", "fake", lambda **kw: kw, metadata={"project": "test"})
    assert registry.names("environment") == ("fake",)
    assert registry.create("environment", "fake", seed=3) == {"seed": 3}
    assert registry.describe("environment", "fake").metadata["project"] == "test"


def test_adapter_registry_validates_external_contracts_before_runtime():
    registry = AdapterRegistry()
    good = type("GoodEnvironment", (), {
        "reset": lambda self, **_: None,
        "observe": lambda self: {},
        "act": lambda self, action: None,
        "snapshot": lambda self: None,
        "restore": lambda self, snapshot: None,
        "close": lambda self: None,
    })()
    assert registry.validate("environment", good) is good
    try:
        registry.validate("environment", object())
    except TypeError as exc:
        assert "reset" in str(exc) and "close" in str(exc)
    else:
        raise AssertionError("missing adapter methods must fail validation")


def test_adapter_registry_validates_agent_driver_usage_contract():
    registry = AdapterRegistry()
    driver = OpenAICompatibleDriver.local_serve("http://serve/v1", model="controller")
    assert registry.validate("agent_driver", driver) is driver


def test_adapter_registry_validates_agent_harness_contract():
    class Harness:
        def capabilities(self):
            return HarnessCapabilities(name="fake", open_source=True)
        def start(self, *, workdir, config):
            pass
        def stop(self):
            pass
        def run_turn(self, prompt, *, session_id=None):
            return HarnessTurnResult(messages=())

    bridge = HarnessAdapterBridge(Harness())
    registry = AdapterRegistry()
    assert registry.validate("agent_harness", bridge) is bridge


def test_adapter_registry_loads_explicit_entry_points_without_manifest_imports():
    class EntryPoint:
        name = "environment/entrypoint-fake"
        value = "fake_package:factory"

        def load(self):
            return lambda **kwargs: {"loaded": kwargs}

    registry = AdapterRegistry()
    loaded = registry.load_entry_points(entries=[EntryPoint()])
    assert loaded == ("environment:entrypoint-fake",)
    assert registry.create("environment", "entrypoint-fake", seed=7) == {"loaded": {"seed": 7}}
    assert registry.describe("environment", "entrypoint-fake").metadata["entry_point"] == EntryPoint.value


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


def test_environment_adapter_bridge_validates_and_delegates():
    class Environment:
        def __init__(self):
            self.calls = []

        def reset(self, *, seed=None, state=None):
            self.calls.append(("reset", seed, state))
            return {"ready": True}

        def observe(self):
            self.calls.append(("observe",))
            return {"value": 1}

        def act(self, action):
            self.calls.append(("act", action))
            return {"ok": True}

        def snapshot(self):
            self.calls.append(("snapshot",))
            return {"value": 1}

        def restore(self, snapshot):
            self.calls.append(("restore", snapshot))

        def close(self):
            self.calls.append(("close",))

    environment = Environment()
    adapter = EnvironmentAdapterBridge(environment)
    assert adapter.reset(seed=7) == {"ready": True}
    assert adapter.observe() == {"value": 1}
    assert adapter.act({"move": "left"}) == {"ok": True}
    snapshot = adapter.snapshot()
    adapter.restore(snapshot)
    adapter.close()
    assert environment.calls == [
        ("reset", 7, None),
        ("observe",),
        ("act", {"move": "left"}),
        ("snapshot",),
        ("restore", {"value": 1}),
        ("close",),
    ]


def test_model_serving_adapter_bridge_delegates_lifecycle():
    class Serving:
        def deploy(self, candidate, *, config):
            return {"candidate": candidate, "config": config}

        def health(self, handle):
            return {"ok": True, "handle": handle}

        def infer(self, handle, request):
            return {"handle": handle, "request": request}

        def handover(self, previous, current):
            return {"previous": previous, "current": current}

        def stop(self, handle):
            return {"stopped": handle}

    bridge = ModelServingAdapterBridge(Serving())
    handle = bridge.deploy("candidate", config={"port": 8000})
    assert bridge.health(handle)["ok"] is True
    assert bridge.infer(handle, {"prompt": "hi"})["request"]["prompt"] == "hi"
    assert bridge.handover("old", handle)["current"] == handle
    assert bridge.stop(handle)["stopped"] == handle
