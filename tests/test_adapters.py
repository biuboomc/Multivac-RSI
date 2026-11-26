from __future__ import annotations

import ast
import inspect
from pathlib import Path
from types import FunctionType

from multivac_rsi.adapters import (
    ADAPTER_METHODS,
    AdapterRegistry,
    ArtifactStoreAdapter,
    ComputeAdapter,
    ComputeClientAdapter,
    EnvironmentAdapterBridge,
    EvaluationReceipt,
    ModelServingAdapterBridge,
)
from multivac_rsi.compute.backend import Capabilities
from multivac_rsi.compute.client import ComputeClient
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
# ----------------------------------------- the capability an adapter can hide
#
# A backend declares what its transport guarantees; a consumer that needs the
# guarantee reads it off whatever compute object it was handed and refuses
# unless the answer is a declared yes. Two such objects exist: the
# ``ComputeClient`` the Host keeps, which ``harbor_weights._lease_proxy`` reads
# through ``host.host_compute()``, and the ``ComputeClientAdapter`` that
# ``EvaluationRuntimeContext.compute`` carries, which is what a task package's
# evaluation is handed. A capability the adapter does not forward is one the
# second kind of consumer cannot see at all, so its fail-closed guard refuses
# every backend -- including the one that declared the capability. That is not
# a hypothesis: two runs of the mu-bench timing pilot were refused by exactly
# this, on a deployment whose backend declares ``env_out_of_band=True``.


def _client_stub(declared):
    """A client-shaped object whose only job is to declare the capability."""
    return type("StubComputeClient", (), {"env_out_of_band": lambda self: declared})()


def test_the_adapter_answers_with_what_the_backend_declared():
    for declared in (True, False):
        assert ComputeClientAdapter(_client_stub(declared)).env_out_of_band() is declared


def test_the_capability_keeps_the_shape_the_real_classes_give_it():
    """Pinned against the producers, because the shape is what a guard gets wrong.

    On ``ComputeClient`` it is a method, and a bound method is truthy whatever
    it returns: a guard that tests the attribute instead of calling it passes
    on every backend. On ``Capabilities`` it is a field whose default is False,
    so a backend that says nothing has not said yes.
    """
    assert isinstance(inspect.getattr_static(ComputeClient, "env_out_of_band"), FunctionType)
    assert Capabilities.__dataclass_fields__["env_out_of_band"].default is False


def test_the_protocol_asks_the_question_a_native_adapter_has_to_answer():
    assert callable(getattr(ComputeAdapter, "env_out_of_band", None))


def test_a_native_adapter_that_stays_silent_still_registers_and_reads_as_none():
    """Silence is refused at the one call that needs it, not at registration.

    ``ADAPTER_METHODS["compute"]`` leaves the capability out on purpose: an
    adapter whose transport cannot keep ``exec``'s environment off the argv is
    still a usable compute adapter, and only a caller handing that transport a
    credential has to refuse it. Requiring it here would retire every adapter
    written against this contract so far.
    """
    native = type("NativeCompute", (), {name: (lambda self, *a, **k: None)
                                        for name in ADAPTER_METHODS["compute"]})()
    assert AdapterRegistry().validate("compute", native) is native
    assert "env_out_of_band" not in ADAPTER_METHODS["compute"]
    assert getattr(native, "env_out_of_band", None) is None


# ------------------------------ and no second capability hidden the same way
#: The expressions a capability is read off that make the read the adapter's
#: business. ``caps``, ``backend`` and ``budget`` are not here: a consumer
#: reading ``backend.capabilities()`` already has the declaration.
COMPUTE_OBJECT_WORDS = ("compute", "client")

ROOT = Path(__file__).resolve().parents[1]


def capability_reads_off_a_compute_object(root=None):
    """Every ``getattr(<compute object>, "<capability>")`` in the tree, by name.

    The universe of names is taken from the producer -- the ``Capabilities``
    dataclass -- so a capability added there is covered the day it is added and
    there is no list in this file to keep in step. The ``getattr`` form is the
    one a fail-closed guard writes when the attribute may be missing, which is
    exactly the read an adapter can quietly answer ``None`` to.
    """
    root = ROOT if root is None else Path(root)
    names = set(Capabilities.__dataclass_fields__)
    found: dict[str, list[str]] = {}
    for directory in ("src", "plugins", "examples"):
        base_dir = root / directory
        if not base_dir.is_dir():
            continue
        for file in sorted(base_dir.rglob("*.py")):
            try:
                tree = ast.parse(file.read_text(encoding="utf-8"))
            except (SyntaxError, UnicodeDecodeError):
                continue
            for node in ast.walk(tree):
                if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                        and node.func.id == "getattr" and len(node.args) >= 2
                        and isinstance(node.args[1], ast.Constant)
                        and node.args[1].value in names):
                    continue
                base = ast.unparse(node.args[0]).lower()
                if any(word in base for word in COMPUTE_OBJECT_WORDS):
                    found.setdefault(node.args[1].value, []).append(
                        "%s:%d" % (file.relative_to(root), node.lineno))
    return found


def test_the_scan_separates_a_compute_object_from_a_capabilities_value(tmp_path):
    """The scanner itself, on a tree whose answer is known."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "consumer.py").write_text(
        'a = getattr(self.context.compute, "env_out_of_band", None)\n'
        'b = getattr(caps, "devices", None)\n'
        'c = getattr(compute, "tracked_executions", None)\n'
        'd = getattr(backend, "network_modes", None)\n', encoding="utf-8")
    assert sorted(capability_reads_off_a_compute_object(tmp_path)) == [
        "env_out_of_band", "tracked_executions"]


def test_every_capability_read_off_a_compute_object_is_one_the_adapter_answers():
    found = capability_reads_off_a_compute_object()
    assert found, "the scan reads nothing any more, so it has stopped measuring"
    hidden = {name: where for name, where in found.items()
              if not callable(getattr(ComputeClientAdapter, name, None))}
    assert hidden == {}, hidden


def test_the_adapter_forwards_no_capability_that_nobody_reads():
    """Forwarding is a decision per capability, not a sweep of the dataclass."""
    forwarded = {name for name in Capabilities.__dataclass_fields__
                 if callable(getattr(ComputeClientAdapter, name, None))}
    assert forwarded == set(capability_reads_off_a_compute_object())
