"""Host assembly of explicitly configured offline batch inference plugins."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from multivac_rsi.adapters import AdapterRegistry
from multivac_rsi.config_snapshot import freeze_json, thaw_json
from multivac_rsi.inference import InferenceCapabilities

INFERENCER_ENTRY_POINT_GROUP = "multivac_rsi.inferencers"
_ALLOWED_INFERENCE_LEASE_FIELDS = frozenset({"image", "timeout_s", "gpu", "gpu_mem_gb", "cpu", "mem_gb", "disk_gb"})


@dataclass(frozen=True)
class InferenceRegistration:
    """One offline batch inference adapter plugin registration."""

    factory: Callable[[Mapping[str, object]], object]
    catalog_entry_fn: Callable[[], object] | None = None

    def __call__(self, configuration: Mapping[str, object]) -> object:
        if not callable(self.factory):
            raise TypeError("inferencer registration factory must be callable")
        return self.factory(configuration)

    def catalog_entry(self):
        if self.catalog_entry_fn is None:
            return None
        if not callable(self.catalog_entry_fn):
            raise TypeError("inferencer registration catalog_entry_fn must be callable")
        return self.catalog_entry_fn()


def inference_lease_from_config(configuration: Mapping[str, object]):
    """Validate the inference lease section and fix its role to ``Role.INFER``."""
    from multivac_rsi.compute.lease import LeaseSpec, Role

    lease = configuration.get("lease")
    if not isinstance(lease, Mapping) or set(lease) - _ALLOWED_INFERENCE_LEASE_FIELDS:
        raise ValueError("inference role is fixed; lease contains only supported resource fields")
    return LeaseSpec(role=Role.INFER, **lease)


def _resolve_inferencer_factory(loaded: object, name: str) -> Callable[[Mapping[str, object]], object]:
    if isinstance(loaded, InferenceRegistration):
        factory = loaded.factory
    elif hasattr(loaded, "factory") and callable(getattr(loaded, "factory")):
        factory = getattr(loaded, "factory")
    elif callable(loaded):
        factory = loaded
    else:
        raise TypeError(f"{INFERENCER_ENTRY_POINT_GROUP}:{name} registration must be callable")
    if not callable(factory):
        raise TypeError(f"{INFERENCER_ENTRY_POINT_GROUP}:{name} factory must be callable")
    return factory


def default_inference_registry(*, discover: bool = True) -> AdapterRegistry:
    from multivac_rsi import plugin_reference

    registry = AdapterRegistry()
    if not discover:
        return registry

    seen: set[str] = set()
    entries = sorted(
        plugin_reference.installed(INFERENCER_ENTRY_POINT_GROUP),
        key=lambda item: (str(getattr(item, "name", "")), str(getattr(item, "value", ""))),
    )
    for entry in entries:
        raw_name = getattr(entry, "name", None)
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError(f"{INFERENCER_ENTRY_POINT_GROUP} entry point name must be a non-empty string")
        name = raw_name.strip()
        if name in seen:
            raise ValueError(f"duplicate {INFERENCER_ENTRY_POINT_GROUP} entry point {name!r}")
        seen.add(name)
        loaded = entry.load()
        factory = _resolve_inferencer_factory(loaded, name)
        registry.register(
            "inference",
            name,
            factory,
            metadata={"entry_point": str(getattr(entry, "value", "")), "group": INFERENCER_ENTRY_POINT_GROUP},
        )
    return registry


def inference_adapter_from_config(configuration, *, registry=None):
    if not isinstance(configuration, Mapping):
        raise ValueError("inference configuration must be an object")
    registry = registry if registry is not None else default_inference_registry()
    configured = thaw_json(freeze_json(configuration))
    adapter = registry.validate("inference", registry.create("inference", configured.get("adapter", ""), configuration=configured))
    caps = adapter.capabilities()
    if not isinstance(caps, InferenceCapabilities) or caps.name != configured.get("adapter"):
        raise ValueError("inference capability identity differs")
    if caps.asynchronous or caps.serving:
        raise ValueError("batch inference contract does not implement async or serving")
    required = configured.get("required_input_types", [])
    if (
        not isinstance(required, list)
        or any(not isinstance(name, str) or not name for name in required)
        or len(set(required)) != len(required)
        or not set(required) <= caps.input_types
    ):
        raise ValueError("requested inference input types are unsupported")
    return adapter
