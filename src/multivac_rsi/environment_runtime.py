"""Host-side selection of an environment adapter by name.

The evaluation runtime has had this for every evaluator since the beginning:
a target names an adapter, the Host builds it from a registry, and nothing in
a task package can import Python. Environment plugins register under the
``multivac_rsi.environments`` entry-point group and are discovered dynamically.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from multivac_rsi.adapters import AdapterRegistry
from multivac_rsi.config_snapshot import freeze_json, thaw_json

ENVIRONMENT_ENTRY_POINT_GROUP = "multivac_rsi.environments"


class EnvironmentRuntimeError(RuntimeError):
    pass


@dataclass(frozen=True)
class EnvironmentRegistration:
    """One environment adapter plugin registration."""

    factory: Callable[[Mapping[str, object]], object]
    catalog_entry_fn: Callable[[], object] | None = None
    descriptor_shape_fn: Callable[[], tuple[tuple[str, ...], tuple[str, ...]]] | None = None

    def __call__(self, target: Mapping[str, object]) -> object:
        if not callable(self.factory):
            raise TypeError("environment registration factory must be callable")
        return self.factory(target)

    def catalog_entry(self):
        if self.catalog_entry_fn is None:
            return None
        if not callable(self.catalog_entry_fn):
            raise TypeError("environment registration catalog_entry_fn must be callable")
        return self.catalog_entry_fn()

    def descriptor_shape(self):
        if self.descriptor_shape_fn is None:
            return None
        if not callable(self.descriptor_shape_fn):
            raise TypeError("environment registration descriptor_shape_fn must be callable")
        return self.descriptor_shape_fn()


def _resolve_environment_factory(loaded: object, name: str) -> Callable[[Mapping[str, object]], object]:
    if isinstance(loaded, EnvironmentRegistration):
        factory = loaded.factory
    elif hasattr(loaded, "factory"):
        factory = getattr(loaded, "factory")
    elif callable(loaded):
        factory = loaded
    else:
        raise TypeError(f"{ENVIRONMENT_ENTRY_POINT_GROUP}:{name} registration must be callable")
    if not callable(factory):
        raise TypeError(f"{ENVIRONMENT_ENTRY_POINT_GROUP}:{name} factory must be callable")
    return factory


def default_environment_registry(*, discover: bool = True) -> AdapterRegistry:
    """Discover installed environment plugins under ``multivac_rsi.environments``."""
    from multivac_rsi import plugin_reference

    registry = AdapterRegistry()
    if not discover:
        return registry
    seen: set[str] = set()
    entries = sorted(
        plugin_reference.installed(ENVIRONMENT_ENTRY_POINT_GROUP),
        key=lambda item: (str(getattr(item, "name", "")), str(getattr(item, "value", ""))),
    )
    for entry in entries:
        raw_name = getattr(entry, "name", None)
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError(f"{ENVIRONMENT_ENTRY_POINT_GROUP} entry point name must be a non-empty string")
        name = raw_name.strip()
        if name in seen:
            raise ValueError(f"duplicate {ENVIRONMENT_ENTRY_POINT_GROUP} entry point {name!r}")
        seen.add(name)
        loaded = entry.load()
        factory = _resolve_environment_factory(loaded, name)
        registry.register(
            "environment",
            name,
            factory,
            metadata={"entry_point": str(getattr(entry, "value", "")), "group": ENVIRONMENT_ENTRY_POINT_GROUP},
        )
    return registry


def environment_adapter_from_config(target: Mapping[str, object], *,
                                    registry: AdapterRegistry | None = None) -> object:
    """Host-only assembly; configuration cannot import arbitrary Python code."""
    if not isinstance(target, Mapping):
        raise EnvironmentRuntimeError("an environment target is a mapping")
    registry = registry if registry is not None else default_environment_registry()
    name = str(target.get("adapter") or "").strip()
    if not name:
        raise EnvironmentRuntimeError("an environment target names its adapter")
    if name not in registry.names("environment"):
        installed = ", ".join(registry.names("environment")) or "<none>"
        raise EnvironmentRuntimeError(
            f"unknown environment adapter {name!r}; this Host carries {installed}")
    adapter = registry.create("environment", name, target=thaw_json(freeze_json(target)))
    return registry.validate("environment", adapter)
