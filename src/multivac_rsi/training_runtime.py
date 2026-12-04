"""Host assembly of explicitly configured training plugins."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from multivac_rsi.adapters import AdapterRegistry
from multivac_rsi.config_snapshot import freeze_json, thaw_json
from multivac_rsi.training import TrainingCapabilities

TRAINER_ENTRY_POINT_GROUP = "multivac_rsi.trainers"
CORE_TRAINERS = frozenset({"python_method", "pinned_program"})


@dataclass(frozen=True)
class TrainerRegistration:
    """One training adapter plugin registration."""

    factory: Callable[[Mapping[str, object]], object]
    catalog_entry_fn: Callable[[], object] | None = None

    def __call__(self, configuration: Mapping[str, object]) -> object:
        if not callable(self.factory):
            raise TypeError("trainer registration factory must be callable")
        return self.factory(configuration)

    def catalog_entry(self):
        if self.catalog_entry_fn is None:
            return None
        if not callable(self.catalog_entry_fn):
            raise TypeError("trainer registration catalog_entry_fn must be callable")
        return self.catalog_entry_fn()


def _resolve_trainer_factory(loaded: object, name: str) -> Callable[[Mapping[str, object]], object]:
    if isinstance(loaded, TrainerRegistration):
        factory = loaded.factory
    elif hasattr(loaded, "factory") and callable(getattr(loaded, "factory")):
        factory = getattr(loaded, "factory")
    elif callable(loaded):
        factory = loaded
    else:
        raise TypeError(f"{TRAINER_ENTRY_POINT_GROUP}:{name} registration must be callable")
    if not callable(factory):
        raise TypeError(f"{TRAINER_ENTRY_POINT_GROUP}:{name} factory must be callable")
    return factory


def default_training_registry() -> AdapterRegistry:
    from multivac_rsi import plugin_reference
    from multivac_rsi.compute.lease import LeaseSpec, Role

    registry = AdapterRegistry()

    def method_factory(configuration):
        from multivac_rsi.trainers.python_method import PythonMethodAdapter

        allowed = {
            "adapter", "lease", "algorithm", "entrypoint", "output_subdir", "required_output_files",
            "nonempty_output_globs", "python", "dependencies", "env", "arguments", "input_paths",
            "output_path", "output_type", "required_algorithms",
        }
        if set(configuration) - allowed:
            raise ValueError("unknown Python method configuration fields")
        lease = configuration.get("lease")
        if not isinstance(lease, Mapping) or "role" in lease:
            raise ValueError("method training lease role is fixed")
        kwargs = {name: configuration[name] for name in allowed - {"adapter", "lease", "required_algorithms"} if name in configuration}
        return PythonMethodAdapter(lease=LeaseSpec(role=Role.TRAIN, **lease), **kwargs)

    registry.register("training", "python_method", method_factory)

    def pinned_factory(configuration):
        from multivac_rsi.trainers.pinned_program import PinnedProgramAdapter

        allowed = {
            "adapter", "lease", "algorithm", "program", "program_sha256", "arguments", "python",
            "dependencies", "env", "data_required_files", "required_output_files",
            "nonempty_output_globs", "documentation", "required_algorithms", "triton_cache_manager",
        }
        if set(configuration) - allowed:
            raise ValueError("unknown pinned program configuration fields")
        lease = configuration.get("lease")
        if not isinstance(lease, Mapping) or "role" in lease:
            raise ValueError("pinned program training lease role is fixed")
        kwargs = {name: configuration[name] for name in allowed - {"adapter", "lease", "required_algorithms"} if name in configuration}
        return PinnedProgramAdapter(lease=LeaseSpec(role=Role.TRAIN, **lease), **kwargs)

    registry.register("training", "pinned_program", pinned_factory)

    seen: set[str] = set()
    entries = sorted(
        plugin_reference.installed(TRAINER_ENTRY_POINT_GROUP),
        key=lambda item: (str(getattr(item, "name", "")), str(getattr(item, "value", ""))),
    )
    for entry in entries:
        raw_name = getattr(entry, "name", None)
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError(f"{TRAINER_ENTRY_POINT_GROUP} entry point name must be a non-empty string")
        name = raw_name.strip()
        if name in CORE_TRAINERS:
            raise ValueError(f"{TRAINER_ENTRY_POINT_GROUP} entry point {name!r} cannot shadow core trainer")
        if name in seen:
            raise ValueError(f"duplicate {TRAINER_ENTRY_POINT_GROUP} entry point {name!r}")
        seen.add(name)
        loaded = entry.load()
        factory = _resolve_trainer_factory(loaded, name)
        registry.register(
            "training",
            name,
            factory,
            metadata={"entry_point": str(getattr(entry, "value", "")), "group": TRAINER_ENTRY_POINT_GROUP},
        )
    return registry


def training_adapter_from_config(configuration, *, registry=None):
    if not isinstance(configuration, Mapping):
        raise ValueError("training configuration must be an object")
    registry = registry if registry is not None else default_training_registry()
    configured = thaw_json(freeze_json(configuration))
    adapter = registry.validate("training", registry.create("training", configured.get("adapter", ""), configuration=configured))
    capabilities = adapter.capabilities()
    if not isinstance(capabilities, TrainingCapabilities) or capabilities.name != configured.get("adapter"):
        raise ValueError("training capability identity differs from configuration")
    if capabilities.asynchronous or capabilities.resume_running:
        raise ValueError("this training adapter contract does not implement async or running restoration")
    required = configured.get("required_algorithms", [])
    if (
        not isinstance(required, list)
        or any(not isinstance(name, str) or not name for name in required)
        or len(set(required)) != len(required)
        or not set(required) <= capabilities.algorithms
    ):
        raise ValueError("requested training algorithms are not supported")
    return adapter
