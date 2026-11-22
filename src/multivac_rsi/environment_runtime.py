"""Host-side selection of an environment adapter by name.

The evaluation runtime has had this for every evaluator since the beginning:
a target names an adapter, the Host builds it from a registry, and nothing in
a task package can import Python. The environment kind had the contract
(``adapters.EnvironmentAdapter``, six methods) and a slot in every evaluation
runtime context, and no way at all to select one -- ``Host.from_task_package``
took an already-built object that no caller ever passed. So the contract was
unreachable from configuration, which is a different thing from unused.
"""
from __future__ import annotations

from typing import Mapping

from multivac_rsi.adapters import AdapterRegistry
from multivac_rsi.config_snapshot import freeze_json, thaw_json


class EnvironmentRuntimeError(RuntimeError):
    pass


def default_environment_registry() -> AdapterRegistry:
    """Built-in environments and user plugins use the same factory contract."""
    from multivac_rsi.environments.browsergym import BrowsergymEnvironmentAdapter

    registry = AdapterRegistry()

    def browsergym_environment(target):
        return BrowsergymEnvironmentAdapter.from_target(target)

    registry.register("environment", "browsergym", browsergym_environment)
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
        raise EnvironmentRuntimeError(
            f"unknown environment adapter {name!r}; this Host carries "
            + ", ".join(registry.names("environment")))
    adapter = registry.create("environment", name, target=thaw_json(freeze_json(target)))
    return registry.validate("environment", adapter)
