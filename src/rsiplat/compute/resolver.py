"""Run-scoped Compute factories shared by the driver and trusted task plugins."""
from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from rsiplat.config_snapshot import thaw_json


class ComputeBackendResolver:
    """Only the factories explicitly selected by this run are available.

    This object never mutates the process-wide backend registry. A task's
    separate evaluator can select the same installed custom factories as its
    driver, without importing arbitrary plugins or falling back to a builtin.
    Physical workspace and isolation capabilities are negotiated separately.
    """
    def __init__(self, factories=None):
        from rsiplat.compute.backends import available
        selected = dict(factories or {})
        if set(selected) & set(available()):
            raise ValueError("selected Compute factories cannot shadow builtin backends")
        if any(not isinstance(name, str) or not name or not callable(factory)
               for name, factory in selected.items()):
            raise TypeError("selected Compute factories require names and callable factories")
        self._factories = MappingProxyType(selected)

    def create(self, specification):
        from rsiplat.compute.backends import available, get_backend
        if not isinstance(specification, Mapping) or set(specification) - {"backend", "options"}:
            raise ValueError("Compute specification requires backend and optional options")
        name = specification.get("backend")
        options = specification.get("options", {})
        if not isinstance(name, str) or not name or not isinstance(options, Mapping):
            raise ValueError("Compute backend and options are invalid")
        options = thaw_json(options)
        if name in self._factories:
            return self._factories[name](**options)
        if name not in available():
            raise ValueError("Compute backend was not explicitly selected or builtin")
        return get_backend(name, **options)
