"""Run-scoped Compute factories shared by the driver and trusted task plugins."""
from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from multivac_rsi.config_snapshot import thaw_json


class ComputeBackendResolver:
    """Only the factories explicitly selected by this run are available.

    This object never mutates the process-wide backend registry. A task's
    separate evaluator can select the same installed custom factories as its
    driver, without importing arbitrary plugins or falling back to a builtin.
    Physical workspace and isolation capabilities are negotiated separately.
    """
    def __init__(self, factories=None):
        from multivac_rsi.compute.backends import builtin_backends
        selected = dict(factories or {})
        if set(selected) & set(builtin_backends()):
            raise ValueError("selected Compute factories cannot shadow builtin backends")
        if any(not isinstance(name, str) or not name or not callable(factory)
               for name, factory in selected.items()):
            raise TypeError("selected Compute factories require names and callable factories")
        self._factories = MappingProxyType(selected)

    def create(self, specification):
        from multivac_rsi.compute.backends import available, get_backend
        if not isinstance(specification, Mapping) or set(specification) - {"backend", "options"}:
            raise ValueError("Compute specification requires backend and optional options")
        name = specification.get("backend")
        options = specification.get("options", {})
        if not isinstance(name, str) or not name or not isinstance(options, Mapping):
            raise ValueError("Compute backend and options are invalid")
        options = thaw_json(options)
        # How long a unit may wait to be placed is the gateway's bound, not a
        # backend argument: taken off here so every backend accepts it, and
        # handed to the gateway on the backend (multivac_rsi.placement).
        from multivac_rsi.placement import PLACEMENT_TIMEOUT, SITE_PLACEMENT_TIMEOUT, parse_placement_timeout
        timeouts = {}
        for key in (PLACEMENT_TIMEOUT, SITE_PLACEMENT_TIMEOUT):
            if key in options:
                timeouts[key] = parse_placement_timeout(options.pop(key), "compute options " + key)
        if name in self._factories:
            backend = self._factories[name](**options)
        elif name not in available():
            raise ValueError("Compute backend was not explicitly selected or builtin")
        else:
            backend = get_backend(name, **options)
        for key, value in timeouts.items():
            setattr(backend, key, value)
        return backend
