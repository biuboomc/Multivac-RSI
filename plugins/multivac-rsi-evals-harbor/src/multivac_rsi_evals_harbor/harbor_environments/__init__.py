"""Harbor execution environments selectable by name in run configuration.

A configured Harbor evaluation names its environment. Names registered here
resolve to an ``import_path`` that Harbor loads as a custom environment; any
other name is passed through as one of Harbor's built-in environment types
(``docker``, ``e2b``, ``opensandbox``, ...). Register further providers with
``register(name, "module:Class")``.
"""
from __future__ import annotations

from typing import Any, Mapping

_REGISTRY: dict[str, str] = {
    "brainbox": "multivac_rsi_evals_harbor.harbor_environments.brainbox:BrainboxEnvironment",
}


def register(name: str, import_path: str) -> None:
    if not name or ":" not in import_path:
        raise ValueError("register a name with a 'module:Class' import path")
    _REGISTRY[name] = import_path


def available() -> list[str]:
    return sorted(_REGISTRY)


def harbor_environment_config(section: Mapping[str, Any]) -> dict[str, Any]:
    """Translate ``{"type": name, "kwargs": {...}}`` into Harbor's environment config."""
    if set(section) - {"type", "kwargs"}:
        raise ValueError(f"unknown Harbor environment keys: {sorted(set(section) - {'type', 'kwargs'})}")
    name = section.get("type")
    if not isinstance(name, str) or not name:
        raise ValueError("Harbor environment requires a type")
    kwargs = dict(section.get("kwargs") or {})
    if name in _REGISTRY:
        return {"import_path": _REGISTRY[name], "kwargs": kwargs}
    return {"type": name, "kwargs": kwargs}
