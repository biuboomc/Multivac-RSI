"""Backend adapters (the compatibility layer's concrete side).

Built-in backends are ``LocalProcessBackend`` (``local``) and
``DockerSiblingBackend`` (``docker``). Additional scheduler and runtime
backends are provided by plugin distributions and discovered automatically.

Register new adapters with ``register("name", factory)`` or the
``multivac_rsi.backends`` entry-point group (auto-discovered by name).
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Any, Callable

from multivac_rsi.compute.backend import ComputeBackend
from multivac_rsi.compute.backends.docker import DockerSiblingBackend
from multivac_rsi.compute.backends.local import LocalProcessBackend

ENTRY_POINT_GROUP = "multivac_rsi.backends"

_BUILTINS: MappingProxyType[str, Callable[..., ComputeBackend]] = MappingProxyType({
    "local": LocalProcessBackend,
    "docker": DockerSiblingBackend,
})

_REGISTRY: dict[str, Callable[..., ComputeBackend]] = dict(_BUILTINS)


def builtin_backends() -> frozenset[str]:
    """Return the names of the platform's true built-in backends."""
    return frozenset(_BUILTINS)


def _discovered_entry_points() -> dict[str, Any]:
    """Read and validate entry-point metadata without loading any factory."""
    from multivac_rsi.plugin_reference import installed

    discovered: dict[str, Any] = {}
    for entry in sorted(installed(ENTRY_POINT_GROUP), key=lambda item: str(getattr(item, "name", ""))):
        raw_name = getattr(entry, "name", None)
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError(f"{ENTRY_POINT_GROUP} registers a backend with no name")
        name = raw_name.strip()
        if name in _BUILTINS:
            raise ValueError(f"{ENTRY_POINT_GROUP} registers {name!r}, which shadows a built-in backend")
        if name in discovered:
            raise ValueError(f"{ENTRY_POINT_GROUP} registers backend {name!r} twice")
        discovered[name] = entry
    return discovered


def register(name: str, factory: Callable[..., ComputeBackend]) -> None:
    _REGISTRY[name] = factory


def get_backend(name: str, **kw) -> ComputeBackend:
    if name in _REGISTRY:
        factory = _REGISTRY[name]
    else:
        discovered = _discovered_entry_points()
        entry = discovered.get(name)
        if entry is None:
            known = sorted(set(_REGISTRY) | set(discovered))
            raise KeyError(f"unknown backend {name!r}; known: {known}")
        factory = entry.load()
        if not callable(factory):
            raise TypeError(f"{ENTRY_POINT_GROUP}:{name} must load a callable backend factory")
    return factory(**kw)


def available() -> list[str]:
    return sorted(set(_REGISTRY) | set(_discovered_entry_points()))


__all__ = [
    "DockerSiblingBackend",
    "ENTRY_POINT_GROUP",
    "LocalProcessBackend",
    "available",
    "builtin_backends",
    "get_backend",
    "register",
]
