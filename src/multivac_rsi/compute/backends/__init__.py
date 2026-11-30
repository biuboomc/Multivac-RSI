"""Backend adapters (the compatibility layer's concrete side).

Built-in backends are ``LocalProcessBackend`` (``local``) and
``DockerSiblingBackend`` (``docker``). Additional scheduler and runtime
backends are provided by plugin distributions and discovered automatically.

Register new adapters with ``register("name", factory)`` or the
``multivac_rsi.runtimes`` (canonical) / ``multivac_rsi.backends`` (legacy)
entry-point groups (auto-discovered dynamically by name).
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Any, Callable

from multivac_rsi.compute.backend import ComputeBackend
from multivac_rsi.compute.backends.docker import DockerSiblingBackend
from multivac_rsi.compute.backends.local import LocalProcessBackend

CANONICAL_ENTRY_POINT_GROUP = "multivac_rsi.runtimes"
ENTRY_POINT_GROUP = "multivac_rsi.backends"
ENTRY_POINT_GROUPS = (CANONICAL_ENTRY_POINT_GROUP, ENTRY_POINT_GROUP)

_BUILTINS: MappingProxyType[str, Callable[..., ComputeBackend]] = MappingProxyType({
    "local": LocalProcessBackend,
    "docker": DockerSiblingBackend,
})

_REGISTRY: dict[str, Callable[..., ComputeBackend]] = dict(_BUILTINS)


def builtin_backends() -> frozenset[str]:
    """Return the names of the platform's true built-in backends."""
    return frozenset(_BUILTINS)


def _discovered_entry_point_items() -> dict[str, tuple[str, Any]]:
    """Read and validate entry-point metadata across canonical and legacy groups."""
    from multivac_rsi.plugin_reference import installed

    discovered: dict[str, tuple[str, Any]] = {}
    for group in ENTRY_POINT_GROUPS:
        seen_in_group: set[str] = set()
        for entry in sorted(installed(group), key=lambda item: str(getattr(item, "name", ""))):
            raw_name = getattr(entry, "name", None)
            if not isinstance(raw_name, str) or not raw_name.strip():
                raise ValueError(f"{group} registers a backend with no name")
            name = raw_name.strip()
            if name in _BUILTINS:
                raise ValueError(f"{group} registers {name!r}, which shadows a built-in backend")
            if name in seen_in_group:
                raise ValueError(f"{group} registers backend {name!r} twice")
            seen_in_group.add(name)
            if name in discovered:
                prev_group, existing = discovered[name]
                if getattr(existing, "value", existing) == getattr(entry, "value", entry):
                    continue
                raise ValueError(
                    f"conflicting runtime backend entry points for {name!r} across {prev_group} and {group}"
                )
            discovered[name] = (group, entry)
    return discovered


def _discovered_entry_points() -> dict[str, Any]:
    """Read and validate entry-point metadata without loading any factory."""
    return {name: entry for name, (_group, entry) in _discovered_entry_point_items().items()}


def register(name: str, factory: Callable[..., ComputeBackend]) -> None:
    _REGISTRY[name] = factory


def get_backend(name: str, **kw) -> ComputeBackend:
    if name in _REGISTRY:
        factory = _REGISTRY[name]
    else:
        discovered = _discovered_entry_point_items()
        item = discovered.get(name)
        if item is None:
            known = sorted(set(_REGISTRY) | set(discovered))
            raise KeyError(f"unknown backend {name!r}; known: {known}")
        group, entry = item
        factory = entry.load()
        if not callable(factory):
            raise TypeError(f"{group}:{name} must load a callable backend factory")
    return factory(**kw)


def available() -> list[str]:
    return sorted(set(_REGISTRY) | set(_discovered_entry_points()))


available_runtimes = available
builtin_runtimes = builtin_backends
get_runtime = get_backend
register_runtime = register


__all__ = [
    "CANONICAL_ENTRY_POINT_GROUP",
    "DockerSiblingBackend",
    "ENTRY_POINT_GROUP",
    "ENTRY_POINT_GROUPS",
    "LocalProcessBackend",
    "available",
    "available_runtimes",
    "builtin_backends",
    "builtin_runtimes",
    "get_backend",
    "get_runtime",
    "register",
    "register_runtime",
]
