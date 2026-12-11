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


def backend_factory(name: str) -> Callable[..., ComputeBackend]:
    """Return the registered backend class or factory callable without instantiating it."""
    if name in _REGISTRY:
        return _REGISTRY[name]
    discovered = _discovered_entry_point_items()
    item = discovered.get(name)
    if item is None:
        known = sorted(set(_REGISTRY) | set(discovered))
        raise KeyError(f"unknown backend {name!r}; known: {known}")
    group, entry = item
    factory = entry.load()
    if not callable(factory):
        raise TypeError(f"{group}:{name} must load a callable backend factory")
    return factory


def _has_unexpanded_template(value: Any) -> bool:
    """True when an option value still contains an unexpanded {placeholder} template string."""
    if isinstance(value, str):
        return "{" in value and "}" in value
    if isinstance(value, dict):
        return any(_has_unexpanded_template(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_unexpanded_template(v) for v in value)
    return False


def _is_probe_filesystem_option(key: str) -> bool:
    """True for option keys that name host/run directories a backend __init__ may mkdir."""
    lowered = key.lower()
    return lowered == "root" or lowered.endswith(("_root", "_dir", "_path", "_mount", "_base"))


def _probe_backend_instance(name: str, options: Any = None, *, for_cli: bool = False) -> Any:
    """Instantiate a backend conservatively for static capability or image-resolution queries.

    Capability/image-resolution probing runs during read-only config validation
    (before a fresh ``run_dir`` exists), so probing must never pass filesystem
    directory options (such as ``root``, ``workspace_root``, or
    ``transfer_temp_root``) or unexpanded ``{placeholder}`` templates that could
    cause a backend constructor to ``mkdir`` inside ``run_dir``.
    """
    import inspect
    factory = backend_factory(name)
    kwargs: dict[str, Any] = {}
    minimal_kwargs: dict[str, Any] = {}
    opts = dict(options) if isinstance(options, dict) else {}
    try:
        sig = inspect.signature(factory)
        params = sig.parameters
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        for k, v in opts.items():
            if _is_probe_filesystem_option(k) or _has_unexpanded_template(v):
                continue
            if accepts_var_kw or k in params:
                kwargs[k] = v
        if not for_cli and "detect" in params:
            kwargs.setdefault("detect", False)
            minimal_kwargs["detect"] = False
    except (TypeError, ValueError):
        pass
    if not for_cli:
        try:
            return factory(**minimal_kwargs)
        except (TypeError, ValueError):
            if kwargs != minimal_kwargs:
                return factory(**kwargs)
            raise
    try:
        return factory(**kwargs)
    except (TypeError, ValueError):
        if kwargs != minimal_kwargs:
            return factory(**minimal_kwargs)
        raise


def backend_capabilities(name: str, options: Any = None):
    """Best-effort Capabilities lookup for a registered backend name."""
    if not isinstance(name, str) or not name.strip():
        return None
    try:
        factory = backend_factory(name.strip())
        static_caps = getattr(factory, "static_capabilities", None)
        if callable(static_caps):
            return static_caps()
        inst = _probe_backend_instance(name.strip(), options, for_cli=False)
        caps_fn = getattr(inst, "capabilities", None)
        return caps_fn() if callable(caps_fn) else None
    except Exception:
        return None


def backend_supports_local_image_ids(name: str, options: Any = None) -> bool:
    """True when the registered backend declares ``Capabilities.local_image_ids``."""
    caps = backend_capabilities(name, options)
    return bool(getattr(caps, "local_image_ids", False))


def backend_supports_direct_ssh(name: str, options: Any = None) -> bool | None:
    """True if backend implements DirectSshBackend (``open_ssh_tunnel``), False if confirmed absent, None if unknown."""
    if not isinstance(name, str) or not name.strip():
        return None
    try:
        factory = backend_factory(name.strip())
    except Exception:
        return None
    if isinstance(factory, type):
        return callable(getattr(factory, "open_ssh_tunnel", None))
    caps = backend_capabilities(name, options)
    if caps is not None:
        return bool(getattr(caps, "direct_ssh", False))
    return None


def resolve_backend_image(name: str, image: str, options: Any = None) -> str:
    """Ask a backend that supports ``resolve_image`` to pin a local tag to its immutable digest/ID."""
    if not isinstance(name, str) or not name.strip() or not isinstance(image, str) or not image.strip():
        return image
    if not backend_supports_local_image_ids(name, options):
        return image
    inst = _probe_backend_instance(name.strip(), options, for_cli=True)
    resolver = getattr(inst, "resolve_image", None)
    if callable(resolver):
        return str(resolver(image))
    return image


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
