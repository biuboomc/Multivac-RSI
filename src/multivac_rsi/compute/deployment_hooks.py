"""Dynamic discovery of scheduler/backend deployment hooks.

Third-party or optional runtime backend plugins register deployment hooks
under the ``multivac_rsi.runtime_deployments`` (canonical) or
``multivac_rsi.backend_deployments`` (legacy) entry-point group so core
modules (``site_profile``, ``placement``, ``run_config``, ``plan_compile``,
``agent_process``) remain scheduler-agnostic.

Every lookup reads ``plugin_reference.installed(group)`` dynamically across both
groups with zero stale cache, deduplicates identical ``(ep_name, ep_value)``
pairs across groups, and fails closed on conflicting duplicates, empty/duplicate
hook names, colliding ``backend_names``, colliding ``medium_aliases``, or
invalid hook objects.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

CANONICAL_ENTRY_POINT_GROUP = "multivac_rsi.runtime_deployments"
ENTRY_POINT_GROUP = "multivac_rsi.backend_deployments"
ENTRY_POINT_GROUPS = (CANONICAL_ENTRY_POINT_GROUP, ENTRY_POINT_GROUP)

_OPTIONAL_MAPPINGS = ("site_fields", "optional_site_fields", "medium_aliases")
_OPTIONAL_CALLABLES = (
    "site_options",
    "bind_site_section",
    "apply_placement",
    "lower_patch",
    "validate_run_options",
    "unit_lifetime_cap_s",
)


@runtime_checkable
class BackendDeploymentHook(Protocol):
    """Protocol for optional backend deployment hooks."""

    name: str
    backend_names: tuple[str, ...]


def _validate_hook(hook: Any, entry_name: str, *, group: str = ENTRY_POINT_GROUP) -> BackendDeploymentHook:
    if not isinstance(hook, BackendDeploymentHook):
        raise ValueError(
            f"{group}:{entry_name} must load a BackendDeploymentHook object"
        )
    hook_name = getattr(hook, "name", None)
    if not isinstance(hook_name, str) or not hook_name.strip() or hook_name != hook_name.strip():
        raise ValueError(f"{group}:{entry_name} hook.name must be a non-empty string")
    raw_backends = getattr(hook, "backend_names", None)
    if (
        isinstance(raw_backends, (str, bytes))
        or not isinstance(raw_backends, Sequence)
        or not raw_backends
        or any(not isinstance(b, str) or not b.strip() for b in raw_backends)
    ):
        raise ValueError(
            f"{group}:{entry_name} hook.backend_names must be a non-empty sequence of non-empty strings"
        )
    for attr in _OPTIONAL_MAPPINGS:
        val = getattr(hook, attr, None)
        if val is not None and not isinstance(val, Mapping):
            raise ValueError(
                f"{group}:{entry_name} hook.{attr} must be a mapping when provided"
            )
    for attr in _OPTIONAL_CALLABLES:
        val = getattr(hook, attr, None)
        if val is not None and not callable(val):
            raise ValueError(
                f"{group}:{entry_name} hook.{attr} must be callable when provided"
            )
    return hook


def deployment_hooks() -> tuple[BackendDeploymentHook, ...]:
    """Discover, validate, and return all installed deployment hooks."""
    from multivac_rsi.plugin_reference import installed

    seen_ep_entries: dict[str, tuple[str, Any]] = {}
    seen_hook_names: set[str] = set()
    seen_backends: dict[str, str] = {}
    hooks: list[BackendDeploymentHook] = []

    for group in ENTRY_POINT_GROUPS:
        seen_in_group: set[str] = set()
        for entry in sorted(installed(group), key=lambda item: str(getattr(item, "name", ""))):
            raw_ep_name = getattr(entry, "name", None)
            if not isinstance(raw_ep_name, str) or not raw_ep_name.strip():
                raise ValueError(f"{group} registers a deployment hook with no name")
            ep_name = raw_ep_name.strip()
            if ep_name in seen_in_group:
                raise ValueError(f"{group} registers deployment hook {ep_name!r} twice")
            seen_in_group.add(ep_name)
            if ep_name in seen_ep_entries:
                prev_group, prev_entry = seen_ep_entries[ep_name]
                if getattr(prev_entry, "value", prev_entry) == getattr(entry, "value", entry):
                    continue
                raise ValueError(
                    f"conflicting deployment hook entry points for {ep_name!r} across {prev_group} and {group}"
                )
            seen_ep_entries[ep_name] = (group, entry)

            loaded = entry.load()
            hook = _validate_hook(loaded, ep_name, group=group)
            if hook.name in seen_hook_names:
                raise ValueError(f"{group} registers hook name {hook.name!r} twice")
            seen_hook_names.add(hook.name)

            local_backends: set[str] = set()
            for backend in hook.backend_names:
                b = backend.strip()
                if b in local_backends:
                    raise ValueError(f"{group}:{hook.name} lists backend {b!r} twice")
                if b in seen_backends:
                    raise ValueError(
                        f"{group} registers backend {b!r} in both "
                        f"{seen_backends[b]!r} and {hook.name!r}"
                    )
                local_backends.add(b)
                seen_backends[b] = hook.name

            hooks.append(hook)

    return tuple(hooks)


def deployment_hook_for(backend_name: str | None) -> BackendDeploymentHook | None:
    """Return the deployment hook owning ``backend_name``, or ``None``."""
    if not isinstance(backend_name, str) or not backend_name.strip():
        return None
    target = backend_name.strip()
    for hook in deployment_hooks():
        if any(b.strip() == target for b in hook.backend_names):
            return hook
    return None


def deployment_site_fields() -> frozenset[str]:
    """Return all site profile top-level keys declared by installed deployment hooks."""
    fields: set[str] = set()
    for hook in deployment_hooks():
        for attr in ("site_fields", "optional_site_fields"):
            mapping = getattr(hook, attr, None)
            if isinstance(mapping, Mapping):
                for key in mapping:
                    if not isinstance(key, str) or not key.strip():
                        raise ValueError(f"{ENTRY_POINT_GROUP}:{hook.name} declared invalid site field {key!r}")
                    fields.add(key)
    return frozenset(fields)


def deployment_medium_aliases() -> dict[str, str]:
    """Return all medium aliases declared by installed deployment hooks."""
    aliases: dict[str, str] = {}
    for hook in deployment_hooks():
        mapping = getattr(hook, "medium_aliases", None)
        if not isinstance(mapping, Mapping):
            continue
        for alias, target in mapping.items():
            if not isinstance(alias, str) or not alias.strip() or not isinstance(target, str) or not target.strip():
                raise ValueError(
                    f"{ENTRY_POINT_GROUP}:{hook.name} declared invalid medium alias {alias!r}: {target!r}"
                )
            key = alias.strip().lower()
            val = target.strip()
            if key in aliases and aliases[key] != val:
                raise ValueError(
                    f"{ENTRY_POINT_GROUP} registers conflicting medium alias {key!r}: "
                    f"{aliases[key]!r} vs {val!r}"
                )
            aliases[key] = val
    return aliases


__all__ = [
    "BackendDeploymentHook",
    "CANONICAL_ENTRY_POINT_GROUP",
    "ENTRY_POINT_GROUP",
    "ENTRY_POINT_GROUPS",
    "deployment_hook_for",
    "deployment_hooks",
    "deployment_medium_aliases",
    "deployment_site_fields",
]
