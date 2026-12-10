"""Core loop operations this distribution registers in ``multivac_rsi.loop_operations``.

External algorithm operations live in their own plugin distributions under
``plugins/`` and are
discovered dynamically via :func:`registered_operations` and
:func:`part_file_operations`.
"""
from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

#: Name -> ``module:attr`` of every core loop operation this distribution carries.
REGISTERED_OPERATIONS: Mapping[str, str] = MappingProxyType({
    "layer": "multivac_rsi.loop_operations.layer:layer",
    "layer.await_above": "multivac_rsi.loop_operations.stack:await_above",
    "layer.observe_lower": "multivac_rsi.loop_operations.stack:observe_lower",
    "layer.activation": "multivac_rsi.loop_operations.stack:activation",
    "layer.agent_activation": "multivac_rsi.loop_operations.stack:agent_activation",
    "layer.validate_decision": "multivac_rsi.loop_operations.stack:validate_decision",
    "layer.record": "multivac_rsi.loop_operations.stack:record",
    "layer.propagate_up": "multivac_rsi.loop_operations.stack:propagate_up",
    "layer.accept": "multivac_rsi.loop_operations.stack:accept",
    "prompt": "multivac_rsi.loop_operations.declared:prompt",
    "prompt_edit": "multivac_rsi.loop_operations.declared:prompt_edit",
    "atomic": "multivac_rsi.loop_operations.declared:atomic",
    "script": "multivac_rsi.loop_operations.declared:script",
    "panel.deliberate": "multivac_rsi.loop_operations.panel:deliberate",
    "parallel.wave": "multivac_rsi.loop_operations.parallel:wave_parallel",
    "parallel.pool": "multivac_rsi.loop_operations.parallel:async_pool",
})

#: Core registered operations that rewrite a file inside a part, and so have to
#: be told which file when the part is a directory
#: (``multivac_rsi.loop_operations.part_edit.target_inside``).
PART_FILE_OPERATIONS: frozenset[str] = frozenset({
    "panel.deliberate",
    "prompt_edit",
    "script",
})


def _entry_extras(entry: object) -> tuple[str, ...]:
    extras = getattr(entry, "extras", None)
    if extras is not None:
        return tuple(str(x).strip() for x in extras if str(x).strip())
    raw = str(getattr(entry, "value", "") or "")
    _, bracket, tail = raw.partition("[")
    if not bracket:
        return ()
    return tuple(x.strip() for x in tail.rstrip("]").split(",") if x.strip())


def registered_operations(group: str = "multivac_rsi.loop_operations") -> Mapping[str, str]:
    """Merge core ``REGISTERED_OPERATIONS`` with installed entry points in *group*.

    Installed entry points are validated dynamically on every call: empty names,
    duplicates, and attempts to shadow a core built-in operation are refused.
    """
    from multivac_rsi import plugin_reference

    merged = dict(REGISTERED_OPERATIONS)
    seen_installed: dict[str, str] = {}
    for ep in sorted(
        plugin_reference.installed(group),
        key=lambda item: (str(getattr(item, "name", "") or ""), str(getattr(item, "value", "") or "")),
    ):
        name = str(getattr(ep, "name", "") or "").strip()
        if not name:
            raise ValueError(f"entry point in {group} has an empty name")
        ref = str(getattr(ep, "value", "") or "").split("[", 1)[0].strip()
        if name in REGISTERED_OPERATIONS:
            dist_name = getattr(getattr(ep, "dist", None), "name", None)
            if ref == REGISTERED_OPERATIONS[name] and dist_name == "multivac-rsi":
                continue
            raise ValueError(
                f"entry point {name!r} in {group} cannot shadow registered built-in operation"
            )
        if name in seen_installed:
            raise ValueError(f"duplicate entry point {name!r} in {group}")
        seen_installed[name] = ref
        merged[name] = ref
    return MappingProxyType(merged)


def part_file_operations(group: str = "multivac_rsi.loop_operations") -> frozenset[str]:
    """Return core ``PART_FILE_OPERATIONS`` plus installed ops declaring ``[part_file]``."""
    from multivac_rsi import plugin_reference

    # Validate non-shadowing and uniqueness via registered_operations first.
    registered_operations(group)
    found = set(PART_FILE_OPERATIONS)
    for ep in plugin_reference.installed(group):
        name = str(getattr(ep, "name", "") or "").strip()
        if "part_file" in _entry_extras(ep):
            found.add(name)
    return frozenset(found)


def registered_operation(plugin: str) -> str | None:
    """The registered name a plugin selection resolves to, or None.

    A selection is either a bare registered name (``script``, ``panel.deliberate``,
    or an installed plugin operation) or ``label = module:attr`` as a
    configuration writes it.
    """
    text = str(plugin or "").strip()
    if not text:
        return None
    target = text.partition("=")[2].strip() or text
    target_ref = target.split("[", 1)[0].strip()
    reg = registered_operations()
    if target in reg:
        return target
    for name, reference in reg.items():
        if reference == target_ref:
            return name
    return None


__all__: list[str] = [
    "PART_FILE_OPERATIONS",
    "REGISTERED_OPERATIONS",
    "part_file_operations",
    "registered_operation",
    "registered_operations",
]
