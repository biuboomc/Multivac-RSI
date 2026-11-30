"""Run-level placement: generic timeout bounds and deployment hook dispatch.

A run configuration may declare a ``placement`` section::

    "placement": {"placement_timeout_s": {"default": 1800, "train": 7200}}

``placement_timeout_s`` bounds how long a lease spends waiting to be placed
before the gateway stops it and ends the run with ``stop: placement_timeout``
(``multivac_rsi.compute.gateway``). Precedence is **unit > run > site default**.

Scheduler-specific placement rules (pool routing, node avoidance, fallback
protection) are provided by registered backend deployment hooks
(``multivac_rsi.compute.deployment_hooks``).
"""
from __future__ import annotations

import json
from collections.abc import Mapping

#: Seconds (or seconds per lease role) a unit may wait to be placed; see
#: :func:`parse_placement_timeout`.
PLACEMENT_TIMEOUT = "placement_timeout_s"
#: The unit option the site profile's placement timeout arrives under. It is
#: kept apart from the unit's own so that a run's ``overrides`` value still
#: wins over the site's (unit > run > site).
SITE_PLACEMENT_TIMEOUT = "site_placement_timeout_s"
#: Keys whose values are merge patches for another run, not this run's units.
_PATCH_KEYS = ("base_patch", "patch")


def parse_placement_timeout(raw, label: str = "placement_timeout_s") -> dict:
    """A placement timeout as ``{role or "default": seconds}``.

    A number is ``{"default": number}``. An object names lease roles
    (``multivac_rsi.compute.lease.Role`` values) and ``default``. A role the object
    does not name takes the object's ``default``; with no ``default`` there, it
    falls through to the next level (unit > run > site > platform default).
    ``0`` disables the bound for what it covers.
    """
    from multivac_rsi.compute.lease import Role

    def seconds(value, where):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value or value < 0:
            raise ValueError(where + " must be a non-negative number of seconds, or 0 to disable the bound")
        return float(value)

    if isinstance(raw, Mapping):
        known = {role.value for role in Role} | {"default"}
        unknown = sorted(set(map(str, raw)) - known)
        if unknown or not raw:
            raise ValueError(label + " names unknown roles %s; known: %s" % (unknown, sorted(known)))
        return {str(key): seconds(value, label + "." + str(key)) for key, value in raw.items()}
    return {"default": seconds(raw, label)}


def placement_timeout_for(levels, role: str, default: float) -> float:
    """The bound for ``role``: the first level that names the role or a default."""
    for level in levels:
        if level:
            if role in level:
                return float(level[role])
            if "default" in level:
                return float(level["default"])
    return float(default)


def _parse_generic_placement(raw, label: str = "placement") -> dict:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(label + " must be an object")
    unknown = sorted(set(raw) - {PLACEMENT_TIMEOUT})
    if unknown:
        raise ValueError(label + " has unknown fields %s; known: %s" % (unknown, [PLACEMENT_TIMEOUT]))
    if PLACEMENT_TIMEOUT not in raw:
        return {}
    parse_placement_timeout(raw[PLACEMENT_TIMEOUT], label + "." + PLACEMENT_TIMEOUT)
    return {PLACEMENT_TIMEOUT: json.loads(json.dumps(raw[PLACEMENT_TIMEOUT]))}


def _fill_generic_timeout(value, timeout_val, claimed_backends: set[str]) -> None:
    if isinstance(value, dict):
        backend = value.get("backend")
        if (
            isinstance(backend, str)
            and backend not in claimed_backends
            and isinstance(value.get("options", {}), Mapping)
        ):
            options = dict(value.get("options") or {})
            options.setdefault(PLACEMENT_TIMEOUT, json.loads(json.dumps(timeout_val)))
            value["options"] = options
        for name, item in list(value.items()):
            if name in _PATCH_KEYS:
                continue
            if name == "base_config" and isinstance(item, dict):
                own = item.get("placement")
                if own is None or (isinstance(own, Mapping) and PLACEMENT_TIMEOUT not in own):
                    _fill_generic_timeout(item, timeout_val, claimed_backends)
            else:
                _fill_generic_timeout(item, timeout_val, claimed_backends)
    elif isinstance(value, list):
        for item in value:
            _fill_generic_timeout(item, timeout_val, claimed_backends)


def _fill_generic(value, effective: Mapping, key: str = "") -> None:
    if isinstance(value, dict):
        if (
            PLACEMENT_TIMEOUT in effective
            and isinstance(value.get("backend"), str)
            and isinstance(value.get("options", {}), Mapping)
        ):
            opts = dict(value.get("options") or {})
            opts.setdefault(PLACEMENT_TIMEOUT, json.loads(json.dumps(effective[PLACEMENT_TIMEOUT])))
            value["options"] = opts
        for name, item in list(value.items()):
            if name in _PATCH_KEYS:
                continue
            if name == "base_config" and isinstance(item, dict):
                value[name] = _apply_generic(item, effective)
            else:
                _fill_generic(item, effective, name)
    elif isinstance(value, list):
        for item in value:
            _fill_generic(item, effective, key)


def _apply_generic(config: Mapping, inherited: Mapping | None = None) -> dict:
    config = json.loads(json.dumps(config))
    effective = {
        **_parse_generic_placement(inherited, "inherited placement"),
        **_parse_generic_placement(config.get("placement")),
    }
    if effective:
        config["placement"] = effective
    for key, item in config.items():
        if key != "placement":
            _fill_generic(item, effective, key)
    return config


def _collect_backends(node) -> set[str]:
    """Return every backend name declared inside ``node``, skipping merge patches."""
    backends: set[str] = set()
    if isinstance(node, Mapping):
        backend = node.get("backend")
        if isinstance(backend, str) and backend.strip():
            backends.add(backend.strip())
        for key, value in node.items():
            if key in _PATCH_KEYS:
                continue
            backends.update(_collect_backends(value))
    elif isinstance(node, (list, tuple)):
        for item in node:
            backends.update(_collect_backends(item))
    return backends


def _select_hooks(hooks, backends: set[str], attr: str) -> list[tuple]:
    active = [(h, fn) for h in hooks if callable(fn := getattr(h, attr, None))]
    if backends:
        return [
            (h, fn)
            for h, fn in active
            if {b.strip() for b in h.backend_names} & backends
        ]
    return active if len(active) == 1 else []


def apply_placement(config: Mapping, inherited: Mapping | None = None) -> dict:
    """A copy of a run config with its placement applied to every unit it holds."""
    from multivac_rsi.compute.deployment_hooks import deployment_hooks

    selected = _select_hooks(deployment_hooks(), _collect_backends(config), "apply_placement")
    if not selected:
        return _apply_generic(config, inherited)

    result = json.loads(json.dumps(config))
    claimed_backends: set[str] = set()
    for hook, fn in selected:
        result = fn(result, inherited)
        claimed_backends.update(b.strip() for b in hook.backend_names)

    effective = result.get("placement")
    if isinstance(effective, Mapping) and PLACEMENT_TIMEOUT in effective:
        for key, item in result.items():
            if key != "placement":
                _fill_generic_timeout(item, effective[PLACEMENT_TIMEOUT], claimed_backends)
    return result


def lower_patch(placement: Mapping, lower_raw: Mapping | None = None) -> list[dict]:
    """The merge patch that hands a run's placement to a lower run named by path."""
    from multivac_rsi.compute.deployment_hooks import deployment_hooks

    lower_backends = _collect_backends(lower_raw) if isinstance(lower_raw, Mapping) else set()
    selected = _select_hooks(deployment_hooks(), lower_backends, "lower_patch")
    if selected:
        merged: dict = {}
        for _, fn in selected:
            for patch in fn(placement, lower_raw):
                if isinstance(patch.get("placement"), Mapping):
                    merged.update(patch["placement"])
        return [{"placement": merged}] if merged else []

    own = (lower_raw or {}).get("placement") if isinstance(lower_raw, Mapping) else None
    effective = {
        **_parse_generic_placement(placement),
        **_parse_generic_placement(own),
    }
    return [{"placement": effective}] if effective else []


__all__ = [
    "PLACEMENT_TIMEOUT",
    "SITE_PLACEMENT_TIMEOUT",
    "apply_placement",
    "lower_patch",
    "parse_placement_timeout",
    "placement_timeout_for",
]
