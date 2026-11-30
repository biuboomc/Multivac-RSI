"""PJLab rjob / rlaunch deployment hook, site fields, placement, and PTY policy."""
from __future__ import annotations

import inspect
import json
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from multivac_rsi.placement import PLACEMENT_TIMEOUT, parse_placement_timeout

#: Required site profile field -> RjobRlaunchBackend option.
RJOB_FIELDS = {
    "rjob_charged_group": "charged_group",
    "rjob_image": "image",
    "rjob_ssh_gateway": "ssh_gateway",
    "rjob_ssh_namespace": "ssh_namespace",
    "rjob_ssh_cluster_user": "ssh_cluster_user",
    "rjob_gpfs_host_base": "gpfs_host_base",
    "rjob_gpfs_uri_base": "gpfs_uri_base",
}

#: Optional rjob site profile field -> option; absent means the feature is off.
OPTIONAL_RJOB_FIELDS = {
    "rjob_direct_ssh_port": "direct_ssh_port",
    "rjob_private_machine": "private_machine",
    "rjob_gpu_charged_group": "gpu_charged_group",
    "rjob_gpu_namespace": "gpu_namespace",
    "rjob_gpu_private_machine": "gpu_private_machine",
    "rjob_gpu_ssh_namespace": "gpu_ssh_namespace",
}

#: Backends whose units take rjob placement and site binding.
PLACEMENT_BACKENDS = ("rjob", "rjob-container", "rjob-gpu-render")

#: Placement fields that are rjob backend options of the same name.
OPTION_FIELDS = (
    "charged_group",
    "namespace",
    "ssh_namespace",
    "private_machine",
    "gpu_charged_group",
    "gpu_namespace",
    "gpu_ssh_namespace",
    "gpu_private_machine",
    "avoid_node_tag",
)
AVOID_NODES = "avoid_nodes"
FIELDS = (*OPTION_FIELDS, AVOID_NODES, PLACEMENT_TIMEOUT)
NEGATIVE_TAGS = "--negative-tags"
_PATCH_KEYS = ("base_patch", "patch")

#: Each 0-card pool field and the field that names its carded counterpart.
CARDED = {
    "charged_group": "gpu_charged_group",
    "namespace": "gpu_namespace",
    "ssh_namespace": "gpu_ssh_namespace",
    "private_machine": "gpu_private_machine",
}
#: The quota target of each side of a pool; each is inherited as a block.
QUOTA_SIDES = (
    ("charged_group", "namespace", "private_machine"),
    ("gpu_charged_group", "gpu_namespace", "gpu_private_machine"),
)
#: Each ssh namespace and the namespace it is the principal of.
SSH_OF = {"ssh_namespace": "namespace", "gpu_ssh_namespace": "gpu_namespace"}
#: Unit option: the 0-card fields the unit took from the run's placement.
ZERO_CARD_ONLY = "placement_zero_card_only"
#: Unit option: for those fields, the value a carded lease falls back to instead.
CARDED_FALLBACK = "placement_carded_fallback"


def rjob_options(site: Mapping) -> dict[str, Any]:
    """Backend options for every rjob section; all ``RJOB_FIELDS`` are required."""
    missing = [name for name in RJOB_FIELDS if not isinstance(site.get(name), str) or not site[name]]
    if missing:
        raise ValueError("site profile lacks rjob fields: " + ", ".join(missing))
    options: dict[str, Any] = {option: site[name] for name, option in RJOB_FIELDS.items()}
    for name, option in OPTIONAL_RJOB_FIELDS.items():
        if site.get(name) is not None:
            options[option] = site[name]
    return options


def parse_placement(raw, label: str = "placement") -> dict:
    """A placement section, checked: known fields, nonempty string values."""
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(label + " must be an object")
    unknown = sorted(set(raw) - set(FIELDS))
    if unknown:
        raise ValueError(label + " has unknown fields %s; known: %s" % (unknown, list(FIELDS)))
    placement = {}
    for key, value in raw.items():
        if key == PLACEMENT_TIMEOUT:
            parse_placement_timeout(value, label + "." + key)
            placement[key] = json.loads(json.dumps(value))
            continue
        if key == AVOID_NODES and isinstance(value, (list, tuple)):
            if not value or not all(isinstance(item, str) and item.strip() and "," not in item for item in value):
                raise ValueError(label + ".avoid_nodes as a list must name nodes, one per entry")
            value = ",".join(value)
        if not isinstance(value, str) or not value.strip() or value != value.strip():
            raise ValueError(label + "." + key + " must be a nonempty string")
        if key == "avoid_node_tag" and ("{node}" not in value or "," in value):
            raise ValueError(label + ".avoid_node_tag must be one tag containing the {node} placeholder")
        placement[key] = value
    return placement


def unit_options(options: Mapping, placement: Mapping) -> dict:
    """``options`` with the placement fields the unit left unsaid filled in."""
    merged = dict(options)
    filled = set()
    for side in QUOTA_SIDES:
        if not any(key in options for key in side):
            filled.update(key for key in side if key in placement)
    for ssh, namespace in SSH_OF.items():
        if (
            ssh in placement
            and ssh not in options
            and (merged.get(namespace) if namespace not in filled else placement[namespace])
            == placement.get(namespace)
        ):
            filled.add(ssh)
    merged.update({key: placement[key] for key in filled})
    taken = {key: placement[key] for key in CARDED if key in filled}
    if taken:
        merged[ZERO_CARD_ONLY] = {**taken, **dict(merged.get(ZERO_CARD_ONLY) or {})}
    pool = {*CARDED, *CARDED.values()}
    for key, value in placement.items():
        if key == AVOID_NODES:
            args = [str(argument) for argument in merged.get("extra_submit_args") or ()]
            if not any(argument.startswith(NEGATIVE_TAGS) for argument in args):
                merged["extra_submit_args"] = [*args, NEGATIVE_TAGS + "=" + value]
        elif key not in pool:
            merged.setdefault(key, json.loads(json.dumps(value)))
    return merged


def _fill(value, placement: Mapping, key: str = "") -> None:
    if isinstance(value, dict):
        if (
            placement
            and value.get("backend") in PLACEMENT_BACKENDS
            and isinstance(value.get("options", {}), Mapping)
        ):
            value["options"] = unit_options(value.get("options", {}), placement)
        for name, item in list(value.items()):
            if name in _PATCH_KEYS:
                continue
            if name == "base_config" and isinstance(item, dict):
                value[name] = apply_placement(item, placement)
            else:
                _fill(item, placement, name)
    elif isinstance(value, list):
        for item in value:
            _fill(item, placement, key)


def apply_placement(config: Mapping, inherited: Mapping | None = None) -> dict:
    """A copy of a run config with rjob placement applied to every rjob unit."""
    config = json.loads(json.dumps(config))
    effective = {
        **parse_placement(inherited, "inherited placement"),
        **parse_placement(config.get("placement")),
    }
    if effective:
        config["placement"] = effective
    for key, item in config.items():
        if key != "placement":
            _fill(item, effective, key)
    return config


def device_defaults() -> dict:
    """The rjob device's own default for each 0-card pool field it has one for."""
    from multivac_rsi_runtime_rjob.rjob_rlaunch import RjobRlaunchBackend

    parameters = inspect.signature(RjobRlaunchBackend.__init__).parameters
    return {
        key: parameters[key].default
        for key in CARDED
        if parameters[key].default not in (None, inspect.Parameter.empty)
    }


def carded_fallback(options: Mapping, unplaced: Mapping) -> dict:
    """``options`` plus what a carded lease falls back to for each recorded 0-card field."""
    merged = dict(options)
    marked = dict(merged.get(ZERO_CARD_ONLY) or {})
    fallback = {key: unplaced[key] for key in marked if unplaced.get(key) is not None}
    if fallback:
        merged[CARDED_FALLBACK] = {**fallback, **dict(merged.get(CARDED_FALLBACK) or {})}
    return merged


def lower_patch(placement: Mapping, lower_raw: Mapping | None = None) -> list[dict]:
    """The merge patch that hands a run's placement to a lower run named by path."""
    own = (lower_raw or {}).get("placement") if isinstance(lower_raw, Mapping) else None
    effective = {**parse_placement(placement), **parse_placement(own)}
    return [{"placement": effective}] if effective else []


class RjobDeploymentHook:
    """Deployment hook for the PJLab rjob / rlaunch backend family."""

    name = "rjob"
    backend_names = PLACEMENT_BACKENDS
    site_fields = MappingProxyType(RJOB_FIELDS)
    optional_site_fields = MappingProxyType(OPTIONAL_RJOB_FIELDS)
    medium_aliases = MappingProxyType({
        "rjob": "rjob-rlaunch",
        "rjob-rlaunch": "rjob-rlaunch",
        "rjob-container": "rjob-container",
        "rjob-gpu-render": "rjob-gpu-render",
        "mock-rjob": "mock-rjob",
        "mock-sandbox": "mock-sandbox",
    })

    def site_options(self, site: Mapping) -> dict[str, Any]:
        return rjob_options(site)

    def bind_site_section(self, section: dict, site: Mapping) -> None:
        from multivac_rsi.site_profile import backend_site_options

        backend = section.get("backend") or "rjob"
        options = section.setdefault("options", {})
        site_options = backend_site_options(backend, site)
        for key, value in site_options.items():
            options.setdefault(key, value)
        section["options"] = carded_fallback(options, {**device_defaults(), **site_options})

    def apply_placement(self, config: Mapping, inherited: Mapping | None = None) -> dict:
        return apply_placement(config, inherited)

    def lower_patch(self, placement: Mapping, lower_raw: Mapping | None = None) -> list[dict]:
        return lower_patch(placement, lower_raw)

    def validate_run_options(
        self,
        *,
        harness: str | None = None,
        backend: str | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> str | None:
        if backend != "rjob" or not isinstance(harness, str):
            return None
        from multivac_rsi.harness_engine import harness_engines

        engine = harness_engines().get(harness)
        if engine is None or not engine.needs_pty:
            return None
        if isinstance(options, Mapping) and options.get("pseudo_terminal_devices") is True:
            return None
        return (
            "agent.harness %r drives its CLI through a terminal: on rjob set "
            "compute.options.pseudo_terminal_devices to true, or its first turn fails with "
            "'out of pty devices'" % harness
        )

    def unit_lifetime_cap_s(self, compute_options: Mapping[str, Any] | None) -> int | None:
        if not isinstance(compute_options, Mapping):
            return None
        return compute_options.get("placeholder_max_s")


RJOB_DEPLOYMENT_HOOK = RjobDeploymentHook()

__all__ = [
    "AVOID_NODES",
    "CARDED",
    "CARDED_FALLBACK",
    "FIELDS",
    "NEGATIVE_TAGS",
    "OPTIONAL_RJOB_FIELDS",
    "OPTION_FIELDS",
    "PLACEMENT_BACKENDS",
    "QUOTA_SIDES",
    "RJOB_DEPLOYMENT_HOOK",
    "RJOB_FIELDS",
    "RjobDeploymentHook",
    "SSH_OF",
    "ZERO_CARD_ONLY",
    "apply_placement",
    "carded_fallback",
    "device_defaults",
    "lower_patch",
    "parse_placement",
    "rjob_options",
    "unit_options",
]
