"""Run-level placement: where every scheduler unit of a run may land.

A run leases units through more than one compute specification: the run's own
``compute``, an evaluator's ``evaluator_compute``, a VM container's
``container_compute``, and -- in a layer stack -- the lower run's own copies of
all of those. None of them inherits from another, so "keep this run off node X"
or "bill this run to pool Y" used to be written once per specification, and a
copy left out put that one unit back on the bad node or in the wrong pool
(examples/config_fragments carried six such fragments).

A run configuration now says it once::

    "placement": {"charged_group": "...", "namespace": "...", "ssh_namespace": "...",
                  "avoid_nodes": "node-a,node-b", "avoid_node_tag": "node/{node}"}

and every unit whose backend takes placement (``PLACEMENT_BACKENDS``) inherits
each field it does not set itself. Precedence is **unit > run > site default**:
a unit's own option always wins, the run's placement fills what the unit left
unsaid, and the site profile's rjob values (``scripts/launch_example.py``) fill
only what both left unsaid. A lower run (an inline ``base_config``) inherits the
run's placement under its own: the lower run's ``placement`` wins key by key.

Merge patches (``base_patch``, a layer's ``patch``) are not units yet; they are
left alone here and inherit when the run they patch is loaded.

**A pool is one choice, split by card count as the rjob device's quota is.**
The device bills a 0-card lease to ``charged_group``/``namespace``/
``ssh_namespace``/``private_machine`` and a carded lease to the ``gpu_*``
counterpart of each, falling back to the 0-card value when no counterpart is
named (``RjobRlaunchBackend._quota_target``). Two rules follow.

* A quota target -- group, namespace, private machine -- is inherited as a
  block, on each side: a unit that names any of ``charged_group``/
  ``namespace``/``private_machine`` keeps all three its own, and likewise
  for the ``gpu_*`` three (a GPU unit naming its own group does not pick up
  the run's CPU namespace). An ssh namespace is the principal of a
  namespace, so a unit takes the run's ``ssh_namespace`` (``gpu_ssh_namespace``)
  only when it runs in the run's ``namespace`` (``gpu_namespace``).
* A run's 0-card field reaches only the 0-card side of a unit. Every 0-card
  field a unit takes from the run is recorded, with the value taken, under
  ``placement_zero_card_only``. ``scripts/launch_example.py`` adds, under
  ``placement_carded_fallback``, what each of those fields was with no run
  placement (the site's rjob value, else the device default). The rjob device
  then gives a carded lease that falls back to a recorded field this value
  instead -- the pool it always had -- and refuses the lease when there is
  none (a config loaded without site binding). A GPU unit is never moved
  into the run's pool silently. A recorded field whose value has since
  changed (a lower run's ``base_patch`` naming the unit's own pool, say) is
  the unit's own again.

Without this, a run-level CPU pool (``examples/config_fragments/
rjob_cpu_shared_pool.json``) filled into a task's ``formal_compute`` would
carry its one-card training and scoring leases into the CPU pool through that
fallback. To put a run's carded leases in a pool, name it: ``gpu_charged_group``
(with ``gpu_namespace``, ``gpu_ssh_namespace``, ``gpu_private_machine`` as needed).

**How long a unit may wait to be placed** is a placement field too:
``placement_timeout_s`` is seconds (``0`` disables the bound), or an object
naming seconds per lease role with ``default`` for the rest::

    "placement": {"placement_timeout_s": {"default": 1800, "train": 7200}}

It bounds the time a lease spends in the scheduler's queue (``BackendState.
PENDING``) before the gateway stops it, confirms its release and ends the run
with ``stop: placement_timeout`` (``multivac_rsi.compute.gateway``). It is
inherited as a block, like a quota target: a unit that names it keeps all of it
its own, and the run's value reaches only units that name none. Below both, a
run's ``overrides.placement_timeout_s`` (``queue_timeout_s`` is its older
name), then the site profile's ``placement_timeout_s``, then
:data:`multivac_rsi.compute.gateway.DEFAULT_PLACEMENT_TIMEOUT_S`. Unlike the other
fields it reaches every backend, not only the rjob ones: the compute resolver
takes it off the options before the backend is built
(``multivac_rsi.compute.resolver``).
"""
from __future__ import annotations

import json
from collections.abc import Mapping

#: Backends whose units take placement options -- the same ones that take the
#: site's rjob values (``scripts/launch_example.RJOB_SITE_BACKENDS``).
#: ``rjob-container`` and ``rjob-gpu-render`` are rjob devices (they pass these
#: options straight to the rjob adapter), so their units land where the rest
#: of the run does.
PLACEMENT_BACKENDS = ("rjob", "rjob-container", "rjob-gpu-render")

#: Placement fields that are rjob backend options of the same name.
OPTION_FIELDS = ("charged_group", "namespace", "ssh_namespace", "private_machine",
                 "gpu_charged_group", "gpu_namespace", "gpu_ssh_namespace", "gpu_private_machine",
                 "avoid_node_tag")
#: Nodes no unit may land on: a comma-separated string (or a list), turned into
#: the unit's ``--negative-tags`` submit flag unless the unit sets that flag itself.
AVOID_NODES = "avoid_nodes"
#: Seconds (or seconds per lease role) a unit may wait to be placed; see the
#: module docstring and :func:`parse_placement_timeout`.
PLACEMENT_TIMEOUT = "placement_timeout_s"
#: The unit option the site profile's placement timeout arrives under. It is
#: kept apart from the unit's own so that a run's ``overrides`` value still
#: wins over the site's (unit > run > site).
SITE_PLACEMENT_TIMEOUT = "site_placement_timeout_s"
FIELDS = (*OPTION_FIELDS, AVOID_NODES, PLACEMENT_TIMEOUT)
NEGATIVE_TAGS = "--negative-tags"
#: Keys whose values are merge patches for another run, not this run's units.
_PATCH_KEYS = ("base_patch", "patch")
#: Each 0-card pool field and the field that names its carded counterpart.
CARDED = {"charged_group": "gpu_charged_group", "namespace": "gpu_namespace",
          "ssh_namespace": "gpu_ssh_namespace", "private_machine": "gpu_private_machine"}
#: The quota target of each side of a pool; each is inherited as a block.
QUOTA_SIDES = (("charged_group", "namespace", "private_machine"),
               ("gpu_charged_group", "gpu_namespace", "gpu_private_machine"))
#: Each ssh namespace and the namespace it is the principal of.
SSH_OF = {"ssh_namespace": "namespace", "gpu_ssh_namespace": "gpu_namespace"}
#: Unit option: the 0-card fields the unit took from the run's placement, with
#: the values taken (see the module docstring).
ZERO_CARD_ONLY = "placement_zero_card_only"
#: Unit option: for those fields, the value a carded lease falls back to instead.
CARDED_FALLBACK = "placement_carded_fallback"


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
            # Kept as written (a number or a role object), checked here.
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
    """``options`` with the placement fields the unit left unsaid filled in.

    A side's quota target is filled only when the unit names none of it; an
    ssh namespace only when the unit runs in the run's namespace. Each 0-card
    field taken from the run is recorded under ``ZERO_CARD_ONLY`` with the
    value taken, so it cannot reach a carded lease.
    """
    merged = dict(options)
    filled = set()
    for side in QUOTA_SIDES:
        if not any(key in options for key in side):
            filled.update(key for key in side if key in placement)
    for ssh, namespace in SSH_OF.items():
        if (ssh in placement and ssh not in options
                and (merged.get(namespace) if namespace not in filled else placement[namespace])
                == placement.get(namespace)):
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


def apply_placement(config: Mapping, inherited: Mapping | None = None) -> dict:
    """A copy of a run config with its placement applied to every unit it holds.

    ``inherited`` is the placement of the run above (for a lower run); this
    run's own section wins over it key by key. The effective placement is
    written back as the config's ``placement`` so the record says what applied.
    Applying it twice changes nothing.
    """
    config = json.loads(json.dumps(config))
    effective = {**parse_placement(inherited, "inherited placement"),
                 **parse_placement(config.get("placement"))}
    if effective:
        config["placement"] = effective
    for key, item in config.items():
        if key != "placement":
            _fill(item, effective, key)
    return config


def _fill(value, placement: Mapping, key: str = "") -> None:
    if isinstance(value, dict):
        if (placement and value.get("backend") in PLACEMENT_BACKENDS
                and isinstance(value.get("options", {}), Mapping)):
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


def device_defaults() -> dict:
    """The rjob device's own default for each 0-card pool field it has one for."""
    import inspect
    from multivac_rsi.compute.backends.rjob_rlaunch import RjobRlaunchBackend
    parameters = inspect.signature(RjobRlaunchBackend.__init__).parameters
    return {key: parameters[key].default for key in CARDED
            if parameters[key].default not in (None, inspect.Parameter.empty)}


def carded_fallback(options: Mapping, unplaced: Mapping) -> dict:
    """``options`` plus what a carded lease falls back to for each recorded 0-card field.

    ``unplaced`` is what fills a unit with no run placement: the site's rjob
    values over ``device_defaults()``. A field with no value there gets none,
    and the device refuses a carded lease that would fall back to it.
    """
    merged = dict(options)
    marked = dict(merged.get(ZERO_CARD_ONLY) or {})
    fallback = {key: unplaced[key] for key in marked if unplaced.get(key) is not None}
    if fallback:
        merged[CARDED_FALLBACK] = {**fallback, **dict(merged.get(CARDED_FALLBACK) or {})}
    return merged


def lower_patch(placement: Mapping, lower_raw: Mapping | None) -> list[dict]:
    """The merge patch that hands a run's placement to a lower run named by path.

    An inline lower run already carries it (``apply_placement``); a path is
    read when the lower run starts, so the inheritance travels as a patch,
    placed before the configuration author's own patches. The lower run's own
    section still wins.
    """
    own = (lower_raw or {}).get("placement") if isinstance(lower_raw, Mapping) else None
    effective = {**parse_placement(placement), **parse_placement(own)}
    return [{"placement": effective}] if effective else []
