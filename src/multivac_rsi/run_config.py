"""User-facing configuration entry for configured autonomous Agent runs.

Local and Compute worker transports share configured startup and task plugins.
This module never supplies follow-up research instructions or scores a baseline.
"""
from __future__ import annotations

import argparse
import contextlib
from contextvars import ContextVar
from dataclasses import dataclass, field
import inspect
import json
import math
import os
import re
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Mapping

from multivac_rsi.agent_process import AgentProcessSpec, run_agent_process
from multivac_rsi.config_snapshot import freeze_json, thaw_json
from multivac_rsi.controller_stop import request_stop
from multivac_rsi import legacy_identifiers

_ACTIVE_DEVICE_SCOPE_CONFIG: ContextVar[int | None] = ContextVar("_ACTIVE_DEVICE_SCOPE_CONFIG", default=None)

#: ``loop.rounds`` asking for the stop policy's count rather than a fixed one.
LOOP_UNTIL_STOP = "until_stop"
from multivac_rsi.plugin_reference import MODULE_PREFIX as PACKAGE_PLUGIN_PREFIX
from multivac_rsi.plugin_reference import resolve as resolve_plugins


SCHEMA = "multivac_rsi.run_config.v1"


def _object(value, label):
    if not isinstance(value, Mapping):
        raise ValueError(label + " must be an object")
    return dict(value)


def _fields(value, allowed, label):
    unknown = set(value) - set(allowed)
    if unknown:
        raise ValueError(label + " has unknown fields: " + ", ".join(sorted(unknown)))


_PLACEHOLDER = re.compile(r"\{[^{}]*\}")
#: Bound in the configuration's *text*, before it is parsed at all, so one still
#: here means no profile was given rather than a name nobody supplies -- and it
#: has a refusal of its own further on (``agent_cpu.assert_image_digest_pinned``).
_SITE_VALUE = re.compile(r"\{site:[a-z][a-z0-9_]*\}")


def _check_service_paths_resolved(options):
    """Refuse a managed service whose path still names something nobody filled in.

    Substitution here is ``str.replace`` over the names this load knows:
    ``{run_dir}``, ``{config_dir}`` and, where the run has a generation chain,
    that chain's own. A name outside the map is not substituted and is not
    reported either, so the service is handed the name itself as a path.
    ``aisle_pka_estimation_self_weights.json`` asked an adapter-form chain for
    ``{self_model}``, which only exists where the generation carries a model;
    all four ``--check-only`` of the layer configurations above it were green,
    because no check path reads ``model_source`` and the launch pre-flight
    probes ``agent.driver`` endpoints rather than the weights a service reads.

    Refused from ``launch_readiness``, before anything is leased, rather than
    at ``ManagedModelService.__init__``, whose ``invalid managed service
    assets or port`` cannot say which of three things it means.

    Not at load. The reason to refuse is that the service dies as it starts
    and holds a card while it does, and whether this run starts one at all is
    known only once the task setup plugin is in hand (``agentless``). A
    configuration that declares a service it never starts is not wrong in the
    way this refusal is about, and an agentless run grafted one is how that
    shape reaches the tests (``test_launch_worst_case``).
    """
    from multivac_rsi.driver_services.contract import SERVICE_PATH_OPTIONS
    from multivac_rsi.launch_readiness import LaunchRefusal
    read, left_to_the_profile = [], []
    for option in SERVICE_PATH_OPTIONS:
        value = options.get(option)
        if not isinstance(value, str):
            continue
        read.append(option)
        for name in _PLACEHOLDER.findall(value):
            if _SITE_VALUE.fullmatch(name):
                left_to_the_profile.append(option + "=" + name)
                continue
            raise LaunchRefusal(
                "driver_service.options." + option + " is " + repr(value) + " and nothing"
                " here fills in " + name + ", so the service would be given that name as a"
                " path. {run_dir} and {config_dir} are filled in by this load, {site:NAME}"
                " by the site profile, and {self_...} only by a generation chain that has"
                " it -- an adapter-form chain offers {self_base} and {self_adapter}, and"
                " {self_model} only where the generation carries a model")
    # A finding with content, because a check that passes and records nothing
    # reads in the report exactly like one that never ran: ``item_status``
    # calls a ``None`` finding *absent*, and that is what this item reported
    # on its first real launch. Where there is no string path option to read,
    # it says so instead of claiming a pass over an empty set.
    if not read:
        return {"checked": False,
                "reason": "this service names no path option as a string"}
    return {"path_options_read": read,
            "site_values_left_to_the_profile": left_to_the_profile}


def _names(value, label):
    if not isinstance(value, (list, tuple)) or any(not isinstance(x, str) or not x.strip() for x in value):
        raise ValueError(label + " must be a list of names")
    if len(set(value)) != len(value):
        raise ValueError(label + " contains duplicate names")
    return tuple(value)


def _selected_entries(group, names, package_root=None):
    """Missing/ambiguous selections fail before any installed plugin is loaded.

    A selection may name an installed entry point, an importable attribute or a
    file the task package carries; :mod:`multivac_rsi.plugin_reference` says which.
    """
    return resolve_plugins(group, names, package_root=package_root)


def _resolve_runtime_entries(names, package_root=None):
    """Resolve runtime backend plugin selections across canonical and legacy EP groups."""
    if not names:
        return ()
    from multivac_rsi.compute.backends import CANONICAL_ENTRY_POINT_GROUP, ENTRY_POINT_GROUP
    from multivac_rsi.plugin_reference import installed

    resolved = []
    canon_installed = None
    legacy_installed = None
    for selection in names:
        text = str(selection)
        if "=" in text:
            resolved.extend(resolve_plugins(CANONICAL_ENTRY_POINT_GROUP, (selection,), package_root=package_root))
            continue
        name = text.strip()
        if not name:
            raise ValueError(f"{CANONICAL_ENTRY_POINT_GROUP} selection has no name")
        if canon_installed is None:
            canon_installed = installed(CANONICAL_ENTRY_POINT_GROUP)
            legacy_installed = installed(ENTRY_POINT_GROUP)
        canon = [entry for entry in canon_installed if entry.name == name]
        legacy = [entry for entry in legacy_installed if entry.name == name]
        if len(canon) > 1 or len(legacy) > 1:
            group = CANONICAL_ENTRY_POINT_GROUP if len(canon) > 1 else ENTRY_POINT_GROUP
            count = len(canon) if len(canon) > 1 else len(legacy)
            raise ValueError(
                f"plugin selection requires exactly one {group}:{name}; found {count}"
            )
        if canon and legacy:
            if getattr(canon[0], "value", canon[0]) == getattr(legacy[0], "value", legacy[0]):
                resolved.append(canon[0])
            else:
                raise ValueError(
                    f"conflicting runtime plugin entries for {name!r} across "
                    f"{CANONICAL_ENTRY_POINT_GROUP} and {ENTRY_POINT_GROUP}"
                )
        elif canon:
            resolved.append(canon[0])
        elif legacy:
            resolved.append(legacy[0])
        else:
            raise ValueError(
                f"plugin selection requires exactly one {CANONICAL_ENTRY_POINT_GROUP}:{name}; "
                f"found 0 (nothing installed in {CANONICAL_ENTRY_POINT_GROUP} or {ENTRY_POINT_GROUP} has that name)"
            )
    entry_names = [entry.name for entry in resolved]
    if len(set(entry_names)) != len(entry_names):
        raise ValueError(
            f"{CANONICAL_ENTRY_POINT_GROUP} selects one name twice: "
            + ", ".join(sorted({n for n in entry_names if entry_names.count(n) > 1}))
        )
    return tuple(resolved)


def _load_configured_factory(entry, options, label):
    """Import explicitly selected trusted code, without constructing its service."""
    factory = entry.load()
    if not callable(factory):
        raise TypeError(label + " plugin must provide a factory")
    try:
        signature = inspect.signature(factory)
    except (TypeError, ValueError):
        raise TypeError(label + " factory must have an inspectable signature") from None
    try:
        signature.bind(**thaw_json(options))
    except TypeError as error:
        # Signature errors describe argument names, never configured values.
        raise ValueError(label + " options do not match factory: " + str(error)) from None
    return factory


@dataclass(frozen=True)
class RunConfig:
    package: Path
    run_dir: Path
    backend: str
    backend_options: Mapping
    agent: Mapping
    compute_plugins: tuple[str, ...] = ()
    adapter_plugins: tuple[str, ...] = ()
    transport: str = "local_process"
    worker: Mapping = field(default_factory=dict)
    task_setup: str | None = None
    task_setup_options: Mapping = field(default_factory=dict)
    source_path: Path | None = field(default=None, repr=False, compare=False)
    driver_service: Mapping = field(default_factory=dict)
    training: Mapping = field(default_factory=dict)
    inference: Mapping = field(default_factory=dict)
    framework_images: Mapping = field(default_factory=dict)
    artifact_object_store: Path | None = None
    #: ``{"section": ..., "state": ...}`` from ``multivac_rsi.self_iteration``.
    self_iteration: Mapping = field(default_factory=dict)
    #: Harness directory installed as the Agent's harness profile (``agent.harness_profile``).
    harness_profile: Path | None = None
    #: Set by the layer above for its lower layer run (``multivac_rsi.child_runs``).
    child_control: Mapping = field(default_factory=dict)
    #: The overlays this config was loaded with; generations reload with them.
    source_overlay: tuple | None = field(default=None, repr=False, compare=False)
    #: Run nodes this run records (``multivac_rsi.run_nodes.parse_nodes``).
    nodes: Mapping = field(default_factory=dict)
    #: The run node this run starts from (``multivac_rsi.run_nodes.parse_fork``).
    fork: Mapping = field(default_factory=dict)
    #: Disk floors and the run's own cap (``multivac_rsi.storage.parse_storage``).
    storage: Mapping = field(default_factory=dict)
    #: The improvement loop's positions, as
    #: ``multivac_rsi.loop_structure.LoopStructure.to_dict()`` renders them, plus
    #: an optional ``rounds`` (how many laps the platform runs; one if unsaid,
    #: or ``"until_stop"`` to run until the stop policy closes research).
    #: Empty is today's behaviour -- every position free, so the Agent drives
    #: the run and nothing is scheduled in its place. Until this field existed
    #: only an algorithm package could declare positions, so the mechanism
    #: was unreachable from a configured run.
    loop: Mapping = field(default_factory=dict)
    #: Invocation levels this run performs besides the billed gate score, as
    #: ``multivac_rsi.eval_levels.load_invocation_level`` rows. Declaring none is
    #: every run before this. A probe allowance big enough for a population
    #: algorithm is declared here -- in the run's configuration, on the record
    #: -- never by widening the built-in ``PROBE_LEVEL``.
    invocation_levels: tuple = ()
    #: The run's ``observation`` section as ``multivac_rsi.observation.parse_run_section``
    #: normalises it: channels and visible sources per role, and driver-model
    #: declarations for the capability preflight. Empty is every run before
    #: it: the task package's declaration decides alone.
    observation: Mapping = field(default_factory=dict)
    #: The run's ``placement`` section (``multivac_rsi.placement``) as it applied:
    #: every scheduler-backed unit -- run compute, evaluator and container compute,
    #: an inline lower run's -- already carries it in its options; this is the
    #: record, and what a lower run named by path inherits.
    placement: Mapping = field(default_factory=dict)
    #: Optional logical device bindings (``docs/RFC_LOGICAL_DEVICES.md``). Empty preserves existing behavior.
    logical_devices: tuple = ()
    #: This run's ownership limits (``multivac_rsi.run_takeover.parse_ownership``):
    #: how often it beats, how many missed intervals make it takeable, and how
    #: long any ownership operation waits for the lock. Empty means the
    #: defaults; nothing here may be a constant in the code, because an
    #: interval that suits a 93-hour run on a shared filesystem is not the one
    #: that suits a smoke test.
    ownership: Mapping = field(default_factory=dict)
    #: What a layer above has undertaken to serve for this run, as
    #: :func:`served_driver_block` writes it: the declared served model, and at
    #: launch the endpoint, the evidence of what is actually served and who
    #: holds it. Put here by :func:`served_driver_overlay`, in the same overlay
    #: that carves the run's budget (``multivac_rsi.child_runs``), so a served
    #: run is one document and not an intention two readers interpret. Empty is
    #: every run before this field: one that holds its own service, or needs none.
    served_driver: Mapping = field(default_factory=dict)
    algorithm_library_plugins: tuple[str, ...] = ()
    algorithm_plugins: tuple[str, ...] = ()
    device_plugins: tuple[str, ...] = ()
    _compute_key: str = field(default="compute", repr=False, compare=False)
    _plugins_runtime_key: str = field(default="compute", repr=False, compare=False)
    _raw_transport: str | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "backend_options", freeze_json(self.backend_options))
        object.__setattr__(self, "agent", freeze_json(self.agent))
        object.__setattr__(self, "worker", freeze_json(self.worker))
        object.__setattr__(self, "task_setup_options", freeze_json(self.task_setup_options))
        object.__setattr__(self, "driver_service", freeze_json(self.driver_service))
        object.__setattr__(self, "training", freeze_json(self.training))
        object.__setattr__(self, "inference", freeze_json(self.inference))
        object.__setattr__(self, "framework_images", freeze_json(self.framework_images))
        object.__setattr__(self, "self_iteration", freeze_json(self.self_iteration))
        object.__setattr__(self, "child_control", freeze_json(self.child_control))
        if self.source_overlay is not None:
            object.__setattr__(self, "source_overlay", freeze_json(self.source_overlay))
        for name in ("nodes", "fork", "storage", "loop", "invocation_levels", "observation",
                     "placement", "ownership", "served_driver"):
            object.__setattr__(self, name, freeze_json(getattr(self, name)))

    @classmethod
    def load(cls, path: str | Path, *, generation: tuple[Path, str | None] | None = None,
             overlay=None):
        """Load a run config.

        ``overlay`` (a merge patch, or a list applied in order) is merged into
        the file first: a parent run's settings for a child. Relative paths
        still resolve against the file's directory.
        ``generation`` is ``(run_dir, parent)`` for one generation of a chain.
        """
        source = Path(path).resolve()
        raw = _object(json.loads(source.read_text(encoding="utf-8")), "run config")
        if overlay is not None:
            from multivac_rsi.agent_profiles import apply_agent_profile_overlays
            from multivac_rsi.child_runs import overlay_list
            overlay = overlay_list(overlay, "run config overlay")
            raw = _object(apply_agent_profile_overlays(raw, overlay, config_dir=source.parent), "run config")
        if generation is not None:
            if not isinstance(raw.get("self_iteration"), Mapping):
                raise ValueError("a generation needs a self_iteration section")
            raw["run_dir"] = str(generation[0])
            raw["self_iteration"] = {**raw["self_iteration"], "parent": generation[1]}
        _fields(raw, ("schema_version", "package", "run_dir", "compute", "runtime", "agent", "plugins", "task_setup", "driver_service", "served_driver", "training", "inference", "framework_images", "artifact_object_store", "self_iteration", "child_control", "nodes", "fork", "storage", "loop", "invocation_levels", "observation", "placement", "ownership", "logical_devices"), "run config")
        if "runtime" in raw and "compute" in raw:
            raise ValueError("run config cannot specify both 'runtime' and 'compute'")
        if raw.get("schema_version") != SCHEMA:
            # A configuration is not stored data: one written before the rename names
            # modules that no longer exist, so it is refused with what to change.
            renamed = legacy_identifiers.schema_predates_rename(raw.get("schema_version"))
            raise ValueError("unsupported run configuration schema" + (": " + renamed if renamed else ""))
        # One placement for every unit the run leases (unit > run > site default):
        # each deployment-hooked compute specification inherits what it leaves unsaid.
        from multivac_rsi.placement import apply_placement
        raw = apply_placement(raw)
        placement = raw.get("placement", {})
        def resolve(value, label):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(label + " is required")
            return (source.parent / value).resolve()
        package, run_dir = resolve(raw.get("package"), "package"), resolve(raw.get("run_dir"), "run_dir")
        compute_key = "runtime" if "runtime" in raw else "compute"
        compute = _object(raw.get(compute_key), compute_key)
        _fields(compute, ("backend", "options"), compute_key)
        backend = compute.get("backend")
        if not isinstance(backend, str) or not backend.strip():
            raise ValueError(f"{compute_key}.backend is required")
        options = _object(compute.get("options", {}), f"{compute_key}.options")
        self_iteration = {}
        values = {"{run_dir}": str(run_dir), "{config_dir}": str(source.parent)}
        if "self_iteration" in raw:
            from multivac_rsi import self_iteration as iteration
            section = iteration.parse_section(raw["self_iteration"], source.parent)
            state = iteration.resolve_generation(section)
            self_iteration = {"section": section, "state": state}
            values.update(iteration.placeholders(state))
        def expand(value):
            if isinstance(value, str):
                for placeholder, replacement in values.items():
                    value = value.replace(placeholder, replacement)
                return value
            if isinstance(value, dict):
                # An inline lower layer config and its patches hold that run's own
                # placeholders ({run_dir} is the lower run's); they expand when it loads.
                nested = ("base_config", "base_patch") if isinstance(value.get("base_config"), dict) else ()
                return {key: item if key in nested else expand(item) for key, item in value.items()}
            if isinstance(value, list): return [expand(item) for item in value]
            return value
        agent = _object(raw.get("agent"), "agent")
        if "profile" in agent:
            from multivac_rsi.agent_profiles import expand_agent_profile
            if isinstance(agent.get("profile"), str):
                agent = {**agent, "profile": expand(agent["profile"])}
            agent = expand_agent_profile(agent, config_dir=source.parent)
        _fields(agent, ("transport", "harness", "driver", "python", "timeout_s", "session_id", "env", "worker", "evidence", "driver_transport", "harness_profile", "inactivity_timeout_s"), "agent")
        harness_profile = agent.pop("harness_profile", None)
        if harness_profile is not None:
            harness_profile = resolve(expand(harness_profile), "agent.harness_profile")
        if "driver" in agent:
            # An external generation Driver is named once, in self_iteration.
            agent["driver"] = expand(_object(agent["driver"], "agent.driver"))
        raw_transport = agent.pop("transport", None)
        if raw_transport not in {"local_process", "compute_worker", "runtime_worker"}:
            raise ValueError("agent.transport must select explicit local_process, runtime_worker, or compute_worker")
        transport = "compute_worker" if raw_transport == "runtime_worker" else raw_transport
        worker = agent.pop("worker", {})
        if transport == "local_process" and worker:
            raise ValueError("local_process does not accept worker settings")
        if transport == "compute_worker":
            from multivac_rsi.agent_cpu import (agent_cpu_lease_spec, container_gate_endpoint,
                                           resolve_agent_runner_image)
            from multivac_rsi.agent_gate import parse_gate_endpoint
            worker = _object(worker, "agent.worker")
            _fields(worker, ("image", "resources", "gate", "workdir", "runtime_source_root", "tool_gate_transport", "role", "session_recovery"), "agent.worker")
            if "session_recovery" in worker and not isinstance(worker["session_recovery"], bool):
                raise ValueError("agent.worker.session_recovery must be a boolean")
            if worker.get("role", "agent") not in {"agent", "worker"}:
                raise ValueError("agent.worker.role must be agent or worker")
            worker["role"] = worker.get("role", "agent")
            if worker.get("image") is not None and not isinstance(worker.get("image"), str):
                raise ValueError("agent.worker.image must be a digest-pinned image reference")
            # A configuration may name no image and leave it to the operator
            # environment. Resolving here, rather than refusing, is what lets one
            # deployment-wide setting serve every configuration; the resolved
            # reference is written back so the run records what it actually leased.
            from multivac_rsi.compute.backends import (
                backend_supports_local_image_ids,
                resolve_backend_image,
            )
            supports_local_ids = backend_supports_local_image_ids(backend, options)
            worker["image"] = resolve_agent_runner_image(
                worker.get("image"),
                allow_local_id=supports_local_ids,
                image_resolver=(
                    (lambda img: resolve_backend_image(backend, img, options))
                    if supports_local_ids else None
                ),
            )
            resources = _object(worker.get("resources", {}), "agent.worker.resources")
            _fields(resources, ("cpu", "mem_gb", "disk_gb"), "agent.worker.resources")
            resources = {"cpu": 2.0, "mem_gb": 8, "disk_gb": 20, **resources}
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in resources.values()):
                raise ValueError("worker resources must be positive numbers")
            if any(not isinstance(resources[key], int) for key in ("mem_gb", "disk_gb")):
                raise ValueError("worker mem_gb and disk_gb must be integers")
            from multivac_rsi.agent_cpu import default_session_grace_s
            session_timeout = int(agent.get("timeout_s", 7200))
            grace = agent.get("session_grace_s")
            # The lease the worker will ask for: the session's limit plus its grace.
            agent_cpu_lease_spec(timeout_s=session_timeout + (grace if type(grace) is int and grace > 0
                                                              else default_session_grace_s(session_timeout)),
                                 image=worker["image"], allow_local_id=supports_local_ids, **resources)
            gate = _object(worker.get("gate"), "agent.worker.gate")
            _fields(gate, ("listen", "advertise_host"), "agent.worker.gate")
            if not isinstance(gate.get("listen"), str) or parse_gate_endpoint(gate["listen"], allow_zero=True)[0] != "tcp":
                raise ValueError("worker gate.listen must be a tcp:// address")
            if not isinstance(gate.get("advertise_host"), str) or not gate["advertise_host"].strip():
                raise ValueError("worker gate.advertise_host is required")
            container_gate_endpoint("tcp://0.0.0.0:1", advertise_host=gate["advertise_host"])
            workdir = worker.get("workdir", "/workspace")
            from pathlib import PurePosixPath
            if not isinstance(workdir, str) or not PurePosixPath(workdir).is_absolute() or ".." in PurePosixPath(workdir).parts:
                raise ValueError("worker workdir must be an absolute worker path")
            worker = {**worker, "resources": resources, "gate": gate, "workdir": workdir}
            tool_transport = worker.get("tool_gate_transport", "unix_relay")
            if tool_transport not in {"unix_relay", "direct"}:
                raise ValueError("worker tool_gate_transport must select unix_relay or direct")
            worker["tool_gate_transport"] = tool_transport
            if worker.get("runtime_source_root") is not None:
                worker["runtime_source_root"] = str(resolve(worker["runtime_source_root"], "runtime_source_root"))
            agent.setdefault("python", "python3")
        agent_env = _object(agent.get("env", {}), "agent.env")
        if any(not isinstance(v, str) for v in agent_env.values()):
            raise ValueError("agent.env values must be strings")
        spec = AgentProcessSpec.from_mapping(agent)
        if transport == "compute_worker":
            refusal = pty_device_refusal(spec.harness, backend, options)
            if refusal:
                raise ValueError(refusal)
        secret_names = {"OPENAI_API_KEY", "DSH_API_KEY", "DEEPSEEK_API_KEY", "RSI_LLM_API_KEY", "RSI_AGENT_API_KEY", "RSI_AGENT_DRIVER_API_KEY", spec.driver.api_key_env}
        if secret_names & set(agent_env):
            raise ValueError("driver credentials must use driver.api_key_env, not literal agent.env values")
        if any(key.startswith("RSI_AGENT_GATE") or key in {"RSI_AGENT_RUNTIME_CONFIG", "RSI_AGENT_TOOL_GATE_TRANSPORT", "RSI_AGENT_EVIDENCE_CONFIG", "RSI_AGENT_LIVE_STREAM_S", "RSI_DRIVER_PROXY_SCOPE_ID", "RSI_AGENT_PLACEMENT"} for key in agent_env):
            raise ValueError("Agent control settings are supplied by the configured transport")
        plugins = _object(raw.get("plugins", {}), "plugins")
        _fields(plugins, ("runtime", "compute", "devices", "adapters", "algorithm_libraries", "algorithms"), "plugins")
        if "runtime" in plugins and "compute" in plugins:
            raise ValueError("plugins cannot specify both 'runtime' and 'compute'")
        if "runtime" in plugins:
            plugins_runtime_key = "runtime"
            runtime_plugins = _names(plugins.get("runtime", []), "plugins.runtime")
        else:
            plugins_runtime_key = "runtime" if (compute_key == "runtime" and "compute" not in plugins) else "compute"
            runtime_plugins = _names(plugins.get("compute", []), "plugins.compute")
        device_plugins = _names(plugins.get("devices", []), "plugins.devices")
        setup = _object(raw.get("task_setup", {}), "task_setup")
        _fields(setup, ("plugin", "options"), "task_setup")
        setup_name = setup.get("plugin")
        if setup and (not isinstance(setup_name, str) or not setup_name.strip()):
            raise ValueError("task_setup.plugin is required")
        service = _object(raw.get("driver_service", {}), "driver_service")
        _fields(service, ("plugin", "options", "shared_with_lower_layers", "follows_selection"), "driver_service")
        if service:
            if not isinstance(service.get("plugin"), str) or not service["plugin"].strip():
                raise ValueError("driver_service.plugin is required")
            shared = service.get("shared_with_lower_layers", False)
            if type(shared) is not bool:
                raise ValueError("driver_service.shared_with_lower_layers must be a boolean")
            follows = service.get("follows_selection", False)
            if type(follows) is not bool:
                raise ValueError("driver_service.follows_selection must be a boolean")
            # Not options: properties of *this service* -- whether the layers
            # below may use it, and whether it reloads to track the best
            # scored weight candidate -- so default false is omitted from
            # to_dict() and existing configurations serialize byte-identically.
            service = {"plugin": service["plugin"],
                       "options": expand(_object(service.get("options", {}), "driver_service.options"))}
            if shared:
                service["shared_with_lower_layers"] = True
            if follows:
                service["follows_selection"] = True
        served_driver = _object(raw.get("served_driver", {}), "served_driver")
        if served_driver:
            if service:
                # Two services for one Agent Driver: the endpoint in
                # ``agent.driver`` can only be one of them, and which one would
                # depend on the order two code paths happen to run in.
                raise ValueError("a run is either holding a driver_service or being served one from"
                                 " above (served_driver), not both")
            _fields(served_driver, ("schema_version", "declared", "endpoint", "served", "holder"),
                    "served_driver")
            if served_driver.get("schema_version") != SERVED_DRIVER_SCHEMA:
                raise ValueError("served_driver.schema_version must be " + SERVED_DRIVER_SCHEMA)
            from multivac_rsi.driver_services.contract import SERVED_MODEL_OPTIONS
            _fields(_object(served_driver.get("declared", {}), "served_driver.declared"),
                    SERVED_MODEL_OPTIONS, "served_driver.declared")
        training={}
        if 'training' in raw:
            from multivac_rsi.training_launch import parse_training_launch
            training=parse_training_launch(expand(raw['training']),source.parent)
        inference={}
        if 'inference' in raw:
            from multivac_rsi.inference_launch import parse_inference_launch
            inference=parse_inference_launch(expand(raw['inference']),source.parent)
            if inference['training_outputs'] and not training:raise ValueError('inference training source requires configured training')
        framework_images = raw.get("framework_images", {})
        if isinstance(framework_images, str):
            framework_images = json.loads((source.parent / framework_images).read_text(encoding="utf-8"))
        framework_images = _object(framework_images, "framework_images")
        from multivac_rsi.child_runs import parse_child_control
        child_control = parse_child_control(raw["child_control"]) if "child_control" in raw else {}
        object_store = resolve(raw["artifact_object_store"], "artifact_object_store") if "artifact_object_store" in raw else None
        if object_store is not None and (object_store == run_dir or object_store.is_relative_to(run_dir)):
            raise ValueError("artifact_object_store must be shared outside a single run_dir")
        from multivac_rsi.run_nodes import parse_fork, parse_nodes
        from multivac_rsi.run_takeover import parse_ownership
        from multivac_rsi.storage import parse_storage
        ownership = parse_ownership(raw["ownership"]) if "ownership" in raw else {}
        nodes = parse_nodes(raw["nodes"]) if "nodes" in raw else {}
        fork = parse_fork(raw["fork"], source.parent) if "fork" in raw else {}
        storage = parse_storage(raw["storage"]) if "storage" in raw else {}
        from multivac_rsi.algorithm_library import parse_library_selection, validate_position_overrides
        from multivac_rsi.loop_structure import LoopStructure, parse_declared_loop
        # Parsed here rather than at check() time: a loop whose analysis
        # consumes evidence a later step produces is refused by
        # LoopStructure itself, and a configuration must not load at all.
        loop = {}
        if "loop" in raw:
            declared_loop = _object(raw["loop"], "loop")
            # A number runs exactly that many laps whatever the run thinks;
            # LOOP_UNTIL_STOP hands the count to the run's own stop policy,
            # which is already the thing that decides when research is over.
            # Whether it was *said* is a separate fact from what it is, and
            # both are needed below: an absence and a declaration must not
            # round-trip to the same stored shape, or a reader of the frozen
            # configuration cannot tell a default from a choice.
            rounds_said = "rounds" in declared_loop
            loop_rounds = declared_loop.pop("rounds", 1)
            if loop_rounds != LOOP_UNTIL_STOP and (
                    isinstance(loop_rounds, bool) or not isinstance(loop_rounds, int)
                    or loop_rounds < 1):
                raise ValueError(
                    'loop.rounds must be a positive integer or "%s"' % LOOP_UNTIL_STOP)
            # The model the loop's own operations call. An algorithm that
            # proposes a candidate has to call one, and on this path the Agent
            # reaches its model through the harness, so there is no host-side
            # driver to inherit -- the loop declares its own, in the same
            # AgentDriverSpec shape monitor_driver and judge_provider use.
            # How long the loop waits for the gate's configured reference. A
            # reference evaluation is a full scoring run of the unmodified
            # program, so the deadline is a task's property and not a constant.
            loop_reference_timeout = declared_loop.pop("reference_timeout_s", None)
            if loop_reference_timeout is not None:
                if (isinstance(loop_reference_timeout, bool)
                        or not isinstance(loop_reference_timeout, (int, float))
                        or loop_reference_timeout <= 0):
                    raise ValueError("loop.reference_timeout_s must be a positive number")
            # How long the loop waits for one gate evaluation of a candidate,
            # which is not the same measurement as the reference's and is not
            # the same number (RunConfig.loop_gate_timeout_s).
            loop_gate_timeout = declared_loop.pop("gate_timeout_s", None)
            if loop_gate_timeout is not None:
                if (isinstance(loop_gate_timeout, bool)
                        or not isinstance(loop_gate_timeout, (int, float))
                        or loop_gate_timeout <= 0):
                    raise ValueError("loop.gate_timeout_s must be a positive number")
            # When the loop stops because the run's wall budget is nearly
            # spent, rather than because the research ended. Expressed in the
            # budget's own meter: the number is compared against
            # ``Budget.remaining().wall_s`` at a round boundary, so it is a
            # reserve to keep back and not a second clock. Declaring the block
            # is what arms the deadline; no block is every run before this,
            # which consults the remaining wall budget nowhere at all and so
            # cannot be told "spend at most this much and hand over what you
            # have". ``0`` arms it with no reserve, which stops the loop only
            # once the budget is actually gone -- and the hand-over's own
            # measurement is then the thing with nothing left to spend.
            loop_deadline = declared_loop.pop("deadline", None)
            if loop_deadline is not None:
                loop_deadline = _object(loop_deadline, "loop.deadline")
                _fields(loop_deadline, ("remaining_wall_s",), "loop.deadline")
                reserve = loop_deadline.get("remaining_wall_s")
                if (reserve is None or isinstance(reserve, bool)
                        or not isinstance(reserve, (int, float)) or reserve < 0):
                    raise ValueError(
                        "loop.deadline.remaining_wall_s is the wall budget the loop "
                        "stops at a round boundary to keep back, in seconds; it is a "
                        "non-negative number and it is the block's only field")
            # Who chooses the final candidate. Absent is today's behaviour said
            # out loud: the Agent calls eval.request_final in its own session.
            loop_selection = declared_loop.pop("selection", None)
            if loop_selection is not None:
                loop_selection = _object(loop_selection, "loop.selection")
                from multivac_rsi.loop_structure import Operation, Performer
                if not loop_selection:
                    # An empty object is the absence written out, which is the
                    # one thing this key cannot mean: it used to collapse into
                    # {"performer": "agent"} through `declared or ...` in
                    # loop_selection(), so declaring nothing and declaring
                    # emptiness said the same thing.
                    raise ValueError(
                        "loop.selection is declared empty, which is the absence it "
                        "exists to replace. The forms are an operation (a plugin "
                        'chooses), {"performer": "agent"} (the Agent chooses in the '
                        'session after the laps), or {"nobody": "<reason>"} (no one '
                        "chooses, and why)")
                if set(loop_selection) == {"nobody"}:
                    # The structural zero, and the reason it is a form rather
                    # than an absence: a run can end with no final candidate on
                    # purpose -- a selection_free evaluation reports a stack
                    # instead of choosing from it -- and before this that was
                    # unsayable. The nearest thing was a chooser that returned
                    # no attempt_id, which is a different fact: declining is
                    # something an operation discovers in a lap, "nobody" is
                    # something the configuration knows before the first one.
                    if not str(loop_selection["nobody"] or "").strip():
                        raise ValueError(
                            'loop.selection {"nobody": ...} carries the reason no '
                            "one chooses; an empty reason is the silence this form "
                            "exists to break")
                elif set(loop_selection) == {"performer"}:
                    if str(loop_selection["performer"]) != "agent":
                        raise ValueError(
                            'loop.selection naming only a performer must be '
                            '{"performer": "agent"}: the Agent choosing in the '
                            "session that follows the laps, which is today's "
                            "behaviour said out loud rather than inferred from an "
                            "absent key")
                else:
                    chooser = Operation.from_dict(loop_selection)
                    if chooser.performer is not Performer.PLUGIN:
                        raise ValueError(
                            "loop.selection names an operation, so a plugin performs "
                            "it; a " + chooser.performer.value + " would need a desk "
                            "with a deadline for the one irreversible choice a run "
                            "makes, and nothing implements that")
            # Mixed mode (multivac_rsi.loop_session): how long the loop waits for
            # the live Agent session to return one of its positions, and how
            # many turns the session may spend on it.
            loop_session = declared_loop.pop("session_positions", None)
            if loop_session is not None:
                loop_session = _object(loop_session, "loop.session_positions")
                _fields(loop_session, ("timeout_s", "max_turns"), "loop.session_positions")
                timeout = loop_session.get("timeout_s")
                if timeout is not None and (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
                                            or timeout <= 0):
                    raise ValueError("loop.session_positions.timeout_s must be a positive number")
                turns = loop_session.get("max_turns")
                if turns is not None and (isinstance(turns, bool) or not isinstance(turns, int) or turns < 1):
                    raise ValueError("loop.session_positions.max_turns must be a positive integer")
            loop_driver = declared_loop.pop("driver", None)
            if loop_driver is not None:
                loop_driver = _object(loop_driver, "loop.driver")
                from multivac_rsi.agent_driver import AgentDriverSpec
                AgentDriverSpec(**{str(k): v for k, v in loop_driver.items()})
            loop_library = declared_loop.pop("library", None)
            if loop_library is not None and (not isinstance(loop_library, str) or not loop_library.strip()):
                raise ValueError("loop.library must be a non-empty string")
            loop_algorithm = declared_loop.pop("algorithm", None)
            if loop_algorithm is not None:
                if not isinstance(loop_algorithm, str) or not loop_algorithm.strip():
                    raise ValueError("loop.algorithm must be a non-empty string")
            loop_algorithm_options = declared_loop.pop("algorithm_options", None)
            if loop_algorithm_options is not None:
                loop_algorithm_options = _object(loop_algorithm_options, "loop.algorithm_options")
                if loop_library is None and loop_algorithm is None:
                    raise ValueError("loop.algorithm_options requires loop.library or loop.algorithm")
            loop_defaults = declared_loop.pop("defaults", None)
            if loop_defaults is not None:
                loop_defaults = _object(loop_defaults, "loop.defaults")
            loop_inherit = declared_loop.pop("inherit_task_defaults", None)
            if loop_inherit is not None and type(loop_inherit) is not bool:
                raise ValueError("loop.inherit_task_defaults must be a boolean")
            if loop_library is not None:
                parse_library_selection(loop_library, loop_algorithm)
                if "stages" in declared_loop:
                    raise ValueError("loop.stages cannot be combined with loop.library")
                _fields(declared_loop, ("schema_version", "positions", "available", "note"), "loop")
                if "positions" in declared_loop:
                    validate_position_overrides(declared_loop["positions"])
                loop = dict(declared_loop)
                loop["library"] = loop_library
                if loop_algorithm is not None:
                    loop["algorithm"] = loop_algorithm
                if loop_algorithm_options is not None:
                    loop["algorithm_options"] = dict(loop_algorithm_options)
            elif loop_algorithm is not None:
                if "stages" in declared_loop:
                    raise ValueError("loop.stages cannot be combined with loop.algorithm")
                _fields(declared_loop, ("schema_version", "positions", "available", "note"), "loop")
                if "positions" in declared_loop:
                    validate_position_overrides(declared_loop["positions"])
                loop = dict(declared_loop)
                loop["algorithm"] = loop_algorithm
                if loop_algorithm_options is not None:
                    loop["algorithm_options"] = dict(loop_algorithm_options)
            else:
                loop = parse_declared_loop(declared_loop).to_dict()
            # Written whenever the loop said it, not only when it differed
            # from the default. Keyed on ``!= 1`` this erased an explicit
            # ``rounds: 1``: the frozen configuration came back with no
            # ``rounds`` at all, which is the same shape an unset ``rounds``
            # stores, so "one lap, chosen" and "nothing was said about laps"
            # were indistinguishable afterwards. Same clause as
            # ``loop.positions``, where an unspoken position used to mean three
            # things at once. ``loop_rounds()`` still answers 1 for an absence,
            # so no behaviour changes -- only whether the record keeps the
            # statement.
            if loop_defaults is not None:
                loop["defaults"] = dict(loop_defaults)
            if loop_inherit is not None:
                loop["inherit_task_defaults"] = loop_inherit
            if rounds_said:
                loop["rounds"] = loop_rounds
            if loop_driver is not None:
                loop["driver"] = loop_driver
            if loop_selection is not None:
                loop["selection"] = loop_selection
            if loop_reference_timeout is not None:
                loop["reference_timeout_s"] = float(loop_reference_timeout)
            if loop_gate_timeout is not None:
                loop["gate_timeout_s"] = float(loop_gate_timeout)
            if loop_deadline is not None:
                loop["deadline"] = {"remaining_wall_s": float(loop_deadline["remaining_wall_s"])}
            if loop_session is not None:
                loop["session_positions"] = dict(loop_session)
        observation = {}
        if "observation" in raw:
            from multivac_rsi.observation import parse_run_section
            # Refused at load: a channel the package does not declare, or a role
            # that does not exist, is a configuration that must not run at all.
            observation = parse_run_section(raw["observation"])
        logical_devices = ()
        if "logical_devices" in raw:
            from multivac_rsi.logical_devices import parse_binding_specs
            parse_binding_specs(raw["logical_devices"])
            logical_devices = freeze_json(raw["logical_devices"])
        invocation_levels = ()
        if "invocation_levels" in raw:
            from multivac_rsi.eval_levels import load_invocation_level
            if not isinstance(raw["invocation_levels"], (list, tuple)):
                raise ValueError("invocation_levels must be a list of invocation level objects")
            invocation_levels = tuple(_object(row, "invocation_levels entry")
                                      for row in raw["invocation_levels"])
            for row in invocation_levels:
                # Refused at load, not at the first probe three rounds in.
                load_invocation_level(row)
        return cls(package, run_dir, backend, expand(options), agent,
                   runtime_plugins,
                   _names(plugins.get("adapters", []), "plugins.adapters"),
                   transport, worker, setup_name, expand(_object(setup.get("options", {}), "task_setup.options")), source, service, training, inference, framework_images, object_store, self_iteration,
                   harness_profile, child_control, overlay, nodes, fork, storage, loop,
                   invocation_levels, observation=observation, placement=placement,
                   ownership=ownership, served_driver=served_driver, logical_devices=logical_devices,
                   algorithm_library_plugins=_names(
                       plugins.get("algorithm_libraries", []), "plugins.algorithm_libraries"),
                   algorithm_plugins=_names(
                       plugins.get("algorithms", []), "plugins.algorithms"),
                   device_plugins=device_plugins,
                   _compute_key=compute_key,
                   _plugins_runtime_key=plugins_runtime_key,
                   _raw_transport=raw_transport)

    def to_dict(self):
        out_transport = self._raw_transport or self.transport
        compute_key = self._compute_key or "compute"
        plugins_runtime_key = self._plugins_runtime_key or "compute"
        agent = {"transport": out_transport, **thaw_json(self.agent)}
        if self.transport == "compute_worker":
            agent["worker"] = thaw_json(self.worker)
        plugins_out = {
            plugins_runtime_key: list(self.compute_plugins),
            "adapters": list(self.adapter_plugins),
        }
        if self.device_plugins:
            plugins_out["devices"] = list(self.device_plugins)
        if self.algorithm_library_plugins:
            plugins_out["algorithm_libraries"] = list(self.algorithm_library_plugins)
        if self.algorithm_plugins:
            plugins_out["algorithms"] = list(self.algorithm_plugins)
        raw = {"schema_version": SCHEMA, "package": str(self.package), "run_dir": str(self.run_dir),
                compute_key: {"backend": self.backend, "options": thaw_json(self.backend_options)},
                "agent": agent,
                "plugins": plugins_out}
        if self.task_setup:
            raw["task_setup"] = {"plugin": self.task_setup, "options": thaw_json(self.task_setup_options)}
        if self.driver_service:
            raw["driver_service"] = thaw_json(self.driver_service)
        if self.served_driver:
            raw["served_driver"] = thaw_json(self.served_driver)
        if self.training:raw['training']=thaw_json(self.training)
        if self.inference:raw['inference']=thaw_json(self.inference)
        if self.framework_images:raw['framework_images']=thaw_json(self.framework_images)
        if self.artifact_object_store is not None:raw['artifact_object_store']=str(self.artifact_object_store)
        if self.self_iteration:raw['self_iteration']=thaw_json(self.self_iteration)
        if self.harness_profile is not None:
            raw["agent"]["harness_profile"] = str(self.harness_profile)
        if self.child_control:
            raw["child_control"] = thaw_json(self.child_control)
        for name in ("nodes", "fork", "storage", "loop"):
            if getattr(self, name):
                raw[name] = thaw_json(getattr(self, name))
        if self.invocation_levels:
            raw["invocation_levels"] = thaw_json(self.invocation_levels)
        if self.observation:
            raw["observation"] = thaw_json(self.observation)
        if self.ownership:
            raw["ownership"] = thaw_json(self.ownership)
        if self.placement:
            raw["placement"] = thaw_json(self.placement)
        if self.logical_devices:
            raw["logical_devices"] = thaw_json(self.logical_devices)
        return raw

    def ignored_agent_env(self) -> dict[str, str]:
        """``agent.env`` names in another engine's option namespace, with that engine.

        The selected engine never reads them, so a value there changes nothing.
        """
        from multivac_rsi.harness_engine import foreign_engine_settings
        agent = thaw_json(self.agent)
        return foreign_engine_settings(AgentProcessSpec.from_mapping(agent).harness, agent.get("env") or {})

    @property
    def seeded_harness_profile(self) -> Path | None:
        """The directory this run's Agent harness profile is installed from.

        Two configuration fields install it, and :meth:`check` refuses the pair:
        ``agent.harness_profile``, and -- when this run iterates on itself with a
        generation harness the outer RSI Agent owns -- that generation harness.
        One accessor, because both end up in one place (the Agent workspace's
        ``harness/<engine>/profile``, through ``self_iteration.install_harness``),
        and a reader that knows only the first cannot see the Agent harness of a
        self-iteration run at all.

        Read from the resolved generation rather than from
        ``self_iteration.initial.harness``, because the resolved generation is
        what ``seed_harness`` installs: a run that starts from a parent
        generation is seeded with the harness that parent promoted, and the
        initial one is then not what its Agent reads.
        """
        if self.harness_profile is not None:
            return self.harness_profile
        if not self.self_iteration:
            return None
        harness = self.self_iteration["state"]["generation"].get("harness")
        if harness is None or harness.get("scope") != "outer_rsi_agent":
            # A target-Agent harness belongs to the benchmark's evaluator; no
            # profile is installed for this run's own Agent from it.
            return None
        return Path(harness["path"])

    def harness_overlay(self, harness: Path) -> dict:
        """A merge patch making this run seed its Agent harness profile from ``harness``.

        The mirror of :attr:`seeded_harness_profile`, and the reason the two are
        written beside each other: one says where this run's Agent harness comes
        from, the other points it somewhere else, and a layer needs both -- it
        freezes a copy of the harness it hands down
        (``ChildRunService.start``) and binds the child run to that copy.

        Binding the usual field is refused rather than ignored for a run that
        iterates on itself: ``check`` does not allow ``agent.harness_profile``
        beside a self-iteration harness, so the child configuration the platform
        itself assembled was rejected before the child started. Written as the
        full descriptor rather than the string shorthand, so the scope and
        runtime this run declared survive the patch, and the lineage records the
        harness this generation actually ran under.
        """
        if self.harness_profile is None and self.self_iteration:
            generation = self.self_iteration["state"]["generation"].get("harness")
            if generation is not None and generation.get("scope") == "outer_rsi_agent":
                return {"self_iteration": {"initial": {"harness": {
                    "path": str(harness), "scope": generation["scope"],
                    "runtime": generation["runtime"]}}}}
        return {"agent": {"harness_profile": str(harness)}}

    def _refuse_a_unit_shorter_than_the_session(self, spec) -> None:
        """A Compute-worker session's lease must fit its unit's placeholder (E.3)."""
        if self.transport != "compute_worker":
            return
        from multivac_rsi.agent_process import check_unit_outlives_session
        check_unit_outlives_session(spec, thaw_json(self.backend_options) or {}, backend=getattr(self, "backend", None))

    def _refuse_idle_accounting_without_the_relay(self, package) -> None:
        """An idle bound counts the Agent's Gate calls; on ``direct`` the Gate cannot tell them from the runner's.

        The worker relay stamps the runner's own reads (``gate_relay``), and the
        Gate trusts the stamp because only the relay holds the token. On
        ``tool_gate_transport: direct`` the tools hold it, so either could be
        either, and the idle record would count the runner's reads as the
        Agent's observations (Q8 A).
        """
        if self.transport != "compute_worker" or (self.worker or {}).get("tool_gate_transport", "unix_relay") != "direct":
            return
        from multivac_rsi.iteration_stop import IterationStop
        from multivac_rsi.task_setups.configured import _effective_stop
        overrides = (thaw_json(self.task_setup_options) or {}).get("overrides") or {}
        stop = _effective_stop(package, overrides).get("stop")
        if isinstance(stop, Mapping) and IterationStop.from_mapping(stop).idle_bound() is not None:
            raise ValueError(
                "this run has an idle bound (iteration_stop.idle), and idle accounting needs the worker Gate "
                "relay: on agent.worker.tool_gate_transport \"direct\" the Gate cannot tell the runner's reads "
                "from the Agent's calls; use \"unix_relay\" (the default)")

    def _resolve_device_specs(self):
        if not getattr(self, "device_plugins", ()):
            return ()
        from multivac_rsi.compute.devices import load_device_spec_entry
        entries = _selected_entries("multivac_rsi.devices", self.device_plugins, self.package)
        return tuple(load_device_spec_entry(entry.name, entry) for entry in entries)

    @contextlib.contextmanager
    def _device_scope(self):
        if _ACTIVE_DEVICE_SCOPE_CONFIG.get() == id(self):
            yield
            return
        from multivac_rsi.compute.devices import scoped_device_specs
        with scoped_device_specs(self._resolve_device_specs()):
            token = _ACTIVE_DEVICE_SCOPE_CONFIG.set(id(self))
            try:
                yield
            finally:
                _ACTIVE_DEVICE_SCOPE_CONFIG.reset(token)

    def check(self, *, as_lower_run: bool = False):
        with self._device_scope():
            return self._check_in_scope(as_lower_run=as_lower_run)

    def _check_in_scope(self, *, as_lower_run: bool = False):
        from multivac_rsi.compute.backends import available, builtin_backends
        from multivac_rsi.task_package import load_task_package
        package = load_task_package(self.package)
        spec=AgentProcessSpec.from_mapping(thaw_json(self.agent))
        from multivac_rsi.harness_engine import harness_engine_class, native_checkpoint_refusal
        harness_engine_class(spec.harness)
        refusal = native_checkpoint_refusal(spec.harness, spec.evidence.to_dict())
        if refusal:
            raise ValueError(refusal)
        # What each role perceives, and whether its engine and model can
        # receive it: refused here, before anything is leased or billed.
        self.observation_preflight(package, spec)
        ignored = self.ignored_agent_env()
        if ignored:
            # Reported, not refused: shared fragments carry one engine's
            # settings into runs of another on purpose.
            print(json.dumps({"warning": "agent_env_for_another_harness", "harness": spec.harness,
                              "ignored": ignored}, ensure_ascii=False), file=sys.stderr)
        # No session runs without a finite inactivity bound shorter than its wall.
        from multivac_rsi.agent_process import check_session_deadline_fits, check_session_waits
        check_session_waits(spec)
        self._refuse_idle_accounting_without_the_relay(package)
        # The session deadline leaves its turn grace and the report inside the
        # session lease, and the final reserve inside the run wall.
        overrides = (thaw_json(self.task_setup_options) or {}).get("overrides") or {}
        package_extra = getattr(package.task_spec, "extra", None) or {}
        wall = (overrides.get("budget") or {}).get("wall_s", package.task_spec.budget.wall_s)
        check_session_deadline_fits(
            spec, wall_s=wall,
            final_reserve_s=overrides.get("final_reserve_s", package_extra.get("final_reserve_s")),
            agent_env=thaw_json(self.agent).get("env") or {})
        self._refuse_a_unit_shorter_than_the_session(spec)
        if self.self_iteration:
            # The generation's Driver drives the Agent: a served model through
            # the managed service, or the external endpoint itself.
            if self.transport != "compute_worker":
                raise ValueError("self-iteration requires a Compute worker")
            from multivac_rsi import self_iteration as iteration
            # A holder, mine or one a layer above declared for me: which of
            # the two it is says where the service runs, not whether the
            # generation model is served by one (``served_driver``).
            iteration.check_driver(self.self_iteration["state"],
                                   managed=bool(self.driver_service) or bool(self.served_driver),
                                   driver=spec.driver)
            generation_harness = self.self_iteration["state"]["generation"].get("harness")
            if (generation_harness is not None
                    and generation_harness.get("scope") == "outer_rsi_agent"
                    and generation_harness.get("runtime") != spec.harness):
                raise ValueError("the outer RSI Agent generation harness must match agent.harness")
        if self.harness_profile is not None:
            from multivac_rsi.self_iteration import profile_engines, validate_harness
            engines = profile_engines()
            if self.transport != "compute_worker" or spec.harness not in engines:
                raise ValueError("agent.harness_profile requires a harness that reads a profile ("
                                 + ", ".join(engines) + ") on a Compute worker")
            generation_harness = (self.self_iteration["state"]["generation"].get("harness")
                                  if self.self_iteration else None)
            if generation_harness is not None and generation_harness.get("scope") == "outer_rsi_agent":
                raise ValueError("agent.harness_profile and a self-iteration harness both select the Agent harness")
            validate_harness(self.harness_profile)
        if self.child_control and self.transport != "compute_worker":
            raise ValueError("a child run runs its Agent on a Compute worker")
        if (self.nodes.get("record") or self.fork) and self.transport != "compute_worker":
            raise ValueError("run nodes are recorded and adopted when a Compute worker is bound")
        if spec.driver_transport:
            from multivac_rsi.driver_transport import selected_bound_entry
            selected_bound_entry(spec.driver_transport['bounds_plugin'])
            from multivac_rsi.runner.engines import routes_driver_proxy
            if not routes_driver_proxy(spec.harness):raise ValueError('budget proxy requires a harness that routes all model traffic through it')
            if self.transport=='compute_worker' and not spec.driver_transport.get('advertise_host'):
                raise ValueError('Compute worker proxy requires explicit advertise_host')
        if self.transport == "local_process" and package.task_spec.isolation_label != "dev-open":
            raise ValueError("local_process transport requires a dev-open task")
        if package.host.run_intent.ownership != "agent_owned":
            raise ValueError("configured runs require agent_owned task ownership")
        # The ceiling a run may not lift is refused by the static check too, not
        # only once the task setup prepares the package: v02acc-b4's
        # --check-only accepted wall_s 999999 because nothing here looked.
        # The name first: two checks below swallow the failure to resolve it.
        _check_task_evaluation_plugin(thaw_json(self.task_setup_options or {}), self.package)
        _check_task_evaluation_options(thaw_json(self.task_setup_options or {}), self.package)
        _check_layer_lower_runs(thaw_json(self.task_setup_options or {}))
        asked = (dict(thaw_json(self.task_setup_options or {})).get("overrides") or {}).get("budget")
        if isinstance(asked, Mapping) and not self.child_control and not as_lower_run:
            # A child's budget is carved by its parent from the parent's own
            # budget, which the child's usage is charged to (multivac_rsi.child_runs);
            # the package's standalone budget is not its bound. ``as_lower_run``
            # is the same case before the fact: the run below a layer is started
            # as that layer's child (``ChildRunService``), and its
            # ``child_control`` is written by the platform at that moment, so a
            # configuration checked *as* a lower run does not have it yet.
            # Without this, checking the lower run would refuse it for a ceiling
            # that will never apply to it.
            from multivac_rsi.task_setups.configured import _tighten_only_budget, declared_budget_ceilings
            _tighten_only_budget(package.task_spec.budget, dict(asked),
                                 declared_budget_ceilings(package.task_spec))
        self._check_weight_working_set(package)
        if self.transport == "compute_worker":
            from multivac_rsi.compute.lease import Role
            from multivac_rsi.compute.backend import NetworkMode
            if package.task_spec.roles[Role(self.worker.get("role", "agent"))].network is not NetworkMode.OPEN:
                raise ValueError("configured driver and TCP Gate require a connected runtime role")
        from multivac_rsi.algorithm_library import BUILTIN_ALGORITHMS, BUILTIN_ALGORITHM_LIBRARIES
        algo_libs = _selected_entries(
            "multivac_rsi.algorithm_libraries",
            getattr(self, "algorithm_library_plugins", ()),
            self.package,
        )
        if {entry.name for entry in algo_libs} & set(BUILTIN_ALGORITHM_LIBRARIES):
            raise ValueError("algorithm library plugins cannot shadow built-in library names")
        standalone_algos = _selected_entries(
            "multivac_rsi.algorithms",
            getattr(self, "algorithm_plugins", ()),
            self.package,
        )
        if {entry.name for entry in standalone_algos} & set(BUILTIN_ALGORITHMS):
            raise ValueError("algorithm plugins cannot shadow built-in algorithm names")
        structure, bridged_ops = self._compiled_loop(package=package)
        if not structure.is_agent_driven:
            # Resolved here with the other selections: an operation whose
            # code nobody can find must fail before a run spends anything,
            # and a nested cycle resolves with the outer one.
            from multivac_rsi.loop_runner import resolve_operations
            resolve_operations(structure, package_root=self.package, extra_operations=bridged_ops)
        backends = _resolve_runtime_entries(self.compute_plugins, self.package)
        _selected_entries("multivac_rsi.adapters", self.adapter_plugins, self.package)
        if self.task_setup:
            _selected_entries("multivac_rsi.task_setups", (self.task_setup,), self.package)
        if self.driver_service:
            entry, = _selected_entries("multivac_rsi.driver_services", (self.driver_service['plugin'],), self.package)
            if spec.driver.kind != 'local_serve' or not spec.driver_transport:
                raise ValueError('managed Driver requires local_serve and explicit budgeted transport')
            if self.follows_driver_selection:
                plugin_cls = entry.load()
                if getattr(plugin_cls, "supports_adapter_reload", False) is not True:
                    raise ValueError(
                        "driver_service.follows_selection requires a driver service plugin that supports"
                        " adapter reload (supports_adapter_reload=True), not %r" % self.driver_service["plugin"]
                    )
                has_configured_loop = (not structure.is_agent_driven) or self.loop_hosts_agent_positions()
                evaluation = (thaw_json(self.task_setup_options or {})).get("evaluation")
                has_layer_host = isinstance(evaluation, Mapping) and evaluation.get("plugin") == "layer"
                if not has_configured_loop and not has_layer_host:
                    raise ValueError(
                        "driver_service.follows_selection requires either a configured loop"
                        " (or mixed loop) or a layer evaluation host (task_setup.options.evaluation.plugin='layer')"
                        " to drive round-boundary reloads"
                    )
        # A selection may carry where its code is, so compare resolved names.
        selected = {entry.name for entry in backends}
        if selected & set(builtin_backends()):
            raise ValueError("compute plugins cannot shadow built-in backend names")
        if self.backend not in set(available()) | selected:
            raise ValueError("compute.backend is neither built-in nor explicitly selected")
        ws_root = (self.backend_options or {}).get("workspace_root")
        if isinstance(ws_root, str) and ws_root.strip():
            resolved_ws = Path(ws_root).expanduser().resolve(strict=False)
            resolved_run = Path(self.run_dir).expanduser().resolve(strict=False)
            if resolved_ws != resolved_run:
                raise ValueError(
                    "compute.options.workspace_root must resolve to run_dir (%s), got %s "
                    "(each lease allocates a direct child under workspace_root, which "
                    "submission_workspace requires to be a direct child of run_dir)"
                    % (resolved_run, resolved_ws)
                )
        # Two things a run owner could not learn from a configuration that
        # checks out, printed rather than refused because neither is an error.
        #
        # The loop's two waits, resolved, and which key set the gate's: one key
        # named for the reference used to bound every gate evaluation as well,
        # and a gate that overran it ended the loop.
        if self.loop:
            print(json.dumps({"note": "loop_waits",
                              "reference_timeout_s": self.loop_reference_timeout_s(),
                              "gate_timeout_s": self.loop_gate_timeout_s(),
                              "gate_timeout_from": ("loop.gate_timeout_s"
                                                    if self.loop.get("gate_timeout_s")
                                                    else "loop.reference_timeout_s")},
                             ensure_ascii=False), file=sys.stderr)
        # And the evaluator products the levels this build ships declare and
        # this build does not perform. A run whose level declares an overlap
        # screen has not had one; the levels a *session* performs are recorded
        # again at session open (``EvalBroker._note_declared_not_executed``),
        # and this is the half that is readable before anything is leased.
        loop_cfg = dict(thaw_json(self.loop or {})) if hasattr(self, "loop") else {}
        req_gran = loop_cfg.get("required_feedback_granularity")
        algo_name = str(loop_cfg.get("algorithm") or loop_cfg.get("plugin") or "")
        if not req_gran and algo_name.lower() in {"gepa", "rsihub.gepa"}:
            req_gran = "per_task"
        if req_gran:
            from multivac_rsi.evaluation_preflight import check_algorithm_granularity_compatibility
            setup_opts = dict(thaw_json(self.task_setup_options or {}))
            eval_opts = setup_opts.get("evaluation") if isinstance(setup_opts.get("evaluation"), Mapping) else {}
            target_cfg = eval_opts.get("options") if isinstance(eval_opts.get("options"), Mapping) else eval_opts
            gran_err = check_algorithm_granularity_compatibility(
                algorithm_name=algo_name,
                required_granularity=str(req_gran),
                target=target_cfg if isinstance(target_cfg, Mapping) else {},
            )
            if gran_err:
                raise ValueError(gran_err)
        from multivac_rsi.eval_levels import BUILTIN_LEVELS, declared_not_executed
        for row in declared_not_executed(tuple(BUILTIN_LEVELS.values())):
            print(json.dumps({"warning": "evaluation_product_not_executed", **row},
                             ensure_ascii=False), file=sys.stderr)
        return package

    def observation_plan(self, package):
        """The package's observation declaration with this run's choices applied.

        The task setup's ``agent.observations`` (``history``, ``sealed``) is
        read beside the ``observation`` section: it is the older spelling of
        the outer Agent's history choice and the run's sealed material.
        """
        from multivac_rsi.observation import load_package_declaration, resolve_plan
        legacy = dict((dict(thaw_json(self.task_setup_options or {})).get("agent") or {}).get("observations") or {})
        declared = load_package_declaration(self.package, package.host.manifest)
        return resolve_plan(declared, thaw_json(self.observation or {}), legacy=legacy,
                            sealed=list(legacy.get("sealed") or ()))

    def observation_preflight(self, package, spec=None):
        """``(plan, report)``: the resolved plan, and what the capability preflight checked.

        Raises :class:`multivac_rsi.observation.CapabilityRefusal` when a role cannot
        receive a channel the package requires, or its engine would send the
        model a request a declaration says it rejects.
        """
        from multivac_rsi.observation import OUTER_AGENT, outer_agent_binding, preflight
        if spec is None:
            spec = AgentProcessSpec.from_mapping(thaw_json(self.agent))
        plan = self.observation_plan(package)
        driver_models = dict(thaw_json((self.observation or {}).get("driver_models") or {}))
        bindings = {OUTER_AGENT: outer_agent_binding(spec, driver_models)}
        session = self.evaluated_session_binding(spec, driver_models)
        if session is not None:
            bindings[session.role] = session
        report = preflight(plan, bindings)
        return plan, report

    def evaluated_session_binding(self, spec, driver_models):
        """The ``inner_model`` binding an evaluation plugin declares for the sessions it runs.

        A plugin that runs evaluated sessions itself (a candidate harness solving
        task instances) says which engine and driver they use through a
        ``evaluated_session(options, agent_spec) -> (engine, driver[, transport[, environment]])``
        attribute (the transport, when given, selects the request bound the
        preflight consults; the environment is what configures the sessions'
        engine, which may remove its image tool)
        on its class; the plugin is resolved, not constructed. None when the run
        selects no such plugin.
        """
        from multivac_rsi.observation import evaluated_session_binding
        evaluation = (dict(thaw_json(self.task_setup_options or {})).get("evaluation") or {})
        name = evaluation.get("plugin") if isinstance(evaluation, Mapping) else None
        if not isinstance(name, str) or not name:
            return None
        from multivac_rsi.task_evaluation import resolve_task_evaluation
        try:
            entry, options = resolve_task_evaluation(name, evaluation.get("options") or {},
                                                     package_root=self.package)
        except (ValueError, LookupError):
            return None
        declared = getattr(entry.load(), "evaluated_session", None)
        if not callable(declared):
            return None
        engine, driver, *rest = declared(options, spec)
        return evaluated_session_binding(engine, driver, driver_models, *rest[:2])

    def _task_loop_defaults(self, package=None) -> dict:
        from multivac_rsi.algorithm_library import derive_task_loop_defaults
        task_opts = dict(thaw_json(getattr(self, "task_setup_options", {}) or {}))
        pkg = package
        pkg_path = getattr(self, "package", None)
        if pkg is None and pkg_path is not None:
            try:
                from multivac_rsi.task_package import load_task_package
                pkg = load_task_package(pkg_path)
            except Exception:
                pkg = None
        objects = getattr(getattr(pkg, "host", None), "improvement_objects", None)
        object_roots = {}
        if pkg is not None and objects:
            root = Path(pkg.root)
            for decl in objects:
                object_roots[decl.object_id] = root
        derived = derive_task_loop_defaults(
            task_opts, objects=objects, object_roots=object_roots or None
        )
        # Fallback for workspace.seed packages where the part lives in package:<seed> before launch.
        if "file" not in derived and pkg is not None and objects:
            mutable = [(d, p) for d in objects for p in d.parts if p.mutable]
            if len(mutable) == 1:
                decl, part = mutable[0]
                seed_rows = (task_opts.get("workspace") or {}).get("seed") or ()
                for row in seed_rows:
                    if isinstance(row, Mapping) and str(row.get("to") or "").strip("/") == str(part.location).strip("/"):
                        src_ref = str(row.get("from") or "")
                        if src_ref.startswith("package:"):
                            seeded = Path(pkg.root) / src_ref[len("package:"):]
                            if seeded.is_file():
                                derived["file"] = seeded.name
                            elif seeded.is_dir():
                                files = [p for p in seeded.rglob("*") if p.is_file()]
                                if len(files) == 1:
                                    derived["file"] = files[0].relative_to(seeded).as_posix()
        return derived

    def _compiled_loop(self, *, package=None):
        from multivac_rsi.algorithm_library import (
            get_algorithm,
            get_algorithm_library,
            materialize_loop_options,
            parse_library_selection,
        )
        from multivac_rsi.loop_structure import LoopStructure
        if not self.loop:
            return LoopStructure.all_free(), {}
        declared = dict(thaw_json(self.loop))
        for run_key in (
            "rounds", "driver", "reference_timeout_s", "gate_timeout_s",
            "deadline", "selection", "session_positions",
        ):
            declared.pop(run_key, None)
        library = declared.pop("library", None)
        algorithm = declared.pop("algorithm", None)
        algo_options = dict(declared.pop("algorithm_options", None) or {})
        explicit_defaults = dict(declared.pop("defaults", None) or {})
        inherit_flag = declared.pop("inherit_task_defaults", None)
        has_library = library is not None
        has_standalone_algorithm = (not has_library) and (algorithm is not None)
        inherit = inherit_flag if inherit_flag is not None else (has_library or has_standalone_algorithm)

        bridged_ops = {}
        extra_schemas = None
        if has_library:
            lib_spec, algo_name = parse_library_selection(library, algorithm)
            adapter = get_algorithm_library(
                lib_spec,
                selections=getattr(self, "algorithm_library_plugins", ()),
                package_root=getattr(self, "package", None),
            )
            overrides = dict(declared.get("positions") or {})
            compiled = adapter.compile_loop(
                algo_name,
                options=algo_options,
                position_overrides=overrides,
            )
            structure = compiled.structure
            if declared.get("note"):
                structure = LoopStructure(
                    operations=structure.operations,
                    available=structure.available,
                    note=str(declared["note"]),
                    agent_positions=structure.agent_positions,
                    unoccupied=structure.unoccupied,
                )
            bridged_ops = dict(compiled.operations)
            extra_schemas = adapter.capabilities().operation_schemas
        elif has_standalone_algorithm:
            algo_adapter = get_algorithm(
                algorithm,
                selections=getattr(self, "algorithm_plugins", ()),
                package_root=getattr(self, "package", None),
            )
            overrides = dict(declared.get("positions") or {})
            compiled = algo_adapter.compile_loop(
                options=algo_options,
                position_overrides=overrides,
            )
            structure = compiled.structure
            if declared.get("note"):
                structure = LoopStructure(
                    operations=structure.operations,
                    available=structure.available,
                    note=str(declared["note"]),
                    agent_positions=structure.agent_positions,
                    unoccupied=structure.unoccupied,
                )
            bridged_ops = dict(compiled.operations)
            extra_schemas = algo_adapter.capabilities().operation_schemas
        else:
            structure = LoopStructure.from_dict(declared)

        if inherit or explicit_defaults:
            task_defaults = self._task_loop_defaults(package=package) if inherit else {}
            structure = materialize_loop_options(
                structure,
                explicit_defaults=explicit_defaults,
                task_defaults=task_defaults,
                extra_schemas=extra_schemas,
            )
        return structure, bridged_ops

    def loop_structure(self, *, package=None):
        """The configured loop, or the all-free one, which is agent-driven."""
        structure, _ = self._compiled_loop(package=package)
        return structure

    def compiled_library_operations(self) -> dict:
        """Pre-resolved callables bound by the configured algorithm library or standalone algorithm, if any."""
        if not self.loop or ("library" not in self.loop and "algorithm" not in self.loop):
            return {}
        _, bridged = self._compiled_loop()
        return dict(bridged)

    def loop_session_positions(self) -> dict:
        """Mixed-mode options as declared (``timeout_s``, ``max_turns``), or {}."""
        if not self.loop:
            return {}
        return dict(thaw_json(self.loop.get("session_positions") or {}))

    def loop_hosts_agent_positions(self) -> bool:
        """True when a declared loop has a step the Agent performs: mixed mode.

        Only a declared ``loop`` qualifies. A configuration without one is the
        undivided loop (``LoopStructure.all_free``) and keeps today's path.
        """
        if not self.loop:
            return False
        from multivac_rsi.loop_session import hosts_agent_positions
        return hosts_agent_positions(self.loop_structure())

    def loop_rounds(self) -> int | None:
        """How many laps the configured loop runs, or None for ``"until_stop"``.

        One unless the loop says more. ``None`` is the declared
        :data:`LOOP_UNTIL_STOP`: the count belongs to the run's stop policy, so
        the host asks it before each lap instead of counting. An unset ``rounds``
        is still 1, so ``None`` cannot be read as "nothing was said".
        """
        if not self.loop:
            return 1
        rounds = self.loop.get("rounds", 1) or 1
        return None if rounds == LOOP_UNTIL_STOP else int(rounds)

    def loop_selection(self) -> dict:
        """Who chooses the final candidate, as a declaration rather than a default.

        The declaration verbatim, or an **empty mapping** when the loop
        declared none. The forms are an operation (a plugin chooses -- and the
        host, not the operation, makes the irreversible call),
        ``{"performer": "agent"}`` (the Agent calls ``eval.request_final`` in
        the session that follows the laps, which is what every run does today)
        and ``{"nobody": "<reason>"}`` (no one chooses, and why).

        This used to answer ``{"performer": "agent"}`` for an absence, which
        put a positive claim where nothing had been said: ``perform_selection``
        then journalled it as ``loop_selection_declared``, so the record
        asserted that a run had chosen to let the Agent choose when it had
        merely omitted the key. Who selects is now read from the declaration or
        from nowhere; what an *undeclared* selection does is the host's to say,
        and it says so as ``loop_selection_undeclared``.
        """
        if not self.loop:
            return {}
        return dict(thaw_json(self.loop.get("selection") or {}))

    def loop_reference_timeout_s(self) -> float:
        """How long the loop waits for the gate's configured reference.

        The default is an hour, because a reference evaluation is a full scoring
        run of the unmodified program -- epfl6's is a solver over four shards at
        a 600s per-instance limit -- and a deadline shorter than the measurement
        turns a slow reference into a stopped lap.
        """
        if not self.loop:
            return 3600.0
        return float(self.loop.get("reference_timeout_s", 3600.0) or 3600.0)

    def loop_gate_timeout_s(self) -> float:
        """How long the loop waits for one gate evaluation of a candidate.

        This used to be the same number as the reference's, under the
        reference's name: one key called "reference evaluation timeout" bounded
        both the single reference measurement at the start and *every* gate
        evaluation after it, and a gate that overran it stopped the lap and so
        ended the loop. The two are not the same measurement -- a reference
        scores the unmodified program once, a gate scores each candidate -- and
        a task where one is slow is not a task where the other is.

        Declared as ``loop.gate_timeout_s``, and when it is not declared the
        reference's number is used, which is exactly what every run so far got.

        Admitted by the loader at the three sites every key under ``loop``
        needs: popped and validated in :meth:`load`, carried into ``loop``
        there, and popped again in :meth:`loop_structure` before the structure
        is parsed -- ``parse_declared_loop`` refuses anything it does not read
        ("loop structure declares what nothing reads").
        """
        if not self.loop:
            return self.loop_reference_timeout_s()
        declared = self.loop.get("gate_timeout_s")
        if type(declared) in (int, float) and declared > 0:
            return float(declared)
        return self.loop_reference_timeout_s()

    def loop_deadline_reserve_s(self) -> float | None:
        """The wall budget the loop keeps back, or ``None`` for no deadline.

        ``None`` is every run before this: nothing in the loop consulted the
        remaining wall budget, so a run could not be told to spend at most so
        much and then hand over what it had measured. A number arms the
        deadline, and the loop compares it against
        ``Budget.remaining().wall_s`` at a round boundary -- never
        mid-operation, because a half-finished operation has nothing to hand
        over and killing one mid-flight loses work the run already paid for.

        It is a *reserve*, not an elapsed time, because the hand-over is not
        free: the fixed final protocol still has to measure the designated
        candidate on the held-out split, and a loop that ran until the budget
        was gone would designate a candidate it cannot score.
        """
        if not self.loop:
            return None
        declared = self.loop.get("deadline")
        if not declared:
            return None
        return float(dict(thaw_json(declared))["remaining_wall_s"])

    def loop_driver(self) -> dict:
        """The driver the loop's own operations call, inheriting ``agent.driver`` when omitted."""
        if not self.loop:
            return {}
        declared = dict(thaw_json(self.loop.get("driver", {})) or {})
        if declared:
            return declared
        return dict(thaw_json((getattr(self, "agent", None) or {}).get("driver", {})) or {})

    def _launch_factories(self):
        factories = {}
        for label, group, name, options in (
            ("task_setup", "multivac_rsi.task_setups", self.task_setup, self.task_setup_options),
            ("driver_service", "multivac_rsi.driver_services", self.driver_service.get("plugin"), self.driver_service.get("options", {})),
        ):
            if name:
                entry, = _selected_entries(group, (name,), self.package)
                factories[label] = _load_configured_factory(entry, options, label)
        return factories

    def check_plugins(self, findings: dict | None = None, *, lower_depth: int = 0,
                      served_from_above=None):
        """Opt-in imports validate task/service arguments; no services, hooks or leases.

        Also runs :meth:`evaluation_capability_preflight`; what it checked is put
        in ``findings["evaluation_capabilities"]`` when a dict is passed.

        For a layered run this then checks the run *below* it the same way
        (:meth:`_check_lower_run`), and ``findings["layers"]`` says what each
        layer is. ``lower_depth`` is how many layers above this configuration
        the caller started at; it is not for callers to set.

        ``served_from_above`` is what a layer above has undertaken to serve for
        this run (:meth:`served_models`), or None when this run serves itself.
        It is a property of *this* run -- being handed a service is the same
        fact at every depth -- and it is passed one hop at a time rather than
        walked from the top, so the layer in the middle of a three-layer stack
        reaches the same judgement about the run below it that the top reached
        about it. It is not for callers to set either.
        """
        with self._device_scope():
            package = self.check(as_lower_run=lower_depth > 0)
            factories = self._launch_factories()
            setup = self._checked_task_setup(factories)
            capability = self.evaluation_capability_preflight(package, factories, setup=setup)
            if findings is not None and capability is not None:
                findings["evaluation_capabilities"] = capability
            plugin = getattr(setup, "_plugin", None) if setup is not None else None
            notes_fn = getattr(plugin, "preflight_notes", None) if plugin is not None else None
            if callable(notes_fn):
                notes = notes_fn()
                if notes is not None:
                    if not isinstance(notes, Mapping):
                        raise TypeError(
                            f"evaluation plugin {type(plugin).__name__}.preflight_notes() must return a Mapping or None, "
                            f"got {type(notes).__name__}"
                        )
                    if findings is not None and notes:
                        findings["evaluation_notes"] = dict(notes)
            readiness = self.launch_readiness(package, factories, setup=setup)
            if findings is not None:
                findings["launch_readiness"] = readiness
        self._check_lower_run(findings, lower_depth=lower_depth, served_from_above=served_from_above)
        return package

    @property
    def follows_driver_selection(self) -> bool:
        """Whether this run's managed Driver reloads to follow the best scored adapter."""
        return bool(self.driver_service.get("follows_selection"))

    @property
    def shares_driver_service(self) -> bool:
        """Whether the runs below this one may use the service this run holds.

        A declaration any run may make, at any depth: it is made on the
        configuration that holds the service, because the key lives inside its
        own ``driver_service`` block, and a run that holds no service has no
        block to put it in. Whether a run *is* holding one is a fact about the
        run, not about its depth (:meth:`served_models`), so nothing here asks
        which layer this is.
        """
        return bool(self.driver_service.get("shared_with_lower_layers"))

    def served_models(self) -> frozenset:
        """What this run will serve, over every generation it runs.

        One function, at any depth, over a run's own configuration: a layer is
        the same loop with another loop above one of its nodes, so "what will
        this layer serve" cannot be a rule about parents and children without
        making the abstraction depend on where a run happens to sit. A stack
        may share one service exactly when the union of this set over the
        holder and every run below it is a single element that is not
        :data:`SERVES_OWN_PRODUCT`.

        An element is a :func:`~multivac_rsi.driver_services.contract.served_model_descriptor`
        of the options this run's service is declared with -- already expanded
        by the loader, which is the point: ``{self_base}`` and ``{self_adapter}``
        are bound to the resolved generation in :meth:`load` (``expand`` folds
        in ``self_iteration.placeholders``), so both sides of a comparison are
        read through the same loader and the same expansion rather than one
        expanded and one raw. A run with no service of its own declares nothing
        about what is served and the set is empty.

        :data:`SERVES_OWN_PRODUCT` is added when this run promotes its own
        model into what it serves -- ``self_iteration`` with more than one
        generation whose subject is the driver weights. From its second
        generation such a run serves what it trained, which no other run's
        configuration can name; a chain that promotes its *harness* instead
        leaves the served model alone (``self_iteration.SUBJECTS`` says which
        part promotion replaces) and shares like any other run.
        """
        if not self.driver_service:
            return frozenset()
        from multivac_rsi.driver_services.contract import served_model_descriptor
        served = {served_model_descriptor(thaw_json(self.driver_service).get("options") or {})}
        section = self.self_iteration.get("section") if self.self_iteration else None
        if section is not None and section.get("generations", 1) > 1:
            from multivac_rsi.self_iteration import SUBJECTS
            if SUBJECTS.get(section.get("subject")) == "model":
                served.add(SERVES_OWN_PRODUCT)
        return frozenset(served)

    def _service_for_lower_runs(self, served_from_above):
        """What the run below this one will be served, or None if it serves itself.

        Three ways a run has a service to pass down and one answer for all of
        them: it holds one and says the runs below may use it; its own
        configuration says one is held for it (``served_driver``), which is
        what a run that is *running* reads, because by then the block is in its
        document; or it was handed one as this argument, which is what a
        *check* has, where nothing has started and no document says so yet.

        The last two are one fact read from the two places it can be read, and
        they have to agree. A formula with two input sources is where "the same
        path at any depth" breaks first, so the agreement is pinned rather than
        assumed: ``tests/test_served_driver_lifecycle.py`` asserts that what a
        check computes for the run two layers down equals what that layer
        computes from its own document. Nothing here is a special case for the
        top.
        """
        if self.shares_driver_service and self.driver_service:
            return self.served_models()
        if self.served_driver:
            from multivac_rsi.driver_services.contract import served_model_descriptor
            return frozenset({served_model_descriptor(dict(thaw_json(self.served_driver).get("declared")
                                                           or {}))})
        return served_from_above

    @staticmethod
    def _check_shared_service(offers: frozenset, lower, *, name: str,
                              holder_follows_selection: bool = False) -> None:
        """Refuse a run below a shared service that is not served what it asks for.

        One hop, and both sides through the same loader. The measured shape is
        why this exists at all: accept05's two layers both declare ``model:
        qwen3-8-27b-driver`` over ``chat_completions``, so comparing the driver
        alone accepts them -- while the upper service serves the plain base and
        the lower the self-iteration candidate it is there to train. Sharing
        would quietly take the trained adapter away from the run whose whole
        purpose is to produce it.

        A refusal names the options that differ and never their values: they
        are absolute weight paths on the holder's side, and this message
        reaches a launch summary and retained evidence. An operator reading
        "base_revision" against two configurations they already have loses
        nothing; a reader of the evidence gains nothing from the path.
        """
        from multivac_rsi.driver_services.contract import descriptor_difference
        theirs = lower.served_models()
        if SERVES_OWN_PRODUCT in theirs:
            section = lower.self_iteration["section"]
            raise ValueError(
                "%s cannot be served by the service held for it: it promotes its own %s over %d"
                " generations, so from its second generation it serves what it just trained -- which"
                " the service held for it cannot be serving. Give it its own driver_service, or leave"
                " driver_service.shared_with_lower_layers off above it"
                % (name, section.get("subject"), section.get("generations")))
        if SERVES_OWN_PRODUCT in offers:
            raise ValueError(
                "the run that holds the model service promotes its own model over its generations, so"
                " what it serves changes under %s: it cannot serve another run. Leave"
                " driver_service.shared_with_lower_layers off, or share from a run that serves one model"
                % name)
        if not holder_follows_selection and getattr(lower, "follows_driver_selection", False):
            raise ValueError(
                "%s cannot be served by the service held for it: it asks for driver_service.follows_selection"
                " while the shared service held above it does not follow selection. Enable follows_selection on"
                " the holder or leave driver_service.shared_with_lower_layers off above it" % name)
        if not offers or not theirs:
            # A run that declares no service of its own declares nothing about
            # what is served to it; there is nothing to compare, and the agent
            # driver comparison below is what still has to hold.
            return
        differs = descriptor_difference(sorted(offers)[0], sorted(theirs)[0])
        if differs:
            raise ValueError(
                "%s cannot be served by the service held for it: the two are declared to serve"
                " different models, in %s. Declare the same model in both, or leave"
                " driver_service.shared_with_lower_layers off above it so each run holds its own"
                " service. The values are weight paths and revisions and are deliberately not"
                " repeated here" % (name, ", ".join(differs)))

    @staticmethod
    def _check_shared_service_driver(own: Mapping, below: Mapping, *, name: str) -> None:
        """Refuse a run that asks its Driver for something the shared endpoint is not.

        The endpoint answers for one model name over one protocol, so these two
        have to agree for the same reason the weights do. Key names only, as
        above.
        """
        differs = [key for key in ("model", "api_protocol") if (below or {}).get(key) != (own or {}).get(key)]
        if differs:
            raise ValueError(
                "%s cannot be served by the service held for it: its agent.driver asks for a different"
                " %s than the run holding the service declares. Declare the same values in both, or"
                " leave driver_service.shared_with_lower_layers off above it"
                % (name, ", ".join(differs)))

    def _check_lower_run(self, findings: dict | None = None, *, lower_depth: int = 0,
                         served_from_above=None) -> None:
        """Check the run below a layer the way this run has just been checked.

        ``check()`` resolves the lower run already, but only to refuse two
        harness settings it can read off it (``_check_layer_lower_runs``):
        a terminal it cannot open, a native checkpoint it cannot export.
        Everything else about it -- its task package, its evaluation plugin and
        options, the environment its plugins declare, whether anything in it
        produces the candidate kind its evaluation scores, whether its leases
        fit its own ceilings -- was first read when the layer launched it, ten
        minutes into a run. Measured on the four TASR26 acceptance
        configurations: the top-level check reports ``candidate_production:
        not-checked`` while the same check run on the resolved lower run
        reports it checked.

        So the lower run gets this method, not a subset of it, and a refusal is
        re-raised with the layer's own prefix -- the wording
        ``_check_layer_lower_runs`` already uses, so one shape of message
        covers both. The lower run is resolved by the plugin's own
        ``lower_run_preview``/``lower_run_overlay``, and loaded from the file
        ``base_config`` names so that paths inside it resolve against its own
        directory, as they do when the layer launches it.

        A lower run named inline cannot be loaded as a configuration (there is
        no directory for its relative paths), so it keeps the two refusals and
        the receipt says ``resolved only``. Every layered configuration in this
        repository names its lower run by path.
        """
        options = dict(thaw_json(self.task_setup_options or {}))
        evaluation = options.get("evaluation") if isinstance(options.get("evaluation"), Mapping) else None
        if not evaluation or evaluation.get("plugin") != "layer":
            return
        settings = dict(evaluation.get("options") or {})
        if settings.get("base_config") is None:
            return
        if lower_depth >= LOWER_RUN_DEPTH:
            raise ValueError("a layer's lower run is itself layered more than %d configurations deep; "
                             "a base_config that leads back to itself reads like this"
                             % LOWER_RUN_DEPTH)
        from multivac_rsi.task_evaluations.layer import (lower_agent_harness, lower_run_overlay,
                                                        lower_run_preview)
        lower = lower_run_preview(settings.get("base_config"), settings.get("base_patch"))
        # What this run will serve for the one below it, whether it holds the
        # service itself or was handed one: the same question at every depth.
        serves = self._service_for_lower_runs(served_from_above)
        name = "the run below this layer (L%d)" % (lower_depth + 2)
        receipt = _layer_receipt(self, settings, lower, served_from_above=served_from_above,
                                 serves_lower=serves is not None)
        if findings is not None:
            findings["layers"] = receipt
        base = settings.get("base_config")
        # Two loads of the same document through the same loader, never two
        # loaders: one is the configuration as its author wrote it, which is
        # what "what does it ask to be served" is a question about, and one is
        # the configuration as this layer will start it, with the service block
        # taken out, which is what the rest of the check must see so that it
        # does not count a deployment lease the run never takes.
        if isinstance(base, str):
            overlay = lower_run_overlay(settings.get("base_patch"))
            declared = RunConfig.load(base, overlay=overlay)
        else:
            # The shape a controller is actually given. Every layered
            # configuration in this repository names its lower run by path, and
            # the launcher *binds that run inline* before the controller sees
            # it (``launch_example.derive_launch``: "A ``child_config`` is bound
            # the same way, inline"), so by the time this runs ``base_config``
            # is a mapping. A check written for the path alone would have been
            # idle on every launch while reading as though it covered them --
            # measured: val_tasr26_double_dsh with a lower harness of
            # ``no-such-engine`` still passed, and said ``resolved only``.
            #
            # A bound configuration carries absolute paths, so it can be loaded
            # from anywhere; one that does not is left at the two refusals
            # rather than loaded against a directory that is not its own, since
            # a path resolved against the wrong directory refuses for a reason
            # that is not there.
            declared, unresolved = load_resolved_lower(lower)
            if declared is None:
                receipt["lower"]["checked"] = "resolved only: " + ", ".join(unresolved) + " is relative"
                return
        config = declared
        if serves is not None:
            # Refused before the shape is modelled, not after: the model below
            # is of a run whose service block has been taken out, and building
            # it first would read a stack that is not allowed to exist.
            self._check_shared_service(serves, declared, name=name,
                                       holder_follows_selection=self.follows_driver_selection)
            self._check_shared_service_driver(dict(thaw_json(self.agent)).get("driver") or {},
                                              dict(declared.agent or {}).get("driver") or {}, name=name)
            # Past those two, the offer is one descriptor and not the holder's
            # own promoted model, so it names one served model.
            offer = served_driver_overlay(served_driver_block(served_from_descriptor(sorted(serves)[0])))
            if isinstance(base, str):
                config = RunConfig.load(base, overlay=[*overlay, *offer])
            else:
                from multivac_rsi.child_runs import apply_overlays
                config = load_resolved_lower(apply_overlays(lower, offer))[0]
        lower_findings: dict[str, object] = {}
        try:
            # Whether the layer can find the harness it edits was asked only
            # when the layer bound its lower run, ten minutes into a launch. A
            # lower run that iterates on itself passed this check and was
            # refused there, for a field it is not allowed to carry.
            #
            # Asked here of a self-iteration lower run only. A plain one that
            # names no harness is still refused at bind and not here: 27 shipped
            # layered configurations and six tests name their lower run without
            # one, so asking it of them is a change of its own -- worth making,
            # and not inside this fix.
            if (len(settings.get("layers") or []) == 1 and not _is_layered(lower)
                    and config.self_iteration):
                lower_agent_harness(config)
            config.check_plugins(lower_findings, lower_depth=lower_depth + 1, served_from_above=serves)
        except Exception as error:
            # One prefix for every refusal, the wording ``_check_layer_lower_runs``
            # already uses, so a reader never has to work out which layer a
            # message is about. ``LaunchRefusal`` is itself a ``ValueError``, so
            # nothing that catches one loses it.
            raise ValueError("the layer's lower run: " + str(error)) from None
        receipt["lower"]["checked"] = "check_plugins"
        if "evaluation_notes" in lower_findings:
            receipt["lower"]["evaluation_notes"] = lower_findings["evaluation_notes"]
        if "layers" in lower_findings:
            receipt["lower"]["layers"] = lower_findings["layers"]

    def _checked_task_setup(self, factories):
        """The configured task setup, built for the static check, or None.

        Only a setup that offers ``evaluation_capability_check`` (the
        configured task setup) is built: building one validates its options
        and loads its evaluation plugin, and takes nothing.
        """
        if not self.task_setup:
            return None
        factory = factories["task_setup"]
        if not callable(getattr(factory, "evaluation_capability_check", None)):
            return None
        setup = factory(**thaw_json(self.task_setup_options))
        bind_package_root = getattr(setup, "bind_package_root", None)
        if bind_package_root is not None:
            bind_package_root(self.package)
        return setup

    def _service_paths_not_checked(self, agentless: bool) -> dict | None:
        """Why this run's managed-Driver paths were not checked, or None when they are.

        Three reasons, and they are not interchangeable, which is why this is a
        method and not a bare absent key: a missing key reads exactly like a
        check that passed. A path still naming something nobody fills in kills
        the service as it starts, holding a card while it does, so where there
        *is* a service to start the paths are checked before anything is
        leased.

        ``served_driver``: the service this run uses is held for it by a layer
        above, which is where its paths are checked and where its card is
        counted. "This run configures no managed Driver" is true of it too, and
        is the wrong true thing to say -- it reads as "there was nothing here".

        No service at all: nothing to check. Agentless (a stack host, a
        score-only evaluation): no Agent session, so no managed Driver is ever
        started, nothing holds a card, and the reason for the check is absent
        with it.

        The question is what this run does, never where it sits in a stack, so
        one answer serves any layer.
        """
        if self.served_driver:
            return {"checked": False,
                    "reason": "the model service this run uses is held for it by a layer above it,"
                              " which is where its paths are checked and its card is counted"}
        if not self.driver_service:
            return {"checked": False, "reason": "this run configures no managed Driver"}
        if agentless:
            return {"checked": False, "reason": "an agentless run starts no managed Driver"}
        return None

    def launch_readiness(self, package, factories=None, *, setup=None, environ=None) -> dict:
        """What must hold for this run to finish, checked before anything is leased.

        * every environment variable a plugin declares it reads
          (``required_environment()``) and the Agent Driver's key variable
          are present and non-empty in the controller's environment;
        * a run that trains produces a candidate kind its evaluation scores,
          and a run that does not train can produce what its evaluation
          scores some other way;
        * the leases the configuration itself declares -- the Agent session's,
          a training job's, and the ones the evaluation plugin takes to score
          a candidate, once per evaluation it runs at once -- fit the run's GPU
          ceilings and its ``max_concurrent_leases`` at the same time.

        Then it adds up the worst case, everything the configuration may hold
        at once (``worst_case``), and *warns* past a ceiling
        (``warnings``); that never refuses.

        Refuses with :class:`multivac_rsi.launch_readiness.LaunchRefusal`, whose
        message names variables, plugins, leases and numbers only.
        """
        from multivac_rsi import launch_readiness as readiness
        environ = os.environ if environ is None else environ
        out = {}
        spec = AgentProcessSpec.from_mapping(thaw_json(self.agent))
        plugin = getattr(setup, "_plugin", None) if setup is not None else None
        evaluation = (dict(getattr(setup, "evaluation_config", {}) or {}).get("plugin")
                      if setup is not None else None)
        evaluation_label = "evaluation plugin %r" % evaluation
        # Every plugin kind this run selects declares the same way. The
        # evaluation plugin and the task setup are built for the check; the
        # driver service is deliberately not constructed before launch, so its
        # provider is the class and its hook has to be a classmethod.
        providers = [(evaluation_label, plugin)] if plugin is not None else []
        if setup is not None or factories and factories.get("task_setup") is not None:
            providers.append(("task setup %r" % self.task_setup,
                              setup if setup is not None else factories["task_setup"]))
        if self.driver_service and factories and factories.get("driver_service") is not None:
            providers.append(("driver service %r" % self.driver_service.get("plugin"),
                              factories["driver_service"]))
        required = readiness.declared_environment(providers)
        if spec.driver.api_key_env:
            required.setdefault(spec.driver.api_key_env, []).append("agent.driver api_key_env")
        from multivac_rsi.failure_text import declare_secret_names
        declare_secret_names(required)
        training_adapters = self._training_adapters() if self.training else {}
        # Every check runs, and every refusal is reported together: an operator
        # who fixes the first should not meet the second on the next launch.
        refusals = []

        def run(key, check):
            try:
                out[key] = check()
            except readiness.LaunchRefusal as refusal:
                refusals.append(refusal.public_message)

        # Only the evaluation plugin's leases are read here: the managed
        # Driver's GPU is already counted from its own configuration, and
        # counting a declaration of it too would count it twice.
        plugin_leases = readiness.declared_gpu_leases([(evaluation_label, plugin)] if plugin is not None else [])
        parallel = readiness.declared_parallel_evaluations(evaluation_label, plugin)
        # A stack host / score-only evaluation runs with no Agent: no session,
        # so neither the Agent's worker lease nor a managed Driver is held.
        agentless = getattr(plugin, "agentless", False) is True
        # A path still naming something nobody fills in kills the service as it
        # starts, holding a card while it does -- so it is refused here, before
        # anything is leased. An agentless run starts no Agent session and so no
        # managed Driver (``_lease_demand``): nothing starts, nothing holds a
        # card, and the reason for the refusal is absent, so the refusal is too.
        # The question is what this run does, not where it sits in a stack, so
        # one judgement serves any layer. The skip is recorded rather than left
        # out, because a missing key reads exactly like a check that passed.
        skipped = self._service_paths_not_checked(agentless)
        if skipped is not None:
            out["driver_service_paths"] = skipped
        else:
            run("driver_service_paths",
                lambda: _check_service_paths_resolved(self.driver_service["options"]))
        run("environment", lambda: readiness.check_environment(required, environ, providers=providers))
        # Where an image that was never pushed can be, before anything is
        # built or leased (``multivac_rsi.image_assembly``).
        run("framework_images", lambda: _framework_image_readiness(self, factories, environ, providers))
        gate_kind = None
        # Why these two items were skipped belongs in the report, not nowhere: the
        # report is all that survives the check (the staging directory goes with
        # it), and a missing key read exactly like a check that passed.
        skipped = ("the task setup was not built for this check, so nothing declares a gate target"
                   if setup is None else
                   "this task setup declares no gate_target"
                   if not callable(getattr(setup, "gate_target", None)) else
                   "the evaluation plugin is selection-free"
                   if getattr(plugin, "selection_free", False) is True else None)
        if skipped is not None:
            out["training_handoff"] = {"checked": False, "reason": skipped}
            out["candidate_production"] = {"checked": False, "reason": skipped}
        else:
            gate_kind = setup.gate_target(package, prepared=False).get("candidate_kind")
            produced = {name: adapter.capabilities().candidate_kinds
                        for name, adapter in training_adapters.items()}
            if training_adapters:
                run("training_handoff", lambda: readiness.check_training_handoff(
                    gate_kind, produced, str(evaluation)))
            else:
                out["training_handoff"] = {"checked": False,
                                           "reason": "this run configures no training service"}
            run("candidate_production", lambda: readiness.check_candidate_production(
                gate_kind, produced, str(evaluation),
                producer=readiness.declared_candidate_producer(evaluation_label, plugin),
                plugin_leases=plugin_leases, agent_gpu_roles=_agent_gpu_roles(package, setup)))
        # The Agent's own override of /max_length is checked again where it is
        # applied (multivac_rsi.training.prepare_training_request), because that
        # path does not come through here.
        run("training_sequence_length", lambda: self._check_training_sequence_length(setup))
        run("gpu", lambda: self._gpu_demand(package, training_adapters, factories or {},
                                            plugin_leases=plugin_leases, parallel=parallel,
                                            agentless=agentless))
        run("leases", lambda: self._lease_demand(package, training_adapters, factories or {},
                                                 plugin_leases=plugin_leases, parallel=parallel,
                                                 agentless=agentless))
        if refusals:
            raise readiness.LaunchRefusal(" | ".join(refusals))
        # Where the package's ceilings were exempted, the two findings that read
        # the budget say so. A reason beside a finding, not instead of one: the
        # check did run, and what it ran against is the part that was missing.
        exempted = self._exempted_budget_refusal(package)
        if exempted:
            for key in ("gpu", "leases"):
                if isinstance(out.get(key), Mapping):
                    out[key] = {**dict(out[key]), "package_ceilings_not_applied": exempted}
        worst = self._worst_case(package, training_adapters, factories or {}, plugin_leases=plugin_leases,
                                 parallel=parallel, agentless=agentless,
                                 agent_gpu_roles=() if agentless else _agent_gpu_roles(package, setup))
        out["worst_case"] = worst
        if worst.get("warnings"):
            out["warnings"] = list(worst["warnings"])
        return out

    def _worst_case(self, package, training_adapters, factories, *, plugin_leases=(), parallel=1,
                    agentless=False, agent_gpu_roles=()):
        """:func:`multivac_rsi.launch_readiness.worst_case_demand` over this configuration's own leases.

        Training and inference run up to their ``max_parallel`` jobs at once
        (one ``OperationJobs`` pool each), each of the largest lease a
        configured library takes. An agentless run starts no Agent session and
        binds no training, inference or Driver, so only its evaluations count.
        """
        from multivac_rsi import launch_readiness as readiness
        budget, _ceilings = self._effective_budget(package)
        if agentless:
            return readiness.worst_case_demand(budget, evaluation=plugin_leases, parallel=parallel)
        groups = []
        if training_adapters:
            groups.append({"label": "training leases (training.max_parallel)",
                           "count": int(dict(thaw_json(self.training)).get("max_parallel", 1)),
                           "gpu": max(int(adapter.lease.gpu) for adapter in training_adapters.values()),
                           "role": "train"})
        if self.inference:
            inference = thaw_json(self.inference)
            gpus = [int(dict(item.get("lease") or {}).get("gpu") or 0)
                    for item in (inference.get("adapter_config"),
                                 *(alt.get("adapter_config") for alt in inference.get("alternative_adapters", ())))
                    if isinstance(item, Mapping)]
            if gpus:
                groups.append({"label": "inference leases (inference.max_parallel)",
                               "count": int(inference.get("max_parallel", 1)), "gpu": max(gpus), "role": "infer"})
        return readiness.worst_case_demand(budget, held=self._session_leases(factories), groups=groups,
                                           evaluation=plugin_leases, parallel=parallel,
                                           agent_gpu_roles=agent_gpu_roles,
                                           # As in _gpu_demand: the deploy handover is keyed by
                                           # the rsi_id only a self-iteration run sets.
                                           rsi_identity=bool(self.self_iteration))

    def _evaluation_options(self, setup):
        options = self._evaluation_declaration(setup).get("options")
        return options if isinstance(options, Mapping) else {}

    def _evaluation_declaration(self, setup):
        """The whole evaluation declaration: the plugin's options and the
        platform's own fields beside them, ``training_sequence_bound`` among
        them."""
        return dict(getattr(setup, "evaluation_config", {}) or {}) if setup is not None else {}

    #: Why a run has no bound to check. Both are legitimate and they are not
    #: the same thing, so neither is reported as a bare ``{}``.
    UNREADABLE_LENGTH = ("no training recipe whose sequence length the platform reads"
                         " -- every adapter that declares a length filter")
    UNRESOLVED_EVALUATION = ("the evaluation declaration is not resolved here, so whether this run"
                             " declares the bound cannot be read; the controller path checks it"
                             " against the setup it builds")

    def _bound_unavailable(self, setup):
        """Why the bound cannot be resolved here, or None when it can.

        ``setup is None`` means the caller has not built one -- a check that
        runs before the setup exists. The configuration may declare the bound
        perfectly well; nothing here can see it. Refusing on that would be
        deciding on the configuration's behalf from the one place that cannot
        read it, which is how this branch's own guard turned into a false
        refusal on a configuration that does declare the bound.
        """
        if not self.training or not self._lengths_the_platform_reads():
            return self.UNREADABLE_LENGTH
        if not self._evaluation_declaration(setup):
            return self.UNRESOLVED_EVALUATION
        return None

    def training_sequence_bound(self, setup):
        """What one training sample has to hold, or None.

        None when this run trains through no adapter whose sequence length the
        platform can read -- which is every adapter that declares a length
        filter. For the others the length lives under a key in
        that library's own vocabulary (e.g. ``cutoff_len``), which
        ``docs/DELIVERY_STATE.md`` records as the adapter's obligation rather
        than something the platform guesses at. Stated scope, not a skip.

        None also when the run declines the bound in writing. That is read
        here and not only in the launch check, because this method's value is
        the argument the two bind sites below hand to
        ``bind_configured_training`` and nothing wraps those calls: while only
        ``launch_readiness`` read the decline, a declining run whose evaluation
        states no bound passed ``--check-only`` and then raised at startup, in
        the argument expression itself. ``check_examples`` runs only
        ``launch_readiness``, so no sweep of the committed configurations could
        have shown it.
        """
        from multivac_rsi.training import evaluation_training_bound
        from multivac_rsi.training_launch import parse_sequence_length_floor

        if self._bound_unavailable(setup) is not None:
            return None
        if parse_sequence_length_floor(thaw_json(self.training)) is not None:
            return None
        return evaluation_training_bound(self._evaluation_declaration(setup), plugin=getattr(setup, "_plugin", None), package_root=self.package)

    def _lengths_the_platform_reads(self, problems=None):
        """Every permitted training recipe whose sequence length is readable here.

        ``problems`` collects ``{where: why}`` for a recipe the adapter refuses
        outright -- a recipe naming ``max_length`` but no
        ``max_dropped_fraction``, say. Those used to be swallowed and left out
        of the result, so the launch report carried nothing about that
        configuration and the run went on to lease; the refusal arrived at the
        Agent's first ``train.submit``, after the GPUs were held. The adapter's
        own check does report it, but only then.

        Recorded rather than raised, because this method's value is also read
        where a raise would crash a bind site -- the shape of F1.
        """
        out = {}
        for name, adapter in (self._training_adapters() if self.training else {}).items():
            declare = getattr(adapter, "_length_filter", None)
            if declare is None:
                continue
            for where, recipe in self._training_recipes(name):
                try:
                    declared = declare(recipe)
                except Exception as error:
                    if problems is not None:
                        problems[where] = str(error)
                    continue
                if declared and isinstance(declared, Mapping) and "max_length" in declared:
                    out[where] = int(declared["max_length"])
        return out

    def _training_recipes(self, adapter_name):
        """``(where, recipe)`` for every path through one named adapter."""
        body = thaw_json(self.training) if self.training else {}
        default = body.get("adapter_config") or {}
        base = body.get("recipe") or {}
        out = []
        if default.get("adapter") == adapter_name:
            out.append(("training.recipe", base))
        for index, entry in enumerate(body.get("alternative_adapters") or []):
            if not isinstance(entry, Mapping):
                continue
            configured = entry.get("adapter_config") if "adapter_config" in entry else entry
            if not isinstance(configured, Mapping) or configured.get("adapter") != adapter_name:
                continue
            recipe = entry.get("recipe")
            out.append(("training.alternative_adapters[%d].recipe" % index,
                        recipe if isinstance(recipe, Mapping) else base))
        return out

    def _check_training_sequence_length(self, setup):
        """Every readable training length covers what the evaluation allows."""
        from multivac_rsi.training import TrainingInputError, check_training_sequence_length

        problems = {}
        lengths = self._lengths_the_platform_reads(problems)
        if problems:
            # Before anything is leased, and naming the path: a recipe the
            # training library will not accept cannot become the Agent's
            # problem at its first submission.
            from multivac_rsi import launch_readiness as readiness
            raise readiness.LaunchRefusal("; ".join(
                "%s: %s" % (where, why) for where, why in sorted(problems.items())))
        unavailable = self._bound_unavailable(setup)
        if unavailable is not None:
            # Not a bare {}: "nothing to check" and "checked, nothing wrong"
            # read alike in a report and are different facts, which is what
            # launch_readiness.item_status exists to separate.
            return {"checked": False, "reason": unavailable,
                    **({"declared": lengths} if lengths else {})}
        from multivac_rsi.training_launch import parse_sequence_length_floor

        declined = parse_sequence_length_floor(thaw_json(self.training) if self.training else {})
        if declined is not None:
            # Recorded, not skipped: the launch report carries that the bound
            # was not checked and the reason the configuration gave, so an
            # operator reading it sees the decision rather than an absence.
            return {"checked": False, "reason": declined["reason"], "declared": lengths}
        try:
            bound = _readiness_bound(self, setup)
            for where, value in sorted(lengths.items()):
                check_training_sequence_length({"max_length": value}, bound=bound, where=where)
        except TrainingInputError as error:
            from multivac_rsi import launch_readiness as readiness
            raise readiness.LaunchRefusal(str(error))
        # The three numbers the comparison used, not just the sum: a reader who
        # disagrees with the floor needs to see which half they disagree with,
        # and the prompt headroom is the half nothing here can verify.
        return {"checked": True, "floor": bound["floor"],
                "prompt_headroom_tokens": bound["prompt_headroom_tokens"],
                "output_cap_tokens": bound["output_cap_tokens"],
                "output_cap_from": bound["output_cap_from"], "declared": lengths}

    def _training_adapters(self):
        """Every training library this run permits, built as the run builds them.

        Building one takes nothing; it resolves the library's name, so a
        configuration naming a library nobody registered fails here.
        """
        from multivac_rsi.evaluation_runtime import default_evaluation_registry
        from multivac_rsi.training_launch import configured_training_adapters
        registry = default_evaluation_registry()
        registry.load_entry_points(entries=_selected_entries("multivac_rsi.adapters", self.adapter_plugins, self.package))
        from multivac_rsi.image_assembly import pending_section
        # A configuration whose lease image is an assemble block has no version
        # yet: resolution fills it in before a launch builds these adapters for
        # real (``_run_from_config``). A static check still has to add up the
        # leases, so it reads the unresolved ones as pending values, which name
        # nothing a daemon holds.
        return configured_training_adapters(pending_section(thaw_json(self.training)), registry)

    def _effective_budget(self, package):
        """The run's budget after its ``overrides.budget``, and the fields the package declares a ceiling."""
        from dataclasses import replace as _replace
        from multivac_rsi.task_setups.configured import declared_budget_ceilings
        budget = package.task_spec.budget
        asked = (dict(thaw_json(self.task_setup_options or {})).get("overrides") or {}).get("budget")
        if isinstance(asked, Mapping):
            budget = _replace(budget, **dict(asked))
        try:
            ceilings = declared_budget_ceilings(package.task_spec)
        except ValueError:
            ceilings = frozenset()
        return budget, ceilings

    def _check_weight_working_set(self, package) -> None:
        """A run that trains cannot be configured below the working set it holds.

        The symmetric half of ``child_runs._bounded_weight_sets``: a child that
        cannot be carved a working set is refused at its start, naming the
        number to declare, while a top run with the same number written by hand
        was accepted and refused its *second* ``train.submit`` hours later --
        the same wall this budget's own review found one layer down. Measured
        before this: ``max_concurrent_weight_sets`` of 1 and of 2 both loaded,
        and the run then failed at round two with no number in the refusal.

        Only a configuration that trains: a run that serves one model holds the
        base and nothing else, and one set is all it needs.
        """
        from multivac_rsi.weight_sets import WEIGHT_WORKING_SET
        if not thaw_json(self.training or {}):
            return
        budget, _ceilings = self._effective_budget(package)
        allowed = getattr(budget, "max_concurrent_weight_sets", None)
        if type(allowed) is int and allowed < WEIGHT_WORKING_SET:
            raise ValueError(
                "max_concurrent_weight_sets %d leaves a run that trains no working set: it holds "
                "the base it adopted, the current best candidate and the newest one at a "
                "submission, so a training configuration declares at least %d"
                % (allowed, WEIGHT_WORKING_SET))

    def _exempted_budget_refusal(self, package) -> str | None:
        """What the package's budget ceilings would have refused, where this run is exempt.

        ``check()`` applies them to ``overrides.budget`` only for a standalone
        run: a child's budget is carved by its parent out of the parent's own
        (``multivac_rsi.child_runs`` writes the carve into the child's overrides as
        the last overlay, so the child cannot tell a carved field from one its
        own configuration asked for). The exemption is deliberate. A gpu or
        lease finding computed against that raised budget and reported as
        "checked" is not, because the bound it was checked against is then
        nowhere in this configuration -- it is the parent's carve, in the
        parent's run.

        Measured over the 23 layered examples (2026-11-20): parents carve
        wall_s, gpu_s and lease_count in all 23 and the concurrency ceilings in
        15 of them, and no lower run asks for a field its package declared a
        ceiling for. So this names an exemption nothing currently uses, rather
        than one that is quietly load-bearing today.
        """
        if not self.child_control:
            return None
        asked = (dict(thaw_json(self.task_setup_options or {})).get("overrides") or {}).get("budget")
        if not isinstance(asked, Mapping):
            return None
        from multivac_rsi.launch_readiness import LaunchRefusal
        from multivac_rsi.task_setups.configured import _tighten_only_budget, declared_budget_ceilings
        try:
            ceilings = declared_budget_ceilings(package.task_spec)
        except ValueError:
            return None
        try:
            _tighten_only_budget(package.task_spec.budget, dict(asked), ceilings)
        except LaunchRefusal as refusal:
            return ("this is a child run, so the task package's budget ceilings were not applied to its"
                    " overrides.budget and the numbers above are bounded only by the budget its parent"
                    " carved for it -- standalone it would have been refused: " + refusal.public_message)
        return None

    def _session_leases(self, factories):
        """``(label, gpu, role)`` of the leases the run holds for the whole Agent session."""
        held = []
        if self.worker:
            # The Agent itself runs in a lease of its own (``agent.worker``).
            held.append(("the Agent's worker lease (agent.worker)", 0, str(self.worker.get("role") or "agent")))
        if self.driver_service:
            options = dict(thaw_json(self.driver_service.get("options") or {}))
            gpu = options.get("gpu")
            if gpu is None:
                factory = factories.get("driver_service")
                try:
                    default = inspect.signature(factory).parameters["gpu"].default if factory else 1
                except (KeyError, TypeError, ValueError):
                    default = 1
                gpu = 1 if default is inspect.Parameter.empty else default
            held.append(("the managed Driver service %r" % self.driver_service.get("plugin"), gpu, "deploy"))
        return held

    def _on_demand_leases(self, training_adapters):
        """``(label, gpu)`` of the leases the run takes one at a time while the session's are held."""
        on_demand = [("a training lease (%s)" % name, adapter.lease.gpu)
                     for name, adapter in sorted(training_adapters.items())]
        if self.inference:
            inference = thaw_json(self.inference)
            for item in (inference.get("adapter_config"),
                         *(alt.get("adapter_config") for alt in inference.get("alternative_adapters", ()))):
                if isinstance(item, Mapping):
                    on_demand.append(("an inference lease (%s)" % item.get("adapter"),
                                      int(dict(item.get("lease") or {}).get("gpu") or 0)))
        return on_demand

    def _gpu_demand(self, package, training_adapters, factories, *, plugin_leases=(), parallel=1,
                    agentless=False):
        """The configuration's own GPU leases against the run's effective budget.

        An agentless run holds no managed Driver (see :meth:`_lease_demand`),
        so its GPU side counts none either.
        """
        from multivac_rsi import launch_readiness as readiness
        budget, ceilings = self._effective_budget(package)
        # The Agent's worker lease holds no GPU; the GPU side reads the Driver's.
        held = [] if agentless else [(label, gpu) for label, gpu, role in self._session_leases(factories)
                                     if role == "deploy"]
        return readiness.check_gpu_demand(budget, held=held, on_demand=self._on_demand_leases(training_adapters),
                                          evaluation=plugin_leases, ceilings=ceilings, parallel=parallel,
                                          # Only a self-iteration run sets an rsi_id
                                          # (``self_iteration`` -> ``host.set_rsi_id``), and the
                                          # gateway's deploy-handover allowance is keyed by it.
                                          rsi_identity=bool(self.self_iteration))

    def _lease_demand(self, package, training_adapters, factories, *, plugin_leases=(), parallel=1,
                      agentless=False):
        """The configuration's own leases, GPU or not, against the run's ``max_concurrent_leases``.

        An agentless evaluation (``agentless``: a score-only framework group, a
        stack host) runs no Agent session, so the run holds neither the
        Agent's worker lease nor a managed Driver (``run_config`` main path).
        """
        from multivac_rsi import launch_readiness as readiness
        budget, ceilings = self._effective_budget(package)
        return readiness.check_lease_demand(budget, held=[] if agentless else self._session_leases(factories),
                                            on_demand=self._on_demand_leases(training_adapters),
                                            evaluation=plugin_leases, parallel=parallel, ceilings=ceilings)

    def evaluation_capability_preflight(self, package, factories=None, *, setup=None) -> dict | None:
        """Check the run's evaluation targets against the backend its plugin declares.

        Only a task setup that offers the check (``evaluation_capability_check``,
        the configured task setup) is built for it; building one validates its
        options and loads its evaluation plugin, and takes nothing. Returns what
        was checked and what could not be, or None when the setup offers no
        check. Refuses (``EvaluationCapabilityError``) a target the declared
        backend would refuse when the target's session opens.
        """
        if setup is None:
            setup = self._checked_task_setup(factories if factories is not None else self._launch_factories())
        if setup is None:
            return None
        return setup.evaluation_capability_check(package, prepared=False)


def _readiness_bound(config, setup):
    """One resolution, used by the launch check and by the bind sites."""
    from multivac_rsi.training import evaluation_training_bound

    return evaluation_training_bound(config._evaluation_declaration(setup), plugin=getattr(setup, "_plugin", None), package_root=config.package)


def _framework_image_readiness(config, factories, environ, providers=()):
    """Whether this run's unpushed images could be where its work would run.

    Configuration only: it refuses before anything is resolved or built, and a
    pre-launch check reports it without touching a daemon. The daemon's own
    identity is compared once a receipt exists, which is still before the first
    lease (``image_assembly.verify_unpushed_daemon``).
    """
    from multivac_rsi.image_assembly import check_image_endpoints
    report = check_image_endpoints(config, factories=None, environ=environ, providers=providers)
    # An empty report is this run declaring no image assembly and holding no
    # unpushed receipt: a fact about the run, not a check that found nothing
    # wrong. Measured on 2026-11-20: all 82 committed configurations that reach
    # this item got the bare {}, which read exactly like a pass.
    return report or {"checked": False, "reason": "this run assembles no framework image"}


def _agent_gpu_roles(package, setup=None) -> list[str]:
    """The roles this run's Agent may request that may hold a GPU.

    An Agent that may request one of these can train a candidate in its own
    workspace, which is how a weights run with no training service produces
    what its evaluation scores (``multivac_rsi.spec.TaskSpec.agent_requestable``
    and each role's ``max_gpu``). The run's own access overrides decide this
    as much as the package does -- a run may give its Agent a GPU role or take
    one away (``overrides.roles``, ``overrides.agent_requestable``) -- and the
    setup applies them the one way it applies them at launch
    (``ConfiguredTaskSetup.access_overrides``).
    """
    spec = package.task_spec
    overrides = getattr(setup, "access_overrides", None)
    if callable(overrides):
        # Not the role images: a ``framework:`` image is probed at launch, and
        # resolving one here refused a configuration that is fine.
        spec = overrides(spec, lease_images=False)
    return sorted(role.value for role in spec.agent_requestable
                  if int(getattr(spec.roles.get(role), "max_gpu", 0) or 0) > 0)


def _initial_run_dir_available(config: RunConfig) -> bool:
    """Allow only the selected launch file, bootstrap logs, and an ownership claim.

    The claim is allowed because it is written before anything else and is the
    only thing a controller killed in that first instant can leave behind.
    Without this, such a directory could never be launched into again.
    """
    if not config.run_dir.exists():
        return True
    from multivac_rsi.run_takeover import only_ownership_records
    entries = [entry for entry in config.run_dir.iterdir()
               if not (entry.name == "control" and only_ownership_records(entry))]
    if not entries:
        return True
    source = config.source_path
    if source is None or source != config.run_dir / "launch.json":
        return False
    allowed = {"launch.json", "controller.stdout.log", "controller.stderr.log"}
    return all(entry.name in allowed and entry.is_file() and not entry.is_symlink()
               for entry in entries) and (config.run_dir / "launch.json").is_file()


class ControllerStop(BaseException):
    """An operator signal stops the run: release resources instead of draining."""


def _stop_request(run_dir) -> dict | None:
    """The request ``run_control.stop`` left before signalling, value-free fields only."""
    from multivac_rsi.run_facts import STOP_REQUEST
    try:
        raw = json.loads((Path(run_dir) / STOP_REQUEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    return {key: raw.get(key) for key in ("reason", "by", "via", "at") if raw.get(key) is not None}


def _install_stop_signals():
    """SIGINT/SIGTERM unwind through cleanup once; a second signal is fatal."""
    def stop(signum, _frame):
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, signal.SIG_DFL)
        # Pools closed while unwinding stop waiting for in-flight work.
        request_stop()
        raise ControllerStop(signal.Signals(signum).name)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop)


def _exit_abandoning_workers(code: int) -> None:
    """Exit now if stopped work is still blocked in worker threads.

    Cleanup has already run; interpreter shutdown would otherwise join
    executor threads stuck on provider calls that may never return.
    """
    if any(thread is not threading.main_thread() and thread.is_alive() and not thread.daemon
           for thread in threading.enumerate()):
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)


def parent_link_to_start(config: RunConfig, *, finalizing: bool):
    """The parent link this launch opens: the run's ``child_control``, or None.

    A child run serves its parent on a Unix socket in a folder the parent made
    in its own host scratch (``ChildRunService``), and watches the parent's pid
    to stop when it is gone. Both belong to the session the parent started.

    A post-hoc finalize of that child has no parent and runs no session. The
    parent has ended, the folder went with it, and opening the link anyway is
    what failed #12's finalize three seconds in (``FileNotFoundError`` on the
    socket folder). Had the folder still been there it would have been worse:
    the pid watch compares against a parent that is gone and would have stopped
    the finalize after its first poll. So nothing of the link is opened -- no
    server, no layer link, no layer action; the last two act only at a
    session's round boundaries, which a finalize never reaches. What the
    recorded ``child_control`` still decides is unchanged: the run's budget is
    its parent's carve (``budget_carved_by_parent``), and that carve is what it
    was recorded with.

    One function, because the dry run of a post-hoc finalize asks the same
    question (``multivac_rsi.post_hoc_finalize``) and a pass there must mean the
    real launch gets past this point.
    """
    if finalizing:
        return None
    return config.child_control


def run_from_config(config: RunConfig, *, adapter_registry=None, resume=None,
                    finalize_only=None, force_takeover: bool = False,
                    extend_wall_hours: float | None = None,
                    extend_attempts: int | None = None,
                    resume_plan: Mapping | None = None):
    """Initialize once and delegate the entire research session to the Agent."""
    from multivac_rsi.artifacts import object_store_scope
    with object_store_scope(config.artifact_object_store):
        if config.self_iteration and config.self_iteration["section"].get("generations", 1) > 1:
            if resume is not None:
                if config.self_iteration["section"].get("on_not_promoted") == "continue_from_incumbent":
                    where = ("its incumbent, the generation chain.json names as incumbent.run_dir "
                             "(the last one that promoted)")
                else:
                    where = "its last generation, the highest generations/gen<k>"
                raise ValueError("a generation chain is not resumed; continue it from " + where +
                                 ", as a new run with --parent-run <run_id>/generations/gen<k>")
            return _run_owned_chain(config, adapter_registry=adapter_registry)
        with config._device_scope():
            return _run_from_config(config, adapter_registry=adapter_registry, resume=resume,
                                    finalize_only=finalize_only, force_takeover=force_takeover,
                                    extend_wall_hours=extend_wall_hours,
                                    extend_attempts=extend_attempts,
                                    resume_plan=resume_plan)


def _run_owned_chain(config: RunConfig, *, adapter_registry=None):
    """Hold the chain's own directory for as long as the chain runs.

    Every generation claims ``generations/gen<k>``, but the chain's top-level
    directory -- which holds ``control/self_iteration/chain.json`` and the
    chain's own ``control/result.json`` -- was claimed by nobody. A second
    launch or a ``--resume`` against a live chain therefore walked in and
    replaced both.
    """
    from multivac_rsi import self_iteration
    from multivac_rsi.run_takeover import claim_ownership, release_ownership, start_heartbeat
    # Before the claim, not after it: claiming writes into the directory, and a
    # directory that already holds a previous run must be left exactly as it
    # was. Claimed first, this controller would then own it -- and so would be
    # allowed to replace that run's ``control/result.json`` on its way out.
    if not _initial_run_dir_available(config) or (config.run_dir / self_iteration.GENERATIONS_DIR).exists():
        raise ValueError("run_dir is not empty or contains prior state; do not reset an existing run or its budget")
    limits = _ownership_limits(config)
    claim_ownership(config.run_dir, limits=limits)
    try:
        heartbeat = start_heartbeat(config.run_dir, limits=limits)
    except BaseException:
        # Claimed but unbeaten is the one state nobody can resolve: the record
        # looks held and never expires on its own.
        release_ownership(config.run_dir, limits=limits)
        raise
    try:
        return _run_generations(config, adapter_registry=adapter_registry)
    finally:
        # Before the summary, for the reason given in ``_run_from_config``'s
        # ``finally``: a beat that outlives the work keeps a wedged teardown
        # looking like a working controller, and that is the one state nobody
        # can take over.
        try:
            heartbeat.stop()
        except Exception:  # noqa: BLE001 - the claim still has to go back
            pass
        try:
            _record_run_result(config, heartbeat=heartbeat)
        finally:
            try:
                heartbeat.stop()
            finally:
                # Whatever stopping the beat did: the claim goes back, or no
                # controller can take this chain's directory again.
                release_ownership(config.run_dir, limits=limits)


def _run_generations(config: RunConfig, *, adapter_registry=None):
    """Run self-iteration generations in sequence inside one run directory.

    Each generation is a complete configured run in ``generations/gen<k>``;
    the next one is loaded from the same config with the incumbent as its
    parent -- the last generation that promoted, or the chain's own starting
    generation before any did -- so it starts from the best promoted so far.

    Two counters are kept apart. The slot ``gen<k>`` is a position in the
    ``generations`` budget and names the run directory; it advances every
    step. The generation index (``state.generation.index``, lineage depth in
    promotions) advances only when a generation promotes. Under the default
    ``on_not_promoted: stop`` the two move together, since the chain ends at
    the first generation that promotes nothing; under
    ``continue_from_incumbent`` a rejected slot leaves the index and the
    parent where they were and the next slot starts again from the incumbent.
    """
    from multivac_rsi import self_iteration
    if config.source_path is None:
        raise ValueError("a generation chain reloads its run config file")
    # The same check ran here before the chain's own directory was claimed; it
    # now runs in ``_run_owned_chain``, before the claim. Kept here too, because
    # this function may only ever start a chain in an empty directory.
    if not _initial_run_dir_available(config) or (config.run_dir / self_iteration.GENERATIONS_DIR).exists():
        raise ValueError("run_dir is not empty or contains prior state; do not reset an existing run or its budget")
    section = config.self_iteration["section"]
    limit = section["generations"]
    on_not_promoted = section.get("on_not_promoted", "stop")
    origin, parent = section["parent"], section["parent"]
    index = first = config.self_iteration["state"]["generation"]["index"]
    chain = {"schema_version": self_iteration.CHAIN_SCHEMA, "run_id": config.run_dir.name,
             "subject": section["subject"], "max_generations": limit, "on_not_promoted": on_not_promoted,
             "generations": [], "incumbent": {"run_dir": parent, "generation_index": index}, "stop": None}
    for step in range(limit):
        slot = "gen" + str(first + step)
        run_dir = config.run_dir / self_iteration.GENERATIONS_DIR / slot
        entry = {"generation_id": slot, "run_dir": str(run_dir), "parent": parent, "generation_index": index}
        chain["generations"].append(entry)
        self_iteration.record_chain(config.run_dir, chain)
        try:
            generation = RunConfig.load(config.source_path, generation=(run_dir, parent),
                                        overlay=thaw_json(config.source_overlay) if config.source_overlay else None)
            state = generation.self_iteration["state"]
            if state["generation"]["index"] != index:
                raise ValueError("generation chain lost its predecessor's promotion")
            started_from = state["parent"] or {}
            if parent != origin and not (started_from.get("promoted") is True and isinstance(
                    started_from.get("run_dir"), str) and Path(started_from["run_dir"]).resolve() == Path(parent).resolve()):
                # Inside the chain a parent is always a generation that
                # promoted: a rejected candidate never drives a generation.
                raise ValueError("generation chain would start from a generation that did not promote")
            report = _run_from_config(generation, adapter_registry=adapter_registry)
        except BaseException as error:
            entry["error_type"] = type(error).__name__
            chain["stop"] = "controller_signal" if isinstance(error, ControllerStop) else "generation_failed"
            self_iteration.record_chain(config.run_dir, chain)
            raise
        promotion = report.get("self_iteration") or {}
        entry.update({"ok": report.get("ok") is True, "stop": report.get("stop"),
                      "promoted": promotion.get("promoted") is True, "reason": promotion.get("reason"),
                      "gain": promotion.get("gain")})
        if entry["promoted"]:
            parent, index = str(run_dir), index + 1
            chain["incumbent"] = {"run_dir": parent, "generation_index": index}
        if not entry["promoted"] and on_not_promoted == "stop":
            chain["stop"] = "not_promoted"
        elif step + 1 == limit:
            chain["stop"] = "max_generations"
        elif not entry["promoted"]:
            # The next slot is driven by the incumbent, not by this candidate.
            entry["continued_from_incumbent"] = dict(chain["incumbent"])
        self_iteration.record_chain(config.run_dir, chain)
        if chain["stop"] is not None:
            break
    return {"ok": all(entry["ok"] for entry in chain["generations"]), "stop": chain["stop"],
            "self_iteration_chain": chain, "generation_report": report}


def _require_configured_evaluation(host, *, before: str) -> None:
    """The gate must be bound before anything measures with it.

    One writer for one refusal, because there are now two paths that must not
    proceed without it: the Agent session, and a post-hoc finalize (which binds
    it through ``bind_worker_for_finalize`` -- satisfying this rather than
    stepping around it).
    """
    if host._eval_broker is None:
        raise ValueError("task setup did not bind configured evaluation before " + before)


def _bind_worker_without_a_session(host, package, setup, config, finalize_only):
    """Stand in for ``run_configured_worker`` when the run is only being finalized.

    This is the narrow path of a post-hoc finalize, and it replaces exactly one
    call. What it skips is therefore contiguous and has a name -- everything
    that call does: the Driver transport and the TCP gate, the harness seed and
    install onto the lease, the derived observation binding, the training and
    inference bindings, ``_startup_node``, the staging copy, and the Agent
    session itself. Nothing after that call changes: the finalization below,
    ``_finalized_report`` and promotion run exactly as they do for a session
    that ended normally, which is the whole point of finalizing here rather
    than in a second implementation.

    What it keeps is what a finalize cannot do without. The gate's broker is
    opened on a submission workspace resolved from a lease
    (``configured.bind_worker_for_finalize`` -> ``_bind_evaluation``), so there
    has to be a lease; it is an **agent CPU lease and holds no card by
    construction** -- ``agent_cpu_lease_spec`` takes no gpu argument, writes
    ``gpu=0`` and refuses anything else -- and its time to live is the wall the
    operator authorized for this finalize. Waiting for placement is bounded by
    the same number and is not on that clock, so in elapsed time a finalize can
    take up to twice the wall. The evaluation plugin's own leases are held to 0
    cards by the ceiling `post_hoc_finalize.prepare` writes into the overlay's
    budget, not by this spec. This lease is released as
    soon as the binding is done: the workroot is a host-side child of the run
    directory, which is also why the online path can finalize after its own
    worker has returned.

    Two checks that the skipped span contains are handled rather than lost:
    the gate must be bound (asserted here through the same
    ``_require_configured_evaluation`` the session path uses), and the runtime
    role must be one a runtime lease may take. The third,
    ``NetworkMode.OPEN``, is deliberately not applied: its reason is that "the
    configured Driver and TCP Gate require a connected runtime role", and this
    path starts neither a Driver nor a gate and runs no session.
    """
    from multivac_rsi.agent_cpu import agent_cpu_lease_spec
    from multivac_rsi.compute.lease import Role
    bind = getattr(setup, "bind_worker_for_finalize", None)
    if not callable(bind):
        raise ValueError("a post-hoc finalize needs a task setup that can bind the gate it "
                         "measured without running a session")
    worker = thaw_json(config.worker)
    role = Role(worker.get("role", "agent"))
    if role not in {Role.AGENT, Role.WORKER}:
        raise ValueError("configured Agent runtime role must be agent or worker")
    resources = dict(worker.get("resources") or {})
    from multivac_rsi.compute.backends import backend_supports_local_image_ids
    spec = agent_cpu_lease_spec(
        timeout_s=int(max(1.0, float(finalize_only.budget.wall_s))),
        image=worker["image"], lease_role=role,
        allow_local_id=backend_supports_local_image_ids(config.backend, thaw_json(config.backend_options)),
        **{name: resources[name] for name in ("cpu", "mem_gb", "disk_gb") if name in resources})
    compute = host.host_compute()
    host.trajectory_journal().append("post_hoc_finalize_binding", role=role.value,
                                     gpu=spec.gpu, wall_s=spec.timeout_s)
    with compute.lease(spec, wait_timeout_s=float(spec.timeout_s)) as lease:
        # Only once the overlay is an accepted run directory: the gate's state
        # may not be in it while the launch check reads it.
        finalize_only.before_binding()
        bind(host, package, compute, lease)
    _require_configured_evaluation(host, before="the post-hoc finalize")
    return dict(finalize_only.report())


def _startup_node(host, package, setup, config, fork, stage, lease):
    """Startup work after worker binding that ends at the startup node (``multivac_rsi.run_nodes``).

    Returns the wall seconds of that startup a fork inherited instead of
    spending them on its worker lease, so its Agent session gets the same time.
    """
    before_agent = getattr(setup, "before_agent", None)
    if not callable(before_agent):
        return None
    started, mark = time.time(), len(host.ledger)
    before_agent(host, package, fork=fork)
    if "startup" in config.nodes.get("record", ()):
        from multivac_rsi import run_nodes
        from multivac_rsi.storage import free_bytes
        evidence = getattr(setup, "node_evidence", lambda: None)()
        run_nodes.record_startup(host, config, evidence, stage=stage, started_at=started, ledger_mark=mark, fork=fork,
                                 active_leases=len(set(host.gateway.active_lease_ids()) - {str(lease)}),
                                 free_bytes=free_bytes(host.run_dir),
                                 min_free_bytes=config.storage.get("min_free_bytes"))
    return fork.node["phase_wall_s"] if fork is not None else None


def pty_device_refusal(harness, backend, options) -> str | None:
    """Why this harness cannot open a terminal on this Compute backend, or None.

    Delegates backend-specific run option validation (such as PTY device
    requirements for terminal-driven harnesses) to the registered deployment
    hook for ``backend``, if any.
    """
    if not isinstance(backend, str) or not backend or not isinstance(harness, str):
        return None
    from multivac_rsi.compute.deployment_hooks import deployment_hook_for

    hook = deployment_hook_for(backend)
    if hook is None:
        return None
    validate = getattr(hook, "validate_run_options", None)
    if not callable(validate):
        return None
    return validate(harness=harness, backend=backend, options=options)


#: How many configurations deep a layer stack may be followed while checking
#: it. Every layered configuration here is one deep; the cap is what stops a
#: ``base_config`` that leads back to itself.
#: A run serves a model it has not got yet: the one it will promote into its
#: own service from its second generation on. It stands in a
#: :meth:`RunConfig.served_models` set as an element no other run's descriptor
#: can equal, which is the whole of what a reader needs to know about it --
#: hence opaque rather than a descriptor with a placeholder in it.
SERVES_OWN_PRODUCT = "the run's own promoted model"

#: ``served_driver.schema_version``: what a layer above holds for a run below it.
SERVED_DRIVER_SCHEMA = "multivac_rsi.served_driver.v1"


def served_driver_block(declared: Mapping, *, endpoint=None, served=None, holder=None) -> dict:
    """What a run is served from above, as one document.

    ``declared`` is the holder's served-model options -- what the two
    configurations were compared on (:data:`~multivac_rsi.driver_services.contract.SERVED_MODEL_OPTIONS`),
    and all a check can know, since no service is running while a configuration
    is checked. ``endpoint``, ``served`` and ``holder`` are what a launch adds:
    the address to dial, the evidence of what the running service actually
    serves (``ManagedModelService.served_model()``), and which run holds it.

    One builder for both, so the check and the launch differ in what is known
    and not in the shape of what they say.

    Nothing in it is written as ``null``, at either level. The block travels in
    an overlay and an overlay is a merge patch, where a null *deletes* the key
    it lands on -- measured: a declaration carrying ``adapter_source: None``
    came back from the loader without that key at all. An absent key and a null
    one read the same through ``.get()``, which is how every reader of these
    four options already reads them
    (:func:`~multivac_rsi.driver_services.contract.normalized_served_options`),
    so leaving them out is what makes the document the holder wrote and the
    document the run below loads the same object.
    """
    def given(value):
        return {key: item for key, item in dict(value).items() if item is not None}

    block = {"schema_version": SERVED_DRIVER_SCHEMA, "declared": given(declared)}
    for key, value in (("endpoint", endpoint), ("served", served), ("holder", holder)):
        if value is not None:
            block[key] = given(value)
    return block


def served_driver_overlay(block: Mapping) -> list:
    """The overlay that turns a run into one served from above, for one hop.

    The layer that starts a run below it applies this to the overlay it already
    carves that run's budget in, and the check applies the same fragment to the
    same document before reading the rest of it -- so "checked as the layer will
    start it" is one fragment both sides use rather than two readings of an
    intention. One hop: a run that was served passes on what it was handed as
    it starts the run below it, which is the same code at any depth.
    """
    return [{"driver_service": None, "served_driver": dict(block)}]


def served_from_descriptor(descriptor) -> dict:
    """The served-model options a descriptor was built from.

    The descriptor is positional in
    :data:`~multivac_rsi.driver_services.contract.SERVED_MODEL_OPTIONS`, so this
    is its inverse and not a second reading of the same declaration.
    """
    from multivac_rsi.driver_services.contract import SERVED_MODEL_OPTIONS
    return dict(zip(SERVED_MODEL_OPTIONS, descriptor))

LOWER_RUN_DEPTH = 4


def _image_digest(image) -> str:
    """An image reference as something safe to print: its digest, never its repository.

    A worker image names a deployment's own registry, which no output of this
    platform prints. The digest answers the question a receipt is for -- which
    image is this, and is it the same one as that -- without naming where it
    lives.
    """
    from multivac_rsi.agent_cpu import is_local_image_id
    text = str(image or "").strip()
    if "@sha256:" in text:
        return "sha256:" + text.split("@sha256:", 1)[1][:12]
    if is_local_image_id(text):
        return "sha256:" + text.split("sha256:", 1)[1][:12]
    if not text:
        return "none"
    return "not pinned by digest"


#: What ``RunConfig.load`` resolves against the configuration's own directory.
#: A bound run has these absolute; one that does not cannot be read anywhere
#: else.
_DIRECTORY_PATHS = (("package",), ("run_dir",), ("framework_images",),
                    ("agent", "harness_profile"), ("artifact_object_store",))


def load_resolved_lower(lower: Mapping):
    """A layer's resolved lower run as a configuration, or (None, the paths that stop it).

    One loader, because the check and the layer itself both have to read the
    lower run, and reading it two ways is how a configuration came to pass the
    check and be refused at bind. A bound configuration carries absolute paths
    and loads from anywhere; one that does not is left unloaded rather than
    resolved against a directory that is not its own, since a path resolved
    against the wrong directory refuses for a reason that is not there.
    """
    import tempfile
    unresolved = _paths_needing_a_directory(lower)
    if unresolved:
        return None, unresolved
    with tempfile.TemporaryDirectory(prefix="rsi-lower-check-") as room:
        written = Path(room) / "lower.json"
        written.write_text(json.dumps(lower), encoding="utf-8")
        return RunConfig.load(written), []


def _is_layered(raw: Mapping) -> bool:
    """Whether this configuration's own evaluation is a layer."""
    if not isinstance(raw, Mapping):
        return False
    options = (raw.get("task_setup") or {}).get("options") or {}
    evaluation = options.get("evaluation") if isinstance(options.get("evaluation"), Mapping) else None
    return bool(evaluation and evaluation.get("plugin") == "layer")


def _paths_needing_a_directory(raw: Mapping) -> list[str]:
    """The paths in ``raw`` that are relative, so only its own directory reads them."""
    found = []
    for trail in _DIRECTORY_PATHS:
        value = raw
        for key in trail:
            value = value.get(key) if isinstance(value, Mapping) else None
        if isinstance(value, str) and value and not Path(value).is_absolute():
            found.append(".".join(trail))
    return found


def _layer_receipt(config, settings: Mapping, lower: Mapping, *, served_from_above=None,
                   serves_lower: bool = False) -> dict:
    """What each layer of this run is, for the launch summary to print.

    The launch summary said which harness the *top* layer selected and nothing
    at all about the one below it, so an operator who had just configured two
    layers could not tell from the receipt which engine or which model the
    lower one would run -- and that is the half the pre-flight was also blind
    to. Every layer above the base runs this configuration's own Agent: the
    intermediate ones are this configuration with ``layers`` shrunk by one
    (``task_evaluations.layer`` builds them that way), so they are named once
    here rather than listed as if they could differ.
    """
    def agent_of(raw: Mapping) -> dict:
        agent = dict((raw.get("agent") or {}))
        driver = dict(agent.get("driver") or {})
        return {"harness": agent.get("harness"), "model": driver.get("model"),
                "api_protocol": driver.get("api_protocol"),
                "image": _image_digest((agent.get("worker") or {}).get("image"))}

    own = agent_of({"agent": {**thaw_json(config.agent), "worker": thaw_json(config.worker)}})
    below = agent_of(lower)
    # The Agent is the engine, the model and the protocol it speaks. The image
    # belongs to the task, not to the Agent: in every TASR26 configuration the
    # layers run one Agent and two images on purpose -- the runner above, the
    # task image derived from it below -- and comparing the images here said
    # the Agents differed, which is the opposite of what the configuration
    # says. Both images are in the receipt either way, so a reader who wants
    # that comparison can make it.
    same = ("harness", "model", "api_protocol")
    # What this run does about a model service, said about this run alone: a
    # receipt sits at a layer, so the layer number is where it is and not what
    # it says, and reading it needs no walk of the chain below. The endpoint is
    # deliberately absent: a loopback address on an ephemeral port that only
    # the platform knows at launch, and this receipt is retained evidence.
    service = {"own_service_plugin": config.driver_service.get("plugin") if config.driver_service else None,
               "served_from_above": served_from_above is not None,
               "shared_with_lower_layers": config.shares_driver_service,
               "lower_run": ("served by the service held for this layer" if serves_lower
                             else "its own service, as its own configuration declares it")}
    return {"above_base": len(settings.get("layers") or []), "agent": own,
            "lower": {**below, "checked": "resolved only"},
            "driver_service": service,
            "lower_is_same_agent": all(own[key] == below[key] for key in same)}


def _check_layer_lower_runs(options) -> None:
    """Refuse a layer whose lower run (base_config + base_patch) cannot start its harness.

    The lower run is loaded only when the layer launches it, so a lower config
    the top-level check never saw cost a whole launch to find out.

    This accepted an inline lower run and nothing else, and every layered
    configuration in this repository names its lower run by path -- 23 of 23,
    measured -- so the check was silently idle on all of them, the shape of the
    incident it was written for included (that run's lower config was a path).
    The lower run is resolved by the plugin's own
    :func:`multivac_rsi.task_evaluations.layer.lower_run_preview`, so the check and
    the launch read the same lower run; a ``base_config`` the plugin itself
    would refuse is left to say so in its own wording at the one place that
    builds it.
    """
    evaluation = options.get("evaluation") if isinstance(options, Mapping) else None
    if not isinstance(evaluation, Mapping) or evaluation.get("plugin") != "layer":
        return
    settings = evaluation.get("options") or {}
    if settings.get("base_config") is None:
        return
    from multivac_rsi.task_evaluations.layer import lower_run_preview
    lower = lower_run_preview(settings.get("base_config"), settings.get("base_patch"))
    if "runtime" in lower and "compute" in lower:
        raise ValueError("the layer's lower run cannot specify both 'runtime' and 'compute'")
    agent = lower.get("agent") or {}
    compute = lower.get("runtime") or lower.get("compute") or {}
    if agent.get("transport", "compute_worker") not in {"compute_worker", "runtime_worker"}:
        return
    refusal = pty_device_refusal(agent.get("harness"), compute.get("backend"), compute.get("options") or {})
    if refusal:
        raise ValueError("the layer's lower run: " + refusal)
    from multivac_rsi.harness_engine import native_checkpoint_refusal
    refusal = native_checkpoint_refusal(agent.get("harness"), agent.get("evidence") or {})
    if refusal:
        raise ValueError("the layer's lower run: " + refusal)
    if bool(settings.get("lower_ssh", True)):
        from multivac_rsi.compute.backends import backend_supports_direct_ssh
        lower_backend = str(compute.get("backend") or "").strip()
        if lower_backend and backend_supports_direct_ssh(lower_backend, compute.get("options")) is False:
            raise ValueError(
                f"the layer's lower run uses compute.backend={lower_backend!r}, which does not "
                "implement direct SSH tunneling (DirectSshBackend), incompatible with lower_ssh=true; "
                "set task_setup.options.evaluation.options.lower_ssh=false"
            )


def _check_task_evaluation_plugin(options, package_root=None):
    """Refuse a task evaluation name that cannot be resolved, where it can be said plainly.

    Two checks swallow this failure: the options check below
    (``except (TypeError, ValueError): return``) and ``evaluated_session_binding``
    (``except (ValueError, LookupError): return None``, which also drops the half
    of the observation preflight that covers the evaluated session). So a
    misspelled plugin silently turned both of them off -- and a wrong name is the
    most likely company for options no factory takes, which is what the options
    check exists for. Resolved with no options, so only the name is under test;
    the options keep their own refusal and its wording.
    """
    evaluation = options.get("evaluation") if isinstance(options, Mapping) else None
    name = evaluation.get("plugin") if isinstance(evaluation, Mapping) else None
    if not isinstance(name, str) or not name:
        return
    from multivac_rsi.plugin_reference import needs_package_root
    from multivac_rsi.task_evaluation import resolve_task_evaluation
    if needs_package_root(name) and package_root is None:
        return
    try:
        resolve_task_evaluation(name, {}, package_root=package_root)
    except (LookupError, ValueError) as error:
        raise ValueError("task_setup.options.evaluation.plugin %r cannot be resolved, so nothing"
                         " about this evaluation is checked: %s" % (name, error)) from None


def _check_task_evaluation_options(options, package_root=None):
    """Refuse task evaluation options its factory cannot take, before a launch.

    v02bfix-a3-20261112b passed --check-only and then died at controller start
    with ``LayerEvaluation.__init__() got an unexpected keyword argument
    'evaluator_compute'``: a fragment written for a single-layer run had put a
    key into a layer evaluation. The factory is only inspected, never called.
    """
    import inspect
    evaluation = options.get("evaluation") if isinstance(options, Mapping) else None
    if not isinstance(evaluation, Mapping) or not isinstance(evaluation.get("plugin"), str):
        return
    from multivac_rsi.plugin_reference import needs_package_root
    from multivac_rsi.task_evaluation import resolve_task_evaluation
    if needs_package_root(evaluation["plugin"]) and package_root is None:
        return
    try:
        entry, selected = resolve_task_evaluation(evaluation["plugin"], evaluation.get("options") or {},
                                                  package_root=package_root)
        factory = entry.load()
        signature = inspect.signature(factory)
    except (TypeError, ValueError):
        return
    try:
        signature.bind_partial(**selected)
    except TypeError as error:
        raise ValueError("task_setup.options.evaluation.options do not fit the %r task evaluation: %s"
                         % (evaluation["plugin"], error)) from None


def _deadline_handover_completed(report, finalization):
    """Whether the run ended the way an armed loop deadline asks it to.

    The loop stopped at its wall deadline, the session after it was held to the
    reserve and stopped by its own deadline ("session_time" -- as ``stop``, or as
    ``session_stop`` when the runner rewrote a session that had completed
    attempts and no selection to ``selection_missing``), and finalization
    designated the loop's measured best and evaluated it. That is the
    configured outcome, not a failed session (v02bfix-b4-20261112a reported
    ok false with a held-out receipt in hand). A session that ended any other
    way keeps its own verdict.
    """
    fallback = finalization.get("fallback")
    return (finalization.get("ok") is True and isinstance(fallback, Mapping)
            and fallback.get("trigger") == "loop_wall_deadline"
            and "session_time" in (report.get("stop"), report.get("session_stop"))
            and str(((report.get("loop") or {}).get("stopped")) or "") == "wall_deadline")


def _finalized_report(report, finalization):
    """The run report once finalization has answered: its verdict and its stop.

    A failed finalization fails the run. A measured hand-over the run was
    configured for (the loop deadline, a run budget, the session's wall clock,
    the session's idle bound)
    is the run's configured ending, so it is ok with that ending's own stop and
    the session's stop kept as ``agent_stop``; so is a budget that ended the
    session after the Agent had selected, once that selection was measured, and
    so is an operator's finish the Agent answered.
    Every other ending keeps its verdict. An Agent that stopped its own
    session with no selection fails the run under the ending finalization
    named (``multivac_rsi.monitoring.runtime.AGENT_STOP_ENDINGS``), not as a final
    protocol that failed.
    """
    report = {**report, "task_finalization": dict(finalization)}
    if finalization["ok"] is False:
        from multivac_rsi.monitoring.runtime import AGENT_STOP_ENDINGS
        ending = finalization.get("ending")
        stop = ending if isinstance(ending, str) and ending in AGENT_STOP_ENDINGS else "task_finalization_failed"
        return {**report, "ok": False, "agent_stop": report.get("stop"), "stop": stop}
    if _deadline_handover_completed(report, finalization):
        return {**report, "ok": True, "agent_stop": report.get("stop"), "stop": "loop_wall_deadline"}
    if _budget_handover_completed(report, finalization):
        return {**report, "ok": True, "agent_stop": report.get("stop"), "stop": "budget_handover"}
    if _budget_ended_after_selection(report, finalization):
        return {**report, "ok": True, "agent_stop": report.get("stop"), "stop": "budget_ended_selected"}
    if _operator_finished_after_selection(report, finalization):
        return {**report, "ok": True, "agent_stop": report.get("stop"),
                "stop": "operator_finished_selected"}
    if _session_handover_completed(report, finalization):
        from multivac_rsi.task_setups.configured import SESSION_HANDOVER_STOP
        return {**report, "ok": True, "agent_stop": report.get("stop"), "stop": SESSION_HANDOVER_STOP}
    if _plateau_handover_completed(report, finalization):
        from multivac_rsi.task_setups.configured import PLATEAU_HANDOVER_STOP
        return {**report, "ok": True, "agent_stop": report.get("stop"), "stop": PLATEAU_HANDOVER_STOP}
    return report


def _plateau_handover_completed(report, finalization):
    """Whether the session's idle bound ended it and the hand-over was measured.

    The Agent stopped submitting and the idle bound was spent (``plateau``,
    ``multivac_rsi.idle_boundary``); finalization designated the gate's best
    scored attempt and the fixed final protocol measured it. That is the
    configured ending of a run with no target, so the run is ok with its own
    stop ``plateau_handover`` and the session's ``plateau`` kept as
    ``agent_stop``. A hand-over with nothing measured keeps its failed verdict.
    """
    from multivac_rsi.task_setups.configured import PLATEAU_STOP
    fallback = finalization.get("fallback")
    return (finalization.get("ok") is True and isinstance(fallback, Mapping)
            and fallback.get("trigger") == PLATEAU_STOP and report.get("stop") == PLATEAU_STOP)


def _session_handover_completed(report, finalization):
    """Whether the session's wall clock ended it and the hand-over was measured.

    The Agent session ran into its own wall clock (``session_time``, kept as
    ``session_stop`` when the runner rewrote the stop to
    ``selection_missing``), finalization designated the gate's best scored
    attempt (``overrides.handover_triggers``) and the fixed final protocol
    measured it. That is the configured ending of a run whose session was cut
    off, so the run is ok with its own stop ``session_handover`` -- never
    ``selected``, which is the Agent's -- and the session's stop kept as
    ``agent_stop``. Every other ending keeps its verdict.
    """
    fallback = finalization.get("fallback")
    return (finalization.get("ok") is True and isinstance(fallback, Mapping)
            and fallback.get("trigger") == "session_time"
            and "session_time" in (report.get("stop"), report.get("session_stop")))


def _archive_prior_native_trace(evid: Path, attempt: int) -> None:
    """Move any prior retained/snapshot trace files out of the way before a replacement runs."""
    evid = Path(evid)
    if evid.is_symlink():
        raise ValueError("evidence directory cannot be a symlink")
    trace_dir = evid / "native_trace"
    if trace_dir.is_symlink():
        raise ValueError("native_trace directory cannot be a symlink")
    if not trace_dir.exists():
        return
    if not trace_dir.is_dir():
        raise ValueError("native_trace path must be a directory")
    for src_name, stem, ext in (
        ("session_evidence.tar.gz", "session_evidence", ".tar.gz"),
        ("session_evidence_snapshot.tar.gz", "session_evidence_snapshot", ".tar.gz"),
        ("snapshot.json", "snapshot", ".json"),
        ("snapshot_pulls.json", "snapshot_pulls", ".json"),
    ):
        src = trace_dir / src_name
        if src.is_symlink():
            raise ValueError(f"prior native trace file cannot be a symlink: {src_name}")
        if not src.exists():
            continue
        if not src.is_file():
            raise ValueError(f"prior native trace path must be a regular file: {src_name}")
        archived = trace_dir / f"{stem}.attempt-{attempt}{ext}"
        if archived.is_symlink():
            raise ValueError(f"archived native trace target cannot be a symlink: {archived.name}")
        suffix = 1
        while archived.exists() or archived.is_symlink():
            if archived.is_symlink():
                raise ValueError(f"archived native trace target cannot be a symlink: {archived.name}")
            archived = trace_dir / f"{stem}.attempt-{attempt}-{suffix}{ext}"
            suffix += 1
        os.replace(src, archived)


def _session_spent_with_reserve(*, timeout_s, grace_s, elapsed_s, remaining_wall_s, reserve_s, inherited):
    """Seconds of the session's exec limit to count as spent, keeping the loop's reserve.

    The worker transport gives the Agent session ``timeout_s`` minus the time
    already used on its lease (``elapsed_s``) and minus what ``on_ready``
    returns. Before this the run's wall budget appeared nowhere in that sum,
    so ``loop.deadline.remaining_wall_s`` -- kept back for the fixed final
    evaluation of the selected candidate -- held only for the loop: in
    v02acc-b4-20261111a the session after the loop ran into the reserve and the
    selected held-out evaluation was refused "budget exhausted".

    So when a reserve is armed the session is limited to the wall left above
    it. When nothing is left above it (the loop ended at its deadline) the
    session still gets ``grace_s``, with its turn deadline already passed, so
    the runner stops before its first turn and reports instead of being killed.
    """
    spent = float(inherited) if type(inherited) in (int, float) and inherited > 0 else 0.0
    if reserve_s is None or remaining_wall_s is None:
        return inherited
    allowed = max(float(remaining_wall_s) - float(reserve_s), float(grace_s))
    return max(spent, float(timeout_s) - float(elapsed_s) - allowed)


def _run_from_config(config: RunConfig, *, adapter_registry=None, resume=None,
                     finalize_only=None, force_takeover: bool = False,
                     extend_wall_hours: float | None = None,
                     extend_attempts: int | None = None,
                     resume_plan: Mapping | None = None):
    with config._device_scope():
        return _run_from_config_in_scope(
            config, adapter_registry=adapter_registry, resume=resume,
            finalize_only=finalize_only, force_takeover=force_takeover,
            extend_wall_hours=extend_wall_hours,
            extend_attempts=extend_attempts,
            resume_plan=resume_plan,
        )


def _run_from_config_in_scope(config: RunConfig, *, adapter_registry=None, resume=None,
                              finalize_only=None, force_takeover: bool = False,
                              extend_wall_hours: float | None = None,
                              extend_attempts: int | None = None,
                              resume_plan: Mapping | None = None):
    from multivac_rsi.compute.resolver import ComputeBackendResolver
    from multivac_rsi.evaluation_runtime import default_evaluation_registry
    from multivac_rsi.host import Host
    from multivac_rsi.task_setup import DefaultTaskSetup, validate_setup,validate_research_bindings
    package = config.check()
    _declare_run_secrets(config)
    if resume is not None and config.driver_service:
        raise ValueError('managed Driver recreation requires a new reviewed service binding; restoration is not yet supported')
    restored = resume.validate(config) if resume is not None else None
    loop_structure = config.loop_structure(package=package)
    mixed_mode = config.loop_hosts_agent_positions()
    if resume is not None and (mixed_mode or not loop_structure.is_agent_driven):
        loop_dir = config.run_dir / "loop"
        if not ((loop_dir / "checkpoint.json").is_file() or (loop_dir / "summary.json").is_file()):
            raise ValueError(
                "a run with a configured loop structure without loop/checkpoint.json or "
                "loop/summary.json is not resumable; start a new run"
            )
    if finalize_only is not None and resume is not None:
        # Two different claims about what is on disk; neither can stand in for
        # the other, so this is refused rather than resolved.
        raise ValueError("a post-hoc finalize is not a resume; pass one or the other")
    is_resuming = (resume is not None) or (resume_plan is not None)
    if not is_resuming and not _initial_run_dir_available(config):
        raise ValueError("run_dir is not empty or contains prior state; do not reset an existing run or its budget")
    launch_factories = config._launch_factories()
    registry = adapter_registry if adapter_registry is not None else default_evaluation_registry()
    registry.load_entry_points(entries=_selected_entries("multivac_rsi.adapters", config.adapter_plugins, config.package))
    factories = {}
    for entry in _resolve_runtime_entries(config.compute_plugins, config.package):
        factory = entry.load()
        if not callable(factory):
            raise TypeError("compute plugin must provide a backend factory")
        factories[entry.name] = factory
    resolver = ComputeBackendResolver(factories)
    setup = DefaultTaskSetup()
    if config.task_setup:
        setup = validate_setup(launch_factories["task_setup"](**thaw_json(config.task_setup_options)))
        if config.child_control:
            setup.budget_carved_by_parent = True
    # Checked here so a task setup that declares a research service it has not
    # been given refuses before the run directory exists at all, and checked
    # again after assembling (below) because the configured setup keeps the
    # configuration it is handed. Both calls are wanted: this one owns the
    # refusal, that one owns what the setup goes on holding. It is a read of
    # the configuration either way -- the required names must be present, and
    # the setup's own validator sees them -- so running it twice costs a second
    # read and nothing else.
    validate_research_bindings(setup,config)
    observation_plan, observation_checked = config.observation_preflight(package)
    bind_observation = getattr(setup, "bind_observation", None)
    if callable(bind_observation):
        bind_observation(observation_plan)
    invocation_levels = ()
    if config.invocation_levels:
        from multivac_rsi.eval_levels import load_invocation_level
        invocation_levels = tuple(load_invocation_level(thaw_json(row))
                                  for row in config.invocation_levels)
        if setup.evaluation_binding == "worker_ready":
            raise ValueError("this task setup binds evaluation itself; declare "
                             "invocation levels in its task_setup options")
    fork = None
    if (config.fork or config.nodes.get("record")) and not callable(getattr(setup, "before_agent", None)):
        raise ValueError("selected task setup has no startup node to record or start from")
    host = None
    service = None
    episode = None
    loop_report = {"report": None}
    mixed = {"loop": None}
    failed = False
    monitor_observer = None
    child_control = None
    report = None
    failure_type = None
    failure_frames = []
    failure_status = None
    failure_detail = {}
    failure_message = {}
    failure_stage = None
    infrastructure = None
    placement_timeout = None
    # Last thing before the first write, and the first thing under the lock:
    # take the directory, or refuse. A read-only check here would not do -- two
    # controllers seconds apart (an operator and a cron, or two of the planned
    # idempotent ``--resume-run``) both read "nobody is alive", and both then
    # bound an authority, rewrote task_spec.json and appended to the ledger of
    # one run. Whoever loses this raises before the ``try`` below, so it writes
    # nothing at all -- not even the ``runtime_failure.json`` a failure inside
    # the try would leave in a directory that is not its own.
    from multivac_rsi.run_takeover import claim_ownership, start_heartbeat
    limits = _ownership_limits(config)
    claim_ownership(config.run_dir, force=bool(force_takeover), limits=limits)
    heartbeat = None
    try:
        # Beating from here, not from the Host: everything between the claim and
        # the Host -- preparing the package, copying weights for a resume,
        # verifying images -- is time in which this directory is held, and an
        # unbeaten held directory reads as a dead controller to anyone on the
        # same host.
        heartbeat = start_heartbeat(config.run_dir, limits=limits)
        # Assembling comes after the claim and the first beat, and before any
        # lease. It writes a wheelhouse and a receipt into the run directory --
        # the measured one was 70 MB of wheels for a 1.8 GB image -- so before
        # the claim it would have written into a directory this controller does
        # not hold yet, and the controller that lost the race would have
        # written after all. It is minutes of work, so it also has to be inside
        # the beat: an unbeaten held directory reads as a dead controller.
        from multivac_rsi.image_assembly import assemble_run_images, has_image_assembly
        if has_image_assembly(config):
            # Once, before any lease: what "latest" meant is resolved, built on
            # the daemon this run's backend drives, probed and smoked, and from
            # here on the configuration holds one concrete image and one
            # concrete version per library -- exactly what a prebuilt run holds.
            config, _ = assemble_run_images(config)
        # These three read what resolution fills in, so they stay after it. The
        # rest of the launch checks above read only the package, the plugin
        # selections and their options, so they still run before the claim and
        # a configuration error there still leaves the directory untouched.
        #   * research_recovery.preflight_research -- reads config.training and
        #     config.inference (research_recovery.py:29).
        #   * task_setup.validate_research_bindings -- hands the whole
        #     configuration to the task setup's own validator, and the
        #     configured one keeps config.training and config.framework_images
        #     on itself for the rest of the run
        #     (task_setups/configured.py:727-730). Also run before the claim,
        #     where it owns the refusal; this call is what makes the setup hold
        #     the resolved configuration rather than the placeholder.
        #   * run_nodes.open_fork -- hashes config.to_dict() and compares it
        #     with the identity the source run recorded (run_nodes.py:320-324),
        #     which is written from the resolved configuration below.
        if resume is not None:
            from multivac_rsi.research_recovery import preflight_research
            preflight_research(config,registry,recover_running=resume.research_recovery=='tracked')
        validate_research_bindings(setup,config)
        if config.fork and resume is None:
            # A run resumed later already adopted its node; only a new run checks it.
            from multivac_rsi.run_nodes import open_fork
            fork = open_fork(config)
        # Creating the backend is itself a write: a local-process backend makes
        # its unit root inside the run directory. So it happens after the claim,
        # which is why the claim is the last statement before this ``try``.
        backend = resolver.create({"backend": config.backend, "options": config.backend_options})
        # A package-local task-evaluation plugin must be imported before its
        # setup's backend hook can inspect it. The package root is already
        # resolved and trusted at this point; no backend resource has been
        # allocated yet.
        bind_package_root = getattr(setup, "bind_package_root", None)
        if bind_package_root is not None:
            bind_package_root(config.package)
        _declare_run_secrets(config, setup)
        validate_backend=getattr(setup,'validate_backend',None)
        if validate_backend is not None:validate_backend(backend)
        if resume is not None and resume.research_recovery=='tracked':
            caps=backend.capabilities()
            if (caps.tracked_executions is not True or caps.retained_resources is not True
                or any(not callable(getattr(backend,name,None)) for name in
                    ('begin_execution','lookup_execution','observe_execution','cancel_execution','attach_resource'))):
                raise ValueError('tracked research recovery requires original executions and retained resources')
        configure_compute = getattr(setup, "configure_compute", None)
        if configure_compute is not None:
            configure_compute(resolver)
        if setup.evaluation_binding == "worker_ready" and config.transport != "compute_worker":
            raise ValueError("worker_ready task setup requires compute_worker transport")
        # Inside the long window, not at the end of it. Preparing a package
        # unpacks it and a resume copies weights into the run directory -- tens
        # of minutes, and the single most expensive thing a controller does
        # before it has a Host. Asked only once, after all of it, this check let
        # a controller taken over at the start of a 40-minute copy write the
        # whole 40 minutes into the successor's directory before stopping.
        _require_directory(heartbeat, "this run's task package was prepared")
        if resume is not None:
            for name in ('restore_agent','restore_worker'):
                if not callable(getattr(setup,name,None)):
                    raise ValueError('task setup does not support explicit restoration')
            restore_package=getattr(setup,'restore_package',None)
            package=restore_package(package,config.run_dir) if callable(restore_package) else setup.prepare_package(package)
        else:
            package = setup.prepare_package(package)
        _require_directory(heartbeat, "this run's framework images were verified")
        if config.framework_images:
            from multivac_rsi.framework_images import verify_run_images
            verify_run_images(thaw_json(config.framework_images), training=thaw_json(config.training),
                              inference=thaw_json(config.inference), evaluation=package.host.evaluation_config)
            from multivac_rsi.image_assembly import run_docker_argv, verify_unpushed_daemon
            receipt = thaw_json(config.framework_images)
            from multivac_rsi.image_assembly import unpushed_receipt_entries
            if unpushed_receipt_entries(receipt):
                # An endpoint string cannot tell one daemon from another behind
                # the same socket: a resumed run on another machine keeps the
                # endpoint and loses the image. Still before the first lease.
                verify_unpushed_daemon(receipt, docker_command=run_docker_argv(config))
        if package.host.evaluation_config and package.host.evaluation_config.final_targets and (
                'final' not in getattr(setup,'finalization_phases',()) or not callable(getattr(setup,'finalize',None))):
            raise ValueError('final evaluation targets require a selected finalization plugin')
        if package.host.run_intent.ownership != "agent_owned":
            raise ValueError("prepared task must retain agent_owned ownership")
        if config.transport == "local_process" and package.task_spec.isolation_label != "dev-open":
            raise ValueError("prepared local_process task must remain dev-open")
        # The prepared spec is the one the services will read, and this is the
        # last point before the Host where a refusal can still name what is
        # wrong: Host.create refuses the same pairing without saying which role
        # asked or what the backend lacks.
        from multivac_rsi.service_execution import validate_task_service_execution
        # Which file to edit, said in the refusal: the prepared spec carries
        # the mode whether the package declared it or this run's overrides did,
        # and those are different files -- one of them shared with every other
        # run of the same package. The policy decides that per role, from
        # whether the run's own override carried the ``mode`` key.
        validate_task_service_execution(
            package.task_spec, backend,
            run_overrides=(getattr(setup, "overrides", {}) or {}).get("service_execution"))
        # Everything above this line is the window the heartbeat thread was
        # added to cover -- preparing the package, copying weights for a resume,
        # verifying images -- and it is minutes to hours long. Checking only
        # after the Host was built meant a controller taken over during it still
        # built one: a Host binds the authority, rewrites ``task_spec.json`` and
        # opens the ledger of whatever directory it is given.
        _require_directory(heartbeat, "this run's Host was built")
        host = Host.from_task_package(package, backend, config.run_dir, adapter_registry=registry,
                                      defer_evaluation=setup.evaluation_binding == "worker_ready", resume=is_resuming,
                                      invocation_levels=invocation_levels)
        # The directory was claimed and has been beaten ever since; now that
        # there is a Host, start the tick that sweeps its leases for timeouts,
        # and give the heartbeat something to tell if ownership is ever lost.
        host.start_maintenance()
        _require_directory(heartbeat, "this run's maintenance started")
        from multivac_rsi.monitoring.runtime import RuntimeObserver
        monitor_observer = RuntimeObserver(host, limits=limits)
        # Bound before the heartbeat has anything to tell, and before the
        # observer's first write: the announcement happens exactly once, to
        # whatever is registered at that moment, so there is one callback here
        # and it stops both things -- the sweep and the observation. Two
        # callbacks could not work: the second registration was a no-op
        # whenever the first had already fired, and the observer then kept
        # replacing control/monitor_runtime.json in the successor's directory
        # every five seconds for the rest of the session.
        host.bind_runtime_observer(monitor_observer)
        monitor_observer.start()
        # ``notify``, not an assignment: if the beat has already found the
        # directory gone its thread has ended, and an assignment would register
        # the callback on a thread that will never read it again.
        heartbeat.notify(host.on_ownership_lost)
        _require_directory(heartbeat, "this run's observation started")
        host.run_config = config
        if is_resuming:
            eff_ext_wall_h = extend_wall_hours
            if eff_ext_wall_h is None and isinstance(resume_plan, Mapping):
                ext_s = resume_plan.get("extend_wall_s")
                if type(ext_s) in (int, float) and ext_s > 0:
                    eff_ext_wall_h = float(ext_s) / 3600.0
            eff_ext_att = extend_attempts
            if eff_ext_att is None and isinstance(resume_plan, Mapping):
                ext_a = resume_plan.get("extend_attempts")
                if type(ext_a) is int and ext_a > 0:
                    eff_ext_att = int(ext_a)
            host.resume_options = {
                "force_takeover": bool(force_takeover),
                "extend_wall_hours": eff_ext_wall_h,
                "extend_attempts": eff_ext_att,
            }
        if fork is not None:
            from multivac_rsi.run_nodes import begin_fork
            begin_fork(host, fork, config)
        # Bound whether or not the configuration sets storage limits: the
        # weight-set ceiling lives in the budget, and an empty limits map means
        # only that no byte limit refuses anything.
        from multivac_rsi.storage import StorageGuard
        host.bind_storage_guard(StorageGuard(
            host.run_dir, thaw_json(config.storage) if config.storage else {},
            host.trajectory_journal(),
            weight_sets=host.budget.spec.max_concurrent_weight_sets,
            object_store=config.artifact_object_store))
        link = parent_link_to_start(config, finalizing=finalize_only is not None)
        if link:
            from multivac_rsi.child_runs import ChildControlServer
            if link["purpose"] == "layer":
                from multivac_rsi.layer_link import IDLE_CLOCK_S, AgentProfile, BaseLayerAction, LayerLink
                # Seeded from wherever this run's profile comes from. The
                # profile replaces the files it was seeded with and leaves the
                # rest alone, so one seeded from nothing -- a self-iteration run
                # names no agent.harness_profile -- would keep a file that the
                # harness the layer above installs next does not have.
                host.layer_link = LayerLink(host, AgentProfile(host, config.agent.get("harness", "dsh"),
                                                               config.seeded_harness_profile))
                if not getattr(getattr(setup, "plugin", None), "is_layer", False):
                    # The base task run: its rounds are the stack's boundaries.
                    host.layer_link.index = 0
                    host.bind_layer_action(BaseLayerAction(host.layer_link, host, clock_s=IDLE_CLOCK_S))
                if is_resuming:
                    host.layer_link.reattach(reset_driver=True, sync_rounds=True)
            child_control = ChildControlServer(host, thaw_json(link),
                                               workdir=config.worker.get("workdir", "/workspace")).start()
        _require_directory(heartbeat, "the startup record was written")
        path = config.run_dir / "control" / "run_config.json"
        # Creation is exclusive. RunIntent remains the task authority; this
        # captures startup choices and is not represented as a hard ACL.
        if not is_resuming:
            with path.open("x", encoding="utf-8") as stream:
                json.dump(config.to_dict(), stream, ensure_ascii=False, indent=2)
                stream.write("\n")
            if observation_plan.declared:
                from multivac_rsi.observation import RECORD_PATH, run_record
                (config.run_dir / RECORD_PATH).write_text(
                    json.dumps(run_record(observation_plan, observation_checked), ensure_ascii=False, indent=2)
                    + "\n", encoding="utf-8")
                host.trajectory_journal().append("observation_resolved", **observation_plan.summary())
            if config.self_iteration:
                from multivac_rsi import self_iteration
                self_iteration.begin(host, thaw_json(config.self_iteration["section"]), thaw_json(config.self_iteration["state"]))
            stage = Path(setup.prepare_agent(host, package))
            episode=None
        elif resume is None:
            # In-place --resume-run or --fork-from continuation prepared by run_fork.
            restore_agent = getattr(setup, "restore_agent", None)
            if callable(restore_agent) and (
                (host.run_dir / "agent_stage/.rsi/opening_brief.md").is_file()
                or (host.run_dir / "workspace/.rsi/opening_brief.md").is_file()
            ):
                if "require_plugin_resume" in inspect.signature(restore_agent).parameters:
                    stage = Path(restore_agent(host, package, require_plugin_resume=False))
                else:
                    stage = Path(restore_agent(host, package))
            else:
                stage = Path(setup.prepare_agent(host, package))
            episode = None
        else:
            episode = resume.claim(config, restored)
            if restored.get("worker_continuation", True):
                stage = Path(setup.restore_agent(host, package))
                host.trajectory_journal().append('run_continuation_requested', session_id=restored['binding']['session_id'],
                    mode='native_checkpoint_new_worker', checkpoint_sha256=restored['checkpoint_sha256'],
                    input_seq=restored['input_seq'], prompt_sha256=restored['prompt_sha256'],
                    research_recovery=resume.research_recovery)
            else:
                if (host.run_dir / "agent_stage/.rsi/opening_brief.md").is_file() or getattr(setup, "evaluation_binding", None) == "startup":
                    stage = Path(setup.restore_agent(host, package))
                else:
                    stage = Path(setup.prepare_agent(host, package))
                host.trajectory_journal().append('run_continuation_requested', mode='configured_loop',
                    loop_checkpoint_sha256=restored.get('loop_checkpoint_sha256'),
                    research_recovery=resume.research_recovery)
        if not stage.is_dir():
            raise ValueError("task setup must provide an Agent staging directory")
        _require_directory(heartbeat, "the Agent session and its worker lease started")
        spec = AgentProcessSpec.from_mapping(thaw_json(config.agent))
        # A stack host (stack.host: platform) has no Agent: its main path is
        # the plugin's, and nothing below starts a session or a worker lease.
        agentless = getattr(getattr(setup, "plugin", None), "agentless", False) is True
        if agentless:
            host.trajectory_journal().append("stack_host_started", session="none")
            report = setup.run_agentless(host, package)
        elif config.driver_service:
            from multivac_rsi.managed_driver import prepare_managed_driver, shared_driver_offer
            options = thaw_json(config.driver_service.get('options', {}))
            factory = launch_factories["driver_service"]
            if config.follows_driver_selection and "follows_selection" in inspect.signature(factory).parameters:
                service = factory(**{**options, "follows_selection": True})
            else:
                service = factory(**options)
            host._managed_driver_service = service
            host._driver_service_options = dict(options)
            host._driver_service_follows_selection = bool(config.follows_driver_selection)
            spec = prepare_managed_driver(host, service, spec)
            if config.shares_driver_service:
                # What every run this one starts is served. Whoever starts a
                # run hands it on, one hop at a time, so the same code serves
                # any depth (``multivac_rsi.child_runs``).
                host.shared_driver = shared_driver_offer(options, spec, service,
                                                         holder_run_dir=config.run_dir)
                # The service itself, so a start can ask it what it serves
                # *now* and refuse to hand on an offer that has gone stale.
                host.shared_driver_service = service
            if config.self_iteration:
                from multivac_rsi import self_iteration
                self_iteration.attach_driver(host, service, thaw_json(config.self_iteration["state"]))
        elif config.served_driver:
            from multivac_rsi.managed_driver import attach_served_driver
            served = thaw_json(config.served_driver)
            spec, service = attach_served_driver(host, served, spec)
            # Passed on unchanged: the holder is the run that holds it, however
            # many hops down this one sits.
            host.shared_driver = served
            if config.self_iteration:
                from multivac_rsi import self_iteration
                # The same comparison a run makes of its own service: the
                # weights served must be this generation's, or the generation
                # is not the thing being measured.
                self_iteration.attach_driver(host, service, thaw_json(config.self_iteration["state"]))
        elif config.self_iteration:
            from multivac_rsi import self_iteration
            self_iteration.attach_external_driver(host, thaw_json(config.self_iteration["state"]))
        if agentless:
            pass
        elif config.transport == "local_process":
            if stage.resolve() != host.workspace.resolve():
                raise ValueError("local_process setup must prepare the Host workspace")
            if config.training:
                from multivac_rsi.training_launch import bind_configured_training
                bind_configured_training(host,thaw_json(config.training),registry,
                    sequence_bound=config.training_sequence_bound(setup))
            if config.inference:
                from multivac_rsi.inference_launch import bind_configured_inference
                bind_configured_inference(host,thaw_json(config.inference),registry)
            if mixed_mode:
                from multivac_rsi.loop_host import load_loop_checkpoint, load_loop_summary_report, loop_is_finished
                if is_resuming and loop_is_finished(config.run_dir):
                    loop_report["report"] = load_loop_summary_report(config.run_dir)
                else:
                    from multivac_rsi.loop_session import MixedLoop
                    ckpt = load_loop_checkpoint(config.run_dir) if is_resuming else None
                    opening_sent = bool(ckpt.get("session_opening_sent")) if ckpt else False
                    mixed["loop"] = MixedLoop(
                        host, config, setup=setup, structure=loop_structure,
                        opening_sent=opening_sent, resume=is_resuming,
                    ).start()
            elif not loop_structure.is_agent_driven:
                # The declared laps execute on the platform's runner, through
                # the run's registered resources; the Agent session that
                # follows keeps every free position (multivac_rsi.loop_host).
                from multivac_rsi.loop_host import run_configured_loop
                loop_report["report"] = run_configured_loop(host, config, setup=setup,
                                                            structure=loop_structure,
                                                            resume=is_resuming)
            try:
                report = run_agent_process(host, spec)
            finally:
                if mixed["loop"] is not None:
                    mixed["loop"].session.session_ended()
        else:
            from multivac_rsi.agent_worker import run_configured_worker
            #: The startup seconds the first lease inherited, before any wall
            #: bound was folded into them. A replacement recomputes the bound
            #: against the wall as it is then, from this same base.
            startup: dict = {'inherited': None, 'lease_wall_at': None}
            worker_started_at = time.monotonic()
            replacement_state: dict = {}
            active_session_wall: dict = {'timeout_s': spec.timeout_s, 'inherited_applied': False}
            is_layer_run = getattr(getattr(setup, 'plugin', None), 'is_layer', False) is True

            def _pin_pre_activation_checkpoint():
                import tempfile
                from multivac_rsi.harness_engine import exports_native_checkpoint
                from multivac_rsi.runner.native_checkpoint import validate_native_checkpoint
                from multivac_rsi.runner.trace_evidence import credential_values
                from multivac_rsi.trace_retention import CHECKPOINT_SNAPSHOT_REL
                if spec.evidence.native_checkpoint == 'disabled' or not exports_native_checkpoint(spec.harness):
                    return None
                evid = host.run_dir / 'agent_process'
                ckpt_dir = evid / 'native_checkpoint'
                if evid.is_symlink() or ckpt_dir.is_symlink() or not ckpt_dir.is_dir():
                    return None
                snapshot = ckpt_dir / CHECKPOINT_SNAPSHOT_REL
                target = ckpt_dir / 'native_checkpoint.tar.gz'
                pinned = ckpt_dir / 'pre_activation.tar.gz'
                if pinned.is_symlink():
                    return None
                worker_env = {**(config.worker.get('env') or {}), **(spec.env or {})}
                secrets = credential_values(worker_env)
                expected_workdir = str(config.worker.get('workdir') or '/workspace')
                for candidate in (snapshot, target):
                    if not candidate.is_file() or candidate.is_symlink():
                        continue
                    tmp_path = None
                    try:
                        raw = candidate.read_bytes()
                        fd, tmp_name = tempfile.mkstemp(
                            prefix='.pre_activation.', suffix='.tar.gz.tmp', dir=ckpt_dir,
                        )
                        tmp_path = Path(tmp_name)
                        os.fchmod(fd, 0o600)
                        with os.fdopen(fd, 'wb') as stream:
                            stream.write(raw)
                        accepted = validate_native_checkpoint(
                            tmp_path,
                            session_id=spec.session_id,
                            max_bytes=spec.evidence.max_bytes,
                            secrets=secrets,
                            engine=spec.harness,
                        )
                        accepted_cwd = accepted.get('cwd') or (accepted.get('metadata') or {}).get('cwd')
                        if accepted_cwd is not None and accepted_cwd != expected_workdir:
                            tmp_path.unlink(missing_ok=True)
                            continue
                        if pinned.is_symlink():
                            tmp_path.unlink(missing_ok=True)
                            return None
                        os.replace(tmp_path, pinned)
                        return {'path': str(pinned), 'accepted': accepted}
                    except Exception:  # noqa: BLE001 - clean temp and fall back to target
                        if tmp_path is not None:
                            tmp_path.unlink(missing_ok=True)
                        continue
                return None

            def _wire_checkpoint_pinner():
                if is_layer_run and resume is None:
                    from multivac_rsi.harness_engine import exports_native_checkpoint
                    requires_native_checkpoint = (
                        exports_native_checkpoint(spec.harness)
                        and spec.evidence.native_checkpoint != 'disabled'
                    )
                    coordinator = getattr(getattr(host, '_layer_action', None), 'coordinator', None)
                    if coordinator is not None:
                        if callable(getattr(coordinator, 'set_checkpoint_pinner', None)):
                            coordinator.set_checkpoint_pinner(_pin_pre_activation_checkpoint)
                        if callable(getattr(coordinator, 'set_fresh_session_recovery', None)):
                            coordinator.set_fresh_session_recovery(not requires_native_checkpoint)
            def on_ready(compute, lease):
                entered = time.monotonic()
                startup['ready_at'] = entered
                startup['lease_wall_at'] = time.time()
                inherited = _on_ready(compute, lease)
                startup['inherited'] = inherited
                reserve = config.loop_deadline_reserve_s()
                if reserve is None or getattr(host, "budget", None) is None:
                    return inherited
                from multivac_rsi.agent_cpu import default_session_grace_s
                grace = spec.session_grace_s if spec.session_grace_s is not None else default_session_grace_s(spec.timeout_s)
                # The session's command now runs its grace past the session's
                # limit, so the limit must end a grace before the wall's reserve:
                # the wall left is counted less the grace, and with nothing left
                # the session gets no time (its deadline already passed) and the
                # grace to report in.
                remaining = host.budget.remaining().wall_s
                return _session_spent_with_reserve(
                    timeout_s=spec.timeout_s, grace_s=0, elapsed_s=time.monotonic() - entered,
                    remaining_wall_s=None if remaining is None else remaining - grace,
                    reserve_s=reserve, inherited=inherited)
            def _on_ready(compute, lease):
                if not is_resuming:
                    if config.self_iteration:
                        from multivac_rsi import self_iteration
                        self_iteration.seed_harness(thaw_json(config.self_iteration["state"]),
                                                    Path(compute.host_mount_path(lease)), spec.harness)
                    if config.harness_profile is not None:
                        from multivac_rsi.self_iteration import install_harness
                        install_harness(config.harness_profile, Path(compute.host_mount_path(lease)), spec.harness)
                    setup.bind_worker(host, package, compute, lease)
                    _wire_checkpoint_pinner()
                elif resume is None:
                    # In-place --resume-run or --fork-from on a fresh compute_worker lease:
                    # seed scaffolding, overlay staged attempt workspace without wiping it,
                    # and open the evaluation broker with resume=True.
                    if config.self_iteration:
                        from multivac_rsi import self_iteration
                        self_iteration.seed_harness(thaw_json(config.self_iteration["state"]),
                                                    Path(compute.host_mount_path(lease)), spec.harness)
                    if config.harness_profile is not None:
                        from multivac_rsi.self_iteration import install_harness
                        install_harness(config.harness_profile, Path(compute.host_mount_path(lease)), spec.harness)
                    bind_resume = getattr(setup, "bind_worker_for_resume", None)
                    if callable(bind_resume):
                        bind_resume(host, package, compute, lease)
                    else:
                        setup.restore_worker(host, package, compute, lease)
                    _wire_checkpoint_pinner()
                else:
                    if resume.workspace is not None and Path(compute.host_mount_path(lease)).resolve()!=resume.workspace.resolve():
                        raise ValueError('restored Compute workspace differs')
                    setup.restore_worker(host,package,compute,lease)
                bind_derived = getattr(setup, "bind_derived_observation", None)
                if callable(bind_derived):
                    # Agent-defined observation channels (multivac_rsi.observation.derived).
                    bind_derived(host, spec)
                _require_configured_evaluation(host, before="Agent execution")
                if config.training:
                    from multivac_rsi.training_launch import bind_configured_training
                    bind_configured_training(host,thaw_json(config.training),registry,
                        sequence_bound=config.training_sequence_bound(setup),
                        restore_running=resume is not None and resume.research_recovery=='tracked')
                if config.inference:
                    from multivac_rsi.inference_launch import bind_configured_inference
                    bind_configured_inference(host,thaw_json(config.inference),registry,
                        restore_running=resume is not None and resume.research_recovery=='tracked')
                inherited = None if is_resuming else _startup_node(host, package, setup, config, fork, stage, lease)
                # Authority is frozen earlier; this distinct marker means the
                # worker lease and selected evaluator were actually bound.
                # It does not claim a model turn, candidate or completed run.
                marker = (episode if episode is not None else config.run_dir/'control')/'agent_lease_ready.json'
                if marker.is_symlink() or (marker.exists() and not (is_resuming and resume is None)):
                    raise ValueError("agent lease readiness was already recorded")
                temporary = marker.with_suffix(".tmp")
                with temporary.open("x", encoding="utf-8") as stream:
                    ready={"schema_version": "multivac_rsi.agent_lease_ready.v1",
                               "session_id": spec.session_id, "lease_id": str(lease),
                               "evaluation_bound": True}
                    if backend.capabilities().retained_workspace_restore:
                        ready['workspace']={'host_root':str(compute.host_mount_path(lease)),
                                            'agent_root':compute.agent_mount_path(lease)}
                    json.dump(ready, stream, sort_keys=True)
                    stream.write("\n")
                os.replace(temporary, marker)
                if mixed_mode:
                    from multivac_rsi.loop_host import load_loop_checkpoint, load_loop_summary_report, loop_is_finished
                    if is_resuming and loop_is_finished(config.run_dir):
                        loop_report["report"] = load_loop_summary_report(config.run_dir)
                    else:
                        from multivac_rsi.loop_session import MixedLoop
                        ckpt = load_loop_checkpoint(config.run_dir) if is_resuming else None
                        opening_sent = bool(ckpt.get("session_opening_sent")) if ckpt else False
                        mixed["loop"] = MixedLoop(
                            host, config, setup=setup, structure=loop_structure,
                            opening_sent=opening_sent, resume=is_resuming,
                        ).start()
                elif not loop_structure.is_agent_driven:
                    # Evaluation is bound and the lease is held: the declared
                    # laps run now, before the Agent session starts, so the
                    # Agent keeps the free positions and finds the lap record
                    # under <run_dir>/loop/ (multivac_rsi.loop_host).
                    from multivac_rsi.loop_host import run_configured_loop
                    try:
                        loop_report["report"] = run_configured_loop(host, config, setup=setup,
                                                                    structure=loop_structure,
                                                                    resume=is_resuming)
                    except Exception as error:
                        # The worker is in its task setup, but what failed is
                        # the loop: name it so (agent_cpu.SESSION_FAILURE_STOPS).
                        from multivac_rsi.agent_cpu import mark_failure_stage
                        raise mark_failure_stage(error, "configured_loop")
                return inherited
            def _retained_workspace():
                """This run's workspace, read from the run directory.

                Written when the worker lease was bound
                (``control/agent_lease_ready.json``), so a replacement does not
                need the lost worker to say where the run's own files are.
                """
                marker = (episode if episode is not None else config.run_dir / 'control') / 'agent_lease_ready.json'
                recorded = json.loads(marker.read_text(encoding='utf-8')).get('workspace') or {}
                retained = recorded.get('host_root')
                if not retained:
                    raise ValueError('this run recorded no retained workspace to bind a replacement to')
                return Path(retained)

            def _replacement_wall():
                """What the wall still allows a replacement session, and its parts.

                One computation for both the refusal and the bound, so the lease
                this run takes and the session it then allows cannot disagree.
                The reserve is the armed loop deadline's where there is one, and
                otherwise what any run keeps back for its own finalization.
                """
                from multivac_rsi.agent_cpu import (default_session_grace_s,
                                                    replacement_session_allowance_s)
                budget = getattr(host, 'budget', None)
                left = None if budget is None else budget.remaining().wall_s
                reserve = config.loop_deadline_reserve_s()
                if reserve is None and left is not None:
                    from multivac_rsi.spec import finalization_reserve_s
                    reserve = finalization_reserve_s(left)
                grace = (spec.session_grace_s if spec.session_grace_s is not None
                         else default_session_grace_s(spec.timeout_s))
                return left, reserve, grace, replacement_session_allowance_s(
                    remaining_wall_s=left, reserve_s=reserve, grace_s=grace)

            def _on_replacing(compute):
                """Prepare a fresh lease for this run, or refuse and say why.

                The wall is asked first: a replacement that cannot finish is
                worse than the honest ending, because it spends the reserve this
                run's own finalization needs and reports no more than the
                refusal would have.
                """
                from multivac_rsi.agent_cpu import (replacement_attempt_cost_s,
                                                     replacement_is_affordable)
                from multivac_rsi.compute.lease import Role
                replacement_state.clear()
                replacement_state['stage'] = 'staging'
                role = Role(config.worker.get('role', 'agent'))
                left, reserve, grace, allowed = _replacement_wall()
                # This run's own resolved bound, asked of the gateway rather
                # than of the ``compute`` client this hook is handed: that
                # client is the one interface the Agent sees and deliberately
                # carries nothing about queues, while ``host.gateway`` resolves
                # the per-unit, per-run and per-site levels over the role's
                # default (``run_config`` already reads it for active leases).
                placement = host.gateway.placement_timeout_s(role)
                cost = replacement_attempt_cost_s(placement_timeout_s=placement)
                if not replacement_is_affordable(allowance_s=allowed, attempt_cost_s=cost):
                    raise ValueError(
                        'the run wall leaves no time for a replacement worker that could run '
                        'before this run finalizes: %.0f s left, %.0f s reserved, %.0f s of '
                        'session grace, and one attempt costs %.0f s before its session starts '
                        '(%.0f s placement timeout for role %s, %.0f s for the copy back)'
                        % (float(left), float(reserve or 0.0), float(grace), cost,
                           float(placement), role.value, cost - float(placement)))
                compute.prepare_workspace_restore(_retained_workspace(), role)

            def _validate_staged_start_paths(stage_dir) -> None:
                if stage_dir is None:
                    return
                stage_root = Path(stage_dir)
                if stage_root.is_symlink():
                    raise ValueError('stage_dir cannot be a symlink')
                rsi_dir = stage_root / '.rsi'
                if rsi_dir.is_symlink():
                    raise ValueError('staged .rsi directory cannot be a symlink')
                if (rsi_dir / 'start.json').is_symlink():
                    raise ValueError('staged .rsi/start.json cannot be a symlink')

            def _archive_native_resume_receipt(retained_ws: Path, attempt: int) -> None:
                retained_ws = Path(retained_ws)
                if retained_ws.is_symlink():
                    raise ValueError('retained workspace cannot be a symlink')
                rsi_dir = retained_ws / '.rsi'
                if rsi_dir.is_symlink():
                    raise ValueError('retained workspace .rsi cannot be a symlink')
                receipt = rsi_dir / 'native_resume_receipt.json'
                if receipt.is_symlink():
                    raise ValueError('native resume receipt cannot be a symlink')
                if receipt.exists() and not receipt.is_file():
                    raise ValueError('native resume receipt must be a regular file')
                if receipt.is_file():
                    archived = rsi_dir / f'native_resume_receipt.attempt-{attempt}.json'
                    if archived.is_symlink():
                        raise ValueError('archived native resume receipt cannot be a symlink')
                    suffix = 1
                    while archived.exists() or archived.is_symlink():
                        if archived.is_symlink():
                            raise ValueError('archived native resume receipt cannot be a symlink')
                        archived = rsi_dir / f'native_resume_receipt.attempt-{attempt}-{suffix}.json'
                        suffix += 1
                    os.replace(receipt, archived)

            def _sync_checkpoint_to_workspace(archive: Path, retained_ws: Path, *, verified: dict) -> None:
                from pathlib import PurePosixPath
                import hashlib
                import tarfile
                from multivac_rsi.loop_patch import atomic_write
                retained_ws = Path(retained_ws)
                if retained_ws.is_symlink():
                    raise ValueError('retained workspace cannot be a symlink')
                rel = PurePosixPath(verified['session_relative_path'])
                cursor = retained_ws
                for segment in ('harness', spec.harness, 'profile', *rel.parts[:-1]):
                    cursor = cursor / segment
                    if cursor.is_symlink():
                        raise ValueError('retained checkpoint path cannot traverse symlinks')
                    cursor.mkdir(exist_ok=True)
                dest = cursor / rel.name
                if dest.is_symlink():
                    raise ValueError('retained checkpoint file cannot be a symlink')
                if dest.is_file() and hashlib.sha256(dest.read_bytes()).hexdigest() == verified['session_sha256']:
                    return
                with tarfile.open(archive, 'r:gz') as tar:
                    raw = tar.extractfile(rel.as_posix()).read()
                if hashlib.sha256(raw).hexdigest() != verified['session_sha256']:
                    raise ValueError('checkpoint archive content changed after validation')
                atomic_write(dest, raw, mode=0o600)

            def _on_session_replacing(compute, info):
                """Validate layer-session recovery invariants and prepare a replacement lease."""
                from multivac_rsi.budget import LedgerKind
                from multivac_rsi.controller_stop import stop_requested
                from multivac_rsi.harness_engine import exports_native_checkpoint
                from multivac_rsi.runner.native_checkpoint import validate_native_checkpoint
                from multivac_rsi.runner.trace_evidence import credential_values
                from multivac_rsi.trace_retention import CHECKPOINT_SNAPSHOT_REL, accept_native_checkpoint_snapshot
                if stop_requested():
                    raise RuntimeError('controller stop requested; refusing session lease replacement')
                coordinator = getattr(getattr(host, '_layer_action', None), 'coordinator', None)
                if coordinator is None or not callable(getattr(coordinator, 'recovery_state', None)):
                    raise RuntimeError('layer coordinator is unavailable; refusing session lease replacement')
                coord_ctx = (
                    coordinator.recovery_context()
                    if callable(getattr(coordinator, 'recovery_context', None))
                    else {
                        'state': coordinator.recovery_state(),
                        'completed_activations': 1 if coordinator.recovery_state() == 'idle_between' else 0,
                    }
                )
                coord_state = coord_ctx['state']
                if coord_state == 'active':
                    raise ValueError('layer coordinator has an active open activation; refusing session lease replacement')
                elapsed_s = max(0.0, time.monotonic() - (startup.get('ready_at') or worker_started_at))
                inherited_s = float(startup['inherited']) if type(startup.get('inherited')) in (int, float) and startup['inherited'] > 0 else 0.0
                remaining_spec_s = float(spec.timeout_s) - elapsed_s - inherited_s
                _left, _reserve, _grace, allowed = _replacement_wall()
                if remaining_spec_s <= 0:
                    raise ValueError('session timeout_s has no remaining time for replacement')
                new_timeout_s = int(min(remaining_spec_s, allowed)) if allowed is not None else int(remaining_spec_s)
                if new_timeout_s < 1:
                    raise ValueError('remaining session wall is too small for replacement')
                from multivac_rsi.detached_session import UnitUnresponsiveError
                err = info.get('error')
                unresponsive = dict(err.evidence) if isinstance(err, UnitUnresponsiveError) else None
                failed_lease = getattr(err, 'rsi_worker_lost_lease', None)
                recovery_budget = (
                    dict(info['recovery_budget'])
                    if isinstance(info.get('recovery_budget'), Mapping)
                    else None
                )
                requires_native_checkpoint = (
                    exports_native_checkpoint(spec.harness)
                    and spec.evidence.native_checkpoint != 'disabled'
                )
                evid = Path(info.get('evidence_dir') or (host.run_dir / 'agent_process'))
                attempt = int(info.get('attempt') or 1)
                completed_acts = int(coord_ctx.get('completed_activations') or 0)
                handled_round = coord_ctx.get('handled_round')

                def _prepare_no_checkpoint_replacement(
                    *,
                    fresh_session: bool,
                    activation_key: str | None = None,
                    prepare_active_retry=None,
                ) -> dict:
                    _validate_staged_start_paths(info.get('stage_dir'))
                    if fresh_session:
                        _archive_prior_native_trace(evid, attempt)
                    _on_replacing(compute)
                    active_session_wall['timeout_s'] = new_timeout_s
                    active_session_wall['inherited_applied'] = True
                    recovery_mode = 'fresh_session' if fresh_session else 'initial'
                    fresh_recovery = (
                        {
                            'attempt': attempt,
                            'completed_activations': completed_acts,
                            'handled_round': handled_round,
                            'coord_state': coord_state,
                        }
                        if fresh_session
                        else None
                    )
                    replacement_state.clear()
                    replacement_state.update(
                        stage='session',
                        timeout_s=new_timeout_s,
                        failed_lease=failed_lease,
                        restored_checkpoint=False,
                        recovery_mode=recovery_mode,
                        completed_activations=completed_acts,
                        unresponsive=unresponsive,
                        recovery_budget=recovery_budget,
                        activation_key=activation_key,
                    )
                    patch = {
                        'timeout_s': new_timeout_s,
                        'stage_metadata_only': True,
                        'opening_sent': False,
                        'native_session_restore': None,
                        'fresh_session': fresh_session,
                        'fresh_session_recovery': fresh_recovery,
                    }
                    if activation_key is not None:
                        patch['activation_key'] = activation_key
                    if prepare_active_retry is not None:
                        patch['prepare_active_retry'] = prepare_active_retry
                    return patch

                if coord_state == 'active_uncommitted':
                    act_id = str(coord_ctx.get('activation_id') or '').strip()
                    b_seq = coord_ctx.get('boundary_seq')
                    act_key = f"{act_id}:{b_seq if b_seq is not None else coord_ctx.get('round')}"
                    act_retries = int((info.get('activation_retries') or {}).get(act_key, 0))
                    act_max = info.get('activation_max_retries')
                    if act_max is not None and act_retries >= int(act_max):
                        cap_err = ValueError(
                            f'activation {act_key} exhausted per-activation retry limit ({act_retries}/{act_max})'
                        )
                        cap_err.recovery_reason = 'activation_retry_exhausted'
                        cap_err.activation_key = act_key
                        raise cap_err
                    if completed_acts == 0 or not requires_native_checkpoint:
                        if callable(getattr(coordinator, 'validate_active_retry', None)):
                            coordinator.validate_active_retry(act_id)
                        return _prepare_no_checkpoint_replacement(
                            fresh_session=not requires_native_checkpoint,
                            activation_key=act_key,
                            prepare_active_retry=lambda: coordinator.prepare_active_retry(
                                act_id, retry_number=act_retries + 1
                            ),
                        )
                    ckpt_dir = evid / 'native_checkpoint'
                    if evid.is_symlink() or ckpt_dir.is_symlink() or not ckpt_dir.is_dir():
                        raise ValueError('native checkpoint directory is missing or symlinked')
                    pre_ckpt = coord_ctx.get('pre_activation_checkpoint')
                    pinned_raw = pre_ckpt.get('path') if isinstance(pre_ckpt, Mapping) else None
                    if not pinned_raw:
                        raise ValueError('pinned pre-activation checkpoint is missing for active_uncommitted recovery')
                    pinned_path = Path(str(pinned_raw))
                    if pinned_path.parent.is_symlink() or pinned_path.is_symlink() or not pinned_path.is_file():
                        raise ValueError('pinned pre-activation checkpoint is missing or symlinked')
                    if pinned_path.resolve().parent != ckpt_dir.resolve():
                        raise ValueError('pinned pre-activation checkpoint does not reside in expected native_checkpoint directory')
                    secrets = credential_values(info.get('env') or {**(config.worker.get('env') or {}), **(spec.env or {})})
                    accepted = validate_native_checkpoint(
                        pinned_path,
                        session_id=spec.session_id,
                        max_bytes=spec.evidence.max_bytes,
                        secrets=secrets,
                    )
                    expected_workdir = str(config.worker.get('workdir') or '/workspace')
                    if accepted.get('cwd') != expected_workdir:
                        raise ValueError('pinned pre-activation checkpoint working directory differs from configured worker workdir')
                    if callable(getattr(coordinator, 'validate_active_retry', None)):
                        coordinator.validate_active_retry(act_id)
                    retained_ws = _retained_workspace()
                    _validate_staged_start_paths(info.get('stage_dir'))
                    _sync_checkpoint_to_workspace(pinned_path, retained_ws, verified=accepted)
                    _archive_native_resume_receipt(retained_ws, attempt)
                    _on_replacing(compute)
                    active_session_wall['timeout_s'] = new_timeout_s
                    active_session_wall['inherited_applied'] = True
                    replacement_state.clear()
                    replacement_state.update(
                        stage='session',
                        timeout_s=new_timeout_s,
                        failed_lease=failed_lease,
                        restored_checkpoint=accepted.get('archive_sha256') or accepted.get('session_sha256'),
                        recovery_mode='native_checkpoint',
                        unresponsive=unresponsive,
                        recovery_budget=recovery_budget,
                        activation_key=act_key,
                    )
                    return {
                        'timeout_s': new_timeout_s,
                        'stage_metadata_only': True,
                        'opening_sent': True,
                        'activation_key': act_key,
                        'prepare_active_retry': lambda: coordinator.prepare_active_retry(
                            act_id, retry_number=act_retries + 1
                        ),
                        'native_session_restore': {
                            'session_id': accepted['session_id'],
                            'session_relative_path': accepted['session_relative_path'],
                            'session_sha256': accepted['session_sha256'],
                            'minimum_seq': accepted['minimum_seq'],
                        },
                        'fresh_session': False,
                        'fresh_session_recovery': None,
                    }
                had_turns = (coord_state == 'idle_between')
                if not had_turns and getattr(host, 'ledger', None) is not None:
                    for kind in (LedgerKind.LLM, LedgerKind.LLM_REQUEST):
                        if any(isinstance(entry.data, dict) and entry.data.get('purpose') == 'agent'
                               for entry in host.ledger.of_kind(kind)):
                            had_turns = True
                            break
                if not had_turns:
                    return _prepare_no_checkpoint_replacement(fresh_session=False)
                if not requires_native_checkpoint:
                    if coord_state != 'idle_between':
                        raise ValueError(
                            f'harness {spec.harness!r} cannot recover mid-session after billed upper turns in state {coord_state!r}'
                        )
                    return _prepare_no_checkpoint_replacement(fresh_session=True)
                ckpt_dir = evid / 'native_checkpoint'
                secrets = credential_values(info.get('env') or {})
                snapshot = ckpt_dir / CHECKPOINT_SNAPSHOT_REL
                target = ckpt_dir / 'native_checkpoint.tar.gz'
                if snapshot.is_symlink():
                    raise ValueError('native checkpoint snapshot cannot be a symlink')
                if snapshot.is_file() and not snapshot.is_symlink():
                    validate_native_checkpoint(snapshot, session_id=spec.session_id, max_bytes=spec.evidence.max_bytes, secrets=secrets)
                    if target.is_symlink():
                        raise ValueError('native checkpoint target cannot be a symlink')
                    if target.exists():
                        target.unlink()
                    accepted = accept_native_checkpoint_snapshot(ckpt_dir, session_id=spec.session_id, spec=spec.evidence, secrets=secrets)
                    if accepted is None:
                        raise ValueError('native checkpoint snapshot could not be accepted for session recovery')
                elif target.is_file() and not target.is_symlink():
                    accepted = validate_native_checkpoint(target, session_id=spec.session_id, max_bytes=spec.evidence.max_bytes, secrets=secrets)
                else:
                    raise ValueError('session had completed turns but no verified native checkpoint is available for recovery')
                expected_workdir = str(config.worker.get('workdir') or '/workspace')
                if accepted.get('cwd') != expected_workdir:
                    raise ValueError('native checkpoint working directory differs from configured worker workdir')
                retained_ws = _retained_workspace()
                _validate_staged_start_paths(info.get('stage_dir'))
                _sync_checkpoint_to_workspace(target, retained_ws, verified=accepted)
                _archive_native_resume_receipt(retained_ws, attempt)
                _on_replacing(compute)
                active_session_wall['timeout_s'] = new_timeout_s
                active_session_wall['inherited_applied'] = True
                replacement_state.clear()
                replacement_state.update(
                    stage='session',
                    timeout_s=new_timeout_s,
                    failed_lease=failed_lease,
                    restored_checkpoint=accepted.get('archive_sha256') or accepted.get('session_sha256'),
                    recovery_mode='native_checkpoint',
                    unresponsive=unresponsive,
                    recovery_budget=recovery_budget,
                    activation_key=None,
                )
                return {
                    'timeout_s': new_timeout_s,
                    'stage_metadata_only': True,
                    'opening_sent': True,
                    'native_session_restore': {
                        'session_id': accepted['session_id'],
                        'session_relative_path': accepted['session_relative_path'],
                        'session_sha256': accepted['session_sha256'],
                        'minimum_seq': accepted['minimum_seq'],
                    },
                    'fresh_session': False,
                    'fresh_session_recovery': None,
                }

            def _on_leaf_session_replacing(compute, info):
                """Replace a lost leaf (non-layer) worker lease on the same retained workspace.

                Preserves all workspace files, evaluation history, and any in-flight
                Host-managed training/evaluation jobs. Restores a verified native
                checkpoint when available; otherwise starts a clean continuation
                session on the exact same retained workspace.
                """
                from multivac_rsi.controller_stop import stop_requested
                from multivac_rsi.harness_engine import exports_native_checkpoint
                from multivac_rsi.runner.native_checkpoint import validate_native_checkpoint
                from multivac_rsi.runner.trace_evidence import credential_values
                from multivac_rsi.trace_retention import CHECKPOINT_SNAPSHOT_REL, accept_native_checkpoint_snapshot
                if stop_requested():
                    raise RuntimeError("controller stop requested; refusing session lease replacement")
                elapsed_s = max(0.0, time.monotonic() - (startup.get("ready_at") or worker_started_at))
                inherited_s = (
                    float(startup["inherited"])
                    if type(startup.get("inherited")) in (int, float) and startup["inherited"] > 0
                    else 0.0
                )
                remaining_spec_s = float(spec.timeout_s) - elapsed_s - inherited_s
                _left, _reserve, _grace, allowed = _replacement_wall()
                if remaining_spec_s <= 0:
                    raise ValueError("session timeout_s has no remaining time for replacement")
                new_timeout_s = int(min(remaining_spec_s, allowed)) if allowed is not None else int(remaining_spec_s)
                if new_timeout_s < 1:
                    raise ValueError("remaining session wall is too small for replacement")
                from multivac_rsi.detached_session import UnitUnresponsiveError
                err = info.get("error")
                unresponsive = dict(err.evidence) if isinstance(err, UnitUnresponsiveError) else None
                failed_lease = getattr(err, "rsi_worker_lost_lease", None)
                recovery_budget = (
                    dict(info["recovery_budget"])
                    if isinstance(info.get("recovery_budget"), Mapping)
                    else None
                )
                evid = Path(info.get("evidence_dir") or (host.run_dir / "agent_process"))
                attempt = int(info.get("attempt") or 1)
                _validate_staged_start_paths(info.get("stage_dir"))

                can_try_checkpoint = (
                    exports_native_checkpoint(spec.harness)
                    and spec.evidence.native_checkpoint != "disabled"
                )
                accepted = None
                target = evid / "native_checkpoint" / "native_checkpoint.tar.gz"
                if can_try_checkpoint:
                    ckpt_dir = evid / "native_checkpoint"
                    snapshot = ckpt_dir / CHECKPOINT_SNAPSHOT_REL
                    if snapshot.is_symlink() or target.is_symlink():
                        raise ValueError("native checkpoint path cannot be a symlink")
                    secrets = credential_values(info.get("env") or {})
                    if snapshot.is_file():
                        validate_native_checkpoint(
                            snapshot,
                            session_id=spec.session_id,
                            max_bytes=spec.evidence.max_bytes,
                            secrets=secrets,
                        )
                        if target.exists():
                            target.unlink()
                        accepted = accept_native_checkpoint_snapshot(
                            ckpt_dir,
                            session_id=spec.session_id,
                            spec=spec.evidence,
                            secrets=secrets,
                        )
                    elif target.is_file():
                        accepted = validate_native_checkpoint(
                            target,
                            session_id=spec.session_id,
                            max_bytes=spec.evidence.max_bytes,
                            secrets=secrets,
                        )
                    expected_workdir = str(config.worker.get("workdir") or "/workspace")
                    if accepted is not None and accepted.get("cwd") != expected_workdir:
                        accepted = None

                if accepted is not None:
                    retained_ws = _retained_workspace()
                    _sync_checkpoint_to_workspace(target, retained_ws, verified=accepted)
                    _archive_native_resume_receipt(retained_ws, attempt)
                    _on_replacing(compute)
                    active_session_wall["timeout_s"] = new_timeout_s
                    active_session_wall["inherited_applied"] = True
                    replacement_state.clear()
                    replacement_state.update(
                        stage="session",
                        timeout_s=new_timeout_s,
                        failed_lease=failed_lease,
                        restored_checkpoint=accepted.get("archive_sha256") or accepted.get("session_sha256"),
                        recovery_mode="native_checkpoint",
                        unresponsive=unresponsive,
                        recovery_budget=recovery_budget,
                        activation_key=None,
                    )
                    return {
                        "timeout_s": new_timeout_s,
                        "stage_metadata_only": True,
                        "opening_sent": True,
                        "native_session_restore": {
                            "session_id": accepted["session_id"],
                            "session_relative_path": accepted["session_relative_path"],
                            "session_sha256": accepted["session_sha256"],
                            "minimum_seq": accepted["minimum_seq"],
                        },
                        "native_resume_input": (
                            f"[Worker Lease Recovery #{attempt}] Your previous worker container was reclaimed "
                            "by the cluster scheduler and replaced on the same retained workspace. Inspect "
                            "eval.status, train.status, and your workspace files, then continue your research."
                        ),
                        "fresh_session": False,
                        "fresh_session_recovery": None,
                    }

                _archive_prior_native_trace(evid, attempt)
                _on_replacing(compute)
                active_session_wall["timeout_s"] = new_timeout_s
                active_session_wall["inherited_applied"] = True
                fresh_recovery = {
                    "attempt": attempt,
                    "kind": "leaf_worker_lease_lost",
                    "failed_lease": failed_lease,
                    "workspace_retained": True,
                }
                replacement_state.clear()
                replacement_state.update(
                    stage="session",
                    timeout_s=new_timeout_s,
                    failed_lease=failed_lease,
                    restored_checkpoint=False,
                    recovery_mode="fresh_session",
                    unresponsive=unresponsive,
                    recovery_budget=recovery_budget,
                    activation_key=None,
                )
                return {
                    "timeout_s": new_timeout_s,
                    "stage_metadata_only": True,
                    "opening_sent": False,
                    "native_session_restore": None,
                    "native_resume_input": None,
                    "fresh_session": True,
                    "fresh_session_recovery": fresh_recovery,
                }

            def _on_reacquired(compute, lease):
                """Adopt the replacement, and bound its session by the wall now left."""
                startup['lease_wall_at'] = time.time()
                setup.rebind_worker(host, package, compute, lease)
                left, reserve, grace, _allowed = _replacement_wall()
                stage_name = replacement_state.get('stage') or 'staging'
                unresponsive = replacement_state.get('unresponsive')
                if stage_name == 'session':
                    spent = _session_spent_with_reserve(
                        timeout_s=replacement_state['timeout_s'], grace_s=0, elapsed_s=0.0,
                        remaining_wall_s=None if left is None else float(left) - float(grace),
                        reserve_s=reserve, inherited=None)
                    reason = ('the worker unit became unresponsive while scheduler reported running'
                              if unresponsive is not None
                              else ('the worker lease was lost during the layer session'
                                    if is_layer_run
                                    else 'the worker lease was lost during the agent session'))
                else:
                    spent = _session_spent_with_reserve(
                        timeout_s=active_session_wall['timeout_s'], grace_s=0, elapsed_s=0.0,
                        remaining_wall_s=None if left is None else float(left) - float(grace),
                        reserve_s=reserve,
                        inherited=None if active_session_wall['inherited_applied'] else startup['inherited'])
                    reason = 'the worker was lost before the session was staged'
                event_fields = {
                    'session_id': spec.session_id,
                    'lease_id': str(lease),
                    'workspace_retained': True,
                    'session_spent_s': spent,
                    'wall_left_s': None if left is None else round(float(left), 3),
                    'stage': stage_name,
                    'reason': reason,
                }
                if stage_name == 'session':
                    event_fields['failed_lease'] = replacement_state.get('failed_lease')
                    event_fields['restored_checkpoint'] = replacement_state.get('restored_checkpoint')
                    recovery_mode = replacement_state.get('recovery_mode')
                    if recovery_mode is not None:
                        event_fields['recovery_mode'] = recovery_mode
                    if recovery_mode == 'fresh_session' and 'completed_activations' in replacement_state:
                        event_fields['completed_activations'] = replacement_state.get('completed_activations')
                    if unresponsive is not None:
                        event_fields['unresponsive_outage_s'] = unresponsive.get('outage_s')
                    budget = replacement_state.get('recovery_budget')
                    if isinstance(budget, Mapping):
                        for k in ('replacements_in_window', 'window_s', 'total_replacements', 'max_total_replacements'):
                            if k in budget:
                                event_fields[k] = budget[k]
                    if replacement_state.get('activation_key') is not None:
                        event_fields['activation_key'] = replacement_state['activation_key']
                host.trajectory_journal().append('agent_worker_replaced', **event_fields)
                return spent

            def _on_recovery_exhausted(compute, exhaust_info):
                """Handle exhausted upper-layer worker recovery via graceful_finish, degrade_continue, or abort."""
                coordinator = getattr(getattr(host, '_layer_action', None), 'coordinator', None)
                policy = getattr(coordinator, 'on_upper_exhausted', 'graceful_finish')
                if coordinator is None or getattr(coordinator, 'lower_id', None) is None or policy == 'abort':
                    return None
                left, _reserve, _grace, _allowed = _replacement_wall()
                raw_info = dict(exhaust_info) if isinstance(exhaust_info, Mapping) else {}
                err_obj = raw_info.get('error')
                infra = getattr(err_obj, 'infrastructure_failure', None)
                safe_info = {
                    'reason': raw_info.get('reason'),
                    'activation_key': raw_info.get('activation_key'),
                    'replacements_in_window': raw_info.get('replacements_in_window'),
                    'window_limit': raw_info.get('window_limit'),
                    'window_s': raw_info.get('window_s'),
                    'total_replacements': raw_info.get('total_replacements'),
                    'max_total_replacements': raw_info.get('max_total_replacements'),
                    'error_type': type(err_obj).__name__ if err_obj is not None else None,
                    'infrastructure_failure': dict(infra) if isinstance(infra, Mapping) else None,
                }
                reason_text = str(safe_info.get('reason') or 'upper_layer_exhausted')
                policy_handlers = {
                    'graceful_finish': (coordinator.enter_graceful_finish, 'upper_graceful_finish'),
                    'degrade_continue': (coordinator.enter_degrade_continue, 'upper_degraded'),
                }
                handler = policy_handlers.get(policy)
                if handler is None:
                    return None
                enter_fn, stop_name = handler
                lower = enter_fn(reason=reason_text, exhaust_info=safe_info, wait_timeout_s=left)
                from multivac_rsi.compute.lease import ExecResult
                return ExecResult(
                    exit_code=0,
                    stdout=json.dumps({
                        'ok': True,
                        'stop': stop_name,
                        'session_id': spec.session_id,
                        'harness': spec.harness,
                        'host_authored': True,
                        'upper_exhausted': {'policy': policy, **safe_info},
                        'lower_state': (lower or {}).get('state'),
                    }, default=str) + '\n',
                    stderr='',
                    duration_s=0.0,
                    timed_out=False,
                )
            def _agent_llm_count() -> int:
                ledger = getattr(host, 'ledger', None)
                if ledger is None:
                    return 0
                from multivac_rsi.budget import LedgerKind
                total = 0
                for kind in (LedgerKind.LLM, LedgerKind.LLM_REQUEST):
                    for entry in ledger.of_kind(kind):
                        if isinstance(entry.data, dict) and entry.data.get('purpose') == 'agent':
                            total += 1
                return total
            from multivac_rsi.detached_session import (
                ACTIVATION_FAST_UNRESPONSIVE_S,
                ACTIVATION_PROBE_FAILURES,
                ACTIVATION_PULL_FAIL_MIN_SILENCE_S,
                LAYER_ACTIVE_UNRESPONSIVE_S,
                LAYER_IDLE_UNRESPONSIVE_S,
                parse_zombie_timeout_env,
            )
            zombie_env_overridden, zombie_env_limit = parse_zombie_timeout_env()
            llm_baseline = {'count': _agent_llm_count()}
            def _is_worker_live(silence_s: float) -> bool:
                current_llm = _agent_llm_count()
                if float(silence_s) <= 0.0:
                    llm_baseline['count'] = current_llm
                elif current_llm > llm_baseline['count']:
                    llm_baseline['count'] = current_llm
                    return True
                gate = getattr(host, '_agent_gate', None)
                if gate is not None and callable(getattr(gate, 'activity', None)):
                    act = gate.activity()
                    if act.get('evaluations_in_flight', 0) > 0:
                        return True
                    age = act.get('last_call_age_s')
                    # Require last_call_age_s < silence_s (even when calls_open > 0) so stale half-open sockets cannot blind detection.
                    if age is not None and float(age) < float(silence_s):
                        return True
                return False
            def _unresponsive_timeout_s():
                if zombie_env_overridden:
                    return zombie_env_limit
                if is_layer_run and resume is None:
                    coordinator = getattr(getattr(host, '_layer_action', None), 'coordinator', None)
                    if (coordinator is not None and callable(getattr(coordinator, 'recovery_state', None))
                            and coordinator.recovery_state() in ('idle_initial', 'idle_between')):
                        return LAYER_IDLE_UNRESPONSIVE_S
                    return LAYER_ACTIVE_UNRESPONSIVE_S
                return None
            def _parse_wall_ts(value) -> float | None:
                if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                    return float(value)
                if isinstance(value, str) and value.strip():
                    from datetime import datetime, timezone
                    try:
                        dt = datetime.fromisoformat(value.strip().replace('Z', '+00:00'))
                    except ValueError:
                        return None
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    return dt.timestamp()
                return None

            def _trailing_snapshot_pull_failures(
                evid: Path,
                *,
                since_wall_ts: float | None = None,
                now_wall_ts: float | None = None,
                max_age_s: float | None = None,
            ) -> int:
                try:
                    if evid.is_symlink():
                        return 0
                    trace_dir = evid / 'native_trace'
                    if trace_dir.is_symlink():
                        return 0
                    pulls_path = trace_dir / 'snapshot_pulls.json'
                    if pulls_path.is_symlink() or not pulls_path.is_file():
                        return 0
                    if pulls_path.stat().st_size > 1_048_576:
                        return 0
                    data = json.loads(pulls_path.read_text(encoding='utf-8'))
                except Exception:  # noqa: BLE001 - fail safe to 0
                    return 0
                ref_now = time.time() if now_wall_ts is None else float(now_wall_ts)
                if isinstance(data, dict):
                    best = 0
                    for entry in data.values():
                        if not isinstance(entry, dict):
                            continue
                        last_failure = entry.get('last_failure')
                        last_at = _parse_wall_ts(last_failure.get('at')) if isinstance(last_failure, dict) else None
                        if since_wall_ts is not None and (last_at is None or last_at < float(since_wall_ts)):
                            continue
                        if max_age_s is not None and (last_at is None or (ref_now - last_at) > float(max_age_s)):
                            continue
                        recovered_at = _parse_wall_ts(entry.get('recovered_at'))
                        if recovered_at is not None and (last_at is None or recovered_at >= last_at):
                            continue
                        consec = entry.get('consecutive_failures')
                        if isinstance(consec, int) and not isinstance(consec, bool):
                            best = max(best, max(0, consec))
                            continue
                        failed = entry.get('failed')
                        if isinstance(failed, int) and not isinstance(failed, bool) and failed > 0:
                            best = max(best, failed)
                    return best
                if isinstance(data, list):
                    trailing = 0
                    for item in reversed(data):
                        if not isinstance(item, dict):
                            break
                        if (
                            item.get('ok') is False
                            or item.get('error') is not None
                            or item.get('outcome') in ('failed', 'raised', 'write_failed', 'record_unreadable', 'snapshot_unusable')
                        ):
                            item_at = _parse_wall_ts(item.get('at'))
                            if since_wall_ts is not None and (item_at is None or item_at < float(since_wall_ts)):
                                break
                            if max_age_s is not None and (item_at is None or (ref_now - item_at) > float(max_age_s)):
                                break
                            trailing += 1
                        else:
                            break
                    return trailing
                return 0

            def _activation_fast_fail_probe(running_failures: int, silence_s: float, seen_state: str | None):
                if not (is_layer_run and resume is None):
                    return None
                coordinator = getattr(getattr(host, '_layer_action', None), 'coordinator', None)
                state = (
                    coordinator.recovery_state()
                    if coordinator is not None and callable(getattr(coordinator, 'recovery_state', None))
                    else None
                )
                if state != 'active_uncommitted':
                    return None
                max_age_s = max(600.0, float(silence_s) + 120.0)
                pull_failures = _trailing_snapshot_pull_failures(
                    host.run_dir / 'agent_process',
                    since_wall_ts=startup.get('lease_wall_at'),
                    max_age_s=max_age_s,
                )
                if (
                    pull_failures >= ACTIVATION_PROBE_FAILURES
                    and running_failures >= 2
                    and silence_s >= ACTIVATION_PULL_FAIL_MIN_SILENCE_S
                ) or (
                    running_failures >= ACTIVATION_PROBE_FAILURES
                    and silence_s >= ACTIVATION_FAST_UNRESPONSIVE_S
                ):
                    return {
                        'fast_circuit_breaker': True,
                        'snapshot_pull_failures': pull_failures,
                        'activation_state': state,
                    }
                return None

            _worker_params = inspect.signature(run_configured_worker).parameters
            _supports_fast_fail_probe = (
                'fast_fail_probe' in _worker_params
                or any(param.kind is inspect.Parameter.VAR_KEYWORD for param in _worker_params.values())
            )
            zombie_watch = (
                {
                    'unresponsive_timeout_s': _unresponsive_timeout_s,
                    'is_worker_live': _is_worker_live,
                    **({'fast_fail_probe': _activation_fast_fail_probe}
                       if is_layer_run and resume is None and _supports_fast_fail_probe else {}),
                }
                if ((is_layer_run and resume is None and not (zombie_env_overridden and zombie_env_limit is None))
                    or (zombie_env_overridden and zombie_env_limit is not None))
                else {}
            )
            _supports_recovery_exhausted = (
                'on_recovery_exhausted' in _worker_params
                or any(param.kind is inspect.Parameter.VAR_KEYWORD for param in _worker_params.values())
            )
            leaf_session_recovery = (
                not is_layer_run
                and config.worker.get('session_recovery', True) is not False
            )
            replacement = (
                {
                    'on_replacing': _on_replacing,
                    'on_reacquired': _on_reacquired,
                    **(
                        {'on_session_replacing': _on_session_replacing}
                        if is_layer_run and resume is None
                        else ({'on_session_replacing': _on_leaf_session_replacing} if leaf_session_recovery else {})
                    ),
                }
                if callable(getattr(setup, 'rebind_worker', None))
                and backend.capabilities().retained_workspace_restore
                else {}
            )
            if is_layer_run and resume is None and _supports_recovery_exhausted:
                replacement['on_recovery_exhausted'] = _on_recovery_exhausted
            _wire_checkpoint_pinner()
            def _finalize_context():
                """What this session had left to do, when the laps closed before it.

                Nothing for a run whose laps did not close -- one with no
                configured loop, one whose loop failed, or a mixed-mode run
                whose loop runs beside the session -- so each of those keeps the
                ordinary staging ending.
                """
                closed = loop_report['report']
                if not closed:
                    return None
                laps = closed.get('laps') or []
                return {'loop_closed': True, 'rounds_run': closed.get('rounds_run'),
                        # Laps that were not refused: a refused lap submitted
                        # nothing, so it is not one of the measured attempts.
                        'laps_measured': sum(1 for lap in laps if not lap.get('refused')),
                        'loop_stopped': closed.get('stopped')}

            try:
                if finalize_only is not None:
                    # One call stood in for, and one contiguous span skipped:
                    # see _bind_worker_without_a_session. Everything from the
                    # finalization below is shared with a session that ended.
                    report = _bind_worker_without_a_session(host, package, setup, config,
                                                            finalize_only)
                elif resume is None:
                    report = run_configured_worker(host, spec, thaw_json(config.worker), stage_dir=stage,
                                                   on_ready=on_ready, finalize_context=_finalize_context,
                                                   **zombie_watch, **replacement)
                else:
                    if resume.workspace is not None:
                        host.host_compute().prepare_workspace_restore(resume.workspace,config.worker.get('role','agent'))
                    if restored.get("worker_continuation", True):
                        report=run_configured_worker(host,spec,thaw_json(config.worker),stage_dir=stage,on_ready=on_ready,
                            continuation={'episode':episode,'runtime_source_root':resume.runtime_source_root,**restored},
                            **zombie_watch,**replacement)
                    else:
                        report=run_configured_worker(host,spec,thaw_json(config.worker),stage_dir=stage,on_ready=on_ready,
                            finalize_context=_finalize_context,**zombie_watch,**replacement)
            finally:
                if mixed["loop"] is not None:
                    mixed["loop"].session.session_ended()
        if mixed["loop"] is not None:
            # The session has ended; the loop's last step may still be running.
            loop_report["report"] = mixed["loop"].join()
        if loop_report["report"] is not None:
            report = {**report, "loop": loop_report["report"]}
        # The Agent session has ended: compute it asked for that has not
        # started can no longer inform it, so finalization does not wait for it.
        try:
            host.stop_unstarted_research()
        except Exception as error:
            host.trajectory_journal().append('unstarted_research_stop_failed', error_type=type(error).__name__)
        # A selected trusted plugin may apply a fixed post-selection protocol.
        # Cleanup runs separately, including when Agent startup/execution fails.
        finalize = getattr(setup, "finalize", None)
        if callable(finalize):
            if monitor_observer is not None:
                monitor_observer.phase = 'finalizing'
            # A measurement the final protocol starts is let finish past the
            # run wall; the reserve before it is what keeps that rare.
            from multivac_rsi.compute.gateway import final_protocol
            with final_protocol("fixed final protocol"):
                finalization = finalize(host, package, report)
            if not isinstance(finalization, Mapping) or not isinstance(finalization.get("ok"), bool):
                raise TypeError("task finalization must return a report with boolean ok")
            report = _finalized_report(report, finalization)
            if (config.artifact_object_store is not None and finalization.get("ok") is True
                    and finalization.get("selected_reference_id") is None
                    and getattr(getattr(setup, "broker", None), "selected_reference_id", None) is None):
                selected = getattr(setup, "selected_candidate", None)
                sel_path = selected() if callable(selected) else None
                if sel_path is not None and Path(sel_path).exists():
                    from multivac_rsi.artifacts import share_private_copy
                    try:
                        share_private_copy(sel_path)
                    except OSError:
                        pass
        if config.self_iteration:
            from multivac_rsi import self_iteration
            selected = getattr(setup, "selected_candidate", None)
            provenance = getattr(setup, "selected_provenance", None)
            promotion = self_iteration.promote(host, thaw_json(config.self_iteration["section"]), thaw_json(config.self_iteration["state"]),
                report.get("task_finalization") or {"ok": False}, selected() if callable(selected) else None,
                provenance=provenance() if callable(provenance) else None)
            report = {**report, "self_iteration": {key: promotion.get(key) for key in
                ("subject", "generation_id", "promoted", "reason", "gain", "artifact")}}
        if resume is not None:
            (episode/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        return report
    except BaseException as error:
        failed=True;failure_type=type(error).__name__
        failure_frames=_failure_frames(error)
        failure_status=_failure_status(error)
        failure_detail=_failure_detail(error)
        failure_message=_failure_message(error)
        # A code-set stage name (agent_cpu.SESSION_FAILURE_STOPS), never a value.
        from multivac_rsi.agent_cpu import failure_stage as _session_failure_stage
        failure_stage=_session_failure_stage(error)
        placement_timeout = None if isinstance(error, ControllerStop) else _placement_timeout_of(error)
        infrastructure = None if placement_timeout is not None else _infrastructure_failure_of(error)
        if placement_timeout is not None:
            placement_timeout = {**placement_timeout, "failure_stage": failure_stage}
            report = _placement_timeout_ending(host, setup, placement_timeout, failure_stage=failure_stage)
        elif infrastructure is not None:
            infrastructure = {**infrastructure, "failure_stage": failure_stage}
            report = _infrastructure_ending(host, setup, package, infrastructure,
                                            failure_stage=failure_stage,
                                            monitor_observer=monitor_observer)
        elif not isinstance(error, ControllerStop):
            # Any other abort ends as legibly as an infrastructure one: a stop
            # naming where it failed, the error's type, and how the Agent
            # session ended (or that it never started). Before this a run
            # whose configured loop raised -- v02cpu-d3-rsihub-tasr26-20261115a,
            # PartEditRefused 43 s in -- ended with stop null and no session.
            report = _abort_ending(host, setup, report, error_type=failure_type,
                                   failure_stage=failure_stage, error_text=failure_message)
        if isinstance(error, ControllerStop):
            from multivac_rsi.compute.gateway import abort_active_leases
            request_stop()
            killed = abort_active_leases("controller stop: " + str(error))
            # Who asked: run_control.stop leaves a request beside the run
            # before it signals. Without one the signal came from somewhere
            # else (a shell, a layer above), and the stop still gets a name.
            stop_request = _stop_request(config.run_dir)
            report = {"ok": False,
                      "stop": "operator_stop" if stop_request else "controller_signal",
                      "signal": str(error)}
            if stop_request:
                report["stop_request"] = stop_request
            # A stop skips finalize entirely, so without this the run says
            # nothing about what it had already measured. The base of
            # epfl6-layered-20261102b was signalled from the layer above it
            # while it was scoring its fourth attempt, and three scored rounds
            # and a best attempt were discarded with it. Record them here; this
            # selects nothing.
            scored = None
            try:
                summary = getattr(setup, 'scored_so_far', None)
                # Without a rule: a stop applied no selection rule, and this
                # handler must not depend on plugin code returning. See
                # ``ConfiguredTaskSetup.scored_so_far``.
                scored = summary(consult_rule=False) if callable(summary) else None
            except Exception as reporting_error:
                scored = {'scored_report_error_type': type(reporting_error).__name__}
            if host is not None:
                try:
                    host.trajectory_journal().append('controller_stop', signal=str(error), killed_leases=killed,
                                                     stop=report["stop"],
                                                     **({"stopped_by": stop_request.get("by"),
                                                         "stopped_via": stop_request.get("via"),
                                                         "stop_requested_at": stop_request.get("at")}
                                                        if stop_request else {}),
                                                     **(scored or {}))
                except Exception:
                    pass
            if scored:
                try:
                    (config.run_dir / 'control/stopped_scored_attempts.json').write_text(
                        json.dumps({'schema_version': 'multivac_rsi.stopped_scored_attempts.v1',
                                    'signal': str(error), **scored}, indent=2) + '\n', encoding='utf-8')
                except OSError:
                    pass
        raise
    finally:
        # First of all, before anything that can wedge: stop saying this
        # controller is alive. The beat exists to keep a successor off a
        # directory while the run is still *working*, and by here the work is
        # over -- what remains are teardown writes, and those are guarded by the
        # ownership lock rather than by the beat. Left beating, a teardown stuck
        # in a join it cannot leave (an evaluation device, a dead mount) kept the
        # record fresh for ever, and the verdict reads a fresh record over a live
        # pid as a working controller: that run directory could then never be
        # claimed by anybody, with its receipts inside it. Stopped here, the
        # record simply expires, and a successor takes it over by the ordinary
        # same-host path. A healthy teardown is seconds, far inside the expiry
        # window, so this changes nothing except in the case it is for.
        try:
            if heartbeat is not None:
                heartbeat.stop()
        except Exception:  # noqa: BLE001 - its own try: see release_ownership below
            pass
        try:
            if failed and host is not None and episode is None and not _lost_ownership(heartbeat):
                # Initial runs need the same value-free diagnostics as recovery
                # episodes. Exception messages can contain credentials or data.
                diagnostic = {
                    'schema_version': 'multivac_rsi.run_failure.v1',
                    'controller_pid': os.getpid(),
                    'error_type': failure_type,
                    'worker_ready': (config.run_dir/'control/agent_lease_ready.json').is_file(),
                    'failure_frames': failure_frames,
                    'http_status': failure_status,
                    'failure_stage': failure_stage,
                    **failure_detail,
                    # The concrete text, when platform or plugin code wrote it,
                    # with every real secret value removed (multivac_rsi.failure_text).
                    **failure_message,
                }
                if placement_timeout is not None:
                    diagnostic['stop'] = PLACEMENT_TIMEOUT_STOP
                    diagnostic['placement_timeout'] = placement_timeout
                elif infrastructure is not None:
                    # The ending the run report carries, so this file alone says
                    # which evaluation, lease, job and node ended it.
                    diagnostic['stop'] = INFRASTRUCTURE_FAILURE_STOP
                    diagnostic['infrastructure_failure'] = infrastructure
                elif isinstance(report, Mapping) and isinstance(report.get('abort'), Mapping):
                    # The same ending for every other abort, so this file and
                    # monitor_result.json never disagree on how the run stopped.
                    diagnostic['stop'] = report.get('stop')
                    diagnostic['abort'] = dict(report['abort'])
                try:
                    with (config.run_dir/'control/runtime_failure.json').open('x', encoding='utf-8') as output:
                        json.dump(diagnostic, output, indent=2)
                        output.write('\n')
                except OSError:
                    # Evidence I/O must not mask the original error or bypass
                    # draining authorized evaluation and releasing resources.
                    pass
            if child_control is not None:
                child_control.close()
            # Evaluators can own task-plugin leases. Drain already-authorized
            # asynchronous requests before destroying those dependencies,
            # including when the research driver fails mid-turn.
            if host is not None:
                host.close()
        finally:
            try:
                try:
                    if service is not None:
                        from multivac_rsi.managed_driver import release_shared_service
                        release_shared_service(host, service)
                finally:
                    try:
                        setup.close(host)
                    finally:
                        if monitor_observer is not None:
                            import sys
                            # No check for a lost directory here: this close
                            # writes the run's result, and whether that write
                            # happens is decided inside it, under the ownership
                            # lock. Checking here and writing there is two
                            # steps, and a declined write leaves a journal row
                            # rather than nothing.
                            monitor_observer.close(report=report, failed=failed or sys.exc_info()[0] is not None,
                                                   failure_stage=failure_stage)
                if episode is not None:
                    ready=(episode/'agent_lease_ready.json').is_file()
                    outcome={'terminal':True,'phase':'failed_before_worker_ready' if failed and not ready else 'runtime_entered' if ready else 'finished',
                        'controller_pid':os.getpid(),'error_type':failure_type,'worker_ready':ready,
                        'failure_frames':failure_frames,'http_status':failure_status,
                        'failure_stage':failure_stage,**failure_detail,**failure_message}
                    with (episode/'outcome.json').open('x',encoding='utf-8') as output:
                        json.dump(outcome,output,indent=2);output.write('\n')
            finally:
                # The run's own summary is the last thing written, and it is
                # written here rather than in ``main`` so that it happens while
                # this controller still holds the directory. ``write_result``
                # replaces ``control/result.json``; written after the release it
                # could land on a successor's, and no ordering in ``main`` can
                # fix that, since ``_run_from_config`` is not its only caller.
                try:
                    _record_run_result(config, heartbeat=heartbeat)
                finally:
                    # Last of all, and whatever went wrong above: this
                    # directory is only free once everything that writes into
                    # it has finished, and it must be freed even if one of
                    # those writes raised. Released any earlier, a successor
                    # could start while this controller was still closing its
                    # service, its setup and its monitor -- and the monitor's
                    # own result would then land on top of the successor's.
                    # Left unreleased, the next controller is refused by a
                    # record whose process is gone.
                    try:
                        # Already stopped at the top of this ``finally``; this
                        # is the belt for a run that never got that far.
                        if heartbeat is not None:
                            heartbeat.stop()
                    except Exception:
                        # Its own try: stopping the beat and giving the
                        # directory back are two things, and the second is the
                        # one nobody else can do afterwards. Together, a raise
                        # from ``stop`` left the record held forever.
                        pass
                    try:
                        from multivac_rsi.run_takeover import release_ownership
                        release_ownership(config.run_dir, limits=limits)
                    except Exception:
                        pass


#: This package's directory, for naming a frame that ``__name__`` cannot name.
PACKAGE_ROOT = Path(__file__).resolve().parent


def _platform_module(frame):
    """The multivac_rsi module a frame belongs to, or ``None`` if it is not one.

    ``__name__`` alone is not enough, and the gap swallowed exactly the frames
    worth having. The controller is started as ``python -m multivac_rsi.run_config``,
    so every frame in this file -- ``main``, ``RunConfig.check``,
    ``_selected_entries``, ``_run_from_config`` -- reports ``__main__``, and a
    name-prefix test drops all of them. A measured launch failure came back
    naming ``plugin_reference.resolve`` and the caller two levels below it
    while the check that refused was invisible. So the file settles it, and the
    module is reported under the name it would have if it had been imported.

    A task package's own plugin modules count as platform frames: they are the
    code a selection named, so a failure inside one is what an operator needs
    told. Their prefix comes from :mod:`multivac_rsi.plugin_reference` rather than
    being restated -- it had been restated, wrongly, as ``_multivac_rsi_plugin_``
    against modules actually named ``multivac_rsi_task_package_``, so every frame
    inside a package-carried plugin was dropped from every diagnostic ever
    written.
    """
    module = frame.f_globals.get("__name__", "")
    if isinstance(module, str) and (module == "multivac_rsi" or module.startswith("multivac_rsi.")
                                    or module.startswith(PACKAGE_PLUGIN_PREFIX)):
        return module
    filename = frame.f_globals.get("__file__")
    if not isinstance(filename, str):
        return None
    try:
        relative = Path(filename).resolve().relative_to(PACKAGE_ROOT)
    except (OSError, ValueError):
        return None
    parts = list(relative.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(["multivac_rsi"] + parts)


def _failure_status(error):
    """The HTTP status a failed request carried, when it carried one.

    The class name and the platform's own frames localise a failure to a line,
    and for a request that is not enough: ``HTTPError`` at
    ``agent_driver._send_request`` says a request failed and nothing about
    whether the endpoint refused the key, refused the model, ran out of quota or
    rejected the body. Those are four different repairs.

    A status is an integer the platform read off its own response. Unlike an
    exception message -- which is withheld everywhere for the reason
    :func:`_failure_frames` gives, that a configuration value or a credential
    can end up in one -- it cannot carry either, which is why this one fact can
    be recorded where the message cannot.
    """
    code = getattr(error, "code", None)
    return int(code) if isinstance(code, int) and not isinstance(code, bool) else None


#: Exception classes whose *structure* says what went wrong. The value is the
#: attributes to read off the instance, which the interpreter sets from the
#: code that raised: an attribute or module identifier, and -- for the one that
#: has it -- the object whose class is named. None of these is a message and
#: none is read from ``str(error)``.
_STRUCTURED_FAILURES: tuple[tuple[type, tuple[str, ...]], ...] = (
    (AttributeError, ("name", "obj")),
    (NameError, ("name",)),
    (ImportError, ("name",)),
)
#: An attribute, module or name identifier, and nothing longer than one.
_IDENTIFIER_LIMIT = 64


#: The run's stop when evaluator infrastructure ended it: an evaluation the Host
#: itself waited on failed on its leases after their fresh replacements
#: (``eval_broker.EvaluationInfrastructureError``).
INFRASTRUCTURE_FAILURE_STOP = "infrastructure_failure"

#: The run's stop when a lease it waited on was never placed within its
#: placement timeout (``multivac_rsi.compute.gateway``).
#: (Kept equal to ``multivac_rsi.compute.gateway.PLACEMENT_TIMEOUT_STOP``.)
PLACEMENT_TIMEOUT_STOP = "placement_timeout"

#: Worker-session stages at which the Agent session itself had started.
_SESSION_STARTED_STAGES = frozenset({"session", "evidence", "release"})


#: Worker-session stages at which the Agent session had not started yet.
#: ``finalize_staging`` is one of them: it is the staging copy that would have
#: started the session, run after a configured loop closed, so the laps ran but
#: the session itself never did. Leaving it out of both sets sent the ending to
#: the branch for "no stage was named", which reported ``session_started: null``
#: -- less than this stage knows, and less than the ``staging_error`` it
#: replaced used to say (the review of 7ff28126, 2026-11-26).
_SESSION_NOT_STARTED_STAGES = frozenset({"configuration", "provisioning", "task_setup",
                                         "configured_loop", "staging", "finalize_staging"})

#: The run stop of an abort no stage was named for: the session had already
#: returned its report, and what failed is the controller's own work after it
#: (stopping unstarted research, the fixed final protocol, self-iteration).
POST_SESSION_ABORT_STOP = "post_session_error"


def _abort_ending(host, setup, report, *, error_type, failure_stage, error_text=None):
    """The run report for a run that aborted for a reason other than evaluator
    infrastructure or an operator's stop.

    The run still fails -- the exception is re-raised and
    ``runtime_failure.json`` is written -- but it no longer ends with ``stop:
    null``. The stop is the stage's own (``agent_cpu.SESSION_FAILURE_STOPS``:
    ``configured_loop_error``, ``task_setup_error``, ...); ``abort`` carries the
    stage and the error's type, and its text when platform or plugin code wrote
    it, redacted by the controller's real secret values (``error_text``, from
    :func:`_failure_message`; any other message is withheld because it can
    hold a credential or private data); and the session record says how the Agent session ended,
    or ``not_started`` when the abort came before it. Nothing is handed over:
    unlike the configured endings, nobody chose to end the research here.
    """
    from multivac_rsi.agent_cpu import SESSION_FAILURE_STOPS
    prior = dict(report) if isinstance(report, Mapping) else None
    returned = prior is not None and prior.get("stop") is not None
    if failure_stage is not None:
        stop, stage = SESSION_FAILURE_STOPS[failure_stage], failure_stage
    elif returned:
        stop, stage = POST_SESSION_ABORT_STOP, "after_session"
    else:
        stop, stage = "unclassified_error", None
    abort = {"failure_stage": stage, "error_type": str(error_type or ""), **dict(error_text or {})}
    if returned:
        # The session ended on its own terms and reported; the abort came after.
        session = {"agent_stop": prior.get("agent_stop") or prior["stop"],
                   "session_stop": prior.get("session_stop") or prior["stop"]}
        session["session_started"] = True
    elif failure_stage in _SESSION_STARTED_STAGES:
        session = {"agent_stop": "aborted", "session_stop": stop, "session_started": True}
    elif host is None or failure_stage in _SESSION_NOT_STARTED_STAGES:
        session = {"agent_stop": "not_started", "session_stop": "not_started", "session_started": False}
    else:
        # No stage was named and no session report came back: whether a session
        # ran is not known here, and is said so rather than guessed.
        session = {"agent_stop": "unknown", "session_stop": "unknown", "session_started": None}
    ending = {**(prior or {}), "ok": False, "stop": stop, "abort": abort,
              "agent_stop": session["agent_stop"], "session_stop": session["session_stop"]}
    abort["session_started"] = session["session_started"]
    broker = getattr(setup, "broker", None) or getattr(host, "_eval_broker", None)
    count = getattr(broker, "completed_attempt_count", None)
    if callable(count) and ending.get("completed_attempts") is None:
        try:
            ending["completed_attempts"] = int(count())
        except Exception:  # noqa: BLE001 - reporting must not mask the failure
            pass
    if host is not None:
        try:
            host.trajectory_journal().append("run_aborted", stop=stop, **abort,
                                             agent_stop=ending["agent_stop"])
        except Exception:  # noqa: BLE001
            pass
    return ending


def _placement_timeout_of(error):
    """The placement timeout behind ``error``, or None.

    Either a lease the controller itself waited on
    (``compute.lease.PlacementTimeout.placement_timeout``) or an evaluation the
    Host waited on that failed on one (its ``infrastructure_failure`` detail
    carries ``placement_timeout``). Followed through ``__cause__``/``__context__``.
    """
    seen = set()
    current = error
    while current is not None and id(current) not in seen:
        detail = getattr(current, "placement_timeout", None)
        if isinstance(detail, Mapping):
            return dict(detail)
        infrastructure = getattr(current, "infrastructure_failure", None)
        if isinstance(infrastructure, Mapping) and isinstance(infrastructure.get("placement_timeout"), Mapping):
            return dict(infrastructure["placement_timeout"])
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return None


def _placement_timeout_ending(host, setup, placement_timeout, *, failure_stage):
    """The run report for a run that ended because a lease was never placed.

    The gateway has already stopped the unit and tried to confirm its release
    (``placement_timeout.release_confirmed``). The run fails with ``stop:
    placement_timeout``, the lease, its role, how long it waited against which
    bound and the scheduler's last reason, and a trajectory entry saying the
    same. Nothing is handed over: no measurement can run on a queue that does
    not move.
    """
    started = failure_stage in _SESSION_STARTED_STAGES
    report = {"ok": False, "stop": PLACEMENT_TIMEOUT_STOP, "placement_timeout": dict(placement_timeout),
              "agent_stop": "aborted" if started else "not_started",
              "session_stop": PLACEMENT_TIMEOUT_STOP if started else "not_started"}
    broker = getattr(setup, "broker", None) or getattr(host, "_eval_broker", None)
    count = getattr(broker, "completed_attempt_count", None)
    if callable(count):
        try:
            report["completed_attempts"] = int(count())
        except Exception:  # noqa: BLE001 - reporting must not mask the failure
            pass
    if host is not None:
        try:
            host.trajectory_journal().append("placement_timeout", **placement_timeout,
                                             agent_stop=report["agent_stop"])
        except Exception:  # noqa: BLE001
            pass
    return report


def _infrastructure_failure_of(error):
    """The infrastructure-failure detail behind ``error``, or None.

    Followed through ``__cause__``/``__context__``, because the evaluation
    error can be wrapped on its way out of an operation plugin.
    """
    seen = set()
    current = error
    while current is not None and id(current) not in seen:
        detail = getattr(current, "infrastructure_failure", None)
        if isinstance(detail, Mapping):
            return dict(detail)
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return None


def _infrastructure_ending(host, setup, package, infrastructure, *, failure_stage, monitor_observer):
    """The run report for a run evaluator infrastructure ended.

    The run still fails -- the exception is re-raised and
    ``runtime_failure.json`` is written -- but it ends with a stop, the
    failure's identity, a record of the Agent session, and, when the run's
    ``handover_triggers`` include ``infrastructure_failure``, the gate's best
    measured attempt handed to the fixed final protocol exactly as the loop
    deadline, a run budget and the session's clock hand it over: the platform
    ended the research, not the Agent. The run's verdict stays ``ok: false``
    whatever that measurement says, because unlike those three this is not an
    ending the run was configured for.
    """
    started = failure_stage in _SESSION_STARTED_STAGES
    # The run's gate session: the setup's when it holds one, else the Host's.
    broker = getattr(setup, "broker", None) or getattr(host, "_eval_broker", None)
    count = getattr(broker, "completed_attempt_count", None)
    # A session lease that reached its own wall under the session is the
    # session's clock, overrun (agent_cpu._mark_session_lease_ended): it hands
    # over as ``session_time`` does, and is never read as infrastructure.
    from multivac_rsi.agent_cpu import SESSION_LEASE_EXPIRED
    ending = ("session_time" if started and infrastructure.get("kind") == SESSION_LEASE_EXPIRED
              else INFRASTRUCTURE_FAILURE_STOP)
    detail_key = "session_lease_expired" if ending == "session_time" else "infrastructure_failure"
    report = {"ok": False, "stop": ending,
              detail_key: {**infrastructure, "failure_stage": failure_stage},
              # How the Agent session ended: here, it either never started (the
              # loop runs before it) or was cut off by the controller's abort.
              "agent_stop": "aborted" if started else "not_started",
              "session_stop": ending if started else "not_started"}
    if callable(count):
        try:
            report["completed_attempts"] = int(count())
        except Exception:  # noqa: BLE001 - reporting must not mask the failure
            pass
    if host is not None:
        try:
            host.trajectory_journal().append(detail_key, **report[detail_key],
                                             agent_stop=report["agent_stop"])
        except Exception:  # noqa: BLE001
            pass
    hands_over = getattr(setup, "hands_over", None)
    finalize = getattr(setup, "finalize", None)
    if host is None or not callable(hands_over) or not callable(finalize):
        return report
    try:
        if not hands_over(ending):
            return report
        # The Agent session has ended: refuse new submissions on the gate and
        # settle any in-flight evaluations before handover finalization selects
        # from what was measured.
        stop_unstarted = getattr(host, "stop_unstarted_research", None)
        if callable(stop_unstarted):
            try:
                stop_unstarted()
            except Exception as error:  # noqa: BLE001 - drain failure must not block handover
                try:
                    host.trajectory_journal().append(
                        "unstarted_research_stop_failed",
                        error_type=type(error).__name__,
                    )
                except Exception:  # noqa: BLE001
                    pass
        if callable(count):
            try:
                report["completed_attempts"] = int(count())
            except Exception:  # noqa: BLE001 - reporting must not mask the failure
                pass
        if monitor_observer is not None:
            monitor_observer.phase = 'finalizing'
        from multivac_rsi.compute.gateway import final_protocol
        with final_protocol("fixed final protocol"):
            finalization = finalize(host, package, report)
        if isinstance(finalization, Mapping) and isinstance(finalization.get("ok"), bool):
            report["task_finalization"] = dict(finalization)
    except Exception as error:  # noqa: BLE001 - the infrastructure failure is the run's error
        report["task_finalization"] = {"ok": False, "reason": "hand-over after the infrastructure "
                                       "failure could not run", "error_type": type(error).__name__}
    return report


def _failure_detail(error):
    """What went wrong, from the exception's structure rather than its message.

    ``error_type`` plus a line number is not enough to act on. Run
    ac001-val-ai4ai-double-20261109a died 63 seconds in with ``AttributeError``
    at ``rjob_rlaunch.exec:1182``, and a class name at a line separates a
    misspelled field from an assignment to a frozen dataclass from a missing
    import not at all -- the diagnosis took reading the function to its end,
    and was guessed wrong twice first.

    The message is still not recorded, and this is deliberately **not** a
    scrubbed one. ``str(error)`` is arbitrary text from arbitrary code: a
    scrubber can only redact the values it was given, and the thing the
    existing property protects against is the value nobody thought to list --
    which is exactly what ``test_initial_runtime_failure_retains_value_free_diagnostics``
    pins by raising a secret the controller has no copy of. Redacting by real
    values would not catch it, and redacting by prefixes or key names (what
    ``provider_errors.redact_provider_text`` does, for a different job) both
    misses a renamed key and flags innocent hex.

    So nothing here comes from the message. The interpreter sets ``name`` on
    ``AttributeError``, ``NameError`` and ``ImportError`` from the *code* that
    raised -- the attribute that was looked up, the name that was unbound, the
    module that was imported -- and sets ``obj`` to the object an attribute was
    sought on, of which only its class is named. An identifier out of the
    platform's own source and a class name can carry neither a configuration
    value nor a credential, which is the same argument :func:`_failure_status`
    makes for the status integer. ``ImportError.path`` is **not** read: a
    filesystem path is a deployment's own layout, which is precisely a site
    value.

    Three guards keep it to that. ``name`` is recorded only when it is a Python
    identifier, so a path, a URL, a dashed key or a token is dropped rather
    than reported; only when it is at most
    :data:`_IDENTIFIER_LIMIT` characters; and only when the interpreter set it
    at all, which a hand-raised ``AttributeError("...")`` does not -- its
    ``name`` is ``None``, so a deliberately-raised message contributes nothing
    and the value-free property holds for every exception the platform raises
    itself.

    Returns the keys to merge into the failure record, empty for an exception
    whose structure says nothing.
    """
    out = {}
    for kind, fields in _STRUCTURED_FAILURES:
        if not isinstance(error, kind):
            continue
        if "name" in fields:
            name = getattr(error, "name", None)
            if (isinstance(name, str) and name.isidentifier()
                    and len(name) <= _IDENTIFIER_LIMIT):
                out["failed_name"] = name
        if "obj" in fields:
            held = getattr(error, "obj", None)
            if held is not None:
                out["failed_name_on"] = type(held).__name__
        break
    return out


def _declare_run_secrets(config, setup=None):
    """Tell redaction which variables hold this run's secrets (multivac_rsi.failure_text).

    The Driver's ``api_key_env`` and whatever the evaluation plugin declares it
    reads, so a key exported under a name that does not look like one is still
    removed from any error text the run reports. Never raises.
    """
    try:
        from multivac_rsi.failure_text import declare_secret_names
        from multivac_rsi.launch_readiness import declared_environment
        names = []
        driver = AgentProcessSpec.from_mapping(thaw_json(config.agent)).driver
        if driver.api_key_env:
            names.append(driver.api_key_env)
        plugin = getattr(setup, "_plugin", None)
        if plugin is not None:
            names.extend(declared_environment([("evaluation plugin", plugin)]))
        declare_secret_names(names)
    except Exception:  # noqa: BLE001 - redaction bookkeeping must not fail a run
        pass


def _failure_message(error):
    """The error's own text, for an operator, or nothing.

    Kept only when platform or plugin code raised it (or it is a refusal built
    from names), and redacted by every real secret value the controller holds
    -- see :mod:`multivac_rsi.failure_text`. Everything :func:`_failure_detail`
    says about a message nobody vouches for still holds: such a message is
    not recorded, because a value redaction cannot catch is exactly the one
    nobody listed. Never raises: reporting must not mask the failure.
    """
    try:
        from multivac_rsi.failure_text import failure_text
        return failure_text(error)
    except Exception:  # noqa: BLE001
        return {}


def _named_inputs(args) -> list[str]:
    """The input paths this invocation was given on its own command line."""
    given = [getattr(args, "config", None), getattr(args, "resume", None),
             getattr(args, "resume_run", None), getattr(args, "fork_from", None),
             getattr(args, "into", None), *(getattr(args, "overlay", None) or ())]
    return [str(path) for path in given if path is not None]


def _reading_failure(error, args) -> dict:
    """What went wrong *reading the configuration this invocation named*.

    A JSON syntax error and a missing or unreadable file were reported as
    ``error_type`` plus two frames and nothing else. A ``--check`` of a config
    with a trailing comma said ``JSONDecodeError`` with frames at
    ``run_config.main`` and ``run_config.load`` -- never which file, which
    line, or what the parser objected to -- and a mistyped path said
    ``FileNotFoundError`` in exactly the same shape. Both are faults in what
    the operator typed, and both were knowable in full.

    Everything :func:`_failure_detail` says about withholding a message still
    holds, and nothing here comes from one. A ``JSONDecodeError`` carries the
    parser's own structural complaint and a position -- facts about the file's
    shape, never a line of its content. An ``OSError`` carries ``errno`` and
    the C library's description of it; its ``filename`` is reported only when
    it is one of the paths the command line named, so a path discovered inside
    a deployment is never reported from here, which is the reason
    ``ImportError.path`` is not read either.

    A ``JSONDecodeError`` does not say which file it was reading, so the paths
    this invocation was given are listed beside it: one name in the ordinary
    case, and the candidates when several overlays were composed.
    """
    if isinstance(error, json.JSONDecodeError):
        return {"json_error": {"reason": error.msg, "line": error.lineno,
                               "column": error.colno, "char": error.pos,
                               "inputs": _named_inputs(args)}}
    if isinstance(error, OSError):
        named = _named_inputs(args)
        path = None if error.filename is None else str(error.filename)
        return {"io_error": {"errno": error.errno, "strerror": error.strerror,
                             **({"path": path} if path in named else {})}}
    return {}


def _capability_refusal(error):
    """The observation preflight's refusal, which is the one message printed.

    Every other message is withheld (see :func:`_failure_detail`). A
    :class:`multivac_rsi.observation.CapabilityRefusal` is built from fixed text and
    names that passed ``safe_name`` -- channel, role, engine, model, protocol --
    so it can carry neither a configuration value nor a credential, and without
    it a refused launch would say only that the configuration failed.
    """
    from multivac_rsi.launch_readiness import LaunchRefusal
    from multivac_rsi.observation import CapabilityRefusal
    if isinstance(error, (CapabilityRefusal, LaunchRefusal)):
        return {"refusal": error.public_message}
    return {}


def _failure_frames(error, limit=8):
    """Where a failure came from, with nothing in it that could be a value.

    A module name, a function name and a line number, for the platform's own
    frames. Exception messages are withheld wherever a failure is reported,
    because a configuration value or a provider credential can end up in one.
    None of these three can, which is why they were already the content of
    ``control/runtime_failure.json`` -- this is that same report, extracted so
    the one place that had it is not the only place that can have it.
    """
    frames = []
    cursor = error.__traceback__
    while cursor is not None:
        module = _platform_module(cursor.tb_frame)
        if module is not None:
            frames.append({"module": module, "function": cursor.tb_frame.f_code.co_name,
                           "line": cursor.tb_lineno})
        cursor = cursor.tb_next
    return frames[-limit:]


def _overlay_patches(path: Path) -> list:
    """One overlay file's patches, each kept whole."""
    from multivac_rsi.child_runs import overlay_list
    return overlay_list(json.loads(Path(path).read_text(encoding="utf-8")), "overlay " + str(path))


def _budget_handover_completed(report, finalization):
    """Whether a run budget ended the session and finalization measured the hand-over.

    The Agent session stopped because a budget ran out (its budget deadline or
    the driver's budget), finalization designated the gate's measured best and
    the fixed final protocol measured it. That is the configured ending of a
    budget-bounded run, so the run is ok with stop ``budget_handover`` and the
    session's own stop kept as ``agent_stop``. Every other ending keeps its
    verdict.
    """
    from multivac_rsi.task_setups.configured import BUDGET_STOPS
    fallback = finalization.get("fallback")
    return (finalization.get("ok") is True and isinstance(fallback, Mapping)
            and fallback.get("trigger") == "budget_exhausted"
            and report.get("stop") in BUDGET_STOPS)


def _operator_finished_after_selection(report, finalization):
    """An operator closed the research after the Agent selected, and it was measured.

    The same shape as :func:`_budget_ended_after_selection`, for the same
    reason: without it the run reads ``ok: false`` with a held-out receipt in
    hand, which is what :func:`_deadline_handover_completed` exists to fix. The
    operator's finish is then the run's ending (``operator_finished_selected``)
    and the session's own stop is kept as ``agent_stop``.

    ``fallback is None`` is what distinguishes it from a finish nobody
    answered: that one is handed over, keeps its own trigger, and says
    ``selected_by: host_fallback``.

    Two endings reach this, and only one carries the name. Answered promptly,
    the session ends ``stop_reason: "selected"`` and says nothing about a
    finish; answered late, it ends ``operator_finish``. Measured on
    `tasr26offsmoke-20261128d`: finalization kept that selection and measured
    it (``task_finalization{ok: true, selected_attempt_id: att-44278ce509}``,
    metrics for both arms on the final target) and the run still read
    ``ok: false, stop: "selected"`` -- a held-out receipt in hand and a failed
    verdict over it, which is the shape
    :func:`_deadline_handover_completed` exists to fix. So the second ending is
    read off ``operator_finish_answered``, which
    :meth:`~multivac_rsi.task_setups.configured.ConfiguredTaskSetup.finalize`
    sets only when the session ended ``selected`` **and** the broker was
    holding the operator's request -- the narrowing lives there, at the one
    place that read the request, and this reads its answer.
    """
    from multivac_rsi.task_setups.configured import OPERATOR_FINISH_STOP
    return (finalization.get("ok") is True and finalization.get("fallback") is None
            and (report.get("stop") == OPERATOR_FINISH_STOP
                 or finalization.get("operator_finish_answered") is True)
            and bool(finalization.get("selected_attempt_id")))


def _budget_ended_after_selection(report, finalization):
    """A budget ended the session after the Agent selected, and the selection was measured."""
    from multivac_rsi.task_setups.configured import BUDGET_STOPS
    return (finalization.get("ok") is True and finalization.get("fallback") is None
            and report.get("stop") in BUDGET_STOPS and bool(finalization.get("selected_attempt_id")))


def _ownership_limits(config):
    """This run's ownership limits, from its ``ownership`` section or the defaults."""
    from multivac_rsi.run_takeover import OwnershipLimits
    return OwnershipLimits(**thaw_json(getattr(config, "ownership", None) or {}))


def _lost_ownership(heartbeat) -> bool:
    """Whether this run's heartbeat has already found the directory to be somebody else's."""
    return heartbeat is not None and heartbeat.lost.is_set()


def _require_directory(heartbeat, before: str) -> None:
    """Stop here if this controller has lost its run directory.

    The heartbeat thread finds this out; acting on it is the main path's job,
    and it has to be done at a boundary rather than wherever the thread
    happened to notice. Without this the thread set ``lost``, nothing read it,
    and the controller went on to build a Host, lease a GPU and run an Agent
    session in a directory a successor was already using.

    What a boundary cannot do is interrupt the step after it. Preparing a
    package or copying a resume's weights can run for tens of minutes, and a
    takeover a minute into one is not noticed until it returns: nothing is
    *continued* in the successor's directory, but what that step had already
    written is in it. Stopping mid-step would have to be the step's own doing,
    and those steps are task-setup plugin code. The boundaries are therefore
    placed so that no two of them have more than one expensive step between
    them, which bounds that exposure rather than removing it.
    """
    from multivac_rsi.run_takeover import OwnershipLost
    if _lost_ownership(heartbeat):
        raise OwnershipLost("another controller took this run directory over before %s; stopping "
                            "rather than working on in a directory this one no longer owns" % before)
    if heartbeat is not None and heartbeat.unbeaten_past_takeover:
        # A stale beat is a reason to look, never a reason to stop. This used to
        # raise on the clock alone, and that is a worse failure than the one it
        # was guarding: a filesystem unwell for ninety seconds would have killed
        # a 93-hour run that nothing was competing for -- and in the same pid
        # namespace a successor could not have taken the directory anyway, since
        # the verdict reads this controller as alive. So the staleness only
        # prompts the one question that can answer itself: is somebody else's
        # claim actually on disk?
        from multivac_rsi.run_takeover import another_owner
        if another_owner(heartbeat.run_dir):
            raise OwnershipLost("this run's heartbeat has not landed for %.0fs and another "
                                "controller's claim is now on disk; stopping before %s rather "
                                "than working on in a directory this one no longer owns"
                                % (heartbeat.unbeaten_s, before))


#: Exit status of a controller whose run ended but whose own summary could not
#: be written. Distinct from 0 (the run reported ok), 1 (it did not) and 2 (it
#: never started), because every reader of a finished run starts from
#: ``control/result.json`` and its absence is none of those three things.
RESULT_NOT_WRITTEN_EXIT = 3

#: Every reason :func:`_record_run_result` gives for not having written the
#: file. A test walks that function and holds it to this list, so a new path out
#: of it cannot be a silent one.
RESULT_NOT_WRITTEN_REASONS = ("taken over", "not this controller's directory",
                              "the run directory is gone", "the write failed")

#: The reasons that are this controller's own failure, and so change its exit
#: status. The first two are not: the successor that owns the directory writes
#: the summary, and a non-zero exit here would be a false alarm about a file
#: that does get written -- the attempt is in the ownership journal either way.
RESULT_NOT_WRITTEN_BY_US = ("the run directory is gone", "the write failed")

#: Set by :func:`_record_run_result`, read by :func:`main`: the news that a run
#: could not summarise itself, carried out to the process's last line and its
#: exit status. A module-level box rather than a return value because both
#: callers write the result inside a ``finally``, after the report they return
#: has been built -- and a run that cannot summarise itself must not lose the
#: news of that on the way out as well. ``main`` empties it on entry, so one
#: invocation never reads another's.
_RESULT_FILE_FAILURE: dict = {}


def _result_not_written(reason: str, **detail) -> dict:
    """Report, and keep for :func:`main`, that the run's summary is not there.

    One way out for every such path, so the reasons are enumerable and the
    stderr line and the exit status cannot disagree about what happened.
    """
    if reason not in RESULT_NOT_WRITTEN_REASONS:
        raise AssertionError("undeclared result_file reason: " + reason)
    news = {"result_file": "not written", "reason": reason, **detail}
    _RESULT_FILE_FAILURE.clear()
    _RESULT_FILE_FAILURE.update(news)
    print(json.dumps(news), file=sys.stderr, flush=True)
    return news


def _put_on_the_disk(path: Path) -> None:
    """fsync a staged file, or the directory a rename happened in.

    ``run_result.stage_result`` writes the temporary file with ``write_text``,
    which returns once the bytes are in the page cache, and ``os.replace`` is
    atomic against a concurrent reader rather than against the machine losing
    power: the rename can reach the disk before the contents it points at, and
    what is left then is a ``result.json`` of zero length. This is the one file
    every reader of a finished run starts from, so it is worth two fsyncs.
    """
    handle = os.open(path, os.O_RDONLY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


def _record_run_result(config, *, heartbeat=None) -> None:
    """Write ``control/result.json`` once the run has ended (``multivac_rsi.run_result``).

    Derived only from what the run already recorded, and best-effort: a run's
    outcome is its own records, so failing to summarise them never changes it.

    Called from the run's own ``finally``, while it still owns its directory --
    never from ``main`` afterwards. ``write_result`` replaces the file, and a
    controller that had already let the directory go (or had been refused it)
    would be replacing a live run's summary.

    Ending inside one's own ``finally`` is not proof of still owning the
    directory, though: an Agent session is hours long, and a controller whose
    heartbeat stopped for three intervals in the middle of it has a successor
    by the time it gets here. So the write goes through
    ``run_takeover.write_if_owned``, which performs it under the ownership lock
    and only while the record on disk is still this process's. A check before
    the write would not do: ``write_result`` is an ``os.replace``, and the gap
    between a check and a replace is all a successor needs.

    Only the ``os.replace`` goes under that lock. Deriving the result reads the
    ledger, the monitor's result and every report target, and all of it used to
    happen while the lock was held -- so every beat, claim and release in this
    directory waited for it, and a slow filesystem turned the summary of a
    finished run into the thing that stopped its own heartbeat.
    """
    from multivac_rsi.run_takeover import write_if_owned
    # Twice, not once: the first failure is reported and the whole summary
    # is derived and written again. What follows the second is final.
    for attempt in (1, 2):
        try:
            from multivac_rsi.run_result import derive_result, stage_result
            if not config.run_dir.is_dir():
                # This was the one path out of here that said nothing at all: a run
                # whose directory has gone has no summary and no record that it was
                # supposed to have one.
                _result_not_written("the run directory is gone")
                return
            temporary, target = stage_result(config.run_dir, derive_result(config.run_dir))
            try:
                try:
                    _put_on_the_disk(temporary)
                except OSError as reason:
                    # Reported, and the rename goes ahead regardless. This fsync is
                    # here for durability, and it must not cost the file it was
                    # added to protect: unwrapped, its OSError reached the handler
                    # below, which reports "the write failed" and exits 3, while
                    # the ``finally`` removes the staged file -- so ``os.replace``
                    # was never tried and a result.json that would otherwise have
                    # been written is simply not there. An unsynced summary in the
                    # directory beats no summary at all.
                    print(json.dumps({"warning": "result_file_not_synced", "errno": reason.errno,
                                      "strerror": reason.strerror,
                                      "note": "the summary is written but may not survive a power "
                                              "loss; the rename went ahead"}),
                          file=sys.stderr, flush=True)
                if write_if_owned(config.run_dir, lambda: os.replace(temporary, target),
                                  what="control/result.json", limits=_ownership_limits(config)):
                    try:
                        _put_on_the_disk(target.parent)
                    except OSError:
                        # The contents are written and the rename has happened; the
                        # rename's own durability is the best effort here, and
                        # reporting a failure now would be a lie about a file that
                        # is in the directory.
                        pass
                    # Written, so any earlier attempt's news is no longer true: a
                    # generations run comes through here once per generation.
                    _RESULT_FILE_FAILURE.clear()
                    return
            finally:
                # Gone already when the replace happened; left behind when it was declined.
                temporary.unlink(missing_ok=True)
            _result_not_written("taken over" if _lost_ownership(heartbeat)
                                else "not this controller's directory")
            return
        except Exception as error:  # noqa: BLE001 - the summary must never fail the run
            if attempt == 1:
                # Derived again and written again before anything is given up
                # on. ``derive_result`` is a pure read of the run's own records
                # -- its docstring: "read from its records. Never writes" -- so
                # a failure here lost no information, the file just did not
                # land. One more attempt is cheap next to what the alternative
                # costs: a layer stack reads the *other* file,
                # ``control/monitor_result.json``, and voided the generation on
                # this one's absence.
                print(json.dumps({"warning": "result_file_retried",
                                  "error_type": type(error).__name__,
                                  **({"errno": error.errno, "strerror": error.strerror}
                                     if isinstance(error, OSError) else {}),
                                  "note": "deriving a result reads the run's records and writes "
                                          "nothing, so it is derived and written again"}),
                      file=sys.stderr, flush=True)
                continue
            # The reason, not only the class name. An errno and its description are
            # facts about the write, which is what everything else in this module
            # withholds a *message* in order to avoid -- a disk that is full, a
            # directory that went read-only and a quota that ran out are three
            # different things to do something about, and ``OSError`` separates
            # none of them.
            _result_not_written("the write failed", error_type=type(error).__name__,
                                **({"errno": error.errno, "strerror": error.strerror}
                                   if isinstance(error, OSError) else {}),
                                failure_frames=_failure_frames(error), attempts=attempt)
            return


def main(argv=None):
    renamed = legacy_identifiers.renamed_settings(directory=False)
    if renamed:
        raise SystemExit("refused: " + "; ".join(renamed))
    # One invocation never reads another's news: these tests, and a controller
    # that is re-entered in-process, share a module.
    _RESULT_FILE_FAILURE.clear()
    parser = argparse.ArgumentParser(description="Run an autonomous Agent from a platform configuration")
    parser.add_argument("config", type=Path, nargs="?", default=None)
    parser.add_argument("--check", "--check-only", dest="check", action="store_true",
                        help="validate config and package without importing plugins or launching resources")
    parser.add_argument("--check-plugins", action="store_true",
                        help="also import selected task/service factories and validate arguments, without constructing services")
    parser.add_argument('--resume', type=Path,
                        help='explicit native checkpoint continuation manifest; recreates a worker')
    parser.add_argument("--resume-run", type=Path, default=None, metavar="RUN_DIR",
                        help="resume an interrupted run directory in-place without resetting budget or history")
    parser.add_argument("--force-takeover", action="store_true",
                        help="force ownership takeover on --resume-run where permitted by owner_verdict")
    parser.add_argument("--fork-from", type=Path, default=None, metavar="RUN_DIR",
                        help="fork a new run directory after a completed attempt (read-only on source)")
    parser.add_argument("--after-attempt", type=str, default=None, metavar="ATTEMPT_ID",
                        help="completed attempt id to fork after (requires --fork-from and --into)")
    parser.add_argument("--into", type=Path, default=None, metavar="NEW_RUN_DIR",
                        help="target run directory for --fork-from (must not exist or must be empty)")
    parser.add_argument("--extend-wall-hours", type=float, default=None, metavar="HOURS",
                        help="audited wall-time extension in hours for --resume-run or --fork-from")
    parser.add_argument("--extend-attempts", type=int, default=None, metavar="COUNT",
                        help="audited max_attempts extension for --resume-run or --fork-from")
    parser.add_argument("--overlay", type=Path, action="append", metavar="FILE",
                        help="JSON merge patch, or list of them, applied to the config; repeat to"
                             " compose one-dimension fragments in the order given")
    args = parser.parse_args(argv)
    try:
        from multivac_rsi.run_takeover import OwnershipRefused as _TopOwnershipRefused
        if args.resume_run is not None and args.fork_from is not None:
            raise ValueError("cannot specify both --resume-run and --fork-from")
        if args.fork_from is None and args.into is not None:
            raise ValueError("--into requires --fork-from")
        if args.force_takeover and args.resume_run is None:
            raise ValueError("--force-takeover requires --resume-run")
        if args.resume_run is None and args.fork_from is None:
            if args.after_attempt is not None:
                raise ValueError("--after-attempt requires --fork-from <run_dir> --into <new_run_dir>")
            if args.extend_wall_hours is not None or args.extend_attempts is not None:
                raise ValueError("--extend-wall-hours and --extend-attempts require --resume-run or --fork-from")
            if args.config is None:
                raise ValueError("a configuration file, --resume-run <run_dir>, or --fork-from <run_dir> is required")

        # Patches do not compose, so each file stays a whole patch in its own
        # right and they are applied in the order the operator named them.
        overlay = [patch for path in (args.overlay or ())
                   for patch in _overlay_patches(path)] or None
        from multivac_rsi.run_resume import RunResume
        resume = RunResume.load(args.resume) if args.resume is not None else None

        if args.resume_run is not None:
            from multivac_rsi.run_fork import prepare_in_place_resume, validate_resume_vs_fork_mode
            validate_resume_vs_fork_mode(
                args.resume_run, after_attempt=args.after_attempt, target_run_dir=None
            )
            if args.check or args.check_plugins:
                try:
                    plan = prepare_in_place_resume(
                        args.resume_run,
                        force_takeover=args.force_takeover,
                        extend_wall_hours=args.extend_wall_hours,
                        extend_attempts=args.extend_attempts,
                        check_only=True,
                    )
                except _TopOwnershipRefused as refused:
                    print(json.dumps({"ok": False, "stop": "ownership_refused", "error": str(refused)},
                                     ensure_ascii=False))
                    return 1
                report = {
                    "ok": True,
                    "mode": "resume_check",
                    "run_dir": str(args.resume_run),
                    "resume_plan": plan,
                }
                if args.config is not None:
                    cfg = RunConfig.load(args.config, overlay=overlay)
                    findings: dict = {}
                    package = cfg.check_plugins(findings) if args.check_plugins else cfg.check()
                    report["task_id"] = package.task_spec.task_id
                    if findings:
                        report.update(findings)
                print(json.dumps(report, ensure_ascii=False))
                return 0
            try:
                plan = prepare_in_place_resume(
                    args.resume_run,
                    force_takeover=args.force_takeover,
                    extend_wall_hours=args.extend_wall_hours,
                    extend_attempts=args.extend_attempts,
                    check_only=False,
                )
            except _TopOwnershipRefused as refused:
                print(json.dumps({"ok": False, "stop": "ownership_refused", "error": str(refused)},
                                 ensure_ascii=False))
                return 1
            cfg_path = args.config if args.config is not None else (args.resume_run / "control" / "run_config.json")
            config = RunConfig.load(cfg_path, overlay=overlay)
            _install_stop_signals()
            from multivac_rsi.run_takeover import OwnershipLost as _OwnershipLost
            try:
                report = run_from_config(
                    config,
                    resume=resume,
                    force_takeover=args.force_takeover,
                    extend_wall_hours=args.extend_wall_hours,
                    extend_attempts=args.extend_attempts,
                    resume_plan=plan,
                )
            except _TopOwnershipRefused as refused:
                print(json.dumps({"ok": False, "stop": "ownership_refused", "error": str(refused)},
                                 ensure_ascii=False))
                return 1
            except _OwnershipLost as lost:
                print(json.dumps({"ok": False, "stop": "ownership_lost", "error": str(lost)},
                                 ensure_ascii=False))
                return 1
            except ControllerStop as stop:
                requested = _stop_request(config.run_dir)
                report = {"ok": False, "stop": "operator_stop" if requested else "controller_signal",
                          "signal": str(stop), **({"stop_request": requested} if requested else {})}
                print(json.dumps(report, ensure_ascii=False))
                _exit_abandoning_workers(130)
                return 130
            news = dict(_RESULT_FILE_FAILURE)
            if news:
                report = {**report, "result_file": news}
            print(json.dumps(report, ensure_ascii=False))
            if news.get("reason") in RESULT_NOT_WRITTEN_BY_US:
                return RESULT_NOT_WRITTEN_EXIT
            return 0 if report.get("ok") is True else 1

        if args.fork_from is not None:
            from multivac_rsi.child_runs import fork_layer_chain, locate_attempt_in_tree
            from multivac_rsi.run_fork import (
                _merge_patch,
                create_forked_run,
                stage_upper_layer_resume_checkpoint,
                validate_resume_vs_fork_mode,
            )
            if args.after_attempt is None:
                raise ValueError("--fork-from requires --after-attempt <attempt_id>")
            if args.into is None:
                raise ValueError("--fork-from requires --into <new_run_dir>")
            config_patch = None
            if overlay:
                merged_patch: dict = {}
                for patch in overlay:
                    merged_patch = _merge_patch(merged_patch, patch)
                config_patch = merged_patch
            chain = locate_attempt_in_tree(args.fork_from, args.after_attempt)
            if len(chain) > 1:
                src_root = Path(args.fork_from).resolve()
                dst_root = Path(args.into)
                if dst_root.is_symlink():
                    raise ValueError(f"target fork directory cannot be a symlink: {dst_root}")
                if dst_root.resolve() == src_root or dst_root.resolve().is_relative_to(src_root):
                    raise ValueError(
                        f"target directory {dst_root} must be a distinct directory outside source run {args.fork_from}"
                    )
                if dst_root.exists() and (not dst_root.is_dir() or any(dst_root.iterdir())):
                    raise ValueError(f"target fork directory already exists and is non-empty: {dst_root}")
                leaf_src = chain[-1]
                leaf_rel = leaf_src.resolve().relative_to(src_root)
                leaf_dst_preview = dst_root / leaf_rel
                if args.check or args.check_plugins:
                    leaf_plan = create_forked_run(
                        leaf_src,
                        after_attempt=args.after_attempt,
                        target_run_dir=leaf_dst_preview,
                        config_patch=config_patch,
                        extend_wall_hours=args.extend_wall_hours,
                        extend_attempts=args.extend_attempts,
                        check_only=True,
                    )
                    report = {
                        "ok": True,
                        "mode": "fork_check",
                        "multi_layer": True,
                        "depth": len(chain),
                        "source_chain": [str(p) for p in chain],
                        "source_run_dir": str(args.fork_from),
                        "target_run_dir": str(args.into),
                        "after_attempt": args.after_attempt,
                        "fork_plan": leaf_plan,
                    }
                    print(json.dumps(report, ensure_ascii=False))
                    return 0

                def _fork_leaf(src_leaf, *, after_attempt, target_run_dir, now_wall=None):
                    return create_forked_run(
                        src_leaf,
                        after_attempt=after_attempt,
                        target_run_dir=target_run_dir,
                        config_patch=config_patch,
                        extend_wall_hours=args.extend_wall_hours,
                        extend_attempts=args.extend_attempts,
                        now_wall=now_wall,
                        check_only=False,
                    )

                fork_plan = fork_layer_chain(
                    args.fork_from,
                    after_attempt=args.after_attempt,
                    target_root=args.into,
                    fork_leaf_fn=_fork_leaf,
                    extend_wall_s=(
                        float(args.extend_wall_hours) * 3600.0
                        if args.extend_wall_hours is not None
                        else None
                    ),
                )
                upper_staged = []
                for src_layer, dst_layer in zip(
                    fork_plan["source_chain"][:-1], fork_plan["target_chain"][:-1]
                ):
                    upper_staged.append(stage_upper_layer_resume_checkpoint(src_layer, dst_layer))
                fork_plan["upper_layer_checkpoints"] = upper_staged
            else:
                validate_resume_vs_fork_mode(
                    args.fork_from, after_attempt=args.after_attempt, target_run_dir=args.into
                )
                if args.check or args.check_plugins:
                    plan = create_forked_run(
                        args.fork_from,
                        after_attempt=args.after_attempt,
                        target_run_dir=args.into,
                        config_patch=config_patch,
                        extend_wall_hours=args.extend_wall_hours,
                        extend_attempts=args.extend_attempts,
                        check_only=True,
                    )
                    report = {
                        "ok": True,
                        "mode": "fork_check",
                        "source_run_dir": str(args.fork_from),
                        "target_run_dir": str(args.into),
                        "after_attempt": args.after_attempt,
                        "fork_plan": plan,
                    }
                    print(json.dumps(report, ensure_ascii=False))
                    return 0
                fork_plan = create_forked_run(
                    args.fork_from,
                    after_attempt=args.after_attempt,
                    target_run_dir=args.into,
                    config_patch=config_patch,
                    extend_wall_hours=args.extend_wall_hours,
                    extend_attempts=args.extend_attempts,
                    check_only=False,
                )
            config = RunConfig.load(args.into / "control" / "run_config.json")
            _install_stop_signals()
            from multivac_rsi.run_takeover import OwnershipLost as _OwnershipLost
            try:
                report = run_from_config(
                    config,
                    resume=resume,
                    extend_wall_hours=args.extend_wall_hours,
                    extend_attempts=args.extend_attempts,
                    resume_plan=fork_plan,
                )
            except _TopOwnershipRefused as refused:
                print(json.dumps({"ok": False, "stop": "ownership_refused", "error": str(refused)},
                                 ensure_ascii=False))
                return 1
            except _OwnershipLost as lost:
                print(json.dumps({"ok": False, "stop": "ownership_lost", "error": str(lost)},
                                 ensure_ascii=False))
                return 1
            except ControllerStop as stop:
                requested = _stop_request(config.run_dir)
                report = {"ok": False, "stop": "operator_stop" if requested else "controller_signal",
                          "signal": str(stop), **({"stop_request": requested} if requested else {})}
                print(json.dumps(report, ensure_ascii=False))
                _exit_abandoning_workers(130)
                return 130
            news = dict(_RESULT_FILE_FAILURE)
            if news:
                report = {**report, "result_file": news}
            print(json.dumps(report, ensure_ascii=False))
            if news.get("reason") in RESULT_NOT_WRITTEN_BY_US:
                return RESULT_NOT_WRITTEN_EXIT
            return 0 if report.get("ok") is True else 1

        config = RunConfig.load(args.config, overlay=overlay)
        if args.check or args.check_plugins:
            findings = {}
            package = config.check_plugins(findings) if args.check_plugins else config.check()
            if resume is not None:resume.validate(config)
            # The Agent is a harness and a model together, and the report named
            # only the model: which engine a configuration had selected was
            # nowhere in it, and nowhere in the launch summary built from it.
            # An omitted ``agent.harness`` is refused rather than defaulted --
            # ``AgentProcessSpec`` validates it to a non-empty, non-stub engine
            # -- so this names what was selected rather than warning about a
            # default, and a test pins the refusal so no default can appear here
            # unnoticed.
            agent = AgentProcessSpec.from_mapping(thaw_json(config.agent))
            report = {"ok": True, "mode": "plugin_configuration_check" if args.check_plugins else "configuration_check", "task_id": package.task_spec.task_id,
                      "transport": config.transport, "backend": config.backend,
                      "driver": agent.driver.to_dict()}
            # Written under its own name, because the launcher's list of notes
            # is pinned against this spelling
            # (test_every_note_the_controller_writes_is_one_the_launcher_reads).
            report["harness"] = agent.harness
            ignored = config.ignored_agent_env()
            if ignored:
                report["ignored_agent_env"] = ignored
            plan, _checked = config.observation_preflight(package)
            if plan.declared:
                report["observation_digest"] = plan.digest
            report.update(findings)
            # Under its own name, for the same reason ``harness`` is: the
            # launcher's list of notes is pinned against this spelling
            # (test_every_note_the_controller_writes_is_one_the_launcher_reads),
            # and ``report.update(findings)`` would satisfy the launcher while
            # leaving nothing for that test to find.
            if "layers" in findings:
                report["layers"] = findings["layers"]
            if "evaluation_notes" in findings:
                report["evaluation_notes"] = findings["evaluation_notes"]
        else:
            _install_stop_signals()
            from multivac_rsi.run_takeover import OwnershipLost as _OwnershipLost
            from multivac_rsi.run_takeover import OwnershipRefused as _OwnershipRefused
            try:
                report = run_from_config(config,resume=resume)
            except _OwnershipRefused as refused:
                # Nothing of this controller's reached that directory and
                # nothing may: the run in it is somebody else's, and even
                # ``control/result.json`` would be replaced on a live run. The
                # refusal is reported here and nowhere else.
                print(json.dumps({"ok": False, "stop": "ownership_refused", "error": str(refused)},
                                 ensure_ascii=False))
                return 1
            except _OwnershipLost as lost:
                # The other half of the refusal, and it arrives by a different
                # route: this controller did own the directory and lost it
                # mid-run. ``OwnershipLost`` is a ``RuntimeError`` -- outside
                # the ``(ValueError, KeyError, TypeError, OSError)`` below --
                # so without this it left a bare traceback on stderr and an
                # exit code nothing could read. The run wrote no summary
                # (``write_if_owned`` declined it), so this line is the only
                # report there will be, and it names the stop.
                print(json.dumps({"ok": False, "stop": "ownership_lost", "error": str(lost)},
                                 ensure_ascii=False))
                return 1
            except ControllerStop as stop:
                requested = _stop_request(config.run_dir)
                report = {"ok": False, "stop": "operator_stop" if requested else "controller_signal",
                          "signal": str(stop), **({"stop_request": requested} if requested else {})}
                print(json.dumps(report, ensure_ascii=False))
                _exit_abandoning_workers(130)
                return 130
        # The run's summary is written in the run's own ``finally``, after the
        # report above was built, so the news that it is not there arrives
        # here. Without this the last line a reader sees said the run was fine
        # and the directory it points at has no result in it.
        news = dict(_RESULT_FILE_FAILURE)
        if news:
            report = {**report, "result_file": news}
        print(json.dumps(report, ensure_ascii=False))
        if news.get("reason") in RESULT_NOT_WRITTEN_BY_US:
            return RESULT_NOT_WRITTEN_EXIT
        return 0 if report.get("ok") is True else 1
    except (ValueError, KeyError, TypeError, OSError) as error:
        # A message nobody vouches for is still withheld: it can carry a
        # provider credential or a configuration value. The text platform or
        # plugin code wrote is reported as ``error``, redacted by every real
        # secret value the controller holds (_failure_message); without it
        # AIME26 run b's log never said which credential was missing.
        # Everything else about the failure is reported too. A configuration check fails before a
        # run directory exists, so control/runtime_failure.json -- which has
        # carried these same frames for runtime failures all along -- is never
        # written, and a type plus a sentence that names neither a check nor a
        # file was the whole of a launch's controller.log. Four launches were
        # spent on one such failure (a snapshot with no entry-point metadata)
        # and it was misdiagnosed three times; its frames name
        # RunConfig.check, _selected_entries and plugin_reference.resolve, and
        # that line is the diagnosis.
        # HTTPError is an OSError, so a failed model request arrives here too,
        # and for a request the frames alone do not separate a refused key from
        # a refused model from exhausted quota. _failure_status adds the one
        # fact that does and cannot carry a value: the status integer.
        print(json.dumps({"ok": False, "error_type": type(error).__name__,
                          "failure_frames": _failure_frames(error),
                          "http_status": _failure_status(error),
                          **_failure_detail(error),
                          # A fault in the file the operator named is reported in
                          # full: a syntax position and an errno are facts about
                          # the input, not text out of it.
                          **_reading_failure(error, args),
                          # A refusal is already the whole text; the same words twice is noise.
                          **(_capability_refusal(error) or _failure_message(error)),
                          "message": "configuration or run startup failed; inspect the selected configuration and retained run evidence"}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
