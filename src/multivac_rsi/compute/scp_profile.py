"""SCP-Lab compute profile: a compute backend instance described as one SCP-Lab device.

The objects follow SCP-Lab v0.1 (``scp-lab.*.v0.1``) with the extensions in
``docs/SCP_LAB_COMPUTE_PROFILE.md`` section 7. Every extension is an extra
field (or an ``x-scp-*`` annotation inside an ``input_schema``); removing them
leaves an upstream v0.1 object, except that ``execution_mode`` may be the
extension value ``compute``.

This module is declarative: capability schemas, the device descriptor, the
conversion between multivac_rsi objects and JSON arguments, and a validator for the
JSON Schema subset the profile uses. ``device_runtime`` executes it.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

from multivac_rsi.compute.backend import Capabilities, Mount, NetworkMode, Policy, ResolvedLease
from multivac_rsi.compute.execution import ExecutionHandle, ExecutionObservation, ExecutionRequest
from multivac_rsi.compute.lease import ExecResult, LeaseSpec, Requester, Role, Usage

PROFILE = "multivac_rsi.scp-lab-compute.v0.1"
DEVICE_CLASS = "compute_backend"
RESOURCE_LEASE = "compute.lease"
DESCRIPTOR_SCHEMA = "scp-lab.device-descriptor.v0.1"
STATE_SCHEMA = "scp-lab.device-state.v0.1"
EXECUTION_SCHEMA = "scp-lab.execution.v0.1"
EXECUTION_MODES = ("schema_validation", "official_simulation", "mock", "hardware", "compute")
TERMINAL = frozenset({"succeeded", "failed", "cancelled", "unknown"})
# Option names whose values must never enter a descriptor or its revision.
_PRIVATE_OPTION = re.compile(r"identity|key|token|secret|password|credential|transport", re.IGNORECASE)


class ProtocolError(Exception):
    """A rejected request: no execution record is created."""

    def __init__(self, code: str, message: str, details: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = dict(details or {})

    def as_error(self) -> dict:
        return {"code": self.code, "message": self.message, "details": self.details}


# --------------------------------------------------------------- JSON Schema subset
def validate(schema: Mapping, value: Any, *, root: Mapping | None = None, path: str = "$") -> list[str]:
    """Return violations of the JSON Schema subset used by this profile and SCP-Lab v0.1.

    Supported: type, enum, const, required, properties, additionalProperties,
    items, minItems, maxItems, maxProperties, minLength, maxLength, pattern,
    minimum, maximum, exclusiveMinimum, anyOf, $ref (``#/$defs/...``).
    Annotations (title, default, description, ``x-scp-*``) are ignored.
    """
    root = schema if root is None else root
    if "$ref" in schema:
        name = schema["$ref"].removeprefix("#/$defs/")
        return validate(root["$defs"][name], value, root=root, path=path)
    errors: list[str] = []
    if "anyOf" in schema:
        if all(validate(option, value, root=root, path=path) for option in schema["anyOf"]):
            errors.append(f"{path}: matches no allowed form")
        return errors
    expected = schema.get("type")
    if expected is not None and not any(_is_type(value, name) for name in
                                        (expected if isinstance(expected, list) else [expected])):
        return [f"{path}: expected {expected}"]
    if "const" in schema and value != schema["const"]:
        errors.append(f"{path}: must equal {schema['const']!r}")
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: must be one of {schema['enum']!r}")
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            errors.append(f"{path}: shorter than {schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{path}: longer than {schema['maxLength']}")
        if "pattern" in schema and not re.search(schema["pattern"], value):
            errors.append(f"{path}: does not match {schema['pattern']}")
    if _is_type(value, "number"):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: below {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: above {schema['maximum']}")
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            errors.append(f"{path}: not above {schema['exclusiveMinimum']}")
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            errors.append(f"{path}: fewer than {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: more than {schema['maxItems']} items")
        if "items" in schema:
            for index, item in enumerate(value):
                errors += validate(schema["items"], item, root=root, path=f"{path}[{index}]")
    if isinstance(value, dict):
        if "maxProperties" in schema and len(value) > schema["maxProperties"]:
            errors.append(f"{path}: more than {schema['maxProperties']} properties")
        for name in schema.get("required", ()):
            if name not in value:
                errors.append(f"{path}: missing {name}")
        properties = schema.get("properties", {})
        extra = schema.get("additionalProperties", True)
        for name, item in value.items():
            if name in properties:
                errors += validate(properties[name], item, root=root, path=f"{path}.{name}")
            elif extra is False:
                errors.append(f"{path}: unexpected {name}")
            elif isinstance(extra, dict):
                errors += validate(extra, item, root=root, path=f"{path}.{name}")
    return errors


def _is_type(value: Any, name: str) -> bool:
    if name == "null":
        return value is None
    if name == "boolean":
        return isinstance(value, bool)
    if name == "integer":
        return type(value) is int
    if name == "number":
        return type(value) in (int, float) and math.isfinite(value)
    if name == "string":
        return isinstance(value, str)
    if name == "array":
        return isinstance(value, list)
    if name == "object":
        return isinstance(value, dict)
    return False


def annotated_paths(schema: Mapping, keyword: str, prefix: tuple[str, ...] = ()) -> list[tuple[str, ...]]:
    """Property paths whose schema carries ``keyword`` (an ``x-scp-*`` annotation)."""
    found = [prefix] if schema.get(keyword) else []
    for name, item in schema.get("properties", {}).items():
        found += annotated_paths(item, keyword, prefix + (name,))
    return found


# ------------------------------------------------------------- capability schemas
def _object(properties: Mapping, required: tuple[str, ...] = (), **extra) -> dict:
    return {"type": "object", "properties": dict(properties), "required": list(required),
            "additionalProperties": False, **extra}


def _nullable(schema: Mapping) -> dict:
    return {"anyOf": [dict(schema), {"type": "null"}]}


_HANDLE = {"type": "string", "minLength": 1, "x-scp-resource": RESOURCE_LEASE}
_STATE = {"type": "string", "enum": ["pending", "starting", "running", "exited", "gone", "preempted"]}
_STRINGS = {"type": "array", "items": {"type": "string"}}
_ENV = {"type": "object", "additionalProperties": {"type": "string"}, "x-scp-sensitive": True}
_USAGE = _object({name: _nullable({"type": "number", "minimum": 0}) for name in
                  ("wall_s", "gpu_s", "gpu_idle_s", "peak_mem_gb", "peak_gpu_mem_gb")},
                 ("wall_s", "gpu_s", "gpu_idle_s", "peak_mem_gb", "peak_gpu_mem_gb"))
_EXEC_RESULT = _object({"exit_code": {"type": "integer"}, "stdout": {"type": "string"},
                        "stderr": {"type": "string"}, "duration_s": {"type": "number", "minimum": 0},
                        "timed_out": {"type": "boolean"}},
                       ("exit_code", "stdout", "stderr", "duration_s", "timed_out"))


def _spec_schema(caps: Capabilities) -> dict:
    spec = _object({
        "role": {"type": "string", "enum": [role.value for role in Role]},
        "image": {"type": "string", "minLength": 1},
        "timeout_s": {"type": "number", "exclusiveMinimum": 0},
        "gpu": {"type": "number", "minimum": 0, "maximum": caps.max_gpu_per_lease},
        "gpu_mem_gb": _nullable({"type": "number", "exclusiveMinimum": 0}),
        "cpu": {"type": "number", "exclusiveMinimum": 0},
        "mem_gb": {"type": "number", "exclusiveMinimum": 0},
        "disk_gb": {"type": "number", "exclusiveMinimum": 0},
        "exclusive": {"type": "boolean"},
        "label": {"type": "string"},
        "rsi_id": _nullable({"type": "string"}),
    }, ("role", "image", "timeout_s"))
    if not caps.exclusive:
        spec["properties"]["exclusive"]["const"] = False
    return spec


def _policy_schema(caps: Capabilities) -> dict:
    mount = _object({"src": {"type": "string", "minLength": 1}, "dst": {"type": "string", "minLength": 1},
                     "read_only": {"type": "boolean"}}, ("src", "dst", "read_only"))
    mounts: dict = {"type": "array", "items": mount}
    if not caps.read_only_mounts and not caps.read_write_mounts:
        mounts["maxItems"] = 0
    elif not caps.read_write_mounts:
        mount["properties"]["read_only"]["const"] = True
    elif not caps.read_only_mounts:
        mount["properties"]["read_only"]["const"] = False
    env = dict(_ENV)
    if not caps.env_injection:
        env["maxProperties"] = 0
    policy = _object({
        "network": {"type": "string", "enum": sorted(mode.value for mode in caps.network_modes)},
        "egress_whitelist": _STRINGS,
        "mounts": mounts,
        "env": env,
        "allow_session": {"type": "boolean"},
        "command_denylist": _STRINGS,
        "gpu_pool": _nullable({"type": "string"}) if caps.supports_pools else {"type": "null"},
        "idle_gpu_release_s": _nullable({"type": "integer", "minimum": 1}),
        "read_only_root": {"type": "boolean"},
        "writable_paths": _STRINGS,
        "direct_ssh": {"type": "boolean"},
        "devices": ({"type": "array", "items": {"type": "string", "enum": sorted(caps.devices)}}
                    if caps.devices else {"type": "array", "maxItems": 0}),
    }, ("network",), **{"x-scp-caller": "trusted"})
    if not caps.sessions:
        policy["properties"]["allow_session"]["const"] = False
    if not caps.scoped_filesystem:
        policy["properties"]["read_only_root"]["const"] = False
    if not caps.direct_ssh:
        policy["properties"]["direct_ssh"]["const"] = False
    return policy


def _capability(capability_id: str, description: str, level: str | None, inputs: dict, result: dict, *,
                occupies_device: bool = True, cancellable: bool = False, criteria: str | None = None) -> dict:
    return {
        "capability_id": capability_id,
        "version": "0.1.0",
        "description": description,
        "input_schema": inputs,
        "result_schema": result,
        "completion_criteria": criteria or "The backend call returned; the result is the backend's observation.",
        "access_level": level,
        "defaults_policy": "not_applied",
        # extensions (section 7.1, 7.4)
        "occupies_device": occupies_device,
        "cancellation_supported": cancellable,
    }


def capability_catalog(backend) -> list[dict]:
    """The capabilities this backend instance offers, derived from its declarations."""
    caps = backend.capabilities()
    transfer = bool(getattr(backend, "supports", lambda _: False)("transfer_control"))
    handle = {"handle": _HANDLE}
    catalog = [
        _capability("compute.provision", "Create a compute unit for a resolved lease; returns once the "
                    "scheduler accepted it, possibly before it runs.", "L3",
                    _object({"lease_id": {"type": "string", "pattern": r"^lease-[a-f0-9]{12}$"},
                             "spec": _spec_schema(caps), "policy": _policy_schema(caps),
                             "requester": {"type": "string", "enum": [r.value for r in Requester],
                                           "x-scp-caller": "trusted"},
                             "task_id": {"type": "string"}, "run_id": {"type": "string"}},
                            ("lease_id", "spec", "policy", "requester", "task_id", "run_id")),
                    _object({"handle": _HANDLE}, ("handle",)),
                    criteria="The scheduler accepted the unit and returned its handle."),
        _capability("compute.status", "Observe the scheduler state of a compute unit.", "L3",
                    _object(handle, ("handle",)), _object({"state": _STATE}, ("state",)), occupies_device=False),
        _capability("compute.exec", "Run a command inside a compute unit.", "L4",
                    _object({"handle": _HANDLE, "argv": {"type": "array", "items": {"type": "string"},
                                                         "minItems": 1},
                             "env": _ENV, "timeout_s": {"type": "number", "exclusiveMinimum": 0},
                             # A progress deadline inside timeout_s: seconds the command may
                             # produce no output before the device stops waiting for it.
                             # Optional, and sent only when a caller asks, so an ordinary
                             # execution's recorded arguments are unchanged.
                             "inactivity_timeout_s": {"type": "integer", "exclusiveMinimum": 0},
                             # a mediated interactive session's channel (in-process; see section 8)
                             "channel": {"type": "string", "pattern": "^session-[a-f0-9]{12}$"}},
                            ("handle", "argv", "env", "timeout_s")),
                    _EXEC_RESULT,
                    criteria="The command finished or timed out; a nonzero exit code is a result, not a failure."),
        _capability("compute.copy_in", "Copy a Host path into a compute unit.", "L3",
                    _object({"handle": _HANDLE, "src": {"type": "string", "minLength": 1},
                             "dst": {"type": "string", "minLength": 1}}, ("handle", "src", "dst")),
                    _object({}), cancellable=transfer),
        _capability("compute.copy_out", "Copy a path out of a compute unit into a Host directory.", "L3",
                    _object({"handle": _HANDLE, "src": {"type": "string", "minLength": 1},
                             "dst": {"type": "string", "minLength": 1}}, ("handle", "src", "dst")),
                    _object({}), cancellable=transfer),
        _capability("compute.logs", "Read log lines of a compute unit.", "L3",
                    _object({"handle": _HANDLE, "since": _nullable({"type": "number"}),
                             "audience": {"type": "string", "enum": ["host", "agent"]}}, ("handle",)),
                    _object({"lines": _STRINGS}, ("lines",)), occupies_device=False),
        _capability("compute.usage", "Report measured usage; null means not measured.", "L3",
                    _object(handle, ("handle",)), _USAGE, occupies_device=False),
        _capability("compute.release", "Release a compute unit and report its final state.", "L3",
                    _object(handle, ("handle",)),
                    _object({"final_state": _STATE, "usage": _USAGE, "resource_released": {"type": "boolean"}},
                            ("final_state", "usage", "resource_released")),
                    criteria="The scheduler confirmed the final state; resource_released is true only when gone."),
    ]
    if caps.tracked_executions and all(callable(getattr(backend, name, None)) for name in
                                       ("begin_execution", "lookup_execution", "observe_execution",
                                        "cancel_execution")):
        request_id = {"type": "string", "pattern": r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$"}
        identity = {"handle": _HANDLE, "execution_id": {"type": "string", "minLength": 1},
                    "request_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"}}
        observation = _object({"state": {"type": "string", "enum": ["pending", "running", "completed", "failed",
                                                                     "cancelled"]},
                               "result": _nullable(_EXEC_RESULT), **{k: v for k, v in identity.items()
                                                                       if k != "handle"}},
                              ("state", "result", "execution_id", "request_sha256"))
        execution = _object({k: v for k, v in identity.items() if k != "handle"}, ("execution_id", "request_sha256"))
        catalog += [
            _capability("compute.execution_begin", "Start a tracked command bound to request_id; idempotent per "
                        "request_id and returns before the command ends.", "L4",
                        _object({"handle": _HANDLE, "request_id": request_id,
                                 "argv": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                                 "env": _ENV, "timeout_s": {"type": "integer", "minimum": 1}},
                                ("handle", "request_id", "argv", "env", "timeout_s")),
                        execution, criteria="The backend bound request_id to one command identity."),
            _capability("compute.execution_lookup", "Find the command bound to request_id; never starts one.", "L3",
                        _object({"handle": _HANDLE, "request_id": request_id}, ("handle", "request_id")),
                        _object({"execution": _nullable(execution)}, ("execution",)), occupies_device=False),
            _capability("compute.execution_observe", "Observe a tracked command.", "L3",
                        _object(identity, tuple(identity)), observation, occupies_device=False),
            _capability("compute.execution_cancel", "Ask the backend to cancel a tracked command; returns the "
                        "observed state, not an assumed cancellation.", "L4",
                        _object(identity, tuple(identity)), observation),
        ]
    if caps.direct_ssh and hasattr(backend, "ssh_grant"):
        grant = {"type": "string", "pattern": r"^ssh-[a-f0-9]{16}$"}
        catalog += [
            _capability("compute.ssh_grant", "Authorize a caller-held public key for the unit's sshd; the "
                        "connection itself is a Host byte relay outside the record.", "L4",
                        _object({"handle": _HANDLE, "grant_id": grant,
                                 "public_key": {"type": "string", "pattern": r"^[a-z0-9-]+ [A-Za-z0-9+/=]+$"}},
                                ("handle", "grant_id", "public_key")),
                        _object({"user": {"type": "string"}}, ("user",)),
                        criteria="The key line and session recorder are installed in the unit."),
            _capability("compute.ssh_revoke", "Remove a granted key and collect the unit-side session record.",
                        "L3", _object({"handle": _HANDLE, "grant_id": grant}, ("handle", "grant_id")),
                        _object({"record": {"type": "string"}}, ("record",)),
                        criteria="The key line is removed; the record is the unit's, not tamper-proof."),
        ]
    trusted = {"x-scp-caller": "trusted"}
    if callable(getattr(backend, "attach_resource", None)):
        catalog.append(_capability(
            "compute.attach", "Attach a unit retained from an earlier process, checked against its original "
            "resolved lease; it becomes a resource of this device.", "L3",
            _object({"handle": {"type": "string", "minLength": 1, **trusted},
                     "resolved_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$", **trusted}},
                    ("handle", "resolved_sha256")),
            _object({"handle": _HANDLE, "resolved_sha256": {"type": "string"}}, ("handle", "resolved_sha256")),
            criteria="The backend fenced the unit and confirmed its identity."))
    if callable(getattr(backend, "prepare_workspace_restore", None)):
        catalog.append(_capability(
            "compute.workspace.restore", "Prepare a retained Host workspace for a new runtime unit.", "L3",
            _object({"path": {"type": "string", "minLength": 1, **trusted},
                     "role": {"type": "string", "enum": [role.value for role in Role]}}, ("path", "role")),
            _object({})))
    if callable(getattr(backend, "install_platform_runtime", None)):
        catalog.append(_capability(
            "compute.runtime.install", "Install the Host's immutable platform runtime archive into a unit.", "L3",
            _object({"handle": _HANDLE, "archive": {"type": "string", "minLength": 1, **trusted},
                     "sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
                     "destination": {"type": "string", "minLength": 1, **trusted}},
                    ("handle", "archive", "sha256", "destination")),
            _EXEC_RESULT))
    if caps.sessions and hasattr(backend, "machine_entry"):
        catalog.append(_capability(
            "compute.session_entry", "Connection entry for an interactive session; never carries keys.", "L3",
            _object({"handle": _HANDLE, "lease_id": {"type": "string"}}, ("handle",)),
            {"type": "object"}, occupies_device=False))
    catalog += declared_capabilities(backend, {item["capability_id"] for item in catalog})
    return catalog


# ------------------------------------------------- backend-declared capabilities
#: Extension field on a capability the backend itself declared (section 7.12).
DECLARED_BY_BACKEND = "declared_by_backend"


def declared_capability(capability_id: str, description: str, level: str, inputs: Mapping, result: Mapping, *,
                        occupies_device: bool = True, criteria: str | None = None) -> dict:
    """Build one capability for ``backend.device_capabilities()``.

    A device-specific capability acts on one live resource of the device, so
    its input must carry ``handle``; the gateway fills it from the lease and a
    caller can never name another unit. Mark secret inputs with
    ``"x-scp-sensitive": True`` so records keep only their digest.
    """
    properties = dict(inputs.get("properties", {}))
    properties["handle"] = _HANDLE
    body = _object(properties, tuple(sorted({"handle", *inputs.get("required", ())})))
    capability = _capability(capability_id, description, level, body, dict(result),
                             occupies_device=occupies_device, criteria=criteria)
    capability[DECLARED_BY_BACKEND] = True
    return capability


def declared_capabilities(backend, taken: set[str] | frozenset[str] = frozenset()) -> list[dict]:
    """The capabilities a backend adds beyond the profile, checked.

    A backend opts in with two methods: ``device_capabilities()`` returns the
    descriptors (built with :func:`declared_capability`) and
    ``call_device_capability(capability_id, arguments)`` serves them and
    returns the result object. Ids stay in the ``compute.`` namespace and
    may not shadow a profile capability.
    """
    declare = getattr(backend, "device_capabilities", None)
    if not callable(declare):
        return []
    if not callable(getattr(backend, "call_device_capability", None)):
        raise ValueError("a backend that declares device capabilities must implement call_device_capability")
    declared, seen = [], set(taken)
    for capability in declare():
        identifier = capability.get("capability_id") if isinstance(capability, Mapping) else None
        if not isinstance(identifier, str) or not re.fullmatch(r"compute\.[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+",
                                                                  identifier):
            raise ValueError(f"declared capability id {identifier!r} must be compute.<group>.<name>")
        if identifier in seen:
            raise ValueError(f"declared capability {identifier!r} duplicates another capability")
        if capability.get(DECLARED_BY_BACKEND) is not True or "handle" not in capability["input_schema"].get(
                "required", ()):
            raise ValueError(f"declared capability {identifier!r} must be built with declared_capability")
        seen.add(identifier)
        declared.append(dict(capability))
    return declared


# --------------------------------------------------------------------- descriptor
def _public_options(options: Mapping | None) -> dict:
    public = {}
    for name, value in sorted((options or {}).items()):
        if _PRIVATE_OPTION.search(name):
            continue
        try:
            public[name] = json.loads(json.dumps(value, default=str, sort_keys=True))
        except (TypeError, ValueError):
            public[name] = type(value).__name__
    return public


def backend_id(backend) -> str:
    kind = type(backend)
    return f"{kind.__module__}:{kind.__qualname__}"


def descriptor_revision(backend, options: Mapping | None = None) -> str:
    """Backend class, its non-secret options and the adapter source; fixed for the instance."""
    try:
        source = Path(inspect.getsourcefile(type(backend)) or "").read_bytes()
    except (OSError, TypeError):
        source = b""
    body = {"profile": PROFILE, "backend_id": backend_id(backend), "options": _public_options(options),
            "source_sha256": hashlib.sha256(source).hexdigest()}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def describe(device_id: str, backend, *, options: Mapping | None = None, execution_mode: str = "compute",
             max_concurrent_executions: int | None = None, display_name: str | None = None) -> dict:
    if execution_mode not in EXECUTION_MODES:
        raise ValueError(f"execution_mode must be one of {EXECUTION_MODES}")
    caps = backend.capabilities()
    capabilities = capability_catalog(backend)
    compute = {name: value for name, value in asdict(caps).items()
               if name not in ("name", "notes", "max_gpu_per_lease", "network_modes", "gpu_types")}
    compute["gpu_types"] = sorted(caps.gpu_types)
    compute["devices"] = sorted(caps.devices)
    return {
        "schema_version": DESCRIPTOR_SCHEMA,
        "device_id": device_id,
        "model_id": caps.name,
        "device_class": DEVICE_CLASS,
        "display_name": display_name or device_id,
        "backend_id": backend_id(backend),
        "execution_mode": execution_mode,
        "physical_execution": False,
        "cancellation_supported": any(item["cancellation_supported"] for item in capabilities),
        "provider": None,
        "configuration_version": None,
        "state_schema": _object({"resources": {"type": "object"}, "active_run_ids": _STRINGS,
                                 "unreleased_resources": _STRINGS}),
        "descriptor_revision": descriptor_revision(backend, options),
        "capabilities": capabilities,
        # extensions (section 7.1, 7.3)
        "profile": PROFILE,
        "max_concurrent_executions": max_concurrent_executions,
        "compute": compute,
    }


# ------------------------------------------------------- multivac-rsi <-> JSON arguments
def lease_arguments(resolved: ResolvedLease) -> dict:
    spec = asdict(resolved.spec)
    spec["role"] = resolved.spec.role.value
    policy = asdict(resolved.policy)
    policy["network"] = resolved.policy.network.value
    policy["env"] = dict(resolved.policy.env)
    for name in ("egress_whitelist", "command_denylist", "writable_paths", "devices"):
        policy[name] = list(policy[name])
    policy["mounts"] = [asdict(mount) for mount in resolved.policy.mounts]
    if not policy["devices"]:
        del policy["devices"]  # recorded arguments of a lease that needs no device stay as they were
    return {"lease_id": resolved.id, "spec": spec, "policy": policy,
            "requester": resolved.requester.value, "task_id": resolved.task_id, "run_id": resolved.run_id}


def resolved_lease(arguments: Mapping) -> ResolvedLease:
    policy = dict(arguments["policy"])
    policy["network"] = NetworkMode(policy["network"])
    policy["mounts"] = tuple(Mount(**mount) for mount in policy.get("mounts", ()))
    for name in ("egress_whitelist", "command_denylist", "writable_paths", "devices"):
        policy[name] = tuple(policy.get(name, ()))
    return ResolvedLease(id=arguments["lease_id"], spec=LeaseSpec(**arguments["spec"]), policy=Policy(**policy),
                         requester=Requester(arguments["requester"]), task_id=arguments["task_id"],
                         run_id=arguments["run_id"])


def exec_result_json(result: ExecResult) -> dict:
    return {"exit_code": result.exit_code, "stdout": result.stdout, "stderr": result.stderr,
            "duration_s": float(result.duration_s), "timed_out": bool(result.timed_out)}


def exec_result(body: Mapping) -> ExecResult:
    return ExecResult(exit_code=body["exit_code"], stdout=body["stdout"], stderr=body["stderr"],
                      duration_s=body["duration_s"], timed_out=body["timed_out"])


def usage_json(usage: Usage) -> dict:
    return {name: (None if value is None else float(value)) for name, value in asdict(usage).items()}


def usage(body: Mapping) -> Usage:
    return Usage(**body)


def execution_request_json(request) -> dict:
    return {"request_id": request.request_id, "argv": list(request.argv), "env": dict(request.env),
            "timeout_s": request.timeout_s}


def execution_request(body: Mapping) -> ExecutionRequest:
    return ExecutionRequest(body["request_id"], tuple(body["argv"]), dict(body["env"]), body["timeout_s"])


def execution_handle_json(handle) -> dict:
    return {"execution_id": handle.id, "request_sha256": handle.request_sha256}


def execution_handle(body: Mapping) -> ExecutionHandle:
    return ExecutionHandle(body["execution_id"], body["request_sha256"])


def execution_observation_json(observation) -> dict:
    return {**execution_handle_json(observation.handle), "state": observation.state,
            "result": None if observation.result is None else exec_result_json(observation.result)}


def execution_observation(body: Mapping) -> ExecutionObservation:
    return ExecutionObservation(execution_handle(body), body["state"],
                                None if body["result"] is None else exec_result(body["result"]))


def strip_extensions(document: Mapping, kind: str) -> dict:
    """Project to the upstream v0.1 object (conformance tests): drop field extensions and
    map the value extension ``execution_mode = compute`` to ``hardware``."""
    extensions = {
        "descriptor": {"profile", "max_concurrent_executions", "compute"},
        "capability": {"occupies_device", "cancellation_supported"},
        "state": {"profile", "active_run_ids", "durability"},
        "execution": {"profile", "resource_released"},
    }[kind]
    body = {name: value for name, value in document.items() if name not in extensions}
    if body.get("execution_mode") == "compute":  # a value extension: checked as hardware (section 7)
        body["execution_mode"] = "hardware"
    if kind == "descriptor":
        body["capabilities"] = [strip_extensions(item, "capability") for item in body["capabilities"]]
    return body
