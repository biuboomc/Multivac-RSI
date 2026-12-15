"""Core contracts, protocols, schema validation, and errors for Logical Devices.

See ``docs/RFC_LOGICAL_DEVICES.md`` for the design boundary and security invariants.
This module imports no task plugins and no specific compute backend implementations.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, runtime_checkable

from multivac_rsi.compute import scp_profile

ENTRY_POINT_GROUP = "multivac_rsi.logical_devices"
DESCRIPTOR_SCHEMA = scp_profile.DESCRIPTOR_SCHEMA  # "scp-lab.device-descriptor.v0.1"
STATE_SCHEMA = scp_profile.STATE_SCHEMA            # "scp-lab.device-state.v0.1"
EXECUTION_SCHEMA = scp_profile.EXECUTION_SCHEMA    # "scp-lab.execution.v0.1"
BINDING_SCHEMA = "multivac_rsi.logical_device_bindings.v1"

CAPABILITY_FAMILIES = frozenset({"observe", "act", "collect", "execute", "manage"})
ACCESS_MODES = frozenset({"managed", "leased"})
AUDIENCES = frozenset({"outer_agent", "inner_model"})
OPERATION_STATUSES = frozenset({"accepted", "running", "succeeded", "failed", "cancelled", "unknown"})
TERMINAL_STATUSES = frozenset({"succeeded", "failed", "cancelled", "unknown"})

# Strict whitelist of JSON Schema keywords supported by scp_profile.validate plus safe annotations.
SUPPORTED_SCHEMA_KEYWORDS = frozenset({
    "type",
    "enum",
    "const",
    "required",
    "properties",
    "additionalProperties",
    "items",
    "minItems",
    "maxItems",
    "maxProperties",
    "minLength",
    "maxLength",
    "pattern",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "anyOf",
    "$ref",
    "$defs",
    "title",
    "default",
    "description",
    "x-scp-caller",
    "x-scp-resource",
    "x-scp-sensitive",
})

_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
_PRIVATE_KEY_RE = re.compile(
    r"(identity|key|token|secret|password|credential|transport|host_path|endpoint|base_url|handle|socket)",
    re.IGNORECASE,
)
_FORBIDDEN_INJECT_KEYS = frozenset({
    "trusted",
    "__trusted__",
    "caller",
    "audience",
    "requester",
    "run_id",
    "layer",
    "host_path",
    "backend_handle",
    "handle",
})
# Reserved raw compute / evaluation / admin capability prefixes that device.call may never dispatch directly.
_RESERVED_MANAGED_PREFIXES = ("heval.", "eval.", "compute.lease.", "compute.container.", "host.", "admin.")


# ------------------------------------------------------------------ Errors

class DeviceError(RuntimeError):
    """Base public error for logical device binding or runtime calls."""

    def __init__(self, message: str, *, code: str = "device_error", details: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.details = dict(details or {})


class DeviceConfigError(DeviceError):
    """Startup discovery, binding, or preflight rejection (fail-closed)."""

    def __init__(self, message: str, *, code: str = "config_error", details: Mapping[str, Any] | None = None) -> None:
        super().__init__(message, code=code, details=details)


class DeviceAccessError(DeviceError):
    """Uniform restricted access/authorization error (never leaks hidden existence)."""

    def __init__(self, message: str = "device or capability is not available", *, code: str = "not_available",
                 details: Mapping[str, Any] | None = None) -> None:
        super().__init__(message, code=code, details=details)


class DeviceValidationError(DeviceError):
    """Schema, descriptor revision, or argument validation failure."""

    def __init__(self, message: str, *, code: str = "validation_error", details: Mapping[str, Any] | None = None) -> None:
        super().__init__(message, code=code, details=details)


class DeviceConflictError(DeviceError):
    """Idempotency / request_id conflict or non-retryable unknown state."""

    def __init__(self, message: str, *, code: str = "conflict", details: Mapping[str, Any] | None = None) -> None:
        super().__init__(message, code=code, details=details)


# ------------------------------------------------------------------ Helpers

def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_canonical(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def valid_identifier(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise DeviceValidationError(f"{label} must match ^[a-zA-Z0-9][a-zA-Z0-9._-]{{0,63}}$", code="invalid_id")
    return value


def sanitize_public_mapping(mapping: Mapping[str, Any]) -> dict[str, Any]:
    """Strip any private/secret/path/endpoint/handle keys recursively before agent projection."""
    out: dict[str, Any] = {}
    for k, v in mapping.items():
        ks = str(k)
        if _PRIVATE_KEY_RE.search(ks):
            continue
        if isinstance(v, Mapping):
            out[ks] = sanitize_public_mapping(v)
        elif isinstance(v, list):
            out[ks] = [sanitize_public_mapping(x) if isinstance(x, Mapping) else x for x in v]
        else:
            out[ks] = v
    return out


# ------------------------------------------------------------------ Strict Schema Validation

def validate_schema_definition(schema: Mapping[str, Any], *, path: str = "$") -> None:
    """Reject unsupported JSON Schema keywords at load time (RFC §4)."""
    if not isinstance(schema, Mapping):
        raise DeviceValidationError(f"{path}: schema must be a JSON object", code="invalid_schema")
    unknown = sorted(set(schema.keys()) - SUPPORTED_SCHEMA_KEYWORDS)
    if unknown:
        raise DeviceValidationError(
            f"{path}: unsupported JSON Schema keyword(s): {', '.join(unknown)}",
            code="unsupported_schema_keyword",
        )
    if "$defs" in schema:
        defs = schema["$defs"]
        if not isinstance(defs, Mapping):
            raise DeviceValidationError(f"{path}.$defs must be an object", code="invalid_schema")
        for name, sub in defs.items():
            validate_schema_definition(sub, path=f"{path}.$defs.{name}")
    if "properties" in schema:
        props = schema["properties"]
        if not isinstance(props, Mapping):
            raise DeviceValidationError(f"{path}.properties must be an object", code="invalid_schema")
        for name, sub in props.items():
            validate_schema_definition(sub, path=f"{path}.properties.{name}")
    if "additionalProperties" in schema:
        ap = schema["additionalProperties"]
        if not isinstance(ap, bool):
            validate_schema_definition(ap, path=f"{path}.additionalProperties")
    if "items" in schema:
        validate_schema_definition(schema["items"], path=f"{path}.items")
    if "anyOf" in schema:
        opts = schema["anyOf"]
        if not isinstance(opts, list) or not opts:
            raise DeviceValidationError(f"{path}.anyOf must be a non-empty list", code="invalid_schema")
        for idx, sub in enumerate(opts):
            validate_schema_definition(sub, path=f"{path}.anyOf[{idx}]")


def _enforce_default_closed_objects(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Close object schemas by default (additionalProperties=False unless explicitly set)."""
    out = dict(schema)
    if out.get("type") == "object" and "additionalProperties" not in out:
        out["additionalProperties"] = False
    if isinstance(out.get("properties"), Mapping):
        out["properties"] = {
            k: _enforce_default_closed_objects(v) if isinstance(v, Mapping) else v
            for k, v in out["properties"].items()
        }
    if isinstance(out.get("items"), Mapping):
        out["items"] = _enforce_default_closed_objects(out["items"])
    if isinstance(out.get("anyOf"), list):
        out["anyOf"] = [
            _enforce_default_closed_objects(v) if isinstance(v, Mapping) else v
            for v in out["anyOf"]
        ]
    if isinstance(out.get("$defs"), Mapping):
        out["$defs"] = {
            k: _enforce_default_closed_objects(v) if isinstance(v, Mapping) else v
            for k, v in out["$defs"].items()
        }
    return out


def _path_present(value: Any, path: tuple[str, ...]) -> bool:
    cur = value
    for seg in path:
        if not isinstance(cur, Mapping) or seg not in cur:
            return False
        cur = cur[seg]
    return True


def _check_forbidden_keys(value: Any, *, path: str = "$") -> None:
    if isinstance(value, Mapping):
        for k, v in value.items():
            if str(k) in _FORBIDDEN_INJECT_KEYS:
                raise DeviceAccessError(
                    f"{path}.{k}: caller may not supply restricted control field",
                    code="forbidden_field",
                )
            _check_forbidden_keys(v, path=f"{path}.{k}")
    elif isinstance(value, list):
        for idx, item in enumerate(value):
            _check_forbidden_keys(item, path=f"{path}[{idx}]")


def validate_arguments(
    schema: Mapping[str, Any],
    arguments: Any,
    *,
    caller: str = "agent",
) -> None:
    """Validate arguments against schema AND explicitly enforce x-scp-* annotations."""
    if not isinstance(arguments, Mapping):
        raise DeviceValidationError("arguments must be a JSON object", code="invalid_arguments")

    if caller != "trusted":
        _check_forbidden_keys(arguments)
        # Explicit runtime enforcement of x-scp-caller and x-scp-resource (RFC §4)
        for p in scp_profile.annotated_paths(schema, "x-scp-caller"):
            sub = schema
            for seg in p:
                sub = (sub.get("properties") or {}).get(seg, {})
            if sub.get("x-scp-caller") == "trusted" and _path_present(arguments, p):
                raise DeviceAccessError(
                    f"field {'.'.join(p) or '$'} requires trusted caller",
                    code="trusted_field_forbidden",
                )
        for p in scp_profile.annotated_paths(schema, "x-scp-resource"):
            if _path_present(arguments, p):
                raise DeviceAccessError(
                    f"field {'.'.join(p) or '$'} carries an internal resource handle",
                    code="resource_handle_forbidden",
                )

    closed = _enforce_default_closed_objects(schema)
    violations = scp_profile.validate(closed, arguments)
    if violations:
        raise DeviceValidationError("; ".join(violations), code="schema_violation")


def validate_result(schema: Mapping[str, Any], result: Any) -> None:
    """Validate managed operation result against declared result_schema."""
    closed = _enforce_default_closed_objects(schema)
    violations = scp_profile.validate(closed, result)
    if violations:
        raise DeviceValidationError(f"invalid device result: {'; '.join(violations)}", code="invalid_result")


def project_agent_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of input_schema with trusted-only and internal-resource fields stripped."""
    if not isinstance(schema, Mapping):
        return {}
    out = dict(schema)
    if isinstance(out.get("properties"), Mapping):
        kept_props: dict[str, Any] = {}
        dropped: set[str] = set()
        for k, sub in out["properties"].items():
            if isinstance(sub, Mapping) and (sub.get("x-scp-caller") == "trusted" or sub.get("x-scp-resource")):
                dropped.add(k)
                continue
            kept_props[k] = project_agent_schema(sub) if isinstance(sub, Mapping) else sub
        out["properties"] = kept_props
        if isinstance(out.get("required"), list):
            out["required"] = [r for r in out["required"] if r not in dropped]
    return out


def redact_sensitive_arguments(schema: Mapping[str, Any], arguments: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of arguments with x-scp-sensitive paths replaced by '[REDACTED]'."""
    sensitive_paths = set(scp_profile.annotated_paths(schema, "x-scp-sensitive"))

    def _walk(val: Any, prefix: tuple[str, ...]) -> Any:
        if prefix in sensitive_paths:
            return "[REDACTED]"
        if isinstance(val, Mapping):
            return {k: _walk(v, prefix + (str(k),)) for k, v in val.items()}
        if isinstance(val, list):
            return [_walk(v, prefix) for v in val]
        return val

    return _walk(arguments, ())


def validate_descriptor(descriptor: Mapping[str, Any]) -> dict[str, Any]:
    """Validate an internal logical device descriptor (SCP-Lab v0.1 + RFC §3.2)."""
    if not isinstance(descriptor, Mapping):
        raise DeviceConfigError("device descriptor must be an object", code="invalid_descriptor")
    if descriptor.get("schema_version") != DESCRIPTOR_SCHEMA:
        raise DeviceConfigError(
            f"device descriptor schema_version must be {DESCRIPTOR_SCHEMA!r}",
            code="invalid_descriptor",
        )
    device_id = valid_identifier(descriptor.get("device_id"), "descriptor.device_id")
    device_class = valid_identifier(descriptor.get("device_class"), "descriptor.device_class")
    caps = descriptor.get("capabilities")
    if not isinstance(caps, list) or not caps:
        raise DeviceConfigError(f"device {device_id!r} must declare at least one capability", code="invalid_descriptor")

    seen_caps: set[str] = set()
    validated_caps: list[dict[str, Any]] = []
    for cap in caps:
        if not isinstance(cap, Mapping):
            raise DeviceConfigError("capability entry must be an object", code="invalid_descriptor")
        cap_id = valid_identifier(cap.get("capability_id"), "capability.capability_id")
        if cap_id in seen_caps:
            raise DeviceConfigError(f"duplicate capability_id {cap_id!r} on device {device_id!r}", code="duplicate_capability")
        seen_caps.add(cap_id)
        version = cap.get("version")
        if not isinstance(version, str) or not version.strip():
            raise DeviceConfigError(f"capability {cap_id!r} requires non-empty version", code="invalid_descriptor")
        family = cap.get("family")
        if family not in CAPABILITY_FAMILIES:
            raise DeviceConfigError(f"capability {cap_id!r} has unsupported family {family!r}", code="invalid_descriptor")
        modes = cap.get("access_modes")
        if not isinstance(modes, (list, tuple)) or not modes or not set(modes) <= ACCESS_MODES:
            raise DeviceConfigError(f"capability {cap_id!r} has invalid access_modes {modes!r}", code="invalid_descriptor")
        input_schema = cap.get("input_schema")
        result_schema = cap.get("result_schema")
        validate_schema_definition(input_schema, path=f"{cap_id}.input_schema")
        validate_schema_definition(result_schema, path=f"{cap_id}.result_schema")
        completion = cap.get("completion_criteria")
        if not isinstance(completion, str) or not completion.strip():
            raise DeviceConfigError(f"capability {cap_id!r} requires completion_criteria", code="invalid_descriptor")
        validated_caps.append(dict(cap))

    out = dict(descriptor)
    out["device_id"] = device_id
    out["device_class"] = device_class
    out["capabilities"] = validated_caps
    if not isinstance(out.get("descriptor_revision"), str) or not out["descriptor_revision"].strip():
        out["descriptor_revision"] = compute_descriptor_revision(out)
    return out


def compute_descriptor_revision(descriptor: Mapping[str, Any]) -> str:
    """Stable SHA-256 revision over implementation, non-sensitive config, schemas, and member metadata."""
    material = sanitize_public_mapping({
        k: v for k, v in descriptor.items() if k != "descriptor_revision"
    })
    return "sha256:" + sha256_canonical(material)[:32]


def is_reserved_managed_capability(capability_id: str) -> bool:
    return any(capability_id.startswith(prefix) for prefix in _RESERVED_MANAGED_PREFIXES)


# ------------------------------------------------------------------ Data Models & Protocols

@dataclass(frozen=True)
class CallContext:
    """Host-constructed context passed to ManagedOperations (never Agent-forged)."""

    run_id: str
    layer: int
    audience: str
    requester: str
    device_id: str
    capability_id: str
    descriptor_revision: str
    request_id: str
    operation_id: str
    split: str
    limits: Mapping[str, Any] = field(default_factory=dict)
    services: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OperationRef:
    """Handle linking a Host-reserved logical operation_id to its status and visible result."""

    operation_id: str
    status: str
    result: Mapping[str, Any] | None = None
    error: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    execution_run_id: str | None = None
    lease_refs: tuple[str, ...] = ()
    usage_refs: tuple[str, ...] = ()
    artifact_refs: tuple[str, ...] = ()
    publish_candidates: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.operation_id, str) or not self.operation_id:
            raise ValueError("operation_id must be non-empty")
        if self.status not in OPERATION_STATUSES:
            raise ValueError(f"unsupported operation status {self.status!r}")


@dataclass(frozen=True)
class GrantSpec:
    """One run-level grant selecting a capability, access mode, audience, split, and optional limits."""

    capability_id: str
    mode: str
    audience: str
    split: str
    limits: Mapping[str, Any] = field(default_factory=dict)
    required: bool = True

    def __post_init__(self) -> None:
        valid_identifier(self.capability_id, "grant.capability_id")
        if self.mode not in ACCESS_MODES:
            raise DeviceConfigError(f"grant mode must be one of {sorted(ACCESS_MODES)}", code="invalid_grant")
        if self.audience not in AUDIENCES:
            raise DeviceConfigError(f"grant audience must be one of {sorted(AUDIENCES)}", code="invalid_grant")
        if not isinstance(self.split, str) or not self.split.strip():
            raise DeviceConfigError("grant split must be a non-empty string", code="invalid_grant")
        if not isinstance(self.limits, Mapping):
            raise DeviceConfigError("grant limits must be an object", code="invalid_grant")


@dataclass(frozen=True)
class DeviceBindingSpec:
    """One logical device entry in run configuration."""

    device_id: str
    provider: str
    grants: tuple[GrantSpec, ...]
    member: str | None = None
    options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        valid_identifier(self.device_id, "logical_device.device_id")
        valid_identifier(self.provider, "logical_device.provider")
        if self.member is not None:
            valid_identifier(self.member, "logical_device.member")
        if not self.grants:
            raise DeviceConfigError(
                f"logical device {self.device_id!r} must declare at least one grant",
                code="empty_grants",
            )


@dataclass(frozen=True)
class EffectiveGrant:
    """Resolved grant after intersecting device ∩ site ∩ task ∩ run."""

    capability_id: str
    version: str
    family: str
    mode: str
    audience: str
    split: str
    limits: Mapping[str, Any]
    input_schema: Mapping[str, Any]
    result_schema: Mapping[str, Any]
    completion_criteria: str
    cancellation_supported: bool = False
    observation_sources: tuple[str, ...] = ()
    leased_entry: Mapping[str, Any] | None = None


@runtime_checkable
class LogicalDevice(Protocol):
    def describe(self) -> Mapping[str, Any]: ...
    def state(self) -> Mapping[str, Any]: ...
    def close(self) -> None: ...


@runtime_checkable
class ManagedOperations(Protocol):
    def submit(self, ctx: CallContext, capability_id: str, arguments: Mapping[str, Any]) -> OperationRef: ...
    def lookup(self, ctx: CallContext, operation_id: str) -> OperationRef: ...


@runtime_checkable
class DeviceProvider(Protocol):
    def members(self) -> Mapping[str, Mapping[str, Any]]: ...
    def open(self, member: str, options: Mapping[str, Any]) -> LogicalDevice: ...


@dataclass(frozen=True)
class BoundDevice:
    """One resolved, bound logical device instance held by Host."""

    device_id: str
    provider: str
    member: str
    device_class: str
    descriptor_revision: str
    device: LogicalDevice
    grants: tuple[EffectiveGrant, ...]
    raw_descriptor: Mapping[str, Any] = field(repr=False)

    def grants_for(self, audience: str) -> tuple[EffectiveGrant, ...]:
        return tuple(g for g in self.grants if g.audience == audience)

    def find_grant(self, capability_id: str, audience: str) -> EffectiveGrant | None:
        for g in self.grants:
            if g.capability_id == capability_id and g.audience == audience:
                return g
        return None
