"""First-party PR 1 Logical Device implementations:

1. :class:`ReadOnlyDatasetProvider` / :class:`ReadOnlyDatasetDevice`:
   A lease-free read-only dataset device exposing ``dataset.read`` (``observe`` / ``managed``)
   over Host-published logical sample references (never filesystem paths). Supports both
   single-member Component mode and multi-member Collection mode.

2. :class:`ComputeStatusDeviceProvider` / :class:`ComputeStatusDevice`:
   A restricted view over an *already-bound* :class:`PolicyGateway` (never instantiates a
   second backend, never allocates a lease, never exposes ``ComputeDeviceRuntime.call()``,
   and never closes the shared gateway on teardown).
"""
from __future__ import annotations

import re
from typing import Any, Mapping

from multivac_rsi.logical_devices.contracts import (
    CallContext,
    DESCRIPTOR_SCHEMA,
    DeviceAccessError,
    DeviceConfigError,
    DeviceValidationError,
    OperationRef,
    STATE_SCHEMA,
    compute_descriptor_revision,
    sanitize_public_mapping,
)

_SAMPLE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")


# ------------------------------------------------------------------ 1. Lease-free Read-Only Dataset Device

class ReadOnlyDatasetDevice:
    """Read-only published dataset device requiring zero compute leases."""

    def __init__(
        self,
        *,
        device_id: str,
        member: str,
        samples: Mapping[str, Mapping[str, Any]],
        allowed_splits: tuple[str, ...] = ("practice", "dev", "train"),
        description: str = "Published read-only dataset samples",
    ) -> None:
        self._device_id = device_id
        self._member = member
        self._allowed_splits = tuple(allowed_splits)
        self._description = description
        # Normalize published samples indexed by (split, sample_id) -> safe public payload
        self._by_split: dict[str, dict[str, dict[str, Any]]] = {}
        for sid, entry in samples.items():
            if not isinstance(sid, str) or not _SAMPLE_ID_RE.fullmatch(sid):
                raise DeviceConfigError(f"invalid published sample_id {sid!r}", code="invalid_sample_id")
            if not isinstance(entry, Mapping):
                raise DeviceConfigError(f"sample {sid!r} must be a mapping", code="invalid_sample")
            split = str(entry.get("split") or "practice")
            art_ref = str(entry.get("artifact_ref") or "")
            if not art_ref:
                raise DeviceConfigError(f"sample {sid!r} requires artifact_ref", code="invalid_sample")
            rec: dict[str, Any] = {"artifact_ref": art_ref, "sample_id": sid, "split": split}
            if isinstance(entry.get("summary"), str):
                rec["summary"] = entry["summary"]
            self._by_split.setdefault(split, {})[sid] = rec
        self._ops: dict[str, OperationRef] = {}
        self._closed = False
        self._descriptor = self._build_descriptor()

    def _build_descriptor(self) -> dict[str, Any]:
        desc: dict[str, Any] = {
            "schema_version": DESCRIPTOR_SCHEMA,
            "device_id": self._device_id,
            "device_class": "dataset",
            "member": self._member,
            "description": self._description,
            "capabilities": [
                {
                    "capability_id": "dataset.read",
                    "version": "1.0.0",
                    "family": "observe",
                    "access_modes": ["managed"],
                    "allowed_splits": list(self._allowed_splits),
                    "allowed_audiences": ["outer_agent", "inner_model"],
                    "observation_sources": [f"{self._member}.sample"],
                    "cancellation_supported": False,
                    "completion_criteria": "Returns the published artifact reference for a valid sample_id in the granted split.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "sample_id": {
                                "type": "string",
                                "minLength": 1,
                                "maxLength": 64,
                                "pattern": "^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$",
                                "description": "Host-published logical sample identifier (never a filesystem path).",
                            },
                            "internal_override": {
                                "type": "string",
                                "x-scp-caller": "trusted",
                                "description": "Trusted-only annotation to test x-scp-caller enforcement.",
                            },
                        },
                        "required": ["sample_id"],
                        "additionalProperties": False,
                    },
                    "result_schema": {
                        "type": "object",
                        "properties": {
                            "artifact_ref": {"type": "string", "minLength": 1},
                            "sample_id": {"type": "string", "minLength": 1},
                            "split": {"type": "string", "minLength": 1},
                            "summary": {"type": "string"},
                        },
                        "required": ["artifact_ref"],
                        "additionalProperties": False,
                    },
                }
            ],
        }
        desc["descriptor_revision"] = compute_descriptor_revision(desc)
        return desc

    def describe(self) -> Mapping[str, Any]:
        return dict(self._descriptor)

    def state(self) -> Mapping[str, Any]:
        counts = {split: len(items) for split, items in sorted(self._by_split.items())}
        return {
            "schema_version": STATE_SCHEMA,
            "device_id": self._device_id,
            "status": "closed" if self._closed else "ready",
            "member": self._member,
            "published_splits": sorted(counts),
            "sample_counts": counts,
        }

    def submit(self, ctx: CallContext, capability_id: str, arguments: Mapping[str, Any]) -> OperationRef:
        if self._closed:
            raise DeviceAccessError("device is closed", code="device_closed")
        if capability_id != "dataset.read":
            raise DeviceAccessError("device or capability is not available", code="not_available")
        sample_id = str(arguments.get("sample_id") or "")
        # Strict split lookup: never resolves paths and never reads outside ctx.split!
        split_table = self._by_split.get(ctx.split) or {}
        found = split_table.get(sample_id)
        if found is None:
            raise DeviceAccessError("device or capability is not available", code="not_available")
        ref = OperationRef(
            operation_id=ctx.operation_id,
            status="succeeded",
            result=dict(found),
        )
        self._ops[ctx.operation_id] = ref
        return ref

    def lookup(self, ctx: CallContext, operation_id: str) -> OperationRef:
        found = self._ops.get(operation_id)
        if found is None:
            raise DeviceAccessError("device or capability is not available", code="not_available")
        return found

    def close(self) -> None:
        self._closed = True


class ReadOnlyDatasetProvider:
    """Provider exposing 1 dataset (Component) or N datasets (Collection) without compute leases."""

    def __init__(self, datasets: Mapping[str, Mapping[str, Any]]) -> None:
        if not isinstance(datasets, Mapping) or not datasets:
            raise DeviceConfigError("ReadOnlyDatasetProvider requires at least one dataset member", code="invalid_provider")
        self._datasets = {str(name): dict(cfg) for name, cfg in datasets.items()}

    def members(self) -> Mapping[str, Mapping[str, Any]]:
        return {
            name: {
                "device_class": "dataset",
                "description": str(cfg.get("description") or f"Published dataset {name}"),
                "splits": sorted({str(e.get("split") or "practice") for e in (cfg.get("samples") or {}).values()}),
            }
            for name, cfg in self._datasets.items()
        }

    def open(self, member: str, options: Mapping[str, Any]) -> ReadOnlyDatasetDevice:
        if member not in self._datasets:
            raise DeviceConfigError(f"unknown dataset member {member!r}", code="unknown_member")
        cfg = self._datasets[member]
        device_id = str(options.get("device_id") or member)
        allowed_splits = tuple(cfg.get("allowed_splits") or ("practice", "dev", "train"))
        return ReadOnlyDatasetDevice(
            device_id=device_id,
            member=member,
            samples=cfg.get("samples") or {},
            allowed_splits=allowed_splits,
            description=str(cfg.get("description") or f"Published dataset {member}"),
        )


# ------------------------------------------------------------------ 2. Restricted View over Existing PolicyGateway

class ComputeStatusDevice:
    """Restricted Logical Device projection over an already-bound ``PolicyGateway``.

    Guarantees (RFC §2 & §7 PR 1):
    - Never creates a second backend instance or second compute lease.
    - Never exposes ``ComputeDeviceRuntime.call()`` (which defaults to ``trusted=True``).
    - Exposes only authorized public status via ``compute.status`` (managed) and documents
      the leased execution surface via ``compute.execute`` (leased -> ``lease.*``).
    - ``close()`` is a safe idempotent no-op that never closes the shared gateway.
    """

    def __init__(self, *, device_id: str, member: str, gateway: Any) -> None:
        if gateway is None:
            raise DeviceConfigError(
                f"compute logical device {device_id!r} requires an already-bound Host PolicyGateway",
                code="missing_gateway",
            )
        self._device_id = device_id
        self._member = member
        self._gateway = gateway
        self._ops: dict[str, OperationRef] = {}
        self._closed = False
        self._descriptor = self._build_descriptor()

    def _public_backend_summary(self) -> dict[str, Any]:
        backend = getattr(self._gateway, "backend", None)
        caps = getattr(backend, "capabilities", None)
        if callable(caps):
            try:
                caps = caps()
            except Exception:
                caps = None
        devices = sorted(str(d) for d in (getattr(caps, "devices", None) or ()))
        max_gpu = getattr(caps, "max_gpu", None)
        max_cpu = getattr(caps, "max_cpu", None)
        policy = getattr(self._gateway, "policy", None)
        roles = sorted(str(r) for r in (getattr(policy, "roles", None) or ()))
        return sanitize_public_mapping({
            "backend_name": str(getattr(backend, "name", None) or type(backend).__name__ if backend else "bound"),
            "devices": devices,
            "roles": roles,
            **({"max_gpu": int(max_gpu)} if isinstance(max_gpu, int) and not isinstance(max_gpu, bool) else {}),
            **({"max_cpu": int(max_cpu)} if isinstance(max_cpu, int) and not isinstance(max_cpu, bool) else {}),
        })

    def _build_descriptor(self) -> dict[str, Any]:
        summary = self._public_backend_summary()
        desc: dict[str, Any] = {
            "schema_version": DESCRIPTOR_SCHEMA,
            "device_id": self._device_id,
            "device_class": "compute_backend",
            "member": self._member,
            "backend_summary": summary,
            "capabilities": [
                {
                    "capability_id": "compute.status",
                    "version": "1.0.0",
                    "family": "observe",
                    "access_modes": ["managed"],
                    "allowed_audiences": ["outer_agent"],
                    "cancellation_supported": False,
                    "completion_criteria": "Returns authorized non-sensitive status of the bound compute gateway.",
                    "input_schema": {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": False,
                    },
                    "result_schema": {
                        "type": "object",
                        "properties": {
                            "status": {"type": "string"},
                            "active_leases": {"type": "integer", "minimum": 0},
                            "devices": {"type": "array", "items": {"type": "string"}},
                            "roles": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["status", "active_leases"],
                        "additionalProperties": False,
                    },
                },
                {
                    "capability_id": "compute.execute",
                    "version": "1.0.0",
                    "family": "execute",
                    "access_modes": ["leased"],
                    "allowed_audiences": ["outer_agent"],
                    "cancellation_supported": False,
                    "completion_criteria": "Runs Agent programs inside an authorized PolicyGateway compute lease.",
                    "leased_entry": {
                        "operations": ["lease.request", "lease.exec", "lease.release"],
                        "note": "Use AgentGate lease.* operations; device.call does not allocate leases.",
                    },
                    "input_schema": {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": False,
                    },
                    "result_schema": {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": False,
                    },
                },
            ],
        }
        desc["descriptor_revision"] = compute_descriptor_revision(desc)
        return desc

    def _active_lease_count(self) -> int:
        active = getattr(self._gateway, "_active", None)
        if isinstance(active, Mapping):
            return len(active)
        snap = getattr(self._gateway, "monitor_snapshot", None)
        if callable(snap):
            try:
                rows = snap()
                return sum(1 for r in rows if isinstance(r, Mapping) and r.get("state") in ("pending", "starting", "running"))
            except Exception:
                return 0
        return 0

    def describe(self) -> Mapping[str, Any]:
        return dict(self._descriptor)

    def state(self) -> Mapping[str, Any]:
        summary = self._public_backend_summary()
        return {
            "schema_version": STATE_SCHEMA,
            "device_id": self._device_id,
            "status": "closed" if self._closed else "ready",
            "active_leases": self._active_lease_count(),
            "devices": summary.get("devices", []),
            "roles": summary.get("roles", []),
        }

    def submit(self, ctx: CallContext, capability_id: str, arguments: Mapping[str, Any]) -> OperationRef:
        if self._closed:
            raise DeviceAccessError("device is closed", code="device_closed")
        if capability_id != "compute.status":
            raise DeviceAccessError("device or capability is not available", code="not_available")
        summary = self._public_backend_summary()
        result = {
            "status": "ready",
            "active_leases": self._active_lease_count(),
            "devices": summary.get("devices", []),
            "roles": summary.get("roles", []),
        }
        ref = OperationRef(operation_id=ctx.operation_id, status="succeeded", result=result)
        self._ops[ctx.operation_id] = ref
        return ref

    def lookup(self, ctx: CallContext, operation_id: str) -> OperationRef:
        found = self._ops.get(operation_id)
        if found is None:
            raise DeviceAccessError("device or capability is not available", code="not_available")
        return found

    def close(self) -> None:
        # Never closes the shared PolicyGateway (RFC §3.1).
        self._closed = True


class ComputeStatusDeviceProvider:
    """Single-component provider projecting the run's existing bound PolicyGateway."""

    def __init__(self, *, member_name: str = "default") -> None:
        self._member_name = member_name

    def members(self) -> Mapping[str, Mapping[str, Any]]:
        return {
            self._member_name: {
                "device_class": "compute_backend",
                "description": "Restricted status & leased execution projection of the run's bound PolicyGateway.",
            }
        }

    def open(self, member: str, options: Mapping[str, Any]) -> ComputeStatusDevice:
        if member != self._member_name:
            raise DeviceConfigError(f"unknown compute member {member!r}", code="unknown_member")
        services = options.get("_host_services") if isinstance(options.get("_host_services"), Mapping) else {}
        gateway = options.get("gateway") or services.get("gateway")
        device_id = str(options.get("device_id") or "compute")
        return ComputeStatusDevice(device_id=device_id, member=member, gateway=gateway)
