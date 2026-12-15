"""AgentGate dispatch runtime for ``device.list``, ``device.describe``, ``device.call``, and ``device.state``.

Enforces fail-closed authorization, descriptor revision pinning, strict schema & x-scp-*
checks, pre-side-effect idempotency persistence, and non-leaking restricted errors.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time
from typing import Any, Mapping
import uuid

from multivac_rsi import gate_ops
from multivac_rsi.logical_devices.contracts import (
    BoundDevice,
    CallContext,
    DeviceAccessError,
    DeviceConflictError,
    DeviceError,
    DeviceValidationError,
    EffectiveGrant,
    ManagedOperations,
    OperationRef,
    STATE_SCHEMA,
    TERMINAL_STATUSES,
    is_reserved_managed_capability,
    project_agent_schema,
    sanitize_public_mapping,
    sha256_canonical,
    validate_arguments,
    validate_result,
)
from multivac_rsi.logical_devices.registry import BoundDeviceSet

_FORBIDDEN_TOP_FIELDS = frozenset({
    "trusted",
    "__trusted__",
    "audience",
    "requester",
    "run_id",
    "layer",
    "split",
    "host_path",
    "handle",
})

_ALLOWED_TOP_KEYS: dict[str, frozenset[str]] = {
    "list": frozenset(),
    "describe": frozenset({"device_id"}),
    "call": frozenset({"device_id", "capability_id", "expected_descriptor_revision", "request_id", "arguments"}),
    "state": frozenset({"device_id", "operation_id"}),
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class LogicalDeviceAction:
    """Host-side dispatcher for ``device.*`` operations forwarded from :class:`AgentGate`."""

    OPERATIONS = gate_ops.DEVICE

    def __init__(
        self,
        bound: BoundDeviceSet,
        *,
        run_id: str = "",
        layer: int = 0,
        default_audience: str = "outer_agent",
        journal_dir: Path | None = None,
        services: Mapping[str, Any] | None = None,
    ) -> None:
        self.bound = bound
        self.run_id = str(run_id or "")
        self.layer = int(layer)
        self.default_audience = default_audience
        self._services = dict(services or {})
        self._journal_dir = Path(journal_dir) if journal_dir is not None else None
        self._lock = threading.RLock()
        # Idempotency map: (run_id, layer, audience, device_id, request_id) -> record dict
        self._requests: dict[tuple[str, int, str, str, str], dict[str, Any]] = {}
        # Operation lookup map: operation_id -> record dict
        self._operations: dict[str, dict[str, Any]] = {}
        self._load_persisted_ops()

    @property
    def ops_journal_path(self) -> Path | None:
        return (self._journal_dir / "logical_device_ops.jsonl") if self._journal_dir else None

    @property
    def audit_journal_path(self) -> Path | None:
        return (self._journal_dir / "logical_device_audit.jsonl") if self._journal_dir else None

    def _load_persisted_ops(self) -> None:
        path = self.ops_journal_path
        if path is None or not path.is_file():
            return
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if not isinstance(rec, dict) or not rec.get("operation_id"):
                    continue
                key = (
                    str(rec.get("run_id") or ""),
                    int(rec.get("layer") or 0),
                    str(rec.get("audience") or ""),
                    str(rec.get("device_id") or ""),
                    str(rec.get("request_id") or ""),
                )
                self._requests[key] = rec
                self._operations[str(rec["operation_id"])] = rec
        except (OSError, ValueError):
            pass

    def _persist_op(self, rec: Mapping[str, Any]) -> None:
        path = self.ops_journal_path
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(dict(rec), ensure_ascii=False) + "\n")
        except OSError:
            pass

    def _audit(self, *, event: str, ok: bool, audience: str, device_id: str = "", capability_id: str = "",
               operation_id: str = "", request_id: str = "", code: str = "", descriptor_revision: str = "",
               duration_s: float | None = None) -> None:
        """Record approved non-sensitive audit metadata (never dumps raw args or results)."""
        path = self.audit_journal_path
        if path is None:
            return
        rec: dict[str, Any] = {
            "ts": _utc_now(),
            "event": event,
            "ok": bool(ok),
            "run_id": self.run_id,
            "layer": self.layer,
            "audience": audience,
        }
        if device_id:
            rec["device_id"] = device_id
        if capability_id:
            rec["capability_id"] = capability_id
        if operation_id:
            rec["operation_id"] = operation_id
        if request_id:
            rec["request_id"] = request_id
        if code:
            rec["code"] = code
        if descriptor_revision:
            rec["descriptor_revision"] = descriptor_revision
        if duration_s is not None:
            rec["duration_s"] = round(duration_s, 4)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def _validate_top_level(self, operation: str, payload: Mapping[str, Any]) -> None:
        if not isinstance(payload, Mapping):
            raise DeviceValidationError("device request payload must be an object", code="invalid_request")
        for key in payload:
            if str(key) in _FORBIDDEN_TOP_FIELDS:
                raise DeviceAccessError(
                    f"caller may not supply restricted control field {key!r}",
                    code="forbidden_field",
                )
        allowed = _ALLOWED_TOP_KEYS[operation]
        unknown = sorted(set(payload.keys()) - allowed)
        if unknown:
            raise DeviceValidationError(
                f"device.{operation} has unknown field(s): {', '.join(unknown)}",
                code="unknown_field",
            )

    def call(
        self,
        operation: str,
        payload: Mapping[str, Any],
        *,
        audience: str | None = None,
        requester: str = "agent",
    ) -> dict[str, Any]:
        """Dispatch one of ``gate_ops.DEVICE`` under Host-supplied identity context."""
        if operation not in self.OPERATIONS:
            raise DeviceValidationError(f"unknown device operation: device.{operation}", code="unknown_op")
        eff_audience = audience or self.default_audience
        t0 = time.monotonic()
        try:
            self._validate_top_level(operation, payload)
            if operation == "list":
                res = self._op_list(eff_audience)
                self._audit(event="device.list", ok=True, audience=eff_audience, duration_s=time.monotonic() - t0)
                return res
            if operation == "describe":
                dev_id = payload.get("device_id")
                res = self._op_describe(dev_id, eff_audience)
                self._audit(event="device.describe", ok=True, audience=eff_audience, device_id=str(dev_id or ""),
                            descriptor_revision=res.get("descriptor_revision", ""), duration_s=time.monotonic() - t0)
                return res
            if operation == "call":
                res = self._op_call(payload, audience=eff_audience, requester=requester)
                self._audit(
                    event="device.call", ok=True, audience=eff_audience,
                    device_id=str(payload.get("device_id") or ""),
                    capability_id=str(payload.get("capability_id") or ""),
                    operation_id=str(res.get("operation_id") or ""),
                    request_id=str(payload.get("request_id") or ""),
                    descriptor_revision=str(payload.get("expected_descriptor_revision") or ""),
                    duration_s=time.monotonic() - t0,
                )
                return res
            if operation == "state":
                res = self._op_state(payload, audience=eff_audience, requester=requester)
                self._audit(
                    event="device.state", ok=True, audience=eff_audience,
                    device_id=str(payload.get("device_id") or ""),
                    operation_id=str(payload.get("operation_id") or ""),
                    duration_s=time.monotonic() - t0,
                )
                return res
            raise DeviceValidationError(f"unknown device operation: device.{operation}", code="unknown_op")
        except DeviceError as err:
            self._audit(
                event=f"device.{operation}", ok=False, audience=eff_audience,
                device_id=str(payload.get("device_id") or "") if isinstance(payload, Mapping) else "",
                capability_id=str(payload.get("capability_id") or "") if isinstance(payload, Mapping) else "",
                request_id=str(payload.get("request_id") or "") if isinstance(payload, Mapping) else "",
                operation_id=str(payload.get("operation_id") or "") if isinstance(payload, Mapping) else "",
                code=err.code,
                duration_s=time.monotonic() - t0,
            )
            raise

    def _visible_device(self, device_id: Any, audience: str) -> BoundDevice:
        if not isinstance(device_id, str) or not device_id:
            raise DeviceValidationError("device_id is required", code="missing_device_id")
        bound = self.bound.get(device_id)
        if bound is None or not bound.grants_for(audience):
            # Uniform restricted error: never leak whether an unbound or hidden device exists!
            raise DeviceAccessError("device or capability is not available", code="not_available")
        return bound

    def _op_list(self, audience: str) -> dict[str, Any]:
        items = []
        for bound in self.bound.all_devices():
            if not bound.grants_for(audience):
                continue
            items.append({
                "device_id": bound.device_id,
                "device_class": bound.device_class,
                "descriptor_revision": bound.descriptor_revision,
            })
        items.sort(key=lambda x: x["device_id"])
        return {"devices": items}

    def _op_describe(self, device_id: Any, audience: str) -> dict[str, Any]:
        bound = self._visible_device(device_id, audience)
        projected_caps = []
        for g in bound.grants_for(audience):
            entry: dict[str, Any] = {
                "capability_id": g.capability_id,
                "version": g.version,
                "family": g.family,
                "access_mode": g.mode,
                "split": g.split,
                "limits": sanitize_public_mapping(g.limits),
                "input_schema": project_agent_schema(g.input_schema),
                "result_schema": project_agent_schema(g.result_schema),
                "completion_criteria": g.completion_criteria,
                "cancellation_supported": g.cancellation_supported,
                "invocation": (
                    {"entry": "device.call"}
                    if g.mode == "managed"
                    else {"entry": "lease.*", **sanitize_public_mapping(g.leased_entry or {})}
                ),
            }
            projected_caps.append(entry)
        return {
            "device_id": bound.device_id,
            "device_class": bound.device_class,
            "descriptor_revision": bound.descriptor_revision,
            "capabilities": projected_caps,
        }

    def _op_call(self, payload: Mapping[str, Any], *, audience: str, requester: str) -> dict[str, Any]:
        device_id = payload.get("device_id")
        capability_id = payload.get("capability_id")
        expected_rev = payload.get("expected_descriptor_revision")
        request_id = payload.get("request_id")
        arguments = payload.get("arguments")

        # 1. Check run/audience/binding/grant BEFORE revision and schema (RFC §4.1)
        bound = self._visible_device(device_id, audience)
        if not isinstance(capability_id, str) or not capability_id:
            raise DeviceValidationError("capability_id is required", code="missing_capability_id")
        if is_reserved_managed_capability(capability_id):
            raise DeviceAccessError("device or capability is not available", code="not_available")

        grant = bound.find_grant(capability_id, audience)
        if grant is None:
            raise DeviceAccessError("device or capability is not available", code="not_available")
        if grant.mode != "managed":
            entry_hint = ", ".join((grant.leased_entry or {}).get("operations") or ("lease.request", "lease.exec"))
            raise DeviceAccessError(
                f"capability {capability_id!r} on {bound.device_id!r} is leased; use {entry_hint} instead of device.call",
                code="wrong_access_mode",
            )
        if not isinstance(bound.device, ManagedOperations):
            raise DeviceAccessError("device does not support managed dispatch", code="not_available")

        # 2. Check descriptor revision, request_id, and strict schema + x-scp-* enforcement
        if not isinstance(expected_rev, str) or not expected_rev.strip():
            raise DeviceValidationError("expected_descriptor_revision is required", code="missing_revision")
        if expected_rev != bound.descriptor_revision:
            raise DeviceValidationError(
                "expected_descriptor_revision does not match current device descriptor; call device.describe again",
                code="revision_mismatch",
            )
        if not isinstance(request_id, str) or not request_id.strip():
            raise DeviceValidationError("request_id must be a non-empty string", code="invalid_request_id")

        validate_arguments(grant.input_schema, arguments, caller="agent")

        # 3. Idempotency check & pre-side-effect persistence (RFC §4.1)
        req_key = (self.run_id, self.layer, audience, bound.device_id, request_id)
        fingerprint = sha256_canonical({
            "capability_id": grant.capability_id,
            "version": grant.version,
            "descriptor_revision": bound.descriptor_revision,
            "arguments": arguments,
        })

        with self._lock:
            existing = self._requests.get(req_key)
            if existing is not None:
                if existing.get("fingerprint") != fingerprint:
                    raise DeviceConflictError(
                        f"request_id {request_id!r} was already used with different arguments or capability",
                        code="request_id_conflict",
                    )
                return self._format_op_response(existing)

            op_id = f"op-{uuid.uuid4().hex[:12]}"
            rec: dict[str, Any] = {
                "operation_id": op_id,
                "run_id": self.run_id,
                "layer": self.layer,
                "audience": audience,
                "device_id": bound.device_id,
                "capability_id": grant.capability_id,
                "version": grant.version,
                "descriptor_revision": bound.descriptor_revision,
                "request_id": request_id,
                "fingerprint": fingerprint,
                "status": "accepted",
                "result": None,
                "error": None,
                "ts": _utc_now(),
            }
            self._requests[req_key] = rec
            self._operations[op_id] = rec
            self._persist_op(rec)

        ctx = CallContext(
            run_id=self.run_id,
            layer=self.layer,
            audience=audience,
            requester=requester,
            device_id=bound.device_id,
            capability_id=grant.capability_id,
            descriptor_revision=bound.descriptor_revision,
            request_id=request_id,
            operation_id=op_id,
            split=grant.split,
            limits=dict(grant.limits),
            services=dict(self._services),
        )

        try:
            ref = bound.device.submit(ctx, grant.capability_id, dict(arguments))
            if not isinstance(ref, OperationRef):
                raise DeviceValidationError("device submit must return OperationRef", code="invalid_result")
            result_payload = None
            if ref.status == "succeeded" and ref.result is not None:
                validate_result(grant.result_schema, ref.result)
                result_payload = sanitize_public_mapping(ref.result)
            with self._lock:
                rec["status"] = ref.status
                rec["result"] = result_payload
                rec["error"] = ref.error
                rec["ts"] = _utc_now()
                self._persist_op(rec)
                return self._format_op_response(rec)
        except DeviceError:
            with self._lock:
                rec["status"] = "failed"
                rec["ts"] = _utc_now()
                self._persist_op(rec)
            raise
        except Exception:
            # Indeterminate failure -> mark unknown and block re-dispatch (RFC §4.1)
            with self._lock:
                rec["status"] = "unknown"
                rec["error"] = "operation outcome unknown; diagnostics retained by Host"
                rec["ts"] = _utc_now()
                self._persist_op(rec)
            raise DeviceError("device operation outcome is unknown; diagnostics retained by Host", code="unknown_outcome")

    def _op_state(self, payload: Mapping[str, Any], *, audience: str, requester: str) -> dict[str, Any]:
        bound = self._visible_device(payload.get("device_id"), audience)
        op_id = payload.get("operation_id")
        if op_id is None:
            raw_state = bound.device.state()
            if not isinstance(raw_state, Mapping):
                raise DeviceValidationError("device state must be an object", code="invalid_state")
            safe = sanitize_public_mapping(raw_state)
            safe["schema_version"] = STATE_SCHEMA
            safe["device_id"] = bound.device_id
            safe["descriptor_revision"] = bound.descriptor_revision
            return safe

        if not isinstance(op_id, str) or not op_id.strip():
            raise DeviceValidationError("operation_id must be a non-empty string", code="invalid_operation_id")

        with self._lock:
            rec = self._operations.get(op_id)
            if (
                rec is None
                or rec.get("run_id") != self.run_id
                or rec.get("layer") != self.layer
                or rec.get("audience") != audience
                or rec.get("device_id") != bound.device_id
            ):
                # Uniform restricted error: never confirm existence of another audience's or run's operation!
                raise DeviceAccessError("device or capability is not available", code="not_available")
            if rec["status"] in TERMINAL_STATUSES:
                return self._format_op_response(rec)
            grant = bound.find_grant(rec["capability_id"], audience)
            if grant is None or not isinstance(bound.device, ManagedOperations):
                raise DeviceAccessError("device or capability is not available", code="not_available")

        ctx = CallContext(
            run_id=self.run_id,
            layer=self.layer,
            audience=audience,
            requester=requester,
            device_id=bound.device_id,
            capability_id=grant.capability_id,
            descriptor_revision=bound.descriptor_revision,
            request_id=rec["request_id"],
            operation_id=op_id,
            split=grant.split,
            limits=dict(grant.limits),
            services=dict(self._services),
        )
        ref = bound.device.lookup(ctx, op_id)
        if not isinstance(ref, OperationRef):
            raise DeviceValidationError("device lookup must return OperationRef", code="invalid_result")
        result_payload = None
        if ref.status == "succeeded" and ref.result is not None:
            validate_result(grant.result_schema, ref.result)
            result_payload = sanitize_public_mapping(ref.result)
        with self._lock:
            rec["status"] = ref.status
            rec["result"] = result_payload
            rec["error"] = ref.error
            rec["ts"] = _utc_now()
            self._persist_op(rec)
            return self._format_op_response(rec)

    @staticmethod
    def _format_op_response(rec: Mapping[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {
            "operation_id": rec["operation_id"],
            "status": rec["status"],
        }
        if rec.get("result") is not None:
            out["result"] = rec["result"]
        if rec.get("error"):
            out["error"] = rec["error"]
        return out

    def close(self) -> None:
        self.bound.close()
