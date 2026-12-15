"""AgentGate dispatch runtime for ``device.list``, ``device.describe``, ``device.call``, and ``device.state``.

Enforces fail-closed authorization, descriptor revision pinning, strict schema & x-scp-*
checks, fsync-backed pre-side-effect idempotency persistence, concurrent double-submission
deduplication, crash/restart ``unknown`` recovery with executor reconciliation, Monitor
trajectory auditing, and Host-gated artifact publication.
"""
from __future__ import annotations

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
from multivac_rsi.logical_devices.journal import (
    ExecutionRecord,
    OperationJournal,
    new_execution_run_id,
    utc_now,
)
from multivac_rsi.logical_devices.observations import ArtifactPublisher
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
        trajectory_journal: Any | None = None,
        publisher: ArtifactPublisher | None = None,
    ) -> None:
        self.bound = bound
        self.run_id = str(run_id or "")
        self.layer = int(layer)
        self.default_audience = default_audience
        self._services = dict(services or {})
        self._journal_dir = Path(journal_dir) if journal_dir is not None else None
        self._journal = OperationJournal(self._journal_dir)
        self._trajectory = trajectory_journal
        self._publisher = publisher
        self._lock = threading.RLock()
        # Idempotency map: (platform_run_id, layer, audience, device_id, request_id) -> ExecutionRecord
        self._requests: dict[tuple[str, int, str, str, str], ExecutionRecord] = {}
        # Operation lookup map: operation_id -> ExecutionRecord
        self._operations: dict[str, ExecutionRecord] = {}
        # Per-request-key inflight Event for concurrent duplicate submission deduplication
        self._inflight: dict[tuple[str, int, str, str, str], threading.Event] = {}
        self._load_persisted_ops()

    @property
    def ops_journal_path(self) -> Path | None:
        return self._journal.ops_path

    @property
    def audit_journal_path(self) -> Path | None:
        return self._journal.audit_path

    @property
    def private_journal_path(self) -> Path | None:
        return self._journal.private_path

    @property
    def publisher(self) -> ArtifactPublisher | None:
        return self._publisher

    def _load_persisted_ops(self) -> None:
        loaded = self._journal.load_operations(mark_inflight_unknown=True)
        for op_id, rec in loaded.items():
            key = (rec.platform_run_id, rec.layer, rec.audience, rec.device_id, rec.request_id)
            self._requests[key] = rec
            self._operations[op_id] = rec

    def _emit_monitor(self, event: str, **fields: Any) -> None:
        """Emit sanitized metadata-only event to Monitor TrajectoryJournal (never raw args/results)."""
        if self._trajectory is None:
            return
        try:
            append = getattr(self._trajectory, "append", None)
            if callable(append):
                safe = sanitize_public_mapping(fields)
                append(event, **safe)
        except Exception:
            pass

    def _audit(
        self,
        *,
        event: str,
        ok: bool,
        audience: str,
        device_id: str = "",
        capability_id: str = "",
        operation_id: str = "",
        execution_run_id: str = "",
        request_id: str = "",
        code: str = "",
        descriptor_revision: str = "",
        duration_s: float | None = None,
        lease_refs: tuple[str, ...] | list[str] = (),
        artifact_refs: tuple[str, ...] | list[str] = (),
    ) -> None:
        """Record approved non-sensitive audit metadata (never dumps raw args or results)."""
        rec: dict[str, Any] = {
            "ts": utc_now(),
            "event": event,
            "ok": ok,
            "platform_run_id": self.run_id,
            "layer": self.layer,
            "audience": audience,
        }
        if device_id:
            rec["device_id"] = device_id
        if capability_id:
            rec["capability_id"] = capability_id
        if operation_id:
            rec["operation_id"] = operation_id
        if execution_run_id:
            rec["execution_run_id"] = execution_run_id
        if request_id:
            rec["request_id"] = request_id
        if descriptor_revision:
            rec["descriptor_revision"] = descriptor_revision
        if code:
            rec["code"] = code
        if duration_s is not None:
            rec["duration_s"] = round(duration_s, 6)
        if lease_refs:
            rec["lease_refs"] = list(lease_refs)
        if artifact_refs:
            rec["artifact_refs"] = list(artifact_refs)
        self._journal.append_audit(rec)

        mon_event = "logical_device_op" if ok else "logical_device_refused"
        mon_fields = {("op" if k == "event" else k): v for k, v in rec.items() if k != "ts"}
        self._emit_monitor(mon_event, **mon_fields)

    def _check_top_keys(self, op: str, payload: Mapping[str, Any]) -> None:
        if not isinstance(payload, Mapping):
            raise DeviceValidationError("request payload must be an object", code="invalid_request")
        for forbidden in _FORBIDDEN_TOP_FIELDS:
            if forbidden in payload:
                raise DeviceAccessError(
                    f"forbidden field {forbidden!r} cannot be supplied by Agent",
                    code="forbidden_field",
                )
        allowed = _ALLOWED_TOP_KEYS.get(op)
        if allowed is None:
            raise DeviceValidationError(f"unsupported device operation {op!r}", code="unknown_operation")
        extra = sorted(set(payload.keys()) - allowed)
        if extra:
            raise DeviceValidationError(
                f"unknown top-level field(s) for device.{op}: {', '.join(extra)}",
                code="unknown_field",
            )

    def _visible_device(self, device_id: Any, audience: str) -> BoundDevice:
        if not isinstance(device_id, str) or not device_id.strip():
            raise DeviceValidationError("device_id must be a non-empty string", code="invalid_device_id")
        bound = self.bound.get(device_id)
        if bound is None or not bound.grants_for(audience):
            raise DeviceAccessError("device or capability is not available", code="not_available")
        return bound

    def _visible_grant(self, bound: BoundDevice, capability_id: Any, audience: str) -> EffectiveGrant:
        if not isinstance(capability_id, str) or not capability_id.strip():
            raise DeviceValidationError("capability_id must be a non-empty string", code="invalid_capability_id")
        if is_reserved_managed_capability(capability_id):
            raise DeviceAccessError("device or capability is not available", code="not_available")
        grant = bound.find_grant(capability_id, audience=audience)
        if grant is None:
            raise DeviceAccessError("device or capability is not available", code="not_available")
        return grant

    def call(
        self,
        op: str,
        payload: Mapping[str, Any],
        *,
        audience: str | None = None,
        requester: str = "agent",
    ) -> dict[str, Any]:
        """Dispatch ``list``, ``describe``, ``call``, or ``state`` from AgentGate."""
        eff_audience = audience or self.default_audience
        started = time.monotonic()
        device_id_hint = str(payload.get("device_id") or "") if isinstance(payload, Mapping) else ""
        cap_hint = str(payload.get("capability_id") or "") if isinstance(payload, Mapping) else ""
        req_id_hint = str(payload.get("request_id") or "") if isinstance(payload, Mapping) else ""

        try:
            self._check_top_keys(op, payload)
            if op == "list":
                out = self._op_list(eff_audience)
                self._audit(event="device.list", ok=True, audience=eff_audience, duration_s=time.monotonic() - started)
                return out
            if op == "describe":
                out = self._op_describe(payload.get("device_id"), eff_audience)
                self._audit(
                    event="device.describe",
                    ok=True,
                    audience=eff_audience,
                    device_id=out["device_id"],
                    descriptor_revision=out["descriptor_revision"],
                    duration_s=time.monotonic() - started,
                )
                return out
            if op == "call":
                out, meta = self._op_call(payload, audience=eff_audience, requester=requester)
                self._audit(
                    event="device.call",
                    ok=True,
                    audience=eff_audience,
                    device_id=device_id_hint,
                    capability_id=cap_hint,
                    operation_id=out.get("operation_id", ""),
                    execution_run_id=meta.get("execution_run_id", ""),
                    request_id=req_id_hint,
                    descriptor_revision=meta.get("descriptor_revision", ""),
                    duration_s=time.monotonic() - started,
                    lease_refs=out.get("lease_refs", ()),
                    artifact_refs=out.get("artifact_refs", ()),
                )
                return out
            if op == "state":
                out = self._op_state(payload, audience=eff_audience, requester=requester)
                self._audit(
                    event="device.state",
                    ok=True,
                    audience=eff_audience,
                    device_id=device_id_hint,
                    operation_id=str(payload.get("operation_id") or ""),
                    duration_s=time.monotonic() - started,
                )
                return out
            raise DeviceValidationError(f"unsupported device operation {op!r}", code="unknown_operation")
        except DeviceError as err:
            self._audit(
                event=f"device.{op}",
                ok=False,
                audience=eff_audience,
                device_id=device_id_hint,
                capability_id=cap_hint,
                request_id=req_id_hint,
                code=err.code,
                duration_s=time.monotonic() - started,
            )
            raise

    def _op_list(self, audience: str) -> dict[str, Any]:
        items = []
        for bound in self.bound.devices.values():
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
                "mode": g.mode,
                "limits": sanitize_public_mapping(g.limits),
                "input_schema": project_agent_schema(g.input_schema),
                "result_schema": project_agent_schema(g.result_schema),
                "completion_criteria": g.completion_criteria,
                "cancellation_supported": g.cancellation_supported,
            }
            if g.mode == "managed":
                entry["invocation"] = {"gate_op": "device.call"}
            else:
                entry["invocation"] = sanitize_public_mapping(
                    g.leased_entry
                    or {
                        "gate_ops": ["lease.request", "lease.exec", "lease.release"],
                        "note": "Use existing compute lease entrypoints; device.call does not accept leased capabilities.",
                    }
                )
            projected_caps.append(entry)
        return {
            "device_id": bound.device_id,
            "device_class": bound.device_class,
            "descriptor_revision": bound.descriptor_revision,
            "capabilities": projected_caps,
        }

    def _op_call(
        self,
        payload: Mapping[str, Any],
        *,
        audience: str,
        requester: str,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        # 1. Check run/layer/audience/device/capability authorization first (RFC §4.1)
        bound = self._visible_device(payload.get("device_id"), audience)
        grant = self._visible_grant(bound, payload.get("capability_id"), audience)

        if grant.mode != "managed":
            lease_ops = ", ".join((grant.leased_entry or {}).get("gate_ops", ("lease.request", "lease.exec", "lease.release")))
            raise DeviceAccessError(
                f"capability {grant.capability_id!r} on {bound.device_id!r} is leased; "
                f"use {lease_ops} instead of device.call",
                code="wrong_access_mode",
            )
        if not isinstance(bound.device, ManagedOperations):
            raise DeviceAccessError("device or capability is not available", code="not_available")

        expected_rev = payload.get("expected_descriptor_revision")
        request_id = payload.get("request_id")
        arguments = payload.get("arguments")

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

        frozen_digest = ""
        if isinstance(arguments, Mapping) and isinstance(arguments.get("frozen_input_digest"), str):
            frozen_digest = arguments["frozen_input_digest"]

        # 3. Idempotency check + concurrent inflight serialization + pre-side-effect fsync persistence (RFC §4.1)
        req_key = (self.run_id, self.layer, audience, bound.device_id, request_id)
        fingerprint = sha256_canonical({
            "capability_id": grant.capability_id,
            "version": grant.version,
            "descriptor_revision": bound.descriptor_revision,
            "arguments": arguments,
            "frozen_input_digest": frozen_digest,
        })

        wait_event: threading.Event | None = None
        my_event: threading.Event | None = None
        rec: ExecutionRecord | None = None

        with self._lock:
            existing = self._requests.get(req_key)
            if existing is not None:
                if existing.fingerprint != fingerprint:
                    raise DeviceConflictError(
                        f"request_id {request_id!r} was already used with different arguments or capability",
                        code="request_id_conflict",
                    )
                wait_event = self._inflight.get(req_key)
                if wait_event is None:
                    # Already persisted (completed, failed, or unknown after crash) -> never re-dispatch!
                    if existing.publication_status == "rejected":
                        raise DeviceAccessError(
                            "operation completed but artifact publication was rejected by Host policy",
                            code="publication_rejected",
                        )
                    return existing.agent_view(), {
                        "execution_run_id": existing.execution_run_id,
                        "descriptor_revision": existing.descriptor_revision,
                    }
            else:
                op_id = f"op-{uuid.uuid4().hex[:12]}"
                exec_id = new_execution_run_id()
                rec = ExecutionRecord(
                    operation_id=op_id,
                    execution_run_id=exec_id,
                    platform_run_id=self.run_id,
                    layer=self.layer,
                    audience=audience,
                    device_id=bound.device_id,
                    capability_id=grant.capability_id,
                    version=grant.version,
                    descriptor_revision=bound.descriptor_revision,
                    request_id=request_id,
                    fingerprint=fingerprint,
                    frozen_input_digest=frozen_digest,
                    status="accepted",
                )
                my_event = threading.Event()
                self._requests[req_key] = rec
                self._operations[op_id] = rec
                self._inflight[req_key] = my_event
                # Fsync BEFORE side-effecting submit()!
                self._journal.append_operation(rec)

        # If another thread is concurrently executing the exact same request_id + fingerprint, wait for it!
        if wait_event is not None:
            wait_event.wait()
            with self._lock:
                done = self._requests[req_key]
                if done.publication_status == "rejected":
                    raise DeviceAccessError(
                        "operation completed but artifact publication was rejected by Host policy",
                        code="publication_rejected",
                    )
                return done.agent_view(), {
                    "execution_run_id": done.execution_run_id,
                    "descriptor_revision": done.descriptor_revision,
                }

        assert rec is not None and my_event is not None
        started = time.monotonic()
        ctx = CallContext(
            run_id=self.run_id,
            layer=self.layer,
            audience=audience,
            requester=requester,
            device_id=bound.device_id,
            capability_id=grant.capability_id,
            descriptor_revision=bound.descriptor_revision,
            request_id=request_id,
            operation_id=rec.operation_id,
            split=grant.split,
            limits=dict(grant.limits),
            services=dict(self._services),
        )

        try:
            ref = bound.device.submit(ctx, grant.capability_id, dict(arguments))
            if not isinstance(ref, OperationRef):
                raise DeviceValidationError("device submit must return OperationRef", code="invalid_result")

            if ref.execution_run_id:
                rec.execution_run_id = str(ref.execution_run_id)
            rec.lease_refs = [str(x) for x in ref.lease_refs if x]
            rec.usage_refs = [str(x) for x in ref.usage_refs if x]

            result_payload = None
            if ref.status == "succeeded" and ref.result is not None:
                validate_result(grant.result_schema, ref.result)
                result_payload = sanitize_public_mapping(ref.result)

            published_refs: list[str] = [str(x) for x in ref.artifact_refs if x]
            # Host-controlled artifact publication gate (RFC §5.4)
            if ref.status == "succeeded" and ref.publish_candidates:
                if self._publisher is None:
                    self._record_publication_rejection(rec, ref, "no Host ArtifactPublisher configured", started)
                    raise DeviceAccessError(
                        "operation completed but artifact publication was rejected by Host policy",
                        code="publication_rejected",
                    )
                try:
                    for cand in ref.publish_candidates:
                        pub = self._publisher.publish(
                            operation_id=rec.operation_id,
                            device_id=bound.device_id,
                            capability_id=grant.capability_id,
                            source_id=str(cand.get("source_id") or ""),
                            split=grant.split,
                            audience=audience,
                            file_path=cand["path"],
                            rel_name=cand.get("name"),
                        )
                        published_refs.append(pub.artifact_ref)
                except DeviceAccessError as pub_err:
                    self._record_publication_rejection(rec, ref, str(pub_err), started)
                    raise DeviceAccessError(
                        "operation completed but artifact publication was rejected by Host policy",
                        code="publication_rejected",
                    ) from pub_err

            with self._lock:
                rec.status = ref.status
                rec.result = result_payload
                rec.artifact_refs = published_refs
                rec.error = ref.error
                rec.publication_status = "published" if published_refs else None
                rec.duration_s = time.monotonic() - started
                rec.updated_at = utc_now()
                self._journal.append_operation(rec)
                return rec.agent_view(), {
                    "execution_run_id": rec.execution_run_id,
                    "descriptor_revision": rec.descriptor_revision,
                }
        except DeviceAccessError as err:
            if err.code == "publication_rejected":
                # Already persisted succeeded + private receipt + publication_status="rejected"
                raise
            with self._lock:
                rec.status = "failed"
                rec.error_code = err.code
                rec.error = str(err)
                rec.duration_s = time.monotonic() - started
                rec.updated_at = utc_now()
                self._journal.append_operation(rec)
            raise
        except DeviceError as err:
            with self._lock:
                rec.status = "failed"
                rec.error_code = err.code
                rec.error = str(err)
                rec.duration_s = time.monotonic() - started
                rec.updated_at = utc_now()
                self._journal.append_operation(rec)
            raise
        except Exception as exc:
            # Indeterminate failure -> mark unknown, store Host-private diagnostic, block re-dispatch (RFC §4.1)
            with self._lock:
                rec.status = "unknown"
                rec.error_code = "unknown_outcome"
                rec.error = "operation outcome unknown; diagnostics retained by Host"
                rec.duration_s = time.monotonic() - started
                rec.updated_at = utc_now()
                self._journal.append_operation(rec)
                self._journal.append_private_receipt({
                    "ts": utc_now(),
                    "event": "indeterminate_failure",
                    "platform_run_id": self.run_id,
                    "operation_id": rec.operation_id,
                    "execution_run_id": rec.execution_run_id,
                    "device_id": rec.device_id,
                    "capability_id": rec.capability_id,
                    "exception_type": type(exc).__name__,
                })
            raise DeviceError(
                "device operation outcome is unknown; diagnostics retained by Host",
                code="unknown_outcome",
            )
        finally:
            with self._lock:
                self._inflight.pop(req_key, None)
            my_event.set()

    def _record_publication_rejection(
        self,
        rec: ExecutionRecord,
        ref: OperationRef,
        reason: str,
        started: float,
    ) -> None:
        """Retain private execution receipt when execution succeeded but publication was rejected (RFC §5.4)."""
        with self._lock:
            rec.status = "succeeded"
            rec.result = None
            rec.artifact_refs = []
            rec.publication_status = "rejected"
            rec.error_code = "publication_rejected"
            rec.error = "operation completed but artifact publication was rejected by Host policy"
            rec.duration_s = time.monotonic() - started
            rec.updated_at = utc_now()
            self._journal.append_operation(rec)
            self._journal.append_private_receipt({
                "ts": utc_now(),
                "event": "publication_rejected",
                "platform_run_id": self.run_id,
                "operation_id": rec.operation_id,
                "execution_run_id": rec.execution_run_id,
                "device_id": rec.device_id,
                "capability_id": rec.capability_id,
                "execution_status": ref.status,
                "lease_refs": list(rec.lease_refs),
                "usage_refs": list(rec.usage_refs),
                "rejection_reason": reason,
            })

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
                or rec.platform_run_id != self.run_id
                or rec.layer != self.layer
                or rec.audience != audience
                or rec.device_id != bound.device_id
            ):
                # Uniform restricted error: never confirm existence of another audience's or run's operation!
                raise DeviceAccessError("device or operation is not available", code="not_available")
            status = rec.status
            cap_id = rec.capability_id
            req_id = rec.request_id
            exec_run_id = rec.execution_run_id

        # Reconcile non-terminal or unknown status via executor.lookup() (RFC §4.1)
        if (status not in TERMINAL_STATUSES or status == "unknown") and isinstance(bound.device, ManagedOperations):
            grant = bound.find_grant(cap_id, audience=audience)
            if grant is not None:
                ctx = CallContext(
                    run_id=self.run_id,
                    layer=self.layer,
                    audience=audience,
                    requester=requester,
                    device_id=bound.device_id,
                    capability_id=grant.capability_id,
                    descriptor_revision=bound.descriptor_revision,
                    request_id=req_id,
                    operation_id=op_id,
                    split=grant.split,
                    limits=dict(grant.limits),
                    services=dict(self._services),
                )
                try:
                    ref = bound.device.lookup(ctx, op_id)
                except Exception:
                    ref = None
                if isinstance(ref, OperationRef):
                    result_payload = None
                    if ref.status == "succeeded" and ref.result is not None:
                        validate_result(grant.result_schema, ref.result)
                        result_payload = sanitize_public_mapping(ref.result)
                    with self._lock:
                        rec.status = ref.status
                        rec.result = result_payload
                        if ref.lease_refs:
                            rec.lease_refs = [str(x) for x in ref.lease_refs if x]
                        if ref.usage_refs:
                            rec.usage_refs = [str(x) for x in ref.usage_refs if x]
                        if ref.artifact_refs:
                            rec.artifact_refs = [str(x) for x in ref.artifact_refs if x]
                        rec.error = ref.error
                        rec.updated_at = utc_now()
                        self._journal.append_operation(rec)

        with self._lock:
            return rec.agent_view()

    def close(self) -> None:
        self.bound.close()
