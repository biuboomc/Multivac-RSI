"""Shared execution records and fsync-backed journaling for Logical Devices.

Reuses :class:`multivac_rsi.compute.device_runtime.DeviceJournal` primitives
(fsync per entry, symlink refusal, torn-line crash recovery) and SCP-Lab
``scp-lab.execution.v0.1`` record framing while strictly separating:

- ``platform_run_id`` (Host run ID)
- ``operation_id`` (Logical device operation ID)
- ``execution_run_id`` (SCP-Lab execution record run ID)

Raw untrusted arguments and unapproved raw results are never persisted to the
public/agent-readable ledger by default; Host private diagnostics and
publication receipts live in a separate Host-only journal under ``control/``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
import uuid

from multivac_rsi.compute.device_runtime import DeviceJournal
from multivac_rsi.logical_devices.contracts import (
    EXECUTION_SCHEMA,
    TERMINAL_STATUSES,
    sanitize_public_mapping,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_execution_run_id() -> str:
    return f"exec-{uuid.uuid4().hex[:12]}"


@dataclass
class ExecutionRecord:
    """In-memory and journaled record of one managed logical-device operation."""

    operation_id: str
    execution_run_id: str
    platform_run_id: str
    layer: int
    audience: str
    device_id: str
    capability_id: str
    version: str
    descriptor_revision: str
    request_id: str
    fingerprint: str
    status: str = "accepted"
    frozen_input_digest: str = ""
    result: dict[str, Any] | None = None
    artifact_refs: list[str] = field(default_factory=list)
    lease_refs: list[str] = field(default_factory=list)
    usage_refs: list[str] = field(default_factory=list)
    error_code: str | None = None
    error: str | None = None
    publication_status: str | None = None
    duration_s: float | None = None
    created_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)

    def to_journal_entry(self) -> dict[str, Any]:
        """Approved metadata record persisted via DeviceJournal (never raw args)."""
        entry: dict[str, Any] = {
            "schema_version": EXECUTION_SCHEMA,
            "operation_id": self.operation_id,
            "execution_run_id": self.execution_run_id,
            "platform_run_id": self.platform_run_id,
            "layer": self.layer,
            "audience": self.audience,
            "device_id": self.device_id,
            "capability_id": self.capability_id,
            "version": self.version,
            "descriptor_revision": self.descriptor_revision,
            "request_id": self.request_id,
            "fingerprint": self.fingerprint,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }
        if self.frozen_input_digest:
            entry["frozen_input_digest"] = self.frozen_input_digest
        if self.result is not None:
            entry["result"] = sanitize_public_mapping(self.result)
        if self.artifact_refs:
            entry["artifact_refs"] = list(self.artifact_refs)
        if self.lease_refs:
            entry["lease_refs"] = list(self.lease_refs)
        if self.usage_refs:
            entry["usage_refs"] = list(self.usage_refs)
        if self.error_code is not None:
            entry["error_code"] = self.error_code
        if self.error is not None:
            entry["error"] = self.error
        if self.publication_status is not None:
            entry["publication_status"] = self.publication_status
        if self.duration_s is not None:
            entry["duration_s"] = round(float(self.duration_s), 6)
        return entry

    def agent_view(self) -> dict[str, Any]:
        """Sanitized Agent-readable operation view (RFC §4 / §4.1)."""
        out: dict[str, Any] = {
            "operation_id": self.operation_id,
            "status": self.status,
        }
        if self.result is not None and self.publication_status != "rejected":
            out["result"] = sanitize_public_mapping(self.result)
        if self.artifact_refs and self.publication_status != "rejected":
            out["artifact_refs"] = list(self.artifact_refs)
        if self.lease_refs:
            out["lease_refs"] = list(self.lease_refs)
        if self.usage_refs:
            out["usage_refs"] = list(self.usage_refs)
        if self.publication_status is not None:
            out["publication_status"] = self.publication_status
        if self.error is not None:
            out["error"] = self.error
        return out

    @classmethod
    def from_journal_entry(cls, data: Mapping[str, Any]) -> "ExecutionRecord":
        return cls(
            operation_id=str(data["operation_id"]),
            execution_run_id=str(data.get("execution_run_id") or new_execution_run_id()),
            platform_run_id=str(data.get("platform_run_id", data.get("run_id", "")) or ""),
            layer=int(data.get("layer") or 0),
            audience=str(data.get("audience") or ""),
            device_id=str(data.get("device_id") or ""),
            capability_id=str(data.get("capability_id") or ""),
            version=str(data.get("version") or "1"),
            descriptor_revision=str(data.get("descriptor_revision") or ""),
            request_id=str(data.get("request_id") or ""),
            fingerprint=str(data.get("fingerprint") or ""),
            status=str(data.get("status") or "unknown"),
            frozen_input_digest=str(data.get("frozen_input_digest") or ""),
            result=dict(data["result"]) if isinstance(data.get("result"), Mapping) else None,
            artifact_refs=[str(x) for x in data.get("artifact_refs", [])] if isinstance(data.get("artifact_refs"), list) else [],
            lease_refs=[str(x) for x in data.get("lease_refs", [])] if isinstance(data.get("lease_refs"), list) else [],
            usage_refs=[str(x) for x in data.get("usage_refs", [])] if isinstance(data.get("usage_refs"), list) else [],
            error_code=str(data["error_code"]) if data.get("error_code") is not None else None,
            error=str(data["error"]) if data.get("error") is not None else None,
            publication_status=str(data["publication_status"]) if data.get("publication_status") is not None else None,
            duration_s=float(data["duration_s"]) if data.get("duration_s") is not None else None,
            created_at=str(data.get("created_at") or data.get("ts") or utc_now()),
            updated_at=str(data.get("updated_at") or data.get("ts") or utc_now()),
        )


class OperationJournal:
    """Durable fsynced ledger for logical device operations, audit, and Host-private receipts."""

    def __init__(self, journal_dir: Path | None) -> None:
        self._dir = Path(journal_dir) if journal_dir is not None else None
        self._ops = DeviceJournal(self._dir / "logical_device_ops.jsonl") if self._dir else None
        self._audit = DeviceJournal(self._dir / "logical_device_audit.jsonl") if self._dir else None
        self._private = DeviceJournal(self._dir / "logical_device_private.jsonl") if self._dir else None

    @property
    def ops_path(self) -> Path | None:
        return self._ops.path if self._ops else None

    @property
    def audit_path(self) -> Path | None:
        return self._audit.path if self._audit else None

    @property
    def private_path(self) -> Path | None:
        return self._private.path if self._private else None

    def append_operation(self, rec: ExecutionRecord) -> None:
        if self._ops is not None:
            self._ops.append(rec.to_journal_entry())

    def append_audit(self, entry: Mapping[str, Any]) -> None:
        if self._audit is not None:
            self._audit.append(dict(entry))

    def append_private_receipt(self, receipt: Mapping[str, Any]) -> None:
        if self._private is not None:
            self._private.append(dict(receipt))

    def load_private_receipts(self) -> list[dict[str, Any]]:
        if self._private is None:
            return []
        return self._private.load()

    def load_operations(self, *, mark_inflight_unknown: bool = True) -> dict[str, ExecutionRecord]:
        """Replay ops journal (last entry per operation_id wins).

        On restart (``mark_inflight_unknown=True``), any operation left in a
        non-terminal state (``accepted`` or ``running``) transitions to
        ``unknown`` so retries never re-dispatch side effects blindly (RFC §4.1).
        """
        if self._ops is None:
            return {}
        by_op: dict[str, ExecutionRecord] = {}
        for raw in self._ops.load():
            if not isinstance(raw, Mapping) or not raw.get("operation_id"):
                continue
            rec = ExecutionRecord.from_journal_entry(raw)
            by_op[rec.operation_id] = rec
        if mark_inflight_unknown:
            for rec in by_op.values():
                if rec.status not in TERMINAL_STATUSES and rec.status != "unknown":
                    rec.status = "unknown"
                    rec.error_code = "interrupted_before_completion"
                    rec.error = "operation outcome unknown after restart; verify via device.state"
                    rec.updated_at = utc_now()
                    self.append_operation(rec)
        return by_op
