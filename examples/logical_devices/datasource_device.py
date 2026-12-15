"""Example standalone Data Source Platform Collection (lease-free batch sampling).

Demonstrates RFC §1 / §7:
- Standalone multi-dataset Collection (``CatalogDataSourceProvider``) plugged into
  unmodified core dispatch with zero compute leases.
- Exposes ``data.sample`` (single sample lookup) and ``data.batch_sample``
  (bounded deterministic batch sampling clamped by ``max_batch_size``).
- Enforces strict split isolation: held-out / sealed splits are never exposed.
"""
from __future__ import annotations

import threading
from typing import Any, Mapping, Sequence

from multivac_rsi.logical_devices.contracts import (
    CallContext,
    DESCRIPTOR_SCHEMA,
    DeviceAccessError,
    DeviceConfigError,
    DeviceValidationError,
    OperationRef,
    STATE_SCHEMA,
)


class CatalogDataSourceDevice:
    """Lease-free dataset member supporting single-item observe and bounded batch collect."""

    def __init__(
        self,
        *,
        device_id: str,
        dataset_name: str,
        records: Sequence[Mapping[str, Any]],
        allowed_splits: Sequence[str] = ("train", "practice"),
        max_batch_size: int = 16,
    ) -> None:
        splits = tuple(str(s) for s in allowed_splits if s and str(s) not in {"heldout", "test", "sealed"})
        if not splits:
            raise DeviceConfigError("CatalogDataSourceDevice requires non-sealed allowed_splits", code="invalid_config")
        self._device_id = str(device_id)
        self._dataset_name = str(dataset_name)
        self._splits = splits
        self._max_batch_size = max(1, int(max_batch_size))
        self._records = [dict(r) for r in records]
        self._by_id = {str(r["id"]): dict(r) for r in self._records if "id" in r}
        self._lock = threading.Lock()
        self._ops: dict[str, OperationRef] = {}
        self._closed = False

    def describe(self) -> Mapping[str, Any]:
        return {
            "schema_version": DESCRIPTOR_SCHEMA,
            "device_id": self._device_id,
            "device_class": "dataset",
            "capabilities": [
                {
                    "capability_id": "data.sample",
                    "version": "1",
                    "family": "observe",
                    "access_modes": ["managed"],
                    "audiences": ["outer_agent"],
                    "splits": list(self._splits),
                    "limits": {"max_batch_size": 1},
                    "input_schema": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {"sample_id": {"type": "string", "minLength": 1}},
                        "required": ["sample_id"],
                    },
                    "result_schema": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "sample_id": {"type": "string"},
                            "split": {"type": "string"},
                            "artifact_ref": {"type": "string"},
                            "summary": {"type": "string"},
                        },
                        "required": ["sample_id", "split", "artifact_ref"],
                    },
                    "completion_criteria": "Returns published metadata and artifact_ref for one authorized sample.",
                    "cancellation_supported": False,
                    "observation_sources": [f"dataset_{self._dataset_name}"],
                },
                {
                    "capability_id": "data.batch_sample",
                    "version": "1",
                    "family": "collect",
                    "access_modes": ["managed"],
                    "audiences": ["outer_agent"],
                    "splits": list(self._splits),
                    "limits": {"max_batch_size": self._max_batch_size},
                    "input_schema": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "batch_size": {"type": "integer", "minimum": 1},
                            "offset": {"type": "integer", "minimum": 0},
                        },
                        "required": ["batch_size"],
                    },
                    "result_schema": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "dataset": {"type": "string"},
                            "split": {"type": "string"},
                            "count": {"type": "integer"},
                            "items": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "additionalProperties": False,
                                    "properties": {
                                        "sample_id": {"type": "string"},
                                        "artifact_ref": {"type": "string"},
                                    },
                                    "required": ["sample_id", "artifact_ref"],
                                },
                            },
                        },
                        "required": ["dataset", "split", "count", "items"],
                    },
                    "completion_criteria": "Returns a deterministic bounded slice of authorized split sample references.",
                    "cancellation_supported": False,
                    "observation_sources": [f"dataset_{self._dataset_name}"],
                },
            ],
        }

    def state(self) -> Mapping[str, Any]:
        return {
            "schema_version": STATE_SCHEMA,
            "device_id": self._device_id,
            "status": "closed" if self._closed else "ready",
            "dataset": self._dataset_name,
            "allowed_splits": list(self._splits),
            "verification_status": "simulated_fixture",
        }

    def submit(self, ctx: CallContext, capability_id: str, arguments: Mapping[str, Any]) -> OperationRef:
        if self._closed:
            raise DeviceAccessError("data source device is closed", code="device_closed")
        if ctx.split not in self._splits:
            raise DeviceAccessError("device or capability is not available", code="not_available")

        if capability_id == "data.sample":
            sid = str(arguments["sample_id"])
            rec = self._by_id.get(sid)
            if rec is None or str(rec.get("split") or "") != ctx.split:
                raise DeviceAccessError("device or capability is not available", code="not_available")
            ref = OperationRef(
                operation_id=ctx.operation_id,
                status="succeeded",
                result={
                    "sample_id": sid,
                    "split": ctx.split,
                    "artifact_ref": str(rec["artifact_ref"]),
                    "summary": str(rec.get("summary", "")),
                },
            )
            with self._lock:
                self._ops[ctx.operation_id] = ref
            return ref

        if capability_id == "data.batch_sample":
            batch_size = int(arguments["batch_size"])
            offset = int(arguments.get("offset", 0))
            lim = int(ctx.limits.get("max_batch_size", self._max_batch_size))
            if batch_size > lim:
                raise DeviceValidationError(
                    f"batch_size {batch_size} exceeds limit {lim}", code="limit_exceeded"
                )
            matching = [r for r in self._records if str(r.get("split") or "") == ctx.split]
            sliced = matching[offset : offset + batch_size]
            items = [{"sample_id": str(r["id"]), "artifact_ref": str(r["artifact_ref"])} for r in sliced]
            ref = OperationRef(
                operation_id=ctx.operation_id,
                status="succeeded",
                result={
                    "dataset": self._dataset_name,
                    "split": ctx.split,
                    "count": len(items),
                    "items": items,
                },
            )
            with self._lock:
                self._ops[ctx.operation_id] = ref
            return ref

        raise DeviceAccessError("device or capability is not available", code="not_available")

    def lookup(self, ctx: CallContext, operation_id: str) -> OperationRef:
        with self._lock:
            ref = self._ops.get(operation_id)
        if ref is None:
            raise DeviceAccessError("device or operation is not available", code="not_available")
        return ref

    def close(self) -> None:
        self._closed = True


class CatalogDataSourceProvider:
    """Collection provider exposing multiple named read-only datasets."""

    def __init__(self, datasets: Mapping[str, Mapping[str, Any]]) -> None:
        if not datasets:
            raise DeviceConfigError("CatalogDataSourceProvider requires at least one dataset", code="invalid_config")
        self._datasets = {str(k): dict(v) for k, v in datasets.items()}

    def members(self) -> Mapping[str, Mapping[str, Any]]:
        return {
            name: {
                "device_class": "dataset",
                "allowed_splits": list(cfg.get("allowed_splits", ("train", "practice"))),
                "verification_status": "simulated_fixture",
            }
            for name, cfg in self._datasets.items()
        }

    def open(self, member: str, options: Mapping[str, Any]) -> CatalogDataSourceDevice:
        if member not in self._datasets:
            raise DeviceConfigError(f"unknown dataset member {member!r}", code="unknown_member")
        cfg = self._datasets[member]
        return CatalogDataSourceDevice(
            device_id=str(options.get("device_id") or f"ds_{member}"),
            dataset_name=member,
            records=cfg.get("records", ()),
            allowed_splits=options.get("allowed_splits", cfg.get("allowed_splits", ("train", "practice"))),
            max_batch_size=int(options.get("max_batch_size", cfg.get("max_batch_size", 16))),
        )
