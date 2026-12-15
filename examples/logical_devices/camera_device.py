"""Example sensor Logical Device: single-camera Component or multi-camera Collection.

Demonstrates RFC §1 / §7:
- Implements ``DeviceProvider`` + ``LogicalDevice`` + ``ManagedOperations`` without
  modifying any core dispatch code.
- Supports both Component mode (1 camera -> ``member`` may be omitted) and
  Collection mode (N cameras -> ``member`` must be explicitly selected).
- Exposes ``camera.observe`` (single frame capture) and ``camera.collect``
  (bounded clip recording) with strict limit clamping and optional
  ``ArtifactPublisher`` integration.
- Explicitly declares ``verification_status = "simulated_fixture"`` (not physical
  camera hardware).
"""
from __future__ import annotations

from pathlib import Path
import threading
from typing import Any, Mapping

from multivac_rsi.logical_devices.contracts import (
    CallContext,
    DESCRIPTOR_SCHEMA,
    DeviceAccessError,
    DeviceConfigError,
    DeviceValidationError,
    OperationRef,
    STATE_SCHEMA,
)

PNG_HEADER = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


class SimulatedCameraDevice:
    """Simulated camera sensor device for reference tests and demos (verification_status=simulated_fixture)."""

    def __init__(
        self,
        *,
        device_id: str,
        camera_name: str,
        width: int = 640,
        height: int = 480,
        max_fps: int = 30,
        max_duration_s: float = 10.0,
        output_dir: Path | None = None,
    ) -> None:
        self._device_id = str(device_id)
        self._camera_name = str(camera_name)
        self._width = int(width)
        self._height = int(height)
        self._max_fps = max(1, int(max_fps))
        self._max_duration_s = max(0.1, float(max_duration_s))
        self._output_dir = Path(output_dir) if output_dir is not None else None
        self._lock = threading.Lock()
        self._ops: dict[str, OperationRef] = {}
        self._frame_seq = 0
        self._closed = False

    def describe(self) -> Mapping[str, Any]:
        return {
            "schema_version": DESCRIPTOR_SCHEMA,
            "device_id": self._device_id,
            "device_class": "sensor",
            "capabilities": [
                {
                    "capability_id": "camera.observe",
                    "version": "1",
                    "family": "observe",
                    "access_modes": ["managed"],
                    "audiences": ["outer_agent", "inner_model"],
                    "splits": ["live", "practice"],
                    "limits": {"max_width": self._width, "max_height": self._height},
                    "input_schema": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "encoding": {"type": "string", "enum": ["png", "jpeg"]},
                        },
                    },
                    "result_schema": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "camera": {"type": "string"},
                            "frame_seq": {"type": "integer"},
                            "width": {"type": "integer"},
                            "height": {"type": "integer"},
                            "encoding": {"type": "string"},
                            "verification_status": {"type": "string"},
                        },
                        "required": ["camera", "frame_seq", "width", "height", "encoding", "verification_status"],
                    },
                    "completion_criteria": "Captures one simulated frame and emits a publishable image artifact.",
                    "cancellation_supported": False,
                    "observation_sources": [f"camera_{self._camera_name}_frame"],
                },
                {
                    "capability_id": "camera.collect",
                    "version": "1",
                    "family": "collect",
                    "access_modes": ["managed"],
                    "audiences": ["outer_agent"],
                    "splits": ["live", "practice"],
                    "limits": {"max_fps": self._max_fps, "max_duration_s": self._max_duration_s},
                    "input_schema": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "duration_s": {"type": "number", "minimum": 0.1},
                            "fps": {"type": "integer", "minimum": 1},
                        },
                        "required": ["duration_s", "fps"],
                    },
                    "result_schema": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "camera": {"type": "string"},
                            "duration_s": {"type": "number"},
                            "fps": {"type": "integer"},
                            "frames_recorded": {"type": "integer"},
                            "clip_ref": {"type": "string"},
                            "verification_status": {"type": "string"},
                        },
                        "required": ["camera", "duration_s", "fps", "frames_recorded", "clip_ref", "verification_status"],
                    },
                    "completion_criteria": "Records a bounded simulated video clip within max_fps and max_duration_s.",
                    "cancellation_supported": False,
                    "observation_sources": [f"camera_{self._camera_name}_clip"],
                },
            ],
        }

    def state(self) -> Mapping[str, Any]:
        return {
            "schema_version": STATE_SCHEMA,
            "device_id": self._device_id,
            "status": "closed" if self._closed else "ready",
            "camera": self._camera_name,
            "resolution": [self._width, self._height],
            "frames_captured": self._frame_seq,
            "verification_status": "simulated_fixture",
        }

    def submit(self, ctx: CallContext, capability_id: str, arguments: Mapping[str, Any]) -> OperationRef:
        if self._closed:
            raise DeviceAccessError("camera device is closed", code="device_closed")

        if capability_id == "camera.observe":
            encoding = str(arguments.get("encoding", "png"))
            with self._lock:
                self._frame_seq += 1
                seq = self._frame_seq
            publish_candidates = ()
            if self._output_dir is not None:
                self._output_dir.mkdir(parents=True, exist_ok=True)
                fpath = self._output_dir / f"{self._camera_name}_frame_{seq:04d}.{encoding}"
                fpath.write_bytes(PNG_HEADER)
                publish_candidates = (
                    {
                        "source_id": f"camera_{self._camera_name}_frame",
                        "path": str(fpath),
                        "name": fpath.name,
                    },
                )
            ref = OperationRef(
                operation_id=ctx.operation_id,
                status="succeeded",
                result={
                    "camera": self._camera_name,
                    "frame_seq": seq,
                    "width": self._width,
                    "height": self._height,
                    "encoding": encoding,
                    "verification_status": "simulated_fixture",
                },
                publish_candidates=publish_candidates,
            )
            with self._lock:
                self._ops[ctx.operation_id] = ref
            return ref

        if capability_id == "camera.collect":
            dur = float(arguments["duration_s"])
            fps = int(arguments["fps"])
            lim_dur = float(ctx.limits.get("max_duration_s", self._max_duration_s))
            lim_fps = int(ctx.limits.get("max_fps", self._max_fps))
            if dur > lim_dur:
                raise DeviceValidationError(
                    f"duration_s {dur} exceeds limit {lim_dur}", code="limit_exceeded"
                )
            if fps > lim_fps:
                raise DeviceValidationError(
                    f"fps {fps} exceeds limit {lim_fps}", code="limit_exceeded"
                )
            ref = OperationRef(
                operation_id=ctx.operation_id,
                status="succeeded",
                result={
                    "camera": self._camera_name,
                    "duration_s": dur,
                    "fps": fps,
                    "frames_recorded": max(1, int(round(dur * fps))),
                    "clip_ref": f"clip-{self._camera_name}-{ctx.operation_id}",
                    "verification_status": "simulated_fixture",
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


class SimulatedCameraProvider:
    """Provides either a single-camera Component (1 entry) or a multi-camera Collection (N entries)."""

    def __init__(self, cameras: Mapping[str, Mapping[str, Any]]) -> None:
        if not cameras:
            raise DeviceConfigError("SimulatedCameraProvider requires at least one camera entry", code="invalid_config")
        self._cameras = {str(name): dict(cfg) for name, cfg in cameras.items()}

    def members(self) -> Mapping[str, Mapping[str, Any]]:
        return {
            name: {
                "device_class": "sensor",
                "resolution": [int(cfg.get("width", 640)), int(cfg.get("height", 480))],
                "verification_status": "simulated_fixture",
            }
            for name, cfg in self._cameras.items()
        }

    def open(self, member: str, options: Mapping[str, Any]) -> SimulatedCameraDevice:
        if member not in self._cameras:
            raise DeviceConfigError(f"unknown camera member {member!r}", code="unknown_member")
        cfg = self._cameras[member]
        return SimulatedCameraDevice(
            device_id=str(options.get("device_id") or f"cam_{member}"),
            camera_name=member,
            width=int(options.get("width", cfg.get("width", 640))),
            height=int(options.get("height", cfg.get("height", 480))),
            max_fps=int(options.get("max_fps", cfg.get("max_fps", 30))),
            max_duration_s=float(options.get("max_duration_s", cfg.get("max_duration_s", 10.0))),
            output_dir=options.get("output_dir") or cfg.get("output_dir"),
        )
