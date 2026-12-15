"""μ-Bench audio duplex Logical Device plugin (docs/RFC_LOGICAL_DEVICES.md §7 · PR 4).

Plugs directly into :mod:`multivac_rsi.logical_devices` via the
``multivac_rsi.logical_devices`` entry point without modifying any core
dispatcher code.

Security & scope invariants:
- Permitted splits are restricted strictly to non-held-out splits (``practice``,
  ``dev``); ``validation``, ``unseen``, ``heldout``, and ``test`` are always
  refused at bind and call time.
- Exposes bounded managed capabilities:
  - ``audio.observe``: read published audio clip metadata, transcript, and tool
    feedback for an approved non-held-out clip reference (never raw host paths).
  - ``audio.collect``: run a bounded non-evaluation dialogue/audio trace batch
    when explicitly granted, publishing sanitized transcript/audio references.
- Never exposes evaluation scoring (``eval.*``) or held-out audio material.
- Explicitly declares ``verification_status`` (``simulated_fixture`` unless
  backed by a verified live audio runtime).
"""
from __future__ import annotations

import threading
from typing import Any, Callable, Mapping, Sequence

from multivac_rsi.logical_devices.contracts import (
    CallContext,
    DESCRIPTOR_SCHEMA,
    DeviceAccessError,
    DeviceConfigError,
    DeviceValidationError,
    OperationRef,
    STATE_SCHEMA,
)

DEFAULT_MEMBER = "duplex_audio"
CAP_OBSERVE = "audio.observe"
CAP_COLLECT = "audio.collect"
ALLOWED_SPLITS: frozenset[str] = frozenset({"practice", "dev"})
FORBIDDEN_SPLITS: frozenset[str] = frozenset({"validation", "unseen", "heldout", "test", "sealed", "all"})

_OBSERVE_INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "clip_id": {"type": "string", "minLength": 1},
    },
    "required": ["clip_id"],
}

_OBSERVE_RESULT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "clip_id": {"type": "string"},
        "split": {"type": "string"},
        "modality": {"type": "string"},
        "sample_rate_hz": {"type": "integer"},
        "duration_s": {"type": "number"},
        "transcript": {"type": "string"},
        "tool_feedback": {"type": "string"},
        "audio_ref": {"type": "string"},
    },
    "required": ["clip_id", "split", "modality", "sample_rate_hz", "duration_s", "audio_ref"],
}

_COLLECT_INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "prompts": {
            "type": "array",
            "minItems": 1,
            "items": {"type": "string", "minLength": 1},
        },
        "max_turns": {"type": "integer", "minimum": 1},
    },
    "required": ["prompts"],
}

_COLLECT_RESULT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "split": {"type": "string"},
        "dialogues_collected": {"type": "integer"},
        "turns_executed": {"type": "integer"},
        "trace_refs": {
            "type": "array",
            "items": {"type": "string"},
        },
        "verification_status": {"type": "string"},
    },
    "required": ["split", "dialogues_collected", "turns_executed", "trace_refs", "verification_status"],
}


class MuBenchAudioDevice:
    """Managed LogicalDevice exposing μ-Bench audio observation and optional bounded dialogue collection."""

    def __init__(
        self,
        *,
        device_id: str,
        clips: Mapping[str, Mapping[str, Any]],
        allowed_splits: Sequence[str] = ("practice", "dev"),
        max_clips: int = 8,
        max_turns: int = 12,
        collector_fn: Callable[[str, list[str], int], dict[str, Any]] | None = None,
        verification_status: str = "simulated_fixture",
    ) -> None:
        splits = tuple(str(s) for s in allowed_splits)
        if not splits or any(s not in ALLOWED_SPLITS for s in splits):
            raise DeviceConfigError(
                f"mu-Bench audio device only permits splits in {sorted(ALLOWED_SPLITS)}; got {list(splits)!r}",
                code="forbidden_split",
            )
        self._device_id = str(device_id)
        self._splits = splits
        self._clips: dict[str, dict[str, Any]] = {
            str(cid): dict(meta) for cid, meta in clips.items()
        }
        self._max_clips = max(1, int(max_clips))
        self._max_turns = max(1, int(max_turns))
        self._collector_fn = collector_fn
        self._verification_status = str(verification_status)
        self._lock = threading.Lock()
        self._ops: dict[str, OperationRef] = {}
        self._closed = False

    def describe(self) -> Mapping[str, Any]:
        return {
            "schema_version": DESCRIPTOR_SCHEMA,
            "device_id": self._device_id,
            "device_class": "environment",
            "capabilities": [
                {
                    "capability_id": CAP_OBSERVE,
                    "version": "1",
                    "family": "observe",
                    "access_modes": ["managed"],
                    "audiences": ["outer_agent", "inner_model"],
                    "splits": list(self._splits),
                    "limits": {"max_clips": self._max_clips},
                    "input_schema": _OBSERVE_INPUT_SCHEMA,
                    "result_schema": _OBSERVE_RESULT_SCHEMA,
                    "completion_criteria": "Returns approved non-held-out audio clip metadata, transcript, and audio reference.",
                    "cancellation_supported": False,
                    "observation_sources": ["mubench_practice_audio"],
                },
                {
                    "capability_id": CAP_COLLECT,
                    "version": "1",
                    "family": "collect",
                    "access_modes": ["managed"],
                    "audiences": ["outer_agent"],
                    "splits": list(self._splits),
                    "limits": {"max_clips": self._max_clips, "max_turns": self._max_turns},
                    "input_schema": _COLLECT_INPUT_SCHEMA,
                    "result_schema": _COLLECT_RESULT_SCHEMA,
                    "completion_criteria": "Runs a bounded non-evaluation audio dialogue collection batch and returns trace references.",
                    "cancellation_supported": False,
                    "observation_sources": ["mubench_dialogue_traces"],
                },
            ],
        }

    def state(self) -> Mapping[str, Any]:
        return {
            "schema_version": STATE_SCHEMA,
            "device_id": self._device_id,
            "status": "closed" if self._closed else "ready",
            "modality": "audio",
            "allowed_splits": list(self._splits),
            "published_clip_count": sum(
                1 for c in self._clips.values() if str(c.get("split") or "") in self._splits
            ),
            "verification_status": self._verification_status,
        }

    def submit(self, ctx: CallContext, capability_id: str, arguments: Mapping[str, Any]) -> OperationRef:
        if self._closed:
            raise DeviceAccessError("mu-Bench audio device is closed", code="device_closed")
        if ctx.split not in self._splits:
            raise DeviceAccessError("device or capability is not available", code="not_available")

        if capability_id == CAP_OBSERVE:
            clip_id = str(arguments["clip_id"])
            clip = self._clips.get(clip_id)
            if clip is None or str(clip.get("split") or "") != ctx.split:
                raise DeviceAccessError("device or capability is not available", code="not_available")
            result = {
                "clip_id": clip_id,
                "split": ctx.split,
                "modality": "audio",
                "sample_rate_hz": int(clip.get("sample_rate_hz", 16000)),
                "duration_s": float(clip.get("duration_s", 1.0)),
                "transcript": str(clip.get("transcript", "")),
                "tool_feedback": str(clip.get("tool_feedback", "")),
                "audio_ref": str(clip.get("audio_ref", f"audio-{clip_id}")),
            }
            publish_candidates = ()
            if clip.get("audio_path"):
                publish_candidates = (
                    {
                        "source_id": "mubench_practice_audio",
                        "path": str(clip["audio_path"]),
                        "name": f"{clip_id}.wav",
                    },
                )
            ref = OperationRef(
                operation_id=ctx.operation_id,
                status="succeeded",
                result=result,
                publish_candidates=publish_candidates,
            )
            with self._lock:
                self._ops[ctx.operation_id] = ref
            return ref

        if capability_id == CAP_COLLECT:
            prompts = [str(p) for p in arguments["prompts"]]
            max_clips = int(ctx.limits.get("max_clips", self._max_clips))
            max_turns = int(ctx.limits.get("max_turns", self._max_turns))
            if len(prompts) > max_clips:
                raise DeviceValidationError(
                    f"prompts count {len(prompts)} exceeds max_clips limit {max_clips}",
                    code="limit_exceeded",
                )
            req_turns = int(arguments.get("max_turns", min(4, max_turns)))
            if req_turns > max_turns:
                raise DeviceValidationError(
                    f"max_turns {req_turns} exceeds limit {max_turns}",
                    code="limit_exceeded",
                )
            if self._collector_fn is not None:
                raw = dict(self._collector_fn(ctx.split, prompts, req_turns))
            else:
                raw = {
                    "split": ctx.split,
                    "dialogues_collected": len(prompts),
                    "turns_executed": len(prompts) * req_turns,
                    "trace_refs": [f"trace-{ctx.operation_id}-{i}" for i in range(len(prompts))],
                    "verification_status": self._verification_status,
                }
            ref = OperationRef(
                operation_id=ctx.operation_id,
                status="succeeded",
                result=raw,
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


class MuBenchAudioDeviceProvider:
    """Trusted entry-point provider for μ-Bench audio logical devices."""

    def __init__(self, default_clips: Mapping[str, Mapping[str, Any]] | None = None) -> None:
        self._default_clips = dict(default_clips or {})

    def members(self) -> Mapping[str, Mapping[str, Any]]:
        return {
            DEFAULT_MEMBER: {
                "device_class": "environment",
                "modality": "audio",
                "description": "μ-Bench duplex audio observation and bounded non-eval dialogue collection",
                "verification_status": "simulated_fixture",
            }
        }

    def open(self, member: str, options: Mapping[str, Any]) -> MuBenchAudioDevice:
        if member != DEFAULT_MEMBER:
            raise DeviceConfigError(f"unknown mu-Bench audio member {member!r}", code="unknown_member")
        raw_splits = options.get("allowed_splits", ("practice", "dev"))
        if isinstance(raw_splits, str) or not isinstance(raw_splits, (list, tuple)):
            raise DeviceConfigError("allowed_splits must be a list of split names", code="invalid_config")
        clips = options.get("clips", self._default_clips)
        if not isinstance(clips, Mapping):
            raise DeviceConfigError("clips must be a mapping", code="invalid_config")
        return MuBenchAudioDevice(
            device_id=str(options.get("device_id") or "mubench_audio"),
            clips=clips,
            allowed_splits=tuple(str(s) for s in raw_splits),
            max_clips=int(options.get("max_clips", 8)),
            max_turns=int(options.get("max_turns", 12)),
            collector_fn=options.get("collector_fn"),
            verification_status=str(options.get("verification_status") or "simulated_fixture"),
        )
