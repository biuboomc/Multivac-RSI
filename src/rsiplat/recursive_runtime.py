"""Configuration and safe replay primitives for multi-worker recursive RSI.

``RecursiveSubject`` is the in-process kernel composition.  This module adds
the control-plane contract for the stronger deployment shape where each RSI
level gets its own worker session.  Worker creation is intentionally injected:
the Host/compute backend owns leases and images, while this module owns level
identity, parent relationships and Monitor projection.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping


SCHEMA_VERSION = "rsiplat.recursive_run.v1"


@dataclass(frozen=True)
class RecursiveLevelSpec:
    level: int
    worker_id: str
    harness: str = "codex"
    image: str | None = None
    child_cycles: int = 1
    replay_limit: int = 128
    stop: Mapping[str, object] = field(default_factory=dict)
    resources: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.level < 0:
            raise ValueError("recursive level must be >= 0")
        if not self.worker_id.strip():
            raise ValueError("recursive worker_id is required")
        if self.child_cycles < 1:
            raise ValueError("recursive child_cycles must be >= 1")
        if self.replay_limit < 1:
            raise ValueError("recursive replay_limit must be >= 1")


@dataclass(frozen=True)
class RecursiveRunConfig:
    """Startup-time declaration of one worker per RSI level."""

    config_id: str
    levels: tuple[RecursiveLevelSpec, ...]
    feedback: str = "aggregate"
    max_depth: int | None = None
    version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.version != SCHEMA_VERSION:
            raise ValueError(f"unsupported recursive config schema: {self.version!r}")
        if not self.config_id.strip():
            raise ValueError("recursive config_id is required")
        if not self.levels:
            raise ValueError("recursive run needs at least one level")
        expected = list(range(len(self.levels)))
        actual = [item.level for item in self.levels]
        if actual != expected:
            raise ValueError(f"recursive levels must be contiguous from 0, got {actual!r}")
        if len({item.worker_id for item in self.levels}) != len(self.levels):
            raise ValueError("recursive worker_id values must be unique")
        cap = len(self.levels) - 1 if self.max_depth is None else int(self.max_depth)
        if cap < len(self.levels) - 1:
            raise ValueError("max_depth cannot exclude a configured level")
        object.__setattr__(self, "max_depth", cap)

    @property
    def worker_count(self) -> int:
        return len(self.levels)

    def parent_worker(self, level: int) -> str | None:
        if level <= 0:
            return None
        return self.levels[level - 1].worker_id

    def agent_projection(self) -> dict[str, object]:
        """Safe startup plan; image paths and backend details stay Host-side."""
        return {
            "config_id": self.config_id,
            "levels": [
                {
                    "level": item.level,
                    "worker_id": item.worker_id,
                    "harness": item.harness,
                    "child_cycles": item.child_cycles,
                    "stop": dict(item.stop),
                    "resources": dict(item.resources),
                }
                for item in self.levels
            ],
            "feedback": self.feedback,
            "max_depth": self.max_depth,
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.version,
            "config_id": self.config_id,
            "feedback": self.feedback,
            "max_depth": self.max_depth,
            "levels": [
                {
                    "level": item.level,
                    "worker_id": item.worker_id,
                    "harness": item.harness,
                    "image": item.image,
                    "child_cycles": item.child_cycles,
                    "replay_limit": item.replay_limit,
                    "stop": dict(item.stop),
                    "resources": dict(item.resources),
                }
                for item in self.levels
            ],
        }


def load_recursive_config(source: str | Path | Mapping[str, Any]) -> RecursiveRunConfig:
    if isinstance(source, Mapping):
        raw = source
    else:
        raw = json.loads(Path(source).read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError("recursive config must be a JSON object")
    rows = raw.get("levels")
    if not isinstance(rows, list):
        raise ValueError("recursive config levels must be a list")
    levels: list[RecursiveLevelSpec] = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"levels[{index}] must be an object")
        levels.append(RecursiveLevelSpec(
            level=int(row.get("level", index)),
            worker_id=str(row.get("worker_id") or f"rsi-l{index}"),
            harness=str(row.get("harness") or "codex"),
            image=(None if row.get("image") is None else str(row.get("image"))),
            child_cycles=int(row.get("child_cycles", 1)),
            replay_limit=int(row.get("replay_limit", 128)),
            stop=dict(row.get("stop") or {}) if isinstance(row.get("stop") or {}, Mapping) else {},
            resources=dict(row.get("resources") or {}) if isinstance(row.get("resources") or {}, Mapping) else {},
        ))
    return RecursiveRunConfig(
        config_id=str(raw.get("config_id") or raw.get("id") or "").strip(),
        levels=tuple(levels),
        feedback=str(raw.get("feedback") or "aggregate"),
        max_depth=(None if raw.get("max_depth") is None else int(raw["max_depth"])),
        version=str(raw.get("schema_version") or SCHEMA_VERSION),
    )


@dataclass(frozen=True)
class RecursiveWorkerPlan:
    config_id: str
    level: int
    worker_id: str
    parent_worker_id: str | None
    monitor_path: str
    replay_path: str


class AdapterWorker:
    """Opaque worker handle backed by a user supplied ComputeAdapter."""

    def __init__(self, adapter: object, handle: object):
        self.adapter = adapter
        self.handle = handle
        self.released = False

    def wait(self, state: str = "READY", timeout_s: float = 3600) -> object:
        return self.adapter.wait(self.handle, state, timeout_s)  # type: ignore[attr-defined]

    def exec(self, argv: list[str], *, env: Mapping[str, str] | None = None,
             timeout_s: float = 3600) -> object:
        return self.adapter.exec(self.handle, argv, env=env, timeout_s=timeout_s)  # type: ignore[attr-defined]

    def logs(self, since: float | None = None):
        return self.adapter.logs(self.handle, since)  # type: ignore[attr-defined]

    def stop(self) -> object | None:
        if self.released:
            return None
        self.released = True
        return self.adapter.release(self.handle)  # type: ignore[attr-defined]

    close = stop


class ComputeAdapterWorkerSpawner:
    """Translate recursive level configuration into a generic ComputeAdapter launch.

    The adapter owns scheduler/container details.  This class only adds stable
    RSI identity fields and performs the READY wait before handing the worker
    to the coordinator.
    """

    def __init__(self, adapter: object, *, defaults: Mapping[str, object] | None = None,
                 wait_ready: bool = True):
        self.adapter = adapter
        self.defaults = dict(defaults or {})
        self.wait_ready = wait_ready

    def __call__(self, spec: RecursiveLevelSpec) -> AdapterWorker:
        return self._provision(spec)

    def _provision(self, spec: RecursiveLevelSpec, *, resume_state: object | None = None) -> AdapterWorker:
        request = dict(self.defaults)
        request.update(dict(spec.resources))
        request.setdefault("role", "worker")
        request["level"] = spec.level
        request["worker_id"] = spec.worker_id
        request.setdefault("harness", spec.harness)
        if spec.image is not None:
            request.setdefault("image", spec.image)
        if resume_state is not None:
            request["resume"] = True
            request["resume_handle"] = resume_state
        handle = self.adapter.provision(request)  # type: ignore[attr-defined]
        worker = AdapterWorker(self.adapter, handle)
        if self.wait_ready:
            timeout_s = float(request.get("timeout_s", 3600))
            worker.wait("READY", timeout_s)
        return worker

    def resume(self, spec: RecursiveLevelSpec, state: object | None = None) -> AdapterWorker:
        """Reattach a scheduler-specific worker using an opaque resume handle."""
        return self._provision(spec, resume_state=state)


def build_worker_plan(config: RecursiveRunConfig, root: str | Path) -> tuple[RecursiveWorkerPlan, ...]:
    base = Path(root)
    return tuple(
        RecursiveWorkerPlan(
            config_id=config.config_id,
            level=item.level,
            worker_id=item.worker_id,
            parent_worker_id=config.parent_worker(item.level),
            monitor_path=str(base / item.worker_id / "monitor_trajectory.jsonl"),
            replay_path=str(base / item.worker_id / "parent_replay.jsonl"),
        )
        for item in config.levels
    )


_SAFE_EVENTS = frozenset({
    "cycle", "method", "anticheat", "evidence", "submit", "last_result",
    "recursive_execute", "loop_start", "loop_stop", "stop",
})
_SAFE_FIELDS = frozenset({
    "event", "schema", "ts", "level", "cycle", "ok", "execution_status",
    "stop_reason", "attempt_id", "kind", "decision", "evidence_ok",
    "aggregate", "improved", "capability_ok", "child_steps", "cycles_observed",
    "summary", "error", "rationale", "target_id",
})


def project_monitor_rows(rows: list[Mapping[str, Any]], *, level: int,
                         limit: int = 128) -> list[dict[str, object]]:
    """Project child Monitor rows for a parent Agent.

    The projection drops paths, argv, scores/per-item maps, payloads, and any
    unknown field.  It is suitable for parent replay, not for Host audit.
    """
    out: list[dict[str, object]] = []
    for raw in rows[-max(1, int(limit)):]:
        event = str(raw.get("event") or "")
        if event not in _SAFE_EVENTS:
            continue
        clean: dict[str, object] = {"level": int(level), "event": event}
        for key in _SAFE_FIELDS:
            if key in {"event", "schema", "ts", "level"} or key not in raw:
                continue
            value = raw[key]
            if key in {"aggregate"} and isinstance(value, (int, float)):
                clean[key] = float(value)
            elif isinstance(value, (bool, int, float)):
                clean[key] = value
            elif isinstance(value, str):
                clean[key] = value[:240]
        out.append(clean)
    return out


def replay_monitor_trajectory(source: str | Path, destination: str | Path, *,
                              level: int, limit: int = 128) -> dict[str, object]:
    """Read a child Host Monitor journal and write a parent-safe replay."""
    src = Path(source)
    dst = Path(destination)
    rows: list[Mapping[str, Any]] = []
    if src.is_file():
        for line in src.read_text(encoding="utf-8").splitlines():
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, Mapping):
                rows.append(value)
    projected = project_monitor_rows(rows, level=level, limit=limit)
    payload = {
        "schema": "rsiplat.recursive.parent_replay.v1",
        "source_level": level,
        "events": projected,
        "event_count": len(projected),
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


class RecursiveWorkerCoordinator:
    """Worker lifecycle seam for a Host/compute backend.

    ``spawn`` is injected because rjob, local containers and external worker
    services have different APIs.  The coordinator still enforces one worker
    plan per configured level and only uses ``replay_monitor_trajectory`` for
    parent feedback.
    """

    def __init__(self, config: RecursiveRunConfig,
                 spawn: Callable[[RecursiveLevelSpec], object] | None = None) -> None:
        self.config = config
        self.spawn = spawn
        self.workers: dict[int, object] = {}

    def start(self) -> tuple[object, ...]:
        if self.spawn is None:
            raise RuntimeError("RecursiveWorkerCoordinator needs a Host worker spawner")
        if self.workers:
            raise RuntimeError("recursive workers are already started")
        try:
            for spec in self.config.levels:
                self.workers[spec.level] = self.spawn(spec)
        except Exception:
            # A partial launch must not strand lower-level workers when a
            # later scheduler request fails.  Stop in reverse level order and
            # preserve the original launch error for the caller.
            try:
                self.stop()
            except Exception:
                # Cleanup failure is observable through the worker/backend
                # receipt; it must not hide the scheduler error that caused
                # startup to fail.
                pass
            raise
        return tuple(self.workers[level] for level in sorted(self.workers))

    def resume(self, states: Mapping[int, object] | None = None) -> tuple[object, ...]:
        """Resume configured levels through an explicit spawner resume seam.

        A fresh ``spawn`` call is deliberately not accepted as a fallback: it
        would look like recovery while silently discarding the prior worker.
        """
        if self.spawn is None:
            raise RuntimeError("RecursiveWorkerCoordinator needs a Host worker spawner")
        if self.workers:
            raise RuntimeError("recursive workers are already started")
        resumer = getattr(self.spawn, "resume", None)
        if not callable(resumer):
            raise RuntimeError("recursive worker spawner does not support resume")
        state_map = dict(states or {})
        try:
            for spec in self.config.levels:
                if spec.level not in state_map:
                    raise RuntimeError(f"missing resume state for recursive level {spec.level}")
                self.workers[spec.level] = resumer(spec, state_map[spec.level])
        except Exception:
            try:
                self.stop()
            except Exception:
                pass
            raise
        return tuple(self.workers[level] for level in sorted(self.workers))

    def replay_child(self, child_level: int, source: str | Path,
                     destination: str | Path) -> dict[str, object]:
        if child_level <= 0 or child_level >= self.config.worker_count:
            raise ValueError("child_level must identify a non-root configured worker")
        spec = self.config.levels[child_level]
        return replay_monitor_trajectory(source, destination, level=child_level,
                                         limit=spec.replay_limit)

    def stop(self) -> None:
        for level in sorted(self.workers, reverse=True):
            worker = self.workers[level]
            close = getattr(worker, "close", None) or getattr(worker, "stop", None)
            if callable(close):
                close()


__all__ = [
    "RecursiveLevelSpec", "RecursiveRunConfig", "RecursiveWorkerCoordinator",
    "RecursiveWorkerPlan", "AdapterWorker", "ComputeAdapterWorkerSpawner",
    "SCHEMA_VERSION", "build_worker_plan",
    "load_recursive_config", "project_monitor_rows", "replay_monitor_trajectory",
]
