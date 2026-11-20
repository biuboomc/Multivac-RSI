"""Configuration contract for one RSI run.

``RunIntent`` is the immutable startup description shared by the Host and the
safe Agent projection.  It describes the loop and its adapters without
embedding a benchmark or a training framework.  Host-only evaluator runtime,
monitor rules, paths and secrets stay in the full object and are never emitted
by :meth:`RunIntent.agent_projection`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from multivac_rsi.config_snapshot import freeze_json, thaw_json
from multivac_rsi.iteration_stop import (BUDGET_KEY, BUDGET_KEY_LEGACY, BUDGET_MEANS, STOP_MODES,
                                    IterationStop, budget_mapping, same_budget)
from multivac_rsi import legacy_identifiers


SCHEMA_VERSION = "multivac_rsi.run_intent.v1"
_STOP_MODES = STOP_MODES
_OWNERSHIPS = frozenset({"agent_owned"})
_HOST_MARKERS = (
    "secret", "token", "password", "credential", "api_key", "gold",
    "heldout", "held_out", "profile_path", "dataset_path", "monitor_rules",
    "evaluator_runtime", "dependency_lock", "receipt_path", "host_path",
)


class RunIntentError(ValueError):
    """Invalid or unsafe run-intent configuration."""


def _iteration_stop(raw: Mapping[str, Any]) -> dict[str, object]:
    """The Agent's iteration budget out of a run intent, under either spelling.

    ``iteration_stop`` is what this record is written as now; ``stop`` is the
    spelling every authority written before it uses, and the one a run
    configuration's ``overrides.stop`` still reaches. Reading both is what lets
    a run frozen under the old name resume under the new one.
    """
    try:
        return _mapping(budget_mapping(raw, label="run intent iteration budget"), label=BUDGET_KEY)
    except ValueError as exc:
        raise RunIntentError(str(exc)) from exc


def _mapping(value: object, *, label: str) -> dict[str, object]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise RunIntentError(f"{label} must be an object")
    return {str(k): v for k, v in value.items()}


def _safe_scalar(value: object) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def _safe_value(value: object, *, key: str = "") -> object | None:
    """Return a JSON-safe projection while dropping Host-only keys."""
    lowered = key.lower()
    if any(marker in lowered for marker in _HOST_MARKERS):
        return None
    if _safe_scalar(value):
        return value
    if isinstance(value, Mapping):
        out: dict[str, object] = {}
        for raw_key, raw_value in value.items():
            name = str(raw_key)
            projected = _safe_value(raw_value, key=name)
            if projected is not None:
                out[name] = projected
        return out
    if isinstance(value, (list, tuple)):
        return [item for item in (_safe_value(item, key=key) for item in value) if item is not None]
    return None


def _safe_evaluation(raw: Mapping[str, object]) -> dict[str, object]:
    allowed = {"config_id", "modality", "adapter", "suite", "split", "feedback", "candidate_kind", "metrics", "baseline", "input_contract", "backend_api_version", "execution_mode", "required_capabilities"}
    out: dict[str, object] = {}
    for key in allowed:
        if key not in raw:
            continue
        value=raw[key]
        if key=='metrics' and isinstance(value,(tuple,list)):
            value=[m for m in value if isinstance(m,Mapping) and m.get('public',True)]
        projected = _safe_value(value, key=key)
        if projected is not None:
            out[key] = projected
    return out


def _safe_recursive(raw: Mapping[str, object]) -> dict[str, object]:
    """Keep level identity and policy, never worker images or paths."""
    out: dict[str, object] = {}
    for key in ("config_id", "feedback", "max_depth"):
        if key in raw and _safe_scalar(raw[key]):
            out[key] = raw[key]
    levels = raw.get("levels")
    if isinstance(levels, (list, tuple)):
        safe_levels: list[dict[str, object]] = []
        for item in levels:
            if not isinstance(item, Mapping):
                continue
            level: dict[str, object] = {}
            for key in ("level", "worker_id", "harness", "child_cycles", "replay_limit", "stop"):
                if key in item:
                    value = _safe_value(item[key], key=key)
                    if value is not None:
                        level[key] = value
            safe_levels.append(level)
        out["levels"] = safe_levels
    return out


@dataclass(frozen=True)
class RunIntent:
    schema_version: str
    run_id: str
    task_id: str
    ownership: str
    candidate_kind: str
    evaluation: Mapping[str, object]
    loop: Mapping[str, object] = field(default_factory=dict)
    adapters: Mapping[str, object] = field(default_factory=dict)
    stop: Mapping[str, object] = field(default_factory=dict)
    recursive: Mapping[str, object] = field(default_factory=dict)
    monitor: Mapping[str, object] = field(default_factory=dict)
    visibility: Mapping[str, object] = field(default_factory=dict)
    source_path: str | None = None

    def __post_init__(self) -> None:
        for name in ("evaluation", "loop", "adapters", "stop", "recursive", "monitor", "visibility"):
            try:
                value = _mapping(getattr(self, name), label=name)
                object.__setattr__(self, name, freeze_json(value))
            except ValueError as exc:
                raise RunIntentError(f"invalid {name}: {exc}") from exc
        if legacy_identifiers.current(self.schema_version) != SCHEMA_VERSION:
            raise RunIntentError(f"unsupported run-intent schema: {self.schema_version!r}")
        for name, value in (("run_id", self.run_id), ("task_id", self.task_id), ("candidate_kind", self.candidate_kind)):
            if not str(value).strip():
                raise RunIntentError(f"{name} is required")
        if self.ownership not in _OWNERSHIPS:
            raise RunIntentError(f"invalid ownership: {self.ownership!r}")
        if not isinstance(self.evaluation, Mapping) or not self.evaluation:
            raise RunIntentError("evaluation is required")
        mode = str(self.stop.get("mode") or "").strip()
        if mode not in _STOP_MODES:
            raise RunIntentError(f"stop.mode must be one of {sorted(_STOP_MODES)!r}")
        if mode == "attempts":
            try:
                minimum = int(self.stop.get("min_attempts", 1))
                maximum = int(self.stop.get("max_attempts", 0))
            except (TypeError, ValueError) as exc:
                raise RunIntentError("attempts stop requires integer min_attempts/max_attempts") from exc
            if minimum < 1 or maximum < minimum:
                raise RunIntentError("attempts stop requires max_attempts >= min_attempts >= 1")
        if mode == "wall_time":
            try:
                if int(self.stop.get("wall_s", 0)) < 1:
                    raise RunIntentError("wall_time stop requires positive wall_s")
            except (TypeError, ValueError) as exc:
                raise RunIntentError("wall_time stop requires integer wall_s") from exc
        if mode == "score":
            try:
                IterationStop.from_mapping(self.stop)
            except (TypeError, ValueError) as exc:
                raise RunIntentError(f"score stop: {exc}") from exc

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], *, source_path: str | None = None) -> "RunIntent":
        if not isinstance(raw, Mapping):
            raise RunIntentError("run intent must be an object")
        evaluation = _mapping(raw.get("evaluation"), label="evaluation")
        if not evaluation:
            raise RunIntentError("evaluation is required")
        return cls(
            schema_version=str(raw.get("schema_version") or SCHEMA_VERSION),
            run_id=str(raw.get("run_id") or raw.get("id") or "").strip(),
            task_id=str(raw.get("task_id") or "").strip(),
            ownership=str(raw.get("ownership") or "agent_owned").strip(),
            candidate_kind=str(raw.get("candidate_kind") or evaluation.get("candidate_kind") or "").strip(),
            evaluation=evaluation,
            loop=_mapping(raw.get("loop"), label="loop"),
            adapters=_mapping(raw.get("adapters"), label="adapters"),
            stop=_iteration_stop(raw),
            recursive=_mapping(raw.get("recursive"), label="recursive"),
            monitor=_mapping(raw.get("monitor"), label="monitor"),
            visibility=_mapping(raw.get("visibility"), label="visibility"),
            source_path=source_path,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "task_id": self.task_id,
            "ownership": self.ownership,
            "candidate_kind": self.candidate_kind,
            "evaluation": thaw_json(self.evaluation),
            "loop": thaw_json(self.loop),
            "adapters": thaw_json(self.adapters),
            # The Agent's own iteration budget, under the name that says so.
            # ``stop`` -- the spelling that shared a word with the evaluation
            # target's copy of this same policy -- is no longer written here;
            # ``from_mapping`` still reads it, so an authority frozen before
            # this change still loads.
            BUDGET_KEY: thaw_json(self.stop),
            "recursive": thaw_json(self.recursive),
            "monitor": thaw_json(self.monitor),
            "visibility": thaw_json(self.visibility),
        }

    def agent_projection(self) -> dict[str, object]:
        adapters: dict[str, object] = {}
        for kind, raw in self.adapters.items():
            if isinstance(raw, Mapping):
                name = raw.get("name")
                if name is not None:
                    adapters[str(kind)] = {"name": str(name)}
            elif _safe_scalar(raw):
                adapters[str(kind)] = raw
        recursive = _safe_recursive(self.recursive)
        visibility = _safe_value(self.visibility, key="visibility")
        out: dict[str, object] = {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "task_id": self.task_id,
            "ownership": self.ownership,
            "candidate_kind": self.candidate_kind,
            "evaluation": _safe_evaluation(self.evaluation),
            "loop": _safe_value(self.loop, key="loop") or {
                "protocol": [
                    "observe", "propose_or_modify", "execute", "submit_candidate",
                    "evaluate", "receive_projected_feedback", "continue_or_stop",
                ]
            },
            "adapters": adapters,
            BUDGET_KEY: thaw_json(self.stop),
        }
        if recursive:
            out["recursive"] = recursive
        if visibility:
            out["visibility"] = visibility
        return out


def from_mapping(raw: Mapping[str, Any], *, source_path: str | None = None) -> RunIntent:
    return RunIntent.from_mapping(raw, source_path=source_path)


def load_run_intent(source: str | Path | Mapping[str, Any]) -> RunIntent:
    if isinstance(source, Mapping):
        return from_mapping(source)
    path = Path(source)
    raw = json.loads(path.read_text(encoding="utf-8"))
    return from_mapping(raw, source_path=str(path))


__all__ = ["RunIntent", "RunIntentError", "SCHEMA_VERSION", "from_mapping", "load_run_intent"]
