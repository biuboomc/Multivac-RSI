"""Unbilled EvalBroker probe bridge and objective normalization for upstream RSIHub."""
from __future__ import annotations

from collections.abc import Mapping
import math
from pathlib import Path
from typing import Any

from multivac_rsi.algorithm_library import AlgorithmLibraryError
from multivac_rsi_algo_rsihub.snapshot_bridge import PartSnapshot, write_snapshot_to_workspace

OBJECTIVES = frozenset({"minimize", "maximize"})
SCORE_TRANSFORMS = frozenset({"negate", "inverse_unit"})

NON_SCORED_OUTCOMES = frozenset({"rejected", "timeout", "no_submission", "error"})


def _is_infeasible_per_task_row(
    row: Mapping[str, Any],
    tid: str,
    pt_row: Mapping[str, Any],
) -> bool:
    """Return True when *pt_row* explicitly signals an infeasible/non-scored task."""
    if pt_row.get("feasible") is False:
        return True
    outcome = str(pt_row.get("outcome") or "").strip().lower()
    if outcome in NON_SCORED_OUTCOMES:
        return True
    outcomes = row.get("outcomes")
    if isinstance(outcomes, Mapping):
        classes = outcomes.get("classes")
        if isinstance(classes, Mapping):
            cls_val = str(classes.get(tid) or "").strip().lower()
            if cls_val in NON_SCORED_OUTCOMES:
                return True
    return False


def resolve_per_task_raw_value(
    row: Mapping[str, Any],
    tid: str,
    pt_row: Any,
    *,
    metric: str,
) -> float:
    """Extract a finite per-task raw value, solving infeasible penalties from the aggregate metric."""
    if not isinstance(pt_row, Mapping):
        raise AlgorithmLibraryError(f"per_task row for {tid!r} is missing measured_value")
    if "measured_value" in pt_row and pt_row["measured_value"] is not None:
        raw = pt_row["measured_value"]
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(float(raw)):
            return float(raw)
        raise AlgorithmLibraryError(f"per_task row for {tid!r} has non-finite measured_value {raw!r}")
    if not _is_infeasible_per_task_row(row, tid, pt_row):
        raise AlgorithmLibraryError(f"per_task row for {tid!r} is missing measured_value")
    for key in ("score", "value"):
        raw = pt_row.get(key)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(float(raw)):
            return float(raw)
    metrics_map = row.get("metrics")
    agg = metrics_map.get(metric) if isinstance(metrics_map, Mapping) and metric else None
    per_task = row.get("per_task")
    if (
        isinstance(agg, (int, float))
        and not isinstance(agg, bool)
        and math.isfinite(float(agg))
        and isinstance(per_task, Mapping)
        and per_task
    ):
        measured_vals: list[float] = []
        missing_count = 0
        for other_tid, other_row in per_task.items():
            if not isinstance(other_row, Mapping):
                raise AlgorithmLibraryError(f"per_task row for {other_tid!r} is missing measured_value")
            mv = other_row.get("measured_value")
            if isinstance(mv, (int, float)) and not isinstance(mv, bool) and math.isfinite(float(mv)):
                measured_vals.append(float(mv))
            elif _is_infeasible_per_task_row(row, str(other_tid), other_row):
                missing_count += 1
            else:
                raise AlgorithmLibraryError(f"per_task row for {other_tid!r} is missing measured_value")
        if missing_count > 0:
            total_n = len(measured_vals) + missing_count
            implied = (float(agg) * total_n - sum(measured_vals)) / missing_count
            if math.isfinite(implied):
                return float(implied)
    raise AlgorithmLibraryError(f"per_task row for {tid!r} is missing measured_value")


def normalize_objective_score(
    value: float,
    *,
    objective: str,
    score_transform: str | None = None,
) -> float:
    """Normalize a raw finite metric value to RSIHub's higher-is-better convention."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise AlgorithmLibraryError(f"metric score must be a finite number, got {value!r}")
    val = float(value)
    obj = str(objective or "").strip().lower()
    if obj not in OBJECTIVES:
        raise AlgorithmLibraryError(
            f"objective must be 'minimize' or 'maximize', got {objective!r}"
        )
    if obj == "maximize":
        if score_transform not in (None, "", "identity"):
            raise AlgorithmLibraryError(
                f"unsupported score_transform {score_transform!r} for maximize"
            )
        return val
    transform = str(score_transform or "negate").strip().lower()
    if transform not in SCORE_TRANSFORMS:
        raise AlgorithmLibraryError(
            f"score_transform for minimize must be one of {sorted(SCORE_TRANSFORMS)}, "
            f"got {score_transform!r}"
        )
    if transform == "negate":
        return -val
    if val < 0:
        raise AlgorithmLibraryError(
            f"score_transform='inverse_unit' requires non-negative value, got {val!r}"
        )
    return 1.0 / (1.0 + val)


def _validate_unbilled_level(levels: Any, level_name: str) -> str:
    """Strictly verify *level_name* exists and is unbilled (never 'gate' or 'sealed')."""
    name = str(level_name or "").strip()
    if not name:
        raise AlgorithmLibraryError("probe level name must be non-empty")
    if name.lower() in ("gate", "sealed"):
        raise AlgorithmLibraryError(
            f"refusing billed/sealed level {name!r} for unbilled probing"
        )
    if not isinstance(levels, Mapping):
        raise AlgorithmLibraryError(
            "run levels must be a mapping of level definitions so access.billed=False can be verified"
        )
    if name not in levels:
        raise AlgorithmLibraryError(
            f"probe level {name!r} is not declared in run levels ({sorted(levels)})"
        )
    lvl = levels[name]
    billed = getattr(getattr(lvl, "access", None), "billed", None)
    if billed is None and isinstance(lvl, Mapping):
        billed = (lvl.get("access") or {}).get("billed", lvl.get("billed"))
    if billed is None:
        billed = getattr(lvl, "billed", None)
    if billed is not False:
        raise AlgorithmLibraryError(
            f"probe level {name!r} is not unbilled (access.billed={billed!r}); "
            "refusing billed evaluation"
        )
    purpose = getattr(getattr(lvl, "openness", None), "purpose", None)
    if purpose is None and isinstance(lvl, Mapping):
        purpose = (lvl.get("openness") or {}).get("purpose")
    purpose_val = getattr(purpose, "value", purpose)
    purpose_str = str(purpose_val or "").strip().lower()
    if purpose_str.startswith("profilepurpose."):
        purpose_str = purpose_str.split(".", 1)[1]
    if purpose_str in {"sealed", "gate"}:
        raise AlgorithmLibraryError(
            f"probe level {name!r} has {purpose_str!r} purpose; refusing"
        )
    return name


def resolve_probe_levels(
    call: Mapping[str, Any],
    options: Mapping[str, Any],
) -> tuple[str, str | None]:
    """Resolve and validate unbilled (train_level, dev_level_or_none) before any evaluate() call."""
    levels = call.get("levels")
    if not levels:
        raise AlgorithmLibraryError("run declares no evaluation levels for unbilled probing")

    train_opt = str(options.get("train_level") or "").strip()
    dev_opt = str(options.get("dev_level") or "").strip()
    single_opt = str(options.get("probe_level") or options.get("level") or "").strip()

    if not isinstance(levels, Mapping):
        raise AlgorithmLibraryError(
            "run levels must be a mapping of level definitions so access.billed=False can be verified"
        )

    if train_opt or dev_opt:
        if not (train_opt and dev_opt):
            raise AlgorithmLibraryError(
                "train_level and dev_level must both be specified together"
            )
        validated_train = _validate_unbilled_level(levels, train_opt)
        validated_dev = _validate_unbilled_level(levels, dev_opt)
        if validated_train == validated_dev:
            raise AlgorithmLibraryError(
                f"train_level and dev_level must be distinct (both were {validated_train!r}); "
                "use probe_level with dev_fraction to split a single unbilled level"
            )
        return validated_train, validated_dev

    if single_opt:
        return _validate_unbilled_level(levels, single_opt), None

    for raw_name in levels:
        candidate = str(raw_name).strip()
        if candidate.lower() in ("gate", "sealed"):
            continue
        try:
            return _validate_unbilled_level(levels, candidate), None
        except AlgorithmLibraryError:
            continue
    raise AlgorithmLibraryError(
        "no unbilled invocation level is available for upstream RSIHub probing"
    )


def extract_genuine_probe_usage(
    row: Mapping[str, Any] | None,
    pt_row: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Read genuine usage only if explicitly reported on probe receipt; never fabricate."""
    for src in (pt_row, row):
        if isinstance(src, Mapping) and isinstance(src.get("usage"), Mapping):
            usage: dict[str, Any] = {}
            for k, v in src["usage"].items():
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                    usage[str(k)] = v
            return usage
    return {}


def extract_raw_metric(row: Mapping[str, Any] | None, metric: str) -> float | None:
    """Extract raw finite metric value from a probe row without fabrication."""
    if not isinstance(row, Mapping):
        return None
    metrics_map = row.get("metrics")
    if isinstance(metrics_map, Mapping) and metric in metrics_map:
        val = metrics_map[metric]
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            return float(val)
        raise AlgorithmLibraryError(
            f"probe metric {metric!r} must be a finite number, got {val!r}"
        )
    pt = row.get("per_task")
    if isinstance(pt, Mapping) and pt:
        vals: list[float] = []
        for tid, entry in pt.items():
            vals.append(resolve_per_task_raw_value(row, str(tid), entry, metric=metric))
        if vals:
            return sum(vals) / len(vals)
    return None


def extract_per_task_scores(
    row: Mapping[str, Any],
    *,
    objective: str,
    score_transform: str | None = None,
    expected_task_ids: tuple[str, ...] | None = None,
    metric: str = "",
) -> dict[str, float]:
    """Extract normalized per-task scores, solving infeasible rows from the aggregate metric."""
    per_task = row.get("per_task")
    if expected_task_ids:
        if not isinstance(per_task, Mapping):
            raise AlgorithmLibraryError(
                f"probe result is missing per_task rows for expected tasks {list(expected_task_ids)!r}"
            )
        scores: dict[str, float] = {}
        for tid in expected_task_ids:
            if tid not in per_task:
                raise AlgorithmLibraryError(
                    f"probe result is missing per_task row for task {tid!r}"
                )
            pt_row = per_task[tid]
            raw_val = resolve_per_task_raw_value(row, str(tid), pt_row, metric=metric)
            scores[tid] = normalize_objective_score(
                raw_val,
                objective=objective,
                score_transform=score_transform,
            )
        return scores

    if not isinstance(per_task, Mapping) or not per_task:
        return {}
    scores = {}
    for raw_tid, pt_row in sorted(per_task.items(), key=lambda kv: str(kv[0])):
        tid = str(raw_tid)
        raw_val = resolve_per_task_raw_value(row, tid, pt_row, metric=metric)
        scores[tid] = normalize_objective_score(
            raw_val,
            objective=objective,
            score_transform=score_transform,
        )
    return scores


class ProbeSession:
    """Shared memoized unbilled probe state for one upstream RSIHub recipe invocation."""

    def __init__(
        self,
        *,
        call: Mapping[str, Any],
        recipe_name: str,
        part: Any,
        source: Path,
        metric: str,
        objective: str,
        score_transform: str | None,
        train_level: str,
        dev_level: str | None,
        max_probe_evaluations: int,
    ) -> None:
        if (
            isinstance(max_probe_evaluations, bool)
            or not isinstance(max_probe_evaluations, int)
            or max_probe_evaluations < 1
        ):
            raise AlgorithmLibraryError("max_probe_evaluations must be a positive integer")
        self.call = call
        self.recipe_name = recipe_name
        self.part = part
        self.source = source
        self.metric = metric
        self.objective = objective
        self.score_transform = score_transform
        self.train_level = train_level
        self.dev_level = dev_level
        self.max_probe_evaluations = max_probe_evaluations
        self.probe_calls = 0
        self.cache: dict[tuple[str, str], dict[str, Any]] = {}
        self.observed_usage: dict[str, float] = {}

    def probe_snapshot(self, snapshot: PartSnapshot, *, level_name: str) -> dict[str, Any]:
        _validate_unbilled_level(self.call.get("levels"), level_name)
        key = (level_name, snapshot.id)
        if key in self.cache:
            return self.cache[key]
        if self.probe_calls >= self.max_probe_evaluations:
            raise AlgorithmLibraryError(
                f"probe evaluations reached max_probe_evaluations={self.max_probe_evaluations}"
            )
        self.probe_calls += 1
        staged_rel = write_snapshot_to_workspace(
            self.call,
            source=self.source,
            snapshot=snapshot,
            rel_name=f"rsihub-upstream-probe-{self.recipe_name}/{snapshot.id[:16]}",
        )
        probed = self.call["evaluate"](
            candidates=[staged_rel],
            level=level_name,
            changed_surface=self.part.role.value,
            rationale=f"RSIHub upstream ({self.recipe_name}) unbilled probe",
        )
        if not isinstance(probed, Mapping):
            raise AlgorithmLibraryError("evaluate() must return a mapping")
        if probed.get("billed") is True:
            raise AlgorithmLibraryError("evaluate() reported billed=True for a probe call")
        candidates = probed.get("candidates") or ()
        matched = None
        for row in candidates:
            if isinstance(row, Mapping) and str(row.get("path")) == staged_rel:
                matched = dict(row)
                break
        if (
            matched is None
            and len(candidates) == 1
            and isinstance(candidates[0], Mapping)
            and candidates[0].get("path") in (None, "")
        ):
            matched = dict(candidates[0])
        if matched is None:
            raise AlgorithmLibraryError(
                f"probe evaluate() returned no candidate row for {staged_rel!r}"
            )
        if matched.get("unmeasured"):
            raise AlgorithmLibraryError(
                f"probe candidate {staged_rel!r} returned unmeasured={matched.get('unmeasured')!r}"
            )
        raw_val = extract_raw_metric(matched, self.metric)
        if raw_val is None:
            raise AlgorithmLibraryError(
                f"probe result is missing metric {self.metric!r}"
            )
        # Validate finiteness and objective normalization immediately (fail closed).
        normalize_objective_score(
            raw_val,
            objective=self.objective,
            score_transform=self.score_transform,
        )
        usage = extract_genuine_probe_usage(matched)
        for k, v in usage.items():
            self.observed_usage[k] = self.observed_usage.get(k, 0) + v
        self.cache[key] = matched
        return matched


__all__ = [
    "OBJECTIVES",
    "ProbeSession",
    "SCORE_TRANSFORMS",
    "extract_genuine_probe_usage",
    "extract_per_task_scores",
    "extract_raw_metric",
    "resolve_per_task_raw_value",
    "normalize_objective_score",
    "resolve_probe_levels",
]
