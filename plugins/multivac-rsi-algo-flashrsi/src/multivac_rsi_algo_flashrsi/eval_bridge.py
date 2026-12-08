"""Unbilled EvalBroker probe bridges for FlashRSI Target Agent and Benchmark."""
from __future__ import annotations

import ast
from collections.abc import Mapping
import importlib
import inspect
import textwrap
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any

from multivac_rsi.algorithm_library import AlgorithmLibraryError
from multivac_rsi_algo_flashrsi.snapshot_bridge import write_snapshot_to_workspace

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
    """Normalize a raw finite metric value to FlashRSI's maximize convention."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise AlgorithmLibraryError(f"metric score must be a finite number, got {value!r}")
    val = float(value)
    obj = str(objective or "").strip().lower()
    if obj not in OBJECTIVES:
        raise AlgorithmLibraryError(f"objective must be 'minimize' or 'maximize', got {objective!r}")
    if obj == "maximize":
        if score_transform not in (None, "", "identity"):
            raise AlgorithmLibraryError(f"unsupported score_transform {score_transform!r} for maximize")
        return val
    transform = str(score_transform or "negate").strip().lower()
    if transform not in SCORE_TRANSFORMS:
        raise AlgorithmLibraryError(
            f"score_transform for minimize must be one of {sorted(SCORE_TRANSFORMS)}, got {score_transform!r}"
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
        raise AlgorithmLibraryError(f"refusing billed/sealed level {name!r} for unbilled probing")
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
            f"probe level {name!r} is not unbilled (access.billed={billed!r}); refusing billed evaluation"
        )
    purpose = getattr(getattr(lvl, "openness", None), "purpose", None)
    if purpose is None and isinstance(lvl, Mapping):
        purpose = (lvl.get("openness") or {}).get("purpose")
    purpose_val = getattr(purpose, "value", purpose)
    purpose_str = str(purpose_val or "").strip().lower()
    if purpose_str.startswith("profilepurpose."):
        purpose_str = purpose_str.split(".", 1)[1]
    if purpose_str in {"sealed", "gate"}:
        raise AlgorithmLibraryError(f"probe level {name!r} has {purpose_str!r} purpose; refusing")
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
            raise AlgorithmLibraryError("train_level and dev_level must both be specified together")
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

    pairs = list(levels.items())
    for raw_name, _obj in pairs:
        candidate = str(raw_name).strip()
        if candidate.lower() in ("gate", "sealed"):
            continue
        try:
            return _validate_unbilled_level(levels, candidate), None
        except AlgorithmLibraryError:
            continue
    raise AlgorithmLibraryError(
        "no unbilled invocation level is available for upstream FlashRSI probing"
    )


def _inspect_algo_requirements(algo_cls: type[Any]) -> dict[str, bool]:
    """Dynamically infer whether *algo_cls* uses train, dev, and/or per_task without hardcoding names."""
    reqs = {
        "needs_train": bool(getattr(algo_cls, "requires_train", False)),
        "needs_dev": bool(getattr(algo_cls, "requires_dev", False)),
        "needs_per_task": bool(getattr(algo_cls, "requires_per_task", False)),
    }
    sources: list[str] = []
    for base in algo_cls.__mro__:
        if base is object or getattr(base, "__module__", "") == "flashrsi.core.algorithm":
            continue
        try:
            sources.append(inspect.getsource(base))
        except (OSError, TypeError):
            pass
        for val in vars(base).values():
            fn = val
            if isinstance(val, (staticmethod, classmethod)):
                fn = val.__func__
            elif isinstance(val, property):
                fn = val.fget
            if inspect.isfunction(fn):
                try:
                    sources.append(inspect.getsource(fn))
                except (OSError, TypeError):
                    continue
    for src in sources:
        try:
            tree = ast.parse(textwrap.dedent(src))
        except (IndentationError, SyntaxError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                if node.attr == "per_task":
                    reqs["needs_per_task"] = True
                elif node.attr == "train":
                    reqs["needs_train"] = True
                elif node.attr == "dev":
                    reqs["needs_dev"] = True
    return reqs


def _extract_genuine_probe_usage(row: Mapping[str, Any], pt_row: Mapping[str, Any] | None) -> dict[str, Any]:
    """Read genuine usage only if explicitly reported on probe receipt; never fabricate."""
    for src in (pt_row, row):
        if isinstance(src, Mapping) and isinstance(src.get("usage"), Mapping):
            return dict(src["usage"])
    return {}


class ProbeSession:
    """Shared memoized unbilled probe state for one upstream evolve() invocation."""

    def __init__(
        self,
        *,
        call: Mapping[str, Any],
        algo_name: str,
        part: Any,
        source: Path,
        metric: str,
        objective: str,
        score_transform: str | None,
        train_level: str,
        dev_level: str | None,
        max_probe_evaluations: int,
    ) -> None:
        if isinstance(max_probe_evaluations, bool) or not isinstance(max_probe_evaluations, int) or max_probe_evaluations < 1:
            raise AlgorithmLibraryError("max_probe_evaluations must be a positive integer")
        self.call = call
        self.algo_name = algo_name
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

    def probe_snapshot(self, snapshot: Any, *, level_name: str) -> dict[str, Any]:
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
            rel_name=f"flashrsi-upstream-probe-{self.algo_name}/{snapshot.id[:16]}",
        )
        probed = self.call["evaluate"](
            candidates=[staged_rel],
            level=level_name,
            changed_surface=self.part.role.value,
            rationale=f"FlashRSI upstream ({self.algo_name}) unbilled probe",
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
        self.cache[key] = matched
        return matched


def make_platform_target_and_benchmark(
    *,
    session: ProbeSession,
    baseline_snapshot: Any,
    instruction_file: str | None,
    algo_cls: type[Any],
    dev_fraction: float,
):
    """Dynamically construct PlatformTargetAgent and PlatformEvalBenchmark."""
    agent_mod = importlib.import_module("flashrsi.core.agent")
    bench_mod = importlib.import_module("flashrsi.core.benchmark")
    traj_mod = importlib.import_module("flashrsi.core.trajectory")
    Agent = agent_mod.Agent
    Benchmark = bench_mod.Benchmark
    Task = bench_mod.Task
    Trajectory = traj_mod.Trajectory

    if (
        isinstance(dev_fraction, bool)
        or not isinstance(dev_fraction, (int, float))
        or not math.isfinite(float(dev_fraction))
        or not (0.0 < float(dev_fraction) < 1.0)
    ):
        raise AlgorithmLibraryError(f"dev_fraction must be in (0.0, 1.0), got {dev_fraction!r}")

    class PlatformTargetAgent(Agent):
        name = "platform-target"
        description = "Platform EvalBroker probe target bridge."

        def __init__(self) -> None:
            super().__init__({})
            self.instruction_file = instruction_file
            self._snapshot = baseline_snapshot

        async def _run(self, prompt: str, working_dir: Path | None = None):
            raise AlgorithmLibraryError("PlatformTargetAgent executes via rollout() probes only")

        async def rollout(self, tasks, *, snapshot=None):
            tasks_tuple = tuple(tasks)
            baseline = self._snapshot
            selected = baseline if snapshot is None else snapshot
            validate_fn = getattr(self, "_validate_snapshot", None)
            if callable(validate_fn):
                validate_fn(selected, baseline=baseline)
            elif hasattr(baseline, "_validate_candidate"):
                baseline._validate_candidate(selected)
            trajectories = []
            for task in tasks_tuple:
                level_name = str(task.metadata.get("level") or session.train_level)
                row = session.probe_snapshot(selected, level_name=level_name)
                per_task = row.get("per_task")
                raw_tid = task.metadata.get("raw_task_id")
                pt_row = None
                if raw_tid is not None:
                    if not isinstance(per_task, Mapping) or raw_tid not in per_task:
                        raise AlgorithmLibraryError(
                            f"probe result is missing per_task row for task {raw_tid!r}"
                        )
                    pt_row = per_task[raw_tid]
                    raw_val = resolve_per_task_raw_value(
                        row,
                        str(raw_tid),
                        pt_row,
                        metric=session.metric,
                    )
                else:
                    metrics_map = row.get("metrics") or {}
                    if session.metric not in metrics_map:
                        raise AlgorithmLibraryError(
                            f"probe result is missing metric {session.metric!r}"
                        )
                    raw_val = metrics_map[session.metric]
                norm_score = normalize_objective_score(
                    raw_val,
                    objective=session.objective,
                    score_transform=session.score_transform,
                )
                extra_metrics = {
                    str(k): float(v)
                    for k, v in (row.get("metrics") or {}).items()
                    if str(k) != session.metric
                    and not isinstance(v, bool)
                    and isinstance(v, (int, float))
                    and math.isfinite(v)
                }
                extra_metrics[session.metric] = norm_score
                usage = _extract_genuine_probe_usage(row, pt_row)
                trajectories.append(
                    Trajectory(
                        task=task,
                        status="finished",
                        output="",
                        metrics=extra_metrics,
                        usage=usage,
                    )
                )
            return tuple(trajectories)

    class PlatformEvalBenchmark(Benchmark):
        name = "platform-eval"
        description = "Unbilled EvalBroker probe benchmark."
        metadata = MappingProxyType({})
        primary_metric = session.metric

        def load(self):
            algo_reqs = _inspect_algo_requirements(algo_cls)
            train_row = session.probe_snapshot(baseline_snapshot, level_name=session.train_level)

            if session.dev_level is not None:
                dev_row = session.probe_snapshot(baseline_snapshot, level_name=session.dev_level)
                train_pt = train_row.get("per_task")
                dev_pt = dev_row.get("per_task")
                if algo_reqs["needs_per_task"]:
                    if not isinstance(train_pt, Mapping) or not train_pt:
                        raise AlgorithmLibraryError(
                            f"algorithm {session.algo_name!r} requires per_task feedback, "
                            f"which level {session.train_level!r} did not provide"
                        )
                    if not isinstance(dev_pt, Mapping) or not dev_pt:
                        raise AlgorithmLibraryError(
                            f"algorithm {session.algo_name!r} requires per_task feedback, "
                            f"which level {session.dev_level!r} did not provide"
                        )
                if isinstance(train_pt, Mapping) and train_pt:
                    train_tasks = tuple(
                        Task(
                            task_id=f"{session.train_level}:{tid}",
                            question=f"Evaluate task {tid}",
                            metadata={"split": "train", "raw_task_id": tid, "level": session.train_level},
                        )
                        for tid in sorted(train_pt)
                    )
                else:
                    train_tasks = (
                        Task(
                            task_id=f"{session.train_level}:aggregate",
                            question=f"Evaluate aggregate {session.metric}",
                            metadata={"split": "train", "level": session.train_level},
                        ),
                    )
                if isinstance(dev_pt, Mapping) and dev_pt:
                    dev_tasks = tuple(
                        Task(
                            task_id=f"{session.dev_level}:{tid}",
                            question=f"Evaluate task {tid}",
                            metadata={"split": "dev", "raw_task_id": tid, "level": session.dev_level},
                        )
                        for tid in sorted(dev_pt)
                    )
                else:
                    dev_tasks = (
                        Task(
                            task_id=f"{session.dev_level}:aggregate",
                            question=f"Evaluate aggregate {session.metric}",
                            metadata={"split": "dev", "level": session.dev_level},
                        ),
                    )
            else:
                per_task = train_row.get("per_task")
                if isinstance(per_task, Mapping) and len(per_task) >= 2:
                    ids = sorted(str(k) for k in per_task)
                    if float(dev_fraction) > 0.0:
                        n_dev = max(1, min(len(ids) - 1, round(len(ids) * float(dev_fraction))))
                        train_ids = ids[:-n_dev]
                        dev_ids = ids[-n_dev:]
                    else:
                        train_ids = ids
                        dev_ids = []
                    train_tasks = tuple(
                        Task(
                            task_id=tid,
                            question=f"Evaluate task {tid}",
                            metadata={"split": "train", "raw_task_id": tid, "level": session.train_level},
                        )
                        for tid in train_ids
                    )
                    dev_tasks = tuple(
                        Task(
                            task_id=tid,
                            question=f"Evaluate task {tid}",
                            metadata={"split": "dev", "raw_task_id": tid, "level": session.train_level},
                        )
                        for tid in dev_ids
                    )
                else:
                    has_per_task = isinstance(per_task, Mapping) and len(per_task) == 1
                    if algo_reqs["needs_per_task"] and not has_per_task:
                        raise AlgorithmLibraryError(
                            f"algorithm {session.algo_name!r} requires per_task (ScoreGranularity.PER_TASK) "
                            f"probe rows, which level {session.train_level!r} did not provide"
                        )
                    if algo_reqs["needs_train"] and algo_reqs["needs_dev"]:
                        raise AlgorithmLibraryError(
                            f"algorithm {session.algo_name!r} requires disjoint train and dev splits; "
                            f"provide separate train_level/dev_level or a per_task probe with >= 2 tasks"
                        )
                    if has_per_task:
                        only_id = next(iter(per_task))
                        agg_task = Task(
                            task_id=str(only_id),
                            question=f"Evaluate task {only_id}",
                            metadata={"split": "single", "raw_task_id": only_id, "level": session.train_level},
                        )
                    else:
                        agg_task = Task(
                            task_id=f"{session.train_level}:aggregate",
                            question=f"Evaluate aggregate {session.metric}",
                            metadata={"split": "single", "level": session.train_level},
                        )
                    if algo_reqs["needs_dev"] and not algo_reqs["needs_train"]:
                        train_tasks, dev_tasks = (), (agg_task,)
                    else:
                        train_tasks, dev_tasks = (agg_task,), ()

            self._splits = {"train": train_tasks, "dev": dev_tasks, "test": ()}
            return self._splits

        def grade(self, trajs):
            out = tuple(trajs)
            for item in out:
                if self.primary_metric not in item.metrics:
                    raise AlgorithmLibraryError(
                        f"graded trajectory missing primary_metric {self.primary_metric!r}"
                    )
            return out

    return PlatformTargetAgent(), PlatformEvalBenchmark()
