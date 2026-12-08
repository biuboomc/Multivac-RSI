"""Execution engine for discovered upstream RSIHub recipe stage pipelines."""
from __future__ import annotations

import ast
from collections.abc import Mapping
import difflib
import math
from pathlib import Path
import random
import tempfile
from typing import Any

from multivac_rsi.algorithm_library import AlgorithmLibraryError
from multivac_rsi_algo_rsihub.eval_bridge import (
    ProbeSession,
    extract_per_task_scores,
    extract_raw_metric,
    normalize_objective_score,
)
from multivac_rsi_algo_rsihub.recipe_discovery import CANONICAL_STAGE_ORDER, UpstreamRecipeSpec
from multivac_rsi_algo_rsihub.snapshot_bridge import (
    PartSnapshot,
    compute_snapshot_diff,
    stage_snapshot_candidate,
)


def _recipe_requires_per_task(recipe: UpstreamRecipeSpec) -> bool:
    select_op = recipe.stage_operators.get("select", "")
    validate_op = recipe.stage_operators.get("validate", "")
    return select_op == "pareto" or validate_op == "minibatch_improvement"


def _pareto_select(valid_parents: list[dict[str, Any]], rng: random.Random) -> dict[str, Any]:
    by_cand: dict[str, dict[str, float]] = {}
    for row in valid_parents:
        gid = str(row["genid"])
        ts = row.get("task_scores")
        if isinstance(ts, Mapping):
            by_cand[gid] = {str(k): float(v) for k, v in ts.items()}
        else:
            by_cand[gid] = {}
    task_ids = sorted({tid for scores in by_cand.values() for tid in scores})
    fronts: dict[str, set[str]] = {}
    for tid in task_ids:
        obs = {gid: scores[tid] for gid, scores in by_cand.items() if tid in scores}
        if obs:
            best = max(obs.values())
            fronts[tid] = {gid for gid, score in obs.items() if score == best}
    if not fronts:
        return max(valid_parents, key=lambda r: float(r["norm_score"]))

    agg = {str(row["genid"]): float(row["norm_score"]) for row in valid_parents}
    candidates = sorted(
        {cand for front in fronts.values() for cand in front},
        key=lambda c: (agg.get(c, float("-inf")), c),
    )
    dominated: set[str] = set()
    changed = True
    while changed:
        changed = False
        for cand in candidates:
            if cand in dominated:
                continue
            survivors = set(candidates) - dominated - {cand}
            containing = [f for f in fronts.values() if cand in f]
            if containing and all(f & survivors for f in containing):
                dominated.add(cand)
                changed = True
                break
    weights: dict[str, int] = {}
    for front in fronts.values():
        for cand in front - dominated:
            weights[cand] = weights.get(cand, 0) + 1
    if not weights:
        return max(valid_parents, key=lambda r: float(r["norm_score"]))
    ids = sorted(weights)
    chosen_id = rng.choices(ids, weights=[weights[i] for i in ids], k=1)[0]
    by_id = {str(r["genid"]): r for r in valid_parents}
    return by_id[chosen_id]


def _score_child_prop_select(
    valid_parents: list[dict[str, Any]],
    archive: list[dict[str, Any]],
    rng: random.Random,
) -> dict[str, Any]:
    child_counts: dict[str, int] = {str(r["genid"]): 0 for r in valid_parents}
    for row in archive:
        parent = row.get("parent")
        if parent is not None and str(parent) in child_counts:
            child_counts[str(parent)] += 1
    scores = [float(r["norm_score"]) for r in valid_parents]
    top = sorted(scores, reverse=True)[:3]
    midpoint = sum(top) / len(top)
    weights: list[float] = []
    for row in valid_parents:
        gid = str(row["genid"])
        score = float(row["norm_score"])
        exponent = max(-60.0, min(60.0, -10.0 * (score - midpoint)))
        score_w = 1.0 / (1.0 + math.exp(exponent))
        child_pen = math.exp(-((child_counts[gid] / 8.0) ** 3))
        weights.append(score_w * child_pen)
    if sum(weights) <= 0.0:
        weights = [1.0] * len(valid_parents)
    return rng.choices(valid_parents, weights=weights, k=1)[0]


def _select_parent(
    recipe: UpstreamRecipeSpec,
    archive: list[dict[str, Any]],
    *,
    stage_override: Mapping[str, Any],
) -> tuple[dict[str, Any], str]:
    select_op = recipe.stage_operators.get("select", "greedy")
    cfg = {**dict(recipe.stage_configs.get("select") or {}), **dict(stage_override)}
    seed_raw = cfg.get("seed", 0)
    seed = int(seed_raw) if isinstance(seed_raw, int) and not isinstance(seed_raw, bool) else 0
    rng = random.Random(seed + len(archive))
    valid_parents = [row for row in archive if row.get("valid_parent")]
    if not valid_parents:
        raise AlgorithmLibraryError("no valid parent in upstream RSIHub archive")

    if select_op == "pareto":
        return _pareto_select(valid_parents, rng), select_op
    if select_op == "score_child_prop":
        return _score_child_prop_select(valid_parents, archive, rng), select_op
    if select_op in ("ahe_latest", "newest"):
        return valid_parents[-1], select_op
    if select_op == "random":
        return rng.choice(valid_parents), select_op
    if select_op == "score_weighted":
        min_s = min(float(r["norm_score"]) for r in valid_parents)
        weights = [max(1e-6, float(r["norm_score"]) - min_s + 1.0) for r in valid_parents]
        return rng.choices(valid_parents, weights=weights, k=1)[0], select_op
    return max(valid_parents, key=lambda r: float(r["norm_score"])), select_op


def _build_analysis_summary(
    *,
    recipe: UpstreamRecipeSpec,
    parent_row: Mapping[str, Any],
    train_task_scores: Mapping[str, float],
    metric: str,
    objective: str,
    reflections: list[str],
    stage_override: Mapping[str, Any],
) -> str:
    cfg = {**dict(recipe.stage_configs.get("analyze") or {}), **dict(stage_override)}
    max_chars_raw = cfg.get("max_chars", 4000)
    max_chars = (
        int(max_chars_raw)
        if isinstance(max_chars_raw, int) and not isinstance(max_chars_raw, bool) and max_chars_raw > 0
        else 4000
    )
    lines = [
        f"Recipe: {recipe.name}",
        f"Parent generation: {parent_row.get('genid')} (raw {metric}={parent_row.get('raw_score')}, "
        f"objective={objective})",
    ]
    if train_task_scores:
        ordered = sorted(train_task_scores.items(), key=lambda kv: (kv[1], kv[0]))
        worst = ordered[:5]
        best = ordered[-3:]
        lines.append("Lowest-scoring train tasks: " + ", ".join(f"{k}={v:.4f}" for k, v in worst))
        lines.append("Highest-scoring train tasks: " + ", ".join(f"{k}={v:.4f}" for k, v in best))
    if reflections:
        lines.append("Prior reflection: " + reflections[-1])
    text = "\n".join(lines)
    return text[:max_chars]


def _check_novelty(
    *,
    recipe: UpstreamRecipeSpec,
    diff_text: str,
    archive: list[dict[str, Any]],
    stage_override: Mapping[str, Any],
) -> dict[str, Any]:
    op = recipe.stage_operators.get("novelty", "accept_all")
    cfg = {**dict(recipe.stage_configs.get("novelty") or {}), **dict(stage_override)}
    if op == "accept_all":
        return {"operator": op, "novelty": 1.0, "accept": True}
    threshold_raw = cfg.get("threshold", 0.98)
    if (
        isinstance(threshold_raw, bool)
        or not isinstance(threshold_raw, (int, float))
        or not math.isfinite(float(threshold_raw))
        or not (0.0 <= float(threshold_raw) <= 1.0)
    ):
        raise AlgorithmLibraryError(f"novelty.threshold must be in [0, 1], got {threshold_raw!r}")
    threshold = float(threshold_raw)
    history_k_raw = cfg.get("history_k", 8)
    history_k = (
        int(history_k_raw)
        if isinstance(history_k_raw, int) and not isinstance(history_k_raw, bool) and history_k_raw >= 1
        else 8
    )
    if not diff_text.strip():
        return {"operator": op, "novelty": 0.0, "accept": False}
    prior_diffs = [
        str(row.get("diff") or "")
        for row in archive
        if row.get("valid_parent") and str(row.get("diff") or "").strip()
    ][-history_k:]
    max_sim = 0.0
    for past in prior_diffs:
        sim = difflib.SequenceMatcher(None, diff_text, past).ratio()
        if sim > max_sim:
            max_sim = sim
    novelty = 1.0 - max_sim
    return {
        "operator": op,
        "novelty": round(novelty, 6),
        "accept": max_sim < threshold,
    }


def _check_python_syntax(parent: PartSnapshot, candidate: PartSnapshot) -> tuple[bool, str]:
    for rel, entry in sorted(candidate.files.items()):
        if not rel.endswith(".py"):
            continue
        old = parent.files.get(rel)
        if old is not None and old.content == entry.content:
            continue
        try:
            ast.parse(entry.content.decode("utf-8"), filename=rel)
        except (SyntaxError, UnicodeDecodeError) as exc:
            return False, f"syntax error in {rel}: {exc}"
    return True, "ok"


def _run_validate(
    *,
    recipe: UpstreamRecipeSpec,
    parent_snapshot: PartSnapshot,
    candidate_snapshot: PartSnapshot,
    diff_text: str,
    session: ProbeSession,
    parent_train_norm: float,
    parent_train_task_scores: Mapping[str, float],
    expected_train_ids: tuple[str, ...],
    stage_override: Mapping[str, Any],
) -> dict[str, Any]:
    op = recipe.stage_operators["validate"]
    cfg = {**dict(recipe.stage_configs.get("validate") or {}), **dict(stage_override)}
    if not diff_text.strip():
        return {"operator": op, "accept": False, "reason": "no changes produced"}

    syntax_ok, syntax_reason = _check_python_syntax(parent_snapshot, candidate_snapshot)
    if not syntax_ok:
        return {"operator": op, "accept": False, "reason": syntax_reason}

    cand_train_row = session.probe_snapshot(candidate_snapshot, level_name=session.train_level)
    cand_train_raw = extract_raw_metric(cand_train_row, session.metric)
    assert cand_train_raw is not None
    cand_train_norm = normalize_objective_score(
        cand_train_raw,
        objective=session.objective,
        score_transform=session.score_transform,
    )
    cand_train_tasks = extract_per_task_scores(
        cand_train_row,
        objective=session.objective,
        score_transform=session.score_transform,
        expected_task_ids=expected_train_ids if expected_train_ids else None,
        metric=session.metric,
    )

    if op == "minibatch_improvement":
        criterion = str(cfg.get("criterion") or "strict").strip().lower()
        if criterion not in ("strict", "non_decreasing"):
            raise AlgorithmLibraryError(
                f"validate.criterion must be 'strict' or 'non_decreasing', got {criterion!r}"
            )
        if parent_train_task_scores and cand_train_tasks:
            shared = sorted(set(parent_train_task_scores) & set(cand_train_tasks))
            if not shared:
                return {"operator": op, "accept": False, "reason": "no overlapping train tasks"}
            p_mean = sum(parent_train_task_scores[t] for t in shared) / len(shared)
            c_mean = sum(cand_train_tasks[t] for t in shared) / len(shared)
        else:
            p_mean = parent_train_norm
            c_mean = cand_train_norm
        ok = c_mean > p_mean if criterion == "strict" else c_mean >= p_mean
        return {
            "operator": op,
            "accept": ok,
            "reason": (
                f"minibatch {criterion} {'passed' if ok else 'failed'}: "
                f"{c_mean:.6f} vs parent {p_mean:.6f}"
            ),
        }

    return {"operator": op, "accept": True, "reason": f"{op} validation passed"}


def _evaluate_gate(
    *,
    recipe: UpstreamRecipeSpec,
    parent_compare_norm: float,
    cand_compare_norm: float,
    stage_override: Mapping[str, Any],
) -> dict[str, Any]:
    op = recipe.stage_operators.get("gate", "hillclimb")
    cfg = {**dict(recipe.stage_configs.get("gate") or {}), **dict(stage_override)}
    if op == "hillclimb":
        strict_raw = cfg.get("strict", False)
        if not isinstance(strict_raw, bool):
            raise AlgorithmLibraryError(f"gate.strict must be a boolean, got {strict_raw!r}")
        keep = cand_compare_norm > parent_compare_norm if strict_raw else cand_compare_norm >= parent_compare_norm
        cmp_sym = ">" if strict_raw else ">="
        return {
            "operator": op,
            "decision": "accept" if keep else "reject",
            "reason": f"normalized score {cand_compare_norm:.6f} {cmp_sym} parent {parent_compare_norm:.6f}",
        }
    return {
        "operator": op,
        "decision": "accept",
        "reason": f"{op} gate accepted valid measured candidate",
    }


def run_recipe_lap(
    *,
    call: Mapping[str, Any],
    recipe: UpstreamRecipeSpec,
    part: Any,
    source: Path,
    baseline_snapshot: PartSnapshot,
    target_file: str | None,
    session: ProbeSession,
    worker: Any,
    dev_fraction: float,
    recipe_config: Mapping[str, Any],
) -> dict[str, Any]:
    """Run one lap of a discovered upstream RSIHub recipe over platform bridges."""
    state = call.get("state")
    persisted = (
        dict(state.get("rsihub_upstream") or {})
        if isinstance(state, dict) and isinstance(state.get("rsihub_upstream"), Mapping)
        else {}
    )
    archive: list[dict[str, Any]] = [
        dict(row)
        for row in (persisted.get("archive") or [])
        if isinstance(row, Mapping)
    ]
    reflections: list[str] = [
        str(item) for item in (persisted.get("reflections") or []) if isinstance(item, str)
    ][-8:]

    requires_per_task = _recipe_requires_per_task(recipe)
    stages_executed: list[str] = []

    # 1. Rollout baseline on train_level (and dev_level when distinct)
    train_base_row = session.probe_snapshot(baseline_snapshot, level_name=session.train_level)
    train_base_raw = extract_raw_metric(train_base_row, session.metric)
    assert train_base_raw is not None
    train_base_norm = normalize_objective_score(
        train_base_raw,
        objective=session.objective,
        score_transform=session.score_transform,
    )
    train_base_tasks = extract_per_task_scores(
        train_base_row,
        objective=session.objective,
        score_transform=session.score_transform,
        metric=session.metric,
    )
    if requires_per_task and not train_base_tasks:
        raise AlgorithmLibraryError(
            f"recipe {recipe.name!r} requires per_task probe rows, "
            f"which level {session.train_level!r} did not provide"
        )
    expected_train_ids = tuple(sorted(train_base_tasks))

    compare_level = session.dev_level or session.train_level
    if session.dev_level is not None:
        dev_base_row = session.probe_snapshot(baseline_snapshot, level_name=session.dev_level)
        dev_base_raw = extract_raw_metric(dev_base_row, session.metric)
        assert dev_base_raw is not None
        dev_base_norm = normalize_objective_score(
            dev_base_raw,
            objective=session.objective,
            score_transform=session.score_transform,
        )
        dev_base_tasks = extract_per_task_scores(
            dev_base_row,
            objective=session.objective,
            score_transform=session.score_transform,
            metric=session.metric,
    )
        if requires_per_task and not dev_base_tasks:
            raise AlgorithmLibraryError(
                f"recipe {recipe.name!r} requires per_task probe rows, "
                f"which level {session.dev_level!r} did not provide"
            )
        expected_dev_ids = tuple(sorted(dev_base_tasks))
        compare_base_raw = dev_base_raw
        compare_base_norm = dev_base_norm
        compare_base_tasks = dev_base_tasks
    else:
        expected_dev_ids = ()
        compare_base_raw = train_base_raw
        compare_base_norm = train_base_norm
        compare_base_tasks = train_base_tasks

    # Seed genesis row in archive if baseline snapshot is not yet recorded
    if not any(str(row.get("snapshot_id")) == baseline_snapshot.id for row in archive):
        archive.append(
            {
                "genid": str(len(archive)),
                "parent": None,
                "snapshot_id": baseline_snapshot.id,
                "raw_score": compare_base_raw,
                "norm_score": compare_base_norm,
                "task_scores": dict(train_base_tasks),
                "diff": "",
                "valid_parent": True,
            }
        )

    def _stage_override(stage: str) -> Mapping[str, Any]:
        val = recipe_config.get(stage)
        return val if isinstance(val, Mapping) else {}

    # 2. Select
    selected_parent, select_op = _select_parent(
        recipe,
        archive,
        stage_override=_stage_override("select"),
    )
    stages_executed.append("select")
    stages_executed.append("rollout")

    # 3. Analyze (if declared)
    analysis_text = ""
    if "analyze" in recipe.stage_operators:
        analysis_text = _build_analysis_summary(
            recipe=recipe,
            parent_row=selected_parent,
            train_task_scores=train_base_tasks,
            metric=session.metric,
            objective=session.objective,
            reflections=reflections,
            stage_override=_stage_override("analyze"),
        )
        stages_executed.append("analyze")

    # 4. Mutate in an isolated temporary directory
    with tempfile.TemporaryDirectory(prefix=f"rsihub-upstream-{recipe.name}-") as tmp:
        work_dir = Path(tmp)
        baseline_snapshot.materialize(work_dir)
        mutate_op = recipe.stage_operators.get("mutate", "default")
        target_hint = f"Target file: {target_file}" if target_file else f"Target part: {part.name}"
        mutate_prompt_parts = [
            f"Upstream RSIHub recipe {recipe.name!r} (mutate operator: {mutate_op}).",
            f"Improve {target_hint} to {session.objective} metric {session.metric!r}.",
            f"Current baseline {session.metric}={compare_base_raw} (normalized={compare_base_norm}).",
        ]
        if analysis_text:
            mutate_prompt_parts.append(f"Analysis:\n{analysis_text}")
        worker_res = worker.edit(work_dir, "\n\n".join(mutate_prompt_parts))
        candidate_snapshot = baseline_snapshot.commit(
            work_dir,
            writable_predicate=baseline_snapshot.writable,
        )
    stages_executed.append("mutate")

    diff_text = compute_snapshot_diff(baseline_snapshot, candidate_snapshot)
    modified = dict(candidate_snapshot.files) != dict(baseline_snapshot.files)

    # 5. Novelty (if declared)
    novelty_info: dict[str, Any] | None = None
    novelty_ok = True
    if "novelty" in recipe.stage_operators:
        novelty_info = _check_novelty(
            recipe=recipe,
            diff_text=diff_text,
            archive=archive,
            stage_override=_stage_override("novelty"),
        )
        novelty_ok = bool(novelty_info["accept"])
        stages_executed.append("novelty")

    # 6. Validate (if declared)
    validate_info: dict[str, Any] | None = None
    validate_ok = True
    if "validate" in recipe.stage_operators:
        if not novelty_ok:
            validate_info = {
                "operator": recipe.stage_operators["validate"],
                "accept": False,
                "reason": "skipped after novelty rejection",
            }
            validate_ok = False
        else:
            validate_info = _run_validate(
                recipe=recipe,
                parent_snapshot=baseline_snapshot,
                candidate_snapshot=candidate_snapshot,
                diff_text=diff_text,
                session=session,
                parent_train_norm=train_base_norm,
                parent_train_task_scores=train_base_tasks,
                expected_train_ids=expected_train_ids,
                stage_override=_stage_override("validate"),
            )
            validate_ok = bool(validate_info["accept"])
        stages_executed.append("validate")

    # 7. Probe candidate on comparison split & evaluate recipe gate
    cand_compare_raw: float | None = None
    cand_compare_norm: float | None = None
    cand_train_tasks: dict[str, float] = {}
    beats_baseline: bool | None = None
    gate_info: dict[str, Any]

    if modified and novelty_ok and validate_ok:
        cand_compare_row = session.probe_snapshot(candidate_snapshot, level_name=compare_level)
        cand_compare_raw = extract_raw_metric(cand_compare_row, session.metric)
        assert cand_compare_raw is not None
        cand_compare_norm = normalize_objective_score(
            cand_compare_raw,
            objective=session.objective,
            score_transform=session.score_transform,
        )
        expected_cmp_ids = expected_dev_ids if session.dev_level is not None else expected_train_ids
        if expected_cmp_ids:
            extract_per_task_scores(
                cand_compare_row,
                objective=session.objective,
                score_transform=session.score_transform,
                expected_task_ids=expected_cmp_ids,
                metric=session.metric,
    )
        if session.dev_level is None:
            cand_train_tasks = extract_per_task_scores(
                cand_compare_row,
                objective=session.objective,
                score_transform=session.score_transform,
                expected_task_ids=expected_train_ids if expected_train_ids else None,
                metric=session.metric,
    )
        else:
            train_cached = session.cache.get((session.train_level, candidate_snapshot.id))
            if train_cached is not None:
                cand_train_tasks = extract_per_task_scores(
                    train_cached,
                    objective=session.objective,
                    score_transform=session.score_transform,
                    expected_task_ids=expected_train_ids if expected_train_ids else None,
                    metric=session.metric,
    )
        beats_baseline = cand_compare_norm > compare_base_norm
        gate_info = _evaluate_gate(
            recipe=recipe,
            parent_compare_norm=compare_base_norm,
            cand_compare_norm=cand_compare_norm,
            stage_override=_stage_override("gate"),
        )
    else:
        reason = (
            "no file changes produced"
            if not modified
            else (
                "rejected by novelty"
                if not novelty_ok
                else str((validate_info or {}).get("reason") or "rejected by validate")
            )
        )
        gate_info = {
            "operator": recipe.stage_operators.get("gate", "hillclimb"),
            "decision": "reject",
            "reason": reason,
        }
    stages_executed.append("gate")
    gate_accepted = gate_info["decision"] == "accept"

    # 8. Reflect (if declared)
    reflection_note: str | None = None
    if "reflect" in recipe.stage_operators:
        reflect_prompt = (
            f"Reflect concisely on RSIHub recipe {recipe.name!r}: "
            f"baseline={compare_base_raw}, candidate={cand_compare_raw}, "
            f"gate={gate_info['decision']} ({gate_info['reason']})."
        )
        reflect_res = worker.ask(reflect_prompt)
        reflection_note = reflect_res.output.strip()[:1000]
        if reflection_note:
            reflections.append(reflection_note)
            reflections = reflections[-8:]
        stages_executed.append("reflect")

    # 9. Stage winning candidate & record JSON-primitive archive state
    if modified and novelty_ok and validate_ok and gate_accepted:
        candidate_dict, is_repeat, cand_digest = stage_snapshot_candidate(
            call,
            part=part,
            source=source,
            baseline_snapshot=baseline_snapshot,
            winning_snapshot=candidate_snapshot,
            rel_name=f"rsihub-upstream-{recipe.name}-{candidate_snapshot.id[:12]}",
        )
    else:
        candidate_dict = None
        is_repeat = False
        cand_digest = candidate_snapshot.id

    if modified and cand_compare_raw is not None and cand_compare_norm is not None:
        archive.append(
            {
                "genid": str(len(archive)),
                "parent": str(selected_parent["genid"]),
                "snapshot_id": candidate_snapshot.id,
                "raw_score": cand_compare_raw,
                "norm_score": cand_compare_norm,
                "task_scores": dict(cand_train_tasks),
                "diff": diff_text[:8000],
                "valid_parent": bool(gate_accepted and novelty_ok and validate_ok),
            }
        )
    stages_executed.append("record")

    # Keep only canonical stage ordering metadata
    recipe_stage_map = {
        stage: recipe.stage_operators[stage]
        for stage in CANONICAL_STAGE_ORDER
        if stage in recipe.stage_operators
    }

    population = {
        "performed": True,
        "algorithm": recipe.name,
        "part": part.name,
        "part_role": part.role.value,
        "level": session.train_level,
        "dev_level": session.dev_level,
        "dev_fraction": float(dev_fraction),
        "model_calls": int(worker.model_calls),
        "worker_usage": dict(worker.total_usage),
        "selected_parent": str(selected_parent["genid"]),
        "select_operator": select_op,
        "baseline_snapshot_id": baseline_snapshot.id,
        "baseline_score": compare_base_raw,
        "archive_size": len(archive),
        "stages_executed": list(stages_executed),
        "recipe_operators": recipe_stage_map,
    }
    probes = {
        "performed": True,
        "level": session.train_level,
        "dev_level": session.dev_level,
        "metric": session.metric,
        "objective": session.objective,
        "probe_evaluations": int(session.probe_calls),
        "cached_snapshots": int(len(session.cache)),
        "probe_usage": dict(session.observed_usage),
    }
    selection = {
        "accepted": candidate_dict is not None,
        "repeats_earlier": bool(is_repeat),
        "snapshot_id": candidate_snapshot.id,
        "candidate_digest": cand_digest,
        "score": cand_compare_raw,
        "baseline_score": compare_base_raw,
        "metric": session.metric,
        "objective": session.objective,
        "beats_baseline": beats_baseline,
        "recipe_gate": dict(gate_info),
        "novelty": dict(novelty_info) if novelty_info is not None else None,
        "validation": dict(validate_info) if validate_info is not None else None,
        "worker_output": str(worker_res.output),
    }

    if isinstance(state, dict):
        state["rsihub_upstream"] = {
            "recipe": recipe.name,
            "baseline_snapshot_id": baseline_snapshot.id,
            "winning_snapshot_id": candidate_snapshot.id,
            "probe_evaluations": int(session.probe_calls),
            "model_calls": int(worker.model_calls),
            "candidate_digest": cand_digest,
            "stages_executed": list(stages_executed),
            "archive": archive[-32:],
            "reflections": reflections,
        }

    return {
        "population": population,
        "probes": probes,
        "candidate": candidate_dict,
        "selection": selection,
    }


__all__ = ["run_recipe_lap"]
