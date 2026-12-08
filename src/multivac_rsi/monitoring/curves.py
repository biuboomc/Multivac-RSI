"""Attempt scores against the tokens a run, or a whole layer stack, spent before each submission.

Reads the base run's evaluation submissions (``gate_audit.jsonl``), completed
scores (``monitor_trajectory.jsonl``) and every run's ``ledger.jsonl`` under the
given directory, so a layer stack's upper-layer tokens count as well. Works on
a run that is still going. ``scripts/attempt_curves.py`` prints :func:`curves`;
the Monitor draws :func:`step_chart`.
"""
from __future__ import annotations

import bisect
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re

# Weight tasks submit through train.evaluate, solver tasks through eval.submit_attempt.
SUBMIT_OPS = {"train.evaluate", "eval.submit", "eval.submit_attempt"}
# Large folders that never hold a run of the stack.
SKIP = {
    "workspace", "agent_stage", "heval", "harness", "transfer_temp", "artifacts", "control",
    "scratch", "agent_process", "evaluator_host", "loop", "final_evaluation", "probe_evaluation",
    "snapshots", ".rsi", ".git", "__pycache__",
}
COLUMNS = ("index", "attempt_id", "kind", "submitted_at", "completed_at", "hours", "score", "selected",
           "base_tokens", "stack_tokens", "stack_gpu_s")
_ATTEMPT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def _ts(value) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()


def _iso(moment: float) -> str:
    return datetime.fromtimestamp(moment, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _finite(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _dict(value) -> dict:
    return value if isinstance(value, dict) else {}


def _has_charged(raw: bytes) -> bool:
    if b"\\u" in raw:
        return True
    if b"charged" not in raw:
        return False
    if raw.count(b"charged") == 1 and (b'"charged": false' in raw or b'"charged":false' in raw):
        return False
    return True


def _has_trajectory_event(raw: bytes) -> bool:
    return b"submit" in raw or b"reference_completed" in raw or b"\\u" in raw


def _has_submit_op(raw: bytes) -> bool:
    return b"train.evaluate" in raw or b"eval.submit" in raw or b"\\u" in raw


def _jsonl(path: Path, *, byte_filter=None):
    # Run records are never links; a linked one could point outside the run.
    if path.is_symlink():
        return
    try:
        with open(path, "rb") as stream:
            for raw in stream:
                if byte_filter is not None and not byte_filter(raw):
                    continue
                try:
                    record = json.loads(raw.decode("utf-8", "replace"))
                except ValueError:
                    continue
                if isinstance(record, dict):
                    yield record
    except OSError:
        return


def _json(path: Path) -> dict:
    try:
        return {} if path.is_symlink() else _dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return {}


def runs_under(root: Path) -> list[Path]:
    """Every run directory (one with a ledger) under ``root``; unreadable folders are skipped."""
    found = []
    for folder, dirs, files in os.walk(root, onerror=lambda error: None):
        if "ledger.jsonl" in files:
            found.append(Path(folder))
            # Inside a run directory, nested child runs live only under children/.
            dirs[:] = [name for name in dirs if name == "children"]
        else:
            dirs[:] = [name for name in dirs if name not in SKIP and not name.startswith("rsi-")]
    return found


def _covered_child_refs(run: Path, run_set: set[Path]) -> set[str]:
    """Child ledger refs whose own run directories are already counted in ``run_set``."""
    children_dir = run / "children"
    return {
        f"child:{candidate.parent.name}"
        for candidate in run_set
        if candidate.name == "run" and candidate.parent.parent == children_dir
    }


def _usage(run: Path, *, skip_child_refs: set[str] | frozenset[str] = frozenset()):
    """Times of a run's charged ledger entries with cumulative tokens and GPU seconds.

    ``skip_child_refs`` excludes ``kind == "child_run"`` rollup rows for child
    runs whose own ``ledger.jsonl`` is already included in the stack walk,
    preventing double/triple counting when a finished or forked multi-layer
    stack settles its child totals onto parent ledgers.
    """
    rows = sorted(
        (_ts(e["ts"]), int(e.get("tokens") or 0), float(e.get("gpu_s") or 0))
        for e in _jsonl(run / "ledger.jsonl", byte_filter=_has_charged)
        if e.get("charged")
        and "ts" in e
        and not (
            skip_child_refs
            and e.get("kind") == "child_run"
            and str(e.get("ref") or "").split(":ep:", 1)[0] in skip_child_refs
        )
    )
    times, tokens, gpu, total_tokens, total_gpu = [], [], [], 0, 0.0
    for moment, used, gpu_s in rows:
        total_tokens += used
        total_gpu += gpu_s
        times.append(moment)
        tokens.append(total_tokens)
        gpu.append(total_gpu)
    return times, tokens, gpu


def _at(usage, moment: float) -> tuple[int, float]:
    times, tokens, gpu = usage
    i = bisect.bisect_right(times, moment)
    return (tokens[i - 1], gpu[i - 1]) if i else (0, 0.0)


def _stack_tokens(usage: dict, moment: float) -> int:
    return sum(_at(u, moment)[0] for u in usage.values())


def _bases(runs: list[Path]) -> list[Path]:
    return [run for run in runs if any(e.get("event") in {"submit", "reference_completed"}
                                       for e in _jsonl(run / "monitor_trajectory.jsonl", byte_filter=_has_trajectory_event))]


def _primary(base: Path, state: dict) -> tuple[str | None, str | None]:
    """The base run's primary metric and the direction its task spec declares for it."""
    extra = _dict(_json(base / "task_spec.json").get("extra"))
    evaluation = _dict(_dict(extra.get("run_intent")).get("evaluation"))
    goals = _dict(extra.get("evaluation_goals"))
    primary = (_dict(state.get("last_result")).get("primary_metric")
               or _dict(evaluation.get("baseline")).get("metric") or _dict(goals.get("baseline")).get("metric"))
    declared = [m for m in evaluation.get("metrics") or [] if isinstance(m, dict)]
    declared += [m for target in goals.get("targets") or [] if isinstance(target, dict)
                 for m in target.get("metrics") or [] if isinstance(m, dict)]
    direction = next((m["direction"] for m in declared
                      if m.get("id") == primary and m.get("direction") in {"maximize", "minimize"}), None)
    return primary, direction


def _compared_reference(base: Path) -> str | None:
    """The reference candidates are compared with: the evaluation's ``baseline.reference_id``."""
    evaluation = _dict(_dict(_dict(_json(base / "task_spec.json").get("extra")).get("run_intent")).get("evaluation"))
    compared = _dict(evaluation.get("baseline")).get("reference_id")
    return compared if isinstance(compared, str) and compared else None


def _rows(runs: list[Path], base: Path, usage: dict, state: dict, primary: str | None) -> list[dict]:
    start = min((u[0][0] for u in usage.values() if u[0]), default=None)
    submitted = {e["attempt_id"]: _ts(e["ts"]) for e in _jsonl(base / "gate_audit.jsonl", byte_filter=_has_submit_op)
                 if e.get("op") in SUBMIT_OPS and e.get("ok") and e.get("attempt_id")}
    compared = _compared_reference(base)
    points, seen = [], set()
    for event in _jsonl(base / "monitor_trajectory.jsonl", byte_filter=_has_trajectory_event):
        aid = event.get("attempt_id")
        if aid in seen or not event.get("ok"):
            continue
        if event.get("event") == "reference_completed":
            if compared is not None and event.get("reference_id") not in (None, compared):
                # A further declared reference (a no-harness control arm) is measured as
                # itself. It is not where the curve starts: whichever reference finished
                # first would otherwise become what every candidate's gain is read against.
                continue
            metrics = event.get("metrics") or {}
            score = metrics.get(primary) if primary else (next(iter(metrics.values())) if len(metrics) == 1 else None)
            # The reference measures the starting model: no research went into it.
            kind, at = "reference", start
        elif event.get("event") == "submit" and event.get("aggregate") is not None:
            score, kind, at = event["aggregate"], "candidate", submitted.get(aid)
        else:
            continue
        if score is None:
            continue
        seen.add(aid)
        done = _ts(event["ts"])
        at = done if at is None else at
        points.append({"attempt_id": aid, "kind": kind, "submitted": at, "completed": done, "score": score})
    points.sort(key=lambda p: (p["kind"] != "reference", p["submitted"]))
    rows, index = [], 0
    for point in points:
        index += point["kind"] == "candidate"
        stack = [_at(u, point["submitted"]) for u in usage.values()]
        rows.append({"index": index if point["kind"] == "candidate" else 0, "attempt_id": point["attempt_id"],
                     "kind": point["kind"], "submitted_at": _iso(point["submitted"]),
                     "completed_at": _iso(point["completed"]),
                     "hours": round((point["submitted"] - start) / 3600, 3) if start else None,
                     "score": point["score"], "selected": point["attempt_id"] == state.get("selected_attempt_id"),
                     "base_tokens": _at(usage[base], point["submitted"])[0],
                     "stack_tokens": sum(tokens for tokens, _ in stack),
                     "stack_gpu_s": round(sum(gpu for _, gpu in stack), 1)})
    return rows


def curves(root: Path) -> list[dict]:
    """One row per completed evaluation of the single base run under ``root``, reference first."""
    runs = runs_under(root)
    bases = _bases(runs)
    if len(bases) != 1:
        raise ValueError(f"expected one base run with evaluations under {root}, found {len(bases)}")
    base = bases[0]
    state = _json(base / "heval/broker_state.json")
    run_set = set(runs)
    return _rows(runs, base, {run: _usage(run, skip_child_refs=_covered_child_refs(run, run_set)) for run in runs}, state, _primary(base, state)[0])


def headline(text, limit: int = 120) -> str | None:
    """The first sentence of an Agent's submission rationale: the change, in its own words."""
    text = " ".join(str(text or "").split())
    if not text:
        return None
    cut = min((i for i in (text.find(mark) for mark in ("; ", ". ", "。", "；")) if i > 0), default=len(text))
    first = text[:cut].rstrip(" .;。；")
    return first if len(first) <= limit else first[:limit - 1].rstrip() + "…"


def _clip(text, limit: int) -> str | None:
    return str(text)[:limit] if text else None


def _pool_chart_scores(base: Path, state: dict, rows: list[dict]) -> dict | None:
    """Ask the base run's evaluation plugin (if any) to rescore pool-ranked attempts on one shared pool."""
    run_config = _json(base / "control/run_config.json")
    task_setup = _dict(run_config.get("task_setup"))
    evaluation = _dict(_dict(task_setup.get("options")).get("evaluation")) or _dict(run_config.get("evaluation"))
    selection = evaluation.get("plugin")
    if not isinstance(selection, str) or not selection.strip():
        return None
    eval_options = _dict(evaluation.get("options"))
    attempt_ids = [row["attempt_id"] for row in rows if row.get("kind") != "reference" and row.get("attempt_id")]
    if not attempt_ids:
        return None
    try:
        from multivac_rsi.plugin_reference import needs_package_root, resolve
        package_root = None
        if needs_package_root(selection):
            pkg = run_config.get("package")
            if isinstance(pkg, str) and pkg:
                candidate = Path(pkg)
                if candidate.is_dir():
                    package_root = candidate
        entry, = resolve("multivac_rsi.task_evaluations", (selection,), package_root=package_root)
        plugin_cls = entry.load()
        hook = getattr(plugin_cls, "chart_pool_scores", None)
        if not callable(hook):
            return None
        result = hook(base, attempt_ids, evaluation_options=eval_options, state=state)
    except (OSError, ValueError, KeyError, TypeError, ImportError, AttributeError):
        return None
    if not isinstance(result, dict):
        return None
    pts = result.get("points")
    if not isinstance(pts, dict) or not pts:
        return None
    return result


def step_chart(root: Path, *, metrics: dict | None = None) -> dict:
    """Best-so-far score against cumulative stack tokens; every attempt carries its rationale and
    every upper-layer decision its note. ``metrics`` (Monitor configuration) may set the direction."""
    runs = runs_under(root)
    bases = _bases(runs)
    if len(bases) != 1:
        return {"status": "ambiguous" if bases else "no_scores", "base_runs": len(bases)}
    base = bases[0]
    run_set = set(runs)
    usage = {run: _usage(run, skip_child_refs=_covered_child_refs(run, run_set)) for run in runs}
    state = _json(base / "heval/broker_state.json")
    primary, direction = _primary(base, state)
    direction = _dict(_dict(metrics).get(primary)).get("direction") or direction
    better = {"maximize": lambda a, b: a > b, "minimize": lambda a, b: a < b}.get(direction)
    history = {str(h.get("attempt_id")): h for h in state.get("history") or [] if isinstance(h, dict)}

    def described(aid) -> dict:
        record = history.get(str(aid), {})
        return {"label": headline(record.get("rationale")), "rationale": _clip(record.get("rationale"), 4000),
                "changed_surface": record.get("changed_surface")}

    raw_rows = _rows(runs, base, usage, state, primary)
    pool = _pool_chart_scores(base, state, raw_rows)
    if pool is not None:
        pool_points = _dict(pool.get("points"))
        pool_ranks = _dict(pool.get("ranks"))
        pool_size = pool.get("pool_size")
        baseline_score = pool.get("baseline")
        rescored_rows = []
        for row in raw_rows:
            if row["kind"] == "reference":
                if _finite(baseline_score):
                    old_score = row["score"]
                    row = {**row, "score": float(baseline_score), "score_at_submit": old_score}
            else:
                aid = row["attempt_id"]
                rescored = pool_points.get(aid)
                old_score = row["score"]
                if _finite(rescored):
                    row = {
                        **row,
                        "score": float(rescored),
                        "score_at_submit": old_score,
                        "pool_rank": pool_ranks.get(aid),
                        "pool_size": pool_size,
                    }
                else:
                    row = {
                        **row,
                        "score": None,
                        "score_at_submit": old_score,
                        "pool_rank": None,
                        "pool_size": pool_size,
                    }
            rescored_rows.append(row)
        raw_rows = rescored_rows

    points, best = [], None
    for row in raw_rows:
        improved = None
        if better is not None and _finite(row["score"]):
            if row["kind"] == "reference":
                best = row["score"] if best is None else best
            else:
                improved = best is None or better(row["score"], best)
                best = row["score"] if improved else best
        points.append({**row, "best": best if better is not None else None, "improved": improved,
                       **described(row["attempt_id"])})

    # Submitted but not scored: still in evaluation, or the evaluation ended without a score.
    pending, scored = [], {p["attempt_id"] for p in points}
    for event in _jsonl(base / "gate_audit.jsonl", byte_filter=_has_submit_op):
        aid = event.get("attempt_id")
        if (event.get("op") not in SUBMIT_OPS or not event.get("ok") or "ts" not in event or not isinstance(aid, str)
                or not _ATTEMPT_ID.fullmatch(aid) or aid in scored):
            continue
        scored.add(aid)
        moment = _ts(event["ts"])
        backend = _json(base / "heval/evaluation_runs" / aid / "backend_state.json")
        pending.append({"attempt_id": aid, "submitted_at": _iso(moment), "stack_tokens": _stack_tokens(usage, moment),
                        "state": backend.get("state"), **described(aid)})

    # Upper layers decide at round boundaries: L1 is the run right above the base.
    def depth(run: Path) -> int:
        return run.relative_to(root).parts.count("children")

    layers = []
    for run in runs:
        if run == base:
            continue
        for act in _jsonl(run / "control/layer/activations.jsonl"):
            decision, moment = _dict(act.get("decision")), act.get("closed_at")
            if not decision.get("kind") or not _finite(moment):
                continue
            layers.append({"layer": depth(base) - depth(run), "activation": act.get("id"), "round": act.get("round"),
                           "decision": decision["kind"], "version": decision.get("version"),
                           "auto": bool(decision.get("auto")), "note": _clip(decision.get("note"), 4000),
                           "at": _iso(moment), "stack_tokens": _stack_tokens(usage, moment)})
    layers.sort(key=lambda a: (a["at"], a["layer"]))
    out = {"status": "ok", "base": base.relative_to(root).as_posix(), "metric": primary, "direction": direction,
           "selected_attempt": state.get("selected_attempt_id"), "points": points, "pending": pending,
           "layers": layers, "total_tokens": _stack_tokens(usage, math.inf)}
    if pool is not None:
        out["pool_rescored"] = True
        out["pool_size"] = pool.get("pool_size")
        out["designated_attempt"] = pool.get("designated_attempt")
    return out
