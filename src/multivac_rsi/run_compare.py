"""Several runs on one axis, and what a task's runs add up to.

One run's curve answers "did this get better". It cannot answer the question
the runs were made to answer -- whether a layered stack beats a single agent on
the same task -- because that needs the runs side by side, measured the same
way, with what differs between them stated rather than assumed.

So two things here. ``compare`` puts the chosen runs' best-so-far curves on one
axis and refuses to pretend they are comparable when they are not: a different
metric, or a different direction, is not a difference of degree. ``rollup``
takes a task's runs and groups them by how tall the stack was, reporting each
group's own numbers -- the reference it started from, the best it reached, and
the distance between them in the metric's own units.

Neither returns a relative score. A fraction of the way to some ceiling implies
a ceiling that nobody measured; the distance from the reference is a fact about
the problem.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

from multivac_rsi import outcome_classes
from multivac_rsi.run_facts import RunFacts, chart, read_facts, receipts, structure


def _points(curve: dict) -> list[dict]:
    return [point for point in (curve.get("points") or []) if point.get("best") is not None]


def reference(curve: dict) -> float | None:
    """The score the starting model got, before any research went into it."""
    for point in curve.get("points") or []:
        if point.get("kind") == "reference" and point.get("score") is not None:
            return float(point["score"])
    return None


def changed(run: Path) -> dict:
    """What a run changed about its own loop and stack on the way (run_facts.structure).

    Not a reason two runs are incomparable -- the curves still share an axis --
    but part of what differs between them, so it is stated rather than left to
    be found in the journals. ``structure_versions`` counts versions after each
    layer's first.
    """
    facts = structure(Path(run))
    return {"structure_versions": sum(max(0, len(layer["versions"]) - 1) for layer in facts["layers"]),
            "stack_edits": len(facts["stack_edits"]), "refused_patches": len(facts["refused"]),
            "definitions": len(facts["definitions"]), "script_leases": len(facts["script_leases"])}


def outcomes(run: Path) -> dict:
    """How a run's measured items came out, by outcome class, beside its curve.

    Two totals from the receipts (``run_facts.receipts``): over the held-out
    ones (``final``) and over every receipt the run wrote (``all``), each with
    a plain line both consoles print. Counts only: a score is never derived
    from them, and a run whose evaluation does not class its items says so.

    Each measurement is counted once (:func:`measurements`), so a final label
    that reuses another's receipt, or an adapter's baseline copy of a
    receipt, does not double the items. ``repeats`` says how many receipt
    rows were left out as repeats.
    """
    rows = receipts(Path(run))
    unique = measurements(rows)
    every = outcome_classes.combine(row.get("outcomes") for row in unique)
    final = outcome_classes.combine(row.get("outcomes") for row in unique if row.get("final"))
    return {"all": every, "final": final, "all_line": outcome_classes.describe_combined(every),
            "final_line": outcome_classes.describe_combined(final), "repeats": len(rows) - len(unique)}


def measurements(rows) -> list:
    """The receipt rows with each measurement once.

    Two kinds of row repeat a measurement: a final label measured as another
    label (``same_candidate_as``: the platform lists it with the receipt it
    reuses), and a receipt an adapter copied byte for byte -- Harbor, GPQA and
    OSWorld write their reference receipt again as ``heval/baseline_receipt.json``
    (``measurement``, the digest of a receipt's content). Of identical rows the
    final one is kept, so a held-out measurement stays held out.
    """
    kept: dict = {}
    for row in rows:
        if row.get("same_candidate_as"):
            continue
        key = row.get("measurement") or ("where", row.get("where"))
        earlier = kept.get(key)
        if earlier is None or (row.get("final") and not earlier.get("final")):
            kept[key] = row
    return list(kept.values())


def series(run: Path, facts: RunFacts | None = None) -> dict:
    """One run as a line: where it started, where it got to, what it spent."""
    facts = facts or read_facts(Path(run))
    curve = chart(Path(run))
    if curve.get("status") != "ok":
        return {"run": facts.name, "task": facts.task, "status": curve.get("status") or "unavailable",
                "reason": curve.get("reason", ""), "layers": facts.layers,
                "harness": facts.harness, "model": facts.model, "points": [],
                "outcomes": outcomes(Path(run))}
    points = _points(curve)
    start = reference(curve)
    best = points[-1]["best"] if points else None
    # What the research itself reached. The best-so-far line starts at the
    # reference, so without this a run that never beat its own starting model
    # reports the starting model's score as its best.
    candidates = [point["score"] for point in curve.get("points") or []
                  if point.get("kind") != "reference" and point.get("score") is not None]
    direction = curve.get("direction")
    gained = None
    if start is not None and best is not None:
        gained = (best - start) if direction == "maximize" else (start - best)
    return {
        "run": facts.name, "task": facts.task, "status": "ok",
        "layers": facts.layers, "harness": facts.harness, "model": facts.model,
        "driver": f"{facts.harness} / {facts.model}",
        "metric": curve.get("metric"), "direction": direction,
        "reference": start, "best": best,
        "best_candidate": (max(candidates) if direction == "maximize" else min(candidates))
                           if candidates else None,
        # How far this run moved from its own start, in the metric's own units
        # and positive meaning better whichever way the metric points. Never
        # negative: the best-so-far line begins at the reference, so a run that
        # went backwards gained nothing and its shortfall shows as a
        # best_candidate on the wrong side of the reference. Not a fraction of
        # anything -- a share of some maximum implies a maximum nobody measured.
        "gained": gained,
        "attempts": len([p for p in curve.get("points") or [] if p.get("kind") != "reference"]),
        "improved": len([p for p in curve.get("points") or [] if p.get("improved")]),
        "tokens": curve.get("total_tokens"),
        "changed": changed(Path(run)),
        # How the measured items came out, by class; never part of the curve.
        "outcomes": outcomes(Path(run)),
        "points": [{"tokens": point.get("stack_tokens") or 0, "best": point["best"],
                    "score": point.get("score"), "improved": bool(point.get("improved")),
                    "kind": point.get("kind"), "label": point.get("label") or ""}
                   for point in points],
    }


def compare(runs, facts_by_name: dict | None = None) -> dict:
    """The chosen runs on one axis, with what makes them incomparable named."""
    lines = []
    for run in runs:
        path = Path(run)
        lines.append(series(path, (facts_by_name or {}).get(path.name)))
    scored = [line for line in lines if line["status"] == "ok"]
    tasks = {line["task"] for line in scored}
    metrics = {line["metric"] for line in scored}
    directions = {line["direction"] for line in scored}
    reasons = []
    if len(tasks) > 1:
        reasons.append("different tasks: " + ", ".join(sorted(tasks)))
    if len(metrics) > 1:
        reasons.append("different metrics: " + ", ".join(sorted(str(m) for m in metrics)))
    if len(directions) > 1:
        reasons.append("different directions: " + ", ".join(sorted(str(d) for d in directions)))
    references = {line["reference"] for line in scored if line["reference"] is not None}
    if len(references) > 1:
        # The same task can be measured from different starting points; the
        # curves still share an axis, but "who got further" is not the same
        # question as "who got higher".
        reasons.append("different references: " + ", ".join(f"{value:g}" for value in sorted(references)))
    return {
        "series": lines,
        "metric": next(iter(metrics)) if len(metrics) == 1 else None,
        "direction": next(iter(directions)) if len(directions) == 1 else None,
        "task": next(iter(tasks)) if len(tasks) == 1 else None,
        "comparable": not reasons and len(scored) > 1,
        "reasons": reasons,
        # The runs whose loop or stack changed while they ran: comparable, and
        # still worth saying.
        "changed": [line["run"] for line in scored if any((line.get("changed") or {}).values())],
        "scored": len(scored), "asked": len(lines),
    }


def rollup(facts_list) -> list[dict]:
    """Per task, what its runs reached, grouped by how tall the stack was.

    This is the shape of the question the layered runs were made to answer. It
    does not answer it: a group of one, or two groups on different harnesses,
    is not a controlled comparison, so every group carries its own count and the
    drivers it used and the caller can see whether anything is being compared.
    """
    by_task: dict[str, list] = {}
    for facts in facts_list:
        by_task.setdefault(facts.task, []).append(facts)
    out = []
    for task, members in sorted(by_task.items()):
        groups: dict[int, list] = {}
        metric = direction = None
        for facts in members:
            line = series(facts.path, facts)
            if line["status"] != "ok":
                continue
            metric = metric or line["metric"]
            direction = direction or line["direction"]
            groups.setdefault(facts.layers, []).append(line)
        if not groups:
            continue
        rows = []
        for layers, lines in sorted(groups.items()):
            gains = [line["gained"] for line in lines if line["gained"] is not None]
            reached = [line["best_candidate"] for line in lines if line["best_candidate"] is not None]
            starts = sorted({line["reference"] for line in lines if line["reference"] is not None})
            better = max if direction == "maximize" else min
            rows.append({
                "layers": layers, "runs": len(lines),
                "drivers": sorted({line["driver"] for line in lines}),
                # The best a candidate reached, which is not the best-so-far
                # line's end: that starts at the reference, so a group where
                # nothing beat its starting model would otherwise report the
                # starting model's score as what the research reached.
                "best_candidate": better(reached) if reached else None,
                "best_run": max(lines, key=lambda line: line["gained"] if line["gained"] is not None else -1e30)["run"],
                # The runs in a group need not start from the same model, so
                # this is the range rather than one number.
                "references": starts,
                "mixed_reference": len(starts) > 1,
                "gained_best": max(gains) if gains else None,
                "improved_runs": sum(1 for gain in gains if gain > 0),
                "tokens": sum(line["tokens"] or 0 for line in lines),
            })
        # Two stack heights driven by different models compare the models as
        # much as the heights, which is the state every layered task is in: the
        # single-layer runs and the stacked ones were driven by whatever was
        # being tried at the time. A control needs a driver on both sides.
        shared = set.intersection(*(set(row["drivers"]) for row in rows)) if len(rows) > 1 else set()
        out.append({"task": task, "metric": metric, "direction": direction,
                    "runs": sum(row["runs"] for row in rows), "by_layers": rows,
                    "shared_drivers": sorted(shared),
                    # Not "is layering better": only whether anything here could
                    # answer that. Two heights, and a driver that ran at both.
                    "has_control": len(rows) > 1 and bool(shared)})
    return out


class TaskRollup:
    """:func:`rollup` off the drawing and the request path.

    A roll-up reads every listed run's curve; with a cold cache that is every journal on the site, and run
    inside the terminal's key loop it froze the console for 184 s. Here a worker computes it and the last
    answer is served meanwhile, marked ``computing``. :meth:`request` starts a computation unless one is
    running already; nothing that answers ever waits for one.
    """

    def __init__(self, compute=None, *, clock=time.time):
        self.compute = compute or rollup
        self.clock = clock
        self.lock = threading.Lock()
        self.tasks: list | None = None
        self.at: float | None = None
        self.error = ""
        self.worker: threading.Thread | None = None

    def request(self, facts_list, *, older_than: float = 0.0) -> bool:
        """Compute the roll-up of ``facts_list`` in the background, unless one is being computed or the last
        answer is younger than ``older_than`` seconds. True when this started one."""
        with self.lock:
            if self.worker is not None and self.worker.is_alive():
                return False
            if self.at is not None and self.clock() - self.at < older_than:
                return False
            members = list(facts_list)
            self.worker = threading.Thread(target=self._work, args=(members,), name="task-rollup", daemon=True)
            self.worker.start()
            return True

    def _work(self, members) -> None:
        try:
            tasks, error = self.compute(members), ""
        except Exception as problem:  # noqa: BLE001 - a console says it failed and keeps the last answer
            tasks, error = None, f"{type(problem).__name__}"
        with self.lock:
            if tasks is not None:
                self.tasks, self.at = tasks, self.clock()
            self.error = error

    def answer(self) -> dict:
        """``{"tasks", "computing", "at", "error"}``: the last roll-up (None before the first), whether a newer
        one is being computed, when the last finished, and why the latest failed, if it did."""
        with self.lock:
            return {"tasks": self.tasks, "computing": self.worker is not None and self.worker.is_alive(),
                    "at": self.at, "error": self.error}

    def wait(self, timeout: float = 60.0) -> None:
        """Let a running computation finish; for a caller that needs the answer now (tests)."""
        worker = self.worker
        if worker is not None:
            worker.join(timeout)


__all__ = ["TaskRollup", "changed", "compare", "measurements", "outcomes", "reference", "rollup", "series"]
