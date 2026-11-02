"""RSIHub's ``absorb`` phase: ``gate``, ``record`` and the optional ``reflect``.

``gate`` and ``record`` the platform maps to experiment->observe, which is
right. ``reflect`` it maps to the observe fill although it runs here, after the
certified score, with the archive as its input -- so it is scheduled at the
start of the *next* lap and its output is attributed to the wrong round
(gap F2-1).

Everything these three produce is a **decision**: a verdict, a reason, the
annotations, the credit. ``improvement_object.ObjectKind`` has no kind for a
decision and ``VersionResult`` carries ``(metric, float)``, so the harness has
to write the verdict into ``VersionResult.detail`` under a fabricated metric
name. That is gap F1-1, and it is the reason the archive row below is kept
beside the ledger instead of in it.
"""
from __future__ import annotations

import json
from pathlib import Path


def hillclimb(ctx):
    """``library/gate/hillclimb.py``: keep the child when it is at least as
    good as the parent on the same task set."""
    state = ctx["state"]
    child = state["staged"]
    parent = state["rows"].get(child["parent"])
    tolerance = float(ctx["options"].get("tolerance", 0.0))
    child_score = child.get("gate_score")
    parent_score = None if parent is None else parent.get("gate_score")
    if child_score is None:
        return {"gate": {"decision": "reject", "verdict": "discard",
                         "valid_parent": False,
                         "reason": "no certified score for the child"}}
    if parent_score is None:
        return {"gate": {"decision": "accept", "verdict": "keep",
                         "valid_parent": True,
                         "reason": "no comparable parent score on task set %s"
                                   % child.get("task_set")}}
    # mean_lut_ratio is minimised: evaluation.json declares direction=minimize.
    better = float(child_score) <= float(parent_score) + tolerance
    return {"gate": {"decision": "accept" if better else "reject",
                     "verdict": "keep" if better else "discard",
                     "valid_parent": bool(better),
                     "reason": "child %.6f vs parent %.6f on %s (minimise), tolerance %.3f"
                               % (float(child_score), float(parent_score),
                                  child.get("task_set"), tolerance)}}


def parent_eligible(ctx):
    """``library/gate/parent_eligible.py``: accept anything feasible, so the
    frontier widens. Used by hyperagents, where the policy is also moving."""
    child = ctx["state"]["staged"]
    ok = child.get("gate_score") is not None and child.get("feasible_rate", 0.0) > 0.0
    return {"gate": {"decision": "accept" if ok else "reject",
                     "verdict": "keep" if ok else "discard",
                     "valid_parent": bool(ok),
                     "reason": "feasible_rate=%.3f" % child.get("feasible_rate", 0.0)}}


def jsonl(ctx):
    """``library/record/jsonl.py``: annotate the child; the driver appends.

    RSIHub's archive.jsonl is the source of truth and its mechanism-owned
    fields (``STAMPED_FIELDS``) are stripped from whatever the operator
    proposes. The equivalent protection on the platform side would be
    ``run_intent``'s host-only markers, which is a registered declaration
    subject but still a local grep (gap F4-4).
    """
    child = ctx["state"]["staged"]
    fields = {"moves": child.get("moves"), "pipeline": child.get("pipeline"),
              "rationale": child.get("rationale")}
    for key in ctx["options"].get("extra_fields") or ():
        fields[str(key)] = child.get(str(key))
    path = Path(ctx["run_dir"]) / "archive.jsonl"
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({**{k: child.get(k) for k in (
            "genid", "parent", "version_id", "task_set", "probe_score",
            "gate_score", "feasible_rate", "verdict", "reason",
            "surface_violations", "novelty", "validation")}, **fields},
            ensure_ascii=False, sort_keys=True) + "\n")
    return {"record": {"fields": fields}}


def credit(ctx):
    """``library/reflect/credit.py``: distil insight for later generations.

    It reads the archive and emits which moves have been paying, which the next
    mutate reads. Nothing in the platform's step identity can say that this ran
    after the gate of round n rather than before the select of round n+1.
    """
    archive = ctx["state"]["archive"]
    credit_by_move: dict[str, list[float]] = {}
    for row in archive:
        parent = next((r for r in archive if r["genid"] == row.get("parent")), None)
        if parent is None or row.get("gate_score") is None or parent.get("gate_score") is None:
            continue
        delta = float(parent["gate_score"]) - float(row["gate_score"])
        for move in row.get("moves") or ():
            credit_by_move.setdefault(str(move), []).append(delta)
    ranked = sorted(((name, sum(v) / len(v), len(v))
                     for name, v in credit_by_move.items()),
                    key=lambda item: -item[1])
    ctx["state"]["credit"] = {name: round(mean, 5) for name, mean, _ in ranked}
    return {"reflect": {"ops": [{"move": name, "mean_improvement": round(mean, 5),
                                 "n": n} for name, mean, n in ranked]}}
