"""RSIHub ``analyze``: distil rollout traces into bounded mutation evidence.

RSIHub's protocol has the analyzer read ``rollout/cases.json`` and write
``analyze/feedback.md`` plus ``analyze/evidence/selected.md``, which the
mechanism copies into a bounded feedback bundle for ``mutate``. The bound is the
point: the mutation operator is an agent with a context window.
"""
from __future__ import annotations


def _distance(case):
    """How far one instance is from its record, from the two figures given."""
    count, record = case.get("lut_count"), case.get("reference")
    if count is None or not record:
        return 0.0
    return float(count) / float(record)


def failure_patterns(ctx):
    """``library/analyze/failure_patterns.py``: verifier-grounded failures and
    the instances furthest from best-known.

    The platform discloses each instance's own count and the record it is
    measured against, not a per-instance ratio, so the ordering is computed here
    from the two figures. That keeps the distance an algorithm sorts on derived
    in the open rather than handed over as a score that reads as a ceiling.
    """
    cases = list(ctx["inputs"].get("rollout", {}).get("cases") or [])
    max_chars = int(ctx["options"].get("max_chars", 30000))
    infeasible = [c for c in cases if not c["feasible"]]
    feasible = sorted((c for c in cases if c["feasible"]), key=lambda c: -_distance(c))
    lines = []
    if infeasible:
        lines.append("infeasible or timed out: "
                     + ", ".join("%s (%s)" % (c["instance"], c["note"] or "?")
                                 for c in infeasible))
    for case in feasible[: int(ctx["options"].get("top_k", 5))]:
        lines.append("%s: %d LUTs vs best-known %d (%+d), %.1fs"
                     % (case["instance"], int(case["lut_count"]),
                        int(case["reference"]), int(case["lut_count"]) - int(case["reference"]),
                        case["seconds"]))
    slow = [c for c in cases if c["seconds"] > float(ctx["options"].get("slow_s", 60))]
    if slow:
        lines.append("slow instances (a longer pipeline may time out): "
                     + ", ".join(c["instance"] for c in slow))
    feedback = "\n".join(lines)[:max_chars]
    worst = feasible[0]["instance"] if feasible else (
        infeasible[0]["instance"] if infeasible else "")
    return {"observation": {"feedback": feedback, "worst_instance": worst,
                            "infeasible": [c["instance"] for c in infeasible],
                            "any_slow": bool(slow)}}


def trajectory_only(ctx):
    """``library/analyze/trajectory_only.py``: the summary and nothing distilled."""
    summary = ctx["inputs"].get("rollout", {}).get("summary") or {}
    return {"observation": {"feedback": repr(summary), "worst_instance": "",
                            "infeasible": [], "any_slow": False}}
