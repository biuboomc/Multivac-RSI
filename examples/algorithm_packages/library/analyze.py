"""RSIHub ``analyze``: distil rollout traces into bounded mutation evidence.

RSIHub's protocol has the analyzer read ``rollout/cases.json`` and write
``analyze/feedback.md`` plus ``analyze/evidence/selected.md``, which the
mechanism copies into a bounded feedback bundle for ``mutate``. The bound is the
point: the mutation operator is an agent with a context window.
"""
from __future__ import annotations


def failure_patterns(ctx):
    """``library/analyze/failure_patterns.py``: verifier-grounded failures and
    the instances furthest from best-known."""
    cases = list(ctx["inputs"].get("rollout", {}).get("cases") or [])
    max_chars = int(ctx["options"].get("max_chars", 30000))
    infeasible = [c for c in cases if not c["feasible"]]
    feasible = sorted((c for c in cases if c["feasible"]),
                      key=lambda c: -float(c["ratio"]))
    lines = []
    if infeasible:
        lines.append("infeasible or timed out: "
                     + ", ".join("%s (%s)" % (c["instance"], c["note"] or "?")
                                 for c in infeasible))
    for case in feasible[: int(ctx["options"].get("top_k", 5))]:
        lines.append("%s: %d LUTs vs best-known %d, ratio %.4f, %.1fs"
                     % (case["instance"], int(case["lut_count"]),
                        int(case["reference"]), case["ratio"], case["seconds"]))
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
