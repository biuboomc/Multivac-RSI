"""RSIHub ``rollout``: run the selected parent on the training split and return
execution evidence.

This is the operator whose position the platform's ``RSIHUB_STAGE_POSITIONS``
gets wrong. RSIHub's ``rollout`` phase runs *before* ``analyze`` and ``mutate``
and evaluates the **parent** -- it is an observation, and ``analyze``'s own ABC
reads ``rollout/cases.json``. The platform's table maps it to the experiment
fill, which ``CYCLE_ORDER`` schedules after the change fill. Configured at the
position the table names, this operator runs after the mutation it is supposed
to inform. See gap F2-1.

It evaluates at the **probe** level: unbilled, train split. The level is one
the run's configuration declared and the broker performs, and the score comes
back from ``submit_attempt`` -- so the level is honoured by the platform now,
not by this harness.

``cases`` is the platform's own per-instance rows. The epfl6 package declares
``feedback: per_task`` and ``EvalBroker`` projects one row per instance, so the
evidence ``analyze`` reads comes back through ``submit_attempt`` like the
aggregate does -- where it used to come from this harness reading the checker's
stdout itself, which was the bypass. A row carries the instance's own measured
count and the record it is measured against; ``ratio`` is left ``None``, because
a per-instance relative score is the number the per-task channel replaced.
"""
from __future__ import annotations


def parent_evaluation(ctx):
    """``library/rollout/parent_evaluation.py``."""
    state, options = ctx["state"], ctx["options"]
    level = ctx["levels"][options.get("level", "probe")]
    parent = state["rows"][state["parents"][0]]
    split = options.get("split") or ctx["splits"]["train"]
    result = ctx["bench"].evaluate(parent["solver_dir"], split,
                                   level=level.name, billed=level.billed)
    ctx["record_result"](parent["version_id"], result)
    cases = [
        {"instance": row.name, "feasible": row.feasible, "lut_count": row.objective,
         "reference": row.reference, "ratio": row.score, "seconds": round(row.seconds, 2),
         "note": row.note}
        for row in result.per_instance
    ]
    if options.get("require_cases", True) and not cases:
        # An empty observation in every round is how the wrong stage table went
        # unnoticed, so this says so instead of distilling nothing.
        raise ValueError(
            "the %s level returned no per-instance rows for split %r; analyze has nothing "
            "to read -- the target must declare feedback: per_task and the level's "
            "openness.granularity must be per_task" % (level.name, split))
    return {"rollout": {"summary": {"mean_lut_ratio": result.mean_lut_ratio,
                                    "feasible_rate": result.feasible_rate,
                                    "split": result.split, "level": level.name,
                                    "billed": level.billed,
                                    "pipeline": list(parent["pipeline"])},
                        "cases": cases}}


def noop(ctx):
    """``library/rollout/noop.py``: no evidence. OPRO needs none from the loop,
    because it evaluates inside its own proposal operator."""
    return {"rollout": {"summary": {}, "cases": []}}
