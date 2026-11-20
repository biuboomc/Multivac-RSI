"""Whose deadline ended a run: the task's own, or this evaluator's bounds.

Every evaluator that gives a task a deadline has to answer the same question
when the run comes back cut off, and each one answered it separately: the
WildClaw runner compared only one of its three bounds, and the two outer
harness evaluators read any timeout as infrastructure failing. The answers
disagreed, which made the same event a scored result in one place and a lost
round in another. So the question is asked in one place, by name.

The four answers:

``OK``
    The run was not cut off.
``ERROR``
    Something other than a deadline failed -- a nonzero exit that is not the
    deadline's own. Exactly one of this and the two below applies to a run,
    which is what keeps a scored rate and an error rate counting the same
    tasks.
``TRUNCATED``
    This evaluator's own bounds cut the deadline the task declares. The task
    never had the time it asks for, so the round has no result for it -- not a
    zero, which would be a measurement.
``DEADLINE``
    The run used all the time the task itself allows. That is the task's own
    result, and what the evaluator does with it is the evaluator's business
    (WildClawBench grades the partial workspace; another benchmark may score
    a zero) -- but it is a result, not a failure to measure.
"""
from __future__ import annotations

#: Not cut off.
OK = "ok"
#: Cut off by something that is not a deadline.
ERROR = "error"
#: Cut off by this evaluator, below the task's declared deadline.
TRUNCATED = "truncated"
#: Cut off by the task's own declared deadline.
DEADLINE = "deadline"


def deadline_verdict(*, timed_out: bool, failed: bool, declared_s: float, effective_s: float) -> str:
    """One of :data:`OK`, :data:`ERROR`, :data:`TRUNCATED`, :data:`DEADLINE`.

    ``declared_s`` is the deadline the task declares for itself and
    ``effective_s`` the one the run actually had -- the smallest of the task's
    own deadline and every bound this evaluator puts on it. Comparing anything
    else (one of the bounds, or the configured maximum) reads a cut this
    evaluator made as the task running out of its own time.
    """
    for name, value in (("declared_s", declared_s), ("effective_s", effective_s)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise ValueError("deadline_verdict " + name + " must be a positive number")
    if failed:
        return ERROR
    if not timed_out:
        return OK
    return TRUNCATED if effective_s < declared_s else DEADLINE
