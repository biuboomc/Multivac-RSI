"""An OSWorld task whose model never acted is an ``error``, not a measured zero.

Written from one run. In the OSWorld acceptance smoke of 2026-11-23 the
lower layer's first round sent ten tasks; every one of them got its VM, its
first screenshot and guest egress, and then had its first model request
refused before it left (the configured ``model_max_tokens`` exceeded the
driver's declared ``max_output_tokens``). Each per-task record said::

    error: "model_request_failed"   steps: 0   score: 0.0   scored: true

and the receipt's outcome record said ``{scored: 10, error: 0}``. The loop
scores the VM after a model failure on purpose -- a failure mid-task leaves
a state the Agent made -- but with zero steps the state is the task's own
starting state, and its 0.0 measures nothing the Agent did. The layer above
read "ten tasks measured, all zero" and committed a change on it.
"""
from __future__ import annotations

import importlib

from multivac_rsi import outcome_classes


def _module(name):
    return importlib.import_module("examples.task_packages.osworld_harness.adapters." + name)


runner = _module("runner")
evaluation = _module("evaluation")


def task(index: int, **changes) -> "runner.TaskResult":
    """One per-task record of that round, field for field."""
    fields = dict(category="os", task_id="t%03d" % index, score=0.0, scored=True, steps=0,
                  elapsed_s=37.2, error="model_request_failed", invalid_replies=0)
    fields.update(changes)
    return runner.TaskResult(**fields)


def test_a_round_whose_every_first_model_request_failed_reports_ten_errors():
    results = [task(index) for index in range(1, 11)]
    record = evaluation.task_outcomes(results)
    assert record["counts"] == {"scored": 0, "rejected": 0, "no_submission": 0, "timeout": 0, "error": 10}
    assert set(record["classes"].values()) == {outcome_classes.ERROR}
    # No scored task, so no mean over scored tasks -- not a mean of 0.0.
    assert record["scored_mean"] is None
    # The metrics are the adapter's and are not changed here.
    assert runner.aggregate_task_results(results) == {
        "overall_score": 0.0, "scored_task_rate": 1.0, "agent_error_rate": 1.0}


def test_a_model_failure_after_the_agent_acted_is_still_scored():
    """The documented case the loop scores on purpose: the VM holds what the
    Agent did before the request failed."""
    assert evaluation.task_outcome(task(1, steps=3, score=1.0)) == outcome_classes.SCORED


def test_a_task_that_ended_with_no_error_is_scored_whatever_its_steps():
    assert evaluation.task_outcome(task(1, error=None)) == outcome_classes.SCORED


def test_a_zero_step_task_that_ran_out_of_time_stays_a_timeout():
    assert evaluation.task_outcome(task(1, error="task_timeout", scored=False, timed_out=True)) \
        == outcome_classes.TIMEOUT
