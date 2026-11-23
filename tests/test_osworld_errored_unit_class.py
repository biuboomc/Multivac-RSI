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
from pathlib import Path

import pytest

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


def test_a_request_that_failed_after_the_agent_acted_is_still_not_a_measurement():
    """Classed by what ended the task, not by how far it got: the target never
    answered this request, so the task was cut by the evaluation, not finished
    by the model. Its VM is still scored and its score stays in the metrics."""
    assert evaluation.task_outcome(task(1, steps=3, score=1.0)) == outcome_classes.ERROR


def test_the_1123g_task_whose_model_answered_badly_is_a_real_zero():
    """smoke06-osworld-1123g, round 1, the libreoffice_writer task: one step,
    then thirteen replies that were no action (over max_invalid_replies 12).
    The model answered every request; what it answered was not legal. That is
    the evaluated model failing the task, and its 0.0 is a measurement."""
    sample = task(10, steps=1, error="model_action_invalid_kind", invalid_replies=13)
    assert evaluation.task_outcome(sample) == outcome_classes.SCORED
    nine = [task(index, steps=20 + index, error=None) for index in range(1, 10)]
    record = evaluation.task_outcomes(nine + [sample])
    assert record["counts"]["scored"] == 10 and record["counts"]["error"] == 0
    # agent_error_rate still counts it: it reads ``error is not None``, a different question.
    assert runner.aggregate_task_results(nine + [sample])["agent_error_rate"] == pytest.approx(0.1)


#: Every ``error`` a task can end with while the loop still scored its VM --
#: the ``ModelRequestFailure`` family the loop catches before scoring -- and
#: the class each one is, one entry per value, the built
#: ``model_action_invalid_<label>`` names spelled out. A value the loop gains
#: later -- a new literal, a new subclass, a new ``_integer`` label -- is not in
#: this table and fails the guard below until someone decides it.
SCORED_ERRORS = {
    # The model answered; the answer was not an action (upstream's parser
    # would yield none), past ``max_invalid_replies``: the model's own failure.
    "model_response_invalid": outcome_classes.SCORED,
    "model_action_invalid_kind": outcome_classes.SCORED,
    "model_action_invalid_text": outcome_classes.SCORED,
    "model_action_invalid_key": outcome_classes.SCORED,
    "model_action_invalid_hotkey": outcome_classes.SCORED,
    "model_action_invalid_scroll": outcome_classes.SCORED,
    # Built by ``_integer``: a coordinate or count the model gave out of range.
    "model_action_invalid_x": outcome_classes.SCORED,
    "model_action_invalid_y": outcome_classes.SCORED,
    "model_action_invalid_x1": outcome_classes.SCORED,
    "model_action_invalid_y1": outcome_classes.SCORED,
    "model_action_invalid_x2": outcome_classes.SCORED,
    "model_action_invalid_y2": outcome_classes.SCORED,
    "model_action_invalid_presses": outcome_classes.SCORED,
    "model_action_invalid_clicks": outcome_classes.SCORED,
    # No answer came back (transport, HTTP status, timeout, a body that is not
    # a chat completion, a refusal by the declared bound): not established.
    "model_request_failed": outcome_classes.ERROR,
    # The VM's screenshot was one the endpoint would refuse; the model was
    # never asked: not established.
    "screenshot_invalid": outcome_classes.ERROR,
}


@pytest.mark.parametrize("error,expected", sorted(SCORED_ERRORS.items()))
@pytest.mark.parametrize("steps", [0, 1, 5])
def test_a_scored_task_is_classed_by_what_ended_it_not_by_its_steps(error, expected, steps):
    assert evaluation.task_outcome(task(1, steps=steps, error=error)) == expected


def test_an_error_this_table_does_not_know_is_not_a_measurement():
    assert evaluation.task_outcome(task(1, steps=4, error="something_new")) == outcome_classes.ERROR


def loop_failure_values() -> set:
    """Every ``error`` value ``unit_loop`` can raise as a ``ModelRequestFailure``, read from its source.

    The family is the module's own subclasses (found by import, not by name),
    so a new subclass is read too. Every ``raise`` of the family must be one
    of the two shapes read here -- a literal, or the one name ``_integer``
    builds from a label -- and every ``_integer`` call must yield its label;
    a raise or a call this cannot read fails here rather than going unseen.
    """
    import re
    loop = importlib.import_module(evaluation.__package__ + ".unit_loop")
    source = Path(loop.__file__).read_text(encoding="utf-8")
    family = sorted(name for name, value in vars(loop).items()
                    if isinstance(value, type) and issubclass(value, loop.ModelRequestFailure))
    assert {"ModelRequestFailure", "ModelResponseInvalid", "ScreenshotInvalid"} <= set(family)
    names = "|".join(family)
    sites = re.findall(r"raise (?:%s)\(" % names, source)
    literals = re.findall(r'raise (?:%s)\("([a-z0-9_]+)"\)' % names, source)
    built = re.findall(r'raise (?:%s)\("([a-z0-9_]+_)" \+ label\)' % names, source)
    assert len(sites) == len(literals) + len(built), "a raise this guard cannot read: %d sites, %d read" % (
        len(sites), len(literals) + len(built))
    assert built == ["model_action_invalid_"], built
    calls = re.findall(r"(?<!def )_integer\(", source)
    labels = re.findall(r'_integer\(.*?\), "([a-z0-9]+)", ', source)
    assert len(labels) == len(calls), "an _integer call whose label this guard cannot read"
    return set(literals) | {built[0] + label for label in labels}


def test_the_table_is_exactly_what_the_loop_can_score_after():
    """Enumerated at the producer, compared both ways: a value the loop can
    raise and the table has not decided fails, and so does a table entry the
    loop no longer raises."""
    produced = loop_failure_values()
    assert len(produced) >= 16
    assert produced == set(SCORED_ERRORS), {"undecided": sorted(produced - set(SCORED_ERRORS)),
                                             "stale": sorted(set(SCORED_ERRORS) - produced)}


def test_a_task_that_ended_with_no_error_is_scored_whatever_its_steps():
    assert evaluation.task_outcome(task(1, error=None)) == outcome_classes.SCORED


def test_a_zero_step_task_that_ran_out_of_time_stays_a_timeout():
    assert evaluation.task_outcome(task(1, error="task_timeout", scored=False, timed_out=True)) \
        == outcome_classes.TIMEOUT
