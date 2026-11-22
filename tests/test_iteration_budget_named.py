"""The Agent's iteration budget is named, consistent, and recorded against its package.

Two blocks named ``stop`` with the same ``{mode, min_attempts, max_attempts}``
shape sat in one ``authority.json``: ``run_intent.stop`` {1,1} and
``run_intent.evaluation.stop`` {5,15}. They were read as two policies -- an
Agent budget and an evaluation window -- and acted on as such. Every shipped
task package writes ``evaluation.targets[].stop`` and
``task_spec.extra.iteration_stop`` with identical values, so they are one
policy, and ``overrides.stop`` was updating three of its four copies.

The fourth copy was the whole illusion, and the narrowing that produced it --
a launch config cutting a declared 5-15 attempts to 1-1 -- was recorded
nowhere a reader would look.
"""

import json
import pytest

from multivac_rsi.iteration_stop import BUDGET_MEANS, budget_mapping, budget_record, same_budget
from multivac_rsi.run_intent import RunIntent, RunIntentError, from_mapping


INTENT = {
    "run_id": "r1", "task_id": "t1", "ownership": "agent_owned",
    "candidate_kind": "solver_program",
    "evaluation": {"config_id": "e1", "candidate_kind": "solver_program",
                   "stop": {"mode": "attempts", "min_attempts": 5, "max_attempts": 15}},
    "stop": {"mode": "attempts", "min_attempts": 5, "max_attempts": 15},
}


def test_the_agent_budget_is_written_under_a_name_that_says_what_it_is():
    """``authority.json`` no longer has two blocks called ``stop``."""
    frozen = from_mapping(INTENT).to_dict()
    assert frozen["iteration_stop"] == {"mode": "attempts", "min_attempts": 5, "max_attempts": 15}
    assert "stop" not in frozen, "the ambiguous spelling is no longer written"
    # The evaluation target's copy keeps its own place, nested under the thing
    # it belongs to, so the two are told apart by name and not by memory.
    assert frozen["evaluation"]["stop"]["max_attempts"] == 15
    projected = from_mapping(INTENT).agent_projection()
    assert projected["iteration_stop"]["max_attempts"] == 15 and "stop" not in projected


def test_an_authority_frozen_under_the_old_spelling_still_loads():
    """A run frozen before the rename resumes: ``from_mapping`` reads both."""
    assert from_mapping(INTENT).stop["min_attempts"] == 5
    renamed = {**INTENT, "iteration_stop": INTENT["stop"]}
    del renamed["stop"]
    assert from_mapping(renamed).stop["min_attempts"] == 5
    # Written by to_dict and read straight back, which is what resume does.
    assert from_mapping(from_mapping(INTENT).to_dict()).stop["min_attempts"] == 5


def test_two_different_budgets_in_one_record_are_refused_not_resolved():
    """A configuration that asks for two budgets has no reading to pick."""
    with pytest.raises(RunIntentError, match="given twice and differently"):
        from_mapping({**INTENT, "iteration_stop": {"mode": "attempts", "min_attempts": 1,
                                                   "max_attempts": 1}})
    with pytest.raises(ValueError, match="given twice and differently"):
        budget_mapping({"stop": {"mode": "attempts", "max_attempts": 1},
                        "iteration_stop": {"mode": "attempts", "max_attempts": 9}})
    # Equal under both spellings is what every record this platform writes
    # looks like once a legacy authority has been read and re-frozen.
    assert budget_mapping({"stop": INTENT["stop"], "iteration_stop": INTENT["stop"]})["max_attempts"] == 15
    assert same_budget(INTENT["stop"], dict(INTENT["stop"]))


def test_a_narrowed_budget_names_both_values_and_which_layer_won():
    """The record an operator reads first, for the run that did one round."""
    record = budget_record({"mode": "attempts", "min_attempts": 1, "max_attempts": 1},
                           {"mode": "attempts", "min_attempts": 5, "max_attempts": 15},
                           configured_as="overrides.stop")
    assert record["effective"]["max_attempts"] == 1
    assert record["package_declared"]["max_attempts"] == 15
    assert record["differs_from_package"] is True and record["narrowed"] is True
    assert record["configured_as"] == "overrides.stop"
    assert "1-1 attempts" in record["note"] and "5-15 attempts" in record["note"]
    assert record["means"] == BUDGET_MEANS
    # A run that takes the package's budget says so and claims no difference.
    same = budget_record(INTENT["stop"], INTENT["stop"], configured_as="task package")
    assert same["differs_from_package"] is False and same["narrowed"] is False and "note" not in same
    # Widening is a difference and is not narrowing: a run may be given more.
    wider = budget_record({"mode": "attempts", "min_attempts": 5, "max_attempts": 40},
                          INTENT["stop"], configured_as="overrides.iteration_stop")
    assert wider["differs_from_package"] is True and wider["narrowed"] is False
