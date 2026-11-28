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


# -------------------------------------- a cap the mode does not read is refused
@pytest.mark.parametrize("raw, named", [
    ({"mode": "attempts", "max_attempts": 30, "wall_s": 3600}, "wall_s"),
    ({"mode": "wall_time", "wall_s": 3600, "max_attempts": 30}, "max_attempts"),
    ({"mode": "agent_decides", "max_attempts": 30}, "max_attempts"),
    ({"mode": "attempts", "max_attempts": 30, "threshold": 0.4}, "threshold"),
    # A misspelling is the same defect wearing a different hat: it left the
    # budget at its default, which is "until the Agent decides".
    ({"mode": "attempts", "max_attemps": 30, "min_attempts": 1}, "max_attemps"),
])
def test_a_cap_the_mode_does_not_read_is_refused_rather_than_dropped(raw, named):
    """It kept what its mode looks at and dropped the rest without a word.

    `{"mode": "attempts", "max_attempts": 30, "wall_s": 3600}` ran with no wall
    clock at all; `{"mode": "wall_time", "max_attempts": 30}` with no attempt
    limit. Both are budgets an operator believed they had set.
    """
    from multivac_rsi.iteration_stop import IterationStop

    # The behaviour first: before this, the call returned a budget with the cap
    # silently gone, so what a reader has to see is that it no longer does.
    with pytest.raises(ValueError) as refused:
        IterationStop.from_mapping(raw)
    text = str(refused.value)
    assert named in text and repr(raw["mode"]) in text
    # It says what this mode does read, so the next attempt is informed.
    from multivac_rsi.iteration_stop import recognised_keys
    for key in recognised_keys(str(raw["mode"])):
        assert key in text


def test_every_mode_declares_which_caps_it_reads_and_reads_what_it_declares():
    """Two pins, one in each direction, over the modes the module itself names.

    Narrower than reality and a legitimate budget is refused; wider, and a cap
    that does nothing is accepted again. The universe is `STOP_MODES` and the
    caps are `BUDGET_FIELDS`, both taken from the module rather than retyped
    here, so a mode or a cap added there without a decision fails this.
    """
    from multivac_rsi.iteration_stop import (BUDGET_FIELDS, MODE_KEYS, STOP_MODES, IterationStop,
                                             recognised_keys)

    assert set(MODE_KEYS) == set(STOP_MODES)
    example = {"max_attempts": 4, "wall_s": 60, "threshold": 0.5, "min_attempts": 2}
    for mode in sorted(STOP_MODES):
        reads = recognised_keys(mode)
        base = {"mode": mode}
        if mode == "score":
            base["threshold"] = 0.5          # the mode's own requirement
        if mode == "attempts":
            base["max_attempts"] = 4
        if mode == "wall_time":
            base["wall_s"] = 60
        for cap in BUDGET_FIELDS:
            if cap == "mode":
                continue
            attempt = {**base, cap: example[cap]}
            if cap in reads:
                IterationStop.from_mapping(attempt)      # declared, so accepted
            else:
                with pytest.raises(ValueError, match=cap):
                    IterationStop.from_mapping(attempt)  # not declared, so refused


def test_a_recorded_budget_reads_back_as_the_same_budget():
    """``to_dict`` writes every cap, as None for the ones the mode does not use.

    A record of a budget goes back through ``from_mapping`` (``budget_mapping``
    reads records written by ``RunIntent.to_dict``), so refusing a key purely
    for being present would make a budget refuse itself. A None cap instructs
    nothing in either direction, and only a key that carries a value is.
    """
    from multivac_rsi.iteration_stop import IterationStop

    for raw in ({"mode": "attempts", "max_attempts": 30, "min_attempts": 5},
                {"mode": "wall_time", "wall_s": 3600},
                {"mode": "score", "threshold": 0.4, "max_attempts": 8},
                {"mode": "agent_decides"}):
        once = IterationStop.from_mapping(raw)
        assert IterationStop.from_mapping(once.to_dict()).to_dict() == once.to_dict()


def test_no_target_spelled_null_or_none_is_one_budget():
    """"none" and the older null both mean a score policy with no target.

    Read raw, they differed: a package or record with null beside a run with
    "none" was noted as a budget the run configuration changed, and a record
    carrying both spellings was refused as given twice.
    """
    spelled = {"mode": "score", "threshold": "none", "min_attempts": 1}
    nulled = {"mode": "score", "threshold": None, "min_attempts": 1}
    assert same_budget(spelled, nulled)
    assert budget_mapping({"stop": nulled, "iteration_stop": spelled})["threshold"] == "none"
    assert budget_record(spelled, nulled, configured_as="run config")["differs_from_package"] is False
    # Only "no target" is folded: a number is still a different budget from it.
    assert not same_budget(spelled, {**spelled, "threshold": 0.3})
