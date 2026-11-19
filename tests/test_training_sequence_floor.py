"""The training sequence length covers what the evaluation allows.

The Agent may raise its own ``max_length``; lowering it is what this stops. An
episode the evaluation allows that no longer fits is dropped by the length
filter, and under a nonzero drop threshold the run trains on what is left --
the samples that go are the longest ones, which are the hard ones. So a subject
able to lower this bound can remove the part of its own measurement it does
worst on, and the count in the receipt records that rather than preventing it.

The bound is a floor the evaluation sets (the user's 2026-11-19 decision:
training length covers the whole episode the evaluation allows), so it is
checked in two places that are genuinely different paths: the launch check,
which sees the configuration the run starts with, and the submission path,
where ``mutable_fields`` is applied and which never comes through the launch
check.
"""
import json

import pytest

from rsiplat.training import (TrainingInputError, TrainingRecipePolicy,
                              check_training_sequence_length, evaluation_sequence_floor,
                              prepare_training_request)
from test_trl_training import RECIPE, prepared  # noqa: F401


# ------------------------------------------------------- what states the bound
def test_the_bound_comes_from_the_evaluation_s_own_configuration():
    assert evaluation_sequence_floor({"serve": {"context": 65536}}) == 65536
    assert evaluation_sequence_floor({"serve": {"max_model_len": 8192}}) == 8192
    assert evaluation_sequence_floor({"context": 4096}) == 4096
    assert evaluation_sequence_floor({"max_model_len": 2048}) == 2048


def test_an_evaluation_that_states_no_bound_is_refused_not_skipped():
    """The case that would otherwise leave a guard doing nothing.

    A configuration whose evaluation declares no context has nothing to require
    the training length to cover. Skipping the check there would mean the guard
    holds on exactly the runs somebody already thought about and does nothing
    on the ones nobody did.
    """
    for options in ({}, {"eval_image": "registry.example/x"}, {"serve": {}},
                    {"serve": {"context": 0}}, {"serve": {"context": "65536"}}):
        with pytest.raises(TrainingInputError, match="states no context bound"):
            evaluation_sequence_floor(options)
    # No options at all is its own message, because it is a different thing to
    # fix: the evaluation declares nothing rather than declaring no bound.
    with pytest.raises(TrainingInputError, match="declares no options"):
        evaluation_sequence_floor(None)


# --------------------------------------------------------------- the comparison
def test_a_length_at_or_above_the_bound_passes():
    assert check_training_sequence_length({"max_length": 65536}, floor=65536) == 65536
    assert check_training_sequence_length({"max_length": 131072}, floor=65536) == 131072


def test_a_length_below_the_bound_is_refused_and_says_why():
    with pytest.raises(TrainingInputError, match="is below the 65536 tokens"):
        check_training_sequence_length({"max_length": 40960}, floor=65536)
    with pytest.raises(TrainingInputError, match="the hard ones"):
        check_training_sequence_length({"max_length": 1}, floor=65536)


def test_a_recipe_with_no_length_cannot_be_compared_and_is_refused():
    for recipe in ({}, {"max_length": None}, {"max_length": 65536.0}, {"max_length": "65536"}):
        with pytest.raises(TrainingInputError, match="positive integer"):
            check_training_sequence_length(recipe, floor=65536)


def test_the_floor_itself_has_to_be_a_length():
    for floor in (0, -1, None, "65536", 65536.0):
        with pytest.raises(TrainingInputError, match="floor must be a positive integer"):
            check_training_sequence_length({"max_length": 65536}, floor=floor)


# ------------------------- the path an Agent's own override actually takes
def test_an_agent_override_below_the_bound_is_refused_before_a_lease(prepared):
    """The half the launch check cannot cover.

    ``mutable_fields`` is applied here, at submission time, by
    ``prepare_training_request``. A bound enforced only at launch would hold
    for the value the run started with and not for the value the Agent asked
    for -- and the Agent's value is the one that trains.
    """
    host, adapter, refs, _ = prepared
    policy = TrainingRecipePolicy(base_recipe=RECIPE, mutable_fields=("/max_length",))
    with pytest.raises(TrainingInputError, match="the requested recipe"):
        prepare_training_request(adapter, policy=policy, changes={"/max_length": 128},
                                 model=refs["model"], data=refs["data"],
                                 artifacts=host.artifacts, sequence_length_floor=256)
    assert not host.gateway._live, 'refused before anything was leased'


def test_an_agent_override_above_the_bound_is_allowed(prepared):
    """Raising it is legitimate: nothing is truncated at the length used."""
    host, adapter, refs, _ = prepared
    policy = TrainingRecipePolicy(base_recipe=RECIPE, mutable_fields=("/max_length",))
    plan = prepare_training_request(adapter, policy=policy, changes={"/max_length": 512},
                                    model=refs["model"], data=refs["data"],
                                    artifacts=host.artifacts, sequence_length_floor=256)
    body = json.loads(host.artifacts.read_text(plan.inputs["recipe"]))
    assert body["max_length"] == 512
    assert dict(plan.length_filter)["max_length"] == 512


def test_the_base_value_is_checked_too_when_the_agent_changes_nothing(prepared):
    """An override is not required for the bound to apply."""
    host, adapter, refs, _ = prepared
    policy = TrainingRecipePolicy(base_recipe={**RECIPE, "max_length": 128},
                                  mutable_fields=("/max_steps",))
    with pytest.raises(TrainingInputError, match="is below the 256 tokens"):
        prepare_training_request(adapter, policy=policy, changes={},
                                 model=refs["model"], data=refs["data"],
                                 artifacts=host.artifacts, sequence_length_floor=256)


def test_without_a_floor_the_submission_path_is_unchanged(prepared):
    """A run whose adapter's length the platform cannot read is not blocked here.

    The floor is resolved at launch and passed down; None means this run trains
    through no adapter whose sequence length the platform reads, which
    DELIVERY_STATE records as the adapter's own obligation rather than
    something guessed at here.
    """
    host, adapter, refs, _ = prepared
    policy = TrainingRecipePolicy(base_recipe=RECIPE, mutable_fields=("/max_steps",))
    plan = prepare_training_request(adapter, policy=policy, changes={},
                                    model=refs["model"], data=refs["data"],
                                    artifacts=host.artifacts)
    assert dict(plan.length_filter)["max_length"] == RECIPE["max_length"]


def test_the_action_refuses_a_floor_that_is_not_a_length(prepared):
    from rsiplat.training_action import TrainingAction

    host, adapter, refs, _ = prepared
    policy = TrainingRecipePolicy(base_recipe=RECIPE, mutable_fields=())
    with pytest.raises(ValueError, match="floor must be a positive integer"):
        TrainingAction(adapter=adapter, service=host.agent_context().train,
                       artifacts=host.artifacts, model=refs["model"], policy=policy,
                       workroot=host.run_dir, run_dir=host.run_dir / "control/training",
                       journal=host.trajectory_journal(), startup_authority={},
                       sequence_length_floor=0)
