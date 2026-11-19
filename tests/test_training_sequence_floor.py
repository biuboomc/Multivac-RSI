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


# --------------------- the bound is read where the server is actually told it
def test_the_bound_is_read_from_the_field_each_evaluation_enforces():
    """Four evaluations, four places, each one the number vLLM is handed.

    A canonical field would have been a bound nobody passes. Measured against
    the code that launches each server:

    * ``serve.context`` -- the OSWorld harness passes it as ``--max-model-len``
      in ``target_serving.py`` and then checks the served model's own card
      reports that number;
    * ``proxy.max_context`` -- harbor passes it as ``--max-model-len`` in
      ``harbor_weights.py``. This is the field the AIME runs really use, and a
      ``serve.context`` added to one of those configurations to satisfy this
      check would have gone unread;
    * ``candidate_service.server_args`` -- AISLE states it as the literal
      ``--max-model-len`` flag, and the list is handed to vLLM as it stands.
    """
    assert evaluation_sequence_floor({"serve": {"context": 65536}}) == 65536
    assert evaluation_sequence_floor({"proxy": {"max_context": 131072}}) == 131072
    assert evaluation_sequence_floor(
        {"candidate_service": {"server_args": ["--max-model-len", "131072",
                                               "--gpu-memory-utilization", "0.85"]}}) == 131072
    assert evaluation_sequence_floor({"serve": {"server_args": ["--max-model-len=8192"]}}) == 8192


def test_the_smallest_stated_bound_wins_when_a_configuration_states_several():
    """Whichever the server is told, an episode past the smallest is refused somewhere."""
    assert evaluation_sequence_floor(
        {"serve": {"context": 65536}, "proxy": {"max_context": 131072}}) == 65536


def test_a_model_length_flag_that_is_not_a_length_is_refused():
    with pytest.raises(TrainingInputError, match="is not a length"):
        evaluation_sequence_floor({"serve": {"server_args": ["--max-model-len", "lots"]}})


# ----------------------------------------- declining the bound, in writing
def test_a_run_may_decline_the_bound_only_in_writing():
    from rsiplat.training_launch import parse_sequence_length_floor

    assert parse_sequence_length_floor({}) is None
    declined = parse_sequence_length_floor(
        {"sequence_length_floor": {"applies": False, "reason": "a library comparison"}})
    assert declined == {"applies": False, "reason": "a library comparison"}


def test_declining_without_a_reason_is_refused():
    """A run that switches off a check has to say why, where a reader will find it."""
    from rsiplat.training_launch import parse_sequence_length_floor

    for body in ({"applies": False}, {"applies": False, "reason": ""},
                 {"applies": False, "reason": "   "}, {"applies": False, "reason": 7},
                 {"reason": "no applies key"}, "not an object", True):
        with pytest.raises(ValueError):
            parse_sequence_length_floor({"sequence_length_floor": body})


def test_there_is_no_form_that_supplies_a_number():
    """The bound belongs to the evaluation, not to the training block.

    A training block able to name its own floor would be naming the thing it is
    measured against, which is the same shape of mistake as a subject setting
    its own passing mark.
    """
    from rsiplat.training_launch import parse_sequence_length_floor

    for body in ({"applies": True, "reason": "x"}, {"applies": False, "reason": "x", "value": 4096},
                 {"value": 4096}):
        with pytest.raises(ValueError):
            parse_sequence_length_floor({"sequence_length_floor": body})


def test_the_agent_cannot_be_given_the_power_to_decline_it():
    """A mutable pointer into the decline would hand the subject the off switch.

    The bound exists to stop an Agent lowering what it trains on below what it
    is measured on. An Agent that could write ``sequence_length_floor`` would
    not need to lower max_length at all -- it would turn off the check instead,
    and every receipt would still look correct.
    """
    from rsiplat.training_launch import parse_sequence_length_floor

    for pointer in ("/sequence_length_floor", "/sequence_length_floor/applies",
                    "/sequence_length_floor/reason"):
        with pytest.raises(ValueError, match="cannot be a mutable field"):
            parse_sequence_length_floor({
                "sequence_length_floor": {"applies": False, "reason": "x"},
                "mutable_fields": [pointer]})


def test_the_committed_configuration_that_declines_gives_its_reason():
    """``val_gpqa_two_training_libraries`` is the one that declines, and says why."""
    import json
    from pathlib import Path

    from rsiplat.training_launch import parse_sequence_length_floor

    root = Path(__file__).resolve().parents[1] / "examples/run_configs"
    declining = {}
    for path in sorted(root.glob("*.json")):
        body = json.loads(path.read_text(encoding="utf-8"))
        training = body.get("training")
        if not isinstance(training, dict):
            continue
        out = parse_sequence_length_floor(training)
        if out is not None:
            declining[path.stem] = out["reason"]
    assert set(declining) == {"val_gpqa_two_training_libraries"}, (
        "a run declining this bound is a decision somebody should see, so the set of them is "
        "named here: %s" % sorted(declining))
    reason = declining["val_gpqa_two_training_libraries"]
    # Not a placeholder: it says what the run is and what the evaluation does.
    assert "two-library comparison" in reason
    assert "--max-model-len" in reason
    assert len(reason) > 120
