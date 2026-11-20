"""A training sequence can hold a step the evaluation allowed, images included.

The weights variant trains on its own rounds' trajectories. A step of one of
those trajectories is a prompt made mostly of screenshots -- one 1920x1080
screenshot is 2042 tokens of it -- followed by the action the target replied
with. The recipe carried ``max_length`` 4096, which is less than two
screenshots: every sample would have been a truncated prefix, and what
truncation removes is the end of the sequence, which is the action being
learned. Nothing in the run would have reported this; the loss on a truncated
prefix looks like a loss.

So the length is derived rather than chosen, and these tests hold the
derivation to the configuration it was derived from.
"""
import importlib
import json
import math
import os
from pathlib import Path

import pytest

CONFIG = Path(__file__).resolve().parents[1] / "examples/run_configs/self_osworld_weights_27b.json"
#: A staged copy of the base checkpoint, for the one number in this file that
#: is not ours to choose. Point it at the checkpoint directory or straight at
#: its ``preprocessor_config.json``; unset, the test that reads it skips.
CHECKPOINT_ENV = "RSI_OSWORLD_BASE_CHECKPOINT"
FRAGMENTS = Path(__file__).resolve().parents[1] / "examples/config_fragments"


def _module(name):
    package = "examples.task_packages.osworld_harness.adapters"
    return importlib.import_module(package + "." + name)


runner = _module("runner")


def config():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def evaluation_options():
    return config()["task_setup"]["options"]["evaluation"]["options"]


def settings(**overrides):
    options = evaluation_options()
    names = ("screen_width", "screen_height", "max_steps", "model_max_tokens", "history_steps")
    kwargs = {name: options[name] for name in names if name in options}
    return runner.RunnerSettings(
        vm_image="registry.example/vm@sha256:" + "b" * 64,
        env_image="registry.example/env@sha256:" + "c" * 64,
        path_to_vm="/data/vms/Ubuntu.qcow2", max_invalid_replies=None,
        **{**kwargs, **overrides})


# ------------------------------------------------------------------ the arithmetic
def test_one_screenshot_is_two_thousand_and_forty_two_tokens():
    """patch_size 16 x merge_size 2 = one token per 32x32 block, plus two delimiters."""
    assert runner.screenshot_tokens(1920, 1080) == 60 * 34 + 2


def test_a_side_that_is_not_a_multiple_of_the_cell_rounds_up():
    """The processor rounds each side up before it tokenizes, so 1080 costs 34 rows, not 33.75."""
    assert runner.screenshot_tokens(1920, 1088) == runner.screenshot_tokens(1920, 1080)
    assert runner.screenshot_tokens(1920, 1056) < runner.screenshot_tokens(1920, 1080)


def _processor_sizes(body):
    """``patch_size`` and ``merge_size`` out of a processor configuration.

    Top level for this checkpoint; the nested lookup is there because where a
    vision processor keeps these differs between model families, and a test
    that silently found neither would be a test that skipped.
    """
    def look(node):
        if not isinstance(node, dict):
            return None
        if "patch_size" in node and "merge_size" in node:
            return int(node["patch_size"]), int(node["merge_size"])
        for value in node.values():
            found = look(value)
            if found:
                return found
        return None

    return look(body)


def test_the_patch_and_merge_sizes_are_the_checkpoints_own():
    """Read off the checkpoint's own preprocessor_config.json, not written here.

    One visual token per ``patch_size * merge_size`` block is the only fact in
    this file that belongs to the base checkpoint rather than to this run's
    configuration, and the whole derivation -- 2042 tokens a screenshot, the
    40936-token step floor, the 65536 the recipe carries -- rests on it. Held
    as ``(16, 2)`` here it was a copy of someone else's number, and a copy
    agrees with the checkpoint only until the checkpoint changes.

    Needs the checkpoint on disk, so it skips without ``RSI_OSWORLD_BASE_CHECKPOINT``.
    Run it before a formal run on a base model this run has not used before;
    ``test_the_cell_size_is_the_one_the_rest_of_the_file_uses`` keeps the
    constants self-consistent in between.
    """
    staged = os.environ.get(CHECKPOINT_ENV)
    if not staged:
        pytest.skip("set " + CHECKPOINT_ENV + " to the base checkpoint to check its processor")
    path = Path(staged)
    if path.is_dir():
        path = path / "preprocessor_config.json"
    if not path.is_file():
        pytest.skip(CHECKPOINT_ENV + " does not hold a preprocessor_config.json")
    sizes = _processor_sizes(json.loads(path.read_text(encoding="utf-8")))
    assert sizes, "that preprocessor_config.json states no patch_size and merge_size"
    assert (runner.IMAGE_PATCH_SIZE, runner.IMAGE_MERGE_SIZE) == sizes, (
        "the checkpoint at %s tokenizes images at patch_size %d and merge_size %d, so one "
        "screenshot is not %d tokens and every length derived from it is wrong"
        % (path, sizes[0], sizes[1], runner.screenshot_tokens(1920, 1080)))


def test_the_cell_size_is_the_one_the_rest_of_the_file_uses():
    """So the constants and the token counts cannot drift apart separately.

    This runs without the checkpoint: it does not say the sizes are right, only
    that everything downstream follows from whatever they are.
    """
    cell = runner.IMAGE_PATCH_SIZE * runner.IMAGE_MERGE_SIZE
    assert cell > 0
    assert runner.screenshot_tokens(1920, 1080) == (
        math.ceil(1920 / cell) * math.ceil(1080 / cell) + runner.IMAGE_DELIMITER_TOKENS)


def test_a_screenshot_has_a_positive_size():
    with pytest.raises(ValueError, match="positive width and height"):
        runner.screenshot_tokens(0, 1080)


def test_the_floor_counts_every_screenshot_the_step_sends():
    """history_steps past screenshots plus the current one, each with its reply."""
    one = runner.screenshot_tokens(1920, 1080)
    floor = runner.step_token_floor(settings(history_steps=3, model_max_tokens=8192))
    assert floor == 4 * one + 4 * 8192


def test_no_history_is_one_screenshot_and_one_reply():
    one = runner.screenshot_tokens(1920, 1080)
    assert runner.step_token_floor(settings(history_steps=0, model_max_tokens=8192)) == one + 8192


def test_the_harness_text_is_added_when_it_is_known():
    base = runner.step_token_floor(settings())
    assert runner.step_token_floor(settings(), harness_tokens=1024) == base + 1024


# -------------------------------------------------- the configuration it must fit
def test_the_recipe_length_is_the_serving_context_of_the_arm_that_runs():
    """One number, in one place: the context the target is served with."""
    assert config()["training"]["recipe"]["max_length"] == evaluation_options()["serve"]["context"]


def bound():
    return config()["task_setup"]["options"]["evaluation"]["training_sequence_bound"]


def test_the_declared_bound_is_the_step_floor_this_file_computes():
    """The platform reads a headroom plus a cap; the sum has to be this floor.

    The headroom is the one number the platform cannot derive, so nothing on
    its side can catch a wrong one -- it would simply refuse, or fail to refuse,
    a recipe against a floor that was never this evaluation's. Here the floor
    is computable, so the declaration is checked against it: headroom plus the
    cap the harness enforces equals ``step_token_floor``.
    """
    declared = bound()["prompt_headroom_tokens"] + evaluation_options()["model_max_tokens"]
    assert declared == runner.step_token_floor(settings())


def test_the_declared_bound_does_not_declare_the_cap_the_harness_enforces():
    """``model_max_tokens`` is read, not declared: a second copy is a number nothing reads."""
    assert "output_cap_tokens" not in bound()


def test_the_declared_bound_states_every_value_that_moves_the_floor():
    """Each ``assumes`` entry is a field the floor really depends on, at its current value.

    Both of these enter ``step_token_floor``, and ``model_max_tokens`` enters it
    once for every step in the history as well as for the next reply, so a
    declaration that named neither would be two numbers with no arm attached.
    The loop proves the dependency rather than asserting it: change the value
    and the floor moves.
    """
    options = evaluation_options()
    assumed = bound()["assumes"]
    assert set(assumed) == {"model_max_tokens", "history_steps"}
    for name, value in assumed.items():
        assert options[name] == value, name
        moved = runner.step_token_floor(settings(**{name: value * 2}))
        assert moved != runner.step_token_floor(settings()), name


def test_the_recipe_length_holds_a_step_this_configuration_allows():
    """The point of the whole file: no step the evaluation permits gets cut in training."""
    assert config()["training"]["recipe"]["max_length"] >= runner.step_token_floor(settings())


def test_the_length_that_was_there_before_held_two_screenshots_and_nothing_else():
    """Recorded so the defect cannot come back as a plausible-looking small number.

    4096 is twelve tokens more than two screenshots: no third screenshot, no
    harness text and not one token of a reply. A four-screenshot step at 8192
    tokens of output needed ten times it.
    """
    one = runner.screenshot_tokens(1920, 1080)
    assert 2 * one < 4096 < 3 * one
    assert 4096 < 2 * one + 1024
    assert runner.step_token_floor(settings()) > 9 * 4096


def test_the_length_is_not_the_agents_to_change():
    """A sequence length derived from the evaluation is not a hyperparameter."""
    assert "/max_length" not in config()["training"]["mutable_fields"]


def test_the_thinking_arm_needs_a_longer_sequence_than_the_default_one():
    """Picking arm (b) is picking a longer training sequence, and this says so.

    The fragment raises the per-step output to 16384 and the serving context to
    131072; the floor rises with it, past the 65536 the recipe carries. A run
    that switched arms without raising max_length would be back to training on
    truncated steps, which is the thing this file exists to prevent.
    """
    fragment = json.loads((FRAGMENTS / "osworld_arm_thinking_on.json").read_text(encoding="utf-8"))
    options = fragment["task_setup"]["options"]["evaluation"]["options"]
    floor = runner.step_token_floor(settings(model_max_tokens=options["model_max_tokens"]))
    assert floor > config()["training"]["recipe"]["max_length"]
    assert floor <= options["serve"]["context"]


# ------------------------------- what the published round says about its own making
def test_the_round_facts_carry_what_produced_the_trajectories():
    """Training on a round needs the template, the thinking mode and the image size it ran with."""
    import inspect

    weights = _module("weights_evaluation")
    source = inspect.getsource(weights.OsWorldWeightsScorer._after_round)
    assert '"produced_by"' in source
    for key in ('"serving": self.serve.protocol()', '"sampling": self.settings.sampling()',
                '"history_steps"', '"screenshot"', '"max_step_tokens"', '"step_token_floor"'):
        assert key in source, key


def test_the_serving_protocol_says_which_thinking_mode_ran():
    """The one field a trajectory cannot be rebuilt without."""
    serving = _module("target_serving")
    settings = serving.ServeSettings(served_model="m", context=65536,
                                     image="registry.example/vllm@sha256:" + "d" * 64)
    assert settings.protocol()["thinking"] is None
    assert serving.ServeSettings(served_model="m", context=65536, thinking=False,
                                 image="registry.example/vllm@sha256:" + "d" * 64
                                 ).protocol()["thinking"] is False
