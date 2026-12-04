"""Training length has to hold one sample: prompt headroom + output cap.

The user's 2026-11-19 decision, revised: a training ``max_length`` covers the
prompt the evaluation may send plus the completion it may generate -- not the
served context. ``max_context`` is what a multi-turn session accumulates to
over many exchanges, while one training sample is one prompt and one reply, and
a 27B model cannot be trained at 131072 on a single H200 (the logits alone are
40-80 GiB). A floor set at the context was a floor no run on this hardware
could satisfy.

The Agent may raise its own ``max_length``; lowering it is what this stops. A
sample that no longer fits is dropped by the length filter, and under a nonzero
drop threshold the run trains on what is left -- the samples that go are the
longest ones, which are the hard ones. So a subject able to lower this bound can
remove the part of its own measurement it does worst on, and the count in the
receipt records that rather than preventing it.

Checked in two places that are genuinely different paths: the launch check,
which sees the configuration the run starts with, and the submission path, where
``mutable_fields`` is applied and which never comes through the launch check.
"""
import json
from pathlib import Path

import pytest

from multivac_rsi.training import (TrainingInputError, TrainingRecipePolicy,
                              check_training_sequence_length, evaluation_training_bound,
                              prepare_training_request)
from test_trl_training import RECIPE, prepared  # noqa: F401

CONFIGS = Path(__file__).resolve().parents[1] / "examples/run_configs"

#: An AISLE-shaped evaluation: the cap is the one declared-api-limits enforces.
AISLE = {"candidate_transport": {"options": {"max_output_tokens": 32768}}}
#: A harbor-shaped evaluation: the cap is the fixed completion allowance.
HARBOR = {"proxy": {"fixed": {"max_tokens": 32768}, "max_context": 131072, "max_prompt": 98304}}


class _StubCapPlugin:
    """Minimal evaluation plugin stub declaring an enforced output cap."""

    def __init__(self, path, who):
        self._path = path
        self._who = who

    def enforced_output_cap(self, options):
        node = options
        for key in self._path:
            node = node.get(key) if isinstance(node, dict) else None
        if type(node) is int and node > 0:
            return (node, f"{'.'.join(self._path)} (enforced by {self._who})")
        return None


_AISLE_PLUGIN = _StubCapPlugin(
    ("candidate_transport", "options", "max_output_tokens"),
    "the declared-api-limits bounds plugin",
)
_HARBOR_PLUGIN = _StubCapPlugin(
    ("proxy", "fixed", "max_tokens"),
    "harbor's token sampling proxy",
)
_OSWORLD_PLUGIN = _StubCapPlugin(
    ("model_max_tokens",),
    "the OSWorld harness's unit loop, as max_tokens on the model call",
)


#: A decline long enough to be an argument rather than a word.
DECLINE = ("nothing this evaluation states enters these numbers: the cap is read from the field "
           "the evaluation enforces and the headroom is one prompt's own length")


def _options(bound, **rest):
    """An evaluation declaration: the bound beside the plugin's own options.

    It cannot go *inside* ``options``: those become the evaluation plugin
    factory's keyword arguments, so a bound declared there would have to be a
    parameter of every plugin. The first attempt died exactly that way, with
    ``PlanHarnessEvaluation.__init__() got an unexpected keyword argument
    'training_sequence_bound'``.
    """
    bound = dict(bound)
    # A bound block has to say what it assumes, and most tests here are about
    # the sum rather than about the coupling declaration, so the helper fills
    # in the decline. The tests that are about the declaration build the block
    # without this helper.
    bound.setdefault("assumes", {"coupled": False, "reason": DECLINE})
    return {"plugin": "some-evaluation", "options": dict(rest),
            "training_sequence_bound": bound}


# ------------------------------------------------- the bound is a sum, not a context
def test_the_bound_is_the_prompt_headroom_plus_the_output_cap():
    out = evaluation_training_bound(_options({"prompt_headroom_tokens": 24576}, **HARBOR), plugin=_HARBOR_PLUGIN)
    assert out["floor"] == 24576 + 32768
    assert out["prompt_headroom_tokens"] == 24576
    assert out["output_cap_tokens"] == 32768


def test_the_served_context_is_not_the_bound():
    """The whole point of the revision.

    ``HARBOR`` states ``max_context`` 131072 and ``max_prompt`` 98304 as well.
    Those describe what a multi-turn session may accumulate to; one training
    sample is one prompt and one reply, so neither is what a sample has to
    hold, and a 27B model cannot be trained at 131072 on one H200 anyway.
    """
    out = evaluation_training_bound(_options({"prompt_headroom_tokens": 8192}, **HARBOR), plugin=_HARBOR_PLUGIN)
    assert out["floor"] == 8192 + 32768
    assert out["floor"] < HARBOR["proxy"]["max_context"]
    assert out["floor"] < HARBOR["proxy"]["max_prompt"]


# --------------------------- the output cap comes from where it is enforced
def test_the_output_cap_is_read_from_the_field_each_evaluation_enforces():
    """A cap declared where nothing reads it is a cap nothing obeys.

    * ``candidate_transport.options.max_output_tokens`` -- AISLE. The
      ``declared-api-limits`` bounds plugin builds ``DeclaredApiBound`` from it
      and refuses a request whose output allowance exceeds it.
    * ``proxy.fixed.max_tokens`` -- harbor. ``token_sampling_proxy`` subtracts
      it from the context to size the prompt it will accept.

    This ordering exists because the check already got this wrong once: the
    first resolver read ``serve.context`` while the AIME lane was passing
    ``proxy.max_context``, so a number added to satisfy the check would have
    been one nothing read.
    """
    aisle = evaluation_training_bound(_options({"prompt_headroom_tokens": 1024}, **AISLE), plugin=_AISLE_PLUGIN)
    assert aisle["output_cap_tokens"] == 32768
    assert "candidate_transport.options.max_output_tokens" in aisle["output_cap_from"]
    assert "declared-api-limits" in aisle["output_cap_from"]

    harbor = evaluation_training_bound(_options({"prompt_headroom_tokens": 1024}, **HARBOR), plugin=_HARBOR_PLUGIN)
    assert harbor["output_cap_tokens"] == 32768
    assert "proxy.fixed.max_tokens" in harbor["output_cap_from"]


def test_the_smallest_enforced_cap_wins_when_more_than_one_is_stated():
    class _MultiCapPlugin:
        def enforced_output_cap(self, options):
            found = [
                cap for cap in (
                    _AISLE_PLUGIN.enforced_output_cap(options),
                    _HARBOR_PLUGIN.enforced_output_cap(options),
                ) if cap is not None
            ]
            return min(found, key=lambda row: row[0]) if found else None

    out = evaluation_training_bound(_options(
        {"prompt_headroom_tokens": 1024},
        candidate_transport={"options": {"max_output_tokens": 8192}},
        proxy={"fixed": {"max_tokens": 32768}}), plugin=_MultiCapPlugin())
    assert out["output_cap_tokens"] == 8192


def test_a_declared_cap_is_taken_only_when_the_evaluation_states_none():
    out = evaluation_training_bound(_options(
        {"prompt_headroom_tokens": 1024, "output_cap_tokens": 4096}))
    assert out["floor"] == 1024 + 4096
    assert "declared here" in out["output_cap_from"]
    assert "states no completion cap of its own" in out["output_cap_from"]


def test_a_declared_cap_that_contradicts_the_enforced_one_is_refused():
    """Otherwise the declared number is one nothing reads -- the same defect again."""
    with pytest.raises(TrainingInputError, match="is one nothing reads"):
        evaluation_training_bound(_options(
            {"prompt_headroom_tokens": 1024, "output_cap_tokens": 4096}, **HARBOR),
            plugin=_HARBOR_PLUGIN)
    # Agreeing is fine: it is then documentation, not a second source of truth.
    out = evaluation_training_bound(_options(
        {"prompt_headroom_tokens": 1024, "output_cap_tokens": 32768}, **HARBOR),
        plugin=_HARBOR_PLUGIN)
    assert out["output_cap_tokens"] == 32768


# ------------------------------------- neither number may be missing or guessed
def test_an_evaluation_that_declares_no_bound_block_is_refused_not_skipped():
    """The case that would otherwise leave a guard doing nothing.

    Skipping the check here would mean the guard holds on exactly the runs
    somebody already thought about and does nothing on the ones nobody did.
    """
    for declaration in ({}, {"options": {"eval_image": "registry.example/x"}},
                        {"options": dict(HARBOR)},
                        {"options": {}, "training_sequence_bound": None},
                        {"options": {}, "training_sequence_bound": 57344}):
        with pytest.raises(TrainingInputError, match="does not declare training_sequence_bound"):
            evaluation_training_bound(declaration)
    with pytest.raises(TrainingInputError, match="declares no evaluation"):
        evaluation_training_bound(None)


def test_the_prompt_headroom_has_to_be_stated_and_be_a_token_count():
    """Nothing here can derive it, so there is no default to fall back on."""
    for headroom in (None, 0, -1, "24576", 24576.0, True):
        body = {"prompt_headroom_tokens": headroom} if headroom is not None else {}
        with pytest.raises(TrainingInputError, match="prompt_headroom_tokens has to be a positive"):
            evaluation_training_bound(_options(body, **HARBOR), plugin=_HARBOR_PLUGIN)


def test_an_evaluation_with_no_cap_anywhere_is_refused():
    with pytest.raises(TrainingInputError, match="states no completion cap"):
        evaluation_training_bound(_options({"prompt_headroom_tokens": 1024}))


def test_a_declared_cap_that_is_not_a_token_count_is_refused():
    for cap in (0, -1, "4096", 4096.0):
        with pytest.raises(TrainingInputError, match="output_cap_tokens has to be a positive"):
            evaluation_training_bound(_options(
                {"prompt_headroom_tokens": 1024, "output_cap_tokens": cap}))


def test_an_unknown_key_in_the_block_is_refused():
    """A misspelled key would otherwise be a number nobody reads, silently."""
    with pytest.raises(TrainingInputError, match="takes prompt_headroom_tokens"):
        evaluation_training_bound(_options(
            {"prompt_headroom_tokens": 1024, "prompt_headroom": 2048}, **HARBOR), plugin=_HARBOR_PLUGIN)


def test_the_bound_is_not_a_plugin_option():
    """Declared inside ``options`` it would reach the plugin's factory.

    ``configured.py`` allows it beside ``options`` and nowhere else, so a
    configuration that puts it in the wrong place is refused at load rather
    than at controller start -- which is where the first attempt failed.
    """
    from multivac_rsi.task_setups.configured import _keys

    _keys({"plugin": "p", "options": {}, "training_sequence_bound": {}},
          ("plugin", "options", "training_sequence_bound"), "evaluation")
    with pytest.raises(ValueError):
        _keys({"plugin": "p", "options": {}, "training_sequence_bounds": {}},
              ("plugin", "options", "training_sequence_bound"), "evaluation")


# --------------------------------------------------------------- the comparison
def test_a_length_at_or_above_the_bound_passes():
    bound = evaluation_training_bound(_options({"prompt_headroom_tokens": 1024}, **AISLE), plugin=_AISLE_PLUGIN)
    assert check_training_sequence_length({"max_length": 33792}, bound=bound) == 33792
    assert check_training_sequence_length({"max_length": 65536}, bound=bound) == 65536


def test_a_length_below_the_bound_is_refused_and_names_all_three_numbers():
    """The refusal has to show which half of the floor to argue with."""
    bound = evaluation_training_bound(_options({"prompt_headroom_tokens": 1024}, **AISLE), plugin=_AISLE_PLUGIN)
    with pytest.raises(TrainingInputError) as raised:
        check_training_sequence_length({"max_length": 8192}, bound=bound, where="training.recipe")
    text = str(raised.value)
    assert "is below the 33792 tokens" in text
    assert "1024 prompt headroom" in text
    assert "32768 output cap" in text
    assert "candidate_transport.options.max_output_tokens" in text
    assert "the hard ones" in text


def test_a_recipe_with_no_length_cannot_be_compared_and_is_refused():
    bound = evaluation_training_bound(_options({"prompt_headroom_tokens": 1024}, **AISLE), plugin=_AISLE_PLUGIN)
    for recipe in ({}, {"max_length": None}, {"max_length": 65536.0}, {"max_length": "65536"}):
        with pytest.raises(TrainingInputError, match="positive integer"):
            check_training_sequence_length(recipe, bound=bound)


def test_the_bound_itself_has_to_carry_a_floor():
    """A bare number is no longer the bound: the record carries the three values."""
    for bad in (0, -1, None, "57344", 57344, 57344.0, {}, {"floor": 0}, {"floor": "57344"}):
        with pytest.raises(TrainingInputError, match="carry a positive floor"):
            check_training_sequence_length({"max_length": 65536}, bound=bad)


# ------------------------- the path an Agent's own override actually takes
def test_an_agent_override_below_the_bound_is_refused_before_a_lease(prepared):
    """The half the launch check cannot cover.

    ``mutable_fields`` is applied here, at submission time, by
    ``prepare_training_request``. A bound enforced only at launch would hold for
    the value the run started with and not for the value the Agent asked for --
    and the Agent's value is the one that trains.
    """
    host, adapter, refs, _ = prepared
    policy = TrainingRecipePolicy(base_recipe=RECIPE, mutable_fields=("/max_length",))
    with pytest.raises(TrainingInputError, match="the requested recipe"):
        prepare_training_request(adapter, policy=policy, changes={"/max_length": 128},
                                 model=refs["model"], data=refs["data"],
                                 artifacts=host.artifacts,
                                 sequence_bound={"floor": 256, "prompt_headroom_tokens": 128,
                                                 "output_cap_tokens": 128,
                                                 "output_cap_from": "a test"})
    assert not host.gateway._live, 'refused before anything was leased'


def test_an_agent_override_above_the_bound_is_allowed(prepared):
    """Raising it is legitimate: nothing is truncated at the length used."""
    host, adapter, refs, _ = prepared
    policy = TrainingRecipePolicy(base_recipe=RECIPE, mutable_fields=("/max_length",))
    plan = prepare_training_request(adapter, policy=policy, changes={"/max_length": 512},
                                    model=refs["model"], data=refs["data"],
                                    artifacts=host.artifacts,
                                    sequence_bound={"floor": 256, "prompt_headroom_tokens": 128,
                                                    "output_cap_tokens": 128,
                                                    "output_cap_from": "a test"})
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
                                 artifacts=host.artifacts,
                                 sequence_bound={"floor": 256, "prompt_headroom_tokens": 128,
                                                 "output_cap_tokens": 128,
                                                 "output_cap_from": "a test"})


def test_without_a_bound_the_submission_path_is_unchanged(prepared):
    """A run whose adapter's length the platform cannot read is not blocked here.

    The bound is resolved at launch and passed down; None means this run trains
    through no adapter whose sequence length the platform reads, which
    DELIVERY_STATE records as the adapter's own obligation rather than something
    guessed at here.
    """
    host, adapter, refs, _ = prepared
    policy = TrainingRecipePolicy(base_recipe=RECIPE, mutable_fields=("/max_steps",))
    plan = prepare_training_request(adapter, policy=policy, changes={},
                                    model=refs["model"], data=refs["data"],
                                    artifacts=host.artifacts)
    assert dict(plan.length_filter)["max_length"] == RECIPE["max_length"]


def test_the_action_refuses_a_bound_that_carries_no_floor(prepared):
    from multivac_rsi.training_action import TrainingAction

    host, adapter, refs, _ = prepared
    policy = TrainingRecipePolicy(base_recipe=RECIPE, mutable_fields=())
    for bad in ({"floor": 0}, {}, 57344, [57344]):
        with pytest.raises(ValueError, match="positive integer floor"):
            TrainingAction(adapter=adapter, service=host.agent_context().train,
                           artifacts=host.artifacts, model=refs["model"], policy=policy,
                           workroot=host.run_dir, run_dir=host.run_dir / "control/training",
                           journal=host.trajectory_journal(), startup_authority={},
                           sequence_bound=bad)


# ------------------------------- the launch report carries the three numbers
AISLE_WEIGHTS = CONFIGS / "aisle_color_001_self_weights.json"


def _report(tmp_path, capsys, monkeypatch, path, extra):
    """``--check-plugins`` on an example, with ``extra`` overlaid."""
    from multivac_rsi.child_runs import merge_overlay
    from multivac_rsi.run_config import main
    from site_examples import site_patch

    name = (json.loads(path.read_text(encoding="utf-8"))["agent"].get("driver") or {}).get("api_key_env")
    if name:
        monkeypatch.setenv(name, "driver-key-for-the-check")
    patch = site_patch(path)
    patch = merge_overlay(patch, extra) if patch else extra
    overlay = tmp_path / "overlay.json"
    overlay.write_text(json.dumps([patch]), encoding="utf-8")
    code = main([str(path), "--check-plugins", "--overlay", str(overlay)])
    return code, json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def test_the_launch_report_states_the_three_numbers_the_comparison_used(tmp_path, capsys,
                                                                       monkeypatch):
    """A reader who disagrees with the floor needs to see which half to argue with.

    The prompt headroom is the half nothing here can verify, so the report has
    to name it rather than only the sum. The AISLE weights configuration trains
    at ``max_length`` 40960, which is exactly 8192 of prompt headroom plus the
    32768 completion cap ``declared-api-limits`` enforces -- a floor this run
    can actually satisfy on one H200, which the served context never was.
    """
    extra = {"task_setup": {"options": {"evaluation": {
        "training_sequence_bound": {"prompt_headroom_tokens": 8192}}}}}
    code, report = _report(tmp_path, capsys, monkeypatch, AISLE_WEIGHTS, extra)
    entry = (report.get("launch_readiness") or {}).get("training_sequence_length")
    assert entry, "the launch report has no training_sequence_length entry: %s" % sorted(report)
    assert entry["checked"] is True
    assert entry["floor"] == 40960
    assert entry["prompt_headroom_tokens"] == 8192
    assert entry["output_cap_tokens"] == 32768
    assert "candidate_transport.options.max_output_tokens" in entry["output_cap_from"]
    assert entry["declared"] == {"training.recipe": 40960}
    assert code == 0, report


def test_the_launch_report_records_a_decline_rather_than_an_absence(tmp_path, capsys, monkeypatch):
    """A declining run carries the decision, not a missing entry."""
    code, report = _report(tmp_path, capsys, monkeypatch,
                           CONFIGS / "val_gpqa_two_training_libraries.json", {})
    entry = (report.get("launch_readiness") or {}).get("training_sequence_length")
    assert entry, "the launch report has no training_sequence_length entry: %s" % sorted(report)
    assert entry["checked"] is False
    assert "two-library comparison" in entry["reason"]
    assert code == 0, report


# ----------------------------------------- declining the bound, in writing
def test_a_run_may_decline_the_bound_only_in_writing():
    from multivac_rsi.training_launch import parse_sequence_length_floor

    assert parse_sequence_length_floor({}) is None
    declined = parse_sequence_length_floor(
        {"sequence_length_floor": {"applies": False, "reason": "a library comparison"}})
    assert declined == {"applies": False, "reason": "a library comparison"}


def test_declining_without_a_reason_is_refused():
    """A run that switches off a check has to say why, where a reader will find it."""
    from multivac_rsi.training_launch import parse_sequence_length_floor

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
    from multivac_rsi.training_launch import parse_sequence_length_floor

    for body in ({"applies": True, "reason": "x"}, {"applies": False, "reason": "x", "value": 4096},
                 {"value": 4096}):
        with pytest.raises(ValueError):
            parse_sequence_length_floor({"sequence_length_floor": body})


def test_the_agent_cannot_be_given_the_power_to_decline_it():
    """A mutable pointer into the decline would hand the subject the off switch.

    An Agent that could write ``sequence_length_floor`` would not need to lower
    max_length at all -- it would turn off the check instead, and every receipt
    would still look correct.
    """
    from multivac_rsi.training_launch import parse_sequence_length_floor

    for pointer in ("/sequence_length_floor", "/sequence_length_floor/applies",
                    "/sequence_length_floor/reason"):
        with pytest.raises(ValueError, match="cannot be a mutable field"):
            parse_sequence_length_floor({
                "sequence_length_floor": {"applies": False, "reason": "x"},
                "mutable_fields": [pointer]})


def test_the_committed_configuration_that_declines_gives_its_reason():
    """``val_gpqa_two_training_libraries`` is the one that declines, and says why."""
    from multivac_rsi.training_launch import parse_sequence_length_floor

    declining = {}
    for path in sorted(CONFIGS.glob("*.json")):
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

    # The GPQA comparison declines permanently: its evaluation passes no
    # completion cap and no context, so there is nothing for a bound to be
    # drawn from.
    gpqa = declining["val_gpqa_two_training_libraries"]
    assert "two-library comparison" in gpqa
    assert len(gpqa) > 120

    # AIME26 was the second member of this set and declined only until the
    # distribution it was waiting for was measured. It landed on 2026-11-20, so
    # that configuration declares a bound now; a decline that outlives the
    # thing it was a placeholder for is what this set keeps out.
    assert "rsibench_aime26_weights_27b_self" not in declining, (
        "the measured headroom replaced that decline: see "
        "test_aime26_27b_self_configs.test_the_weights_run_declares_the_measured_prompt_headroom")


# ------------- the decline has two readers, and the bind sites are the other one
def test_a_declining_run_resolves_to_no_bound_at_the_bind_sites():
    """``launch_readiness`` is not the only reader of this decision.

    ``RunConfig.training_sequence_bound`` is what run_config.py:1956 and :2013
    pass to ``bind_configured_training``, and nothing wraps those calls. While
    only the launch check read the decline, the one run that declines it --
    ``val_gpqa_two_training_libraries``, whose GPQA evaluation declares no
    bound of its own -- passed ``--check-only`` and then raised
    TrainingInputError at startup, inside the argument expression.

    ``check_examples`` runs only ``launch_readiness``, so a sweep of every
    committed configuration could not show this.
    """
    from multivac_rsi.run_config import RunConfig
    from site_examples import site_patch

    path = CONFIGS / "val_gpqa_two_training_libraries.json"
    config = RunConfig.load(path, overlay=site_patch(path))
    body = json.loads(path.read_text(encoding="utf-8"))

    class Setup:
        evaluation_config = dict(body["task_setup"]["options"]["evaluation"])

    # Both halves of the trap: a readable trl length makes the resolution
    # happen at all, and the evaluation states no bound for it to find.
    assert config._lengths_the_platform_reads(), "the trl arm is what makes this reachable"
    assert config.training_sequence_bound(Setup()) is None


def test_a_run_that_does_not_decline_resolves_its_bound_through_the_same_method():
    """The positive half: the method still resolves a bound when one applies."""
    from multivac_rsi.run_config import RunConfig
    from site_examples import site_patch

    path = CONFIGS / "aisle_color_001_self_weights.json"
    config = RunConfig.load(path, overlay=site_patch(path))
    body = json.loads(path.read_text(encoding="utf-8"))
    declaration = dict(body["task_setup"]["options"]["evaluation"])
    # With the declaration a bound block has to carry; this test is about the
    # method that resolves the bound, not about the coupling declaration.
    declaration["training_sequence_bound"] = {"prompt_headroom_tokens": 8192,
                                              "assumes": {"coupled": False, "reason": DECLINE}}

    class Setup:
        evaluation_config = declaration

    out = config.training_sequence_bound(Setup())
    assert out["floor"] == 8192 + 32768
    assert out["output_cap_tokens"] == 32768


# ------------- a recipe the adapter refuses is refused at launch, not at submit
def _aisle():
    from multivac_rsi.run_config import RunConfig
    from site_examples import site_patch

    path = CONFIGS / "aisle_color_001_self_weights.json"
    return (RunConfig.load(path, overlay=site_patch(path)),
            json.loads(path.read_text(encoding="utf-8")))


def test_the_trl_adapter_really_refuses_a_recipe_without_a_drop_threshold():
    """So the stub below stands in for behaviour the real adapter has.

    ``max_dropped_fraction`` has no default on purpose: 0.0 fails the job on
    the first sample that does not fit, a positive fraction drops those samples
    and trains on the rest, and the platform cannot pick between them.
    """
    from multivac_rsi_trainers_builtin.trl import TrlSftAdapter

    adapter = _trl_adapter_without_threshold()
    with pytest.raises(TrainingInputError, match="max_dropped_fraction"):
        adapter._length_filter({"max_length": 40960})
    assert isinstance(adapter, TrlSftAdapter)


def _trl_adapter_without_threshold():
    """The committed AISLE adapter configuration, minus its drop threshold."""
    from multivac_rsi.training_runtime import training_adapter_from_config

    _, body = _aisle()
    config = {key: value for key, value in body["training"]["adapter_config"].items()
              if key != "max_dropped_fraction"}
    config["lease"] = {**dict(config.get("lease") or {}),
                       "image": "registry.example/trl@sha256:" + "a" * 64}
    return training_adapter_from_config(config)


def test_a_recipe_the_adapter_refuses_is_refused_at_launch(monkeypatch):
    """``_lengths_the_platform_reads`` used to swallow the refusal.

    The recipe then dropped out of the result entirely, so the launch report
    carried nothing about this configuration and the run went on to lease. The
    Agent's first ``train.submit`` was refused -- after the GPUs were held.
    Recorded rather than raised inside the method, because its value is also
    read where a raise would crash a bind site, which is what F1 was.
    """
    from multivac_rsi import launch_readiness as readiness

    config, body = _aisle()
    refusing = _trl_adapter_without_threshold()
    # The class, because RunConfig is a frozen dataclass.
    monkeypatch.setattr(type(config), "_training_adapters", lambda self: {"trl": refusing})

    class Setup:
        evaluation_config = dict(body["task_setup"]["options"]["evaluation"])

    problems = {}
    assert config._lengths_the_platform_reads(problems) == {}, "nothing readable is reported"
    assert "training.recipe" in problems
    assert "max_dropped_fraction" in problems["training.recipe"], problems
    with pytest.raises(readiness.LaunchRefusal, match="max_dropped_fraction"):
        config._check_training_sequence_length(Setup())


def test_a_readable_recipe_records_no_problem():
    """The same path on the configuration as committed: length read, nothing recorded."""
    config, _ = _aisle()
    problems = {}
    assert config._lengths_the_platform_reads(problems) == {"training.recipe": 40960}
    assert problems == {}


# ------------- the set of committed configurations, pinned so it cannot hide
def test_every_committed_trl_configuration_states_its_bound_or_declines_it():
    """A green test run and a green example sweep prove nothing about this on their own.

    139 tests passing while no committed configuration declared the bound were
    perfectly compatible facts: nothing looked at the configurations. So the
    set is named here, the same way the set of configurations that decline the
    bound is named.

    Any trl recipe that states ``max_length`` is measured against this bound
    before a lease, so its configuration has to do one of two things: declare
    the prompt headroom (and the output cap, where the evaluation states none),
    or decline the bound in writing with a reason. A configuration that does
    neither cannot launch, and which ones those are belongs in a test rather
    than in a surprised reading of a red example sweep.
    """
    from multivac_rsi.training import TrainingInputError, evaluation_training_bound
    from multivac_rsi.training_launch import parse_sequence_length_floor
    from test_training_length_filter import _trl_configs

    undeclared, declared, declining = {}, {}, []
    for path, _, recipe, where, _mutable in _trl_configs():
        if type(recipe.get("max_length")) is not int:
            continue  # states no length, so there is nothing to compare
        body = json.loads(path.read_text(encoding="utf-8"))
        if parse_sequence_length_floor(body.get("training") or {}) is not None:
            declining.append(path.stem)
            continue
        declaration = ((body.get("task_setup") or {}).get("options") or {}).get("evaluation") or {}
        package_ref = body.get("package")
        package_root = (path.parent / package_ref).resolve() if isinstance(package_ref, str) else None
        try:
            bound = evaluation_training_bound(declaration, package_root=package_root)
        except TrainingInputError as error:
            undeclared["%s %s" % (path.stem, where)] = str(error).split(";")[0]
            continue
        declared["%s %s" % (path.stem, where)] = (bound["floor"], recipe["max_length"])

    assert not undeclared, (
        "a trl recipe that states max_length is checked against this bound before any lease, so "
        "its configuration has to declare the bound or decline it in writing; these do neither "
        "and cannot launch: %s" % sorted(undeclared))
    # And a declared bound has to be one its own max_length meets, or the
    # configuration is declaring a floor it then fails.
    short = {name: pair for name, pair in declared.items() if pair[1] < pair[0]}
    assert not short, "declared a floor its own max_length does not meet: %s" % sorted(short.items())
    assert declared or declining, "nothing was examined, so this guard proved nothing"


# ------- the cap OSWorld enforces, and the assumption a declared headroom rests on
#: An OSWorld-shaped evaluation: the cap is what the unit loop hands the model.
OSWORLD = {"model_max_tokens": 8192, "history_steps": 3}


def test_the_output_cap_is_read_from_the_field_the_osworld_loop_enforces():
    """``unit_loop`` calls the model with ``max_tokens=request["model_max_tokens"]``.

    Before this, an OSWorld configuration would have had to declare its own
    8192 beside a field the harness already enforces -- a number nothing reads,
    which is the defect the first resolver had when it read ``serve.context``
    while the AIME lane passed ``proxy.max_context``.
    """
    out = evaluation_training_bound(_options({"prompt_headroom_tokens": 32744}, **OSWORLD), plugin=_OSWORLD_PLUGIN)
    assert out["output_cap_tokens"] == 8192
    assert out["floor"] == 32744 + 8192 == 40936
    assert "model_max_tokens" in out["output_cap_from"]
    assert "unit loop" in out["output_cap_from"]


def test_a_declared_headroom_may_state_what_it_assumed_and_it_is_checked():
    out = evaluation_training_bound(_options(
        {"prompt_headroom_tokens": 32744, "assumes": {"model_max_tokens": 8192}}, **OSWORLD),
        plugin=_OSWORLD_PLUGIN)
    assert out["assumes"] == {"model_max_tokens": 8192}
    assert out["floor"] == 40936


def test_an_assumption_the_evaluation_no_longer_satisfies_is_refused():
    """Headroom and cap are not independent when the prompt grows with the cap.

    OSWorld spends ``(history_steps + 1) * model_max_tokens`` on replies -- the
    ones in the history too -- so the thinking arm's real floor is 73704 while
    these declared numbers describe the 40936 arm. Reading the cap gets the
    platform to 49128, which still passes, so the number alone cannot catch
    this; the assumption can.
    """
    thinking = {"model_max_tokens": 16384, "history_steps": 3}
    with pytest.raises(TrainingInputError, match="says model_max_tokens is 8192"):
        evaluation_training_bound(_options(
            {"prompt_headroom_tokens": 32744, "assumes": {"model_max_tokens": 8192}}, **thinking),
            plugin=_OSWORLD_PLUGIN)
    # And this is the hole it covers: without the assumption the same arm passes
    # at a floor 24568 tokens short of what one of its steps can occupy.
    loose = evaluation_training_bound(_options({"prompt_headroom_tokens": 32744}, **thinking), plugin=_OSWORLD_PLUGIN)
    assert loose["floor"] == 49128
    assert loose["floor"] < 73704


def test_an_assumption_about_a_field_the_evaluation_does_not_state_is_refused():
    with pytest.raises(TrainingInputError, match="does not state"):
        evaluation_training_bound(_options(
            {"prompt_headroom_tokens": 1024, "assumes": {"history_steps": 3}}, **AISLE),
            plugin=_AISLE_PLUGIN)


def test_an_assumption_can_name_a_nested_field():
    out = evaluation_training_bound(_options(
        {"prompt_headroom_tokens": 1024, "assumes": {"proxy.fixed.max_tokens": 32768}}, **HARBOR),
        plugin=_HARBOR_PLUGIN)
    assert out["assumes"] == {"proxy.fixed.max_tokens": 32768}
    with pytest.raises(TrainingInputError, match="now says 32768"):
        evaluation_training_bound(_options(
            {"prompt_headroom_tokens": 1024, "assumes": {"proxy.fixed.max_tokens": 4096}},
            **HARBOR), plugin=_HARBOR_PLUGIN)


def test_a_malformed_assumption_block_is_refused():
    for bad in ({}, [], "model_max_tokens", 8192, {"": 1}):
        with pytest.raises(TrainingInputError, match="assumes"):
            evaluation_training_bound(_options(
                {"prompt_headroom_tokens": 32744, "assumes": bad}, **OSWORLD), plugin=_OSWORLD_PLUGIN)


# ------------------------------------------------- the declaration is required
def _bare(bound, **rest):
    """An evaluation declaration with exactly the bound block given, helper aside."""
    return {"plugin": "some-evaluation", "options": dict(rest), "training_sequence_bound": bound}


def test_a_bound_block_that_says_nothing_about_its_assumptions_is_refused():
    """Silence read like the decline below and meant either it or an open question.

    The OSWorld block is the case that made the difference visible: its
    headroom is right for the default arm and 24568 tokens short for the
    thinking one, and the two blocks -- the one that was computed under an arm
    and the one that depends on no arm -- looked identical as long as saying so
    was optional.
    """
    with pytest.raises(TrainingInputError, match="has to state assumes"):
        evaluation_training_bound(_bare({"prompt_headroom_tokens": 32744}, **OSWORLD), plugin=_OSWORLD_PLUGIN)


def test_a_block_may_decline_coupling_in_writing_and_the_decline_is_recorded():
    out = evaluation_training_bound(_bare(
        {"prompt_headroom_tokens": 1024, "assumes": {"coupled": False, "reason": DECLINE}}, **AISLE),
        plugin=_AISLE_PLUGIN)
    assert out["assumes"] == {"coupled": False, "reason": DECLINE}
    assert out["floor"] == 1024 + 32768


def test_a_decline_without_an_argument_in_it_is_refused():
    """The reason is the whole content of a decline: there is nothing else to check."""
    for bad in ({"coupled": False},
                {"coupled": False, "reason": ""},
                {"coupled": False, "reason": "n/a"},
                {"coupled": False, "reason": DECLINE, "model_max_tokens": 8192},
                {"coupled": True, "reason": DECLINE}):
        with pytest.raises(TrainingInputError, match="assumes"):
            evaluation_training_bound(_bare({"prompt_headroom_tokens": 1024, "assumes": bad}, **AISLE), plugin=_AISLE_PLUGIN)


def test_every_committed_bound_block_states_its_assumptions():
    """The configurations are where staleness bites, so the guard runs over them.

    A new weights configuration that copies a headroom from another one reddens
    here unless it says which arm that number belongs to, or says that it
    belongs to all of them and why.
    """
    import json

    found = []
    for config in sorted(CONFIGS.glob("*.json")):
        raw = json.loads(config.read_text(encoding="utf-8"))

        def walk(node):
            if isinstance(node, dict):
                if "training_sequence_bound" in node:
                    found.append((config.name, node["training_sequence_bound"]))
                for value in node.values():
                    walk(value)
            elif isinstance(node, list):
                for value in node:
                    walk(value)

        walk(raw)
    assert len(found) >= 2, "the guard would be vacuous without the committed bound blocks"
    for name, block in found:
        assumes = block.get("assumes")
        assert isinstance(assumes, dict) and assumes, name + " declares no assumes"
        if "coupled" in assumes:
            assert assumes["coupled"] is False and len(str(assumes.get("reason", "")).strip()) >= 40, name
        else:
            assert all(isinstance(key, str) and key for key in assumes), name


# ------------------------------------- plugin-declared output-cap protocol
def test_enforced_output_caps_constant_removed_from_training():
    from multivac_rsi import training

    assert not hasattr(training, "ENFORCED_OUTPUT_CAPS")
    source = Path(training.__file__).read_text(encoding="utf-8")
    assert "ENFORCED_OUTPUT_CAPS" not in source


def test_read_positive_int_path_helper():
    from multivac_rsi.training import read_positive_int_path

    assert read_positive_int_path({"a": {"b": 2048}}, ("a", "b")) == (2048, "a.b")
    for bad in (None, {}, {"a": {"b": 0}}, {"a": {"b": -1}}, {"a": {"b": True}},
                {"a": {"b": 2048.0}}, {"a": {"b": "2048"}}, {"a": [2048]}):
        assert read_positive_int_path(bad, ("a", "b")) is None


def test_custom_third_party_plugin_enforced_output_cap_via_entry_point(monkeypatch):
    from multivac_rsi.plugin_reference import metadata

    class ThirdPartyEvaluation:
        def __init__(self, **options): pass
        def prepare(self, context): return {}
        def bind(self, context, registry, workspace): pass
        def enforced_output_cap(self, options):
            from multivac_rsi.training import read_positive_int_path
            return read_positive_int_path(options, ("vendor", "generation", "max_tokens"))

    class FakeEntryPoint(metadata.EntryPoint):
        def load(self):
            return ThirdPartyEvaluation

    fake_ep = FakeEntryPoint(
        name="third-party-eval",
        value="third_party:ThirdPartyEvaluation [scorer]",
        group="multivac_rsi.task_evaluations",
    )
    orig = metadata.entry_points
    def fake_entry_points(**kwargs):
        eps = orig(**kwargs)
        group = kwargs.get("group")
        if group is None:
            return metadata.EntryPoints([*eps.select(group="multivac_rsi.task_evaluations"), fake_ep])
        if group == "multivac_rsi.task_evaluations":
            return metadata.EntryPoints([*eps, fake_ep])
        return eps

    monkeypatch.setattr(metadata, "entry_points", fake_entry_points)
    declaration = {
        "plugin": "third-party-eval",
        "options": {"vendor": {"generation": {"max_tokens": 6144}}},
        "training_sequence_bound": {
            "prompt_headroom_tokens": 2048,
            "assumes": {"coupled": False, "reason": DECLINE},
        },
    }
    bound = evaluation_training_bound(declaration)
    assert bound["output_cap_tokens"] == 6144
    assert bound["floor"] == 8192
    assert bound["output_cap_from"] == "vendor.generation.max_tokens"


def test_real_evaluation_plugins_implement_enforced_output_cap():
    from multivac_rsi.task_evaluation import resolve_task_evaluation
    from multivac_rsi_evals_harbor.harbor import HarborWeightsEvaluation
    from multivac_rsi_evals_harbor.harbor_harness import HarborHarnessEvaluation
    from multivac_rsi_evals_solvers.plan_weights import PlanWeightsEvaluation

    root = Path(__file__).resolve().parents[1]
    assert PlanWeightsEvaluation.enforced_output_cap(AISLE) == (
        32768,
        "candidate_transport.options.max_output_tokens (enforced by the declared-api-limits bounds plugin)",
    )
    assert HarborWeightsEvaluation.enforced_output_cap(HARBOR)[0] == 32768
    assert HarborHarnessEvaluation.enforced_output_cap(HARBOR)[0] == 32768

    osworld_entry, _ = resolve_task_evaluation(
        "osworld_weights=package:adapters:OsWorldWeightsEvaluation",
        {},
        package_root=root / "examples/task_packages/osworld_harness",
    )
    osworld_cls = osworld_entry.load()
    assert osworld_cls.enforced_output_cap({"model_max_tokens": 8192})[0] == 8192
    assert osworld_cls.enforced_output_cap({}) is None

    wildclaw_entry, _ = resolve_task_evaluation(
        "wildclawbench_openclaw_weights=package:adapters:WildClawBenchWeightsEvaluation",
        {},
        package_root=root / "examples/task_packages/wildclawbench_openclaw",
    )
    wildclaw_cls = wildclaw_entry.load()
    assert wildclaw_cls.enforced_output_cap({"model_max_tokens": 32768})[0] == 32768
    assert wildclaw_cls.enforced_output_cap({}) is None


@pytest.mark.parametrize("bad_return", [
    123,
    [4096, "field"],
    (4096,),
    (4096, "field", "extra"),
    (True, "field"),
    (0, "field"),
    (-5, "field"),
    (4096.0, "field"),
    ("4096", "field"),
    (4096, ""),
    (4096, "   "),
    (4096, None),
])
def test_malformed_enforced_output_cap_hook_return_fails_closed(bad_return):
    class BadPlugin:
        def enforced_output_cap(self, options):
            return bad_return

    declaration = _options({"prompt_headroom_tokens": 1024}, **HARBOR)
    with pytest.raises((ValueError, TypeError)):
        evaluation_training_bound(declaration, plugin=BadPlugin())


def test_non_callable_enforced_output_cap_attribute_fails_closed():
    class BadAttrPlugin:
        enforced_output_cap = 4096

    declaration = _options({"prompt_headroom_tokens": 1024}, **HARBOR)
    with pytest.raises(TypeError):
        evaluation_training_bound(declaration, plugin=BadAttrPlugin())


def test_run_config_forwards_plugin_and_package_root_to_evaluation_training_bound(monkeypatch):
    from types import SimpleNamespace
    from multivac_rsi import run_config, training

    calls = []
    def fake_bound(evaluation, *, plugin=None, package_root=None):
        calls.append((evaluation, plugin, package_root))
        return {"floor": 4096, "prompt_headroom_tokens": 1024, "output_cap_tokens": 3072, "output_cap_from": "stub"}

    monkeypatch.setattr(training, "evaluation_training_bound", fake_bound)
    sentinel_plugin = object()
    setup = SimpleNamespace(evaluation_config={"plugin": "stub", "options": {}}, _plugin=sentinel_plugin)
    cfg = SimpleNamespace(
        package=Path("/tmp/pkg"),
        training={"adapter": "trl", "recipe": {"max_length": 4096}},
        _evaluation_declaration=lambda s: s.evaluation_config,
        _bound_unavailable=lambda s: None,
    )
    assert run_config._readiness_bound(cfg, setup) == fake_bound(setup.evaluation_config, plugin=sentinel_plugin, package_root=cfg.package)
    calls.clear()
    res = run_config.RunConfig.training_sequence_bound(cfg, setup)
    assert res["floor"] == 4096
    assert calls == [(setup.evaluation_config, sentinel_plugin, Path("/tmp/pkg"))]
