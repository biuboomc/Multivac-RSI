"""A round that measured nothing carries no gain, in either direction.

An OSWorld round can finish and still hold no information about the weights it
was supposed to measure: the desktop units can error, the tasks can run out of
their own time, and the served target can answer with text the harness cannot
read as an action -- the shape a model takes when reasoning suppression stops
working, where almost every reply is refused and the round scores near zero for
a reason that has nothing to do with the adapter.

Before this, such a round produced a low score like any other, and both things
that read a gain acted on it: promotion compared it with its base, and the
Agent was handed it as a steering signal. These tests hold the opposite rule --
an invalid round carries no ``overall_score_gain`` at all, so promotion has no
metric to read and stops; the Agent is given no signal; its base does not join
the mean later rounds are measured against; and a reference round that was
invalid writes no baseline for the rest of the run to be compared with.
"""
import importlib
import json
from pathlib import Path

import pytest


def _module(name):
    package = "examples.task_packages.osworld_harness.adapters"
    return importlib.import_module(package + "." + name)


weights_evaluation = _module("weights_evaluation")
runner_module = _module("runner")

RoundValidity = weights_evaluation.RoundValidity
GATE = "practice_n1_v1"
HELD_OUT = "domains_n3_v1"
FINGERPRINT = "f" * 64


def task(index, *, score=0.0, scored=True, steps=3, invalid=0, error=None, timed_out=False):
    return runner_module.TaskResult(category="os", task_id="t%d" % index, score=score, scored=scored,
                                    steps=steps, elapsed_s=1.0, error=error, invalid_replies=invalid,
                                    timed_out=timed_out)


def clean(count=10, *, score=0.0):
    return [task(index, score=score) for index in range(count)]


def adapter_dir(path: Path, rank: int = 8) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "r": rank, "lora_alpha": 2 * rank,
        "target_modules": ["q_proj", "v_proj"], "task_type": "CAUSAL_LM",
        "base_model_name_or_path": "base"}), encoding="utf-8")
    (path / "adapter_model.safetensors").write_bytes(b"adapter")
    return path


class FakeScorer:
    """Hands back the results each round was set up with, and pairs on demand."""

    baseline_reference = None

    def __init__(self, rounds, *, base_score=0.0):
        self.rounds = list(rounds)
        self.base_score = base_score
        self.last_serving = {"served_model": "osworld-target"}
        self.last_trajectories = {}
        self.last_paired = {}
        self.calls = []

    def facts_for(self, run_dir, name):
        """One round at a time in this fake, so its slots are that round's facts."""
        return dict(getattr(self, "last_" + name, None) or {})

    def __call__(self, candidate, *, baseline, run_dir, split, provenance=None, pair_base=False):
        self.calls.append({"split": split, "baseline": baseline, "pair_base": pair_base})
        self.last_paired = {}
        if pair_base:
            self.last_paired = {"served_model": "osworld-target-base", "tasks": 10,
                               "scored_tasks": 10, "agent_errors": 0,
                               "overall_score": self.base_score}
        return self.rounds.pop(0)

    def candidate_digest(self, path):
        return "c" * 64

    def base_digest(self, path):
        return "b" * 64


def adapter(tmp_path, *, scorer, paired_base_rounds=0, validity=None, baseline=None):
    return weights_evaluation.OsWorldWeightsAdapter(
        scorer, fingerprint=FINGERPRINT, splits=(GATE, HELD_OUT), gate_split=GATE,
        baseline_receipt_path=baseline if baseline is not None else tmp_path / "baseline.json",
        paired_base_rounds=paired_base_rounds,
        paired_state_path=tmp_path / "paired_rounds.json",
        round_validity=validity)


def score(one, tmp_path, *, split=GATE, purpose="candidate", round_name="r1"):
    target = {"split": split, "execution_context": {"purpose": purpose,
                                                    "candidate_sha256": "c" * 64}}
    return one.score(adapter_dir(tmp_path / "adapter"), target,
                     run_dir=tmp_path / "rounds" / round_name)


# ------------------------------------------------------------------ the criteria
def test_the_default_ceilings_are_the_three_the_round_is_judged_on():
    assert RoundValidity().protocol() == {"max_agent_error_rate": 0.2,
                                          "max_timed_out_rate": 0.3,
                                          "max_invalid_reply_rate": 0.2}


def test_a_configuration_may_switch_a_criterion_off():
    one = RoundValidity.from_option({"max_agent_error_rate": None})
    assert one.max_agent_error_rate is None
    # Every task erred and the round is still accepted: the run said so.
    verdict = one.verdict([task(index, error="boom") for index in range(10)])
    assert verdict["valid"] is True
    assert verdict["rates"]["agent_error_rate"] == 1.0


def test_an_unknown_or_impossible_ceiling_is_refused():
    with pytest.raises(ValueError, match="unknown fields"):
        RoundValidity.from_option({"max_error_rate": 0.1})
    with pytest.raises(ValueError, match="must be an object"):
        RoundValidity.from_option([0.1])
    with pytest.raises(ValueError, match="fraction from 0 to 1"):
        RoundValidity.from_option({"max_timed_out_rate": 1.5})
    with pytest.raises(ValueError, match="fraction from 0 to 1"):
        RoundValidity.from_option({"max_timed_out_rate": -0.1})
    # A boolean is an int in Python and would read as 1.0 or 0.0 here.
    with pytest.raises(ValueError, match="fraction from 0 to 1"):
        RoundValidity.from_option({"max_agent_error_rate": True})


def test_the_invalid_reply_rate_is_over_replies_and_not_over_tasks():
    """Over tasks it would saturate on one slip each, which is not the signal."""
    one_slip_each = [task(index, steps=9, invalid=1) for index in range(10)]
    rates = RoundValidity.rates(one_slip_each)
    assert rates["invalid_reply_rate"] == pytest.approx(0.1)
    assert RoundValidity().verdict(one_slip_each)["valid"] is True
    # The same tasks, but the harness could read almost nothing.
    refused = [task(index, steps=1, invalid=9) for index in range(10)]
    assert RoundValidity.rates(refused)["invalid_reply_rate"] == pytest.approx(0.9)


def test_a_round_whose_replies_were_mostly_refused_names_reasoning_suppression():
    verdict = RoundValidity().verdict([task(index, steps=1, invalid=9) for index in range(10)])
    assert verdict["valid"] is False
    assert len(verdict["reasons"]) == 1
    assert "invalid_reply_rate" in verdict["reasons"][0]
    assert "reasoning suppression" in verdict["reasons"][0]


def test_errors_and_timeouts_are_judged_separately():
    errors = RoundValidity().verdict([task(index, error="boom" if index < 3 else None)
                                      for index in range(10)])
    assert errors["valid"] is False and "agent_error_rate" in errors["reasons"][0]
    # Three of ten timing out is exactly the ceiling, which is accepted.
    at_ceiling = RoundValidity().verdict([task(index, timed_out=index < 3) for index in range(10)])
    assert at_ceiling["valid"] is True
    over = RoundValidity().verdict([task(index, timed_out=index < 4) for index in range(10)])
    assert over["valid"] is False and "timed_out_rate" in over["reasons"][0]


def test_a_round_with_no_results_is_refused_rather_than_called_clean():
    with pytest.raises(ValueError, match="no task results"):
        RoundValidity().verdict([])


# ------------------------------------------------------- what an invalid round does
def test_an_invalid_gate_round_carries_no_gain_so_promotion_has_nothing_to_read(tmp_path):
    spoiled = [task(index, error="boom" if index < 5 else None) for index in range(10)]
    one = adapter(tmp_path, scorer=FakeScorer([spoiled]))
    receipt = score(one, tmp_path)
    assert "overall_score_gain" not in receipt.metrics
    assert "overall_score" in receipt.metrics, "the round's own score is still reported"
    assert receipt.metadata["round_validity"]["valid"] is False
    assert receipt.metadata["pairing"]["gain_is_promotable"] is False
    assert receipt.metadata["gain_basis"].startswith("invalid_round: ")


def test_an_invalid_held_out_round_stops_the_final_comparison_too(tmp_path):
    """The final arms are where promotion is decided, so this is the costly case."""
    spoiled = [task(index, steps=1, invalid=9) for index in range(10)]
    one = adapter(tmp_path, scorer=FakeScorer([spoiled]))
    receipt = score(one, tmp_path, split=HELD_OUT, round_name="final")
    assert "overall_score_gain" not in receipt.metrics
    assert receipt.metadata["round_validity"]["valid"] is False


def test_a_valid_round_carries_the_criteria_it_was_accepted_under(tmp_path):
    one = adapter(tmp_path, scorer=FakeScorer([clean(score=0.4)], base_score=0.1))
    receipt = score(one, tmp_path)
    validity = receipt.metadata["round_validity"]
    assert validity["valid"] is True and validity["reasons"] == []
    assert validity["criteria"] == RoundValidity().protocol()
    assert receipt.metrics["overall_score_gain"] == pytest.approx(0.3)


def test_an_invalid_round_does_not_spend_the_paired_budget_or_join_the_mean(tmp_path):
    """Its base came out of the same spoiled conditions as its candidate pass.

    The count is how many usable noise measurements this run has made, so an
    invalid round leaves it where it was: the next round pairs again, and the
    mean a later steering signal is taken from holds only measured rounds.
    """
    spoiled = [task(index, error="boom" if index < 5 else None) for index in range(10)]
    scorer = FakeScorer([spoiled, clean(score=0.5), clean(score=0.5)], base_score=0.2)
    one = adapter(tmp_path, scorer=scorer, paired_base_rounds=2)
    score(one, tmp_path, round_name="spoiled")
    score(one, tmp_path, round_name="good-1")
    receipt = score(one, tmp_path, round_name="good-2")
    # Three rounds, all paired: the invalid one did not count towards the two.
    assert [call["pair_base"] for call in scorer.calls] == [True, True, True]
    assert receipt.metadata["pairing"]["paired"] is True
    stored = json.loads((tmp_path / "paired_rounds.json").read_text(encoding="utf-8"))
    assert stored["gate_rounds"] == 2
    assert stored["paired_bases"] == [0.2, 0.2], "only the measured rounds' bases are kept"


def test_a_later_steering_signal_is_taken_from_measured_rounds_only(tmp_path):
    spoiled = [task(index, steps=1, invalid=9) for index in range(10)]
    scorer = FakeScorer([clean(score=0.5), spoiled, clean(score=0.5)], base_score=0.2)
    one = adapter(tmp_path, scorer=scorer, paired_base_rounds=1)
    score(one, tmp_path, round_name="good")
    score(one, tmp_path, round_name="spoiled")
    receipt = score(one, tmp_path, round_name="steering")
    baseline = dict(receipt.metadata["pairing"]["steering_baseline"])
    baseline.pop("drift")
    assert baseline == {"kind": "mean_of_paired_bases", "n": 1, "value": 0.2}


def test_an_invalid_reference_round_writes_no_baseline_for_the_run_to_trust(tmp_path):
    """A bad baseline would be inside every later gain, so the run stops instead.

    Without the receipt the next candidate round refuses for want of a
    baseline, which is a loud stop rather than a run whose every number is
    measured against a round where the units erred.
    """
    spoiled = [task(index, error="boom" if index < 5 else None) for index in range(10)]
    baseline = tmp_path / "baseline.json"
    one = adapter(tmp_path, scorer=FakeScorer([spoiled]), baseline=baseline)
    receipt = score(one, tmp_path, purpose="reference", round_name="reference")
    assert receipt.metadata["round_validity"]["valid"] is False
    assert "overall_score_gain" not in receipt.metrics, "not even the zero of identity"
    assert not baseline.exists()


def test_a_valid_reference_round_still_writes_its_baseline(tmp_path):
    baseline = tmp_path / "baseline.json"
    one = adapter(tmp_path, scorer=FakeScorer([clean(score=0.1)]), baseline=baseline)
    receipt = score(one, tmp_path, purpose="reference", round_name="reference")
    assert receipt.metrics["overall_score_gain"] == 0.0
    stored = json.loads(baseline.read_text(encoding="utf-8"))
    assert stored["metrics"]["overall_score"] == pytest.approx(0.1)


# ----------------------------------------------------------- the configured plugin
def plugin_options(**overrides):
    """The smallest configuration that builds the weights evaluation plugin."""
    base = {
        "source": "osworld", "split": GATE, "harness_source": "target_harness",
        "base_model": "/models/base", "task_profiles": [GATE, HELD_OUT],
        "driver": {"kind": "openai_compatible", "base_url": "http://t.invalid/v1",
                   "model": "osworld-target", "timeout_s": 60},
        "driver_transport": {"kind": "budgeted_proxy", "bounds_plugin": "declared-api-limits"},
        "serve": {"image": "registry.example/vllm@sha256:" + "a" * 64, "context": 4096},
        "vm_image": "registry.example/vm@sha256:" + "b" * 64,
        "env_image": "registry.example/env@sha256:" + "c" * 64,
        "path_to_vm": "/data/vms/Ubuntu.qcow2",
        "container_compute": {"backend": "rjob-container",
                              "options": {"devices": ["container", "kvm"], "privileged": True}},
        "container_unit": {"image": "registry.example/dev@sha256:" + "d" * 64, "mem_gb": 16},
    }
    base.update(overrides)
    return base


def test_a_configuration_may_name_its_own_ceilings():
    one = weights_evaluation.OsWorldWeightsEvaluation(
        **plugin_options(round_validity={"max_agent_error_rate": 0.05}))
    assert one.round_validity.max_agent_error_rate == 0.05
    # The two it did not name keep their defaults.
    assert one.round_validity.max_timed_out_rate == 0.3
    assert weights_evaluation.OsWorldWeightsEvaluation(
        **plugin_options()).round_validity == RoundValidity()


@pytest.mark.parametrize("value", [{"max_errors": 1}, {"max_timed_out_rate": 2}, [], "strict"])
def test_the_plugin_refuses_ceilings_it_cannot_read(value):
    with pytest.raises(ValueError, match="round_validity"):
        weights_evaluation.OsWorldWeightsEvaluation(**plugin_options(round_validity=value))


def test_the_ceilings_are_part_of_the_protocol_a_fingerprint_covers():
    """Two runs that accepted different rounds did not measure one quantity."""
    strict = weights_evaluation.OsWorldWeightsEvaluation(
        **plugin_options(round_validity={"max_agent_error_rate": 0.05}))
    assert strict.round_validity.protocol() != RoundValidity().protocol()
    # ``prepare`` needs a prepared source tree; what is asserted here is that
    # the protocol dict it builds carries the ceilings, which is the thing a
    # fingerprint is taken over.
    import inspect

    source = inspect.getsource(weights_evaluation.OsWorldWeightsEvaluation.prepare)
    assert '"round_validity": self.round_validity.protocol()' in source
