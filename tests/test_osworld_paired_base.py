"""The gain promotion is decided on has both of its sides in one round.

Before this, a candidate's gain on the gate split was its score minus a
baseline measured in an *earlier* round -- the pre-Agent reference round, hours
or days before, on its own server and its own freshly booted VMs. Whatever
drifted in between was inside what the receipt called a gain, and the final
arms were compared across two rounds the same way.

An adapter round's server already answers for the base: vLLM serves the adapter
under the stable name and the base under ``<name>-base``. So the base can be
measured again inside the candidate's own round, at the cost of a second pass
over the task set and no second card. That difference -- candidate minus the
base of the same round -- is the one these tests hold, together with the two
rules that keep it honest: promotion reads only a paired difference, and a
round that could not pair says so in its receipt.
"""
import importlib
import json
from pathlib import Path

import pytest


def _module(name):
    package = "examples.task_packages.osworld_harness.adapters"
    return importlib.import_module(package + "." + name)


weights_evaluation = _module("weights_evaluation")
target_serving = _module("target_serving")
runner_module = _module("runner")

GATE = "practice_n1_v1"
HELD_OUT = "domains_n3_v1"
FINGERPRINT = "f" * 64


def full_checkpoint(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text('{"model_type":"qwen3_5"}', encoding="utf-8")
    (path / "model-00001-of-00001.safetensors").write_bytes(b"weights")
    return path


def adapter_dir(path: Path, rank: int = 8) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "r": rank, "lora_alpha": 2 * rank,
        "target_modules": ["q_proj", "v_proj"], "task_type": "CAUSAL_LM",
        "base_model_name_or_path": "base"}), encoding="utf-8")
    (path / "adapter_model.safetensors").write_bytes(b"adapter")
    return path


def results(*scores):
    """One TaskResult per score, each a distinct task."""
    return [runner_module.TaskResult(category="os", task_id="t%d" % index, score=score,
                                     scored=True, steps=3, elapsed_s=1.0)
            for index, score in enumerate(scores)]


class FakeScorer:
    """Scores whatever it is handed, and remembers how it was asked.

    The scorer's own lease, server and desktop are exercised in
    ``test_osworld_weights_pre_lease.py``; what is under test here is the
    policy above it -- which rounds pair, and what the difference is taken
    between.
    """

    baseline_reference = None

    def __init__(self, *, candidate_scores, base_scores=None):
        self.candidate_scores = candidate_scores
        self.base_scores = base_scores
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
            if self.base_scores is None:
                raise AssertionError("this fake was not given a base pass to run")
            base = results(*self.base_scores)
            self.last_paired = {
                "served_model": "osworld-target-base", "tasks": len(base),
                "scored_tasks": len(base), "agent_errors": 0,
                "overall_score": sum(self.base_scores) / len(self.base_scores)}
        return results(*self.candidate_scores)

    def candidate_digest(self, path):
        return "c" * 64

    def base_digest(self, path):
        return "b" * 64


def adapter(tmp_path, *, scorer, paired_base_rounds=0, state=True, baseline=None):
    return weights_evaluation.OsWorldWeightsAdapter(
        scorer, fingerprint=FINGERPRINT, splits=(GATE, HELD_OUT), gate_split=GATE,
        baseline_receipt_path=baseline if baseline is not None else tmp_path / "baseline.json",
        paired_base_rounds=paired_base_rounds,
        paired_state_path=(tmp_path / "paired_rounds.json") if state else None)


def score(one, tmp_path, *, split, purpose="candidate", candidate=None, round_name="r1"):
    target = {"split": split, "execution_context": {"purpose": purpose,
                                                    "candidate_sha256": "c" * 64}}
    run_dir = tmp_path / "rounds" / round_name
    return one.score(candidate or adapter_dir(tmp_path / "adapter"), target, run_dir=run_dir)


def stored_baseline(tmp_path, overall_score):
    """The pre-Agent reference round's receipt, which the steering signal reads."""
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps({
        "evaluator_fingerprint": FINGERPRINT, "metrics": {"overall_score": overall_score},
        "metadata": {"split": GATE}}), encoding="utf-8")
    return path


# ------------------------------------------------- which rounds pair, and which do not
def test_the_first_gate_rounds_measure_their_own_base(tmp_path):
    """Their spread is the only noise measurement this run makes of itself."""
    scorer = FakeScorer(candidate_scores=[1.0, 0.0, 0.0], base_scores=[0.0, 0.0, 0.0])
    one = adapter(tmp_path, scorer=scorer, paired_base_rounds=3)
    for index in range(3):
        receipt = score(one, tmp_path, split=GATE, round_name="r%d" % index)
        assert receipt.metadata["pairing"]["paired"] is True, "gate round %d was not paired" % index
    assert [call["pair_base"] for call in scorer.calls] == [True, True, True]


def test_a_later_gate_round_is_a_steering_signal_and_not_a_paired_difference(tmp_path):
    """The budget buys the noise measurement, not a paired difference every attempt.

    A later gate round still reports a gain, because the Agent needs something
    to turn on; the receipt says it is a steering signal, and promotion does
    not read it.
    """
    scorer = FakeScorer(candidate_scores=[1.0, 0.0, 0.0], base_scores=[0.0, 0.0, 0.0])
    one = adapter(tmp_path, scorer=scorer, paired_base_rounds=2,
                  baseline=stored_baseline(tmp_path, 0.1))
    for index in range(3):
        receipt = score(one, tmp_path, split=GATE, round_name="r%d" % index)
    pairing = receipt.metadata["pairing"]
    assert pairing["paired"] is False
    assert pairing["gain_is_promotable"] is False
    assert pairing["basis"].startswith("steering_signal")
    assert pairing["same_round_base"] is None
    # The mean of the two bases this run measured (both 0.0), not the stored
    # baseline receipt's 0.1: three measurements of the base on this split beat
    # one taken before the run started, and the signal keeps one scale.
    baseline = dict(pairing["steering_baseline"])
    assert baseline.pop("drift") is not None, "a run with a reference receipt reports the distance"
    assert baseline == {"kind": "mean_of_paired_bases", "n": 2, "value": 0.0}
    assert receipt.metrics["overall_score_gain"] == pytest.approx(1 / 3)
    assert [call["pair_base"] for call in scorer.calls] == [True, True, False]


def test_zero_pairs_every_gate_round(tmp_path):
    scorer = FakeScorer(candidate_scores=[1.0], base_scores=[0.0])
    one = adapter(tmp_path, scorer=scorer, paired_base_rounds=0)
    for index in range(4):
        receipt = score(one, tmp_path, split=GATE, round_name="r%d" % index)
        assert receipt.metadata["pairing"]["paired"] is True


def test_a_final_arm_is_paired_whatever_the_gate_budget_says(tmp_path):
    """Promotion is decided here, so this is the one round that may not go unpaired."""
    scorer = FakeScorer(candidate_scores=[1.0, 1.0, 0.0], base_scores=[1.0, 0.0, 0.0])
    one = adapter(tmp_path, scorer=scorer, paired_base_rounds=1,
                  baseline=stored_baseline(tmp_path, 0.0))
    score(one, tmp_path, split=GATE, round_name="gate-1")
    score(one, tmp_path, split=GATE, round_name="gate-2",
          candidate=adapter_dir(tmp_path / "adapter"))
    receipt = score(one, tmp_path, split=HELD_OUT, round_name="final")
    assert receipt.metadata["pairing"]["paired"] is True
    assert receipt.metadata["pairing"]["gain_is_promotable"] is True
    assert scorer.calls[-1]["pair_base"] is True


def test_the_pristine_arm_is_the_base_and_its_gain_is_zero_by_identity(tmp_path):
    """Not a zero that stands for "no change": the two sides are the same weights.

    Promotion reads ``overall_score_gain`` on both final arms, so the
    reference arm has to carry one. Its difference from the same-round base is
    zero because it *is* the base, and the receipt says so rather than leaving
    promotion to infer it.
    """
    scorer = FakeScorer(candidate_scores=[0.0, 1.0, 0.0])
    one = adapter(tmp_path, scorer=scorer, paired_base_rounds=3)
    receipt = score(one, tmp_path, split=HELD_OUT, purpose="reference",
                    candidate=full_checkpoint(tmp_path / "base"), round_name="pristine")
    assert receipt.metrics["overall_score_gain"] == 0.0
    assert receipt.metadata["pairing"]["paired"] is False
    assert receipt.metadata["pairing"]["gain_is_promotable"] is True
    assert receipt.metadata["pairing"]["basis"].startswith("base_round")
    assert scorer.calls[-1]["pair_base"] is False, "the base was served twice for nothing"


# ---------------------------------------------- what the difference is taken between
def test_the_paired_gain_is_the_difference_from_this_rounds_own_base(tmp_path):
    """The stored baseline is present and deliberately wrong, so it cannot pass by luck."""
    scorer = FakeScorer(candidate_scores=[1.0, 1.0, 0.0], base_scores=[1.0, 0.0, 0.0])
    one = adapter(tmp_path, scorer=scorer, paired_base_rounds=3,
                  baseline=stored_baseline(tmp_path, 0.9))
    receipt = score(one, tmp_path, split=GATE)
    assert receipt.metrics["overall_score"] == pytest.approx(2 / 3)
    assert receipt.metrics["overall_score_gain"] == pytest.approx(2 / 3 - 1 / 3)
    base = receipt.metadata["pairing"]["same_round_base"]
    assert base["overall_score"] == pytest.approx(1 / 3)
    assert base["served_model"] == "osworld-target-base"


def test_both_scores_are_in_the_receipt(tmp_path):
    """A difference nobody can take apart afterwards is not a measurement."""
    scorer = FakeScorer(candidate_scores=[1.0, 0.0], base_scores=[0.0, 0.0])
    receipt = score(adapter(tmp_path, scorer=scorer), tmp_path, split=HELD_OUT)
    assert receipt.metrics["overall_score"] == pytest.approx(0.5)
    assert receipt.metadata["pairing"]["same_round_base"]["overall_score"] == pytest.approx(0.0)
    assert receipt.metrics["overall_score_gain"] == pytest.approx(0.5)


def test_a_paired_round_with_no_base_measurement_is_refused(tmp_path):
    """Missing one side of the pair must stop the round, not fall back.

    The fallback is what this change exists to remove: a cross-round
    difference that promotion would read as a paired one.
    """
    class LosesTheBase(FakeScorer):
        def __call__(self, candidate, **kwargs):
            super().__call__(candidate, **kwargs)
            self.last_paired = {}
            return results(1.0, 0.0)

    scorer = LosesTheBase(candidate_scores=[1.0, 0.0], base_scores=[0.0, 0.0])
    one = adapter(tmp_path, scorer=scorer, paired_base_rounds=3,
                  baseline=stored_baseline(tmp_path, 0.0))
    with pytest.raises(ValueError, match="no same-round base measurement"):
        score(one, tmp_path, split=HELD_OUT)


def test_a_full_weights_candidate_carries_no_gain_at_all(tmp_path):
    """Served alone, it has no base card beside it; a zero here would be a claim.

    A receipt that declares ``overall_score_gain`` is then refused, which is
    the intended outcome: this arm cannot produce the quantity promotion reads.
    """
    scorer = FakeScorer(candidate_scores=[1.0, 0.0])
    one = adapter(tmp_path, scorer=scorer, paired_base_rounds=3)
    receipt = score(one, tmp_path, split=HELD_OUT,
                    candidate=full_checkpoint(tmp_path / "whole"))
    assert "overall_score_gain" not in receipt.metrics
    assert receipt.metadata["pairing"]["paired"] is False
    assert receipt.metadata["pairing"]["gain_is_promotable"] is False
    assert receipt.metadata["pairing"]["basis"].startswith("unpaired_full_weights_candidate")


# --------------------------------------------------------- counting the gate rounds
def test_the_count_survives_a_restarted_controller(tmp_path):
    """A resumed run would otherwise pair the first rounds again and call them the first."""
    scorer = FakeScorer(candidate_scores=[1.0], base_scores=[0.0])
    first = adapter(tmp_path, scorer=scorer, paired_base_rounds=2,
                    baseline=stored_baseline(tmp_path, 0.0))
    score(first, tmp_path, split=GATE, round_name="r0")
    score(first, tmp_path, split=GATE, round_name="r1")
    # A new process, a new adapter object, the same run directory.
    second = adapter(tmp_path, scorer=scorer, paired_base_rounds=2,
                     baseline=stored_baseline(tmp_path, 0.0))
    receipt = score(second, tmp_path, split=GATE, round_name="r2")
    assert receipt.metadata["pairing"]["paired"] is False
    assert json.loads((tmp_path / "paired_rounds.json").read_text())["gate_rounds"] == 3


def test_a_round_that_failed_leaves_the_paired_budget_where_it_was(tmp_path):
    class Fails(FakeScorer):
        def __call__(self, candidate, **kwargs):
            super().__call__(candidate, **kwargs)
            raise RuntimeError("the desktop never came up")

    scorer = Fails(candidate_scores=[1.0], base_scores=[0.0])
    one = adapter(tmp_path, scorer=scorer, paired_base_rounds=1)
    with pytest.raises(RuntimeError, match="never came up"):
        score(one, tmp_path, split=GATE, round_name="r0")
    assert not (tmp_path / "paired_rounds.json").exists()
    # The budget is intact, so the next round is still the first paired one.
    working = adapter(tmp_path, scorer=FakeScorer(candidate_scores=[1.0], base_scores=[0.0]),
                      paired_base_rounds=1)
    assert score(working, tmp_path, split=GATE, round_name="r1").metadata["pairing"]["paired"] is True


def test_an_unreadable_count_pairs_the_round(tmp_path):
    """The conservative answer costs a pass; the other one drops a measurement.

    Both halves of it: the round is paired, and the base it measures is the
    first entry of a state file that starts again from nothing.
    """
    (tmp_path / "paired_rounds.json").write_text("{not json", encoding="utf-8")
    scorer = FakeScorer(candidate_scores=[1.0], base_scores=[0.25])
    one = adapter(tmp_path, scorer=scorer, paired_base_rounds=1)
    assert score(one, tmp_path, split=GATE).metadata["pairing"]["paired"] is True
    assert json.loads((tmp_path / "paired_rounds.json").read_text())["paired_bases"] == [0.25]


def test_without_a_state_path_every_gate_round_pairs(tmp_path):
    """No counter is not "the budget is spent"."""
    scorer = FakeScorer(candidate_scores=[1.0], base_scores=[0.0])
    one = adapter(tmp_path, scorer=scorer, paired_base_rounds=1, state=False)
    for index in range(3):
        assert score(one, tmp_path, split=GATE,
                     round_name="r%d" % index).metadata["pairing"]["paired"] is True


# ------------------------------------------------------ what the second pass asks for
class FakeRunner:
    """Records what it was asked to evaluate, and scores nothing."""

    instances: list["FakeRunner"] = []

    def __init__(self, settings, *, source_root, containers):
        self.calls = []
        self.trajectories_written = 0
        self.trajectories_failed = 0
        self.trajectory_steps = 0
        FakeRunner.instances.append(self)

    def evaluate(self, harness_path, tasks, endpoint, *, record_dir=None, trajectory_root=None):
        self.calls.append({"model": endpoint, "record_dir": record_dir,
                           "trajectory_root": trajectory_root})
        return results(1.0, 0.0)


def paired_scorer(tmp_path, monkeypatch):
    """A scorer whose lease, server and endpoint are stood in for.

    What is under test is the second pass: which model it asks for, where its
    records go, and that it leaves no trajectory.
    """
    import contextlib

    FakeRunner.instances = []
    asked = []

    @contextlib.contextmanager
    def served(host, settings, weights, *, adapter=None, label=None, journal_fields=None):
        yield "http://served.invalid/v1", {"served_model": settings.served_model}

    @contextlib.contextmanager
    def leases(host, unit, *, count=1, label=None):
        """One task unit per degree of concurrency; this round asks for one."""
        yield [(object(), "lease-" + str(index + 1), object()) for index in range(count)]

    @contextlib.contextmanager
    def endpoint(host, driver, transport, *, base_url=None, model=None, purpose=None,
                 compute=None, lease=None):
        asked.append(model)
        yield model

    monkeypatch.setattr(weights_evaluation, "served_target", served)
    monkeypatch.setattr(weights_evaluation, "container_leases", leases)
    monkeypatch.setattr(weights_evaluation, "session_endpoint", endpoint)

    task_sets = target_serving.TaskSets({GATE: {"selection": (), "sha256": "a" * 64,
                                                "upstream_commit": "b" * 40}}, gate=GATE)
    harness = tmp_path / "harness"
    harness.mkdir(parents=True, exist_ok=True)
    (harness / "AGENTS.md").write_text("Observe before acting.\n", encoding="utf-8")
    base = full_checkpoint(tmp_path / "base")
    one = weights_evaluation.OsWorldWeightsScorer(
        object(), source_root=tmp_path, task_sets=task_sets, settings=object(),
        serve=target_serving.ServeSettings(image="registry.example/vllm@sha256:" + "a" * 64,
                                           context=4096, served_model="osworld-target",
                                           max_lora_rank=8, symmetric_lora=True),
        driver={"model": "osworld-target"}, driver_transport={}, harness_path=harness,
        base_model=base, candidate_authorizer=lambda *a: None,
        container_host=object(), container_unit={})
    # An adapter arm is served over the base the run bound, not a configured path.
    one.baseline_reference = base
    one.runner_factory = FakeRunner
    one._assert_inputs_unchanged = lambda split: None
    one.task_sets.of = lambda split: (object(), object())
    one._after_round = lambda *a, **k: None
    return one, asked


def test_the_second_pass_asks_this_rounds_own_base_card(tmp_path, monkeypatch):
    """One server, two names: the base needs no second card, only a second pass."""
    one, asked = paired_scorer(tmp_path, monkeypatch)
    one(adapter_dir(tmp_path / "adapter"), baseline=False, run_dir=tmp_path / "round",
        split=GATE, pair_base=True)
    assert asked == ["osworld-target", "osworld-target-base"]
    assert one.last_paired["served_model"] == "osworld-target-base"
    assert one.last_paired["overall_score"] == pytest.approx(0.5)


def test_the_base_pass_leaves_no_trajectory_and_its_records_go_elsewhere(tmp_path, monkeypatch):
    """It is not the evaluated session, and it is not this round's record count.

    An Agent that could read the Host's measurement of the model it is trying
    to beat would be reading the answer; and a record count inflated by the
    base pass would make a round look like it ran twice the tasks.
    """
    one, _ = paired_scorer(tmp_path, monkeypatch)
    one(adapter_dir(tmp_path / "adapter"), baseline=False, run_dir=tmp_path / "round",
        split=GATE, pair_base=True)
    candidate_run, base_run = FakeRunner.instances
    assert candidate_run is not base_run, "the base pass shared the candidate's counters"
    assert base_run.calls[0]["trajectory_root"] is None
    assert base_run.calls[0]["record_dir"] == tmp_path / "round" / weights_evaluation.PAIRED_BASE_DIR
    assert candidate_run.calls[0]["record_dir"] == tmp_path / "round"


def test_a_full_weights_arm_cannot_be_paired(tmp_path, monkeypatch):
    """There is no second name on its server, and a second pass over the same
    weights would be a repeat measurement -- which the configuration already has
    its own arm for."""
    one, _ = paired_scorer(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="needs an adapter candidate"):
        one(full_checkpoint(tmp_path / "whole"), baseline=False, run_dir=tmp_path / "round",
            split=GATE, pair_base=True)


# ----------------------------------------------------------- the configured option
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


@pytest.mark.parametrize("value", [-1, 1.5, "3", True, None])
def test_the_pairing_policy_must_be_a_count(value):
    with pytest.raises(ValueError, match="paired_base_rounds"):
        weights_evaluation.OsWorldWeightsEvaluation(**plugin_options(paired_base_rounds=value))


def test_a_configuration_can_ask_for_a_few_paired_rounds():
    one = weights_evaluation.OsWorldWeightsEvaluation(**plugin_options(paired_base_rounds=3))
    assert one.paired_base_rounds == 3
    # The default measures correctly rather than cheaply: a configuration that
    # cannot afford it says so.
    assert weights_evaluation.OsWorldWeightsEvaluation(**plugin_options()).paired_base_rounds == 0


def test_the_fingerprint_covers_how_the_gain_was_measured():
    """Two runs that paired different rounds did not measure the same quantity.

    This holds the fingerprint's sensitivity to the key. That ``prepare`` puts
    the key into the protocol at all is not asserted here -- it needs a real
    pinned OSWorld source tree -- and is checked by a configuration's
    ``--check-only``.
    """
    protocol = {"target_runtime": "osworld", "splits": {}, "serve": {}}
    assert (weights_evaluation.evaluator_fingerprint({**protocol, "paired_base_rounds": 3})
            != weights_evaluation.evaluator_fingerprint({**protocol, "paired_base_rounds": 0}))


# ------------------------------- what a later gate round is measured against
class VaryingBase(FakeScorer):
    """A different same-round base each paired round, so a mean is visible."""

    def __init__(self, *, candidate_scores, bases):
        super().__init__(candidate_scores=candidate_scores, base_scores=[0.0])
        self.bases = list(bases)

    def __call__(self, candidate, **kwargs):
        self.calls.append({"split": kwargs["split"], "baseline": kwargs["baseline"],
                           "pair_base": kwargs["pair_base"]})
        self.last_paired = {}
        if kwargs["pair_base"]:
            score = self.bases.pop(0)
            self.last_paired = {"served_model": "osworld-target-base", "tasks": 1,
                                "scored_tasks": 1, "agent_errors": 0, "overall_score": score}
        return results(*self.candidate_scores)


def test_a_later_gate_round_is_measured_against_the_mean_of_the_paired_bases(tmp_path):
    """Three measurements of the base on this split, not one taken before the run."""
    scorer = VaryingBase(candidate_scores=[1.0], bases=[0.2, 0.4, 0.6])
    one = adapter(tmp_path, scorer=scorer, paired_base_rounds=3,
                  baseline=stored_baseline(tmp_path, 0.9))
    for index in range(3):
        score(one, tmp_path, split=GATE, round_name="r%d" % index)
    receipt = score(one, tmp_path, split=GATE, round_name="r3")
    steering = receipt.metadata["pairing"]["steering_baseline"]
    assert steering["kind"] == "mean_of_paired_bases"
    assert steering["n"] == 3
    assert steering["value"] == pytest.approx(0.4)
    # 1.0 - mean(0.2, 0.4, 0.6); the stored baseline's 0.9 is deliberately
    # wrong, so reading it instead could not pass by luck.
    assert receipt.metrics["overall_score_gain"] == pytest.approx(0.6)
    assert "mean_of_paired_bases over 3 measurements" in receipt.metadata["gain_basis"]


def test_a_missing_base_makes_the_mean_over_the_rounds_that_have_one(tmp_path):
    """A run resumed from a state file that recorded fewer bases than rounds.

    The mean is over what was measured, and ``n`` says how many that was,
    rather than silently averaging in a round that left nothing.
    """
    (tmp_path / "paired_rounds.json").write_text(json.dumps(
        {"gate_rounds": 3, "paired_base_rounds": 3, "paired_bases": [0.2, 0.4]}), encoding="utf-8")
    scorer = FakeScorer(candidate_scores=[1.0], base_scores=[0.0])
    one = adapter(tmp_path, scorer=scorer, paired_base_rounds=3,
                  baseline=stored_baseline(tmp_path, 0.9))
    receipt = score(one, tmp_path, split=GATE, round_name="r3")
    steering = receipt.metadata["pairing"]["steering_baseline"]
    drift = steering.pop("drift")
    assert steering == {"kind": "mean_of_paired_bases", "n": 2, "value": pytest.approx(0.3)}
    # The stored baseline is 0.9 and the mean is 0.3: 0.6 apart, which is past
    # the threshold, so this run's bases have moved and the receipt says so.
    assert drift["drifted"] is True and drift["pre_agent_baseline"] == pytest.approx(0.9)
    assert receipt.metrics["overall_score_gain"] == pytest.approx(0.7)
    assert "over 2 measurements" in receipt.metadata["gain_basis"]


def test_with_no_paired_base_at_all_it_falls_back_and_says_so(tmp_path):
    """A run resumed from before the bases were recorded has none to average."""
    (tmp_path / "paired_rounds.json").write_text(json.dumps(
        {"gate_rounds": 3, "paired_base_rounds": 3}), encoding="utf-8")
    scorer = FakeScorer(candidate_scores=[1.0], base_scores=[0.0])
    one = adapter(tmp_path, scorer=scorer, paired_base_rounds=3,
                  baseline=stored_baseline(tmp_path, 0.25))
    receipt = score(one, tmp_path, split=GATE, round_name="r3")
    steering = receipt.metadata["pairing"]["steering_baseline"]
    assert steering == {"kind": "pre_agent_baseline_receipt", "n": 0,
                        "value": pytest.approx(0.25), "drift": None}
    assert receipt.metrics["overall_score_gain"] == pytest.approx(0.75)
    assert "pre_agent_baseline_receipt over 0 measurements" in receipt.metadata["gain_basis"]
    # The count is kept: a resume must not pair the first rounds over again.
    assert receipt.metadata["pairing"]["paired"] is False


def test_a_held_out_base_does_not_join_the_gate_rounds_mean(tmp_path):
    """The two splits are different task sets; their means are different quantities."""
    scorer = VaryingBase(candidate_scores=[1.0], bases=[0.2, 0.9, 0.4])
    one = adapter(tmp_path, scorer=scorer, paired_base_rounds=2,
                  baseline=stored_baseline(tmp_path, 0.9))
    score(one, tmp_path, split=GATE, round_name="g0")          # gate base 0.2
    score(one, tmp_path, split=HELD_OUT, round_name="final")   # held-out base 0.9
    score(one, tmp_path, split=GATE, round_name="g1")          # gate base 0.4
    receipt = score(one, tmp_path, split=GATE, round_name="g2")
    steering = receipt.metadata["pairing"]["steering_baseline"]
    assert steering["n"] == 2, "a held-out base was pooled into the gate rounds' mean"
    assert steering["value"] == pytest.approx(0.3)
    assert steering["drift"]["checked"] is True
    assert json.loads((tmp_path / "paired_rounds.json").read_text())["paired_bases"] == [0.2, 0.4]
    assert json.loads((tmp_path / "paired_rounds.json").read_text())["gate_rounds"] == 3


# ------------------------------------- whether this run's own base has moved
def test_a_base_that_stayed_put_is_not_flagged(tmp_path):
    """The flag has to be quiet when nothing moved, or it says nothing when it fires."""
    scorer = VaryingBase(candidate_scores=[1.0], bases=[0.20, 0.24, 0.22])
    one = adapter(tmp_path, scorer=scorer, paired_base_rounds=3,
                  baseline=stored_baseline(tmp_path, 0.20))
    for index in range(3):
        score(one, tmp_path, split=GATE, round_name="r%d" % index)
    receipt = score(one, tmp_path, split=GATE, round_name="r3")
    drift = receipt.metadata["pairing"]["steering_baseline"]["drift"]
    assert drift["drifted"] is False
    # mean(0.20, 0.24, 0.22) = 0.22, against a pre-Agent 0.20.
    assert drift["distance"] == pytest.approx(0.02)
    assert drift["threshold"] == weights_evaluation.BASE_DRIFT_THRESHOLD


def test_the_threshold_is_the_gate_splits_own_noise(tmp_path):
    """Comfortably under the threshold is not drift; comfortably over it is.

    Ten tasks at a base rate near 0.2 have a one-arm sd of 0.126, so two sigma
    is 0.25 and the threshold rounds that up: a distance smaller than that is
    inside what this split cannot tell from noise. The exact boundary is not
    asserted, and nothing should depend on it -- a distance is a float measured
    from two means, and which side of an equal comparison it lands on is not a
    fact about the run.
    """
    threshold = weights_evaluation.BASE_DRIFT_THRESHOLD
    for distance, drifted in ((threshold - 0.05, False), (threshold + 0.05, True)):
        room = tmp_path / ("at-%s" % drifted)
        room.mkdir()
        scorer = VaryingBase(candidate_scores=[1.0], bases=[0.5 + distance])
        one = adapter(room, scorer=scorer, paired_base_rounds=1,
                      baseline=stored_baseline(room, 0.5))
        score(one, room, split=GATE, round_name="r0")
        receipt = score(one, room, split=GATE, round_name="r1")
        drift = receipt.metadata["pairing"]["steering_baseline"]["drift"]
        assert drift["drifted"] is drifted, "distance %.3f" % distance


def test_a_run_with_no_readable_reference_receipt_still_steers(tmp_path):
    """The distance is unanswerable; the signal is not, and the run goes on."""
    (tmp_path / "paired_rounds.json").write_text(json.dumps(
        {"gate_rounds": 1, "paired_base_rounds": 1, "paired_bases": [0.3]}), encoding="utf-8")
    scorer = FakeScorer(candidate_scores=[1.0], base_scores=[0.0])
    missing = tmp_path / "no-such-baseline.json"
    one = adapter(tmp_path, scorer=scorer, paired_base_rounds=1, baseline=missing)
    receipt = score(one, tmp_path, split=GATE, round_name="r1")
    drift = receipt.metadata["pairing"]["steering_baseline"]["drift"]
    assert drift["checked"] is False and "baseline receipt" in drift["reason"]
    assert receipt.metrics["overall_score_gain"] == pytest.approx(0.7)


def test_nothing_is_gated_on_the_flag(tmp_path):
    """A drifting base still steers: the Agent needs something to turn on.

    The flag is a fact about the cluster in the receipt, not a stop. A run that
    halted on it would halt on the one thing the Agent cannot do anything
    about.
    """
    scorer = VaryingBase(candidate_scores=[1.0], bases=[0.9])
    one = adapter(tmp_path, scorer=scorer, paired_base_rounds=1,
                  baseline=stored_baseline(tmp_path, 0.1))
    score(one, tmp_path, split=GATE, round_name="r0")
    receipt = score(one, tmp_path, split=GATE, round_name="r1")
    assert receipt.metadata["pairing"]["steering_baseline"]["drift"]["drifted"] is True
    assert "overall_score_gain" in receipt.metrics
    assert receipt.metadata["pairing"]["gain_is_promotable"] is False
