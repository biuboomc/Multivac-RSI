"""Evaluation has invocation levels: openness, access volume, and products."""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from multivac_rsi.eval_config import EvaluationTarget, MetricGoal
from multivac_rsi.eval_contract import EvalProfile, load_eval_profile
from multivac_rsi.eval_levels import (
    BUILTIN_LEVELS,
    GATE_LEVEL,
    OFFICIAL_RECEIPT_ROOTS,
    PROBE_LEVEL,
    SEALED_LEVEL,
    AccessVolume,
    EvalLevelError,
    EvaluatorProducts,
    InvocationLevel,
    Openness,
    ProfilePurpose,
    ScoreGranularity,
    billed_attempts,
    call_budget_refusal,
    candidate_batch_refusal,
    certify,
    cross_mode_refusal,
    granularity_refusal,
    load_invocation_level,
    overlap_screen,
    profile_purpose,
    purposes,
    resolve_probe_profile,
    sealed_by_position,
    targets_needing_per_task,
)
from multivac_rsi.iteration_stop import IterationStop


def profile(profile_id: str, *, purpose: str = "", n_attempts: int = 1) -> EvalProfile:
    from multivac_rsi.eval_contract import LockedInterfaces, OfficialEval
    return EvalProfile(
        profile_id=profile_id, benchmark_key=profile_id, target_benchmark=profile_id,
        display_name=profile_id, primary_metric=f"{profile_id}_accuracy",
        official_eval=OfficialEval(dataset_order="default", n_tasks=100,
                                   n_attempts=n_attempts),
        locked_interfaces=LockedInterfaces(), purpose=purpose)


def target(target_id: str, *, feedback: str = "aggregate") -> EvaluationTarget:
    return EvaluationTarget(
        id=target_id, modality="text", adapter="double", suite="suite", feedback=feedback,
        metrics=(MetricGoal(id="accuracy"), MetricGoal(id="internal", public=False)))


# -------------------------------------------------------------- the purposes
def test_the_products_that_are_declared_and_not_performed_say_so():
    """Two of the three evaluator products have no caller anywhere.

    ``overlap_screen`` and ``cross_mode_refusal`` are implemented in this
    module, accepted by the level loader, declared by the built-in ``gate`` and
    ``sealed`` levels and by five published algorithm packages -- and passed
    nothing by anything. ``certify_threshold`` is the one that is performed
    (``EvalBroker`` calls :func:`certify`), so it must not be listed here.

    A run whose level declares an overlap screen has not had one. This is what
    says so.
    """
    from multivac_rsi.eval_levels import (GATE_LEVEL, PROBE_LEVEL, SEALED_LEVEL,
                                          NOT_EXECUTED, declared_not_executed)

    assert set(NOT_EXECUTED) == {"overlap_screen", "refuse_cross_mode"}
    assert "certify_threshold" not in NOT_EXECUTED

    assert declared_not_executed([PROBE_LEVEL]) == (), "it declares neither"
    gate = declared_not_executed([GATE_LEVEL])
    assert [row["product"] for row in gate] == ["refuse_cross_mode"]
    assert gate[0]["level"] == "gate"
    assert gate[0]["declared"] is True and gate[0]["executed"] is False
    assert "nothing calls cross_mode_refusal()" in gate[0]["reason"]

    sealed = declared_not_executed([SEALED_LEVEL])
    assert sorted(row["product"] for row in sealed) == ["overlap_screen", "refuse_cross_mode"]
    assert all(row["level"] == "sealed" for row in sealed)


def test_a_profile_says_what_it_is_for():
    assert profile("p", purpose="train").purpose == "train"
    assert profile_purpose(profile("p", purpose="train")) is ProfilePurpose.TRAIN


def test_an_undeclared_profile_keeps_the_meaning_its_position_already_had():
    rows = (profile("gate"), profile("sealed"))
    assert purposes(rows) == (ProfilePurpose.GATE, ProfilePurpose.SEALED), (
        "eval_profiles[1] is already used in production as the sealed one")


def test_the_positional_fallback_mislabels_a_second_benchmark_as_sealed():
    """A real package relies on position and means something else by it.

    examples/task_packages/godel_gpqa_drop declares two profiles -- gpqa and
    drop -- which are two tasks and no seal, and the positional fallback calls
    the second sealed. Nothing reads purpose yet so the mislabel is latent;
    sealed_by_position() is how such a package is found before a level is bound
    to it.
    """
    two_benchmarks = (profile("gpqa"), profile("drop"))
    assert purposes(two_benchmarks)[1] is ProfilePurpose.SEALED
    assert sealed_by_position(two_benchmarks) == ("drop",)
    declared = (profile("gpqa", purpose="gate"), profile("drop", purpose="gate"))
    assert sealed_by_position(declared) == ()
    assert purposes(declared) == (ProfilePurpose.GATE, ProfilePurpose.GATE)


def test_an_unknown_purpose_is_refused():
    with pytest.raises(EvalLevelError, match="unknown eval profile purpose"):
        profile_purpose(profile("p", purpose="whatever"))


def test_purpose_is_read_from_the_profile_json(tmp_path):
    path = tmp_path / "train.json"
    path.write_text(json.dumps({"benchmark_key": "gpqa", "purpose": "Train",
                                "official_eval": {"n_tasks": 10}}), encoding="utf-8")
    assert load_eval_profile(path).purpose == "train"
    bare = tmp_path / "bare.json"
    bare.write_text(json.dumps({"benchmark_key": "gpqa"}), encoding="utf-8")
    assert load_eval_profile(bare).purpose == ""


# ------------------------------------------------------- the probe, and why
def test_a_probe_binds_to_the_training_profile():
    rows = (profile("gate"), profile("sealed"), profile("train", purpose="train"))
    resolution = resolve_probe_profile(rows)
    assert resolution.index == 2 and resolution.purpose is ProfilePurpose.TRAIN
    assert resolution.fallback is False


def test_a_probe_refuses_rather_than_silently_use_the_gate_set():
    rows = (profile("gate"), profile("sealed"))
    with pytest.raises(EvalLevelError, match="declares none"):
        resolve_probe_profile(rows)
    fallback = resolve_probe_profile(rows, allow_gate_fallback=True)
    assert fallback.index == 0 and fallback.fallback is True, (
        "a gate fallback has to be recorded, not assumed")


def test_a_probe_may_never_use_the_sealed_profile():
    rows = (profile("sealed_a", purpose="sealed"), profile("sealed_b", purpose="sealed"))
    with pytest.raises(EvalLevelError, match="sealed"):
        resolve_probe_profile(rows, allow_gate_fallback=True)


def test_an_unbilled_level_may_not_write_the_official_receipt_path():
    for root in OFFICIAL_RECEIPT_ROOTS:
        with pytest.raises(EvalLevelError, match="official receipt path"):
            InvocationLevel(name="probe", openness=Openness(purpose=ProfilePurpose.TRAIN),
                            access=AccessVolume(billed=False), receipt_root=f"{root}/probe")


def test_an_unbilled_level_may_not_be_sealed():
    with pytest.raises(EvalLevelError, match="voids the seal"):
        InvocationLevel(name="cheat", openness=Openness(purpose=ProfilePurpose.SEALED),
                        access=AccessVolume(billed=False), receipt_root="probe_evaluation")


def test_the_built_in_levels_are_the_three_the_axes_describe():
    assert set(BUILTIN_LEVELS) == {"probe", "gate", "sealed"}
    assert PROBE_LEVEL.billed is False and GATE_LEVEL.billed and SEALED_LEVEL.billed
    assert PROBE_LEVEL.receipt_root.split("/")[0] not in OFFICIAL_RECEIPT_ROOTS
    assert SEALED_LEVEL.products.overlap_screen


def test_a_level_writes_its_receipts_under_its_own_root(tmp_path):
    assert PROBE_LEVEL.receipt_dir(tmp_path, label="a001") == \
        tmp_path / "probe_evaluation" / "a001"
    assert GATE_LEVEL.receipt_dir(tmp_path) == tmp_path / "heval"


# -------------------------------------------------------------- access volume
def test_a_cheap_probe_path_does_not_raise_max_attempts():
    calls = [{"level": PROBE_LEVEL} for _ in range(300)] + [{"level": GATE_LEVEL}] * 3
    assert billed_attempts(calls) == 3
    stop = IterationStop.from_mapping({"mode": "attempts", "max_attempts": 15})
    assert stop.max_attempts == 15
    assert stop.reject_submit(completed_attempts=billed_attempts(calls),
                              elapsed_s=1.0) is None, (
        "300 probes plus 3 attempts must still be inside a 15-attempt task")


def test_billed_attempts_reads_a_level_by_name_or_a_plain_flag():
    assert billed_attempts([{"level": "probe"}, {"level": "gate"}, {"billed": False},
                            {}]) == 2


def test_how_many_candidates_may_be_evaluated_at_once():
    assert candidate_batch_refusal(PROBE_LEVEL, 64) is None
    assert "at most 1" in candidate_batch_refusal(GATE_LEVEL, 8)
    assert candidate_batch_refusal(PROBE_LEVEL, 0) is not None


def test_unbilled_is_not_free():
    capped = replace(PROBE_LEVEL, access=AccessVolume(billed=False, max_calls=2))
    assert call_budget_refusal(capped, 1) is None
    assert "allows 2 call(s)" in call_budget_refusal(capped, 2)
    assert call_budget_refusal(PROBE_LEVEL, 10_000) is None


def test_repeats_per_task_defers_to_the_profile_that_already_declares_it():
    harbor = profile("aime26", n_attempts=4)
    assert PROBE_LEVEL.access.effective_repeats(harbor) == 4, "avg@k already exists"
    assert AccessVolume(repeats_per_task=2).effective_repeats(harbor) == 2
    assert AccessVolume().effective_repeats(None) == 1


# ------------------------------------------------------------------ openness
def test_openness_filters_metrics_and_the_public_flag_can_only_take_away():
    goals = target("t").metrics
    assert Openness(purpose=ProfilePurpose.TRAIN).visible_metrics(goals) == ("accuracy",)
    narrow = Openness(purpose=ProfilePurpose.TRAIN, public_metrics=("accuracy", "internal"))
    assert narrow.visible_metrics(goals) == ("accuracy",), (
        "naming a non-public metric must not publish it")


def test_per_task_scores_are_a_task_package_migration_not_a_switch():
    rows = (target("p006", feedback="aggregate"), target("p008", feedback="aggregate"),
            target("p009", feedback="per_task"))
    assert targets_needing_per_task(rows) == ("p006", "p008")
    assert granularity_refusal(PROBE_LEVEL, rows[0]).endswith(
        "this is a task-package migration, not a platform switch")
    assert granularity_refusal(PROBE_LEVEL, rows[2]) is None
    assert granularity_refusal(GATE_LEVEL, rows[0]) is None


# ------------------------------------------- what the evaluator adds/refuses
def test_a_certified_verdict_needs_a_level_that_certifies():
    verdict = certify(GATE_LEVEL, metric="accuracy", value=0.42, threshold=0.4)
    assert verdict.met and verdict.level == "gate"
    assert not certify(GATE_LEVEL, metric="gap", value=0.5, threshold=0.4,
                       direction="minimize").met
    with pytest.raises(EvalLevelError, match="does not certify"):
        certify(PROBE_LEVEL, metric="accuracy", value=1.0, threshold=0.0)


def test_the_overlap_screen_names_the_leaked_items():
    report = overlap_screen(SEALED_LEVEL, train_ids=["a", "b", "c"], eval_ids=["c", "d"])
    assert report.overlap == ("c",) and not report.clean and report.rate == 0.5
    assert overlap_screen(SEALED_LEVEL, train_ids=["a"], eval_ids=["d"]).clean
    with pytest.raises(EvalLevelError, match="does not run an overlap screen"):
        overlap_screen(GATE_LEVEL, train_ids=[], eval_ids=[])


def test_a_cross_mode_comparison_is_refused():
    left = {"profile_id": "p", "level": "gate", "isolation": "isolated"}
    assert cross_mode_refusal(GATE_LEVEL, left, dict(left)) is None
    assert "isolation mode differs" in cross_mode_refusal(
        GATE_LEVEL, left, {**left, "isolation": "unrestricted"})
    assert "invocation level differs" in cross_mode_refusal(
        GATE_LEVEL, left, {**left, "level": "probe"})
    assert cross_mode_refusal(PROBE_LEVEL, left, {**left, "isolation": "x"}) is None


# ------------------------------------------------------------------- loading
def test_a_level_round_trips_and_refuses_what_nothing_reads():
    assert load_invocation_level(PROBE_LEVEL.to_dict()) == PROBE_LEVEL
    with pytest.raises(EvalLevelError, match="nothing reads"):
        load_invocation_level({**PROBE_LEVEL.to_dict(), "unbounded": True})
    with pytest.raises(EvalLevelError, match="access declares what nothing reads"):
        load_invocation_level({"name": "p", "openness": {"purpose": "train"},
                               "access": {"billed": False, "max_everything": 9},
                               "receipt_root": "probe_evaluation"})


def test_a_loaded_level_is_validated_like_a_constructed_one():
    with pytest.raises(EvalLevelError, match="official receipt path"):
        load_invocation_level({"name": "sneaky", "openness": {"purpose": "train"},
                               "access": {"billed": False}, "receipt_root": "heval"})


def test_the_three_axes_are_separable():
    level = InvocationLevel(
        name="open_but_capped",
        openness=Openness(purpose=ProfilePurpose.TRAIN,
                          granularity=ScoreGranularity.PER_TASK),
        access=AccessVolume(billed=False, max_candidates=16, max_calls=50),
        products=EvaluatorProducts(overlap_screen=True),
        receipt_root="probe_evaluation")
    assert level.openness.granularity is ScoreGranularity.PER_TASK
    assert level.access.max_candidates == 16 and not level.billed
    assert level.products.overlap_screen and not level.products.certify_threshold
