"""Promotion direction and declared selection constraints (self_iteration.promotion).

A minimised metric (a colour error) is promoted when the candidate is lower, and
the recorded gain is positive when it is better. A declared constraint (a
violation count that may not rise) blocks promotion however large the gain.
"""
import json

import pytest

from multivac_rsi import self_iteration
from test_self_iteration import _harness, _host, _model


def _section(tmp_path, **promotion):
    if not (tmp_path / "harness0").exists():
        _harness(tmp_path / "harness0")
    model = _model(tmp_path / "model")
    raw = {"subject": "harness", "initial": {"model": model, "harness": "harness0"},
           "promotion": {"mode": "after_final", "reference": "generation_harness", **promotion}}
    return self_iteration.parse_section(raw, tmp_path)


def _promote(tmp_path, section, selected, reference):
    state = self_iteration.resolve_generation(section)
    host = _host(tmp_path / "run")
    self_iteration.begin(host, section, state)
    candidate = _harness(tmp_path / "candidate", "Plan in one jump, then refine.")
    record = self_iteration.promote(host, section, state, {"ok": True, "selected_attempt_id": "round-2",
        "metrics": {"selected": selected, "generation_harness": reference}}, candidate)
    saved = json.loads((host.run_dir / "control/self_iteration/promotion.json").read_text())
    assert saved == record
    return record


def test_a_minimised_metric_is_promoted_when_lower_and_its_gain_is_positive(tmp_path):
    section = _section(tmp_path, metric="mean_best_delta_e_2000", direction="minimize", min_delta=1.0)
    record = _promote(tmp_path, section, {"mean_best_delta_e_2000": 2.1}, {"mean_best_delta_e_2000": 3.5})
    assert record["promoted"] is True and record["gain"] == pytest.approx(1.4) and record["direction"] == "minimize"


def test_a_minimised_metric_that_rose_is_not_promoted(tmp_path):
    section = _section(tmp_path, metric="mean_best_delta_e_2000", direction="minimize", min_delta=1.0)
    record = _promote(tmp_path, section, {"mean_best_delta_e_2000": 3.9}, {"mean_best_delta_e_2000": 3.5})
    assert record["promoted"] is False and record["gain"] == pytest.approx(-0.4)


def test_the_default_direction_is_unchanged(tmp_path):
    section = _section(tmp_path, metric="accuracy", min_delta=0.0)
    assert "direction" not in section["promotion"] and "constraints" not in section["promotion"]
    record = _promote(tmp_path, section, {"accuracy": 0.85}, {"accuracy": 0.82})
    assert record["promoted"] is True and "direction" not in record and "constraints" not in record


def test_a_broken_constraint_blocks_promotion_whatever_the_gain(tmp_path):
    section = _section(tmp_path, metric="safe_pass_count", min_delta=0.0,
                       constraints=[{"metric": "violation_count", "direction": "minimize"}])
    record = _promote(tmp_path, section, {"safe_pass_count": 4, "violation_count": 2},
                      {"safe_pass_count": 0, "violation_count": 1})
    assert record["promoted"] is False and record["gain"] == 4
    assert record["reason"] == "selected candidate breaks the declared constraint on violation_count"
    assert record["constraints"] == [{"metric": "violation_count", "direction": "minimize", "max_worse": 0,
                                      "selected_value": 2, "reference_value": 1, "held": False}]
    assert not (tmp_path / "run/self_iteration/generation/harness").exists()


def test_a_held_constraint_lets_the_gain_decide(tmp_path):
    section = _section(tmp_path, metric="safe_pass_count", min_delta=0.0,
                       constraints=[{"metric": "violation_count", "direction": "minimize"}])
    record = _promote(tmp_path, section, {"safe_pass_count": 1, "violation_count": 1},
                      {"safe_pass_count": 0, "violation_count": 1})
    assert record["promoted"] is True and record["constraints"][0]["held"] is True


def test_slack_is_declared_not_assumed(tmp_path):
    section = _section(tmp_path, metric="safe_pass_count", min_delta=0.0,
                       constraints=[{"metric": "violation_count", "direction": "minimize", "max_worse": 1}])
    record = _promote(tmp_path, section, {"safe_pass_count": 2, "violation_count": 2},
                      {"safe_pass_count": 0, "violation_count": 1})
    assert record["promoted"] is True


def test_a_constraint_the_final_protocol_did_not_measure_is_an_error_not_a_pass(tmp_path):
    section = _section(tmp_path, metric="safe_pass_count", min_delta=0.0,
                       constraints=[{"metric": "violation_count", "direction": "minimize"}])
    with pytest.raises(ValueError, match="lacks the promotion metric violation_count"):
        _promote(tmp_path, section, {"safe_pass_count": 2}, {"safe_pass_count": 0})


@pytest.mark.parametrize("promotion, message", [
    ({"metric": "x", "direction": "down"}, "direction must be maximize or minimize"),
    ({"metric": "x", "constraints": {}}, "constraints must be a list"),
    ({"metric": "x", "constraints": [{"metric": "v"}]}, r"constraints\[0\].direction"),
    ({"metric": "x", "constraints": [{"metric": "v", "direction": "minimize", "max_worse": -1}]}, "max_worse"),
    ({"metric": "x", "constraints": [{"metric": "v", "direction": "minimize", "why": 1}]}, "unknown fields"),
    ({"metric": "x", "constraints": [{"metric": "v", "direction": "minimize"},
                                     {"metric": "v", "direction": "maximize"}]}, "distinct metric"),
])
def test_invalid_directions_and_constraints_are_refused(tmp_path, promotion, message):
    with pytest.raises(ValueError, match=message):
        _section(tmp_path, **promotion)


# ------------------------------------------------------- required floors (require)
def test_an_arm_below_a_required_floor_blocks_promotion_and_is_not_called_a_loss(tmp_path):
    """A round that measured too little is not a worse candidate, and does not read as one."""
    section = _section(tmp_path, metric="paired_scored_gain", min_delta=0.0,
                       require=[{"metric": "scored_task_rate", "min": 0.75}])
    record = _promote(tmp_path, section, {"paired_scored_gain": 0.15, "scored_task_rate": 0.5},
                      {"paired_scored_gain": 0.0, "scored_task_rate": 0.9})
    assert record["promoted"] is False and record["gain"] == pytest.approx(0.15)
    assert record["reason"] == "arm below required floor: selected scored_task_rate 0.5 below 0.75"
    assert "did not exceed" not in record["reason"]
    assert record["require"] == [{"metric": "scored_task_rate", "min": 0.75, "selected_value": 0.5,
                                  "reference_value": 0.9, "held": False}]


def test_the_reference_arm_is_held_to_the_same_floor(tmp_path):
    """A reference round nobody could measure cannot certify a candidate either."""
    section = _section(tmp_path, metric="paired_scored_gain", min_delta=0.0,
                       require=[{"metric": "scored_task_rate", "min": 0.75}])
    record = _promote(tmp_path, section, {"paired_scored_gain": 0.2, "scored_task_rate": 1.0},
                      {"paired_scored_gain": 0.0, "scored_task_rate": 0.25})
    assert record["promoted"] is False
    assert record["reason"] == "arm below required floor: generation_harness scored_task_rate 0.25 below 0.75"
    assert record["require"][0]["held"] is False


def test_both_arms_above_their_floors_promote_as_before(tmp_path):
    section = _section(tmp_path, metric="paired_scored_gain", min_delta=0.0834,
                       require=[{"metric": "scored_task_rate", "min": 0.75}])
    record = _promote(tmp_path, section, {"paired_scored_gain": 0.15, "scored_task_rate": 0.8},
                      {"paired_scored_gain": 0.0, "scored_task_rate": 0.9})
    assert record["promoted"] is True and record["reason"] == "selected candidate exceeded the reference"
    assert record["require"][0]["held"] is True


def test_a_floor_blocks_an_always_promotion_too(tmp_path):
    _harness(tmp_path / "harness0")
    section = self_iteration.parse_section(
        {"subject": "harness", "initial": {"model": _model(tmp_path / "model"), "harness": "harness0"},
         "promotion": {"mode": "always", "reference": "generation_harness", "metric": "accuracy",
                       "require": [{"metric": "scored_task_rate", "min": 0.75}]}}, tmp_path)
    record = _promote(tmp_path, section, {"accuracy": 0.9, "scored_task_rate": 0.5},
                      {"accuracy": 0.8, "scored_task_rate": 0.9})
    assert record["promoted"] is False and record["reason"].startswith("arm below required floor")


def test_a_run_without_require_records_nothing_new(tmp_path):
    section = _section(tmp_path, metric="accuracy", min_delta=0.0)
    record = _promote(tmp_path, section, {"accuracy": 0.9}, {"accuracy": 0.8})
    assert record["promoted"] is True and "require" not in record and "require" not in section["promotion"]


def _promote_repeats(tmp_path, section, selected, reference, repeats):
    """Promote on a final protocol that measured each label several times."""
    state = self_iteration.resolve_generation(section)
    host = _host(tmp_path / "run")
    self_iteration.begin(host, section, state)
    candidate = _harness(tmp_path / "candidate", "Plan in one jump, then refine.")
    return self_iteration.promote(host, section, state, {
        "ok": True, "selected_attempt_id": "round-2", "repeats": len(repeats["selected"]),
        "metrics": {"selected": selected, "generation_harness": reference},
        "metric_repeats": repeats}, candidate)


def test_a_floor_is_checked_against_every_repeat_not_their_mean(tmp_path):
    """A repeat that did not measure enough did not, however well the others went."""
    section = _section(tmp_path, metric="paired_scored_gain", min_delta=0.0,
                       require=[{"metric": "scored_task_rate", "min": 0.75}])
    # The mean clears the floor -- (1.0 + 1.0 + 0.5) / 3 = 0.8333 -- and the
    # third repeat does not, which is the case a mean cannot express.
    record = _promote_repeats(
        tmp_path, section,
        {"paired_scored_gain": 0.2, "scored_task_rate": 0.8333333333333334},
        {"paired_scored_gain": 0.0, "scored_task_rate": 1.0},
        {"selected": [{"paired_scored_gain": 0.2, "scored_task_rate": 1.0},
                      {"paired_scored_gain": 0.2, "scored_task_rate": 1.0},
                      {"paired_scored_gain": 0.2, "scored_task_rate": 0.5}],
         "generation_harness": [{"paired_scored_gain": 0.0, "scored_task_rate": 1.0}] * 3})
    assert record["promoted"] is False
    assert record["reason"] == ("arm below required floor: selected scored_task_rate 0.5 "
                               "below 0.75 (repeat 3)")
    assert record["require"][0]["held"] is False and record["require"][0]["checked_repeats"] == 3
    # The recorded values stay the means, which is what the gain is judged on.
    assert record["require"][0]["selected_value"] == pytest.approx(0.8333333333333334)


def test_every_repeat_above_the_floor_promotes_on_the_mean_gain(tmp_path):
    section = _section(tmp_path, metric="paired_scored_gain", min_delta=0.1,
                       require=[{"metric": "scored_task_rate", "min": 0.75}])
    record = _promote_repeats(
        tmp_path, section,
        {"paired_scored_gain": 0.2, "scored_task_rate": 0.9},
        {"paired_scored_gain": 0.0, "scored_task_rate": 0.9},
        {"selected": [{"paired_scored_gain": 0.3, "scored_task_rate": 0.8},
                      {"paired_scored_gain": 0.1, "scored_task_rate": 1.0}],
         "generation_harness": [{"paired_scored_gain": 0.0, "scored_task_rate": 0.9}] * 2})
    assert record["promoted"] is True and record["gain"] == pytest.approx(0.2)
    assert record["require"][0]["held"] is True and record["require"][0]["checked_repeats"] == 2


def test_a_reference_repeat_below_the_floor_also_blocks(tmp_path):
    section = _section(tmp_path, metric="paired_scored_gain", min_delta=0.0,
                       require=[{"metric": "scored_task_rate", "min": 0.75}])
    record = _promote_repeats(
        tmp_path, section,
        {"paired_scored_gain": 0.5, "scored_task_rate": 1.0},
        {"paired_scored_gain": 0.0, "scored_task_rate": 0.875},
        {"selected": [{"paired_scored_gain": 0.5, "scored_task_rate": 1.0}] * 2,
         "generation_harness": [{"paired_scored_gain": 0.0, "scored_task_rate": 1.0},
                                {"paired_scored_gain": 0.0, "scored_task_rate": 0.75 - 1e-9}]})
    assert record["promoted"] is False
    assert "generation_harness scored_task_rate" in record["reason"] and "(repeat 2)" in record["reason"]


def test_a_required_metric_missing_from_one_repeat_is_a_configuration_error(tmp_path):
    section = _section(tmp_path, metric="paired_scored_gain", min_delta=0.0,
                       require=[{"metric": "scored_task_rate", "min": 0.75}])
    with pytest.raises(ValueError, match="repeat 2 of 'selected' lacks the required metric"):
        _promote_repeats(
            tmp_path, section,
            {"paired_scored_gain": 0.2, "scored_task_rate": 0.9},
            {"paired_scored_gain": 0.0, "scored_task_rate": 0.9},
            {"selected": [{"paired_scored_gain": 0.2, "scored_task_rate": 0.9},
                          {"paired_scored_gain": 0.2}],
             "generation_harness": [{"paired_scored_gain": 0.0, "scored_task_rate": 0.9}] * 2})


def test_a_required_metric_missing_from_an_arm_is_a_configuration_error(tmp_path):
    section = _section(tmp_path, metric="accuracy", min_delta=0.0,
                       require=[{"metric": "scored_task_rate", "min": 0.75}])
    with pytest.raises(ValueError, match="required metric scored_task_rate"):
        _promote(tmp_path, section, {"accuracy": 0.9}, {"accuracy": 0.8})


@pytest.mark.parametrize("require,message", [
    ({}, "must be a non-empty list"),
    ([], "must be a non-empty list"),
    (["scored_task_rate"], "must be an object"),
    ([{"metric": "scored_task_rate", "min": 0.75, "max": 1}], "unknown fields: max"),
    ([{"metric": "", "min": 0.75}], "must name a distinct metric"),
    ([{"metric": "a", "min": 0.75}, {"metric": "a", "min": 0.5}], "must name a distinct metric"),
    ([{"metric": "a", "min": True}], "min must be a number"),
    ([{"metric": "a", "min": "0.75"}], "min must be a number"),
])
def test_a_malformed_floor_is_refused(tmp_path, require, message):
    with pytest.raises(ValueError, match=message):
        _section(tmp_path, metric="accuracy", min_delta=0.0, require=require)


def test_a_floor_needs_the_reference_label(tmp_path):
    _harness(tmp_path / "harness0")
    raw = {"subject": "harness", "initial": {"model": _model(tmp_path / "model"), "harness": "harness0"},
           "promotion": {"mode": "always", "require": [{"metric": "scored_task_rate", "min": 0.75}]}}
    with pytest.raises(ValueError, match="needs the reference label"):
        self_iteration.parse_section(raw, tmp_path)


# --------------------------------------------------------------------------
# whether the round measured enough to be compared at all
# --------------------------------------------------------------------------
def test_a_failed_floor_is_a_field_on_the_record_not_only_a_sentence(tmp_path):
    section = _section(tmp_path, metric="paired_scored_gain", min_delta=0.0,
                       require=[{"metric": "scored_task_rate", "min": 0.75}])
    record = _promote(tmp_path, section,
                      {"paired_scored_gain": 0.2, "scored_task_rate": 0.5},
                      {"paired_scored_gain": 0.0, "scored_task_rate": 1.0})
    assert record["promoted"] is False
    assert record["round_valid"] is False
    assert record["invalid_reason"] == record["reason"]
    assert "selected scored_task_rate 0.5 below 0.75" in record["invalid_reason"]
    # A round that holds every floor says so too, so a reader never has to
    # tell "valid" from "no floors declared" by the absence of a field.
    held = _promote(tmp_path / "held", section,
                    {"paired_scored_gain": 0.2, "scored_task_rate": 0.9},
                    {"paired_scored_gain": 0.0, "scored_task_rate": 1.0})
    assert held["round_valid"] is True and "invalid_reason" not in held
    assert held["promoted"] is True


def test_without_floors_the_record_says_nothing_about_validity(tmp_path):
    section = _section(tmp_path, metric="accuracy", min_delta=0.0)
    record = _promote(tmp_path, section, {"accuracy": 0.6}, {"accuracy": 0.5})
    assert record["promoted"] is True
    for key in ("round_valid", "invalid_reason"):
        assert key not in record


def test_both_arms_below_a_floor_outranks_the_kept_reference(tmp_path):
    """A round that measured neither arm is not "the Agent kept the reference"."""
    section = _section(tmp_path, metric="paired_scored_gain", min_delta=0.0,
                       require=[{"metric": "scored_task_rate", "min": 0.75}])
    state = self_iteration.resolve_generation(section)
    host = _host(tmp_path / "run")
    self_iteration.begin(host, section, state)
    candidate = _harness(tmp_path / "candidate", "Plan in one jump, then refine.")
    record = self_iteration.promote(host, section, state, {
        "ok": True, "selected_attempt_id": "round-2", "selected_reference_id": "generation_harness",
        "metrics": {"selected": {"paired_scored_gain": 0.0, "scored_task_rate": 0.4},
                    "generation_harness": {"paired_scored_gain": 0.0, "scored_task_rate": 0.3}}}, candidate)
    assert record["promoted"] is False and record["round_valid"] is False
    assert record["reason"] == record["invalid_reason"]
    assert "selected scored_task_rate 0.4 below 0.75" in record["reason"]
    assert "generation_harness scored_task_rate 0.3 below 0.75" in record["reason"]
    # The kept reference is still on the record; it is not the headline.
    assert record["selected_reference_id"] == "generation_harness"


def test_one_arm_below_a_floor_still_reports_the_kept_reference(tmp_path):
    """With the reference measured and the candidate not, the kept reference is the result."""
    section = _section(tmp_path, metric="paired_scored_gain", min_delta=0.0,
                       require=[{"metric": "scored_task_rate", "min": 0.75}])
    state = self_iteration.resolve_generation(section)
    host = _host(tmp_path / "run")
    self_iteration.begin(host, section, state)
    candidate = _harness(tmp_path / "candidate", "Plan in one jump, then refine.")
    record = self_iteration.promote(host, section, state, {
        "ok": True, "selected_attempt_id": "round-2", "selected_reference_id": "generation_harness",
        "metrics": {"selected": {"paired_scored_gain": 0.0, "scored_task_rate": 0.4},
                    "generation_harness": {"paired_scored_gain": 0.0, "scored_task_rate": 1.0}}}, candidate)
    assert record["promoted"] is False and record["round_valid"] is False
    assert "no improvement to promote" in record["reason"]
    # and the floor it failed is still readable, in its own field.
    assert "selected scored_task_rate 0.4 below 0.75" in record["invalid_reason"]


def test_the_journal_carries_the_rounds_validity(tmp_path):
    section = _section(tmp_path, metric="paired_scored_gain", min_delta=0.0,
                       require=[{"metric": "scored_task_rate", "min": 0.75}])
    state = self_iteration.resolve_generation(section)
    host = _host(tmp_path / "run")
    self_iteration.begin(host, section, state)
    candidate = _harness(tmp_path / "candidate", "Plan in one jump, then refine.")
    self_iteration.promote(host, section, state, {"ok": True, "selected_attempt_id": "round-2",
        "metrics": {"selected": {"paired_scored_gain": 0.2, "scored_task_rate": 0.5},
                    "generation_harness": {"paired_scored_gain": 0.0, "scored_task_rate": 1.0}}}, candidate)
    fields, = [fields for event, fields in host.journal.events if event == "self_iteration_promotion"]
    assert fields["round_valid"] is False
    assert "scored_task_rate 0.5 below 0.75" in fields["invalid_reason"]
