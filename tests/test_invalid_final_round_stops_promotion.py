"""An invalid final round stops promotion by name instead of raising after the protocol ran.

The OSWorld weights evaluator writes no gain for a round it judges invalid
(``round_validity``), and its own comment says what is meant to follow:
"promotion then has no metric to read and stops". But ``promote`` reads the
promotion metric through ``_pair``, which raises ``final protocol lacks the
promotion metric ...`` -- and it does so after every arm of the final protocol
has been measured, so a run that made its 30 submissions ends as a failure.
The round shape is not hypothetical: in the OSWorld acceptance smoke of
2026-11-23 every unit of a round erred (``model_request_failed``, zero steps).

The evaluator's verdict travels: the final protocol reads ``round_validity``
from each measured arm's receipt into the finalization, and promotion stops
on it the way it already stops on a round below a ``require`` floor --
``round_valid: false`` with the reason -- while the run keeps its finalized
selection. A metric missing with no such verdict is still a configuration
error (``test_self_iteration_constraints``).
"""
import json

import pytest

from multivac_rsi import self_iteration
from multivac_rsi.task_setups import configured
from test_osworld_round_validity import FakeScorer, HELD_OUT, adapter, score, task
from test_self_iteration import _harness, _host, _model
from test_configured_task_setup import plugin  # noqa: F401  (fixture)

REFERENCE = "pristine_model"


def refused_round():
    """That round's per-task shape: every first model request refused, nothing done."""
    return [task(index, steps=0, error="model_request_failed") for index in range(10)]


def final_receipt(tmp_path):
    """The weights evaluator's own receipt for an invalid held-out (final) round."""
    one = adapter(tmp_path, scorer=FakeScorer([refused_round()]))
    receipt = score(one, tmp_path, split=HELD_OUT, round_name="final")
    assert "overall_score_gain" not in receipt.metrics
    assert receipt.metadata["round_validity"]["valid"] is False
    return receipt, tmp_path / "rounds" / "final"


def promote(tmp_path, finalization):
    _harness(tmp_path / "harness0")
    raw = {"subject": "harness", "initial": {"model": _model(tmp_path / "model"), "harness": "harness0"},
           "promotion": {"mode": "after_final", "reference": REFERENCE, "metric": "overall_score_gain",
                         "min_delta": 0.0834}}
    section = self_iteration.parse_section(raw, tmp_path)
    state = self_iteration.resolve_generation(section)
    host = _host(tmp_path / "run")
    self_iteration.begin(host, section, state)
    candidate = _harness(tmp_path / "candidate", "Plan in one jump, then refine.")
    record = self_iteration.promote(host, section, state, finalization, candidate)
    saved = json.loads((host.run_dir / "control/self_iteration/promotion.json").read_text())
    assert saved == record
    return record


def test_the_final_protocol_carries_the_verdict_a_receipt_wrote(tmp_path):
    receipt, receipt_dir = final_receipt(tmp_path)
    assert (receipt_dir / "receipt.json").is_file()
    verdict = configured.receipt_round_validity({"receipt_dir": str(receipt_dir)})
    assert verdict == {"valid": False, "reasons": receipt.metadata["round_validity"]["reasons"]}


def test_a_receipt_that_says_nothing_about_validity_carries_no_verdict(tmp_path):
    (tmp_path / "receipt.json").write_text(json.dumps({"metrics": {}, "metadata": {}}), encoding="utf-8")
    assert configured.receipt_round_validity({"receipt_dir": str(tmp_path)}) is None
    assert configured.receipt_round_validity({}) is None


def test_an_invalid_final_round_is_a_named_stop_not_an_exception(tmp_path):
    receipt, receipt_dir = final_receipt(tmp_path)
    verdict = configured.receipt_round_validity({"receipt_dir": str(receipt_dir)})
    finalization = {"ok": True, "selected_attempt_id": "round-30",
                    "metrics": {"selected": dict(receipt.metrics),
                                REFERENCE: {"overall_score": 0.1, "overall_score_gain": 0.0}},
                    "round_validity": {"selected": verdict}}
    record = promote(tmp_path, finalization)
    assert record["promoted"] is False
    assert record["round_valid"] is False
    assert record["reason"].startswith("final round invalid: selected: ")
    assert "agent_error_rate" in record["reason"]
    assert record["invalid_reason"] == record["reason"]
    assert "gain" not in record
    assert not (tmp_path / "run/self_iteration/generation/harness").exists()


def test_an_invalid_arm_decides_nothing_even_where_its_metric_was_written(tmp_path):
    """A promotion on a metric an invalid round still reports is stopped too:
    the evaluator said the round may not be read."""
    finalization = {"ok": True, "selected_attempt_id": "round-30",
                    "metrics": {"selected": {"overall_score_gain": 0.5},
                                REFERENCE: {"overall_score_gain": 0.0}},
                    "round_validity": {REFERENCE: {"valid": False, "reasons": ["agent_error_rate 1.000 is over"
                                                                               " its ceiling 0.200"]}}}
    record = promote(tmp_path, finalization)
    assert record["promoted"] is False and record["round_valid"] is False
    assert record["reason"].startswith("final round invalid: " + REFERENCE + ": ")


def test_valid_arms_are_promoted_exactly_as_before(tmp_path):
    finalization = {"ok": True, "selected_attempt_id": "round-30",
                    "metrics": {"selected": {"overall_score_gain": 0.5},
                                REFERENCE: {"overall_score_gain": 0.0}},
                    "round_validity": {"selected": {"valid": True, "reasons": []}}}
    record = promote(tmp_path, finalization)
    assert record["promoted"] is True and "round_valid" not in record


#: An evaluator whose candidate round is invalid by its own verdict and so
#: carries no gain, while its reference round is valid -- the weights
#: evaluator's shape, through the real final protocol.
INVALID_CANDIDATE_EVALUATOR = """
import json
from pathlib import Path

target = json.loads(Path("evaluation_target.json").read_text())
reference = (target.get("execution_context") or {}).get("purpose") == "reference"
if reference:
    metrics, verdict = {"score": 0.1, "score_gain": 0.0}, {"valid": True, "reasons": []}
else:
    metrics = {"score": 0.0}
    verdict = {"valid": False, "reasons": ["agent_error_rate 1.000 is over its ceiling 0.200"]}
Path("receipt.json").write_text(json.dumps({"metrics": metrics,
                                            "metadata": {"round_validity": verdict}}))
"""


def test_the_final_protocol_hands_promotion_each_arms_verdict(tmp_path, plugin):
    from test_final_report_targets import _run
    final, _host = _run(tmp_path, {"candidates": ["initial", "selected"]},
                        evaluator=INVALID_CANDIDATE_EVALUATOR)
    assert final["ok"] is True
    assert final["round_validity"] == {
        "initial": {"valid": True, "reasons": []},
        "selected": {"valid": False, "reasons": ["agent_error_rate 1.000 is over its ceiling 0.200"]}}
