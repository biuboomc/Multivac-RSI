"""Per-item outcome classes travel beside a score and never change it.

An averaged score hides which of its items were measured: the pKa smoke
reported 7.20 for two 14.0 penalties (sessions that ran out the hour) and two
real errors of 0.044 and 0.756. An evaluation plugin records each item's class
in its receipt (``multivac_rsi.outcome_classes``); the run's result and both
consoles show the counts and the mean over the measured items next to the
unchanged score, and say ``unclassified`` when a plugin does not report them.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from multivac_rsi import outcome_classes
from multivac_rsi.run_facts import read_facts, receipts
from multivac_rsi.run_result import _Paths, _receipt
from multivac_rsi.runs import Console

from test_runs_console import loop_run, whole_lap, write


# ---- the record ------------------------------------------------------------
def test_the_record_counts_every_class_and_averages_only_the_scored_items():
    """The pKa smoke's reference receipt, aisle-pka-smoke-20261118f."""
    record = outcome_classes.summarize(
        {"p1ul-a": "timeout", "p1ul-b": "timeout", "p2ul-a": "scored", "p2ul-b": "scored"},
        {"p1ul-a": 14.0, "p1ul-b": 14.0, "p2ul-a": 0.044, "p2ul-b": 0.756}, metric="max_abs_pka_error")
    assert record["counts"] == {"scored": 2, "rejected": 0, "no_submission": 0, "timeout": 2, "error": 0}
    assert record["items"] == 4 and record["metric"] == "max_abs_pka_error"
    assert record["scored_mean"] == pytest.approx(0.4)
    assert json.loads(json.dumps(record)) == record
    shown = outcome_classes.report({"outcomes": record})
    assert shown["status"] == "classified" and "classes" not in shown
    assert outcome_classes.describe(shown) == "4 items: 2 scored, 2 timeout; max_abs_pka_error over the 2 scored: 0.4"


def test_no_scored_item_means_no_scored_mean_rather_than_a_number():
    record = outcome_classes.summarize({"a": "no_submission", "b": "error"}, {"a": 120.0, "b": 120.0},
                                       metric="mean_best_delta_e_2000")
    assert record["scored_mean"] is None
    assert "no scored item" in outcome_classes.describe(outcome_classes.report({"outcomes": record}))


def test_an_evaluation_without_classes_reads_unclassified_and_nothing_is_guessed():
    for metadata in ({}, {"split": "test"}, None):
        assert outcome_classes.report(metadata) == {"status": "unclassified"}
    assert "unclassified" in outcome_classes.describe(outcome_classes.report({}))


@pytest.mark.parametrize("classes, scores, message", [
    ({}, None, "at least one item"),
    ({"a": "penalised"}, None, "unknown outcome class"),
    ({"a": "scored"}, {"a": float("nan")}, "no finite"),
    ({"a": "scored"}, {}, "no finite"),
])
def test_a_plugin_cannot_record_an_unknown_class_or_an_unmeasured_score(classes, scores, message):
    with pytest.raises(outcome_classes.OutcomeClassError, match=message):
        outcome_classes.summarize(classes, scores, metric="m")


def test_a_record_that_does_not_add_up_is_reported_malformed():
    record = outcome_classes.summarize({"a": "scored", "b": "timeout"}, {"a": 1.0}, metric="m")
    broken = {**record, "counts": {**record["counts"], "timeout": 5}}
    assert outcome_classes.report({"outcomes": broken})["status"] == "malformed"
    assert outcome_classes.report({"outcomes": {"counts": {}}})["status"] == "malformed"
    lying = {**record, "scored_mean": None}
    assert outcome_classes.report({"outcomes": lying})["status"] == "malformed"


# ---- readers ----------------------------------------------------------------------
def _pka_receipt():
    """aisle-pka-smoke-20261118f's reference receipt, with the record the plugin now writes."""
    return {"adapter": "checked_plan_harness", "evaluator_fingerprint": "checked-plan-harness@sha256:f89d",
            "model_fingerprint": "7b7f", "metrics": {"max_abs_pka_error": 7.2, "feasible_rate": 0.5, "passed": 1.0},
            "metadata": {"split": "practice", "instances": 4, "score": "objective", "sessions_ok": 2,
                         "plans_extracted": 2, "outcomes": outcome_classes.summarize(
                             {"p1ul-a": "timeout", "p1ul-b": "timeout", "p2ul-a": "scored", "p2ul-b": "scored"},
                             {"p1ul-a": 14.0, "p1ul-b": 14.0, "p2ul-a": 0.044, "p2ul-b": 0.756},
                             metric="max_abs_pka_error")}}


def _unclassified_receipt():
    return {"adapter": "solver-checker", "evaluator_fingerprint": "sha256:abc", "metrics": {"mean_lut_ratio": 1.9},
            "metadata": {"split": "test", "instances": 7, "score": "ratio"}}


def test_the_run_result_quotes_the_classes_beside_the_unchanged_metrics(tmp_path):
    run = tmp_path / "run"
    write(run / "final_evaluation/selected/receipt.json", _pka_receipt())
    write(run / "final_evaluation/baseline/receipt.json", _unclassified_receipt())
    selected = _receipt(run / "final_evaluation/selected/receipt.json", _Paths(run))
    assert selected["metrics"] == {"max_abs_pka_error": 7.2, "feasible_rate": 0.5, "passed": 1.0}
    assert selected["outcomes"]["status"] == "classified"
    assert selected["outcomes"]["counts"]["timeout"] == 2 and selected["outcomes"]["counts"]["scored"] == 2
    assert selected["outcomes"]["scored_mean"] == pytest.approx(0.4)
    baseline = _receipt(run / "final_evaluation/baseline/receipt.json", _Paths(run))
    assert baseline["outcomes"] == {"status": "unclassified"}
    assert baseline["metrics"] == {"mean_lut_ratio": 1.9}


def test_both_consoles_print_the_classes_line_and_say_unclassified_when_absent(tmp_path):
    runs, store = tmp_path / "runs", tmp_path / "store"
    store.mkdir(parents=True)
    run = loop_run(runs, "loop-outcomes", whole_lap())
    write(run / "heval/evaluation_runs/ref-23346a45/receipt.json", _pka_receipt())
    write(run / "final_evaluation/baseline-solver/receipt.json", _unclassified_receipt())
    rows = {row["label"]: row for row in receipts(run)}
    assert rows["ref-23346a45"]["outcome_line"] == (
        "4 items: 2 scored, 2 timeout; max_abs_pka_error over the 2 scored: 0.4")
    assert rows["ref-23346a45"]["metrics"]["max_abs_pka_error"] == 7.2
    assert rows["baseline-solver"]["outcomes"] == {"status": "unclassified"}
    lines = Console(runs, store, quiet_s=0.0).measured_display(read_facts(run), 120)
    text = "\n".join(line for line, _ink in lines)
    assert "max_abs_pka_error over the 2 scored: 0.4" in text and "7.2" in text
    assert "not reported by this evaluation (unclassified)" in text
    assert any(ink == "warn" and "2 timeout" in line for line, ink in lines)
    page = (Path(__file__).resolve().parents[1] / "src/multivac_rsi/runs_web.py").read_text(encoding="utf-8")
    assert "r.outcome_line" in page
