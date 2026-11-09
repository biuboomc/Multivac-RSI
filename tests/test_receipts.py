"""A receipt carries a number and the scale that makes it reportable.

A score without its scale is not reportable, so the split it was measured on,
how many instances that split holds and what kind of number it is travel with
the metric rather than being looked up somewhere else.
"""

from __future__ import annotations

import json

from rsiplat.run_facts import RECEIPT_ROOTS, SCALE, receipts


def receipt(run, where, payload):
    path = run / where / "receipt.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def solver(value, split, instances):
    return {"adapter": "solver_checker",
            "evaluator_fingerprint": "solver-checker@sha256:271b892c",
            "metrics": {"mean_lut_ratio": value, "feasible_rate": 1.0},
            "metadata": {"split": split, "instances": instances, "score": "ratio"}}


def test_a_receipt_carries_its_scale_beside_its_metric(tmp_path):
    """Measured from ac001-val-gepa-20261106a's own held-out receipt."""
    run = tmp_path / "r"
    receipt(run, "final_evaluation/baseline-solver", solver(1.9255725086499347, "test", 7))
    found = receipts(run)
    assert len(found) == 1
    assert found[0]["metrics"]["mean_lut_ratio"] == 1.9255725086499347
    assert found[0]["scale"] == [("split", "test"), ("instances", "7"), ("score", "ratio")]
    assert found[0]["label"] == "baseline-solver"
    assert found[0]["final"] is True and found[0]["probe"] is False


def test_the_three_families_are_told_apart_by_where_they_sit(tmp_path):
    run = tmp_path / "r"
    receipt(run, "final_evaluation/selected", solver(1.57, "test", 7))
    receipt(run, "heval/evaluation_runs/att-cc81ab80dc", solver(1.47, "validation", 5))
    receipt(run, "heval/probe_evaluation/evaluation_runs/probe-3e4f13333f/0",
            solver(1.30, "validation", 5))
    found = {row["where"]: (row["final"], row["probe"]) for row in receipts(run)}
    assert found["final_evaluation/selected"] == (True, False)
    assert found["heval/evaluation_runs/att-cc81ab80dc"] == (False, False)
    assert found["heval/probe_evaluation/evaluation_runs/probe-3e4f13333f/0"] == (False, True)


def test_the_agents_workspace_is_not_walked_looking_for_receipts(tmp_path):
    """A run directory also holds the workspace, which can be very large."""
    run = tmp_path / "r"
    receipt(run, "rsi-20261106/workspace/somewhere", solver(9.9, "test", 1))
    receipt(run, "final_evaluation/selected", solver(1.57, "test", 7))
    assert [row["label"] for row in receipts(run)] == ["selected"]
    assert RECEIPT_ROOTS == ("final_evaluation", "heval")


def test_a_run_with_no_receipts_reads_as_nothing_measured(tmp_path):
    run = tmp_path / "r"
    run.mkdir()
    assert receipts(run) == []


def test_an_undecodable_receipt_is_skipped_rather_than_ending_the_read(tmp_path):
    run = tmp_path / "r"
    broken = run / "heval/evaluation_runs/att-bad/receipt.json"
    broken.parent.mkdir(parents=True)
    broken.write_text("{not json", encoding="utf-8")
    receipt(run, "heval/evaluation_runs/att-good", solver(1.41, "validation", 5))
    assert [row["label"] for row in receipts(run)] == ["att-good"]


def test_a_receipt_without_metadata_reports_no_scale_rather_than_a_guess(tmp_path):
    run = tmp_path / "r"
    receipt(run, "heval/evaluation_runs/att-x",
            {"adapter": "solver_checker", "metrics": {"mean_lut_ratio": 1.41}})
    assert receipts(run)[0]["scale"] == []
    assert receipts(run)[0]["metrics"] == {"mean_lut_ratio": 1.41}


def test_the_scale_is_the_three_fields_a_receipt_records(tmp_path):
    assert SCALE == ("split", "instances", "score")
