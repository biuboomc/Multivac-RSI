"""A receipt carries a number and the scale that makes it reportable.

A score without its scale is not reportable, so the split it was measured on,
how many instances that split holds and what kind of number it is travel with
the metric rather than being looked up somewhere else.
"""

from __future__ import annotations

import json

from multivac_rsi.eval_levels import OFFICIAL_RECEIPT_ROOTS
from multivac_rsi.run_facts import RECEIPT_ROOTS, SCALE, receipts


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
    assert RECEIPT_ROOTS == OFFICIAL_RECEIPT_ROOTS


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


def test_the_roots_are_the_ones_eval_levels_calls_official(tmp_path):
    """Not a copy of them.

    The copy had drifted: it named final_evaluation and heval but not
    formal_evaluation, where ai4ai writes its held-out receipt -- so the run
    that passed R20's fifth item read as three gate numbers and nothing else.
    """
    assert RECEIPT_ROOTS == OFFICIAL_RECEIPT_ROOTS
    assert "formal_evaluation" in RECEIPT_ROOTS


def test_the_scale_covers_both_vocabularies_adapters_use(tmp_path):
    """Two adapters record the set differently and neither is wrong.

    Imported inside the test on purpose: at module scope a missing name fails
    collection, and the whole file's behavioural assertions would then never
    run to say what actually broke.
    """
    from multivac_rsi.run_facts import MEASURED

    assert {"split", "instances", "score"} <= set(SCALE)      # solver_checker
    assert {"phase", "samples"} <= set(SCALE)                 # ai4ai
    # ``direction`` is not optional: 0.397 beats 0.385 only if higher is better.
    assert "direction" in MEASURED and "n" in MEASURED


def test_the_held_out_receipt_of_an_ai4ai_run_is_read_at_all(tmp_path):
    """Measured from ac001-val-ai4ai-single-20261105c, R20's fifth item.

    ai4ai keeps the held-out number under ``formal_evaluation``, and splits one
    measurement over two files: the platform's ``receipt.json`` has six keys
    and no score, the evaluator's ``private_replay_receipt.json`` beside it
    carries the number, its direction and its sample count. Both are one row.
    """
    run = tmp_path / "r"
    thin = {"adapter": "ai4ai_dpo_replay",
            "evaluator_fingerprint": "ai4ai-dpo@sha256:4d58839c",
            "metrics": {"ifeval_strict_accuracy_hidden413": 0.39709443099273606},
            "metadata": {"fresh_retrain": True, "phase": "formal", "samples": 413}}
    rich = {"score": 0.39709443099273606, "metric": "ifeval_strict_accuracy_hidden413",
            "direction": "maximize", "n": 413, "stderr": 0.024076675533873382,
            "stderr_kind": "binomial_descriptive_not_seed_or_paired_uncertainty"}
    where = run / "formal_evaluation/selected"
    where.mkdir(parents=True)
    (where / "receipt.json").write_text(json.dumps(thin), encoding="utf-8")
    (where / "private_replay_receipt.json").write_text(json.dumps(rich), encoding="utf-8")

    found = receipts(run)
    assert len(found) == 1, "the evaluator's half is merged, not a second row"
    row = found[0]
    assert row["final"] is True, "formal_evaluation is held out, not the gate"
    assert row["label"] == "selected"
    assert row["metrics"]["ifeval_strict_accuracy_hidden413"] == 0.39709443099273606
    assert ("direction", "maximize") in row["scale"]
    assert ("n", "413") in row["scale"]
    assert ("samples", "413") in row["scale"]


def test_a_baseline_receipt_standing_alone_is_named_by_its_file(tmp_path):
    """``formal_evaluation/baseline_receipt.json`` sits in the root itself, so
    the directory name would say only which root it was."""
    run = tmp_path / "r"
    root = run / "formal_evaluation"
    root.mkdir(parents=True)
    (root / "baseline_receipt.json").write_text(json.dumps(
        {"score": 0.3922518159806295, "metric": "ifeval_strict_accuracy_hidden413",
         "direction": "maximize", "n": 413,
         "metrics": {"ifeval_strict_accuracy_hidden413": 0.3922518159806295}}),
        encoding="utf-8")
    row = receipts(run)[0]
    assert row["label"] == "baseline"
    assert row["where"] == "formal_evaluation/baseline_receipt.json"
    assert row["metrics"]["ifeval_strict_accuracy_hidden413"] == 0.3922518159806295
    assert ("n", "413") in row["scale"]


def test_a_nested_split_is_not_rendered_as_a_second_copy_of_every_number(tmp_path):
    """ai4ai's ``split`` nests a sub-receipt under final/proxy/held_out.

    Rendered whole it was two thousand characters on one console line; sliced,
    it cut ``score_held_out=0.3684210526315789`` down to ``=0.3``, which reads
    as a different number. So the scalars are kept and the cut lands between
    fields.
    """
    run = tmp_path / "r"
    root = run / "formal_evaluation"
    root.mkdir(parents=True)
    split = {"score_final": 0.3922518159806295, "rows_final": 413,
             "score_held_out": 0.3684210526315789, "rows_held_out": 285,
             "final": {"score": 0.3922518159806295, "n": 413, "correct": 162},
             "held_out": {"score": 0.3684210526315789, "n": 285, "correct": 105}}
    (root / "baseline_receipt.json").write_text(json.dumps(
        {"metrics": {"m": 1.0}, "split": split}), encoding="utf-8")
    text = dict(receipts(run)[0]["scale"])["split"]
    assert "correct" not in text, "the nested sub-receipts repeat what the scalars say"
    assert "score_held_out=0.3684210526315789" in text
    assert not text.endswith("0.3")
