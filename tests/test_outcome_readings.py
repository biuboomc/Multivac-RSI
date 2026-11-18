"""Readings beside a run's scores that never change one.

Two of them, each only new fields: how the measured items came out in a
multi-run comparison (``run_compare.outcomes``), and whether a run's
"held-out" split is one it practised on (``run_facts.split_reuse``).
"""

from __future__ import annotations

from pathlib import Path

from rsiplat import outcome_classes
from rsiplat.run_compare import compare, outcomes
from rsiplat.run_facts import receipts, split_reuse
from rsiplat.run_result import _held_out, _Paths
from rsiplat.runs import Console

from test_runs_console import loop_run, whole_lap, write


def _receipt(split, classes=None, scores=None, metric="accuracy", value=0.5):
    metadata = {"split": split}
    if classes is not None:
        metadata["outcomes"] = outcome_classes.summarize(classes, scores, metric=metric)
    return {"adapter": "a", "evaluator_fingerprint": "f", "metrics": {metric: value}, "metadata": metadata}


def _aime_like(runs: Path, name: str) -> Path:
    """The AIME26 shape: every receipt, attempt and final, on full_30_2026."""
    run = loop_run(runs, name, whole_lap())
    write(run / "heval/evaluation_runs/att-1/receipt.json", _receipt(
        "full_30_2026", {"t1": "scored", "t2": "timeout", "t3": "scored"}, {"t1": 1.0, "t3": 0.0}))
    write(run / "final_evaluation/selected/receipt.json", _receipt(
        "full_30_2026", {"t1": "scored", "t2": "scored", "t3": "timeout"}, {"t1": 1.0, "t2": 1.0}))
    write(run / "final_evaluation/no_harness/receipt.json", _receipt("full_30_2026"))
    write(run / "task_spec.json", {"task_id": "aime26", "extra": {"run_intent": {
        "evaluation": {"split": "full_30_2026"}}}})
    return run


# ---- the compare view -------------------------------------------------------
def test_a_comparison_counts_each_runs_items_by_class_and_says_which_receipts_did_not(tmp_path):
    runs = tmp_path / "runs"
    run = _aime_like(runs, "aime-a")
    reading = outcomes(run)
    assert reading["final"]["counts"]["scored"] == 2 and reading["final"]["counts"]["timeout"] == 1
    assert reading["final"]["receipts"] == {"classified": 1, "unclassified": 1, "malformed": 0}
    assert reading["all"]["items"] == 6 and reading["all"]["counts"]["timeout"] == 2
    assert reading["final_line"] == "over 1 of 2 receipts: 3 items: 2 scored, 1 timeout"
    assert reading["all_line"] == "over 2 of 3 receipts: 6 items: 4 scored, 2 timeout"
    # No mean across receipts: they may measure different splits.
    assert "scored_mean" not in reading["all"]


def test_a_run_whose_evaluation_does_not_class_says_unclassified_in_the_comparison(tmp_path):
    runs = tmp_path / "runs"
    run = loop_run(runs, "old-run", whole_lap())
    write(run / "final_evaluation/selected/receipt.json", _receipt("test"))
    assert outcomes(run)["final_line"] == "the one receipt does not report outcome classes (unclassified)"
    empty = loop_run(runs, "nothing-yet", whole_lap())
    assert outcomes(empty)["all_line"] == "no receipt"


def test_both_compare_views_carry_the_counts_and_neither_changes_the_curves(tmp_path):
    runs, store = tmp_path / "runs", tmp_path / "store"
    store.mkdir(parents=True)
    first, second = _aime_like(runs, "aime-a"), loop_run(runs, "old-run", whole_lap())
    write(second / "final_evaluation/selected/receipt.json", _receipt("test"))
    reading = compare([first, second])
    for line in reading["series"]:
        assert set(line["outcomes"]) == {"all", "final", "all_line", "final_line"}
    console = Console(runs, store, quiet_s=0.0)
    console.picked = {"aime-a", "old-run"}
    text = "\n".join(line for line, _ink in console.compare_display(160))
    assert "how the measured items came out" in text
    assert "held-out: over 1 of 2 receipts: 3 items: 2 scored, 1 timeout" in text
    assert "held-out: the one receipt does not report outcome classes (unclassified)" in text
    page = (Path(__file__).resolve().parents[1] / "src/rsiplat/runs_web.py").read_text(encoding="utf-8")
    assert "how the measured items came out" in page and "o.final_line" in page


# ---- held out, or not -------------------------------------------------------
def test_a_final_split_the_run_practised_on_is_said_to_be_a_practice_score(tmp_path):
    run = _aime_like(tmp_path / "runs", "aime-a")
    reuse = split_reuse(run)
    assert reuse["same_as_practice"] is True and reuse["shared"] == ["full_30_2026"]
    assert reuse["line"] == ("held-out split full_30_2026 is the split the run practised on:"
                             " the final score is a practice score, not a held-out one")
    # result.json keeps the held_out key and its contents, and adds the reading.
    found = _held_out(run, {}, _Paths(run))
    assert found["root"] == "final_evaluation" and found["selected"]["metrics"] == {"accuracy": 0.5}
    assert found["split_reuse"]["same_as_practice"] is True


def test_a_held_out_split_apart_from_practice_reads_as_held_out(tmp_path):
    run = loop_run(tmp_path / "runs", "iea37", whole_lap())
    write(run / "heval/evaluation_runs/att-1/receipt.json", _receipt("validation"))
    write(run / "final_evaluation/selected/receipt.json", _receipt("test"))
    reuse = split_reuse(run)
    assert reuse["same_as_practice"] is False and reuse["shared"] == []
    assert reuse["line"] == "held-out split test differs from the practice split validation"


def test_unknown_practice_is_unknown_not_held_out(tmp_path):
    run = loop_run(tmp_path / "runs", "final-only", whole_lap())
    write(run / "final_evaluation/selected/receipt.json", _receipt("test"))
    reuse = split_reuse(run)
    assert reuse["same_as_practice"] is None and "unknown" in reuse["line"]
    # A receipt whose split is not a plain name (ai4ai nests a sub-receipt) is not compared.
    write(run / "heval/evaluation_runs/att-1/receipt.json",
          {"metrics": {"m": 1.0}, "metadata": {"split": {"final": {"rows": 3}}}})
    assert split_reuse(run)["practice_splits"] == []


def test_both_consoles_say_it_above_the_receipts(tmp_path):
    runs, store = tmp_path / "runs", tmp_path / "store"
    store.mkdir(parents=True)
    run = _aime_like(runs, "aime-a")
    from rsiplat.run_facts import read_facts
    lines = Console(runs, store, quiet_s=0.0).measured_display(read_facts(run), 200)
    assert lines[0] == ("held-out split full_30_2026 is the split the run practised on:"
                        " the final score is a practice score, not a held-out one", "warn")
    page = (Path(__file__).resolve().parents[1] / "src/rsiplat/runs_web.py").read_text(encoding="utf-8")
    assert "measuredPanel(data.receipts, data.split_reuse)" in page
    assert all("split" in row for row in receipts(run))
