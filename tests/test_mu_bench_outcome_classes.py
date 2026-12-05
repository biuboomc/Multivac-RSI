"""The mu-Bench evaluation says, per case, whether anything was measured.

``multivac_rsi.outcome_classes`` is the one place an evaluation states that
per unit, and two platform rules read it: a candidate round in which no unit
was scored is not completed, and a final evaluation of that shape is not
reported as a score. A receipt without the record is ``unclassified`` and is
taken as it stands -- so the numbers of an evaluation that measured almost
nothing arrive with no denominator beside them.

This package did not emit the record. What that cost, exactly -- measured
here rather than assumed, because the shape of the gap decides the shape of
the record:

* An unmeasured mu-Bench round does **not** complete with penalty values.
  ``collect_results`` raises on a case whose episode is missing, incomplete,
  unsealed, altered or invalid, the upstream subset raises before that when it
  times out or exits nonzero, and a track in which every case failed on the
  candidate protocol raises as "an evaluation failure, not a zero". So the
  prescribed red -- an all-timeout round taken as a score -- cannot be written
  against this package: it is already a failure, and a record in which no case
  is ``scored`` is unreachable (pinned below).
* What does complete is a **partial** measurement: 7 of 8 cases failing on the
  candidate's own tool protocol leaves one measured case and a
  ``task_success_rate`` of at most 0.125, which reads as the model having
  scored 0.125 of eight cases. A partial measurement is a measurement, by the
  rule and by this package -- the unmeasured cases deliberately stay in the
  denominator -- but until the record exists no reader can see how many cases
  the number was computed over, and promotion shows the two arms' gains with
  no denominators under them.

So the record is emitted for what it says, not for a refusal it would trigger:
``items``, the five counts, and the mean over the cases that were measured.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest

from multivac_rsi import outcome_classes

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "examples/task_packages/mu_bench_minicpmo45"
PLUGIN_DIR = ROOT / "plugins/multivac-rsi-evals-mubench/src/multivac_rsi_evals_mubench"


def module(name):
    key = "mu_outcome_classes_test_" + name
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, PLUGIN_DIR / (name + ".py"))
        obj = importlib.util.module_from_spec(spec)
        sys.modules[key] = obj
        spec.loader.exec_module(obj)
    return sys.modules[key]


def package_tests():
    """The package's own test module, for its sealed-episode fixture."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    return __import__("test_mu_bench_task_package")


def two_cases():
    return [{"id": "tf-001", "subset": "tool_free", "split": "validation"},
            {"id": "tf-002", "subset": "tool_free", "split": "validation"}]


def mixed_round(tmp_path, success=True):
    """One measured case and one the candidate's protocol failed on."""
    package, runner = package_tests(), module("runner")
    cases = two_cases()
    package.episode(tmp_path, cases[0], success)
    return runner.collect_results(tmp_path, cases, package.from_rice,
                                  {"tf-002": "ToolProtocolError: no answer"})


# --------------------------------------------------- what a case's class says
def test_a_case_the_candidate_protocol_failed_on_is_not_a_scored_case(tmp_path):
    runner = module("runner")
    _, rows = mixed_round(tmp_path)
    record = runner.case_outcomes(rows)
    assert record["items"] == 2
    assert record["counts"] == {"scored": 1, "error": 1, "timeout": 0,
                                "rejected": 0, "no_submission": 0}
    assert sum(record["counts"].values()) == record["items"]


def test_the_scored_mean_is_over_the_measured_cases_and_the_metric_is_not(tmp_path):
    """The two numbers differ, and that difference is the point of the record.

    ``task_success_rate`` averages the unmeasured case in as its 0.0 over both
    cases, exactly as before this record existed. ``scored_mean`` is the mean
    over the one case that was measured.
    """
    runner = module("runner")
    metrics, rows = mixed_round(tmp_path, success=True)
    record = runner.case_outcomes(rows)
    assert metrics["task_success_rate"] == 0.5
    assert metrics["candidate_protocol_error_rate"] == 0.5
    assert record["metric"] == "task_success_rate"
    assert record["scored_mean"] == 1.0


def test_a_case_is_keyed_by_its_position_not_by_its_id(tmp_path):
    """A held-out case's id belongs beside the receipt, not in the record."""
    runner = module("runner")
    _, rows = mixed_round(tmp_path)
    record = runner.case_outcomes(rows)
    assert set(record["classes"]) == {"case-001", "case-002"}
    assert record["classes"]["case-002"] == outcome_classes.ERROR
    assert "tf-002" not in json.dumps(record)
    # The mapping from position to case is the file the runner writes beside
    # the receipt, in the same order.
    assert [row["id"] for row in rows] == ["tf-001", "tf-002"]


# ------------------------------------------- what the receipt actually carries
def receipt_of(tmp_path, runner, monkeypatch, record):
    """What ``main`` writes, with the evaluation itself stood in for."""
    run_dir, receipt = tmp_path / "run", tmp_path / "receipt.json"
    (run_dir).mkdir(parents=True, exist_ok=True)
    (run_dir / "protocol_receipt.json").write_text(json.dumps(
        {"tool_protocol": {"module_sha256": "b" * 64, "source": "package"}}), encoding="utf-8")
    target = tmp_path / "target.json"
    target.write_text(json.dumps({"evaluator_runtime": {"fingerprint": "fp-1"},
                                  "execution_context": {"candidate_sha256": "a" * 64}}),
                      encoding="utf-8")
    monkeypatch.setattr(runner, "evaluate",
                        lambda candidate, target, run_dir: ({"task_success_rate": 0.5}, record))
    runner.main(["--candidate", str(tmp_path / "candidate"), "--target", str(target),
                 "--receipt", str(receipt), "--run-dir", str(run_dir)])
    return json.loads(receipt.read_text(encoding="utf-8"))


def test_the_record_reaches_the_receipt_under_the_platforms_own_key(tmp_path, monkeypatch):
    """The red arm: this receipt had no metadata at all, so the record was nowhere.

    Keyed by ``outcome_classes.METADATA_KEY`` rather than by a copy of the
    string, and read back with the platform's own reader, which is what checks
    that the counts add up to the items.
    """
    runner = module("runner")
    _, rows = mixed_round(tmp_path / "episodes")
    body = receipt_of(tmp_path, runner, monkeypatch, runner.case_outcomes(rows))
    assert outcome_classes.METADATA_KEY in body["metadata"]
    record = outcome_classes.read(body["metadata"])
    assert record is not None, "the receipt carries no outcome record"
    assert record["items"] == 2 and record["counts"]["scored"] == 1
    # The metrics are untouched by it.
    assert body["metrics"] == {"task_success_rate": 0.5}
    assert body["evaluator_fingerprint"] == "fp-1"


def test_a_record_that_does_not_add_up_is_refused_by_the_reader(tmp_path, monkeypatch):
    """The rule validates it, so a wrong record is a loud receipt, not a quiet one."""
    runner = module("runner")
    body = receipt_of(tmp_path, runner, monkeypatch,
                      {"schema": outcome_classes.SCHEMA, "items": 3,
                       "counts": {"scored": 1, "error": 1, "timeout": 0,
                                  "rejected": 0, "no_submission": 0}})
    with pytest.raises(outcome_classes.OutcomeClassError):
        outcome_classes.read(body["metadata"])


# ------------------------------- why no case of this package is ``unmeasured``
def test_this_package_refuses_the_round_the_rule_would_only_decline_to_score(tmp_path):
    """Why the prescribed red does not exist here, pinned rather than argued.

    The condition the rule acts on is "at least one item and none of them
    scored". A mu-Bench round of that shape never reaches a receipt: the track
    guard raises first. The other two doors -- an incomplete or altered
    episode, and an upstream subset that times out -- are pinned in
    ``test_mu_bench_task_package``; this one is the one that makes a record
    with ``scored 0`` unreachable.
    """
    package, runner = package_tests(), module("runner")
    cases = two_cases()
    with pytest.raises(ValueError, match="this is an evaluation failure, not a zero"):
        runner.collect_results(tmp_path, cases, package.from_rice,
                               {"tf-001": "ToolProtocolError", "tf-002": "ToolProtocolError"})
    # And every record this package can produce has a scored case in it.
    _, rows = mixed_round(tmp_path / "episodes")
    assert runner.case_outcomes(rows)["counts"][outcome_classes.SCORED] > 0
