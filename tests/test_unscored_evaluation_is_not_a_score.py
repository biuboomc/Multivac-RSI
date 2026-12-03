"""An evaluation that scored no unit is a named failure, not a score.

Written from one smoke run. In ``pkasmoke08-20261125zc`` the final protocol's
selected arm was measured on two held-out instances: one answer was rejected
and the other never submitted, so **nothing was scored**. The receipt's
``max_abs_pka_error`` was 14.0 -- the task package's penalty value for "no
answer" -- and the run recorded ``final_evaluation_completed ok:true`` with it,
then handed 14.0 to promotion as ``selected_value``. Three of that run's four
final evaluations had ``scored: 0``.

Two gaps made that possible, and each needs the other closed:

* the final path never read the outcome record at all, so "no unit measured"
  and "every unit measured" were the same thing to it: a set of finite floats;
* the in-round rule (``EvalBroker._refuse_unmeasured_round``, FIX-J) read it,
  but only refused a round in which every unit ended in ``error``. That run's
  own gate round was ``2 timeout + 2 error`` and passed through.

So the judgement is one predicate, ``outcome_classes.unmeasured`` -- no unit
scored, with at least one item -- and both paths read it. ``timeout``,
``rejected`` and ``no_submission`` are units with no measured value exactly as
``error`` is. A partial measurement stays a score, as it always was, and what
changes there is the record: the counts it was computed over, the split, and
the evaluation's own handle now travel with it, because the four
``final_evaluation_completed`` rows of that run carried none of the three and
could not be told apart.

The fixtures are that run's own receipts, instance ids and counts.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from multivac_rsi import outcome_classes
from multivac_rsi.adapters import EvaluationReceipt
from multivac_rsi.eval_broker import EvalBroker, EvalBrokerError
from multivac_rsi.evaluation_backend import (API_VERSION, EvaluationCapabilities,
                                             ThreadedEvaluationBackend)
from multivac_rsi.monitor import Monitor, TrajectoryJournal, payload_digest
from test_all_error_round_not_counted import session, submit, submitted
from test_final_protocol_broker import _candidate, _designated, _journal

KIND = "code"
NAME = "unscored-final-double"


# --------------------------------------------------------------------------
# pkasmoke08-20261125zc's own four outcome records
# --------------------------------------------------------------------------
def _record(classes: dict, scores: dict | None = None) -> dict:
    return outcome_classes.summarize(classes, scores or {}, metric="max_abs_pka_error")


#: The gate round the old all-error rule let through (``heval/evaluation_runs/round-1``):
#: counts ``{scored 0, timeout 2, error 2}``, reported ``max_abs_pka_error 14.0``.
GATE_ROUND = _record({"aisle-pka-p1ul-a": outcome_classes.TIMEOUT,
                      "aisle-pka-p1ul-b": outcome_classes.TIMEOUT,
                      "aisle-pka-p2ul-a": outcome_classes.ERROR,
                      "aisle-pka-p2ul-b": outcome_classes.ERROR})
#: The sealed final's selected arm (``final_evaluation/selected``): counts
#: ``{scored 0, rejected 1, no_submission 1}``, reported 14.0, promoted as 14.0.
SEALED_SELECTED = _record({"aisle-pka-4ul": outcome_classes.REJECTED,
                           "aisle-pka-5ul": outcome_classes.NO_SUBMISSION})
#: The sealed final's reference arm (``final_evaluation/generation_harness``):
#: counts ``{scored 1, rejected 1}``, reported 7.072 over the one scored unit.
SEALED_REFERENCE = _record({"aisle-pka-4ul": outcome_classes.REJECTED,
                           "aisle-pka-5ul": outcome_classes.SCORED},
                           {"aisle-pka-5ul": 0.14400000000000013})
#: The ``test`` report target, both arms (one instance, rejected): counts
#: ``{scored 0, rejected 1}``, reported 14.0 for each arm.
REPORT_TARGET = _record({"aisle-pka-3ul": outcome_classes.REJECTED})

#: What that run's receipts reported for an arm that scored nothing: the
#: package's penalty value for a missing answer, and two zeroes.
UNSCORED_METRICS = {"max_abs_pka_error": 14.0, "feasible_rate": 0.0, "passed": 0.0}
#: And for the arm that scored one of its two units.
PARTIAL_METRICS = {"max_abs_pka_error": 7.072, "feasible_rate": 0.5, "passed": 1.0}


def test_every_fixture_here_is_a_valid_outcome_record():
    """The shapes are the run's own, so a typo in one would be a silent pass.

    ``read`` returns the checked parts a rule may act on -- the counts, the
    item total and the scored mean -- and not the per-item classes or the
    schema, which stay in the receipt.
    """
    for record in (GATE_ROUND, SEALED_SELECTED, SEALED_REFERENCE, REPORT_TARGET):
        checked = outcome_classes.read({"outcomes": record})
        assert checked is not None
        assert (checked["items"], checked["counts"]) == (record["items"], record["counts"])
    assert GATE_ROUND["counts"] == {"scored": 0, "rejected": 0, "no_submission": 0,
                                    "timeout": 2, "error": 2}
    assert SEALED_SELECTED["counts"] == {"scored": 0, "rejected": 1, "no_submission": 1,
                                          "timeout": 0, "error": 0}
    assert SEALED_REFERENCE["counts"] == {"scored": 1, "rejected": 1, "no_submission": 0,
                                           "timeout": 0, "error": 0}
    assert REPORT_TARGET["counts"] == {"scored": 0, "rejected": 1, "no_submission": 0,
                                        "timeout": 0, "error": 0}


# --------------------------------------------------------------------------
# one judgement
# --------------------------------------------------------------------------
def test_no_unit_scored_is_the_judgement_and_a_partial_measurement_is_not():
    assert outcome_classes.unmeasured(GATE_ROUND) is True
    assert outcome_classes.unmeasured(
        _record({"a": outcome_classes.REJECTED, "b": outcome_classes.ERROR})
    ) is True
    # Clean non-timeout completion with zero errors is accepted as a valid zero/penalty score.
    assert outcome_classes.unmeasured(SEALED_SELECTED) is False
    assert outcome_classes.unmeasured(REPORT_TARGET) is False
    # One scored unit of two is a measurement, as it has always been.
    assert outcome_classes.unmeasured(SEALED_REFERENCE) is False
    # Nothing to judge: no record, an empty one, a malformed one.
    assert outcome_classes.unmeasured(None) is False
    assert outcome_classes.unmeasured({}) is False
    assert outcome_classes.unmeasured({"items": 0, "counts": {"scored": 0}}) is False


def test_the_counts_a_refusal_quotes_are_every_class_in_reading_order():
    assert outcome_classes.counts_text(SEALED_SELECTED) == (
        "scored 0, rejected 1, no_submission 1, timeout 0, error 0")


def test_the_row_projection_is_flat_because_a_journal_row_keeps_one_level(tmp_path):
    """A nested ``counts`` reaches a trajectory row as nothing at all.

    Measured through the journal rather than asserted in prose: it keeps a
    mapping one level deep and scalar, which is why the counts travel flat in
    a row and nested everywhere the medium is a JSON file.
    """
    from multivac_rsi.monitor import TrajectoryJournal
    journal = TrajectoryJournal(tmp_path / "trajectory.jsonl", render_md=False)
    nested = journal.append("probe", outcomes={"items": 2, "counts": SEALED_REFERENCE["counts"]})
    assert "counts" not in nested["outcomes"]
    flat = journal.append("probe", outcomes=outcome_classes.counts_row(SEALED_REFERENCE))
    assert flat["outcomes"] == {"items": 2, "scored": 1, "rejected": 1,
                                "no_submission": 0, "timeout": 0, "error": 0}


# --------------------------------------------------------------------------
# the in-round path: the shape FIX-J's all-error rule let through
# --------------------------------------------------------------------------
def test_a_round_whose_units_timed_out_and_erred_measured_nothing_either(tmp_path):
    """#8's own gate round: 2 timeout + 2 error, so ``error != items``.

    The receipt's metric names here are the harness's; what is #8's is the
    outcome record, which is what the rule reads.
    """
    broker, backend, journal = session(tmp_path, GATE_ROUND)
    try:
        status = submit(broker)
        assert status["status"] == "failed" and status["terminal"] is True
        assert broker.iteration_status()["completed_attempts"] == 0
        assert submitted(journal) == []
        written = json.loads(next((tmp_path / "eval").glob("**/finalization_error.json"))
                             .read_text(encoding="utf-8"))
        assert "lacked an error-free non-timeout completion" in written["error"]
        # The counts are in the refusal: a reader sees which classes they were.
        assert "timeout 2, error 2" in written["error"]
    finally:
        broker.close()


def test_a_round_that_scored_one_unit_of_two_is_still_a_round(tmp_path):
    broker, _, journal = session(tmp_path, SEALED_REFERENCE)
    try:
        assert submit(broker)["status"] == "completed"
        assert broker.iteration_status()["completed_attempts"] == 1
        assert len(submitted(journal)) == 1
    finally:
        broker.close()


# --------------------------------------------------------------------------
# the final path
# --------------------------------------------------------------------------
def _backend(metrics, outcomes):
    class Adapter:
        def score(self, candidate, target, *, run_dir):
            return EvaluationReceipt(
                adapter=NAME, evaluator_fingerprint=None,
                model_fingerprint=target["execution_context"]["candidate_sha256"],
                metrics=dict(metrics),
                metadata={"split": target.get("split"),
                          **({"outcomes": outcomes} if outcomes is not None else {})})

    return ThreadedEvaluationBackend(
        lambda target: Adapter(),
        EvaluationCapabilities(name=NAME, modalities=frozenset({"program"}),
                               candidate_kinds=frozenset({KIND})))


def _target(split="held_out"):
    return {"config_id": "pka-final", "modality": "program", "candidate_kind": KIND,
            "feedback": "none", "split": split, "backend_api_version": API_VERSION,
            "metrics": [{"id": "max_abs_pka_error", "direction": "minimize"},
                        {"id": "feasible_rate", "direction": "maximize"},
                        {"id": "passed", "direction": "maximize"}]}


def _final(tmp_path, metrics, outcomes, *, root="final_evaluation", split="held_out"):
    return EvalBroker.open_final(
        _target(split), receipt_root=tmp_path / "run" / root,
        evaluation_backend=_backend(metrics, outcomes),
        monitor=Monitor(journal=TrajectoryJournal(tmp_path / "run/trajectory.jsonl",
                                                  render_md=False)))


def _completed(tmp_path):
    return [row for row in _journal(tmp_path) if row["event"] == "final_evaluation_completed"]


ALL_TIMEOUT = _record({"aisle-pka-1ul": outcome_classes.TIMEOUT,
                       "aisle-pka-2ul": outcome_classes.TIMEOUT,
                       "aisle-pka-3ul": outcome_classes.TIMEOUT,
                       "aisle-pka-4ul": outcome_classes.TIMEOUT})
REJECTED_AND_ERROR = _record({"aisle-pka-1ul": outcome_classes.REJECTED,
                              "aisle-pka-2ul": outcome_classes.ERROR})


@pytest.mark.parametrize("outcomes, root, split", [
    (SEALED_SELECTED, "final_evaluation", "held_out"),
    # The same path writes a report target's receipts, under its own root.
    (REPORT_TARGET, "report_targets/test/final_evaluation", "test"),
], ids=["sealed", "report_target"])
def test_a_final_evaluation_with_clean_non_timeout_completion_is_accepted(tmp_path, outcomes, root, split):
    path, digest = _candidate(tmp_path)
    final = _final(tmp_path, UNSCORED_METRICS, outcomes, root=root, split=split)
    try:
        answer = final.submit_attempt({"kind": KIND}, designated=_designated(path, digest))
    finally:
        final.close()
    assert answer["accepted"] is True and answer["metrics"] == UNSCORED_METRICS
    assert answer["outcomes"]["counts"] == outcomes["counts"]
    rows = _completed(tmp_path)
    assert len(rows) == 1 and rows[0]["ok"] is True
    assert "unmeasured" not in rows[0]
    assert rows[0]["outcomes"] == outcome_classes.counts_row(outcomes)
    assert rows[0]["split"] == split
    assert rows[0]["evaluation_handle"]


@pytest.mark.parametrize("outcomes, root, split", [
    (GATE_ROUND, "final_evaluation", "held_out"),
    (ALL_TIMEOUT, "final_evaluation", "held_out"),
    (REJECTED_AND_ERROR, "report_targets/test/final_evaluation", "test"),
], ids=["gate_round", "all_timeout", "report_target_rejected_and_error"])
def test_a_final_evaluation_that_scored_nothing_is_refused_and_says_why(tmp_path, outcomes, root, split):
    path, digest = _candidate(tmp_path)
    final = _final(tmp_path, UNSCORED_METRICS, outcomes, root=root, split=split)
    try:
        with pytest.raises(EvalBrokerError, match="measured no unit"):
            final.submit_attempt({"kind": KIND}, designated=_designated(path, digest))
    finally:
        final.close()
    rows = _completed(tmp_path)
    assert len(rows) == 1 and rows[0]["ok"] is False
    # Its own field: ``outcome`` is the journal's, with six values of its own
    # (``event_outcome.VALUES``), and this row is ``failed`` in that vocabulary.
    assert rows[0]["unmeasured"] is True
    assert rows[0]["outcome"] == "failed"
    # Concise clause in the row (< 240 chars so tail-keeping never truncates the subject).
    assert len(rows[0]["error"]) < 240
    assert rows[0]["error"] == (
        "unmeasured across %d units: no scored unit and no error-free non-timeout completion (%s)"
        % (outcomes["items"], outcome_classes.counts_text(outcomes))
    )
    # Flat, because a row keeps a mapping one level deep and scalar.
    assert rows[0]["outcomes"] == outcome_classes.counts_row(outcomes)
    assert rows[0]["outcomes"]["scored"] == 0
    assert rows[0]["outcomes"]["items"] == outcomes["items"]
    # The three fields that made that run's four rows indistinguishable.
    assert rows[0]["split"] == split
    assert rows[0]["evaluation_handle"]
    assert rows[0]["label"] == "selected"


def test_a_final_evaluation_that_scored_one_unit_is_a_score_with_its_denominator(tmp_path):
    path, digest = _candidate(tmp_path)
    final = _final(tmp_path, PARTIAL_METRICS, SEALED_REFERENCE)
    try:
        answer = final.submit_attempt({"kind": KIND}, designated=_designated(path, digest))
    finally:
        final.close()
    assert answer["accepted"] is True and answer["metrics"] == PARTIAL_METRICS
    # Accepted as a score -- and the denominator travels with it, in the answer
    # the final protocol reads and in the journal a reader reads.
    assert answer["outcomes"]["counts"] == SEALED_REFERENCE["counts"]
    rows = _completed(tmp_path)
    assert len(rows) == 1 and rows[0]["ok"] is True
    assert "unmeasured" not in rows[0]
    assert rows[0]["outcomes"] == {"items": 2, "scored": 1, "rejected": 1,
                                   "no_submission": 0, "timeout": 0, "error": 0}
    assert rows[0]["split"] == "held_out"
    assert rows[0]["evaluation_handle"]


def test_a_final_evaluation_whose_receipt_classifies_nothing_is_judged_as_before(tmp_path):
    """No record is not a refusal: ``unclassified`` was never a verdict."""
    path, digest = _candidate(tmp_path)
    final = _final(tmp_path, UNSCORED_METRICS, None)
    try:
        answer = final.submit_attempt({"kind": KIND}, designated=_designated(path, digest))
    finally:
        final.close()
    assert answer["accepted"] is True
    assert "outcomes" not in answer
    rows = _completed(tmp_path)
    assert len(rows) == 1 and rows[0]["ok"] is True and "outcomes" not in rows[0]
