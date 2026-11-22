"""A completed evaluation the Host could not accept is not a failed evaluation.

Written from one run. In ``aisle-pka-smoke-20261117e`` the ``generation_harness``
reference evaluation completed at 03:54:51 with a receipt on disk -- metrics
measured, ``model_fingerprint`` equal to the frozen candidate's digest,
``backend_state.json`` saying ``state: completed, error: null`` -- and at 05:45:44
the Agent's candidate submission was refused with *"the generation_harness
reference evaluation failed; request it again with retry_failed"*. Three distinct
defects stood behind that one line, and this file pins all three:

* **The raise.** The run declared ``feedback: per_task`` on a target whose
  scored metric is non-public (``feedback_detail: "validity"``), so the checker
  projected rows of feasibility and the checker's reason -- which the task
  package documents as the intended feedback -- and ``per_task_rows`` refused
  every feasible row for carrying no ``measured_value``: the per-instance form
  of the very metric the target withholds. The configuration could not be
  satisfied by any evaluation, so no retry could ever have helped.
* **The classification.** It was reported as a *failed* evaluation and the Agent
  was told to request it again. It cost an hour and fifty-one minutes of
  deliberation against a result the Broker would not accept, and then a second
  reference evaluation on a fresh lease.
* **The diagnosability.** ``entry["error"]`` was in-memory only and the
  controller's stdout was not captured, so the exception that blocked the run
  existed in no file. The operator had the refusal and nothing to read.
"""
from __future__ import annotations

import json
import time

import pytest

from multivac_rsi.adapters import ArtifactStoreAdapter, EvaluationReceipt
from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.eval_broker import EvalBroker, EvalBrokerError, EvaluationProjectionError
from multivac_rsi.monitor import TrajectoryJournal
from multivac_rsi.evaluation_backend import (
    EvaluationCapabilities, EvaluationHandle, EvaluationStatus,
)

SCORE = "max_abs_error"

#: What a validity-only checker projects: feasibility, the checker's own word,
#: and the time. Never the error, which is the metric the target withholds.
VALIDITY_ROWS = {"p1": {"feasible": True, "seconds": 0.0, "note": "checked"},
                 "p2": {"feasible": False, "seconds": 0.0, "note": "exit_code"}}


def target(*, disclosed: bool, required: bool = True) -> dict:
    return {
        "adapter": "rows-eval", "candidate_kind": "code", "feedback": "per_task",
        "metrics": [{"id": SCORE, "direction": "minimize", "public": disclosed},
                    {"id": "feasible_rate", "direction": "maximize", "public": True}],
        "evaluator_runtime": {"fingerprint": "fixed-protocol"},
        "baseline": {"reference_id": "base", "metric": SCORE, "required": required,
                     "comparison": "matched_reference"},
    }


class Backend:
    """A native backend whose receipt is always valid; its rows are the question."""

    def __init__(self, rows):
        self.rows = rows
        self.targets: dict[str, dict] = {}
        self.evaluations = 0

    def capabilities(self):
        return EvaluationCapabilities(
            name="rows-eval", candidate_kinds=frozenset({"code"}),
            feedback_modes=frozenset({"aggregate", "per_task", "none"}), cancel_pending=False)

    def cancel(self, handle):
        raise NotImplementedError

    def usage(self, handle):
        return {"wall_s": None}

    def evaluate(self, candidate, target, *, run_dir):
        run_dir.mkdir(parents=True, exist_ok=True)
        self.evaluations += 1
        handle = EvaluationHandle("eval-%d" % self.evaluations, "rows-eval", run_dir)
        self.targets[handle.id] = target
        return handle

    def status(self, handle):
        now = time.time()
        return EvaluationStatus(handle, "completed", now, started_at=now, ended_at=now)

    def wait(self, handle, **kwargs):
        return self.status(handle)

    def resume(self, handle):
        return handle

    def receipt(self, handle):
        context = self.targets[handle.id]["execution_context"]
        return EvaluationReceipt("rows-eval", "fixed-protocol", context["candidate_sha256"],
                                 {SCORE: 3.78, "feasible_rate": 0.5},
                                 metadata={"per_task": self.rows})


def session(tmp_path, *, rows=None, disclosed: bool, required: bool = True):
    backend = Backend(VALIDITY_ROWS if rows is None else rows)
    journal = TrajectoryJournal(tmp_path / "ledger.jsonl", render_md=False)
    broker = EvalBroker.open(
        None, workroot=tmp_path / "work", run_dir=tmp_path / "eval", journal=journal,
        evaluation_backend=backend, evaluation_target=target(disclosed=disclosed, required=required),
        artifact_adapter=ArtifactStoreAdapter(ArtifactStore(tmp_path / "store")))
    candidate = broker.workroot / "candidate.txt"
    candidate.write_text("candidate", encoding="utf-8")
    broker.bind_reference("base", candidate)
    return broker, backend, journal


def events(journal, name):
    if not journal.path.exists():
        return []
    rows = [json.loads(line) for line in journal.path.read_text(encoding="utf-8").splitlines() if line]
    return [row for row in rows if row.get("event") == name]


def reference(broker):
    ack = broker.submit_reference({"reference_id": "base"})
    return broker.attempt_status({"attempt_id": ack["attempt_id"]})


# ------------------------------------------------------------- 1. the raise
def test_a_validity_only_target_accepts_rows_that_report_feasibility(tmp_path):
    """The live configuration, end to end: a non-public scored metric and
    per-task feedback. The rows the checker projects are the ones its task
    package documents, so the reference completes and its metrics are the one
    public figure."""
    broker, backend, journal = session(tmp_path, disclosed=False)
    try:
        status = reference(broker)
        assert status["status"] == "completed" and status["terminal"] is True
        # Only the public metric reaches the Agent; the withheld error does not.
        assert status["metrics"] == {"feasible_rate": pytest.approx(0.5)}
        assert SCORE not in status["metrics"]
        assert [e["reference_id"] for e in events(journal, "reference_completed")] == ["base"]
        assert events(journal, "evaluation_finalization_failed") == []
        # And the Agent can now be measured, which is what the run could not do.
        ack = broker.submit_attempt({"kind": "code", "path": "candidate.txt", "async": True})
        measured = broker.attempt_status({"attempt_id": ack["attempt_id"]})
        assert measured["status"] == "completed"
        rows = broker.last_result()["per_item"]
        assert sorted(rows) == ["p1", "p2"]
        assert rows["p1"] == {"feasible": True, "seconds": 0.0, "note": "checked"}
        assert all("measured_value" not in row for row in rows.values())
    finally:
        broker.close()


def test_a_validity_only_target_still_refuses_the_figure_it_withholds(tmp_path):
    """The rule holds in both directions: a withheld metric may not reappear as
    a per-instance disclosure."""
    rows = {"p1": {"feasible": True, "measured_value": 3.78, "note": "checked"}}
    broker, _, _ = session(tmp_path, rows=rows, disclosed=False)
    try:
        assert reference(broker)["status"] == "rejected"
    finally:
        broker.close()


# ----------------------------------------------------- 2. the classification
def test_a_projection_failure_is_rejected_and_never_reported_as_failed(tmp_path):
    """A disclosing target whose evaluator reports a solved instance with no
    figure is a real refusal -- and still not a failed evaluation. The receipt
    was accepted; the Host's projection of it was not."""
    broker, _, _ = session(tmp_path, disclosed=True)
    try:
        status = reference(broker)
        assert status["status"] == "rejected"
        assert status["terminal"] is True and status["retryable"] is False
        # Not a failure: no failure category, and not the failure wording.
        assert "failure" not in status
        assert "could not accept its result" in status["error"]
        assert status["finalization_error"] == {"type": "EvaluationProjectionError"}
        # The Agent is not handed evaluator text, which can name held-out instances.
        assert "p1" not in json.dumps(status)
    finally:
        broker.close()


def test_a_rejected_reference_is_not_evaluated_again_on_retry_failed(tmp_path):
    """The second evaluation the run paid for. ``retry_failed`` on a rejected
    reference re-measures the same frozen candidate to the same receipt and the
    same refusal, so it does not start one."""
    broker, backend, _ = session(tmp_path, disclosed=True)
    try:
        first = broker.submit_reference({"reference_id": "base"})
        assert backend.evaluations == 1
        again = broker.submit_reference({"reference_id": "base", "retry_failed": True})
        assert backend.evaluations == 1
        assert again["attempt_id"] == first["attempt_id"] and again["status"] == "rejected"
        assert "retry_failed" not in again["next_step"]
        assert "cannot change it" in again["next_step"]
    finally:
        broker.close()


def test_a_candidate_blocked_by_a_rejected_reference_is_not_told_to_retry_it(tmp_path):
    """The line the run actually printed. The baseline is required and
    unavailable, so the candidate is still refused -- but not with a retry the
    Agent cannot act on."""
    broker, _, _ = session(tmp_path, disclosed=True)
    try:
        assert reference(broker)["status"] == "rejected"
        with pytest.raises(EvalBrokerError) as caught:
            broker.submit_attempt({"kind": "code", "path": "candidate.txt", "async": True})
        message = str(caught.value)
        assert "retry_failed" not in message and "reference evaluation failed" not in message
        assert "could not accept its result" in message and "a run owner" in message
    finally:
        broker.close()


def test_an_invalid_receipt_is_still_a_failed_evaluation(tmp_path):
    """The boundary. ``rejected`` is for a receipt the contract accepted; a
    receipt the contract refuses stays an evaluator failure the Agent may
    request again, because a fresh evaluation can produce a good one."""
    broker, backend, _ = session(tmp_path, disclosed=False)
    backend.receipt = lambda handle: EvaluationReceipt(
        "rows-eval", "wrong-protocol", "whatever", {SCORE: 1.0, "feasible_rate": 1.0}, metadata={})
    try:
        status = reference(broker)
        assert status["status"] == "failed"
        assert status["failure"] == {"kind": "evaluator", "retryable": False}
    finally:
        broker.close()


# ------------------------------------------------------ 3. the diagnosability
def test_the_finalization_error_is_written_beside_the_receipt(tmp_path):
    """What the run lost. The exception has to outlive the process that raised
    it, in the evaluation's own directory, with its type and its message."""
    broker, _, _ = session(tmp_path, disclosed=True)
    try:
        ack = broker.submit_reference({"reference_id": "base"})
        broker.attempt_status({"attempt_id": ack["attempt_id"]})
        path = tmp_path / "eval/evaluation_runs" / ack["attempt_id"] / "finalization_error.json"
        assert path.exists(), "a finalization failure has to be readable after the run"
        recorded = json.loads(path.read_text(encoding="utf-8"))
        assert recorded["schema_version"] == "multivac_rsi.evaluation_finalization_error.v1"
        assert recorded["attempt_id"] == ack["attempt_id"]
        assert recorded["reference_id"] == "base" and recorded["purpose"] == "reference"
        assert recorded["backend_state"] == "completed" and recorded["accepted"] is False
        assert recorded["public_status"] == "rejected" and recorded["retryable"] is False
        assert recorded["error_type"] == "EvaluationProjectionError"
        # The message itself, which is the one thing that was nowhere on disk.
        assert "its own figure is the point of the row" in recorded["error"]
        assert "p1" in recorded["error"]
    finally:
        broker.close()


def test_the_finalization_error_is_announced_on_the_journal(tmp_path):
    """So that a blocked run is visible without reading every evaluation
    directory, and a monitor rule has an event to act on."""
    broker, _, journal = session(tmp_path, disclosed=True)
    try:
        ack = broker.submit_reference({"reference_id": "base"})
        broker.attempt_status({"attempt_id": ack["attempt_id"]})
        noted = events(journal, "evaluation_finalization_failed")
        assert len(noted) == 1
        row = noted[0]
        assert row["attempt_id"] == ack["attempt_id"] and row["reference_id"] == "base"
        assert row["error_type"] == "EvaluationProjectionError"
        assert row["public_status"] == "rejected" and row["retryable"] is False
        assert "its own figure is the point of the row" in row["error"]
        assert row["recorded_at"].endswith("finalization_error.json")
        # The journal never claims the reference completed.
        assert events(journal, "reference_completed") == []
    finally:
        broker.close()


def test_the_recorded_error_survives_repeated_observation(tmp_path):
    """``attempt_status`` is polled. The classification and the record are
    written once and read the same way every time after."""
    broker, _, journal = session(tmp_path, disclosed=True)
    try:
        ack = broker.submit_reference({"reference_id": "base"})
        seen = [broker.attempt_status({"attempt_id": ack["attempt_id"]})["status"] for _ in range(4)]
        assert seen == ["rejected"] * 4
        assert len(events(journal, "evaluation_finalization_failed")) == 1
    finally:
        broker.close()


def test_a_projection_crash_is_wrapped_rather_than_escaping_finalization(tmp_path):
    """A plugin that raises something other than a Broker error used to escape
    ``attempt_status`` itself: the entry was never finalized, no error was
    recorded, and every later poll raised again. It is a projection failure like
    any other, named by its type."""
    broker, _, _ = session(tmp_path, disclosed=False)

    class Crashing:
        def project_feedback(self, receipt, *, policy):
            raise TypeError("plugin projected nonsense")

    broker.evaluation_adapter = Crashing()
    try:
        receipt = EvaluationReceipt("rows-eval", "fixed-protocol", "digest",
                                    {SCORE: 1.0, "feasible_rate": 1.0}, metadata={"per_task": VALIDITY_ROWS})
        with pytest.raises(EvaluationProjectionError, match=r"TypeError: plugin projected nonsense"):
            broker._adapter_metrics(receipt, candidate_sha256="digest")
    finally:
        broker.close()
