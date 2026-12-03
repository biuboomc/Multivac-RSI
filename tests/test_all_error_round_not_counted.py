"""A candidate round in which no unit was measured is not a round.

Written from one run. In the OSWorld acceptance smoke of 2026-11-23 a lower
round's ten tasks all had their first model request refused. The receipt's
metrics were a legal-looking ``overall_score 0.0`` (and ``agent_error_rate
1.0``, which no gate reads); the round was completed, counted towards the
run's 30 attempts, journalled as a submission, and the layer above was
activated on it and committed a harness change.

The outcome record (``multivac_rsi.outcome_classes``) is the one place a
plugin says per unit whether anything was measured. When it says *no unit
was*, the Broker does not complete the round: it fails as an evaluator
failure, with the reason written beside the receipt. A failed evaluation
never enters the attempt history, so -- exactly like every other failed
evaluation -- it counts towards neither ``min_attempts`` nor
``max_attempts``, opens no layer boundary, and the same candidate may be
submitted again.

The rule this file was written for refused only a round in which every unit
ended in ``error``, which is narrower than "no unit was measured": the pKa
smoke ``pkasmoke08-20261125zc`` lost a round to ``2 timeout + 2 error``, and
that round was completed with the task's penalty value as its score. The
condition is now ``outcome_classes.unmeasured`` and the round below is one
instance of it; ``test_unscored_evaluation_is_not_a_score`` holds the others
and the same judgement on the final path.
"""
from __future__ import annotations

import json
import time

from multivac_rsi.adapters import ArtifactStoreAdapter, EvaluationReceipt
from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.eval_broker import EvalBroker
from multivac_rsi.evaluation_backend import EvaluationCapabilities, EvaluationHandle, EvaluationStatus
from multivac_rsi.monitor import TrajectoryJournal
from multivac_rsi import outcome_classes

#: That receipt's metrics, as written.
METRICS = {"overall_score": 0.0, "scored_task_rate": 1.0, "agent_error_rate": 1.0}


def classes(errors: int, scored: int = 0) -> dict:
    items = {"task-%03d" % index: outcome_classes.ERROR for index in range(1, errors + 1)}
    items.update({"task-%03d" % index: outcome_classes.SCORED for index in range(errors + 1, errors + scored + 1)})
    return outcome_classes.summarize(items, {key: 0.0 for key in items}, metric="overall_score")


TARGET = {
    "adapter": "unit-eval", "candidate_kind": "code", "feedback": "aggregate",
    "metrics": [{"id": "overall_score", "direction": "maximize", "public": True}],
    "evaluator_runtime": {"fingerprint": "fixed-protocol"},
}


class Backend:
    def __init__(self, outcomes):
        self.outcomes = outcomes
        self.targets: dict[str, dict] = {}
        self.evaluations = 0

    def capabilities(self):
        return EvaluationCapabilities(
            name="unit-eval", candidate_kinds=frozenset({"code"}),
            feedback_modes=frozenset({"aggregate", "none"}), cancel_pending=False)

    def cancel(self, handle):
        raise NotImplementedError

    def usage(self, handle):
        return {"wall_s": None}

    def evaluate(self, candidate, target, *, run_dir):
        run_dir.mkdir(parents=True, exist_ok=True)
        self.evaluations += 1
        handle = EvaluationHandle("eval-%d" % self.evaluations, "unit-eval", run_dir)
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
        return EvaluationReceipt("unit-eval", "fixed-protocol", context["candidate_sha256"], dict(METRICS),
                                 metadata={"agent_errors": 10, "outcomes": self.outcomes})


def session(tmp_path, outcomes):
    backend = Backend(outcomes)
    journal = TrajectoryJournal(tmp_path / "ledger.jsonl", render_md=False)
    broker = EvalBroker.open(
        None, workroot=tmp_path / "work", run_dir=tmp_path / "eval", journal=journal,
        evaluation_backend=backend, evaluation_target=dict(TARGET),
        artifact_adapter=ArtifactStoreAdapter(ArtifactStore(tmp_path / "store")))
    (broker.workroot / "candidate.txt").write_text("candidate", encoding="utf-8")
    return broker, backend, journal


def submitted(journal) -> list[dict]:
    rows = [json.loads(line) for line in journal.path.read_text(encoding="utf-8").splitlines() if line]
    return [row for row in rows if row.get("event") == "submit" and row.get("ok")]


def submit(broker) -> dict:
    ack = broker.submit_attempt({"kind": "code", "path": "candidate.txt", "async": True})
    return broker.attempt_status({"attempt_id": ack["attempt_id"]})


def test_a_round_with_every_unit_in_error_is_failed_and_not_counted(tmp_path):
    broker, backend, journal = session(tmp_path, classes(10))
    try:
        status = submit(broker)
        assert status["status"] == "failed" and status["terminal"] is True
        assert "failure" in status
        assert broker.iteration_status()["completed_attempts"] == 0
        assert submitted(journal) == []
        written = json.loads((tmp_path / "eval").glob("**/finalization_error.json").__next__()
                             .read_text(encoding="utf-8"))
        assert written["public_status"] == "failed" and written["retryable"] is True
        assert "lacked an error-free non-timeout completion" in written["error"]
        # Nothing about it is final: once the units run, the same candidate is measured.
        backend.outcomes = classes(9, scored=1)
        again = submit(broker)
        assert again["status"] == "completed"
        assert broker.iteration_status()["completed_attempts"] == 1
        assert len(submitted(journal)) == 1
    finally:
        broker.close()


def test_a_round_with_one_measured_unit_is_an_ordinary_round(tmp_path):
    broker, _, journal = session(tmp_path, classes(9, scored=1))
    try:
        assert submit(broker)["status"] == "completed"
        assert broker.iteration_status()["completed_attempts"] == 1
        assert len(submitted(journal)) == 1
    finally:
        broker.close()


def test_a_round_whose_evaluation_reports_no_classes_is_not_judged_by_them(tmp_path):
    broker, _, _ = session(tmp_path, None)
    try:
        broker.evaluation_backend.receipt = lambda handle, _b=broker.evaluation_backend: EvaluationReceipt(
            "unit-eval", "fixed-protocol", _b.targets[handle.id]["execution_context"]["candidate_sha256"],
            dict(METRICS), metadata={})
        assert submit(broker)["status"] == "completed"
    finally:
        broker.close()
