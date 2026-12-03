"""A reference evaluation that measured no unit is failed, not completed.

pkasmoke07-20261129b: every request of the pristine_model reference's evaluated
sessions was refused by the candidate transport's bound (the WebP images), so no
unit was scored. The broker recorded ``reference_completed`` with
``feasible_rate 0.0``, the package's value for "nothing answered", and the run
compared its candidates against that. FIX-J (``_refuse_unmeasured_round``)
refused exactly this for a round and said, of references, "not judged here".
Now the same predicate judges a reference: failed, its finalization error
written beside the receipt, and the Agent may ask for it again (spaced, as any
failed reference is).
"""
from __future__ import annotations

import json

from multivac_rsi.adapters import ArtifactStoreAdapter
from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.eval_broker import REFERENCE_FAILED_STOP, REFERENCE_FAILURE_CAP, REFERENCE_RETRY_SPACING_S, EvalBroker
from multivac_rsi.monitor import TrajectoryJournal
from test_all_error_round_not_counted import TARGET, Backend, classes

REFERENCE_TARGET = {**TARGET, "baseline": {"reference_id": "base", "metric": "overall_score", "required": False,
                                           "comparison": "matched_reference"}}


def _session(tmp_path, outcomes):
    journal = TrajectoryJournal(tmp_path / "ledger.jsonl", render_md=False)
    broker = EvalBroker.open(
        None, workroot=tmp_path / "work", run_dir=tmp_path / "eval", journal=journal,
        evaluation_backend=Backend(outcomes), evaluation_target=dict(REFERENCE_TARGET),
        artifact_adapter=ArtifactStoreAdapter(ArtifactStore(tmp_path / "store")))
    candidate = broker.workroot / "candidate.txt"
    candidate.write_text("candidate", encoding="utf-8")
    broker.bind_reference("base", candidate)
    return broker, journal


def _events(journal, name):
    rows = [json.loads(line) for line in journal.path.read_text(encoding="utf-8").splitlines() if line]
    return [row for row in rows if row.get("event") == name]


def test_a_reference_whose_every_unit_erred_is_failed_and_not_completed(tmp_path):
    broker, journal = _session(tmp_path, classes(4))
    try:
        ack = broker.submit_reference({"reference_id": "base"})
        status = broker.attempt_status({"attempt_id": ack["attempt_id"]})
        assert status["status"] == "failed"
        assert _events(journal, "reference_completed") == []
        written = json.loads(next((tmp_path / "eval").glob("**/finalization_error.json")).read_text(encoding="utf-8"))
        assert "lacked an error-free non-timeout completion" in written["error"]
        # A failed reference is one the Agent may ask for again.
        assert broker.submit_reference({"reference_id": "base"})["status"] == "failed"
    finally:
        broker.close()


def test_a_reference_that_scored_one_unit_is_completed_as_before(tmp_path):
    broker, journal = _session(tmp_path, classes(3, scored=1))
    try:
        ack = broker.submit_reference({"reference_id": "base"})
        assert broker.attempt_status({"attempt_id": ack["attempt_id"]})["status"] == "completed"
        assert len(_events(journal, "reference_completed")) == 1
    finally:
        broker.close()


def test_an_unmeasured_reference_repeated_up_to_the_cap_stops_research(tmp_path):
    """Its cause is deterministic (run b's was a bound refusing every request) and
    each retry is a whole reference evaluation on evaluator leases, so it is
    capped like any deterministic reference failure -- under its own code. The
    backend reports these evaluations ``completed``, so the failure's class has
    to come from the broker's refusal, not the backend's status."""
    broker, journal = _session(tmp_path, classes(4))
    import time
    clock = [time.time()]  # the backend stamps ended_at in real time
    broker._clock = lambda: clock[0]
    try:
        ack = broker.submit_reference({"reference_id": "base"})
        assert broker.attempt_status({"attempt_id": ack["attempt_id"]})["status"] == "failed"
        for number in range(2, REFERENCE_FAILURE_CAP + 1):
            clock[0] += REFERENCE_RETRY_SPACING_S[-1] + 1
            ack = broker.submit_reference({"reference_id": "base", "retry_failed": True})
            assert broker.attempt_status({"attempt_id": ack["attempt_id"]})["status"] == "failed", number
        clock[0] += REFERENCE_RETRY_SPACING_S[-1] + 1
        try:
            broker.submit_reference({"reference_id": "base", "retry_failed": True})
        except Exception as refused:  # noqa: BLE001 - the shape of the refusal is asserted below
            assert REFERENCE_FAILED_STOP in str(refused)
        stopped = _events(journal, REFERENCE_FAILED_STOP)
        assert len(stopped) == 1
        assert stopped[0].get("code") == "reference_unmeasured" and stopped[0].get("failures") == REFERENCE_FAILURE_CAP
    finally:
        broker.close()
