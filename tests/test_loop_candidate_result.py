"""The framework's own evaluation must wait for the number it hands onward.

``evaluate`` returns when the attempt is accepted, not when it is scored, and
``last_result`` reports ``{"status": "pending"}`` rather than raising. On epfl6
nothing waited, so ``reflect``, the algorithm's ``gate`` stage and ``record``
all read that dict as the lap's result and the ledger recorded no value for two
laps the gate had scored 1.807714097870419 and 2.063583926554019.
"""

from __future__ import annotations

import pytest

from multivac_rsi.eval_broker import EvalBrokerError
from multivac_rsi.loop_host import StopLap, candidate_evaluated


class Journal:
    def __init__(self):
        self.events = []

    def append(self, event, **fields):
        self.events.append((event, fields))

    def named(self, event):
        return [fields for name, fields in self.events if name == event]


class Broker:
    """Answers a queue of statuses, then one ``last_result``."""

    def __init__(self, statuses, result=None, error=None):
        self.statuses = list(statuses)
        self.result = result
        self.error = error
        self.waits = []
        self.result_calls = 0

    def wait_attempt(self, req):
        self.waits.append(dict(req))
        return self.statuses.pop(0)

    def last_result(self, req=None):
        self.result_calls += 1
        if self.error is not None:
            raise self.error
        return dict(self.result or {})


SCORED = {"attempt_id": "att-1", "aggregate": 1.807714097870419,
          "metrics": {"mean_lut_ratio": 1.807714097870419}}


def test_a_pending_submission_is_waited_for_and_its_result_attached():
    broker = Broker([{"attempt_id": "att-1", "status": "running"},
                     {"attempt_id": "att-1", "status": "completed"}],
                    result=SCORED)
    journal = Journal()
    gate = candidate_evaluated(broker, journal,
                               {"attempt_id": "att-1", "status": "pending"},
                               step_id="round/1/experiment/0", timeout_s=60)
    assert gate["status"] == "completed"
    assert gate["result"]["metrics"]["mean_lut_ratio"] == 1.807714097870419
    assert [req["attempt_id"] for req in broker.waits] == ["att-1", "att-1"]


def test_a_submission_naming_no_attempt_keeps_the_synchronous_path():
    """A backend that answers at once has nothing to wait on."""
    broker = Broker([], result=SCORED)
    gate = candidate_evaluated(broker, Journal(), {"status": None},
                               step_id="s", timeout_s=60)
    assert gate["result"]["metrics"]["mean_lut_ratio"] == 1.807714097870419
    assert broker.waits == []


@pytest.mark.parametrize("ended", ["failed", "cancelled"])
def test_an_attempt_that_ended_badly_carries_no_result(ended):
    """It is not an error here: the lap records that there is no number."""
    broker = Broker([{"attempt_id": "att-1", "status": ended}], result=SCORED)
    gate = candidate_evaluated(broker, Journal(),
                               {"attempt_id": "att-1", "status": "pending"},
                               step_id="s", timeout_s=60)
    assert gate["status"] == ended
    assert "result" not in gate
    assert broker.result_calls == 0, "it asked for a result anyway"


def test_the_deadline_is_named_when_it_expires():
    broker = Broker([{"attempt_id": "att-1", "status": "running"}])
    journal = Journal()
    with pytest.raises(StopLap, match="loop.reference_timeout_s"):
        candidate_evaluated(broker, journal,
                            {"attempt_id": "att-1", "status": "pending"},
                            step_id="s", timeout_s=0)
    assert journal.named("loop_framework_evaluation")[0]["ok"] is False


def test_a_result_still_pending_after_a_terminal_status_is_recorded_not_passed_on():
    """The dict that says 'pending' is not a score and must not read as one."""
    broker = Broker([{"attempt_id": "att-1", "status": "completed"}],
                    result={"status": "pending", "attempt_ids": ["att-1"],
                            "next_operation": "eval.wait"})
    journal = Journal()
    gate = candidate_evaluated(broker, journal,
                               {"attempt_id": "att-1", "status": "pending"},
                               step_id="s", timeout_s=60)
    assert "result" not in gate
    rows = journal.named("loop_framework_result")
    assert rows and rows[0]["ok"] is False
    assert "still pending" in rows[0]["error"]


def test_a_broker_error_is_recorded_rather_than_swallowed():
    """Swallowing it left no trace of why a lap had no number."""
    broker = Broker([{"attempt_id": "att-1", "status": "completed"}],
                    error=EvalBrokerError("no eval result in this session",
                                          "policy"))
    journal = Journal()
    gate = candidate_evaluated(broker, journal,
                               {"attempt_id": "att-1", "status": "pending"},
                               step_id="s", timeout_s=60)
    assert "result" not in gate
    rows = journal.named("loop_framework_result")
    assert rows and rows[0]["ok"] is False
    assert "no eval result" in rows[0]["error"]
