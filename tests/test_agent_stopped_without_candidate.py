"""An Agent that stops its own session with no selection ends one of three named ways.

aisle-pka-harness-20261119a gen0: the Agent spent three turns and 13 M tokens
solving a task instance itself, wrote ``{"stop": true}`` and ended the session
with ``completed_attempts: 0``. The run said ``task_finalization_failed`` with
"Agent did not finish and select a completed candidate" -- the words of a
final protocol that broke.

Finalization alone decides which ending it was, because it alone knows what
else could have ended the run (a loop deadline, a budget, the session clock)
and what the gate claimed and completed. It counts with the gate, live, never
with the session report's snapshot. ``result.json`` and the console read the
name it recorded and never infer one, so the two summaries cannot disagree
with it.
"""
import json
from types import SimpleNamespace

import pytest

from multivac_rsi.monitoring.runtime import (AGENT_STOP_ENDINGS, AGENT_STOPPED_NO_ATTEMPT_COMPLETED,
                                        AGENT_STOPPED_WITHOUT_CANDIDATE, AGENT_STOPPED_WITHOUT_SELECTING,
                                        recorded_ending)
from multivac_rsi.run_config import _finalized_report
from multivac_rsi.run_facts import verdict
from multivac_rsi.run_result import derive_result
from test_session_time_handover import _setup, final_session  # noqa: F401 -- fixture

#: The session report that run's runner wrote.
STOPPED = {"ok": False, "harness": "dsh", "stop": "agent", "turns": 3, "completed_attempts": 0, "returncode": 1}
GENERIC = "Agent did not finish and select a completed candidate"
NONE = {"submitted": 0, "completed": 0, "running": 0, "failed": 0, "refused": 0, "unaccounted": 0}


def _finalize(tmp_path, report, **counts):
    setup, host, package, _ = _setup(tmp_path, best=None)
    if counts:
        setup.broker.iteration_status = lambda: {"submissions": {**NONE, **counts}}
    return setup, setup.finalize(host, package, report)


def test_nothing_submitted(tmp_path, final_session):
    setup, result = _finalize(tmp_path, STOPPED, submitted=0)
    assert result["ok"] is False and result["ending"] == AGENT_STOPPED_WITHOUT_CANDIDATE
    assert result["submissions"] == NONE and "without submitting a candidate" in result["reason"]
    assert setup.broker.designated == [] and final_session.seen == []


def test_submissions_the_gate_refused_are_said_to_be_refused(tmp_path, final_session):
    """An Agent submitting violating candidates does not get to say the evaluation chain broke."""
    _, result = _finalize(tmp_path, STOPPED, submitted=30, refused=30)
    assert result["ending"] == AGENT_STOPPED_NO_ATTEMPT_COMPLETED and result["submissions"]["refused"] == 30
    assert "after submitting 30 candidates" in result["reason"]
    assert "30 refused before evaluation" in result["reason"] and "failed in evaluation" not in result["reason"]


def test_submissions_that_failed_in_evaluation_are_said_to_have_failed(tmp_path, final_session):
    _, result = _finalize(tmp_path, STOPPED, submitted=30, failed=28, refused=1, running=1)
    assert result["ending"] == AGENT_STOPPED_NO_ATTEMPT_COMPLETED
    assert "28 failed in evaluation" in result["reason"] and "1 refused before evaluation" in result["reason"]
    assert "1 still being evaluated when the run finalized" in result["reason"]


def test_the_gates_live_count_wins_over_the_sessions_snapshot(tmp_path, final_session):
    """The Agent wrote stop before its evaluation came back; it completed while the run wound down."""
    _, result = _finalize(tmp_path, STOPPED, submitted=1, completed=1)
    assert result["ending"] == AGENT_STOPPED_WITHOUT_SELECTING and result["completed_attempts"] == 1
    _, result = _finalize(tmp_path, {**STOPPED, "completed_attempts": 5}, submitted=3, completed=2, running=1)
    assert result["completed_attempts"] == 2 and "1 more still being evaluated" in result["reason"]


def test_without_the_gates_counts_nothing_is_claimed(tmp_path, final_session):
    _, result = _finalize(tmp_path, {**STOPPED, "completed_attempts": 2})
    assert "ending" not in result and result["reason"] == GENERIC


@pytest.mark.parametrize("report", [
    {"stop": "selection_missing", "turns": 4, "completed_attempts": 2},          # the own loop
    {"stop": "selection_missing", "session_stop": "agent", "completed_attempts": 2},  # the runner's rewrite
], ids=["own_loop", "runner"])
def test_selection_missing_over_an_agent_stop_is_that_ending(tmp_path, final_session, report):
    _, result = _finalize(tmp_path, {"ok": False, **report}, submitted=2, completed=2)
    assert result["ending"] == AGENT_STOPPED_WITHOUT_SELECTING


def test_a_loop_deadline_ending_is_the_deadlines_even_when_the_agent_wrote_stop(tmp_path, final_session):
    """The reviewer's case: nothing scored, the Agent wrote stop as the deadline arrived."""
    report = {**STOPPED, "loop": {"stopped": "wall_deadline"}}
    _, result = _finalize(tmp_path, report, submitted=0)
    assert "ending" not in result and "loop's wall deadline" in result["reason"]
    finalized = _finalized_report(report, result)
    assert finalized["stop"] == "task_finalization_failed"
    run = tmp_path / "run"
    (run / "control").mkdir(parents=True)
    (run / "control/monitor_result.json").write_text(json.dumps(
        {**finalized, "agent_session": {"agent_stop": "agent", "turns": 3, "completed_attempts": 0}}))
    assert "ending" not in derive_result(run)["verdict"]
    line = verdict(run)["reason"]
    assert "final evaluation did not complete" in line and "stopped its own session" not in line


@pytest.mark.parametrize("report", [
    {**STOPPED, "stop": "max_turns"}, {**STOPPED, "stop": "transport_error"},
    {"ok": False, "stop": "selection_missing", "session_stop": "attempts", "completed_attempts": 2},
], ids=["max_turns", "transport_error", "selection_missing_after_attempts"])
def test_other_session_stops_keep_their_words(tmp_path, final_session, report):
    _, result = _finalize(tmp_path, report, submitted=2, completed=2)
    assert result["ok"] is False and "ending" not in result and result["reason"] == GENERIC


@pytest.mark.parametrize("ending", sorted(AGENT_STOP_ENDINGS))
def test_each_ending_is_the_run_stop_and_both_summaries_say_it(tmp_path, ending):
    finalized = _finalized_report(STOPPED, {"ok": False, "reason": "x", "ending": ending})
    assert finalized["ok"] is False and finalized["stop"] == ending and finalized["agent_stop"] == "agent"
    assert recorded_ending(finalized) == ending
    run = tmp_path / "run"
    (run / "control").mkdir(parents=True)
    (run / "control/monitor_result.json").write_text(json.dumps(finalized))
    assert derive_result(run)["verdict"]["ending"] == ending
    line = verdict(run)["reason"]
    assert AGENT_STOP_ENDINGS[ending] in line and "final evaluation did not complete" not in line


def test_a_failed_final_protocol_keeps_its_stop():
    failed = _finalized_report({**STOPPED, "stop": "max_turns"}, {"ok": False, "reason": "x"})
    assert failed["stop"] == "task_finalization_failed" and recorded_ending(failed) is None


@pytest.mark.parametrize("record", [
    {"ok": False, "stop": ["agent"]},
    {"ok": False, "stop": {"x": 1}, "task_finalization": {"ok": False, "ending": ["agent_stopped_without_candidate"]}},
    {"ok": False, "stop": "task_finalization_failed", "task_finalization": {"ending": {"a": 1}}},
], ids=["stop_list", "stop_dict_ending_list", "ending_dict"])
def test_a_damaged_record_has_no_ending_and_raises_nothing(tmp_path, record):
    assert recorded_ending(record) is None
    assert _finalized_report(STOPPED, {"ok": False, "ending": ["x"]})["stop"] == "task_finalization_failed"


def test_a_run_recorded_before_the_endings_is_not_relabelled(tmp_path):
    """pKa gen0's own record: only finalization knew what ended it, so a reader does not guess."""
    record = {"ok": False, "stop": "task_finalization_failed", "agent_stop": "agent",
              "task_finalization": {"ok": False, "reason": GENERIC, "best_scored_attempt": None},
              "agent_session": {"agent_stop": "agent", "turns": 3, "completed_attempts": 0}}
    assert recorded_ending(record) is None
    run = tmp_path / "run"
    (run / "control").mkdir(parents=True)
    (run / "control/monitor_result.json").write_text(json.dumps(record))
    assert "ending" not in derive_result(run)["verdict"]
    assert "final evaluation did not complete" in verdict(run)["reason"]


# ---- the gate's own count -------------------------------------------------------------------------------
@pytest.fixture
def gate_session(tmp_path, monkeypatch):
    from test_practice_carryover_rounds import _session
    from multivac_rsi.task_setups import configured
    from test_configured_task_setup import FakeEvaluation
    monkeypatch.setattr(configured, "load_task_evaluation", lambda name, options: FakeEvaluation(**options))
    setup, host, mount = _session(tmp_path)
    yield host._eval_broker, mount, tmp_path
    host.close()
    setup.close(host)


def _submit(broker, mount, text):
    from multivac_rsi.compute.lease import Requester
    from multivac_rsi.eval_broker import EvalBrokerError
    (mount / "solver.txt").write_text(text)
    with pytest.raises(EvalBrokerError):
        broker.submit_attempt({"kind": "code", "path": "solver.txt"}, requester=Requester.AGENT)


def test_the_gate_tells_refused_from_failed_and_a_resume_keeps_both(gate_session, monkeypatch):
    broker, mount, tmp_path = gate_session
    refuse = SimpleNamespace(allow=False, reasons=["test refusal"])
    with monkeypatch.context() as patched:
        patched.setattr(broker.monitor, "audit_attempt", lambda **kwargs: refuse)
        _submit(broker, mount, "x = 1\n")
        _submit(broker, mount, "x = 2\n")
    refused = {**NONE, "submitted": 2, "refused": 2}
    assert broker.iteration_status()["submissions"] == refused
    # A resume restores the claimed set from saved evaluations only; the claims on disk still count,
    # and the persisted outcomes still say they were refused.
    broker._claimed_attempt_ids.clear()
    broker._submission_outcomes.clear()
    broker._restore_state()
    assert broker.iteration_status()["submissions"] == refused
    # A claim with no surviving record of its outcome is counted, as unaccounted.
    kept = dict(broker._submission_outcomes)
    broker._submission_outcomes.clear()
    assert broker.submission_counts() == {**NONE, "submitted": 2, "unaccounted": 2}
    broker._submission_outcomes.update(kept)
    # An evaluation that fails after it launched is a failure, not a refusal.
    (tmp_path / "evaluate.py").write_text("import sys\nsys.exit(3)\n")
    _submit(broker, mount, "x = 3\n")
    assert broker.iteration_status()["submissions"] == {**NONE, "submitted": 3, "refused": 2, "failed": 1}
