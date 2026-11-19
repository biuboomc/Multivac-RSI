"""An Agent that stops its own session with no selection ends one of three named ways.

aisle-pka-harness-20261119a gen0: the Agent spent three turns and 13 M tokens
solving a task instance itself, wrote ``{"stop": true}`` and ended the session
with ``completed_attempts: 0``. The run said ``task_finalization_failed`` with
"Agent did not finish and select a completed candidate" -- the words of a
final protocol that broke.

Finalization alone decides which ending it was, because it alone knows what
else could have ended the run (a loop deadline, a budget, the session clock)
and what the gate claimed and completed. ``result.json`` and the console read
the name it recorded and never infer one, so the two summaries cannot disagree
with it.
"""
import json

import pytest

from rsiplat.monitoring.runtime import (AGENT_STOP_ENDINGS, AGENT_STOPPED_NO_ATTEMPT_COMPLETED,
                                        AGENT_STOPPED_WITHOUT_CANDIDATE, AGENT_STOPPED_WITHOUT_SELECTING,
                                        recorded_ending)
from rsiplat.run_config import _finalized_report
from rsiplat.run_facts import verdict
from rsiplat.run_result import derive_result
from test_session_time_handover import _setup, final_session  # noqa: F401 -- fixture

#: The session report that run's runner wrote.
STOPPED = {"ok": False, "harness": "dsh", "stop": "agent", "turns": 3, "completed_attempts": 0, "returncode": 1}
GENERIC = "Agent did not finish and select a completed candidate"


def _finalize(tmp_path, report, *, submitted=None, completed=None):
    setup, host, package, _ = _setup(tmp_path, best=None)
    if submitted is not None or completed is not None:
        status = {"submitted_attempts": submitted, "completed_attempts": completed}
        setup.broker.iteration_status = lambda: {key: value for key, value in status.items() if value is not None}
    return setup, setup.finalize(host, package, report)


def test_nothing_submitted(tmp_path, final_session):
    setup, result = _finalize(tmp_path, STOPPED, submitted=0, completed=0)
    assert result["ok"] is False and result["ending"] == AGENT_STOPPED_WITHOUT_CANDIDATE
    assert result["submitted_attempts"] == 0 and "without submitting a candidate" in result["reason"]
    assert setup.broker.designated == [] and final_session.seen == []


def test_submitted_but_every_evaluation_refused_or_failed_is_its_own_ending(tmp_path, final_session):
    """Thirty broken gate rounds are not an Agent that produced nothing."""
    _, result = _finalize(tmp_path, STOPPED, submitted=30, completed=0)
    assert result["ending"] == AGENT_STOPPED_NO_ATTEMPT_COMPLETED
    assert result["submitted_attempts"] == 30 and result["completed_attempts"] == 0
    assert "after submitting 30 candidates" in result["reason"] and "refused or failed" in result["reason"]


def test_attempts_completed_and_none_selected(tmp_path, final_session):
    _, result = _finalize(tmp_path, {**STOPPED, "completed_attempts": 2})
    assert result["ending"] == AGENT_STOPPED_WITHOUT_SELECTING and result["completed_attempts"] == 2
    assert "without selecting any of its 2 completed attempts" in result["reason"]


def test_without_the_counts_nothing_is_claimed(tmp_path, final_session):
    _, result = _finalize(tmp_path, {key: value for key, value in STOPPED.items() if key != "completed_attempts"})
    assert "ending" not in result and result["reason"] == GENERIC
    # Zero completed but the submissions unknown: not "submitted nothing".
    _, result = _finalize(tmp_path, STOPPED)
    assert "ending" not in result and result["reason"] == GENERIC


def test_a_loop_deadline_ending_is_the_deadlines_even_when_the_agent_wrote_stop(tmp_path, final_session):
    """The reviewer's case: nothing scored, the Agent wrote stop as the deadline arrived."""
    report = {**STOPPED, "loop": {"stopped": "wall_deadline"}}
    _, result = _finalize(tmp_path, report, submitted=0, completed=0)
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


@pytest.mark.parametrize("stop", ["max_turns", "transport_error"])
def test_other_session_stops_keep_their_words(tmp_path, final_session, stop):
    _, result = _finalize(tmp_path, {**STOPPED, "stop": stop}, submitted=0, completed=0)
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


def test_the_gate_counts_refused_and_failed_submissions(tmp_path, monkeypatch):
    from rsiplat.eval_broker import EvalBrokerError
    from rsiplat.compute.lease import Requester
    from test_practice_carryover_rounds import _session
    from rsiplat.task_setups import configured
    from test_configured_task_setup import FakeEvaluation
    monkeypatch.setattr(configured, "load_task_evaluation", lambda name, options: FakeEvaluation(**options))
    setup, host, mount = _session(tmp_path)
    try:
        broker = host._eval_broker
        (tmp_path / "evaluate.py").write_text("import sys\nsys.exit(3)\n")
        (mount / "solver.txt").write_text("x = 1\n")
        for _ in range(2):
            with pytest.raises(EvalBrokerError):
                broker.submit_attempt({"kind": "code", "path": "solver.txt"}, requester=Requester.AGENT)
        status = broker.iteration_status()
        assert status["completed_attempts"] == 0 and status["submitted_attempts"] == 2
    finally:
        host.close()
        setup.close(host)
