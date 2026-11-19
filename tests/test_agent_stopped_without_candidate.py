"""An Agent that stops its own session with no candidate has an ending of its own.

aisle-pka-harness-20261119a gen0: the Agent spent three turns and 13 M tokens
solving a task instance itself, wrote ``{"stop": true}`` and ended the session
with ``completed_attempts: 0``. The run said ``task_finalization_failed`` with
"Agent did not finish and select a completed candidate" -- the words of a
final protocol that broke -- and only the session record's zero said what had
happened. The records below are that run's.
"""
import json

import pytest

from rsiplat.monitoring.runtime import AGENT_STOPPED_WITHOUT_CANDIDATE, stopped_without_candidate
from rsiplat.run_config import _finalized_report
from rsiplat.run_facts import verdict
from rsiplat.run_result import derive_result
from test_session_time_handover import BEST, _setup, final_session  # noqa: F401 -- fixture

#: The session report that run's runner wrote.
STOPPED = {"ok": False, "harness": "dsh", "stop": "agent", "turns": 3, "completed_attempts": 0, "returncode": 1}
#: Its control/monitor_result.json, as recorded before the stop had a name.
RECORDED = {"schema_version": "rsiplat.monitor.result.v1", "ok": False, "stop": "task_finalization_failed",
            "task_finalization": {"ok": False, "reason": "Agent did not finish and select a completed candidate",
                                  "best_scored_attempt": None},
            "agent_stop": "agent",
            "agent_session": {"agent_stop": "agent", "turns": 3, "completed_attempts": 0}}


def test_finalization_names_the_ending(tmp_path, final_session):
    setup, host, package, noted = _setup(tmp_path, best=None)
    result = setup.finalize(host, package, STOPPED)
    assert result["ok"] is False and result["ending"] == AGENT_STOPPED_WITHOUT_CANDIDATE
    assert result["completed_attempts"] == 0 and "without submitting a candidate" in result["reason"]
    assert setup.broker.designated == [] and final_session.seen == []


def test_the_gates_count_is_used_when_the_session_report_has_none(tmp_path, final_session):
    setup, host, package, _ = _setup(tmp_path, best=None)
    setup.broker.iteration_status = lambda: {"completed_attempts": 0}
    report = {key: value for key, value in STOPPED.items() if key != "completed_attempts"}
    assert setup.finalize(host, package, report)["ending"] == AGENT_STOPPED_WITHOUT_CANDIDATE
    setup, host, package, _ = _setup(tmp_path, best=None)
    # Neither says: no claim of zero.
    assert "ending" not in setup.finalize(host, package, report)


@pytest.mark.parametrize("report", [
    {**STOPPED, "completed_attempts": 2},          # it submitted, then stopped without selecting
    {**STOPPED, "stop": "max_turns"},              # it did not stop itself
    {**STOPPED, "stop": "transport_error"},
], ids=["attempts_without_selection", "max_turns", "transport_error"])
def test_other_endings_keep_their_words(tmp_path, final_session, report):
    setup, host, package, _ = _setup(tmp_path, best=None)
    result = setup.finalize(host, package, report)
    assert result["ok"] is False and "ending" not in result
    assert result["reason"] == "Agent did not finish and select a completed candidate"


def test_the_run_stop_is_the_ending_not_a_failed_final(tmp_path, final_session):
    setup, host, package, _ = _setup(tmp_path, best=None)
    finalized = _finalized_report(STOPPED, setup.finalize(host, package, STOPPED))
    assert finalized["ok"] is False and finalized["stop"] == AGENT_STOPPED_WITHOUT_CANDIDATE
    assert finalized["agent_stop"] == "agent"
    failed = _finalized_report({**STOPPED, "stop": "max_turns"}, {"ok": False, "reason": "x"})
    assert failed["stop"] == "task_finalization_failed"


@pytest.mark.parametrize("record", [
    RECORDED,
    {**RECORDED, "stop": AGENT_STOPPED_WITHOUT_CANDIDATE},
], ids=["recorded_before_the_stop_existed", "recorded_with_it"])
def test_result_and_console_say_it_for_old_and_new_runs(tmp_path, record):
    run = tmp_path / "run"
    (run / "control").mkdir(parents=True)
    (run / "control/monitor_result.json").write_text(json.dumps(record))
    assert stopped_without_candidate(record)
    assert derive_result(run)["verdict"]["ending"] == AGENT_STOPPED_WITHOUT_CANDIDATE
    line = verdict(run)
    assert line["ok"] is False and "stopped its own session without submitting a candidate" in line["reason"]
    assert "final evaluation did not complete" not in line["reason"]


def test_a_run_with_attempts_is_not_read_as_one(tmp_path):
    record = {**RECORDED, "agent_session": {"agent_stop": "agent", "turns": 9, "completed_attempts": 4}}
    assert not stopped_without_candidate(record)
    run = tmp_path / "run"
    (run / "control").mkdir(parents=True)
    (run / "control/monitor_result.json").write_text(json.dumps(record))
    assert "ending" not in derive_result(run)["verdict"]
    assert "final evaluation did not complete" in verdict(run)["reason"]
