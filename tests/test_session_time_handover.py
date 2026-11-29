"""A session ended by its own wall clock hands over what the gate measured.

v02cpu-flashrsi-20261114b: the codex turn was given the session's remaining
15108 s and killed there, the runner reported ``selection_missing`` with
``session_stop: session_time``, and finalization returned the bare "Agent did
not finish" reason -- with seven billed, scored attempts and the platform's own
``best_scored_attempt`` (att-edc05e7f48, 1.4319610123507471 on validation) in
hand. The numbers below are that run's.
"""
import json
from types import SimpleNamespace

import pytest

from multivac_rsi.task_setups import configured
from multivac_rsi.task_setups.configured import ConfiguredTaskSetup

BEST = {"attempt_id": "att-edc05e7f48", "score": 1.4319610123507471, "scored_attempts": 7,
        "completed_attempts": 7, "direction": "minimize", "metric": "mean_lut_ratio",
        "split": "validation", "measured_on": "gate_session"}
TURN_ERROR = ("Command '['/opt/harness/bin/codex', '-a', 'never', 'exec', '-']' "
              "timed out after 15108 seconds")
#: The session report the runner printed for that run.
TIMED_OUT = {"ok": False, "harness": "codex", "stop": "selection_missing", "turns": 1,
             "completed_attempts": 7, "turn_error": TURN_ERROR, "session_stop": "session_time",
             "returncode": 1}
HELD_OUT = 1.5132359001379403


class _Final:
    def __init__(self):
        self.seen = []

    def submit_attempt(self, request, designated=None):
        self.seen.append((designated.label, designated.attempt_id, designated.purpose))
        return {"metrics": {"mean_lut_ratio": HELD_OUT}}

    def close(self):
        pass


class _Broker:
    selected_reference_id = None
    monitor = SimpleNamespace(rules=None)

    def __init__(self, tmp_path, best=BEST):
        self.tmp_path, self.best = tmp_path, best
        self.selected_attempt_id = None
        self.designated = []

    def best_scored_attempt(self):
        return self.best

    def designate_unselected(self, attempt_id):
        self.designated.append(attempt_id)
        self.selected_attempt_id = attempt_id
        return {"attempt_id": attempt_id, "selected": True, "selected_by": "host_fallback"}

    def selected_payload_path(self):
        return self.tmp_path

    def selected_identity(self):
        return {"path": str(self.tmp_path), "attempt_id": self.selected_attempt_id,
                "kind": "solver", "recorded_sha256": "0" * 64, "provenance": {}}


@pytest.fixture
def final_session(monkeypatch):
    session = _Final()
    import multivac_rsi.eval_broker as broker_module
    import multivac_rsi.evaluation_runtime as runtime_module
    monkeypatch.setattr(broker_module.EvalBroker, "open_final", classmethod(lambda cls, *a, **k: session))
    monkeypatch.setattr(runtime_module, "evaluation_backend_from_config", lambda target, registry=None: None)
    return session


def _setup(tmp_path, overrides=None, best=BEST):
    noted = []
    setup = ConfiguredTaskSetup.__new__(ConfiguredTaskSetup)
    setup.plugin = SimpleNamespace(selection_free=False, final=None, candidate_digest=lambda path: "1" * 64)
    setup.context = None
    setup.registry = None
    setup.final_config = {"candidates": ["selected"]}
    setup.overrides = dict(overrides or {})
    setup.broker = _Broker(tmp_path, best)
    host = SimpleNamespace(run_dir=tmp_path, resumed=False,
                           trajectory_journal=lambda: SimpleNamespace(
                               append=lambda event, **fields: noted.append((event, fields))))
    package = SimpleNamespace(host=SimpleNamespace(run_intent=SimpleNamespace(evaluation={"split": "validation"})))
    return setup, host, package, noted


# ------------------------------------------------------- finalization


@pytest.mark.parametrize("report", [
    TIMED_OUT,
    # Fewer completed attempts than the stop policy's minimum: the runner
    # leaves the stop as session_time instead of rewriting it.
    {"ok": False, "stop": "session_time", "turns": 3, "completed_attempts": 7},
], ids=["selection_missing_after_timed_out_turn", "session_time"])
def test_a_session_timeout_with_scored_attempts_hands_over_and_measures(tmp_path, final_session, report):
    setup, host, package, noted = _setup(tmp_path)  # no override: the default
    result = setup.finalize(host, package, report)
    assert setup.broker.designated == ["att-edc05e7f48"]
    assert final_session.seen == [("selected", "att-edc05e7f48", "selected")]
    assert result["ok"] is True and result["selected_attempt_id"] == "att-edc05e7f48"
    # The number is the held-out protocol's, never the gate score that chose it.
    assert result["metrics"] == {"selected": {"mean_lut_ratio": HELD_OUT}}
    assert result["selected_by"] == "host_fallback"
    assert result["fallback"] == {
        "select": "best_scored", "trigger": "session_time", "agent_stop": report["stop"],
        "session_stop": "session_time",
        "gate_score": 1.4319610123507471, "gate_metric": "mean_lut_ratio", "gate_split": "validation",
        "scored_attempts": 7, "completed_attempts": 7, "attempt_id": "att-edc05e7f48"}
    # Less the final carryover scan's report row, which a scan with nothing to read now writes too.
    assert [event for event, _ in noted if event != "practice_carryover_scan"] == [
        "session_handover_designated", "task_fixed_final_protocol"]


def test_a_session_timeout_with_nothing_scored_still_fails_cleanly(tmp_path, final_session):
    setup, host, package, noted = _setup(tmp_path, best=None)
    result = setup.finalize(host, package, {**TIMED_OUT, "completed_attempts": 0})
    assert result["ok"] is False and "selected_attempt_id" not in result
    assert "selected_by" not in result and "fallback" not in result
    assert result["trigger"] == "session_time"
    assert "wall clock" in result["reason"]
    assert result["best_scored_attempt"] is None
    assert setup.broker.designated == [] and final_session.seen == []
    assert noted == [("session_handover_skipped", {"reason": "no scored attempt"})]


def test_a_task_without_a_final_protocol_gets_no_session_handover(tmp_path, final_session):
    setup, host, package, noted = _setup(tmp_path)
    setup.final_config = None
    result = setup.finalize(host, package, TIMED_OUT)
    assert result["ok"] is False and setup.broker.designated == []
    assert noted == [("session_handover_skipped", {"reason": "task declares no final protocol"})]


def test_handover_triggers_empty_restores_the_earlier_ending(tmp_path, final_session):
    setup, host, package, noted = _setup(tmp_path, {"handover_triggers": []})
    result = setup.finalize(host, package, TIMED_OUT)
    assert result == {"ok": False, "reason": "Agent did not finish and select a completed candidate",
                      "best_scored_attempt": BEST, "select_rule": "best_scored"}
    assert setup.broker.designated == [] and noted == []


def test_with_the_trigger_off_the_opt_in_unselected_fallback_still_applies(tmp_path, final_session):
    setup, host, package, noted = _setup(tmp_path, {"handover_triggers": [],
                                                    "unselected_fallback": "best_scored"})
    result = setup.finalize(host, package, TIMED_OUT)
    assert result["selected_by"] == "host_fallback"
    assert result["fallback"]["trigger"] == "unselected_fallback"
    assert noted[0][0] == "unselected_fallback_designated"


@pytest.mark.parametrize("stop", ["transport_error", "agent", "max_turns"])
def test_other_endings_are_unchanged(tmp_path, final_session, stop):
    """Only the session's wall clock is a new trigger.

    Every other ending still goes through the opt-in ``unselected_fallback``
    and, at its default ``none``, designates nothing. A budget stop
    (``budget_exhausted``) is not among them: it has its own hand-over
    (``budget_handover``, tests/test_budget_handover.py).
    """
    report = {"ok": False, "stop": stop, "turns": 2, "completed_attempts": 7}
    setup, host, package, noted = _setup(tmp_path)
    result = setup.finalize(host, package, report)
    assert result["ok"] is False and setup.broker.designated == [] and noted == []
    setup, host, package, noted = _setup(tmp_path, {"unselected_fallback": "best_scored"})
    result = setup.finalize(host, package, report)
    assert result["fallback"]["trigger"] == "unselected_fallback"
    assert result["fallback"]["agent_stop"] == stop
    assert "session_stop" not in result["fallback"]


def test_the_loop_deadline_keeps_its_own_trigger(tmp_path, final_session):
    """A loop-deadline session is held to the reserve and ends on session_time too."""
    report = {"ok": False, "stop": "session_time", "turns": 1, "completed_attempts": 3,
              "loop": {"stopped": "wall_deadline"}}
    setup, host, package, noted = _setup(tmp_path)
    result = setup.finalize(host, package, report)
    assert result["fallback"]["trigger"] == "loop_wall_deadline"
    assert noted[0][0] == "deadline_handover_designated"


def test_an_agent_selection_before_the_clock_ran_out_stands(tmp_path, final_session):
    setup, host, package, noted = _setup(tmp_path)
    setup.broker.selected_attempt_id = "att-63fcebb8c0"
    result = setup.finalize(host, package, {"ok": True, "stop": "session_time", "turns": 4,
                                            "completed_attempts": 7})
    assert result["selected_attempt_id"] == "att-63fcebb8c0"
    assert "selected_by" not in result and "fallback" not in result
    assert setup.broker.designated == []


# ------------------------------------------------------- configuration


def test_handover_triggers_is_a_declared_list(tmp_path):
    configured._check_finalization({"handover_triggers": []})
    configured._check_finalization({"handover_triggers": ["session_time"]})
    for bad in ("session_time", ["session_time", "session_time"], ["budget"], [True], None):
        with pytest.raises(ValueError, match="handover_triggers must be a list"):
            configured._check_finalization({"handover_triggers": bad})
    configured._check_finalization({"handover_triggers": ["infrastructure_failure"]})
    configured._check_finalization({"handover_triggers": ["operator_finish"]})
    # Every ending that is not the Agent's own choice hands over by default: the
    # two platform-imposed ones (test_infrastructure_ending) and the operator's
    # finish request (test_operator_finish), which exists precisely so that an
    # operator who ends the research still gets the result -- and the idle
    # bound's plateau (test_idle_boundary), which ends research the Agent had
    # stopped doing and must still measure what it found.
    assert configured.DEFAULT_HANDOVER_TRIGGERS == ("session_time", "infrastructure_failure",
                                                    "operator_finish", "plateau")
    configured._check_finalization({"handover_triggers": ["plateau"]})


# ------------------------------------------------------- the run's labels


def test_a_measured_session_handover_is_its_own_stop():
    from multivac_rsi.run_config import _deadline_handover_completed, _session_handover_completed
    finalization = {"ok": True, "selected_attempt_id": "att-edc05e7f48", "selected_by": "host_fallback",
                    "fallback": {"select": "best_scored", "trigger": "session_time",
                                 "agent_stop": "selection_missing", "session_stop": "session_time"}}
    assert _session_handover_completed(TIMED_OUT, finalization) is True
    assert _session_handover_completed({"stop": "session_time"}, finalization) is True
    # The loop deadline's own label does not take this ending.
    assert _deadline_handover_completed(TIMED_OUT, finalization) is False
    assert _session_handover_completed(TIMED_OUT, {**finalization, "ok": False}) is False
    assert _session_handover_completed({"stop": "transport_error"}, finalization) is False
    other = {**finalization, "fallback": {**finalization["fallback"],
                                          "trigger": "unselected_fallback"}}
    assert _session_handover_completed(TIMED_OUT, other) is False
    assert configured.SESSION_HANDOVER_STOP == "session_handover"
    assert configured.SESSION_HANDOVER_STOP not in ("selected", "loop_wall_deadline")


# ------------------------------------------------------- the structured cause


def test_the_session_ending_is_a_structured_record():
    from multivac_rsi.monitoring.runtime import agent_session_record
    failed = {**TIMED_OUT, "ok": False, "agent_stop": "selection_missing", "stop": "task_finalization_failed"}
    assert agent_session_record(failed) == {
        "agent_stop": "selection_missing", "session_stop": "session_time", "turns": 1,
        "completed_attempts": 7, "turn_error": "timeout", "turn_timeout_s": 15108.0}
    # No raw error text: it can carry a provider message or a command line.
    assert "codex" not in json.dumps(agent_session_record(failed))
    assert agent_session_record({"stop": "selected", "turns": 2})["agent_stop"] == "selected"
    assert agent_session_record({"stop": "x", "turns": 1, "turn_error": "boom"})["turn_error"] == "error"
    assert agent_session_record({}) is None and agent_session_record(None) is None


def test_the_monitor_result_carries_the_session_ending(tmp_path):
    from multivac_rsi.monitoring.runtime import RuntimeObserver
    host = SimpleNamespace(run_dir=tmp_path, monitor_resources=lambda: [])
    observer = RuntimeObserver(host, interval_s=60).start()
    observer.close(report={**TIMED_OUT, "agent_stop": "selection_missing",
                           "stop": "task_finalization_failed",
                           "task_finalization": {"ok": False, "trigger": "session_time"}})
    result = json.loads((tmp_path / "control/monitor_result.json").read_text())
    assert result["stop"] == "task_finalization_failed"
    assert result["task_finalization"]["trigger"] == "session_time"
    assert result["agent_session"]["session_stop"] == "session_time"
    assert result["agent_session"]["turn_timeout_s"] == 15108.0


def test_the_result_file_reads_a_session_hand_over_whose_final_failed(tmp_path):
    """control/result.json names a session-time hand-over from its journal event.

    The result file (v02/e-inbound) read the budget and deadline designations
    but not ``session_handover_designated``, so a session hand-over whose final
    protocol then failed was reported with trigger None.
    """
    from test_budget_handover import _failed_final_after_handover
    from test_inbound import _jsonl
    from multivac_rsi.run_result import derive_result
    run, rows = _failed_final_after_handover(tmp_path)
    _jsonl(run / "monitor_trajectory.jsonl", rows + [
        {"event": "session_handover_designated", "attempt_id": "att-1", "select": "best_scored",
         "trigger": "session_time", "agent_stop": "selection_missing", "session_stop": "session_time",
         "gate_score": 1.42, "gate_metric": "mean_lut_ratio", "gate_split": "validation",
         "scored_attempts": 1, "completed_attempts": 1}])
    acceptance = derive_result(run)["acceptance"]
    assert acceptance["selected_by"] == "host_handover"
    assert acceptance["handover"]["trigger"] == "session_time"
    assert acceptance["handover"]["session_stop"] == "session_time"
