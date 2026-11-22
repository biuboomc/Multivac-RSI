"""A run budget that ends the Agent session hands over the gate's measured best.

inb-e4-epfl6-20261112a: the session's budget deadline (wall_s) ended it with
stop ``budget_exhausted`` and no selection, three attempts had been scored
(best 1.2482 on validation against the gate baseline 1.5773), and finalization
reported "Agent did not finish and select a completed candidate" -- so a
submitted run with a deadline delivered nothing although it had measured a
candidate. Same semantics as the loop-deadline hand-over: the platform ended
the research, so reporting what was measured is not choosing for the Agent.
"""

import json
from types import SimpleNamespace

import pytest

from test_loop_wall_deadline import BEST, _host, _setup

BUDGET_REPORT = {"ok": False, "stop": "budget_exhausted"}


def test_a_budget_ended_session_hands_over_the_best_measured_candidate():
    noted = []
    setup = _setup(final_config={"candidates": ["selected"]}, best=BEST)
    report = setup.finalize(_host(noted), None, BUDGET_REPORT)
    assert report["ok"] is True and report["selected_by"] == "host_fallback"
    assert report["fallback"]["trigger"] == "budget_exhausted"
    assert report["fallback"]["agent_stop"] == "budget_exhausted"
    assert setup.broker.selected_attempt_id == BEST["attempt_id"]
    assert [event for event, _ in noted] == ["budget_handover_designated"]


def test_a_budget_ended_session_with_nothing_measured_says_so():
    noted = []
    setup = _setup(final_config={"candidates": ["selected"]}, best=None)
    report = setup.finalize(_host(noted), None, BUDGET_REPORT)
    assert report["ok"] is False and "fallback" not in report
    assert report["reason"].startswith("a run budget ended the Agent session")
    assert noted == [("budget_handover_skipped", {"reason": "no scored attempt"})]


def test_a_selection_made_before_the_budget_ran_out_is_measured_not_replaced():
    noted, designated = [], []
    setup = _setup(final_config=None, best=BEST, selected="att-chosen",
                   designate=lambda attempt_id: designated.append(attempt_id))
    report = setup.finalize(_host(noted), None, BUDGET_REPORT)
    assert designated == [] and noted == []
    assert report == {"ok": True, "metrics": {"score": 0.84}}


def test_other_stops_keep_their_meaning():
    noted = []
    setup = _setup(final_config={"candidates": ["selected"]}, best=BEST)
    report = setup.finalize(_host(noted), None, {"ok": False, "stop": "transport_error"})
    assert report["ok"] is False and report["reason"] == "Agent did not finish and select a completed candidate"


def test_the_run_verdict_of_a_completed_budget_handover_is_ok_with_its_own_stop():
    from multivac_rsi.run_config import _budget_ended_after_selection, _budget_handover_completed
    handed = {"ok": True, "selected_attempt_id": "a", "fallback": {"trigger": "budget_exhausted"}}
    assert _budget_handover_completed(BUDGET_REPORT, handed) is True
    assert _budget_handover_completed({"stop": "session_time"}, handed) is False
    assert _budget_handover_completed(BUDGET_REPORT, {**handed, "ok": False}) is False
    assert _budget_handover_completed(BUDGET_REPORT, {**handed, "fallback": {"trigger": "loop_wall_deadline"}}) is False
    assert _budget_ended_after_selection(BUDGET_REPORT, {"ok": True, "selected_attempt_id": "a"}) is True
    assert _budget_ended_after_selection(BUDGET_REPORT, handed) is False


def _authority_host(*, wall_s, reserve=None, started=1000.0):
    from multivac_rsi.budget import Budget  # noqa: F401  (the attribute names below are Budget's)
    budget = SimpleNamespace(spec=SimpleNamespace(wall_s=wall_s), started_at_wall=started,
                             deadline_at_wall=started + wall_s)
    extra = {} if reserve is None else {"final_reserve_s": reserve}
    authority = SimpleNamespace(to_dict=lambda: {"run_intent": {"ownership": "agent_owned",
                                                                "stop": {"mode": "selection"}}})
    return SimpleNamespace(authority=authority, budget=budget, task=SimpleNamespace(extra=extra))


@pytest.mark.parametrize("reserve,expected", [(None, 8200.0), (1800, 6400.0), (99999, 4600.0)])
def test_the_session_budget_deadline_leaves_the_final_reserve(reserve, expected):
    """At most half the run's wall is kept back, so the Agent always gets the rest."""
    from multivac_rsi.agent_process import bind_agent_runtime_authority
    environment = {"RSI_AGENT_RUNTIME_CONFIG": "{}"}
    bind_agent_runtime_authority(_authority_host(wall_s=7200, reserve=reserve), environment)
    assert json.loads(environment["RSI_AGENT_RUNTIME_CONFIG"])["run_deadline_at"] == expected


@pytest.mark.parametrize("value", [-1, "1800", True])
def test_a_final_reserve_the_run_cannot_mean_is_refused(value):
    from multivac_rsi.task_setups.configured import _check_limits
    with pytest.raises(ValueError, match="final_reserve_s"):
        _check_limits({"final_reserve_s": value})
    _check_limits({"final_reserve_s": 1800})


def test_the_result_file_says_a_handover_was_not_the_agents_choice(tmp_path):
    from test_inbound import flat_run
    from multivac_rsi.run_result import derive_result
    run = flat_run(tmp_path)
    path = run / "control/monitor_result.json"
    monitor = json.loads(path.read_text(encoding="utf-8"))
    monitor.update(ok=True, stop="budget_handover")
    monitor["task_finalization"].update(selected_by="host_fallback", fallback={
        "select": "best_scored", "trigger": "budget_exhausted", "agent_stop": "budget_exhausted",
        "gate_score": 1.2, "gate_split": "validation", "attempt_id": "att-1"})
    path.write_text(json.dumps(monitor), encoding="utf-8")
    result = derive_result(run)
    assert result["verdict"]["ok"] is True and result["verdict"]["stop"] == "budget_handover"
    acceptance = result["acceptance"]
    assert acceptance["selected_by"] == "host_handover"
    assert acceptance["handover"]["trigger"] == "budget_exhausted" and acceptance["handover"]["gate_score"] == 1.2
    assert result["candidate"]["digest_verified"] is True and result["held_out"]["selected"] is not None


def _failed_final_after_handover(tmp_path):
    """inb-e4-epfl6-20261112b: the hand-over was designated, then the final protocol failed."""
    from test_inbound import _jsonl, flat_run
    run = flat_run(tmp_path)
    path = run / "control/monitor_result.json"
    monitor = json.loads(path.read_text(encoding="utf-8"))
    monitor.update(ok=False, stop="budget_exhausted")
    monitor["task_finalization"] = {"ok": False, "reason": "final evaluation failed"}
    path.write_text(json.dumps(monitor), encoding="utf-8")
    (run / "heval/candidate_selection.json").write_text(json.dumps(
        {"attempt_id": "att-1", "kind": "solver_program", "selected": True, "selected_by": "host_fallback"}),
        encoding="utf-8")
    rows = [json.loads(line) for line in (run / "monitor_trajectory.jsonl").read_text().splitlines()]
    rows = [row for row in rows if row["event"] != "task_fixed_final_protocol"]
    return run, rows


def test_a_handover_whose_final_failed_is_still_reported_as_a_handover(tmp_path):
    from test_inbound import _jsonl
    from multivac_rsi.run_result import derive_result
    run, rows = _failed_final_after_handover(tmp_path)
    _jsonl(run / "monitor_trajectory.jsonl", rows + [
        {"event": "budget_handover_designated", "attempt_id": "att-1", "select": "best_scored",
         "trigger": "budget_exhausted", "agent_stop": "budget_exhausted", "gate_score": 1.42,
         "gate_metric": "mean_lut_ratio", "gate_split": "validation", "scored_attempts": 1,
         "completed_attempts": 1}])
    acceptance = derive_result(run)["acceptance"]
    assert acceptance["selection"]["selected_by"] == "host_fallback"
    assert acceptance["selected_by"] == "host_handover"
    assert acceptance["handover"]["trigger"] == "budget_exhausted"
    assert acceptance["handover"]["gate_score"] == 1.42


def test_a_host_selection_without_its_event_is_still_not_the_agents(tmp_path):
    from test_inbound import _jsonl
    from multivac_rsi.run_result import derive_result
    run, rows = _failed_final_after_handover(tmp_path)
    _jsonl(run / "monitor_trajectory.jsonl", rows)
    acceptance = derive_result(run)["acceptance"]
    assert acceptance["selected_by"] == "host_handover"
    assert acceptance["handover"] == {"trigger": None, "select": "host_fallback"}
