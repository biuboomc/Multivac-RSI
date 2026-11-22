from multivac_rsi.run_config import _deadline_handover_completed, _session_spent_with_reserve


def _session_s(timeout_s, used):
    # multivac_rsi.agent_cpu.run_agent_cpu_worker: session_s = max(1, int(timeout_s - used))
    return max(1, int(timeout_s - used))


def test_session_after_the_loop_leaves_the_reserve_for_final_evaluation():
    # v02acc-b4-20261111a: wall 7200, reserve 5400, loop done at ~1830 s; the
    # session (timeout 21600) ran to ~6584 s and the selected held-out was refused.
    spent = _session_spent_with_reserve(timeout_s=21600, grace_s=900, elapsed_s=1830,
                                        remaining_wall_s=7200 - 1830 - 40, reserve_s=5400, inherited=None)
    session = _session_s(21600, 1830 + spent)
    assert session == 900  # nothing left above the reserve: only the runner's grace to report
    spent = _session_spent_with_reserve(timeout_s=21600, grace_s=900, elapsed_s=600,
                                        remaining_wall_s=4000, reserve_s=1000, inherited=None)
    assert _session_s(21600, 600 + spent) == 3000  # exactly the wall above the reserve


def test_a_loop_ended_at_its_deadline_leaves_the_session_only_its_grace():
    spent = _session_spent_with_reserve(timeout_s=21600, grace_s=900, elapsed_s=700,
                                        remaining_wall_s=6500, reserve_s=6600, inherited=None)
    assert _session_s(21600, 700 + spent) == 900


def test_no_reserve_keeps_what_on_ready_returned():
    assert _session_spent_with_reserve(timeout_s=100, grace_s=10, elapsed_s=5, remaining_wall_s=50,
                                       reserve_s=None, inherited=7) == 7
    assert _session_spent_with_reserve(timeout_s=100, grace_s=10, elapsed_s=5, remaining_wall_s=50,
                                       reserve_s=None, inherited=None) is None


def test_startup_already_spent_is_never_given_back():
    assert _session_spent_with_reserve(timeout_s=1000, grace_s=10, elapsed_s=0, remaining_wall_s=10000,
                                       reserve_s=100, inherited=400) == 400


def _handover(trigger="loop_wall_deadline"):
    return {"ok": True, "selected_by": "host_fallback",
            "fallback": {"select": "best_scored", "trigger": trigger, "agent_stop": "session_time"}}


def test_a_completed_deadline_handover_is_the_configured_outcome():
    # v02bfix-b4-20261112a: deadline, session_time stop, held-out evaluated, yet ok false.
    report = {"ok": False, "stop": "session_time", "loop": {"stopped": "wall_deadline"}}
    assert _deadline_handover_completed(report, _handover()) is True


def test_other_endings_keep_the_sessions_verdict():
    report = {"ok": False, "stop": "session_time", "loop": {"stopped": "wall_deadline"}}
    assert _deadline_handover_completed(report, _handover(trigger="agent_unfinished")) is False
    assert _deadline_handover_completed({**report, "stop": "transport_error"}, _handover()) is False
    assert _deadline_handover_completed({**report, "loop": {"stopped": ""}}, _handover()) is False
    assert _deadline_handover_completed(report, {**_handover(), "ok": False}) is False


def test_a_deadline_handover_after_the_runner_rewrote_the_stop_still_ends_ok():
    """The runner keeps session_time as session_stop when no selection was made.

    A session held to the deadline reserve that had completed attempts and no
    selection is reported stop ``selection_missing``, session_stop
    ``session_time`` (multivac_rsi.runner.main). Matching only ``stop`` reported a
    measured deadline hand-over as ok false.
    """
    from multivac_rsi.run_config import _finalized_report
    report = {"ok": False, "stop": "selection_missing", "session_stop": "session_time",
              "turns": 1, "completed_attempts": 3, "loop": {"stopped": "wall_deadline"}}
    finalization = {**_handover(), "selected_attempt_id": "att-1",
                    "fallback": {"select": "best_scored", "trigger": "loop_wall_deadline",
                                 "agent_stop": "selection_missing"},
                    "metrics": {"selected": {"mean_lut_ratio": 1.5}}}
    assert _deadline_handover_completed(report, finalization) is True
    ended = _finalized_report(report, finalization)
    assert ended["ok"] is True and ended["stop"] == "loop_wall_deadline"
    assert ended["agent_stop"] == "selection_missing" and ended["session_stop"] == "session_time"
    assert ended["task_finalization"]["selected_by"] == "host_fallback"
    # Still not for a loop that ended any other way, or a failed protocol.
    assert _finalized_report({**report, "loop": {"stopped": ""}}, finalization)["ok"] is False
    failed = _finalized_report(report, {**finalization, "ok": False})
    assert failed["ok"] is False and failed["stop"] == "task_finalization_failed"
