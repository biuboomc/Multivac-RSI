"""The launch refuses a session deadline that leaves too little after it (Q8 C)."""
from __future__ import annotations

import pytest

from multivac_rsi.agent_process import RUNNER_REPORT_GRACE_S, AgentProcessSpec, check_session_deadline_fits


from multivac_rsi.agent_driver import AgentDriverSpec

DRIVER = AgentDriverSpec(kind="openai_compatible", base_url="http://127.0.0.1:1/v1", model="m")


def _spec(**fields):
    return AgentProcessSpec(harness="pi", driver=DRIVER, **{"timeout_s": 7200, **fields})


def test_the_default_grace_holds_the_turn_grace_and_the_report():
    check_session_deadline_fits(_spec(), wall_s=54000, final_reserve_s=3600)


def test_a_grace_too_short_for_the_turn_stop_and_the_report_is_refused_with_its_own_text():
    with pytest.raises(ValueError) as refused:
        check_session_deadline_fits(_spec(session_grace_s=200))
    text = str(refused.value)
    assert text.startswith("session deadline + turn grace + report grace exceeds the session lease's exec limit")
    assert f"({7200 + 60 + 10 + RUNNER_REPORT_GRACE_S} s > {7200 + 200} s)" in text


def test_a_long_turn_stop_is_counted():
    check_session_deadline_fits(_spec(session_grace_s=400))
    with pytest.raises(ValueError, match="turn grace"):
        check_session_deadline_fits(_spec(session_grace_s=400), agent_env={"RSI_TURN_DEADLINE_STOP_S": "120"})


def test_a_reserve_the_run_would_not_keep_is_refused_with_its_own_text():
    # The runtime keeps at most half the wall; a 0.6-wall reserve is not kept.
    with pytest.raises(ValueError) as refused:
        check_session_deadline_fits(_spec(timeout_s=10000), wall_s=10000, final_reserve_s=6000)
    text = str(refused.value)
    assert text.startswith("session deadline + final reserve exceeds the run wall (11000 s > 10000 s)")


def test_a_session_as_long_as_the_wall_ends_at_the_budget_deadline():
    # The shipped examples: agent.timeout_s == wall_s, reserve kept by the budget deadline.
    check_session_deadline_fits(_spec(timeout_s=54000), wall_s=54000, final_reserve_s=3600)
    check_session_deadline_fits(_spec(timeout_s=54000), wall_s=54000, final_reserve_s=None)
