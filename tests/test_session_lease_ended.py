"""A session whose own lease ended under it still hands over what the gate measured (Q8 D).

tasr26idlesmoke-20261129n2-continue: the session lease went terminal at
22:43:45Z under a session that was past its deadline. The session's exec poll
raised ``LeaseRejected('execution lease is terminal', 'state')``, the error
carried no ``infrastructure_failure``, and the run took ``_abort_ending`` --
no hand-over and no final, although the gate held a scored attempt.

How the lease ended decides the ending (review of design-q8, item 3): a lease
that reached its own wall (TIMEOUT) is the session overrunning its deadline,
and hands over as ``session_time``; one that failed, was killed, or ended for a
reason the record does not keep is a lost worker, ``infrastructure_failure``.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from conftest import make_task  # noqa: F401 - the fixtures the session test needs
from multivac_rsi import agent_cpu
from multivac_rsi.compute.lease import LeaseRejected, LeaseState

LEASE = "lease-0c0ffee"


class _Compute:
    def __init__(self, state):
        self._state = state

    def state(self, lease):
        if isinstance(self._state, BaseException):
            raise self._state
        return self._state


def _terminal():
    return LeaseRejected("execution lease is terminal", "state")


@pytest.mark.parametrize("state, kind", [
    (LeaseState.TIMEOUT, "session_lease_expired"),
    (LeaseState.FAILED, "worker_lease_lost"),
    (LeaseState.KILLED, "worker_lease_lost"),
])
def test_a_terminal_session_lease_says_how_it_ended(state, kind):
    error = _terminal()
    agent_cpu._mark_session_lease_ended(error, _Compute(state), LEASE)
    assert error.infrastructure_failure == {
        "kind": kind, "stage": "session", "role": "agent_session", "lease_id": LEASE,
        "lease_state": state.value, "retryable": False, "error_type": "LeaseRejected"}


def test_an_unreadable_lease_behind_a_terminal_refusal_is_lost_for_an_unknown_reason():
    error = _terminal()
    agent_cpu._mark_session_lease_ended(error, _Compute(KeyError(LEASE)), LEASE)
    assert error.infrastructure_failure["kind"] == "worker_lease_lost"
    assert error.infrastructure_failure["lease_state"] == "unknown"


@pytest.mark.parametrize("state", [LeaseState.RUNNING, LeaseState.READY])
def test_a_live_lease_is_no_evidence(state):
    error = ConnectionError("remote closed")
    agent_cpu._mark_session_lease_ended(error, _Compute(state), LEASE)
    assert not hasattr(error, "infrastructure_failure")


def test_an_unreadable_lease_behind_any_other_error_is_no_evidence_either():
    error = ConnectionError("remote closed")
    agent_cpu._mark_session_lease_ended(error, _Compute(KeyError(LEASE)), LEASE)
    assert not hasattr(error, "infrastructure_failure")


def test_a_detail_already_on_the_error_is_kept():
    error = _terminal()
    error.infrastructure_failure = {"stage": "evaluation", "lease_id": "lease-eval"}
    agent_cpu._mark_session_lease_ended(error, _Compute(LeaseState.FAILED), LEASE)
    assert error.infrastructure_failure == {"stage": "evaluation", "lease_id": "lease-eval"}


# -- the session itself: the P shape through run_agent_cpu_worker

def test_the_continue_runs_session_raises_with_its_lease_ending_named(tmp_path, monkeypatch):
    from fakes import FakeGpuBackend
    from test_staging_survives_a_lost_worker import open_host, session

    host = open_host(tmp_path, FakeGpuBackend())
    try:
        compute = host.host_compute()
        sessions = []

        def exec_(self, lease, argv, **kwargs):
            sessions.append(lease)
            raise LeaseRejected("execution lease is terminal", "state")

        monkeypatch.setattr(type(compute), "exec", exec_)
        monkeypatch.setattr(type(compute), "state", lambda self, lease: LeaseState.TIMEOUT)
        with pytest.raises(LeaseRejected) as raised:
            session(host, tmp_path, on_ready=lambda c, lease: None)
        assert agent_cpu.failure_stage(raised.value) == "session"
        detail = raised.value.infrastructure_failure
        assert detail["kind"] == "session_lease_expired" and detail["lease_state"] == "TIMEOUT"
        assert detail["lease_id"] == str(sessions[0])
    finally:
        host.close()


# -- the run's ending

class _Setup:
    def __init__(self, triggers=("session_time", "infrastructure_failure"), finalize=None):
        self.broker = SimpleNamespace(completed_attempt_count=lambda: 1)
        self.triggers = set(triggers)
        self.asked = []
        self.finalized = []
        self._finalize = finalize

    def hands_over(self, trigger):
        self.asked.append(trigger)
        return trigger in self.triggers

    def finalize(self, host, package, report):
        self.finalized.append(dict(report))
        if self._finalize is not None:
            return self._finalize()
        return {"ok": True, "selected_by": "host_fallback", "metrics": {"selected": {"m": 1.0}}}


def _host(noted):
    return SimpleNamespace(trajectory_journal=lambda: SimpleNamespace(
        append=lambda event, **fields: noted.append((event, fields))))


def _detail(kind, state):
    return {"kind": kind, "stage": "session", "role": "agent_session", "lease_id": LEASE,
            "lease_state": state, "retryable": False, "error_type": "LeaseRejected"}


def test_an_expired_session_lease_hands_over_as_the_sessions_clock():
    from multivac_rsi.run_config import _infrastructure_ending
    noted, setup = [], _Setup()
    report = _infrastructure_ending(_host(noted), setup, None, _detail("session_lease_expired", "TIMEOUT"),
                                    failure_stage="session", monitor_observer=None)
    assert report["ok"] is False
    assert (report["stop"], report["session_stop"], report["agent_stop"]) == ("session_time", "session_time", "aborted")
    assert "infrastructure_failure" not in report
    assert report["session_lease_expired"]["lease_state"] == "TIMEOUT"
    assert setup.asked == ["session_time"]
    assert setup.finalized and setup.finalized[0]["stop"] == "session_time"
    assert report["task_finalization"]["ok"] is True
    assert noted[0][0] == "session_lease_expired"


def test_a_lost_session_lease_hands_over_as_infrastructure():
    from multivac_rsi.run_config import _infrastructure_ending
    noted, setup = [], _Setup()
    report = _infrastructure_ending(_host(noted), setup, None, _detail("worker_lease_lost", "FAILED"),
                                    failure_stage="session", monitor_observer=None)
    assert (report["stop"], report["session_stop"]) == ("infrastructure_failure", "infrastructure_failure")
    assert report["infrastructure_failure"]["kind"] == "worker_lease_lost"
    assert setup.asked == ["infrastructure_failure"]
    assert report["task_finalization"]["ok"] is True


def test_a_lease_lost_during_the_hand_over_ends_it_recorded_failed_once():
    """D cannot loop: the hand-over's own failure is caught inside it and recorded."""
    from multivac_rsi.run_config import _infrastructure_ending

    def lost():
        raise LeaseRejected("execution lease is terminal", "state")
    setup = _Setup(finalize=lost)
    report = _infrastructure_ending(_host([]), setup, None, _detail("worker_lease_lost", "FAILED"),
                                    failure_stage="session", monitor_observer=None)
    assert len(setup.finalized) == 1
    assert report["task_finalization"] == {"ok": False, "reason": "hand-over after the infrastructure "
                                           "failure could not run", "error_type": "LeaseRejected"}
