"""Host side of a detached session: poll, reattach after cuts, transport_lost only when gone."""
import json

import pytest

from multivac_rsi.agent_process import session_report
from multivac_rsi.compute.backend import BackendObservationError
from multivac_rsi.compute.detached_exec import INACTIVITY_ENV
from multivac_rsi.compute.execution import ExecutionHandle, ExecutionObservation
from multivac_rsi.compute.lease import ExecResult, LeaseRejected
from multivac_rsi.detached_session import RECORD_NAME, detached_supported, run_detached_session

HANDLE = ExecutionHandle("x", "0" * 64)
REPORT = json.dumps({"ok": True, "stop": "completed"})


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class FakeCompute:
    """Answers each observation from a script: a state, or an exception to raise."""

    def __init__(self, script, *, begin_failures=0):
        self.script = list(script)
        self.begin_failures = begin_failures
        self.begun = []
        self.cancelled = 0

    def require_tracked_execution(self):
        return None

    def begin_execution(self, lease, request_id, argv, timeout_s, env=None):
        self.begun.append((request_id, list(argv), timeout_s, dict(env or {})))
        if self.begin_failures:
            self.begin_failures -= 1
            raise BackendObservationError("start acknowledgment lost")
        return {"request_id": request_id}

    def observe_execution(self, lease, request_id):
        step = self.script.pop(0) if self.script else self.script_end
        if isinstance(step, Exception):
            raise step
        if step == "completed":
            return ExecutionObservation(HANDLE, "completed", ExecResult(0, REPORT + "\n", "", 5.0, False))
        return ExecutionObservation(HANDLE, step)

    script_end = "running"

    def cancel_execution(self, lease, request_id):
        self.cancelled += 1
        return ExecutionObservation(HANDLE, "cancelled")


def run(compute, clock, tmp_path, **kw):
    return run_detached_session(compute, "lease", ["runner"], timeout_s=kw.pop("timeout_s", 3600), env={"A": "b"},
                                session_id="sess/1", evidence_dir=tmp_path, poll_s=10, sleep=clock.sleep,
                                clock=clock, **kw)


def test_a_cut_mid_session_is_reattached_and_the_report_survives(tmp_path):
    cut = BackendObservationError("Connection to gateway closed by remote host")
    compute = FakeCompute(["running", cut, cut, cut, "running", "completed"])
    clock = Clock()
    result = run(compute, clock, tmp_path)
    assert result.stdout.strip() == REPORT
    assert session_report(result.stdout, result.exit_code, session_id="s")["ok"] is True
    record = json.loads((tmp_path / RECORD_NAME).read_text())
    assert record["state"] == "completed" and record["observation_failures"] == 3
    assert len(record["outages"]) == 1 and record["outages"][0]["to_s"] is not None
    assert len(compute.begun) == 1 and compute.cancelled == 0


def test_a_runner_that_is_really_gone_is_transport_lost(tmp_path):
    compute = FakeCompute(["running", "failed"])
    result = run(compute, Clock(), tmp_path)
    report = session_report(result.stdout, result.exit_code, session_id="s")
    assert report["stop"] == "transport_lost" and report["ok"] is False


def test_an_unreachable_unit_is_polled_until_the_wall_then_lost(tmp_path):
    compute = FakeCompute([])
    compute.script_end = BackendObservationError("no route")
    clock = Clock()
    result = run(compute, clock, tmp_path, timeout_s=600, unreachable_grace_s=300)
    assert clock.now >= 900
    assert session_report(result.stdout, result.exit_code, session_id="s")["stop"] == "transport_lost"
    assert json.loads((tmp_path / RECORD_NAME).read_text())["state"] == "unreachable"
    assert compute.cancelled == 1


def test_backoff_is_bounded(tmp_path):
    compute = FakeCompute([BackendObservationError("cut")] * 12 + ["completed"])
    clock = Clock()
    run(compute, clock, tmp_path)
    # 10 s poll doubling to the 120 s cap: no sleep is ever longer than the cap.
    assert clock.now <= 10 + 10 + 20 + 40 + 80 + 120 * 9 + 10


def test_lost_begin_acknowledgement_is_retried_with_the_same_identity(tmp_path):
    compute = FakeCompute(["completed"], begin_failures=2)
    run(compute, Clock(), tmp_path)
    assert len({entry[0] for entry in compute.begun}) == 1 and len(compute.begun) == 3


def test_inactivity_bound_travels_as_the_reserved_request_key(tmp_path):
    compute = FakeCompute(["completed"])
    run(compute, Clock(), tmp_path, inactivity_timeout_s=600)
    assert compute.begun[0][3] == {"A": "b", INACTIVITY_ENV: "600"}


def test_a_terminal_lease_is_not_retried(tmp_path):
    compute = FakeCompute([LeaseRejected("execution lease is terminal", "state")])
    with pytest.raises(LeaseRejected):
        run(compute, Clock(), tmp_path)


def test_support_requires_the_whole_contract_and_honours_the_switch(monkeypatch):
    assert detached_supported(FakeCompute([]))

    class Refusing(FakeCompute):
        def require_tracked_execution(self):
            raise LeaseRejected("no", "capability")
    assert not detached_supported(Refusing([]))
    assert not detached_supported(object())
    monkeypatch.setenv("MULTIVAC_RSI_DETACHED_SESSIONS", "0")
    assert not detached_supported(FakeCompute([]))
