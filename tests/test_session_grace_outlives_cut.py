"""The lease outlives the session by its grace, so a cut at the session's end loses nothing.

Audit 2026-11-23 (7.3, the UI line's third check run, 03:36Z): the lease lived
exactly the session's limit and the runner stopped a tenth of it earlier --
120 s on a 1200 s session. The gateway was unreachable for about six minutes
as the session ended; when the controller came back the lease had expired,
the run recorded transport_error and ended run_aborted with no report.

Now the session keeps its whole limit, the lease is the limit plus a grace of
max(900, limit // 10) up to 3600 s, and the same cut costs nothing. The test
takes the production shape: a detached session observed through the real
gateway, whose clock is moved on as the session runs and the cut lasts.
"""
import time
from dataclasses import replace

import pytest

import multivac_rsi.compute.gateway as gateway
from fakes import FakeGpuBackend
from multivac_rsi.agent_cpu import default_session_grace_s, run_agent_cpu_worker
from multivac_rsi.compute.backend import BackendObservationError
from multivac_rsi.compute.execution import ExecutionHandle, ExecutionObservation
from multivac_rsi.compute.lease import LeaseState

ENV = {"RSI_TURN_TIMEOUT_S": "0", "RSI_CODEX_COMPUTE_HINT": "0", "RSI_LLM_API_KEY": "sk-test"}
IMAGE = "registry.example/agent@sha256:" + "a" * 64


class _GatewayClock:
    """The gateway's clock, which the test moves on; everything else it has is the real ``time``."""

    def __init__(self):
        self.offset = 0.0

    def monotonic(self):
        return time.monotonic() + self.offset

    def __getattr__(self, name):
        return getattr(time, name)


class CutAtTheEnd(FakeGpuBackend):
    """Runs the session as a tracked execution, to its deadline, then cannot be reached for ``cut_s``."""

    def __init__(self, clock, cut_s):
        super().__init__()
        self.clock, self.cut_s, self.cut_observations = clock, cut_s, 2
        self.executions, self.session = {}, {}

    def capabilities(self):
        return replace(super().capabilities(), tracked_executions=True)

    def begin_execution(self, resource, request):
        key = (resource, request.request_id)
        if key not in self.executions:
            result = self.exec(resource, list(request.argv), dict(request.env), request.timeout_s)
            deadline = float(request.env["RSI_SESSION_DEADLINE_AT"])
            self.session.update(deadline=deadline, exec_timeout_s=request.timeout_s,
                                lease_timeout_s=self.units[resource].req.spec.timeout_s)
            # The runner works to its deadline and reports.
            self.clock.offset += max(0.0, deadline - time.time())
            self.executions[key] = (ExecutionHandle("session-1", request.sha256), result)
        return self.executions[key][0]

    def lookup_execution(self, resource, request_id):
        entry = self.executions.get((resource, request_id))
        return entry[0] if entry else None

    def observe_execution(self, resource, handle):
        if self.cut_observations:
            self.cut_observations -= 1
            self.clock.offset += self.cut_s / 2
            raise BackendObservationError("Connection to the gateway closed by remote host")
        entry = next(entry for entry in self.executions.values() if entry[0] == handle)
        return ExecutionObservation(handle, "completed", entry[1])

    def cancel_execution(self, resource, handle):
        return self.observe_execution(resource, handle)


def _session(tmp_path, monkeypatch, *, cut_s, **kwargs):
    from conftest import make_task
    from multivac_rsi.host import Host
    clock = _GatewayClock()
    monkeypatch.setattr(gateway, "time", clock)
    monkeypatch.setenv("MULTIVAC_RSI_DETACHED_POLL_S", "1")
    backend = CutAtTheEnd(clock, cut_s)
    host = Host.create(make_task(strict=True), backend, tmp_path / "run",
                       secrets={"AGENT_LLM_KEY": "sk-agent", "JUDGE_LLM_KEY": "sk-judge"})
    home = tmp_path / "home"
    home.mkdir()
    began = time.time()
    try:
        result = run_agent_cpu_worker(
            host.host_compute(), harness="dsh", prompt="cut at the end", timeout_s=1200, image=IMAGE,
            gate_endpoint="tcp://127.0.0.1:9400", gate_token="tok", advertise_host="10.0.0.2",
            host_home=home, evidence_dir=tmp_path / "evid", require_live_env=True, env=ENV, **kwargs)
        states = [live.rec.state for live in host.gateway._live.values()]
        return result, backend.session, began, states
    finally:
        host.close()


def test_a_six_minute_cut_at_the_end_of_a_1200_s_session_loses_nothing(tmp_path, monkeypatch):
    result, session, began, states = _session(tmp_path, monkeypatch, cut_s=360)
    assert result.exit_code == 0 and not result.timed_out
    assert session["lease_timeout_s"] == 1200 + 900
    # The session keeps its whole limit; its command may run the grace past it.
    assert began + 1200 - 5 <= session["deadline"] <= time.time() + 1200
    assert 2100 - 5 <= session["exec_timeout_s"] <= 2100
    assert (tmp_path / "evid" / "worker_live_env.json").is_file(), "the evidence was collected after the cut"
    assert LeaseState.TIMEOUT not in states, "the lease outlived the cut"


def test_a_cut_longer_than_the_grace_still_ends_the_lease(tmp_path, monkeypatch):
    """The grace is a bound, not a promise: past it the lease is gone, as before."""
    try:
        result, _, _, states = _session(tmp_path, monkeypatch, cut_s=1000)
    except Exception as error:  # the lease expired under the observation
        assert not isinstance(error, AssertionError), error
        return
    assert result.exit_code != 0 or LeaseState.TIMEOUT in states


def test_a_configured_grace_is_used_as_given(tmp_path, monkeypatch):
    result, session, _, states = _session(tmp_path, monkeypatch, cut_s=120, session_grace_s=300)
    assert session["lease_timeout_s"] == 1500 and result.exit_code == 0
    assert LeaseState.TIMEOUT not in states


@pytest.mark.parametrize("limit, grace", [(600, 900), (1200, 900), (9000, 900), (20000, 2000), (36000, 3600),
                                          (360000, 3600)])
def test_the_default_grace_is_a_tenth_between_900_and_3600(limit, grace):
    assert default_session_grace_s(limit) == grace
