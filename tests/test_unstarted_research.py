"""Once the Agent session ends, research compute that has not started is not waited for."""
from types import SimpleNamespace

import pytest
from multivac_rsi.compute.backend import BackendState
from multivac_rsi.compute.lease import LeaseRejected, LeaseSpec, LeaseState, Role


def waiting_lease(host, monkeypatch):
    """A lease the scheduler has accepted but not started."""
    monkeypatch.setattr(host.gateway.backend, "status", lambda handle: BackendState.PENDING)
    lid = host.host_compute().request(LeaseSpec(role=Role.TRAIN, image="img", timeout_s=60, gpu=0))
    assert host.gateway.state(lid) == LeaseState.PROVISIONING
    monkeypatch.undo()
    return lid


def test_closed_gateway_kills_waiting_leases_refuses_new_ones_and_reopens(gpu_host, monkeypatch):
    compute = gpu_host.host_compute()
    running = compute.request(LeaseSpec(role=Role.TRAIN, image="img", timeout_s=60, gpu=0))
    waiting = waiting_lease(gpu_host, monkeypatch)
    assert gpu_host.gateway.close_research("the Agent session has ended") == 1
    assert gpu_host.gateway.state(waiting) == LeaseState.KILLED
    assert gpu_host.gateway.state(running) == LeaseState.READY
    with pytest.raises(LeaseRejected, match="Agent session has ended"):
        compute.request(LeaseSpec(role=Role.TRAIN, image="img", timeout_s=60, gpu=0))
    gpu_host.gateway.close_research(None)
    assert gpu_host.gateway.state(compute.request(LeaseSpec(role=Role.TRAIN, image="img", timeout_s=60, gpu=0))) == LeaseState.READY


def test_agent_end_drains_jobs_with_the_gateway_closed_then_reopens(gpu_host, monkeypatch):
    waiting = waiting_lease(gpu_host, monkeypatch)
    compute = gpu_host.host_compute()
    drained = []

    def drain():
        # A queued job that reaches for compute while the services drain is refused.
        # (Host.close calls this again after the gateways reopen.)
        if drained:
            return
        with pytest.raises(LeaseRejected, match="Agent session has ended"):
            compute.request(LeaseSpec(role=Role.TRAIN, image="img", timeout_s=60, gpu=0))
        drained.append("training")

    evaluations = iter([1, 0])
    monkeypatch.setattr(gpu_host, "_training_action", SimpleNamespace(close=drain))
    monkeypatch.setattr(gpu_host, "_eval_broker", SimpleNamespace(active_evaluations=lambda: next(evaluations), close=lambda: None))
    assert gpu_host.stop_unstarted_research(poll_s=0) == 1
    assert drained == ["training"] and next(evaluations, None) is None
    assert gpu_host.gateway.state(waiting) == LeaseState.KILLED
    lid = compute.request(LeaseSpec(role=Role.TRAIN, image="img", timeout_s=60, gpu=0))
    assert gpu_host.gateway.state(lid) == LeaseState.READY
    events = (gpu_host.run_dir / "monitor_trajectory.jsonl").read_text()
    assert "unstarted_research_stopped" in events
