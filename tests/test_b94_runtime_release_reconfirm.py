"""Batch 94 regressions: re-confirm unconfirmed terminal runtime leases before workspace restore,
and corroborate unlisted ran rjobs via ``rjob events`` pod-deletion records."""
from __future__ import annotations

from pathlib import Path

import pytest

from conftest import make_task
from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.budget import Budget, Ledger
from multivac_rsi.compute.backend import (
    Capabilities,
    BackendError,
    BackendState,
    DestroyReport,
    Handle,
    Usage,
)
from multivac_rsi.compute.gateway import PolicyGateway
from multivac_rsi.compute.held_leases import HeldLeases, held_dir
from multivac_rsi.compute.lease import LeaseRejected, LeaseSpec, LeaseState, Requester, Role
from multivac_rsi_runtime_rjob.rjob_rlaunch import RjobRlaunchBackend, _Job
from rjob_site import rjob_site


class _FakeRestoreBackend:
    """Minimal compute backend supporting retained workspace restore & programmable destroy()."""

    def __init__(self, destroy_results: list[DestroyReport | Exception]):
        self._destroy_results = list(destroy_results)
        self.destroy_calls: list[Handle] = []
        self.restored: list[tuple[Path, Role]] = []
        self.status_value: BackendState = BackendState.RUNNING

    def capabilities(self) -> Capabilities:
        return Capabilities(
            name="fake",
            retained_workspace_restore=True,
            retained_resources=True,
        )

    def provision(self, spec: LeaseSpec) -> Handle:
        return Handle("unit-1")

    def status(self, handle: Handle) -> BackendState:
        return self.status_value

    def usage(self, handle: Handle) -> Usage:
        return Usage()

    def destroy(self, handle: Handle) -> DestroyReport:
        self.destroy_calls.append(handle)
        nxt = self._destroy_results.pop(0) if self._destroy_results else DestroyReport(
            handle=handle, usage=Usage(), final_state=BackendState.GONE
        )
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    def prepare_workspace_restore(self, workspace: Path, role: Role) -> None:
        self.restored.append((workspace, role))


def _make_gateway(tmp_path: Path, backend: _FakeRestoreBackend) -> tuple[PolicyGateway, Path, HeldLeases]:
    run_dir = tmp_path / "run"
    scratch = run_dir / "scratch"
    ws = run_dir / "rsi-ws-1"
    scratch.mkdir(parents=True)
    ws.mkdir(parents=True)
    task = make_task(strict=False, train_gpu=0)
    ledger = Ledger(run_dir / "ledger.jsonl")
    held = HeldLeases(held_dir(run_dir))
    gw = PolicyGateway(
        task,
        backend,
        Budget(task.budget, ledger),
        ArtifactStore(run_dir / "artifacts"),
        scratch_dir=scratch,
        held_leases=held,
    )
    return gw, ws, held


def _provision_ready_agent_lease(gw: PolicyGateway):
    spec = LeaseSpec(role=Role.AGENT, image="example/img@sha256:" + "a" * 64, gpu=0, cpu=2, mem_gb=4, disk_gb=10, timeout_s=600)
    lid = gw.request(spec, Requester.HOST)
    gw.wait(lid, until="READY", timeout_s=5, requester=Requester.HOST)
    return lid


def test_restore_retained_workspace_reconfirms_terminal_failed_lease(tmp_path):
    h = Handle("unit-1")
    backend = _FakeRestoreBackend([
        DestroyReport(handle=h, usage=Usage(), final_state=BackendState.RUNNING),  # 1st: unconfirmed in _fail
        DestroyReport(handle=h, usage=Usage(), final_state=BackendState.GONE),     # 2nd: confirmed on re-check
    ])
    gw, ws, held = _make_gateway(tmp_path, backend)
    lid = _provision_ready_agent_lease(gw)
    live = gw._live[lid]
    gw._fail(live, "backend reports gone")
    assert live.rec.state is LeaseState.FAILED
    assert live.release_state == BackendState.RUNNING.value
    assert not gw._runtime_lease_is_over(live)
    assert any(e.get("lease_id") == str(lid) for e in held.entries())  # kept while unconfirmed

    gw.prepare_workspace_restore(ws, role=Role.AGENT, requester=Requester.HOST)
    assert len(backend.destroy_calls) == 2
    assert live.release_state == BackendState.GONE.value
    assert gw._runtime_lease_is_over(live)
    assert not any(e.get("lease_id") == str(lid) for e in held.entries())  # dropped once confirmed
    assert backend.restored == [(ws.resolve(), Role.AGENT)]


def test_restore_retained_workspace_stays_fail_closed_when_reconfirm_still_unconfirmed(tmp_path):
    h = Handle("unit-1")
    backend = _FakeRestoreBackend([
        DestroyReport(handle=h, usage=Usage(), final_state=BackendState.RUNNING),
        DestroyReport(handle=h, usage=Usage(), final_state=BackendState.RUNNING),
    ])
    gw, ws, _held = _make_gateway(tmp_path, backend)
    lid = _provision_ready_agent_lease(gw)
    gw._fail(gw._live[lid], "backend reports gone")

    with pytest.raises(LeaseRejected, match="already owned by this controller"):
        gw.prepare_workspace_restore(ws, role=Role.AGENT, requester=Requester.HOST)
    assert len(backend.destroy_calls) == 2
    assert backend.restored == []


def test_restore_retained_workspace_stays_fail_closed_on_backend_error_during_reconfirm(tmp_path):
    h = Handle("unit-1")
    backend = _FakeRestoreBackend([
        DestroyReport(handle=h, usage=Usage(), final_state=BackendState.RUNNING),
        BackendError("scheduler temporarily unreachable"),
    ])
    gw, ws, _held = _make_gateway(tmp_path, backend)
    lid = _provision_ready_agent_lease(gw)
    gw._fail(gw._live[lid], "backend reports gone")

    with pytest.raises(LeaseRejected, match="already owned by this controller"):
        gw.prepare_workspace_restore(ws, role=Role.AGENT, requester=Requester.HOST)
    assert len(backend.destroy_calls) == 2
    assert backend.restored == []


def test_restore_retained_workspace_never_destroys_live_running_lease(tmp_path):
    backend = _FakeRestoreBackend([])
    gw, ws, _held = _make_gateway(tmp_path, backend)
    _provision_ready_agent_lease(gw)

    with pytest.raises(LeaseRejected, match="already owned by this controller"):
        gw.prepare_workspace_restore(ws, role=Role.AGENT, requester=Requester.HOST)
    assert backend.destroy_calls == []
    assert backend.restored == []


def test_rjob_released_observation_confirms_unlisted_ran_job_via_deleted_event(tmp_path, monkeypatch):
    id_file = tmp_path / "id_ed25519"
    id_file.write_text("dummy\n", encoding="utf-8")
    root_dir = tmp_path / "rsi-b94"
    root_dir.mkdir()
    backend = RjobRlaunchBackend(**rjob_site(
        identity_file=id_file,
        rsi_host_root=root_dir,
        namespace="ns-a",
        poll_interval_s=0.01,
        release_confirm_timeout_s=0.05,
    ))
    job = _Job(
        job_name="job-del-1",
        lease_id="lease-del-1",
        created=0.0,
        image="example/img@sha256:" + "a" * 64,
        gpu=0,
        namespace="ns-a",
        ran=True,
    )
    job.ran = True

    def fake_run_rjob(args, *, timeout_s=60, namespace=None):
        if args[0] == "get":
            return "", ""
        if args[0] == "events":
            return "12-08 11:47:26: Deleted pod: job-del-1-abcde (1)\n", ""
        raise AssertionError(f"unexpected rjob args: {args}")

    monkeypatch.setattr(backend, "_run_rjob", fake_run_rjob)
    released, state, why = backend._released_observation(job)
    assert released is True
    assert state is BackendState.GONE
    assert "events confirm pod deletion" in why

    def fake_run_rjob_no_del(args, *, timeout_s=60, namespace=None):
        if args[0] == "get":
            return "", ""
        if args[0] == "events":
            return "12-08 11:00:00: Started container main (1)\n", ""
        raise AssertionError(f"unexpected rjob args: {args}")

    monkeypatch.setattr(backend, "_run_rjob", fake_run_rjob_no_del)
    released2, state2, _ = backend._released_observation(job)
    assert released2 is False
    assert state2 is None
