"""Host-only retained workspace binding never masquerades as live reattachment."""
from dataclasses import replace
from pathlib import Path

import pytest

from conftest import make_task
from fakes import FakeGpuBackend, TEST_RUNNER_IMAGE
from multivac_rsi.agent_cpu import agent_cpu_lease_spec
from multivac_rsi.compute.backend import BackendError, BackendState
from multivac_rsi.compute.backends.rjob_rlaunch import RjobRlaunchBackend
from rjob_site import rjob_site
from multivac_rsi.compute.client import ComputeClient
from multivac_rsi.compute.lease import LeaseState,Requester,Role,LeaseRejected
from multivac_rsi.host import Host


def test_rjob_runtime_restore_is_one_shot_and_does_not_overwrite_workspace(tmp_path):
    root=tmp_path/'run';root.mkdir()
    old=root/'rsi-20261010-retained';old.mkdir();(old/'method.py').write_text('Agent research')
    backend=RjobRlaunchBackend(**rjob_site(rsi_host_root=root))
    assert backend.capabilities().retained_workspace_restore
    backend.prepare_workspace_restore(old,Role.AGENT)
    with pytest.raises(Exception,match='already prepared'):backend.prepare_workspace_restore(old,Role.AGENT)
    assert backend._resolve_platform_rsi_dir(Role.AGENT)==old.name
    assert (old/'method.py').read_text()=='Agent research'
    assert backend._resolve_platform_rsi_dir(Role.AGENT)!=old.name
    assert (old/'method.py').read_text()=='Agent research'
    with pytest.raises(Exception,match='outside backend'):backend.prepare_workspace_restore(tmp_path,Role.AGENT)


class _Lost(FakeGpuBackend):
    """A worker whose unit is gone by the time the Host sends it anything.

    ``destroy_fails`` is the other half: the scheduler could not confirm the
    unit stopped, so for all the gateway knows it is still running.
    """

    def __init__(self, workspace, destroy_fails=False, **kwargs):
        super().__init__(**kwargs)
        self.workspace = Path(workspace)
        self.destroy_fails = destroy_fails
        self.prepared = []

    def capabilities(self):
        return replace(super().capabilities(), retained_workspace_restore=True)

    def host_mount_path(self, handle):
        return self.workspace

    def agent_mount_path(self, handle):
        return '/workspace/mount_space'

    def prepare_workspace_restore(self, path, role):
        self.prepared.append(getattr(role, 'value', str(role)))

    def copy_in(self, handle, src, dst):
        self.units[handle].state = BackendState.GONE
        raise BackendError('rjob %s left queue into gone before READY' % handle)

    def destroy(self, handle):
        if self.destroy_fails:
            raise BackendError('the scheduler did not answer')
        return super().destroy(handle)


def _lost_runtime_lease(tmp_path, destroy_fails=False):
    """A failed runtime lease whose unit went away, and the run's workspace."""
    run = tmp_path / 'run'
    backend = _Lost(run / 'rsi-20261125-worker', destroy_fails=destroy_fails)
    host = Host.create(make_task(strict=False), backend, run)
    backend.workspace.mkdir(parents=True, exist_ok=True)
    compute = host.host_compute()
    lease = compute.request_ready(
        agent_cpu_lease_spec(timeout_s=60, image=TEST_RUNNER_IMAGE, cpu=1, mem_gb=2, disk_gb=4),
        timeout_s=2)
    probe = tmp_path / 'probe.json'
    probe.write_text('{}\n', encoding='utf-8')
    with pytest.raises(BackendError):
        compute.put(lease, probe, '/workspace/.rsi/probe.json')
    assert compute.state(lease) is LeaseState.FAILED
    return host, backend, compute, lease


def test_a_runtime_lease_whose_unit_is_confirmed_gone_no_longer_owns_the_workspace(tmp_path):
    """The rule a replacement worker rests on, on its own.

    ``release`` returns the receipt of a terminal lease without transitioning
    it, so a lease the gateway failed stays FAILED and never becomes RELEASED.
    Refusing on "not RELEASED" therefore refused exactly the case a replacement
    is for: the unit went away, and a fresh lease has to be bound to the
    workspace this run has been using (acc11o-1124a, 2026-11-25).
    """
    host, backend, compute, lease = _lost_runtime_lease(tmp_path)
    try:
        compute.release(lease)
        compute.prepare_workspace_restore(backend.workspace, Role.WORKER)
        assert backend.prepared == ['worker']
    finally:
        host.close()


def test_an_unconfirmed_release_still_owns_the_workspace(tmp_path):
    """The half that must stay refused: nobody saw that unit stop.

    The lease is over for this run either way, but an unconfirmed release means
    the unit may still be running -- and a unit that is still running can still
    write into the workspace a replacement is about to be bound to.
    """
    host, backend, compute, _lease = _lost_runtime_lease(tmp_path, destroy_fails=True)
    try:
        with pytest.raises(LeaseRejected, match='already owned'):
            compute.prepare_workspace_restore(backend.workspace, Role.WORKER)
        assert backend.prepared == []
    finally:
        host.close()


def test_agent_cannot_request_host_workspace_restore(tmp_path):
    run=tmp_path/'run';backend=RjobRlaunchBackend(**rjob_site(rsi_host_root=run))
    host=Host.create(make_task(strict=False,train_gpu=0),backend,run)
    try:
        old=run/'rsi-20261010-retained';old.mkdir()
        with pytest.raises(LeaseRejected,match='agent cannot'):
            ComputeClient(host.gateway,Requester.AGENT).prepare_workspace_restore(old,Role.AGENT)
        host.host_compute().prepare_workspace_restore(old,Role.AGENT)
        assert backend._resolve_platform_rsi_dir(Role.AGENT)==old.name
        with pytest.raises(LeaseRejected,match='direct run child'):
            host.host_compute().prepare_workspace_restore(tmp_path,Role.AGENT)
        with pytest.raises(LeaseRejected,match='protected'):
            host.host_compute().prepare_workspace_restore(run/'control',Role.AGENT)
    finally:host.close()
