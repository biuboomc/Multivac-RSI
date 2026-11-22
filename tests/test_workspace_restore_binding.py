"""Host-only retained workspace binding never masquerades as live reattachment."""
from pathlib import Path

import pytest

from conftest import make_task
from multivac_rsi.compute.backends.rjob_rlaunch import RjobRlaunchBackend
from rjob_site import rjob_site
from multivac_rsi.compute.client import ComputeClient
from multivac_rsi.compute.lease import Requester,Role,LeaseRejected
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
