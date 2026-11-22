"""An ``env`` lease (a script op's sandbox) never becomes the research remount target.

``_resolve_platform_rsi_dir`` gives a role outside the remount set a new RSI
child and, before this, also made that child the directory a later
``train``/``infer`` lease remounts. A script lease would then have decided what
research compute sees. ``heval`` was already carved out the same way.
"""
from dataclasses import replace

from multivac_rsi.compute.backends.rjob_rlaunch import RSI_MOUNT_DST
from multivac_rsi.compute.lease import Role, new_lease_id
from tests.test_rjob_rlaunch import _req, backend, identity  # noqa: F401


def test_an_env_lease_gets_its_own_child_and_leaves_the_research_target(backend):  # noqa: F811
    adapter, _transport = backend
    research_name = adapter.ensure_platform_rsi_dir()
    request = _req()
    env = adapter.provision(replace(request, id=new_lease_id(), spec=replace(request.spec, role=Role.ENV)))
    sandbox = adapter.host_mount_path(env)
    assert adapter.agent_mount_path(env) == RSI_MOUNT_DST
    assert sandbox.is_dir() and sandbox.name != research_name
    assert adapter._platform_rsi_name == research_name
    train = adapter.provision(replace(request, id=new_lease_id(), spec=replace(request.spec, role=Role.TRAIN)))
    assert adapter.host_mount_path(train) == adapter._rsi_host_root / research_name
