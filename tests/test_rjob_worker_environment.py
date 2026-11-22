"""Image selection and offline role policy remain under Host authority."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from multivac_rsi.compute.backend import BackendError, NetworkMode
from multivac_rsi.compute.backends.rjob_rlaunch import RjobRlaunchBackend
from rjob_site import rjob_site
from multivac_rsi.compute import process_boundary
from test_rjob_rlaunch import FakeTransport, _req
from test_rjob_worker_python import Channel, backend


ROLL = 'registry.example/roll@sha256:' + 'a' * 64
AGENT = 'registry.example/agent@sha256:' + 'b' * 64


def test_image_mapping_uses_selected_image_without_login_guess(tmp_path, monkeypatch):
    channel = Channel(lookup_code=1)
    instance, job = backend(tmp_path, monkeypatch, channel, worker_python_by_image={ROLL: '/opt/conda/bin/python3'})
    job.image = ROLL
    instance._channel_for(job)
    assert channel.calls[0] == ['readlink', '-f', '--', '/opt/conda/bin/python3']
    assert not any(call[0] == 'bash' for call in channel.calls)


def test_image_mapping_does_not_change_other_image_lookup(tmp_path, monkeypatch):
    channel = Channel()
    instance, job = backend(tmp_path, monkeypatch, channel, worker_python_by_image={ROLL: '/opt/conda/bin/python3'})
    job.image = AGENT
    instance._channel_for(job)
    assert channel.calls[0] == ['bash', '-lc', 'command -v python3']


def test_image_mapping_overrides_declared_default_and_is_copied(tmp_path, monkeypatch):
    mapping = {ROLL: '/opt/conda/bin/python3'}
    channel = Channel()
    instance, job = backend(tmp_path, monkeypatch, channel, worker_python='/usr/bin/python3', worker_python_by_image=mapping)
    mapping[ROLL] = '/workspace/forged-python'
    job.image = ROLL
    instance._channel_for(job)
    assert channel.calls[0][-1] == '/opt/conda/bin/python3'


def test_mapped_symlink_failure_does_not_fall_back(tmp_path, monkeypatch):
    channel = Channel(physical='/workspace/forged-python')
    instance, job = backend(tmp_path, monkeypatch, channel, worker_python='/usr/bin/python3', worker_python_by_image={ROLL: '/opt/conda/bin/python3'})
    job.image = ROLL
    with pytest.raises(BackendError, match='resolves inside'):
        instance._channel_for(job)
    assert channel.calls == [['readlink', '-f', '--', '/opt/conda/bin/python3']]
    assert job.boundary_python is None


@pytest.mark.parametrize('mapping', [[], {ROLL: '/tmp/python'}, {ROLL: '/opt/../workspace/python'}, {ROLL: True}, {ROLL: 'python3'}, {'registry.example/roll:latest': '/opt/python'}, {1: '/opt/python'}])
def test_invalid_image_mapping_refused_before_allocation(mapping):
    with pytest.raises(ValueError, match='worker_python_by_image'):
        RjobRlaunchBackend(**rjob_site(worker_python_by_image=mapping))


def test_network_none_requires_explicit_capability_before_any_submission():
    transport = FakeTransport()
    instance = RjobRlaunchBackend(**rjob_site(transport=transport))
    request = _req()
    request = replace(request, policy=replace(request.policy, network=NetworkMode.NONE))
    with pytest.raises(BackendError, match='cannot honour'):
        instance.provision(request)
    assert transport.calls == []


def test_offline_role_reaches_controlled_channel_without_exposing_privileges(tmp_path, monkeypatch):
    instance, job = backend(tmp_path, monkeypatch, Channel(), enforce_network_policy=True)
    job.network = NetworkMode.NONE
    confined = instance._channel_for(job)
    assert NetworkMode.NONE in instance.capabilities().network_modes
    assert confined.policy['network'] == 'none'
    assert '/.auth' in confined.policy['deny_read_roots']
    assert confined.policy['writable_roots'] == ['/workspace', '/job', '/tmp', '/dev/shm']


def test_network_policy_saved_on_exact_lease(tmp_path):
    root = tmp_path / 'rsi'
    root.mkdir()
    instance = RjobRlaunchBackend(**rjob_site(transport=FakeTransport(), rsi_host_root=root, enforce_network_policy=True))
    request = _req()
    request = replace(request, policy=replace(request.policy, network=NetworkMode.NONE))
    handle = instance.provision(request)
    assert instance._job(handle).network is NetworkMode.NONE


@pytest.mark.parametrize('options', [dict(enforce_network_policy='yes'), dict(enforce_network_policy=True, automount_service_account_token=True), dict(process_boundary_policy={'network': 'none'})])
def test_unsupported_network_configuration_refused(options):
    with pytest.raises(ValueError, match='network'):
        RjobRlaunchBackend(**rjob_site(**options))


def test_open_network_does_not_require_namespace_privilege(monkeypatch):
    monkeypatch.setattr(process_boundary.ctypes, 'CDLL', lambda *a, **k: pytest.fail('open mode must not request namespace privileges'))
    process_boundary._enter_network_namespace('open')


def test_offline_namespace_failure_is_explicit_and_never_degrades(monkeypatch):
    called = []
    def unshare(flags):
        called.append(flags)
        return -1
    monkeypatch.setattr(process_boundary.ctypes, 'CDLL', lambda *a, **k: SimpleNamespace(unshare=unshare))
    monkeypatch.setattr(process_boundary.ctypes, 'get_errno', lambda: 1)
    with pytest.raises(process_boundary.ProcessBoundaryError, match='cannot create offline'):
        process_boundary._enter_network_namespace('none')
    assert called == [0x40000000]


@pytest.mark.parametrize('mode', ['whitelist', '', None, True])
def test_network_mode_validation(mode):
    with pytest.raises(process_boundary.ProcessBoundaryError, match='network mode'):
        process_boundary._enter_network_namespace(mode)
