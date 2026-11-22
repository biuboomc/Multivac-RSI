"""Image interpreter configuration must preserve confinement and fail closed."""
from types import SimpleNamespace

import pytest

from multivac_rsi.compute.backend import BackendError
from multivac_rsi.compute.backends.rjob_rlaunch import RjobRlaunchBackend
from rjob_site import rjob_site
from multivac_rsi.compute.lease import ExecResult


class Channel:
    def __init__(self, *, lookup_code=0, physical='/opt/conda/bin/python3.11', probe_code=0, probe_identity=None):
        self.lookup_code, self.physical, self.probe_code = lookup_code, physical, probe_code
        self.probe_identity = probe_identity or physical
        self.calls, self.closed = [], 0
    def run(self, argv, timeout):
        self.calls.append(argv)
        if argv[0] == 'bash':
            return ExecResult(self.lookup_code, '/opt/conda/bin/python3\n' if not self.lookup_code else '', '', 0)
        if argv[0] == 'readlink':
            return ExecResult(0, self.physical + '\n', '', 0)
        return ExecResult(self.probe_code, 'image banner\nRSI_WORKER_PYTHON=' + self.probe_identity + '\n', 'private diagnostic' if self.probe_code else '', 0)
    def close(self):
        self.closed += 1


def backend(tmp_path, monkeypatch, channel, **options):
    key = tmp_path / 'identity'
    key.write_bytes(b'fixture-key')
    result = RjobRlaunchBackend(**rjob_site(identity_file=key, **options))
    monkeypatch.setattr('multivac_rsi.compute.backends.rjob_rlaunch.SshSessionChannel', lambda target: channel)
    return result, SimpleNamespace(ssh_host='owned-worker', ssh_user='operator', replica='owned-replica', boundary_python=None)


def test_explicit_interpreter_works_without_login_path_and_is_cached(tmp_path, monkeypatch):
    channel = Channel(lookup_code=1)
    instance, job = backend(tmp_path, monkeypatch, channel, worker_python='/opt/conda/bin/python3')
    confined = instance._channel_for(job)
    assert channel.calls[0] == ['readlink', '-f', '--', '/opt/conda/bin/python3']
    assert channel.calls[1][:3] == ['/opt/conda/bin/python3.11', '-I', '-S']
    assert confined.python == job.boundary_python == '/opt/conda/bin/python3.11'
    assert confined.policy['path'].startswith('/opt/conda/bin:')
    assert instance._channel_for(job).python == confined.python
    assert len(channel.calls) == 2


def test_auto_discovery_preserved_but_validates_actual_python(tmp_path, monkeypatch):
    channel = Channel()
    instance, job = backend(tmp_path, monkeypatch, channel)
    assert instance._channel_for(job).python == '/opt/conda/bin/python3.11'
    assert channel.calls[0] == ['bash', '-lc', 'command -v python3']


@pytest.mark.parametrize('path', ['', '/', '//opt/python', 'python3', '/opt/../workspace/python', '/opt//python', '/workspace/python', '/tmp/python', '/opt/python\n', True])
def test_invalid_or_research_interpreter_rejected_before_resource_allocation(path):
    with pytest.raises(ValueError, match='worker_python'):
        RjobRlaunchBackend(**rjob_site(worker_python=path))


def test_symlink_into_research_tree_rejected_before_executing_it(tmp_path, monkeypatch):
    channel = Channel(physical='/workspace/forged-python')
    instance, job = backend(tmp_path, monkeypatch, channel, worker_python='/opt/conda/bin/python3')
    with pytest.raises(BackendError, match='resolves inside'):
        instance._channel_for(job)
    assert channel.calls == [['readlink', '-f', '--', '/opt/conda/bin/python3']]
    assert job.boundary_python is None and channel.closed == 1


@pytest.mark.parametrize('code,identity', [(127, None), (0, '/usr/local/bin/other-python')])
def test_failed_or_different_interpreter_never_falls_back_or_caches(tmp_path, monkeypatch, code, identity):
    channel = Channel(probe_code=code, probe_identity=identity)
    instance, job = backend(tmp_path, monkeypatch, channel, worker_python='/opt/conda/bin/python3')
    with pytest.raises(BackendError, match='validation failed') as raised:
        instance._channel_for(job)
    assert 'private diagnostic' not in str(raised.value)
    assert len(channel.calls) == 2 and channel.closed == 1 and job.boundary_python is None


def test_missing_default_lookup_requires_configuration_not_silent_image_guess(tmp_path, monkeypatch):
    channel = Channel(lookup_code=1)
    instance, job = backend(tmp_path, monkeypatch, channel)
    with pytest.raises(BackendError, match='configure worker_python'):
        instance._channel_for(job)
    assert len(channel.calls) == 1 and channel.closed == 1
