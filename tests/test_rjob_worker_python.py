"""Image interpreter configuration must preserve confinement and fail closed."""
from types import SimpleNamespace

import pytest

from multivac_rsi.compute.backend import BackendError
from multivac_rsi_runtime_rjob.rjob_rlaunch import RjobRlaunchBackend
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
    monkeypatch.setattr('multivac_rsi_runtime_rjob.rjob_rlaunch.SshSessionChannel', lambda target: channel)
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


def test_channel_for_gives_boundary_probes_at_least_90s_budget(tmp_path, monkeypatch):
    timeouts = []

    class RecordingChannel(Channel):
        def run(self, argv, timeout):
            timeouts.append(timeout)
            return super().run(argv, timeout)

    channel = RecordingChannel()
    instance, job = backend(tmp_path, monkeypatch, channel)
    confined = instance._channel_for(job)
    assert confined.python == '/opt/conda/bin/python3.11'
    assert len(timeouts) == 3
    assert all(t >= 90 for t in timeouts)


@pytest.mark.parametrize(
    "stage,match_prefix,worker_python,timed_out",
    [
        ("bash", "cannot resolve trusted worker interpreter", None, False),
        ("readlink", "cannot resolve physical worker interpreter", "/opt/conda/bin/python3", False),
        ("probe", "trusted worker interpreter validation failed", "/opt/conda/bin/python3", False),
        ("bash", "cannot resolve trusted worker interpreter", None, True),
    ],
)
def test_channel_for_includes_ssh_transport_diagnostic_on_failure(
    tmp_path, monkeypatch, stage, match_prefix, worker_python, timed_out
):
    err = "Connection failed: New subject SSH conn 10.0.0.1:22: ssh: handshake failed: i/o timeout"

    class FailingTransportChannel(Channel):
        def run(self, argv, timeout):
            self.calls.append(argv)
            res = ExecResult(124 if timed_out else 255, "", err, 15.0, timed_out=timed_out)
            if stage == "bash" and argv[0] == "bash":
                return res
            if stage == "readlink" and argv[0] == "readlink":
                return res
            if stage == "probe" and argv[0] not in ("bash", "readlink"):
                return res
            return super().run(argv, timeout)

    channel = FailingTransportChannel()
    instance, job = backend(tmp_path, monkeypatch, channel, worker_python=worker_python)
    with pytest.raises(BackendError, match=match_prefix) as raised:
        instance._channel_for(job)
    msg = str(raised.value)
    assert ("timed out" if timed_out else "exit 255") in msg
    assert "ssh: handshake failed" in msg
    assert channel.closed == 1


def test_channel_for_recovers_from_transient_ssh_handshake_failure_end_to_end(tmp_path, monkeypatch):
    from multivac_rsi.compute.ssh_channel import SshSessionChannel

    key = tmp_path / "identity"
    key.write_bytes(b"fixture-key")
    instance = RjobRlaunchBackend(**rjob_site(identity_file=key))
    job = SimpleNamespace(
        ssh_host="owned-worker",
        ssh_user="operator",
        replica="owned-replica",
        boundary_python=None,
    )

    attempts = []

    def fake_attempt(self, argv, timeout_s, stdin_text):
        attempts.append((argv, timeout_s))
        if len(attempts) == 1:
            return ExecResult(
                255,
                "",
                "Connection failed: New subject SSH conn 10.0.0.1:22: ssh: handshake failed: read tcp 10.0.0.2:123->10.0.0.1:22: i/o timeout",
                15.0,
            )
        if argv[0] == "bash":
            return ExecResult(0, "/opt/conda/bin/python3\n", "", 0.2)
        if argv[0] == "readlink":
            return ExecResult(0, "/opt/conda/bin/python3.11\n", "", 0.1)
        return ExecResult(0, "RSI_WORKER_PYTHON=/opt/conda/bin/python3.11\n", "", 0.2)

    monkeypatch.setattr(SshSessionChannel, "_attempt", fake_attempt)
    monkeypatch.setattr("multivac_rsi.compute.ssh_channel.time.sleep", lambda _: None)

    confined = instance._channel_for(job)
    assert confined.python == job.boundary_python == "/opt/conda/bin/python3.11"
    assert len(attempts) == 4
    assert attempts[0][1] >= 90 and attempts[2][1] >= 90 and attempts[3][1] >= 90
    assert 0 < attempts[1][1] <= attempts[0][1]
