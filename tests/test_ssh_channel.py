"""SshSessionChannel: adapter-held key; never exposes PEM to agent workspace."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch
from types import SimpleNamespace

from rsiplat.compute.ssh_channel import SshSessionChannel, SshTarget, ssh_channel_from_machine_entry
from rsiplat.compute.ssh_channel import _transport_environment


def test_windows_ssh_startup_environment_preserves_profile_without_provider_keys():
    environment = {'PATH': 'ssh-bin', 'SYSTEMROOT': 'C:/Windows', 'USERPROFILE': 'C:/Users/test',
        'RSI_DRIVER_KEY': 'private-provider-key', 'RJOB_TOKEN': 'private-scheduler-key'}
    with patch('rsiplat.compute.ssh_channel.os', SimpleNamespace(name='nt', environ=environment)):
        selected = _transport_environment()
    assert selected['SYSTEMROOT'] == 'C:/Windows' and selected['USERPROFILE'] == 'C:/Users/test'
    assert 'private-provider-key' not in selected.values() and 'private-scheduler-key' not in selected.values()


def test_ssh_channel_builds_argv_with_temp_identity():
    pem = "-----BEGIN OPENSSH PRIVATE KEY-----\nfake\n-----END OPENSSH PRIVATE KEY-----\n"
    ch = SshSessionChannel(
        SshTarget(
            host="cluster.example",
            user="root",
            port=22,
            identity_pem=pem,
        )
    )
    ident = ch._ensure_identity()
    assert ident is not None and ident.is_file()
    assert ident.read_text(encoding="utf-8") == pem
    assert "workspace" not in str(ident).lower()

    fake = MagicMock()
    fake.returncode = 0
    fake.stdout = "hold-ok\n"
    fake.stderr = ""
    with patch("rsiplat.compute.ssh_channel.shutil.which", return_value="/usr/bin/ssh"):
        with patch("rsiplat.compute.ssh_channel.subprocess.run", return_value=fake) as run:
            res = ch.run(["echo", "hold-ok"], timeout_s=10)
    assert res.exit_code == 0 and "hold-ok" in res.stdout
    cmd = run.call_args[0][0]
    assert cmd[0] == "/usr/bin/ssh"
    assert "-i" in cmd
    assert "ForwardAgent=no" in cmd
    assert f"{ch.target.user}@{ch.target.host}" in cmd
    assert cmd[-1] == "echo hold-ok"
    assert "BEGIN" not in " ".join(cmd)

    ch.close()
    assert not ident.exists()


def test_ssh_channel_from_machine_entry_no_keys_in_entry():
    entry = {
        "host": "cluster.example",
        "port": 22,
        "user": "job",
        "protocol": "ssh",
        "lease_id": "lease-x",
    }
    ch = ssh_channel_from_machine_entry(entry, identity_file="/host-only/id_rsa")
    assert ch.target.host == "cluster.example"
    assert ch.target.identity_file == Path("/host-only/id_rsa")
    assert "key" not in entry


def test_ssh_channel_refuses_empty_argv():
    ch = SshSessionChannel(SshTarget(host="127.0.0.1", user="job"))
    try:
        ch.run([], timeout_s=1)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_ssh_channel_sends_secret_script_on_stdin_not_argv():
    ch = SshSessionChannel(SshTarget(host="cluster.example", user="job"))
    fake = MagicMock(returncode=0, stdout="ok\n", stderr="")
    script = "export OPENAI_API_KEY=sensitive-test-key\nexec python3 -V\n"
    with patch("rsiplat.compute.ssh_channel.shutil.which", return_value="/usr/bin/ssh"):
        with patch("rsiplat.compute.ssh_channel.subprocess.run", return_value=fake) as run:
            result = ch.run(["bash", "-s"], timeout_s=10, stdin_text=script)
    assert result.exit_code == 0
    assert "sensitive-test-key" not in " ".join(run.call_args.args[0])
    assert run.call_args.kwargs["input"] == script


def test_the_channel_argv_carries_a_connect_and_a_dead_peer_deadline():
    """A tunnel carries no command whose wall could expire, so ssh's own
    deadlines are the only thing that can end it. Before 2026-11-01 the argv
    had neither, and a pod agent session sat idle for 6h08m holding an H200."""
    argv = SshSessionChannel(SshTarget(host="pod", user="root"))._ssh_base()
    assert "ConnectTimeout=45" in argv
    assert "ServerAliveInterval=30" in argv
    assert "ServerAliveCountMax=6" in argv

    tuned = SshSessionChannel(
        SshTarget(host="pod", user="root", connect_timeout_s=10,
                  keepalive_interval_s=5, keepalive_max_misses=2)
    )._ssh_base()
    assert "ConnectTimeout=10" in tuned
    assert "ServerAliveInterval=5" in tuned
    assert "ServerAliveCountMax=2" in tuned


def test_a_connect_failure_is_retried_because_nothing_ran_remotely():
    from rsiplat.compute.ssh_channel import ExecResult

    refused = ExecResult(exit_code=255, stdout="",
                         stderr="ssh: connect to host pod port 22: Connection refused",
                         duration_s=0.2)
    ran = ExecResult(exit_code=0, stdout="ok", stderr="", duration_s=0.3)
    outcomes = [refused, refused, ran]
    seen = []

    def attempt(self, argv, timeout_s, stdin_text):
        seen.append(timeout_s)
        return outcomes[len(seen) - 1]

    ch = SshSessionChannel(SshTarget(host="pod", user="root"))
    with patch.object(SshSessionChannel, "_attempt", attempt), \
         patch("rsiplat.compute.ssh_channel.time.sleep"):
        result = ch.run(["true"], 600)
    assert result is ran
    assert len(seen) == 3


def test_a_failure_from_the_remote_command_is_never_retried():
    """Retrying what already ran could repeat a side effect, so the condition is
    proof that ssh never established the session -- not merely that it failed."""
    from rsiplat.compute.ssh_channel import ExecResult

    for outcome in (
        ExecResult(exit_code=1, stdout="", stderr="train.py: no such file", duration_s=0.2),
        ExecResult(exit_code=255, stdout="", stderr="the unit exited 255 on its own", duration_s=0.2),
        ExecResult(exit_code=255, stdout="partial output", stderr="connection refused", duration_s=0.2),
        ExecResult(exit_code=255, stdout="", stderr="Permission denied (publickey).", duration_s=0.2),
    ):
        seen = []

        def attempt(self, argv, timeout_s, stdin_text, _outcome=outcome):
            seen.append(timeout_s)
            return _outcome

        ch = SshSessionChannel(SshTarget(host="pod", user="root"))
        with patch.object(SshSessionChannel, "_attempt", attempt), \
             patch("rsiplat.compute.ssh_channel.time.sleep"):
            assert ch.run(["true"], 600) is outcome
        assert seen == [600], "retried %r" % (outcome.stderr,)


def test_a_retry_never_outlives_the_wall_the_caller_asked_for():
    """A caller that asked for N seconds must not wait 2N because ssh retried."""
    from rsiplat.compute.ssh_channel import ExecResult

    refused = ExecResult(exit_code=255, stdout="",
                         stderr="ssh: connect to host pod port 22: Connection timed out",
                         duration_s=45.0)
    seen = []
    clock = iter([0.0, 0.0, 600.0, 600.0, 600.0])

    def attempt(self, argv, timeout_s, stdin_text):
        seen.append(timeout_s)
        return refused

    ch = SshSessionChannel(SshTarget(host="pod", user="root"))
    with patch.object(SshSessionChannel, "_attempt", attempt), \
         patch("rsiplat.compute.ssh_channel.time.monotonic", lambda: next(clock)), \
         patch("rsiplat.compute.ssh_channel.time.sleep"):
        assert ch.run(["true"], 60) is refused
    assert seen == [60], "a retry started after the caller's wall was spent"
