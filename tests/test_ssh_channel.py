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
