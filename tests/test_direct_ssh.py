"""Direct ssh (Policy.direct_ssh): key grants, unit-side recording, the Host byte relay, and a real sshd."""

from __future__ import annotations

import getpass
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

from fakes import TEST_RUNNER_IMAGE
from loopback_ports import spawn_listening_on_a_port_it_owns

from multivac_rsi.agent_cli import ssh_setup
from multivac_rsi.agent_gate import call_gate
from multivac_rsi.budget import LedgerKind
from multivac_rsi.compute.backend import ProcessTunnel
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.direct_ssh import (
    DIRECT_SSH_RELAY,
    direct_ssh_authorized_line,
    direct_ssh_install_script,
    direct_ssh_revoke_script,
)
from multivac_rsi.compute.gateway import ssh_public_key
from multivac_rsi.compute.lease import LeaseRejected, LeaseSpec, Requester, Role
from multivac_rsi.host import Host

from conftest import make_task

_KEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIGb0nJ3ZK0bZ1W8ZcV0h8n8a0bq3o5m9rZQyYb0dYx9P agent@x"


def _with_src_on_path(env):
    """Child interpreters import this checkout's src/, not whatever multivac_rsi the host may have installed.

    pyproject's ``pythonpath = ["src"]`` only reaches the pytest process itself.
    """
    src = str(Path(__file__).resolve().parents[1] / "src")
    return {**env, "PYTHONPATH": src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")}


def _sh(script: str, home, **env) -> subprocess.CompletedProcess:
    return subprocess.run(["sh", "-c", script], env={"PATH": os.environ["PATH"], "HOME": str(home), **env},
                          capture_output=True, text=True, timeout=30)


class SshLocalBackend(LocalProcessBackend):
    """Local units whose 'sshd' is a TCP port on this machine; keys go to a fake home."""

    def __init__(self, root, home, port):
        super().__init__(root)
        self.home, self.port = home, port

    def capabilities(self):
        return replace(super().capabilities(), direct_ssh=True)

    def ssh_grant(self, h, grant_id, public_key):
        result = _sh(direct_ssh_install_script(direct_ssh_authorized_line(grant_id, public_key)), self.home)
        assert result.returncode == 0, result.stderr
        return {"user": getpass.getuser()}

    def ssh_revoke(self, h, grant_id):
        return _sh(direct_ssh_revoke_script(grant_id), self.home).stdout

    def open_ssh_tunnel(self, h):
        return ProcessTunnel([sys.executable, "-c", DIRECT_SSH_RELAY, str(self.port)])


class EchoServer:
    def __init__(self):
        self.sock = socket.create_server(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self._echo, args=(conn,), daemon=True).start()

    @staticmethod
    def _echo(conn):
        with conn:
            while data := conn.recv(65536):
                conn.sendall(data.upper())


def _task(direct_ssh=True):
    task = make_task(strict=False, train_gpu=0)
    worker = replace(task.roles[Role.WORKER], direct_ssh=direct_ssh)
    return replace(task, roles={**task.roles, Role.WORKER: worker})


@pytest.fixture
def ssh_host(tmp_path):
    home = tmp_path / "unit-home"
    home.mkdir()
    echo = EchoServer()
    host = Host.create(_task(), SshLocalBackend(tmp_path / "units", home, echo.port), tmp_path / "run")
    host.start_agent_gate()
    yield host, home, echo
    host.close()


def _worker(host):
    sock = host.agent_gate_path
    lid = call_gate(sock, {"op": "lease.request", "role": "worker", "image": TEST_RUNNER_IMAGE, "timeout_s": 120,
                           "gpu": 0})["result"]["id"]
    assert call_gate(sock, {"op": "lease.wait", "id": lid, "until": "READY", "timeout_s": 10})["ok"]
    return sock, lid


# ---------------------------------------------------------------- unit pieces
def test_public_key_is_canonicalised_and_checked():
    assert ssh_public_key(_KEY) == _KEY.rsplit(" ", 1)[0]
    for bad in ("", "ssh-dss AAAA", 'command="x" ' + _KEY, "ssh-ed25519 not-base64!", _KEY + "\nssh-ed25519 AAAA",
                "ssh-rsa " + _KEY.split()[1]):
        with pytest.raises(ValueError):
            ssh_public_key(bad)


def test_install_record_and_revoke_scripts(tmp_path):
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    (home / ".ssh" / "authorized_keys").write_text("ssh-ed25519 AAAAexisting cluster\n")
    key = ssh_public_key(_KEY)
    line = direct_ssh_authorized_line("ssh-0123456789abcdef", key)
    assert line.startswith('command="/bin/sh $HOME/.ssh/multivac-rsi/record ssh-0123456789abcdef",pty,')
    for _ in range(2):  # idempotent
        assert _sh(direct_ssh_install_script(line), home).returncode == 0
    keys = (home / ".ssh" / "authorized_keys").read_text().splitlines()
    assert keys == ["ssh-ed25519 AAAAexisting cluster", line]
    assert oct((home / ".ssh" / "authorized_keys").stat().st_mode & 0o777) == "0o600"
    ran = _sh(f'/bin/sh "$HOME/.ssh/multivac-rsi/record" ssh-0123456789abcdef', home,
              SSH_ORIGINAL_COMMAND="echo from-agent")
    assert ran.stdout == "from-agent\n"
    revoked = _sh(direct_ssh_revoke_script("ssh-0123456789abcdef"), home)
    assert revoked.returncode == 0 and "command\techo from-agent" in revoked.stdout
    assert (home / ".ssh" / "authorized_keys").read_text().splitlines() == ["ssh-ed25519 AAAAexisting cluster"]
    with pytest.raises(ValueError):
        direct_ssh_revoke_script("ssh-x; rm -rf /")


# ------------------------------------------------------------------- gateway
def test_grant_needs_policy_and_capability(tmp_path):
    home = tmp_path / "h"
    home.mkdir()
    host = Host.create(_task(direct_ssh=False), SshLocalBackend(tmp_path / "u", home, 1), tmp_path / "run")
    try:
        lid = host.gateway.request(LeaseSpec(role=Role.WORKER, image=TEST_RUNNER_IMAGE, timeout_s=60),
                                   Requester.HOST)
        host.gateway.wait(lid, "READY", 10)
        with pytest.raises(LeaseRejected, match="does not allow direct ssh"):
            host.gateway.ssh_grant(lid, _KEY)
    finally:
        host.close()
    with pytest.raises(ValueError, match="requires allow_session"):
        replace(make_task(strict=False).roles[Role.ENV], direct_ssh=True)


def test_tunnel_relays_bytes_and_release_revokes(ssh_host):
    host, home, _echo = ssh_host
    sock, lid = _worker(host)
    grant = call_gate(sock, {"op": "lease.ssh_grant", "id": lid, "public_key": _KEY})
    assert grant["ok"], grant
    grant_id = grant["result"]["grant_id"]
    assert grant["result"]["user"] == getpass.getuser()
    assert f"multivac-rsi:{grant_id}" in (home / ".ssh" / "authorized_keys").read_text()
    env = _with_src_on_path(os.environ)
    proxy = subprocess.run([sys.executable, "-m", "multivac_rsi.agent_cli", "ssh-proxy", lid, grant_id],
                           input=b"ping over the gate", capture_output=True, env=env, timeout=30)
    assert proxy.returncode == 0, proxy.stderr
    assert proxy.stdout == b"PING OVER THE GATE"
    bad = subprocess.run([sys.executable, "-m", "multivac_rsi.agent_cli", "ssh-proxy", lid, "ssh-ffffffffffffffff"],
                         input=b"", capture_output=True, env=env, timeout=30)
    assert bad.returncode == 2 and b"unknown ssh grant" in bad.stderr
    assert call_gate(sock, {"op": "lease.release", "id": lid})["ok"]
    assert f"multivac-rsi:{grant_id}" not in (home / ".ssh" / "authorized_keys").read_text()
    notes = [(e.note, e.data) for e in host.ledger.of_kind(LedgerKind.SESSION_CMD)]
    assert [note for note, _ in notes] == ["ssh_grant", "ssh_connection", "ssh_revoke"]
    assert notes[1][1]["bytes_in"] == len(b"ping over the gate") and notes[1][1]["bytes_out"] == 18


def test_tunnel_through_the_worker_gate_relay(tmp_path):
    """Agent workers reach the gate through the unix relay, which forwards the first line."""
    from multivac_rsi.gate_relay import WorkerGateRelay

    home = tmp_path / "unit-home"
    home.mkdir()
    echo = EchoServer()
    host = Host.create(_task(), SshLocalBackend(tmp_path / "units", home, echo.port), tmp_path / "run")
    try:
        host.start_agent_gate(listen_tcp="tcp://127.0.0.1:0", token="relay-ssh-fixture")
        relay = WorkerGateRelay(host._agent_gate.tcp_endpoint, "relay-ssh-fixture")  # noqa: SLF001
        path = str(relay.start())
        try:
            _sock, lid = _worker(host)
            grant = call_gate(path, {"op": "lease.ssh_grant", "id": lid, "public_key": _KEY})
            assert grant["ok"], grant
            env = _with_src_on_path({**os.environ, "RSI_AGENT_GATE": path})
            env.pop("RSI_AGENT_GATE_TOKEN", None)
            proxy = subprocess.run([sys.executable, "-m", "multivac_rsi.agent_cli", "ssh-proxy", lid,
                                    grant["result"]["grant_id"]],
                                   input=b"via relay", capture_output=True, env=env, timeout=30)
            assert proxy.returncode == 0, proxy.stderr
            assert proxy.stdout == b"VIA RELAY"
        finally:
            relay.close()
    finally:
        host.close()

def test_sealed_and_host_leases_are_not_grantable_by_agent(ssh_host):
    host, _home, _echo = ssh_host
    lid = host.gateway.request(LeaseSpec(role=Role.WORKER, image=TEST_RUNNER_IMAGE, timeout_s=60), Requester.HOST)
    host.gateway.wait(lid, "READY", 10)
    refused = call_gate(host.agent_gate_path, {"op": "lease.ssh_grant", "id": lid, "public_key": _KEY})
    assert not refused["ok"] and refused["error"]["code"] == "authz"


# --------------------------------------------------------------- real sshd
@pytest.mark.skipif(not (shutil.which("ssh") and shutil.which("ssh-keygen") and os.path.exists("/usr/sbin/sshd")),
                    reason="needs OpenSSH client and server")
def test_real_sshd_session_through_the_gate(tmp_path, monkeypatch):
    home = tmp_path / "unit-home"
    (home / ".ssh").mkdir(parents=True)
    hostkey = tmp_path / "hostkey"
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(hostkey)], check=True)
    config = tmp_path / "sshd_config"

    def start(port):
        # Written per attempt, because the port lives in the config file: a port
        # that was free a moment ago can be bound by another suite before sshd
        # gets to it, and then sshd dies of EADDRINUSE.
        config.write_text("\n".join([
            f"Port {port}", "ListenAddress 127.0.0.1", f"HostKey {hostkey}", f"PidFile {tmp_path / 'sshd.pid'}",
            f"AuthorizedKeysFile {home / '.ssh' / 'authorized_keys'}", "StrictModes no",
            "PasswordAuthentication no", "KbdInteractiveAuthentication no", f"SetEnv HOME={home}", ""]))
        return subprocess.Popen(["/usr/sbin/sshd", "-D", "-e", "-f", str(config)], stderr=subprocess.PIPE)

    def listening(port):
        try:
            socket.create_connection(("127.0.0.1", port), 0.2).close()
            return True
        except OSError:
            return False

    try:
        sshd, port = spawn_listening_on_a_port_it_owns(start, listening, ready_timeout_s=5,
                                                      what="sshd")
    except AssertionError as why:
        # As before: a host where sshd cannot run is a skip, not a failure. The
        # reason now carries the ports it tried, so a port fight does not read
        # like a missing sshd.
        pytest.skip("sshd cannot run here: %s" % why)
    try:
        monkeypatch.setenv("MULTIVAC_RSI_SSH_DIR", str(tmp_path / "agent-ssh"))
        monkeypatch.setenv("PYTHONPATH", _with_src_on_path(os.environ)["PYTHONPATH"])  # ssh's ProxyCommand
        host = Host.create(_task(), SshLocalBackend(tmp_path / "units", home, port), tmp_path / "run")
        try:
            host.start_agent_gate()
            sock, lid = _worker(host)
            cfg = ssh_setup(lid)
            assert "PRIVATE KEY" not in (home / ".ssh" / "authorized_keys").read_text()
            run = subprocess.run(["ssh", "-F", str(cfg), f"rsi-{lid}", "echo hello-$((40+2)) && echo $HOME"],
                                 capture_output=True, text=True, timeout=60)
            assert run.returncode == 0, run.stderr
            assert run.stdout.splitlines() == ["hello-42", str(home)]
            payload = tmp_path / "blob.bin"
            payload.write_bytes(os.urandom(300_000))
            copy = subprocess.run(["ssh", "-F", str(cfg), f"rsi-{lid}", f"cat > {tmp_path / 'copied.bin'}"],
                                  stdin=payload.open("rb"), capture_output=True, timeout=60)
            assert copy.returncode == 0 and (tmp_path / "copied.bin").read_bytes() == payload.read_bytes()
            assert call_gate(sock, {"op": "lease.release", "id": lid})["ok"]
            revoke = [e.data for e in host.ledger.of_kind(LedgerKind.SESSION_CMD) if e.note == "ssh_revoke"][0]
            assert "echo hello-$((40+2))" in revoke["record"]
            again = subprocess.run(["ssh", "-F", str(cfg), f"rsi-{lid}", "true"], capture_output=True, timeout=60)
            assert again.returncode != 0  # no grant, no tunnel
        finally:
            host.close()
    finally:
        sshd.terminate()
        sshd.wait(10)
