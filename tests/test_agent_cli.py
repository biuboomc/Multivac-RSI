"""Agent gate + CLI roundtrip (design A): request → exec echo → release."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from rsiplat.agent_cli import main as cli_main
from rsiplat.agent_gate import AGENT_GATE_ENV, call_gate
from rsiplat.compute.backends.local import LocalProcessBackend
from rsiplat.compute.backends.mock_pjlab import MockRjobBackend
from rsiplat.host import Host
from rsiplat.targets import TargetDescriptor, TargetMode, TargetScope

from conftest import make_task


@pytest.fixture
def gated_host(tmp_path):
    task = make_task(strict=False, train_gpu=0)
    backend = LocalProcessBackend(tmp_path / "units")
    host = Host.create(task, backend, tmp_path / "run")
    sock = host.start_agent_gate()
    assert sock.exists()
    assert os.environ.get(AGENT_GATE_ENV) == str(sock)
    yield host
    host.close()


def test_gate_ping_and_request_exec_release(gated_host, tmp_path):
    sock = gated_host.agent_gate_path
    ping = call_gate(sock, {"op": "ping"})
    assert ping["ok"] is True and ping["result"]["pong"] is True

    req = call_gate(
        sock,
        {"op": "lease.request", "role": "env", "image": "local:t", "timeout_s": 60, "gpu": 0},
    )
    assert req["ok"] is True
    lid = req["result"]["id"]
    assert lid.startswith("lease-")

    st = call_gate(sock, {"op": "lease.wait", "id": lid, "until": "READY", "timeout_s": 10})
    assert st["ok"] and st["result"]["state"] in ("READY", "RUNNING")

    ex = call_gate(
        sock,
        {"op": "lease.exec", "id": lid, "argv": ["python", "-c", "print('echo-ok')"], "timeout_s": 30},
    )
    assert ex["ok"] is True
    assert ex["result"]["exit_code"] == 0
    assert "echo-ok" in ex["result"]["stdout"]
    # No secrets in response
    blob = json.dumps(ex)
    assert "sk-" not in blob
    assert "secret" not in blob.lower() or "secret" in "no"

    src = tmp_path / "payload.txt"
    src.write_text("payload-data", encoding="utf-8")
    put = call_gate(sock, {"op": "lease.put", "id": lid, "src": str(src), "dst": "/job/in.txt"})
    assert put["ok"]

    out = tmp_path / "got.txt"
    get = call_gate(sock, {"op": "lease.get", "id": lid, "src": "/job/in.txt", "out": str(out)})
    assert get["ok"]
    assert out.read_text(encoding="utf-8") == "payload-data"
    assert "sha256" in get["result"]["ref"]

    logs = call_gate(sock, {"op": "lease.logs", "id": lid})
    assert logs["ok"] and isinstance(logs["result"]["lines"], list)

    rel = call_gate(sock, {"op": "lease.release", "id": lid})
    assert rel["ok"]
    assert rel["result"]["final_state"] == "RELEASED"
    assert "lease" in rel["result"]


def test_cli_roundtrip_via_main(gated_host, tmp_path, capsys):
    # request
    rc = cli_main(["lease", "request", "--role", "env", "--image", "local:cli", "--timeout", "60", "--json"])
    assert rc == 0
    out = capsys.readouterr().out
    lid = json.loads(out)["id"]

    assert cli_main(["lease", "wait", lid, "--until", "READY", "--timeout", "10"]) == 0
    capsys.readouterr()

    rc = cli_main(["lease", "exec", lid, "--timeout", "30", "--", "python", "-c", "print('cli-echo')"])
    captured = capsys.readouterr()
    assert rc == 0
    assert "cli-echo" in captured.out

    assert cli_main(["lease", "release", lid]) == 0


def test_cli_subprocess_smoke(gated_host):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src") + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    py = sys.executable
    r = subprocess.run(
        [py, "-m", "rsiplat.agent_cli", "lease", "request", "--role", "env", "--image", "local:sub", "--json"],
        capture_output=True, text=True, env=env, timeout=30,
    )
    assert r.returncode == 0, r.stderr
    lid = json.loads(r.stdout)["id"]
    r2 = subprocess.run(
        [py, "-m", "rsiplat.agent_cli", "lease", "wait", lid, "--until", "READY", "--timeout", "10"],
        capture_output=True, text=True, env=env, timeout=30,
    )
    assert r2.returncode == 0, r2.stderr
    r3 = subprocess.run(
        [py, "-m", "rsiplat.agent_cli", "lease", "exec", lid, "--", "python", "-c", "print(1+1)"],
        capture_output=True, text=True, env=env, timeout=30,
    )
    assert r3.returncode == 0 and "2" in r3.stdout, (r3.stdout, r3.stderr)
    r4 = subprocess.run(
        [py, "-m", "rsiplat.agent_cli", "lease", "release", lid],
        capture_output=True, text=True, env=env, timeout=30,
    )
    assert r4.returncode == 0, r4.stderr


def test_heval_rejected_exit_code(gated_host, capsys):
    rc = cli_main(["lease", "request", "--role", "heval", "--image", "x", "--timeout", "10"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "LeaseRejected" in err


def test_rsi_agent_gate_injected_into_lease_env(gated_host):
    sock = gated_host.agent_gate_path
    req = call_gate(sock, {"op": "lease.request", "role": "env", "image": "local:env", "timeout_s": 60})
    lid = req["result"]["id"]
    call_gate(sock, {"op": "lease.wait", "id": lid, "until": "READY", "timeout_s": 10})
    ex = call_gate(
        sock,
        {
            "op": "lease.exec",
            "id": lid,
            "argv": ["python", "-c", "import os; print(os.environ.get('RSI_AGENT_GATE',''))"],
            "timeout_s": 30,
        },
    )
    assert ex["ok"] and str(sock) in ex["result"]["stdout"]
    call_gate(sock, {"op": "lease.release", "id": lid})


def test_describe_optional(gated_host, capsys):
    # Without compatibility registration → null
    assert cli_main(["describe"]) == 0
    out = capsys.readouterr().out.strip()
    assert out == "null"

    # Register a view
    layer = gated_host.compatibility_layer(
        targets=(TargetDescriptor(id="t1", kind="code"),),
        features=("agent.gate",),
    )
    gated_host._compatibility = layer.describe(TargetScope(TargetMode.OPEN))
    assert cli_main(["describe"]) == 0
    view = json.loads(capsys.readouterr().out)
    assert view["backend"]["name"] == "local-process"
    assert "agent.gate" in view["features"]


def test_mock_rjob_via_gate(tmp_path):
    task = make_task(strict=False, train_gpu=0)
    # mock-rjob needs WHITELIST|OPEN — dev_open uses OPEN; also may have mounts=False issues
    backend = MockRjobBackend(tmp_path / "rjob")
    host = Host.create(task, backend, tmp_path / "run")
    try:
        sock = host.start_agent_gate()
        req = call_gate(sock, {"op": "lease.request", "role": "env", "image": "mock:img", "timeout_s": 60})
        assert req["ok"], req
        lid = req["result"]["id"]
        st = call_gate(sock, {"op": "lease.wait", "id": lid, "until": "READY", "timeout_s": 15})
        assert st["ok"] and st["result"]["state"] in ("READY", "RUNNING")
        ex = call_gate(
            sock,
            {"op": "lease.exec", "id": lid, "argv": ["python", "-c", "print('mock-ok')"], "timeout_s": 30},
        )
        assert ex["ok"] and "mock-ok" in ex["result"]["stdout"]
        rel = call_gate(sock, {"op": "lease.release", "id": lid})
        assert rel["ok"]
    finally:
        host.close()



def test_request_wait_entry_connect_release(gated_host, tmp_path, capsys):
    """Primary path: request → wait (entry) → connect echo ok → release; no keys."""
    from rsiplat.agent_cli import main as cli_main
    from rsiplat.agent_gate import call_gate

    sock = gated_host.agent_gate_path
    req = call_gate(
        sock,
        {"op": "lease.request", "role": "env", "image": "local:conn", "timeout_s": 60, "gpu": 0},
    )
    assert req["ok"], req
    lid = req["result"]["id"]

    st = call_gate(sock, {"op": "lease.wait", "id": lid, "until": "READY", "timeout_s": 10})
    assert st["ok"], st
    entry = st["result"]["entry"]
    assert entry["protocol"] in ("local", "ssh")
    assert entry["host"]
    assert entry["user"]
    assert entry["lease_id"] == lid
    assert isinstance(entry["port"], int)
    blob = json.dumps(st)
    assert "BEGIN" not in blob
    assert "PRIVATE" not in blob.upper()
    assert "-----" not in blob

    conn = call_gate(
        sock,
        {"op": "lease.connect", "id": lid, "argv": ["python", "-c", "print('ok')"], "timeout_s": 30},
    )
    assert conn["ok"], conn
    assert conn["result"]["exit_code"] == 0
    assert "ok" in conn["result"]["stdout"]
    assert "entry" in conn["result"]
    blob2 = json.dumps(conn)
    assert "BEGIN" not in blob2 and "PRIVATE" not in blob2.upper()

    rc = cli_main(["connect", lid, "--quiet-entry", "--", "python", "-c", "print('cli-ok')"])
    captured = capsys.readouterr()
    assert rc == 0, (rc, captured)
    assert "cli-ok" in captured.out
    assert "BEGIN" not in captured.out and "PRIVATE" not in captured.out.upper()

    assert cli_main(["lease", "entry", lid]) == 0
    entry_out = json.loads(capsys.readouterr().out)
    assert entry_out["entry"]["lease_id"] == lid

    rel = call_gate(sock, {"op": "lease.release", "id": lid})
    assert rel["ok"]


def test_mock_rjob_connect_entry(tmp_path):
    from rsiplat.agent_gate import call_gate
    from rsiplat.compute.backends.mock_pjlab import MockRjobBackend
    from rsiplat.host import Host

    task = make_task(strict=False, train_gpu=0)
    backend = MockRjobBackend(tmp_path / "rjob")
    host = Host.create(task, backend, tmp_path / "run")
    try:
        sock = host.start_agent_gate()
        req = call_gate(
            sock, {"op": "lease.request", "role": "env", "image": "mock:img", "timeout_s": 60}
        )
        assert req["ok"], req
        lid = req["result"]["id"]
        st = call_gate(sock, {"op": "lease.wait", "id": lid, "until": "READY", "timeout_s": 15})
        assert st["ok"] and "entry" in st["result"]
        assert st["result"]["entry"]["protocol"] == "local"
        assert st["result"]["entry"]["port"] > 0
        conn = call_gate(
            sock,
            {
                "op": "lease.connect",
                "id": lid,
                "argv": ["python", "-c", "print('mock-conn')"],
                "timeout_s": 30,
            },
        )
        assert conn["ok"] and "mock-conn" in conn["result"]["stdout"]
        for p in (tmp_path / "rjob").rglob("*"):
            if p.is_file():
                name = p.name.lower()
                assert "id_rsa" not in name
                assert not name.endswith(".pem")
                if p.stat().st_size < 1_000_000:
                    data = p.read_bytes()
                    assert b"BEGIN OPENSSH PRIVATE KEY" not in data
                    assert b"BEGIN RSA PRIVATE KEY" not in data
        call_gate(sock, {"op": "lease.release", "id": lid})
    finally:
        host.close()
