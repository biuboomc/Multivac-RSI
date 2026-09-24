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
from rsiplat.agent_cpu import AGENT_RUNNER_IMAGE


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
        {"op": "lease.request", "role": "env", "image": AGENT_RUNNER_IMAGE, "timeout_s": 60, "gpu": 0},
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

    src = gated_host.workspace / "payload.txt"
    src.write_text("payload-data", encoding="utf-8")
    put = call_gate(sock, {"op": "lease.put", "id": lid, "src": str(src), "dst": "/job/in.txt"})
    assert put["ok"]

    out = gated_host.workspace / "got.txt"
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
    rc = cli_main(["lease", "request", "--role", "env", "--image", AGENT_RUNNER_IMAGE, "--timeout", "60", "--json"])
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
        [py, "-m", "rsiplat.agent_cli", "lease", "request", "--role", "env", "--image", AGENT_RUNNER_IMAGE, "--json"],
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
    req = call_gate(sock, {"op": "lease.request", "role": "env", "image": AGENT_RUNNER_IMAGE, "timeout_s": 60})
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
        req = call_gate(sock, {"op": "lease.request", "role": "env", "image": AGENT_RUNNER_IMAGE, "timeout_s": 60})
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
        {"op": "lease.request", "role": "env", "image": AGENT_RUNNER_IMAGE, "timeout_s": 60, "gpu": 0},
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

    import os as _os
    _old_wd = _os.environ.get("RSI_WORKDIR")
    _old_cwd = Path.cwd()
    _os.environ["RSI_WORKDIR"] = str(gated_host.workspace)
    _os.chdir(gated_host.workspace)
    try:
        rc = cli_main(["connect", lid, "--quiet-entry", "--", "python", "-c", "print('cli-ok')"])
        captured = capsys.readouterr()
        assert rc == 0, (rc, captured)
        assert "cli-ok" in captured.out
        assert "BEGIN" not in captured.out and "PRIVATE" not in captured.out.upper()

        last_path = Path(gated_host.workspace) / ".rsi" / "last_connect.json"
        assert last_path.is_file(), last_path
        last = json.loads(last_path.read_text(encoding="utf-8"))
        assert last.get("lease_id") == lid
        assert bool(last.get("has_argv"))
        assert last.get("ok") is True
        assert "cli-ok" in str(last.get("stdout_tail") or "") + str(last.get("stdout") or "")
        assert "BEGIN" not in json.dumps(last) and "PRIVATE" not in json.dumps(last).upper()
    finally:
        _os.chdir(_old_cwd)
        if _old_wd is None:
            _os.environ.pop("RSI_WORKDIR", None)
        else:
            _os.environ["RSI_WORKDIR"] = _old_wd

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
            sock, {"op": "lease.request", "role": "env", "image": AGENT_RUNNER_IMAGE, "timeout_s": 60}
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



def test_train_request_without_image_uses_agent_runner() -> None:
    from rsiplat.agent_cli import image_for_role
    from rsiplat.agent_cpu import AGENT_RUNNER_IMAGE
    from rsiplat.compute.backends.rjob_rlaunch import DEFAULT_RJOB_IMAGE

    assert image_for_role("train", "local:agent") == AGENT_RUNNER_IMAGE
    assert image_for_role("train", "") == AGENT_RUNNER_IMAGE
    assert "@sha256:" in AGENT_RUNNER_IMAGE
    assert "rsiplat-agent-runner" in AGENT_RUNNER_IMAGE
    assert "ROLL_0722" not in AGENT_RUNNER_IMAGE
    assert AGENT_RUNNER_IMAGE != DEFAULT_RJOB_IMAGE
    # env also rewrites local:agent → pin (gate rejects non-registry otherwise)
    assert image_for_role("env", "local:agent") == AGENT_RUNNER_IMAGE
    assert image_for_role("env", "") == AGENT_RUNNER_IMAGE
    # explicit non-default still passed through CLI; gate fail-closes wrong pins
    assert image_for_role("train", "registry.example/custom:tag") == "registry.example/custom:tag"


def test_lease_lookup_accepts_a_bare_id() -> None:
    from rsiplat.compute.gateway import lease_lookup_ids

    assert lease_lookup_ids("lease-2be3772d5cfa") == ("lease-2be3772d5cfa",)
    assert lease_lookup_ids("2be3772d5cfa") == ("2be3772d5cfa", "lease-2be3772d5cfa")


def test_train_request_without_timeout_lasts_two_hours() -> None:
    from rsiplat.agent_cli import lease_timeout_s

    assert lease_timeout_s("train", None) == 7200
    assert lease_timeout_s("train", 300) == 300
    assert lease_timeout_s("env", None) == 300


def test_agent_cannot_ops_on_host_heval_lease(gated_host):
    """AuthZ: leaked Host HEVAL lease id must not allow agent gate exec/connect/…"""
    from rsiplat.compute.lease import LeaseSpec, Role

    host_lid = gated_host.host_compute().request(
        LeaseSpec(role=Role.HEVAL, image="local:heval", timeout_s=60, gpu=0)
    )
    gated_host.host_compute().wait(host_lid, "READY", timeout_s=10)
    sock = gated_host.agent_gate_path

    for op, payload in (
        ("lease.exec", {"argv": ["python", "-c", "print(1)"], "timeout_s": 10}),
        ("lease.connect", {"argv": ["python", "-c", "print(1)"], "timeout_s": 10}),
        ("lease.put", {"src": str(gated_host.workspace / "x"), "dst": "/job/x"}),
        ("lease.get", {"src": "/job/x"}),
        ("lease.release", {}),
        ("lease.state", {}),
        ("lease.entry", {}),
    ):
        (gated_host.workspace / "x").write_text("x", encoding="utf-8")
        resp = call_gate(sock, {"op": op, "id": str(host_lid), **payload})
        assert resp["ok"] is False, (op, resp)
        err = resp.get("error") or {}
        assert err.get("type") == "LeaseRejected", (op, resp)
        assert err.get("code") == "authz", (op, resp)

    # Host path still works.
    assert gated_host.host_compute().state(host_lid).value in ("READY", "RUNNING")
    gated_host.host_compute().release(host_lid)


def test_interactive_connect_requires_allow_session(gated_host, capsys):
    """ENV (allow_session=False) rejects interactive; one-shot still works."""
    sock = gated_host.agent_gate_path
    req = call_gate(
        sock, {"op": "lease.request", "role": "env", "image": AGENT_RUNNER_IMAGE, "timeout_s": 60}
    )
    lid = req["result"]["id"]
    call_gate(sock, {"op": "lease.wait", "id": lid, "until": "READY", "timeout_s": 10})

    shell = call_gate(sock, {"op": "lease.connect", "id": lid, "mode": "shell"})
    assert shell["ok"] is False
    err = shell.get("error") or {}
    assert err.get("type") == "LeaseRejected"
    assert err.get("code") in ("policy", "authz") or "session" in (err.get("message") or "").lower()

    rc = cli_main(["connect", lid])
    err_out = capsys.readouterr().err
    assert rc in (2, 1, 64)
    assert "session" in err_out.lower() or "LeaseRejected" in err_out or "interactive" in err_out.lower()

    # One-shot still works (shortcut; does not require allow_session).
    ok = call_gate(
        sock,
        {"op": "lease.connect", "id": lid, "argv": ["python", "-c", "print('oneshot')"], "timeout_s": 30},
    )
    assert ok["ok"] and "oneshot" in ok["result"]["stdout"]
    call_gate(sock, {"op": "lease.release", "id": lid})


def test_interactive_connect_session_mediated(gated_host, monkeypatch):
    """WORKER interactive = Session/open_channel (unit-isolated), never Host bash -i."""
    import json
    import socket

    from rsiplat.agent_gate import AGENT_GATE_ENV

    sock = gated_host.agent_gate_path
    monkeypatch.setenv(AGENT_GATE_ENV, str(sock))
    req = call_gate(
        sock,
        {"op": "lease.request", "role": "worker", "image": AGENT_RUNNER_IMAGE, "timeout_s": 60, "gpu": 0},
    )
    assert req["ok"], req
    lid = req["result"]["id"]
    call_gate(sock, {"op": "lease.wait", "id": lid, "until": "READY", "timeout_s": 10})

    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(str(sock))
    s.sendall(
        json.dumps(
            {"op": "lease.connect", "id": lid, "mode": "shell", "timeout_s": 60},
            separators=(",", ":"),
        ).encode()
    )
    buf = bytearray()
    while b"\n" not in buf:
        chunk = s.recv(65536)
        assert chunk, "expected ack"
        buf.extend(chunk)
    line, _, rest = buf.partition(b"\n")
    ack = json.loads(line.decode())
    assert ack["ok"] is True, ack
    result = ack["result"]
    assert result["mode"] == "interactive"
    assert result["isolation"] == "session"
    assert "begin" not in json.dumps(result.get("entry") or {}).lower()
    leftover = bytearray(rest)

    def roundtrip(cmd: str) -> dict:
        nonlocal leftover
        s.sendall((cmd + "\n").encode())
        while b"\n" not in leftover:
            chunk = s.recv(65536)
            assert chunk
            leftover.extend(chunk)
        resp_line, _, leftover = leftover.partition(b"\n")
        return json.loads(resp_line.decode())

    body = roundtrip("python -c 'print(\"sess-ok\")'")
    assert body["ok"] is True
    assert "sess-ok" in body["stdout"]
    assert body.get("denied") is False

    # Denylist: ssh must be refused inside the session.
    denied = roundtrip("ssh evil.example.com")
    assert denied.get("denied") is True or denied.get("ok") is False
    assert "denied" in (denied.get("error") or denied.get("stderr") or "").lower()

    done = roundtrip("exit")
    assert done.get("eof") is True
    s.close()
    call_gate(sock, {"op": "lease.release", "id": lid})


def test_put_outside_sandbox_fails(gated_host, tmp_path):
    """Agent put must not read arbitrary Host paths (e.g. /etc/passwd)."""
    sock = gated_host.agent_gate_path
    req = call_gate(
        sock, {"op": "lease.request", "role": "env", "image": AGENT_RUNNER_IMAGE, "timeout_s": 60}
    )
    lid = req["result"]["id"]
    call_gate(sock, {"op": "lease.wait", "id": lid, "until": "READY", "timeout_s": 10})

    outside = tmp_path / "outside-sandbox.txt"
    # tmp_path itself is parent of run_dir but file is NOT under run_dir / workspace.
    # Place deliberately outside run_dir:
    outside = Path("/etc/hosts")
    assert outside.exists()
    put = call_gate(
        sock, {"op": "lease.put", "id": lid, "src": str(outside), "dst": "/job/stolen"}
    )
    assert put["ok"] is False
    err = put.get("error") or {}
    assert err.get("type") == "LeaseRejected"
    assert err.get("code") == "authz"

    # Workspace path still allowed.
    src = gated_host.workspace / "ok.txt"
    src.write_text("ok", encoding="utf-8")
    put_ok = call_gate(sock, {"op": "lease.put", "id": lid, "src": str(src), "dst": "/job/ok.txt"})
    assert put_ok["ok"], put_ok
    call_gate(sock, {"op": "lease.release", "id": lid})


def test_get_out_outside_sandbox_fails(gated_host, tmp_path):
    sock = gated_host.agent_gate_path
    req = call_gate(
        sock, {"op": "lease.request", "role": "env", "image": AGENT_RUNNER_IMAGE, "timeout_s": 60}
    )
    lid = req["result"]["id"]
    call_gate(sock, {"op": "lease.wait", "id": lid, "until": "READY", "timeout_s": 10})
    src = gated_host.workspace / "p.txt"
    src.write_text("p", encoding="utf-8")
    call_gate(sock, {"op": "lease.put", "id": lid, "src": str(src), "dst": "/job/p.txt"})

    bad_out = tmp_path / "not-in-run" / "out.txt"
    # Ensure parent is outside sandbox roots (tmp_path/run is sandbox; use sibling)
    bad_out = tmp_path / "sibling-out.txt"
    get = call_gate(
        sock, {"op": "lease.get", "id": lid, "src": "/job/p.txt", "out": str(bad_out)}
    )
    assert get["ok"] is False
    err = get.get("error") or {}
    assert err.get("code") == "authz"
    call_gate(sock, {"op": "lease.release", "id": lid})
