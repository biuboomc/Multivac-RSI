"""Child runs: overlays, the child control socket with layer ops, ssh to the lower layer, the child service."""
import base64
import io
import json
from multivac_rsi import eval_broker
import pathlib
import os
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from fakes import TEST_RUNNER_IMAGE

from multivac_rsi import child_runs
from multivac_rsi.agent_gate import call_gate
from multivac_rsi.budget import Budget, LedgerKind
from multivac_rsi.child_runs import (ChildControlClient, ChildControlServer, ChildLimits, ChildRunError,
                                ChildRunService, merge_overlay, project_trace_line)
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.lease import LeaseRejected, LeaseSpec, LeaseState, Requester, Role
from multivac_rsi.host import Host
from multivac_rsi.run_config import RunConfig

from conftest import make_task
from test_direct_ssh import _KEY, EchoServer, SshLocalBackend, _task
from test_run_config import setup_config, worker_settings
from test_self_iteration import _harness

#: A stand-in for ``python -m multivac_rsi.run_config CONFIG --overlay OVERLAY``.
#: AGENTS.md drives it: ``score=<x>`` sets the final metric, SLEEP waits for a
#: stop, FAIL finishes without a selected candidate, CRASH exits without a result.
FAKE_CONTROLLER = r'''
import json, os, re, signal, sys, tarfile, io, time
from pathlib import Path
args = sys.argv[1:]
assert args[:2] == ["-m", "multivac_rsi.run_config"], args
def merge(base, patch):
    if not isinstance(patch, dict):
        return patch
    out = dict(base) if isinstance(base, dict) else {}
    for key, value in patch.items():
        if value is None:
            out.pop(key, None)
        else:
            out[key] = merge(out.get(key), value)
    return out
overlay = {}
for item in json.loads(Path(args[args.index("--overlay") + 1]).read_text()):
    overlay = merge(overlay, item)
run = Path(overlay["run_dir"])
def stopped(*_):
    (run / "control").mkdir(parents=True, exist_ok=True)
    (run / "control" / "monitor_result.json").write_text(json.dumps({"ok": False, "stop": "operator"}))
    sys.exit(143)
signal.signal(signal.SIGTERM, stopped)
(run / "control").mkdir(parents=True, exist_ok=True)
(run / "seen_overlay.json").write_text(json.dumps({"overlay": overlay, "config": args[2],
                                                    "gate": [k for k in os.environ if k.startswith("RSI_AGENT_GATE")]}))
text = (Path(overlay["agent"]["harness_profile"]) / "AGENTS.md").read_text()
workspace = run / "worker"
(workspace / "data").mkdir(parents=True)
(workspace / "data" / "notes.md").write_text("child made data; key sk-abcdefghijklmnop\n")
(run / "heval").mkdir()
(run / "heval" / "gold.json").write_text("gold")
os.symlink(run / "heval" / "gold.json", workspace / "gold-link")
(run / "rsi_mount.json").write_text(json.dumps({"agent_root": str(workspace)}))
if "CRASH" in text:
    sys.exit(3)
if "SLEEP" in text:
    time.sleep(60)
    sys.exit(9)
match = re.search(r"score=([0-9.]+)", text)
score = float(match.group(1)) if match else 0.0
fail = "FAIL" in text
finalization = {"ok": not fail, "selected_attempt_id": None if fail else "a1",
                "metrics": {} if fail else {"selected": {"accuracy": score}, "pristine_model": {"accuracy": 0.25}}}
(run / "control" / "monitor_result.json").write_text(json.dumps({"ok": True, "stop": "agent_finished",
                                                                 "task_finalization": finalization, "private": 1}))
(run / "monitor_trajectory.jsonl").write_text("".join(json.dumps(e) + "\n" for e in [
    {"event": "agent_started"},
    {"event": "submit", "attempt_id": "a0", "ok": True, "aggregate": 0.1},
    {"event": "submit", "attempt_id": "a1", "ok": True, "aggregate": round(score + 0.1, 6),
     "note": "Bearer abcdefghijklmnopqrstuvwxyz"}]))
(run / "ledger.jsonl").write_text("".join(json.dumps(e) + "\n" for e in [
    {"kind": "lease", "gpu_s": 100.0, "tokens": 0, "charged": True},
    {"kind": "llm", "gpu_s": 0.0, "tokens": 500, "charged": True},
    {"kind": "llm", "gpu_s": 0.0, "tokens": 999, "charged": False}]))
events = [
    {"event": "sdk_event", "data": repr({"seq": 1, "type": "assistant/message", "data": {"message": {"content": [
        {"type": "reasoning", "text": "I will build a dataset."}, {"type": "text", "text": "Starting."},
        {"type": "tool-call", "name": "bash", "arguments": "{\"cmd\": \"ls sk-abcdefghijklmnop\"}"}]}}})},
    {"event": "sdk_event", "data": repr({"seq": 2, "type": "tool/result", "data": {"message": {"content": [
        {"content": [{"type": "text", "text": "data/"}]}]}}})},
    {"event": "sdk_event", "data": repr({"seq": 3, "type": "session/usage", "data": {}})},
    {"event": "run_turn"}]
payload = "".join(json.dumps(e) + "\n" for e in events).encode()
(run / "agent_process" / "native_trace").mkdir(parents=True)
with tarfile.open(run / "agent_process" / "native_trace" / "session_evidence.tar.gz", "w:gz") as bundle:
    info = tarfile.TarInfo("harness_events.jsonl")
    info.size = len(payload)
    bundle.addfile(info, io.BytesIO(payload))
sys.exit(0)
'''


def _fake_python(tmp_path):
    path = tmp_path / "fake-python"
    path.write_text("#!" + sys.executable + "\n" + FAKE_CONTROLLER)
    path.chmod(0o755)
    return str(path)


def _child_source(tmp_path, name="child-config"):
    root = tmp_path / name
    root.mkdir()
    path, raw = setup_config(root)
    raw["agent"].update(transport="compute_worker", worker=worker_settings(), env={"RSI_MAX_TOKENS": "32768"})
    path.write_text(json.dumps(raw))
    return path


@pytest.fixture
def parent(tmp_path):
    host = Host.create(make_task(strict=False, train_gpu=0), LocalProcessBackend(tmp_path / "units"),
                       tmp_path / "parent-run")
    yield host
    host.close()


@pytest.fixture
def recorded_parent(monkeypatch):
    """A parent pid the control server can validate and observe, and which is never this process.

    ``ChildControlServer._watch_parent`` compares ``os.getppid()`` to the pid the
    child recorded, and ``child_control`` refuses a recorded pid below 2 -- a
    child reparented to init has no parent left to lose. These tests exercise
    the control server's requests, not orphan detection, so they pin the pid
    they watch instead of reading the process tree.

    Two of them (``test_the_token_travels_on_the_wire_and_only_the_owner_process_claims``,
    ``test_only_the_owner_process_reclaims_over_the_wire``) additionally need the
    pid to be *somebody else*, so that a claim made from this process is not the
    owner's. The old fallback to ``os.getpid()`` made it this process, and those
    two then saw their claim accepted and failed -- which happens whenever
    pytest is started detached (``nohup ... & disown``), because a detached
    pytest is reparented to init and ``os.getppid()`` is 1. So hold a child of
    our own when the real parent cannot serve: its pid is real, observable and
    not ours, whichever way the suite was launched.
    """
    held = None
    pid = os.getppid()
    if pid < 2 or pid == os.getpid():
        held = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(900)"])
        pid = held.pid
    monkeypatch.setattr(os, "getppid", lambda: pid)
    yield pid
    if held is not None:
        held.terminate()
        held.wait(timeout=10)


def _service(parent, tmp_path, **kw):
    limits = kw.pop("limits", {"max_children": 4, "max_concurrent": 2, "stop_grace_s": 5})
    return ChildRunService(parent, source=_child_source(tmp_path), limits=ChildLimits.from_mapping(limits),
                           python=_fake_python(tmp_path), poll_s=0.05, **kw)


#: How long a fake controller is given to get past startup. It writes the marker
#: after installing its SIGTERM handler, so what is being waited for is a python
#: start and a few small writes -- generous even on a host running other suites.
_STARTUP_S = 30.0


def _running(service, child_id):
    """Wait until a child controller is past startup (it handles SIGTERM from then on).

    The marker appears after the controller installs its SIGTERM handler, so its
    presence proves the child can take an operator stop. Its absence proves the
    opposite, and returning anyway -- which this did until 2026-11-29 -- turns a
    slow start into a stop that kills the controller outright: no
    ``monitor_result.json``, and the caller fails several lines later on a
    result the child was never alive to write.
    """
    marker = service.get(child_id).run_dir / "rsi_mount.json"
    deadline = time.monotonic() + _STARTUP_S
    while not marker.is_file() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert marker.is_file(), (
        "child %s never got past startup within %.0fs (%s was not written), so a stop "
        "now would kill the controller rather than be handled by it, and nothing after "
        "this measures what it means to" % (child_id, _STARTUP_S, marker.name))


# ------------------------------------------------------------------ overlays
def test_merge_overlay_merges_objects_and_null_removes():
    base = {"agent": {"env": {"A": "1", "RSI_MAX_TOKENS": "32768"}, "harness": "dsh"}, "list": [1, 2]}
    assert merge_overlay(base, {"agent": {"env": {"RSI_MAX_TOKENS": 4096}}, "list": [3]}) == {
        "agent": {"env": {"A": "1", "RSI_MAX_TOKENS": 4096}, "harness": "dsh"}, "list": [3]}
    assert base["agent"]["env"]["RSI_MAX_TOKENS"] == "32768"
    assert merge_overlay(base, {"agent": {"env": {"A": None}, "harness": None}, "list": None}) == {
        "agent": {"env": {"RSI_MAX_TOKENS": "32768"}}}


def test_run_config_overlay_harness_profile_and_child_control(tmp_path):
    path = _child_source(tmp_path)
    harness = _harness(tmp_path / "h")
    folder = child_runs._socket_folder()
    try:
        control = {"child_id": "l0-abcdef", "purpose": "layer", "socket": str(folder / "c.sock"),
                   "parent_pid": os.getpid()}
        overlay = {"agent": {"harness_profile": str(harness), "env": {"RSI_MAX_TOKENS": "4096"}},
                   "run_dir": str(tmp_path / "child-run"), "child_control": control}
        config = RunConfig.load(path, overlay=overlay)
        config.check()
        assert config.harness_profile == harness.resolve()
        assert config.agent["env"]["RSI_MAX_TOKENS"] == "4096"
        assert config.child_control["ssh"] is False and config.run_dir == (tmp_path / "child-run").resolve()
        raw = config.to_dict()
        assert raw["agent"]["harness_profile"] == str(harness.resolve()) and "parent_mutable" not in raw
        assert RunConfig.load(path, overlay={**overlay, "child_control": {**control, "ssh": True}}).child_control["ssh"]
        for bad in ({"purpose": "scoring"}, {"ssh": "yes"}):
            with pytest.raises(ValueError):
                RunConfig.load(path, overlay={**overlay, "child_control": {**control, **bad}})
        (harness / "notes.txt").write_text("x")
        with pytest.raises(ValueError, match="only AGENTS.md"):
            RunConfig.load(path, overlay=overlay).check()
        (tmp_path / "local").mkdir()
        local, raw_local = setup_config(tmp_path / "local")
        raw_local["agent"]["harness_profile"] = str(_harness(tmp_path / "h2"))
        local.write_text(json.dumps(raw_local))
        with pytest.raises(ValueError, match="harness that reads a profile .* on a Compute worker"):
            RunConfig.load(local).check()
    finally:
        folder.rmdir()


# -------------------------------------------------------------------- budget
def test_child_usage_is_charged_once_and_replayed_on_resume(parent):
    budget = parent.budget
    before = budget.remaining()
    for _ in range(2):  # a replayed finish is charged once
        budget.charge_child("child:l0-abcdef", gpu_s=120.0, tokens=700, wall_s=30.0, data={"purpose": "layer"})
    after = budget.remaining()
    assert before.gpu_s - after.gpu_s == pytest.approx(120.0)
    assert before.llm_tokens - after.llm_tokens == 700
    assert len(parent.ledger.of_kind(LedgerKind.CHILD_RUN)) == 1
    resumed = Budget.resume(budget.spec, parent.ledger)
    assert resumed.remaining().gpu_s == pytest.approx(after.gpu_s)
    assert resumed.remaining().llm_tokens == after.llm_tokens
    with pytest.raises(ValueError):
        budget.charge_child("", gpu_s=1, tokens=0, wall_s=0)


# ------------------------------------------------------------------- gateway
def _lease(host):
    lid = host.gateway.request(LeaseSpec(role=Role.WORKER, image=TEST_RUNNER_IMAGE, timeout_s=120), Requester.HOST)
    host.gateway.wait(lid, "READY", 10)
    return lid


def test_parent_ssh_needs_the_control_socket_and_works_on_a_busy_lease(tmp_path):
    home = tmp_path / "unit-home"
    home.mkdir()
    host = Host.create(_task(direct_ssh=False), SshLocalBackend(tmp_path / "units", home, 1), tmp_path / "run")
    try:
        lid = _lease(host)
        with pytest.raises(LeaseRejected, match="parent ssh is not enabled"):
            host.gateway.ssh_grant(lid, _KEY, Requester.HOST, parent=True)
        with pytest.raises(LeaseRejected, match="does not allow direct ssh"):
            host.gateway.ssh_grant(lid, _KEY, Requester.HOST)
        host.gateway.parent_ssh = True
        with pytest.raises(LeaseRejected):
            host.gateway.ssh_grant(lid, _KEY, Requester.AGENT, parent=True)
        live = host.gateway._live_of(lid)
        live.rec.transition(LeaseState.RUNNING)  # as the Agent session's exec leaves it
        held, release = threading.Event(), threading.Event()

        def long_exec():  # an Agent session holds the lease lock for hours
            with live.lock:
                held.set()
                release.wait(30)
        thread = threading.Thread(target=long_exec)
        thread.start()
        held.wait(5)
        try:
            state = live.rec.state
            started = time.monotonic()
            grant = host.gateway.ssh_grant(lid, _KEY, Requester.HOST, parent=True)
            assert time.monotonic() - started < 5 and live.rec.state is state
            assert grant["grant_id"] in (home / ".ssh/authorized_keys").read_text()
            record = host.gateway.ssh_revoke(lid, grant["grant_id"], Requester.HOST)
            assert isinstance(record, str)
        finally:
            release.set()
            thread.join()
        notes = [e.data for e in host.ledger.of_kind(LedgerKind.SESSION_CMD) if e.note == "ssh_grant"]
        assert notes and notes[0]["for"] == "parent"
    finally:
        host.close()


def test_observe_unit_file_reads_byte_ranges_without_the_lease_lock(parent):
    lid = _lease(parent)
    live = parent.gateway._live_of(lid)
    parent.gateway.backend.exec(live.handle, ["sh", "-c", "mkdir -p workspace/.rsi && printf 'line1\\nline2\\n' "
                                              "> workspace/.rsi/harness_trajectory.jsonl"], {}, 30)
    with live.lock:  # still observable while another thread holds the lease
        seen = {}
        thread = threading.Thread(target=lambda: seen.update(parent.gateway.observe_unit_file(
            lid, "/workspace/.rsi/harness_trajectory.jsonl", 6, 100)))
        thread.start()
        thread.join(30)
    assert seen == {"size": 12, "data": b"line2\n"}
    assert parent.gateway.observe_unit_file(lid, "/workspace/missing", 0, 10) == {"size": -1, "data": b""}
    with pytest.raises(LeaseRejected):
        parent.gateway.observe_unit_file(lid, "/workspace/x", 0, 10, Requester.AGENT)
    for path, offset, limit in (("relative", 0, 10), ("/a/../b", 0, 10), ("/a", -1, 10), ("/a", 0, 0)):
        with pytest.raises(ValueError):
            parent.gateway.observe_unit_file(lid, path, offset, limit)


# ------------------------------------------------------------ control socket
@pytest.fixture
def socket_folder():
    folder = child_runs._socket_folder()
    yield folder
    for item in folder.iterdir():
        item.unlink()
    folder.rmdir()


def test_child_control_serves_status_and_live_trace(parent, socket_folder, recorded_parent):
    lid = _lease(parent)
    live = parent.gateway._live_of(lid)
    trace = b'{"event":"run_turn"}\n{"event":"partial'
    parent.gateway.backend.exec(live.handle, ["sh", "-c", "mkdir -p workspace/.rsi && printf '%s' \"$1\" > "
                                              "workspace/.rsi/harness_trajectory.jsonl", "x", trace.decode()], {}, 30)
    control = {"child_id": "l0-abcdef", "purpose": "layer", "socket": str(socket_folder / "c.sock"),
               "parent_pid": recorded_parent}
    server = ChildControlServer(parent, control, workdir="/workspace", poll_s=0.05).start()
    try:
        client = ChildControlClient(control["socket"])
        with pytest.raises(ChildRunError) as error:
            client.call("trace")
        assert error.value.code == "not_ready"
        (parent.run_dir / "control").mkdir(exist_ok=True)
        (parent.run_dir / "control/agent_lease_ready.json").write_text(json.dumps({"lease_id": str(lid)}))
        status = client.call("status")
        assert status["agent_lease"] == str(lid) and status["ssh"] is False
        assert [unit["role"] for unit in status["units"]] == ["worker"]
        observed = client.call("trace", offset=0, limit=1000)
        assert observed["size"] == len(trace) and base64.b64decode(observed["data"]) == trace
        with pytest.raises(ChildRunError, match="does not accept parent ssh"):
            client.call("ssh_grant", lease=str(lid), public_key=_KEY)
        with pytest.raises(ChildRunError, match="unknown child control op"):
            client.call("shell")
        assert status["layer"] is None
        with pytest.raises(ChildRunError) as unlinked:
            client.call("layer_release", round=1)
        assert unlinked.value.code == "not_configured"
        assert oct(os.stat(control["socket"]).st_mode & 0o777) == "0o600"
    finally:
        server.close()
    assert not Path(control["socket"]).exists()
    with pytest.raises(ValueError, match="private"):
        socket_folder.chmod(0o755)
        ChildControlServer(parent, control, workdir="/workspace").start()


def test_layer_control_grants_and_tunnels_to_its_units(tmp_path, socket_folder, recorded_parent):
    home = tmp_path / "unit-home"
    home.mkdir()
    echo = EchoServer()
    host = Host.create(_task(direct_ssh=False), SshLocalBackend(tmp_path / "units", home, echo.port), tmp_path / "run")
    control = {"child_id": "l0-abcdef", "purpose": "layer", "socket": str(socket_folder / "c.sock"),
               "parent_pid": recorded_parent, "ssh": True}
    server = ChildControlServer(host, control, workdir="/workspace", poll_s=0.05).start()
    try:
        lid = _lease(host)
        client = ChildControlClient(control["socket"])
        with pytest.raises(ChildRunError, match="unknown child unit"):
            client.call("ssh_grant", lease="lease-unknown", public_key=_KEY)
        grant = client.call("ssh_grant", lease=str(lid), public_key=_KEY)
        conn = client.tunnel(str(lid), grant["grant_id"])
        conn.sendall(b"hello child unit")
        conn.shutdown(socket.SHUT_WR)
        data = b""
        while chunk := conn.recv(65536):
            data += chunk
        conn.close()
        assert data == b"HELLO CHILD UNIT"
        revoked = client.call("ssh_revoke", lease=str(lid), grant_id=grant["grant_id"])
        assert revoked["revoked"] is True
        assert grant["grant_id"] not in (home / ".ssh/authorized_keys").read_text()
    finally:
        server.close()
        host.close()
    assert host.gateway.parent_ssh is False


# ------------------------------------------------------------ child service
def test_lower_layer_runs_as_its_own_controller_and_is_charged(parent, tmp_path):
    service = _service(parent, tmp_path)
    harness = _harness(tmp_path / "candidate", "score=0.62")
    before = parent.budget.remaining()
    child_id = service.start(purpose="layer", harness=harness, name="l0")
    assert child_id.startswith("l0-")
    record = service.wait(child_id, timeout_s=30)
    assert record["state"] == "completed" and record["returncode"] == 0
    assert record["result"]["task_finalization"]["metrics"]["selected"] == {"accuracy": 0.62}
    assert record["usage"] == {"gpu_s": 100.0, "tokens": 500}
    seen = json.loads((Path(record["run_dir"]) / "seen_overlay.json").read_text())
    overlay = seen["overlay"]
    assert overlay["agent"]["session_id"] == "child-" + child_id
    assert overlay["child_control"]["purpose"] == "layer" and overlay["child_control"]["ssh"] is True
    assert overlay["child_control"]["parent_pid"] == os.getpid() and seen["gate"] == []
    frozen = parent.run_dir / "children" / child_id / "harness"
    assert overlay["agent"]["harness_profile"] == str(frozen) and (frozen / "AGENTS.md").read_text() == "score=0.62"
    (harness / "AGENTS.md").write_text("changed after start")
    assert (frozen / "AGENTS.md").read_text() == "score=0.62"
    after = parent.budget.remaining()
    assert before.gpu_s - after.gpu_s == pytest.approx(100.0) and before.llm_tokens - after.llm_tokens == 500
    journal = [json.loads(line)["event"] for line in (parent.run_dir / "monitor_trajectory.jsonl").read_text().splitlines()]
    assert "child_run_started" in journal and "child_run_finished" in journal
    assert json.loads((parent.run_dir / "children" / child_id / "child.json").read_text())["state"] == "completed"
    with pytest.raises(ChildRunError, match="invalid child name"):
        service.start(purpose="layer", harness=harness, name="L0")
    with pytest.raises(ChildRunError, match="unknown child purpose"):
        service.start(purpose="scoring", harness=harness)
    service.close()


def test_author_patches_apply_in_order_before_the_platform_binding(parent, tmp_path):
    from multivac_rsi.child_runs import apply_overlays
    patches = [{"agent": {"env": {"RSI_MAX_TOKENS": "1024", "EXTRA": "1"}}}, {"agent": {"env": {"EXTRA": None}}}]
    service = _service(parent, tmp_path, patch=patches)
    child = service.start(purpose="layer", harness=_harness(tmp_path / "h", "score=0.2"))
    record = service.wait(child, 30)
    overlays = json.loads((parent.run_dir / "children" / child / "overlay.json").read_text())
    assert overlays[:2] == patches and set(overlays[2]) == {"run_dir", "child_control", "agent"}
    source = _child_source(tmp_path, "again")
    effective = apply_overlays(json.loads(source.read_text()), overlays)
    assert effective["agent"]["env"] == {"RSI_MAX_TOKENS": "1024"}
    assert RunConfig.load(source, overlay=overlays).agent["env"] == effective["agent"]["env"]
    assert record["state"] == "completed"
    service.close()
    with pytest.raises(ValueError, match="run_dir or child_control"):
        ChildRunService(parent, source=source, patch={"run_dir": "/tmp/x"})


def test_children_are_admitted_within_limits(parent, tmp_path):
    service = _service(parent, tmp_path, limits={"max_children": 3, "max_concurrent": 1, "stop_grace_s": 5})
    sleeper = _harness(tmp_path / "sleep", "SLEEP")
    bad = _harness(tmp_path / "bad")
    (bad / "run.sh").write_text("x")
    with pytest.raises(ValueError):
        service.start(purpose="layer", harness=bad)
    assert not (parent.run_dir / "children").exists() or not any((parent.run_dir / "children").iterdir())
    first = service.start(purpose="layer", harness=sleeper)
    _running(service, first)
    with pytest.raises(ChildRunError) as busy:
        service.start(purpose="layer", harness=sleeper)
    assert busy.value.code == "busy"
    service.stop(first)
    record = service.wait(first, timeout_s=30)
    assert record["state"] == "stopped" and record["result"]["stop"] == "operator"
    crashed = service.wait(service.start(purpose="layer", harness=_harness(tmp_path / "crash", "CRASH")), 30)
    assert crashed["state"] == "failed" and crashed["returncode"] == 3 and crashed["result"] == {}
    service.wait(service.start(purpose="layer", harness=_harness(tmp_path / "ok", "score=0.1")), 30)
    with pytest.raises(ChildRunError, match="child run limit"):
        service.start(purpose="layer", harness=sleeper)
    service.close()
    with pytest.raises(ChildRunError) as stopping:
        service.start(purpose="layer", harness=sleeper)
    assert stopping.value.code in {"stopping", "budget"}
    with pytest.raises(ValueError, match="unknown child limits"):
        ChildLimits.from_mapping({"max_exploration": 1})


def test_closing_the_parent_stops_running_children(parent, tmp_path):
    service = _service(parent, tmp_path)
    child = service.start(purpose="layer", harness=_harness(tmp_path / "sleep", "SLEEP"))
    _running(service, child)
    service.close()
    assert service.get(child).state == "stopped"
    assert service.get(child).process.poll() is not None


def test_budget_carving_refuses_children_the_parent_cannot_afford(parent, tmp_path):
    remaining = parent.budget.remaining()
    source = _child_source(tmp_path)
    raw = json.loads(source.read_text())
    raw["task_setup"] = {"plugin": "configured", "options": {}}  # budget overrides go to the task setup
    source.write_text(json.dumps(raw))
    service = ChildRunService(parent, source=source, budget={"gpu_s": remaining.gpu_s * 1.5},
                              limits=ChildLimits(stop_grace_s=5), python=_fake_python(tmp_path), poll_s=0.05)
    with pytest.raises(ChildRunError, match="GPU budget"):
        service.start(purpose="layer", harness=_harness(tmp_path / "h", "SLEEP"))
    service.close()


# ------------------------------------------------------------- parent views
def test_trace_projection_keeps_reasoning_and_tools_and_redacts():
    line = json.dumps({"event": "sdk_event", "data": repr({"seq": 4, "type": "assistant/message", "data": {"message": {
        "content": [{"type": "reasoning", "text": "x" * 50}, {"type": "tool-call", "name": "bash",
                                                                 "arguments": "Bearer abcdefghijklmnop"}]}}})})
    event = project_trace_line(line, max_chars=10)
    assert event["reasoning"].startswith("x" * 10) and "40 more chars" in event["reasoning"]
    assert event["tool_calls"] == [{"name": "bash", "arguments": "[REDACTED]"}]
    assert project_trace_line("not json") is None
    assert project_trace_line(json.dumps({"event": "sdk_event", "data": "__import__('os')"})) is None


# ------------------------------------------------------------ gate and CLI
class _EchoLayerAction:
    def __init__(self):
        self.calls, self.closed = [], False

    def describe(self):
        return {"operations": []}

    def check_round_start(self, op):
        if op == "train.submit":
            from multivac_rsi.layer_link import LayerError
            raise LayerError("review pending", "layer_review")

    def call(self, op, payload):
        self.calls.append((op, payload))
        if op == "fail":
            raise ChildRunError("refused here", "policy")
        if op == "boom":
            raise RuntimeError("private diagnostics sk-abcdefghijklmnop")
        return {"op": op}

    def close(self):
        self.closed = True

    def open_ssh_tunnel(self, payload):
        left, right = socket.socketpair()

        def echo():
            with right:
                while data := right.recv(65536):
                    right.sendall(data.upper())
        threading.Thread(target=echo, daemon=True).start()
        return left


def test_gate_routes_layer_ops_for_the_agent_only(parent):
    action = _EchoLayerAction()
    parent.bind_layer_action(action)
    sock = parent.start_agent_gate()
    assert call_gate(sock, {"op": "layer.status"}) == {"ok": True, "result": {"op": "status"}}
    refused = call_gate(sock, {"op": "layer.fail"})
    assert not refused["ok"] and refused["error"]["code"] == "policy"
    hidden = call_gate(sock, {"op": "layer.boom"})
    assert not hidden["ok"] and "sk-" not in json.dumps(hidden)
    held = call_gate(sock, {"op": "train.submit", "path": "x", "request_id": "r1"})
    assert not held["ok"] and held["error"]["code"] == "layer_review"
    assert not parent._agent_gate._handler.host_handle({"op": "layer.status"})["ok"]
    with pytest.raises(ValueError):
        parent.bind_layer_action(_EchoLayerAction())
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    conn.connect(str(sock))
    conn.sendall((json.dumps({"op": "layer.ssh_tunnel", "lease": "l", "grant_id": "g"}) + "\n").encode())
    reader = conn.makefile("rb")
    assert json.loads(reader.readline())["ok"]
    conn.sendall(b"through the parent gate")
    conn.shutdown(socket.SHUT_WR)
    assert reader.read() == b"THROUGH THE PARENT GATE"
    conn.close()
    parent.close()
    assert action.closed


def test_layer_cli_builds_requests(monkeypatch, capsys):
    from multivac_rsi import agent_cli
    sent = []
    monkeypatch.setattr(agent_cli, "_call", lambda op, payload=None, timeout_s=120.0: sent.append((op, payload))
                        or {"ok": True, "result": {}})
    assert agent_cli.main(["layer", "commit", "-m", "tighten the data checks"]) == 0
    assert agent_cli.main(["layer", "revert", "v002", "-m", "v003 hurt round 4"]) == 0
    assert agent_cli.main(["layer", "trace", "--offset", "10", "--raw-lines"]) == 0
    assert agent_cli.main(["layer", "read", "data/notes.md", "--layer", "0"]) == 0
    assert agent_cli.main(["layer", "history"]) == 0
    assert sent == [("layer.commit", {"message": "tighten the data checks"}),
                    ("layer.revert", {"message": "v003 hurt round 4", "version": "v002"}),
                    ("layer.trace", {"offset": 10, "limit": 262144, "max_chars": 2000, "raw": True}),
                    ("layer.read", {"layer": 0, "path": "data/notes.md", "offset": 0, "limit": 65536}),
                    ("layer.history", {})]
    assert agent_cli.main(["layer", "pass"]) != 0


def test_closing_the_parent_waits_for_a_child_past_its_agent_session(parent, tmp_path):
    """A child in its own finalization is waited for; one still working is stopped.

    ``ac001-val-ai4ai-double-20261105a`` lost 10.3 GPU-hours this way: the
    parent's transport died, ``close()`` signalled the lower run, and the
    candidate its Agent had already selected never reached the held-out
    evaluation.
    """
    limits = {"max_children": 4, "max_concurrent": 2, "stop_grace_s": 5, "finalize_grace_s": 3}
    service = _service(parent, tmp_path, limits=limits)
    working = service.start(purpose="layer", harness=_harness(tmp_path / "working", "SLEEP"))
    _running(service, working)
    started = time.time()
    service.close()
    assert time.time() - started < 3, "a child still working is not waited for"
    assert service.get(working).state == "stopped"

    second = tmp_path / "second"
    second.mkdir()
    later = _service(parent, second, limits=limits)
    child = later.start(purpose="layer", harness=_harness(second / "finalizing", "SLEEP"))
    _running(later, child)
    report = later.get(child).run_dir / "agent_process" / "report.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps({"ok": True, "stop": "selected", "returncode": 0}), encoding="utf-8")
    started = time.time()
    later.close()
    assert time.time() - started >= 3, "a child past its Agent session was signalled anyway"
    journal = [json.loads(line) for line
               in (parent.run_dir / "monitor_trajectory.jsonl").read_text().splitlines()]
    awaited = [row for row in journal if row["event"] == "child_run_finalization_awaited"]
    assert [row["child_id"] for row in awaited] == [child] and awaited[0]["grace_s"] == 3


def test_a_child_with_nothing_to_finalize_is_not_waited_for(parent, tmp_path):
    """Past its Agent session, but its report says it produced nothing.

    ``report.json`` is written when the session fails too, so presence alone
    bought the whole grace for a child that had no candidate to evaluate.
    Measured on ``pkasmoke07-20261126zb``: ``completed_attempts: 0`` held one
    accelerator for the full 1800 s while the service generated another 940 s
    for a session that had ended half an hour earlier.
    """
    # The grace is wide and the bound on elapsed time is narrow, deliberately.
    # This clause is the only one here that asserts an *upper* bound on wall
    # clock, and this host runs several suites at once; with a grace of 3 s the
    # margin was 0 s, and a loaded machine would have reddened it for a reason
    # that has nothing to do with the predicate. 30 s of grace against a 5 s
    # bound says the same thing with 25 s of room. The inverse clause below
    # keeps a 3 s grace because a *lower* bound only gets more true under load.
    limits = {"max_children": 4, "max_concurrent": 2, "stop_grace_s": 5, "finalize_grace_s": 30}
    service = _service(parent, tmp_path, limits=limits)
    child = service.start(purpose="layer", harness=_harness(tmp_path / "nothing", "SLEEP"))
    _running(service, child)
    report = service.get(child).run_dir / "agent_process" / "report.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps({"ok": False, "stop": "turn_error", "turns": 1,
                                  "completed_attempts": 0}), encoding="utf-8")
    started = time.time()
    service.close()
    elapsed = time.time() - started
    journal = [json.loads(line) for line
               in (parent.run_dir / "monitor_trajectory.jsonl").read_text().splitlines()]
    awaited = [row for row in journal if row["event"] == "child_run_finalization_awaited"]
    assert awaited == [], "a child with nothing to score must not buy the grace: %r" % (awaited,)
    # The decision is recorded, because "it was not waited for" is the fact a
    # reader needs when the number they are checking is a card-hour.
    skipped = [row for row in journal if row["event"] == "child_run_finalization_not_awaited"]
    assert [row["child_id"] for row in skipped] == [child]
    assert skipped[0]["completed_attempts"] == 0 and skipped[0]["stop"] == "turn_error"
    assert skipped[0]["ok"] is False and skipped[0]["grace_s"] == 30
    # The journal says what was decided; this says the grace was really not
    # spent. Both, because an implementation could skip the line and still wait.
    assert elapsed < 5, "the grace was consumed anyway: %.2f s of 30" % elapsed


def test_a_child_that_completed_an_attempt_still_gets_the_whole_grace(parent, tmp_path):
    """The inverse, so the fix cannot be satisfied by never waiting.

    One completed attempt means there is a candidate that can be under
    held-out evaluation right now -- which is the work the grace exists to
    protect -- and ``ok`` being false does not take that away.
    """
    limits = {"max_children": 4, "max_concurrent": 2, "stop_grace_s": 5, "finalize_grace_s": 3}
    service = _service(parent, tmp_path, limits=limits)
    child = service.start(purpose="layer", harness=_harness(tmp_path / "scoring", "SLEEP"))
    _running(service, child)
    report = service.get(child).run_dir / "agent_process" / "report.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps({"ok": False, "stop": "turn_error", "turns": 7,
                                  "completed_attempts": 1}), encoding="utf-8")
    started = time.time()
    service.close()
    assert time.time() - started >= 3, "a child that may be scoring was signalled anyway"
    journal = [json.loads(line) for line
               in (parent.run_dir / "monitor_trajectory.jsonl").read_text().splitlines()]
    assert [row["child_id"] for row in journal
            if row["event"] == "child_run_finalization_awaited"] == [child]
    assert [row for row in journal
            if row["event"] == "child_run_finalization_not_awaited"] == []


def test_only_the_attempt_count_decides_not_whether_the_session_said_ok(parent, tmp_path):
    """One condition, so ``ok: true`` with no attempts has one behaviour.

    ``ok`` says how the session ended; it does not say whether a candidate
    exists to be measured. A session that ended cleanly having completed
    nothing has nothing to finalize, and a session that completed an attempt
    and then failed may be scoring that candidate right now -- which is why
    the count decides alone and this clause pins the corner the two readings
    disagree about.
    """
    # Wide grace, narrow bound, for the reason given on the clause above: an
    # upper bound on wall clock measured on a host that runs several suites at
    # once needs margin, and 3 s of grace against a 3 s bound had none.
    limits = {"max_children": 4, "max_concurrent": 2, "stop_grace_s": 5, "finalize_grace_s": 30}
    service = _service(parent, tmp_path, limits=limits)
    child = service.start(purpose="layer", harness=_harness(tmp_path / "okzero", "SLEEP"))
    _running(service, child)
    report = service.get(child).run_dir / "agent_process" / "report.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps({"ok": True, "stop": "selected", "returncode": 0,
                                  "completed_attempts": 0}), encoding="utf-8")
    started = time.time()
    service.close()
    elapsed = time.time() - started
    journal = [json.loads(line) for line
               in (parent.run_dir / "monitor_trajectory.jsonl").read_text().splitlines()]
    skipped = [row for row in journal if row["event"] == "child_run_finalization_not_awaited"]
    assert [row["child_id"] for row in skipped] == [child], (
        'ok: true with no attempts must take the same path as ok: false with none')
    assert skipped[0]["ok"] is True and skipped[0]["completed_attempts"] == 0
    assert [row for row in journal if row["event"] == "child_run_finalization_awaited"] == []
    assert elapsed < 5, "the grace was consumed anyway: %.2f s of 30" % elapsed


def test_the_field_the_grace_reads_is_the_brokers_own_attempt_count():
    """The dependency, pinned where it can fire rather than remembered.

    ``close()`` decides whether to wait by reading ``completed_attempts`` out
    of a child's report. That number is the broker's ``len(self._history)``,
    and an attempt earns its place in that history by being accepted with a
    validated receipt -- so zero of them means no candidate exists for the
    final protocol to designate. If the broker ever starts counting something
    else under that name, this says which reader breaks.
    """
    broker = pathlib.Path(eval_broker.__file__).read_text(encoding="utf-8")
    # Count whole lines, not substrings, and keep apart the one site that
    # reports a different quantity: ``len(self._history) + reserved`` counts
    # attempts that are only reserved, which is NOT what "nothing to finalize"
    # may rest on. A substring count conflates them, and the first version of
    # this guard did -- two sites of the wrong kind would have satisfied it.
    lines = [line for line in broker.splitlines()
             if 'completed_attempts=len(self._history)' in line]
    exact = [line for line in lines if '+ reserved' not in line]
    assert len(exact) == 4 and len(lines) == len(exact) + 1, (
        'the broker must still report completed_attempts as the length of its own history;'
        ' child_runs.close() reads that field to decide whether a child has anything to'
        ' finalize. Found %d sites of which %d plain -- re-read them, and check whether the'
        ' one that adds ``reserved`` is now the one that writes the report.'
        % (len(lines), len(exact)))
    reader = pathlib.Path(child_runs.__file__).read_text(encoding="utf-8")
    assert 'report.get("completed_attempts")' in reader, (
        'child_runs must read the same field name the broker writes')
    # And the meaning: a place in the history is what an accepted attempt
    # earns, which is the step that makes "zero" mean "nothing to designate".
    assert 'a place in ``_history`` so it is counted' in broker, (
        'the comment that states how an attempt enters the history has moved;'
        ' re-read it before trusting completed_attempts == 0 to mean "nothing to finalize"')


@pytest.mark.parametrize('value,waits', [(False, True), (True, True), ('0', True),
                                        (0.0, True), (-1, False), (0, False)])
def test_only_an_integer_count_can_say_there_is_nothing_to_finalize(parent, tmp_path, value, waits):
    """Which values are a count, and which are merely falsy.

    ``bool`` is a subclass of ``int``, so ``completed_attempts: false`` passed
    ``isinstance(attempts, int)`` and ``False <= 0`` and was read as "nothing
    to finalize" -- a decision to abandon a child's finalization taken on a
    value that is not a count. Everything that is not a plain integer waits,
    which is the same rule an unreadable report already gets: not evidence
    that nothing is being finalized. A negative integer is a count, a wrong
    one, and nothing is being finalized at a negative attempt either.

    The grace here is short and nothing asserts the clock: what is measured is
    which branch was taken, and the two clauses above already pin the relation
    between the branch and the time it costs.
    """
    limits = {"max_children": 4, "max_concurrent": 2, "stop_grace_s": 5, "finalize_grace_s": 1}
    service = _service(parent, tmp_path, limits=limits)
    child = service.start(purpose="layer",
                          harness=_harness(tmp_path / ('shape-%s' % type(value).__name__), "SLEEP"))
    _running(service, child)
    report = service.get(child).run_dir / "agent_process" / "report.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps({"ok": False, "stop": "turn_error",
                                  "completed_attempts": value}), encoding="utf-8")
    service.close()
    journal = [json.loads(line) for line
               in (parent.run_dir / "monitor_trajectory.jsonl").read_text().splitlines()]
    awaited = [row["child_id"] for row in journal
               if row["event"] == "child_run_finalization_awaited"]
    skipped = [row["child_id"] for row in journal
               if row["event"] == "child_run_finalization_not_awaited"]
    if waits:
        assert awaited == [child] and skipped == [], (
            '%r is not a count, so it cannot be the reason a finalization is abandoned'
            % (value,), journal)
    else:
        assert skipped == [child] and awaited == [], (
            '%r is a count of no completed attempts' % (value,), journal)


def test_an_empty_history_designates_nothing_and_records_that(parent, tmp_path):
    """The other end of the same dependency, as behaviour and not as text.

    ``close()`` reads ``completed_attempts`` to decide whether a child may
    still be finalizing something. What makes zero mean "nothing to finalize"
    is this end: a broker whose history is empty has no best scored attempt,
    and the designation records that it skipped instead of designating
    something unmeasured. The text guard above pins the field's name; this
    pins what the number means, which is the part that would make the grace
    wrong if it changed.

    Driven through a real broker with nothing in it, not a stand-in. This
    clause first used a class that supplied ``_history`` and borrowed the one
    method, which is exactly as much as the method read *at the time* -- so
    when ``best_scored_attempt`` was rewritten to go through
    ``scored_attempts()``, the stand-in kept satisfying the old shape on this
    branch and the clause only failed once the two branches were stacked, as a
    green-plus-green-is-red. A real ``EvalBroker`` cannot drift from the class
    under test: whatever that method comes to depend on, the object has it.
    """
    from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
    from multivac_rsi.eval_broker import EvalBroker
    from multivac_rsi.iteration_stop import IterationStop
    from multivac_rsi.monitor import Monitor

    from fakes import IdleEvaluationBackend

    broker = EvalBroker(profile=None, workroot=tmp_path, monitor=Monitor(),
                        evaluation_backend=IdleEvaluationBackend(), iteration_stop=IterationStop())
    assert broker._history == [], 'a broker that has run nothing is the empty-history case'
    assert broker.best_scored_attempt() is None
    # A real ``ConfiguredTaskSetup`` too, built the way the designation path's
    # own tests build one (``tests/test_final_selection_rule.py``): the class
    # itself, carrying the fields designation reads, with no method borrowed
    # from it. A ``SimpleNamespace`` stood here and failed exactly as the
    # broker stand-in did -- once designation went through
    # ``self._final_candidate()`` the namespace had no such attribute, and
    # again only once the branches were stacked.
    setup = ConfiguredTaskSetup.__new__(ConfiguredTaskSetup)
    setup.broker = broker
    setup.final_config = {"plugin": "final"}
    setup.plugin = SimpleNamespace(selection_free=False)
    setup.context = None
    setup.overrides = {}
    designated = setup._designate_best_scored(
        parent, events="child_run_final", trigger="close", agent_stop=None)
    assert designated is None
    journal = [json.loads(line) for line
               in (parent.run_dir / "monitor_trajectory.jsonl").read_text().splitlines()]
    skipped = [row for row in journal if row["event"] == "child_run_final_skipped"]
    assert [row["reason"] for row in skipped] == ["no scored attempt"], journal


def test_a_report_that_cannot_be_read_is_waited_for(parent, tmp_path):
    """Unreadable is not the same as empty.

    A truncated or half-written report is not evidence that nothing is being
    finalized, and the cost of guessing wrong in that direction is discarded
    work that was already paid for.
    """
    limits = {"max_children": 4, "max_concurrent": 2, "stop_grace_s": 5, "finalize_grace_s": 3}
    service = _service(parent, tmp_path, limits=limits)
    child = service.start(purpose="layer", harness=_harness(tmp_path / "halfwritten", "SLEEP"))
    _running(service, child)
    report = service.get(child).run_dir / "agent_process" / "report.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text('{"ok": false, "completed_attempts": 0', encoding="utf-8")
    started = time.time()
    service.close()
    assert time.time() - started >= 3, "an unreadable report must not shorten the grace"


def test_an_unknown_child_limit_is_still_refused_with_the_new_one():
    with pytest.raises(ValueError, match="must be positive"):
        ChildLimits.from_mapping({"finalize_grace_s": 0})
    assert ChildLimits.from_mapping({"finalize_grace_s": 60}).finalize_grace_s == 60


# ------------------------------------------------- the parent's deadline
def _configured_source(tmp_path, name, *, training=False):
    source = _child_source(tmp_path, name)
    raw = json.loads(source.read_text())
    raw['task_setup'] = {'plugin': 'configured', 'options': {}}  # budget overrides go to the task setup
    if training:
        # What marks a run that produces weight sets of its own. The fields are
        # the ones every weights config carries (examples/run_configs/
        # self_osworld_weights_27b.json); nothing here reads them.
        raw['training'] = {'model': 'base', 'adapter_config': {'adapter': 'trl'}, 'data_roots': ['data']}
    source.write_text(json.dumps(raw))
    return source


def _bound_service(parent, tmp_path, name, budget=None, *, training=False):
    service = ChildRunService(parent, source=_configured_source(tmp_path, name, training=training),
                              budget=budget,
                              limits=ChildLimits(stop_grace_s=5), python=_fake_python(tmp_path), poll_s=0.05)
    # Only the overlay is under test; the bare test package has no configured evaluation to check.
    service._RunConfig = SimpleNamespace(load=lambda source, overlay=None: SimpleNamespace(check=lambda: None))
    return service


def test_a_child_inherits_the_parents_deadline_minus_a_finalization_reserve(parent, tmp_path):
    '''A deadline set on the top run (an outside caller's) must bound every layer under it.'''
    service = _bound_service(parent, tmp_path, 'bounded')
    left = parent.budget.remaining().wall_s
    child = service.start(purpose='layer', harness=_harness(tmp_path / 'h', 'score=0.3'))
    service.wait(child, 30)
    overlay = json.loads((parent.run_dir / 'children' / child / 'overlay.json').read_text())[-1]
    wall = overlay['task_setup']['options']['overrides']['budget']['wall_s']
    # 600 s left: the reserve is capped at a quarter of it, so the child gets about 450.
    assert left - left / 4 - 5 <= wall <= left - left / 4
    events = [json.loads(line) for line in (parent.run_dir / 'monitor_trajectory.jsonl').read_text().splitlines()]
    assert [e['wall_s'] for e in events if e['event'] == 'child_run_started'] == [wall]
    service.close()


def test_a_child_already_inside_the_deadline_keeps_its_own_wall(parent, tmp_path):
    service = _bound_service(parent, tmp_path, 'inside', budget={'wall_s': 100})
    child = service.start(purpose='layer', harness=_harness(tmp_path / 'h', 'score=0.3'))
    service.wait(child, 30)
    overlay = json.loads((parent.run_dir / 'children' / child / 'overlay.json').read_text())[-1]
    assert overlay['task_setup']['options']['overrides']['budget'] == {'wall_s': 100}
    service.close()


def test_no_child_starts_once_only_the_finalization_reserve_is_left(parent, tmp_path, monkeypatch):
    service = _bound_service(parent, tmp_path, 'late')
    monkeypatch.setattr(parent.budget, 'remaining',
                        lambda: SimpleNamespace(wall_s=1.0, gpu_s=1e9, llm_tokens=None, leases=10))
    with pytest.raises(ChildRunError, match='finalization') as refused:
        service.start(purpose='layer', harness=_harness(tmp_path / 'h', 'score=0.3'))
    assert refused.value.code == 'budget'
    service.close()


def _adapter_set(directory):
    """One weight product, the shape a training round leaves behind."""
    directory.mkdir(parents=True)
    (directory / "adapter_model.safetensors").write_bytes(b"w" * 2048)
    (directory / "adapter_config.json").write_text('{"r": 8}', encoding="utf-8")


def test_a_child_gets_what_is_left_of_the_parents_weight_set_ceiling(parent, tmp_path):
    """Counted over the parent's subtree: that is where a layered run's weights live.

    This child does not train, so one set -- the base it serves from -- is all
    it needs, and any positive bound is given to it.
    """
    service = _bound_service(parent, tmp_path, 'weights')
    ceiling = parent.budget.spec.max_concurrent_weight_sets
    assert ceiling == 3
    # Nothing held yet: the child's own default already is the ceiling, so the
    # overlay stays exactly as it was before this bound existed.
    assert 'max_concurrent_weight_sets' not in service._bounded_budget()
    _adapter_set(parent.run_dir / 'artifacts/art-000000000001/output')
    assert service._bounded_budget()['max_concurrent_weight_sets'] == 2
    _adapter_set(parent.run_dir / 'children/l001-aaaaaa/run/artifacts/art-000000000002/output')
    # The child's own products count against the parent as well.
    assert service._bounded_budget()['max_concurrent_weight_sets'] == 1
    service.close()


def test_no_child_starts_once_the_parent_holds_its_whole_weight_ceiling(parent, tmp_path):
    service = _bound_service(parent, tmp_path, 'full')
    for index in range(3):
        _adapter_set(parent.run_dir / ('artifacts/art-00000000000%d/output' % index))
    with pytest.raises(ChildRunError, match='weight budget') as refused:
        service._bounded_budget()
    assert refused.value.code == 'budget'
    service.close()


def test_a_child_that_asks_for_less_keeps_its_own_weight_ceiling(parent, tmp_path):
    service = _bound_service(parent, tmp_path, 'modest',
                             budget={'max_concurrent_weight_sets': 1})
    _adapter_set(parent.run_dir / 'artifacts/art-00000000000a/output')
    # The parent would allow 2; the child asked for 1 and keeps it.
    assert service._bounded_budget()['max_concurrent_weight_sets'] == 1
    service.close()


def _weights_parent(tmp_path, folder, ceiling):
    """A parent run whose weight ceiling is ``ceiling``."""
    from multivac_rsi.spec import BudgetSpec
    task = make_task(strict=False, train_gpu=0,
                     budget=BudgetSpec(wall_s=600, gpu_s=10_000, llm_tokens=100_000, lease_count=100,
                                       max_concurrent_leases=4, max_concurrent_weight_sets=ceiling))
    return Host.create(task, LocalProcessBackend(tmp_path / (folder + '-units')), tmp_path / folder)


def _thirty_rounds(child_dir, bound, *, improving=True):
    """Thirty training rounds through the child's own guard, as a run does them.

    The shape is the measured one: the base the child adopted, one adapter per
    round, and the Broker's frozen copy hard-linked to it. Returns what the
    guard saw and what the whole tree held at each round.
    """
    from multivac_rsi.storage import StorageGuard
    from test_weight_set_budget import Journal, _base, _broker, _link_into, _round
    from multivac_rsi import weight_sets
    _base(child_dir / 'artifacts/art-basebasebase/models--Fixture--Tiny', size=8192)
    journal = Journal()
    guard = StorageGuard(child_dir, {}, journal, weight_sets=bound)
    scores, rounds, own = {}, [], []
    for index in range(1, 31):
        guard.check('train.submit')
        artifact = _round(child_dir, index, score=0.0, created=1000.0 + index)
        attempt = 'eval-%d' % index
        scores[attempt] = (0.1 * index) if improving else (1.0 - 0.02 * index)
        _link_into(child_dir / ('artifacts/%s/output' % artifact),
                   child_dir / ('heval/frozen_candidates/%s/output' % attempt))
        _broker(child_dir, scores=dict(scores))
        rounds.append(index)
        own.append(weight_sets.census(child_dir).count)
    evicted = [row for row in journal.rows if row['event'] == 'weight_set_evicted']
    return rounds, own, evicted


def test_a_training_child_runs_round_after_round_within_the_bound_it_was_carved(parent, tmp_path):
    """The two-layer weights shape: the upper layer holds nothing, the lower trains.

    #5's shape. The parent carves its ceiling once, at the child's start; the
    child's own guard enforces the carve for the whole run; and the number the
    user set bounds the **whole tree** at every round, which is what "how many
    weight sets are on disk at once" has to mean when the weights all live one
    layer down.
    """
    from multivac_rsi import weight_sets
    ceiling = parent.budget.spec.max_concurrent_weight_sets
    assert ceiling == 3
    service = _bound_service(parent, tmp_path, 'rounds', training=True)
    child_dir = parent.run_dir / 'children/l001-abcdef/run'
    child_dir.mkdir(parents=True)
    carved = service._bounded_budget(child_dir)
    bound = carved.get('max_concurrent_weight_sets', ceiling)
    assert bound == weight_sets.WEIGHT_WORKING_SET == 3
    rounds, own, evicted = _thirty_rounds(child_dir, bound)
    assert rounds == list(range(1, 31)) and max(own) <= bound and len(evicted) == 28
    # The parent's census is the tree's, and the tree never passes the ceiling.
    assert weight_sets.census(parent.run_dir).count <= ceiling
    service.close()


def test_a_training_child_the_ceiling_cannot_fit_is_refused_before_it_starts(parent, tmp_path):
    """Measured before this: it was handed one set and refused at round one.

    A bound of one is a wall for a run that trains -- its own adopted base
    fills it and the base is never given up -- so the run was started, spent
    hours reaching its first ``train.submit``, and was refused there for a
    resource limit. The refusal belongs at the start, with the number the
    configuration has to declare.
    """
    service = _bound_service(parent, tmp_path, 'nofit', training=True)
    _adapter_set(parent.run_dir / 'artifacts/art-000000000001/output')
    child_dir = parent.run_dir / 'children/l001-abcdef/run'
    with pytest.raises(ChildRunError, match='weight budget') as refused:
        service._bounded_budget(child_dir)
    assert refused.value.code == 'budget'
    message = str(refused.value)
    assert 'needs 3 on disk at once' in message and 'max_concurrent_weight_sets 4' in message
    service.close()


def test_a_run_that_declares_the_room_gives_its_lower_run_a_working_set(parent, tmp_path):
    """The same shape at a ceiling of four: the parent's own set and the child's three."""
    from multivac_rsi import weight_sets
    host = _weights_parent(tmp_path, 'declared-run', 4)
    try:
        service = _bound_service(host, tmp_path, 'declared', training=True)
        _adapter_set(host.run_dir / 'artifacts/art-000000000001/output')
        child_dir = host.run_dir / 'children/l001-abcdef/run'
        child_dir.mkdir(parents=True)
        bound = service._bounded_budget(child_dir)['max_concurrent_weight_sets']
        assert bound == 3
        rounds, own, evicted = _thirty_rounds(child_dir, bound, improving=False)
        assert rounds == list(range(1, 31)) and max(own) <= 3 and len(evicted) == 28
        assert weight_sets.census(host.run_dir).count == 4
        service.close()
    finally:
        host.close()


def test_a_child_started_again_is_not_charged_for_what_is_already_its_own(parent, tmp_path):
    """A set inside this child's directory is the child's to give up, not a charge.

    Counting it against the carve hands the child a bound smaller than its own
    disk: a child resumed over two of its own sets at a ceiling of three would
    be given one, below what it already holds, and its guard would then refuse
    every submission with nothing it is allowed to remove.
    """
    # Not a training child: the floor a training child needs is the next test's
    # subject, and what this one measures is which sets are charged to it.
    service = _bound_service(parent, tmp_path, 'again')
    child_dir = parent.run_dir / 'children/l001-abcdef/run'
    _adapter_set(child_dir / 'artifacts/art-00000000000a/output')
    _adapter_set(child_dir / 'artifacts/art-00000000000b/output')
    # Three on disk in the parent's subtree, two of them this child's own.
    _adapter_set(parent.run_dir / 'children/l002-bbbbbb/run/artifacts/art-00000000000c/output')
    from multivac_rsi import weight_sets
    assert weight_sets.census(parent.run_dir).count == 3
    assert service._bounded_weight_sets({}, child_dir) == {'max_concurrent_weight_sets': 2}
    # Without the child's own directory it is charged for all three and refused.
    # (Three of three held, so there is nothing left for even one set.)
    with pytest.raises(ChildRunError, match='weight budget'):
        service._bounded_weight_sets({}, None)
    service.close()


def test_a_set_the_object_store_links_on_both_sides_is_charged_once(parent, tmp_path):
    """One inode is one set, whichever run's directory reaches it.

    The object store hard-links a payload into whichever run asks for it, so a
    parent and its child routinely reach one set. Charging it to the parent
    unless *every* path lay inside the child refused a training child at its
    start -- it was handed two of three -- while the disk held one set in all.
    """
    import os
    from multivac_rsi import weight_sets
    service = _bound_service(parent, tmp_path, 'shared', training=True)
    child_dir = parent.run_dir / 'children/l001-abcdef/run'
    _adapter_set(child_dir / 'artifacts/art-00000000000a/output')
    beside = parent.run_dir / 'heval/candidate_artifacts/art-00000000000a/output'
    beside.mkdir(parents=True)
    for item in sorted((child_dir / 'artifacts/art-00000000000a/output').iterdir()):
        os.link(item, beside / item.name)
    census = weight_sets.census(parent.run_dir)
    assert census.count == 1 and len(census.sets[0].paths) == 2
    # Nothing but the child's own set is on disk, so the child keeps the ceiling.
    assert service._bounded_weight_sets({}, child_dir) == {}
    service.close()


def test_the_deadline_reserve_is_never_more_than_a_quarter_of_what_is_left(parent, tmp_path, monkeypatch):
    service = _bound_service(parent, tmp_path, 'big')
    monkeypatch.setattr(parent.budget, 'remaining',
                        lambda: SimpleNamespace(wall_s=7200.0, gpu_s=1e9, llm_tokens=None, leases=10))
    assert service._bounded_budget() == {'wall_s': 7200 - 1800}
    from multivac_rsi.spec import FINALIZATION_RESERVE_S
    assert ChildLimits().deadline_reserve_s == FINALIZATION_RESERVE_S
    monkeypatch.setattr(parent.budget, 'remaining',
                        lambda: SimpleNamespace(wall_s=72000.0, gpu_s=1e9, llm_tokens=None, leases=10))
    assert service._bounded_budget() == {'wall_s': 72000 - 1800}
    service.close()


# ------------------- a child whose summary did not land has still finished its run
def _finished_child(tmp_path, code, *, monitor=True):
    """``_finish`` run for real on a child whose Monitor said ok, with a stub owner.

    The real method, not a copy of its decision: that is the difference between
    measuring `_finish` and measuring the test. Everything it reaches is a stub
    that records -- the lock, the child record on disk, the budget, the journal.
    """
    import shutil
    import threading
    from types import SimpleNamespace

    from multivac_rsi import child_runs

    root = tmp_path / ("child-%s" % code)
    (root / "run/control").mkdir(parents=True)
    # The scenario: the Agent ran and the Monitor wrote its result. This is the
    # file `child_result` reads and the layer stack judges on. `monitor=False`
    # is the other scenario: a controller that exited leaving no result at all.
    if monitor:
        (root / "run/control/monitor_result.json").write_text(
            json.dumps({"ok": True, "stop": "finished"}), encoding="utf-8")
    socket_dir = tmp_path / ("sock-%s" % code)
    socket_dir.mkdir()

    child = child_runs._Child(id="c1", purpose="layer", root=root, harness_sha256="0" * 64,
                              socket=str(socket_dir / "control.sock"), started_at=0.0,
                              state="running")
    rows: list = []
    charges: list = []
    owner = SimpleNamespace(
        _lock=threading.Lock(), _poll_s=1.0, label="owner",
        host=SimpleNamespace(
            budget=SimpleNamespace(charge_child=lambda *a, **k: charges.append(k)),
            ledger=SimpleNamespace(record=lambda *a, **k: None),
            trajectory_journal=lambda: SimpleNamespace(append=lambda event, **k: rows.append(
                {"event": event, **k}))))
    owner._write = lambda c, record=None: child_runs.ChildRunService._write(owner, c, record)

    child_runs.ChildRunService._finish(owner, child, code)
    shutil.rmtree(socket_dir, ignore_errors=True)
    written = json.loads((root / "child.json").read_text(encoding="utf-8"))
    return child, written, rows


def test_a_child_whose_summary_did_not_land_is_not_recorded_as_failed(tmp_path):
    """Two files, and the layer stack reads the other one.

    `child_result` reads `control/monitor_result.json`, written by the Monitor;
    exit 3 is about `control/result.json`, written by the controller's own
    summary step. `loop_operations/layer.py` and `loop_operations/stack.py`
    judge a lower layer on `state == "completed"`, which came from the exit
    code alone -- so a child whose Agent ran, whose Monitor wrote `ok: true`
    and whose summary then failed to land was recorded as `failed`, and the
    generation was voided on the absence of a file the stack never looks at. On
    the commit before that exit code existed the same run ended 0 and the stack
    called it complete.
    """
    from multivac_rsi.run_config import RESULT_NOT_WRITTEN_EXIT

    child, written, rows = _finished_child(tmp_path, RESULT_NOT_WRITTEN_EXIT)
    assert child.state == "completed"
    assert child.result.get("ok") is True          # the Monitor's, which was fine
    # The fact is not lost: the real exit code is on the record either way.
    assert child.returncode == RESULT_NOT_WRITTEN_EXIT
    assert written["returncode"] == RESULT_NOT_WRITTEN_EXIT
    # And the row says why it reads the way it does, so state=completed with a
    # non-zero code is not a contradiction somebody has to guess about.
    finished = [row for row in rows if row["event"] == "child_run_finished"]
    assert finished and finished[0]["result_file"] == "not written"
    assert finished[0]["state"] == "completed" and finished[0]["returncode"] == 3
    assert written["result_file"] == "not written"


@pytest.mark.parametrize("code", [1, 2, 130])
def test_a_child_that_really_failed_is_still_failed(tmp_path, code):
    """Only that one code moved; nothing says anything about the others."""
    child, written, rows = _finished_child(tmp_path, code)
    assert child.state == "failed" and written["returncode"] == code
    assert "result_file" not in written
    assert "result_file" not in [row for row in rows if row["event"] == "child_run_finished"][0]


def test_the_exit_code_alone_is_not_evidence_that_the_run_got_anywhere(tmp_path):
    """Exit 3 with no Monitor result is still `failed`.

    The summary step runs at the end of every run, failed ones included, so a
    controller whose Agent died and whose Monitor wrote nothing exits on this
    code too. `loop_operations/stack.py`'s `accepted: top` reads the state and
    nothing else -- `ok = str(lower.get("state") or "") == "completed"` -- so
    classifying that on the exit code alone would hand a layer an acceptance it
    never earned, which is a worse fault than the one being fixed. The `CRASH`
    child elsewhere in this file exits on this code with no result written and
    has to keep reading as `failed`.
    """
    from multivac_rsi.run_config import RESULT_NOT_WRITTEN_EXIT

    child, written, rows = _finished_child(tmp_path, RESULT_NOT_WRITTEN_EXIT, monitor=False)
    assert child.state == "failed" and written["returncode"] == RESULT_NOT_WRITTEN_EXIT
    assert child.result == {}, "the premise: the Monitor left nothing"
    assert "result_file" not in written
    assert "result_file" not in [row for row in rows if row["event"] == "child_run_finished"][0]


def test_a_child_that_ended_cleanly_reads_as_before(tmp_path):
    child, written, rows = _finished_child(tmp_path, 0)
    assert child.state == "completed" and written["returncode"] == 0
    assert "result_file" not in written
