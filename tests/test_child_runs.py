"""Child runs: overlays, the child control socket, parent views and ssh, and child-run scoring."""
import base64
import io
import json
import os
import socket
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from fakes import TEST_RUNNER_IMAGE

from rsiplat import child_runs
from rsiplat.agent_gate import call_gate
from rsiplat.budget import Budget, LedgerKind
from rsiplat.child_runs import (ChildAction, ChildControlClient, ChildControlServer, ChildLimits, ChildRunError,
                                ChildRunService, merge_overlay, project_trace_line, settings_overlay,
                                validate_mutable)
from rsiplat.compute.backends.local import LocalProcessBackend
from rsiplat.compute.lease import LeaseRejected, LeaseSpec, LeaseState, Requester, Role
from rsiplat.host import Host
from rsiplat.run_config import RunConfig

from conftest import make_task
from test_direct_ssh import _KEY, EchoServer, SshLocalBackend, _task
from test_run_config import setup_config, worker_settings
from test_self_iteration import _harness

MUTABLE = ["/agent/env/RSI_MAX_TOKENS", "/agent/env/RSI_AGENT_CONTINUATION_RETRIES"]

#: A stand-in for ``python -m rsiplat.run_config CONFIG --overlay OVERLAY``.
#: AGENTS.md drives it: ``score=<x>`` sets the final metric, SLEEP waits for a
#: stop, FAIL finishes without a selected candidate, CRASH exits without a result.
FAKE_CONTROLLER = r'''
import json, os, re, signal, sys, tarfile, io, time
from pathlib import Path
args = sys.argv[1:]
assert args[:2] == ["-m", "rsiplat.run_config"], args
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
    raw["parent_mutable"] = MUTABLE
    path.write_text(json.dumps(raw))
    return path


@pytest.fixture
def parent(tmp_path):
    host = Host.create(make_task(strict=False, train_gpu=0), LocalProcessBackend(tmp_path / "units"),
                       tmp_path / "parent-run")
    yield host
    host.close()


def _service(parent, tmp_path, **kw):
    limits = kw.pop("limits", {"max_concurrent": 2, "max_exploration": 2, "stop_grace_s": 5})
    return ChildRunService(parent, source=_child_source(tmp_path), limits=ChildLimits.from_mapping(limits),
                           python=_fake_python(tmp_path), poll_s=0.05, **kw)


def _running(service, child_id):
    """Wait until a child controller is past startup (it handles SIGTERM from then on)."""
    marker = service.get(child_id).run_dir / "rsi_mount.json"
    deadline = time.time() + 30
    while not marker.is_file() and time.time() < deadline:
        time.sleep(0.05)


# ------------------------------------------------------------------ overlays
def test_parent_mutable_never_opens_evaluation_budget_or_identity():
    assert validate_mutable(MUTABLE) == tuple(MUTABLE)
    for pointer in ("/task_setup/options/evaluation", "/task_setup/options/overrides/budget", "/agent/driver/model",
                    "/compute", "/agent", "/task_setup", "/run_dir", "/child_control/ssh", "/agent/harness_profile"):
        with pytest.raises(ValueError, match="cannot open"):
            validate_mutable([pointer])
    for bad in ("agent/env", "/", "/agent/env/0", "/agent//env"):
        with pytest.raises(ValueError):
            validate_mutable([bad])
    with pytest.raises(ValueError, match="unique"):
        validate_mutable(MUTABLE + MUTABLE[:1])


def test_settings_overlay_only_sets_opened_fields_and_merges_objects():
    overlay = settings_overlay({"/agent/env/RSI_MAX_TOKENS": 4096}, MUTABLE)
    assert overlay == {"agent": {"env": {"RSI_MAX_TOKENS": 4096}}}
    with pytest.raises(ChildRunError, match="not open") as error:
        settings_overlay({"/agent/env/OTHER": 1}, MUTABLE)
    assert error.value.code == "policy"
    with pytest.raises(ChildRunError, match="protected"):
        settings_overlay({"/agent/driver/model": "x"}, ["/agent/driver/model"])
    with pytest.raises(ChildRunError, match="JSON"):
        settings_overlay({MUTABLE[0]: float("nan")}, MUTABLE)
    base = {"agent": {"env": {"A": "1", "RSI_MAX_TOKENS": "32768"}, "harness": "dsh"}, "list": [1, 2]}
    assert merge_overlay(base, {"agent": {"env": {"RSI_MAX_TOKENS": 4096}}, "list": [3]}) == {
        "agent": {"env": {"A": "1", "RSI_MAX_TOKENS": 4096}, "harness": "dsh"}, "list": [3]}
    assert base["agent"]["env"]["RSI_MAX_TOKENS"] == "32768"
    assert merge_overlay(base, {"agent": {"env": {"A": None}, "harness": None}, "list": None}) == {
        "agent": {"env": {"RSI_MAX_TOKENS": "32768"}}}


def test_run_config_overlay_harness_profile_and_child_control(tmp_path):
    path = _child_source(tmp_path)
    harness = _harness(tmp_path / "h")
    folder = Path(tempfile.mkdtemp(prefix="rsic-", dir="/tmp"))
    try:
        control = {"child_id": "s001-abcdef", "purpose": "scoring", "socket": str(folder / "c.sock"),
                   "parent_pid": os.getpid()}
        overlay = {"agent": {"harness_profile": str(harness), "env": {"RSI_MAX_TOKENS": "4096"}},
                   "run_dir": str(tmp_path / "child-run"), "child_control": control}
        config = RunConfig.load(path, overlay=overlay)
        config.check()
        assert config.harness_profile == harness.resolve()
        assert config.agent["env"]["RSI_MAX_TOKENS"] == "4096"
        assert config.parent_mutable == tuple(MUTABLE)
        assert config.child_control["ssh"] is False and config.run_dir == (tmp_path / "child-run").resolve()
        raw = config.to_dict()
        assert raw["agent"]["harness_profile"] == str(harness.resolve()) and raw["parent_mutable"] == MUTABLE
        with pytest.raises(ValueError, match="only exploration"):
            RunConfig.load(path, overlay={**overlay, "child_control": {**control, "ssh": True}})
        (harness / "notes.txt").write_text("x")
        with pytest.raises(ValueError, match="only AGENTS.md"):
            RunConfig.load(path, overlay=overlay).check()
        (tmp_path / "local").mkdir()
        local, raw_local = setup_config(tmp_path / "local")
        raw_local["agent"]["harness_profile"] = str(_harness(tmp_path / "h2"))
        local.write_text(json.dumps(raw_local))
        with pytest.raises(ValueError, match="DSH harness on a Compute worker"):
            RunConfig.load(local).check()
    finally:
        folder.rmdir()


# -------------------------------------------------------------------- budget
def test_child_usage_is_charged_once_and_replayed_on_resume(parent):
    budget = parent.budget
    before = budget.remaining()
    for _ in range(2):  # a replayed finish is charged once
        budget.charge_child("child:s001-abcdef", gpu_s=120.0, tokens=700, wall_s=30.0, data={"purpose": "scoring"})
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
    folder = Path(tempfile.mkdtemp(prefix="rsic-", dir="/tmp"))
    folder.chmod(0o700)
    yield folder
    for item in folder.iterdir():
        item.unlink()
    folder.rmdir()


def test_child_control_serves_status_and_live_trace(parent, socket_folder):
    lid = _lease(parent)
    live = parent.gateway._live_of(lid)
    trace = b'{"event":"run_turn"}\n{"event":"partial'
    parent.gateway.backend.exec(live.handle, ["sh", "-c", "mkdir -p workspace/.rsi && printf '%s' \"$1\" > "
                                              "workspace/.rsi/harness_trajectory.jsonl", "x", trace.decode()], {}, 30)
    control = {"child_id": "s001-abcdef", "purpose": "scoring", "socket": str(socket_folder / "c.sock"),
               "parent_pid": os.getppid()}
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
        assert oct(os.stat(control["socket"]).st_mode & 0o777) == "0o600"
    finally:
        server.close()
    assert not Path(control["socket"]).exists()
    with pytest.raises(ValueError, match="private"):
        socket_folder.chmod(0o755)
        ChildControlServer(parent, control, workdir="/workspace").start()


def test_exploration_control_grants_and_tunnels_to_its_units(tmp_path, socket_folder):
    home = tmp_path / "unit-home"
    home.mkdir()
    echo = EchoServer()
    host = Host.create(_task(direct_ssh=False), SshLocalBackend(tmp_path / "units", home, echo.port), tmp_path / "run")
    control = {"child_id": "e001-abcdef", "purpose": "exploration", "socket": str(socket_folder / "c.sock"),
               "parent_pid": os.getppid(), "ssh": True}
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
def test_scoring_child_runs_as_its_own_controller_and_is_charged(parent, tmp_path):
    service = _service(parent, tmp_path)
    harness = _harness(tmp_path / "candidate", "score=0.62")
    before = parent.budget.remaining()
    child_id = service.start(purpose="scoring", harness=harness, settings={MUTABLE[0]: "4096"})
    assert child_id.startswith("s001-")
    record = service.wait(child_id, timeout_s=30)
    assert record["state"] == "completed" and record["returncode"] == 0
    assert record["result"] == {"ok": True, "stop": "agent_finished", "task_finalization": {
        "ok": True, "selected_attempt_id": "a1", "metrics": {"selected": {"accuracy": 0.62},
                                                               "pristine_model": {"accuracy": 0.25}}}}
    assert record["usage"] == {"gpu_s": 100.0, "tokens": 500}
    assert child_runs.selected_attempt_value(Path(record["run_dir"])) == pytest.approx(0.72)
    seen = json.loads((Path(record["run_dir"]) / "seen_overlay.json").read_text())
    overlay = seen["overlay"]
    assert overlay["agent"]["env"] == {"RSI_MAX_TOKENS": "4096"}
    assert overlay["agent"]["session_id"] == "child-" + child_id
    assert overlay["child_control"]["purpose"] == "scoring" and overlay["child_control"]["ssh"] is False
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
    service.close()


def test_author_patches_apply_in_order_before_the_agent_settings(parent, tmp_path):
    from rsiplat.child_runs import apply_overlays
    patches = [{"agent": {"env": {"RSI_MAX_TOKENS": "1024", "EXTRA": "1"}}}, {"agent": {"env": {"EXTRA": None}}}]
    service = _service(parent, tmp_path, patch=patches)
    child = service.start(purpose="scoring", harness=_harness(tmp_path / "h", "score=0.2"),
                          settings={MUTABLE[1]: "4"})
    record = service.wait(child, 30)
    overlays = json.loads((parent.run_dir / "children" / child / "overlay.json").read_text())
    assert overlays[:2] == patches and overlays[2] == {"agent": {"env": {MUTABLE[1].rsplit("/", 1)[1]: "4"}}}
    source = _child_source(tmp_path, "again")
    effective = apply_overlays(json.loads(source.read_text()), overlays)
    assert effective["agent"]["env"] == {"RSI_MAX_TOKENS": "1024", "RSI_AGENT_CONTINUATION_RETRIES": "4"}
    assert RunConfig.load(source, overlay=overlays).agent["env"] == effective["agent"]["env"]
    assert record["state"] == "completed"
    service.close()
    with pytest.raises(ValueError, match="run_dir or child_control"):
        ChildRunService(parent, source=source, patch={"run_dir": "/tmp/x"})


def test_children_are_admitted_within_limits_and_settings_policy(parent, tmp_path):
    service = _service(parent, tmp_path, limits={"max_children": 3, "max_concurrent": 1, "max_exploration": 1,
                                                 "stop_grace_s": 5})
    sleeper = _harness(tmp_path / "sleep", "SLEEP")
    with pytest.raises(ChildRunError, match="not open"):
        service.start(purpose="scoring", harness=sleeper, settings={"/agent/env/OTHER": 1})
    bad = _harness(tmp_path / "bad")
    (bad / "run.sh").write_text("x")
    with pytest.raises(ValueError):
        service.start(purpose="scoring", harness=bad)
    assert not (parent.run_dir / "children").exists() or not any((parent.run_dir / "children").iterdir())
    first = service.start(purpose="exploration", harness=sleeper)
    _running(service, first)
    with pytest.raises(ChildRunError) as busy:
        service.start(purpose="scoring", harness=sleeper)
    assert busy.value.code == "busy"
    service.stop(first)
    record = service.wait(first, timeout_s=30)
    assert record["state"] == "stopped" and record["result"]["stop"] == "operator"
    with pytest.raises(ChildRunError, match="exploration child limit"):
        service.start(purpose="exploration", harness=sleeper)
    crashed = service.wait(service.start(purpose="scoring", harness=_harness(tmp_path / "crash", "CRASH")), 30)
    assert crashed["state"] == "failed" and crashed["returncode"] == 3 and crashed["result"] == {}
    service.wait(service.start(purpose="scoring", harness=_harness(tmp_path / "ok", "score=0.1")), 30)
    with pytest.raises(ChildRunError, match="child run limit"):
        service.start(purpose="scoring", harness=sleeper)
    service.close()
    with pytest.raises(ChildRunError) as stopping:
        service.start(purpose="scoring", harness=sleeper)
    assert stopping.value.code in {"stopping", "budget"}


def test_closing_the_parent_stops_running_children(parent, tmp_path):
    service = _service(parent, tmp_path)
    child = service.start(purpose="scoring", harness=_harness(tmp_path / "sleep", "SLEEP"))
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
    service = ChildRunService(parent, source=source, budget={"gpu_s": remaining.gpu_s * 0.6},
                              limits=ChildLimits(stop_grace_s=5), python=_fake_python(tmp_path), poll_s=0.05)
    with pytest.raises(ChildRunError, match="GPU budget"):
        for _ in range(2):
            service.start(purpose="scoring", harness=_harness(tmp_path / f"h{_}", "SLEEP"))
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


def test_parent_agent_views_of_a_finished_child(parent, tmp_path):
    service = _service(parent, tmp_path)
    workspace = tmp_path / "parent-workspace"
    workspace.mkdir()
    action = ChildAction(service, workspace)
    child = service.start(purpose="scoring", harness=_harness(tmp_path / "c", "score=0.5"))
    service.wait(child, 30)
    listing = action.call("list", {})["children"]
    assert [(c["child_id"], c["state"], c["ok"]) for c in listing] == [(child, "completed", True)]
    assert "result" not in listing[0] and "usage" not in listing[0]
    trajectory = action.call("trajectory", {"child": child, "after": 1, "limit": 1})
    assert [e["event"] for e in trajectory["events"]] == ["submit"] and trajectory["next"] == 2
    tail = action.call("trajectory", {"child": child, "after": 2})["events"][0]
    assert tail["note"] == "[REDACTED]"
    trace = action.call("trace", {"child": child})
    assert trace["source"] == "retained"
    assert [e.get("type") or e.get("event") for e in trace["events"]] == ["assistant/message", "tool/result", "run_turn"]
    assert trace["events"][0]["reasoning"] == "I will build a dataset."
    assert "sk-" not in json.dumps(trace)
    resumed = action.call("trace", {"child": child, "offset": trace["next_offset"]})
    assert resumed["events"] == [] and resumed["next_offset"] == trace["size"]
    raw = action.call("trace", {"child": child, "raw": True, "limit": 40})
    assert raw["text"] == "" and raw["next_offset"] == 0  # no complete line in the first 40 bytes
    files = {e["name"]: e["type"] for e in action.call("files", {"child": child})["entries"]}
    assert files == {"data": "dir", "gold-link": "link"}
    read = action.call("read", {"child": child, "path": "data/notes.md"})
    assert read["text"] == "child made data; key [REDACTED]\n"
    for path, message in (("gold-link", "link"), ("../heval/gold.json", "relative"), ("/etc/passwd", "relative")):
        with pytest.raises(ChildRunError, match=message):
            action.call("read", {"child": child, "path": path})
    with pytest.raises(ChildRunError, match="observed only"):
        action.call("ssh_grant", {"child": child, "lease": "x", "public_key": _KEY})
    with pytest.raises(ChildRunError, match="observed only"):
        action.call("stop", {"child": child})
    with pytest.raises(ChildRunError, match="unknown child"):
        action.call("status", {"child": "s009-zzzzzz"})
    with pytest.raises(ChildRunError, match="unknown child operation"):
        action.call("delete", {})
    service.close()


def test_parent_agent_starts_exploration_children_from_its_workspace(parent, tmp_path):
    service = _service(parent, tmp_path, limits={"max_exploration": 1, "stop_grace_s": 5})
    workspace = tmp_path / "parent-workspace"
    _harness(workspace / "harness-v2", "score=0.3")
    action = ChildAction(service, workspace)
    described = action.call("describe", {})
    assert described["parent_mutable"] == MUTABLE and described["max_exploration"] == 1
    for harness in ("/etc", "../outside", "missing"):
        with pytest.raises(ChildRunError):
            action.call("start", {"harness": harness})
    started = action.call("start", {"harness": "harness-v2", "settings": {MUTABLE[1]: "6"}})
    assert started["purpose"] == "exploration" and started["ssh"] is True
    service.wait(started["child_id"], 30)
    seen = json.loads((parent.run_dir / "children" / started["child_id"] / "run/seen_overlay.json").read_text())
    assert seen["overlay"]["child_control"]["ssh"] is True
    assert seen["overlay"]["agent"]["env"] == {"RSI_AGENT_CONTINUATION_RETRIES": "6"}
    service.close()


# ------------------------------------------------------------ gate and CLI
class _EchoChildAction:
    def __init__(self):
        self.calls, self.closed = [], False

    def describe(self):
        return {"operations": []}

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


def test_gate_routes_child_ops_for_the_agent_only(parent):
    action = _EchoChildAction()
    parent.bind_child_action(action)
    sock = parent.start_agent_gate()
    assert call_gate(sock, {"op": "child.list"}) == {"ok": True, "result": {"op": "list"}}
    refused = call_gate(sock, {"op": "child.fail", "child": "x"})
    assert not refused["ok"] and refused["error"]["code"] == "policy"
    hidden = call_gate(sock, {"op": "child.boom"})
    assert not hidden["ok"] and "sk-" not in json.dumps(hidden)
    assert not parent._agent_gate._handler.host_handle({"op": "child.list"})["ok"]
    with pytest.raises(ValueError):
        parent.bind_child_action(_EchoChildAction())
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    conn.connect(str(sock))
    conn.sendall((json.dumps({"op": "child.ssh_tunnel", "child": "e001-abcdef", "lease": "l", "grant_id": "g"})
                  + "\n").encode())
    reader = conn.makefile("rb")
    assert json.loads(reader.readline())["ok"]
    conn.sendall(b"through the parent gate")
    conn.shutdown(socket.SHUT_WR)
    assert reader.read() == b"THROUGH THE PARENT GATE"
    conn.close()
    parent.close()
    assert action.closed


def test_child_cli_builds_requests(monkeypatch, capsys):
    from rsiplat import agent_cli
    sent = []
    monkeypatch.setattr(agent_cli, "_call", lambda op, payload=None, timeout_s=120.0: sent.append((op, payload))
                        or {"ok": True, "result": {}})
    assert agent_cli.main(["child", "start", "--harness", "h2", "--set", MUTABLE[0] + "=4096",
                           "--set", MUTABLE[1] + "=many"]) == 0
    assert agent_cli.main(["child", "trace", "s001-abcdef", "--offset", "10", "--raw-lines"]) == 0
    assert agent_cli.main(["child", "read", "s001-abcdef", "data/notes.md"]) == 0
    assert sent == [("child.start", {"harness": "h2", "settings": {MUTABLE[0]: 4096, MUTABLE[1]: "many"}}),
                    ("child.trace", {"child": "s001-abcdef", "offset": 10, "limit": 262144, "max_chars": 2000,
                                     "raw": True}),
                    ("child.read", {"child": "s001-abcdef", "path": "data/notes.md", "offset": 0, "limit": 65536})]
    assert agent_cli.main(["child", "start", "--harness", "h", "--set", "novalue"]) != 0


# --------------------------------------------------------- child-run plugin
def _plugin(tmp_path, monkeypatch, **kw):
    from rsiplat.task_evaluations.child_run import ChildRunEvaluation

    class FastService(ChildRunService):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, poll_s=0.05, **kwargs)
    monkeypatch.setattr(child_runs, "ChildRunService", FastService)
    defaults = {"child_config": str(_child_source(tmp_path)), "reference_id": "reference_harness",
                "score": {"source": "final", "candidate": "selected", "metric": "accuracy"}, "repeats": 2,
                "limits": {"max_concurrent": 2, "stop_grace_s": 5}, "python": _fake_python(tmp_path)}
    return ChildRunEvaluation(**{**defaults, **kw})


def _candidate(root, text, settings=None):
    _harness(root / "harness", text)
    if settings is not None:
        (root / "settings.json").write_text(json.dumps(settings))
    return root


def _bound(plugin, parent, tmp_path):
    registry = SimpleNamespace(items={})
    registry.register = lambda kind, name, value: registry.items.__setitem__((kind, name), value)
    target = plugin.prepare(SimpleNamespace())
    workspace = tmp_path / "parent-workspace"
    workspace.mkdir(exist_ok=True)
    plugin.bind(SimpleNamespace(host=parent), registry, workspace)
    scorer = registry.items[("evaluation", "child_run")](target)
    return target, scorer


def test_child_run_plugin_scores_candidates_against_the_reference(parent, tmp_path, monkeypatch):
    from rsiplat.task_evaluations.child_run import validate_candidate
    plugin = _plugin(tmp_path, monkeypatch)
    target, scorer = _bound(plugin, parent, tmp_path)
    assert target["candidate_kind"] == "child_harness" and target["baseline"]["reference_id"] == "reference_harness"
    assert plugin.fingerprint.startswith("child-run@sha256:")
    reference = _candidate(tmp_path / "frozen-reference", "score=0.40")
    plugin.reference_bound("reference_harness", reference)
    base = scorer.score(reference, {"execution_context": {"purpose": "reference", "reference_id": "reference_harness"}},
                        run_dir=tmp_path / "eval-ref")
    assert base.metrics == {"child_score": 0.4, "child_score_min": 0.4, "child_score_max": 0.4, "child_runs": 2.0,
                            "child_score_gain": 0.0}
    candidate = _candidate(tmp_path / "frozen-candidate", "score=0.55", {MUTABLE[0]: "8192"})
    receipt = scorer.score(candidate, {"execution_context": {"purpose": "candidate"}}, run_dir=tmp_path / "eval-1")
    assert receipt.metrics["child_score"] == pytest.approx(0.55)
    assert receipt.metrics["child_score_gain"] == pytest.approx(0.15)
    assert len(receipt.metadata["children"]) == 2 and json.loads((tmp_path / "eval-1/receipt.json").read_text())
    children = [parent.run_dir / "children" / c / "run/seen_overlay.json" for c in receipt.metadata["children"]]
    assert all(json.loads(p.read_text())["overlay"]["agent"]["env"] == {"RSI_MAX_TOKENS": "8192"} for p in children)
    with pytest.raises(ValueError, match="Host-bound reference"):
        scorer.score(candidate, {"execution_context": {"purpose": "reference"}}, run_dir=tmp_path / "eval-2")
    live = _candidate(tmp_path / "parent-workspace" / "live", "score=0.9")
    with pytest.raises(ValueError, match="Host-frozen"):
        scorer.score(live, {"execution_context": {"purpose": "candidate"}}, run_dir=tmp_path / "eval-3")
    (candidate / "extra.txt").write_text("x")
    with pytest.raises(ValueError, match="optionally settings.json"):
        validate_candidate(candidate)
    with pytest.raises(ValueError, match="cannot change"):
        _bound(plugin, parent, tmp_path)  # the Host binds one child service per run
    plugin.close(None)


def test_child_run_plugin_selected_attempt_and_failed_children(parent, tmp_path, monkeypatch):
    from rsiplat.evaluation_backend import EvaluationExecutionError
    plugin = _plugin(tmp_path, monkeypatch, score={"source": "selected_attempt"}, repeats=1, failed_child_score=0.0)
    _target, scorer = _bound(plugin, parent, tmp_path)
    context = {"execution_context": {"purpose": "candidate"}}
    assert scorer.score(_candidate(tmp_path / "a", "score=0.3"), context,
                        run_dir=tmp_path / "e1").metrics["child_score"] == pytest.approx(0.4)
    assert scorer.score(_candidate(tmp_path / "b", "FAIL"), context, run_dir=tmp_path / "e2").metrics["child_score"] == 0.0
    with pytest.raises(EvaluationExecutionError):
        scorer.score(_candidate(tmp_path / "c", "CRASH"), context, run_dir=tmp_path / "e3")
    plugin.close(None)


def test_child_run_plugin_scores_gain_over_a_child_reference(parent, tmp_path, monkeypatch):
    plugin = _plugin(tmp_path, monkeypatch, repeats=1, failed_child_score=0.0, score={
        "source": "final", "candidate": "selected", "metric": "accuracy", "relative_to": "pristine_model"})
    _target, scorer = _bound(plugin, parent, tmp_path)
    context = {"execution_context": {"purpose": "candidate"}}
    assert scorer.score(_candidate(tmp_path / "a", "score=0.40"), context,
                        run_dir=tmp_path / "e1").metrics["child_score"] == pytest.approx(0.15)
    assert scorer.score(_candidate(tmp_path / "b", "FAIL"), context, run_dir=tmp_path / "e2").metrics["child_score"] == 0.0
    plugin.close(None)


@pytest.mark.parametrize("change, message", [
    ({"reference_id": ""}, "reference_id"),
    ({"score": {"source": "final", "candidate": "selected", "metric": "accuracy", "relative_to": 1}}, "relative_to"),
    ({"score": {"source": "final"}}, "names the child's final"),
    ({"score": {"source": "selected_attempt", "metric": "x"}}, "final or selected_attempt"),
    ({"repeats": 0}, "repeats"),
    ({"budget": {"gpu_hours": 1}}, "unknown child budget"),
    ({"child_config": "relative.json"}, "absolute"),
    ({"limits": {"max_concurrent": 0}}, "positive"),
])
def test_child_run_plugin_options_are_checked(tmp_path, monkeypatch, change, message):
    with pytest.raises(ValueError, match=message):
        _plugin(tmp_path, monkeypatch, **change)
