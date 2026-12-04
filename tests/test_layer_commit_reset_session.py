"""Tests for Primitive 2: multivac-rsi layer commit --reset-session + DSH parity."""
from __future__ import annotations

import ctypes
import json
import os
import tarfile
import time
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi import agent_cli
from multivac_rsi.child_runs import ChildControlServer
from multivac_rsi.iteration_stop import IterationStop
from multivac_rsi.layer_link import AgentProfile, BaseLayerAction, LayerAction, LayerLink
from multivac_rsi.loop_operations.layer import LayerCoordinator, declare
from multivac_rsi.runner.engines import DshHarness
from multivac_rsi.runner.harness import HarnessAdapterBridge
from multivac_rsi.runner.main import _layer_hold
from multivac_rsi.runner.own_loop import run_layer_session, run_owned_session
from multivac_rsi.runner.native_checkpoint import (
    export_native_checkpoint,
    install_native_checkpoint,
    validate_native_checkpoint,
)
from multivac_rsi.runner.trace_evidence import AgentEvidenceSpec, TraceEvidenceError, _zstd_library, export_native_trace


def _make_harness_dir(root: Path, text: str = "# Agent\n") -> Path:
    (root / "skills").mkdir(parents=True, exist_ok=True)
    (root / "AGENTS.md").write_text(text, encoding="utf-8")
    return root


class _Journal:
    def __init__(self):
        self.events = []

    def append(self, event, **fields):
        self.events.append((event, fields))


class _Broker:
    def __init__(self, completed: int = 1, maximum: int = 5):
        self.completed = completed
        self.maximum = maximum

    def iteration_status(self):
        return {
            "completed_attempts": self.completed,
            "iteration_stop": {"mode": "attempts", "max_attempts": self.maximum, "min_attempts": 1},
        }


class _BaseHost:
    def __init__(self, root: Path, broker: _Broker):
        self.run_dir = root / "run"
        self.workspace = root / "workspace"
        (self.run_dir / "control").mkdir(parents=True)
        self.workspace.mkdir(parents=True)
        (self.run_dir / "rsi_mount.json").write_text(json.dumps({"agent_root": str(self.workspace)}))
        self.journal = _Journal()
        self.broker = broker
        self.gateway = SimpleNamespace(monitor_snapshot=lambda: [])
        self.layer_link = None

    def trajectory_journal(self):
        return self.journal

    def evaluation_session(self):
        return self.broker


def test_agent_cli_layer_commit_reset_session_flag(monkeypatch, capsys):
    sent: list[dict] = []

    def fake_call_gate(_endpoint, req, **_kwargs):
        sent.append(req)
        return {"ok": True, "result": {"committed": "v001", "reset_session": True}}

    monkeypatch.setattr(agent_cli, "call_gate", fake_call_gate)
    monkeypatch.setattr(agent_cli, "gate_endpoint_from_env", lambda: "/tmp/fake.sock")

    rc = agent_cli.main(["layer", "commit", "-m", "fresh start", "--reset-session"])
    assert rc == 0
    assert sent[-1] == {"op": "layer.commit", "message": "fresh start", "reset_session": True}
    assert json.loads(capsys.readouterr().out)["reset_session"] is True

    # Default commit without --reset-session must not set reset_session.
    rc2 = agent_cli.main(["layer", "commit", "-m", "normal commit"])
    assert rc2 == 0
    assert sent[-1] == {"op": "layer.commit", "message": "normal commit"}



def _open_activation_in_thread(coord, round_, kind="round"):
    import threading
    err = []
    def run():
        try:
            coord._activate(round_, kind)
        except Exception as exc:
            err.append(exc)
    t = threading.Thread(target=run, daemon=True)
    t.start()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        act = coord.open_activation()
        if act is not None and act["round"] == round_:
            return act, t, err
        time.sleep(0.01)
    raise AssertionError(f"activation for round {round_} did not open; err={err}")


def test_end_to_end_commit_reset_session_base_loop_and_default_no_reset(tmp_path, monkeypatch):
    broker = _Broker(completed=1, maximum=5)
    base_host = _BaseHost(tmp_path / "L0", broker)
    h0 = _make_harness_dir(tmp_path / "h0", "# base v0\n")
    base_host.layer_link = LayerLink(base_host, AgentProfile(base_host, "dsh", h0), index=0)
    base_action = BaseLayerAction(base_host.layer_link, base_host)

    sock_dir = tmp_path / "sock"
    sock_dir.mkdir(mode=0o700)
    server = ChildControlServer(
        base_host,
        {"child_id": "l001-abcdef", "purpose": "layer", "socket": str(sock_dir / "c.sock"), "parent_pid": os.getpid(), "ssh": False},
        workdir=str(base_host.workspace),
    )

    l1_dir = tmp_path / "L1"
    (l1_dir / "run" / "control").mkdir(parents=True)
    l1_ws = l1_dir / "workspace"
    l1_ws.mkdir(parents=True)
    l1_host = SimpleNamespace(
        run_dir=l1_dir / "run",
        workspace=l1_ws,
        trajectory_journal=_Journal,
        evaluation_session=lambda: None,
    )
    child = SimpleNamespace(id="l0", run_dir=base_host.run_dir, state="running")
    service = SimpleNamespace(
        start=lambda **k: "l0",
        get=lambda cid: child,
        control=lambda cid: SimpleNamespace(call=lambda op, **kw: server._handle(op, kw)),
        public=lambda c: {"child_id": c.id, "state": c.state},
        close=lambda: None,
    )
    (base_host.run_dir / "rsi_mount.json").write_text(json.dumps({"agent_root": str(base_host.workspace)}), encoding="utf-8")
    coord = LayerCoordinator(
        l1_host,
        structure=declare([{"activation": {"plugin": "schedule"}}]),
        index=1,
        service=service,
        lower_harness=h0,
        workspace=l1_ws,
        profile=AgentProfile(l1_host, "dsh", h0),
        link=None,
    )
    coord.activation_timeout_s = 5.0
    coord.versions.add(h0, round_=0, kind="initial", note="initial", author="platform")
    l1_action = LayerAction(coord)

    # Round 1 held at boundary.
    held1 = base_action.call("turn_end", {})
    assert held1["hold"] is True and held1["round"] == 1
    act1, t1, err1 = _open_activation_in_thread(coord, 1, "round")
    (l1_ws / act1["workdir"] / "AGENTS.md").write_text("# base v1\n", encoding="utf-8")

    # Commit WITH reset_session=True -> propagate through child_runs -> apply_harness -> release -> resume!
    commit_res = l1_action.call("commit", {"message": "reset for round 2", "reset_session": True})
    assert commit_res["committed"] == "v001"
    t1.join(timeout=5.0)
    assert not err1
    assert commit_res["reset_session"] is True
    assert base_host.layer_link._pending_harness["reset_session"] is True

    # Test _layer_hold translating BaseLayerAction.resume into dict with reset_session=True.
    released_round1 = [False]

    class _FakeGate:
        def __init__(self, *a, **k):
            pass

        def call(self, req, **_kwargs):
            op = req["op"]
            assert op.startswith("layer.")
            if op == "layer.resume" and not released_round1[0]:
                released_round1[0] = True
                server._handle("layer_release", {"round": 1, "notice": "released with reset"})
            return {"ok": True, "result": base_action.call(op.split(".", 1)[1], req)}

    monkeypatch.setattr("multivac_rsi.runner.gate_wait.RunnerGate", _FakeGate)
    hold_fn = _layer_hold(sleep=lambda _s: None)
    assert callable(hold_fn)

    # Preserve /workspace file across reset, verify prepare_fresh_session + full prompt + trajectory log!
    (base_host.workspace / "solution.py").write_text("KEEP_ME = 42\n", encoding="utf-8")
    prep_calls: list[str | None] = []
    prompts_seen: list[str] = []

    class _FakeHarness:
        def prepare_fresh_session(self, session_id=None):
            prep_calls.append(session_id)

        def run_turn(self, prompt, *, session_id=None):
            prompts_seen.append(prompt)
            if len(prompts_seen) == 1:
                (base_host.workspace / ".rsi").mkdir(exist_ok=True)
                (base_host.workspace / ".rsi" / "agent_next.json").write_text(
                    json.dumps({"prompt": "continue old session"}), encoding="utf-8"
                )
            else:
                (base_host.workspace / ".rsi" / "agent_next.json").write_text(
                    json.dumps({"stop": True}), encoding="utf-8"
                )
            return SimpleNamespace(status="ok", messages=())

    report = run_owned_session(
        _FakeHarness(),
        prompt="INITIAL BRIEF",
        workdir=base_host.workspace,
        session_id="base-sid",
        stop=IterationStop.from_mapping({"mode": "agent_decides"}),
        progress_reader=lambda: {"completed_attempts": 0, "feedback_read": True},
        layer_hold=hold_fn,
    )
    assert report == {"stop": "agent", "turns": 2, "completed_attempts": 0}
    assert prep_calls == ["base-sid"]
    assert prompts_seen[0] == "INITIAL BRIEF"
    assert prompts_seen[1].startswith("INITIAL BRIEF\n\n")
    assert "# base v1" in prompts_seen[1]
    assert "released with reset" in prompts_seen[1]
    assert "[your own continuation]" not in prompts_seen[1]
    assert (base_host.workspace / "solution.py").read_text(encoding="utf-8") == "KEEP_ME = 42\n"
    traj = [json.loads(line) for line in (base_host.workspace / ".rsi/harness_trajectory.jsonl").read_text().splitlines()]
    assert any(row.get("event") == "layer_session_reset" and row.get("session_id") == "base-sid" for row in traj)

    # Round 2 commit WITHOUT reset_session: must NOT reset session!
    broker.completed = 2
    held2 = base_action.call("turn_end", {})
    assert held2["hold"] is True and held2["round"] == 2
    act2, t2, err2 = _open_activation_in_thread(coord, 2, "round")
    (l1_ws / act2["workdir"] / "AGENTS.md").write_text("# base v2\n", encoding="utf-8")
    commit_res2 = l1_action.call("commit", {"message": "no reset"})
    t2.join(timeout=5.0)
    assert not err2
    assert "reset_session" not in commit_res2
    server._handle("layer_release", {"round": 2, "notice": "normal release"})
    resumed2 = base_action.call("resume", {"round": 2, "timeout": 1})
    assert resumed2["released"] is True
    assert "reset_session" not in resumed2


def test_l2_to_l1_reset_session_propagates_through_run_layer_session(tmp_path):
    # L1 coordinator with L1<-L2 link
    l1_dir = tmp_path / "L1"
    (l1_dir / "run" / "control").mkdir(parents=True)
    l1_ws = l1_dir / "workspace"
    l1_ws.mkdir(parents=True)
    h0 = _make_harness_dir(tmp_path / "h0", "# l0 v0\n")
    h1 = _make_harness_dir(tmp_path / "h1", "# l1 v0\n")
    l1_host = SimpleNamespace(
        run_dir=l1_dir / "run",
        workspace=l1_ws,
        trajectory_journal=_Journal,
        evaluation_session=lambda: None,
    )
    l1_link = LayerLink(l1_host, AgentProfile(l1_host, "dsh", h1), index=1)
    l1_host.layer_link = l1_link
    l0_child = SimpleNamespace(id="l0", run_dir=tmp_path / "L0" / "run", state="running")
    l1_service = SimpleNamespace(
        start=lambda **k: "l0",
        get=lambda cid: l0_child,
        control=lambda cid: SimpleNamespace(call=lambda *a, **k: {}),
        public=lambda c: {"child_id": c.id, "state": c.state},
        close=lambda: None,
    )
    l1_coord = LayerCoordinator(
        l1_host,
        structure=declare([{"activation": {"plugin": "schedule"}}, {"activation": {"plugin": "schedule"}}]),
        index=1,
        service=l1_service,
        lower_harness=h0,
        workspace=l1_ws,
        profile=l1_link.profile,
        link=l1_link,
    )

    # Simulate L2 releasing L1 with reset_session=True (via own_updates drained in _activate).
    h1_new = _make_harness_dir(tmp_path / "h1_new", "# l1 v1\n")
    (l1_host.run_dir / "rsi_mount.json").write_text(json.dumps({"agent_root": str(l1_ws)}), encoding="utf-8")
    l1_link.open_boundary(1)
    l1_link.apply_harness(str(h1_new), "v001", "L2 resets L1", reset_session=True)
    l1_link.release(1, "L2 notice")
    released = l1_link.wait_release(1, 0)
    l1_coord.own_updates.append({"source": "L2", **released["harness"]})
    l1_coord.activation_timeout_s = 5.0
    l1_coord.versions.add(h0, round_=0, kind="initial", note="initial", author="platform")
    act, t_l1, err_l1 = _open_activation_in_thread(l1_coord, 1, "round")
    assert act["reset_session"] is True

    # First await_activation returns reset_session=True; second poll for same activation does not repeat reset.
    first_poll = l1_coord.await_activation(0.1)
    assert first_poll["state"] == "activation" and first_poll.get("reset_session") is True
    second_poll = l1_coord.await_activation(0.1)
    assert second_poll["state"] == "activation" and "reset_session" not in second_poll
    l1_coord.pass_("close activation")
    t_l1.join(timeout=5.0)
    assert not err_l1

    # Verify run_layer_session calls prepare_fresh_session and prepends full opening prompt even with opening_sent=True.
    prompts_seen: list[str] = []
    prep_calls: list[str | None] = []
    await_calls = 0

    def fake_call(req):
        nonlocal await_calls
        op = req["op"]
        if op == "layer.await":
            await_calls += 1
            if await_calls == 1:
                return {
                    "ok": True,
                    "result": {
                        "state": "activation",
                        "activation": "a001",
                        "round": 1,
                        "kind": "round",
                        "prompt": "ACTIVATION BRIEF",
                        "reset_session": True,
                    },
                }
            return {"ok": True, "result": {"state": "finished", "lower": {"ok": True}}}
        if op == "layer.turn_end":
            return {"ok": True, "result": {"activation_open": False}}
        raise AssertionError(op)

    class _FakeLayerHarness:
        def prepare_fresh_session(self, session_id=None):
            prep_calls.append(session_id)

        def run_turn(self, prompt, *, session_id=None):
            prompts_seen.append(prompt)
            return SimpleNamespace(status="ok", messages=())

    report = run_layer_session(
        _FakeLayerHarness(),
        prompt="L1 OPENING BRIEF",
        workdir=l1_ws,
        call=fake_call,
        session_id="l1-sid",
        opening_sent=True,
    )
    assert report["stop"] == "lower_finished"
    assert prep_calls == ["l1-sid"]
    assert prompts_seen == ["L1 OPENING BRIEF\n\nACTIVATION BRIEF"]
    traj = [json.loads(line) for line in (l1_ws / ".rsi/harness_trajectory.jsonl").read_text().splitlines()]
    assert any(row.get("event") == "layer_session_reset" and row.get("session_id") == "l1-sid" for row in traj)


def _install_fake_dsh_sdk(monkeypatch, profile_dir: Path):
    observed = {"instances": 0, "closed": 0, "session_ids": [], "patches": []}

    class SDK:
        def __init__(self, **options):
            observed["instances"] += 1
            observed["patches"].append(options.get("patches", ()))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            observed["closed"] += 1

        def run(self, prompt, session_id=None):
            observed["session_ids"].append(session_id)
            sfile = profile_dir / "sessions" / str(session_id) / "session.v3.jsonl.zstd"
            sfile.parent.mkdir(parents=True, exist_ok=True)
            sfile.write_bytes(_zstd_compress_jsonl([
                {"type": "session", "id": str(session_id), "cwd": str(profile_dir)},
                {"seq": 0, "type": "turn/start"},
                {"seq": 1, "type": "turn/end"},
            ]))
            return SimpleNamespace(final_response="ok", finish_reason="stop", events=[])

    mod = types.ModuleType("deepseek_harness")
    mod.DeepSeekHarness = SDK
    monkeypatch.setitem(sys.modules, "deepseek_harness", mod)
    return observed


def test_dsh_prepare_fresh_session_epochs_restore_cleanup_and_trace_export(tmp_path, monkeypatch):
    profile = tmp_path / "harness" / "dsh" / "profile"
    observed = _install_fake_dsh_sdk(monkeypatch, profile)

    # Start with native_session_restore active to verify restore cleanup on reset.
    ckpt_src = tmp_path / "ckpt_session"
    ckpt_src.mkdir(parents=True)
    (ckpt_src / "session.v3.jsonl.zstd").write_bytes(b"restored\n")
    monkeypatch.setattr(
        "multivac_rsi.runner.dsh_restore.native_restore_patch",
        lambda prof, wd, restore: prof / "restore_patch.py",
    )

    harness = DshHarness()
    bridge = HarnessAdapterBridge(harness)
    harness.start(workdir=tmp_path, config={"native_session_restore": {"session_id": "dsh-sid", "path": str(ckpt_src)}})
    try:
        assert harness.run_turn("turn 1", session_id="dsh-sid").status == "ok"
        assert observed["session_ids"] == ["dsh-sid"]
        assert harness._native_restore_patch is not None

        # Forward via HarnessAdapterBridge.prepare_fresh_session!
        bridge.prepare_fresh_session("dsh-sid")
        assert harness._native_restore is None
        assert harness._native_restore_patch is None
        assert harness._sdk_context is None
        assert observed["closed"] == 1

        epochs_file = profile / "multivac_dsh_epochs.json"
        assert epochs_file.is_file()
        assert (epochs_file.stat().st_mode & 0o777) == 0o600
        assert json.loads(epochs_file.read_text(encoding="utf-8")) == {"dsh-sid": 1}

        assert harness.run_turn("turn 2", session_id="dsh-sid").status == "ok"
        assert observed["session_ids"] == ["dsh-sid", "dsh-sid-r1"]

        # Fresh DshHarness instance reads persisted epoch from disk.
        harness.stop()
        restarted = DshHarness()
        restarted.start(workdir=tmp_path, config={})
        try:
            assert restarted.run_turn("turn 3", session_id="dsh-sid").status == "ok"
            assert observed["session_ids"][-1] == "dsh-sid-r1"

            sources = restarted.trace_sources("dsh-sid")
            labels = [src.label for src in sources]
            assert "native/session.jsonl" in labels
            assert "native/session-r1.jsonl" in labels
            assert len(labels) == len(set(labels))

            receipt = export_native_trace(
                restarted,
                session_id="dsh-sid",
                destination=tmp_path / "trace.tar.gz",
                spec=AgentEvidenceSpec(native_trace="required", native_checkpoint="disabled", max_bytes=1024 * 1024),
            )
            assert receipt["ok"] is True
            with tarfile.open(tmp_path / "trace.tar.gz", "r:gz") as archive:
                archived_labels = set(archive.getnames())
            assert {"native/session.jsonl", "native/session-r1.jsonl"} <= archived_labels
        finally:
            restarted.stop()
    finally:
        harness.stop()

    # Symlinked epochs file must be refused.
    epochs_file = profile / "multivac_dsh_epochs.json"
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    epochs_file.unlink()
    epochs_file.symlink_to(outside)
    sym_harness = DshHarness()
    sym_harness.start(workdir=tmp_path, config={})
    try:
        with pytest.raises(ValueError, match="symlink"):
            sym_harness.prepare_fresh_session("dsh-sid")
    finally:
        sym_harness.stop()


def _zstd_compress_jsonl(rows: list[dict]) -> bytes:
    payload = ("\n".join(json.dumps(row) for row in rows) + "\n").encode("utf-8")
    lib = _zstd_library()
    lib.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
    lib.ZSTD_compressBound.restype = ctypes.c_size_t
    lib.ZSTD_compress.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    lib.ZSTD_compress.restype = ctypes.c_size_t
    lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
    lib.ZSTD_isError.restype = ctypes.c_uint
    bound = lib.ZSTD_compressBound(len(payload))
    buf = ctypes.create_string_buffer(bound)
    written = lib.ZSTD_compress(buf, bound, payload, len(payload), 1)
    assert not lib.ZSTD_isError(written)
    return buf.raw[:written]


def _write_zstd_session(profile_dir: Path, session_id: str, cwd: Path, seq_count: int = 2) -> Path:
    rows: list[dict] = [
        {"type": "session", "version": 3, "id": session_id, "cwd": str(cwd), "delegationDepth": 0},
        {"type": "turn/start", "seq": 0},
    ]
    for seq in range(1, seq_count):
        rows.append({"type": "tool/result", "seq": seq, "data": {"ok": True}})
    rows.append({"type": "turn/end", "seq": seq_count})
    sfile = profile_dir / "sessions" / "day" / session_id / "session.v3.jsonl.zstd"
    sfile.parent.mkdir(parents=True, exist_ok=True)
    sfile.write_bytes(_zstd_compress_jsonl(rows))
    return sfile


def test_dsh_reset_session_preserves_native_checkpoint_export_validate_and_restore(tmp_path, monkeypatch):
    work0 = tmp_path / "work0"
    work0.mkdir()
    profile0 = work0 / "harness" / "dsh" / "profile"
    observed = {"instances": 0, "closed": 0, "session_ids": [], "patches": []}

    class SDK:
        def __init__(self, **options):
            observed["instances"] += 1
            observed["patches"].append(options.get("patches", ()))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            observed["closed"] += 1

        def run(self, prompt, session_id=None):
            observed["session_ids"].append(session_id)
            active_prof = Path(observed.get("profile_dir") or profile0)
            active_wd = Path(observed.get("workdir") or work0)
            _write_zstd_session(active_prof, str(session_id), active_wd)
            return SimpleNamespace(final_response="ok", finish_reason="stop", events=[])

    mod = types.ModuleType("deepseek_harness")
    mod.DeepSeekHarness = SDK
    monkeypatch.setitem(sys.modules, "deepseek_harness", mod)

    harness = DshHarness()
    bridge = HarnessAdapterBridge(harness)
    harness.start(workdir=work0, config={})
    try:
        assert bridge.active_session_id("agent") == "agent"
        assert harness.run_turn("epoch 0", session_id="agent").status == "ok"
        assert observed["session_ids"] == ["agent"]
        assert harness._sdk_context is not None

        # Must-change B: prepare_fresh_session unconditionally closes & clears _sdk_context even without _native_restore.
        bridge.prepare_fresh_session("agent")
        assert harness._sdk_context is None
        assert harness._sdk is None
        assert harness._sdk_options is None
        assert observed["closed"] == 1
        assert bridge.active_session_id("agent") == "agent-r1"

        assert harness.run_turn("epoch 1", session_id="agent").status == "ok"
        assert observed["session_ids"] == ["agent", "agent-r1"]
        assert observed["instances"] == 2

        ckpt_r1 = tmp_path / "ckpt_r1.tar.gz"
        receipt_r1 = export_native_checkpoint(harness, session_id="agent", destination=ckpt_r1, max_bytes=1024 * 1024)
        assert receipt_r1["session_id"] == "agent-r1"
        verified_r1 = validate_native_checkpoint(ckpt_r1, session_id="agent", max_bytes=1024 * 1024)
        assert verified_r1 == receipt_r1

        # Fresh worker restores epoch-1 checkpoint agent-r1 and runs with base session_id="agent".
        work1 = tmp_path / "work1"
        work1.mkdir()
        profile1 = work1 / "harness" / "dsh" / "profile"
        installed_r1 = install_native_checkpoint(ckpt_r1, profile=profile1, session_id="agent", max_bytes=1024 * 1024)
        assert installed_r1["session_id"] == "agent-r1"

        observed["profile_dir"] = profile1
        observed["workdir"] = work1
        restored_h1 = DshHarness()
        restored_h1.start(workdir=work1, config={"native_session_restore": installed_r1})
        try:
            assert restored_h1.active_session_id("agent") == "agent-r1"
            assert HarnessAdapterBridge(restored_h1).active_session_id("agent") == "agent-r1"
            res_r1 = restored_h1.run_turn("resume r1", session_id="agent")
            assert res_r1.status == "ok"
            assert observed["session_ids"][-1] == "agent-r1"
            assert restored_h1._native_restore_patch is not None
        finally:
            restored_h1.stop()

        # Advance harness to epoch 2 (agent-r2), export, and restore directly onto a fresh worker WITHOUT agent-r1 on disk!
        observed["profile_dir"] = profile0
        observed["workdir"] = work0
        bridge.prepare_fresh_session("agent")
        assert bridge.active_session_id("agent") == "agent-r2"
        assert harness.run_turn("epoch 2", session_id="agent").status == "ok"
        ckpt_r2 = tmp_path / "ckpt_r2.tar.gz"
        receipt_r2 = export_native_checkpoint(harness, session_id="agent", destination=ckpt_r2, max_bytes=1024 * 1024)
        assert receipt_r2["session_id"] == "agent-r2"
        assert validate_native_checkpoint(ckpt_r2, session_id="agent", max_bytes=1024 * 1024) == receipt_r2
    finally:
        harness.stop()

    work2 = tmp_path / "work2"
    work2.mkdir()
    profile2 = work2 / "harness" / "dsh" / "profile"
    installed_r2 = install_native_checkpoint(ckpt_r2, profile=profile2, session_id="agent", max_bytes=1024 * 1024)
    assert installed_r2["session_id"] == "agent-r2"
    assert not (profile2 / "sessions" / "day" / "agent-r1").exists()

    observed["profile_dir"] = profile2
    observed["workdir"] = work2
    restored_h2 = DshHarness()
    restored_h2.start(workdir=work2, config={"native_session_restore": installed_r2})
    try:
        assert restored_h2.active_session_id("agent") == "agent-r2"
        res_r2 = restored_h2.run_turn("resume r2", session_id="agent")
        assert res_r2.status == "ok"
        assert observed["session_ids"][-1] == "agent-r2"
    finally:
        restored_h2.stop()

    # Reject unrelated session restore in _run_engine even with valid epoch checks.
    work_bad = tmp_path / "work_bad"
    work_bad.mkdir()
    profile_bad = work_bad / "harness" / "dsh" / "profile"
    installed_other = install_native_checkpoint(ckpt_r2, profile=profile_bad, session_id="agent", max_bytes=1024 * 1024)
    bad_harness = DshHarness()
    bad_harness.start(workdir=work_bad, config={"native_session_restore": installed_other})
    try:
        bad_turn = bad_harness.run_turn("wrong base sid", session_id="other-session")
        assert bad_turn.status == "error"
        assert "identity" in (bad_turn.error or "")
    finally:
        bad_harness.stop()

    # validate_native_checkpoint must strictly reject agent-r0 and other-session.
    prof_r0 = tmp_path / "prof_r0"
    _write_zstd_session(prof_r0, "agent-r0", work0)
    fake_h_r0 = SimpleNamespace(
        capabilities=lambda: SimpleNamespace(native_checkpoint_export=True),
        active_session_id=lambda _sid: "agent-r0",
        trace_sources=lambda _sid: (),
    )
    with pytest.raises(TraceEvidenceError, match="identity"):
        export_native_checkpoint(fake_h_r0, session_id="agent", destination=tmp_path / "bad_r0.tar.gz", max_bytes=1024 * 1024)

    # Build a checkpoint archive claiming agent-r0 directly and verify validate_native_checkpoint rejects it.
    h_r0_src = DshHarness()
    work_r0 = tmp_path / "work_r0"
    work_r0.mkdir()
    _write_zstd_session(work_r0 / "harness" / "dsh" / "profile", "agent-r0", work_r0)
    h_r0_src.start(workdir=work_r0, config={})
    try:
        ckpt_r0 = tmp_path / "ckpt_r0.tar.gz"
        export_native_checkpoint(h_r0_src, session_id="agent-r0", destination=ckpt_r0, max_bytes=1024 * 1024)
    finally:
        h_r0_src.stop()
    with pytest.raises(TraceEvidenceError, match="identity"):
        validate_native_checkpoint(ckpt_r0, session_id="agent", max_bytes=1024 * 1024)
    with pytest.raises(TraceEvidenceError, match="identity"):
        validate_native_checkpoint(ckpt_r1, session_id="other-session", max_bytes=1024 * 1024)


def test_run_owned_session_reviewing_park_honors_reset_session(tmp_path):
    from multivac_rsi.iteration_stop import IterationStop
    from multivac_rsi.runner.harness import HarnessTurnResult
    from multivac_rsi.runner.own_loop import run_owned_session

    (tmp_path / ".rsi").mkdir(parents=True, exist_ok=True)
    prompts_seen = []
    fresh_calls = []

    class _StubHarness:
        def prepare_fresh_session(self, session_id=None):
            fresh_calls.append(session_id)

        def run_turn(self, prompt, *, session_id=None):
            prompts_seen.append(prompt)
            if len(prompts_seen) == 1:
                (tmp_path / ".rsi" / "agent_next.json").write_text(
                    json.dumps({"prompt": "old continuation"}), encoding="utf-8"
                )
            return HarnessTurnResult(messages=(), status="ok")

    progress_calls = [0]

    def progress():
        progress_calls[0] += 1
        if progress_calls[0] == 1:
            return {
                "completed_attempts": 1,
                "layer_above": {"state": "reviewing", "round": 1, "seq": 1},
            }
        return {
            "completed_attempts": 2,
            "selected_attempt_id": "att-2",
        }

    hold_calls = []

    def layer_hold(stated=None):
        hold_calls.append(stated)
        return {"notice": "[platform notice] new harness v002", "reset_session": True}

    report = run_owned_session(
        _StubHarness(),
        prompt="ORIGINAL TASK BRIEF",
        workdir=tmp_path,
        session_id="agent",
        stop=IterationStop(mode="attempts", max_attempts=2, min_attempts=1),
        progress_reader=progress,
        layer_hold=layer_hold,
    )
    assert report["stop"] == "selected"
    assert fresh_calls == ["agent"]
    assert len(hold_calls) == 1
    assert len(prompts_seen) == 2
    assert prompts_seen[1] == "ORIGINAL TASK BRIEF\n\n[platform notice] new harness v002"
    traj = (tmp_path / ".rsi" / "harness_trajectory.jsonl").read_text(encoding="utf-8")
    assert "layer_session_reset" in traj
