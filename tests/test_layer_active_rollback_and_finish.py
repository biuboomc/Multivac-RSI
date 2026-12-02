"""Tests for Batch 58 Track 58-B: active-uncommitted rollback, finish interrupt, and upper-exhausted policies."""
from __future__ import annotations

import hashlib
import io
import json
import tarfile
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import make_task
from fakes import FakeGpuBackend
from multivac_rsi.child_runs import ChildRunError
from multivac_rsi.compute.lease import ExecResult, LeaseRejected, LeaseSpec, Role
from multivac_rsi.controller_stop import _STOP
from multivac_rsi.detached_session import LAYER_ACTIVE_UNRESPONSIVE_S, LAYER_IDLE_UNRESPONSIVE_S
from multivac_rsi.host import Host
from multivac_rsi.layer_link import AgentProfile, BaseLayerAction, LayerError, LayerLink
from multivac_rsi.loop_operations.layer import (
    DEFAULT_ON_UPPER_EXHAUSTED,
    LAYER_SETTINGS,
    UPPER_EXHAUSTED_POLICIES,
    LayerCoordinator,
    __all__ as LAYER_ALL,
    declare,
)
from multivac_rsi.task_setup import DefaultTaskSetup
from multivac_rsi.trace_retention import CHECKPOINT_SNAPSHOT_REL
from test_run_config import setup_config, worker_settings


def _write_dsh_checkpoint(
    path: Path, *, session_id: str = "layer-sid", workdir: str = "/workspace", minimum_seq: int = 3, tag: str = "v1"
) -> tuple[Path, dict]:
    records = [
        {"type": "session", "id": session_id, "version": 3, "cwd": workdir},
        {"type": "user/message", "seq": 0, "data": {"source": {"kind": "user"}, "content": [{"type": "text", "text": f"opening-{tag}"}]}},
        {"type": "turn/start", "seq": 1},
        {"type": "turn/end", "seq": 2},
    ]
    for seq in range(3, minimum_seq):
        records.append({"type": "turn/note", "seq": seq, "tag": tag})
    data = ("\n".join(json.dumps(row) for row in records) + "\n").encode("utf-8")
    rel = f"sessions/day/{session_id}/session.v3.jsonl.zstd"
    manifest = {
        "schema_version": "multivac_rsi.native_checkpoint.v1",
        "engine": "dsh",
        "session_id": session_id,
        "format": "dsh_native_text",
        "session_relative_path": rel,
        "session_sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "minimum_seq": minimum_seq,
        "cwd": workdir,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as archive:
        for name, blob in [("manifest.json", (json.dumps(manifest) + "\n").encode("utf-8")), (rel, data)]:
            entry = tarfile.TarInfo(name)
            entry.size = len(blob)
            archive.addfile(entry, io.BytesIO(blob))
    return path, manifest


class _StubChild:
    def __init__(self, child_id: str, run_dir: Path):
        self.id = child_id
        self.run_dir = Path(run_dir)
        self.state = "running"
        self.returncode = None
        self.result: dict = {}
        self.usage: dict = {}
        self.harness_sha256 = "abc"
        self.started_at = 1.0
        self.ended_at = None

    def record(self) -> dict:
        return {
            "schema_version": "multivac_rsi.child_run.v1",
            "child_id": self.id,
            "purpose": "layer",
            "state": self.state,
            "harness_sha256": self.harness_sha256,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "returncode": self.returncode,
            "pid": None,
            "result": self.result,
            "usage": self.usage,
            "run_dir": str(self.run_dir),
        }


class _StubService:
    def __init__(self, tmp_path: Path):
        self.child_dir = tmp_path / "child_run"
        (self.child_dir / "control").mkdir(parents=True, exist_ok=True)
        self.child = _StubChild("lower-1", self.child_dir)
        self.status_payload: dict = {"layer": {"rounds": [], "boundary": {"state": "idle"}}}
        self.calls: list[tuple[str, dict]] = []
        self.fail_patch = False
        self.closed = False

    def start(self, **kwargs):
        return {"lower_id": self.child.id}

    def get(self, child_id: str):
        assert child_id == self.child.id
        return self.child

    def token_of(self, child_id: str):
        return "tok-1"

    def close(self):
        self.closed = True

    def control(self, child_id: str):
        svc = self

        class _Ctrl:
            def call(self, op: str, **fields):
                svc.calls.append((op, dict(fields)))
                if op == "status":
                    return svc.status_payload
                if op == "layer_claim":
                    return {"claimed": True}
                if op == "layer_apply_patch" and svc.fail_patch:
                    raise ChildRunError("conflict", "conflict")
                if op == "layer_apply_patch":
                    patch = fields.get("patch") or {}
                    if patch.get("kind") == "observation_channel":
                        return {"version": "o001", "digest": "odig", "channels": ["c1"], "state": "ok"}
                    return {"loop": {}, "digest": "ldig", "base_version": "b0", "next_version": "l1", "ops": 1}
                return {"ok": True}

        return _Ctrl()


def _make_coord(
    tmp_path: Path,
    host: Host,
    *,
    service=None,
    link: LayerLink | None = None,
    settings: dict | None = None,
    activation_timeout_s: float = 30.0,
    poll_s: float = 0.05,
    final_review: bool = False,
) -> LayerCoordinator:
    lower_harness = tmp_path / "lower_harness"
    lower_harness.mkdir(parents=True, exist_ok=True)
    (lower_harness / "AGENTS.md").write_text("# initial harness\n", encoding="utf-8")
    cfg = {"activation": {"plugin": "schedule", "options": {"every": 1}}, "activation_timeout_s": activation_timeout_s, **(settings or {})}
    coord = LayerCoordinator(
        host,
        structure=declare([cfg]),
        index=1,
        level=1,
        origin=0,
        service=service or _StubService(tmp_path),
        lower_harness=lower_harness,
        workspace=tmp_path / "coord_ws",
        profile=AgentProfile(host, "dsh", None),
        link=link,
        poll_s=poll_s,
        final_review=final_review,
    )
    coord.versions.add(lower_harness, round_=0, kind="initial", note="init", author="test")
    coord.lower_id = "lower-1"
    return coord


# ---------------------------------------------------------------------------
# 1. LayerLink.release_for_finish / release / BaseLayerAction.call("resume")
# ---------------------------------------------------------------------------
def test_release_for_finish_releases_held_round_and_updates_released_round_and_seq(tmp_path):
    host = Host.create(make_task(strict=False), FakeGpuBackend(), tmp_path / "run")
    try:
        link = LayerLink(host, AgentProfile(host, "dsh", None))
        opened = link.open_boundary(3)
        assert opened["kind"] == "round"
        assert link.released_round == 0

        assert link.release_for_finish() is True
        assert link.boundary["state"] == "released"
        assert link.boundary["released_by"] == "operator_finish"
        assert link.released_round == 3
        assert link.released_seq >= opened["seq"]

        waited = link.wait_release(3, 0.05, seq=None)
        assert waited is not None and waited["released_by"] == "operator_finish"

        late = link.release(round_=3, notice="late", seq=None)
        assert late == {"released": 3, "already": "operator_finish"}
    finally:
        host.close()


def test_release_for_finish_releases_held_idle_and_late_release_is_benign(tmp_path):
    host = Host.create(make_task(strict=False), FakeGpuBackend(), tmp_path / "run")
    try:
        link = LayerLink(host, AgentProfile(host, "dsh", None))
        link.released_round = 2
        idle = link.open_idle_boundary({"idle_rounds": 1}, "stuck")
        assert idle is not None and idle["kind"] == "idle"
        seq = idle["seq"]

        assert link.release_for_finish() is True
        assert link.released_round == 2
        assert link.released_seq >= seq
        assert link.wait_release(2, 0.05, seq=seq) is not None

        late = link.release(round_=2, notice="too late", seq=seq)
        assert late == {"released": 2, "seq": seq, "already": "operator_finish"}
    finally:
        host.close()


def test_base_layer_action_resume_releases_round_boundary_on_finish_request(tmp_path, monkeypatch):
    host = Host.create(make_task(strict=False), FakeGpuBackend(), tmp_path / "run")
    try:
        link = LayerLink(host, AgentProfile(host, "dsh", None))
        broker = SimpleNamespace(
            finish_request=lambda: {"schema_version": "multivac_rsi.finish_request.v1", "reason": "operator_finish"},
            rounds=lambda: [{"round": 1}],
        )
        monkeypatch.setattr(host, "evaluation_session", lambda: broker)
        action = BaseLayerAction(link, host)
        link.open_boundary(1)

        res = action.call("resume", {"round": 1, "timeout": 0.1})
        assert res["released"] is True
        assert res["round"] == 1
        assert res["notice"] == "operator finish"
        assert link.released_round == 1
    finally:
        host.close()


# ---------------------------------------------------------------------------
# 2. finish_request.json & interrupt_for_finish on LayerCoordinator
# ---------------------------------------------------------------------------
def test_finish_request_file_interrupts_activate_under_1s_and_skips_further_activations(tmp_path):
    host = Host.create(make_task(strict=False), FakeGpuBackend(), tmp_path / "run")
    try:
        svc = _StubService(tmp_path)
        coord = _make_coord(tmp_path, host, service=svc, activation_timeout_s=300.0, poll_s=5.0, final_review=True)
        coord.runner = coord._runner(coord.executed)

        started = threading.Event()
        done = threading.Event()

        def run_boundary():
            started.set()
            coord._boundary(1)
            done.set()

        t = threading.Thread(target=run_boundary, daemon=True)
        t.start()
        assert started.wait(2.0)
        deadline = time.monotonic() + 2.0
        while coord.current is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert coord.current is not None

        t0 = time.monotonic()
        ctrl_dir = host.run_dir / "control"
        ctrl_dir.mkdir(parents=True, exist_ok=True)
        (ctrl_dir / "finish_request.json").write_text(json.dumps({"reason": "operator_finish"}) + "\n", encoding="utf-8")
        assert done.wait(1.0), "_activate did not interrupt within 1s on finish_request.json"
        elapsed = time.monotonic() - t0
        assert elapsed < 1.0
        assert coord.current is None
        assert coord.handled_round == 1
        assert any(op == "layer_release" and fields.get("round") == 1 for op, fields in svc.calls)

        # Subsequent consult / boundary / idle / _lower_finished never open another activation
        assert coord.consult({"round": 2, "rounds": [], "idle": {"seq": 9}}, {}) is False
        coord._boundary(2)
        coord._idle_boundary({"seq": 9, "round": 2, "idle": {}})
        svc.child.state = "completed"
        coord._lower_finished(svc.child.record())
        assert coord.finished is True
        assert len(coord.activations) == 1
    finally:
        host.close()


def test_interrupt_for_finish_releases_link_and_wakes_coordinator(tmp_path):
    host = Host.create(make_task(strict=False), FakeGpuBackend(), tmp_path / "run")
    try:
        link = LayerLink(host, AgentProfile(host, "dsh", None))
        opened = link.open_boundary(1)
        coord = _make_coord(tmp_path, host, link=link)
        coord.interrupt_for_finish("operator_finish")
        assert coord._finish_requested() is True
        assert link.boundary["state"] == "released"
        assert link.released_round == 1
        assert link.released_seq >= opened["seq"]
        assert coord.consult({"round": 1, "rounds": [], "idle": {"seq": 1}}, {}) is False
    finally:
        host.close()


# ---------------------------------------------------------------------------
# 3. recovery_state, recovery_context, mutating paths, prepare_active_retry
# ---------------------------------------------------------------------------
def test_recovery_context_and_state_transitions_and_fail_closed(tmp_path):
    host = Host.create(make_task(strict=False), FakeGpuBackend(), tmp_path / "run")
    try:
        coord = _make_coord(tmp_path, host, activation_timeout_s=10.0)
        coord._current_boundary_seq = 7
        assert coord.recovery_state() == "idle_initial"
        assert coord.recovery_context()["completed_activations"] == 0

        # Untracked manual dict fails closed to "active"
        with coord._cond:
            coord.current = {"id": "a001", "state": "open"}
        assert coord.recovery_state() == "active"
        with coord._cond:
            coord.current = None

        # Open real a001 via _activate in background
        t = threading.Thread(target=lambda: coord._activate(1, "round"), daemon=True)
        t.start()
        deadline = time.monotonic() + 2.0
        while coord.current is None and time.monotonic() < deadline:
            time.sleep(0.01)
        ctx = coord.recovery_context()
        assert ctx["state"] == "active_uncommitted"
        assert ctx["activation_id"] == "a001"
        assert ctx["boundary_seq"] == 7
        assert ctx["round"] == 1
        assert ctx["completed_activations"] == 0
        assert ctx["committed"] is False
        assert ctx["side_effect_mutated"] is False

        # Mutated or committed fails closed to "active"
        with coord._cond:
            coord.current["side_effect_mutated"] = True
        assert coord.recovery_state() == "active"
        with coord._cond:
            coord.current["side_effect_mutated"] = False
            coord.current["committed"] = True
        assert coord.recovery_state() == "active"
        with coord._cond:
            coord.current["committed"] = False

        # Register pinner for a002, then close a001
        pinned_file = tmp_path / "pre_activation.tar.gz"
        _write_dsh_checkpoint(pinned_file, tag="a001-end")
        pinner_mode = {"kind": "valid"}

        def pinner():
            if pinner_mode["kind"] == "valid":
                return {"path": str(pinned_file), "accepted": {"session_id": "layer-sid"}}
            if pinner_mode["kind"] == "symlink":
                link_path = tmp_path / "sym_pre_activation.tar.gz"
                if not link_path.exists():
                    link_path.symlink_to(pinned_file)
                return {"path": str(link_path), "accepted": {"session_id": "layer-sid"}}
            return None

        coord.set_checkpoint_pinner(pinner)
        coord.pass_("no change needed")
        t.join(timeout=2.0)
        assert coord.recovery_state() == "idle_between"

        # a002 with valid pinned checkpoint -> active_uncommitted
        t2 = threading.Thread(target=lambda: coord._activate(2, "round"), daemon=True)
        t2.start()
        deadline = time.monotonic() + 2.0
        while coord.current is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert coord.recovery_state() == "active_uncommitted"
        coord.pass_("done a002")
        t2.join(timeout=2.0)

        # a003 with missing pinned checkpoint -> active (fail-closed)
        pinner_mode["kind"] = "none"
        t3 = threading.Thread(target=lambda: coord._activate(3, "round"), daemon=True)
        t3.start()
        deadline = time.monotonic() + 2.0
        while coord.current is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert coord.recovery_state() == "active"
        coord.pass_("done a003")
        t3.join(timeout=2.0)

        # a004 with symlinked pinned checkpoint -> active (fail-closed)
        pinner_mode["kind"] = "symlink"
        t4 = threading.Thread(target=lambda: coord._activate(4, "round"), daemon=True)
        t4.start()
        deadline = time.monotonic() + 2.0
        while coord.current is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert coord.recovery_state() == "active"
        coord.pass_("done a004")
        t4.join(timeout=2.0)
    finally:
        host.close()


def test_mutating_paths_track_side_effect_mutated_and_committed(tmp_path):
    host = Host.create(make_task(strict=False), FakeGpuBackend(), tmp_path / "run")
    try:
        svc = _StubService(tmp_path)
        coord = _make_coord(tmp_path, host, service=svc, activation_timeout_s=10.0)
        coord.lower_is_layer = False
        coord.lower_cycle = "configured_loop"
        coord.lower_object = "obj-1"

        # 1. commit() sets side_effect_mutated before layer_apply_harness
        seen_during_apply: list[bool] = []
        orig_ctrl = svc.control

        def spy_control(cid):
            inner = orig_ctrl(cid)

            class _Spy:
                def call(self, op, **fields):
                    if op == "layer_apply_harness":
                        seen_during_apply.append(bool(coord.current and coord.current.get("side_effect_mutated")))
                    return inner.call(op, **fields)

            return _Spy()

        svc.control = spy_control
        t1 = threading.Thread(target=lambda: coord._activate(1, "round"), daemon=True)
        t1.start()
        while coord.current is None:
            time.sleep(0.01)
        coord.commit("commit v001")
        t1.join(timeout=2.0)
        assert seen_during_apply == [True]
        assert coord.activations[-1]["committed"] is True
        assert coord.activations[-1]["side_effect_mutated"] is True

        # 2. commit_patch() restores side_effect_mutated when lower refuses atomically, sets committed on success
        t2 = threading.Thread(target=lambda: coord._activate(2, "round"), daemon=True)
        t2.start()
        while coord.current is None:
            time.sleep(0.01)
        loop_patch = {
            "schema_version": "multivac_rsi.loop_patch.v1",
            "base_version": "sha256:0000",
            "ops": [{"op": "set_options", "at": "change:evolve", "merge": {"k": 1}}],
        }
        svc.fail_patch = True
        with pytest.raises(LayerError):
            coord.commit_patch("stale", loop_patch)
        assert coord.current["side_effect_mutated"] is False
        assert coord.current["committed"] is False

        svc.fail_patch = False
        coord.commit_patch("good", loop_patch)
        t2.join(timeout=2.0)
        assert coord.activations[-1]["committed"] is True
        assert coord.activations[-1]["side_effect_mutated"] is True

        # 3. _commit_channel_patch() restores on ChildRunError, commits on success
        chan_patch = {
            "schema_version": "multivac_rsi.loop_patch.v1",
            "base_version": "sha256:0000",
            "ops": [{"op": "define_channel", "channel": {"name": "c1", "script": "x.py"}}],
        }
        t3 = threading.Thread(target=lambda: coord._activate(3, "round"), daemon=True)
        t3.start()
        while coord.current is None:
            time.sleep(0.01)
        svc.fail_patch = True
        with pytest.raises(LayerError):
            coord.commit_patch("bad chan", chan_patch)
        assert coord.current["side_effect_mutated"] is False
        svc.fail_patch = False
        coord.commit_patch("ok chan", chan_patch)
        t3.join(timeout=2.0)
        assert coord.activations[-1]["committed"] is True
        assert coord.activations[-1]["side_effect_mutated"] is True
    finally:
        host.close()


def test_prepare_active_retry_resets_state_restores_workdir_and_refuses_unsafe(tmp_path):
    host = Host.create(make_task(strict=False), FakeGpuBackend(), tmp_path / "run")
    try:
        link = LayerLink(host, AgentProfile(host, "dsh", None))
        held = link.open_boundary(4)
        coord = _make_coord(tmp_path, host, link=link, activation_timeout_s=10.0)
        coord.handled_round = 3
        coord.handled_seq = 9
        coord._current_boundary_seq = 10

        t = threading.Thread(target=lambda: coord._activate(4, "round"), daemon=True)
        t.start()
        while coord.current is None:
            time.sleep(0.01)

        first_msg = coord.await_activation(0.05)
        assert first_msg["state"] == "activation"
        full_brief = coord.current["brief"]
        assert first_msg["prompt"] == full_brief
        assert "a001" in coord._delivered

        # Mutate workdir & counters
        workdir = coord.workspace / coord.current["workdir"]
        (workdir / "AGENTS.md").write_text("# dirty edit\n", encoding="utf-8")
        (workdir / "extra_dirty.txt").write_text("junk\n", encoding="utf-8")
        coord.note_agent_operation("files")
        coord.turn_end(answered=True)
        coord.turn_end(answered=False, error_kind="upstream", error="503")

        res = coord.prepare_active_retry("a001", retry_number=1)
        assert res["activation_id"] == "a001"
        assert res["retry"] == 1
        assert "a001" not in coord._delivered
        assert coord.current["turns"] == 0
        assert coord.current["answered_turns"] == 0
        assert coord.current["agent_ops"] == 0
        assert coord.current["turn_errors"] == []
        assert len(coord.current["retried_attempts"]) == 1
        assert coord.current["retried_attempts"][0]["turns"] == 2

        # Pristine workdir restored, dirty file deleted
        assert (workdir / "AGENTS.md").read_text(encoding="utf-8") == "# initial harness\n"
        assert not (workdir / "extra_dirty.txt").exists()

        # Preserves boundary state
        assert coord.handled_round == 3
        assert coord.handled_seq == 9
        assert link.boundary["seq"] == held["seq"] and link.boundary["state"] == "held"

        # await_activation re-delivers FULL brief (not reminder)
        redelivered = coord.await_activation(0.05)
        assert redelivered["prompt"] == full_brief

        # Emits layer_activation_retry_scheduled
        events = [json.loads(line) for line in (host.run_dir / "monitor_trajectory.jsonl").read_text().splitlines()]
        assert any(e["event"] == "layer_activation_retry_scheduled" and e["activation"] == "a001" for e in events)

        # Refuses fail-closed if side_effect_mutated or committed
        with coord._cond:
            coord.current["side_effect_mutated"] = True
        with pytest.raises(ValueError):
            coord.prepare_active_retry("a001")
        with coord._cond:
            coord.current["side_effect_mutated"] = False
            coord.current["committed"] = True
        with pytest.raises(ValueError):
            coord.prepare_active_retry("a001")
        with coord._cond:
            coord.current["committed"] = False

        # Refuses symlink tampering fail-closed
        import shutil
        shutil.rmtree(workdir)
        evil = tmp_path / "evil_dir"
        evil.mkdir()
        workdir.symlink_to(evil)
        with pytest.raises(ValueError, match="symlink"):
            coord.prepare_active_retry("a001")
        workdir.unlink()
        coord.pass_("cleanup")
        t.join(timeout=2.0)
    finally:
        host.close()


# ---------------------------------------------------------------------------
# 4. on_upper_exhausted settings & enter_graceful_finish / enter_degrade_continue
# ---------------------------------------------------------------------------
def test_on_upper_exhausted_settings_validation():
    assert "on_upper_exhausted" in LAYER_SETTINGS
    assert UPPER_EXHAUSTED_POLICIES == ("graceful_finish", "degrade_continue", "abort")
    assert DEFAULT_ON_UPPER_EXHAUSTED == "graceful_finish"
    assert "UPPER_EXHAUSTED_POLICIES" in LAYER_ALL
    assert "DEFAULT_ON_UPPER_EXHAUSTED" in LAYER_ALL
    for valid in UPPER_EXHAUSTED_POLICIES:
        declare([{"on_upper_exhausted": valid}])
    with pytest.raises(ValueError, match="on_upper_exhausted"):
        declare([{"on_upper_exhausted": "invalid_policy"}])
    with pytest.raises(ValueError, match="on_upper_exhausted"):
        declare([{"on_upper_exhausted": 123}])


def test_enter_graceful_finish_signals_children_releases_boundary_and_waits(tmp_path):
    host = Host.create(make_task(strict=False), FakeGpuBackend(), tmp_path / "run")
    try:
        svc = _StubService(tmp_path)
        nested_ctrl = svc.child_dir / "children" / "l0" / "run" / "control"
        nested_ctrl.mkdir(parents=True, exist_ok=True)
        svc.status_payload = {"layer": {"rounds": [], "boundary": {"state": "held", "kind": "round", "round": 2, "seq": 5}}}
        coord = _make_coord(tmp_path, host, service=svc)

        def finish_child():
            time.sleep(0.05)
            svc.child.state = "completed"
            svc.child.result = {"ok": True, "stop": "operator_finished_selected"}

        threading.Thread(target=finish_child, daemon=True).start()
        rec = coord.enter_graceful_finish("window_budget_exhausted", exhaust_info={"total_replacements": 2}, wait_timeout_s=5.0)
        assert rec["state"] == "completed"
        assert (host.run_dir / "control" / "finish_request.json").is_file()
        child_req = json.loads((svc.child_dir / "control" / "finish_request.json").read_text(encoding="utf-8"))
        assert child_req["schema_version"] == "multivac_rsi.finish_request.v1"
        assert child_req["via"] == "upper_layer_exhausted"
        assert (nested_ctrl / "finish_request.json").is_file()
        assert any(op == "layer_release" and fields.get("round") == 2 and fields.get("notice") == "operator finish" for op, fields in svc.calls)
        events = [json.loads(line) for line in (host.run_dir / "monitor_trajectory.jsonl").read_text().splitlines()]
        assert any(e["event"] == "layer_upper_exhausted" and e["policy"] == "graceful_finish" for e in events)

        # Symlinked finish_request.json is refused fail-closed
        sym_req = svc.child_dir / "control" / "finish_request.json"
        sym_req.unlink()
        sym_req.symlink_to(tmp_path / "nonexistent_target")
        with pytest.raises(ValueError, match="symlink"):
            coord.enter_graceful_finish("window_budget_exhausted", wait_timeout_s=0.2)
    finally:
        host.close()


def test_enter_degrade_continue_closes_open_act_and_auto_releases_boundaries(tmp_path):
    host = Host.create(make_task(strict=False), FakeGpuBackend(), tmp_path / "run")
    try:
        svc = _StubService(tmp_path)
        coord = _make_coord(
            tmp_path, host, service=svc, settings={"on_upper_exhausted": "degrade_continue"},
            activation_timeout_s=300.0, poll_s=0.02, final_review=True,
        )
        coord.runner = coord._runner(coord.executed)

        # Simulate L0 holding round 1 -> coordinator opens a001 -> degrade_continue triggers -> L0 advances round 2 + idle 3 -> completes
        step = {"phase": 1}
        orig_ctrl = svc.control

        def dyn_ctrl(cid):
            inner = orig_ctrl(cid)

            class _Dyn:
                def call(self, op, **fields):
                    if op == "status":
                        if step["phase"] == 1:
                            return {"layer": {"rounds": [{"round": 1}], "boundary": {"state": "held", "kind": "round", "round": 1, "seq": 1}}}
                        if step["phase"] == 2:
                            return {"layer": {"rounds": [{"round": 1}, {"round": 2}], "boundary": {"state": "held", "kind": "round", "round": 2, "seq": 2}}}
                        if step["phase"] == 3:
                            return {"layer": {"rounds": [{"round": 1}, {"round": 2}], "boundary": {"state": "held", "kind": "idle", "round": 2, "seq": 3, "idle": {"idle_rounds": 1}}}}
                        return {"layer": {"rounds": [], "boundary": {"state": "idle"}}}
                    res = inner.call(op, **fields)
                    if op == "layer_release":
                        if fields.get("round") == 1 and fields.get("seq") is None:
                            step["phase"] = 2
                        elif fields.get("round") == 2 and fields.get("seq") is None:
                            step["phase"] = 3
                        elif fields.get("seq") == 3:
                            step["phase"] = 4
                            svc.child.state = "completed"
                            svc.child.result = {"ok": True, "stop": "selected"}
                    return res

            return _Dyn()

        svc.control = dyn_ctrl
        coord._thread = threading.Thread(target=coord._run, daemon=True)
        coord._thread.start()

        deadline = time.monotonic() + 2.0
        while coord.current is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert coord.current is not None and coord.current["id"] == "a001"

        rec = coord.enter_degrade_continue("window_budget_exhausted", wait_timeout_s=5.0)
        coord._thread.join(timeout=2.0)
        assert rec["state"] == "completed"
        assert coord.finished is True
        # Only a001 was ever opened; round 2 and idle 3 auto-released with 0 activations and no final_review
        assert len(coord.activations) == 1
        assert any(op == "layer_release" and fields.get("round") == 2 and fields.get("seq") is None for op, fields in svc.calls)
        assert any(op == "layer_release" and fields.get("seq") == 3 for op, fields in svc.calls)
        events = [json.loads(line) for line in (host.run_dir / "monitor_trajectory.jsonl").read_text().splitlines()]
        assert any(e["event"] == "layer_degraded" and e["policy"] == "degrade_continue" for e in events)
    finally:
        host.close()


# ---------------------------------------------------------------------------
# 5. run_config.py integration (_on_session_replacing, _unresponsive_timeout_s, _on_recovery_exhausted)
# ---------------------------------------------------------------------------
class _RetainedBackend(FakeGpuBackend):
    def __init__(self, root: Path):
        super().__init__()
        self.workspace = Path(root) / "run" / "retained-ws"
        self.prepared: list[str] = []

    def capabilities(self):
        return replace(super().capabilities(), retained_workspace_restore=True)

    def host_mount_path(self, handle):
        return self.workspace

    def agent_mount_path(self, handle):
        return "/workspace/mount_space"

    def prepare_workspace_restore(self, path, role):
        self.prepared.append(getattr(role, "value", str(role)))

    def provision(self, req):
        self.workspace.mkdir(parents=True, exist_ok=True)
        return super().provision(req)


class _LayerSetup(DefaultTaskSetup):
    plugin = SimpleNamespace(is_layer=True)
    evaluation_binding = "worker_ready"

    def __init__(self, coordinator=None):
        self._coordinator = coordinator
        self.workspace = None

    def prepare_agent(self, host, package):
        stage = host.run_dir / "agent_stage"
        rsi = stage / ".rsi"
        rsi.mkdir(parents=True, exist_ok=True)
        (rsi / "inventory.json").write_text(json.dumps({"layer": {"role": "layer"}}) + "\n", encoding="utf-8")
        (rsi / "opening_brief.md").write_text("upper brief\n", encoding="utf-8")
        (rsi / "run_intent.json").write_text("{}\n", encoding="utf-8")
        return stage

    def bind_worker(self, host, package, compute, lease):
        from multivac_rsi.eval_broker import EvalBroker
        from multivac_rsi.layer_link import LayerAction
        from multivac_rsi.task_setups.submission_workspace import publish_submission_workspace, resolve_submission_workspace
        mount, public = resolve_submission_workspace(host, compute, lease)
        publish_submission_workspace(host.run_dir / "agent_stage", public, staging_prefix=".")
        self.workspace = mount
        host.bind_eval_session(broker=EvalBroker.open_from_package(
            package, workroot=mount, run_dir=host.run_dir / "heval",
            journal=host.trajectory_journal(), resume=host.resumed))
        host.bind_layer_action(LayerAction(self._coordinator))

    def rebind_worker(self, host, package, compute, lease):
        return compute.host_mount_path(lease)

    def finalize(self, host, package, report):
        return {"ok": True, "stop": report.get("stop")}


def _setup_layer_run_config(tmp_path: Path, monkeypatch, *, policy: str = "graceful_finish", driver_fn=None):
    _STOP.clear()
    path, raw = setup_config(tmp_path)
    task_path = tmp_path / "package" / "task.json"
    task_spec = json.loads(task_path.read_text(encoding="utf-8"))
    task_spec["budget"]["wall_s"] = 5000
    task_spec.setdefault("extra", {})["placement_timeout_s"] = 60
    task_path.write_text(json.dumps(task_spec), encoding="utf-8")

    raw["agent"].update(
        harness="dsh",
        session_id="layer-sid",
        timeout_s=3600,
        transport="compute_worker",
        worker=worker_settings(),
        evidence={"native_trace": "disabled", "native_checkpoint": "required", "max_bytes": 65536},
    )
    plugin_name = f"layer-b58b-{policy}"
    raw["task_setup"] = {"plugin": plugin_name}
    path.write_text(json.dumps(raw), encoding="utf-8")

    holder: dict = {"coord": None, "backend": None, "host": None, "svc": _StubService(tmp_path)}

    class _TestSetup(_LayerSetup):
        def bind_worker(self, host, package, compute, lease):
            holder["host"] = host
            if self._coordinator is None:
                self._coordinator = _make_coord(
                    tmp_path, host, service=holder["svc"], settings={"on_upper_exhausted": policy},
                    activation_timeout_s=30.0, poll_s=0.02,
                )
                holder["coord"] = self._coordinator
            super().bind_worker(host, package, compute, lease)

    class _Entry:
        name = plugin_name

        def load(self):
            return _TestSetup

    monkeypatch.setattr("multivac_rsi.plugin_reference.metadata.entry_points", lambda: {"multivac_rsi.task_setups": [_Entry()]})
    monkeypatch.setattr(
        "multivac_rsi.compute.resolver.ComputeBackendResolver.create",
        lambda _r, _o: (holder.__setitem__("backend", _RetainedBackend(tmp_path)) or holder["backend"]),
    )
    monkeypatch.setattr("multivac_rsi.runner.native_checkpoint._decode", lambda raw_bytes, *a: raw_bytes)

    def fake_worker(
        host, spec, worker, *, stage_dir, on_ready=None, on_reacquired=None, on_replacing=None,
        on_session_replacing=None, on_recovery_exhausted=None, unresponsive_timeout_s=None,
        is_worker_live=None, finalize_context=None, **kwargs,
    ):
        compute = host.host_compute()
        lease = compute.request(LeaseSpec(role=Role.AGENT, image=worker["image"], timeout_s=spec.timeout_s))
        compute.wait(lease, timeout_s=5.0)
        on_ready(compute, lease)
        return driver_fn(
            host=host, spec=spec, compute=compute, lease=lease, stage_dir=stage_dir,
            on_replacing=on_replacing, on_reacquired=on_reacquired,
            on_session_replacing=on_session_replacing, on_recovery_exhausted=on_recovery_exhausted,
            unresponsive_timeout_s=unresponsive_timeout_s, holder=holder,
        )

    monkeypatch.setattr("multivac_rsi.agent_worker.run_configured_worker", fake_worker)
    return path, holder


def test_run_config_active_uncommitted_a001_and_a002_pinned_ckpt_and_retry_cap(tmp_path, monkeypatch):
    results: dict = {}

    def driver(*, host, spec, compute, lease, stage_dir, on_replacing, on_reacquired,
               on_session_replacing, on_recovery_exhausted, unresponsive_timeout_s, holder):
        coord: LayerCoordinator = holder["coord"]
        # idle_initial -> LAYER_IDLE_UNRESPONSIVE_S
        results["idle_initial_timeout"] = unresponsive_timeout_s()

        # Open a001 in background
        coord._current_boundary_seq = 1
        t1 = threading.Thread(target=lambda: coord._activate(1, "round"), daemon=True)
        t1.start()
        while coord.current is None:
            time.sleep(0.01)

        results["active_uncommitted_timeout"] = unresponsive_timeout_s()

        # Write a mid-a001 streamed snapshot -- MUST be ignored!
        snap = host.run_dir / "agent_process" / "native_checkpoint" / CHECKPOINT_SNAPSHOT_REL
        _write_dsh_checkpoint(snap, session_id="layer-sid", tag="mid-a001-torn")

        # Per-activation retry cap exceeded -> raises with recovery_reason & activation_key BEFORE _on_replacing!
        with pytest.raises(ValueError, match="exhausted per-activation retry limit") as exc_info:
            on_session_replacing(compute, {
                "stage_dir": stage_dir,
                "evidence_dir": host.run_dir / "agent_process",
                "activation_retries": {"a001:1": 2},
                "activation_max_retries": 2,
                "attempt": 3,
                "error": LeaseRejected("gone", "state"),
            })
        assert getattr(exc_info.value, "recovery_reason", None) == "activation_retry_exhausted"
        assert getattr(exc_info.value, "activation_key", None) == "a001:1"
        assert holder["backend"].prepared == []

        # Clean a001 recovery -> opening_sent=False, native_session_restore=None
        compute.release(lease)
        patch1 = on_session_replacing(compute, {
            "stage_dir": stage_dir,
            "evidence_dir": host.run_dir / "agent_process",
            "activation_retries": {"a001:1": 0},
            "activation_max_retries": 2,
            "attempt": 1,
            "recovery_budget": {
                "replacements_in_window": 1, "window_s": 3600.0,
                "total_replacements": 1, "max_total_replacements": 20,
            },
            "error": LeaseRejected("gone", "state"),
        })
        results["patch1"] = patch1
        patch1["prepare_active_retry"]()
        lease2 = compute.request(LeaseSpec(role=Role.AGENT, image="registry.example/agent@sha256:" + "a" * 64, timeout_s=spec.timeout_s)); compute.wait(lease2, timeout_s=5.0)
        on_reacquired(compute, lease2)

        # Complete a001 -> pins pre_activation.tar.gz from snap (tag=a001-clean)
        _, clean_manifest = _write_dsh_checkpoint(snap, session_id="layer-sid", tag="a001-clean")
        results["clean_sha"] = clean_manifest["session_sha256"]
        coord.pass_("a001 complete")
        t1.join(timeout=2.0)
        results["idle_between_timeout"] = unresponsive_timeout_s()

        # Open a002 -> pre_activation.tar.gz is pinned with clean_sha; now overwrite stream with torn a002!
        coord._current_boundary_seq = 2
        t2 = threading.Thread(target=lambda: coord._activate(2, "round"), daemon=True)
        t2.start()
        while coord.current is None:
            time.sleep(0.01)
        _, torn_manifest = _write_dsh_checkpoint(snap, session_id="layer-sid", tag="mid-a002-torn")
        results["torn_sha"] = torn_manifest["session_sha256"]

        compute.release(lease2)
        patch2 = on_session_replacing(compute, {
            "stage_dir": stage_dir,
            "evidence_dir": host.run_dir / "agent_process",
            "activation_retries": {},
            "activation_max_retries": 2,
            "attempt": 2,
            "recovery_budget": {
                "replacements_in_window": 2, "window_s": 3600.0,
                "total_replacements": 2, "max_total_replacements": 20,
            },
            "error": LeaseRejected("gone", "state"),
        })
        results["patch2"] = patch2
        patch2["prepare_active_retry"]()
        lease3 = compute.request(LeaseSpec(role=Role.AGENT, image="registry.example/agent@sha256:" + "a" * 64, timeout_s=spec.timeout_s)); compute.wait(lease3, timeout_s=5.0)
        on_reacquired(compute, lease3)

        # If pinned pre_activation.tar.gz is deleted, recovery_state fails closed to "active"
        pinned_file = host.run_dir / "agent_process" / "native_checkpoint" / "pre_activation.tar.gz"
        pinned_file.unlink()
        results["state_without_pinned"] = coord.recovery_state()
        with pytest.raises(ValueError, match="active open activation"):
            on_session_replacing(compute, {"stage_dir": stage_dir, "error": LeaseRejected("gone", "state")})

        coord.pass_("a002 complete")
        t2.join(timeout=2.0)
        return {"ok": True, "stop": "lower_finished"}

    path, holder = _setup_layer_run_config(tmp_path, monkeypatch, policy="graceful_finish", driver_fn=driver)
    from multivac_rsi.run_config import RunConfig, run_from_config
    report = run_from_config(RunConfig.load(path))
    assert report["ok"] is True
    assert results["idle_initial_timeout"] == LAYER_IDLE_UNRESPONSIVE_S
    assert results["active_uncommitted_timeout"] == LAYER_ACTIVE_UNRESPONSIVE_S
    assert results["idle_between_timeout"] == LAYER_IDLE_UNRESPONSIVE_S
    assert results["patch1"]["opening_sent"] is False
    assert results["patch1"]["native_session_restore"] is None
    assert results["patch1"]["activation_key"] == "a001:1"
    assert results["patch2"]["opening_sent"] is True
    assert results["patch2"]["activation_key"] == "a002:2"
    assert results["patch2"]["native_session_restore"]["session_sha256"] == results["clean_sha"]
    assert results["patch2"]["native_session_restore"]["session_sha256"] != results["torn_sha"]
    assert results["state_without_pinned"] == "active"

    events = [json.loads(line) for line in (holder["host"].run_dir / "monitor_trajectory.jsonl").read_text().splitlines()]
    replaced = [e for e in events if e["event"] == "agent_worker_replaced"]
    assert len(replaced) == 2
    assert replaced[0]["replacements_in_window"] == 1
    assert replaced[0]["window_s"] == 3600.0
    assert replaced[0]["total_replacements"] == 1
    assert replaced[0]["max_total_replacements"] == 20
    assert replaced[0]["activation_key"] == "a001:1"
    assert replaced[1]["activation_key"] == "a002:2"


@pytest.mark.parametrize("policy", ["graceful_finish", "degrade_continue", "abort"])
def test_run_config_on_recovery_exhausted_policies(tmp_path, monkeypatch, policy):
    def driver(*, host, spec, compute, lease, stage_dir, on_replacing, on_reacquired,
               on_session_replacing, on_recovery_exhausted, unresponsive_timeout_s, holder):
        assert callable(on_recovery_exhausted)
        svc = holder["svc"]
        svc.status_payload = {"layer": {"rounds": [{"round": 1}], "boundary": {"state": "held", "kind": "round", "round": 1, "seq": 1}}}

        def complete_soon():
            time.sleep(0.05)
            svc.child.state = "completed"
            svc.child.result = {"ok": True, "stop": "selected"}

        threading.Thread(target=complete_soon, daemon=True).start()
        err = LeaseRejected("lease gone", "state")
        err.infrastructure_failure = {"kind": "worker_lease_lost", "exhausted_reason": "window_budget_exhausted"}
        outcome = on_recovery_exhausted(compute, {
            "reason": "window_budget_exhausted",
            "activation_key": "a001:1",
            "replacements_in_window": 2,
            "window_limit": 2,
            "window_s": 3600.0,
            "total_replacements": 2,
            "max_total_replacements": 20,
            "error": err,
        })
        if policy == "abort":
            assert outcome is None
            raise err
        assert isinstance(outcome, ExecResult)
        assert outcome.exit_code == 0
        return json.loads(outcome.stdout)

    path, holder = _setup_layer_run_config(tmp_path, monkeypatch, policy=policy, driver_fn=driver)
    from multivac_rsi.run_config import RunConfig, run_from_config

    if policy == "abort":
        with pytest.raises(LeaseRejected):
            run_from_config(RunConfig.load(path))
        return

    report = run_from_config(RunConfig.load(path))
    assert report["ok"] is True
    expected_stop = "upper_graceful_finish" if policy == "graceful_finish" else "upper_degraded"
    assert report["stop"] == expected_stop
    assert report["upper_exhausted"]["policy"] == policy
    assert report["upper_exhausted"]["reason"] == "window_budget_exhausted"
    assert report["upper_exhausted"]["activation_key"] == "a001:1"
    if policy == "graceful_finish":
        assert (holder["svc"].child_dir / "control" / "finish_request.json").is_file()
    else:
        events = [json.loads(line) for line in (holder["host"].run_dir / "monitor_trajectory.jsonl").read_text().splitlines()]
        assert any(e["event"] == "layer_degraded" for e in events)


def test_pin_pre_activation_checkpoint_falls_back_to_target_and_rejects_outside_ckpt(tmp_path, monkeypatch):
    def driver(*, host, spec, compute, lease, stage_dir, on_replacing, on_reacquired,
               on_session_replacing, on_recovery_exhausted, unresponsive_timeout_s, holder):
        coord: LayerCoordinator = holder["coord"]
        ckpt_dir = host.run_dir / "agent_process" / "native_checkpoint"
        snap = ckpt_dir / CHECKPOINT_SNAPSHOT_REL
        target = ckpt_dir / "native_checkpoint.tar.gz"

        # Complete a001, then leave a corrupt snapshot AND a valid target -> pinner must fall back to target!
        t1 = threading.Thread(target=lambda: coord._activate(1, "round"), daemon=True)
        t1.start()
        while coord.current is None:
            time.sleep(0.01)
        snap.parent.mkdir(parents=True, exist_ok=True)
        snap.write_bytes(b"corrupt-tarball")
        _, target_manifest = _write_dsh_checkpoint(target, session_id="layer-sid", tag="target-fallback")
        coord.pass_("done a001")
        t1.join(timeout=2.0)

        # Open a002 -> pinner ran and pinned from target
        t2 = threading.Thread(target=lambda: coord._activate(2, "round"), daemon=True)
        t2.start()
        while coord.current is None:
            time.sleep(0.01)
        ctx = coord.recovery_context()
        assert ctx["state"] == "active_uncommitted"
        assert ctx["pre_activation_checkpoint"]["accepted"]["session_sha256"] == target_manifest["session_sha256"]

        # Point pre_activation_checkpoint outside ckpt_dir -> _on_session_replacing must refuse!
        outside = tmp_path / "outside_pre.tar.gz"
        _write_dsh_checkpoint(outside, session_id="layer-sid", tag="outside")
        with coord._cond:
            coord._pre_activation_checkpoint = {"path": str(outside), "accepted": target_manifest}
        with pytest.raises(ValueError, match="expected native_checkpoint directory"):
            on_session_replacing(compute, {
                "stage_dir": stage_dir,
                "evidence_dir": host.run_dir / "agent_process",
                "error": LeaseRejected("gone", "state"),
            })
        coord.pass_("done a002")
        t2.join(timeout=2.0)
        return {"ok": True, "stop": "lower_finished"}

    path, _holder = _setup_layer_run_config(tmp_path, monkeypatch, policy="graceful_finish", driver_fn=driver)
    from multivac_rsi.run_config import RunConfig, run_from_config
    report = run_from_config(RunConfig.load(path))
    assert report["ok"] is True


def test_run_config_wires_on_recovery_exhausted_for_varkw_and_non_retained_backend(tmp_path, monkeypatch):
    _STOP.clear()
    path, raw = setup_config(tmp_path)
    task_path = tmp_path / "package" / "task.json"
    task_spec = json.loads(task_path.read_text(encoding="utf-8"))
    task_spec["budget"]["wall_s"] = 5000
    task_spec.setdefault("extra", {})["placement_timeout_s"] = 60
    task_path.write_text(json.dumps(task_spec), encoding="utf-8")
    raw["agent"].update(
        harness="dsh",
        session_id="layer-sid",
        timeout_s=3600,
        transport="compute_worker",
        worker=worker_settings(),
        evidence={"native_trace": "disabled", "native_checkpoint": "disabled"},
    )
    plugin_name = "layer-b58b-nonretained"
    raw["task_setup"] = {"plugin": plugin_name}
    path.write_text(json.dumps(raw), encoding="utf-8")

    svc = _StubService(tmp_path)

    class _NonRetainedBackend(_RetainedBackend):
        def capabilities(self):
            return replace(super().capabilities(), retained_workspace_restore=False)

    class _NoRebindSetup(_LayerSetup):
        rebind_worker = None

        def bind_worker(self, host, package, compute, lease):
            if self._coordinator is None:
                self._coordinator = _make_coord(tmp_path, host, service=svc, poll_s=0.02)
            super().bind_worker(host, package, compute, lease)

    class _Entry:
        name = plugin_name

        def load(self):
            return _NoRebindSetup

    monkeypatch.setattr("multivac_rsi.plugin_reference.metadata.entry_points", lambda: {"multivac_rsi.task_setups": [_Entry()]})
    monkeypatch.setattr("multivac_rsi.compute.resolver.ComputeBackendResolver.create", lambda _r, _o: _NonRetainedBackend(tmp_path))

    seen_kwargs: dict = {}

    def varkw_worker(host, spec, worker, *, stage_dir, on_ready=None, **kwargs):
        seen_kwargs.update(kwargs)
        compute = host.host_compute()
        lease = compute.request(LeaseSpec(role=Role.AGENT, image=worker["image"], timeout_s=spec.timeout_s))
        compute.wait(lease, timeout_s=5.0)
        on_ready(compute, lease)
        svc.child.state = "completed"
        svc.child.result = {"ok": True, "stop": "selected"}
        outcome = kwargs["on_recovery_exhausted"](compute, {"reason": "non_recoverable"})
        return json.loads(outcome.stdout)

    monkeypatch.setattr("multivac_rsi.agent_worker.run_configured_worker", varkw_worker)
    from multivac_rsi.run_config import RunConfig, run_from_config
    report = run_from_config(RunConfig.load(path))
    assert report["ok"] is True
    assert report["stop"] == "upper_graceful_finish"
    assert "on_session_replacing" not in seen_kwargs
    assert callable(seen_kwargs.get("on_recovery_exhausted"))


def test_graceful_finish_creates_missing_control_dir_and_avoids_redundant_release(tmp_path):
    host = Host.create(make_task(strict=False), FakeGpuBackend(), tmp_path / "run")
    try:
        svc = _StubService(tmp_path)
        bare_nested = svc.child_dir / "children" / "nested" / "run"
        bare_nested.mkdir(parents=True, exist_ok=True)
        svc.status_payload = {"layer": {"rounds": [], "boundary": {"state": "held", "kind": "round", "round": 1, "seq": 1}}}
        coord = _make_coord(tmp_path, host, service=svc, activation_timeout_s=300.0, poll_s=5.0)
        coord.runner = coord._runner(coord.executed)

        done = threading.Event()
        threading.Thread(target=lambda: (coord._boundary(1), done.set()), daemon=True).start()
        while coord.current is None:
            time.sleep(0.01)

        def complete_soon():
            time.sleep(0.05)
            svc.child.state = "completed"
            svc.child.result = {"ok": True, "stop": "selected"}

        threading.Thread(target=complete_soon, daemon=True).start()
        rec = coord.enter_graceful_finish("window_budget_exhausted", wait_timeout_s=5.0)
        assert rec["state"] == "completed"
        assert done.wait(1.0)
        assert (bare_nested / "control" / "finish_request.json").is_file()
        release_calls = [c for c in svc.calls if c[0] == "layer_release"]
        assert len(release_calls) == 1
    finally:
        host.close()


def test_no_lower_id_never_hangs_on_wait_or_recovery_exhausted(tmp_path, monkeypatch):
    def driver(*, host, spec, compute, lease, stage_dir, on_replacing, on_reacquired,
               on_session_replacing, on_recovery_exhausted, unresponsive_timeout_s, holder):
        coord: LayerCoordinator = holder["coord"]
        coord.lower_id = None
        t0 = time.monotonic()
        assert coord.enter_graceful_finish("window_budget_exhausted", wait_timeout_s=60.0) == {}
        assert coord.enter_degrade_continue("window_budget_exhausted", wait_timeout_s=60.0) == {}
        assert on_recovery_exhausted(compute, {"reason": "window_budget_exhausted"}) is None
        assert time.monotonic() - t0 < 1.0
        raise LeaseRejected("gone", "state")

    path, _holder = _setup_layer_run_config(tmp_path, monkeypatch, policy="graceful_finish", driver_fn=driver)
    from multivac_rsi.run_config import RunConfig, run_from_config
    with pytest.raises(LeaseRejected):
        run_from_config(RunConfig.load(path))


def test_validate_active_retry_refuses_symlink_before_on_replacing(tmp_path, monkeypatch):
    def driver(*, host, spec, compute, lease, stage_dir, on_replacing, on_reacquired,
               on_session_replacing, on_recovery_exhausted, unresponsive_timeout_s, holder):
        coord: LayerCoordinator = holder["coord"]
        coord._current_boundary_seq = 1
        t = threading.Thread(target=lambda: coord._activate(1, "round"), daemon=True)
        t.start()
        while coord.current is None:
            time.sleep(0.01)
        workdir = coord.workspace / coord.current["workdir"]
        import shutil
        shutil.rmtree(workdir)
        evil = tmp_path / "evil_sym"
        evil.mkdir()
        workdir.symlink_to(evil)
        with pytest.raises(ValueError, match="symlink"):
            on_session_replacing(compute, {"stage_dir": stage_dir, "error": LeaseRejected("gone", "state")})
        assert holder["backend"].prepared == []
        workdir.unlink()
        coord.pass_("done")
        t.join(timeout=2.0)
        return {"ok": True, "stop": "lower_finished"}

    path, _holder = _setup_layer_run_config(tmp_path, monkeypatch, policy="graceful_finish", driver_fn=driver)
    from multivac_rsi.run_config import RunConfig, run_from_config
    report = run_from_config(RunConfig.load(path))
    assert report["ok"] is True


def test_idle_boundary_and_escalate_idle_interrupt_on_degrade_and_finish(tmp_path):
    host = Host.create(make_task(strict=False), FakeGpuBackend(), tmp_path / "run")
    try:
        svc = _StubService(tmp_path)
        link = LayerLink(host, AgentProfile(host, "dsh", None))
        coord = _make_coord(tmp_path, host, service=svc, link=None, activation_timeout_s=300.0, poll_s=5.0)
        coord.runner = coord._runner(coord.executed)

        # Case 1: _idle_boundary sees _degraded set during _lap -> skips _idle_answer/_escalate_idle and releases cleanly
        done = threading.Event()
        threading.Thread(
            target=lambda: (coord._idle_boundary({"seq": 4, "round": 1, "idle": {"idle_rounds": 1}}), done.set()),
            daemon=True,
        ).start()
        while coord.current is None:
            time.sleep(0.01)
        coord._degraded = True
        with coord._cond:
            coord._cond.notify_all()
        assert done.wait(1.0)
        assert coord.handled_seq == 4
        assert any(op == "layer_release" and fields.get("seq") == 4 for op, fields in svc.calls)
        assert link.boundary is None  # never escalated

        # Case 2: _escalate_idle exits promptly with _MOOT when _finish_interrupt is set
        from multivac_rsi.loop_operations.layer import _MOOT
        coord.link = link
        coord._degraded = False
        coord.escalation_wait_s = 30.0
        coord.escalation_poll_s = 10.0
        coord._idle = {"seq": 5, "facts": {"idle_rounds": 1}, "agent_stated_reason": None}
        res_holder: list = []
        t_esc = threading.Thread(target=lambda: res_holder.append(coord._escalate_idle(5, "pass", "none")), daemon=True)
        t_esc.start()
        while link.boundary is None or link.boundary.get("state") != "held":
            time.sleep(0.01)
        t0 = time.monotonic()
        coord._finish_interrupt.set()
        t_esc.join(timeout=1.5)
        assert not t_esc.is_alive()
        assert time.monotonic() - t0 < 1.5
        assert res_holder == [_MOOT]
        assert link.boundary["released_by"] == "withdrawn"
    finally:
        host.close()


def test_ssh_grant_and_commit_loop_mark_side_effect_mutated_before_side_effect(tmp_path):
    host = Host.create(make_task(strict=False), FakeGpuBackend(), tmp_path / "run")
    try:
        from multivac_rsi.layer_link import LayerAction
        svc = _StubService(tmp_path)
        coord = _make_coord(tmp_path, host, service=svc, activation_timeout_s=10.0)
        coord.lower_ssh = True
        action = LayerAction(coord)

        seen_mutated_on_ssh: list[bool] = []
        orig_ctrl = svc.control

        def spy_ctrl(cid):
            inner = orig_ctrl(cid)

            class _Spy:
                def call(self, op, **fields):
                    if op == "ssh_grant":
                        seen_mutated_on_ssh.append(bool(coord.current and coord.current.get("side_effect_mutated")))
                        return {"grant_id": "g1", "key_sha256": "abc"}
                    return inner.call(op, **fields)

            return _Spy()

        svc.control = spy_ctrl
        t = threading.Thread(target=lambda: coord._activate(1, "round"), daemon=True)
        t.start()
        while coord.current is None:
            time.sleep(0.01)
        assert coord.recovery_state() == "active_uncommitted"
        action.call("ssh_grant", {"lease": "l1", "public_key": "ssh-ed25519 AAAA"})
        assert seen_mutated_on_ssh == [True]
        assert coord.recovery_state() == "active"
        coord.pass_("done")
        t.join(timeout=2.0)
    finally:
        host.close()
