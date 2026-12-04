"""Regression tests for Batch 56 P0 idle-boundary spin-loop and deadlock fixes."""
from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace

from multivac_rsi.layer_link import AgentProfile, BaseLayerAction, LayerLink
from multivac_rsi.loop_host import await_the_layer_above
from multivac_rsi.loop_operations.layer import LayerCoordinator
from multivac_rsi.runner import main as runner_main
from multivac_rsi.runner.gate_wait import RunnerGate

from tests.test_idle_boundary import NO_TARGET_END, STATED, _Clock, _Host, _StatusBroker, _harness, _idle_turns
from tests.test_layers import _Service, _declare


def _setup_round24_held_idle(tmp_path: Path, monkeypatch):
    """Build a base LayerLink at released_round=24 with held idle boundary seq=25."""
    clock = _Clock(monkeypatch)
    broker = _StatusBroker(completed=24, stop=NO_TARGET_END)
    host = _Host(tmp_path / "L0", broker)
    link = LayerLink(host, AgentProfile(host, "dsh", _harness(tmp_path / "h0")), index=0)
    host.layer_link = link
    link.boundary_seq = 23
    action = BaseLayerAction(link, host)
    assert action.call("turn_end", {}) == {"hold": True, "round": 24, "kind": "round", "seq": 24}
    assert link.boundary["seq"] == 24
    link.release(24, None)
    assert link.released_round == 24

    replies = _idle_turns(action, clock, 5)
    held = replies[-1]
    assert held == {"hold": True, "round": 24, "seq": 25, "kind": "idle"}
    return clock, broker, host, link, action


def test_turn_end_while_idle_held_and_completed_ahead_keeps_idle_seq_and_kind(tmp_path, monkeypatch):
    """Exact live TASR26 L3 shape: completed=25 > released_round=24 while idle seq=25 is held."""
    clock, broker, _host, link, action = _setup_round24_held_idle(tmp_path, monkeypatch)
    tracker = action._idle_tracker()
    assert tracker is not None
    assert tracker.idle_turns == 0
    assert tracker.reports == 1

    # Round 25 finishes while idle boundary seq=25 is still held by the layer above.
    broker.submitted = 25
    broker.completed = 25

    for _ in range(2):
        clock.now += 400.0
        reply = action.call("turn_end", {"stated": STATED})
        assert reply == {"hold": True, "round": 24, "seq": 25, "kind": "idle"}
        assert link.boundary["kind"] == "idle"
        assert link.boundary["seq"] == 25
        assert link.boundary["state"] == "held"
        assert tracker.idle_turns == 0
        assert tracker.reports == 1


def test_runner_layer_hold_blocks_on_idle_seq_then_opens_round_boundary(tmp_path, monkeypatch):
    """Real runner/main.py:_layer_hold blocks on idle seq=25, delivers notice, then holds round 25."""
    _clock, broker, _host, link, action = _setup_round24_held_idle(tmp_path, monkeypatch)
    broker.submitted = 25
    broker.completed = 25

    calls: list[tuple[dict, dict]] = []
    idle_poll_seen = threading.Event()
    round_poll_seen = threading.Event()
    RealRunnerGate = RunnerGate

    def inproc_connect(_endpoint: str, request: dict, timeout_s: float = 60.0) -> dict:
        op = request["op"]
        assert op.startswith("layer.")
        payload = {k: v for k, v in request.items() if k != "op"}
        if op == "layer.resume":
            # Keep test fast while exercising real BaseLayerAction.call("resume") and wait_release.
            payload["timeout"] = min(float(payload.get("timeout") or 0.05), 0.05)
        result = action.call(op.removeprefix("layer."), payload)
        resp = {"ok": True, "result": result}
        calls.append((dict(request), dict(result)))
        if op == "layer.resume" and result.get("seq") == 25 and result.get("released") is False:
            idle_poll_seen.set()
        if op == "layer.resume" and request.get("round") == 25 and result.get("released") is False:
            round_poll_seen.set()
        return resp

    monkeypatch.setattr(
        "multivac_rsi.runner.gate_wait.RunnerGate",
        lambda **kw: RealRunnerGate(endpoint="inproc", connect=inproc_connect, **kw),
    )

    hold = runner_main._layer_hold(sleep=lambda _s: None)
    assert callable(hold)

    out: dict[str, object] = {}

    def run_hold():
        out["first"] = hold(stated=STATED)

    t1 = threading.Thread(target=run_hold, daemon=True)
    t1.start()
    assert idle_poll_seen.wait(timeout=5.0), "runner must block on idle seq=25 rather than spinning at 0ms"
    assert t1.is_alive(), "_layer_hold must still be waiting while idle seq=25 is held"

    link.release(24, "focus on routing cost", seq=25)
    t1.join(timeout=5.0)
    assert not t1.is_alive()
    assert isinstance(out["first"], str) and "focus on routing cost" in out["first"]

    # Very next turn_end opens round 25 (kind="round", seq=26) and blocks on layer.resume(round=25).
    out2: dict[str, object] = {}

    def run_hold_round25():
        out2["second"] = hold(stated=STATED)

    t2 = threading.Thread(target=run_hold_round25, daemon=True)
    t2.start()
    assert round_poll_seen.wait(timeout=5.0), "next turn_end must open round 25 and block on resume(round=25)"
    assert link.boundary["kind"] == "round"
    assert link.boundary["round"] == 25
    assert link.boundary["seq"] == 26
    assert link.boundary["state"] == "held"

    link.release(25, "round 25 reviewed")
    t2.join(timeout=5.0)
    assert not t2.is_alive()
    assert isinstance(out2["second"], str) and "round 25 reviewed" in out2["second"]

    resume_calls = [req for req, _res in calls if req["op"] == "layer.resume"]
    assert any(req.get("round") == 24 and req.get("seq") == 25 for req in resume_calls)
    assert any(req.get("round") == 25 and req.get("seq") == 26 for req in resume_calls)


def test_operator_finish_while_idle_held_and_completed_ahead_releases_cleanly(tmp_path, monkeypatch):
    """finish_request() releases held idle seq=25 even when completed=25 > released_round=24."""
    _clock, broker, _host, link, action = _setup_round24_held_idle(tmp_path, monkeypatch)
    broker.submitted = 25
    broker.completed = 25

    turn_reply = action.call("turn_end", {"stated": STATED})
    assert turn_reply == {"hold": True, "round": 24, "seq": 25, "kind": "idle"}

    broker.finish = {"mode": "finish", "requested_at": 1.0}
    resumed = action.call("resume", {"round": 24, "seq": 25, "timeout": 1.0})
    assert resumed["released"] is True
    assert resumed["seq"] == 25
    assert link.boundary["state"] == "released"
    assert link.boundary["released_by"] == "operator_finish"


def test_resume_with_seq_delivers_idle_notice_after_later_round_boundary_opened(tmp_path, monkeypatch):
    """resume(round=24, seq=25) delivers idle seq=25 notice even if boundary already moved to held round 25."""
    _clock, _broker, _host, link, action = _setup_round24_held_idle(tmp_path, monkeypatch)
    link.release(24, "idle guidance for seq 25", seq=25)

    # Round 25 opens before the lower runner calls resume(round=24, seq=25).
    opened = link.open_boundary(25)
    assert opened["kind"] == "round" and opened["round"] == 25 and opened["state"] == "held"

    resumed = action.call("resume", {"round": 24, "seq": 25, "timeout": 1.0})
    assert resumed["released"] is True
    assert resumed["seq"] == 25
    assert "idle guidance for seq 25" in resumed["notice"]


def test_loop_host_and_layer_coordinator_wait_for_held_idle_boundary_before_round_and_stop_cleanly(tmp_path, monkeypatch):
    """Both await_the_layer_above and LayerCoordinator.await_above wait out held idle before opening round."""
    # 1a. loop_host.await_the_layer_above waits for idle release, then opens & waits for round 25.
    _clock, broker, host, link, _action = _setup_round24_held_idle(tmp_path / "loop_wait", monkeypatch)
    broker.submitted = 25
    broker.completed = 25
    monkeypatch.setattr("multivac_rsi.controller_stop.stop_requested", lambda: False)

    res_box: dict[str, object] = {}
    t = threading.Thread(target=lambda: res_box.update(val=await_the_layer_above(host, host.journal, 25)), daemon=True)
    t.start()
    time.sleep(0.08)
    assert t.is_alive()
    assert link.boundary["kind"] == "idle" and link.boundary["state"] == "held"

    link.release(24, None, seq=25)
    deadline = time.monotonic() + 5.0
    while (link.boundary.get("kind") != "round" or link.boundary.get("round") != 25) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert link.boundary["kind"] == "round" and link.boundary["round"] == 25 and link.boundary["state"] == "held"

    link.release(25, "round 25 approved")
    t.join(timeout=5.0)
    assert not t.is_alive()
    assert isinstance(res_box["val"], dict) and res_box["val"]["round"] == 25 and res_box["val"]["notice"] == "round 25 approved"

    # 1b. loop_host.await_the_layer_above abandons cleanly when stop_requested() triggers during idle hold.
    _clock2, broker2, host2, link2, _action2 = _setup_round24_held_idle(tmp_path / "loop_stop", monkeypatch)
    broker2.submitted = 25
    broker2.completed = 25
    stop_flag = {"stop": False}
    monkeypatch.setattr("multivac_rsi.controller_stop.stop_requested", lambda: stop_flag["stop"])
    orig_wait2 = link2.wait_release
    monkeypatch.setattr(link2, "wait_release", lambda r, timeout_s, seq=None: orig_wait2(r, min(timeout_s, 0.05), seq=seq))

    stop_box: dict[str, object] = {}
    t_stop = threading.Thread(target=lambda: stop_box.update(val=await_the_layer_above(host2, host2.journal, 25)), daemon=True)
    t_stop.start()
    time.sleep(0.08)
    assert t_stop.is_alive()
    stop_flag["stop"] = True
    t_stop.join(timeout=5.0)
    assert not t_stop.is_alive()
    assert stop_box["val"] is None
    assert any(ev == "loop_boundary_abandoned" and fields.get("round") == 25 for ev, fields in host2.journal.events)

    # 2a. LayerCoordinator.await_above waits for held idle boundary on upper link, then opens & waits for round 25.
    def _make_coord(name: str):
        _c, b_low, h_low, _l_low, _a_low = _setup_round24_held_idle(tmp_path / f"{name}_low", monkeypatch)
        h_up = _Host(tmp_path / f"{name}_up", b_low)
        up_link = LayerLink(h_up, AgentProfile(h_up, "dsh", _harness(tmp_path / f"{name}_uh")), index=1)
        up_link.boundary_seq = 23
        up_link.open_boundary(24)
        up_link.release(24, None)
        assert up_link.open_idle_boundary({"idle_turns": 5}, STATED) is not None
        assert up_link.boundary["kind"] == "idle" and up_link.boundary["seq"] == 25
        coord = LayerCoordinator(
            h_up, structure=_declare(1), index=1, service=_Service(h_low, lambda: False),
            lower_harness=tmp_path / f"{name}_lh", workspace=h_up.workspace,
            profile=AgentProfile(h_up, "dsh", None), link=up_link, poll_s=0.02, final_review=False,
        )
        coord.lower_id = coord.service.child.id
        return coord, up_link

    coord1, up_link1 = _make_coord("coord_wait")
    c_box: dict[str, object] = {}
    tc = threading.Thread(target=lambda: c_box.update(val=coord1.await_above(25)), daemon=True)
    tc.start()
    time.sleep(0.08)
    assert tc.is_alive()
    assert up_link1.boundary["kind"] == "idle" and up_link1.boundary["state"] == "held"

    up_link1.release(24, None, seq=25)
    deadline = time.monotonic() + 5.0
    while (up_link1.boundary.get("kind") != "round" or up_link1.boundary.get("round") != 25) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert up_link1.boundary["kind"] == "round" and up_link1.boundary["round"] == 25 and up_link1.boundary["state"] == "held"

    up_link1.release(25, "upper round 25 notice")
    tc.join(timeout=5.0)
    assert not tc.is_alive()
    assert c_box["val"] == {"round": 25, "harness_version": None, "loop_version": None, "notice": True}

    # 2b. LayerCoordinator.await_above returns None cleanly when stopped during held idle boundary.
    coord2, up_link2 = _make_coord("coord_stop")
    orig_wait_c2 = up_link2.wait_release
    monkeypatch.setattr(up_link2, "wait_release", lambda r, timeout_s, seq=None: orig_wait_c2(r, min(timeout_s, 0.05), seq=seq))
    c_stop_box: dict[str, object] = {}
    tc_stop = threading.Thread(target=lambda: c_stop_box.update(val=coord2.await_above(25)), daemon=True)
    tc_stop.start()
    time.sleep(0.08)
    assert tc_stop.is_alive()
    coord2._stop.set()
    tc_stop.join(timeout=5.0)
    assert not tc_stop.is_alive()
    assert c_stop_box["val"] is None
