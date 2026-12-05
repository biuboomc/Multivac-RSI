"""Regression tests for Batch 83: mid-turn idle release preserving layer.commit --reset-session."""
from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

from multivac_rsi import layer_link as layer_link_mod
from multivac_rsi.agent_gate import AgentGateHandler
from multivac_rsi.layer_link import AgentProfile, BaseLayerAction, LayerLink
from multivac_rsi.runner import main as runner_main
from multivac_rsi.runner.gate_wait import RunnerGate
from multivac_rsi.runner.harness import HarnessTurnResult
from multivac_rsi.runner.own_loop import run_owned_session
from test_idle_boundary import NO_TARGET, _Clock, _Host, _StatusBroker, _harness


def _setup_base(tmp_path: Path, monkeypatch, *, completed: int = 3, long_poll_s: float = 0.0):
    clock = _Clock(monkeypatch)
    broker = _StatusBroker(completed=completed, stop=NO_TARGET)
    host = _Host(tmp_path / "L0", broker)
    link = LayerLink(host, AgentProfile(host, "dsh", _harness(tmp_path / "h0")), index=0)
    action = BaseLayerAction(link, host, long_poll_s=long_poll_s)
    if completed:
        held = action.call("turn_end", {})
        assert held == {"hold": True, "round": completed, "kind": "round", "seq": 1}
        link.release(completed, None)
    return clock, broker, host, link, action


def _open_midturn_idle(action: BaseLayerAction, clock: _Clock) -> dict:
    # Ensure tracker exists and is past 2 * idle_seconds so a clock tick opens an idle boundary mid-turn.
    assert action._idle(None) is None
    clock.now += 30000.0
    opened = action._idle(None, counts=False)
    assert opened is not None and opened["hold"] is True and opened["kind"] == "idle"
    return opened


def test_tasr26_midturn_idle_reset_session_end_to_end(tmp_path, monkeypatch):
    clock, broker, host, link, action = _setup_base(tmp_path, monkeypatch, completed=3, long_poll_s=30.0)
    gate = AgentGateHandler(None, eval_broker=broker, layer_action=action)

    # Mid-turn eval.status populates _last_status_marks so before_eval would long-poll when idle.
    first_status = gate.handle({"op": "eval.status"})
    assert first_status["ok"] is True

    idle_boundary = _open_midturn_idle(action, clock)
    idle_seq = idle_boundary["seq"]

    h_v004 = _harness(tmp_path / "h_v004", "# v004\nTry a fresh solver strategy.\n")
    link.apply_harness(str(h_v004), "v004", "break polling loop", reset_session=True)
    link.release(3, "start fresh with v004", seq=idle_seq)

    pending_path = host.run_dir / "control" / "layer_pending_reset.json"
    assert pending_path.is_file()
    pending_data = json.loads(pending_path.read_text(encoding="utf-8"))
    assert pending_data["seq"] == idle_seq
    assert pending_data["round"] == 3
    assert pending_data["version"] == "v004"
    assert "v004" in pending_data["notice"]
    assert "start fresh with v004" in pending_data["notice"]

    # Mid-turn eval.status sees both the kept notice and layer_above=reset_pending without blocking.
    t0 = time.monotonic()
    mid_status = gate.handle({"op": "eval.status"})
    assert time.monotonic() - t0 < 1.0
    assert mid_status["ok"] is True
    assert "start fresh with v004" in mid_status["result"]["message_from_layer_above"]
    assert mid_status["result"]["layer_message_ids"] == [str(idle_seq)]
    assert mid_status["result"]["layer_above"]["state"] == "reset_pending"
    assert mid_status["result"]["layer_above"]["seq"] == idle_seq
    assert mid_status["result"]["layer_above"]["version"] == "v004"

    # Acking the message marks idle_messages.json delivered, but pending reset remains intact and wakes before_eval.
    ack_reply = gate.layer_ack({"ids": [str(idle_seq)]})
    assert ack_reply["ok"] is True
    assert ack_reply["result"]["delivered"] == [str(idle_seq)]
    assert action.review_status()["state"] == "reset_pending"

    t1 = time.monotonic()
    after_ack_status = gate.handle({"op": "eval.status"})
    assert time.monotonic() - t1 < 1.0
    assert after_ack_status["ok"] is True
    assert "message_from_layer_above" not in after_ack_status["result"]
    assert after_ack_status["result"]["layer_above"]["state"] == "reset_pending"

    # Wire _layer_hold to the real AgentGateHandler and drive run_owned_session across turns.
    RealRunnerGate = RunnerGate
    monkeypatch.setattr(
        "multivac_rsi.runner.gate_wait.RunnerGate",
        lambda **kw: RealRunnerGate(endpoint="inproc", connect=lambda _ep, req, timeout_s=60.0: gate.handle(req), **kw),
    )
    hold = runner_main._layer_hold(sleep=lambda _dt: None)
    assert callable(hold)

    workdir = tmp_path / "work"
    (workdir / ".rsi").mkdir(parents=True)
    prompts_seen: list[str] = []
    fresh_calls: list[str | None] = []

    class _StubHarness:
        def prepare_fresh_session(self, session_id=None):
            fresh_calls.append(session_id)

        def run_turn(self, prompt, *, session_id=None):
            prompts_seen.append(prompt)
            next_file = workdir / ".rsi" / "agent_next.json"
            if len(prompts_seen) == 1:
                next_file.write_text(json.dumps({"prompt": "stale continuation"}), encoding="utf-8")
            elif len(prompts_seen) == 2:
                next_file.write_text(json.dumps({"prompt": "post-reset continuation"}), encoding="utf-8")
            else:
                broker.selected = "att-2"
            return HarnessTurnResult(messages=(), status="ok")

    report = run_owned_session(
        _StubHarness(),
        prompt="ORIGINAL TASK BRIEF",
        workdir=workdir,
        session_id="agent",
        stop=broker.iteration_stop,
        progress_reader=lambda: {"completed_attempts": broker.completed, "selected_attempt_id": broker.selected},
        layer_hold=hold,
    )
    assert report["stop"] == "selected"
    assert fresh_calls == ["agent"]
    assert len(prompts_seen) == 3
    assert prompts_seen[0] == "ORIGINAL TASK BRIEF"
    assert prompts_seen[1].startswith("ORIGINAL TASK BRIEF\n\n")
    assert "v004" in prompts_seen[1]
    assert "start fresh with v004" in prompts_seen[1]
    assert prompts_seen[2] == "post-reset continuation"
    assert not pending_path.exists()
    assert action.review_status() is None
    assert ("layer_pending_reset_delivered", {"via": "turn_end", "seq": idle_seq, "version": "v004"}) in host.journal.events
    assert action.call("turn_end", {}) == {"hold": False}


def test_synchronous_idle_release_via_layer_resume_delivers_once_without_duplication(tmp_path, monkeypatch):
    clock, _broker, host, link, action = _setup_base(tmp_path, monkeypatch, completed=3)
    idle_boundary = _open_midturn_idle(action, clock)
    idle_seq = idle_boundary["seq"]

    h_v004 = _harness(tmp_path / "h_v004", "# v004\nFresh direction.\n")
    link.apply_harness(str(h_v004), "v004", "sync reset", reset_session=True)
    link.release(3, "unique-release-marker", seq=idle_seq)

    resumed = action.call("resume", {"round": 3, "seq": idle_seq, "timeout": 0.1})
    assert resumed["released"] is True
    assert resumed["reset_session"] is True
    assert resumed["notice"].count("unique-release-marker") == 1
    assert resumed["notice"].count("updated your harness to v004") == 1
    assert not (host.run_dir / "control" / "layer_pending_reset.json").exists()
    assert action.call("turn_end", {}) == {"hold": False}
    assert ("layer_pending_reset_delivered", {"via": "resume", "seq": idle_seq, "version": "v004"}) in host.journal.events

    # Fallback: if eval.status + ack already consumed idle_messages.json right before resume ran,
    # resume still recovers the commit notice from pending_reset without dropping reset_session.
    idle2 = _open_midturn_idle(action, clock)
    seq2 = idle2["seq"]
    h_v005 = _harness(tmp_path / "h_v005", "# v005\nAnother reset.\n")
    link.apply_harness(str(h_v005), "v005", "fallback reset", reset_session=True)
    link.release(3, "fallback-marker", seq=seq2)
    action.ack_messages([str(seq2)])

    resumed2 = action.call("resume", {"round": 3, "seq": seq2, "timeout": 0.1})
    assert resumed2["released"] is True
    assert resumed2["reset_session"] is True
    assert "fallback-marker" in resumed2["notice"]
    assert "v005" in resumed2["notice"]
    assert action.call("turn_end", {}) == {"hold": False}


def test_subsequent_round_boundary_shadows_midturn_idle_reset(tmp_path, monkeypatch):
    clock, broker, host, link, action = _setup_base(tmp_path, monkeypatch, completed=3)
    idle_boundary = _open_midturn_idle(action, clock)
    idle_seq = idle_boundary["seq"]

    h_v004 = _harness(tmp_path / "h_v004", "# v004\nIdle reset harness.\n")
    link.apply_harness(str(h_v004), "v004", "idle reset commit", reset_session=True)
    link.release(3, "idle-notice-A", seq=idle_seq)

    pending_path = host.run_dir / "control" / "layer_pending_reset.json"
    assert pending_path.is_file()

    # Round 4 completes before turn_end; turn_end opens a round boundary without clearing pending reset.
    broker.completed = 4
    broker.submitted = 4
    held_round = action.call("turn_end", {})
    assert held_round["hold"] is True and held_round["kind"] == "round" and held_round["round"] == 4
    assert pending_path.is_file()
    assert action.review_status()["kind"] == "round"

    # L1 releases round 4 via layer.pass (no reset_session, notice B).
    link.release(4, "round-pass-B")
    resumed = action.call("resume", {"round": 4, "seq": held_round["seq"], "timeout": 0.1})
    assert resumed["released"] is True
    assert resumed["reset_session"] is True
    assert resumed["notice"].count("idle-notice-A") == 1
    assert resumed["notice"].count("round-pass-B") == 1
    assert resumed["notice"].index("idle-notice-A") < resumed["notice"].index("round-pass-B")
    assert not pending_path.exists()

    # Old idle message must be marked delivered so a later eval.status never re-delivers it stale.
    messages = json.loads((host.run_dir / "control" / "idle_messages.json").read_text(encoding="utf-8"))
    assert messages[str(idle_seq)]["delivered"] is True
    assert action._take_message(mark=False) is None
    assert action.call("turn_end", {}) == {"hold": False}


def test_pending_reset_crash_restart_durability_and_symlink_safety(tmp_path, monkeypatch):
    clock, broker, host, link, action = _setup_base(tmp_path, monkeypatch, completed=3)
    idle_boundary = _open_midturn_idle(action, clock)
    idle_seq = idle_boundary["seq"]

    h_v004 = _harness(tmp_path / "h_v004", "# v004\nDurable reset.\n")
    link.apply_harness(str(h_v004), "v004", "durable commit", reset_session=True)
    link.release(3, "survives-restart", seq=idle_seq)

    # Simulate process restart on the same run_dir.
    link2 = LayerLink(host, AgentProfile(host, "dsh", h_v004), index=0)
    link2.released_round = 3
    action2 = BaseLayerAction(link2, host, long_poll_s=0.0)
    assert action2.review_status()["state"] == "reset_pending"
    ended = action2.call("turn_end", {})
    assert ended["hold"] is False
    assert ended["reset_session"] is True
    assert "survives-restart" in ended["notice"]
    assert action2.call("turn_end", {}) == {"hold": False}

    # Symlink refusal on target path and .tmp path must not follow symlink or crash link.release().
    sentinel = tmp_path / "secret.txt"
    sentinel.write_text("DO_NOT_OVERWRITE", encoding="utf-8")
    pending_path = host.run_dir / "control" / "layer_pending_reset.json"
    pending_path.symlink_to(sentinel)

    idle2 = _open_midturn_idle(action2, clock)
    link2.apply_harness(str(h_v004), "v005", "symlink test", reset_session=True)
    res = link2.release(3, "after-symlink", seq=idle2["seq"])
    assert res["released"] == 3
    assert sentinel.read_text(encoding="utf-8") == "DO_NOT_OVERWRITE"
    assert action2._peek_pending_reset() is None

    pending_path.unlink()
    tmp_reset = pending_path.with_suffix(".tmp")
    tmp_reset.symlink_to(sentinel)
    idle3 = _open_midturn_idle(action2, clock)
    link2.apply_harness(str(h_v004), "v006", "tmp symlink test", reset_session=True)
    res2 = link2.release(3, "after-tmp-symlink", seq=idle3["seq"])
    assert res2["released"] == 3
    assert sentinel.read_text(encoding="utf-8") == "DO_NOT_OVERWRITE"
    assert not pending_path.exists()


def test_default_midturn_commit_without_reset_session_does_not_reset(tmp_path, monkeypatch):
    clock, _broker, host, link, action = _setup_base(tmp_path, monkeypatch, completed=3)
    idle_boundary = _open_midturn_idle(action, clock)
    idle_seq = idle_boundary["seq"]

    h_v004 = _harness(tmp_path / "h_v004", "# v004\nNormal commit.\n")
    link.apply_harness(str(h_v004), "v004", "normal commit", reset_session=False)
    link.release(3, "continue normally", seq=idle_seq)

    assert not (host.run_dir / "control" / "layer_pending_reset.json").exists()
    assert action.review_status() is None
    ended = action.call("turn_end", {})
    assert ended["hold"] is False
    assert "reset_session" not in ended
    assert "continue normally" in ended["notice"]
    assert action.call("turn_end", {}) == {"hold": False}


def test_empty_notice_midturn_release_with_reset_session_still_resets(tmp_path, monkeypatch):
    clock, broker, host, link, action = _setup_base(tmp_path, monkeypatch, completed=3, long_poll_s=30.0)
    gate = AgentGateHandler(None, eval_broker=broker, layer_action=action)
    assert gate.handle({"op": "eval.status"})["ok"] is True

    idle_boundary = _open_midturn_idle(action, clock)
    idle_seq = idle_boundary["seq"]

    h_v004 = _harness(tmp_path / "h_v004", "# v004\nEmpty notice test.\n")
    link.apply_harness(str(h_v004), "v004", "empty notice test", reset_session=True)
    monkeypatch.setattr(layer_link_mod, "base_notice", lambda _released: "")
    link.release(3, "", seq=idle_seq)

    pending_path = host.run_dir / "control" / "layer_pending_reset.json"
    assert pending_path.is_file()
    assert not (host.run_dir / "control" / "idle_messages.json").exists()

    t0 = time.monotonic()
    status = gate.handle({"op": "eval.status"})
    assert time.monotonic() - t0 < 1.0
    assert status["ok"] is True
    assert status["result"]["layer_above"]["state"] == "reset_pending"
    assert status["result"]["layer_above"]["seq"] == idle_seq
    assert status["result"]["layer_above"]["version"] == "v004"

    ended = action.call("turn_end", {})
    assert ended == {"hold": False, "reset_session": True, "notice": ""}
    assert not pending_path.exists()
    assert action.call("turn_end", {}) == {"hold": False}



def test_midturn_idle_without_reset_session_delivers_unacked_message_at_turn_end(tmp_path, monkeypatch):
    clock, broker, host, link, action = _setup_base(tmp_path, monkeypatch, completed=3)
    gate = AgentGateHandler(None, eval_broker=broker, layer_action=action)
    idle_boundary = _open_midturn_idle(action, clock)
    idle_seq = idle_boundary["seq"]

    # L1 issues coaching notice without --reset-session; L0 never calls layer.ack.
    link.release(3, "coach-keep-improving", seq=idle_seq)
    assert not (host.run_dir / "control" / "layer_pending_reset.json").exists()

    RealRunnerGate = RunnerGate
    hold_returns: list[object] = []
    monkeypatch.setattr(
        "multivac_rsi.runner.gate_wait.RunnerGate",
        lambda **kw: RealRunnerGate(endpoint="inproc", connect=lambda _ep, req, timeout_s=60.0: gate.handle(req), **kw),
    )
    raw_hold = runner_main._layer_hold(sleep=lambda _dt: None)
    assert callable(raw_hold)

    def tracked_hold(stated=None):
        res = raw_hold(stated=stated)
        hold_returns.append(res)
        return res

    workdir = tmp_path / "work_no_reset"
    (workdir / ".rsi").mkdir(parents=True)
    prompts_seen: list[str] = []
    fresh_calls: list[str | None] = []

    class _StubHarness:
        def prepare_fresh_session(self, session_id=None):
            fresh_calls.append(session_id)

        def run_turn(self, prompt, *, session_id=None):
            prompts_seen.append(prompt)
            next_file = workdir / ".rsi" / "agent_next.json"
            if len(prompts_seen) == 1:
                next_file.write_text(json.dumps({"prompt": "my next step"}), encoding="utf-8")
            elif len(prompts_seen) == 2:
                next_file.write_text(json.dumps({"prompt": "turn 2 continuation"}), encoding="utf-8")
                idle2 = _open_midturn_idle(action, clock)
                link.release(3, "coach-second-turn", seq=idle2["seq"])
            else:
                broker.selected = "att-3"
            return HarnessTurnResult(messages=(), status="ok")

    report = run_owned_session(
        _StubHarness(),
        prompt="ORIGINAL BRIEF",
        workdir=workdir,
        session_id="agent",
        stop=broker.iteration_stop,
        progress_reader=lambda: {"completed_attempts": broker.completed, "selected_attempt_id": broker.selected},
        layer_hold=tracked_hold,
    )
    assert report["stop"] == "selected"
    assert fresh_calls == []
    assert len(prompts_seen) == 3
    assert isinstance(hold_returns[0], str) and "coach-keep-improving" in hold_returns[0]
    assert isinstance(hold_returns[1], str) and "coach-second-turn" in hold_returns[1]
    assert "coach-keep-improving" in prompts_seen[1]
    assert "[your own continuation]\nmy next step" in prompts_seen[1]
    assert "coach-second-turn" in prompts_seen[2]
    assert "[your own continuation]" in prompts_seen[2]

    messages = json.loads((host.run_dir / "control" / "idle_messages.json").read_text(encoding="utf-8"))
    assert messages[str(idle_seq)]["delivered"] is True
    delivered_events = [fields for event, fields in host.journal.events if event == "layer_idle_messages_delivered"]
    assert delivered_events and delivered_events[0] == {"via": "turn_end", "seqs": [str(idle_seq)]}
    assert action.call("turn_end", {}) == {"hold": False}


def test_turn_end_combines_unacked_idle_message_and_acked_pending_reset_without_duplication(tmp_path, monkeypatch):
    clock, _broker, host, link, action = _setup_base(tmp_path, monkeypatch, completed=3)

    # First mid-turn idle release (seq=2, layer.continue, no reset) left unacked.
    idle1 = _open_midturn_idle(action, clock)
    seq1 = idle1["seq"]
    link.release(3, "coaching-msg-seq2", seq=seq1)

    # Second mid-turn idle release (seq=3, layer.commit --reset-session), acked mid-turn.
    idle2 = _open_midturn_idle(action, clock)
    seq2 = idle2["seq"]
    h_v004 = _harness(tmp_path / "h_v004", "# v004\nReset after coaching.\n")
    link.apply_harness(str(h_v004), "v004", "reset after coaching", reset_session=True)
    link.release(3, "reset-msg-seq3", seq=seq2)
    assert action.ack_messages([str(seq2)]) == [str(seq2)]

    ended = action.call("turn_end", {})
    assert ended["hold"] is False
    assert ended["reset_session"] is True
    assert ended["notice"].count("coaching-msg-seq2") == 1
    assert ended["notice"].count("reset-msg-seq3") == 1
    assert ended["notice"].index("coaching-msg-seq2") < ended["notice"].index("reset-msg-seq3")

    messages = json.loads((host.run_dir / "control" / "idle_messages.json").read_text(encoding="utf-8"))
    assert messages[str(seq1)]["delivered"] is True
    assert messages[str(seq2)]["delivered"] is True
    assert ("layer_idle_messages_delivered", {"via": "turn_end", "seqs": [str(seq1)]}) in host.journal.events
    assert ("layer_pending_reset_delivered", {"via": "turn_end", "seq": seq2, "version": "v004"}) in host.journal.events
    assert action.call("turn_end", {}) == {"hold": False}
