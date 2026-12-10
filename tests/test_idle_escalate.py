"""A plateau never ends the run: the layer above must answer, and the report climbs until someone does.

The user's decision of 2026-11-29, relayed by the coordinator: "不能到平台期就不跑了，
需要有人来让他继续尝试，或者进一步让他转换思路继续尝试。" -- a run must not stop at a
plateau; someone has to make the Agent keep trying, or try another way.

Smoke tasr26idlesmoke-20261129n-handdown is why the count is fed at the gate:
its base Agent submitted once and then polled ``eval status`` about 150 times
inside **one** DSH turn (``turns: 1``, last step 152), so a count fed at turn
ends never got its second observation and no boundary ever fired.
"""
from __future__ import annotations

import json
import threading
import time as _real_time

import pytest

from multivac_rsi.agent_gate import AgentGateHandler
from multivac_rsi.iteration_stop import IterationStop
from multivac_rsi.layer_link import AgentProfile, BaseLayerAction, LayerLink

from test_idle_boundary import NO_TARGET, STATED, _Clock, _harness, _Host, _StatusBroker

END = {**NO_TARGET, "idle": {"turns": 5, "seconds": 1800, "boundaries": 2, "on_exhausted": "end"}}


def _base(tmp_path, monkeypatch, *, broker=None, long_poll_s=0.0):
    clock = _Clock(monkeypatch)
    broker = broker or _StatusBroker(stop=NO_TARGET)
    host = _Host(tmp_path / "L0", broker)
    link = LayerLink(host, AgentProfile(host, "dsh", _harness(tmp_path / "h0")), index=0)
    action = BaseLayerAction(link, host, long_poll_s=long_poll_s)
    assert action.call("turn_end", {}) == {"hold": True, "round": broker.completed, "kind": "round", "seq": 1}
    link.release(broker.completed, None)
    return clock, broker, host, link, action


class _Gate:
    """The gate as the Agent's CLI drives it: a reply it printed is acknowledged (``layer.ack``).

    ``written=False`` is a reply that never reached the screen -- the client
    gave up -- so nothing acknowledges its messages (Q8 A).
    """

    def __init__(self, action, broker):
        self.handler = AgentGateHandler(None, eval_broker=broker, layer_action=action)

    def handle(self, req, *, written=True):
        from multivac_rsi.agent_gate import take_after_send
        reply = self.handler.handle(req)
        hook = take_after_send(reply)
        if written and hook is not None:
            hook()
        result = reply.get("result") if isinstance(reply, dict) else None
        ids = result.get("layer_message_ids") if isinstance(result, dict) else None
        if written and ids:
            assert self.handler.layer_ack({"op": "layer.ack", "ids": ids})["ok"]
        return reply


def _gate(action, broker):
    return _Gate(action, broker)


def _polls(gate, clock, count, seconds=60.0, op="eval.status"):
    """``count`` gate calls inside one turn, ``seconds`` apart: what smoke H's Agent did."""
    replies = []
    for _ in range(count):
        clock.now += seconds
        replies.append(gate.handle({"op": op}))
    return replies


# ------------------------------------------------------------- inside one turn
def test_polls_inside_one_turn_open_the_idle_boundary(tmp_path, monkeypatch):
    clock, broker, host, link, action = _base(tmp_path, monkeypatch)
    gate = _gate(action, broker)
    replies = _polls(gate, clock, 31)
    assert link.status()["boundary"]["kind"] == "idle", "no turn ended, and the boundary opened"
    held = [reply for reply in replies if "layer_above" in reply["result"]]
    assert held and held[0]["result"]["layer_above"]["state"] == "reviewing"
    facts = link.status()["boundary"]["idle"]
    assert facts["idle_seconds"] >= 1800 and facts["on_exhausted"] == "escalate"
    assert facts["reports_allowed"] is None, "nothing is counted down to an end"


def test_the_clock_alone_fires_after_twice_the_window(tmp_path, monkeypatch):
    """An Agent that sleeps without calling anything is still seen."""
    clock, _broker, _host, link, action = _base(tmp_path, monkeypatch)
    clock.now += 1900
    assert action._idle(None, counts=False) is None, "one window and no observation: not yet"
    clock.now += 1800
    assert action._idle(None, counts=False)["kind"] == "idle"
    assert link.status()["boundary"]["idle"]["idle_turns"] == 0, "the clock is not an observation"


def test_a_production_base_action_runs_a_clock(tmp_path, monkeypatch):
    clock, broker, host, link, _ = _base(tmp_path, monkeypatch)
    action = BaseLayerAction(link, host, clock_s=0.01)
    try:
        action._idle_tracker()
        clock.now += 4000
        deadline = _real_time.monotonic() + 5
        while (link.boundary or {}).get("kind") != "idle" and _real_time.monotonic() < deadline:
            _real_time.sleep(0.01)
        assert link.boundary["kind"] == "idle" and link.boundary["state"] == "held"
    finally:
        action.close()


def test_the_count_reads_memory_not_the_backend(tmp_path, monkeypatch):
    """Review of rev 6, point 3: iteration_status queries the backend for every listed evaluation."""
    clock, broker, _host, link, action = _base(tmp_path, monkeypatch)
    calls = []
    real = broker.iteration_status
    broker.idle_marks = lambda: (calls.append("marks"), {**real(), "evaluations": []})[1]
    broker.iteration_status = lambda: (calls.append("status"), real())[1]
    for _ in range(6):
        clock.now += 400
        action._idle(None)
    assert calls and set(calls) == {"marks"}


# ------------------------------------------------------------ never an ending
def test_escalate_never_ends_and_backs_off_whoever_answers(tmp_path, monkeypatch):
    clock, broker, host, link, action = _base(tmp_path, monkeypatch)
    windows = []
    for report in range(1, 7):
        start = clock.now
        while True:
            clock.now += 60
            reply = action._idle(STATED)
            assert not (reply or {}).get("end"), "a plateau never ends the run"
            if reply and reply.get("kind") == "idle":
                break
        windows.append(round(clock.now - start))
        assert link.boundary["idle"]["reports"] == report
        link.release(10, "keep trying", seq=reply["seq"])
    assert windows[:4] == [1800, 3600, 7200, 14400] and windows[4:] == [14400, 14400]
    assert "idle_plateau" not in [event for event, _ in host.journal.events]


def test_end_is_still_there_for_a_config_that_asks(tmp_path, monkeypatch):
    from test_idle_boundary import _idle_turns
    clock, broker, host, link, action = _base(tmp_path, monkeypatch, broker=_StatusBroker(stop=END))
    for _ in range(2):
        held = _idle_turns(action, clock, 5)[-1]
        link.release(10, None, seq=held["seq"])
    ended = _idle_turns(action, clock, 5)[-1]
    assert ended["hold"] is False and ended["end"] == "plateau"


def test_a_submit_resets_the_back_off(tmp_path, monkeypatch):
    clock, broker, _host, link, action = _base(tmp_path, monkeypatch)
    clock.now += 4000
    first = action._idle(None)
    link.release(10, "go", seq=first["seq"])
    clock.now += 7300  # twice the doubled window: the second report needs 3600 s
    second = action._idle(None)
    assert link.boundary["idle"]["reports"] == 2
    broker.submitted = 11
    action.after_eval("eval.submit_attempt", {"ok": True, "result": {}})
    assert link.boundary["state"] == "released" and link.boundary["released_by"] == "progress"
    assert action._tracker.reports == 0 and action._tracker.window_s() == 1800
    assert second["seq"] == link.boundary["seq"]


# ----------------------------------------------------------- the message, kept
def test_a_held_status_returns_within_its_bound(tmp_path, monkeypatch):
    clock, broker, _host, link, action = _base(tmp_path, monkeypatch, long_poll_s=0.3)
    clock.now += 4000
    action._idle(None)
    started = _real_time.monotonic()
    reply = _gate(action, broker).handle({"op": "eval.status"})
    assert 0.25 <= _real_time.monotonic() - started < 2.0
    assert reply["result"]["layer_above"]["state"] == "reviewing"


def test_a_release_during_the_hold_answers_it_with_the_message(tmp_path, monkeypatch):
    clock, broker, _host, link, action = _base(tmp_path, monkeypatch, long_poll_s=5.0)
    clock.now += 4000
    held = action._idle(None)
    threading.Timer(0.2, lambda: link.release(10, "try a larger neighbourhood", seq=held["seq"])).start()
    started = _real_time.monotonic()
    reply = _gate(action, broker).handle({"op": "eval.status"})
    assert _real_time.monotonic() - started < 3.0, "answered at the release, not at the bound"
    message = reply["result"]["message_from_layer_above"]
    assert "Message from the layer above: try a larger neighbourhood" in message
    assert "make a new attempt" in message and "layer_above" not in reply["result"]


def test_the_message_survives_a_call_that_timed_out(tmp_path, monkeypatch):
    """The release lands after the held call returned; the next call carries it, once."""
    clock, broker, _host, link, action = _base(tmp_path, monkeypatch)
    clock.now += 4000
    held = action._idle(None)
    broker.last_result = lambda req: {"attempt_id": "att-9"}
    gate = _gate(action, broker)
    assert "message_from_layer_above" not in gate.handle({"op": "eval.status"})["result"]
    link.release(10, "swap the cost model", seq=held["seq"])
    assert "swap the cost model" in gate.handle({"op": "eval.last_result"})["result"]["message_from_layer_above"]
    assert "message_from_layer_above" not in gate.handle({"op": "eval.status"})["result"]
    resumed = action.call("resume", {"round": 10, "seq": held["seq"], "timeout": 1})
    assert resumed["released"] is True and resumed["notice"] == "", "already delivered at the gate"
    path = action._messages_path()
    assert path.name == "idle_messages.json"
    assert json.loads(path.read_text())[str(held["seq"])]["delivered"] is True


def test_a_resume_carries_the_message_when_no_gate_call_came_first(tmp_path, monkeypatch):
    clock, broker, _host, link, action = _base(tmp_path, monkeypatch)
    clock.now += 4000
    held = action._idle(None)
    link.release(10, "keep going", seq=held["seq"])
    resumed = action.call("resume", {"round": 10, "seq": held["seq"], "timeout": 1})
    assert "keep going" in resumed["notice"]
    assert "message_from_layer_above" not in _gate(action, broker).handle({"op": "eval.status"})["result"]


def test_a_submit_under_a_held_boundary_passes_and_closes_it(tmp_path, monkeypatch):
    clock, broker, host, link, action = _base(tmp_path, monkeypatch, long_poll_s=5.0)
    clock.now += 4000
    held = action._idle(None)
    broker.submit_attempt = lambda req, requester=None: (setattr(broker, "submitted", 11), {"accepted": True})[1]
    started = _real_time.monotonic()
    reply = _gate(action, broker).handle({"op": "eval.submit_attempt", "attempt_id": "att-new"})
    assert reply["ok"] and _real_time.monotonic() - started < 1.0, "a submit is never held"
    assert link.boundary["released_by"] == "progress"
    assert link.release(10, "too late", seq=held["seq"]) == {"released": 10, "seq": held["seq"],
                                                             "already": "progress"}
    assert "idle_message_moot" in [event for event, _ in host.journal.events]


def test_an_unchanged_status_is_held_until_something_changes(tmp_path, monkeypatch):
    """Review of rev 6, point 8: a bound the gate keeps, not a text the model may ignore."""
    clock, broker, _host, link, action = _base(tmp_path, monkeypatch, long_poll_s=0.4)
    gate = _gate(action, broker)
    gate.handle({"op": "eval.status"})
    started = _real_time.monotonic()
    gate.handle({"op": "eval.status"})
    assert _real_time.monotonic() - started >= 0.35, "nothing changed: held"
    broker.running = 1
    started = _real_time.monotonic()
    gate.handle({"op": "eval.status"})
    assert _real_time.monotonic() - started < 0.2, "something runs: answered at once"


# --------------------------------------------------------------- the layer above
def _upper(tmp_path, base, *, link=None, timeout=30):
    from test_layers import _declare, _Host as _UpperHost, _Service
    from multivac_rsi.loop_operations.layer import LayerCoordinator
    host = _UpperHost(tmp_path / "L1")
    if link is True:
        host.layer_link = LayerLink(host, AgentProfile(host, "dsh", _harness(tmp_path / "lh")), index=1)
    coordinator = LayerCoordinator(
        host, structure=_declare(1, {"activation": {"plugin": "never"}, "max_turns_per_activation": 40,
                                     "activation_timeout_s": timeout}),
        index=1, service=_Service(base, lambda: False), lower_harness=tmp_path / "bh",
        workspace=host.workspace, profile=AgentProfile(host, "dsh", None), link=host.layer_link,
        poll_s=0.02, final_review=False)
    return host, coordinator


class _L2:
    """A thread standing in for L2: it releases L1's round boundaries, and answers an idle one with ``message``."""

    def __init__(self, link, message):
        self.link, self.message, self.seen = link, message, {}
        self.stop = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    silent = False

    def _run(self):
        while not self.stop.wait(0.01):
            boundary = self.link.status()["boundary"] or {}
            if boundary.get("state") != "held":
                continue
            if boundary.get("kind") == "idle":
                if self.silent:
                    continue
                self.seen.update(boundary["idle"])
                self.link.release(boundary["round"], self.message, seq=boundary["seq"])
            else:
                self.link.release(boundary["round"], None)


def _stack(tmp_path, monkeypatch, *, upper_link=None, l2_message=None):
    clock = _Clock(monkeypatch)
    broker = _StatusBroker(completed=0, stop=NO_TARGET)
    broker.submitted = 0
    base = _Host(tmp_path / "L0", broker)
    base.layer_link = LayerLink(base, AgentProfile(base, "dsh", _harness(tmp_path / "bh")), index=0)
    host, coordinator = _upper(tmp_path, base, link=upper_link)
    coordinator.l2 = _L2(host.layer_link, l2_message) if upper_link else None
    coordinator.start()
    lower = BaseLayerAction(base.layer_link, base)
    broker.completed = broker.submitted = 1
    lower.call("turn_end", {})
    assert lower.call("resume", {"round": 1, "timeout": 5})["released"] is True
    clock.now += 4000
    held = lower._idle(STATED)
    assert held["kind"] == "idle"
    deadline = _real_time.monotonic() + 5
    while coordinator.current is None and _real_time.monotonic() < deadline:
        _real_time.sleep(0.01)
    return clock, broker, base, lower, host, coordinator, held


def _released(lower, held):
    resumed = lower.call("resume", {"round": 1, "seq": held["seq"], "timeout": 10})
    assert resumed["released"] is True
    return resumed["notice"]


def test_the_layer_above_is_told_it_must_answer(tmp_path, monkeypatch):
    *_, coordinator, held = _stack(tmp_path, monkeypatch)
    try:
        brief = coordinator.current["brief"]
        assert "stopped trying" in brief and "You must answer" in brief and "layer continue -m" in brief
        assert "ends as 'plateau'" not in brief
    finally:
        coordinator.close()


def test_continue_sends_its_message_to_the_lower_agent(tmp_path, monkeypatch):
    _clock, _broker, base, lower, host, coordinator, held = _stack(tmp_path, monkeypatch)
    try:
        with pytest.raises(Exception, match="needs -m"):
            coordinator.continue_("   ")
        coordinator.continue_("Your local search is stuck; restart from the baseline with random restarts.")
        notice = _released(lower, held)
        assert "Message from the layer above: Your local search is stuck" in notice
        assert "make a new attempt" in notice
        events = [event for event, _ in host.journal.events]
        assert "layer_idle_unanswered" not in events
    finally:
        coordinator.close()


def test_a_pass_at_the_top_gets_the_platforms_message_and_never_ends(tmp_path, monkeypatch):
    _clock, _broker, base, lower, host, coordinator, held = _stack(tmp_path, monkeypatch)
    try:
        from multivac_rsi.layer_link import PLATFORM_CONTINUE
        coordinator.pass_("nothing to change")
        notice = _released(lower, held)
        assert PLATFORM_CONTINUE in notice
        events = [event for event, _ in host.journal.events]
        assert "layer_idle_unanswered" in events and "idle_unanswered_at_top" in events
    finally:
        coordinator.close()


def test_a_pass_goes_to_the_layer_above_and_its_message_comes_down(tmp_path, monkeypatch):
    """L1 waits on its own link; a thread standing in for L2 answers it. Neither waits on the other."""
    _clock, _broker, base, lower, host, coordinator, held = _stack(
        tmp_path, monkeypatch, upper_link=True, l2_message="L2 here: change the neighbourhood operator")
    try:
        coordinator.pass_("nothing to change")
        notice = _released(lower, held)
        seen = coordinator.l2.seen
        assert seen["escalated"] is True and seen["unanswered_by"] == "L1" and seen["decision"] == "pass"
        assert seen["lower"]["idle_seconds"] >= 1800
        assert "Message from the layer above: L2 here: change the neighbourhood operator" in notice
        events = [event for event, _ in host.journal.events]
        assert "layer_idle_escalated" in events and "idle_unanswered_at_top" not in events
    finally:
        coordinator.l2.stop.set()
        coordinator.close()


def test_when_the_layer_above_also_passes_the_platform_answers(tmp_path, monkeypatch):
    from multivac_rsi.layer_link import PLATFORM_CONTINUE
    _clock, _broker, base, lower, host, coordinator, held = _stack(tmp_path, monkeypatch, upper_link=True,
                                                                   l2_message=None)
    try:
        coordinator.pass_("nothing to change")
        assert PLATFORM_CONTINUE in _released(lower, held)
        assert "idle_unanswered_at_top" in [event for event, _ in host.journal.events]
    finally:
        coordinator.l2.stop.set()
        coordinator.close()


def test_continue_is_for_an_idle_report_only(tmp_path):
    from test_layers import _Host as _UpperHost
    host, coordinator = _upper(tmp_path, _UpperHost(tmp_path / "L0x"))
    coordinator.current = {"id": "a001", "kind": "round", "state": "open", "round": 1}
    with pytest.raises(Exception, match="answers an idle report"):
        coordinator.continue_("go on")


# ---------------------------------------------------------------- the policy
def test_on_exhausted_is_read_and_written_back():
    from multivac_rsi.iteration_stop import DEFAULT_IDLE, IdleBound
    assert DEFAULT_IDLE.on_exhausted == "escalate"
    assert IterationStop.from_mapping(END).idle_bound() == IdleBound(5, 1800, 2, "end")
    assert IterationStop.from_mapping(END).to_dict()["idle"]["on_exhausted"] == "end"
    with pytest.raises(ValueError, match="escalate"):
        IterationStop.from_mapping({**NO_TARGET, "idle": {"on_exhausted": "stop"}})
    assert "does not end because you stopped" in IterationStop.from_mapping(NO_TARGET).target_text()
    assert "plateau" in IterationStop.from_mapping(END).target_text()


def test_a_run_may_not_turn_a_packages_end_into_escalate():
    from types import SimpleNamespace
    from multivac_rsi.task_setups.configured import refuse_a_raised_idle_bound
    package = SimpleNamespace(task_spec=SimpleNamespace(extra={"iteration_stop": END}))
    with pytest.raises(ValueError, match="on_exhausted"):
        refuse_a_raised_idle_bound(package, {"stop": {**END, "idle": {**END["idle"], "on_exhausted": "escalate"}}})
    refuse_a_raised_idle_bound(package, {"stop": END})
    escalating = SimpleNamespace(task_spec=SimpleNamespace(extra={"iteration_stop": NO_TARGET}))
    refuse_a_raised_idle_bound(escalating, {"stop": END})


def test_rounds_since_best_counts_ties_as_no_improvement():
    from types import SimpleNamespace
    from multivac_rsi.eval_broker import EvalBroker
    broker = SimpleNamespace(
        best_scored_attempt=lambda: {"attempt_id": "a2", "score": 0.9, "direction": "maximize"},
        scored_attempts=lambda: tuple({"attempt_id": aid} for aid in ("a1", "a2", "a3", "a4")))
    assert EvalBroker.rounds_since_best(broker) == {"rounds_since_best": 2, "best_attempt_id": "a2",
                                                    "best_score": 0.9, "direction": "maximize"}


def test_the_upper_view_states_rounds_since_best(tmp_path, monkeypatch):
    clock, broker, host, link, action = _base(tmp_path, monkeypatch)
    broker.rounds_since_best = lambda: {"rounds_since_best": 4, "best_attempt_id": "att-3"}
    assert link.status()["since_best"]["rounds_since_best"] == 4
    clock.now += 4000
    action._idle(None)
    assert link.boundary["idle"]["rounds_since_best"] == 4


# ------------------------------------------------- review of rev 6.1, A to E
def test_the_clock_refreshes_an_evaluation_nobody_asked_about(tmp_path, monkeypatch):
    """A: the broker finalizes an evaluation only inside a status read; an Agent that sleeps reads none."""
    clock, broker, _host, link, action = _base(tmp_path, monkeypatch)
    broker.submitted, broker.running = 11, 1
    finished = {"done": False}
    real = broker.iteration_status

    def refresh():
        if finished["done"]:
            broker.running, broker.completed = 0, 11
        return real()

    broker.idle_marks = lambda: {**real(), "evaluations": []}
    broker.iteration_status = refresh
    action.REFRESH_AFTER_S = 0.0
    finished["done"] = True  # the backend has finished it; nothing has read that yet
    action._refresh_if_stale()
    assert broker.running == 0, "the clock's one refresh finalized it"


def test_the_cli_says_how_long_it_waits_and_the_gate_holds_no_longer(tmp_path, monkeypatch):
    """B: eval status carries its client timeout; the hold stays 10 s inside it."""
    import argparse
    import multivac_rsi.agent_cli as cli
    sent = {}
    monkeypatch.setattr(cli, "_call", lambda op, payload, timeout_s: (sent.update(payload), {"ok": True})[1])
    monkeypatch.setattr(cli, "_emit_response", lambda resp, raw=False: 0)
    cli.cmd_eval_lifecycle(argparse.Namespace(eval_cmd="status", timeout=30.0, raw=False, attempt_id=None))
    assert sent == {"timeout_s": 30.0}
    clock, broker, _host, link, action = _base(tmp_path, monkeypatch, long_poll_s=5.0)
    clock.now += 4000
    action._idle(None)
    started = _real_time.monotonic()
    _gate(action, broker).handle({"op": "eval.status", "timeout_s": 10.3})
    assert _real_time.monotonic() - started < 1.5, "min(90, timeout_s - 10)"


def test_a_reply_nobody_read_does_not_deliver_the_message(tmp_path, monkeypatch):
    """C: delivered once the Agent acknowledged printing it, not when the reply was built (Q8 A)."""
    clock, broker, _host, link, action = _base(tmp_path, monkeypatch)
    clock.now += 4000
    held = action._idle(None)
    link.release(10, "swap the cost model", seq=held["seq"])
    gate = _gate(action, broker)
    lost = gate.handle({"op": "eval.status"}, written=False)
    assert "swap the cost model" in lost["result"]["message_from_layer_above"]
    assert "_after_send" not in lost, "the hook never goes on the wire"
    again = gate.handle({"op": "eval.status"})
    assert "swap the cost model" in again["result"]["message_from_layer_above"], "carried again"
    assert "message_from_layer_above" not in gate.handle({"op": "eval.status"})["result"]


def test_a_layer_above_that_never_answers_does_not_hold_the_run_below(tmp_path, monkeypatch):
    """D: L1's wait on L2 is bounded; then the top's answer is given."""
    from multivac_rsi.layer_link import PLATFORM_CONTINUE
    _clock, _broker, base, lower, host, coordinator, held = _stack(tmp_path, monkeypatch, upper_link=True,
                                                                   l2_message=None)
    coordinator.l2.silent = True
    coordinator.escalation_wait_s = 0.5
    try:
        coordinator.pass_("nothing to change")
        assert PLATFORM_CONTINUE in _released(lower, held)
        events = [event for event, _ in host.journal.events]
        assert "layer_idle_escalation_timed_out" in events and "idle_unanswered_at_top" in events
    finally:
        coordinator.l2.stop.set()
        coordinator.close()


def test_a_submit_during_the_review_answers_the_report_and_nothing_climbs(tmp_path, monkeypatch):
    """E: after released_by progress, the open activation's pass neither escalates nor takes the top."""
    _clock, broker, base, lower, host, coordinator, held = _stack(tmp_path, monkeypatch)
    try:
        broker.submitted = 2
        lower.after_eval("eval.submit_attempt", {"ok": True, "result": {}})
        assert base.layer_link.boundary["released_by"] == "progress"
        coordinator.pass_("nothing to change")
        deadline = _real_time.monotonic() + 5
        while coordinator.handled_seq != held["seq"] and _real_time.monotonic() < deadline:
            _real_time.sleep(0.01)
        events = [event for event, _ in host.journal.events]
        assert "idle_answer_moot" in events
        assert "layer_idle_unanswered" not in events and "idle_unanswered_at_top" not in events
    finally:
        coordinator.close()


# ----------------------------------------------- review of 01fb385b, 1 to 4
def test_a_submit_while_the_layer_above_is_asked_frees_the_middle_layer(tmp_path, monkeypatch):
    """1: L1 stops waiting on L2 as soon as L0 moves on, and takes its own question back."""
    _clock, broker, base, lower, host, coordinator, held = _stack(tmp_path, monkeypatch, upper_link=True)
    coordinator.l2.silent = True
    coordinator.escalation_poll_s = 0.05
    try:
        coordinator.pass_("nothing to change")
        deadline = _real_time.monotonic() + 5
        while (host.layer_link.boundary or {}).get("kind") != "idle" and _real_time.monotonic() < deadline:
            _real_time.sleep(0.01)
        broker.submitted = 2
        lower.after_eval("eval.submit_attempt", {"ok": True, "result": {}})
        while coordinator.handled_seq != held["seq"] and _real_time.monotonic() < deadline:
            _real_time.sleep(0.01)
        assert coordinator.handled_seq == held["seq"], "free before any bound ran out"
        assert host.layer_link.boundary["released_by"] == "withdrawn"
        events = [event for event, _ in host.journal.events]
        assert "idle_answer_moot" in events and "idle_unanswered_at_top" not in events
    finally:
        coordinator.l2.stop.set()
        coordinator.close()


def test_the_wait_on_the_layer_above_is_one_activation_and_a_margin(tmp_path, monkeypatch):
    """1: not 3 x 21600 s; and 2: the question nobody answered is taken back."""
    import multivac_rsi.loop_operations.layer as layer
    from multivac_rsi.layer_link import PLATFORM_CONTINUE
    monkeypatch.setattr(layer, "ESCALATION_MARGIN_S", 0.3)
    _clock, _broker, base, lower, host, coordinator, held = _stack(tmp_path, monkeypatch, upper_link=True)
    coordinator.l2.silent = True
    coordinator.escalation_poll_s = 0.05
    coordinator.activation_timeout_s = 0.3
    try:
        coordinator.pass_("nothing to change")
        assert PLATFORM_CONTINUE in _released(lower, held)
        boundary = host.layer_link.boundary
        assert boundary["kind"] == "idle" and boundary["released_by"] == "withdrawn"
        assert host.layer_link.release(boundary["round"], "late", seq=boundary["seq"])["already"] == "withdrawn"
        assert host.layer_link.open_idle_boundary({"next": True}) is not None, "nothing stale left held"
    finally:
        coordinator.l2.stop.set()
        coordinator.close()


def test_a_plateau_is_journaled_once(tmp_path, monkeypatch):
    """3: under end, every clock tick and gate call after it says plateau again."""
    clock, broker, host, link, action = _base(tmp_path, monkeypatch, broker=_StatusBroker(stop={
        **NO_TARGET, "idle": {"turns": 1, "seconds": 60, "boundaries": 1, "on_exhausted": "end"}}))
    clock.now += 200
    first = action._idle(None)
    link.release(10, None, seq=first["seq"])
    for _ in range(5):
        clock.now += 200
        assert action._idle(None)["end"] == "plateau"
    assert [event for event, _ in host.journal.events].count("idle_plateau") == 1


def test_a_reference_under_way_is_waiting_not_idle():
    """4: submission_counts skips references, so idle_marks lists them as under way."""
    import threading as _threading
    from types import SimpleNamespace
    from multivac_rsi.eval_broker import EvalBroker
    from multivac_rsi.idle_boundary import progress_marks
    broker = SimpleNamespace(
        _evaluation_result_lock=_threading.Lock(), _history=[1],
        _pending_evaluations={"ref-1": {"reference_id": "baseline", "finalized": False},
                              "att-1": {"finalized": True}},
        submission_counts=lambda: {"submitted": 1, "completed": 1, "running": 0, "failed": 0, "refused": 0},
        selected_attempt_id=None, finish_request=lambda: None)
    assert progress_marks(EvalBroker.idle_marks(broker))["running"] == 1
    broker._pending_evaluations["ref-1"]["finalized"] = True
    assert progress_marks(EvalBroker.idle_marks(broker))["running"] == 0


def test_the_runners_probe_is_not_the_agents_call(tmp_path, monkeypatch):
    """Review of 93c57f36: the turn watch fallback must neither be held nor carry off a message."""
    from multivac_rsi.agent_gate import PROBE_FIELD
    clock, broker, _host, link, action = _base(tmp_path, monkeypatch, long_poll_s=5.0)
    clock.now += 4000
    held = action._idle(None)
    link.release(10, "swap the cost model", seq=held["seq"])
    gate = _gate(action, broker)
    started = _real_time.monotonic()
    probe = gate.handle({"op": "eval.status", "timeout_s": 30.0, PROBE_FIELD: True})
    assert _real_time.monotonic() - started < 1.0 and "message_from_layer_above" not in probe["result"]
    assert "swap the cost model" in gate.handle({"op": "eval.status"})["result"]["message_from_layer_above"]


def test_the_probe_mark_on_a_submit_is_ignored(tmp_path, monkeypatch):
    """Review of b68d5cf1: the Agent shares the gate; a marked submit still answers the idle report."""
    from multivac_rsi.agent_gate import PROBE_FIELD
    clock, broker, _host, link, action = _base(tmp_path, monkeypatch)
    clock.now += 4000
    action._idle(None)
    broker.submit_attempt = lambda req, requester=None: (setattr(broker, "submitted", 11), {"accepted": True})[1]
    assert _gate(action, broker).handle({"op": "eval.submit_attempt", "attempt_id": "att-new",
                                         PROBE_FIELD: True})["ok"]
    assert link.boundary["released_by"] == "progress"


def test_escalate_after_absorptions_is_optional_and_penetrates_when_configured(tmp_path, monkeypatch):
    """Default None preserves local absorption; setting K escalates on the (K+1)-th unproductive absorption."""
    from multivac_rsi.loop_operations.layer import LayerCoordinator, check_settings
    from test_layers import _declare, _Host as _UpperHost, _Service

    # Validation checks
    check_settings({"escalate_after_absorptions": 2, "max_unproductive_wall_s": 600}, "L1")
    check_settings({"escalate_after_absorptions": None, "max_unproductive_wall_s": None}, "L1")
    for bad in (0, -1, True, "2"):
        with pytest.raises(ValueError, match="escalate_after_absorptions"):
            check_settings({"escalate_after_absorptions": bad}, "L1")
    for bad in (0, -5, True, "60"):
        with pytest.raises(ValueError, match="max_unproductive_wall_s"):
            check_settings({"max_unproductive_wall_s": bad}, "L1")

    broker = _StatusBroker(completed=1, stop=NO_TARGET)
    broker.submitted = 1
    base = _Host(tmp_path / "L0", broker)
    base.layer_link = LayerLink(base, AgentProfile(base, "dsh", _harness(tmp_path / "bh")), index=0)

    def make_coord(name, extra_settings):
        host = _UpperHost(tmp_path / name)
        host.layer_link = LayerLink(host, AgentProfile(host, "dsh", _harness(tmp_path / f"{name}_h")), index=1)
        settings = {"activation": {"plugin": "never"}, "max_turns_per_activation": 40,
                    "activation_timeout_s": 30, **extra_settings}
        coord = LayerCoordinator(
            host, structure=_declare(1, settings), index=1,
            service=_Service(base, lambda: False), lower_harness=tmp_path / "bh",
            workspace=host.workspace, profile=AgentProfile(host, "dsh", None),
            link=host.layer_link, poll_s=0.02, final_review=False,
        )
        return host, coord

    # 1. Default None: repeated local continue answers are absorbed locally, never waking L2.
    host_default, coord_default = make_coord("L1_default", {})
    l2_default = _L2(host_default.layer_link, "from L2")
    try:
        for seq in (1, 2, 3):
            coord_default._idle = {"seq": seq, "facts": {"accepted_submits": 1, "on_exhausted": "escalate"}}
            coord_default.activations.append({"idle": {"seq": seq}, "decision": {"kind": "continue", "note": f"local-{seq}"}})
            assert coord_default._idle_answer(seq, len(coord_default.activations) - 1) == f"local-{seq}"
        assert l2_default.seen == {}
    finally:
        l2_default.stop.set()

    # 2. escalate_after_absorptions=1: 1st absorption stays local, 2nd penetrates to L2 with prior_absorptions.
    host_esc, coord_esc = make_coord("L1_esc", {"escalate_after_absorptions": 1})
    l2_esc = _L2(host_esc.layer_link, "L2 breakthrough guidance")
    try:
        coord_esc._idle = {"seq": 1, "facts": {"accepted_submits": 1, "on_exhausted": "escalate"}}
        coord_esc.activations.append({"idle": {"seq": 1}, "decision": {"kind": "continue", "note": "try A"}})
        assert coord_esc._idle_answer(1, len(coord_esc.activations) - 1) == "try A"
        assert l2_esc.seen == {}

        coord_esc._idle = {"seq": 2, "facts": {"accepted_submits": 1, "on_exhausted": "escalate"}}
        coord_esc.activations.append({"idle": {"seq": 2}, "decision": {"kind": "continue", "note": "try B"}})
        ans = coord_esc._idle_answer(2, len(coord_esc.activations) - 1)
        assert ans == "L2 breakthrough guidance"
        assert l2_esc.seen.get("escalated") is True
        assert len(l2_esc.seen.get("prior_absorptions") or ()) == 2

        # After progress (accepted_submits increased), absorption streak resets.
        l2_esc.seen.clear()
        coord_esc._idle = {"seq": 3, "facts": {"accepted_submits": 2, "on_exhausted": "escalate"}}
        coord_esc.activations.append({"idle": {"seq": 3}, "decision": {"kind": "continue", "note": "try C"}})
        assert coord_esc._idle_answer(3, len(coord_esc.activations) - 1) == "try C"
        assert l2_esc.seen == {}
    finally:
        l2_esc.stop.set()


def test_max_unproductive_wall_s_wakes_upper_layer(tmp_path):
    """When max_unproductive_wall_s elapses without new rounds, coordinator wakes the layer above."""
    from multivac_rsi.loop_operations.layer import LayerCoordinator
    from test_layers import _declare, _Host as _UpperHost, _Service

    broker = _StatusBroker(completed=1, stop=NO_TARGET)
    base = _Host(tmp_path / "L0", broker)
    base.layer_link = LayerLink(base, AgentProfile(base, "dsh", _harness(tmp_path / "bh")), index=0)
    host = _UpperHost(tmp_path / "L1_wall")
    host.layer_link = LayerLink(host, AgentProfile(host, "dsh", _harness(tmp_path / "L1_wall_h")), index=1)
    coord = LayerCoordinator(
        host,
        structure=_declare(1, {"activation": {"plugin": "never"}, "max_turns_per_activation": 40,
                               "activation_timeout_s": 30, "max_unproductive_wall_s": 0.05}),
        index=1,
        service=_Service(base, lambda: True),
        lower_harness=tmp_path / "bh",
        workspace=host.workspace,
        profile=AgentProfile(host, "dsh", None),
        link=host.layer_link,
        poll_s=0.02,
        final_review=False,
    )
    coord.lower_id = "lx-L0"
    l2 = _L2(host.layer_link, "L2 wall watchdog advice")
    try:
        coord._last_progress_mono = _real_time.monotonic() - 1.0
        coord._maybe_escalate_unproductive_wall()
        assert l2.seen.get("watchdog") is True
        assert l2.seen.get("max_unproductive_wall_s") == 0.05
        assert any("L2 wall watchdog advice" in str(u.get("note", "")) for u in coord.own_updates)
    finally:
        l2.stop.set()
