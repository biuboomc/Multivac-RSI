"""Waiting on the platform is progress; a turn with nothing in flight is not.

v02cua-osworld-smoke-20261115e (dsh): the Agent started ``multivac-rsi eval wait``
as a background job at 08:02:45Z and polled ``eval attempt-status`` every ten
minutes while the evaluation ran for 94 minutes. The wait blocked on its Gate
socket without a byte or a tick of CPU and was the only process the turn watch
saw (dsh runs in the runner; each poll started and ended between samples), so
at 08:57:45Z -- the 3300 s bound after the wait started -- the watch stopped it
and the turn ended as ``turn_inactive``. These tests replay that timeline on a
fake clock against the Gate's answer to ``gate.activity``.
"""
import json
import os
import socket
import threading
import time
from pathlib import Path

import pytest

from multivac_rsi.runner.turn_watch import (ERROR_KIND, TurnWatch, WatchedHarness, gate_activity_probe,
                                       platform_progress_at, watched)

BOUND = 3300.0
STEP = 5.0
#: The one process the watch could see in that run: the eval wait, blocked on its socket.
SILENT = {4242: (100, 7)}


class Timeline:
    """A fake clock that advances one sample per read, and the Gate's view of it."""

    def __init__(self, *, calls=(), open_calls=(), evaluations=(), horizon=8000.0):
        self.t = 0.0
        self.calls = sorted(calls)  # times at which an Agent call started/ended
        self.open_calls = list(open_calls)  # (start, end) of calls the Gate is serving
        self.evaluations = list(evaluations)  # (start, end) of evaluations in flight
        self.horizon = horizon
        self.asked = []
        self.done = threading.Event()

    def clock(self):
        value = self.t
        self.t += STEP
        if self.t > self.horizon:
            self.done.set()
        return value

    def activity(self):
        now = self.t - STEP  # the time the watch just read
        self.asked.append(now)
        seen = [at for at in self.calls if at <= now]
        seen += [end for start, end in self.open_calls if end <= now]
        seen += [start for start, end in self.open_calls if start <= now]
        return {"calls_open": sum(start <= now < end for start, end in self.open_calls),
                "last_call_age_s": (now - max(seen)) if seen else None,
                "evaluations_in_flight": sum(start <= now < end for start, end in self.evaluations)}


def _watch(timeline, *, platform="timeline", sampler=None):
    killed = []
    watch = TurnWatch(BOUND, root=1, interval_s=0.0005,
                      sampler=sampler or (lambda root: dict(SILENT)),
                      clock=timeline.clock, kill=killed.append,
                      platform=timeline.activity if platform == "timeline" else platform)
    watch._baseline = frozenset()
    thread = threading.Thread(target=watch._run, daemon=True)
    watch._thread = thread
    thread.start()
    _until_done(timeline, thread)
    watch._stop.set()
    thread.join(10)
    assert timeline.done.is_set() or watch.fired, "the fake timeline never ran out"
    return watch, killed


def _until_done(timeline, thread, limit_s=60.0):
    deadline = time.monotonic() + limit_s
    while thread.is_alive() and not timeline.done.is_set() and time.monotonic() < deadline:
        time.sleep(0.01)


def _polls(start, end, every):
    at, out = start, []
    while at < end:
        out.append(at)
        at += every
    return out


# -- the run's pattern -------------------------------------------------------------------------

def test_the_osworld_run_is_not_stopped_while_its_eval_wait_is_open():
    # bash-1 held ``eval wait`` open on the Gate from 08:02:45 (t=0) until the
    # watch killed it at t=3300; afterwards a second wait (bash-2) from t=3308.
    # Evaluation: 94 minutes. Status polls every ten minutes.
    timeline = Timeline(open_calls=[(0, 5645), (3308, 5645)], evaluations=[(-3, 5645)],
                        calls=_polls(6, 5645, 600), horizon=5600)
    watch, killed = _watch(timeline)
    assert not watch.fired and not killed
    assert timeline.asked, "the watch never asked the Gate before its bound"


def test_a_long_evaluation_with_sparse_polls_and_no_open_call_is_not_stopped():
    # The same evaluation without a blocking wait: the Agent sleeps between
    # polls (a sleep is a silent process, too) and every poll is a short call.
    timeline = Timeline(evaluations=[(0, 5640)], calls=_polls(0, 5640, 600), horizon=5600)
    watch, killed = _watch(timeline)
    assert not watch.fired and not killed


def test_sparse_polls_alone_keep_a_turn_alive_while_they_come_within_the_bound():
    # No evaluation in flight at all: Gate calls every 3000 s are still the
    # turn doing something on the platform.
    timeline = Timeline(calls=_polls(0, 9000, 3000), horizon=8800)
    watch, killed = _watch(timeline)
    assert not watch.fired and not killed


# -- a stuck turn is still stopped -------------------------------------------------------------

def test_a_stuck_turn_with_nothing_on_the_gate_is_stopped_at_the_bound():
    timeline = Timeline(calls=[0.0], horizon=8000)
    watch, killed = _watch(timeline)
    assert watch.fired and killed == list(SILENT)
    assert BOUND <= watch.silent_s < BOUND + 2 * STEP


def test_a_stuck_turn_that_never_called_the_gate_is_stopped_at_the_bound():
    watch, killed = _watch(Timeline(horizon=8000))
    assert watch.fired and killed == list(SILENT) and watch.silent_s < BOUND + 2 * STEP


def test_after_the_evaluation_ends_the_turn_has_one_bound_to_act():
    # The evaluation ends at t=4000 and the Agent never calls again: the watch
    # last saw it in flight at its probe before 4000, and fires one bound later.
    timeline = Timeline(evaluations=[(0, 4000)], calls=[0.0], horizon=12000)
    watch, killed = _watch(timeline)
    assert watch.fired and killed
    in_flight = [at for at in timeline.asked if at < 4000]
    assert in_flight and timeline.asked[-1] >= in_flight[-1] + BOUND
    assert timeline.asked[-1] < 4000 + BOUND + 2 * STEP


def test_an_unreachable_gate_is_no_evidence():
    def down():
        raise ConnectionRefusedError("gate is gone")

    watch, killed = _watch(Timeline(horizon=8000), platform=down)
    assert watch.fired and killed and watch.silent_s < BOUND + 2 * STEP
    assert watch.platform_said == {"error": "ConnectionRefusedError"}


def test_without_a_gate_the_watch_fires_as_before():
    watch, killed = _watch(Timeline(horizon=8000), platform=None)
    assert watch.fired and killed and watch.silent_s < BOUND + 2 * STEP


def test_process_progress_alone_still_counts_and_the_gate_is_not_asked():
    ticks = iter(range(10 ** 6))
    timeline = Timeline(horizon=8000)
    watch, killed = _watch(timeline, sampler=lambda root: {4242: (next(ticks), 0)})
    assert not watch.fired and not killed and timeline.asked == []


# -- boundaries --------------------------------------------------------------------------------

@pytest.mark.parametrize("activity, expected", [
    ({"calls_open": 1, "last_call_age_s": 9999}, 100.0),
    ({"evaluations_in_flight": 2}, 100.0),
    ({"calls_open": 0, "last_call_age_s": 40.0, "evaluations_in_flight": 0}, 60.0),
    ({"last_call_age_s": 0}, 100.0),
    ({"calls_open": True, "evaluations_in_flight": True}, None),  # not counts
    ({"last_call_age_s": -1}, None),
    ({"last_call_age_s": "40"}, None),
    ({"calls_open": 0, "last_call_age_s": None, "evaluations_in_flight": 0}, None),
    ({}, None),
    (None, None),
    ("busy", None),
])
def test_what_counts_as_the_gate_having_seen_progress(activity, expected):
    assert platform_progress_at(activity, 100.0) == expected


#: The watch's first sample (its clock's second read): the silence is counted from here.
FIRST = STEP


def test_a_gate_call_exactly_one_bound_ago_does_not_keep_the_turn():
    # Last call at the first sample; one bound later its age is the bound itself: no evidence.
    timeline = Timeline(calls=[FIRST], horizon=8000)
    watch, _ = _watch(timeline)
    assert watch.fired and timeline.asked == [FIRST + BOUND]


def test_a_gate_call_just_inside_the_bound_moves_the_clock_to_it():
    # Silent processes from the first sample, one Gate call a sample later: the
    # watch, asked at the bound, moves its last progress to that call and fires
    # one bound after it.
    timeline = Timeline(calls=[FIRST + STEP], horizon=8000)
    watch, _ = _watch(timeline)
    assert watch.fired
    assert timeline.asked == [FIRST + BOUND, FIRST + STEP + BOUND]


def test_the_gate_suspends_the_clock_and_heartbeats_continue():
    beats = []
    timeline = Timeline(open_calls=[(0, 20000)], horizon=7000)
    watch = TurnWatch(BOUND, root=1, interval_s=0.0005, sampler=lambda root: dict(SILENT),
                      clock=timeline.clock, kill=lambda pid: None, platform=timeline.activity,
                      beat=lambda: beats.append(timeline.t))
    watch._baseline = frozenset()
    thread = threading.Thread(target=watch._run, daemon=True)
    thread.start()
    _until_done(timeline, thread)
    watch._stop.set()
    thread.join(10)
    assert not watch.fired
    # A beat at the first sample, then one each time the Gate vouched for the turn,
    # so the transport's longer bound never sees a silent session.
    assert len(beats) >= 3
    assert max(b - a for a, b in zip(beats, beats[1:])) <= BOUND + 2 * STEP


# -- real processes ----------------------------------------------------------------------------

class _SilentToolEngine:
    """A turn whose only process is a silent wait, like ``multivac-rsi eval wait`` on its socket."""

    def __init__(self, seconds):
        self.seconds = seconds

    def run_turn(self, prompt, *, session_id=None):
        import subprocess
        import sys
        from multivac_rsi.runner.harness import HarnessTurnResult
        proc = subprocess.run([sys.executable, "-c", f"import time; time.sleep({self.seconds})"])
        if proc.returncode == 0:
            return HarnessTurnResult(messages=())
        return HarnessTurnResult(messages=(), status="error", error=f"exit {proc.returncode}")


@pytest.mark.skipif(not os.path.isdir("/proc/self"), reason="needs /proc")
def test_a_real_silent_wait_survives_while_the_gate_has_it_open():
    asked = []
    harness = watched(_SilentToolEngine(6), {"RSI_TURN_INACTIVITY_S": "2"},
                      platform=lambda: asked.append(1) or {"calls_open": 1})
    result = harness.run_turn("go")
    assert result.status == "ok" and asked


@pytest.mark.skipif(not os.path.isdir("/proc/self"), reason="needs /proc")
def test_a_real_silent_wait_is_stopped_when_the_gate_has_nothing():
    started = time.monotonic()
    harness = watched(_SilentToolEngine(600), {"RSI_TURN_INACTIVITY_S": "2"},
                      platform=lambda: {"calls_open": 0, "last_call_age_s": 9999.0,
                                        "evaluations_in_flight": 0})
    result = harness.run_turn("go")
    assert result.error_kind == ERROR_KIND and time.monotonic() - started < 30


# -- the harness wrapper and the probe ---------------------------------------------------------

class _Engine:
    def run_turn(self, prompt, *, session_id=None):
        from multivac_rsi.runner.harness import HarnessTurnResult
        return HarnessTurnResult(messages=())


class _Fired:
    def __init__(self, bound_s, *, beat=None, platform=None):
        self.fired, self.silent_s = True, bound_s
        self.platform_said = platform() if platform else None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None


def test_the_turn_error_says_what_the_gate_said():
    harness = WatchedHarness(_Engine(), 3300, watch_factory=_Fired,
                             platform=lambda: {"calls_open": 0, "last_call_age_s": 4000.0,
                                               "evaluations_in_flight": 0})
    result = harness.run_turn("go")
    assert result.status == "error" and result.error_kind == ERROR_KIND
    assert "no progress" in result.error
    assert "evaluations_in_flight=0" in result.error and "last_call_age_s=4000.0" in result.error


def test_watched_asks_the_turns_gate_only_when_it_has_one(monkeypatch):
    environ = {"RSI_TURN_INACTIVITY_S": "3300"}
    assert watched(_Engine(), environ)._platform is None
    environ["RSI_AGENT_GATE"] = "/nonexistent/agent.sock"
    assert callable(watched(_Engine(), environ)._platform)


class _FakeGate:
    """A Unix-socket Gate answering by op, recording what it was asked."""

    def __init__(self, path: Path, answers):
        self.path, self.answers, self.ops = path, answers, []
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(str(path))
        self.server.listen(8)
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        while True:
            try:
                conn, _ = self.server.accept()
            except OSError:
                return
            with conn:
                data = b""
                while not data.endswith(b"\n"):
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    data += chunk
                op = json.loads(data)["op"]
                self.ops.append(op)
                conn.sendall(json.dumps(self.answers(op)).encode() + b"\n")

    def close(self):
        self.server.close()


@pytest.fixture
def short_dir():
    import tempfile
    path = Path(tempfile.mkdtemp(prefix="tw-"))
    yield path
    for child in path.iterdir():
        child.unlink()
    path.rmdir()


def test_the_probe_reads_gate_activity(short_dir):
    activity = {"calls_open": 1, "last_call_age_s": 3.0, "evaluations_in_flight": 1}
    gate = _FakeGate(short_dir / "g.sock", lambda op: {"ok": True, "result": activity})
    try:
        probe = gate_activity_probe({"RSI_AGENT_GATE": str(gate.path)})
        assert probe() == activity and gate.ops == ["gate.activity"]
    finally:
        gate.close()


def test_the_probe_falls_back_to_eval_status_on_an_older_gate(short_dir):
    def answers(op):
        if op == "gate.activity":
            return {"ok": False, "error": {"type": "ValueError", "message": "unknown op: gate.activity"}}
        return {"ok": True, "result": {"completed_attempts": 0, "evaluations": [
            {"attempt_id": "att-1", "status": "running"}, {"attempt_id": "att-0", "status": "completed"}]}}

    gate = _FakeGate(short_dir / "g.sock", answers)
    try:
        said = gate_activity_probe({"RSI_AGENT_GATE": str(gate.path)})()
        assert said == {"evaluations_in_flight": 1}
        assert platform_progress_at(said, 10.0) == 10.0
        assert gate.ops == ["gate.activity", "eval.status"]
    finally:
        gate.close()


# -- the Gate's side ---------------------------------------------------------------------------

def test_the_gate_counts_open_agent_calls_and_in_flight_evaluations(fake_backend, tmp_path, short_dir):
    from multivac_rsi.agent_gate import AgentGateServer, call_gate
    from multivac_rsi.host import Host
    from conftest import make_task

    host = Host.create(make_task(strict=False), fake_backend, tmp_path / "r")
    gate = AgentGateServer(host.gateway, short_dir / "a.sock", audit_path=tmp_path / "audit.jsonl")
    release, entered = threading.Event(), threading.Event()
    original = gate._handler.handle

    def handle(req):
        if req.get("op") == "eval.wait":
            entered.set()
            release.wait(30)
            return {"ok": True, "result": {"status": "completed"}}
        return original(req)

    gate._handler.handle = handle

    class Broker:
        running = 1

        def active_evaluations(self):
            return self.running

    try:
        gate.start()
        path = str(gate.sock_path)
        fresh = call_gate(path, {"op": "gate.activity"})
        assert fresh == {"ok": True, "result": {"calls_open": 0, "last_call_age_s": None,
                                                 "evaluations_in_flight": 0}}
        gate._eval_broker = Broker()
        waiter = threading.Thread(target=lambda: call_gate(path, {"op": "eval.wait", "attempt_id": "a"}),
                                  daemon=True)
        waiter.start()
        assert entered.wait(10)
        during = call_gate(path, {"op": "gate.activity"})["result"]
        assert during["calls_open"] == 1 and during["evaluations_in_flight"] == 1
        release.set()
        waiter.join(10)
        Broker.running = 0
        time.sleep(0.05)
        after = call_gate(path, {"op": "gate.activity"})["result"]
        assert after["calls_open"] == 0 and after["evaluations_in_flight"] == 0
        assert 0.05 <= after["last_call_age_s"] < 5
        # The runner's question is not an Agent call: it moves no clock and is not audited.
        time.sleep(0.05)
        again = call_gate(path, {"op": "gate.activity"})["result"]
        assert again["last_call_age_s"] > after["last_call_age_s"]
        audit = (tmp_path / "audit.jsonl").read_text(encoding="utf-8")
        assert "gate.activity" not in audit and "eval.wait" in audit
    finally:
        release.set()
        gate.stop()


def test_the_fallback_counts_only_evaluations_still_going(short_dir):
    """A rejected evaluation is over: on the broker it is terminal, and was "in flight" here for ever.

    Review of 0a50dd94: the fallback treated every status but completed,
    failed and cancelled as in flight, so one rejected receipt kept a turn
    "progressing" for the rest of the session.
    """
    def answers(op):
        if op == "gate.activity":
            return {"ok": False, "error": {"type": "ValueError", "message": "unknown op: gate.activity"}}
        return {"ok": True, "result": {"completed_attempts": 1, "evaluations": [
            {"attempt_id": "att-1", "status": "rejected", "terminal": True},
            {"attempt_id": "att-2", "status": "running", "terminal": False},
            {"attempt_id": "att-3", "status": "queued"}]}}

    gate = _FakeGate(short_dir / "g.sock", answers)
    try:
        said = gate_activity_probe({"RSI_AGENT_GATE": str(gate.path)})()
        assert said == {"evaluations_in_flight": 2}, "running and queued; not the rejected one"
    finally:
        gate.close()
