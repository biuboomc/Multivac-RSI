"""The runner's own waits on its Gate end at the session deadline (Q8).

tasr26idlesmoke-20261129n2-pass2: after the Agent's last turn (23:02:16Z) the
runner read progress with ``eval.status``. The gate held the read (its idle
long-poll, up to 90 s), the client gave up at 60 s, and
``RSI_GATE_STATUS_RETRIES=20`` retried it for ~2130 s with no look at a clock.
The deadline (~23:24Z) passed inside that loop; the session ended
``progress_error`` at 23:38:22Z with no turn running. These tests hold a gate
read the same way -- a real Unix socket that accepts and never answers -- and
require the session to end ``session_time`` within seconds of its deadline.
"""
from __future__ import annotations

import ast
import os
import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.iteration_stop import IterationStop

RUNNER = Path(__file__).resolve().parents[1] / "src" / "multivac_rsi" / "runner"
NO_TARGET = {"mode": "score", "threshold": "none", "min_attempts": 1}


class HoldingGate:
    """A Unix-socket gate that accepts every call and never answers it (a held read)."""

    def __init__(self, directory: Path):
        self.path = str(directory / "gate.sock")
        self.calls = 0
        self._server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._server.bind(self.path)
        self._server.listen(64)
        self._held = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._accept, daemon=True)
        self._thread.start()

    def _accept(self):
        self._server.settimeout(0.2)
        while not self._stop.is_set():
            try:
                conn, _ = self._server.accept()
            except (socket.timeout, OSError):
                continue
            self.calls += 1
            self._held.append(conn)

    def close(self):
        self._stop.set()
        for conn in self._held:
            conn.close()
        self._server.close()


class Harness:
    def __init__(self):
        self.turns = 0

    def run_turn(self, prompt, *, session_id=None):
        self.turns += 1
        return SimpleNamespace(status="ok", messages=(), error=None, error_kind=None)


def _run_in_thread(target, bound_s):
    out = {}

    def run():
        try:
            out["report"] = target()
        except BaseException as error:  # noqa: BLE001 - the test reports what escaped
            out["error"] = error

    thread = threading.Thread(target=run, daemon=True)
    started = time.monotonic()
    thread.start()
    thread.join(bound_s)
    return out, thread.is_alive(), time.monotonic() - started


def test_a_progress_read_held_past_the_deadline_ends_the_session_on_time(tmp_path, monkeypatch):
    """E2's shape: a held ``eval.status`` with 20 retries must not carry the session past its deadline."""
    from multivac_rsi.runner import main
    from multivac_rsi.runner.own_loop import run_owned_session

    gate = HoldingGate(tmp_path)
    try:
        monkeypatch.setenv("RSI_AGENT_GATE", gate.path)
        monkeypatch.setenv("RSI_GATE_STATUS_RETRIES", "20")
        monkeypatch.setenv("RSI_SESSION_DEADLINE_AT", repr(time.time() + 3.0))
        harness = Harness()
        out, alive, took = _run_in_thread(lambda: run_owned_session(
            harness, prompt="go", workdir=tmp_path, session_id="s", stop=IterationStop.from_mapping(NO_TARGET),
            progress_reader=main.owned_progress_from_gate, session_deadline_at=float(os.environ["RSI_SESSION_DEADLINE_AT"]),
            empty_turn_backoff=None), bound_s=20)
        assert not alive, f"the session was still waiting on its gate {took:.0f} s in, past a 3 s deadline"
        assert "error" not in out, out.get("error")
        assert out["report"]["stop"] == "session_time"
        assert out["report"]["turns"] == 1
        assert took < 10
    finally:
        gate.close()


def test_the_layer_hold_does_not_retry_past_the_deadline(tmp_path, monkeypatch):
    """``_layer_hold``'s call retried a lost connection forever (sleep 10 s, no clock)."""
    from multivac_rsi.runner import main
    from multivac_rsi.runner.gate_wait import SessionDeadline

    monkeypatch.setenv("RSI_AGENT_GATE", str(tmp_path / "absent.sock"))
    monkeypatch.setenv("RSI_SESSION_DEADLINE_AT", repr(time.time() + 2.0))
    sleeps = []
    describe = {"ok": True, "result": {"role": "base"}}
    calls = {"n": 0}

    def fake_call_gate(endpoint, request, *, timeout_s=60.0, **_):
        calls["n"] += 1
        if request.get("op") == "layer.describe":
            return describe
        raise OSError("connection refused")

    monkeypatch.setattr("multivac_rsi.agent_gate.call_gate", fake_call_gate)

    def sleep(seconds):
        sleeps.append(seconds)
        time.sleep(min(seconds, 0.5))

    hold = main._layer_hold(sleep=sleep)
    assert hold is not None
    out, alive, took = _run_in_thread(hold, bound_s=15)
    assert not alive, "the layer hold was still retrying past the deadline"
    assert isinstance(out.get("error"), SessionDeadline), out


def test_runner_gate_caps_each_wait_at_the_time_left():
    from multivac_rsi.runner.gate_wait import RunnerGate

    seen = []
    env = {"RSI_SESSION_DEADLINE_AT": "1012.5", "RSI_AGENT_GATE": "/nowhere"}
    gate = RunnerGate(environ=env, clock=lambda: 1000.0,
                      connect=lambda endpoint, request, *, timeout_s: seen.append((request, timeout_s)) or {"ok": True})
    gate.call({"op": "eval.status"}, wait_s=60)
    assert seen == [({"op": "eval.status", "timeout_s": 12.5}, 12.5)]


def test_runner_gate_raises_at_the_deadline_and_on_session_over():
    from multivac_rsi.runner.gate_wait import RunnerGate, SessionDeadline

    env = {"RSI_SESSION_DEADLINE_AT": "1000", "RSI_AGENT_GATE": "/nowhere"}
    gate = RunnerGate(environ=env, clock=lambda: 1000.0, connect=lambda *a, **k: {"ok": True})
    with pytest.raises(SessionDeadline):
        gate.call({"op": "eval.status"})
    over = {"ok": False, "error": {"type": "LeaseRejected", "code": "session_over", "message": "over"}}
    gate = RunnerGate(environ={"RSI_AGENT_GATE": "/nowhere"}, connect=lambda *a, **k: over)
    with pytest.raises(SessionDeadline):
        gate.call({"op": "eval.status"})
    # A read after the session: one bounded attempt, never refused for the deadline it reports on.
    seen = []
    gate = RunnerGate(environ=env, clock=lambda: 5000.0,
                      connect=lambda endpoint, request, *, timeout_s: seen.append(timeout_s) or over)
    assert gate.call({"op": "eval.status"}, wait_s=120, retries=20, past_deadline="once") == over
    assert seen == [30.0]
    # A wait after the session is refused, whatever it is.
    with pytest.raises(SessionDeadline):
        gate.call({"op": "layer.resume"}, wait_s=120, retries=None)


def test_runner_gate_retries_stop_at_the_deadline_not_at_the_count():
    from multivac_rsi.agent_gate import GateNoReply
    from multivac_rsi.runner.gate_wait import RunnerGate, SessionDeadline

    world = {"now": 1000.0, "attempts": 0}

    def connect(endpoint, request, *, timeout_s):
        world["attempts"] += 1
        world["now"] += timeout_s
        raise GateNoReply("empty response from agent gate")

    def sleep(seconds):
        world["now"] += seconds

    gate = RunnerGate(environ={"RSI_SESSION_DEADLINE_AT": "1300", "RSI_AGENT_GATE": "/nowhere"},
                      clock=lambda: world["now"], sleep=sleep, connect=connect)
    with pytest.raises(SessionDeadline):
        gate.call({"op": "eval.status"}, wait_s=60, retries=20)
    assert world["now"] <= 1300.0
    assert world["attempts"] < 21


# -- the source guard: the runner calls its gate only through RunnerGate

ALLOWED = {
    # The helper itself.
    "gate_wait.py",
    # A harness turn: its gate calls are the turn's own actions on the Agent's
    # behalf (lease.request and the rest), bounded by the turn deadline; they are
    # Agent calls and must stay unstamped (design-q8 B and A rev 3).
    "loop_exec.py",
}
GATE_NAMES = {"call_gate", "connect_gate"}


def _offences(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in GATE_NAMES or alias.name == "AGENT_GATE_ENV" or alias.name == "gate_endpoint_from_env":
                    found.append(f"{path.name}:{node.lineno} imports {alias.name}"
                                 + (f" as {alias.asname}" if alias.asname else ""))
        elif isinstance(node, ast.Attribute) and node.attr in GATE_NAMES | {"AGENT_GATE_ENV", "gate_endpoint_from_env"}:
            found.append(f"{path.name}:{node.lineno} uses .{node.attr}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr":
            names = [arg.value for arg in node.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str)]
            if set(names) & (GATE_NAMES | {"AGENT_GATE_ENV"}):
                found.append(f"{path.name}:{node.lineno} getattr {names}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "socket" or alias.name.endswith("agent_gate"):
                    found.append(f"{path.name}:{node.lineno} imports {alias.name}")
        if isinstance(node, ast.ImportFrom) and node.module == "socket":
            found.append(f"{path.name}:{node.lineno} imports from socket")
    # The literal "RSI_AGENT_GATE" is not flagged: under runner/ it is how the
    # endpoint reaches the engine and its tools (cli_glue, engines) or a presence
    # check (main's nails) -- the Agent's side, never a runner call. A runner call
    # needs call_gate/connect_gate or a socket, and each of those is flagged.
    return found


def test_no_runner_module_calls_the_gate_except_through_runner_gate():
    offences = []
    for path in sorted(RUNNER.rglob("*.py")):
        if path.name in ALLOWED:
            continue
        offences.extend(_offences(path))
    assert offences == [], "runner gate calls outside RunnerGate:\n" + "\n".join(offences)


def test_the_guard_sees_an_aliased_import(tmp_path):
    """Its own witness: an alias, a getattr and an env read are each found."""
    sample = tmp_path / "sample.py"
    sample.write_text("from multivac_rsi.agent_gate import call_gate as g\n"
                      "import multivac_rsi.agent_gate as a\n"
                      "f = getattr(a, 'call_gate')\n"
                      "import socket\n", encoding="utf-8")
    assert len(_offences(sample)) == 4


def test_the_allowlist_is_exact():
    present = {path.name for path in RUNNER.rglob("*.py")}
    assert ALLOWED <= present, ALLOWED - present
    assert _offences(RUNNER / "loop_exec.py"), "loop_exec no longer calls the gate: drop its exemption"
