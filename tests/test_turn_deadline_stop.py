"""A turn ends at the session deadline whatever the engine does inside it (Q8 C).

The alarm (``raise_at_deadline``) ends a DSH turn only when the main thread
gets back to bytecode and nothing on the way swallows the exception. Two ways
that fails, each tested here with a stand-in SDK:

* code that catches ``Exception`` -- ``TurnDeadline`` was one, so a broad
  handler in the SDK or a callback (``dsh_live_events`` counts callback errors
  with ``except Exception``) turned the deadline into a retry. It is a
  BaseException now;
* code that catches everything while it waits on a process: the runner then
  stops the turn's processes -- every descendant, the engine runtime started
  in an earlier turn included -- ``RSI_TURN_DEADLINE_STOP_S`` after the
  deadline, and the turn ends ``session_deadline``.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import types
from types import SimpleNamespace

import pytest

from multivac_rsi.iteration_stop import IterationStop
from multivac_rsi.runner.own_loop import run_owned_session


def _sdk(monkeypatch, tmp_path, run):
    (tmp_path / ".rsi").mkdir(exist_ok=True)

    class SDK:
        def __init__(self, **options):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    SDK.run = run
    module = types.ModuleType("deepseek_harness")
    module.DeepSeekHarness = SDK
    monkeypatch.setitem(sys.modules, "deepseek_harness", module)


def _session(tmp_path, deadline):
    from multivac_rsi.runner.engines import DshHarness
    harness = DshHarness()
    harness.start(workdir=tmp_path, config={})
    started = time.monotonic()
    try:
        report = run_owned_session(harness, prompt="task", workdir=tmp_path, session_id="s",
            stop=IterationStop.from_mapping({"mode": "agent_decides"}), session_deadline_at=deadline,
            progress_reader=lambda: {"completed_attempts": 1, "feedback_read": True})
    finally:
        harness.stop()
    return report, time.monotonic() - started


def test_an_engine_that_catches_exception_cannot_keep_the_turn_past_the_deadline(tmp_path, monkeypatch):
    def run(self, prompt, session_id=None):
        until = time.monotonic() + 15
        while time.monotonic() < until:
            try:
                time.sleep(0.2)
            except Exception:  # noqa: BLE001 - the broad handler under test
                continue
        return SimpleNamespace(events=(), final_response="outlived the deadline", finish_reason="stop")

    _sdk(monkeypatch, tmp_path, run)
    deadline = time.time() + 0.5
    monkeypatch.setenv("RSI_SESSION_DEADLINE_AT", repr(deadline))
    monkeypatch.setenv("RSI_TURN_DEADLINE_STOP_S", "600")   # the process stop is not what ends this one
    report, took = _session(tmp_path, deadline)
    assert took < 5, f"the turn ran {took:.1f} s past a 0.5 s deadline"
    assert report["stop"] == "session_time" and "session deadline" in report["turn_error"]


def test_an_engine_that_swallows_everything_while_it_waits_is_stopped_at_the_deadline(tmp_path, monkeypatch):
    spawned = []

    def run(self, prompt, session_id=None):
        child = subprocess.Popen(["sleep", "20"])
        spawned.append(child)
        while True:
            try:
                child.wait()
                return SimpleNamespace(events=(), final_response="done", finish_reason="stop")
            except BaseException:  # noqa: BLE001 - a wait nothing can interrupt
                continue

    _sdk(monkeypatch, tmp_path, run)
    deadline = time.time() + 0.5
    monkeypatch.setenv("RSI_SESSION_DEADLINE_AT", repr(deadline))
    monkeypatch.setenv("RSI_TURN_DEADLINE_STOP_S", "1")
    report, took = _session(tmp_path, deadline)
    assert took < 8, f"the turn ran {took:.1f} s past a 0.5 s deadline"
    assert spawned and spawned[0].poll() is not None, "the engine's process outlived the stop"
    assert report["stop"] == "session_time" and report["turns"] == 1
    assert "session deadline" in report["turn_error"]


def test_the_stop_reaches_a_process_that_ignores_sigterm(monkeypatch):
    from multivac_rsi.runner import turn_deadline
    monkeypatch.setattr(turn_deadline, "KILL_WAIT_S", 0.5)
    child = subprocess.Popen(["sh", "-c", "trap '' TERM; sleep 30"])
    try:
        stop = turn_deadline.ProcessStop({"RSI_SESSION_DEADLINE_AT": repr(time.time() + 0.2),
                                          "RSI_TURN_DEADLINE_STOP_S": "0.2"}, interval_s=0.05)
        with stop:
            deadline = time.monotonic() + 5
            while child.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
        assert child.poll() is not None and stop.fired
        assert stop.stopped and child.pid in stop.stopped
    finally:
        if child.poll() is None:
            child.kill()


def test_without_a_deadline_nothing_is_stopped():
    from multivac_rsi.runner.turn_deadline import ProcessStop
    child = subprocess.Popen(["sleep", "2"])
    try:
        stop = ProcessStop({}, interval_s=0.05)
        with stop:
            time.sleep(0.3)
        assert child.poll() is None and not stop.fired
    finally:
        child.kill()


def test_the_deadline_exception_is_not_an_exception():
    from multivac_rsi.runner.gate_wait import SessionDeadline
    from multivac_rsi.runner.turn_deadline import TurnDeadline
    assert not issubclass(TurnDeadline, Exception) and issubclass(TurnDeadline, BaseException)
    assert not issubclass(SessionDeadline, Exception)
