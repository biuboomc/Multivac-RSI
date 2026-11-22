"""A turn whose processes go silent ends; it does not hold the lease for the wall.

v02acc-g2-pi-epfl6-20261112a: after the last model request settled at
16:29:17Z, nothing reached the driver or the Gate for ten hours. The runner
was inside one pi turn, under a PTY, whose only bound was RSI_TURN_TIMEOUT_S =
agent.timeout_s (1983600 s); heartbeats were written only between turns and
the run had no inactivity bound. The turns below are the same shape: a PTY
engine whose process waits on its terminal, which nobody ever writes to.
"""
import io
import json
import os
import sys
import threading
import time

import pytest

from multivac_rsi.agent_driver import AgentDriverSpec
from multivac_rsi.agent_process import AgentProcessSpec, configured_agent_env
from multivac_rsi.runner.cli_glue import CliHarnessGlue
from multivac_rsi.runner.harness import HarnessTurnResult
from multivac_rsi.runner.own_loop import _failure_stop
from multivac_rsi.runner.session_liveness import SCHEMA, heartbeat_writer
from multivac_rsi.runner.turn_watch import ENV, ERROR_KIND, turn_bound_for, watched

pytestmark = pytest.mark.skipif(not os.path.isdir("/proc/self"), reason="needs /proc")


class PtyEngine(CliHarnessGlue):
    """A PTY engine like pi: one command per turn, its terminal on a PTY."""

    engine_id = "pty-test"
    needs_pty = True

    def __init__(self, workdir, script):
        super().__init__()
        self._workdir = workdir
        self._script = script

    def _engine_env(self):
        return dict(os.environ)

    def run_turn(self, prompt, *, session_id=None):
        proc = self.invoke([sys.executable, "-c", self._script])
        if proc.returncode == 0:
            return HarnessTurnResult(messages=())
        return HarnessTurnResult(messages=(), status="error", error=f"exit {proc.returncode}")


def _turn(harness, limit_s=60):
    out = {}
    thread = threading.Thread(target=lambda: out.setdefault("result", harness.run_turn("go")), daemon=True)
    started = time.monotonic()
    thread.start()
    thread.join(limit_s)
    return out.get("result"), time.monotonic() - started


#: A read that never returns and never spends CPU: a pipe whose writer is this process.
SILENT_READ = "import os; r, w = os.pipe(); os.read(r, 1)"


def test_a_turn_waiting_on_its_terminal_is_ended_and_says_why(tmp_path, monkeypatch):
    # The engine (or a tool it started) waits on a read nothing will ever answer.
    # Its terminal no longer is one -- a PTY engine's stdin is its prompt or
    # /dev/null (cli_glue._invoke_pty) -- so the stand-in is a pipe nobody writes.
    monkeypatch.setenv("RSI_TURN_TIMEOUT_S", "1983600")
    monkeypatch.setenv(ENV, "2")
    harness = watched(PtyEngine(tmp_path, SILENT_READ))
    result, took = _turn(harness)
    assert result is not None, "the turn was still waiting on its terminal"
    assert took < 30
    assert result.status == "error" and result.error_kind == ERROR_KIND
    assert "no progress" in result.error
    # The session loop stops with it, so the runner reports and exits.
    assert _failure_stop(result) == "turn_inactive"


def test_a_silent_tool_grandchild_is_stopped_with_the_engine(tmp_path, monkeypatch):
    monkeypatch.setenv(ENV, "2")
    script = ("import subprocess, sys; "
              "subprocess.run([sys.executable, '-c', 'import time; time.sleep(3600)'])")
    result, took = _turn(watched(PtyEngine(tmp_path, script)))
    assert result is not None and result.error_kind == ERROR_KIND and took < 30


def test_a_turn_that_keeps_working_is_not_stopped_and_keeps_the_channel(tmp_path, monkeypatch):
    monkeypatch.setenv(ENV, "2")
    stream = io.StringIO()
    beat = heartbeat_writer(session_id="s", interval_s=1, stream=stream)
    script = ("import sys, time\n"
              "for i in range(6):\n"
              "    print(i, flush=True); time.sleep(1)\n")
    result, took = _turn(watched(PtyEngine(tmp_path, script), beat=beat))
    assert result is not None and result.status == "ok" and took >= 5
    lines = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert lines and all(line["schema_version"] == SCHEMA for line in lines)


def test_without_a_bound_the_harness_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    engine = PtyEngine(tmp_path, "pass")
    assert watched(engine) is engine


def test_the_runner_turn_bound_comes_from_the_session_bound_and_is_shorter():
    driver = AgentDriverSpec(kind="openai_compatible", base_url="http://127.0.0.1:1/v1", model="m")
    spec = AgentProcessSpec(harness="pi", driver=driver, timeout_s=1983600, inactivity_timeout_s=3600,
                            env={ENV: "0"})
    env = configured_agent_env(spec)
    assert int(env[ENV]) == turn_bound_for(3600) < 3600
    assert turn_bound_for(600) < 600 and turn_bound_for(1) == 1


def test_the_runner_puts_every_turn_under_the_bound(tmp_path, monkeypatch, capsys):
    """multivac_rsi.runner.main wires the watch around the harness it loaded."""
    from argparse import Namespace
    from multivac_rsi.runner import main as runner_main
    from multivac_rsi.runner.harness import HarnessCapabilities
    from multivac_rsi.runner.trace_evidence import AgentEvidenceSpec

    monkeypatch.setenv(ENV, "2")
    engine = PtyEngine(tmp_path, SILENT_READ)
    engine.stop = lambda: None
    caps = HarnessCapabilities(name="pty-test", open_source=True)
    out = {}
    thread = threading.Thread(target=lambda: out.setdefault("rc", runner_main._run_started(
        engine, caps, Namespace(prompt="go", session_id="s", harness="pty-test"), tmp_path, {},
        evidence=AgentEvidenceSpec(native_trace="disabled"), sensitive=())), daemon=True)
    thread.start()
    thread.join(60)
    assert out.get("rc") == 1, "the runner was still inside the silent turn"
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert report["ok"] is False and report["error_kind"] == ERROR_KIND
