"""A turn ends by the session deadline, so the runner's finally still runs.

mrr-epfl6-20261111b (dsh): one turn was still running when the ssh exec limit
killed the runner after 3570 s (rc 124), so it wrote no report, trace or
checkpoint. RSI_TURN_TIMEOUT_S was 3600, longer than the session, and the DSH
SDK turn had no wall bound at all; the deadline was only checked between turns.
"""
import json
import subprocess
import sys
import time
import types
from types import SimpleNamespace

from multivac_rsi.iteration_stop import IterationStop
from multivac_rsi.runner.own_loop import run_layer_session, run_owned_session


def _deadline_in(monkeypatch, seconds):
    monkeypatch.setenv("RSI_SESSION_DEADLINE_AT", repr(time.time() + seconds))


def test_a_cli_turn_is_capped_to_the_time_left(tmp_path, monkeypatch):
    from multivac_rsi.runner.cli_glue import CliHarnessGlue
    seen = {}

    def run(argv, **kwargs):
        seen["timeout"] = kwargs["timeout"]
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr("multivac_rsi.runner.cli_glue.subprocess.run", run)
    monkeypatch.setenv("RSI_TURN_TIMEOUT_S", "3600")
    monkeypatch.setenv("RSI_HARNESS_PTY", "0")
    _deadline_in(monkeypatch, 120)
    glue = CliHarnessGlue()
    glue._workdir = tmp_path
    monkeypatch.setattr(glue, "_engine_env", lambda: {})
    glue.invoke(["engine"])
    assert 100 <= seen["timeout"] <= 121
    monkeypatch.delenv("RSI_SESSION_DEADLINE_AT")
    glue.invoke(["engine"])
    assert seen["timeout"] == 3600


def test_the_turn_timeout_nail_is_not_changed_by_the_deadline(monkeypatch):
    """The startup nail check compares turn_timeout_s() with RSI_TURN_TIMEOUT_S."""
    from multivac_rsi.runner.cli_glue import CliHarnessGlue
    monkeypatch.setenv("RSI_TURN_TIMEOUT_S", "3600")
    _deadline_in(monkeypatch, 120)
    assert CliHarnessGlue().turn_timeout_s() == 3600


def _blocking_sdk(monkeypatch, tmp_path):
    (tmp_path / ".rsi").mkdir(exist_ok=True)
    observed = {"closed": 0}

    class SDK:
        def __init__(self, **options):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            observed["closed"] += 1

        def run(self, prompt, session_id=None):
            time.sleep(30)
            raise AssertionError("the turn outlived the session deadline")

    module = types.ModuleType("deepseek_harness")
    module.DeepSeekHarness = SDK
    monkeypatch.setitem(sys.modules, "deepseek_harness", module)
    return observed


def test_a_dsh_turn_ends_at_the_session_deadline_and_the_session_reports(tmp_path, monkeypatch):
    from multivac_rsi.runner.engines import DshHarness
    observed = _blocking_sdk(monkeypatch, tmp_path)
    deadline = time.time() + 0.5
    monkeypatch.setenv("RSI_SESSION_DEADLINE_AT", repr(deadline))
    harness = DshHarness()
    harness.start(workdir=tmp_path, config={})
    started = time.monotonic()
    try:
        report = run_owned_session(harness, prompt="task", workdir=tmp_path, session_id="s",
            stop=IterationStop.from_mapping({"mode": "agent_decides"}), session_deadline_at=deadline,
            progress_reader=lambda: {"completed_attempts": 1, "feedback_read": True})
    finally:
        harness.stop()
    assert time.monotonic() - started < 10
    assert report["stop"] == "session_time" and report["turns"] == 1
    assert "session deadline" in report["turn_error"]
    assert observed["closed"] == 1


def test_a_layer_does_not_take_another_turn_after_the_deadline(tmp_path):
    now = [1000.0]
    turns = []

    class Harness:
        def run_turn(self, prompt, *, session_id):
            turns.append(prompt)
            now[0] = 2000.0
            return SimpleNamespace(status="error", error="turn was still running at the session deadline",
                                   error_kind="session_deadline", messages=())

    def call(request):
        if request["op"] == "layer.await":
            return {"ok": True, "result": {"state": "activation", "prompt": "round"}}
        return {"ok": True, "result": {"activation_open": True}}

    report = run_layer_session(Harness(), prompt="opening", workdir=tmp_path, session_id="l",
                               call=call, session_deadline_at=1500.0, wall_clock=lambda: now[0],
                               sleep=lambda s: None)
    assert report["stop"] == "session_time" and len(turns) == 1


def _runtime(**fields):
    return json.dumps({"agent_driver": "x", "loop_ownership": "agent_owned", **fields})


def test_a_turn_is_also_bounded_by_the_budget_deadline():
    """inb-e4-epfl6-20261112b: a turn ran past run_deadline_at into the final reserve."""
    from multivac_rsi.runner.turn_deadline import capped_limit, seconds_left
    clock = lambda: 1000.0
    env = {"RSI_AGENT_RUNTIME_CONFIG": _runtime(run_deadline_at=1100.0)}
    assert seconds_left(env, clock) == 100.0
    assert capped_limit(3600, env, clock) == 100
    env["RSI_SESSION_DEADLINE_AT"] = "1050"
    assert seconds_left(env, clock) == 50.0
    env["RSI_SESSION_DEADLINE_AT"] = "5000"
    assert seconds_left(env, clock) == 100.0


def test_without_a_budget_deadline_the_session_deadline_alone_counts():
    from multivac_rsi.runner.turn_deadline import seconds_left
    clock = lambda: 1000.0
    for runtime in (_runtime(), "not json", json.dumps([1]), _runtime(run_deadline_at="soon"),
                    _runtime(run_deadline_at=float("nan"))):
        env = {"RSI_AGENT_RUNTIME_CONFIG": runtime}
        assert seconds_left(env, clock) is None
        assert seconds_left({**env, "RSI_SESSION_DEADLINE_AT": "1300"}, clock) == 300.0


def test_a_dsh_turn_is_interrupted_at_the_budget_deadline(monkeypatch):
    from multivac_rsi.runner.turn_deadline import TurnDeadline, raise_at_deadline
    monkeypatch.delenv("RSI_SESSION_DEADLINE_AT", raising=False)
    monkeypatch.setenv("RSI_AGENT_RUNTIME_CONFIG", _runtime(run_deadline_at=time.time() + 0.2))
    started = time.monotonic()
    try:
        with raise_at_deadline():
            time.sleep(5)
    except TurnDeadline:
        pass
    assert time.monotonic() - started < 2
