"""Batch 97: Runner zero-token wait/park, configurable pending_job_policy, and async completion push."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.iteration_stop import IterationStop
from multivac_rsi.runner import main as runner_main
from multivac_rsi.runner.gate_wait import SessionDeadline
from multivac_rsi.runner.own_loop import (
    DEFAULT_WAIT_RESUME_PROMPT,
    EmptyTurnBackoff,
    continuation_from_turn,
    run_owned_session,
)

AGENT_DECIDES = IterationStop.from_mapping({"mode": "agent_decides"})
SCORE_OPEN = IterationStop.from_mapping({"mode": "score", "threshold": "none", "min_attempts": 1})


def _write_next(workdir: Path, payload: dict) -> None:
    p = workdir / ".rsi" / "agent_next.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload), encoding="utf-8")


def _ok_result():
    return SimpleNamespace(status="ok", messages=(), error=None, error_kind=None)


def test_continuation_wait_for_parsing_and_validation(tmp_path: Path):
    _write_next(tmp_path, {"wait_for": ["eval:att-1", "eval:att-1", "train:job-2"], "prompt": "check both"})
    dec = continuation_from_turn(_ok_result(), tmp_path)
    assert dec.state == "continue"
    assert dec.prompt == "check both"
    assert dec.wait_for == ("eval:att-1", "train:job-2")
    assert dec.wake_on == "any"
    assert dec.wait_timeout_s is None

    _write_next(tmp_path, {"wait_for": ["infer:inf-1", "lease:l-9"], "wake_on": "all", "wait_timeout_s": 300})
    dec = continuation_from_turn(_ok_result(), tmp_path)
    assert dec.state == "continue"
    assert dec.prompt == DEFAULT_WAIT_RESUME_PROMPT
    assert dec.wait_for == ("infer:inf-1", "lease:l-9")
    assert dec.wake_on == "all"
    assert dec.wait_timeout_s == 300.0

    # stop=true still takes precedence
    _write_next(tmp_path, {"stop": True, "wait_for": ["eval:att-1"]})
    assert continuation_from_turn(_ok_result(), tmp_path).state == "stop"

    # invalid cases
    for bad in (
        {"wait_for": []},
        {"wait_for": ["unknown:id-1"]},
        {"wait_for": ["eval:"]},
        {"wait_for": ["eval:has space"]},
        {"wait_for": ["eval:ctrl\x00char"]},
        {"wait_for": ["eval:del\x7fchar"]},
        {"wait_for": ["eval:" + "x" * 257]},
        {"wait_for": [f"eval:att-{i}" for i in range(33)]},
        {"wait_for": ["eval:att-1"], "wake_on": "first"},
        {"wait_for": ["eval:att-1"], "wait_timeout_s": 0},
        {"wait_for": ["eval:att-1"], "wait_timeout_s": True},
        {"wake_on": "all", "prompt": "hi"},
    ):
        _write_next(tmp_path, bad)
        dec = continuation_from_turn(_ok_result(), tmp_path)
        assert dec.state == "invalid", bad


def test_explicit_wait_for_parks_at_zero_tokens_until_any_ready(tmp_path: Path):
    prompts: list[str] = []
    sleeps: list[float] = []
    heartbeats: list[int] = []
    now = {"t": 1000.0}
    probes = {"n": 0}

    def fake_sleep(s: float) -> None:
        sleeps.append(s)
        now["t"] += s

    def probe(kind: str, ident: str) -> dict:
        probes["n"] += 1
        if kind == "train" and ident == "job-1":
            # Takes 4 sleeps (60s) to finish
            state = "completed" if len(sleeps) >= 4 else "queued"
            return {"ok": True, "result": {"job_id": ident, "state": state}}
        if kind == "eval" and ident == "att-2":
            return {"ok": True, "result": {"attempt_id": ident, "status": "running", "terminal": False}}
        raise AssertionError((kind, ident))

    class Harness:
        def run_turn(self, prompt: str, *, session_id: str | None = None):
            prompts.append(prompt)
            if len(prompts) == 1:
                _write_next(tmp_path, {
                    "wait_for": ["train:job-1", "eval:att-2"],
                    "wake_on": "any",
                    "prompt": "evaluate trained checkpoint",
                })
            else:
                _write_next(tmp_path, {"stop": True})
            return _ok_result()

    report = run_owned_session(
        Harness(),
        prompt="start",
        workdir=tmp_path,
        session_id="s1",
        stop=AGENT_DECIDES,
        progress_reader=lambda: {"completed_attempts": 0, "agent_jobs": {"active": 1, "finished": 0}},
        wall_clock=lambda: now["t"],
        sleep=fake_sleep,
        after_turn=heartbeats.append,
        empty_turn_backoff=EmptyTurnBackoff(first_s=30.0, cap_s=600.0, poll_s=15.0),
        handle_probe=probe,
        handle_poll_s=15.0,
    )
    assert report["stop"] == "agent"
    assert report["turns"] == 2
    assert sleeps == [15.0, 15.0, 15.0, 15.0]
    # after_turn fired after turn 1, 4 times during park, and after turn 2
    assert len(heartbeats) == 6
    assert "Zero-token wait woke (handles_ready, waited 60s, wake_on=any)" in prompts[1]
    assert "- train:job-1: completed" in prompts[1]
    assert "- eval:att-2: running" in prompts[1]
    assert prompts[1].endswith("evaluate trained checkpoint")
    trace = [json.loads(line) for line in (tmp_path / ".rsi" / "harness_trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    wait_events = [e for e in trace if e.get("event") == "handle_wait"]
    assert len(wait_events) == 1
    assert wait_events[0]["mode"] == "explicit"
    assert wait_events[0]["waited_s"] == 60
    assert wait_events[0]["woke"] == "handles_ready"
    # No empty_turn_wait was fired on the parked turn
    assert not any(e.get("event") == "empty_turn_wait" for e in trace)


def test_explicit_wait_for_wake_on_all_and_lease_ready(tmp_path: Path):
    prompts: list[str] = []
    sleeps: list[float] = []
    now = {"t": 100.0}

    def fake_sleep(s: float) -> None:
        sleeps.append(s)
        now["t"] += s

    def probe(kind: str, ident: str) -> dict:
        if kind == "lease":
            st = "READY" if len(sleeps) >= 1 else "QUEUED"
            return {"ok": True, "result": {"id": ident, "state": st}}
        if kind == "eval":
            done = len(sleeps) >= 3
            return {
                "ok": True,
                "result": {
                    "attempt_id": ident,
                    "status": "completed" if done else "running",
                    "terminal": done,
                    **({"score": 0.91} if done else {}),
                },
            }
        raise AssertionError((kind, ident))

    class Harness:
        def run_turn(self, prompt: str, *, session_id: str | None = None):
            prompts.append(prompt)
            if len(prompts) == 1:
                _write_next(tmp_path, {
                    "wait_for": ["lease:l-1", "eval:a-1"],
                    "wake_on": "all",
                    "prompt": "both ready",
                })
            else:
                _write_next(tmp_path, {"stop": True})
            return _ok_result()

    report = run_owned_session(
        Harness(),
        prompt="go",
        workdir=tmp_path,
        session_id="s2",
        stop=AGENT_DECIDES,
        progress_reader=lambda: {"completed_attempts": 0},
        wall_clock=lambda: now["t"],
        sleep=fake_sleep,
        handle_probe=probe,
        handle_poll_s=10.0,
    )
    assert report["stop"] == "agent"
    assert sleeps == [10.0, 10.0, 10.0]
    assert "- lease:l-1: ready" in prompts[1]
    assert "- eval:a-1: completed (score=0.91)" in prompts[1]


def test_wait_timeout_permanent_vs_transient_error_and_deadline(tmp_path: Path):
    # 1) wait_timeout_s bounds wait cleanly; transient errors do not prematurely wake
    prompts: list[str] = []
    sleeps: list[float] = []
    now = {"t": 0.0}

    def fake_sleep(s: float) -> None:
        sleeps.append(s)
        now["t"] += s

    class HarnessTimeout:
        def run_turn(self, prompt: str, *, session_id: str | None = None):
            prompts.append(prompt)
            if len(prompts) == 1:
                _write_next(tmp_path, {"wait_for": ["train:j-slow"], "wait_timeout_s": 25.0, "prompt": "check"})
            else:
                _write_next(tmp_path, {"stop": True})
            return _ok_result()

    report = run_owned_session(
        HarnessTimeout(),
        prompt="go",
        workdir=tmp_path,
        session_id="s3",
        stop=AGENT_DECIDES,
        progress_reader=lambda: {"completed_attempts": 0},
        wall_clock=lambda: now["t"],
        sleep=fake_sleep,
        handle_probe=lambda k, i: {"ok": False, "error": {"type": "OSError", "code": "transient", "message": "blip"}},
        handle_poll_s=10.0,
    )
    assert report["stop"] == "agent"
    assert sleeps == [10.0, 10.0, 5.0]
    assert "Zero-token wait woke (timeout, waited 25s" in prompts[1]

    # 2) Permanent error wakes immediately (0 sleeps) instead of hanging forever
    prompts2: list[str] = []
    sleeps2: list[float] = []

    class HarnessPerm:
        def run_turn(self, prompt: str, *, session_id: str | None = None):
            prompts2.append(prompt)
            if len(prompts2) == 1:
                _write_next(tmp_path, {"wait_for": ["train:typo-id"], "prompt": "recover"})
            else:
                _write_next(tmp_path, {"stop": True})
            return _ok_result()

    run_owned_session(
        HarnessPerm(),
        prompt="go",
        workdir=tmp_path,
        session_id="s4",
        stop=AGENT_DECIDES,
        progress_reader=lambda: {"completed_attempts": 0},
        sleep=sleeps2.append,
        handle_probe=lambda k, i: {"ok": False, "error": {"type": "TaskActionError", "code": "policy", "message": "training job is not registered"}},
        handle_poll_s=10.0,
    )
    assert sleeps2 == []
    assert "- train:typo-id: error (error=training job is not registered)" in prompts2[1]

    # 3) Session deadline stops cleanly during park
    now3 = {"t": 500.0}
    sleeps3: list[float] = []

    def sleep3(s: float) -> None:
        sleeps3.append(s)
        now3["t"] += s

    class HarnessDead:
        def run_turn(self, prompt: str, *, session_id: str | None = None):
            _write_next(tmp_path, {"wait_for": ["eval:a-forever"], "prompt": "never"})
            return _ok_result()

    rep_dead = run_owned_session(
        HarnessDead(),
        prompt="go",
        workdir=tmp_path,
        session_id="s5",
        stop=AGENT_DECIDES,
        progress_reader=lambda: {"completed_attempts": 0},
        session_deadline_at=525.0,
        wall_clock=lambda: now3["t"],
        sleep=sleep3,
        handle_probe=lambda k, i: {"ok": True, "result": {"attempt_id": i, "status": "queued", "terminal": False}},
        handle_poll_s=15.0,
    )
    assert rep_dead["stop"] == "session_time"
    assert rep_dead["turns"] == 1
    assert sleeps3 == [15.0, 10.0]


def test_wait_wakes_early_on_finish_requested_and_layer_review(tmp_path: Path):
    # finish_requested during wait jumps straight to FINISH_NOTICE
    prompts: list[str] = []
    sleeps: list[float] = []

    def progress():
        if len(sleeps) >= 2:
            return {"completed_attempts": 1, "finish_requested": True}
        return {"completed_attempts": 1}

    class HarnessFinish:
        def run_turn(self, prompt: str, *, session_id: str | None = None):
            prompts.append(prompt)
            if len(prompts) == 1:
                _write_next(tmp_path, {"wait_for": ["eval:a-2"], "prompt": "keep researching"})
            else:
                _write_next(tmp_path, {"stop": True})
            return _ok_result()

    rep = run_owned_session(
        HarnessFinish(),
        prompt="go",
        workdir=tmp_path,
        session_id="s6",
        stop=AGENT_DECIDES,
        progress_reader=progress,
        sleep=sleeps.append,
        score_stop_retries=1,
        handle_probe=lambda k, i: {"ok": True, "result": {"attempt_id": i, "status": "queued", "terminal": False}},
        handle_poll_s=10.0,
    )
    assert rep["stop"] == "operator_finish"
    assert len(sleeps) == 2
    assert "operator has closed this run's research" in prompts[1]

    # layer_above reviewing wakes early and invokes layer_hold
    prompts2: list[str] = []
    sleeps2: list[float] = []
    held = {"called": 0}

    def progress_layer():
        if len(sleeps2) >= 1 and held["called"] == 0:
            return {"completed_attempts": 0, "layer_above": {"state": "reviewing"}}
        return {"completed_attempts": 0}

    def layer_hold(stated=None):
        held["called"] += 1
        return "[layer notice] pivot strategy"

    class HarnessLayer:
        def run_turn(self, prompt: str, *, session_id: str | None = None):
            prompts2.append(prompt)
            if len(prompts2) == 1:
                _write_next(tmp_path, {"wait_for": ["train:j-1"], "prompt": "after train"})
            else:
                _write_next(tmp_path, {"stop": True})
            return _ok_result()

    run_owned_session(
        HarnessLayer(),
        prompt="go",
        workdir=tmp_path,
        session_id="s7",
        stop=AGENT_DECIDES,
        progress_reader=progress_layer,
        sleep=sleeps2.append,
        layer_hold=layer_hold,
        handle_probe=lambda k, i: {"ok": True, "result": {"job_id": i, "state": "queued"}},
        handle_poll_s=10.0,
    )
    assert held["called"] == 1
    assert len(sleeps2) == 1
    assert "[layer notice] pivot strategy" in prompts2[1]
    assert "Zero-token wait woke (layer_review" in prompts2[1]


def test_pending_job_policy_wait_auto_parks_without_wait_for(tmp_path: Path):
    prompts: list[str] = []
    sleeps: list[float] = []

    def progress():
        if len(sleeps) >= 3:
            return {
                "completed_attempts": 1,
                "evaluations": [{"attempt_id": "att-1", "status": "completed", "terminal": True, "score": 0.77}],
                "agent_jobs": {"active": 0, "finished": 1},
            }
        return {
            "completed_attempts": 0,
            "evaluations": [{"attempt_id": "att-1", "status": "queued", "terminal": False}],
            "agent_jobs": {"active": 1, "finished": 0},
        }

    class HarnessAuto:
        def run_turn(self, prompt: str, *, session_id: str | None = None):
            prompts.append(prompt)
            if len(prompts) == 1:
                # Agent did NOT write wait_for; runner auto-parks because pending_job_policy="wait"
                _write_next(tmp_path, {"prompt": "inspect result"})
            else:
                _write_next(tmp_path, {"stop": True})
            return _ok_result()

    rep = run_owned_session(
        HarnessAuto(),
        prompt="start",
        workdir=tmp_path,
        session_id="s8",
        stop=AGENT_DECIDES,
        progress_reader=progress,
        sleep=sleeps.append,
        pending_job_policy="wait",
        handle_poll_s=15.0,
    )
    assert rep["stop"] == "selection_missing"  # completed_attempts=1 and not selected
    assert rep["turns"] == 2
    assert sleeps == [15.0, 15.0, 15.0]
    assert "Pending background work updated (handles_ready, waited 45s)" in prompts[1]
    assert "- eval:att-1: completed (score=0.77)" in prompts[1]


def test_async_mode_lets_agent_continue_and_pushes_completion_at_turn_boundary(tmp_path: Path):
    prompts: list[str] = []
    sleeps: list[float] = []
    turn_idx = {"n": 0}

    def progress():
        # Turn 1 ends with att-1 queued and train job active
        if turn_idx["n"] == 1:
            return {
                "completed_attempts": 0,
                "evaluations": [{"attempt_id": "att-1", "status": "running", "terminal": False}],
                "agent_jobs": {"active": 1, "finished": 0},
            }
        # During Turn 2 (while agent kept coding in parallel!), att-1 and train job finish
        return {
            "completed_attempts": 1,
            "evaluations": [{"attempt_id": "att-1", "status": "completed", "terminal": True, "score": 0.84}],
            "agent_jobs": {"active": 0, "finished": 1},
        }

    class HarnessAsync:
        def run_turn(self, prompt: str, *, session_id: str | None = None):
            turn_idx["n"] += 1
            prompts.append(prompt)
            if turn_idx["n"] == 1:
                _write_next(tmp_path, {"prompt": "develop next feature while att-1 runs"})
            elif turn_idx["n"] == 2:
                _write_next(tmp_path, {"prompt": "continue coding"})
            else:
                _write_next(tmp_path, {"stop": True})
            return _ok_result()

    rep = run_owned_session(
        HarnessAsync(),
        prompt="start",
        workdir=tmp_path,
        session_id="s9",
        stop=AGENT_DECIDES,
        progress_reader=progress,
        sleep=sleeps.append,
        pending_job_policy="async",
        handle_poll_s=15.0,
    )
    assert rep["turns"] == 3
    assert sleeps == []  # zero blocking in async parallel mode!
    # Turn 2 gets the agent's parallel dev prompt immediately without waiting
    assert prompts[1] == "develop next feature while att-1 runs"
    # Turn 3 automatically receives the background completion push at the turn boundary
    assert "Background work completed during your turn" in prompts[2]
    assert "att-1 (completed, score=0.84)" in prompts[2]
    assert "background train/infer jobs finished: +1" in prompts[2]
    assert prompts[2].endswith("continue coding")


def test_runner_main_pending_job_policy_and_handle_probe(monkeypatch):
    monkeypatch.delenv("RSI_PENDING_JOB_POLICY", raising=False)
    assert runner_main._pending_job_policy() == "async"
    monkeypatch.setenv("RSI_PENDING_JOB_POLICY", "wait")
    assert runner_main._pending_job_policy() == "wait"
    assert runner_main._pending_job_policy("async") == "async"
    with pytest.raises(ValueError, match="pending_job_policy"):
        runner_main._pending_job_policy("bogus")

    seen_calls: list[dict] = []

    class FakeGate:
        def call(self, request, **kwargs):
            seen_calls.append(dict(request))
            if request["op"] == "lease.state" and request["id"] == "dead":
                raise SessionDeadline("past deadline")
            if request["op"] == "infer.status" and request["job_id"] == "net-err":
                raise OSError("transient disconnect")
            return {"ok": True, "result": {"echo": request}}

    probe = runner_main._runner_handle_probe(gate=FakeGate())
    assert probe("eval", "att-9")["ok"] is True
    assert probe("train", "tr-1")["ok"] is True
    assert probe("infer", "inf-2")["ok"] is True
    assert probe("lease", "l-3")["ok"] is True
    assert seen_calls == [
        {"op": "eval.attempt_status", "attempt_id": "att-9", "_runner_probe": True},
        {"op": "train.status", "job_id": "tr-1", "_runner_probe": True},
        {"op": "infer.status", "job_id": "inf-2", "_runner_probe": True},
        {"op": "lease.state", "id": "l-3", "_runner_probe": True},
    ]
    transient = probe("infer", "net-err")
    assert transient["ok"] is False and transient["error"]["code"] == "transient"
    with pytest.raises(SessionDeadline):
        probe("lease", "dead")


def test_already_ready_handle_does_not_bypass_empty_turn_backoff_and_sync_has_no_spurious_push(tmp_path: Path):
    # 1) Already-ready handle on probe 0 (waited_s == 0) must still allow empty_turn_backoff to throttle repeats
    sleeps: list[float] = []
    turns = {"n": 0}

    class HarnessLoop:
        def run_turn(self, prompt: str, *, session_id: str | None = None):
            turns["n"] += 1
            if turns["n"] <= 2:
                _write_next(tmp_path, {"wait_for": ["eval:already-done"], "prompt": "loop"})
            else:
                _write_next(tmp_path, {"stop": True})
            return _ok_result()

    run_owned_session(
        HarnessLoop(),
        prompt="go",
        workdir=tmp_path,
        session_id="s10",
        stop=AGENT_DECIDES,
        progress_reader=lambda: {"completed_attempts": 1},
        wall_clock=lambda: 100.0,
        sleep=sleeps.append,
        empty_turn_backoff=EmptyTurnBackoff(first_s=30.0, cap_s=600.0, poll_s=15.0, short_turn_s=120.0),
        handle_probe=lambda k, i: {"ok": True, "result": {"attempt_id": i, "status": "completed", "terminal": True}},
        handle_poll_s=15.0,
    )
    # Turn 1 sets baseline; Turn 2 repeats with already-ready handle (waited_s=0) -> empty_turn_backoff sleeps 30s
    assert sum(sleeps) == 30.0

    # 2) Synchronous eval completion (not pending at end of Turn 1) emits NO spurious background push
    prompts: list[str] = []
    turn_idx = {"n": 0}

    def sync_progress():
        return {"completed_attempts": turn_idx["n"], "evaluations": [], "agent_jobs": {"active": 0, "finished": 0}}

    class HarnessSync:
        def run_turn(self, prompt: str, *, session_id: str | None = None):
            turn_idx["n"] += 1
            prompts.append(prompt)
            if turn_idx["n"] == 1:
                _write_next(tmp_path, {"prompt": "step 2"})
            elif turn_idx["n"] == 2:
                _write_next(tmp_path, {"prompt": "step 3"})
            else:
                _write_next(tmp_path, {"stop": True})
            return _ok_result()

    run_owned_session(
        HarnessSync(),
        prompt="start",
        workdir=tmp_path,
        session_id="s11",
        stop=AGENT_DECIDES,
        progress_reader=sync_progress,
        pending_job_policy="async",
    )
    assert prompts == ["start", "step 2", "step 3"]


def test_short_wait_timeout_does_not_bypass_empty_turn_backoff_or_idle(tmp_path: Path):
    """Regression: repeated short wait_timeout_s timeouts must NOT defeat empty_turn_backoff or own_idle."""
    sleeps: list[float] = []
    turns = {"n": 0}
    now = {"t": 1000.0}

    def fake_sleep(s: float) -> None:
        sleeps.append(s)
        now["t"] += s

    class HarnessShortTimeout:
        def run_turn(self, prompt: str, *, session_id: str | None = None):
            turns["n"] += 1
            if turns["n"] <= 2:
                _write_next(tmp_path, {
                    "wait_for": ["lease:l-queued"],
                    "wait_timeout_s": 0.1,
                    "prompt": "poll again",
                })
            else:
                _write_next(tmp_path, {"stop": True})
            return _ok_result()

    run_owned_session(
        HarnessShortTimeout(),
        prompt="go",
        workdir=tmp_path,
        session_id="s-short-to",
        stop=AGENT_DECIDES,
        progress_reader=lambda: {"completed_attempts": 0},
        wall_clock=lambda: now["t"],
        sleep=fake_sleep,
        empty_turn_backoff=EmptyTurnBackoff(first_s=30.0, cap_s=600.0, poll_s=15.0, short_turn_s=120.0),
        handle_probe=lambda k, i: {"ok": True, "result": {"id": i, "state": "QUEUED"}},
        handle_poll_s=15.0,
    )
    # Turn 1: 0.1s wait_timeout_s timeout (sets baseline).
    # Turn 2: 0.1s wait_timeout_s timeout -> MUST still engage empty_turn_backoff (30s = 15s + 15s).
    assert sleeps == [0.1, 0.1, 15.0, 15.0]


def test_start_config_reads_pending_job_policy_from_staged_start_json(tmp_path: Path):
    start_json = tmp_path / ".rsi" / "start.json"
    start_json.parent.mkdir(parents=True, exist_ok=True)
    start_json.write_text(json.dumps({"pending_job_policy": "wait"}), encoding="utf-8")
    args = SimpleNamespace(harness="codex", start_config=None, resume_checkpoint=None)
    cfg = runner_main._start_config(args, workdir=tmp_path)
    assert cfg["pending_job_policy"] == "wait"


def test_runner_main_max_inflight_jobs_validation(monkeypatch):
    monkeypatch.delenv("RSI_MAX_INFLIGHT_JOBS", raising=False)
    assert runner_main._max_inflight_jobs() is None
    monkeypatch.setenv("RSI_MAX_INFLIGHT_JOBS", "2")
    assert runner_main._max_inflight_jobs() == 2
    assert runner_main._max_inflight_jobs(3) == 3
    assert runner_main._max_inflight_jobs("") is None
    for bad in (0, -1, True, "abc"):
        with pytest.raises(ValueError, match="max_inflight_jobs"):
            runner_main._max_inflight_jobs(bad)


def test_max_inflight_jobs_parks_only_at_cap_and_wakes_on_any_completion(tmp_path: Path):
    """With max_inflight_jobs=2, 1 in-flight job stays async; 2 in-flight auto-parks at 0 tokens until 1 finishes."""
    from multivac_rsi.iteration_stop import IterationStop
    from multivac_rsi.runner.harness import HarnessTurnResult
    from multivac_rsi.runner.own_loop import run_owned_session

    sleeps = []
    state_holder = {"active": 1, "finished": 0, "completed": 0}
    prompts_seen = []

    class BoundedHarness:
        def run_turn(self, prompt, session_id=None):
            prompts_seen.append(prompt)
            next_file = tmp_path / ".rsi" / "agent_next.json"
            next_file.parent.mkdir(parents=True, exist_ok=True)
            if len(prompts_seen) == 1:
                # 1 active job (< cap 2): should NOT park before turn 2
                next_file.write_text(json.dumps({"prompt": "submit second job"}), encoding="utf-8")
            elif len(prompts_seen) == 2:
                # Now 2 active jobs (== cap 2): should park until 1 finishes
                state_holder["active"] = 2
                next_file.write_text(json.dumps({"prompt": "continue after slot frees"}), encoding="utf-8")
            else:
                state_holder["completed"] = 1
            return HarnessTurnResult((), status="ok")

    def fake_sleep(dt):
        sleeps.append(dt)
        if state_holder["active"] >= 2:
            state_holder["active"] = 1
            state_holder["finished"] = 1

    def fake_progress():
        return {
            "completed_attempts": state_holder["completed"],
            "evaluations": [],
            "agent_jobs": {"active": state_holder["active"], "finished": state_holder["finished"]},
        }

    report = run_owned_session(
        BoundedHarness(),
        prompt="start",
        workdir=tmp_path,
        session_id="agent",
        max_turns=6,
        stop=IterationStop.from_mapping({"mode": "attempts", "min_attempts": 1, "max_attempts": 5}),
        progress_reader=fake_progress,
        pending_job_policy="async",
        max_inflight_jobs=2,
        handle_poll_s=0.01,
        sleep=fake_sleep,
    )
    assert len(prompts_seen) == 3
    assert len(sleeps) == 1, f"expected exactly 1 park (when hitting cap=2), got sleeps={sleeps}"
    assert report["stop"] == "continuation_missing"
