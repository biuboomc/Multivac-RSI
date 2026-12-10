"""Batch 99: Strict serial wait in-turn polling guard in AgentGateHandler, Runner probe stripping, and CLI defaults."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi import agent_cli
from multivac_rsi.agent_gate import AgentGateHandler, PROBE_FIELD, RUNNER_REQUESTER


class _FakeTrainingAction:
    def __init__(self) -> None:
        self.state = "queued"
        self.active_count = 0
        self.calls: list[tuple[str, dict]] = []

    def activity(self) -> dict[str, int]:
        return {"active": self.active_count, "finished": 0 if self.active_count else 1}

    def call(self, op: str, payload: dict) -> dict:
        # Mirror training_action.py strict key validation (must NOT receive 'requester' or '_runner_probe')
        if op in {"status", "wait"}:
            extra = set(payload) - {"job_id", "timeout_s"}
            if extra:
                raise AssertionError(f"unexpected fields leaked into training_action: {extra}")
        self.calls.append((op, dict(payload)))
        if op == "submit":
            self.active_count = 1
            self.state = "queued"
            return {"job_id": payload.get("request_id", "job-1"), "state": self.state}
        if op in {"status", "wait"}:
            return {"job_id": payload["job_id"], "state": self.state}
        raise AssertionError(op)


class _FakeEvalBroker:
    def __init__(self) -> None:
        self.status = "running"
        self.terminal = False
        self.wait_timeouts: list[float] = []

    def submit_attempt(self, req, *, requester=None):
        return {"attempt_id": "att-1", "status": self.status, "terminal": self.terminal}

    def attempt_status(self, req):
        return {"attempt_id": req["attempt_id"], "status": self.status, "terminal": self.terminal}

    def wait_attempt(self, req):
        self.wait_timeouts.append(float(req.get("timeout_s", 120)))
        return {"attempt_id": req["attempt_id"], "status": self.status, "terminal": self.terminal, "observation_timed_out": not self.terminal}


def _make_handler(*, policy: str = "wait"):
    train = _FakeTrainingAction()
    broker = _FakeEvalBroker()
    handler = AgentGateHandler(
        client=SimpleNamespace(),
        eval_broker=broker,
        training_action=train,
    )
    handler.set_pending_job_policy(policy)
    return handler, train, broker


def test_strict_serial_wait_annotates_submit_warns_once_then_refuses_repeated_poll():
    handler, train, _ = _make_handler(policy="wait")

    # 1) train.submit returns next_step directive pointing to zero-token wait_for
    sub = handler.handle({"op": "train.submit", "path": "req.json", "request_id": "job-1"})
    assert sub["ok"] is True
    assert sub["result"]["pending_job_policy"] == "wait"
    assert sub["result"]["wait_for"] == ["train:job-1"]
    assert "END YOUR TURN NOW" in sub["result"]["next_step"]

    # 2) Concurrent 2nd train.submit while job-1 is still active is refused in strict serial mode
    sub2 = handler.handle({"op": "train.submit", "path": "req2.json", "request_id": "job-2"})
    assert sub2["ok"] is False
    assert sub2["error"]["code"] == "policy"
    assert "one active train job at a time" in sub2["error"]["message"]

    # 3) First train.wait caps timeout_s to <= 5.0 and returns warning + next_step
    w1 = handler.handle({"op": "train.wait", "job_id": "job-1", "timeout_s": 120})
    assert w1["ok"] is True
    assert train.calls[-1] == ("wait", {"job_id": "job-1", "timeout_s": 5.0})
    assert "END YOUR TURN NOW" in w1["result"]["next_step"]

    # 4) Second train.wait on still-pending job-1 checks status (no sleep) and refuses with policy error
    w2 = handler.handle({"op": "train.wait", "job_id": "job-1", "timeout_s": 120})
    assert w2["ok"] is False
    assert w2["error"]["code"] == "policy"
    assert "refused repeated in-turn polling" in w2["error"]["message"]
    assert train.calls[-1] == ("status", {"job_id": "job-1"})

    # 5) Runner read-only probes (requester=runner or PROBE_FIELD=True on status) are NEVER refused and strip internal keys!
    rp1 = handler.handle({"op": "train.status", "job_id": "job-1", "requester": RUNNER_REQUESTER})
    rp2 = handler.handle({"op": "train.status", "job_id": "job-1", PROBE_FIELD: True})
    assert rp1["ok"] is True and "next_step" not in rp1["result"]
    assert rp2["ok"] is True and "next_step" not in rp2["result"]

    # 5b) Spoofed PROBE_FIELD=True on mutating/blocking ops (submit/wait) MUST NOT bypass strict serial wait!
    spoof_sub = handler.handle({"op": "train.submit", "path": "req3.json", "request_id": "job-3", PROBE_FIELD: True})
    assert spoof_sub["ok"] is False and spoof_sub["error"]["code"] == "policy"
    spoof_wait = handler.handle({"op": "train.wait", "job_id": "job-1", "timeout_s": float("nan"), PROBE_FIELD: True})
    assert spoof_wait["ok"] is False and spoof_wait["error"]["code"] == "policy"

    # 6) Once job completes, Agent status/wait succeeds cleanly and clears refusal counter
    train.state = "completed"
    train.active_count = 0
    done = handler.handle({"op": "train.status", "job_id": "job-1"})
    assert done["ok"] is True
    assert done["result"]["state"] == "completed"
    assert "next_step" not in done["result"]


def test_strict_serial_wait_eval_submit_and_repeated_wait():
    handler, _, broker = _make_handler(policy="wait")

    sub = handler.handle({"op": "eval.submit_attempt", "kind": "weights", "path": "ckpt", "async": True})
    assert sub["ok"] is True
    assert sub["result"]["wait_for"] == ["eval:att-1"]

    w1 = handler.handle({"op": "eval.wait", "attempt_id": "att-1", "timeout_s": 120})
    assert w1["ok"] is True
    assert broker.wait_timeouts == [5.0]
    assert "END YOUR TURN NOW" in w1["result"]["next_step"]

    w2 = handler.handle({"op": "eval.wait", "attempt_id": "att-1", "timeout_s": 120})
    assert w2["ok"] is False
    assert w2["error"]["code"] == "policy"
    # Second wait did not block again
    assert broker.wait_timeouts == [5.0]

    # Runner probe is unaffected
    rp = handler.handle({"op": "eval.attempt_status", "attempt_id": "att-1", "requester": RUNNER_REQUESTER})
    assert rp["ok"] is True


def test_async_mode_unchanged_and_cli_default_train_infer_timeouts():
    handler, train, _ = _make_handler(policy="async")
    sub = handler.handle({"op": "train.submit", "path": "req.json", "request_id": "job-1"})
    assert sub["ok"] is True and "next_step" not in sub["result"]
    # Multiple waits and concurrent submits remain allowed in async mode
    assert handler.handle({"op": "train.wait", "job_id": "job-1", "timeout_s": 60})["ok"] is True
    assert train.calls[-1] == ("wait", {"job_id": "job-1", "timeout_s": 60})
    assert handler.handle({"op": "train.wait", "job_id": "job-1", "timeout_s": 60})["ok"] is True
    assert handler.handle({"op": "train.submit", "path": "req2.json", "request_id": "job-2"})["ok"] is True

    # Non-finite timeout_s clamps safely to 5.0 (never NaN/Inf)
    assert AgentGateHandler._clamp_serial_wait_timeout(float("nan")) == 5.0
    assert AgentGateHandler._clamp_serial_wait_timeout(float("inf")) == 5.0
    assert AgentGateHandler._clamp_serial_wait_timeout(-1.0) == 5.0
    assert AgentGateHandler._clamp_serial_wait_timeout(2.5) == 2.5

    # CLI default --timeout for train wait and infer wait is now 120s (not 30s)
    parser = agent_cli.build_parser()
    assert parser.parse_args(["train", "wait", "job-1"]).timeout == 120.0
    assert parser.parse_args(["infer", "wait", "job-1"]).timeout == 120.0


def test_max_inflight_jobs_allows_up_to_k_and_blocks_k_plus_one():
    """With max_inflight_jobs=2 under async policy, submits 1 and 2 succeed (2 annotated), 3rd is refused."""
    from multivac_rsi.agent_gate import AgentGateHandler

    class FakeTrain:
        def __init__(self):
            self.active = 0
            self.n = 0

        def activity(self):
            return {"active": self.active, "finished": 0}

        def call(self, op, payload):
            assert op == "submit"
            self.n += 1
            self.active += 1
            return {"job_id": f"j{self.n}", "state": "queued"}

    train = FakeTrain()
    handler = AgentGateHandler(None)
    handler.set_training_action(train)
    handler.set_pending_job_policy("async")
    handler.set_max_inflight_jobs(2)

    r1 = handler.handle({"op": "train.submit"})
    assert r1["ok"] is True
    assert "max_inflight_jobs" not in r1["result"]

    r2 = handler.handle({"op": "train.submit"})
    assert r2["ok"] is True
    assert r2["result"]["max_inflight_jobs"] == 2
    assert r2["result"]["inflight_jobs"] == 2
    assert "Bounded concurrency cap reached" in r2["result"]["next_step"]

    r3 = handler.handle({"op": "train.submit"})
    assert r3["ok"] is False
    assert "max_inflight_jobs=2" in r3["error"]["message"]
