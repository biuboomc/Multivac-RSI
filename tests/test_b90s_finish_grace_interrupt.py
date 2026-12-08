"""Regression tests for Batch 90s finish_request grace-period turn interrupt and proxy cutoff."""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

from multivac_rsi.driver_proxy import DriverStreamProxy
from multivac_rsi.driver_transport import _finish_grace_expired_reason
from multivac_rsi.iteration_stop import IterationStop
from multivac_rsi.runner.own_loop import run_owned_session
from multivac_rsi.runner.turn_deadline import FinishGraceWatch


def test_own_loop_interrupts_in_flight_turn_when_finish_grace_expires(tmp_path):
    """A long turn running when finish_request grace expires is interrupted and ends operator_finish."""
    release_turn = threading.Event()
    calls = {"progress": 0, "stopper": 0}
    expired_deadline = time.time() - 1.0

    def progress():
        calls["progress"] += 1
        # Simulate finish_request.json arriving mid-turn with grace deadline already elapsed.
        return {
            "completed_attempts": 19,
            "feedback_read": True,
            "selected_attempt_id": None,
            "finish_requested": True,
            "finish_deadline_at": expired_deadline,
        }

    def stopper():
        calls["stopper"] += 1
        release_turn.set()

    class BlockingHarness:
        def run_turn(self, prompt, *, session_id):
            assert release_turn.wait(timeout=3.0), "FinishGraceWatch failed to interrupt in-flight turn"
            return SimpleNamespace(status="error", error="terminated", messages=[])

    report = run_owned_session(
        BlockingHarness(),
        prompt="goal",
        workdir=tmp_path,
        progress_reader=progress,
        stop=IterationStop.from_mapping({"mode": "attempts", "min_attempts": 20, "max_attempts": 20}),
        finish_poll_s=0.02,
        _finish_stopper=stopper,
    )
    assert report["stop"] == "operator_finish"
    assert report["turns"] == 1
    assert report["completed_attempts"] == 19
    assert calls["stopper"] == 1


def test_finish_grace_watch_does_not_fire_before_deadline():
    fired = threading.Event()
    now = {"t": 1000.0}

    def progress():
        return {"finish_requested": True, "finish_deadline_at": 1060.0}

    with FinishGraceWatch(
        progress,
        clock=lambda: now["t"],
        poll_s=0.02,
        stopper=lambda: fired.set(),
    ) as watch:
        time.sleep(0.08)
        assert not watch.fired
        assert watch.deadline_at == 1060.0
        now["t"] = 1060.1
        assert fired.wait(timeout=2.0)
        assert watch.fired


def test_finish_grace_expired_reason_helper(tmp_path):
    ctrl = tmp_path / "control"
    ctrl.mkdir()
    assert _finish_grace_expired_reason(tmp_path, clock=lambda: 1000.0) is None

    req = ctrl / "finish_request.json"
    req.write_text(json.dumps({"at": 1000.0, "grace_s": 60.0}), encoding="utf-8")
    assert _finish_grace_expired_reason(tmp_path, clock=lambda: 1059.9) is None
    assert _finish_grace_expired_reason(tmp_path, clock=lambda: 1060.0) == "operator_finish_grace_expired"

    # Symlinked finish_request.json is ignored.
    target = tmp_path / "outside.json"
    target.write_text(json.dumps({"at": 1.0, "grace_s": 0.0}), encoding="utf-8")
    req.unlink()
    req.symlink_to(target)
    assert _finish_grace_expired_reason(tmp_path, clock=lambda: 9999.0) is None


def test_driver_stream_proxy_refuses_upstream_calls_after_finish_grace_expires():
    forwarded = {"count": 0}

    class FakeDriver:
        request_budget_owner = object()
        spec = SimpleNamespace(
            model="test-model",
            operation="/chat/completions",
            timeout_s=30,
            base_url="http://127.0.0.1:9999/v1",
            api_protocol="chat_completions",
        )

        def forward_request(self, payload, **kwargs):
            forwarded["count"] += 1
            return SimpleNamespace(status=200, body=b"{}", headers={})

    stopped = {"reason": "operator_finish_grace_expired"}
    with DriverStreamProxy(FakeDriver(), stop_reason=lambda: stopped["reason"]) as proxy:
        url = proxy.base_url.rstrip("/") + "/chat/completions"
        req = urllib.request.Request(
            url,
            data=json.dumps({"model": "test-model", "messages": []}).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {proxy.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            urllib.request.urlopen(req, timeout=5)
            raise AssertionError("expected HTTP 403 refusal")
        except urllib.error.HTTPError as err:
            assert err.code == 403
            body = err.read().decode("utf-8")
            assert "operator_finish_grace_expired" in body
    assert forwarded["count"] == 0


def test_finish_grace_watch_preserves_outer_raise_at_deadline_sigalrm():
    from multivac_rsi.runner.turn_deadline import DEADLINE_ENV, TurnDeadline, raise_at_deadline

    env = {DEADLINE_ENV: str(time.time() + 0.08)}
    raised = False
    try:
        with raise_at_deadline(environ=env, repeat_s=0.05):
            with FinishGraceWatch(lambda: {"finish_requested": False}, poll_s=10.0) as watch:
                time.sleep(0.5)
    except TurnDeadline as err:
        raised = True
        assert "session deadline" in str(err)
        assert not watch.fired
    assert raised, "outer raise_at_deadline SIGALRM was swallowed by FinishGraceWatch"


def test_finish_grace_watch_real_sigalrm_interrupts_in_process_turn_and_restores_handler(tmp_path):
    import signal

    prev = signal.getsignal(signal.SIGALRM)
    expired = time.time() - 1.0

    def progress():
        return {
            "completed_attempts": 5,
            "feedback_read": True,
            "selected_attempt_id": None,
            "finish_requested": True,
            "finish_deadline_at": expired,
        }

    class InProcessSleepHarness:
        def run_turn(self, prompt, *, session_id):
            time.sleep(2.0)
            return SimpleNamespace(status="ok", messages=[])

    report = run_owned_session(
        InProcessSleepHarness(),
        prompt="goal",
        workdir=tmp_path,
        progress_reader=progress,
        stop=IterationStop.from_mapping({"mode": "attempts", "min_attempts": 10, "max_attempts": 10}),
        finish_poll_s=0.02,
    )
    assert report["stop"] == "operator_finish"
    assert report["turns"] == 1
    assert report["completed_attempts"] == 5
    assert signal.getsignal(signal.SIGALRM) == prev
