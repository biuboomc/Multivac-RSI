"""The wait for running evaluations after the Agent session ends has a bound.

Audit 2026-11-23 (二.10): ``Host.stop_unstarted_research`` waited ``while
active_evaluations()`` with no deadline, so one evaluation that never finished
held the run before finalization for ever. Now it waits
``evaluation_drain_timeout_s``, says what it left running, and the run goes on.
"""
import json
import threading
from types import SimpleNamespace

import pytest

import multivac_rsi.host as host_module
from conftest import make_task
from fakes import FakeGpuBackend
from multivac_rsi.host import Host


def _rows(host, kind):
    lines = (host.run_dir / "monitor_trajectory.jsonl").read_text().splitlines()
    return [row for row in map(json.loads, lines) if kind in json.dumps(row)]


def _returns_within(seconds, call):
    """Run ``call`` on a daemon thread; the result, or a failure if it is still running after ``seconds``."""
    done = []
    worker = threading.Thread(target=lambda: done.append(call()), daemon=True)
    worker.start()
    worker.join(seconds)
    assert done, f"still waiting after {seconds} s"
    return done[0]


def test_evaluations_that_never_finish_end_the_wait_at_the_configured_deadline(gpu_host, monkeypatch):
    gpu_host.task.extra["evaluation_drain_timeout_s"] = 0.2
    monkeypatch.setattr(gpu_host, "_eval_broker", SimpleNamespace(active_evaluations=lambda: 2, close=lambda: None))
    assert _returns_within(10, lambda: gpu_host.stop_unstarted_research(poll_s=0.01)) == 0
    row, = _rows(gpu_host, "evaluations_unfinished_at_drain_deadline")
    assert '"still_running": 2' in json.dumps(row) and '"waited_s": 0.2' in json.dumps(row)
    assert '"evaluations_left_running": 2' in json.dumps(_rows(gpu_host, "unstarted_research_stopped")[0])


def test_evaluations_that_finish_in_time_leave_no_such_row(gpu_host, monkeypatch):
    evaluations = iter([1, 1, 0])
    monkeypatch.setattr(gpu_host, "_eval_broker",
                        SimpleNamespace(active_evaluations=lambda: next(evaluations), close=lambda: None))
    gpu_host.stop_unstarted_research(poll_s=0, drain_timeout_s=60)
    assert not _rows(gpu_host, "evaluations_unfinished_at_drain_deadline")
    assert "evaluations_left_running" not in json.dumps(_rows(gpu_host, "unstarted_research_stopped"))


def test_zero_waits_without_a_bound(gpu_host, monkeypatch):
    evaluations = iter([1] * 30 + [0])
    monkeypatch.setattr(gpu_host, "_eval_broker",
                        SimpleNamespace(active_evaluations=lambda: next(evaluations), close=lambda: None))
    gpu_host.stop_unstarted_research(poll_s=0, drain_timeout_s=0)
    assert next(evaluations, None) is None


def test_close_after_an_expired_drain_does_not_wait_for_the_stuck_evaluation(gpu_host, monkeypatch):
    released = threading.Event()
    monkeypatch.setattr(host_module, "EXPIRED_DRAIN_CLOSE_WAIT_S", 0.2)
    monkeypatch.setattr(gpu_host, "_eval_broker",
                        SimpleNamespace(active_evaluations=lambda: 1, close=lambda: released.wait(30)))
    try:
        gpu_host.stop_unstarted_research(poll_s=0.01, drain_timeout_s=0.05)
        _returns_within(10, gpu_host.close)
        assert _rows(gpu_host, "evaluation_close_abandoned")
    finally:
        released.set()


def test_the_default_bound_is_hours_not_forever():
    assert host_module.DEFAULT_EVALUATION_DRAIN_TIMEOUT_S == 10800.0


@pytest.mark.parametrize("value", [-1, "60", float("inf"), float("nan"), True])
def test_a_bad_bound_is_refused_when_the_host_is_created(tmp_path, value):
    task = make_task(strict=False)
    task.extra["evaluation_drain_timeout_s"] = value
    with pytest.raises(ValueError, match="evaluation_drain_timeout_s"):
        Host.create(task, FakeGpuBackend(), tmp_path / "run")
