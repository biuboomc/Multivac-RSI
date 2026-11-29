"""The idle count read off the real broker's status reply, finished evaluations included.

tasr26idlesmoke-20261129m (main ecd7b99a) never went idle and could not have:
``EvalBroker.iteration_status`` lists every entry of ``_pending_evaluations``,
and the broker keeps an evaluation there after it finishes (``finalized``). The
tracker counted the length of that list as "running", so after the first submit
nothing was ever idle -- its own idle_state.json ended with ``running: 12``
while ``submissions.running`` was 0. The tests before this one fed a stub that
listed only running evaluations.
"""
from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

from multivac_rsi.eval_broker import EvalBroker
from multivac_rsi.evaluation_backend import EvaluationHandle, EvaluationStatus
from multivac_rsi.idle_boundary import IdleTracker, progress_marks
from multivac_rsi.iteration_stop import IdleBound, IterationStop
from multivac_rsi.monitor import Monitor
from fakes import IdleEvaluationBackend


def _broker(tmp_path, monkeypatch, states):
    """A broker after ``len(states)`` submissions; ``states[aid]`` is its evaluation's backend state."""
    broker = EvalBroker(profile=None, workroot=Path("."), monitor=Monitor(), evaluation_backend=IdleEvaluationBackend(),
                        iteration_stop=IterationStop.from_mapping({"mode": "score", "threshold": "none"}))
    monkeypatch.setattr(EvalBroker, "_refresh_evaluations", lambda self: None)
    handles = {aid: EvaluationHandle("evaluation-" + aid, "fixture", tmp_path / aid) for aid in states}
    now = time.time()

    by_handle = {id(handle): aid for aid, handle in handles.items()}

    def status(handle):
        state = states[by_handle[id(handle)]]
        return EvaluationStatus(handle, state=state, created_at=now - 600, started_at=now - 590,
                                ended_at=None if state == "running" else now - 60, error=None, failure=None)

    broker.evaluation_backend = SimpleNamespace(status=status)
    broker._pending_evaluations = {aid: {"handle": handles[aid], "finalized": state != "running", "error": None}
                                   for aid, state in states.items()}
    broker._claimed_attempt_ids = set(states)
    broker._history = [SimpleNamespace(attempt_id=aid) for aid, state in states.items() if state == "completed"]
    return broker


def test_finished_evaluations_the_broker_still_lists_are_not_running(tmp_path, monkeypatch):
    broker = _broker(tmp_path, monkeypatch, {"att-%d" % n: "completed" for n in range(10)})
    status = broker.iteration_status()
    assert len(status["evaluations"]) == 10, "the shape the smoke ran on: finished entries stay listed"
    assert status["submissions"]["running"] == 0
    assert progress_marks(status)["running"] == 0


def test_the_one_evaluation_still_going_is_running(tmp_path, monkeypatch):
    states = {"att-%d" % n: "completed" for n in range(10)}
    states["att-10"] = "running"
    status = _broker(tmp_path, monkeypatch, states).iteration_status()
    assert progress_marks(status)["running"] == 1


def test_a_session_on_the_real_status_reply_goes_idle(tmp_path, monkeypatch):
    broker = _broker(tmp_path, monkeypatch, {"att-%d" % n: "completed" for n in range(10)})
    now = [1_795_900_000.0]
    tracker = IdleTracker(IdleBound(2, 120, 2), clock=lambda: now[0])
    verdicts = []
    for _ in range(4):
        verdicts.append(tracker.observe(broker.iteration_status())["verdict"])
        now[0] += 100
    assert "idle" in verdicts, verdicts
