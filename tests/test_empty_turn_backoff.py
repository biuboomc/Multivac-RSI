"""An Agent turn that changed nothing is not followed by another one at once.

tasr26-layer3-formal-20261128b's base Agent stopped submitting at 21:43:32Z and
then took at least 1432 more turns over 9.7 h -- one every ~20 s -- each of them
reading ``eval status``, finding nothing new, and writing itself the same next
prompt. Nothing changed between those turns, so nothing was gained by taking the
next one so soon.

``run_owned_session`` now waits after such an *empty* turn before it prompts
again: 30 s, doubling, at most 10 min. The wait is not blind. It reads progress
every 15 s and ends the moment something the Agent would want to see happens:
an evaluation finishing, one of its own training or inference jobs finishing, an
operator's finish request, a candidate selected. A turn that did something (a
submit, a refused submit, a job started) resets the wait.

"Changed nothing" is read from the same progress reply the loop already reads
after every turn (``eval.status``), whose real shape these tests use.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from multivac_rsi.iteration_stop import IterationStop

NO_TARGET = {"mode": "score", "threshold": "none", "min_attempts": 1}


def _status(completed=1, submitted=1, running=0, finished_jobs=0, active_jobs=0, finish=False, selected=None):
    """``EvalBroker.iteration_status()`` as ``eval.status`` returns it, with the gate's ``agent_jobs``."""
    return {"completed_attempts": completed, "feedback_read": True, "billed_calls": completed,
            "unbilled_calls": 0,
            "submissions": {"submitted": submitted, "completed": completed, "running": running,
                            "failed": 0, "refused": 0, "unaccounted": 0},
            "selected_attempt_id": selected, "iteration_stop": NO_TARGET, "target_attempt_id": None,
            "finish_requested": finish, "finish_deadline_at": None,
            "evaluations": [{"attempt_id": "att-%d" % i, "state": "running"} for i in range(running)],
            "agent_jobs": {"active": active_jobs, "finished": finished_jobs}}


class World:
    """A fake clock, a sleep that advances it, and a progress state that changes on schedule."""

    def __init__(self, state, changes=()):
        self.now = 1000.0
        self.state = dict(state)
        self.changes = sorted(changes, key=lambda item: item[0])  # (at_seconds_from_start, patch)
        self.start = self.now
        self.sleeps = []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

    def progress(self):
        while self.changes and self.now - self.start >= self.changes[0][0]:
            self.state.update(self.changes.pop(0)[1])
        return dict(self.state)


class Turns:
    """Harness turns that each take ``seconds`` of the fake clock and continue.

    Each turn writes ``.rsi/agent_next.json``, as the formal run's DSH Agent did
    on every one of its idle turns.
    """

    def __init__(self, world, workdir, seconds=20.0, on_turn=None):
        self.world, self.workdir, self.seconds, self.on_turn, self.prompts = world, workdir, seconds, on_turn, []

    def run_turn(self, prompt, session_id="agent"):
        self.prompts.append(prompt)
        self.world.now += self.seconds
        if self.on_turn is not None:
            self.on_turn(len(self.prompts), self.world)
        (self.workdir / ".rsi").mkdir(exist_ok=True)
        (self.workdir / ".rsi" / "agent_next.json").write_text(
            json.dumps({"prompt": "check 'multivac-rsi eval status'; nothing to do until the operator finishes"}))
        return SimpleNamespace(status="ok", error=None, messages=[])


def _session(tmp_path, world, *, turns=6, backoff=True, harness=None, **kwargs):
    from multivac_rsi.runner.own_loop import EmptyTurnBackoff, run_owned_session
    harness = harness or Turns(world, tmp_path)
    report = run_owned_session(
        harness, prompt="start", workdir=tmp_path, stop=IterationStop.from_mapping(NO_TARGET),
        progress_reader=world.progress, max_turns=turns, wall_clock=world.clock, sleep=world.sleep,
        empty_turn_backoff=EmptyTurnBackoff() if backoff else None, **kwargs)
    return report, harness


def _waits(tmp_path):
    trace = tmp_path / ".rsi" / "harness_trajectory.jsonl"
    rows = [json.loads(line) for line in trace.read_text().splitlines()] if trace.exists() else []
    return [row for row in rows if row["event"] == "empty_turn_wait"]


def test_empty_turns_wait_longer_each_time_up_to_the_cap(tmp_path):
    world = World(_status())
    report, harness = _session(tmp_path, world, turns=8)
    assert report["stop"] == "max_turns" and len(harness.prompts) == 8
    waits = _waits(tmp_path)
    # Turn 1 has nothing to compare with; every later turn found the same state.
    assert [w["waited_s"] for w in waits] == [30, 60, 120, 240, 480, 600, 600]
    assert all(w["woke"] == "elapsed" for w in waits)
    assert max(world.sleeps) <= 15, "the wait reads progress every 15 s, it does not sleep blind"


def test_an_evaluation_finishing_ends_the_wait_and_resets_it(tmp_path):
    # Turn 1 ends at t=20; turn 2 ends at t=40, is empty, and waits up to 30 s;
    # the evaluation finishes at t=50, which the read at t=55 sees.
    world = World(_status(completed=1, submitted=2, running=1),
                  changes=[(50, {"completed_attempts": 2, "evaluations": [],
                                 "submissions": {"submitted": 2, "completed": 2, "running": 0, "failed": 0,
                                                 "refused": 0, "unaccounted": 0}})])
    _session(tmp_path, world, turns=4)
    waits = _waits(tmp_path)
    assert waits[0]["woke"] == "progress" and waits[0]["waited_s"] == 15, "woken by the first 15 s read"
    # The turn after the wake saw a change; the next empty turn starts the ladder again.
    assert waits[1]["waited_s"] == 30


def test_one_of_the_agents_own_jobs_finishing_ends_the_wait(tmp_path):
    world = World(_status(active_jobs=1), changes=[(100, {"agent_jobs": {"active": 0, "finished": 1}})])
    _session(tmp_path, world, turns=4)
    woke = [w for w in _waits(tmp_path) if w["woke"] == "progress"]
    assert woke, "a training or inference job finishing is something the Agent wants to read"


def test_an_operator_finish_request_ends_the_wait(tmp_path):
    from multivac_rsi.runner.own_loop import FINISH_NOTICE
    world = World(_status(), changes=[(70, {"finish_requested": True})])
    _report, harness = _session(tmp_path, world, turns=4, score_stop_retries=5)
    assert _waits(tmp_path)[0]["woke"] == "progress"
    assert FINISH_NOTICE in harness.prompts


def test_a_turn_that_submitted_is_not_followed_by_a_wait(tmp_path):
    def submit_every_turn(n, world):
        world.state = _status(completed=n, submitted=n + 1, running=1)

    world = World(_status())
    _session(tmp_path, world, turns=5, harness=Turns(world, tmp_path, on_turn=submit_every_turn))
    assert _waits(tmp_path) == [] and world.sleeps == []


def test_a_deadline_that_passes_during_a_wait_ends_the_session_then(tmp_path):
    world = World(_status())
    report, _harness = _session(tmp_path, world, turns=50, session_deadline_at=world.now + 200)
    assert report["stop"] == "session_time"
    assert world.now - world.start <= 200 + 15, "not after the rest of a long wait"


def test_without_the_backoff_the_loop_is_unchanged(tmp_path):
    world = World(_status())
    _session(tmp_path, world, turns=4, backoff=False)
    assert world.sleeps == [] and not (tmp_path / ".rsi" / "harness_trajectory.jsonl").exists()
    assert world.now - world.start == 4 * 20.0, "four turns back to back, as the formal run took them"


def test_the_runner_turns_it_on_for_every_stop_but_the_agents_own():
    from multivac_rsi.runner.own_loop import EmptyTurnBackoff, empty_turn_backoff_for
    assert empty_turn_backoff_for(IterationStop.from_mapping(NO_TARGET)) == EmptyTurnBackoff()
    assert empty_turn_backoff_for(IterationStop.from_mapping({"mode": "attempts", "max_attempts": 3})) is not None
    assert empty_turn_backoff_for(IterationStop.from_mapping({"mode": "agent_decides"})) is None


def test_the_runner_passes_it(monkeypatch):
    """The real runner, not only the loop, must turn it on."""
    import inspect
    from multivac_rsi.runner import main
    source = inspect.getsource(main)
    assert "empty_turn_backoff=empty_turn_backoff_for(stop)" in source


# ---------------------------------------------------------- what the gate reports


class _Journal:
    def __init__(self):
        self.rows = []

    def append(self, event, **fields):
        self.rows.append((event, fields))


def test_operation_jobs_report_what_is_active_and_what_finished(tmp_path):
    import threading
    from multivac_rsi.operation_jobs import OperationJobs
    jobs = OperationJobs(kind="inference", run_dir=tmp_path / "inference", journal=_Journal())
    release = threading.Event()
    jobs.submit("job-1", "b" * 64, lambda: (release.wait(10), {"ok": True})[1])
    assert jobs.activity() == {"active": 1, "finished": 0}
    release.set()
    jobs.observe("job-1", timeout=10)
    for _ in range(100):
        if jobs.activity()["finished"]:
            break
        threading.Event().wait(0.05)
    assert jobs.activity() == {"active": 0, "finished": 1}
    jobs.close()


def test_eval_status_carries_the_agents_own_jobs():
    from multivac_rsi.agent_gate import AgentGateHandler

    broker = SimpleNamespace(iteration_status=lambda: _status())
    training = SimpleNamespace(activity=lambda: {"active": 1, "finished": 2})
    inference = SimpleNamespace(activity=lambda: {"active": 0, "finished": 3})
    gate = AgentGateHandler(None, eval_broker=broker, training_action=training, inference_action=inference)
    result = gate.handle({"op": "eval.status"})["result"]
    assert result["agent_jobs"] == {"active": 1, "finished": 5}
    alone = AgentGateHandler(None, eval_broker=broker).handle({"op": "eval.status"})["result"]
    assert alone["agent_jobs"] == {"active": 0, "finished": 0}


def test_a_long_turn_that_submitted_nothing_was_working_and_gets_no_wait(tmp_path):
    """Review of 0fd8ec29: a turn writing code before a first submit changes no status count.

    The formal run's idle turns took ~20 s; a working turn takes minutes. Only a
    short turn that changed nothing is waited after.
    """
    world = World(_status())
    report, harness = _session(tmp_path, world, turns=5, harness=Turns(world, tmp_path, seconds=900.0))
    assert report["stop"] == "max_turns" and world.sleeps == []
    assert _waits(tmp_path) == []


def test_each_wait_records_how_long_the_turn_before_it_took(tmp_path):
    world = World(_status())
    _session(tmp_path, world, turns=3)
    assert [w["turn_s"] for w in _waits(tmp_path)] == [20, 20]


def test_a_job_that_died_with_an_exception_has_ended_and_its_ending_wakes_the_wait(tmp_path):
    """Review of 0fd8ec29: a job whose failure could not be stored stayed ``running`` forever.

    The stored state stays ``running`` when the failed terminal record itself
    cannot be written (a full disk); the Agent's view computes ``unresolved``
    from the dead future. The count must agree with that view.
    """
    import threading
    from multivac_rsi.operation_jobs import OperationJobs
    jobs = OperationJobs(kind="inference", run_dir=tmp_path / "inference", journal=_Journal())
    persist = jobs._persist

    def full_disk(entry):
        if entry.get("state") == "failed":
            raise OSError(28, "No space left on device")
        persist(entry)

    jobs._persist = full_disk
    release = threading.Event()

    def execute():
        release.wait(10)
        raise RuntimeError("the inference worker went away")

    jobs.submit("job-1", "c" * 64, execute)
    assert jobs.activity() == {"active": 1, "finished": 0}
    release.set()
    for _ in range(200):
        if jobs.activity()["finished"]:
            break
        threading.Event().wait(0.05)
    assert jobs._project(jobs._jobs["job-1"])["state"] == "unresolved", "the Agent's own view of it"
    assert jobs.activity() == {"active": 0, "finished": 1}, "not active for the rest of the run"
    jobs.close()


def test_training_counts_its_jobs_the_way_operation_jobs_do():
    """One rule for both job kinds: the training service has the same dead-future state."""
    import inspect
    from multivac_rsi.operation_jobs import job_activity
    from multivac_rsi.training_action import TrainingAction
    assert "job_activity(" in inspect.getsource(TrainingAction.activity)
    from concurrent.futures import Future
    dead = Future()
    dead.set_exception(RuntimeError("x"))
    live = Future()
    entries = [{"state": "running", "future": dead}, {"state": "running", "future": live},
               {"state": "completed"}, {"state": "failed"}, {"state": "queued"}]
    assert job_activity(entries) == {"active": 2, "finished": 3}
