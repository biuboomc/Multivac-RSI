"""An operator can end a run's research and still get its result.

``run_control.stop`` is immediate and it costs the run its ending: the
controller skips finalization entirely, so nothing is selected and the held-out
split is never measured. The base of epfl6-layered-20261102b went that way with
three scored rounds and a best attempt in hand, and ``run_config`` says so in
its own words at the place it records them ("A stop skips finalize entirely …
this selects nothing").

``run_control.finish`` is the other half of that pair. It leaves a request
beside the run -- and beside every nested child run, because the research
belongs to the base run at the bottom of a stack and not to the level an
operator names -- and sends no signal. The run then closes its own research:
no new submits, the evaluation in flight still counted, the Agent's own
selection if it makes one in the grace it is given, the gate's best scored
attempt handed over if it does not, and the fixed final protocol run either
way.

Nothing here is new machinery. Closing research is what reaching
``max_attempts`` already does, and handing over an unselected best is
``_designate_best_scored``, which three clocks already share. This is a fifth
trigger on the second and an operator's word on the first.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.adapters import ArtifactStoreAdapter, EvaluationReceipt
from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.eval_broker import EvalBroker, EvalBrokerError
from multivac_rsi.evaluation_backend import EvaluationCapabilities, EvaluationHandle, EvaluationStatus
from multivac_rsi.iteration_stop import IterationStop
from multivac_rsi.monitor import TrajectoryJournal
from multivac_rsi import run_control
from multivac_rsi.run_facts import FINISH_REQUEST, OPERATOR_FINISH
from multivac_rsi.task_setups import configured
from multivac_rsi.task_setups.configured import ConfiguredTaskSetup

#: A score stop with no caps: the shape ``solver_l0_layered_score_cpu4.json``
#: ships and the shape an operator's finish exists for. Research here ends at
#: the target or it does not end.
UNCAPPED = {"mode": "score", "threshold": 0.3, "min_attempts": 5}

TARGET = {
    "adapter": "unit-eval", "candidate_kind": "code", "feedback": "aggregate",
    "metrics": [{"id": "worst_instance_mlu", "direction": "minimize", "public": True}],
    "evaluator_runtime": {"fingerprint": "fixed-protocol"},
}


class Backend:
    """Scores every candidate at ``score``; nothing here reaches 0.3."""

    def __init__(self, score=1.0):
        self.score = score
        self.targets: dict[str, dict] = {}
        self.evaluations = 0
        self.finish_when_asked = None

    def capabilities(self):
        return EvaluationCapabilities(
            name="unit-eval", candidate_kinds=frozenset({"code"}),
            feedback_modes=frozenset({"aggregate", "none"}), cancel_pending=False)

    def cancel(self, handle):
        raise NotImplementedError

    def usage(self, handle):
        return {"wall_s": None}

    def evaluate(self, candidate, target, *, run_dir):
        run_dir.mkdir(parents=True, exist_ok=True)
        self.evaluations += 1
        handle = EvaluationHandle("eval-%d" % self.evaluations, "unit-eval", run_dir)
        self.targets[handle.id] = target
        return handle

    def status(self, handle):
        now = time.time()
        return EvaluationStatus(handle, "completed", now, started_at=now, ended_at=now)

    def wait(self, handle, **kwargs):
        return self.status(handle)

    def resume(self, handle):
        return handle

    def receipt(self, handle):
        context = self.targets[handle.id]["execution_context"]
        return EvaluationReceipt("unit-eval", "fixed-protocol", context["candidate_sha256"],
                                 {"worst_instance_mlu": self.score})


def session(tmp_path, stop=None, score=1.0):
    """A broker whose run directory is ``tmp_path``, as a real one's is."""
    backend = Backend(score)
    journal = TrajectoryJournal(tmp_path / "ledger.jsonl", render_md=False)
    (tmp_path / "control").mkdir(parents=True, exist_ok=True)
    broker = EvalBroker.open(
        None, workroot=tmp_path / "work", run_dir=tmp_path / "heval", journal=journal,
        evaluation_backend=backend, evaluation_target=dict(TARGET),
        iteration_stop=IterationStop.from_mapping(stop or UNCAPPED),
        artifact_adapter=ArtifactStoreAdapter(ArtifactStore(tmp_path / "store")))
    (broker.workroot / "candidate.txt").write_text("candidate", encoding="utf-8")
    return broker, backend


def submit(broker) -> dict:
    ack = broker.submit_attempt({"kind": "code", "path": "candidate.txt", "async": True})
    return broker.attempt_status({"attempt_id": ack["attempt_id"]})


def ask_to_finish(run_dir, *, grace_s=3600.0, at=None):
    """What ``run_control.finish`` leaves, written straight into one run."""
    body = {"schema_version": "multivac_rsi.finish_request.v1", "reason": OPERATOR_FINISH,
            "by": "tester", "via": "test", "at": time.time() if at is None else at,
            "grace_s": grace_s}
    path = run_dir / FINISH_REQUEST
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    return path


# ------------------------------------------------------- the request itself


def test_the_request_reaches_every_level_of_a_stack(tmp_path, monkeypatch):
    """The research is the base run's, so every nested child gets the request.

    A stack's levels are run directories inside one another
    (``children/<id>/run``), and the one with the gate, the attempts and the
    Agent that can select is the innermost. An operator names the outermost.
    """
    root = tmp_path / "runs" / "r1"
    middle = root / "children" / "l001-aaa" / "run"
    base = middle / "children" / "l002-bbb" / "run"
    for directory in (root, middle, base):
        (directory / "control").mkdir(parents=True)
    monkeypatch.setattr(run_control, "controller", lambda site, run_id: {"recorded": True, "alive": True,
                                                                         "pid": 1})
    answer = run_control.finish({"runs_root": str(tmp_path / "runs")}, "r1", via="test", by="tester")
    assert answer["signalled"] is False, "a finish never signals: that is what a stop is for"
    assert [str(Path(path).parent.parent) for path in answer["finish_requests"]] == [
        str(root), str(middle), str(base)], "outermost first, the order child_runs walks"
    for directory in (root, middle, base):
        body = json.loads((directory / FINISH_REQUEST).read_text(encoding="utf-8"))
        assert body["reason"] == OPERATOR_FINISH and body["by"] == "tester"
        assert body["grace_s"] == run_control.FINISH_GRACE_S


def test_a_run_with_no_control_directory_is_refused(tmp_path, monkeypatch):
    (tmp_path / "runs" / "r1").mkdir(parents=True)
    monkeypatch.setattr(run_control, "controller", lambda site, run_id: {"recorded": True, "alive": True,
                                                                         "pid": 1})
    with pytest.raises(run_control.ControlError, match="no research to close"):
        run_control.finish({"runs_root": str(tmp_path / "runs")}, "r1")
    (tmp_path / "runs" / "r1" / "control").mkdir()
    with pytest.raises(run_control.ControlError, match="positive number of seconds"):
        run_control.finish({"runs_root": str(tmp_path / "runs")}, "r1", grace_s=0)
    assert not (tmp_path / "runs" / "r1" / FINISH_REQUEST).exists(), "a refused finish leaves nothing"


# ------------------------------------------------------- the broker


def test_no_further_candidate_is_accepted_once_research_is_closed(tmp_path):
    broker, backend = session(tmp_path)
    assert submit(broker)["status"] == "completed"
    ask_to_finish(tmp_path)
    with pytest.raises(EvalBrokerError) as refusal:
        submit(broker)
    assert "research closed by the operator" in str(refusal.value)
    assert refusal.value.code == "budget", "to every caller this is a cap, and caps are budget refusals"
    assert backend.evaluations == 1, "the refused submit never reached the evaluator"


def test_the_evaluation_in_flight_still_counts_and_may_be_chosen(tmp_path):
    """A request refuses the next submit and nothing else.

    Cancelling what is already running would leave a half-finished operation
    with nothing to hand over -- the reason the loop deadline is a reserve and
    not a clock.
    """
    broker, _backend = session(tmp_path)
    ack = broker.submit_attempt({"kind": "code", "path": "candidate.txt", "async": True})
    ask_to_finish(tmp_path)
    status = broker.attempt_status({"attempt_id": ack["attempt_id"]})
    assert status["status"] == "completed", "an evaluation already paid for runs to its end"
    chosen = broker.request_final({"attempt_id": ack["attempt_id"]})
    assert chosen == {"attempt_id": ack["attempt_id"], "selected": True}


def test_the_agent_may_select_although_the_score_target_was_never_reached(tmp_path):
    """Both directions pinned: refused while research is open, allowed once closed.

    Without this the one operation an operator needs would be the one a score
    policy with no caps forbids for as long as the run exists.
    """
    broker, _backend = session(tmp_path, stop={"mode": "score", "threshold": 0.3, "min_attempts": 1})
    status = submit(broker)
    assert status["status"] == "completed"
    with pytest.raises(EvalBrokerError, match="keeps research open until"):
        broker.request_final({"attempt_id": status["attempt_id"]})
    ask_to_finish(tmp_path)
    assert broker.request_final({"attempt_id": status["attempt_id"]})["selected"] is True


def test_the_attempt_floor_stands_down_for_a_closed_run_but_not_for_an_empty_one(tmp_path):
    """``min_attempts`` 5, one attempt done, research closed by a person.

    Holding the Agent to a floor it may no longer reach is the trap
    ``_below_attempt_floor`` says cannot exist. With nothing measured at all
    there is still nothing to select, and that refusal is every path's.
    """
    broker, _backend = session(tmp_path)
    ask_to_finish(tmp_path)
    with pytest.raises(EvalBrokerError, match="no attempt to finalize"):
        broker.request_final({"attempt_id": "att-nothing"})
    second, _ = session(tmp_path / "second")
    status = submit(second)
    ask_to_finish(tmp_path / "second")
    assert second.request_final({"attempt_id": status["attempt_id"]})["selected"] is True


def test_research_closed_answers_the_loop_and_the_status_the_session_reads(tmp_path):
    broker, _backend = session(tmp_path)
    submit(broker)
    assert broker.research_closed() is None, "a score policy with no caps holds research open"
    status = broker.iteration_status()
    assert status["finish_requested"] is False and status["finish_deadline_at"] is None
    ask_to_finish(tmp_path, grace_s=600.0, at=1000.0)
    assert "research closed by the operator" in (broker.research_closed() or "")
    status = broker.iteration_status()
    assert status["finish_requested"] is True
    assert status["finish_deadline_at"] == 1600.0, "the grace is the request's own, read from it once"


def test_a_request_is_read_once_and_journalled_once(tmp_path):
    broker, _backend = session(tmp_path)
    ask_to_finish(tmp_path)
    for _ in range(3):
        broker.research_closed()
    rows = [json.loads(line) for line in (tmp_path / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
            if line]
    closed = [row for row in rows if row.get("event") == "research_closed"]
    assert len(closed) == 1 and closed[0]["by"] == "tester" and closed[0]["via"] == "test"


def test_a_final_protocol_broker_reads_no_request(tmp_path):
    """Research is already over there, and the final protocol is the Host's."""
    broker, _backend = session(tmp_path)
    ask_to_finish(tmp_path)
    object.__setattr__(broker, "_finish_requested", None)
    object.__setattr__(broker, "_state_path", None)
    assert broker.finish_request() is None and broker.finish_deadline_at() is None


# ------------------------------------------------------- the session loop


class _Turn:
    """One harness turn: writes the continuation it was told to and returns ok."""

    def __init__(self, decisions):
        self.decisions, self.prompts = list(decisions), []

    def run_turn(self, prompt, session_id="agent"):
        self.prompts.append(prompt)
        return SimpleNamespace(status="ok", error=None,
                               messages=[SimpleNamespace(role="assistant", content="",
                                                         meta=self.decisions.pop(0)
                                                         if self.decisions else {"prompt": "go on"})])


def _own_loop(tmp_path, states, decisions=(), **kwargs):
    from multivac_rsi.runner.own_loop import run_owned_session

    seen = iter(states)
    last = {}

    def progress():
        nonlocal last
        try:
            last = dict(next(seen))
        except StopIteration:
            pass
        return last

    harness = _Turn(decisions)
    report = run_owned_session(harness, prompt="start", workdir=tmp_path,
                               stop=IterationStop.from_mapping(UNCAPPED),
                               progress_reader=progress, max_turns=12, **kwargs)
    return report, harness


def test_a_closed_session_is_asked_for_its_own_choice_then_ends(tmp_path):
    """The notice is the Agent's chance; running out of them is the second bound."""
    from multivac_rsi.runner.own_loop import FINISH_NOTICE

    closed = {"completed_attempts": 3, "finish_requested": True, "finish_deadline_at": None}
    report, harness = _own_loop(tmp_path, [closed] * 6, score_stop_retries=2)
    assert report["stop"] == "operator_finish" and report["completed_attempts"] == 3
    assert report["finish_notices"] == 2
    assert harness.prompts[1:] == [FINISH_NOTICE, FINISH_NOTICE]


def test_a_closed_session_that_selects_ends_as_a_selection(tmp_path):
    states = [{"completed_attempts": 3, "finish_requested": True},
              {"completed_attempts": 3, "finish_requested": True, "selected_attempt_id": "att-9"}]
    report, _harness = _own_loop(tmp_path, states, score_stop_retries=5)
    assert report["stop"] == "selected", "the Agent's own choice is the best ending there is"


def test_the_grace_ends_the_session_even_if_the_agent_keeps_working(tmp_path):
    past = {"completed_attempts": 2, "finish_requested": True, "finish_deadline_at": 500.0}
    report, _harness = _own_loop(tmp_path, [past] * 4, score_stop_retries=50,
                                 wall_clock=lambda: 900.0)
    assert report["stop"] == "operator_finish" and report["completed_attempts"] == 2
    assert "finish_notices" not in report, "the clock ended it, not the count"


def test_a_session_wall_that_already_passed_is_not_hidden_by_a_running_grace(tmp_path):
    state = {"completed_attempts": 2, "finish_requested": True, "finish_deadline_at": 10_000.0}
    report, _harness = _own_loop(tmp_path, [state] * 3, score_stop_retries=50,
                                 session_deadline_at=100.0, wall_clock=lambda: 900.0)
    assert report["stop"] == "session_time"


def test_an_open_session_is_still_held_to_the_score_policy(tmp_path):
    """The mirror of the first case: no request, so an early stop is answered."""
    from multivac_rsi.runner.own_loop import SCORE_STOP_NOTICE

    open_state = {"completed_attempts": 3, "finish_requested": False}
    report, harness = _own_loop(tmp_path, [open_state] * 4, decisions=[{"stop": True}] * 4,
                                score_stop_retries=1)
    assert report["stop"] == "selection_missing"
    assert harness.prompts[1].startswith(SCORE_STOP_NOTICE[:40])


# ------------------------------------------------------- finalization


BEST = {"attempt_id": "att-7f3", "score": 0.41, "scored_attempts": 9, "completed_attempts": 9,
        "direction": "minimize", "metric": "worst_instance_mlu", "split": "validation",
        "measured_on": "gate_session"}
HELD_OUT = 0.58


class _Final:
    def __init__(self):
        self.seen = []

    def submit_attempt(self, request, designated=None):
        self.seen.append((designated.label, designated.attempt_id, designated.purpose))
        return {"metrics": {"worst_instance_mlu": HELD_OUT}}

    def close(self):
        pass


class _Broker:
    selected_reference_id = None
    monitor = SimpleNamespace(rules=None)

    def __init__(self, tmp_path):
        self.tmp_path = tmp_path
        self.selected_attempt_id = None
        self.designated = []
        #: What ``EvalBroker.finish_request`` answers: the operator's request to
        #: close this run's research, read off disk and cached there.
        self.finish = None

    def finish_request(self):
        return self.finish

    def best_scored_attempt(self):
        return BEST

    def designate_unselected(self, attempt_id):
        self.designated.append(attempt_id)
        self.selected_attempt_id = attempt_id
        return {"attempt_id": attempt_id, "selected": True, "selected_by": "host_fallback"}

    def selected_payload_path(self):
        return self.tmp_path

    def selected_identity(self):
        return {"path": str(self.tmp_path), "attempt_id": self.selected_attempt_id,
                "kind": "solver", "recorded_sha256": "0" * 64, "provenance": {}}


@pytest.fixture
def final_session(monkeypatch):
    session_object = _Final()
    import multivac_rsi.eval_broker as broker_module
    import multivac_rsi.evaluation_runtime as runtime_module
    monkeypatch.setattr(broker_module.EvalBroker, "open_final",
                        classmethod(lambda cls, *a, **k: session_object))
    monkeypatch.setattr(runtime_module, "evaluation_backend_from_config", lambda target, registry=None: None)
    return session_object


def _setup(tmp_path, overrides=None):
    noted = []
    setup = ConfiguredTaskSetup.__new__(ConfiguredTaskSetup)
    setup.plugin = SimpleNamespace(selection_free=False, final=None, candidate_digest=lambda path: "1" * 64)
    setup.context = None
    setup.registry = None
    setup.final_config = {"candidates": ["selected"]}
    setup.overrides = dict(overrides or {})
    setup.broker = _Broker(tmp_path)
    host = SimpleNamespace(run_dir=tmp_path, resumed=False,
                           trajectory_journal=lambda: SimpleNamespace(
                               append=lambda event, **fields: noted.append((event, fields))))
    package = SimpleNamespace(host=SimpleNamespace(
        run_intent=SimpleNamespace(evaluation={"split": "validation"})))
    return setup, host, package, noted


REPORT = {"ok": False, "stop": "operator_finish", "turns": 11, "completed_attempts": 9,
          "finish_notices": 3}


def test_a_closed_session_that_chose_nothing_hands_over_and_is_measured(tmp_path, final_session):
    setup, host, package, noted = _setup(tmp_path)
    result = setup.finalize(host, package, dict(REPORT))
    assert setup.broker.designated == [BEST["attempt_id"]], "the gate's best, not a new choice"
    assert result["selected_by"] == "host_fallback"
    assert result["fallback"]["trigger"] == "operator_finish"
    events = [event for event, _ in noted]
    assert events[0] == "operator_handover_designated", "its own event, so a reader can tell the five apart"
    assert "task_fixed_final_protocol" in events
    assert final_session.seen, "the fixed final protocol still measures the designated candidate"
    designation = dict(noted[0][1])
    assert designation["trigger"] == "operator_finish" and designation["select"] == "best_scored"
    assert designation["gate_metric"] == BEST["metric"] and designation["gate_split"] == "validation"


def test_a_closed_session_that_did_choose_keeps_its_selection_and_is_measured(tmp_path, final_session):
    """The case this file never had, and the one the smoke ended on.

    Every other test here runs with a broker that selected nothing, which is
    the half of the finish an operator sees when the grace runs out. The other
    half is the Agent answering the request: it calls ``eval.request_final``,
    the broker records the selection, and the session then ends
    ``operator_finish`` -- so its report is ``ok: false``, because a stopped
    session is not ok.

    Measured on `tasr26offsmoke-20261128a` before this test existed: the
    handover ran anyway, the broker refused it ("already the final candidate"),
    finalization came back not-ok, and the stop was rewritten to
    ``task_finalization_failed`` -- so the fixed final protocol never ran and a
    finish that worked exactly as designed reported a failed run with no
    held-out number. The selection is not the thing that was lost; the
    measurement of it is.

    So: nothing is designated, the selection stands, and the final protocol
    still runs. The control arm is the test above it, where the Agent chose
    nothing and the gate's best is still handed over -- the difference between
    them is the selection and nothing else.
    """
    setup, host, package, noted = _setup(tmp_path)
    setup.broker.selected_attempt_id = "att-the-agents-own"
    result = setup.finalize(host, package, dict(REPORT))

    assert setup.broker.designated == [], "the Agent chose; nothing is handed over for it"
    assert result["ok"] is True
    assert result["selected_attempt_id"] == "att-the-agents-own"
    assert "selected_by" not in result and "fallback" not in result
    events = [event for event, _ in noted]
    assert "operator_handover_designated" not in events
    assert "task_fixed_final_protocol" in events, "the held-out measurement the finish exists for"
    assert final_session.seen


def test_an_operator_finish_that_was_measured_is_the_runs_ending_not_a_failure(tmp_path):
    """The fourth ``*_after_selection`` ending, beside ``budget_ended_selected``.

    Without a name for it the run reads ``ok: false, stop: operator_finish``
    while holding a held-out receipt, which is the shape
    ``_deadline_handover_completed`` was written to fix. With one, the operator's
    finish is the run's ending and the session's own stop is kept as
    ``agent_stop``.
    """
    from multivac_rsi.run_config import _finalized_report, _operator_finished_after_selection

    report = dict(REPORT)
    measured = {"ok": True, "selected_attempt_id": "att-the-agents-own"}
    assert _operator_finished_after_selection(report, measured) is True
    outcome = _finalized_report(report, measured)
    assert outcome["ok"] is True
    assert outcome["stop"] == "operator_finished_selected"
    assert outcome["agent_stop"] == "operator_finish"

    # A finish nobody answered keeps the handover's own ending, and a
    # finalization that really failed still says so.
    handed = {"ok": True, "selected_attempt_id": "att-best", "fallback": {"trigger": "operator_finish"}}
    assert _operator_finished_after_selection(report, handed) is False
    assert _finalized_report(report, {"ok": False})["stop"] == "task_finalization_failed"

def test_an_ending_a_selection_does_not_outlive_still_measures_nothing(tmp_path, final_session):
    """The allow-set's control arm, and the reason it is a set and not "any ending".

    The clause this commit generalises could have been generalised all the way:
    a selection stands, whatever ended the session. The review refused that,
    and the reason is the gate. A run a monitor or a policy stopped for
    misconduct, a guard stopped, a crash ended or an operator **hard**-stopped
    is not a run whose candidate may come back with a held-out number -- the
    gate cannot see what it was stopped for, so measuring the candidate anyway
    would reward exactly what it cannot see.

    So an ending outside :data:`configured.SELECTION_OUTLIVES_STOPS` keeps
    today's behaviour: nothing is designated, nothing is measured, and the run
    is not ok even with a selection in hand. ``progress_error`` stands for the
    class here (``event_outcome.STOPS_FAILED``); ``operator_stop`` and
    ``controller_signal`` are in it too, which is why an operator's *stop* and
    an operator's *finish* read differently at this line.
    """
    from multivac_rsi.task_setups.configured import SELECTION_OUTLIVES_STOPS

    for stop in ("progress_error", "operator_stop", "controller_signal", "max_turns"):
        assert stop not in SELECTION_OUTLIVES_STOPS, stop
        setup, host, package, noted = _setup(tmp_path / stop)
        setup.broker.selected_attempt_id = "att-the-agents-own"
        result = setup.finalize(host, package, {**REPORT, "stop": stop})
        assert result["ok"] is False, stop
        assert setup.broker.designated == [], stop
        assert "task_fixed_final_protocol" not in [event for event, _ in noted], stop
        assert result["reason"] == "Agent did not finish and select a completed candidate", stop

def test_a_clock_in_another_field_does_not_measure_an_ending_outside_the_set(tmp_path, final_session):
    """The two clauses that read a clock are subordinate to the allow-set.

    ``session_stop`` and ``loop.stopped`` say *a* clock ran out. They do not say
    the clock is what ended the session, and asked on their own they let an
    ending the set refuses keep the Agent's own selection -- which is the one
    thing the set exists to prevent. The review caught it; both clauses were
    written for one shape, and it is reachable only under the runner's rewrite
    (:data:`configured.CLOCK_REWRITE_STOP`).

    Both shapes here are ones the platform really produces. ``progress_error``
    with the clock in ``session_stop`` is written by ``runner.main`` when the
    gate read for a selection threw; a loop record saying ``wall_deadline``
    travels on the report whatever ended the session, so it can sit under an
    operator's hard stop.

    What this pins is the predicate, because end to end these runs are still
    measured -- by the **pre-existing** session and deadline handover, which
    designates the *gate's best scored* under the triggers the run configures.
    That is the Host choosing, recorded as ``host_fallback``, and it is not what
    this commit changed; the second assertion is there so the difference stays
    visible: the Agent's own selection is not what comes back.
    """
    reachable = ({"stop": "progress_error", "session_stop": "session_time"},
                 {"stop": "operator_stop", "loop": {"stopped": "wall_deadline"}})
    for extra in reachable:
        label = extra["stop"] + ("+session_stop" if "session_stop" in extra else "+loop_deadline")
        setup, host, package, noted = _setup(tmp_path / label.replace("+", "_"))
        setup.broker.selected_attempt_id = "att-the-agents-own"
        report = {**REPORT, **extra}
        assert setup._selection_outlives(report) is False, label
        result = setup.finalize(host, package, report)
        assert result["selected_attempt_id"] != "att-the-agents-own", label
        assert result["selected_by"] == "host_fallback", label


def test_the_clock_clauses_admit_the_rewrite_they_were_written_for(tmp_path, final_session):
    """And the arm they exist for, so narrowing them did not empty them.

    ``selection_missing`` is the stop the runner leaves behind when it moves the
    session's own ending into ``session_stop``; the loop's wall deadline arrives
    on that same shape (``tests/test_loop_deadline_session_reserve.py``). Here
    the gate holds a selection the runner's own read missed, and the ending is
    the clock's -- so it is measured, and nothing is designated for the Agent.
    """
    for extra in ({"session_stop": "session_time"},
                  {"session_stop": "session_time", "loop": {"stopped": "wall_deadline"}}):
        label = "clock" if len(extra) == 1 else "clock-and-deadline"
        setup, host, package, noted = _setup(tmp_path / label)
        setup.broker.selected_attempt_id = "att-the-agents-own"
        result = setup.finalize(host, package,
                                {**REPORT, "stop": "selection_missing", **extra})
        assert result["ok"] is True, label
        assert result["selected_attempt_id"] == "att-the-agents-own", label
        assert setup.broker.designated == [], label
        assert "task_fixed_final_protocol" in [event for event, _ in noted], label


def test_the_operator_trigger_wins_over_the_session_clock(tmp_path, final_session):
    """A grace that ran out and a session clock that also did: the person wins.

    The request is why the session is ending; the clock usually has not come
    anywhere near, and when it has, naming the clock would hide who ended it.
    """
    setup, host, package, noted = _setup(tmp_path)
    result = setup.finalize(host, package, {**REPORT, "session_stop": "session_time"})
    assert result["fallback"]["trigger"] == "operator_finish"
    assert [event for event, _ in noted][0] == "operator_handover_designated"
    assert "session_handover_designated" not in [event for event, _ in noted]


def test_a_run_that_turned_the_trigger_off_designates_nothing(tmp_path, final_session):
    """``handover_triggers: []`` turns this off like every other trigger.

    The reason it then reports is the generic one, because the branch that
    words an ending is the same branch that hands over -- which is exactly how
    ``session_time`` behaves with its trigger off. Pinned here so a later
    reading of that shape knows it was looked at: an ending nobody hands over
    is not named after the thing that caused it.
    """
    setup, host, package, noted = _setup(tmp_path, overrides={"handover_triggers": []})
    result = setup.finalize(host, package, dict(REPORT))
    assert setup.broker.designated == [] and result["ok"] is False
    assert result["reason"] == "Agent did not finish and select a completed candidate"
    assert result.get("trigger") is None, "nothing was handed over, so no trigger is claimed"
    assert [event for event, _ in noted] == [], "and nothing was journalled as designated"


def test_the_configuration_accepts_the_new_trigger_by_name(tmp_path):
    configured._check_finalization({"handover_triggers": ["operator_finish"]})
    assert "operator_finish" in configured.HANDOVER_TRIGGERS
    with pytest.raises(ValueError, match="handover_triggers must be a list"):
        configured._check_finalization({"handover_triggers": ["operator_stop"]})


# ------------------------------------------------- a stop that discards a finish

#: The repository, for the two clauses that read a console's source as text.
ROOT = Path(__file__).resolve().parents[1]


def test_a_stop_names_the_finish_it_discards(tmp_path, monkeypatch):
    """The two outside endings do not know about each other, so the stop says so.

    A finish is the one that keeps the result; a stop signals the controller and
    ``run_config`` skips finalization entirely. An operator who sends a finish,
    waits, sees nothing move and then sends a stop is back at the gap the finish
    exists to close -- and nothing in the platform told them. A warning, not a
    refusal: a wedged run has to stay stoppable, and only the operator knows
    which of the two they meant.
    """
    root = tmp_path / "runs" / "r1"
    base = root / "children" / "l001-aaa" / "run"
    for directory in (root, base):
        (directory / "control").mkdir(parents=True)
    site = {"runs_root": str(tmp_path / "runs")}
    monkeypatch.setattr(run_control, "controller",
                        lambda site, run_id: {"recorded": True, "alive": True, "pid": 1})
    monkeypatch.setattr(run_control.os, "kill", lambda pid, signal_number: None)
    monkeypatch.setattr(run_control, "record_stop",
                        lambda *args, **kwargs: tmp_path / "stop_request.json")

    # Before any finish: the note is the one a stop has always carried.
    plain = run_control.stop(site, "r1", via="test")
    assert "abandoned_finish_requests" not in plain, (
        "a stop with no finish pending must say exactly what it said before")
    assert run_control.FINISH_ABANDONED_NOTE not in plain["note"]

    run_control.finish(site, "r1", via="test", by="tester")
    warned = run_control.stop(site, "r1", via="test")
    assert warned["signalled"] is True, "the stop still happens: this is a warning"
    assert [Path(path).parent.parent.name for path in warned["abandoned_finish_requests"]] == [
        "r1", "run"], "every level that holds a request is named, not just the one asked"
    assert run_control.FINISH_ABANDONED_NOTE in warned["note"]
    assert "held-out" in warned["note"], "the note says what is lost, not that something is"


def test_a_stop_warns_even_when_the_controller_is_already_gone(tmp_path, monkeypatch):
    """The early return is the case this is most likely to matter in.

    A finish needs no controller -- the gate reads the file on resume -- so a
    run whose controller has exited can still have an open request, and a stop
    sent at that moment is the one that throws the ending away for good.
    """
    root = tmp_path / "runs" / "r1"
    (root / "control").mkdir(parents=True)
    site = {"runs_root": str(tmp_path / "runs")}
    monkeypatch.setattr(run_control, "controller",
                        lambda site, run_id: {"recorded": True, "alive": True, "pid": 1})
    run_control.finish(site, "r1", via="test")
    monkeypatch.setattr(run_control, "controller",
                        lambda site, run_id: {"recorded": True, "alive": False, "pid": 1})
    answer = run_control.stop(site, "r1", via="test")
    assert answer["signalled"] is False and "already gone" in answer["note"]
    assert run_control.FINISH_ABANDONED_NOTE in answer["note"]
    assert len(answer["abandoned_finish_requests"]) == 1


def test_assembling_the_warning_can_never_be_why_a_stop_fails(tmp_path, monkeypatch):
    """A stop is the emergency path: no read it makes may raise."""
    root = tmp_path / "runs" / "r1"
    (root / "control").mkdir(parents=True)
    site = {"runs_root": str(tmp_path / "runs")}

    def explode(run_dir):
        raise RuntimeError("the child walk hit a vanishing directory")

    monkeypatch.setattr("multivac_rsi.child_runs.child_runs", explode)
    assert run_control.abandoned_finish(site, "r1") == [], (
        "with the child walk broken the warning is empty, and the stop goes on")
    # Written straight in, because a finish of its own would need the walk this
    # test has broken: what is under test is the read, not the write.
    ask_to_finish(root)
    assert run_control.abandoned_finish(site, "r1") == [
        str(root / FINISH_REQUEST)], "the named run is still read without the walk"
    assert run_control.abandoned_finish({}, "r1") == [], "no site, no warning, no exception"
    assert run_control.abandoned_finish(site, "not a run id") == []


# ------------------------------------------------- an operator can ask for it


def test_both_consoles_offer_the_finish_beside_the_stop():
    """A platform action no console exposes is not an operator action.

    The gap this checks for is the one the feature shipped with: ``finish`` and
    ``record_finish`` existed, were tested, and could be reached only from a
    Python prompt, while every operator path -- the terminal console's key and
    the web console's route -- offered the stop that throws the result away.
    Both sides are read as text here because what is being pinned is the
    *surface*: that an operator is offered the choice at all.
    """
    runs = (ROOT / "src/multivac_rsi/runs.py").read_text(encoding="utf-8")
    assert "def finish_run(" in runs, "the terminal console has no finish action"
    assert 'elif key == ord("X")' in runs and "self.finish_run(" in runs, (
        "the finish action is not bound to a key, so nothing reaches it")
    assert '"X finish"' in runs, "the footer does not offer it, so nobody knows it is there"

    web = (ROOT / "src/multivac_rsi/runs_web.py").read_text(encoding="utf-8")
    assert '"/api/finish"' in web, "the web console has no finish route"
    assert web.count('"/api/finish"') >= 2, (
        "the route must appear in the rights gate as well as the dispatch: a finish ends the "
        "work a launch started, so a console without launch rights may not do it")
    assert 'route == "/api/finish"' in web and "finish(site, name" in web

    exported = run_control.__all__
    for name in ("finish", "record_finish", "abandoned_finish", "FINISH_GRACE_S"):
        assert name in exported, "%s is public and not exported" % name



#: What EvalBroker.finish_request answers once a request has been read.
#: Named for the answer and not the file, because FINISH_REQUEST in this
#: module is already the path a request is written to.
A_READ_REQUEST = {"at": 1795829824.0, "by": "a person", "via": "command line", "grace_s": 3600.0}


def test_a_selection_made_in_answer_to_a_finish_is_measured(tmp_path, final_session):
    """Row A of the enumeration, and the shape the second real run took.

    Measured on `tasr26offsmoke-20261128c` (959b0e5d, which carried the fix
    keyed on the operator_finish stop): the Agent answered the finish **six
    seconds** after it arrived, so the session ended ``stop_reason: "selected"``
    and never carried ``operator_finish`` at all. ``ok`` was false for one
    reason -- ``runner.main`` compares completed attempts against the
    configured ``min_attempts``, and the gate had already stood that floor down
    for this very request (``eval_broker``: ``floor_stood_down:
    "operator_finish"``) -- so finalization matched no allow-set member, ran the
    handover, and the broker refused it because the Agent's attempt was already
    the final candidate. Selection yes, held-out no.

    What the two shapes share is the request, not the stop name. So the clause
    reads the request, from the same file the gate read when it stood the floor
    down.
    """
    setup, host, package, noted = _setup(tmp_path)
    setup.broker.selected_attempt_id = "att-the-agents-own"
    setup.broker.finish = dict(A_READ_REQUEST)
    report = {**REPORT, "stop": "selected"}
    assert setup._selection_outlives(report) is True

    result = setup.finalize(host, package, report)
    assert result["ok"] is True
    assert result["selected_attempt_id"] == "att-the-agents-own"
    assert setup.broker.designated == [], "the Agent chose; nothing is handed over for it"
    assert "selected_by" not in result and "fallback" not in result
    events = [event for event, _ in noted]
    assert "task_fixed_final_protocol" in events, "the held-out measurement the finish exists for"
    assert "operator_handover_designated" not in events
    assert final_session.seen
    # The run report needs to know this measurement happened under an answered
    # finish, and it is not in ``report["stop"]`` to be read: finalization is
    # the only party that read the request, so it says so.
    assert result["operator_finish_answered"] is True


def test_the_same_ending_without_a_finish_request_still_measures_nothing(tmp_path, final_session):
    """The clause's own control arm: the request is what carries it, not the stop.

    Nearly unreachable in a real run -- without the floor standing down the gate
    refuses ``request_final``, so there would be no selection to stand -- which
    is why this arm pins the clause rather than a run: a selection that appeared
    under ``selected`` with the floor unmet and **nobody** having asked to
    finish is not a run whose candidate may come back measured.
    """
    setup, host, package, noted = _setup(tmp_path)
    setup.broker.selected_attempt_id = "att-the-agents-own"
    report = {**REPORT, "stop": "selected"}
    assert setup.broker.finish_request() is None
    assert setup._selection_outlives(report) is False

    result = setup.finalize(host, package, report)
    assert result["ok"] is False
    assert setup.broker.designated == []
    assert result["reason"] == "Agent did not finish and select a completed candidate"


def test_a_finish_request_does_not_rescue_an_ending_the_set_refuses(tmp_path, final_session):
    """The review's must-narrow: the request alone whitewashes nothing.

    Written as ``stop == "selected" and a request``, not as "a request and a
    selection". A run a guard, a monitor or a policy stopped for misconduct, a
    crash ended, or an operator **hard**-stopped can hold a finish request from
    earlier in its life -- and the request must not turn any of those into a
    measured ending. The gate cannot see what it was stopped for, so measuring
    its candidate anyway would reward exactly what it cannot see.
    """
    for stop in ("progress_error", "operator_stop", "controller_signal", "max_turns"):
        setup, host, package, noted = _setup(tmp_path / stop)
        setup.broker.selected_attempt_id = "att-the-agents-own"
        setup.broker.finish = dict(A_READ_REQUEST)
        report = {**REPORT, "stop": stop}
        assert setup._selection_outlives(report) is False, stop
        result = setup.finalize(host, package, report)
        assert result["ok"] is False, stop
        assert setup.broker.designated == [], stop
        assert "task_fixed_final_protocol" not in [event for event, _ in noted], stop


def test_the_late_answer_is_still_carried_by_its_name_and_not_by_the_request(tmp_path):
    """Row B does not start depending on the request: the name still carries it.

    ``operator_finish`` is in the allow-set, so a run that ended that way is
    measured whether or not finalization can read the request -- which matters
    because a broker that has no state file reads nothing (a final protocol's
    broker is one).
    """
    setup, host, package, noted = _setup(tmp_path)
    setup.broker.selected_attempt_id = "att-the-agents-own"
    assert setup.broker.finish_request() is None
    assert setup._selection_outlives(dict(REPORT)) is True, "by name, with no request to read"


def test_an_ending_above_the_attempt_floor_never_reaches_the_clause(tmp_path, final_session):
    """Row F: ``ok`` is true there, so the branch this fix lives in is skipped.

    Pinned because the enumeration says F is already right: the attempt ceiling
    ends a session with the floor met, ``runner.main`` calls it ok, and a
    selection that stands needs no clause at all. If that ever changes, this
    says so here rather than in a run.
    """
    setup, host, package, noted = _setup(tmp_path)
    setup.broker.selected_attempt_id = "att-the-agents-own"
    result = setup.finalize(host, package, {**REPORT, "stop": "attempts", "ok": True})
    assert result["ok"] is True
    assert result["selected_attempt_id"] == "att-the-agents-own"
    assert setup.broker.designated == []


def test_the_answered_finish_is_the_runs_ending_under_the_selected_stop_too(tmp_path):
    """Row A at the report level, measured on `tasr26offsmoke-20261128d`.

    The handover clause got the held-out number -- that run recorded
    ``task_finalization{ok: true, selected_attempt_id: att-44278ce509}`` with
    metrics for both arms on the final target -- and the run still read
    ``ok: false, stop: "selected"``, because ``_operator_finished_after_selection``
    asks for the finish **by name** here as well. One run, two places keyed on
    the same name; this is the second one.

    The ending it lands on is the one row B already uses,
    ``operator_finished_selected``: the two shapes differ in what the session
    called its stop, not in what happened, so they report as one ending with
    the session's own stop kept as ``agent_stop``.
    """
    from multivac_rsi.run_config import _finalized_report, _operator_finished_after_selection

    report = {**REPORT, "stop": "selected", "ok": False}
    measured = {"ok": True, "selected_attempt_id": "att-the-agents-own",
                "operator_finish_answered": True}
    assert _operator_finished_after_selection(report, measured) is True
    outcome = _finalized_report(report, measured)
    assert outcome["ok"] is True
    assert outcome["stop"] == "operator_finished_selected"
    assert outcome["agent_stop"] == "selected"


def test_a_selection_without_an_answered_finish_is_not_that_ending(tmp_path):
    """The report-level control arms, one per way this could be let in too far.

    A session that ended ``selected`` with its floor met is an ordinary
    finished run and keeps its own verdict; and a finish **nobody** answered
    keeps the handover's ending, which is what ``selected_by: host_fallback``
    is for. Neither may borrow ``operator_finished_selected``.
    """
    from multivac_rsi.run_config import _operator_finished_after_selection

    report = {**REPORT, "stop": "selected", "ok": False}
    assert _operator_finished_after_selection(
        report, {"ok": True, "selected_attempt_id": "att-x"}) is False
    assert _operator_finished_after_selection(
        report, {"ok": True, "selected_attempt_id": "att-best",
                 "operator_finish_answered": True,
                 "fallback": {"trigger": "operator_finish"}}) is False
    assert _operator_finished_after_selection(
        report, {"ok": False, "selected_attempt_id": "att-x",
                 "operator_finish_answered": True}) is False


def test_a_broker_that_raises_on_the_request_is_not_read_as_no_request(tmp_path, final_session):
    """An unexpected error from the request read surfaces; it is not "no request".

    ``EvalBroker.finish_request`` already answers None for the failures it
    expects -- a missing or unparsable file (``OSError``/``ValueError``) -- and
    caches a request once seen, so in the promptly-answered shape finalization
    does not read the disk again at all. What is left to raise is something
    nobody planned for, and swallowing it here would quietly turn a measurable
    ending into an unmeasured one: the held-out number lost and nothing saying
    why. So it propagates.
    """
    setup, host, package, noted = _setup(tmp_path)
    setup.broker.selected_attempt_id = "att-the-agents-own"

    def broken():
        raise RuntimeError("the request read failed in a way nobody planned for")

    setup.broker.finish_request = broken
    with pytest.raises(RuntimeError, match="nobody planned for"):
        setup.finalize(host, package, {**REPORT, "stop": "selected"})


def test_a_finish_request_under_a_met_floor_only_renames_the_ending(tmp_path, final_session):
    """Floor met, the Agent selected on its own, and a request was on disk.

    Deliberate, and written down so nobody reads it as a leak: finalization marks
    this ``operator_finish_answered`` -- the session ended ``selected`` and the
    broker holds a request -- so the run's ending is ``operator_finished_selected``,
    the same name the late-answered shape (row B) gets. The verdict does not
    move: ``ok`` was already true, because the floor was met. Only the name of
    the ending changes, and the name it changes to is true: an operator did
    close this run's research, and the Agent's selection is what was measured.
    """
    from multivac_rsi.run_config import _finalized_report

    setup, host, package, noted = _setup(tmp_path)
    setup.broker.selected_attempt_id = "att-the-agents-own"
    setup.broker.finish = dict(A_READ_REQUEST)
    report = {**REPORT, "stop": "selected", "ok": True}
    result = setup.finalize(host, package, report)
    assert result["ok"] is True
    assert result["operator_finish_answered"] is True

    outcome = _finalized_report(report, result)
    assert outcome["ok"] is True, "the verdict was already true and stays true"
    assert outcome["stop"] == "operator_finished_selected"
    assert outcome["agent_stop"] == "selected"
