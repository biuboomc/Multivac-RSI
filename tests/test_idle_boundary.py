"""A base Agent that stops submitting wakes the layer above, and in the end stops.

tasr26-layer3-formal-20261128b, base run l001-150e7e: ten attempts by 21:43:32Z,
then at least 1432 turns over 9.7 h in which the Agent read ``eval status``,
found that no operator had asked to finish, and wrote itself the same next
prompt ("the solver is at a measured plateau ... no attempt was submitted in
rounds 11-1442"). Its link to the layer above held only when an attempt
finished, so neither layer above it was woken once in those hours.

These tests drive the base run's link the way that run drove it: one
``layer.turn_end`` per Agent turn, the broker's real ``iteration_status`` shape,
the default idle bound of a no-target ``score`` policy (5 turns, 1800 s, 2
reports), and a wall clock that moves ~400 s per turn.
"""
from __future__ import annotations

import json
import time as _real_time
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.iteration_stop import IterationStop
from multivac_rsi.layer_link import AgentProfile, BaseLayerAction, LayerLink

NO_TARGET = {"mode": "score", "threshold": "none", "min_attempts": 1}
#: The rev 5 behaviour these tests pin is the opt-in ``end`` since rev 6 (the
#: default escalates and never ends: tests/test_idle_escalate.py).
NO_TARGET_END = {**NO_TARGET, "idle": {"turns": 5, "seconds": 1800, "boundaries": 2, "on_exhausted": "end"}}


class _Journal:
    def __init__(self):
        self.events = []

    def append(self, event, **fields):
        self.events.append((event, fields))


class _StatusBroker:
    """``EvalBroker.iteration_status`` as the formal run's base broker answered it."""

    def __init__(self, completed=10, stop=NO_TARGET_END):
        self.completed, self.submitted, self.refused, self.running, self.failed = completed, completed, 0, 0, 0
        self.finish = None
        self.selected = None
        self.iteration_stop = IterationStop.from_mapping(stop)

    def iteration_status(self):
        return {"completed_attempts": self.completed, "feedback_read": True,
                "submissions": {"submitted": self.submitted, "completed": self.completed,
                                "running": self.running, "failed": self.failed,
                                "refused": self.refused, "unaccounted": 0},
                "selected_attempt_id": self.selected, "iteration_stop": self.iteration_stop.to_dict(),
                "target_attempt_id": None, "finish_requested": self.finish is not None,
                "finish_deadline_at": None,
                # As EvalBroker lists them: every evaluation it started, the
                # finished ones included (tests/test_idle_real_broker.py).
                "evaluations": [{"attempt_id": "att-%d" % n, "status": "completed", "terminal": True}
                                for n in range(self.completed)]
                               + [{"attempt_id": "att-run", "status": "running", "terminal": False}] * self.running}

    def finish_request(self):
        return self.finish


class _Host:
    def __init__(self, root: Path, broker, training=None):
        self.run_dir = root / "run"
        self.workspace = root / "workspace"
        (self.run_dir / "control").mkdir(parents=True, exist_ok=True)
        self.workspace.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "rsi_mount.json").write_text(json.dumps({"agent_root": str(self.workspace)}))
        self.journal = _Journal()
        self.broker = broker
        self._training = training

    def trajectory_journal(self):
        return self.journal

    def evaluation_session(self):
        return self.broker

    def training_action(self):
        return self._training

    def inference_action(self):
        return None


def _harness(root: Path, text="# Agent\nwork carefully\n") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "AGENTS.md").write_text(text)
    return root


STATED = ("Round 1443 of the T-Adaptive Segment Routing run (harness v005). Designated best remains attempt 3. "
          "No attempt was submitted in rounds 11-1442; the solver is at a measured plateau. Exact next step: "
          "check 'multivac-rsi eval status'")


class _Clock:
    """The idle count's wall clock only: the layer threads keep the real one."""

    def __init__(self, monkeypatch):
        import multivac_rsi.idle_boundary as idle_boundary
        self.now = 1_795_900_000.0
        monkeypatch.setattr(idle_boundary, "time", SimpleNamespace(time=lambda: self.now))


def _base(tmp_path, monkeypatch, *, broker=None, training=None):
    """A base run whose round 10 the layer above has already released."""
    clock = _Clock(monkeypatch)
    broker = broker or _StatusBroker()
    host = _Host(tmp_path / "L0", broker, training)
    link = LayerLink(host, AgentProfile(host, "dsh", _harness(tmp_path / "h0")), index=0)
    action = BaseLayerAction(link, host)
    if broker.completed:
        assert action.call("turn_end", {}) == {"hold": True, "round": broker.completed, "kind": "round", "seq": 1}
        link.release(broker.completed, None)
    return clock, broker, host, link, action


def _idle_turns(action, clock, count, seconds=400.0):
    """``count`` Agent turns that change nothing, each ``seconds`` long; the replies."""
    replies = []
    for _ in range(count):
        clock.now += seconds
        replies.append(action.call("turn_end", {"stated": STATED}))
    return replies


# --------------------------------------------------------------- the base run
def test_a_base_agent_that_stops_submitting_wakes_the_layer_above(tmp_path, monkeypatch):
    clock, _broker, host, link, action = _base(tmp_path, monkeypatch)
    replies = _idle_turns(action, clock, 5)
    assert replies[:4] == [{"hold": False}] * 4, "five turns and 1800 s, both"
    assert replies[4]["hold"] is True and replies[4]["kind"] == "idle"
    boundary = link.status()["boundary"]
    assert boundary["kind"] == "idle" and boundary["state"] == "held"
    assert boundary["round"] == 10, "round still means attempts finished"
    assert boundary["seq"] == replies[4]["seq"] > 1, "its own number, after round 10's"
    facts = boundary["idle"]
    assert facts["idle_turns"] == 5 and facts["idle_seconds"] >= 1800
    assert facts["reports"] == 1 and facts["reports_allowed"] == 2
    assert boundary["agent_stated_reason"].startswith("Round 1443"), "the Agent's own words, carried up"
    held = [fields for event, fields in host.journal.events if event == "layer_boundary_held"]
    assert held[-1]["kind"] == "idle"


def test_the_formal_runs_9_7_hours_would_have_ended_in_three_windows(tmp_path, monkeypatch):
    """Two reports, then plateau -- each window after a release by the layer above."""
    clock, _broker, host, link, action = _base(tmp_path, monkeypatch)
    first = _idle_turns(action, clock, 5)[-1]
    new = _harness(tmp_path / "h1", "# try a larger neighbourhood")
    link.apply_harness(str(new), "v006", "widen the search")
    link.release(10, None, seq=first["seq"])
    resumed = action.call("resume", {"round": 10, "seq": first["seq"], "timeout": 1})
    assert resumed["released"] is True
    assert "plateau" in resumed["notice"] and "larger neighbourhood" in resumed["notice"]
    second = _idle_turns(action, clock, 5)[-1]
    assert second.get("kind") == "idle", "a hand-down restarts the count but clears no report"
    assert link.status()["boundary"]["idle"]["reports"] == 2
    link.release(10, None, seq=second["seq"])
    ended = _idle_turns(action, clock, 5)[-1]
    assert ended["hold"] is False and ended["end"] == "plateau"
    assert ended["idle"]["reports"] == 2
    assert "idle_plateau" in [event for event, _ in host.journal.events]


def test_a_submit_after_a_report_clears_the_reports(tmp_path, monkeypatch):
    clock, broker, _host, link, action = _base(tmp_path, monkeypatch)
    first = _idle_turns(action, clock, 5)[-1]
    link.release(10, None, seq=first["seq"])
    broker.submitted, broker.running = 11, 1
    _idle_turns(action, clock, 1)
    broker.completed, broker.running = 11, 0
    assert action.call("turn_end", {}) == {"hold": True, "round": 11, "kind": "round", "seq": 3}, "a finished round is still a round"
    link.release(11, None)
    again = _idle_turns(action, clock, 5)[-1]
    assert again["kind"] == "idle" and link.status()["boundary"]["idle"]["reports"] == 1


def test_nothing_is_idle_while_an_evaluation_runs_and_the_window_after_it_does_fire(tmp_path, monkeypatch):
    """A 2.3 h pKa attempt is work; the Agent polling it is waiting on it."""
    clock, broker, _host, link, action = _base(tmp_path, monkeypatch)
    broker.submitted, broker.running = 11, 1
    assert _idle_turns(action, clock, 21) == [{"hold": False}] * 21, "8400 s of polling a running evaluation"
    broker.completed, broker.running = 11, 0
    assert action.call("turn_end", {})["round"] == 11
    link.release(11, None)
    assert _idle_turns(action, clock, 5)[-1]["kind"] == "idle", "a rule that never fires would pass the first half"


def test_nothing_is_idle_while_one_of_the_agents_own_jobs_runs(tmp_path, monkeypatch):
    """A weights arm trains for hours between submits (the review's condition A)."""
    training = SimpleNamespace(counts={"active": 1, "finished": 0})
    training.activity = lambda: dict(training.counts)
    clock, _broker, _host, _link, action = _base(tmp_path, monkeypatch, training=training)
    assert _idle_turns(action, clock, 21) == [{"hold": False}] * 21
    training.counts = {"active": 0, "finished": 1}
    assert _idle_turns(action, clock, 5)[-1]["hold"] is False, "the job finishing was progress"
    assert _idle_turns(action, clock, 1)[-1].get("kind") == "idle", "a whole new window after it"


def test_nothing_is_idle_before_the_first_accepted_submit(tmp_path, monkeypatch):
    """smoke k explored for 85 min before its first submit; its own clock bounds that."""
    clock, _broker, _host, _link, action = _base(tmp_path, monkeypatch, broker=_StatusBroker(completed=0))
    assert _idle_turns(action, clock, 30) == [{"hold": False}] * 30


def test_a_refused_submit_is_not_progress(tmp_path, monkeypatch):
    """att-ba91359e08 was refused as an identical payload at 20:26Z; that did not move the run."""
    clock, broker, _host, link, action = _base(tmp_path, monkeypatch)
    first = _idle_turns(action, clock, 5)[-1]
    link.release(10, None, seq=first["seq"])
    broker.submitted, broker.refused = 11, 1
    second = _idle_turns(action, clock, 5)[-1]
    assert second["kind"] == "idle"
    facts = link.status()["boundary"]["idle"]
    assert facts["reports"] == 2 and facts["refused_submits"] == 1


def test_an_operator_finish_releases_a_held_idle_boundary_and_the_late_release_is_benign(tmp_path, monkeypatch):
    clock, broker, _host, link, action = _base(tmp_path, monkeypatch)
    held = _idle_turns(action, clock, 5)[-1]
    broker.finish = {"reason": "operator_finish"}
    resumed = action.call("resume", {"round": 10, "seq": held["seq"], "timeout": 1})
    assert resumed["released"] is True
    assert link.release(10, None, seq=held["seq"]) == {"released": 10, "seq": held["seq"],
                                                       "already": "operator_finish"}


def test_a_release_before_the_finish_needs_nothing_from_the_finish(tmp_path, monkeypatch):
    clock, broker, _host, link, action = _base(tmp_path, monkeypatch)
    held = _idle_turns(action, clock, 5)[-1]
    link.release(10, "go on", seq=held["seq"])
    broker.finish = {"reason": "operator_finish"}
    resumed = action.call("resume", {"round": 10, "seq": held["seq"], "timeout": 1})
    assert resumed["released"] is True and "go on" in resumed["notice"]
    assert link.status()["boundary"].get("released_by") is None


def test_a_revived_base_run_carries_its_reports_and_numbering_on(tmp_path, monkeypatch):
    clock, broker, host, link, action = _base(tmp_path, monkeypatch)
    first = _idle_turns(action, clock, 5)[-1]
    link.release(10, None, seq=first["seq"])
    # The run is revived: a new link and action over the same run directory.
    revived_link = LayerLink(host, AgentProfile(host, "dsh", _harness(tmp_path / "h0")), index=0)
    revived_link.released_round = 10
    revived = BaseLayerAction(revived_link, host)
    # The window restarts at the first turn the revived run sees, so it takes one turn more.
    second = _idle_turns(revived, clock, 6)[-1]
    assert second["kind"] == "idle" and second["seq"] > first["seq"]
    assert revived_link.status()["boundary"]["idle"]["reports"] == 2, "not the bound over again"
    assert "idle_state_restored" in [event for event, _ in host.journal.events]


def test_downtime_before_a_revive_is_not_idle_time(tmp_path, monkeypatch):
    """Review of ce247f2e: the window restarts at a revive; the reports already made stand."""
    clock, broker, host, link, action = _base(tmp_path, monkeypatch)
    first = _idle_turns(action, clock, 5)[-1]
    link.release(10, None, seq=first["seq"])
    _idle_turns(action, clock, 4)
    clock.now += 3 * 3600  # the controller was down for three hours
    revived_link = LayerLink(host, AgentProfile(host, "dsh", _harness(tmp_path / "h0")), index=0)
    revived_link.released_round = 10
    revived = BaseLayerAction(revived_link, host)
    assert _idle_turns(revived, clock, 1) == [{"hold": False}], "three hours of no controller is not 1800 s idle"
    assert _idle_turns(revived, clock, 5)[-1]["kind"] == "idle"
    assert revived_link.status()["boundary"]["idle"]["reports"] == 2


def test_a_policy_with_its_own_end_gets_no_idle_rule_unless_it_names_one(tmp_path, monkeypatch):
    broker = _StatusBroker(stop={"mode": "attempts", "max_attempts": 30, "min_attempts": 1})
    clock, _broker, _host, _link, action = _base(tmp_path, monkeypatch, broker=broker)
    assert _idle_turns(action, clock, 30) == [{"hold": False}] * 30


# ---------------------------------------------------------- the layer above
def test_the_layer_above_is_woken_with_the_idle_facts_and_releases_by_number(tmp_path, monkeypatch):
    from test_layers import _declare, _Service
    from multivac_rsi.layer_link import LayerAction
    from multivac_rsi.loop_operations.layer import LayerCoordinator

    clock = _Clock(monkeypatch)
    broker = _StatusBroker(completed=0)
    broker.submitted = 0
    base = _Host(tmp_path / "L0", broker)
    base.layer_link = LayerLink(base, AgentProfile(base, "dsh", _harness(tmp_path / "bh")), index=0)
    host = SimpleNamespace()
    from test_layers import _Host as _UpperHost
    host = _UpperHost(tmp_path / "L1")
    coordinator = LayerCoordinator(
        host, structure=_declare(1, {"activation": {"plugin": "never"},
                                     "max_turns_per_activation": 40, "activation_timeout_s": 30}),
        index=1, service=_Service(base, lambda: False), lower_harness=tmp_path / "bh",
        workspace=host.workspace, profile=AgentProfile(host, "dsh", None), link=None,
        poll_s=0.02, final_review=False)
    upper = LayerAction(coordinator)
    coordinator.start()
    try:
        lower = BaseLayerAction(base.layer_link, base)
        broker.completed = broker.submitted = 1
        lower.call("turn_end", {})
        assert lower.call("resume", {"round": 1, "timeout": 5})["released"] is True
        held = _idle_turns(lower, clock, 5)[-1]
        assert held["kind"] == "idle"
        state = upper.call("await", {"timeout": 5})
        assert state["state"] == "activation", "woken, though its activation policy is never"
        brief = coordinator.current["brief"]
        assert "stopped trying" in brief and "idle report 1" in brief and "ends as 'plateau'" in brief
        assert "its own words, not a platform finding" in brief and "Round 1443" in brief
        coordinator.pass_("the lower Agent should keep exploring; nothing to change")
        resumed = lower.call("resume", {"round": 1, "seq": held["seq"], "timeout": 5})
        assert resumed["released"] is True
        events = [event for event, _ in host.journal.events]
        assert "layer_idle_boundary" in events and "layer_activation_forced_by_idle" in events
        # The coordinator's thread records the boundary handled just after it releases it.
        deadline = _real_time.monotonic() + 5
        while coordinator.handled_seq != held["seq"] and _real_time.monotonic() < deadline:
            _real_time.sleep(0.01)
        assert coordinator.handled_seq == held["seq"] and coordinator.handled_round == 1
    finally:
        coordinator.close()


# ------------------------------------------------------------------ the runner
def test_the_runner_ends_the_session_when_the_bound_is_spent_and_sends_its_words_up(tmp_path):
    from multivac_rsi.runner.own_loop import run_owned_session
    from test_layers import _Harness

    seen = []

    def hold(stated=None):
        seen.append(stated)
        return {"stop": "plateau", "idle": {"reports": 2}} if len(seen) == 2 else None

    harness = _Harness(tmp_path, [{"prompt": "check eval status"}] * 3)
    report = run_owned_session(harness, prompt="start", workdir=tmp_path, stop=IterationStop.from_mapping(NO_TARGET),
                               progress_reader=lambda: {"completed_attempts": 10}, layer_hold=hold, max_turns=5)
    assert report["stop"] == "plateau" and report["idle"] == {"reports": 2}
    assert seen == ["check eval status", "check eval status"]


def test_a_session_with_no_layer_above_is_told_once_per_report_and_then_ends(tmp_path, monkeypatch):
    from multivac_rsi.runner.own_loop import IDLE_NOTICE, run_owned_session
    from test_layers import _Harness

    now = [1_795_900_000.0]

    def clock():
        return now[0]

    class Turns(_Harness):
        def run_turn(self, prompt, session_id=None):
            now[0] += 400
            return super().run_turn(prompt, session_id)

    status = {"completed_attempts": 10, "submissions": {"submitted": 10, "completed": 10, "running": 0,
                                                        "failed": 0, "refused": 0}, "evaluations": []}
    harness = Turns(tmp_path, [{"prompt": "check eval status"}] * 40)
    stop = IterationStop.from_mapping({**NO_TARGET, "idle": {"turns": 2, "seconds": 600, "boundaries": 1,
                                                             "on_exhausted": "end"}})
    report = run_owned_session(harness, prompt="start", workdir=tmp_path, stop=stop,
                               progress_reader=lambda: dict(status), wall_clock=clock, max_turns=40)
    assert report["stop"] == "plateau"
    notices = [p for p in harness.prompts if p.startswith(IDLE_NOTICE.split("{")[0])]
    assert len(notices) == 1, "one notice for the one report allowed"


# ------------------------------------------------------------- the stop policy
def test_only_a_no_target_score_policy_gets_the_default_bound():
    from multivac_rsi.iteration_stop import DEFAULT_IDLE, IdleBound
    assert IterationStop.from_mapping(NO_TARGET).idle_bound() == DEFAULT_IDLE == IdleBound(5, 1800, 2)
    assert IterationStop.from_mapping({"mode": "score", "threshold": 0.5}).idle_bound() is None
    assert IterationStop.from_mapping({"mode": "attempts", "max_attempts": 3}).idle_bound() is None
    named = IterationStop.from_mapping({"mode": "attempts", "max_attempts": 3,
                                        "idle": {"turns": 3, "seconds": 600, "boundaries": 1}})
    assert named.idle_bound() == IdleBound(3, 600, 1)
    assert named.to_dict()["idle"] == {"turns": 3, "seconds": 600, "boundaries": 1, "on_exhausted": "escalate"}
    assert "idle" not in IterationStop.from_mapping(NO_TARGET).to_dict(), "no record made before it changes"
    with pytest.raises(ValueError, match="does not read idle"):
        IterationStop.from_mapping({"mode": "agent_decides", "idle": {"turns": 3}})
    with pytest.raises(ValueError, match="positive integer"):
        IterationStop.from_mapping({**NO_TARGET, "idle": {"turns": 0}})
    with pytest.raises(ValueError, match="reads turns, seconds, boundaries and on_exhausted"):
        IterationStop.from_mapping({**NO_TARGET, "idle": {"minutes": 5}})


def test_the_no_target_text_no_longer_tells_the_agent_to_wait():
    text = IterationStop.from_mapping(NO_TARGET).target_text()
    assert "waiting for an operator is not an end state" in text and "does not end because you stopped" in text
    assert "the operator finishes this run" not in text
    assert "plateau" in IterationStop.from_mapping(NO_TARGET_END).target_text()


def _package(stop):
    return SimpleNamespace(task_spec=SimpleNamespace(extra={"iteration_stop": stop}))


def test_a_run_may_tighten_the_packages_idle_bound_but_not_raise_or_remove_it():
    from multivac_rsi.task_setups.configured import refuse_a_raised_idle_bound
    package = _package(NO_TARGET)
    refuse_a_raised_idle_bound(package, {"stop": {**NO_TARGET, "idle": {"turns": 3, "seconds": 900,
                                                                        "boundaries": 1}}})
    refuse_a_raised_idle_bound(package, {"stop": NO_TARGET})
    with pytest.raises(ValueError, match="seconds 3600 > 1800"):
        refuse_a_raised_idle_bound(package, {"stop": {**NO_TARGET, "idle": {"seconds": 3600}}})
    with pytest.raises(ValueError, match="removes the package's idle bound"):
        refuse_a_raised_idle_bound(package, {"stop": {"mode": "attempts", "max_attempts": 30}})
    with pytest.raises(ValueError, match="name an idle block"):
        refuse_a_raised_idle_bound(package, {"stop": {"mode": "score", "threshold": 0.9}})
    refuse_a_raised_idle_bound(package, {"stop": {"mode": "score", "threshold": 0.9,
                                                  "idle": {"turns": 5, "seconds": 1800, "boundaries": 2}}})
    refuse_a_raised_idle_bound(_package({"mode": "attempts", "max_attempts": 30}),
                               {"stop": {"mode": "attempts", "max_attempts": 10}})


# ----------------------------------------------------------- the run's ending
def test_a_plateau_hands_over_the_gates_best_and_measures_it(tmp_path, final_session):
    from test_operator_finish import BEST, _setup
    setup, host, package, noted = _setup(tmp_path)
    result = setup.finalize(host, package, {"ok": False, "stop": "plateau", "turns": 1442,
                                            "completed_attempts": 10, "idle": {"reports": 2}})
    assert setup.broker.designated == [BEST["attempt_id"]]
    assert result["fallback"]["trigger"] == "plateau"
    events = [event for event, _ in noted]
    assert events[0] == "plateau_handover_designated", "its own event, not an operator's"
    assert "task_fixed_final_protocol" in events and final_session.seen


from test_operator_finish import final_session  # noqa: E402,F401 - the fixture the ending test uses


# --------------------------------------- every reader that branches on the stop
# A plateau is a normal ending with a result: the platform ended research the
# Agent had stopped doing, handed over the gate's best and measured it. The
# session report says ``ok: false, stop: plateau`` (the Agent selected nothing,
# exactly as under ``operator_finish``); every reader below must read that as
# an ending at a limit, and the run as ok once the hand-over was measured.
def test_a_plateau_session_end_reads_as_stopped_at_a_limit_not_as_a_failure():
    from multivac_rsi import event_outcome
    outcome = event_outcome.classify("agent_session_end", {"ok": False, "stop_reason": "plateau"})
    assert outcome == event_outcome.STOPPED
    assert event_outcome.word({"outcome": outcome, "stop_reason": "plateau"}) == "stopped (limit)"


def test_a_measured_plateau_hand_over_is_the_runs_ok_ending():
    from multivac_rsi.run_config import _finalized_report
    from multivac_rsi.task_setups.configured import PLATEAU_HANDOVER_STOP
    report = {"ok": False, "stop": "plateau", "turns": 30, "completed_attempts": 10}
    measured = {"ok": True, "selected_attempt_id": "att-3", "selected_by": "host_fallback",
                "fallback": {"trigger": "plateau", "agent_stop": "plateau"}}
    ended = _finalized_report(report, measured)
    assert ended["ok"] is True and ended["stop"] == PLATEAU_HANDOVER_STOP == "plateau_handover"
    assert ended["agent_stop"] == "plateau"
    failed = _finalized_report(report, {"ok": False, "reason": "no measured candidate", "trigger": "plateau"})
    assert failed["ok"] is False and failed["stop"] == "task_finalization_failed"
    other = _finalized_report({"ok": False, "stop": "operator_finish"}, measured)
    assert other["stop"] == "operator_finish", "only a plateau's own hand-over"


def test_the_run_result_reads_the_plateau_designation():
    from multivac_rsi import run_result
    assert "plateau_handover_designated" in run_result.HANDOVER_EVENTS


def test_a_plateau_session_is_not_resumed_as_a_failed_agent():
    """A native continuation picks up an Agent that failed; a plateau ended on purpose."""
    from multivac_rsi import run_resume
    assert "plateau" in run_resume.DELIBERATE_ENDINGS
    assert {"agent", "attempts", "wall_time", "score"} <= run_resume.DELIBERATE_ENDINGS
    import inspect
    assert inspect.getsource(run_resume).count("DELIBERATE_ENDINGS") >= 3, "both refusals read it"


def test_a_plateau_with_a_selection_is_unreachable_so_it_is_not_in_the_outlives_set(tmp_path, monkeypatch):
    """``SELECTION_OUTLIVES_STOPS`` stays narrow: the idle count stops once anything is selected."""
    from multivac_rsi.task_setups.configured import SELECTION_OUTLIVES_STOPS
    assert "plateau" not in SELECTION_OUTLIVES_STOPS
    clock, broker, _host, _link, action = _base(tmp_path, monkeypatch)
    broker.selected = "att-3"
    assert _idle_turns(action, clock, 30) == [{"hold": False}] * 30


def test_every_example_whose_base_session_has_an_idle_bound_hands_over_on_plateau(tmp_path):
    """A pinned ``handover_triggers`` without ``plateau`` would end such a run ``ok: false``."""
    import json
    from test_bound_lower_runs import _bound, bound_lower_runs
    root = Path(__file__).resolve().parents[1] / "examples" / "run_configs"

    def triggers(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "handover_triggers":
                    yield value
                yield from triggers(value)
        elif isinstance(node, list):
            for value in node:
                yield from triggers(value)

    checked = []
    for path in sorted(root.glob("*.json")):
        config = json.loads(path.read_text(encoding="utf-8"))
        if not list(triggers(config)):
            continue
        try:
            lowers = bound_lower_runs(_bound(tmp_path / path.stem, path.stem))
        except Exception:  # noqa: BLE001 - not a layered config; its own stop is read below
            lowers = [(0, config)]
        for _depth, lower in lowers:
            overrides = (lower.get("task_setup") or {}).get("options", {}).get("overrides") or {}
            raw = overrides.get("iteration_stop") or overrides.get("stop")
            if raw is None or IterationStop.from_mapping(raw).idle_bound() is None:
                continue
            pinned = overrides.get("handover_triggers")
            if pinned is None:
                pinned = next(triggers(lower), None)
            checked.append(path.stem)
            assert pinned is None or "plateau" in pinned, (path.stem, pinned)
    assert "accept_19_tasr26_layer3_deepseek_dsh" in checked, checked
