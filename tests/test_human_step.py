"""The HUMAN position, executed. Three outcomes, a deadline, and a marked result."""
from __future__ import annotations

import json

import pytest

from multivac_rsi.evidence_kind import EvidenceKind, EvidenceKindError, kind_of, one_kind
from types import SimpleNamespace

from multivac_rsi.human_step import (
    DEFAULT_DEADLINE_S,
    DEFAULT_RE_ASKS,
    DEFAULT_UNRETURNED,
    OPTION_KEYS,
    OUTCOME_FILE,
    HumanStepError,
    Outcome,
    OutsideDesk,
    OutsidePolicy,
    OutsideRequest,
    OutsideResult,
    OutsideStepStopped,
    Unreturned,
    execute_human_step,
    execute_outside_step,
    main,
    report,
    request_from_operation,
)
from multivac_rsi.improvement_object import (
    ObjectDeclaration,
    ObjectKind,
    ObjectPart,
    PartRole,
    VersionLedger,
)
from multivac_rsi.loop_structure import (
    LoopStructure,
    Operation,
    Performer,
    Position,
    Step,
    agent_operation,
    human_operation,
)


class Clock:
    """A clock a test can move, so reaching a deadline costs no wall time."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = float(start)
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(float(seconds))
        self.now += float(seconds)


def deploy_op(**options):
    options.setdefault("asks", "roll this solver out on the real fleet and report the ratio")
    options.setdefault("metric", "mean_lut_ratio")
    options.setdefault("objective", "minimize")
    return human_operation("deploy_it_for_real", inputs=("candidate",), options=options)


def deploy_step():
    return Step(round=1, position=Position.CHANGE_TO_EXPERIMENT, index=0,
                operation="deploy_it_for_real", performer=Performer.HUMAN)


# --------------------------------------------------- what the request must say
def test_a_request_is_built_from_the_operation_and_nothing_new_is_declared():
    request = request_from_operation(deploy_op(), deploy_step(), opened_at=10.0)
    assert request.step == "round/1/change->experiment/0"
    assert request.operation == "deploy_it_for_real"
    assert request.performer is Performer.HUMAN
    assert request.metric == "mean_lut_ratio" and request.objective == "minimize"
    assert request.inputs == ("candidate",)
    assert request.evidence is EvidenceKind.REAL_DEPLOYMENT
    assert request.deadline_s == DEFAULT_DEADLINE_S
    assert request.expires_at == 10.0 + DEFAULT_DEADLINE_S


def test_a_misspelled_option_is_refused_rather_than_silently_meaning_the_default():
    with pytest.raises(HumanStepError) as error:
        request_from_operation(deploy_op(deadline=60), deploy_step())
    assert "nothing reads: deadline" in str(error.value)
    assert all(key in str(error.value) for key in OPTION_KEYS)


def test_a_request_that_asks_nothing_is_refused():
    with pytest.raises(HumanStepError, match="asks nothing"):
        request_from_operation(human_operation("x"), deploy_step())


def test_a_request_with_no_deadline_is_refused_because_it_would_hold_the_lease():
    with pytest.raises(HumanStepError, match="deadline"):
        request_from_operation(deploy_op(deadline_s=0), deploy_step())


def test_a_plugin_step_has_no_business_on_a_desk_with_a_deadline():
    plugin = Operation(name="rollout", plugin="plugins:rollout")
    with pytest.raises(HumanStepError, match="platform's clock"):
        request_from_operation(plugin, Step(round=1, position=Position.EXPERIMENT,
                                            performer=Performer.PLUGIN))


def test_an_outside_request_can_never_claim_its_answer_is_sealed():
    with pytest.raises(HumanStepError, match="sealed measure is the platform's own"):
        request_from_operation(deploy_op(evidence_kind="sealed"), deploy_step())


def test_the_agent_branch_is_the_same_desk_with_a_different_kind_of_claim():
    agent = agent_operation("score_it_with_my_own_rubric",
                            options={"asks": "define and apply your measure",
                                     "metric": "agent_rubric"})
    request = request_from_operation(agent, Step(round=1, position=Position.EXPERIMENT,
                                                 performer=Performer.AGENT))
    assert request.evidence is EvidenceKind.AGENT_SET


# ------------------------------------------------------------- it returns
def test_a_returned_result_carries_the_number_and_is_marked_real_deployment(tmp_path):
    clock = Clock()
    desk = OutsideDesk(tmp_path / "desk")
    request = request_from_operation(deploy_op(deadline_s=3600), deploy_step(),
                                     opened_at=clock())
    path = desk.open(request, now=clock)
    assert json.loads(path.read_text(encoding="utf-8"))["asks"].startswith("roll this solver")

    clock.now += 120.0
    report(desk.root, request.step, value=1.401, reported_by="fleet-operator",
           note="two racks, one week", now=clock)
    result = desk.wait(request, now=clock, sleep=clock.sleep)

    assert result.outcome is Outcome.RETURNED
    assert result.value == pytest.approx(1.401)
    assert result.waited_s == pytest.approx(120.0)
    assert result.reported_by == "fleet-operator"
    assert kind_of(result.detail()) is EvidenceKind.REAL_DEPLOYMENT
    assert result.costs_gpu_seconds is False


def test_the_outcome_is_written_beside_the_request_so_the_desk_keeps_its_record(tmp_path):
    clock = Clock()
    desk = OutsideDesk(tmp_path)
    request = request_from_operation(deploy_op(deadline_s=10), deploy_step(), opened_at=clock())
    desk.open(request, now=clock)
    report(desk.root, request.step, value=2.0, now=clock)
    desk.close(desk.wait(request, now=clock, sleep=clock.sleep))
    recorded = json.loads((desk.folder(request) / OUTCOME_FILE).read_text(encoding="utf-8"))
    assert recorded["outcome"] == "returned" and recorded["evidence_kind"] == "real_deployment"


# -------------------------------------------------------- it does not return
def test_an_unanswered_request_ends_the_lap_unreturned_at_the_deadline(tmp_path):
    clock = Clock()
    desk = OutsideDesk(tmp_path)
    request = request_from_operation(deploy_op(deadline_s=30), deploy_step(), opened_at=clock())
    desk.open(request, now=clock)
    result = desk.wait(request, now=clock, sleep=clock.sleep, poll_s=10.0)

    assert result.outcome is Outcome.UNRETURNED
    assert result.value is None, "silence is not a measurement"
    assert result.waited_s == pytest.approx(30.0)
    assert sum(clock.slept) == pytest.approx(30.0), "it waited exactly the deadline"
    assert "30s" in result.note


def test_the_wait_never_overshoots_the_deadline_by_a_poll_interval(tmp_path):
    clock = Clock()
    desk = OutsideDesk(tmp_path)
    request = request_from_operation(deploy_op(deadline_s=25), deploy_step(), opened_at=clock())
    desk.open(request, now=clock)
    desk.wait(request, now=clock, sleep=clock.sleep, poll_s=10.0)
    assert clock.slept == [10.0, 10.0, 5.0]


def test_declining_is_kept_apart_from_never_answering(tmp_path):
    clock = Clock()
    desk = OutsideDesk(tmp_path)
    request = request_from_operation(deploy_op(deadline_s=600), deploy_step(), opened_at=clock())
    desk.open(request, now=clock)
    report(desk.root, request.step, declined=True, reported_by="fleet-operator",
           note="no maintenance window this quarter", now=clock)
    result = desk.wait(request, now=clock, sleep=clock.sleep)
    assert result.outcome is Outcome.DECLINED
    assert result.value is None
    assert result.note == "no maintenance window this quarter"
    assert Outcome.DECLINED is not Outcome.UNRETURNED


def test_an_unreturned_result_cannot_be_recorded_as_a_number(tmp_path):
    clock = Clock()
    desk = OutsideDesk(tmp_path)
    request = request_from_operation(deploy_op(deadline_s=1), deploy_step(), opened_at=clock())
    desk.open(request, now=clock)
    result = desk.wait(request, now=clock, sleep=clock.sleep)
    with pytest.raises(HumanStepError, match="silence into a measurement"):
        result.record(object(), "o@v0000")


# -------------------------------------------------- the whole execution path
def test_the_human_execution_path_runs_a_declared_position_end_to_end(tmp_path):
    """The gap this module closes: a HUMAN position that something executes."""
    clock = Clock()
    desk = OutsideDesk(tmp_path / "desk")
    structure = LoopStructure(operations={
        Position.CHANGE: (Operation(name="mutate", plugin="plugins:mutate"),),
        Position.CHANGE_TO_EXPERIMENT: (deploy_op(deadline_s=900),)},
        available=("candidate",))
    assert structure.waits_on_a_person

    position, operation = structure.human_operations()[0]
    step = next(s for s in structure.steps(1) if s.position is position)

    answered = {"done": False}

    def tick(seconds):
        clock.sleep(seconds)
        if not answered["done"]:
            report(desk.root, step.id, value=1.401, reported_by="operator", now=clock)
            answered["done"] = True

    result = execute_human_step(operation, step, desk=desk, now=clock, sleep=tick,
                                poll_s=60.0)
    assert result.outcome is Outcome.RETURNED
    assert result.value == pytest.approx(1.401)
    assert desk.pending() == (), "an answered request is no longer pending"


def test_the_named_human_entry_refuses_an_agent_or_plugin_step(tmp_path):
    desk = OutsideDesk(tmp_path)
    agent = agent_operation("measure", options={"asks": "apply your own measure",
                                                "metric": "rubric"})
    agent_step = Step(round=1, position=Position.EXPERIMENT, performer=Performer.AGENT)
    with pytest.raises(HumanStepError, match="not by a person"):
        execute_human_step(agent, agent_step, desk=desk)
    clock = Clock()
    returned = execute_outside_step(agent, agent_step, desk=desk, now=clock,
                                    sleep=clock.sleep, default_deadline_s=0.001)
    assert returned.outcome is Outcome.UNRETURNED


def test_pending_requests_are_readable_while_they_are_unanswered(tmp_path):
    clock = Clock()
    desk = OutsideDesk(tmp_path)
    request = request_from_operation(deploy_op(deadline_s=99), deploy_step(), opened_at=clock())
    desk.open(request, now=clock)
    pending, = desk.pending()
    assert pending.asks == request.asks and pending.expires_at == clock() + 99
    assert main(["list", str(tmp_path)]) == 0


def test_answering_a_step_nobody_asked_about_is_refused(tmp_path):
    with pytest.raises(HumanStepError, match="no request is open"):
        report(tmp_path, "round/9/observe/0", value=1.0)


def test_a_result_is_a_value_or_a_refusal_but_not_both(tmp_path):
    clock = Clock()
    desk = OutsideDesk(tmp_path)
    request = request_from_operation(deploy_op(deadline_s=5), deploy_step(), opened_at=clock())
    desk.open(request, now=clock)
    with pytest.raises(HumanStepError, match="not both"):
        report(desk.root, request.step, value=1.0, declined=True)
    with pytest.raises(HumanStepError, match="declined=True"):
        report(desk.root, request.step)


def test_a_deposited_file_that_answers_nothing_is_refused(tmp_path):
    clock = Clock()
    desk = OutsideDesk(tmp_path)
    request = request_from_operation(deploy_op(deadline_s=5), deploy_step(), opened_at=clock())
    desk.open(request, now=clock)
    (desk.folder(request) / "result.json").write_text('{"reported_by": "nobody"}',
                                                      encoding="utf-8")
    with pytest.raises(HumanStepError, match="answers nothing"):
        desk.collect(request, now=clock)


def test_a_request_round_trips_through_its_own_json(tmp_path):
    request = request_from_operation(deploy_op(deadline_s=42, note="one rack"),
                                     deploy_step(), opened_at=7.0)
    again = OutsideRequest.from_dict(request.to_dict())
    assert again == request


# ------------------------------------- what the result is, once it is recorded
def test_a_reported_number_lands_on_the_version_marked_and_unbilled(tmp_path):
    (tmp_path / "solver").mkdir()
    (tmp_path / "solver" / "run.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    declaration = ObjectDeclaration(
        object_id="epfl6-solver-harness", kind=ObjectKind.HARNESS,
        parts=(ObjectPart(name="solver", role=PartRole.SOLVER, location="solver",
                          mutable=True),))
    ledger = VersionLedger(tmp_path / "objects")
    version = ledger.commit_boundary(declaration, tmp_path,
                                     produced_by="round/1/change/0")

    clock = Clock()
    desk = OutsideDesk(tmp_path / "desk")
    request = request_from_operation(deploy_op(deadline_s=60), deploy_step(), opened_at=clock())
    desk.open(request, now=clock)
    report(desk.root, request.step, value=1.401, reported_by="operator", now=clock)
    result = desk.wait(request, now=clock, sleep=clock.sleep)

    recorded = result.record(ledger, version.version_id)
    assert recorded.billed is False
    assert recorded.metric == "mean_lut_ratio"
    assert kind_of(ledger.results(version.version_id)[0]) is EvidenceKind.REAL_DEPLOYMENT


def test_a_reported_number_cannot_be_averaged_with_the_sealed_measure(tmp_path):
    """The two branches of step four must not meet in one comparison."""
    (tmp_path / "solver").mkdir()
    (tmp_path / "solver" / "run.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    declaration = ObjectDeclaration(
        object_id="epfl6-solver-harness", kind=ObjectKind.HARNESS,
        parts=(ObjectPart(name="solver", role=PartRole.SOLVER, location="solver"),))
    ledger = VersionLedger(tmp_path / "objects")
    version = ledger.commit_boundary(declaration, tmp_path, produced_by="round/1/change/0")

    clock = Clock()
    desk = OutsideDesk(tmp_path / "desk")
    request = request_from_operation(deploy_op(deadline_s=60), deploy_step(), opened_at=clock())
    desk.open(request, now=clock)
    report(desk.root, request.step, value=1.401, now=clock)
    desk.wait(request, now=clock, sleep=clock.sleep).record(ledger, version.version_id)
    ledger.record_result(version.version_id, metric="mean_lut_ratio", value=1.926,
                         step="round/1/experiment->observe/0",
                         detail={"evidence_kind": "sealed"})

    rows = ledger.results(version.version_id)
    assert len(rows) == 2
    with pytest.raises(EvidenceKindError, match="different kinds of claim"):
        one_kind(rows)


def test_a_result_record_refuses_to_report_a_number_without_a_metric(tmp_path):
    clock = Clock()
    request = OutsideRequest(step="round/1/experiment/0", operation="observe",
                             performer=Performer.HUMAN, asks="watch it", metric="",
                             deadline_s=5, opened_at=clock())
    result = OutsideResult(outcome=Outcome.RETURNED, request=request, value=1.0)
    with pytest.raises(HumanStepError, match="without naming the metric"):
        result.record(object(), "o@v0000")


# ------------------------------------------------ what the desk refuses to do
def test_two_steps_that_would_share_a_desk_folder_are_refused(tmp_path):
    """A step id is slugged, so two ids can collide; one must not replace the other."""
    clock = Clock()
    desk = OutsideDesk(tmp_path)
    first = request_from_operation(deploy_op(deadline_s=60), deploy_step(),
                                   opened_at=clock())
    desk.open(first, now=clock)
    collides = OutsideRequest(step="round-1-change-experiment-0", operation="other",
                              performer=Performer.HUMAN, asks="something else",
                              deadline_s=60, opened_at=clock())
    assert desk.folder(collides) == desk.folder(first), "the slugs do collide"
    with pytest.raises(HumanStepError, match="share the desk folder"):
        desk.open(collides, now=clock)
    assert desk.opened(first.step).operation == "deploy_it_for_real"


def test_reopening_the_same_step_is_not_a_collision(tmp_path):
    clock = Clock()
    desk = OutsideDesk(tmp_path)
    request = request_from_operation(deploy_op(deadline_s=60), deploy_step(),
                                     opened_at=clock())
    desk.open(request, now=clock)
    desk.open(request, now=clock)
    assert desk.opened(request.step) == request


# ------------------------------------- and what the run does about the silence
def test_an_unanswered_lap_carries_forward_by_default_because_that_is_what_it_did(tmp_path):
    """The default is the behaviour this module already had, now named.

    Nothing changes for a run that says nothing: the lap ends `unreturned`, the
    outcome is recorded, and `record` still refuses to turn silence into a
    measurement. That is the whole reason `carry_forward` and not `re_ask` is
    the default -- a default that changed behaviour would be a decision taken on
    behalf of every run already written."""
    clock = Clock()
    desk = OutsideDesk(tmp_path / "desk")
    result = execute_outside_step(deploy_op(deadline_s=60), deploy_step(), desk=desk,
                                  now=clock, sleep=clock.sleep, poll_s=10)
    assert result.outcome is Outcome.UNRETURNED
    assert result.request.unreturned is Unreturned.CARRY_FORWARD is DEFAULT_UNRETURNED
    recorded = json.loads((desk.folder(result.request) / OUTCOME_FILE).read_text())
    assert recorded["outcome"] == "unreturned"
    assert recorded["request"]["unreturned"] == "carry_forward"
    assert "asked" not in result.note, "one ask is not worth a note"
    assert sum(clock.slept) == pytest.approx(60.0), "one deadline of waiting"


def test_re_ask_opens_the_request_again_for_another_deadline(tmp_path):
    """`re_asks` extra windows, and the outcome says how many times it asked --
    two identical request files would otherwise leave that to be inferred."""
    clock = Clock()
    desk = OutsideDesk(tmp_path / "desk")
    operation = deploy_op(deadline_s=60, unreturned="re_ask", re_asks=2)
    result = execute_outside_step(operation, deploy_step(), desk=desk,
                                  now=clock, sleep=clock.sleep, poll_s=10)
    assert result.outcome is Outcome.UNRETURNED
    assert "asked 3 times under the re_ask policy" in result.note
    assert sum(clock.slept) == pytest.approx(180.0), "three deadlines, not one"


def test_re_ask_stops_asking_the_moment_somebody_answers(tmp_path):
    clock = Clock()
    desk = OutsideDesk(tmp_path / "desk")
    step = deploy_step()
    answered = {"done": False}

    def tick(seconds):
        clock.sleep(seconds)
        if clock.now >= 1090.0 and not answered["done"]:
            report(desk.root, step.id, value=1.401, reported_by="operator", now=clock)
            answered["done"] = True

    operation = deploy_op(deadline_s=60, unreturned="re_ask", re_asks=5)
    result = execute_outside_step(operation, step, desk=desk, now=clock, sleep=tick,
                                  poll_s=10)
    assert result.outcome is Outcome.RETURNED and result.value == pytest.approx(1.401)
    assert "asked 2 times" in result.note
    assert result.waited_s == pytest.approx(30.0), "the window that was answered"


def test_stop_ends_the_run_but_only_after_the_outcome_is_on_the_desk(tmp_path):
    """Recorded first, then raised. A run that stops here still has to be able
    to say what it asked for and how long it waited, and `OutsideStepStopped` is
    deliberately not a `HumanStepError`: nothing was asked wrongly."""
    clock = Clock()
    desk = OutsideDesk(tmp_path / "desk")
    operation = deploy_op(deadline_s=60, unreturned="stop")
    with pytest.raises(OutsideStepStopped) as caught:
        execute_outside_step(operation, deploy_step(), desk=desk, now=clock,
                             sleep=clock.sleep, poll_s=10)
    assert not isinstance(caught.value, HumanStepError)
    assert caught.value.result.outcome is Outcome.UNRETURNED
    recorded = json.loads((desk.folder(caught.value.result.request) / OUTCOME_FILE).read_text())
    assert recorded["outcome"] == "unreturned" and recorded["request"]["unreturned"] == "stop"


def test_stop_is_about_silence_and_not_about_the_answer(tmp_path):
    """A declined request is an answer: somebody read it and said no. Only
    `unreturned` reaches the policy, which is the distinction `Outcome` was
    built to keep."""
    clock = Clock()
    desk = OutsideDesk(tmp_path / "desk")
    step = deploy_step()

    def tick(seconds):
        clock.sleep(seconds)
        report(desk.root, step.id, declined=True, reported_by="operator", now=clock)

    result = execute_outside_step(deploy_op(deadline_s=60, unreturned="stop"), step,
                                  desk=desk, now=clock, sleep=tick, poll_s=10)
    assert result.outcome is Outcome.DECLINED


def test_the_policy_is_read_off_the_frozen_task_spec(tmp_path):
    """Where the three settings are *set*: a run configuration's
    `task_setup.options.overrides.outside_step`, which lands in
    `TaskSpec.extra["outside_step"]` and is read back here. Before this they
    were reachable from an operation and from a caller and from nowhere a run
    configuration could state, so the one place a deployer writes could not say
    how long to wait or what silence means."""
    assert OutsidePolicy.from_task({}) == OutsidePolicy(
        deadline_s=DEFAULT_DEADLINE_S, unreturned=DEFAULT_UNRETURNED, re_asks=DEFAULT_RE_ASKS)
    spec = SimpleNamespace(extra={"outside_step": {"deadline_s": 3600,
                                                    "unreturned": "re_ask", "re_asks": 2}})
    policy = OutsidePolicy.from_task(spec)
    assert (policy.deadline_s, policy.unreturned, policy.re_asks) == (3600.0, Unreturned.RE_ASK, 2)
    assert policy.to_dict() == {"deadline_s": 3600.0, "unreturned": "re_ask", "re_asks": 2}

    request = request_from_operation(deploy_op(), deploy_step(), policy=policy, opened_at=0.0)
    assert request.deadline_s == 3600.0 and request.unreturned is Unreturned.RE_ASK
    assert request.re_asks == 2
    # Narrowest wins: one operation still overrides the run it is in.
    narrowed = request_from_operation(deploy_op(deadline_s=30, unreturned="stop"),
                                      deploy_step(), policy=policy, opened_at=0.0)
    assert narrowed.deadline_s == 30.0 and narrowed.unreturned is Unreturned.STOP


@pytest.mark.parametrize("raw, message", [
    ({"deadline": 60}, "states what nothing reads"),
    ({"unreturned": "ignore"}, "unreturned must be one of"),
    ({"unreturned": "re_ask", "re_asks": 0}, "carry_forward spelled misleadingly"),
    ({"re_asks": -1}, "must not be negative"),
    ({"re_asks": 1.5}, "whole number"),
    ({"deadline_s": 0}, "holds every lap"),
    ("carry_forward", "is an object"),
])
def test_a_policy_that_cannot_be_meant_is_refused(raw, message):
    with pytest.raises(HumanStepError, match=message):
        OutsidePolicy.from_mapping(raw)


def test_a_misspelled_policy_option_on_an_operation_is_refused():
    """Same reason the deadline's misspelling is refused: `unreturnd` would
    silently mean carry forward, which is the one outcome nobody would notice."""
    with pytest.raises(HumanStepError, match="states options nothing reads"):
        request_from_operation(deploy_op(unreturnd="stop"), deploy_step())
    assert {"unreturned", "re_asks"} <= set(OPTION_KEYS)


def test_a_poll_interval_of_zero_is_refused_rather_than_spinning(tmp_path):
    clock = Clock()
    desk = OutsideDesk(tmp_path)
    request = request_from_operation(deploy_op(deadline_s=60), deploy_step(),
                                     opened_at=clock())
    desk.open(request, now=clock)
    with pytest.raises(HumanStepError, match="spins until the deadline"):
        desk.wait(request, now=clock, sleep=clock.sleep, poll_s=0)
