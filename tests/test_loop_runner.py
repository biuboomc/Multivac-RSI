"""Something executes a LoopStructure, and a declared input actually arrives."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from multivac_rsi.loop_runner import (
    OPERATION_GROUP,
    PositionCredit,
    StopLap,
    RESERVED_CALL_KEYS,
    LapOutcome,
    LoopRunError,
    LoopRunner,
    OperationCall,
    declared_selections,
    resolve_operations,
    selection_name,
)
from multivac_rsi.loop_structure import (
    CYCLE_ORDER,
    LoopStructure,
    LoopStructureError,
    Operation,
    Performer,
    Position,
    Step,
    agent_operation,
    from_stages,
    human_operation,
    layer_operation,
    newloop_operation,
    parse_declared_loop,
)

PACKAGE = Path(__file__).parents[1] / "examples" / "algorithm_packages"


def record(**outputs):
    """An operator that records what it was called with and returns ``outputs``."""
    seen = []

    def operator(ctx):
        seen.append(ctx)
        return dict(outputs)

    operator.seen = seen
    return operator


def op(name, **kwargs):
    kwargs.setdefault("plugin", name + " = tests:" + name)
    return Operation(name=name, **kwargs)


def runner(structure, operators, **kwargs):
    return LoopRunner(structure, operations=operators, **kwargs)


# ------------------------------------------------- the agent-driven case first
def test_an_empty_structure_executes_nothing_at_all():
    """Freedom is the absence of operations, so the runner must not supply one."""
    lap = runner(LoopStructure.empty(), {}).lap(1)
    assert lap.steps == ()
    assert lap.carried == {}
    assert LoopStructure.empty().is_agent_driven


def test_the_runner_walks_cycle_order_and_names_every_step():
    operators = {name: record(**{name: name + "-out"})
                 for name in ("observe", "between", "change", "check", "absorb")}
    structure = LoopStructure(operations={
        Position.OBSERVE: (op("observe", outputs=["observe"]),),
        Position.OBSERVE_TO_CHANGE: (op("between", outputs=["between"]),),
        Position.CHANGE: (op("change", outputs=["change"]),),
        Position.CHANGE_TO_EXPERIMENT: (op("check", outputs=["check"]),),
        Position.EXPERIMENT_TO_OBSERVE: (op("absorb", outputs=["absorb"]),)})
    lap = runner(structure, operators).lap(3)
    assert [row.step.id for row in lap.steps] == [
        "round/3/observe/0", "round/3/observe->change/0", "round/3/change/0",
        "round/3/change->experiment/0", "round/3/experiment->observe/0"]
    assert [row.position for row in lap.steps] == [
        p for p in CYCLE_ORDER if p is not Position.EXPERIMENT]
    assert sorted(lap.carried) == ["absorb", "between", "change", "check", "observe"]


# ------------------------------------------------------------- the call contract
def test_an_operation_is_called_with_the_platforms_keys_and_the_runs_services(tmp_path):
    operator = record(candidate={"pipeline": ["balance"]})
    structure = LoopStructure(operations={Position.CHANGE: (
        op("mutate", outputs=["candidate"], options={"seed": 7}),)})
    runner(structure, {"mutate": operator}, run_dir=tmp_path,
           services={"bench": "objective", "levels": {"probe": 1}}).lap(2)
    ctx, = operator.seen
    assert ctx["step"] == "round/2/change/0"
    assert ctx["position"] == "change"
    assert ctx["round"] == 2
    assert ctx["options"] == {"seed": 7}
    assert ctx["inputs"] == {}
    assert ctx["run_dir"] == tmp_path
    # The run's own handles sit beside the platform's and are passed through.
    assert ctx["bench"] == "objective" and ctx["levels"] == {"probe": 1}
    assert set(RESERVED_CALL_KEYS) <= set(ctx)


def test_a_run_service_may_not_take_one_of_the_platforms_own_call_keys():
    call = OperationCall(step=Step(round=1, position=Position.CHANGE),
                         operation=op("mutate"), services={"inputs": "shadowed"})
    with pytest.raises(LoopRunError, match="may not take the platform's own call keys"):
        call.to_mapping()


def test_an_operation_that_returns_the_wrong_shape_is_refused():
    structure = LoopStructure(operations={Position.CHANGE: (op("mutate"),)})
    with pytest.raises(LoopRunError, match="returns one mapping"):
        runner(structure, {"mutate": lambda ctx: ["candidate"]}).lap(1)


def test_a_declared_output_that_did_not_come_back_stops_the_step():
    structure = LoopStructure(operations={
        Position.CHANGE: (op("mutate", outputs=["candidate"]),)})
    with pytest.raises(LoopRunError, match="declares output\\(s\\) 'candidate'"):
        runner(structure, {"mutate": lambda ctx: {"other": 1}}).lap(1)


# ------------------------------------------ gap three: the data actually flows
def test_a_declared_input_arrives_from_the_step_that_produced_it():
    """inputs and outputs were stored, serialised and never passed."""
    rollout = record(rollout={"cases": [{"instance": "cavlc", "ratio": 2.43}]})
    analyze = record(observation={"feedback": "cavlc: ratio 2.4348"})
    structure = LoopStructure(operations={Position.OBSERVE: (
        op("rollout", outputs=["rollout"]),
        op("analyze", inputs=["rollout"], outputs=["observation"]))})
    lap = runner(structure, {"rollout": rollout, "analyze": analyze}).lap(1)
    seen, = analyze.seen
    assert seen["inputs"] == {"rollout": {"cases": [{"instance": "cavlc", "ratio": 2.43}]}}
    assert lap.steps[1].inputs == ("rollout",)
    assert lap.carried["observation"] == {"feedback": "cavlc: ratio 2.4348"}


def test_only_declared_names_are_handed_over_and_only_declared_ones_flow():
    """The whole accumulated bag was what made a declared input a coincidence."""
    first = record(rollout="declared", scratch="undeclared")
    second = record(observation="seen")
    structure = LoopStructure(operations={Position.OBSERVE: (
        op("rollout", outputs=["rollout"]),
        op("analyze", inputs=["rollout"], outputs=["observation"]))})
    lap = runner(structure, {"rollout": first, "analyze": second}).lap(1)
    assert second.seen[0]["inputs"] == {"rollout": "declared"}
    assert "scratch" not in lap.carried
    assert lap.steps[0].produced == {"rollout": "declared", "scratch": "undeclared"}
    assert lap.steps[0].outputs == {"rollout": "declared"}


def test_a_step_consuming_what_it_was_not_given_stops_instead_of_observing_nothing():
    """The failure this replaces exited 0 with an empty observation every round."""
    structure = LoopStructure(operations={Position.OBSERVE: (
        op("analyze", inputs=["rollout"], outputs=["observation"]),)},
        available=["rollout"])
    with pytest.raises(LoopRunError, match="declares input\\(s\\) 'rollout'"):
        runner(structure, {"analyze": record(observation={})}).lap(1)


def test_a_name_left_by_the_previous_lap_is_handed_to_the_lap_that_reads_it():
    analyze = record(observation="from the previous lap")
    structure = LoopStructure(operations={Position.OBSERVE: (
        op("analyze", inputs=["rollout"], outputs=["observation"]),)},
        available=["rollout"])
    lap = runner(structure, {"analyze": analyze}).lap(1, carried={"rollout": "carried"})
    assert analyze.seen[0]["inputs"] == {"rollout": "carried"}
    assert lap.carried["rollout"] == "carried"


# ------------------------------- the regression test: the table-positions shape
def _stage_operations():
    return {
        "select": (op("select", outputs=["parents"]),),
        "rollout": (op("rollout", inputs=["parents"], outputs=["rollout"]),),
        "analyze": (op("analyze", inputs=["rollout"], outputs=["observation"]),),
        "mutate": (op("mutate", inputs=["parents", "observation"],
                      outputs=["candidate"]),),
    }


def test_an_analysis_scheduled_before_its_rollout_is_refused_at_construction():
    """The run this is about succeeded, exit 0, no warning, and recorded
    `evidence: none` in all three rounds."""
    stages = _stage_operations()
    wrong = {"select": stages["select"], "analyze": stages["analyze"],
             "rollout": stages["rollout"], "mutate": stages["mutate"]}
    with pytest.raises(LoopStructureError, match="later in the same lap"):
        from_stages(wrong)


def test_the_corrected_table_order_actually_delivers_the_evidence():
    """Same stage names, same operators, in the order STANDARD_STAGE_POSITIONS
    and the hand-placed arm agree on -- and the mutation receives the
    observation instead of a default."""
    operators = {
        "select": record(parents=["0"]),
        "rollout": record(rollout={"cases": [{"instance": "cavlc", "ratio": 2.4348}]}),
        "analyze": record(observation={"feedback": "cavlc: 112 LUTs vs 46"}),
        "mutate": record(candidate={"pipeline": ["balance"], "evidence": "cavlc"}),
    }
    structure = from_stages(_stage_operations())
    lap = runner(structure, operators).lap(1)
    assert [row.step.id for row in lap.steps] == [
        "round/1/observe/0", "round/1/observe/1", "round/1/observe/2",
        "round/1/change/0"]
    mutation, = operators["mutate"].seen
    assert mutation["inputs"]["observation"] == {"feedback": "cavlc: 112 LUTs vs 46"}
    assert mutation["inputs"]["parents"] == ["0"]
    assert lap.carried["candidate"]["evidence"] == "cavlc"


def test_the_committed_table_positions_config_is_now_rejected_or_ordered_right():
    """Whatever the committed config says, the platform must not run a loop whose
    analysis precedes its rollout."""
    raw = json.loads((PACKAGE / "rsihub_hill_climb_table_positions.json")
                     .read_text(encoding="utf-8"))
    structure = parse_declared_loop(raw["loop"])
    names = [operation.name for operation in structure.at(Position.OBSERVE)]
    assert names.index("rollout") < names.index("analyze")
    assert structure.unproduced_inputs() == ()


# ------------------------------------------------- what the runner will not do
def test_fanout_above_one_is_refused_for_non_plugin_and_runs_branches_for_plugin():
    from multivac_rsi.loop_structure import newloop_operation, Placement

    structure = LoopStructure(operations={Position.CHANGE: (op("mutate", outputs=("candidate",), fanout=3),)})
    lap = runner(structure, {"mutate": lambda call: {"candidate": call["step"]}}).lap(1)
    assert [s.step.id for s in lap.steps] == [
        "round/1/change/0/branch/0",
        "round/1/change/0/branch/1",
        "round/1/change/0/branch/2",
    ]
    assert lap.carried["candidate"] == [
        "round/1/change/0/branch/0",
        "round/1/change/0/branch/1",
        "round/1/change/0/branch/2",
    ]

    agent_s = LoopStructure(operations={Position.CHANGE: (Operation(name="a", performer=Performer.AGENT, fanout=2),)})
    with pytest.raises(LoopRunError, match="fanout"):
        runner(agent_s, {}).lap(1)

    proc_s = LoopStructure(operations={
        Position.CHANGE: (newloop_operation("p", LoopStructure.empty(), outputs=("x",),
                                            fanout=2, placement=Placement.PROCESS),)})
    with pytest.raises(LoopRunError, match="fanout"):
        runner(proc_s, {}).lap(1)


def test_the_other_run_location_is_refused_rather_than_run_inline():
    """A process newloop runs only through a cycle the run registered for it."""
    from multivac_rsi.loop_structure import LoopStructureError, newloop_operation

    with pytest.raises(LoopStructureError, match="only a newloop can have"):
        op("mutate", placement="process")
    structure = LoopStructure(operations={
        Position.CHANGE: (newloop_operation("L0", LoopStructure.empty(), outputs=("x",),
                                            placement="process"),)})
    with pytest.raises(LoopRunError, match="registered no process cycle"):
        runner(structure, {}).lap(1)


def test_a_process_newloop_is_one_lap_of_the_cycle_registered_for_it():
    """The other process's round is the step: its cycle is handed the call and
    returns the declared outputs, which are checked and credited like a plugin's."""
    from multivac_rsi.loop_runner import PROCESS_CYCLES, ProcessCycle
    from multivac_rsi.loop_structure import newloop_operation

    class Lower(ProcessCycle):
        def __init__(self):
            self.calls = []

        def lap(self, call):
            self.calls.append(call)
            return {"result": call["inputs"]["decision"] * 2}

    lower = Lower()
    structure = LoopStructure(operations={
        Position.CHANGE: (op("decide", outputs=("decision",)),),
        Position.CHANGE_TO_EXPERIMENT: (newloop_operation(
            "L0", LoopStructure.all_free(), inputs=("decision",), outputs=("result",),
            covers={Position.CHANGE_TO_EXPERIMENT: ("result",), Position.EXPERIMENT: ("result",)},
            placement="process"),)})
    lap = runner(structure, {"decide": record(decision=21)},
                 services={PROCESS_CYCLES: {"L0": lower}}).lap(3)
    assert lap.carried["result"] == 42 and lower.calls[0]["round"] == 3
    assert lap.steps[1].nested == ()
    assert {row.position.value: row.operation for row in lap.satisfied()}["experiment"] == "L0"
    missing = Lower()
    missing.lap = lambda call: {}
    with pytest.raises(LoopRunError, match="declares output"):
        runner(structure, {"decide": record(decision=1)},
               services={PROCESS_CYCLES: {"L0": missing}}).lap(1)


def test_an_unresolved_selection_names_the_group_it_was_looked_for_in():
    structure = LoopStructure(operations={Position.CHANGE: (op("mutate"),)})
    with pytest.raises(LoopRunError, match="was not resolved in " + OPERATION_GROUP):
        runner(structure, {}).lap(1)


# --------------------------------------------------- the performers that are not us
def test_a_position_a_person_performs_is_recorded_as_not_performed_without_a_desk():
    structure = LoopStructure(operations={
        Position.EXPERIMENT_TO_OBSERVE: (human_operation("deploy"),)})
    lap = runner(structure, {}).lap(1)
    row, = lap.steps
    assert row.performed is False
    assert row.performer is Performer.HUMAN
    assert "no desk" in row.note
    assert lap.carried == {}


def test_a_position_the_agent_performs_is_also_not_the_runners_to_run():
    structure = LoopStructure(operations={Position.CHANGE: (agent_operation(),)})
    row, = runner(structure, {}).lap(1).steps
    assert row.performed is False and row.performer is Performer.AGENT


def test_an_outside_position_is_executed_through_the_desk_when_one_is_given(tmp_path):
    from multivac_rsi.human_step import OutsideDesk, report

    desk = OutsideDesk(tmp_path / "desk")
    operation = human_operation("deploy", outputs=["measured"],
                                options={"asks": "deploy the candidate and report p99 latency",
                                         "metric": "latency_ms", "deadline_s": 60})
    structure = LoopStructure(operations={Position.EXPERIMENT_TO_OBSERVE: (operation,)})
    step = Step(round=1, position=Position.EXPERIMENT_TO_OBSERVE, operation="deploy",
                performer=Performer.HUMAN)
    opened = []

    def sleep(_seconds):
        if not opened:
            opened.append(True)
            report(tmp_path / "desk", step.id, value=12.5,
                   reported_by="an operator")

    lap = runner(structure, {}, outside_desk=desk,
                 outside_options={"sleep": sleep, "poll_s": 0.01}).lap(1)
    row, = lap.steps
    assert row.performed is True
    assert row.note == "returned"
    assert lap.carried == {"measured": 12.5}
    assert row.outside.value == 12.5


# -------------------------------------------------------------- the recursion
def test_a_newloop_operation_is_executed_as_another_whole_lap():
    inner = LoopStructure(operations={
        Position.OBSERVE: (op("read_trajectory", outputs=["trajectory"]),),
        Position.CHANGE: (op("retune", inputs=["trajectory"], outputs=["policy"]),)})
    structure = LoopStructure(operations={Position.OBSERVE_TO_CHANGE: (
        newloop_operation("layer", inner, outputs=["policy"]),)})
    operators = {"read_trajectory": record(trajectory=["round 1", "round 2"]),
                 "retune": record(policy={"select": "ahe_latest"})}
    lap = runner(structure, operators).lap(4)
    row, = lap.steps
    assert row.step.id == "round/4/observe->change/0"
    assert [nested.step.id for nested in row.nested] == [
        "round/4/observe->change/0/round/4/observe/0",
        "round/4/observe->change/0/round/4/change/0"]
    assert lap.carried["policy"] == {"select": "ahe_latest"}
    assert operators["retune"].seen[0]["inputs"] == {"trajectory": ["round 1", "round 2"]}


def test_a_newloop_declaring_an_output_its_cycle_never_produces_is_refused():
    inner = LoopStructure(operations={Position.CHANGE: (op("retune", outputs=["policy"]),)})
    structure = LoopStructure(operations={Position.CHANGE: (
        newloop_operation("layer", inner, outputs=["verdict"]),)})
    with pytest.raises(LoopRunError, match="declares output\\(s\\) 'verdict'"):
        runner(structure, {"retune": record(policy={})}).lap(1)


def test_a_newloops_operators_resolve_before_the_outer_lap_starts():
    inner = LoopStructure(operations={Position.CHANGE: (op("retune", outputs=["policy"]),)})
    structure = LoopStructure(operations={
        Position.OBSERVE: (op("select", outputs=["parents"]),),
        Position.CHANGE: (newloop_operation("layer", inner, outputs=["policy"]),)})
    assert declared_selections(structure) == ("select = tests:select",
                                              "retune = tests:retune")


# ------------------------------------------------------------- the cycle closes
def test_each_lap_begins_with_what_the_last_one_ended_holding():
    """experiment->observe closes the cycle, so the runner needs no epilogue."""
    seen = []

    def absorb(ctx):
        seen.append(dict(ctx["inputs"]))
        return {"history": list(ctx["inputs"].get("history") or ()) + [ctx["round"]]}

    structure = LoopStructure(operations={Position.EXPERIMENT_TO_OBSERVE: (
        op("absorb", inputs=["history"], outputs=["history"]),)},
        available=["history"])
    laps = runner(structure, {"absorb": absorb}).laps(3, carried={"history": []})
    assert [row.round for row in laps] == [1, 2, 3]
    assert seen == [{"history": []}, {"history": [1]}, {"history": [1, 2]}]
    assert laps[-1].carried["history"] == [1, 2, 3]


def test_the_framework_owned_position_is_the_hosts_to_fill():
    """Evaluating the candidate is a stage name in neither framework and has no
    Performer value, so the runner does not invent an operation for it."""
    evaluated = []

    def after_step(outcome):
        if outcome.position is Position.CHANGE_TO_EXPERIMENT:
            evaluated.append(outcome.step.id)
            return {"gate": {"verdict": "keep"}}
        return None

    structure = LoopStructure(operations={
        Position.CHANGE: (op("mutate", outputs=["candidate"]),),
        Position.CHANGE_TO_EXPERIMENT: (op("validate", inputs=["candidate"],
                                           outputs=["validation"]),),
        Position.EXPERIMENT_TO_OBSERVE: (op("record", inputs=["gate"],
                                            outputs=["record"]),)},
        # Nothing an operator declares produces `gate`: the evaluation is
        # framework-owned at EXPERIMENT, which has no operation to declare an
        # output, so what it produces has to be declared in hand.
        available=["gate"])
    operators = {"mutate": record(candidate={}), "validate": record(validation={}),
                 "record": record(record={})}
    lap = runner(structure, operators, after_step=after_step).lap(1)
    assert evaluated == ["round/1/change->experiment/0"]
    assert operators["record"].seen[0]["inputs"] == {"gate": {"verdict": "keep"}}
    assert Position.EXPERIMENT not in {row.position for row in lap.steps}


# --------------------------------------------------- resolution through the group
def test_an_operator_resolves_through_plugin_reference_in_the_platforms_group():
    """The group had no name the platform owned, so every selection had to use
    the package: form because an entry point in it could not be found."""
    structure = parse_declared_loop(
        json.loads((PACKAGE / "rsihub_hill_climb.json").read_text(encoding="utf-8"))["loop"])
    loaded = resolve_operations(structure, package_root=PACKAGE)
    assert sorted(loaded) == ["analyze_failure_patterns", "gate_hillclimb",
                              "mutate_abc", "record_jsonl", "rollout_parent",
                              "select_greedy"]
    assert all(callable(value) for value in loaded.values())


def test_a_selection_that_loads_something_uncallable_is_refused(tmp_path):
    (tmp_path / "ops.py").write_text("value = 3\n", encoding="utf-8")
    structure = LoopStructure(operations={Position.CHANGE: (
        Operation(name="mutate", plugin="mutate = package:ops.py:value"),)})
    with pytest.raises(LoopRunError, match="one callable taking one mapping"):
        resolve_operations(structure, package_root=tmp_path)


@pytest.mark.parametrize("selection,expected", [
    ("gate = package:library:absorb.hillclimb", "gate"),
    ("installed_name", "installed_name"),
    ("  spaced  =  package:a.py:b  ", "spaced"),
])
def test_one_function_splits_a_selection_for_the_runner_and_the_resolver(selection, expected):
    assert selection_name(selection) == expected


def test_a_lap_serialises_to_what_a_record_of_it_needs():
    structure = LoopStructure(operations={Position.CHANGE: (
        op("mutate", inputs=[], outputs=["candidate"]),)})
    lap = runner(structure, {"mutate": record(candidate={"pipeline": []})}).lap(5)
    assert isinstance(lap, LapOutcome)
    rendered = lap.to_dict()
    assert rendered["round"] == 5 and rendered["carried"] == ["candidate"]
    row, = rendered["steps"]
    assert row["step"] == "round/5/change/0" and row["outputs"] == ["candidate"]
    assert row["performer"] == "plugin" and row["performed"] is True


# -------------------------------- a coarse-grained operation runs once, credited
def test_a_coarse_grained_operation_runs_once_and_is_credited_per_position():
    """Listing one operator at three positions would be three executions; this
    is one execution answerable for three."""
    opro = Operation(name="opro", plugin="opro = tests:opro",
                     outputs=["selection", "candidate", "probe_scores"],
                     covers={Position.OBSERVE: ["selection"],
                             Position.CHANGE: ["candidate"],
                             Position.EXPERIMENT: ["probe_scores"]})
    operator = record(selection=["0"], candidate={"pipeline": []},
                      probe_scores=[1.57, 1.53])
    structure = LoopStructure(operations={Position.CHANGE: (opro,)})
    lap = runner(structure, {"opro": operator}).lap(2)
    assert len(operator.seen) == 1
    row, = lap.steps
    assert row.step.id == "round/2/change/0"
    assert [(credit.position.value, credit.step.id, credit.outputs)
            for credit in row.satisfied] == [
        ("observe", "round/2/observe/0", ("selection",)),
        ("change", "round/2/change/0", ("candidate",)),
        ("experiment", "round/2/experiment/0", ("probe_scores",))]
    assert [credit.coarse for credit in row.satisfied] == [True, False, True]


def test_the_ledger_can_say_which_position_was_satisfied_by_what_evidence():
    """The standard for coverage: a position the platform cannot see inside is
    still addressable, with a step id and the names that account for it."""
    opro = Operation(name="opro", plugin="opro = tests:opro",
                     outputs=["selection", "candidate"],
                     covers={Position.OBSERVE: ["selection"],
                             Position.CHANGE: ["candidate"]})
    structure = LoopStructure(operations={Position.CHANGE: (opro,)})
    lap = runner(structure, {"opro": record(selection=["0"], candidate={})}).lap(1)
    rendered = lap.to_dict()
    assert rendered["satisfied"] == [
        {"step": "round/1/observe/0", "position": "observe", "operation": "opro",
         "outputs": ["selection"], "anchored_at": "change", "coarse": True},
        {"step": "round/1/change/0", "position": "change", "operation": "opro",
         "outputs": ["candidate"], "anchored_at": "change", "coarse": False}]
    assert rendered["free_positions"] == ["observe->change", "change->experiment",
                                          "experiment", "experiment->observe"]


def test_a_fine_grained_lap_credits_each_step_to_its_own_position():
    structure = LoopStructure(operations={
        Position.OBSERVE: (op("rollout", outputs=["rollout"]),),
        Position.CHANGE: (op("mutate", inputs=["rollout"], outputs=["candidate"]),)})
    lap = runner(structure, {"rollout": record(rollout={}),
                             "mutate": record(candidate={})}).lap(1)
    assert [(credit.position.value, credit.coarse) for credit in lap.satisfied()] == [
        ("observe", False), ("change", False)]
    assert lap.free_positions() == (Position.OBSERVE_TO_CHANGE,
                                     Position.CHANGE_TO_EXPERIMENT,
                                     Position.EXPERIMENT,
                                     Position.EXPERIMENT_TO_OBSERVE)


def test_a_position_nobody_performed_settles_nothing():
    """A person's position with no desk is reached and not done, so it stays
    unsettled rather than being credited to a step that did not run."""
    structure = LoopStructure(operations={
        Position.EXPERIMENT_TO_OBSERVE: (human_operation("deploy"),)})
    lap = runner(structure, {}).lap(1)
    assert lap.satisfied() == ()
    assert Position.EXPERIMENT_TO_OBSERVE in lap.free_positions()


# ------------------------------------- a layer is an operation, executed as one
def test_a_layer_operation_is_executed_once_and_covers_the_cycle_below_it():
    inner = LoopStructure(operations={
        Position.OBSERVE: (op("read_trajectory", outputs=["trajectory"]),),
        Position.CHANGE: (op("retune", inputs=["trajectory"], outputs=["policy"]),)})
    layer = layer_operation("upper", inner, outputs=["policy"])
    structure = LoopStructure(operations={Position.CHANGE: (layer,)})
    operators = {"read_trajectory": record(trajectory=["round 1"]),
                 "retune": record(policy={"select": "ahe_latest"})}
    lap = runner(structure, operators).lap(3)
    row, = lap.steps
    assert [credit.position.value for credit in row.satisfied] == [
        "observe", "change", "experiment"]
    assert [nested.step.id for nested in row.nested] == [
        "round/3/change/0/round/3/observe/0", "round/3/change/0/round/3/change/0"]
    assert lap.carried["policy"] == {"select": "ahe_latest"}
    # One agent layer over the cycle below, through the same contract: the
    # outcome is shaped like any plugin's, and the inner lap's own steps are
    # credited to their own positions, so a layer is accountable at both levels.
    assert row.performer is Performer.PLUGIN and row.operation == "upper"
    assert all(isinstance(credit, PositionCredit) for credit in row.satisfied)
    assert [credit.position.value for nested in row.nested
            for credit in nested.satisfied] == ["observe", "change"]


# ---------------------------------------------- a host can end a lap early
def test_a_host_can_stop_a_lap_and_the_steps_that_ran_are_still_recorded():
    """A guardrail that refuses a candidate has settled the lap; the remaining
    positions would spend a budget on something already discarded."""
    def after_step(outcome):
        if outcome.operation == "novelty":
            raise StopLap("novelty rejected: identical to generation 3")
        return None

    structure = LoopStructure(operations={
        Position.CHANGE: (op("mutate", outputs=["candidate"]),),
        Position.CHANGE_TO_EXPERIMENT: (op("novelty", inputs=["candidate"],
                                           outputs=["novelty"]),),
        Position.EXPERIMENT_TO_OBSERVE: (op("gate", outputs=["gate"]),)})
    operators = {"mutate": record(candidate={}), "novelty": record(novelty={}),
                 "gate": record(gate={})}
    lap = runner(structure, operators, after_step=after_step).lap(1)
    assert lap.stopped == "novelty rejected: identical to generation 3"
    assert [row.operation for row in lap.steps] == ["mutate", "novelty"]
    assert operators["gate"].seen == []
    assert lap.to_dict()["stopped"] == lap.stopped


def test_an_operation_can_stop_its_own_lap():
    structure = LoopStructure(operations={
        Position.CHANGE: (op("mutate", outputs=["candidate"]),),
        Position.EXPERIMENT_TO_OBSERVE: (op("gate", outputs=["gate"]),)})

    def refuse(ctx):
        raise StopLap("the surface forbids solver/../evaluator.json")

    lap = runner(structure, {"mutate": refuse, "gate": record(gate={})}).lap(1)
    assert lap.steps == () and "surface forbids" in lap.stopped


def test_a_stopped_nested_cycle_stops_the_lap_above_it():
    inner = LoopStructure(operations={Position.CHANGE: (op("retune", outputs=["policy"]),)})
    structure = LoopStructure(operations={
        Position.CHANGE: (newloop_operation("layer", inner, outputs=["policy"]),),
        Position.EXPERIMENT_TO_OBSERVE: (op("gate", outputs=["gate"]),)})

    def refuse(ctx):
        raise StopLap("the lower loop had nothing to retune")

    operators = {"retune": refuse, "gate": record(gate={})}
    lap = runner(structure, operators).lap(1)
    assert lap.steps == ()
    assert "nothing to retune" in lap.stopped
    assert operators["gate"].seen == []


def test_a_lap_that_was_not_stopped_says_so_plainly():
    structure = LoopStructure(operations={Position.CHANGE: (op("mutate", outputs=["c"]),)})
    assert runner(structure, {"mutate": record(c=1)}).lap(1).stopped == ""


def test_the_host_is_told_which_step_is_about_to_run():
    """An operation that stages a version of its own inside its own call cannot
    be asked to hand the step id back out, so the host is told beforehand."""
    announced = []
    inner = LoopStructure(operations={Position.CHANGE: (op("retune", outputs=["policy"]),)})
    structure = LoopStructure(operations={
        Position.OBSERVE: (op("select", outputs=["parents"]),),
        Position.CHANGE: (newloop_operation("layer", inner, outputs=["policy"]),)})
    operators = {"select": record(parents=[]), "retune": record(policy={})}
    runner(structure, operators,
           before_step=lambda step, operation: announced.append(
               (step.id, operation.name))).lap(1)
    assert announced == [("round/1/observe/0", "select"),
                         ("round/1/change/0", "layer"),
                         ("round/1/change/0/round/1/change/0", "retune")]


# ------------------------------- the algorithm package no longer walks the loop
HARNESS = PACKAGE / "run_algorithm.py"


def test_the_algorithm_package_reaches_the_loop_through_the_platform():
    """The file that had to invent a runner is now a caller of one. If it goes
    back to walking the positions itself, the contract has stopped carrying
    something it needs and this test is where that shows."""
    source = HARNESS.read_text(encoding="utf-8")
    assert "from multivac_rsi import loop_runner as lr" in source
    assert "lr.LoopRunner(" in source
    assert "lr.StopLap(" in source
    # No walk of its own, and no second resolver.
    assert "for step in structure.steps(" not in source
    assert "pr.resolve(" not in source
    assert "OPERATOR_GROUP = lr.OPERATION_GROUP" in source


@pytest.mark.parametrize("name", sorted(path.name for path in PACKAGE.glob("*.json")))
def test_every_committed_algorithm_config_parses_and_resolves(name):
    """Four recipes written against three other projects' shapes, read by the
    platform's own parser and resolved in the platform's own group."""
    raw = json.loads((PACKAGE / name).read_text(encoding="utf-8"))
    structure = parse_declared_loop(raw["loop"])
    assert structure.unproduced_inputs() == ()
    loaded = resolve_operations(structure, package_root=PACKAGE)
    assert loaded and all(callable(value) for value in loaded.values())
    for position in structure.filled():
        for operation in structure.at(position):
            assert selection_name(operation.plugin) in loaded or operation.is_newloop


def test_opro_now_says_it_covers_the_positions_it_was_already_working_in():
    """Its own configuration note used to say it could not: 'the observe fill
    and the experiment fill are empty although OPRO does observe and does
    experiment'."""
    raw = json.loads((PACKAGE / "flashrsi_opro.json").read_text(encoding="utf-8"))
    structure = parse_declared_loop(raw["loop"])
    opro, = structure.at(Position.CHANGE)
    assert opro.covers == {Position.OBSERVE: ("selection",),
                           Position.CHANGE: ("candidate",),
                           Position.EXPERIMENT: ("probe_scores",)}
    assert structure.covered_positions() == (Position.OBSERVE, Position.EXPERIMENT)
    assert structure.free_positions() == (Position.OBSERVE_TO_CHANGE,
                                           Position.CHANGE_TO_EXPERIMENT)
    assert len(structure.steps(1)) == 3  # opro once, then gate and record


def test_the_layered_config_is_one_more_agent_layer_and_nothing_else():
    """A layer stack is one run per layer -- child runs, boundary held and
    released, activations. This is the designed path: one operation."""
    raw = json.loads((PACKAGE / "rsihub_hill_climb_layered.json")
                     .read_text(encoding="utf-8"))
    structure = parse_declared_loop(raw["loop"])
    assert structure.depth == 2
    (position, layer), = structure.coarse_operations()
    assert position is Position.CHANGE and layer.is_newloop
    assert layer.covers == {Position.CHANGE: ("candidate",),
                            Position.EXPERIMENT: ("gate",)}
    # The lower cycle is the hill-climb recipe, unchanged.
    lower = layer.newloop
    assert [op.name for op in lower.at(Position.OBSERVE)] == [
        "select", "rollout", "analyze"]
    assert [step.id for step in structure.steps(2)] == [
        "round/2/observe/0", "round/2/change/0"]
    assert [step.id for step in lower.steps(2, path="round/2/change/0")][:2] == [
        "round/2/change/0/round/2/observe/0", "round/2/change/0/round/2/observe/1"]
