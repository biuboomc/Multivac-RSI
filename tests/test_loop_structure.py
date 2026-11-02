"""The improvement loop is three blocks and six definable positions."""
from __future__ import annotations

import pytest

from rsiplat.layers import ScheduleActivation, StalledActivation
from rsiplat.loop_structure import (
    CONNECTIONS,
    CYCLE_ORDER,
    FILLS,
    LEGACY_VIEW_KEYS,
    RSIHUB_STAGE_POSITIONS,
    Block,
    LoopStructure,
    LoopStructureError,
    Operation,
    Performer,
    Placement,
    Position,
    Step,
    agent_operation,
    from_stages,
    human_operation,
    newloop_operation,
    stage_position,
    widen_boundary_view,
)


def op(name: str, **kwargs) -> Operation:
    kwargs.setdefault("plugin", f"plugins:{name}")
    return Operation(name=name, **kwargs)


def rows(*scores, verdict=None):
    out = [{"round": i + 1, "score": s} for i, s in enumerate(scores)]
    if verdict is not None and out:
        out[-1]["verdict"] = verdict
    return out


# ----------------------------------------------------------- the structure
def test_three_blocks_and_the_middle_one_is_change():
    assert [b.value for b in Block] == ["observe", "change", "experiment"]
    assert Position.CHANGE.block is Block.CHANGE
    assert "improve" not in [b.value for b in Block], (
        "the middle block produces a candidate, and the whole loop is the "
        "improvement loop")


def test_six_positions_three_fills_and_three_connections():
    assert len(FILLS) == 3 and len(CONNECTIONS) == 3
    assert set(CYCLE_ORDER) == set(FILLS) | set(CONNECTIONS)
    assert all(p.is_fill for p in FILLS) and all(p.is_connection for p in CONNECTIONS)
    assert [p.block for p in CONNECTIONS] == [None, None, None]


def test_the_last_connection_closes_the_cycle():
    assert CYCLE_ORDER[-1] is Position.EXPERIMENT_TO_OBSERVE
    assert CYCLE_ORDER == (Position.OBSERVE, Position.OBSERVE_TO_CHANGE,
                           Position.CHANGE, Position.CHANGE_TO_EXPERIMENT,
                           Position.EXPERIMENT, Position.EXPERIMENT_TO_OBSERVE)


# ---------------------------------------- freedom is the absence of operations
def test_an_empty_structure_is_todays_behaviour():
    empty = LoopStructure.empty()
    assert empty.is_agent_driven
    assert empty.filled() == () and empty.steps(1) == ()
    for position in CYCLE_ORDER:
        assert empty.at(position) == ()


def test_agent_driven_stays_first_class_rather_than_being_special_cased():
    structure = LoopStructure.empty()
    assert structure.steps(7) == (), (
        "no operation anywhere means no step is scheduled, so the agent still "
        "decides when to call eval.submit_attempt")
    with_one = structure.with_operations(Position.CHANGE, [op("mutate")])
    assert not with_one.is_agent_driven
    assert with_one.with_operations(Position.CHANGE, []).is_agent_driven, (
        "removing the operation returns the freedom, it is not a mode")


def test_a_block_with_no_fill_needs_no_agent_decides_operation():
    partial = LoopStructure.empty().with_operations(Position.CHANGE, [op("mutate")])
    assert partial.at(Position.OBSERVE) == ()
    assert [s.position for s in partial.steps(1)] == [Position.CHANGE]


# --------------------------------------------------------------- operations
def test_an_operation_is_either_a_plugin_a_newloop_an_agent_or_a_person():
    assert op("mutate").performer is Performer.PLUGIN
    assert agent_operation().performer is Performer.AGENT
    assert human_operation("a_person_reads_it").performer is Performer.HUMAN
    assert newloop_operation("upper", LoopStructure.empty()).is_newloop


def test_a_plugin_operation_names_exactly_one_of_a_plugin_or_a_newloop():
    with pytest.raises(LoopStructureError, match="not both and not neither"):
        Operation(name="x")
    with pytest.raises(LoopStructureError, match="not both and not neither"):
        Operation(name="x", plugin="p", newloop=LoopStructure.empty())
    with pytest.raises(LoopStructureError, match="names no plugin"):
        Operation(name="x", performer=Performer.AGENT, plugin="p")


def test_an_operation_declares_its_inputs_outputs_fanout_and_placement():
    rollout = op("rollout", inputs=("candidate",), outputs=("scores",), fanout=8,
                 placement=Placement.PROCESS)
    assert rollout.inputs == ("candidate",) and rollout.outputs == ("scores",)
    assert rollout.fanout == 8 and rollout.placement is Placement.PROCESS
    with pytest.raises(LoopStructureError, match="fanout"):
        op("rollout", fanout=0)


def test_two_operations_at_one_position_cannot_share_a_name():
    with pytest.raises(LoopStructureError, match="share a name"):
        LoopStructure(operations={Position.OBSERVE: (op("a"), op("a"))})


# ----------------------------------------------------------------- the steps
def test_a_step_is_identifiable_and_renders_as_a_version_can_record_it():
    step = Step(round=2, position=Position.CHANGE, index=0, operation="mutate")
    assert step.id == "round/2/change/0"
    assert Step(round=2, position=Position.EXPERIMENT_TO_OBSERVE, path="L1").id == \
        "L1/round/2/experiment->observe/0"


def test_the_steps_of_one_lap_come_in_cycle_order():
    structure = LoopStructure(operations={
        Position.EXPERIMENT: (op("rollout"), op("validate")),
        Position.OBSERVE: (op("reflect"),),
        Position.EXPERIMENT_TO_OBSERVE: (op("gate"),),
    })
    assert [s.operation for s in structure.steps(3)] == \
        ["reflect", "rollout", "validate", "gate"]
    assert structure.step_ids(3) == ("round/3/observe/0", "round/3/experiment/0",
                                     "round/3/experiment/1",
                                     "round/3/experiment->observe/0")


def test_one_step_can_be_named_and_re_run_without_the_lap():
    structure = LoopStructure(operations={
        Position.EXPERIMENT: (op("rollout", inputs=("candidate",), outputs=("scores",)),)})
    again = structure.operation_at(Position.EXPERIMENT, 0)
    assert again.inputs == ("candidate",)
    with pytest.raises(LoopStructureError, match="no operation at"):
        structure.operation_at(Position.OBSERVE, 0)


# ------------------------------------------------------------- the recursion
def test_a_newloop_is_another_whole_cycle_and_layering_is_that():
    lower = LoopStructure.empty()
    two_layer = LoopStructure(operations={
        Position.OBSERVE_TO_CHANGE: (newloop_operation("upper", lower),)})
    assert two_layer.depth == 2
    three_layer = LoopStructure(operations={
        Position.OBSERVE_TO_CHANGE: (newloop_operation("top", two_layer),)})
    assert three_layer.depth == 3, "three layers is two nestings"
    assert [p for p, _ in three_layer.newloops()] == [Position.OBSERVE_TO_CHANGE]


def test_a_single_layer_run_is_the_same_structure_with_nothing_nested():
    single = LoopStructure.empty()
    assert single.depth == 1 and single.is_agent_driven
    layered = single.with_operations(Position.OBSERVE_TO_CHANGE,
                                     [newloop_operation("upper", LoopStructure.empty())])
    assert layered.depth == 2
    assert layered.with_operations(Position.OBSERVE_TO_CHANGE, []) == single, (
        "the single-layer and two-layer arms differ by one nested operation "
        "and nothing else")


def test_a_nested_loop_round_trips_through_json():
    nested = LoopStructure(operations={
        Position.OBSERVE_TO_CHANGE: (newloop_operation(
            "upper", LoopStructure(operations={Position.CHANGE: (op("edit_harness"),)})),)})
    assert LoopStructure.from_dict(nested.to_dict()) == nested


# -------------------------------------------- stage is not a primitive
def test_rsihubs_nine_stages_land_in_the_six_positions():
    assert len(RSIHUB_STAGE_POSITIONS) == 9
    assert stage_position("select") is Position.OBSERVE
    assert stage_position("analyze") is Position.OBSERVE
    assert stage_position("reflect") is Position.OBSERVE
    assert stage_position("mutate") is Position.CHANGE
    assert stage_position("novelty") is Position.CHANGE_TO_EXPERIMENT
    assert stage_position("rollout") is Position.EXPERIMENT
    assert stage_position("validate") is Position.EXPERIMENT
    assert stage_position("gate") is Position.EXPERIMENT_TO_OBSERVE
    assert stage_position("record") is Position.EXPERIMENT_TO_OBSERVE
    assert set(RSIHUB_STAGE_POSITIONS.values()) <= set(CYCLE_ORDER)


def test_a_stage_name_outside_the_nine_says_to_name_a_position():
    with pytest.raises(LoopStructureError, match="name the position instead"):
        stage_position("deploy")


def test_a_recipe_translates_rather_than_adding_a_mechanism():
    recipe = from_stages({"select": op("pick_parent"), "mutate": op("edit_prompt"),
                          "novelty": op("drop_near_duplicates"),
                          "rollout": op("run_it"), "gate": op("accept_if_better")})
    assert recipe.at(Position.OBSERVE)[0].name == "pick_parent"
    assert recipe.at(Position.CHANGE_TO_EXPERIMENT)[0].name == "drop_near_duplicates"
    assert recipe.at(Position.EXPERIMENT_TO_OBSERVE)[0].name == "accept_if_better"
    assert [s.operation for s in recipe.steps(1)] == [
        "pick_parent", "edit_prompt", "drop_near_duplicates", "run_it", "accept_if_better"]


def test_two_algorithms_are_two_sets_of_values_for_one_configuration():
    hill_climb = from_stages({"select": op("pick_best"), "mutate": op("perturb"),
                              "rollout": op("evaluate"), "gate": op("keep_if_better")})
    opro = from_stages({"analyze": op("summarise_history"), "mutate": op("ask_optimiser"),
                        "rollout": op("evaluate")})
    assert hill_climb.filled() != opro.filled()
    assert type(hill_climb) is type(opro) is LoopStructure, (
        "no branch names either algorithm; they are two sets of values")


def test_an_unknown_position_in_a_config_is_refused():
    with pytest.raises(LoopStructureError, match="unknown loop position"):
        LoopStructure.from_dict({"positions": {"deploy": []}})
    with pytest.raises(LoopStructureError, match="nothing reads"):
        LoopStructure.from_dict({"positions": {}, "iterations": 5})


# ------------------------------------------------------- the boundary view
def test_the_boundary_view_is_widened_additively():
    narrow = {"layer": 1, "round": 4, "rounds": rows(0.3, 0.5, 0.4),
              "activations": [2], "last_activation_round": 2}
    wide = widen_boundary_view(narrow, cost={"gpu_s": 120.0},
                               step="L1/round/4/experiment->observe/0")
    for key in LEGACY_VIEW_KEYS:
        assert wide[key] == narrow[key], key
    assert wide["score_history"] == [0.3, 0.5, 0.4]
    assert wide["last_score"] == 0.4 and wide["best_score"] == 0.5
    assert wide["cost"] == {"gpu_s": 120.0}
    assert wide["step"] == "L1/round/4/experiment->observe/0"
    assert wide["last_verdict"] is None


@pytest.mark.parametrize("narrow", [
    {"round": 4, "rounds": rows(0.4, 0.3, 0.35, 0.2), "activations": [],
     "last_activation_round": 3},
    {"round": 4, "rounds": rows(0.4, 0.3, 0.35, 0.2), "activations": [2],
     "last_activation_round": None},
    {"round": 1, "rounds": [], "activations": [], "last_activation_round": None},
    {"round": 5, "rounds": rows(0.1, 0.2, 0.3, 0.4, 0.5), "activations": [1, 3],
     "last_activation_round": 3},
])
@pytest.mark.parametrize("policy", [
    ScheduleActivation(first_round=1, every=1),
    ScheduleActivation(first_round=2, every=2, max_activations=1),
    StalledActivation(patience=2, min_gap=1),
    StalledActivation(patience=1, first_round=2, min_gap=2),
])
def test_both_existing_activations_decide_the_same_on_the_widened_view(policy, narrow):
    wide = widen_boundary_view(narrow, cost={"gpu_s": 1.0}, step="round/4/x/0")
    assert policy.active(wide) == policy.active(narrow), (
        "widening is additive, so neither built-in policy may change its mind")


def test_the_last_verdict_comes_from_the_round_row_when_not_given():
    wide = widen_boundary_view({"round": 2, "rounds": rows(0.3, 0.5, verdict="accepted")})
    assert wide["last_verdict"] == "accepted"
    assert widen_boundary_view(
        {"round": 2, "rounds": rows(0.3), "verdict": "ignored"},
        last_verdict={"met": True})["last_verdict"] == {"met": True}


def test_a_view_with_no_scores_yet_widens_without_failing():
    wide = widen_boundary_view({"round": 1, "rounds": []})
    assert wide["score_history"] == [] and wide["last_score"] is None
    assert wide["best_score"] is None and wide["cost"] == {}


def test_a_step_id_is_what_a_version_records_as_produced_by(tmp_path):
    """The join between the two features, in both directions.

    Feature one refuses a version that cannot name the step that produced it,
    and until the loop is divided the round boundary is the only step there is
    to name. This asserts the two halves actually fit: a Step renders an id the
    ledger accepts, and trace() hands that id back unchanged.
    """
    from rsiplat.improvement_object import (
        ObjectDeclaration, ObjectKind, ObjectPart, PartRole, VersionLedger)

    (tmp_path / "AGENTS.md").write_text("observe, change, experiment\n", encoding="utf-8")
    declaration = ObjectDeclaration(
        object_id="l0.harness", kind=ObjectKind.HARNESS,
        parts=(ObjectPart(name="agents", role=PartRole.PROMPT, location="AGENTS.md",
                          mutable=True),))
    structure = LoopStructure(operations={Position.CHANGE: (op("mutate"),)})
    step, = structure.steps(2)
    ledger = VersionLedger(tmp_path / "objects")
    version = ledger.commit_boundary(declaration, tmp_path, produced_by=step.id)
    assert ledger.trace(version.version_id)["produced_by"] == "round/2/change/0"

    boundary = Step(round=2, position=Position.EXPERIMENT_TO_OBSERVE, path="L1")
    nested = ledger.add(declaration, declaration.scan(tmp_path),
                        produced_by=boundary.id)
    assert ledger.trace(nested.version_id)["produced_by"] == \
        "L1/round/2/experiment->observe/0"


def test_a_non_numeric_score_is_skipped_rather_than_crashing():
    wide = widen_boundary_view({"round": 3, "rounds": [
        {"round": 1, "score": None}, {"round": 2, "score": True}, {"round": 3, "score": 0.5}]})
    assert wide["score_history"] == [0.5], "None and True are not scores"


# ------------------------------------------- the positions nobody here drives
def test_an_operation_says_whether_a_person_performs_it():
    assert human_operation("deploy_it_for_real").by_a_person
    assert not op("mutate").by_a_person
    assert not agent_operation().by_a_person


def test_the_human_positions_are_found_with_the_position_they_sit_at():
    structure = LoopStructure(operations={
        Position.CHANGE: (op("mutate"),),
        Position.CHANGE_TO_EXPERIMENT: (human_operation("deploy_it_for_real"),),
        Position.EXPERIMENT: (op("rollout"),)})
    assert structure.human_operations() == (
        (Position.CHANGE_TO_EXPERIMENT, structure.at(Position.CHANGE_TO_EXPERIMENT)[0]),)
    assert structure.waits_on_a_person


def test_waiting_on_a_person_is_recursive_where_finding_the_position_is_not():
    """A nested cycle that waits makes every cycle above it wait too."""
    lower = LoopStructure(operations={
        Position.EXPERIMENT: (human_operation("observe_the_deployment"),)})
    upper = LoopStructure(operations={
        Position.CHANGE: (newloop_operation("L0", lower),)})
    assert upper.human_operations() == (), "the person is one level down"
    assert upper.waits_on_a_person, "and the upper cycle still waits for them"
    assert lower.waits_on_a_person


def test_an_all_plugin_loop_does_not_claim_to_wait_on_anyone():
    structure = LoopStructure(operations={Position.CHANGE: (op("mutate"),)})
    assert not structure.waits_on_a_person
    assert not LoopStructure.empty().waits_on_a_person


def test_a_human_position_round_trips_through_configuration():
    structure = LoopStructure(operations={
        Position.CHANGE_TO_EXPERIMENT: (human_operation(
            "deploy_it_for_real",
            options={"asks": "roll the candidate out and report the ratio",
                     "metric": "mean_lut_ratio"}),)})
    again = LoopStructure.from_dict(structure.to_dict())
    position, operation = again.human_operations()[0]
    assert position is Position.CHANGE_TO_EXPERIMENT
    assert operation.performer is Performer.HUMAN
    assert operation.options["metric"] == "mean_lut_ratio"


def test_the_performer_set_is_closed_so_outside_execution_cannot_be_a_fourth_kind():
    """Not extensible by configuration, which is why ``human`` has to carry it."""
    from pathlib import Path

    assert [p.value for p in Performer] == ["agent", "plugin", "human"]
    with pytest.raises(ValueError):
        Operation(name="x", performer="operator", plugin="p")
    with pytest.raises(ValueError):
        Operation.from_dict({"name": "x", "performer": "deployment", "plugin": "p"})
    with pytest.raises(ValueError):
        Step(round=1, position=Position.CHANGE, performer="deployment")
    pyproject = (Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert "rsiplat.performers" not in pyproject, (
        "there is no entry-point group for performers, so a deployment cannot "
        "register itself as one")
