"""The improvement loop is three blocks and six definable positions."""
from __future__ import annotations

from pathlib import Path

import pytest

from rsiplat.loop_operations.layer import ScheduleActivation, StalledActivation
from rsiplat.loop_structure import (
    AGENT_DECLARATION,
    CONNECTIONS,
    CYCLE_ORDER,
    FILLS,
    FRAMEWORK_OWNED_OUTPUT,
    FRAMEWORK_OWNED_POSITION,
    LEGACY_VIEW_KEYS,
    RSIHUB_STAGE_POSITIONS,
    SCHEMA_VERSION,
    Block,
    LoopStructure,
    LoopStructureError,
    Operation,
    Performer,
    Placement,
    Position,
    Step,
    Unoccupied,
    Vacancy,
    agent_operation,
    from_stages,
    human_operation,
    layer_operation,
    newloop_operation,
    parse_declared_loop,
    require_total,
    stage_position,
    widen_boundary_view,
)


def total(**positions):
    """A declaration of all six positions, the unnamed ones deliberately empty.

    Every test that goes through ``parse_declared_loop`` needs one, because a
    configuration that leaves a position out is refused. The reasons here are
    the test's own -- a real configuration's are about what its algorithm does.
    """
    rows = dict(positions)
    for position in CYCLE_ORDER:
        if position.value in rows:
            continue
        rows[position.value] = (
            {"framework": "the harness evaluates the candidate"}
            if position is FRAMEWORK_OWNED_POSITION
            else {"nobody": "nothing in this test acts here"})
    return rows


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


# --------------------------------------- freedom is declared, not inferred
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
        Position.EXPERIMENT: (op("rollout", inputs=("candidate",), outputs=("scores",)),)},
        available=("candidate",))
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
def test_rsihubs_nine_stages_land_in_five_positions_and_the_sixth_is_the_finding():
    """Three of these were wrong until a run showed the consequence."""
    assert len(RSIHUB_STAGE_POSITIONS) == 9
    assert stage_position("select") is Position.OBSERVE
    assert stage_position("analyze") is Position.OBSERVE
    assert stage_position("mutate") is Position.CHANGE
    assert stage_position("novelty") is Position.CHANGE_TO_EXPERIMENT
    assert stage_position("gate") is Position.EXPERIMENT_TO_OBSERVE
    assert stage_position("record") is Position.EXPERIMENT_TO_OBSERVE

    # rollout produces the evidence analyze and mutate consume, so it cannot
    # sit after the mutation it is supposed to inform.
    assert stage_position("rollout") is Position.OBSERVE
    # validate is one phase with novelty, on the uncommitted diff.
    assert stage_position("validate") is Position.CHANGE_TO_EXPERIMENT
    # reflect comes after the certified score, so it closes its own lap.
    assert stage_position("reflect") is Position.EXPERIMENT_TO_OBSERVE

    assert set(RSIHUB_STAGE_POSITIONS.values()) <= set(CYCLE_ORDER)
    uncovered = set(CYCLE_ORDER) - set(RSIHUB_STAGE_POSITIONS.values())
    assert uncovered == {Position.EXPERIMENT, Position.OBSERVE_TO_CHANGE}, (
        "the nine fill four of the six, and the two remainders are different "
        "things: EXPERIMENT is framework-owned, and observe->change is simply "
        "not named by any stage")
    assert FRAMEWORK_OWNED_POSITION is Position.EXPERIMENT, (
        "nothing an operator declares fills EXPERIMENT; evaluating the candidate "
        "is framework-owned there and is a stage name in neither RSIHub nor "
        "FlashRSI")


def test_rollout_comes_before_the_analysis_that_reads_it():
    """The table error, as the thing it broke rather than as a position."""
    recipe = from_stages({"rollout": op("rollout", outputs=("rollout",)),
                          "analyze": op("analyze", inputs=("rollout",),
                                        outputs=("feedback",)),
                          "mutate": op("mutate", inputs=("feedback",))})
    assert [s.operation for s in recipe.steps(1)] == ["rollout", "analyze", "mutate"]
    assert recipe.unproduced_inputs() == ()


def test_the_analysis_cannot_be_scheduled_before_the_evidence_it_consumes():
    """What ran clean for three rounds and observed nothing is now refused."""
    with pytest.raises(LoopStructureError) as error:
        LoopStructure(operations={
            Position.OBSERVE: (op("analyze", inputs=("rollout",)),),
            Position.EXPERIMENT: (op("rollout", outputs=("rollout",)),)})
    assert "'analyze' at observe wants 'rollout'" in str(error.value)
    assert "produced at experiment/0 -- later in the same lap" in str(error.value)
    assert "runs clean and observes nothing" in str(error.value)


def test_order_within_one_position_is_checked_too():
    ok = from_stages({"rollout": op("r", outputs=("rollout",)),
                      "analyze": op("a", inputs=("rollout",))})
    assert ok.at(Position.OBSERVE)[0].name == "r"
    with pytest.raises(LoopStructureError, match="later in the same lap"):
        from_stages({"analyze": op("a", inputs=("rollout",)),
                     "rollout": op("r", outputs=("rollout",))})


def test_an_input_nothing_produces_is_named_differently_from_one_produced_late():
    with pytest.raises(LoopStructureError, match="which nothing here produces"):
        LoopStructure(operations={Position.CHANGE: (op("mutate", inputs=("feedback",)),)})


def test_a_name_in_hand_when_the_lap_begins_is_declared_rather_than_assumed():
    """Handed over from outside the loop, or left by the previous lap."""
    structure = LoopStructure(
        operations={Position.CHANGE_TO_EXPERIMENT: (
            op("deploy", inputs=("candidate", "last_verdict")),)},
        available=("candidate", "last_verdict"))
    assert structure.unproduced_inputs() == ()
    assert LoopStructure.from_dict(structure.to_dict()).available == (
        "candidate", "last_verdict")
    assert structure.to_dict()["available"] == ["candidate", "last_verdict"]


def test_an_empty_structure_declares_nothing_available_and_is_still_todays_behaviour():
    assert LoopStructure.empty().available == ()
    assert "available" not in LoopStructure.empty().to_dict()


def test_a_partly_scheduled_loop_says_which_positions_nobody_has_spoken_for():
    """What a partial declaration can and cannot be asked.

    ``free_positions`` used to answer this and was wrong to: it reported every
    unfilled position as free, which conflated "the algorithm does nothing
    here" with "nobody said". Free is now declared, so a structure that
    declares nothing about four positions has no free positions at all -- it
    has four it has not accounted for.
    """
    structure = LoopStructure(operations={Position.CHANGE: (op("mutate"),),
                                          Position.EXPERIMENT_TO_OBSERVE: (op("gate"),)})
    assert not structure.is_agent_driven
    assert structure.free_positions() == ()
    assert structure.missing_positions() == (
        Position.OBSERVE, Position.OBSERVE_TO_CHANGE, Position.CHANGE_TO_EXPERIMENT,
        Position.EXPERIMENT)
    assert not structure.is_total
    assert LoopStructure.empty().free_positions() == ()
    assert LoopStructure.empty().missing_positions() == CYCLE_ORDER
    assert structure.with_operations(Position.CHANGE, ()).missing_positions() == \
        tuple(p for p in CYCLE_ORDER if p is not Position.EXPERIMENT_TO_OBSERVE)


def test_process_placement_is_declarable_and_refused_at_the_step():
    """Kept so configurations deserialise, and refused so it is not a capability.

    The name count below is weaker than it looks: ``loop_runner`` reads
    ``operation.placement.value`` without naming the class, so "no other module
    mentions Placement" was true while the runner was already reading it. The
    refusal itself is the assertion that matters, so it is made first.
    """
    from rsiplat.loop_runner import LoopRunError, LoopRunner

    structure = LoopStructure(operations={
        Position.CHANGE: (op("mutate", placement=Placement.PROCESS),)})
    step, = structure.steps(1)
    operation, = structure.operations[Position.CHANGE]
    with pytest.raises(LoopRunError, match="only inline is implemented"):
        LoopRunner(structure=structure, operations={}).perform(step, operation, {})

    source = (Path(__file__).parents[1] / "src" / "rsiplat" / "loop_structure.py") \
        .read_text(encoding="utf-8")
    assert "implemented nowhere" in source
    assert "refuses it" in source, (
        "the docstring must say the runner refuses PROCESS, not that it runs inline")
    users = [path.name for path in
             (Path(__file__).parents[1] / "src" / "rsiplat").rglob("*.py")
             if "Placement" in path.read_text(encoding="utf-8")]
    assert users == ["loop_structure.py"], (
        "if another module now names Placement, check whether PROCESS became real")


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
        "pick_parent", "run_it", "edit_prompt", "drop_near_duplicates",
        "accept_if_better"], "rollout is in the observe fill, before the mutation"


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


# ------------------------------------------- the loop as a configuration writes it
def test_a_configured_loop_is_named_by_position_or_by_stage():
    """The same loop in both vocabularies is the same declaration.

    The stage form needs ``positions`` beside it to be total, because the nine
    stage names reach four of the six and have no word for the other two. What
    comes out is identical, which is the whole claim: a stage is a naming
    convention for a position and not a second mechanism.
    """
    rest = total()
    rest.pop("change")
    positions = parse_declared_loop(
        {"schema_version": SCHEMA_VERSION,
         "positions": total(change=[{"name": "mutate", "plugin": "p"}])})
    stages = parse_declared_loop(
        {"schema_version": SCHEMA_VERSION,
         "stages": {"mutate": [{"name": "mutate", "plugin": "p"}]},
         "positions": rest})
    assert positions.to_dict() == stages.to_dict()
    assert stages.at(Position.CHANGE)[0].name == "mutate"
    assert positions.is_total and stages.is_total


def test_naming_both_vocabularies_is_refused_rather_than_one_winning():
    """Still refused, and for the reason it always was: the same operation
    placed twice, with the winner depending on the read order. Beside
    ``stages``, ``positions`` holds only the forms that place nothing."""
    with pytest.raises(LoopStructureError, match="by position or by stage"):
        parse_declared_loop({"positions": {"change": []}, "stages": {"mutate": []}})
    with pytest.raises(LoopStructureError, match="by position or by stage"):
        parse_declared_loop({"positions": {"change": [{"name": "m", "plugin": "p"}]},
                             "stages": {"mutate": [{"name": "m", "plugin": "p"}]}})


def test_a_stage_named_loop_keeps_its_note_and_available_names():
    rest = total()
    rest.pop("observe")
    structure = parse_declared_loop(
        {"stages": {"analyze": [{"name": "analyze", "plugin": "p",
                                 "inputs": ["rollout"], "outputs": ["observation"]}]},
         "positions": rest,
         "available": ["rollout"], "note": "left by the previous lap"})
    assert structure.available == ("rollout",)
    assert structure.note == "left by the previous lap"


@pytest.mark.parametrize("raw,message", [
    ({"stages": {"deploy": []}}, "name the position instead"),
    ({"stages": {"mutate": {"name": "mutate"}}}, "holds a list"),
    ({"stages": {}, "retries": 2}, "declares what nothing reads"),
    ({"stages": {}, "schema_version": "v2"}, "unsupported loop schema_version"),
    ("not an object", "a JSON object"),
])
def test_a_configured_loop_refuses_what_it_cannot_place(raw, message):
    with pytest.raises(LoopStructureError, match=message):
        parse_declared_loop(raw)


def test_a_stage_named_loop_is_checked_for_what_it_consumes_like_any_other():
    """The order the stages are given in is the order within the position, so a
    recipe that analyses before it rolls out is refused here too.

    Refused before totality is even looked at: a loop that consumes evidence it
    has not gathered is wrong whether or not it declared all six positions, and
    a message about a missing position would hide that.
    """
    with pytest.raises(LoopStructureError, match="later in the same lap"):
        parse_declared_loop(
            {"stages": {"analyze": [{"name": "analyze", "plugin": "a",
                                     "inputs": ["rollout"], "outputs": ["observation"]}],
                        "rollout": [{"name": "rollout", "plugin": "r",
                                     "outputs": ["rollout"]}]}})


# ------------------------------------------ positions is a total declaration
def test_a_configuration_that_omits_a_position_is_refused_by_name():
    """The whole of Stage A: an omission is not a statement, so it is refused,
    and the refusal names what was left out rather than a count."""
    with pytest.raises(LoopStructureError) as raised:
        parse_declared_loop({"positions": {"change": [{"name": "m", "plugin": "p"}]}})
    message = str(raised.value)
    for position in CYCLE_ORDER:
        if position is not Position.CHANGE:
            assert position.value in message, position
    assert "5 of the six" in message
    # And the thing it replaces is spelled out, so a reader of the refusal
    # learns why an omission is not allowed to mean anything.
    assert "three different things" in message


def test_the_three_forms_a_position_takes():
    structure = parse_declared_loop({"positions": {
        "observe": [{"name": "rollout", "plugin": "p", "outputs": ["rollout"]}],
        "observe->change": {"nobody": "this algorithm has no hand-off step"},
        "change": [{"name": "mutate", "plugin": "p", "inputs": ["rollout"],
                    "outputs": ["candidate"]}],
        "change->experiment": AGENT_DECLARATION,
        "experiment": {"framework": "the harness evaluates the candidate"},
        "experiment->observe": {"nobody": "nothing is absorbed here"}}})
    assert structure.is_total and structure.missing_positions() == ()
    # free is now exactly what was declared nobody -- not experiment, whose
    # work is real, and not the position handed to the Agent.
    assert structure.free_positions() == (Position.OBSERVE_TO_CHANGE,
                                          Position.EXPERIMENT_TO_OBSERVE)
    assert structure.reason_for(Position.OBSERVE_TO_CHANGE) == (
        "this algorithm has no hand-off step")
    assert structure.agent_positions == (Position.CHANGE_TO_EXPERIMENT,)
    assert structure.unoccupied[Position.EXPERIMENT] == Unoccupied(
        vacancy=Vacancy.FRAMEWORK, reason="the harness evaluates the candidate")
    assert [p.value for p in structure.declared_positions()] == [
        p.value for p in CYCLE_ORDER]


def test_agent_drives_answers_from_the_declaration_and_not_from_an_absence():
    structure = parse_declared_loop({"positions": total(
        change=[{"name": "mutate", "plugin": "p"}],
        **{"observe->change": AGENT_DECLARATION})})
    assert structure.agent_drives(Position.OBSERVE_TO_CHANGE)
    assert not structure.agent_drives(Position.CHANGE)
    # Declared nobody is not the Agent, which is the distinction that did not
    # exist: both used to answer true here.
    assert not structure.agent_drives(Position.OBSERVE)
    assert not structure.agent_drives(Position.EXPERIMENT)
    assert Position.OBSERVE in structure.free_positions()
    # A named operation the Agent performs is the same statement with work
    # attached, so it answers the same way.
    named = LoopStructure(operations={Position.CHANGE: (agent_operation("measure"),)})
    assert named.agent_drives(Position.CHANGE)
    mixed = LoopStructure(operations={
        Position.CHANGE: (agent_operation("measure"), op("mutate"))})
    assert not mixed.agent_drives(Position.CHANGE), (
        "a position the Agent shares with a plugin is not wholly the Agent's")


def test_an_agent_declared_position_is_a_step_the_runner_reaches():
    """The point of declaring it: the Agent's work is inside the structure.

    No desk exists yet, so the step records ``performed=False`` -- but it
    records *something*, and says whose the position is. Before this the Agent
    acted after the loop finished and the structure accounted for none of it.
    """
    from rsiplat.loop_runner import LoopRunner

    structure = parse_declared_loop({"positions": total(
        change=[{"name": "mutate", "plugin": "mutate = tests:m"}],
        **{"observe->change": AGENT_DECLARATION})})
    step, = [s for s in structure.steps(1)
             if s.position is Position.OBSERVE_TO_CHANGE]
    assert step.performer is Performer.AGENT and step.operation == "agent"
    assert step.id == "round/1/observe->change/0"
    operation = structure.operation_at(Position.OBSERVE_TO_CHANGE, 0)
    assert operation.performer is Performer.AGENT
    assert operation.plugin == "" and operation.outputs == ()
    outcome = LoopRunner(structure, operations={}).perform(step, operation, {})
    assert outcome.performed is False
    # The note names what this caller did, not a missing feature: loop_host
    # passes a desk on the main path, so a row saying this came from a runner
    # built without one -- as this test's LoopRunner is.
    assert outcome.note == ("this position is the Agent's and no desk was passed "
                            "to this runner; pass outside_desk= to execute it")
    # Nothing to resolve: the Agent is not a selection in the group.
    from rsiplat.loop_runner import declared_selections
    assert declared_selections(structure) == ("mutate = tests:m",)


def test_a_total_declaration_round_trips_through_configuration():
    raw = {"positions": total(
        change=[{"name": "mutate", "plugin": "p", "outputs": ["candidate"]}],
        **{"change->experiment": AGENT_DECLARATION})}
    structure = parse_declared_loop(raw)
    again = LoopStructure.from_dict(structure.to_dict())
    assert again == structure and again.to_dict() == structure.to_dict()
    assert parse_declared_loop(structure.to_dict()).is_total, (
        "run_config stores to_dict() and reads it back, so a reason that did "
        "not survive the round trip would be a reason nothing could read")
    rendered = structure.to_dict()["positions"]
    assert rendered["change->experiment"] == {"performer": "agent"}
    assert rendered["experiment"] == {
        "framework": "the harness evaluates the candidate"}
    assert list(rendered) == [p.value for p in CYCLE_ORDER], (
        "cycle order, so a reader sees a lap and not a dictionary")


@pytest.mark.parametrize("declared,message", [
    ([], "holds an empty list"),
    ({"nobody": "   "}, "records why"),
    ({"nobody": 3}, "the reason, as a string"),
    ({"framework": "x"}, "experiment's declaration alone"),
    ({"performer": "human"}, "only 'agent' is a performer"),
    ({"performer": "plugin"}, "only 'agent' is a performer"),
    ({"performer": "agent", "plugin": "p"}, "declares a performer and also"),
    ({"nobody": "a", "framework": "b"}, "exactly one of"),
    ({}, "exactly one of"),
    ("agent", "holds a list of operations"),
])
def test_a_declared_position_refuses_what_it_cannot_read(declared, message):
    with pytest.raises(LoopStructureError, match=message):
        LoopStructure.from_dict({"positions": {"change": declared}})


def test_the_framework_is_the_declaration_of_one_position_and_nobody_is_not():
    """Two refusals from one fact: the harness evaluates the candidate at
    EXPERIMENT in every lap, and nowhere else."""
    with pytest.raises(LoopStructureError, match="is not true of it"):
        LoopStructure.from_dict({"positions": {"experiment": {"nobody": "x"}}})
    with pytest.raises(LoopStructureError, match="the verdict is its own"):
        LoopStructure.from_dict({"positions": {"experiment": AGENT_DECLARATION}})
    ok = LoopStructure.from_dict({"positions": {
        "experiment": {"framework": "the harness evaluates and bills it"}}})
    assert ok.free_positions() == (), "the framework is somebody, so not free"
    assert not ok.agent_drives(Position.EXPERIMENT)


def test_a_position_is_declared_once():
    with pytest.raises(LoopStructureError, match="declared both"):
        LoopStructure(operations={Position.CHANGE: (op("mutate"),)},
                      unoccupied={Position.CHANGE: Unoccupied(Vacancy.NOBODY, "x")})
    with pytest.raises(LoopStructureError, match="covers it"):
        LoopStructure.from_dict({"positions": {
            "change": [{"name": "opro", "plugin": "p", "outputs": ["a", "b"],
                        "covers": {"change": ["a"], "observe": ["b"]}}],
            "observe": {"nobody": "x"}}})


def test_a_coarse_operation_makes_a_declaration_total_without_naming_positions():
    """FlashRSI's live case: one operation, three positions accounted for."""
    structure = parse_declared_loop({"positions": {
        "change": [{"name": "evolve", "plugin": "p",
                    "outputs": ["population", "candidate", "probes"],
                    "covers": {"observe": ["population"],
                               "change": ["candidate"],
                               "experiment": ["probes"]}}],
        "observe->change": {"nobody": "the hand-off is inside evolve()"},
        "change->experiment": {"nobody": "no pre-promotion guard"},
        "experiment->observe": {"nobody": "no archive to write"}}})
    assert structure.is_total
    assert len(structure.steps(1)) == 1
    assert structure.free_positions() == tuple(CONNECTIONS)


def test_a_nested_cycle_is_total_too():
    """A newloop is another whole cycle, so the same three intents collide in
    it and the same declaration settles them."""
    lower = {"positions": total(
        change=[{"name": "retune", "plugin": "p", "outputs": ["policy"]}])}
    upper = {"positions": total(
        change=[{"name": "layer", "newloop": lower, "outputs": ["policy"],
                 "covers": {"change": ["policy"], "experiment": ["policy"]}}])}
    upper["positions"].pop("experiment")
    structure = parse_declared_loop(upper)
    assert structure.depth == 2 and structure.is_total
    del lower["positions"]["change->experiment"]
    with pytest.raises(LoopStructureError, match="the newloop of layer at change"):
        parse_declared_loop(upper)


def test_require_total_is_the_configuration_boundary_and_not_the_dataclass():
    """``empty()`` and ``with_operations`` build partial structures on purpose:
    the undivided loop is a real thing to express, and it is not a
    configuration that forgot five positions."""
    partial = LoopStructure.empty().with_operations(Position.CHANGE, [op("mutate")])
    assert not partial.is_total
    with pytest.raises(LoopStructureError, match="does not declare"):
        require_total(partial)
    assert LoopStructure.from_dict(partial.to_dict()) == partial, (
        "from_dict reads nested and stored structures, so it does not gate"
    )


# ------------------------------- one operation covering more than one position
def covered(name, **kwargs):
    kwargs.setdefault("plugin", f"plugins:{name}")
    return Operation(name=name, **kwargs)


def test_one_operation_can_declare_the_positions_it_covers():
    """OPRO is the live case: its baseline evaluation, its re-ranking selection
    and its 1600 probe evaluations are all inside one change operation, so it
    does observe and does experiment -- as one unit of work."""
    opro = covered("opro", outputs=["probes", "candidate", "scores"],
                   covers={Position.OBSERVE: ["probes"],
                           Position.CHANGE: ["candidate"],
                           Position.EXPERIMENT: ["scores"]})
    structure = LoopStructure(operations={Position.CHANGE: (opro,)})
    assert structure.at(Position.CHANGE) == (opro,)
    # One operation, so one step: covering is not three executions.
    assert [step.id for step in structure.steps(1)] == ["round/1/change/0"]
    assert structure.covered_positions() == (Position.OBSERVE, Position.EXPERIMENT)
    assert structure.coarse_operations() == ((Position.CHANGE, opro),)


def test_a_covered_position_is_not_free_and_a_declared_empty_one_is():
    """The two meanings 'empty' used to carry, told apart by what is declared.

    ``covers`` told the first pair apart -- *an algorithm is already doing this
    from elsewhere* against *nobody is here*. The declaration tells the second
    pair apart: *nobody is here* against *the Agent is*.
    """
    opro = covered("opro", outputs=["probes", "candidate"],
                   covers={Position.OBSERVE: ["probes"],
                           Position.CHANGE: ["candidate"]})
    structure = LoopStructure(
        operations={Position.CHANGE: (opro,)},
        agent_positions=(Position.CHANGE_TO_EXPERIMENT,),
        unoccupied={Position.OBSERVE_TO_CHANGE: Unoccupied(Vacancy.NOBODY, "none"),
                    Position.EXPERIMENT: Unoccupied(Vacancy.FRAMEWORK, "harness"),
                    Position.EXPERIMENT_TO_OBSERVE: Unoccupied(Vacancy.NOBODY, "none")})
    assert structure.is_total
    assert structure.free_positions() == (Position.OBSERVE_TO_CHANGE,
                                          Position.EXPERIMENT_TO_OBSERVE)
    assert not structure.agent_drives(Position.OBSERVE)
    assert not structure.agent_drives(Position.CHANGE)
    assert not structure.agent_drives(Position.EXPERIMENT)
    assert structure.agent_drives(Position.CHANGE_TO_EXPERIMENT)
    # The whole-loop boolean cannot say any of that.
    assert not structure.is_agent_driven


def test_the_fine_grained_case_needs_no_coverage_declaration():
    structure = LoopStructure(operations={
        Position.OBSERVE: (op("rollout", outputs=["rollout"]),),
        Position.CHANGE: (op("mutate", inputs=["rollout"], outputs=["candidate"]),)})
    rows = structure.coverage()
    assert sorted(p.value for p in rows) == ["change", "observe"]
    assert rows[Position.OBSERVE] == {"operations": ("rollout",),
                                      "anchor": Position.OBSERVE,
                                      "outputs": ("rollout",), "coarse": False}
    assert structure.covered_positions() == ()
    assert structure.coarse_operations() == ()


def test_an_empty_structure_declares_nothing_and_infers_nothing():
    """``empty()`` is the structural zero, and that is all it is.

    It used to carry two meanings at once -- *nothing is declared here* and
    *the agent drives the whole loop* -- and ``agent_drives`` inferred the
    second from the first, which is the conflation this stage removes one level
    up. The undivided loop is :meth:`LoopStructure.all_free`, which says so.
    ``empty()`` is for a cycle deliberately elided, as
    ``loop_operations.layer.own_level`` does for a lap another process walks.
    """
    structure = LoopStructure.empty()
    assert structure.coverage() == {}
    assert structure.free_positions() == ()
    assert structure.missing_positions() == CYCLE_ORDER
    assert not any(structure.agent_drives(p) for p in CYCLE_ORDER), (
        "nothing is declared, so nothing is anybody's -- not even by default")
    assert structure.steps(1) == ()
    # Still agent-driven, because that asks whether work is scheduled.
    assert structure.is_agent_driven


def test_all_free_is_the_undivided_loop_and_says_so():
    """What "the agent still drives" used to be inferred from an absence."""
    structure = LoopStructure.all_free()
    assert structure.is_total and structure.missing_positions() == ()
    assert structure.is_agent_driven, (
        "no position holds a list of operations, so a host still skips the "
        "loop runner exactly as it did for empty()")
    operator_positions = tuple(p for p in CYCLE_ORDER
                               if p is not FRAMEWORK_OWNED_POSITION)
    assert structure.agent_positions == operator_positions
    assert all(structure.agent_drives(p) for p in operator_positions)
    # Five, not six: the framework reaches the verdict in an agent-driven run
    # too -- the Agent decides when to submit, not what the score is.
    assert not structure.agent_drives(FRAMEWORK_OWNED_POSITION)
    assert structure.unoccupied[FRAMEWORK_OWNED_POSITION].vacancy is Vacancy.FRAMEWORK
    assert structure.free_positions() == (), "declared the Agent's is not free"
    assert [step.position for step in structure.steps(1)] == list(operator_positions)
    # It is a declaration, so it survives being stored and read back.
    assert LoopStructure.from_dict(structure.to_dict()) == structure
    assert parse_declared_loop(structure.to_dict()) == structure


def test_coverage_says_which_position_each_name_accounts_for():
    opro = covered("opro", outputs=["probes", "candidate", "scores"],
                   covers={Position.OBSERVE: ["probes"],
                           Position.CHANGE: ["candidate"],
                           Position.EXPERIMENT: ["scores"]})
    rows = LoopStructure(operations={Position.CHANGE: (opro,)}).coverage()
    assert rows[Position.OBSERVE]["outputs"] == ("probes",)
    assert rows[Position.OBSERVE]["anchor"] is Position.CHANGE
    assert rows[Position.EXPERIMENT]["operations"] == ("opro",)
    assert rows[Position.CHANGE]["anchor"] is Position.CHANGE


def test_covering_a_position_without_producing_anything_there_is_refused():
    """Otherwise a coarse-grained operation is one run() with extra words."""
    with pytest.raises(LoopStructureError, match="accounts for nothing there"):
        covered("opro", outputs=["candidate"],
                covers={Position.CHANGE: ["candidate"], Position.OBSERVE: []})


def test_covering_a_position_with_a_name_it_does_not_produce_is_refused():
    with pytest.raises(LoopStructureError, match="does not declare as an output"):
        covered("opro", outputs=["candidate"],
                covers={Position.CHANGE: ["candidate"],
                        Position.OBSERVE: ["observation"]})


def test_an_operation_that_covers_anything_covers_its_own_position_too():
    with pytest.raises(LoopStructureError, match="not the position it sits at"):
        LoopStructure(operations={Position.CHANGE: (
            covered("opro", outputs=["probes"],
                    covers={Position.OBSERVE: ["probes"]}),)})


def test_a_covered_position_cannot_also_be_filled():
    with pytest.raises(LoopStructureError, match="one position is the work of one"):
        LoopStructure(operations={
            Position.OBSERVE: (op("rollout", outputs=["rollout"]),),
            Position.CHANGE: (covered("opro", outputs=["probes", "candidate"],
                                      covers={Position.CHANGE: ["candidate"],
                                              Position.OBSERVE: ["probes"]}),)})


def test_two_operations_cannot_both_cover_one_position():
    with pytest.raises(LoopStructureError, match="would be satisfied twice"):
        LoopStructure(operations={
            Position.CHANGE: (covered("first", outputs=["a", "b"],
                                      covers={Position.CHANGE: ["a"],
                                              Position.EXPERIMENT: ["b"]}),),
            Position.EXPERIMENT_TO_OBSERVE: (
                covered("second", outputs=["c", "d"],
                        covers={Position.EXPERIMENT_TO_OBSERVE: ["c"],
                                Position.EXPERIMENT: ["d"]}),)})


def test_coverage_round_trips_through_configuration():
    opro = covered("opro", outputs=["probes", "candidate"],
                   covers={Position.OBSERVE: ["probes"],
                           Position.CHANGE: ["candidate"]})
    structure = LoopStructure(operations={Position.CHANGE: (opro,)})
    rendered = structure.to_dict()
    assert rendered["positions"]["change"][0]["covers"] == {
        "observe": ["probes"], "change": ["candidate"]}
    assert LoopStructure.from_dict(rendered).covered_positions() == (Position.OBSERVE,)


@pytest.mark.parametrize("raw,message", [
    ({"covers": ["observe"]}, "other than an object"),
    ({"covers": {"observe": "probes"}}, "other than a list"),
    ({"covers": {"nowhere": ["probes"]}}, "covers unknown position"),
])
def test_a_configured_coverage_table_refuses_what_it_cannot_read(raw, message):
    with pytest.raises(LoopStructureError, match=message):
        Operation.from_dict({"name": "opro", "plugin": "p",
                             "outputs": ["probes"], **raw})


def test_the_opro_recipe_can_now_say_what_its_configuration_could_not():
    """flashrsi_opro.json's own note: 'the observe fill and the experiment fill
    are empty although OPRO does observe and does experiment'."""
    structure = LoopStructure(operations={Position.CHANGE: (
        covered("opro", outputs=["candidate", "probe_scores", "selection"],
                covers={Position.OBSERVE: ["selection"],
                        Position.CHANGE: ["candidate"],
                        Position.EXPERIMENT: ["probe_scores"]}),),
        Position.EXPERIMENT_TO_OBSERVE: (op("gate", outputs=["gate"]),
                                         op("record", inputs=["gate"],
                                            outputs=["record"]))})
    assert structure.missing_positions() == (Position.OBSERVE_TO_CHANGE,
                                             Position.CHANGE_TO_EXPERIMENT)
    assert len(structure.steps(1)) == 3


# ---------------------------------------------- a layer is one such operation
def test_a_layer_is_an_operation_that_covers_a_cycle_and_holds_another():
    """layering is not a special mechanism, it is this same structure applied
    to another kind of object -- so it is an operation, declared like any."""
    inner = LoopStructure(operations={
        Position.OBSERVE: (op("read_trajectory", outputs=["trajectory"]),),
        Position.CHANGE: (op("retune", inputs=["trajectory"], outputs=["policy"]),)})
    layer = layer_operation("upper", inner, outputs=["policy"])
    structure = LoopStructure(operations={Position.CHANGE: (layer,)})
    assert layer.is_newloop
    assert tuple(layer.covers) == FILLS
    assert structure.covered_positions() == (Position.OBSERVE, Position.EXPERIMENT)
    assert structure.depth == 2
    assert structure.missing_positions() == tuple(p for p in CONNECTIONS), (
        "built in code and not through a configuration, so the connections are "
        "unspoken rather than declared free")
    assert len(structure.steps(1)) == 1


def test_a_layer_declares_what_it_is_answerable_for_like_any_operation():
    inner = LoopStructure(operations={Position.CHANGE: (op("retune", outputs=["policy"]),)})
    layer = layer_operation("upper", inner, outputs=["policy"],
                            covers=[Position.CHANGE, Position.EXPERIMENT])
    structure = LoopStructure(operations={Position.CHANGE: (layer,)})
    rows = structure.coverage()
    assert rows[Position.EXPERIMENT]["outputs"] == ("policy",)
    assert not structure.agent_drives(Position.OBSERVE), (
        "nothing declared observe, and an undeclared position is nobody's "
        "business to assign -- it used to answer true here")
    assert Position.OBSERVE in structure.missing_positions()
    assert LoopStructure.from_dict(structure.to_dict()).depth == 2


def test_the_framework_output_counts_as_produced_inside_the_lap():
    """An operation that reads the verdict need not call it ``available``.

    The framework-owned evaluation at EXPERIMENT deposits
    ``FRAMEWORK_OWNED_OUTPUT``, and nothing an operator declares produces it,
    so the static check used to report it missing. The only way to express a
    legitimate read was ``available``, whose meaning is "in hand when the lap
    begins" -- and it is not; it arrives mid-lap. The structure said something
    false about where the name came from.
    """
    structure = LoopStructure.from_dict({"positions": {
        "change": [{"name": "mutate", "plugin": "m = p:o.py:m",
                    "outputs": ["candidate"]}],
        "experiment->observe": [{"name": "record", "plugin": "r = p:o.py:r",
                                 "inputs": [FRAMEWORK_OWNED_OUTPUT],
                                 "outputs": ["verdict"]}]}})
    assert structure.unproduced_inputs() == ()


def test_the_framework_output_is_not_in_hand_before_the_experiment():
    """Produced at EXPERIMENT means produced there, not at the lap's start."""
    with pytest.raises(LoopStructureError):
        LoopStructure.from_dict({"positions": {
            "observe": [{"name": "analyze", "plugin": "a = p:o.py:a",
                         "inputs": [FRAMEWORK_OWNED_OUTPUT],
                         "outputs": ["analysis"]}]}})
