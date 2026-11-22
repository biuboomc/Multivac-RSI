"""An instruction, broken down into configuration -- with the check that is missing."""
from __future__ import annotations

import json

import pytest

from multivac_rsi.evidence_kind import EvidenceKind
from multivac_rsi.human_step import OutsideDesk, request_from_operation
from multivac_rsi.instruction_breakdown import (
    BREAKDOWN_PATH,
    FAITHFULNESS_COMPARISONS,
    FAITHFULNESS_UNCHECKED,
    UNCHECKED,
    Breakdown,
    BreakdownError,
    ImprovementRule,
    OutsideStep,
    front_door_prompt,
    read_breakdown,
    write_breakdown,
)
from multivac_rsi.loop_structure import LoopStructure, Performer, Position
from multivac_rsi.write_back import WriteBackMode, WriteBackTarget

INSTRUCTION = ("Get the LUT-6 mapper under the baseline on the held-out instances. "
               "Four CPUs at a time, and finish this evening.")


def sealed(**kwargs) -> Breakdown:
    fields = dict(
        instruction=INSTRUCTION,
        task_package="examples/task_packages/epfl_lut6_synthesis",
        metric="mean_lut_ratio", objective="minimize",
        counts_as_improvement=ImprovementRule(compared_to="baseline-solver",
                                              margin=0.0, split="test"),
        budget={"max_cpu_per_lease": 4})
    fields.update(kwargs)
    return Breakdown(**fields)


def deployed(**kwargs) -> Breakdown:
    return sealed(evidence=EvidenceKind.REAL_DEPLOYMENT,
                  outside_step=OutsideStep(
                      asks="map the real netlists with this solver and report the "
                           "mean LUT-6 ratio against the baseline",
                      deadline_s=7200.0),
                  **kwargs)


# ------------------------------------------------- what the configuration gets
def test_a_sealed_breakdown_renders_the_structure_the_platform_already_had():
    """A sealed run adds no operations, and now says whose the positions are.

    It used to render `empty()` and rely on "freedom is the absence of
    operations" to mean the Agent drove it. `all_free()` is that statement
    made: every operator position is declared the Agent's, and
    `is_agent_driven` -- which asks whether work is scheduled -- is unchanged.
    """
    structure = sealed().loop_structure()
    assert structure == LoopStructure.all_free()
    assert structure.is_total and structure.agent_drives('change')
    assert structure.is_agent_driven
    assert not structure.waits_on_a_person
    assert sealed().performer is None


def test_a_real_deployment_breakdown_renders_one_human_position():
    breakdown = deployed()
    assert breakdown.performer is Performer.HUMAN
    structure = breakdown.loop_structure()
    assert structure.waits_on_a_person
    position, operation = structure.human_operations()[0]
    assert position is Position.CHANGE_TO_EXPERIMENT
    assert operation.declared_by == "agent"
    assert operation.options["metric"] == "mean_lut_ratio"
    assert operation.options["deadline_s"] == 7200.0


def test_the_rendered_position_is_one_the_human_execution_path_accepts(tmp_path):
    """The two halves meet: what the breakdown renders is what the desk opens."""
    structure = deployed().loop_structure()
    position, operation = structure.human_operations()[0]
    step = next(s for s in structure.steps(1) if s.position is position)
    request = request_from_operation(operation, step, opened_at=100.0)
    assert request.evidence is EvidenceKind.REAL_DEPLOYMENT
    assert request.metric == "mean_lut_ratio" and request.objective == "minimize"
    assert request.expires_at == 100.0 + 7200.0
    desk = OutsideDesk(tmp_path)
    desk.open(request, now=lambda: 100.0)
    assert desk.pending()[0].asks.startswith("map the real netlists")


def test_an_agent_set_measure_renders_an_agent_position_not_a_human_one():
    breakdown = sealed(evidence=EvidenceKind.AGENT_SET,
                       outside_step=OutsideStep(asks="define your measure and apply it"))
    assert breakdown.performer is Performer.AGENT
    structure = breakdown.loop_structure()
    assert structure.human_operations() == (), "an agent position is not a person's"
    assert not structure.waits_on_a_person
    position, agent_op = next(iter(structure.operations.items()))
    assert position is Position.CHANGE_TO_EXPERIMENT
    assert agent_op[0].performer is Performer.AGENT
    assert agent_op[0].options["evidence_kind"] == "agent_set"


def test_a_sealed_measure_asks_nobody_and_a_reported_one_names_who():
    with pytest.raises(BreakdownError, match="sealed breakdown declares no outside step"):
        sealed(outside_step=OutsideStep(asks="watch it"))
    with pytest.raises(BreakdownError, match="reported by the human"):
        sealed(evidence=EvidenceKind.REAL_DEPLOYMENT)
    with pytest.raises(BreakdownError, match="reported by the agent"):
        sealed(evidence=EvidenceKind.AGENT_SET)


# ------------------------------------------------------ the absent check
def test_faithfulness_cannot_be_claimed_because_nothing_checks_it():
    assert sealed().faithfulness == UNCHECKED
    with pytest.raises(BreakdownError) as error:
        sealed(faithfulness="checked")
    assert FAITHFULNESS_UNCHECKED in str(error.value)


def test_the_rendered_breakdown_carries_the_admission_with_it():
    document = sealed().to_dict()
    assert document["faithfulness"] == UNCHECKED
    assert document["faithfulness_note"] == FAITHFULNESS_UNCHECKED


def test_what_a_check_would_have_to_compare_is_named_rather_than_disclaimed():
    assert len(FAITHFULNESS_COMPARISONS) == 4
    joined = " ".join(FAITHFULNESS_COMPARISONS)
    for word in ("objective", "scope", "budget", "bar"):
        assert word in joined


def test_a_breakdown_keeps_the_instruction_verbatim_for_a_check_to_be_written_against():
    assert sealed().to_dict()["instruction"] == INSTRUCTION
    with pytest.raises(BreakdownError, match="nothing a check could ever be written"):
        sealed(instruction="   ")


# ------------------------------------------------- what counts as an improvement
def test_what_counts_as_an_improvement_is_a_comparison_and_not_a_description():
    rule = ImprovementRule(compared_to="baseline-solver", margin=0.05, split="test")
    assert rule.better(1.40, 1.93, objective="minimize")
    assert not rule.better(1.90, 1.93, objective="minimize"), "0.03 does not clear 0.05"
    assert rule.better(0.70, 0.60, objective="maximize")
    assert not rule.better(0.62, 0.60, objective="maximize")


def test_a_rule_with_no_reference_or_a_negative_margin_is_refused():
    with pytest.raises(BreakdownError, match="name the reference"):
        ImprovementRule(compared_to=" ")
    with pytest.raises(BreakdownError, match="worse than the reference"):
        ImprovementRule(compared_to="baseline-solver", margin=-0.1)


def test_an_unknown_direction_is_refused_wherever_it_appears():
    with pytest.raises(BreakdownError, match="objective must be"):
        sealed(objective="lower")
    with pytest.raises(BreakdownError, match="objective must be"):
        ImprovementRule(compared_to="b").better(1.0, 2.0, objective="down")


# ----------------------------------------------------------------- rendering
def test_rendering_touches_only_fields_the_loader_already_accepts():
    base = json.loads(json.dumps({
        "schema_version": "multivac_rsi.run_config.v1",
        "package": "../task_packages/placeholder",
        "run_dir": "/runs/x",
        "compute": {"backend": "rjob", "options": {}},
        "agent": {"transport": "compute_worker", "harness": "dsh"},
        "task_setup": {"plugin": "configured", "options": {
            "evaluation": {"plugin": "solver-checker", "options": {
                "metric": {"id": "placeholder", "objective": "maximize",
                           "score": "ratio"}}},
            "final": {"candidates": ["selected"], "target": {"split": "validation"}},
            "overrides": {"budget": {"max_cpu_per_lease": 16}}}}}))
    rendered = deployed().render(base)

    options = rendered["task_setup"]["options"]
    assert rendered["package"] == "examples/task_packages/epfl_lut6_synthesis"
    assert options["evaluation"]["options"]["metric"]["id"] == "mean_lut_ratio"
    assert options["evaluation"]["options"]["metric"]["objective"] == "minimize"
    assert options["evaluation"]["options"]["metric"]["score"] == "ratio", "untouched"
    assert options["final"]["target"]["split"] == "test"
    assert "baseline-solver" in options["final"]["candidates"]
    assert options["overrides"]["budget"]["max_cpu_per_lease"] == 4
    assert set(rendered) == set(base), "no key the run-config loader would refuse"


def test_the_rendered_configuration_says_nothing_about_where_it_came_from():
    """There is no mode. A run driven this way is an ordinary run."""
    base = {"schema_version": "multivac_rsi.run_config.v1", "package": "p", "run_dir": "/r",
            "compute": {"backend": "rjob", "options": {}},
            "agent": {"transport": "compute_worker"}}
    rendered = json.dumps(deployed().render(base))
    for leak in ("instruction", "breakdown", "faithfulness", "front_door", INSTRUCTION[:20]):
        assert leak not in rendered


def test_rendering_does_not_mutate_the_base_configuration():
    base = {"schema_version": "multivac_rsi.run_config.v1", "package": "p", "run_dir": "/r",
            "compute": {"backend": "rjob", "options": {}},
            "agent": {"transport": "compute_worker"}}
    before = json.dumps(base, sort_keys=True)
    sealed().render(base)
    assert json.dumps(base, sort_keys=True) == before


# ----------------------------------------------------------------- the seam
def test_the_prompt_puts_the_instruction_first_and_adds_only_the_format():
    prompt = front_door_prompt(INSTRUCTION, task_packages=("examples/task_packages/x",))
    assert prompt.startswith(INSTRUCTION)
    assert BREAKDOWN_PATH in prompt
    assert "counts_as_improvement" in prompt and "evidence_kind" in prompt
    assert "Nothing checks this breakdown against the instruction" in prompt
    assert "examples/task_packages/x" in prompt
    for hint in ("minimize the", "you should improve", "try "):
        assert hint not in prompt


def test_an_empty_instruction_has_nothing_to_break_down():
    with pytest.raises(BreakdownError, match="no instruction"):
        front_door_prompt("   ")


def test_the_breakdown_round_trips_through_the_file_the_agent_writes(tmp_path):
    original = deployed(write_back=(WriteBackTarget(
        object_id="epfl6-solver-harness", destination="/opt/harness/solver",
        parts=("solver",), mode=WriteBackMode.COPY),))
    path = write_breakdown(tmp_path, original)
    assert path == tmp_path / BREAKDOWN_PATH

    again = read_breakdown(tmp_path)
    assert again.instruction == original.instruction
    assert again.metric == original.metric and again.objective == original.objective
    assert again.counts_as_improvement == original.counts_as_improvement
    assert again.evidence is EvidenceKind.REAL_DEPLOYMENT
    assert again.outside_step == original.outside_step
    assert again.loop_structure() == original.loop_structure()
    assert again.write_back[0].destination == "/opt/harness/solver"
    assert again.write_back[0].declared_by == "agent", "the caller stamps the declarer"


def test_a_missing_or_unreadable_breakdown_is_named_as_such(tmp_path):
    with pytest.raises(BreakdownError, match="wrote no breakdown"):
        read_breakdown(tmp_path)
    (tmp_path / ".rsi").mkdir()
    (tmp_path / BREAKDOWN_PATH).write_text("{not json", encoding="utf-8")
    with pytest.raises(BreakdownError, match="not readable JSON"):
        read_breakdown(tmp_path)


def test_a_breakdown_with_no_bar_is_refused_because_the_run_cannot_stop(tmp_path):
    (tmp_path / ".rsi").mkdir()
    (tmp_path / BREAKDOWN_PATH).write_text(json.dumps({
        "instruction": INSTRUCTION, "task_package": "p", "metric": "m",
        "objective": "minimize"}), encoding="utf-8")
    with pytest.raises(BreakdownError, match="tell better from different"):
        read_breakdown(tmp_path)


def test_a_breakdown_key_nothing_reads_is_refused(tmp_path):
    (tmp_path / ".rsi").mkdir()
    (tmp_path / BREAKDOWN_PATH).write_text(json.dumps({
        "instruction": INSTRUCTION, "task_package": "p", "metric": "m",
        "objective": "minimize",
        "counts_as_improvement": {"compared_to": "b"},
        "deadline": 60}), encoding="utf-8")
    with pytest.raises(BreakdownError, match="nothing reads: deadline"):
        read_breakdown(tmp_path)


def test_an_outside_step_that_states_only_its_position_asks_nobody_anything():
    with pytest.raises(BreakdownError, match="says what is being asked"):
        OutsideStep(asks="", position=Position.EXPERIMENT)
