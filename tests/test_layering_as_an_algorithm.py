"""Layering as one registered algorithm object, and the configurations that select it.

Every test here fails before layering stopped being a component of the
platform: there was no entry in ``multivac_rsi.loop_operations``, and a layer stack
was not expressible as a :class:`~multivac_rsi.loop_structure.LoopStructure` at all.
"""
import json
from pathlib import Path

import pytest

from multivac_rsi.loop_runner import OPERATION_GROUP, resolve_operations, selection_name
from multivac_rsi.loop_structure import CYCLE_ORDER, LoopStructure, Position
from multivac_rsi.plugin_reference import installed
from multivac_rsi.loop_operations.layer import (CARRIED, LAYER_OPERATION, LAYER_SETTINGS, boundary_operation,
                                           declare, layer, nested_cycle, own_level)

ROOT = Path(__file__).parents[1]


def _evaluation(path: Path) -> dict:
    """The evaluation block of a run configuration, without resolving its paths.

    ``{config_dir}`` and ``{site:...}`` placeholders are a launcher's business;
    what a layered configuration says about its *stack* -- how many layers and
    what each one's activation is -- carries none of them.
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    return ((raw.get("task_setup") or {}).get("options") or {}).get("evaluation") or {}


CONFIGS = sorted(path for path in (ROOT / "examples/run_configs").glob("*.json")
                 if _evaluation(path).get("plugin") == "layer")


# ----------------------------------------------------------- the registration
def test_the_platform_registers_layering_and_nothing_else_as_an_algorithm():
    """The group is no longer empty, and the one entry is the one deliverable.

    It is meant to stay otherwise empty: the platform provides the pipeline,
    not the methods. A second entry here would be a method shipped for the
    platform's convenience, which is a different decision from this one.
    """
    entries = {entry.name: entry.value for entry in installed(OPERATION_GROUP)}
    assert entries == {LAYER_OPERATION: "multivac_rsi.loop_operations.layer:layer"}


def test_the_registered_entry_loads_to_the_one_callable_the_contract_asks_for():
    entry, = installed(OPERATION_GROUP)
    assert entry.load() is layer
    # One mapping in. With no stack under it there is nothing to drive, and it
    # says so rather than inventing one.
    with pytest.raises(ValueError, match="layer with nothing below it"):
        layer({"step": "round/1/experiment->observe/0", "round": 1, "options": {}, "inputs": {}})


# ------------------------------------------------------------ the declaration
def test_a_layer_is_a_newloop_operation_and_the_boundary_it_acts_at():
    structure = declare([{"activation": {"plugin": "schedule"}}])
    nested = structure.at(Position.CHANGE)[0]
    assert nested.name == "L0" and nested.is_newloop and nested.plugin == ""
    # The lower run is what changes and what experiments, one level up.
    assert {position.value: list(names) for position, names in nested.covers.items()} == {
        "change": ["lower_rounds"], "experiment": ["lower_result"]}
    boundary = boundary_operation(structure)
    assert boundary.name == "L1" and boundary.plugin == LAYER_OPERATION
    # Two outputs: a layer's improvement object is the cycle below it, and a
    # cycle is not only its harness. One decision per activation, so a round
    # produces one of them and the other is None.
    assert boundary.inputs == ("lower_rounds",)
    assert boundary.outputs == ("lower_harness", "lower_loop")
    # Nothing is scheduled at these three, and `declare` builds the structure
    # in code rather than reading a configuration, so they are unspoken rather
    # than declared free -- freedom is now something a declaration states.
    assert structure.free_positions() == ()
    assert structure.missing_positions() == (Position.OBSERVE,
                                             Position.OBSERVE_TO_CHANGE,
                                             Position.CHANGE_TO_EXPERIMENT)


def test_n_layers_are_n_minus_one_nestings():
    for count in (1, 2, 3, 4):
        structure = declare([{"activation": {"plugin": "schedule"}}] * count)
        assert structure.depth == count + 1, count
        # The innermost cycle is the base task run's, and it declares every
        # operator position the Agent's -- `all_free`, not `empty`. That Agent
        # really does act there, so the declaration says it rather than leaving
        # it to be read off an absence.
        cycle = structure
        for _ in range(count):
            cycle = nested_cycle(cycle)
        assert cycle == LoopStructure.all_free()
        assert cycle.is_agent_driven, (
            "nothing holds a list of operations, so the layer host still "
            "treats the base cycle as unscheduled")
        assert cycle.agent_drives(Position.OBSERVE) and cycle.is_total


def test_the_declaration_is_resolvable_in_the_operation_group():
    """One selection, however deep the stack: the nested cycles resolve with it."""
    structure = declare([{"activation": {"plugin": "schedule"}}] * 3)
    assert sorted(resolve_operations(structure)) == [LAYER_OPERATION]
    assert selection_name(boundary_operation(structure).plugin) == LAYER_OPERATION


def test_what_a_layer_run_executes_is_its_own_level_and_nothing_below_it():
    """A stack is one process per layer, so one run walks one level.

    Executing the nested cycle here would walk the lap of a layer that is
    being walked by its own Agent in its own process. What that process
    produced arrives through ``available``, which is what ``available`` is for.
    """
    structure = declare([{"activation": {"plugin": "schedule"}}] * 3)
    level = own_level(structure)
    assert structure.depth == 4 and level.depth == 2
    assert nested_cycle(level).is_agent_driven
    assert level.available == CARRIED == ("lower_rounds", "lower_result")
    assert structure.unproduced_inputs() == () and level.unproduced_inputs() == ()
    # Same operations, same positions, same credits -- only the cycle below is
    # elided, so the declaration and what runs cannot drift.
    assert boundary_operation(level) == boundary_operation(structure)
    assert [position.value for position in level.coverage()] == [
        position.value for position in structure.coverage()]


def test_a_declaration_refuses_a_layer_setting_nothing_reads():
    with pytest.raises(ValueError, match="unknown fields: nap"):
        declare([{"nap": 1}])
    with pytest.raises(ValueError, match="layers lists the upper layers"):
        declare([])
    assert set(LAYER_SETTINGS) == {"activation", "max_turns_per_activation",
                                   "activation_timeout_s", "lower_object",
                                   "upper_write_gap", "see_upper", "configure_upper",
                                   "on_upper_exhausted", "escalate_after_absorptions", "max_unproductive_wall_s"}
    # Read, and refused rather than clamped when it cannot be: at 0 the bound on
    # how often the layer above may write would exist in the design page and
    # nowhere else.
    with pytest.raises(ValueError, match="upper_write_gap"):
        declare([{"upper_write_gap": 0}])
    # Read, and refused rather than coerced: "see_upper": "no" is truthy, so a
    # value that is not a bool would turn the switch on by saying no.
    with pytest.raises(ValueError, match="see_upper"):
        declare([{"see_upper": "no"}])
    # Read twice over: not coerced, for the reason above, and refused without
    # see_upper, because a proposal is written against the digest of the cycle
    # above and only that projection carries it.
    with pytest.raises(ValueError, match="configure_upper"):
        declare([{"configure_upper": "yes"}])
    with pytest.raises(ValueError, match="configure_upper needs see_upper"):
        declare([{"configure_upper": True}])
    # Read, and refused when it says nothing: ``ObjectKind.LOOP`` requires the
    # object of the cycle below, so an empty name is the mechanism that kind
    # exists to replace.
    with pytest.raises(ValueError, match="lower_object names the improvement object"):
        declare([{"lower_object": ""}])


# ------------------------------------------------- the configurations on record
def test_every_layered_configuration_on_record_selects_the_algorithm_object():
    """The layered run configurations are exactly the ones selecting layer.

    Found by what they select rather than by what they are called, because
    layered_gpqa_base.json is the base task of a stack and not a layer of
    one: it names its own task evaluation, and the layer above it names this.
    """
    assert len(CONFIGS) >= 10, [path.name for path in CONFIGS]
    for path in CONFIGS:
        options = _evaluation(path)["options"]
        assert options["layers"], path.name
        for settings in options["layers"]:
            assert set(settings) <= set(LAYER_SETTINGS), path.name


def test_a_configuration_that_ran_before_resolves_to_the_same_experiment():
    """Resolved, not read off the diff: the structure is the comparison.

    For each layered configuration on record, the stack it declares is built
    from its own ``layers`` list and checked against what the configuration
    says the experiment is -- how many layers, which activation each one has,
    how many turns and how long an activation may stay open. Nothing about any
    of those moved, so the same file still expresses the same stack.
    """
    for path in CONFIGS:
        options = _evaluation(path)["options"]
        layers = options["layers"]
        structure = declare(layers)
        assert structure.depth == len(layers) + 1, path.name
        cycle = structure
        for index in range(len(layers), 0, -1):
            boundary = boundary_operation(cycle)
            assert boundary.name == f"L{index}" and boundary.plugin == LAYER_OPERATION, path.name
            # Byte for byte the settings the configuration carries for that layer.
            assert boundary.options == layers[index - 1], (path.name, index)
            cycle = nested_cycle(cycle)
        assert cycle == LoopStructure.all_free(), path.name
        # And every one of them is still a loop the platform would accept.
        assert resolve_operations(structure)


def test_the_layer_evaluation_selection_hands_the_declaration_to_the_algorithm(tmp_path):
    """``evaluation.plugin = "layer"`` still resolves, and carries no method.

    The selection name a layered configuration has always used is kept for
    exactly that reason -- a configuration that ran before must still express
    the same experiment -- and what it does now is call ``declare`` and hand
    the result on.
    """
    from multivac_rsi.plugin_reference import resolve
    from multivac_rsi.task_evaluations.layer import LayerEvaluation

    entry, = resolve("multivac_rsi.task_evaluations", ("layer",))
    assert entry.load() is LayerEvaluation

    harness = tmp_path / "bh"
    (harness / "skills").mkdir(parents=True)
    (harness / "AGENTS.md").write_text("# Agent\nwork\n")
    (harness / "skills/base.md").write_text("---\nname: base\ndescription: base skill\n---\nbody\n")
    layers = [{"activation": {"plugin": "stalled", "options": {"patience": 3}}},
              {"max_turns_per_activation": 7}]
    plugin = LayerEvaluation(base_config={"agent": {"harness_profile": str(harness)}}, layers=layers,
                             layer_harness=str(harness))
    assert plugin.structure == declare(layers)
    assert plugin.freeze(None)["layer"]["structure"] == declare(layers).to_dict()


def test_the_cycle_order_a_layer_uses_is_the_platforms_own():
    """No layer-shaped position, and no new one: the six are the six."""
    structure = declare([{"activation": {"plugin": "schedule"}}])
    assert set(structure.operations) <= set(CYCLE_ORDER)
    assert [step.id for step in own_level(structure).steps(4, path="L1")] == [
        "L1/round/4/change/0", "L1/round/4/experiment->observe/0"]
