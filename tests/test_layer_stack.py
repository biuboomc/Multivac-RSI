"""A layer's own cycle as a structure of registered operations (design step 3).

The behaviour of a layer stack must not change: the same events in the same
order, the same declaration (and so the same digest) for every shipped
configuration, the same verdict. What changes is that the cycle a layer walks
at a boundary is a :class:`LoopStructure` of ``layer.*`` operations, its lower
run is a ``placement: process`` newloop, and the operator can patch the
layer's own activation settings through the step-1 patch path -- and nothing
else of it.
"""
import json
import time
from pathlib import Path

import pytest

from multivac_rsi.loop_operations import REGISTERED_OPERATIONS
from multivac_rsi.loop_operations.layer import declare, layer_operations, nested_cycle
from multivac_rsi.loop_operations.stack import (ACTIVATION, AGENT_ACTIVATION, STACK_OPERATIONS, accept,
                                           check_stack_patch, compile_stack, is_stack,
                                           process_newloop, validate_decision)
from multivac_rsi.loop_patch import (LoopPatchError, StructureChain, apply_patch, digest,
                                queue_operator_patch)
from multivac_rsi.loop_structure import LoopStructure, Placement, Position

from tests.test_layers import _one_round, _stack_of_one

ROOT = Path(__file__).parents[1]

#: Existing declaration digests were captured at base commit 4f945375; later
#: examples pin their initial declaration here too. The declaration is what a
#: run records, so it must not move when the executed cycle does.
DECLARATION_DIGESTS = {
    "accept_01_tasr26_layer2_deepseek_dsh.json": "3f237e4e",
    "accept_02_tasr26_layer2_gemini_opencode.json": "3f237e4e",
    "accept_03_tasr26_layer2_gpt_codex.json": "3f237e4e",
    "accept_04_tasr26_layer2_sonnet_claudecode.json": "3f237e4e",
    # Acceptance row 19: the worst-instance TASR26 line, and the first shipped
    # stack of *two* upper layers over an Agent base run. Its own digest, and a
    # different one from its smoke, because the declaration is the layers and
    # the two differ in L2's activation schedule (every fifth round against
    # every second) and, since 2026-11-28, in ``see_upper`` and
    # ``configure_upper``: the formal run declares both on both layers and the
    # smoke declares neither. Was ecb9793c before the two switches.
    "accept_19_tasr26_layer3_deepseek_dsh.json": "eaaa5103",
    "accept_fewshots_p006_layer2_deepseek_dsh.json": "a0d3da0c",
    "accept_fewshots_p006_layer2_gpt_codex.json": "a0d3da0c",
    "accept_fewshots_p006_layer3_gpt_codex.json": "eaaa5103",
    "accept_fewshots_p008_layer2_deepseek_dsh.json": "a0d3da0c",
    "accept_fewshots_p008_layer2_gpt_codex.json": "a0d3da0c",
    "accept_fewshots_p008_layer3_gpt_codex.json": "eaaa5103",
    "smoke_accept_19_tasr26_layer3_deepseek_dsh.json": "d85e6b4b",
    # Acceptance rows 5 and 6: the same one-entry schedule declaration as
    # val_tasr26_double_dsh, which is why the digest is the same one.
    "accept_05_osworld_layer2_weights_qwen27b_dsh.json": "3f237e4e",
    "accept_06_osworld_layer2_harness_qwen27b_dsh.json": "3f237e4e",
    # Acceptance rows 7 and 8 (AISLE pKa estimation under one layer, the weights
    # subject and the harness subject). One entry in the schedule, propagate_up
    # left at its default, so the declaration is the same one rows 5 and 6 carry;
    # what differs between the two is the lower configuration's subject, which the
    # declaration does not hold. Their smoke variants cut the submissions and the
    # clocks, neither of which is in the declaration.
    "accept_07_pka_layer2_qwen27b_dsh.json": "3f237e4e",
    "accept_07b_pka_layer2_all_latest_qwen27b_dsh.json": "3f237e4e",
    "accept_08_pka_layer2_qwen27b_dsh.json": "3f237e4e",
    "smoke_07_pka_layer2_qwen27b_dsh.json": "3f237e4e",
    "smoke_07b_pka_layer2_all_latest_qwen27b_dsh.json": "3f237e4e",
    "smoke_08_pka_layer2_qwen27b_dsh.json": "3f237e4e",
    # Acceptance #12-#14 (AISLE colour-matching-safety under one layer each). One
    # digest for the three: the declaration is the layers and propagate_up, and the
    # three stacks differ only in which algorithm their lower run walks -- which is
    # in the lower configuration, not in the declaration. It differs from the epfl6
    # pair above only in lower_object.
    "accept_12_color_safety_l2_l0_gepa.json": "848f2afd",
    "accept_13_color_safety_l2_l0_hill_climb.json": "848f2afd",
    "accept_14_color_safety_l2_l0_opro.json": "848f2afd",
    # The acceptance matrix's smoke variants: the same four runs at two
    # submissions, so the same declaration. Stripped when the smoke is over --
    # these four lines and the one in test_harness_registry go with them.
    "smoke_accept_01_tasr26_layer2_deepseek_dsh.json": "3f237e4e",
    "smoke_accept_02_tasr26_layer2_gemini_opencode.json": "3f237e4e",
    "smoke_accept_03_tasr26_layer2_gpt_codex.json": "3f237e4e",
    "smoke_accept_04_tasr26_layer2_sonnet_claudecode.json": "3f237e4e",
    # Their smoke variants: the declaration is the layers and propagate_up, and a
    # smoke run cuts the submissions and the time limits, neither of which is in
    # the declaration -- so the three carry the formal digest unchanged.
    "smoke_accept_12_color_safety_l2_l0_gepa.json": "848f2afd",
    "smoke_accept_13_color_safety_l2_l0_hill_climb.json": "848f2afd",
    "smoke_accept_14_color_safety_l2_l0_opro.json": "848f2afd",
    # Acceptance #15-#18 (WildClawBench OpenClaw, weights under one layer each).
    # Same one-entry schedule declaration as the rows above: the declaration is the
    # layers and propagate_up, and what differs between the four is the Agent pair,
    # which lives in the configurations and not in the declaration.
    "accept_15_wildclaw_layer2_data27b_deepseek_dsh.json": "3f237e4e",
    "accept_16_wildclaw_layer2_data27b_gemini_opencode.json": "3f237e4e",
    "accept_17_wildclaw_layer2_data27b_gpt_codex.json": "3f237e4e",
    "accept_18_wildclaw_layer2_data27b_sonnet_claudecode.json": "3f237e4e",
    "framing_budget_fewshots_p008_aes_sbox_circuit.json": "3f237e4e",
    "framing_fewshots_p006_labs_100.json": "3f237e4e",
    "framing_fewshots_p008_aes_sbox_circuit.json": "3f237e4e",
    "layered2_ai4ai_dpo.json": "3f237e4e",
    "layered2_budget_fewshots_p008_aes_sbox_circuit.json": "3f237e4e",
    "layered2_fewshots_p006_labs_100.json": "3f237e4e",
    "layered2_fewshots_p008_aes_sbox_circuit.json": "3f237e4e",
    "layered2_loop_epfl_lut6_synthesis.json": "846b6244",
    "layered2_loop_epfl_lut6_synthesis_accepted_top.json": "846b6244",
    "layered_aime26.json": "372779dc",
    "layered_epfl_lut6_synthesis.json": "4301b632",
    "layered_fewshots_p003_ramsey_r46.json": "4301b632",
    "layered_fewshots_p005_cap_set_8d.json": "4301b632",
    "layered_fewshots_p006_labs_100.json": "4301b632",
    "layered_fewshots_p008_aes_sbox_circuit.json": "4301b632",
    "layered_gpqa.json": "372779dc",
    "layered_iea37_wind_layout.json": "4301b632",
    "layered_miplib2017_primal.json": "4301b632",
    "layered_roadef2020_rte_maintenance.json": "4301b632",
    "layered_roadef2026_segment_routing.json": "4301b632",
    # The smoke variants of rows 5 and 6: the same one-entry schedule, so the
    # same declaration. They reduce submissions and clocks, never the stack.
    "smoke_accept_05_osworld_layer2_weights_qwen27b_dsh.json": "3f237e4e",
    "smoke_accept_06_osworld_layer2_harness_qwen27b_dsh.json": "3f237e4e",
    # The mu-Bench lane's four free two-layer configurations, one per Agent:
    # one-entry schedule as well, and they declare a lower run of their own.
    "mu_bench_minicpmo45_l2_claude_code.json": "020f02f5",
    "mu_bench_minicpmo45_l2_deepseek_dsh.json": "020f02f5",
    "mu_bench_minicpmo45_l2_gemini_opencode.json": "020f02f5",
    "mu_bench_minicpmo45_l2_gpt_codex.json": "020f02f5",
    "stack_host_loop_epfl_lut6_synthesis.json": "846b6244",
    "val_ai4ai_double_codex.json": "3f237e4e",
    "val_tasr26_double_dsh.json": "3f237e4e",
    # Rows 19, 21 and 22 of the acceptance matrix (mu-Bench; row 20 is shelved)
    # and their smoke variants: the same one-entry schedule again, so the same
    # declaration as every other free two-layer row.
    "accept_19_mubench_layer2_minicpmo45_deepseek_dsh.json": "3f237e4e",
    "accept_21_mubench_layer2_minicpmo45_gpt_codex.json": "3f237e4e",
    "accept_22_mubench_layer2_minicpmo45_sonnet_claudecode.json": "3f237e4e",
    "smoke_accept_19_mubench_layer2_minicpmo45_deepseek_dsh.json": "3f237e4e",
    "smoke_accept_21_mubench_layer2_minicpmo45_gpt_codex.json": "3f237e4e",
    "smoke_accept_22_mubench_layer2_minicpmo45_sonnet_claudecode.json": "3f237e4e",
    "smoke_accept_15_wildclaw_layer2_data27b_deepseek_dsh.json": "3f237e4e",
    "smoke_accept_16_wildclaw_layer2_data27b_gemini_opencode.json": "3f237e4e",
    "smoke_accept_17_wildclaw_layer2_data27b_gpt_codex.json": "3f237e4e",
    "smoke_accept_18_wildclaw_layer2_data27b_sonnet_claudecode.json": "3f237e4e",
}


def _shipped_layers():
    out = {}
    for path in sorted((ROOT / "examples/run_configs").glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        evaluation = ((raw.get("task_setup") or {}).get("options") or {}).get("evaluation") or {}
        layers = (evaluation.get("options") or {}).get("layers")
        if evaluation.get("plugin") == "layer" and layers:
            out[path.name] = (layers, (evaluation.get("options") or {}).get("propagate_up", True))
    return out


def test_every_shipped_layered_config_compiles_and_keeps_its_declaration():
    shipped = _shipped_layers()
    assert sorted(shipped) == sorted(DECLARATION_DIGESTS)
    for name, (layers, propagate_up) in shipped.items():
        declaration = declare(layers)
        assert digest(declaration).split(":")[1][:8] == DECLARATION_DIGESTS[name], name
        for height in range(1, len(layers) + 1):
            own = declare(layers[:height])
            executed = compile_stack(own, index=height, propagate_up=propagate_up)
            assert is_stack(executed), name
            lower = process_newloop(executed)
            assert lower.name == f"L{height - 1}" and lower.placement is Placement.PROCESS
            assert lower.newloop == nested_cycle(own), "the cycle below is carried unchanged"
            assert LoopStructure.from_dict(executed.to_dict()) == executed
            agent, = executed.at(Position.CHANGE)
            settings = layers[height - 1]
            if "max_turns_per_activation" in settings:
                assert agent.options["max_turns_per_activation"] == settings["max_turns_per_activation"]
            assert executed.at(Position.OBSERVE_TO_CHANGE)[0].options["activation"] == \
                (settings.get("activation") or {"plugin": "schedule"})


def test_the_layer_operations_are_registered_and_kept_out_of_a_lower_loop():
    for name in STACK_OPERATIONS:
        assert REGISTERED_OPERATIONS[name] == "multivac_rsi.loop_operations.stack:" + name.split(".", 1)[1]
    executed = compile_stack(declare([{}]), index=1, propagate_up=True)
    # A configured loop below may not select them: they need a stack to drive.
    assert len(layer_operations(executed)) == 7
    with pytest.raises(Exception, match="only a newloop"):
        type(process_newloop(executed))(name="x", plugin="p", placement="process")


def test_validate_decision_names_the_object_the_decision_changed():
    def validated(decision):
        return validate_decision({"inputs": {"decision": decision}})["validated"]
    assert validated({"kind": "commit", "version": "v002"})["lower_harness"] == "v002"
    assert validated({"kind": "revert", "version": "v000"})["lower_harness"] == "v000"
    assert validated({"kind": "loop", "version": "v0001"}) == {"kind": "loop", "lower_harness": None,
                                                             "lower_loop": "v0001"}
    assert validated({"kind": "pass"})["lower_harness"] is None
    assert validated(None) == {"kind": None, "lower_harness": None, "lower_loop": None}


def test_accept_reads_the_declared_origin():
    completed = {"state": "completed", "result": {"task_finalization": {"ok": False, "base": {"b": 1}}}}
    assert accept({"lower": completed, "accepted": "top", "lower_is_layer": True}) == \
        {"ok": True, "base": {"b": 1}}
    assert accept({"lower": completed, "accepted": "base", "lower_is_layer": True})["ok"] is False
    sealed = {"state": "completed", "result": {"task_finalization": {"ok": True}}}
    assert accept({"lower": sealed, "accepted": "base", "lower_is_layer": False}) == \
        {"ok": True, "base": {"ok": True}}
    assert accept({"lower": {"state": "failed"}, "accepted": "top"})["ok"] is False


# ------------------------------------------------- patching a layer's own cycle
def _executed():
    return compile_stack(declare([{"max_turns_per_activation": 24}]), index=1, propagate_up=True)


def _patch(base, *ops):
    return {"schema_version": "multivac_rsi.loop_patch.v1", "base_version": digest(base), "ops": list(ops)}


def test_the_operator_may_set_the_activation_settings_of_a_layer():
    base = _executed()
    patch = _patch(base, {"op": "set_options", "at": f"change:{AGENT_ACTIVATION}",
                          "merge": {"max_turns_per_activation": 25}},
                   {"op": "set_options", "at": f"observe->change:{ACTIVATION}",
                    "merge": {"activation": {"plugin": "schedule", "options": {"every": 2}}}})
    result = apply_patch(base, patch)
    check_stack_patch(base, patch, result.structure)
    assert result.structure.at(Position.CHANGE)[0].options["max_turns_per_activation"] == 25


@pytest.mark.parametrize("op,code", [
    ({"op": "swap_plugin", "at": "change:layer.agent_activation", "plugin": "os:system"}, "not_allowed"),
    ({"op": "remove_op", "at": "experiment->observe:layer.record"}, "not_allowed"),
    ({"op": "set_options", "at": "change->experiment:L0", "merge": {"x": 1}}, "not_allowed"),
    ({"op": "set_options", "at": "change:layer.agent_activation", "merge": {"shell": "rm"}}, "invalid"),
    ({"op": "set_options", "at": "change:layer.agent_activation",
      "merge": {"max_turns_per_activation": -3}}, "invalid"),
    ({"op": "set_options", "at": "observe->change:layer.activation",
      "merge": {"activation": {"plugin": "nobody_registered_this"}}}, "invalid"),
])
def test_everything_else_of_a_layer_structure_is_refused(op, code):
    base = _executed()
    patch = _patch(base, op)
    with pytest.raises(LoopPatchError) as caught:
        check_stack_patch(base, patch, apply_patch(base, patch).structure)
    assert caught.value.code == code


def test_an_operator_patch_takes_effect_at_the_next_boundary(tmp_path):
    """The step-1 inbox, applied by the layer itself, journaled like a loop's."""
    coordinator, base, host, broker, _ = _stack_of_one(
        tmp_path, settings={"max_turns_per_activation": 24, "activation_timeout_s": 30})
    coordinator.start()
    chain = StructureChain(host.run_dir / "loop/structures")
    v0 = chain.current()
    good = {"schema_version": "multivac_rsi.loop_patch.v1", "base_version": v0["digest"],
            "ops": [{"op": "set_options", "at": f"change:{AGENT_ACTIVATION}",
                     "merge": {"max_turns_per_activation": 25}}]}
    # Written against the version the good patch makes: refused for what it
    # asks, not for being stale.
    after = digest(apply_patch(chain.structure(v0["version"]), good).structure)
    bad = {"schema_version": "multivac_rsi.loop_patch.v1", "base_version": after,
           "ops": [{"op": "swap_plugin", "at": f"change:{AGENT_ACTIVATION}", "plugin": "os:system"}]}
    queue_operator_patch(host.run_dir / "loop", good, note="one more turn")
    time.sleep(1.1)  # the inbox is ordered by its timestamped names
    queue_operator_patch(host.run_dir / "loop", bad)
    _one_round(base, broker, base.run_dir / "monitor_trajectory.jsonl")
    assert coordinator.await_activation(5)["state"] == "activation"
    assert coordinator.max_turns == 25
    coordinator.pass_("nothing to change")
    events = [(event, fields) for event, fields in host.journal.events
              if event in ("loop_structure_patched", "loop_patch_refused")]
    assert [event for event, _ in events] == ["loop_structure_patched", "loop_patch_refused"]
    assert events[0][1]["version"] == "v0001" and events[0][1]["source"] == "operator"
    assert events[1][1]["code"] == "not_allowed"
    assert [row["version"] for row in chain.records()] == ["v0000", "v0001"]
    assert is_stack(chain.structure("v0001"))
    coordinator.close()


def test_a_lap_that_fails_still_releases_the_run_below(tmp_path, monkeypatch):
    """The deadlock guard: a broken operation must not wedge the lower run."""
    coordinator, base, host, broker, _ = _stack_of_one(tmp_path)

    def broken(*args, **kwargs):
        raise RuntimeError("observe broke")

    monkeypatch.setattr(coordinator, "view", broken)
    coordinator.start()
    _one_round(base, broker, base.run_dir / "monitor_trajectory.jsonl")
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and coordinator.handled_round < 1:
        time.sleep(0.02)
    assert coordinator.handled_round == 1
    events = [event for event, _ in host.journal.events]
    assert "layer_lap_error" in events
    assert base.layer_link.status()["boundary"]["state"] != "held"
    coordinator.close()


def test_the_cli_queues_a_layer_patch_and_refuses_what_a_layer_may_not_take(tmp_path, capsys):
    from multivac_rsi import agent_cli

    run_dir = tmp_path / "run"
    chain = StructureChain(run_dir / "loop/structures")
    row = chain.ensure_initial(_executed())
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"base_version": row["digest"], "ops": [
        {"op": "set_options", "at": f"change:{AGENT_ACTIVATION}", "merge": {"max_turns_per_activation": 25}}]}))
    assert agent_cli.main(["run", "patch-loop", str(run_dir), str(path), "-m", "x"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    path.write_text(json.dumps({"base_version": row["digest"], "ops": [
        {"op": "set_options", "at": "change->experiment:L0", "merge": {"x": 1}}]}))
    assert agent_cli.main(["run", "patch-loop", str(run_dir), str(path), "-m", "x"]) != 0
    assert json.loads(capsys.readouterr().out)["code"] == "not_allowed"
