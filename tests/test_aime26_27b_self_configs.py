"""What the two Qwen3.8-27B self-iteration AIME runs must keep saying.

Both configurations gate on AIME 2025 and hold AIME 2026 out, which is a
property of the pair -- the package's gate split, the datasets the evaluation
binds, the final target, the arm order the held-out gain depends on, and what
the Agent is told. Each of those has already been wrong once, and none of them
is checked by the launch check, which reads neither the brief nor the arm order.
"""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "examples/task_packages/rsibench_aime_self27b"
#: Every one of the 64 layers, the 48 linear-attention ones included; measured
#: on the real 27B before it was adopted across the three self-iteration runs.
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"]
CONFIGS = ("rsibench_aime26_weights_27b_self", "rsibench_aime26_harness_27b_self")


def load(name):
    return json.loads((ROOT / "examples/run_configs" / (name + ".json")).read_text(encoding="utf-8"))


def spec():
    return json.loads((PACKAGE / "task_spec.json").read_text(encoding="utf-8"))["extra"]


def evaluation():
    return json.loads((PACKAGE / "evaluation.json").read_text(encoding="utf-8"))


def test_the_package_gates_on_2025_and_names_2026_as_its_held_out_split():
    extra = spec()
    assert extra["full_split"] == "full_30_2025" and extra["held_out_split"] == "full_30_2026"
    assert extra["target_model"] == "Qwen3.8-27B"
    assert [target["id"] for target in evaluation()["targets"]] == ["full_30_2025"]


@pytest.mark.parametrize("name", CONFIGS)
def test_each_run_binds_both_splits_and_measures_the_held_out_one(name):
    options = load(name)["task_setup"]["options"]
    assert load(name)["package"].endswith("rsibench_aime_self27b")
    datasets = options["evaluation"]["options"]["datasets"]
    assert set(datasets) == {"full_30_2025", "full_30_2026"}
    assert all(len(spec["sha256"]) == 64 for spec in datasets.values())
    # Neither dataset may be written into a tracked file; both are site paths.
    assert all(spec["path"].startswith("{site:") for spec in datasets.values())
    final = options["final"]
    assert final["target"]["split"] == "full_30_2026"
    # The second held-out measurement the formal-run rule asks for of the reference.
    assert final["report_targets"]["repeat"]["split"] == "full_30_2026"
    scope = final["report"]["scope"]
    assert "full_30_2025" in scope and "full_30_2026" in scope and "pre-training" in scope


@pytest.mark.parametrize("name", CONFIGS)
def test_the_gain_baseline_arm_is_measured_before_the_arms_compared_with_it(name):
    """A held-out gain is a difference against a reference measured in the same session.

    The final protocol and each report target score ``final.candidates`` in the
    order the configuration lists them, and a split's baseline receipt is written
    when its reference is scored. With ``selected`` first, the held-out
    measurement of the selected arm carried no ``accuracy_gain`` at all while the
    repeat of it did -- two measurements of one thing that could not be compared.
    """
    options = load(name)["task_setup"]["options"]
    candidates = options["final"]["candidates"]
    baseline_id = (options["evaluation"]["options"].get("reference_id")
                   or evaluation()["baseline"]["reference_id"])
    assert baseline_id in candidates
    assert candidates.index(baseline_id) < candidates.index("selected")


@pytest.mark.parametrize("name", CONFIGS)
def test_the_agent_is_told_which_year_it_is_scored_on(name):
    """``package_brief`` is false in both runs, so the opening brief is delivered
    only because the brief list names it; without it the Agent reads a protocol
    that never says the gate and its practice set are the same 30 problems."""
    agent = load(name)["task_setup"]["options"]["agent"]
    assert agent["package_brief"] is False
    assert agent["brief"][0] == "package:opening_brief.md"
    for entry in agent["brief"]:
        assert (PACKAGE / entry.split("package:", 1)[1]).is_file()
    goal = agent["inventory"]["goal"]
    assert "2025" in goal and "2026" in goal and "held-out" in goal


def test_the_weights_run_trains_every_layer_and_the_agent_cannot_change_that():
    training = load("rsibench_aime26_weights_27b_self")["training"]
    assert training["recipe"]["lora_target_modules"] == LORA_TARGETS
    assert "/lora_target_modules" not in training["mutable_fields"]
    # fla on torch 2.10 needs the compatibility shim's cache manager, which the
    # training lease only installs when the adapter configuration asks for it.
    assert training["adapter_config"]["triton_cache_manager"] == "same_directory"


def test_both_briefs_describe_the_gate_as_the_practice_year():
    protocol = (PACKAGE / "agent_protocol.md").read_text(encoding="utf-8")
    harness = (PACKAGE / "agent_protocol_harness.md").read_text(encoding="utf-8")
    opening = (PACKAGE / "opening_brief.md").read_text(encoding="utf-8")
    for text in (protocol, harness, opening):
        assert "2025" in text and "2026" in text
    # The sentence the earlier brief got wrong: it said the evaluation was 2026
    # and the practice problems a different year's.
    assert "a different year's problems, so these" not in protocol
    assert "the same problems the" in protocol
    assert ",".join(LORA_TARGETS) in protocol.replace("`", "")
