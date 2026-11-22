"""The two ai4ai arms differ in exactly one thing: the layer above L0.

The experiment these fragments exist for can only answer "does layering help"
if nothing else varies, and an earlier pair of arm fragments differed in the
Agent as well as the stack. These tests hold the property mechanically, because
reading two configurations side by side is how that was missed.
"""
from __future__ import annotations

import json
from pathlib import Path

from multivac_rsi.child_runs import apply_overlays

FRAGMENTS = Path(__file__).parents[1] / "examples/config_fragments"
CONFIGS = Path(__file__).parents[1] / "examples/run_configs"

#: The single arm, as replacements.json names it.
SINGLE = ["agent_ai4ai_l0_opus5.json", "compute_shared_nodes_ready_1800.json",
          "ai4ai_eval_pool_stop_setup.json"]
#: The layered arm. The compute fragment is deliberately in both.
LAYERED = ["agent_ai4ai_layer_opus5.json", "compute_shared_nodes_ready_1800.json",
           "ai4ai_layer_base_setup.json"]


def load(name: str) -> dict:
    return json.loads((FRAGMENTS / name).read_text(encoding="utf-8"))


def base_patch_of(fragment: dict) -> list:
    return fragment["task_setup"]["options"]["evaluation"]["options"]["base_patch"]


def test_replacements_names_both_arms():
    raw = json.loads((FRAGMENTS / "replacements.json").read_text(encoding="utf-8"))["replacements"]
    assert raw["ai4ai_arm_single"] == SINGLE
    assert raw["ai4ai_arm_layered"] == LAYERED


def test_the_layered_arms_base_patch_is_the_single_arm():
    """The one claim the comparison rests on, checked rather than asserted in prose."""
    assert base_patch_of(load("ai4ai_layer_base_setup.json")) == [load(name) for name in SINGLE]


def test_base_patch_inlines_objects_because_a_path_escapes_site_binding():
    """scripts/launch_example.py binds base_patch in _bind_config, which runs
    before derive_launch merges the --patch fragments. A fragment naming patch
    files therefore never reaches _bind_patch, and those files keep their
    {site:NAME} placeholders -- which _bind_children's docstring warns reaches
    the compute backend literally, as an unparseable image rather than a
    configuration error. A fragment's own text is bound when it is merged, so
    the patches have to be inline."""
    patches = base_patch_of(load("ai4ai_layer_base_setup.json"))
    assert patches and all(isinstance(item, dict) for item in patches), patches
    # And the placeholders are still present, so the binding genuinely matters.
    assert "{site:" in json.dumps(patches)


def test_both_arms_resolve_l0_to_the_same_configuration():
    base = json.loads((CONFIGS / "ai4ai_dpo_configured.json").read_text(encoding="utf-8"))
    single = apply_overlays(base, [load(name) for name in SINGLE])
    layered = apply_overlays(json.loads((CONFIGS / "layered2_ai4ai_dpo.json").read_text(encoding="utf-8")),
                             [load(name) for name in LAYERED])
    l0 = apply_overlays(base, base_patch_of({"task_setup": layered["task_setup"]}))
    assert l0 == single


def test_the_layered_arm_keeps_a_path_to_the_base_config():
    """A JSON merge patch replaces a string with an object rather than merging
    into it, so a fragment supplying base_config as an object would delete the
    path to the base run config -- package, agent and run directory with it."""
    layered = apply_overlays(json.loads((CONFIGS / "layered2_ai4ai_dpo.json").read_text(encoding="utf-8")),
                             [load(name) for name in LAYERED])
    options = layered["task_setup"]["options"]["evaluation"]["options"]
    assert isinstance(options["base_config"], str)
    assert options["base_config"].endswith("ai4ai_dpo_configured.json")


def test_only_the_layer_differs():
    single = apply_overlays(json.loads((CONFIGS / "ai4ai_dpo_configured.json").read_text(encoding="utf-8")),
                            [load(name) for name in SINGLE])
    layered = apply_overlays(json.loads((CONFIGS / "layered2_ai4ai_dpo.json").read_text(encoding="utf-8")),
                             [load(name) for name in LAYERED])
    assert single["task_setup"]["options"]["evaluation"]["plugin"] == "ai4ai-dpo-formal"
    assert layered["task_setup"]["options"]["evaluation"]["plugin"] == "layer"
    assert len(layered["task_setup"]["options"]["evaluation"]["options"]["layers"]) == 1
    # Same objective, so the arms are scored by the same thing.
    assert single["package"] == "../task_packages/ai4ai_dpo_preference_alignment"
    assert layered["task_setup"]["options"]["evaluation"]["options"]["base_config"].endswith(
        "ai4ai_dpo_configured.json")


def test_the_two_arm_agents_differ_only_by_the_l0_harness():
    """The upper layer runs the same model; it just does not get L0's harness."""
    l0, upper = load(SINGLE[0])["agent"], load(LAYERED[0])["agent"]
    assert l0["driver"] == upper["driver"]
    assert l0["env"] == upper["env"]
    assert l0["worker"] == upper["worker"]
    assert set(l0) - set(upper) == {"harness_profile"}
    assert l0["harness_profile"].endswith("multilayer/ai4ai_l0/harness")
