"""Starter harness decoupling, zero-leakage, and minimal open-base invariants."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).parents[1]

GENERIC_LAYER_AGENTS = ROOT / "examples/multilayer/layer/harness/AGENTS.md"
GENERIC_LAYER_SKILL = ROOT / "examples/multilayer/layer/harness/skills/lower-observation.md"
SOLVER_L0_AGENTS = ROOT / "examples/multilayer/solver_l0/harness/AGENTS.md"
SOLVER_L0_BUDGET_AGENTS = ROOT / "examples/multilayer/solver_l0_budget/harness/AGENTS.md"
TASR26_STARTER_AGENTS = (
    ROOT / "examples/task_packages/roadef2026_segment_routing_official/baseline_harness/AGENTS.md"
)
ACCEPT_19_FORMAL = ROOT / "examples/run_configs/accept_19_tasr26_layer3_deepseek_dsh.json"
ACCEPT_19_SMOKE = ROOT / "examples/run_configs/smoke_accept_19_tasr26_layer3_deepseek_dsh.json"

MAX_STARTER_AGENTS_CHARS = 3000

FORBIDDEN_TASK_TOKENS_IN_GENERIC_LAYER = (
    "tasr26",
    "roadef",
    "mlu",
    "segment routing",
    "igp.py",
    "srlib",
    "slot_polish",
    "setb",
    "seta",
    "wildclaw",
    "osworld",
    "pka",
    "mubench",
    "minicpm",
    "sage-interaction",
    "color_safety",
    "official_points",
)

FORBIDDEN_TASR_TOKENS_IN_GENERIC_SOLVER = (
    "tasr26",
    "roadef",
    "mlu",
    "segment routing",
    "igp.py",
    "srlib",
    "slot_polish",
    "setb",
    "seta",
    "official_points",
)

FORBIDDEN_LEAK_TOKENS_IN_TASR26 = (
    "setb-01",
    "setb-02",
    "setb-03",
    "setb-04",
    "setb-05",
    "setb-06",
    "setb-07",
    "setb-08",
    "setb-09",
    "setb-10",
    "setb-11",
    "setb-12",
    "seta-01",
    "seta-13",
    "att-3272898d2b",
    "0.7784",
    "8.684",
)


def test_generic_layer_agents_open_base_and_decoupling() -> None:
    text = GENERIC_LAYER_AGENTS.read_text(encoding="utf-8")
    low = text.lower()

    assert len(text) <= MAX_STARTER_AGENTS_CHARS, f"layer AGENTS.md too long: {len(text)}"
    for token in FORBIDDEN_TASK_TOKENS_IN_GENERIC_LAYER:
        assert token not in low, f"task token {token!r} leaked into generic layer AGENTS.md"

    # Must stay an open, general evolution base without rigid upfront blacklisting bans
    assert "do-not-repeat" not in low
    assert "forbid further micro-sweeps" not in low
    assert "historical best" in low or "preserves" in low
    assert "layer diff" in low
    assert "--reset-session" in low


def test_generic_layer_observation_skill_decoupled_and_documents_primitives() -> None:
    text = GENERIC_LAYER_SKILL.read_text(encoding="utf-8")
    low = text.lower()

    for token in FORBIDDEN_TASK_TOKENS_IN_GENERIC_LAYER:
        assert token not in low, f"task token {token!r} leaked into generic lower-observation skill"

    assert "layer diff" in low
    assert "--reset-session" in low


def test_generic_solver_l0_harnesses_open_base_and_decoupled() -> None:
    for path in (SOLVER_L0_AGENTS, SOLVER_L0_BUDGET_AGENTS):
        text = path.read_text(encoding="utf-8")
        low = text.lower()
        assert len(text) <= MAX_STARTER_AGENTS_CHARS, f"{path.name} too long: {len(text)}"
        assert "do-not-repeat" not in low
        assert "- change one thing per submission so the feedback tells you what helped." not in low
        assert "historical best" in low or "preserves" in low

        for token in FORBIDDEN_TASR_TOKENS_IN_GENERIC_SOLVER:
            assert token not in low, f"TASR token {token!r} leaked into {path}"


def test_tasr26_starter_harness_open_base_and_zero_leakage() -> None:
    assert TASR26_STARTER_AGENTS.is_file(), "TASR26 starter AGENTS.md must exist inside task package"
    text = TASR26_STARTER_AGENTS.read_text(encoding="utf-8")
    low = text.lower()

    assert len(text) <= MAX_STARTER_AGENTS_CHARS, f"TASR26 starter AGENTS.md too long: {len(text)}"
    for token in FORBIDDEN_LEAK_TOKENS_IN_TASR26:
        assert token not in low, f"leak token {token!r} found in TASR26 starter AGENTS.md"
    assert not re.search(r"https?://|\b\d{1,3}(?:\.\d{1,3}){3}\b|/mnt/", low), "raw URL/IP/mount path in TASR26 starter AGENTS.md"

    assert "do-not-repeat" not in low
    assert "designated_attempt_id" in low
    assert "pool_size" in low
    assert "lexicograph" in low
    assert "numpy" in low
    assert re.search(r"swap|ruin|lns|multi-demand|joint", low)


def test_accept_19_tasr26_configs_wire_tasr26_starter_harness_and_accurate_goal() -> None:
    expected_profile = "{config_dir}/../task_packages/roadef2026_segment_routing_official/baseline_harness"
    for cfg_path in (ACCEPT_19_FORMAL, ACCEPT_19_SMOKE):
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        eval_opts = data["task_setup"]["options"]["evaluation"]["options"]
        assert data["agent"]["harness_profile"] == "{config_dir}/../multilayer/layer/harness"
        assert eval_opts["layer_harness"] == "{config_dir}/../multilayer/layer/harness"

        l0_profiles = [
            patch["agent"]["harness_profile"]
            for patch in eval_opts["base_patch"]
            if isinstance(patch, dict) and isinstance(patch.get("agent"), dict) and "harness_profile" in patch["agent"]
        ]
        assert l0_profiles == [expected_profile], f"{cfg_path.name}: got {l0_profiles}"

        resolved = (cfg_path.parent / expected_profile.replace("{config_dir}/", "")).resolve()
        assert (resolved / "AGENTS.md").is_file()

        goal = data["task_setup"]["options"]["agent"]["inventory"]["goal"].lower()
        assert "worst instance" not in goal, f"{cfg_path.name} still has stale worst-instance goal"
        assert "below 0.3" not in goal, f"{cfg_path.name} still has stale 0.3 threshold in goal"
        assert "lexicograph" in goal or "official" in goal
