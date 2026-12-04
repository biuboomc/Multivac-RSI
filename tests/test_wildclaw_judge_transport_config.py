"""The shipped WildClaw run configs give the task checker its own judge transport."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

HARNESS_CONFIGS = (
    "self_openclaw_wildclawbench_smoke",
    "self_openclaw_wildclawbench_full",
    "self_outer_openclaw_wildclawbench_smoke",
    "self_outer_openclaw_wildclawbench_full",
)
ALL_WILDCLAW_JUDGE_CONFIGS = (*HARNESS_CONFIGS, "wildclawbench_openclaw_weights_27b")


def test_shipped_wildclaw_configs_give_the_checker_its_own_compatible_judge_transport():
    for name in HARNESS_CONFIGS:
        config = json.loads((ROOT / "examples/run_configs" / (name + ".json")).read_text(encoding="utf-8"))
        options = config["task_setup"]["options"]["evaluation"]["options"]
        agent, judge = options["driver_transport"], options["judge_driver_transport"]
        # The agent's bound is untouched; only the judge transport admits the graders' shapes.
        assert set(agent["options"]) == {"max_output_tokens"}, name
        assert judge["options"]["accept_output_alias"] and judge["options"]["admit_response_format"], name
        assert judge["options"]["admit_thinking"] is True, name
        assert {k: v for k, v in judge.items() if k != "options"} == {k: v for k, v in agent.items() if k != "options"}
        # The checker judges with its own vision model: images are counted, and a
        # grader's small explicit allowance is raised to a floor it can answer in.
        driver = options["judge_driver"]
        assert driver["kind"] == "openai_compatible" and driver["image_input"] is True, name
        assert driver["api_key_env"] == options["driver"]["api_key_env"], name
        assert driver["base_url"].startswith("{site:"), name
        assert judge["options"]["image_tokens_per_image"] == 2048, name
        assert 2048 <= judge["options"]["min_output_tokens"] <= judge["options"]["max_output_tokens"], name


def test_wildclaw_judge_transport_admits_bounded_thinking_across_all_five_configs():
    from multivac_rsi import declared_driver_bounds
    from multivac_rsi.agent_driver import AgentDriverSpec

    for name in ALL_WILDCLAW_JUDGE_CONFIGS:
        config = json.loads((ROOT / "examples/run_configs" / (name + ".json")).read_text(encoding="utf-8"))
        options = config["task_setup"]["options"]["evaluation"]["options"]
        judge_driver = dict(options["judge_driver"])
        judge_driver["base_url"] = "https://judge.example.invalid/v1"
        judge_opts = options["judge_driver_transport"]["options"]

        assert judge_opts["admit_thinking"] is True, name
        spec = AgentDriverSpec(**judge_driver)
        bound = declared_driver_bounds.create(driver=spec, **judge_opts)
        assert bound.capabilities()["admit_thinking"] is True, name

        disabled_req = json.dumps({
            "model": judge_driver["model"],
            "max_completion_tokens": 2048,
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "grade this workspace"}],
        }).encode("utf-8")
        prepared = bound.prepare_request("/chat/completions", disabled_req)
        assert bound.bound_request("/chat/completions", prepared) >= 2048

        enabled_req = json.dumps({
            "model": judge_driver["model"],
            "max_completion_tokens": 4096,
            "thinking": {"type": "enabled", "budget_tokens": 2048},
            "messages": [{"role": "user", "content": "grade this workspace"}],
        }).encode("utf-8")
        prepared_enabled = bound.prepare_request("/chat/completions", enabled_req)
        assert bound.bound_request("/chat/completions", prepared_enabled) >= 4096

        oversized_req = json.dumps({
            "model": judge_driver["model"],
            "max_completion_tokens": 4096,
            "thinking": {"type": "enabled", "budget_tokens": 8192},
            "messages": [{"role": "user", "content": "grade this workspace"}],
        }).encode("utf-8")
        with pytest.raises(ValueError):
            bound.bound_request("/chat/completions", oversized_req)
