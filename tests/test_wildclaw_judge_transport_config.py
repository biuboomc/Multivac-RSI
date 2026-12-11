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


def test_vision_agent_fragments_and_wildclaw_accept_configs_admit_inline_images():
    """Claude Code and Codex agent configs must declare image_input + image_tokens_per_image
    so multimodal workspace inspection (e.g. Claude Code Read on generated PNGs) is not
    refused with 400 driver_request_or_usage_invalid by DeclaredApiBound."""
    from multivac_rsi import declared_driver_bounds
    from multivac_rsi.agent_driver import AgentDriverSpec

    png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    base_wcw = json.loads((ROOT / "examples/run_configs/wildclawbench_openclaw_weights_27b.json").read_text(encoding="utf-8"))

    for frag_name in ("accept_agent_claude_code.json", "accept_agent_gpt_codex.json"):
        frag = json.loads((ROOT / "examples/config_fragments" / frag_name).read_text(encoding="utf-8"))
        drv_cfg = dict(frag["agent"]["driver"])
        drv_cfg["base_url"] = "https://example.invalid/v1"
        assert drv_cfg.get("image_input") is True, frag_name
        dt_opts = dict(base_wcw["agent"]["driver_transport"]["options"])
        dt_opts.update(frag["agent"]["driver_transport"]["options"])
        assert dt_opts.get("image_tokens_per_image", 0) >= 1024, frag_name
        driver = AgentDriverSpec(**drv_cfg)
        bound = declared_driver_bounds.create(driver=driver, **dt_opts)
        if driver.api_protocol == "messages":
            req = json.dumps({
                "model": driver.model,
                "max_tokens": 1024,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}},
                        {"type": "text", "text": "inspect chart"},
                    ],
                }],
            }).encode("utf-8")
            assert bound.bound_request("/messages", req) >= dt_opts["image_tokens_per_image"]
        else:
            req = json.dumps({
                "model": driver.model,
                "max_output_tokens": 1024,
                "input": [{
                    "role": "user",
                    "content": [
                        {"type": "input_image", "image_url": f"data:image/png;base64,{png_b64}"},
                        {"type": "input_text", "text": "inspect chart"},
                    ],
                }],
            }).encode("utf-8")
            assert bound.bound_request("/responses", req) >= dt_opts["image_tokens_per_image"]

    for cfg_name in (
        "accept_17_wildclaw_layer2_data27b_gpt_codex.json",
        "accept_18_wildclaw_layer2_data27b_sonnet_claudecode.json",
        "smoke_accept_17_wildclaw_layer2_data27b_gpt_codex.json",
        "smoke_accept_18_wildclaw_layer2_data27b_sonnet_claudecode.json",
    ):
        cfg = json.loads((ROOT / "examples/run_configs" / cfg_name).read_text(encoding="utf-8"))
        assert cfg["agent"]["driver"].get("image_input") is True, cfg_name
        assert cfg["agent"]["driver_transport"]["options"].get("image_tokens_per_image", 0) >= 1024, cfg_name
