"""Batch 79b tests: WildClaw video observation declaration, offline env sandbox, and inference rollout wiring."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "examples/task_packages/wildclawbench_openclaw"
WEIGHTS_CONFIG = ROOT / "examples/run_configs/wildclawbench_openclaw_weights_27b.json"
STARTER_AGENTS = ROOT / "examples/multilayer/wildclaw_weights_l0/harness/AGENTS.md"


def test_wildclaw_observations_declares_inner_model_video_channel_only():
    from multivac_rsi.observation import load_package_declaration, resolve_plan
    from multivac_rsi.observation.roles import INNER_MODEL, OUTER_AGENT

    manifest = json.loads((PACKAGE / "manifest.json").read_text(encoding="utf-8"))
    declared = load_package_declaration(PACKAGE, manifest)
    assert declared is not None

    sources = {item["id"]: item for item in declared["sources"]}
    assert set(sources) == {"workspace_image", "workspace_text", "workspace_video"}
    vid_src = sources["workspace_video"]
    assert vid_src["modality"] == "video"
    assert vid_src["origin"] == "environment_step"
    assert vid_src["visible_to"] == [INNER_MODEL]

    channels = {item["id"]: item for item in declared["channels"]}
    assert set(channels) == {"target_images", "target_videos"}
    vid_ch = channels["target_videos"]
    assert vid_ch["role"] == INNER_MODEL
    assert vid_ch["modality"] == "video"
    assert vid_ch["delivery"] == "step_request"
    assert vid_ch["sources"] == ["workspace_video"]
    assert vid_ch["media_types"] == ["video/mp4", "video/webm"]
    assert vid_ch["max_items"] == 4
    assert vid_ch["max_bytes_per_item"] == 209715200
    assert vid_ch["required"] is False

    # Guardrail #1570: zero outer_agent channels (no workspace_file channel pointing to mutable data/rollouts/).
    plan = resolve_plan(declared)
    assert plan.channels(OUTER_AGENT) == []
    assert [c["id"] for c in plan.channels(INNER_MODEL)] == ["target_images", "target_videos"]


def test_wildclaw_weights_27b_config_enables_offline_env_sandbox_and_inference_service():
    from multivac_rsi.compute.service_scope import (
        configured_service_only_roles,
        configured_service_roles,
    )
    from multivac_rsi.spec import TaskSpec

    raw = json.loads(WEIGHTS_CONFIG.read_text(encoding="utf-8"))
    ts_opts = raw["task_setup"]["options"]
    overrides = ts_opts["overrides"]

    assert ts_opts["research_services"] == ["training", "inference"]
    assert overrides["service_only_roles"] == ["train", "infer"]
    assert overrides["agent_requestable"] == ["worker", "env", "train", "infer"]
    assert overrides["roles"]["env"] == {"network": "none"}
    assert overrides["roles"]["infer"] == {"max_gpu": 1, "network": "none"}
    assert overrides["lease_images"]["env"] == "{site:wildclawbench_openclaw_image}"
    assert overrides["lease_images"]["infer"] == "{site:gpu_vllm_qwen3_5_lora}"

    import dataclasses

    # Verify configured_service_only_roles accepts the overridden TaskSpec (same path as Host.create).
    base_spec = TaskSpec.load(PACKAGE / "task_spec.json")
    extra = dict(base_spec.extra)
    extra["service_only_roles"] = list(overrides["service_only_roles"])
    overridden = dataclasses.replace(
        base_spec,
        agent_requestable=tuple(overrides["agent_requestable"]),
        extra=extra,
    )
    services = configured_service_roles(overridden)
    service_only = configured_service_only_roles(overridden, services)
    assert {r.value for r in service_only} == {"train", "infer"}

    # Inference block matches training base model + accept_15..18 max_cpu_per_lease=8 ceiling.
    inf = raw["inference"]
    assert inf["adapter_config"]["adapter"] == "vllm_batch"
    assert inf["adapter_config"]["lease"]["image"] == "{site:gpu_vllm_qwen3_5_lora}"
    assert inf["adapter_config"]["lease"]["gpu"] == 1
    assert inf["adapter_config"]["lease"]["cpu"] <= 8
    assert inf["training_outputs"] is True
    assert inf["input_roots"] == ["queries"]
    writable = ts_opts["workspace"]["writable"]
    assert {"path": "queries", "mode": "777"} in writable
    assert inf["models"]["base"] == raw["training"]["model"]


def test_wildclaw_prompts_document_offline_env_ffmpeg_and_infer():
    brief = " ".join((PACKAGE / "agent_protocol_weights.md").read_text(encoding="utf-8").split())
    agents = " ".join(STARTER_AGENTS.read_text(encoding="utf-8").split())

    for text in (brief, agents):
        assert 'network: "none"' in text
        assert "ffmpeg" in text
        assert "multivac-rsi infer" in text
        assert "queries/" in text
        assert "env" in text
    assert "data/trajectories" not in brief
    assert "You will not be shown the tasks" in brief
