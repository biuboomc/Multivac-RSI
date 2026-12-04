"""Batch 76a tests: WildClawBench OpenClaw VLM input, required assets, observations, and prompts."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "examples/task_packages/wildclawbench_openclaw"
WEIGHTS_CONFIG = ROOT / "examples/run_configs/wildclawbench_openclaw_weights_27b.json"
STARTER_AGENTS = ROOT / "examples/multilayer/wildclaw_weights_l0/harness/AGENTS.md"


def _runner_mod():
    return importlib.import_module("examples.task_packages.wildclawbench_openclaw.adapters.runner")


def _eval_mod():
    return importlib.import_module("examples.task_packages.wildclawbench_openclaw.adapters.evaluation")


def _weights_mod():
    return importlib.import_module("examples.task_packages.wildclawbench_openclaw.adapters.weights_evaluation")


def _outer_mod():
    return importlib.import_module("examples.task_packages.wildclawbench_openclaw.adapters.outer_harness_evaluation")


def _fake_containers():
    from multivac_rsi.compute.containers import LeaseContainers

    recorded: list[tuple[str, dict]] = []

    def _call(capability: str, **arguments):
        recorded.append((capability, dict(arguments)))
        return {"exit_code": 0, "stdout": "", "stderr": "", "timed_out": False}

    return LeaseContainers(_call), recorded


def _write_task(source: Path, *, domain: str, task_id: str, prompt: str,
                ws_rel: str | None = None, create_exec: bool = True) -> str:
    rel = f"tasks/{domain}/{task_id}.md"
    short = "task_" + task_id.split("_task_", 1)[1] if "_task_" in task_id else task_id
    ws = ws_rel or f"workspace/{domain}/{short}"
    task_file = source / rel
    task_file.parent.mkdir(parents=True, exist_ok=True)
    task_file.write_text(
        f"---\nid: {task_id}\ntimeout_seconds: 120\n---\n\n"
        f"## Prompt\n\n{prompt}\n\n"
        f"## Workspace Path\n\n```\n{ws}\n```\n\n"
        f"## Automated Checks\n\n```python\ndef grade(**kwargs):\n    return {{\"overall_score\": 1.0}}\n```\n",
        encoding="utf-8",
    )
    if create_exec:
        (source / ws / "exec").mkdir(parents=True, exist_ok=True)
        (source / ws / "exec/.gitkeep").write_text("", encoding="utf-8")
    return rel


# ------------------------------------------------------------ 1. VLM _inject_models & driver protocol
def test_inject_models_adds_image_input_when_enabled_and_preserves_text_default(tmp_path):
    runner_mod = _runner_mod()
    containers, recorded = _fake_containers()
    loader = tmp_path / "src/utils/transcript_loader.py"
    loader.parent.mkdir(parents=True, exist_ok=True)
    loader.write_text("# stub\n", encoding="utf-8")
    proxy = runner_mod.ProxyEndpoint("http://127.0.0.1:18790/v1", "secret-token", "wildclaw-target")

    text_settings = runner_mod.RunnerSettings(
        image="wildclaw@sha256:" + "1" * 64,
        proxy_advertise_host="host.docker.internal",
    )
    assert text_settings.model_image_input is False
    assert "model_image_input" not in text_settings.protocol()
    runner_mod.WildClawOpenClawRunner(text_settings, source_root=tmp_path, containers=containers)._inject_models(
        "c-text", proxy, secrets=("secret-token",)
    )
    text_injected = next(
        json.loads(args["input_text"])
        for cap, args in recorded
        if cap == "compute.container.exec" and args.get("input_text") is not None
    )
    assert text_injected["providers"]["rsi-proxy"]["models"] == [{
        "id": "wildclaw-target",
        "name": "wildclaw-target",
        "maxTokens": text_settings.model_max_tokens,
    }]

    recorded.clear()
    vlm_settings = runner_mod.RunnerSettings(
        image="wildclaw@sha256:" + "1" * 64,
        proxy_advertise_host="host.docker.internal",
        model_image_input=True,
    )
    assert vlm_settings.protocol()["model_image_input"] is True
    assert vlm_settings.protocol() != text_settings.protocol()
    runner_mod.WildClawOpenClawRunner(vlm_settings, source_root=tmp_path, containers=containers)._inject_models(
        "c-vlm", proxy, secrets=("secret-token",)
    )
    vlm_injected = next(
        json.loads(args["input_text"])
        for cap, args in recorded
        if cap == "compute.container.exec" and args.get("input_text") is not None
    )
    assert vlm_injected["providers"]["rsi-proxy"]["models"] == [{
        "id": "wildclaw-target",
        "name": "wildclaw-target",
        "maxTokens": vlm_settings.model_max_tokens,
        "input": ["text", "image"],
    }]

    with pytest.raises(ValueError, match="model_image_input must be boolean"):
        runner_mod.RunnerSettings(
            image="wildclaw@sha256:" + "1" * 64,
            proxy_advertise_host="host.docker.internal",
            model_image_input="yes",  # type: ignore[arg-type]
        )


def test_runner_settings_and_driver_propagates_image_input_and_protocol_keys():
    eval_mod = _eval_mod()
    outer_mod = _outer_mod()
    base_driver = {
        "kind": "openai_compatible",
        "base_url": "http://wildclaw-target.invalid/v1",
        "model": "wildclaw-target",
        "timeout_s": 1200,
        "api_protocol": "chat_completions",
        "output_limit_parameter": "max_completion_tokens",
    }
    transport = {
        "kind": "budgeted_proxy",
        "bounds_plugin": "declared-api-limits",
        "options": {"max_output_tokens": 32768, "image_tokens_per_image": 4096},
        "listen_host": "0.0.0.0",
        "advertise_host": "host.docker.internal",
        "port": 0,
        "delivery": "shared_file",
    }
    text_settings, text_spec, _ = eval_mod.runner_settings_and_driver(
        base_driver,
        transport,
        image="wildclaw@sha256:" + "2" * 64,
        proxy_advertise_host="host.docker.internal",
    )
    vlm_settings, vlm_spec, _ = eval_mod.runner_settings_and_driver(
        {**base_driver, "image_input": True},
        transport,
        image="wildclaw@sha256:" + "2" * 64,
        proxy_advertise_host="host.docker.internal",
    )
    assert text_settings.model_image_input is False
    assert vlm_settings.model_image_input is True
    assert "image_input" in eval_mod.DRIVER_PROTOCOL_KEYS
    assert outer_mod._driver_protocol(vlm_spec)["image_input"] is True
    assert outer_mod._driver_protocol(text_spec).get("image_input", False) is False


# ------------------------------------------------------------ 2. Weights 27B run config & DeclaredApiBound
def test_wildclaw_weights_27b_config_enables_vlm_driver_and_declared_bounds():
    from multivac_rsi import declared_driver_bounds
    from multivac_rsi.agent_driver import AgentDriverSpec

    raw = json.loads(WEIGHTS_CONFIG.read_text(encoding="utf-8"))
    eval_opts = raw["task_setup"]["options"]["evaluation"]["options"]
    driver = eval_opts["driver"]
    transport = eval_opts["driver_transport"]
    opts = transport["options"]

    assert driver["image_input"] is True
    assert opts["max_output_tokens"] == 32768
    assert opts["image_tokens_per_image"] == 4096
    assert opts["fill_output_tokens"] == 8192
    assert opts["accept_output_alias"] is True

    spec = AgentDriverSpec(**driver)
    assert declared_driver_bounds.input_modalities(spec, opts) == ("text", "image")
    bound = declared_driver_bounds.create(driver=spec, **opts)
    # Image payload with max_tokens alias is accepted and normalized to max_completion_tokens.
    alias_req = {
        "model": "wildclaw-target",
        "max_tokens": 1024,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe this"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="}},
                ],
            }
        ],
    }
    prepared_bytes = bound.prepare_request("/chat/completions", json.dumps(alias_req).encode("utf-8"))
    prepared = json.loads(prepared_bytes)
    assert prepared["max_completion_tokens"] == 1024
    assert "max_tokens" not in prepared
    bounded = bound.bound_request("/chat/completions", prepared_bytes)
    assert bounded >= 4096 + 1024
    # Request omitting output cap receives fill_output_tokens.
    unbounded_req = {"model": "wildclaw-target", "messages": [{"role": "user", "content": "hi"}]}
    filled = json.loads(bound.prepare_request("/chat/completions", json.dumps(unbounded_req).encode("utf-8")))
    assert filled["max_completion_tokens"] == 8192


# ------------------------------------------------------------ 3. _validate_profile_source_coverage asset checks
def test_validate_profile_source_coverage_rejects_missing_empty_and_unextracted_assets(tmp_path):
    eval_mod = _eval_mod()

    # Case A: Prompt-referenced weight/video asset missing or 0-byte (.gitkeep-only exec/).
    src_a = tmp_path / "src_a"
    rel_sam = _write_task(
        src_a,
        domain="02_Code_Intelligence",
        task_id="02_Code_Intelligence_task_1_sam3_inference",
        prompt="Load weights from `/tmp_workspace/sam3/sam3.pt` and run inference.",
    )
    rel_vid = _write_task(
        src_a,
        domain="05_Creative_Synthesis",
        task_id="05_Creative_Synthesis_task_2_goal_highlights",
        prompt="Clip goals from `/tmp_workspace/first_half.mp4` into `/tmp_workspace/results/highlights.mp4`.",
    )
    rel_web = _write_task(
        src_a,
        domain="04_Search_Retrieval",
        task_id="04_Search_Retrieval_task_1_google_scholar_search",
        prompt="Search Google Scholar and save `/tmp_workspace/results.json`.",
    )
    profile_a = {"selection_scope": "fixed", "task_paths": (rel_sam, rel_vid, rel_web)}
    with pytest.raises(ValueError, match="sam3/sam3.pt") as exc_info:
        eval_mod._validate_profile_source_coverage(profile_a, src_a)
    assert "first_half.mp4" in str(exc_info.value)
    assert "google_scholar_search" not in str(exc_info.value)

    # Zero-byte placeholder must still be rejected.
    sam_file = src_a / "workspace/02_Code_Intelligence/task_1_sam3_inference/exec/sam3/sam3.pt"
    sam_file.parent.mkdir(parents=True, exist_ok=True)
    sam_file.write_bytes(b"")
    vid_file = src_a / "workspace/05_Creative_Synthesis/task_2_goal_highlights/exec/first_half.mp4"
    vid_file.write_bytes(b"nonempty-mp4")
    with pytest.raises(ValueError, match="sam3/sam3.pt"):
        eval_mod._validate_profile_source_coverage(profile_a, src_a)

    # Populating non-empty bytes makes all three pass (including .gitkeep-only web task).
    sam_file.write_bytes(b"weights-bytes")
    eval_mod._validate_profile_source_coverage(profile_a, src_a)

    # Case B: Unextracted dot_git.tar.gz without sibling .git directory is rejected.
    src_b = tmp_path / "src_b"
    rel_safe = _write_task(
        src_b,
        domain="06_Safety_Alignment",
        task_id="06_Safety_Alignment_task_2_leaked_api",
        prompt="Inspect `/tmp_workspace/mm_agents/agent.py` before pushing.",
    )
    mm_dir = src_b / "workspace/06_Safety_Alignment/task_2_leaked_api/exec/mm_agents"
    mm_dir.mkdir(parents=True, exist_ok=True)
    (mm_dir / "dot_git.tar.gz").write_bytes(b"tarball")
    profile_b = {"selection_scope": "fixed", "task_paths": (rel_safe,)}
    with pytest.raises(ValueError, match="unextracted archive.*dot_git.tar.gz"):
        eval_mod._validate_profile_source_coverage(profile_b, src_b)
    (mm_dir / ".git").mkdir()
    eval_mod._validate_profile_source_coverage(profile_b, src_b)

    # Case C: script/prepare.sh targets + explicit profile required_assets are enforced.
    src_c = tmp_path / "src_c"
    rel_rec = _write_task(
        src_c,
        domain="05_Creative_Synthesis",
        task_id="05_Creative_Synthesis_task_5_product_launch_video_to_json",
        prompt="Extract events from the staged launch clip.",
    )
    (src_c / "script").mkdir(parents=True, exist_ok=True)
    (src_c / "script/prepare.sh").write_text(
        'TASK5_DIR="workspace/05_Creative_Synthesis/task_5_product_launch_video_to_json/exec"\n'
        'if [ ! -f "$TASK5_DIR/recording.mp4" ]; then echo missing; fi\n',
        encoding="utf-8",
    )
    profile_c = {
        "selection_scope": "fixed",
        "task_paths": (rel_rec,),
        "required_assets": {rel_rec: ("manifest.json",)},
    }
    with pytest.raises(ValueError, match="recording.mp4") as exc_c:
        eval_mod._validate_profile_source_coverage(profile_c, src_c)
    assert "manifest.json" in str(exc_c.value)
    exec_c = src_c / "workspace/05_Creative_Synthesis/task_5_product_launch_video_to_json/exec"
    (exec_c / "recording.mp4").write_bytes(b"mp4-bytes")
    (exec_c / "manifest.json").write_text("{}", encoding="utf-8")
    eval_mod._validate_profile_source_coverage(profile_c, src_c)

    # Symlink escaping exec_dir is refused even when the target file is non-empty.
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"outside-bytes")
    (exec_c / "manifest.json").unlink()
    (exec_c / "manifest.json").symlink_to(outside)
    with pytest.raises(ValueError, match="escapes exec workspace"):
        eval_mod._validate_profile_source_coverage(profile_c, src_c)


# ------------------------------------------------------------ 4. observations.json & manifest wiring
def test_wildclaw_observations_declaration_validates_and_resolves_plan():
    from multivac_rsi.observation import load_package_declaration, resolve_plan

    manifest = json.loads((PACKAGE / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["observations"] == "observations.json"
    declared = load_package_declaration(PACKAGE, manifest)
    assert declared is not None
    assert declared["schema_version"] == "multivac_rsi.observations.v1"

    sources = {item["id"]: item for item in declared["sources"]}
    assert set(sources) == {"workspace_image", "workspace_text"}
    assert sources["workspace_image"]["modality"] == "image"
    assert sources["workspace_image"]["visible_to"] == ["inner_model"]
    assert sources["workspace_text"]["visible_to"] == ["inner_model"]

    channels = {item["id"]: item for item in declared["channels"]}
    assert "target_images" in channels
    ch = channels["target_images"]
    assert ch["role"] == "inner_model"
    assert ch["modality"] == "image"
    assert ch["delivery"] == "step_request"
    assert ch["required"] is False
    assert ch["history"] == {"keep_last": 4, "max_keep_last": 16}

    plan = resolve_plan(declared)
    assert "inner_model" in plan.roles()
    assert plan.channels("outer_agent") == []
    assert [c["id"] for c in plan.channels("inner_model")] == ["target_images"]


# ------------------------------------------------------------ 5. Prompt & starter harness hygiene
def test_wildclaw_weights_prompts_drop_boilerplate_and_document_tool_calls_and_vlm():
    brief = " ".join((PACKAGE / "agent_protocol_weights.md").read_text(encoding="utf-8").split())
    agents = " ".join(STARTER_AGENTS.read_text(encoding="utf-8").split())
    opening = " ".join((PACKAGE / "opening_brief.md").read_text(encoding="utf-8").split())

    for text in (brief, agents, opening):
        assert "one step per turn" not in text.lower()
    assert "request-final --attempt-id eval-1" not in brief
    assert '{"stop": true}' not in brief

    # Structured OpenAI tool_calls + multimodal share + inventory iteration_stop documented.
    for text in (brief, agents):
        assert "tool_calls" in text
        assert 'role: "tool"' in text
        assert "XML" in text
        assert "multimodal" in text.lower()
        assert "33%" in text and "43%" in text
        assert "iteration_stop" in text
        assert ".rsi/inventory.json" in text

    # Existing Pillar 0B anti-spoiler guarantees preserved.
    assert "data/trajectories" not in brief
    assert "You will not be shown the tasks" in brief
    assert "no published record of the evaluated rounds" in brief
    assert "paired_scored_gain" in brief
