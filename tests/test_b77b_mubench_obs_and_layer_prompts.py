"""Batch 77b tests: mu-Bench observations.json, --max-sessions/ASR_CONCURRENCY, $RSI_AGENT_ASR_URL docs & Pillar 0B layer prompts."""
from __future__ import annotations

import json
import re
from pathlib import Path

from multivac_rsi.observation.channels import load_declaration

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "examples/task_packages/mu_bench_minicpmo45"
LAYER_HARNESS = ROOT / "examples/multilayer/layer/harness"


def test_mubench_observations_manifest_and_schema():
    manifest = json.loads((PACKAGE / "manifest.json").read_text(encoding="utf-8"))
    assert manifest.get("observations") == "observations.json"

    raw = json.loads((PACKAGE / "observations.json").read_text(encoding="utf-8"))
    assert raw["schema_version"] == "multivac_rsi.observations.v1"

    # Strict Pillar 0B: zero outer_agent visibility on inner-model evaluation channels/sources.
    for src in raw["sources"]:
        assert src["visible_to"] == ["inner_model"], src
        assert src["origin"] == "environment_step", src

    channels_by_id = {ch["id"]: ch for ch in raw["channels"]}
    assert set(channels_by_id) == {"voice_stream", "tool_results"}
    assert channels_by_id["voice_stream"]["modality"] == "audio"
    assert channels_by_id["voice_stream"]["delivery"] == "step_request"
    assert channels_by_id["voice_stream"]["role"] == "inner_model"
    assert channels_by_id["voice_stream"]["media_types"] == ["audio/wav", "audio/pcm"]
    assert channels_by_id["voice_stream"]["required"] is True

    assert channels_by_id["tool_results"]["modality"] == "text"
    assert channels_by_id["tool_results"]["delivery"] == "step_request"
    assert channels_by_id["tool_results"]["role"] == "inner_model"
    assert channels_by_id["tool_results"]["required"] is False

    # Snaps directly onto Batch 77a expanded CHANNEL_MODALITIES.
    loaded = load_declaration(raw)
    assert [ch["id"] for ch in loaded["channels"]] == ["voice_stream", "tool_results"]


def test_runner_passes_max_sessions_and_asr_concurrency_for_workers():
    runner_src = (PACKAGE / "adapters/runner.py").read_text(encoding="utf-8")
    assert '"--max-sessions", str(workers)' in runner_src
    assert 'ASR_CONCURRENCY=str(max(2, workers))' in runner_src
    assert '"--workers", str(options.get("workers", 1))' in runner_src


def test_protocol_and_brief_document_optional_agent_asr_url_generically():
    protocol = (PACKAGE / "agent_protocol.md").read_text(encoding="utf-8")
    brief = (PACKAGE / "opening_brief.md").read_text(encoding="utf-8")

    for required in (
        "$RSI_AGENT_ASR_URL",
        "os.environ.get(\"RSI_AGENT_ASR_URL\")",
        "/v1/audio/transcriptions",
        "multipart/form-data",
        "25 MiB",
        "180 s",
        "Retry-After",
    ):
        assert required in protocol, f"missing {required!r} in agent_protocol.md"
    assert "$RSI_AGENT_ASR_URL" in brief

    # Zero hardcoded internal hosts/ports in docs (Pillar 0A).
    for doc in (protocol, brief):
        assert not re.search(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", doc)
        assert ":22988" not in doc and ":22989" not in doc


def test_layer_harness_agents_md_and_skill_rules_and_pillar_0b():
    agents_md = (LAYER_HARNESS / "AGENTS.md").read_text(encoding="utf-8")
    skill_md = (LAYER_HARNESS / "skills/lower-observation.md").read_text(encoding="utf-8")

    assert len(agents_md) <= 4500, f"AGENTS.md exceeds 4500 chars: {len(agents_md)}"

    for required in (
        "multivac-rsi observation status",
        "multivac-rsi observation define --channel",
        "multivac-rsi layer commit-patch",
        "1-sample local dry run",
        "single-run argmax",
    ):
        assert required in agents_md, f"missing {required!r} in AGENTS.md"

    assert "multivac-rsi observation status" in skill_md
    assert "multivac-rsi observation define" in skill_md
    assert "multivac-rsi layer commit-patch" in skill_md

    # Strict Pillar 0B: zero task, model, or scheduler specifics in shared layer harness.
    combined = (agents_md + "\n" + skill_md).lower()
    for forbidden in (
        "mubench", "mu-bench", "minicpm", "sage-interaction", "cosyvoice", "whisper",
        "wildclaw", "osworld", "roadef", "tasr26", "pka", "color_safety",
        "rjob", "slurm", "pjlab", "ai4good", "qwen", "deepseek", "claude", "codex",
    ):
        assert forbidden not in combined, f"Pillar 0B leak in shared layer harness: {forbidden!r}"
