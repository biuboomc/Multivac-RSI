"""Validation tests for public reproducible framework Dockerfiles (docker/frameworks/)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from multivac_rsi import library_catalog

REPO_ROOT = Path(__file__).resolve().parents[1]
FW_DIR = REPO_ROOT / "docker/frameworks"
MANIFEST_PATH = FW_DIR / "manifest.json"

EXPECTED_42_IDS = {
    # Base (6)
    "pytorch", "transformers", "peft", "accelerate", "deepspeed", "fsdp",
    # Train (13)
    "llamafactory", "ms_swift", "axolotl", "unsloth", "trl",
    "verl", "dare", "openrlhf", "roll", "slime", "nemo_rl", "megatron_lm", "litgpt",
    # Inference / Serving (10)
    "vllm_batch", "sglang", "tensorrt_llm", "lmdeploy", "llama_cpp",
    "mlx_lm", "ollama", "triton_server", "ray_serve", "tgi",
    # Eval (11)
    "lm_eval_harness", "opencompass", "evalscope", "lighteval", "inspect_ai",
    "vlmevalkit", "lmms_eval", "harbor", "ragas", "deepeval", "promptfoo",
    # Perf (2)
    "guidellm", "genai_perf",
}

STAGE_RE = re.compile(r"^FROM\s+\S+\s+AS\s+([a-z0-9][a-z0-9._-]*)\s*$", re.MULTILINE)


def _stages_in(dockerfile: Path) -> set[str]:
    return set(STAGE_RE.findall(dockerfile.read_text(encoding="utf-8")))


def test_manifest_covers_all_42_catalog_frameworks():
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    entries = data["frameworks"]
    ids = [item["id"] for item in entries]
    assert len(ids) == len(set(ids)) == 42
    assert set(ids) == EXPECTED_42_IDS

    catalog_by_id = {item.id: item for item in library_catalog.CATALOG}
    for item in entries:
        assert item["id"] in catalog_by_id, f"unknown catalog id: {item['id']}"
        assert item["role"] == catalog_by_id[item["id"]].role, item["id"]


def test_every_manifest_target_exists_in_its_dockerfile():
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    stage_cache: dict[Path, set[str]] = {}
    for item in data["frameworks"]:
        df = REPO_ROOT / item["dockerfile"]
        assert df.is_file(), f"missing Dockerfile: {df}"
        if df not in stage_cache:
            stage_cache[df] = _stages_in(df)
        assert item["target"] in stage_cache[df], (
            f"{item['id']} target {item['target']!r} not found in {item['dockerfile']} "
            f"(available: {sorted(stage_cache[df])})"
        )


def test_public_framework_dockerfiles_have_no_private_or_site_placeholders():
    for path in sorted(FW_DIR.iterdir()):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        assert "{site:" not in text, f"{path.name} must not depend on private site placeholders"
        assert "pjlab" not in text.lower(), f"{path.name} must not reference private registries"
