from __future__ import annotations

import json
from pathlib import Path

from rsiplat.eval_config import (
    SCHEMA_VERSION,
    adapter_catalog,
    from_mapping,
    load_evaluation_config,
)
from rsiplat.task_package import load_task_package


def test_unified_config_projects_initial_goal_without_host_fields():
    cfg = from_mapping({
        "schema_version": SCHEMA_VERSION,
        "config_id": "x",
        "benchmark": "demo",
        "baseline": {"required": True, "comparison": "matched", "secret": "drop"},
        "targets": [{
            "id": "t",
            "modality": "vlm",
            "adapter": "vlmevalkit",
            "suite": "demo-vlm",
            "metrics": [{"id": "accuracy", "target": 0.5}],
            "resources": {"image": "private-image"},
        }],
    })
    projected = cfg.agent_projection()
    assert projected["targets"][0]["modality"] == "vlm"
    assert "secret" not in json.dumps(projected)
    assert "image" not in json.dumps(projected)


def test_catalog_covers_llm_vlm_and_agent_ecosystems():
    modalities = {m for item in adapter_catalog() for m in item.modalities}
    assert {"llm", "vlm", "agent"} <= modalities
    assert any(item.id == "lm_eval_harness" for item in adapter_catalog())
    assert any(item.id == "inspect_ai" for item in adapter_catalog())


def test_task_package_exposes_configured_initial_goals():
    root = Path(__file__).parents[1] / "examples/task_packages/rsibench_gpqa_diamond"
    package = load_task_package(root)
    assert package.host.evaluation_config is not None
    assert package.agent.evaluation_goals["config_id"] == "rsibench-gpqa-diamond-seed23"
    assert package.task_spec.extra["evaluation_goals"]["targets"][0]["metrics"][0]["id"] == "accuracy"
