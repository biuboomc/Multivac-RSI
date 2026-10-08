from __future__ import annotations

import json
from pathlib import Path

from rsiplat.eval_config import (
    SCHEMA_VERSION,
    adapter_catalog,
    from_mapping,
    load_evaluation_config,
    validate_evaluation_config,
    validate_ownership_config,
)
from rsiplat.task_package import load_task_package
from rsiplat.recursive_runtime import build_worker_plan, load_recursive_config, project_monitor_rows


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
            "input_contract": {"modalities": ["text", "image"], "dataset_path": "/secret"},
            "metrics": [{"id": "accuracy", "target": 0.5}],
            "evaluator_runtime": {"image": "private@sha256:x"},
            "resources": {"image": "private-image"},
        }],
    })
    projected = cfg.agent_projection()
    assert projected["targets"][0]["modality"] == "vlm"
    assert "secret" not in json.dumps(projected)
    assert "private@sha256:x" not in json.dumps(projected)
    assert projected["targets"][0]["input_contract"]["modalities"] == ["text", "image"]


def test_lifecycle_requirements_survive_evaluation_configuration_export():
    cfg = from_mapping({"config_id": "async", "benchmark": "external", "targets": [{
        "id": "main", "modality": "llm", "adapter": "command", "suite": "suite",
        "candidate_kind": "code", "metrics": [{"id": "score"}],
        "backend_api_version": "rsiplat.evaluation_backend.v1", "execution_mode": "async",
        "required_capabilities": ["asynchronous", "resume_completed"],
    }]})
    target = cfg.to_dict()["targets"][0]
    assert target["backend_api_version"] == "rsiplat.evaluation_backend.v1"
    assert target["execution_mode"] == "async"
    assert target["required_capabilities"] == ["asynchronous", "resume_completed"]


def test_catalog_covers_llm_vlm_and_agent_ecosystems():
    modalities = {m for item in adapter_catalog() for m in item.modalities}
    assert {"llm", "vlm", "agent"} <= modalities
    assert any(item.id == "lm_eval_harness" for item in adapter_catalog())
    assert any(item.id == "inspect_ai" for item in adapter_catalog())


def test_command_target_validation_is_static_and_requires_receipt_fingerprint():
    cfg = from_mapping({
        "config_id": "command",
        "benchmark": "b",
        "targets": [{
            "id": "t", "modality": "llm", "adapter": "command", "suite": "s",
            "metrics": [{"id": "accuracy"}],
            "stop": {"mode": "attempts"},
            "evaluator_runtime": {"command": ["python", "eval.py"]},
        }],
    })
    errors = validate_evaluation_config(cfg)
    assert any("receipt" in error for error in errors)
    assert any("fingerprint" in error for error in errors)


def test_runtime_validation_requires_digest_entrypoint_and_dependency_lock():
    cfg = from_mapping({
        "config_id": "runtime",
        "benchmark": "b",
        "targets": [{
            "id": "t", "modality": "llm", "adapter": "native", "suite": "s",
            "metrics": [{"id": "accuracy"}], "stop": {"mode": "attempts"},
            "evaluator_runtime": {"image": "repo:latest", "fingerprint": "x", "entrypoint": "run.py"},
        }],
    })
    errors = validate_evaluation_config(cfg)
    assert any("digest-pinned" in error for error in errors)
    assert any("dependency_lock" in error for error in errors)


def test_agent_owned_config_requires_task_iteration_stop_policy():
    cfg = from_mapping({
        "schema_version": SCHEMA_VERSION,
        "config_id": "agent-loop",
        "benchmark": "external",
        "ownership": "agent_owned",
        "targets": [{
            "id": "main", "modality": "llm", "adapter": "command", "suite": "external",
            "candidate_kind": "code", "feedback": "aggregate",
            "metrics": [{"id": "score"}],
            "stop": {"mode": "attempts", "min_attempts": 2, "max_attempts": 3},
        }],
    })
    assert any("iteration_stop" in error for error in validate_ownership_config(cfg, task_extra={}))
    assert validate_ownership_config(
        cfg, task_extra={"iteration_stop": {"mode": "attempts", "min_attempts": 2, "max_attempts": 3}}
    ) == []


def test_task_package_exposes_configured_initial_goals():
    root = Path(__file__).parents[1] / "examples/task_packages/rsibench_gpqa_diamond"
    package = load_task_package(root)
    assert package.host.evaluation_config is not None
    assert package.agent.evaluation_goals["config_id"] == "rsibench-gpqa-diamond-seed23"
    assert package.task_spec.extra["evaluation_goals"]["targets"][0]["metrics"][0]["id"] == "accuracy"


def test_recursive_config_plans_one_worker_per_level_and_projects_monitor_rows(tmp_path: Path):
    cfg = load_recursive_config(Path(__file__).parents[1] / "examples/task_packages/demo_control/recursive.json")
    plan = build_worker_plan(cfg, tmp_path)
    assert cfg.worker_count == 3
    assert plan[0].parent_worker_id is None
    assert plan[2].parent_worker_id == "rsi-l1"
    projected = project_monitor_rows([
        {"event": "submit", "aggregate": 0.4, "path": "/hidden/path", "gold": "A"},
        {"event": "last_result", "aggregate": 0.5, "scores": {"per_item": {"x": 1}}},
    ], level=1)
    blob = json.dumps(projected)
    assert "hidden" not in blob and "gold" not in blob and "per_item" not in blob
    assert projected[0]["aggregate"] == 0.4
