from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from multivac_rsi.run_intent import RunIntent, RunIntentError, from_mapping
from multivac_rsi.task_package import load_task_package
from multivac_rsi.initialization import build_inventory, build_opening_brief, write_run_intent


def _raw() -> dict[str, object]:
    return {
        "schema_version": "multivac_rsi.run_intent.v1",
        "run_id": "run-1",
        "task_id": "external-task",
        "ownership": "agent_owned",
        "candidate_kind": "code",
        "evaluation": {
            "config_id": "eval-1",
            "modality": "agent",
            "adapter": "inspect_ai",
            "suite": "demo",
            "split": "validation",
            "metrics": [{"id": "success", "direction": "maximize", "minimum_delta": 0.01}],
            "feedback": "aggregate",
            "resources": {"gpu": 0},
            "evaluator_runtime": {
                "image": "registry/private@sha256:deadbeef",
                "dependency_lock": "secret/requirements.lock",
                "fingerprint": "sha256:evaluator",
            },
        },
        "adapters": {
            "compute": {"name": "custom-cluster", "secret": "do-not-project"},
            "evaluation": {"name": "inspect_ai"},
        },
        "stop": {"mode": "attempts", "min_attempts": 2, "max_attempts": 3},
        "monitor": {"rules": "host/monitor_rules.json"},
        "visibility": {"feedback": "aggregate", "deny": ["gold", "secrets"]},
        "recursive": {"levels": [{"level": 0, "worker_id": "rsi-l0", "image": "private/image:latest"}]},
    }


def test_run_intent_projects_initial_goal_without_host_runtime_or_secrets():
    intent = from_mapping(_raw())
    projected = intent.agent_projection()
    blob = json.dumps(projected, ensure_ascii=False)
    assert projected["task_id"] == "external-task"
    assert projected["candidate_kind"] == "code"
    assert projected["evaluation"]["adapter"] == "inspect_ai"
    assert "private@sha256" not in blob
    assert "requirements.lock" not in blob
    assert "monitor_rules" not in blob
    assert "do-not-project" not in blob
    assert "private/image" not in blob
    assert projected["iteration_stop"]["max_attempts"] == 3


def test_run_intent_rejects_missing_required_sections():
    raw = _raw()
    del raw["evaluation"]
    with pytest.raises(RunIntentError, match="evaluation"):
        from_mapping(raw)


def test_run_intent_rejects_unknown_schema():
    raw = _raw()
    raw["schema_version"] = "multivac_rsi.run_intent.v0"
    with pytest.raises(RunIntentError, match="schema"):
        RunIntent.from_mapping(raw)


def test_task_package_synthesizes_and_projects_run_intent():
    root = __import__("pathlib").Path(__file__).parents[1] / "examples/task_packages/rsibench_gpqa_diamond"
    package = load_task_package(root)
    assert package.host.run_intent is not None
    assert package.host.run_intent.ownership == "agent_owned"
    projected = package.agent.run_intent
    assert projected["candidate_kind"] == "weights"
    assert projected["evaluation"]["adapter"] == "rsibench_gpqa_heval"
    assert projected["iteration_stop"]["max_attempts"] == 5
    assert "run_intent" in package.task_spec.extra


def test_startup_run_intent_is_immutable(tmp_path):
    projection = from_mapping(_raw()).agent_projection()
    path = write_run_intent(tmp_path, projection)
    assert json.loads(path.read_text(encoding="utf-8"))["run_id"] == "run-1"
    assert write_run_intent(tmp_path, projection) == path
    changed = dict(projection)
    changed["run_id"] = "different"
    with pytest.raises(ValueError, match="immutable"):
        write_run_intent(tmp_path, changed)


def test_agent_owned_inventory_exposes_stop_and_brief_protocol_only(tmp_path):
    extra = {
        "iteration_stop": {"mode": "attempts", "min_attempts": 2, "max_attempts": 3},
        "evaluation_goals": {"ownership": "agent_owned", "targets": []},
        "run_intent": {"ownership": "agent_owned", "candidate_kind": "code"},
    }
    ctx = SimpleNamespace(
        workspace=tmp_path,
        work=None,
        compatibility=None,
        task=SimpleNamespace(task_id="t", goal="goal", extra=extra),
    )
    inventory = build_inventory(ctx)
    assert inventory["iteration_stop"]["max_attempts"] == 3
    brief = build_opening_brief(ctx)
    assert "agent_owned" in brief
    assert ".rsi/agent_next.json" in brief


def test_run_intent_detaches_nested_authority_from_input():
    raw = _raw()
    intent = from_mapping(raw)
    raw["evaluation"]["metrics"][0]["direction"] = "minimize"
    raw["evaluation"]["evaluator_runtime"]["image"] = "replacement"
    assert intent.to_dict()["evaluation"]["metrics"][0]["direction"] == "maximize"
    assert intent.to_dict()["evaluation"]["evaluator_runtime"]["image"] == "registry/private@sha256:deadbeef"


def test_run_intent_rejects_nested_mutation():
    intent = from_mapping(_raw())
    with pytest.raises(TypeError):
        intent.evaluation["metrics"][0]["direction"] = "minimize"
    with pytest.raises(TypeError):
        intent.stop["max_attempts"] = 999


def test_run_intent_exports_do_not_mutate_authority():
    intent = from_mapping(_raw())
    exported = intent.to_dict()
    exported["evaluation"]["metrics"][0]["direction"] = "minimize"
    projection = intent.agent_projection()
    projection["iteration_stop"]["max_attempts"] = 999
    assert json.loads(json.dumps(intent.to_dict()))["evaluation"]["metrics"][0]["direction"] == "maximize"
    assert intent.agent_projection()["iteration_stop"]["max_attempts"] == 3


@pytest.mark.parametrize("unsafe", [float("nan"), float("inf"), object(), {1: "ambiguous-key"}])
def test_run_intent_rejects_non_json_authority(unsafe):
    raw = _raw()
    raw["monitor"]["extension"] = unsafe
    with pytest.raises(RunIntentError, match="JSON"):
        from_mapping(raw)
