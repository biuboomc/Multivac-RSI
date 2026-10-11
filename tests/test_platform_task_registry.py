from __future__ import annotations

import json
from pathlib import Path


def test_platform_task_registry_has_five_explicit_adaptations():
    path = Path(__file__).parents[1] / "examples/task_packages/platform_task_registry.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["schema_version"] == "rsiplat.platform_task_registry.v1"
    tasks = raw["tasks"]
    assert len(tasks) == 5
    assert {task["candidate_kind"] for task in tasks} == {
        "weights", "source_patch", "source_solver", "final_model"
    }
    for task in tasks:
        assert task["stop"]["min_attempts"] <= task["stop"]["max_attempts"]
        assert task["evaluator"]["backend"]
        assert task["evaluation"]["adapter"]
        assert task["monitor"]["required"] is True
        assert task["ownership"] == 'agent_owned'
        assert task["historical_evidence_ownership"]
        assert task["current_runtime_acceptance"] == 'pending'
        assert task["evidence"]
