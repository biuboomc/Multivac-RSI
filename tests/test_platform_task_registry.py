from __future__ import annotations

import json
from pathlib import Path


def test_the_registry_says_it_covers_the_five_reproductions_and_not_the_packages():
    """Five entries in a file called platform_task_registry.json, sitting among
    twenty-three task package directories, reads as an index that lost eighteen."""
    path = Path(__file__).parents[1] / "examples/task_packages/five_reproduction_registry.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["schema_version"] == "multivac_rsi.platform_task_registry.v1"
    assert "five research reproductions" in raw["scope"]
    packages = [p for p in path.parent.iterdir() if p.is_dir()]
    assert len(packages) > len(raw["tasks"]), "the registry is not an index of the packages"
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
