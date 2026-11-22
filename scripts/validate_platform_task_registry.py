"""Validate the machine-readable cross-task adaptation registry."""

from __future__ import annotations

import json
from pathlib import Path


REQUIRED = {
    "id", "branch", "candidate_kind", "target", "feedback", "stop",
    "evaluator", "evaluation", "monitor", "ownership", "evidence", "limitation",
}
STOP_REQUIRED = {"mode", "min_attempts", "max_attempts"}


def validate(path: Path) -> list[str]:
    errors: list[str] = []
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("schema_version") != "multivac_rsi.platform_task_registry.v1":
        errors.append("unexpected schema_version")
    tasks = raw.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        return errors + ["tasks must be a non-empty list"]
    seen: set[str] = set()
    for i, task in enumerate(tasks):
        if not isinstance(task, dict):
            errors.append(f"tasks[{i}] must be an object")
            continue
        missing = REQUIRED - set(task)
        if missing:
            errors.append(f"tasks[{i}] missing {sorted(missing)}")
        ident = task.get("id")
        if ident in seen:
            errors.append(f"duplicate task id {ident!r}")
        seen.add(str(ident))
        stop = task.get("stop")
        if not isinstance(stop, dict) or STOP_REQUIRED - set(stop):
            errors.append(f"tasks[{i}] invalid stop policy")
        evaluator = task.get("evaluator")
        if not isinstance(evaluator, dict) or not evaluator.get("backend"):
            errors.append(f"tasks[{i}] invalid evaluator")
        evaluation = task.get("evaluation")
        if not isinstance(evaluation, dict) or not evaluation.get("adapter") or not evaluation.get("modality"):
            errors.append(f"tasks[{i}] invalid unified evaluation target")
        monitor = task.get("monitor")
        if not isinstance(monitor, dict) or monitor.get("required") is not True:
            errors.append(f"tasks[{i}] invalid monitor contract")
        ownership = task.get("ownership")
        if ownership != "agent_owned":
            errors.append(f"tasks[{i}] current ownership must be agent_owned")
    return errors


def main() -> int:
    path = Path(__file__).parents[1] / "examples" / "task_packages" / "five_reproduction_registry.json"
    errors = validate(path)
    if errors:
        for error in errors:
            print(f"FAIL: {error}")
        return 1
    count = len(json.loads(path.read_text(encoding='utf-8'))['tasks'])
    print(json.dumps({"ok": True, "registry": str(path), "tasks": count}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
