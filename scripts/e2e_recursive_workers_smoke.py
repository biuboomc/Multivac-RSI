"""Local multi-level Recursive RSI worker contract smoke.

This is intentionally backend-neutral: it uses an injected fake worker
spawner, writes a child Monitor journal, and verifies the parent-safe replay.
It does not request GPU, contact rjob, or run an evaluator.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rsiplat.recursive_runtime import (
    RecursiveWorkerCoordinator,
    load_recursive_config,
    replay_monitor_trajectory,
)


class _Worker:
    def __init__(self, worker_id: str):
        self.worker_id = worker_id
        self.stopped = False

    def stop(self) -> None:
        self.stopped = True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "examples/task_packages/demo_control/recursive.json")
    parser.add_argument("--out", type=Path, default=Path("runs/recursive-workers-smoke"))
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    config = load_recursive_config(args.config)
    workers: list[_Worker] = []
    coordinator = RecursiveWorkerCoordinator(
        config,
        spawn=lambda spec: workers.append(_Worker(spec.worker_id)) or workers[-1],
    )
    started = coordinator.start()
    assert [w.worker_id for w in started] == ["rsi-l0", "rsi-l1", "rsi-l2"]

    child_journal = out / "rsi-l0" / "monitor_trajectory.jsonl"
    child_journal.parent.mkdir(parents=True)
    child_journal.write_text(
        json.dumps({"event": "submit", "aggregate": 0.4, "path": "/private", "gold": "A"})
        + "\n"
        + json.dumps({"event": "last_result", "aggregate": 0.5, "scores": {"per_item": {"q": 1}}})
        + "\n",
        encoding="utf-8",
    )
    replay = coordinator.replay_child(1, child_journal, out / "rsi-l1" / "parent_replay.jsonl")
    blob = json.dumps(replay, ensure_ascii=False).lower()
    assert "gold" not in blob and "private" not in blob and "per_item" not in blob
    coordinator.stop()
    assert all(w.stopped for w in workers[::-1])
    result = {"ok": True, "worker_count": len(started), "replay_events": replay["event_count"],
              "all_stopped_bottom_up": True}
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
