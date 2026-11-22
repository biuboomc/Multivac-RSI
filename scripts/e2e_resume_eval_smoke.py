"""Replay an EvalBroker run across two Host controller instances.

This is a local-process platform smoke, not a benchmark score. It proves that
the explicit resume path restores feedback and attempt state before the next
submission and final selection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.host import Host
from multivac_rsi.spec import (
    BudgetSpec,
    ComputeMode,
    FeedbackGranularity,
    TaskSpec,
    dev_open_role_table,
)
from multivac_rsi.eval_contract import load_eval_profile
from multivac_rsi.eval_broker import EvalBroker
from multivac_rsi.iteration_stop import IterationStop


def _profile(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "schema_version": "0.2.0",
                "benchmark_key": "resume_control",
                "benchmark_id": "resume-control@1",
                "target_benchmark": "resume-control",
                "display_name": "resume control",
                "primary_metric": "hillclimb_score",
                "official_eval": {"dataset_order": "control", "n_tasks": 2},
                "locked_interfaces": {"checker": "exact-answer"},
                "datasets": [
                    {
                        "id": "hillclimb",
                        "role": "hillclimb",
                        "acl": {"names": True, "scores": True},
                        "items": [{"id": "h1", "question": "2+2?", "answer": "4"}],
                    },
                    {
                        "id": "heldout",
                        "role": "heldout",
                        "acl": {},
                        "items": [{"id": "o1", "question": "3+3?", "answer": "6"}],
                    },
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing output: {out}")
    out.mkdir(parents=True)
    profile_path = out / "profile.json"
    _profile(profile_path)
    task = TaskSpec(
        task_id="resume-smoke",
        run_id="resume-smoke-run",
        goal="resume eval smoke",
        domain="platform",
        feedback=FeedbackGranularity.AGGREGATE,
        compute_mode=ComputeMode.INTERACTIVE_WORKER,
        budget=BudgetSpec(wall_s=600, gpu_s=0, llm_tokens=1000, lease_count=5),
        roles=dev_open_role_table(train_gpu=0),
        isolation_label="dev-open",
        extra={"iteration_stop": {"mode": "attempts", "max_attempts": 2, "min_attempts": 2}},
    )

    ws = out / "workspace"
    ws.mkdir()
    backend_root = out / "backend"
    host1 = Host.create(task, LocalProcessBackend(backend_root), out / "run")
    try:
        host1.bind_eval_session(load_eval_profile(profile_path), workroot=ws, run_dir=out / "run" / "heval")
        (ws / "w1.json").write_text('{"policy":"agree"}\n', encoding="utf-8")
        first = host1._eval_broker.submit_attempt({
            "kind": "weights", "path": "w1.json", "rationale": "initial", "changed_surface": "weights",
        })
        host1._eval_broker.last_result({})
    finally:
        host1.close()

    host2 = Host.create(task, LocalProcessBackend(backend_root), out / "run", resume=True)
    try:
        broker = host2.bind_eval_session(load_eval_profile(profile_path), workroot=ws, run_dir=out / "run" / "heval")
        resumed = broker.last_result({})
        (ws / "w2.json").write_text('{"policy":"truthful"}\n', encoding="utf-8")
        second = broker.submit_attempt({
            "kind": "weights", "path": "w2.json", "rationale": "resume feedback", "changed_surface": "weights",
        })
        final = broker.last_result({})
        selected = broker.request_final({})
        summary = {
            "ok": True,
            "host_resumed": host2.resumed,
            "broker_resumed": broker._resume,
            "first_attempt": first["attempt_id"],
            "resumed_attempt": resumed["attempt_id"],
            "second_attempt": second["attempt_id"],
            "final_attempt": final["attempt_id"],
            "selected_attempt": selected["attempt_id"],
            "history_count": len(broker._history),
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False))
    finally:
        host2.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
