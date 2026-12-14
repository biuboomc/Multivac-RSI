#!/usr/bin/env python3
"""Scaffold a self-contained E5 script-judge problem package and run_config.

Standalone standard-library script (safe to run with ``python3 -I``; imports
nothing from ``multivac_rsi``).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


JUDGE_TEMPLATE = """#!/usr/bin/env python3
\"\"\"Caller-supplied judge script for {task_id}.

Contract:
  Receives --candidate, --split, --data, --repeat, --seed, --out.
  Writes a JSON object with `metrics` (and optional `per_task`, `notes`) to --out.
\"\"\"
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path


def load_solver(candidate_dir: Path):
    target = candidate_dir / "solution.py"
    if not target.is_file():
        raise FileNotFoundError(f"candidate missing solution.py: {{target}}")
    spec = importlib.util.spec_from_file_location("candidate_solution", target)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load module from {{target}}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    data_path = Path(args.data)
    cases_file = data_path / "cases.json" if data_path.is_dir() else data_path
    cases = json.loads(cases_file.read_text(encoding="utf-8"))
    mod = load_solver(Path(args.candidate))

    per_task = {{}}
    total = 0.0
    for case in cases:
        cid = str(case["id"])
        expected = case["expected"]
        try:
            got = mod.solve(case["input"])
            ok = 1.0 if got == expected else 0.0
        except Exception:
            ok = 0.0
        per_task[cid] = ok
        total += ok

    score = total / max(1, len(cases))
    payload = {{
        "metrics": {{"{metric}": score}},
        "per_task": per_task,
        "notes": f"split={{args.split}} repeat={{args.repeat}} seed={{args.seed}} passed={{int(total)}}/{{len(cases)}}",
    }}
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""


SEED_SOLUTION = """\"\"\"Editable starting solution for the inner RSI Agent.\"\"\"
from __future__ import annotations


def solve(x):
    # Replace with a real implementation; baseline intentionally returns 0.
    return 0
"""


PRACTICE_CASES = [
    {"id": "p1", "input": [1, 2, 3], "expected": 6},
    {"id": "p2", "input": [10, -2, 4], "expected": 12},
    {"id": "p3", "input": [5, 5], "expected": 10},
]

SEALED_CASES = [
    {"id": "s1", "input": [7, 8, 9], "expected": 24},
    {"id": "s2", "input": [-5, 5, 100], "expected": 100},
    {"id": "s3", "input": [0, 42, -12, 10], "expected": 40},
]


def build_task_spec(task_id: str, metric: str, direction: str) -> dict:
    return {
        "schema_version": "multivac_rsi.task_spec.v1",
        "task_id": task_id,
        "title": f"Custom script-judge problem: {task_id}",
        "goal": {
            "primary_metric": metric,
            "direction": direction,
            "description": f"Improve solution.py to {direction} {metric} as measured by judge/judge.py.",
        },
        "candidate": {
            "kind": "code",
            "path": "solution",
        },
        "budget": {
            "wall_s": 7200,
            "max_attempts": 12,
            "lease_count": 32,
            "max_concurrent_leases": 2,
        },
    }


def build_run_config(
    *,
    task_id: str,
    metric: str,
    direction: str,
    repeats: int,
    final_repeats: int,
    backend: str,
    judge_execution: str,
) -> dict:
    compute_cfg: dict = {"backend": backend, "options": {}}
    if backend == "docker":
        compute_cfg["options"] = {"workspace_root": "{run_dir}/workspace"}

    eval_options: dict = {
        "judge": {
            "path": "judge/judge.py",
            "argv": [
                "{python}",
                "{judge}",
                "--candidate",
                "{candidate}",
                "--split",
                "{split}",
                "--data",
                "{data}",
                "--repeat",
                "{repeat}",
                "--seed",
                "{seed}",
                "--out",
                "{out}",
            ],
            "timeout_s": 120,
            "name": f"{task_id}-judge",
            "version": "1.0",
            "env": {},
            "pass_env": [],
        },
        "splits": {
            "practice": "splits/practice",
            "sealed": "splits/sealed",
        },
        "feedback_split": "practice",
        "final_split": "sealed",
        "agent_split": "practice",
        "metrics": [
            {
                "id": metric,
                "direction": direction,
                "primary": True,
                "aggregate": "mean",
                "public": True,
            }
        ],
        "candidate_kind": "code",
        "reference_id": "baseline",
        "repeats": repeats,
        "final_repeats": final_repeats,
        "execution": judge_execution,
    }
    if judge_execution == "compute":
        eval_options["evaluator_compute"] = compute_cfg

    return {
        "schema_version": "multivac_rsi.run_config.v1",
        "package": "{config_dir}",
        "compute": compute_cfg,
        "agent": {
            "transport": "local_process" if backend == "local" else "compute_worker",
            "harness": "dsh",
            "driver": {
                "provider": "openai_compatible",
                "model": "{site:driver_model}",
                "base_url": "{site:driver_base_url}",
                "api_key_env": "OPENAI_API_KEY",
            },
        },
        "task_setup": {
            "plugin": "configured",
            "options": {
                "workspace": {
                    "seed": [
                        {"from": "package:workspace_seed", "to": "solution", "file_mode": "0644"}
                    ]
                },
                "references": {
                    "baseline": "package:references/baseline",
                },
                "evaluation": {
                    "plugin": "script-judge",
                    "options": eval_options,
                },
                "final": {
                    "split": "sealed",
                    "candidates": ["selected", "baseline"],
                },
            },
        },
    }


def scaffold(
    output: Path,
    *,
    task_id: str,
    metric: str,
    direction: str,
    repeats: int,
    final_repeats: int,
    backend: str,
    judge_execution: str,
) -> Path:
    if not SAFE_ID.fullmatch(task_id):
        raise ValueError("task_id must match " + SAFE_ID.pattern)
    if not SAFE_ID.fullmatch(metric):
        raise ValueError("metric must match " + SAFE_ID.pattern)
    if direction not in {"maximize", "minimize"}:
        raise ValueError("direction must be maximize or minimize")
    if repeats < 1 or final_repeats < 1:
        raise ValueError("repeats and final_repeats must be >= 1")

    root = output.resolve()
    for sub in ("workspace_seed", "references/baseline", "judge", "splits/practice", "splits/sealed"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    (root / "task_spec.json").write_text(
        json.dumps(build_task_spec(task_id, metric, direction), indent=2) + "\n",
        encoding="utf-8",
    )
    (root / "workspace_seed" / "solution.py").write_text(SEED_SOLUTION, encoding="utf-8")
    (root / "references" / "baseline" / "solution.py").write_text(SEED_SOLUTION, encoding="utf-8")
    judge_file = root / "judge" / "judge.py"
    judge_file.write_text(
        JUDGE_TEMPLATE.format(task_id=task_id, metric=metric),
        encoding="utf-8",
    )
    judge_file.chmod(0o755)
    (root / "splits" / "practice" / "cases.json").write_text(
        json.dumps(PRACTICE_CASES, indent=2) + "\n", encoding="utf-8"
    )
    (root / "splits" / "sealed" / "cases.json").write_text(
        json.dumps(SEALED_CASES, indent=2) + "\n", encoding="utf-8"
    )
    (root / "run_config.json").write_text(
        json.dumps(
            build_run_config(
                task_id=task_id,
                metric=metric,
                direction=direction,
                repeats=repeats,
                final_repeats=final_repeats,
                backend=backend,
                judge_execution=judge_execution,
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scaffold a script-judge problem package for multivac_rsi.")
    parser.add_argument("--output", required=True, help="Target directory for the problem bundle.")
    parser.add_argument("--task-id", required=True, help="Safe identifier for the task.")
    parser.add_argument("--metric", default="score", help="Primary metric name (default: score).")
    parser.add_argument("--direction", choices=("maximize", "minimize"), default="maximize")
    parser.add_argument("--repeats", type=int, default=1, help="Gate judge repeats (default: 1).")
    parser.add_argument("--final-repeats", type=int, default=3, help="Sealed final judge repeats (default: 3).")
    parser.add_argument("--backend", default="docker", help="Compute backend name (docker, local, or cluster plugin).")
    parser.add_argument("--judge-execution", choices=("local", "compute"), default="local")
    args = parser.parse_args(argv)

    root = scaffold(
        Path(args.output),
        task_id=args.task_id,
        metric=args.metric,
        direction=args.direction,
        repeats=args.repeats,
        final_repeats=args.final_repeats,
        backend=args.backend,
        judge_execution=args.judge_execution,
    )
    print(json.dumps({"ok": True, "bundle": str(root), "run_config": str(root / "run_config.json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
