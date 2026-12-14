#!/usr/bin/env python3
"""Caller-supplied judge script for script-judge-example.

Contract:
  Receives --candidate, --split, --data, --repeat, --seed, --out.
  Writes a JSON object with `metrics` (and optional `per_task`, `notes`) to --out.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path


def load_solver(candidate_dir: Path):
    target = candidate_dir / "solution.py"
    if not target.is_file():
        raise FileNotFoundError(f"candidate missing solution.py: {target}")
    spec = importlib.util.spec_from_file_location("candidate_solution", target)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load module from {target}")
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

    per_task = {}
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
    payload = {
        "metrics": {"accuracy": score},
        "per_task": per_task,
        "notes": f"split={args.split} repeat={args.repeat} seed={args.seed} passed={int(total)}/{len(cases)}",
    }
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
