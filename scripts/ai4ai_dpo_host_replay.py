#!/usr/bin/env python3
"""Run an adapted AI4AI DPO proxy or Formal replay through Host leases.

The private Formal RSI mount must already hold copied, pinned ``assets``.
The full IFEval source stays in a Host-private path, never in that mount.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rsiplat.score_backends.ai4ai_dpo import Ai4aiDpoSourceScorer, validate_receipt
from rsiplat.score_backends.ai4ai_dpo_lease import Ai4aiDpoLeaseRunner, create_formal_host
from rsiplat.task_package import load_task_package

PACKAGE = ROOT / "examples/task_packages/ai4ai_dpo_preference_alignment"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--formal-rsi-name", required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--proxy-file", type=Path, required=True)
    parser.add_argument("--final-file", type=Path, required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--phase", choices=("proxy", "formal", "baseline"), required=True)
    parser.add_argument("--patch", type=Path)
    args = parser.parse_args()
    if args.phase != "baseline" and args.patch is None:
        parser.error("--patch is required for proxy and formal phases")
    if args.phase == "baseline" and args.patch is not None:
        parser.error("baseline must not receive a candidate patch")

    package = load_task_package(PACKAGE)
    host, assets = create_formal_host(package, args.run_dir, rsi_name=args.formal_rsi_name)
    runner = Ai4aiDpoLeaseRunner(
        host, upstream=args.upstream, asset_dir=assets,
        proxy_file=args.proxy_file, final_file=args.final_file,
        image=args.image, expected_model_sha256=args.model_sha256,
    )
    try:
        if args.phase == "baseline":
            receipt = runner.run_baseline()
            score = validate_receipt(
                receipt, expected_metric=package.host.eval_profiles[1].primary_metric,
                expected_rows=413,
            )
        else:
            index = 0 if args.phase == "proxy" else 1
            profile = package.host.eval_profiles[index]
            scorer = Ai4aiDpoSourceScorer(runner, run_dir=host.run_dir)
            scored = scorer(args.patch, profile)
            score = scored["ifeval"]["_aggregate"]
        print(json.dumps({"phase": args.phase, "score": score, "run_dir": str(host.run_dir)}, sort_keys=True))
    finally:
        host.close()


if __name__ == "__main__":
    main()
