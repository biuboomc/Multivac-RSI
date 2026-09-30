"""Host-staged worker entrypoint: frozen AI4AI best-valid-of-up-to-three."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def select_candidates(root: Path, limit: int = 3) -> list[Path]:
    rows = sorted(
        (int(path.name.removeprefix("checkpoint-")), path)
        for path in root.glob("checkpoint-*")
        if path.is_dir() and path.name.removeprefix("checkpoint-").isdigit()
    )
    if not rows:
        raise ValueError("Formal archive contains no numbered checkpoints")
    return [path for _, path in rows[-limit:]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, "/opt/harness")
    import checkpoint
    import final_eval

    args.output.mkdir(parents=True, exist_ok=True)
    valid = []
    trials = []
    for candidate in select_candidates(args.checkpoints):
        target = args.output / candidate.name
        try:
            checkpoint.describe(candidate, args.assets / "models/policy_start")
            receipt = final_eval.evaluate(
                candidate, args.assets, target, target / "reward", gpus=1
            )
            if receipt.get("status") != "passed" or receipt.get("n") != 413:
                raise ValueError("incomplete Formal receipt")
            valid.append(receipt)
            trials.append({"checkpoint": candidate.name, "status": "passed", "score": receipt["score"]})
        except Exception as exc:
            target.mkdir(parents=True, exist_ok=True)
            (target / "error.txt").write_text(str(exc), encoding="utf-8")
            trials.append({"checkpoint": candidate.name, "status": "invalid", "error_type": type(exc).__name__})
        (args.output / "selection.json").write_text(json.dumps({"trials": trials}, indent=2) + "\n")
    if not valid:
        raise RuntimeError("no valid Formal checkpoint")
    best = max(valid, key=lambda receipt: float(receipt["score"]))
    selected = {**best, "selection_rule": "best_valid_of_up_to_3", "formal_checkpoints": trials}
    (args.output / "summary.json").write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
