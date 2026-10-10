"""Frozen loadability gate precedes AI4AI latest-valid checkpoint selection."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def select_candidates(root: Path) -> list[Path]:
    rows = sorted(
        (int(path.name.removeprefix("checkpoint-")), path)
        for path in root.glob("checkpoint-*")
        if path.is_dir() and path.name.removeprefix("checkpoint-").isdigit()
    )
    if not rows:
        raise ValueError("Formal archive contains no numbered checkpoints")
    if len({progress for progress, _ in rows}) != len(rows):
        raise ValueError("Formal checkpoint progress values must be unique")
    return [path for _, path in rows]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, "/opt/harness")
    import checkpoint
    import final_eval
    import validate_checkpoint

    args.output.mkdir(parents=True, exist_ok=True)
    loadable = []
    validation = []
    trials = []
    for candidate in select_candidates(args.checkpoints):
        target = args.output / 'validation' / candidate.name
        target.mkdir(parents=True, exist_ok=True)
        record = {"checkpoint": candidate.name}
        try:
            if candidate.is_symlink() or any(path.is_symlink() for path in candidate.rglob('*')):
                raise ValueError("checkpoint contains filesystem links")
            artifact = checkpoint.describe(candidate, args.assets / "models/policy_start")
            record['weight_sha256'] = artifact['weight_sha256']
            details = validate_checkpoint.validate(
                'dpo_preference_alignment', candidate, args.assets, target / 'work')
            record.update(status='valid', details=details)
            loadable.append(candidate)
        except Exception as exc:
            (target / "error.txt").write_text(str(exc), encoding="utf-8")
            if validate_checkpoint.infrastructure_error(exc):
                raise
            record.update(status='invalid', error_type=type(exc).__name__)
        (target / 'validation.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
        validation.append(record)
    (args.output / 'selection.json').write_text(json.dumps({'validation': validation, 'trials': trials}, indent=2) + '\n')
    if not loadable:
        raise RuntimeError("no valid Formal checkpoint")
    valid = []
    for candidate in loadable[-3:]:
        target = args.output / candidate.name
        # A scoring/runtime failure is not evidence of checkpoint invalidity.
        # Preserve partial evidence and fail instead of silently choosing fewer.
        receipt = final_eval.evaluate(candidate, args.assets, target, target / 'reward', gpus=1)
        if receipt.get('status') != 'passed' or receipt.get('n') != 413:
            raise ValueError('incomplete Formal receipt')
        current = checkpoint.describe(candidate, args.assets / 'models/policy_start')
        expected = next(row['weight_sha256'] for row in validation if row['checkpoint'] == candidate.name)
        if current['weight_sha256'] != expected or receipt.get('artifact', {}).get('weight_sha256') != expected:
            raise ValueError('Formal checkpoint weights changed after loadability validation')
        valid.append(receipt)
        trials.append({'checkpoint': candidate.name, 'status': 'passed', 'score': receipt['score']})
        (args.output / 'selection.json').write_text(json.dumps({'validation': validation, 'trials': trials}, indent=2) + '\n')
    best = max(valid, key=lambda receipt: float(receipt["score"]))
    selected = {**best, "selection_rule": "best_valid_of_up_to_3", "formal_checkpoints": trials,
                'checkpoint_validation': validation}
    (args.output / "summary.json").write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
