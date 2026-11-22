"""Build the solver-checker source of this task from official files already on disk.

Nothing is downloaded here. Fetch and extract the official release first
(https://github.com/rte-france/challenge-roadef-2020: A_set.7z, B_set.7z,
X_compact_1_1.7z, X_compact_1_2.7z and RTE_ChallengeROADEF2020_checker.py),
then run, for example:

    python3 prepare_source.py --instances extracted/ --checker RTE_ChallengeROADEF2020_checker.py \
        --out $RSI_ROOT/source/sources/roadef2020_rte_maintenance

Every ``<set>_<nn>.json`` below --instances becomes ``instances/<set>_<nn>/instance.json``;
the set letter selects the split (default A=dev, B=validation, X=test). Reference
objectives are added afterwards with ``python -m multivac_rsi_evals_solvers.solver_checker
references`` (baseline) or a best-known file, then ``finalize`` pins the source.
"""
import argparse
import json
from pathlib import Path
import re
import shutil

PACKAGE = Path(__file__).resolve().parent
NAME = re.compile(r"([A-Z])_\d+")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--instances", required=True, help="folder holding the extracted official instance JSON files")
    parser.add_argument("--checker", required=True, help="official RTE_ChallengeROADEF2020_checker.py")
    parser.add_argument("--out", required=True, help="new, empty source folder")
    parser.add_argument("--split", action="append", default=[], metavar="SET=SPLIT",
                        help="set letter to split, e.g. A=dev (defaults A=dev B=validation X=test)")
    args = parser.parse_args()
    mapping = dict(item.split("=", 1) for item in args.split) or {"A": "dev", "B": "validation", "X": "test"}
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit("--out must be a new or empty folder")
    splits = {}
    for path in sorted(Path(args.instances).rglob("*.json")):
        match = NAME.fullmatch(path.stem)
        if match is None or match.group(1) not in mapping:
            continue
        target = out / "instances" / path.stem / "instance.json"
        target.parent.mkdir(parents=True)
        shutil.copyfile(path, target)
        splits.setdefault(mapping[match.group(1)], []).append(path.stem)
    if set(splits) != set(mapping.values()):
        raise SystemExit("no instances found for splits: " + ", ".join(sorted(set(mapping.values()) - set(splits))))
    (out / "checker").mkdir()
    shutil.copyfile(args.checker, out / "checker" / "RTE_ChallengeROADEF2020_checker.py")
    shutil.copyfile(PACKAGE / "checker" / "score.py", out / "checker" / "score.py")
    (out / "splits.json").write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({split: len(ids) for split, ids in splits.items()}))


if __name__ == "__main__":
    main()
