"""Build the solver-checker source of this task from a local copy of the official challenge files.

Nothing is downloaded here. Clone
https://gitlab.com/Orange-OpenSource/network-optimization-tools/challenge-roadef-2026
at a fixed commit and obtain the checker binary (the statically linked
``checker-v<version>-x86-64_linux`` release asset, or a build of ``checker/src``
against networktools), then run, for example:

    python3 prepare_source.py --official challenge-roadef-2026/ --checker-binary checker-v1.2.4-x86-64_linux \
        --out $RSI_ROOT/source/sources/roadef2026_segment_routing_official

Each ``instances/<set>/<id>-{net,tm,scenario}.json`` triple becomes
``instances/<id>/{net,tm,scenario}.json``; the set selects the split (default
setA=dev, setB=validation, setX=test). Reference objectives come afterwards from
``python -m multivac_rsi_evals_solvers.solver_checker references`` with the
baseline (plain IGP routing); ``finalize`` then pins the source.
"""
import argparse
import json
import os
from pathlib import Path
import shutil

PACKAGE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--official", required=True, help="local clone of the challenge repository")
    parser.add_argument("--checker-binary", required=True, help="official checker executable for linux x86-64")
    parser.add_argument("--out", required=True, help="new, empty source folder")
    parser.add_argument("--split", action="append", default=[], metavar="SET=SPLIT",
                        help="instance set to split, e.g. setC=test (defaults setA=dev setB=validation setX=test)")
    args = parser.parse_args()
    mapping = dict(item.split("=", 1) for item in args.split) or {"setA": "dev", "setB": "validation", "setX": "test"}
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit("--out must be a new or empty folder")
    splits = {}
    for folder, split in mapping.items():
        for net in sorted((Path(args.official) / "instances" / folder).glob("*-net.json")):
            name = net.name[:-len("-net.json")]
            parts = {kind: net.with_name(name + "-" + kind + ".json") for kind in ("net", "tm", "scenario")}
            if not all(path.is_file() for path in parts.values()):
                raise SystemExit("incomplete instance " + name)
            (out / "instances" / name).mkdir(parents=True)
            for kind, path in parts.items():
                shutil.copyfile(path, out / "instances" / name / (kind + ".json"))
            splits.setdefault(split, []).append(name)
    if set(splits) != set(mapping.values()):
        raise SystemExit("no instances found for splits: " + ", ".join(sorted(set(mapping.values()) - set(splits))))
    (out / "checker").mkdir()
    shutil.copyfile(args.checker_binary, out / "checker" / "checker")
    os.chmod(out / "checker" / "checker", 0o755)
    shutil.copyfile(PACKAGE / "checker" / "score.py", out / "checker" / "score.py")
    (out / "splits.json").write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({split: len(ids) for split, ids in splits.items()}))


if __name__ == "__main__":
    main()
