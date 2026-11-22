"""Build the solver-checker source of this task from MIPLIB 2017 files already on disk.

Nothing is downloaded here. Fetch from https://miplib.zib.de/download.html the
benchmark set (benchmark.zip, 332,664,623 bytes) and the solution values file
(miplib2017-v37.solu), extract the zip, then run, for example:

    python3 prepare_source.py --benchmark benchmark/ --solu miplib2017-v37.solu \
        --out $RSI_ROOT/source/sources/miplib2017_primal

Only instances with an ``=opt=`` or ``=best=`` value are used; that value is the
reference. Instances are grouped by family (leading letters of the name; every
``neos`` instance is its own family) and whole families go to one split, so a
problem class seen in development is not scored again. Afterwards
``python -m multivac_rsi_evals_solvers.solver_checker finalize <out>`` pins the source.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

PACKAGE = Path(__file__).resolve().parent
SAFE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


def solu_values(path):
    values = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        tokens = line.split()
        if len(tokens) >= 3 and tokens[0] in ("=opt=", "=best="):
            values[tokens[1]] = float(tokens[2])
    return values


def family(name):
    lower = name.lower()
    if lower.startswith("neos"):
        return lower
    match = re.match(r"[a-z]+", lower)
    return match.group(0) if match else lower


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--benchmark", required=True, help="folder with the extracted <name>.mps.gz files")
    parser.add_argument("--solu", required=True, help="miplib2017-v37.solu")
    parser.add_argument("--out", required=True, help="new, empty source folder")
    parser.add_argument("--sizes", default="dev=20,validation=40,test=80", help="instances per split")
    parser.add_argument("--max-mb", type=float, default=100.0, help="skip larger compressed instances")
    parser.add_argument("--seed", default="0", help="seed of the family-to-split assignment")
    args = parser.parse_args()
    sizes = {k: int(v) for k, v in (item.split("=") for item in args.sizes.split(","))}
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit("--out must be a new or empty folder")
    known = solu_values(args.solu)
    files = {path.name[:-len(".mps.gz")]: path for path in Path(args.benchmark).rglob("*.mps.gz")}
    usable = {name: path for name, path in files.items() if name in known and SAFE.fullmatch(name)
              and path.stat().st_size <= args.max_mb * 1e6}
    groups = {}
    for name in sorted(usable):
        groups.setdefault(family(name), []).append(name)
    order = sorted(groups, key=lambda key: hashlib.sha256((args.seed + ":" + key).encode()).hexdigest())
    splits = {split: [] for split in sizes}
    for key in order:
        # The split furthest from its target size takes the next family, up to its capacity.
        open_splits = [s for s in sizes if len(splits[s]) < sizes[s]]
        if not open_splits:
            break
        split = min(open_splits, key=lambda s: len(splits[s]) / sizes[s])
        splits[split] += groups[key][:sizes[split] - len(splits[split])]
    references = {}
    for split, names in splits.items():
        for name in names:
            (out / "instances" / name).mkdir(parents=True)
            shutil.copyfile(usable[name], out / "instances" / name / "model.mps.gz")
            references[name] = known[name]
    (out / "checker").mkdir()
    shutil.copyfile(PACKAGE / "checker" / "score.py", out / "checker" / "score.py")
    (out / "splits.json").write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")
    (out / "references.json").write_text(json.dumps(references, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({split: len(names) for split, names in splits.items()}))


if __name__ == "__main__":
    main()
