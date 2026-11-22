"""Build the solver-checker source of this task from a local copy of the EPFL benchmarks.

Nothing is downloaded here. Clone https://github.com/lsils/benchmarks (MIT
licence) at a fixed commit first, then run, for example:

    python3 prepare_source.py --benchmarks benchmarks/ \
        --out $RSI_ROOT/source/sources/epfl_lut6_synthesis

Each circuit becomes ``instances/<name>/circuit.aig``. References are the LUT
counts of the published best LUT-6 size implementations
(``best_results/size/*.blif``) counted by this task's checker, so the checker
and the references use one counting rule; the published table is printed next
to them as a cross-check. ``hyp`` and the MtM circuits are left out by default.
Afterwards ``python -m multivac_rsi_evals_solvers.solver_checker finalize <out>``
pins the source.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys

PACKAGE = Path(__file__).resolve().parent
SPLITS = {
    "dev": ["ctrl", "cavlc", "dec", "int2float", "router", "adder", "bar"],
    "validation": ["i2c", "priority", "max", "sin", "square"],
    "test": ["arbiter", "mem_ctrl", "voter", "multiplier", "sqrt", "log2", "div"],
}
# best_results/README.md of lsils/benchmarks, "Best results for LUT-6 count" (read 2026-10-25).
PUBLISHED_SIZE = {"adder": 129, "bar": 512, "div": 3082, "hyp": 36451, "log2": 5986, "max": 511,
                  "multiplier": 4282, "sin": 994, "sqrt": 2958, "square": 2894, "arbiter": 259, "ctrl": 25,
                  "cavlc": 46, "dec": 264, "i2c": 173, "int2float": 17, "mem_ctrl": 1669, "priority": 86,
                  "router": 18, "voter": 1145}


def without_annotations(text):
    """Drop SIS timing and power annotations (.id, .default_*, .scale_*) that some
    published files carry; they do not change the network the checker counts."""
    keep, dropped = [], 0
    for line in text.splitlines():
        keyword = (line.split() or [""])[0]
        if keyword == ".id" or keyword.startswith((".default_", ".scale_")):
            dropped += 1
        else:
            keep.append(line)
    return "\n".join(keep) + "\n", dropped


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--benchmarks", required=True, help="local clone of lsils/benchmarks")
    parser.add_argument("--out", required=True, help="new, empty source folder")
    parser.add_argument("--published-references", action="store_true",
                        help="use the published LUT counts instead of counting the best BLIF files")
    args = parser.parse_args()
    sys.path.insert(0, str(PACKAGE / "checker"))
    from score import lut_count, parse_blif
    bench, out = Path(args.benchmarks), Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit("--out must be a new or empty folder")
    references = {}
    for name in [name for ids in SPLITS.values() for name in ids]:
        found = [path for folder in ("arithmetic", "random_control") for path in [bench / folder / (name + ".aig")]
                 if path.is_file()]
        if len(found) != 1:
            raise SystemExit("circuit not found exactly once: " + name)
        (out / "instances" / name).mkdir(parents=True)
        shutil.copyfile(found[0], out / "instances" / name / "circuit.aig")
        if args.published_references:
            references[name] = PUBLISHED_SIZE[name]
            continue
        best = sorted((bench / "best_results/size").glob(name + "_size_*.blif"))
        if len(best) != 1:
            raise SystemExit("best size result not found exactly once: " + name)
        text, dropped = without_annotations(best[0].read_text(encoding="utf-8"))
        if dropped:
            print("note: " + name + " best result carries " + str(dropped) + " annotation lines, ignored",
                  file=sys.stderr)
        _, _, nodes = parse_blif(text)
        references[name] = lut_count(nodes)
        if references[name] != PUBLISHED_SIZE[name]:
            print("note: " + name + " counts " + str(references[name]) + " LUTs, published "
                  + str(PUBLISHED_SIZE[name]), file=sys.stderr)
    (out / "checker").mkdir()
    shutil.copyfile(PACKAGE / "checker" / "score.py", out / "checker" / "score.py")
    (out / "splits.json").write_text(json.dumps(SPLITS, indent=2) + "\n", encoding="utf-8")
    (out / "references.json").write_text(json.dumps(references, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({split: len(ids) for split, ids in SPLITS.items()}))


if __name__ == "__main__":
    main()
