"""Prove the closed loop's simulator predicts what upstream's LightGBM bundle predicts.

The closed loop's service runs a plain JSON dump of upstream's frozen PSI-Bench
LightGBM bundle through a standard-library tree walk (the open-loop package's
``checker/score.py``), because the session image has no numpy or lightgbm. This
script binds that pair -- the exact dump file and the exact walker file -- to
the bundle, recipe by recipe, and writes ``equivalence.json``.

Run it in a private venv holding upstream's simulator pins
(``numpy==2.5.4 lightgbm==4.7.0 scikit-learn==1.9.1 joblib==1.6.0``) on a clone
whose commit you checked: ``joblib.load`` unpickles code from the clone::

    <venv>/bin/python -I equivalence.py --repo <clone> \\
        --trees <open-loop source>/checker/model_trees.json \\
        --walker <open-loop source>/checker/score.py --out equivalence.json

Three recipe sets, all integer microlitres of Red, Green, Blue and water summing
to the plate volume: every recipe upstream publishes an observation for, the
whole simplex on a ``--grid-step`` lattice, and ``--random`` recipes uniform
over the integer compositions (seeded). For each set the file records how many
recipes, the sha256 of the recipe table and the largest absolute difference in
any Lab channel. No predicted colour is written: the recipe-to-Lab map is the
answer key. The run fails unless every difference is within ``--tolerance``.
"""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import platform
import random
import subprocess
import sys

# The walker and the open-loop helpers are loaded from pinned, read-only folders:
# never leave a __pycache__ in them.
sys.dont_write_bytecode = True

PACKAGE = Path(__file__).resolve().parent
OPEN_LOOP = PACKAGE.parent / "aisle_color_4targets_openloop"
UPSTREAM = "tasks/chemistry/color_4targets"
ASSET = UPSTREAM + "/environment/assets/lightgbm_lab_model.joblib"
COMMIT = "ff377f3b92966383d262c957740f797bec5a6add"
COMPONENTS = ("Red", "Green", "Blue", "water")
TARGET_COLUMNS = ("measured_L", "measured_a", "measured_b")
TOTAL = 200
SCHEMA = "aisle.color_4targets.closedloop.equivalence.v1"


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def grid(step, total=TOTAL):
    """Every integer composition of ``total`` into four parts on multiples of ``step``."""
    if step < 1 or total % step:
        raise SystemExit("--grid-step must divide the plate volume")
    units = total // step
    return [(r * step, g * step, b * step, (units - r - g - b) * step)
            for r in range(units + 1) for g in range(units + 1 - r) for b in range(units + 1 - r - g)]


def uniform(count, seed, total=TOTAL):
    """``count`` recipes uniform over the integer compositions of ``total`` (stars and bars)."""
    rng = random.Random(seed)
    rows = []
    for _ in range(count):
        bars = sorted(rng.sample(range(1, total + 4), 3))
        edges = [0] + bars + [total + 4]
        rows.append(tuple(edges[i + 1] - edges[i] - 1 for i in range(4)))
    return rows


def table_digest(recipes):
    return sha256_bytes(json.dumps([list(row) for row in recipes], separators=(",", ":")).encode("utf-8"))


def lab_triple(value, who, index):
    """A predicted Lab: exactly three finite numbers, or the proof fails."""
    try:
        triple = [float(item) for item in value]
    except (TypeError, ValueError):
        raise SystemExit("%s returned a non-numeric Lab at recipe %d" % (who, index)) from None
    if len(triple) != 3 or not all(math.isfinite(item) for item in triple):
        raise SystemExit("%s returned %r at recipe %d, not three finite numbers" % (who, value, index))
    return triple


def compare(reference, walk, recipes):
    """Largest absolute Lab difference between two predictors over ``recipes``.

    A missing, extra, short, long, NaN or infinite prediction fails the proof;
    nothing is skipped.
    """
    worst, at = 0.0, None
    expected = list(reference(recipes))
    if len(expected) != len(recipes):
        raise SystemExit("the bundle returned %d predictions for %d recipes" % (len(expected), len(recipes)))
    for index, (row, lab) in enumerate(zip(recipes, expected)):
        theirs = lab_triple(lab, "the bundle", index)
        ours = lab_triple(walk(dict(zip(COMPONENTS, row))), "the tree walk", index)
        error = max(abs(a - b) for a, b in zip(ours, theirs))
        if error > worst:
            worst, at = error, index
    return {"recipes": len(recipes), "recipes_sha256": table_digest(recipes), "max_abs_diff": worst,
            "worst_index": at}


def bundle_predictor(asset):
    """Upstream's own prediction: each Lab regressor of the bundle on a float matrix in RGBW order."""
    import joblib
    import numpy
    bundle = joblib.load(asset)
    if tuple(bundle["feature_columns"]) != COMPONENTS or tuple(bundle["target_columns"]) != TARGET_COLUMNS:
        raise SystemExit("bundle schema is not RGBW to Lab")
    models = [getattr(bundle["models"][name], "booster_", bundle["models"][name]) for name in TARGET_COLUMNS]

    def predict(recipes):
        matrix = numpy.asarray(recipes, dtype=float)
        columns = [model.predict(matrix) for model in models]
        return [[float(column[i]) for column in columns] for i in range(len(recipes))]
    return predict


def loader_versions():
    versions = {"python": platform.python_version()}
    for name in ("numpy", "lightgbm", "sklearn", "joblib"):
        try:
            versions[name] = __import__(name).__version__
        except ImportError:
            versions[name] = None
    return versions


def git_show(repo, commit, path):
    return subprocess.run(["git", "-C", str(repo), "show", commit + ":" + path], check=True,
                          capture_output=True).stdout


def check_clone(repo, commit):
    """The clone sits at the pinned commit with a clean working tree: the bundle is loaded from it."""
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True,
                          text=True).stdout.strip()
    if head != commit:
        raise SystemExit("the clone is at %s, not the pinned %s" % (head, commit))
    # --no-optional-locks: checking the clone must not rewrite its index.
    dirty = subprocess.run(["git", "--no-optional-locks", "-C", str(repo), "status", "--porcelain",
                            "--untracked-files=all"], check=True, capture_output=True, text=True).stdout
    if dirty.strip():
        raise SystemExit("the clone's working tree is not clean:\n" + dirty[:800])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", required=True, type=Path, help="clone of MasterAI-EAM/ai-scientists-last-exam")
    parser.add_argument("--commit", default=COMMIT)
    parser.add_argument("--trees", required=True, type=Path, help="the JSON tree dump the service loads")
    parser.add_argument("--walker", required=True, type=Path, help="the tree walk the service runs")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--grid-step", type=int, default=5)
    parser.add_argument("--random", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=1e-9)
    args = parser.parse_args(argv)

    check_clone(args.repo, args.commit)
    config = json.loads(git_show(args.repo, args.commit, UPSTREAM + "/environment/input.json"))
    asset_bytes = git_show(args.repo, args.commit, ASSET)
    asset_sha256 = sha256_bytes(asset_bytes)
    if asset_sha256 != config["sim"]["asset_sha256"]:
        raise SystemExit("the clone's bundle is not the one its input.json declares")
    asset_path = args.repo / ASSET
    if not asset_path.is_file() or sha256_bytes(asset_path.read_bytes()) != asset_sha256:
        raise SystemExit("the clone's working tree does not hold the committed bundle")
    walker_bytes = args.walker.read_bytes()
    walker = module(args.walker, "aisle_4t_walker")
    trees_bytes = args.trees.read_bytes()
    model = json.loads(trees_bytes)
    prepare = module(OPEN_LOOP / "prepare_source.py", "aisle_4t_openloop_prepare")
    if model.get("asset_sha256") != asset_sha256:
        raise SystemExit("--trees was converted from another bundle")
    if model.get("dump_sha256") != prepare.canonical_digest(model):
        raise SystemExit("--trees does not match its own recorded digest")

    def walk(recipe):
        return walker.predict_lab(model, recipe)

    reference = bundle_predictor(asset_path)
    published = sorted(prepare.published_observations(args.repo))
    sets = {
        "published_observations": compare(reference, walk, published),
        "grid_step_%d" % args.grid_step: compare(reference, walk, grid(args.grid_step)),
        "uniform_seed_%d" % args.seed: compare(reference, walk, uniform(args.random, args.seed)),
    }
    worst = max(row["max_abs_diff"] for row in sets.values())
    body = {
        "schema": SCHEMA,
        "upstream": {"repository": "https://github.com/MasterAI-EAM/ai-scientists-last-exam", "commit": args.commit,
                     "asset_path": ASSET},
        "asset_sha256": asset_sha256,
        "dump_sha256": model["dump_sha256"],
        "dump_file_sha256": sha256_bytes(trees_bytes),
        "walker_sha256": sha256_bytes(walker_bytes),
        "walker_origin": "examples/task_packages/aisle_color_4targets_openloop/checker/score.py",
        "loader": loader_versions(),
        "recipe_total_ul": TOTAL,
        "sets": sets,
        "recipe_tables_sha256": sha256_bytes(json.dumps({name: row["recipes_sha256"] for name, row in sets.items()},
                                                        sort_keys=True).encode("utf-8")),
        "max_abs_diff": worst,
        "tolerance": args.tolerance,
        "equivalent": worst <= args.tolerance,
    }
    args.out.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"max_abs_diff": worst, "recipes": sum(row["recipes"] for row in sets.values()),
                      "equivalent": body["equivalent"]}))
    if not body["equivalent"]:
        raise SystemExit("the tree walk departs from the bundle by %r (tolerance %r)" % (worst, args.tolerance))
    return 0


if __name__ == "__main__":
    sys.exit(main())
