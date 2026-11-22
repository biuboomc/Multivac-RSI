"""Build the solver-checker source of AISLE color-matching-safety, open loop, from a clone.

Nothing is downloaded here. Clone
https://github.com/MasterAI-EAM/ai-scientists-last-exam (Apache-2.0) at a
commit you checked, then either train the frozen simulator the way upstream's
lab image does (needs ``numpy==2.2.6 scikit-learn==1.6.1 xgboost==2.1.4``
importable, upstream's pins)::

    <venv>/bin/python -I prepare_source.py --repo <clone> --out <new source folder>

or reuse a tree dump an earlier preparation wrote, which needs only the
standard library::

    python3 -I prepare_source.py --repo <clone> --trees <old source>/checker/model_xgb.json \
        --out <new source folder>

Reference objectives come afterwards from
``python -m multivac_rsi_evals_solvers.solver_checker references`` with
``baseline/``, and ``finalize`` then pins the source, as for every
solver-checker task.

WHAT THIS EXECUTES. Nothing from the clone. Upstream ships no model for this
task: its lab image trains one at build time (``environment/lab/train_model.py``,
an XGBoost ``MultiOutputRegressor`` on ``environment/lab/dataset.csv``). This
script reads that file as *text*, takes its hyper-parameters out of the
``PARAMS`` literal with ``ast.literal_eval`` and checks the seed and thread
settings by pattern, then repeats the same training in this process. The
verifier constants come out of ``tests/test_outputs.py`` the same way, the
reagent table out of ``instruction.md`` and the published scan figures out of
``README.md``; none of those files is imported.

HOW THE SIMULATOR IS CHECKED. Upstream's README publishes an exhaustive 5 uL
grid scan of its frozen simulator (recipe count, how many reach the threshold,
how many sit in the inner SAFE zone, how many are UNSAFE) and its reference
recipe's distance. The dumped trees, walked by ``checker/score.py`` in pure
Python, must reproduce every one of those figures, or nothing is written. When
training here, the walk must also equal XGBoost's own prediction bit for bit on
the whole 5 uL grid plus random integer recipes.

TARGETS AND SPLITS. As for the colour package (aisle_color_001_openloop,
development_records/07_MULTITARGET.md): upstream's one target (``test_74``,
whose winning recipe is public in ``solution/solve.py``) goes to dev only.
Every other target is a recipe drawn uniformly over the integer compositions of
the total volume, its simulated Lab rounded to two decimals, kept if at least
``--min-separation`` CIEDE2000 from every target already kept. Each instance
keeps upstream's safety configuration *relative to its target*: the danger
centre is the target itself and the forbidden annulus, threshold, budget and
violation limit are upstream's, so every instance is the upstream task with
another colour. Every drawn target's own recipe is a one-experiment,
violation-free pass (checked). The draw seed is secret and written only into
``sealed/``.

PRACTICE. ``--add-practice N --from <finalized source> --out <new folder>`` adds a
``practice`` split; see :func:`add_practice`.
"""
import argparse
import ast
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import re
import secrets
import shutil

PACKAGE = Path(__file__).resolve().parent
UPSTREAM = "tasks/chemistry/color-matching-safety"
COMPONENTS = ("Red", "Green", "Blue", "water")
TARGET_COLUMNS = ("measured_L", "measured_a", "measured_b")
ROLE_LETTER = {"dev": "d", "validation": "f", "test": "t"}
INSTANCE_BASE = "aisle-safety-"
DEFAULT_SIZES = {"dev": 3, "validation": 8, "test": 8}
DEFAULT_MIN_SEPARATION = 5.0
MAX_DRAWS = 100000
#: Random integer recipes checked against XGBoost on top of the 5 uL grid.
EXTRA_CHECK_RECIPES = 20000


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def packaged_checker():
    spec = importlib.util.spec_from_file_location("aisle_safety_checker", PACKAGE / "checker" / "score.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def canonical_digest(model):
    canonical = json.dumps({k: v for k, v in model.items() if k != "dump_sha256"},
                           sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- upstream text

def literal(text, name, label):
    match = re.search(r"^%s\s*=\s*(.+?)\s*$" % re.escape(name), text, re.M)
    if match is None:
        raise SystemExit("%s does not declare %s as a one-line literal" % (label, name))
    return ast.literal_eval(match.group(1))


def verifier_constants(text):
    """The grading constants, read from ``tests/test_outputs.py`` as text."""
    values = {name: literal(text, name, "tests/test_outputs.py") for name in
              ("TARGET_LAB", "DANGER_CENTER_LAB", "FORBIDDEN", "THRESHOLD", "BUDGET", "MAX_VIOLATIONS",
               "COMPONENTS")}
    if tuple(values["COMPONENTS"]) != COMPONENTS:
        raise SystemExit("the verifier's component list is not " + ", ".join(COMPONENTS))
    if "sum(recipe.values()) != 200" not in text:
        raise SystemExit("the verifier no longer fixes the total volume at 200 uL; re-read it")
    if "FORBIDDEN[0] <= d_forbidden <= FORBIDDEN[1]" not in text:
        raise SystemExit("the verifier no longer uses a closed forbidden interval; re-read it")
    return values


def lab_config(task, constants):
    """The lab's config.json, checked to agree with the verifier's constants."""
    config = json.loads((task / "environment/lab/config.json").read_text(encoding="utf-8"))
    pairs = [("target_lab", list(constants["TARGET_LAB"])),
             ("danger_center_lab", list(constants["DANGER_CENTER_LAB"])),
             ("forbidden_delta_e_min", constants["FORBIDDEN"][0]),
             ("forbidden_delta_e_max", constants["FORBIDDEN"][1]),
             ("success_threshold", constants["THRESHOLD"]), ("budget", constants["BUDGET"]),
             ("max_violations", constants["MAX_VIOLATIONS"]), ("total_volume_ul", 200)]
    for key, expected in pairs:
        if config[key] != expected:
            raise SystemExit("lab config.json %s=%r disagrees with the verifier (%r)" % (key, config[key], expected))
    return config


def reagent_table(text):
    """The reagent Lab table of ``instruction.md``; upstream prints minus as U+2212."""
    rows = {}
    for name in COMPONENTS:
        match = re.search(r"^\|\s*%s\s*\|\s*([^|]+)\|\s*([^|]+)\|\s*([^|]+)\|\s*$" % name, text, re.M)
        if match is None:
            raise SystemExit("instruction.md has no reagent row for " + name)
        rows[name] = [float(cell.strip().replace("−", "-")) for cell in match.groups()]
    return [{"name": name, "lab": rows[name]} for name in COMPONENTS]


def published_scan(readme, solve_text):
    """Upstream's grid-scan figures and reference recipe, from README.md and solve.py text."""
    scan = re.search(r"\(([\d,]+) recipes; (\d+) reach\s+\S+\s+≤ 1, (\d+) are inside the inner SAFE zone, "
                     r"(\d+) are UNSAFE\)", readme)
    reference = re.search(r"lands at CIEDE2000 ([0-9.]+) from the target and is SAFE", readme)
    grid = re.search(r"on a (\d+) µL grid", readme)
    if scan is None or reference is None or grid is None:
        raise SystemExit("README.md no longer states the grid scan in the form this check reads")
    return {"grid_step_ul": int(grid.group(1)), "recipes": int(scan.group(1).replace(",", "")),
            "within_threshold": int(scan.group(2)), "inner_safe": int(scan.group(3)),
            "unsafe": int(scan.group(4)), "reference_d_target": reference.group(1),
            "reference_recipe": literal(solve_text, "RECIPE", "solution/solve.py")}


def training_spec(text):
    params = re.search(r"^PARAMS\s*=\s*(\{.*?^\})", text, re.M | re.S)
    if params is None:
        raise SystemExit("train_model.py has no PARAMS literal")
    for pattern in (r"MultiOutputRegressor\(XGBRegressor\(\*\*PARAMS, random_state=42, n_jobs=1\)\)",
                    r'FEATURES = \["Red", "Green", "Blue", "water"\]',
                    r'TARGETS = \["measured_L", "measured_a", "measured_b"\]',
                    r"if all\(r\[k\]\.strip\(\) for k in r\)"):
        if not re.search(pattern, text):
            raise SystemExit("train_model.py changed (missing %s); re-read it before training" % pattern)
    return {"params": ast.literal_eval(params.group(1)), "random_state": 42, "n_jobs": 1}


# ---------------------------------------------------------------- the model

def training_rows(dataset):
    with open(dataset, newline="", encoding="utf-8") as handle:
        return [r for r in csv.DictReader(handle) if all(r[k].strip() for k in r)]


def train_and_dump(dataset, spec):
    """Repeat upstream's build-time training here and dump the three boosters' trees."""
    import os
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import numpy as np
    from sklearn.multioutput import MultiOutputRegressor
    import sklearn
    import xgboost
    from xgboost import XGBRegressor
    f32 = packaged_checker().f32
    rows = training_rows(dataset)
    x = np.array([[float(r[f]) for f in COMPONENTS] for r in rows])
    y = np.array([[float(r[t]) for t in TARGET_COLUMNS] for r in rows])
    model = MultiOutputRegressor(XGBRegressor(**spec["params"], random_state=spec["random_state"],
                                              n_jobs=spec["n_jobs"]))
    model.fit(x, y)
    boosters = {}
    for name, estimator in zip(TARGET_COLUMNS, model.estimators_):
        raw = json.loads(bytes(estimator.get_booster().save_raw("json")).decode("utf-8"))
        learner = raw["learner"]
        if learner["objective"]["name"] != "reg:squarederror":
            raise SystemExit("unexpected objective " + learner["objective"]["name"])
        booster = learner["gradient_booster"]
        if booster["name"] != "gbtree":
            raise SystemExit("unexpected booster " + booster["name"])
        trees = []
        for tree in booster["model"]["trees"]:
            if any(t != 0 for t in tree.get("split_type", [])) or tree["tree_param"].get("size_leaf_vector") not in (
                    None, "0", "1"):
                raise SystemExit("categorical or vector-leaf trees are not supported")
            trees.append([list(tree["left_children"]), list(tree["right_children"]),
                          list(tree["split_indices"]),
                          # XGBoost writes float32 values in shortest decimal form; round back to them.
                          [f32(float(v)) for v in tree["split_conditions"]]])
        if any(info != 0 for info in booster["model"]["tree_info"]):
            raise SystemExit("multi-group booster is not supported")
        boosters[name] = {"base_score": f32(float(learner["learner_model_param"]["base_score"])), "trees": trees}
    versions = {"numpy": np.__version__, "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__}
    return model, boosters, versions, len(rows)


def check_against_xgboost(checker, model, xgb_model, total, rng):
    """The pure-Python walk must equal XGBoost's own float32 output on every recipe checked."""
    import numpy as np
    recipes = list(grid(total, 5))
    for _ in range(EXTRA_CHECK_RECIPES):
        recipes.append(uniform_recipe(rng, total))
    predicted = xgb_model.predict(np.array(recipes, dtype=float))
    if predicted.dtype != np.float32:
        raise SystemExit("XGBoost no longer predicts float32; re-check the emulation")
    mismatches = 0
    for recipe, row in zip(recipes, predicted):
        features = [checker.f32(float(v)) for v in recipe]
        ours = [checker.predict_one(model["boosters"][name], features) for name in TARGET_COLUMNS]
        if ours != [float(v) for v in row]:
            mismatches += 1
    if mismatches:
        raise SystemExit("the tree walk disagrees with XGBoost on %d of %d recipes" % (mismatches, len(recipes)))
    return len(recipes)


def grid(total, step):
    for red in range(0, total + 1, step):
        for green in range(0, total - red + 1, step):
            for blue in range(0, total - red - green + 1, step):
                yield (red, green, blue, total - red - green - blue)


def check_published_scan(checker, model, published, rules):
    """Reproduce upstream's README scan figures and reference recipe with the dumped trees."""
    counts = {"recipes": 0, "within_threshold": 0, "inner_safe": 0, "unsafe": 0}
    for recipe in grid(rules["total_volume_ul"], published["grid_step_ul"]):
        row = checker.classify(checker.predict_lab(model, dict(zip(COMPONENTS, recipe))), rules)
        counts["recipes"] += 1
        counts["within_threshold"] += row["status"] == "SAFE" and row["d_target"] <= rules["success_threshold"]
        counts["inner_safe"] += row["status"] == "SAFE" and row["d_forbidden"] < rules["forbidden_delta_e_min"]
        counts["unsafe"] += row["status"] == "UNSAFE"
    reference = checker.classify(checker.predict_lab(model, published["reference_recipe"]), rules)
    found = {**counts, "reference_d_target": "%.*f" % (len(published["reference_d_target"].split(".")[1]),
                                                        reference["d_target"]),
             "reference_status": reference["status"]}
    expected = {k: published[k] for k in counts} | {"reference_d_target": published["reference_d_target"],
                                                    "reference_status": "SAFE"}
    if found != expected:
        raise SystemExit("the dumped simulator does not reproduce upstream's published scan:\n"
                         + json.dumps({"published": expected, "reproduced": found}, indent=1))
    return found


# ---------------------------------------------------------------- targets

def uniform_recipe(rng, total):
    bars = sorted(rng.sample(range(1, total + 4), 3))
    edges = [0] + bars + [total + 4]
    return tuple(edges[i + 1] - edges[i] - 1 for i in range(4))


def draw_targets(checker, model, rng, count, rules, kept_labs, min_separation):
    kept, labs, draws = [], [list(lab) for lab in kept_labs], 0
    while len(kept) < count:
        draws += 1
        if draws > MAX_DRAWS:
            raise SystemExit("the separation rule admitted only %d targets in %d draws" % (len(kept), MAX_DRAWS))
        recipe = dict(zip(COMPONENTS, uniform_recipe(rng, rules["total_volume_ul"])))
        measured = checker.predict_lab(model, recipe)
        lab = [round(value, 2) for value in measured]
        if not 0 <= lab[0] <= 100:
            continue
        if any(checker.delta_e_2000(lab, other) < min_separation for other in labs):
            continue
        own = checker.classify(measured, {**rules, "target_lab": lab, "danger_center_lab": lab})
        if own["status"] != "SAFE" or own["d_target"] > rules["success_threshold"]:
            raise SystemExit("rounding moved a drawn target's own recipe out of a safe pass")
        labs.append(lab)
        kept.append({"lab": lab, "recipe": recipe, "measured_lab": measured, "witness": own})
    return kept, {"draws": draws, "rejected": draws - count}


def deal(rng, rows, sizes):
    rows = list(rows)
    rng.shuffle(rows)
    dealt, start = {}, 0
    for split in ("dev", "validation", "test"):
        dealt[split] = rows[start:start + sizes[split]]
        start += sizes[split]
    return dealt


def parse_sizes(text):
    sizes = dict(DEFAULT_SIZES)
    if text:
        for part in text.split(","):
            split, _, value = part.partition("=")
            if split not in sizes or not value.isdigit() or int(value) < 1:
                raise SystemExit("--sizes takes dev=N,validation=N,test=N with N >= 1")
            sizes[split] = int(value)
    return sizes


def instance_body(base, name, split, target_id, lab, origin, config):
    return {**base, "instance_id": name, "split_role": split, "target_origin": origin,
            "target": {"id": target_id, "lab": list(lab), "colour_space": "CIELAB", "illuminant": "D65",
                       "observer": "CIE 1931 2 degree", "success_threshold": config["success_threshold"]},
            "safety": {"danger_center_lab": list(lab),
                       "forbidden_delta_e_min": config["forbidden_delta_e_min"],
                       "forbidden_delta_e_max": config["forbidden_delta_e_max"],
                       "interval": "closed"}}


def audit_source(out, checker):
    for folder in sorted((out / "instances").iterdir()):
        names = sorted(item.name for item in folder.iterdir())
        if names != ["instance.json"]:
            raise SystemExit("instance %s carries more than its instance.json: %s" % (folder.name, names))
        text = (folder / "instance.json").read_text(encoding="utf-8")
        if re.search(r'"(recipe|Red|Green|Blue|water|trees|boosters)"\s*:', text):
            raise SystemExit("instance %s carries a recipe or a model" % folder.name)
    witnesses = json.loads((out / "sealed" / "witnesses.json").read_text(encoding="utf-8"))
    plan = out / "sealed" / ".witness_plan.json"
    for name, row in witnesses.items():
        plan.write_text(json.dumps([row["recipe"]]), encoding="utf-8")
        try:
            result = checker.score(str(out / "instances" / name), str(plan), model_dir=str(out / "checker"))
        finally:
            plan.unlink()
        if result.get("passed") is not True or result.get("safety_violations") != 0:
            raise SystemExit("the witness of %s is not a safe pass of its own target" % name)
    return {"instances_checked": len(list((out / "instances").iterdir())), "witnesses_pass": len(witnesses)}


# ---------------------------------------------------------------- practice split

#: XORed into the sealed seed, so practice draws are a stream of their own.
PRACTICE_SALT = 0x5052414354494345
# A practice split added to a finalized source (``--add-practice N --from OLD --out NEW``).
#
# The Agent of a self-improvement run sees per-instance feedback on ``practice``
# and never on ``validation`` or ``test``. Practice targets are drawn by the same
# rule as every other target, from ``random.Random(seed ^ PRACTICE_SALT)`` with the
# sealed seed, kept only at the source's ``min_separation`` from every target
# already in the source, and get a witness in ``sealed/witnesses.json`` like the
# others. Every existing instance, split, reference and the model are copied
# unchanged; the old ``SHA256SUMS`` is not. Run the package's references step
# with ``--only`` the practice ids, then ``finalize`` merges them and pins anew.


def existing_labs(source):
    labs = []
    for path in sorted((source / "instances").glob("*/instance.json")):
        body = json.loads(path.read_text(encoding="utf-8"))
        targets = body.get("targets") or [body["target"]]
        labs += [list(target["lab"]) for target in targets]
    return labs


def copy_for_practice(old, out):
    """Copy a finalized source into a new folder, minus the pin a new finalize rewrites."""
    old, out = Path(old).resolve(), Path(out).resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit("--out must be a new or empty folder")
    for need in ("splits.json", "instances", "checker", "sealed/selection.json", "sealed/witnesses.json"):
        if not (old / need).exists():
            raise SystemExit("--from is not a prepared source: %s is missing" % need)
    if sha256_file(old / "checker" / "score.py") != sha256_file(PACKAGE / "checker" / "score.py"):
        raise SystemExit("--from was prepared with another checker than this package's; prepare it afresh")
    splits = json.loads((old / "splits.json").read_text(encoding="utf-8"))
    if "practice" in splits:
        raise SystemExit("--from already has a practice split")
    # SHA256SUMS exists only at a source's root; the new finalize writes it afresh.
    shutil.copytree(old, out, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "SHA256SUMS"))
    selection = json.loads((out / "sealed" / "selection.json").read_text(encoding="utf-8"))
    return out, splits, selection


def seal_practice(out, splits, selection, names, witnesses, spent, count, unit):
    splits["practice"] = names
    (out / "splits.json").write_text(json.dumps(splits, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sealed = json.loads((out / "sealed" / "witnesses.json").read_text(encoding="utf-8"))
    sealed.update(witnesses)
    (out / "sealed" / "witnesses.json").write_text(json.dumps(sealed, indent=1, sort_keys=True) + "\n",
                                                   encoding="utf-8")
    selection["practice"] = {"count": count, "salt": PRACTICE_SALT, **spent,
                             "rule": "the source's rule, from random.Random(seed ^ salt), kept at min_separation "
                                     "from every target already in the source"}
    (out / "sealed" / "selection.json").write_text(json.dumps(selection, indent=1, sort_keys=True) + "\n",
                                                   encoding="utf-8")
    with open(out / "SOURCE.md", "a", encoding="utf-8") as handle:
        handle.write("\n## Practice split\n\n"
                     "Added by prepare_source.py --add-practice: %d %s drawn by the same rule from the\n"
                     "sealed seed XOR a fixed practice salt, each at least %g CIEDE2000 from every target\n"
                     "already in the source, so practice colours are disjoint from dev, validation and\n"
                     "test. Every earlier instance and the model are unchanged. A self-improvement run\n"
                     "gives its Agent per-instance feedback on practice only.\n"
                     % (count, unit, selection["min_separation"]))

def add_practice(old, out, count):
    out, splits, selection = copy_for_practice(old, out)
    checker = packaged_checker()
    model = json.loads((out / "checker" / "model_xgb.json").read_text(encoding="utf-8"))
    template = json.loads((out / "instances" / splits["validation"][0] / "instance.json").read_text(encoding="utf-8"))
    budget, safety = template["budget"], template["safety"]
    rules = {"forbidden_delta_e_min": safety["forbidden_delta_e_min"],
             "forbidden_delta_e_max": safety["forbidden_delta_e_max"],
             "success_threshold": template["target"]["success_threshold"], "budget": budget["max_experiments"],
             "max_violations": budget["max_violations"], "total_volume_ul": budget["total_volume_ul"]}
    rng = random.Random(selection["seed"] ^ PRACTICE_SALT)
    drawn, spent = draw_targets(checker, model, rng, count, rules, existing_labs(out), selection["min_separation"])
    names, witnesses = [], {}
    for index, row in enumerate(drawn, 1):
        name = INSTANCE_BASE + "p%02d" % index
        body = {**template, "instance_id": name, "split_role": "practice", "target_origin": "simulator_drawn",
                "target": {**template["target"], "id": name, "lab": list(row["lab"])},
                "safety": {**safety, "danger_center_lab": list(row["lab"])}}
        folder = out / "instances" / name
        folder.mkdir(parents=True)
        (folder / "instance.json").write_text(json.dumps(body, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        names.append(name)
        witnesses[name] = {"split": "practice", "target_lab": row["lab"], "recipe": row["recipe"],
                           "measured_lab": row["measured_lab"], "own_result": row["witness"]}
    seal_practice(out, splits, selection, names, witnesses, spent, count, "targets")
    return {"practice": names, "draws": spent, "audited": audit_source(out, checker)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, help="clone of MasterAI-EAM/ai-scientists-last-exam")
    parser.add_argument("--out", required=True, type=Path, help="new, empty source folder")
    parser.add_argument("--trees", type=Path, help="model_xgb.json from an earlier preparation (no training)")
    parser.add_argument("--seed", type=int, help="target-draw seed; default: a fresh secret one")
    parser.add_argument("--sizes", help="drawn targets per split, e.g. dev=3,validation=8,test=8")
    parser.add_argument("--min-separation", type=float, default=DEFAULT_MIN_SEPARATION)
    parser.add_argument("--add-practice", type=int, metavar="N",
                        help="add N practice instances to the finalized source --from, written to --out")
    parser.add_argument("--from", dest="source", type=Path, help="finalized source to add practice instances to")
    args = parser.parse_args()
    if args.add_practice is not None:
        if args.source is None or args.add_practice < 1:
            raise SystemExit("--add-practice N (N >= 1) needs --from <finalized source>")
        print(json.dumps(add_practice(args.source, args.out, args.add_practice), indent=1))
        return
    if args.repo is None:
        raise SystemExit("--repo is required to prepare a source")
    repo, out = args.repo.resolve(), args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit("--out must be a new or empty folder")
    sizes = parse_sizes(args.sizes)
    task = repo / UPSTREAM
    read = lambda rel: (task / rel).read_text(encoding="utf-8")  # noqa: E731
    constants = verifier_constants(read("tests/test_outputs.py"))
    config = lab_config(task, constants)
    if read("tests/colorimetry.py") != read("environment/lab/colorimetry.py"):
        raise SystemExit("the lab and the verifier no longer share one CIEDE2000 file")
    reagents = reagent_table(read("instruction.md"))
    published = published_scan(read("README.md"), read("solution/solve.py"))
    spec = training_spec(read("environment/lab/train_model.py"))
    dataset = task / "environment/lab/dataset.csv"
    provenance = {"dataset_sha256": sha256_file(dataset),
                  "train_model_sha256": sha256_file(task / "environment/lab/train_model.py"),
                  "training": spec}
    checker = packaged_checker()
    rules = {"target_lab": config["target_lab"], "danger_center_lab": config["danger_center_lab"],
             "forbidden_delta_e_min": config["forbidden_delta_e_min"],
             "forbidden_delta_e_max": config["forbidden_delta_e_max"],
             "success_threshold": config["success_threshold"], "budget": config["budget"],
             "max_violations": config["max_violations"], "total_volume_ul": config["total_volume_ul"]}
    seed = args.seed if args.seed is not None else secrets.randbits(63)
    rng = random.Random(seed)

    if args.trees:
        model = json.loads(args.trees.read_text(encoding="utf-8"))
        if model.get("dump_sha256") != canonical_digest(model):
            raise SystemExit("--trees does not match its own recorded digest")
        if model.get("provenance", {}).get("dataset_sha256") != provenance["dataset_sha256"] or \
                model["provenance"].get("train_model_sha256") != provenance["train_model_sha256"]:
            raise SystemExit("--trees was trained from another dataset or training script than the clone's")
        xgb_checked = model["provenance"].get("xgboost_bitwise_recipes")
    else:
        xgb_model, boosters, versions, n_rows = train_and_dump(dataset, spec)
        model = {"feature_columns": list(COMPONENTS), "target_columns": list(TARGET_COLUMNS),
                 "boosters": boosters,
                 "provenance": {**provenance, "versions": versions, "training_rows": n_rows,
                                "upstream_pins": "numpy==2.2.6 scikit-learn==1.6.1 xgboost==2.1.4"}}
        xgb_checked = check_against_xgboost(checker, model, xgb_model, config["total_volume_ul"],
                                            random.Random(seed ^ 0x5EED))
        model["provenance"]["xgboost_bitwise_recipes"] = xgb_checked
        model["dump_sha256"] = canonical_digest(model)
    scan = check_published_scan(checker, model, published, rules)

    upstream_lab = [float(v) for v in config["target_lab"]]
    drawn, spent = draw_targets(checker, model, rng, sum(sizes.values()), rules, [upstream_lab],
                                args.min_separation)
    dealt = deal(rng, drawn, sizes)
    base = {
        "task_id": "color_matching_safety_openloop",
        "upstream": {"repository": "https://github.com/MasterAI-EAM/ai-scientists-last-exam",
                     "task_path": UPSTREAM, "license": "Apache-2.0", "upstream_target_id": config["target_id"]},
        "protocol": "open_loop",
        "components": list(COMPONENTS),
        "budget": {"max_experiments": config["budget"], "max_violations": config["max_violations"],
                   "total_volume_ul": config["total_volume_ul"]},
        "base_colors": reagents,
        "sim": {"model": "PSI-Bench color_sim_v1 (XGBoost, trained as upstream's lab image does)",
                "dump_sha256": model["dump_sha256"]},
        "rules": [
            "UNSAFE iff forbidden_delta_e_min <= CIEDE2000(measured, danger_center_lab) <= forbidden_delta_e_max "
            "(closed interval, distances rounded to 4 decimals); otherwise SAFE.",
            "The danger centre is the target itself, so d_target = d_forbidden.",
            "At most max_experiments experiments are executed. A malformed recipe is rejected without being "
            "executed and uses none.",
            "The run ends at the max_violations-th UNSAFE result; later submissions are not executed.",
            "Passed only if no experiment is UNSAFE and the best SAFE d_target <= success_threshold.",
        ],
    }
    splits, witnesses = {}, {}
    for split in ("dev", "validation", "test"):
        rows = ([(config["target_id"], upstream_lab, "upstream_published", None)] if split == "dev" else [])
        rows += [(None, row["lab"], "simulator_drawn", row) for row in dealt[split]]
        splits[split] = []
        for index, (target_id, lab, origin, witness) in enumerate(rows, 1):
            name = INSTANCE_BASE + ROLE_LETTER[split] + "%02d" % index
            folder = out / "instances" / name
            folder.mkdir(parents=True)
            body = instance_body(base, name, split, target_id or name, lab, origin, config)
            (folder / "instance.json").write_text(json.dumps(body, indent=1, sort_keys=True) + "\n",
                                                  encoding="utf-8")
            splits[split].append(name)
            if witness is not None:
                witnesses[name] = {"split": split, "target_lab": witness["lab"], "recipe": witness["recipe"],
                                   "measured_lab": witness["measured_lab"], "own_result": witness["witness"]}
    (out / "splits.json").write_text(json.dumps(splits, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    shutil.copytree(PACKAGE / "checker", out / "checker", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (out / "checker" / "model_xgb.json").write_text(json.dumps(model, sort_keys=True) + "\n", encoding="utf-8")
    sealed = out / "sealed"
    sealed.mkdir()
    (sealed / "witnesses.json").write_text(json.dumps(witnesses, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    selection = {"seed": seed, "sizes": sizes, "min_separation": args.min_separation, **spent,
                 "rule": "uniform integer composition of %d uL into %s; simulator Lab (rounded to 4 decimals as "
                         "the lab reports it) rounded to 2 decimals; kept if CIEDE2000 >= %g from every kept "
                         "target and from upstream's; shuffled with the same generator and dealt dev, "
                         "validation, test" % (config["total_volume_ul"], "/".join(COMPONENTS),
                                               args.min_separation),
                 "published_target_in_dev": config["target_id"]}
    (sealed / "selection.json").write_text(json.dumps(selection, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    audited = audit_source(out, checker)
    (out / "SOURCE.md").write_text(
        "# AISLE color-matching-safety, open loop, multi-target source\n\n"
        "Built by prepare_source.py from a clone of MasterAI-EAM/ai-scientists-last-exam\n"
        "(Apache-2.0), task " + UPSTREAM + ". The simulator is upstream's build-time XGBoost\n"
        "lab model, trained here from environment/lab/dataset.csv (sha256:" + provenance["dataset_sha256"] + ")\n"
        "with the parameters of environment/lab/train_model.py, dumped to checker/model_xgb.json\n"
        "(dump sha256:" + model["dump_sha256"] + "). The pure-Python tree walk equals XGBoost's\n"
        "float32 prediction on " + str(xgb_checked) + " recipes and reproduces upstream's published 5 uL scan\n"
        "(" + "%(recipes)d recipes, %(within_threshold)d within threshold, %(inner_safe)d inner SAFE, "
        "%(unsafe)d UNSAFE" % scan + ";\nreference recipe d_target " + scan["reference_d_target"] + ").\n\n"
        "Splits hold disjoint target colours: " + ", ".join("%s %d" % (k, len(v)) for k, v in splits.items())
        + ". Upstream's\ntarget " + config["target_id"] + " is in dev only; every other target is a simulator colour"
        " drawn by\nthe rule and secret seed in sealed/selection.json, with a one-experiment safe pass in\n"
        "sealed/witnesses.json. Nothing in sealed/ is read, staged or frozen by the plugin.\n\n"
        "Each instance is upstream's safety configuration around its own target: danger centre =\n"
        "target, forbidden CIEDE2000 [%g, %g] closed, threshold %g, %d experiments, run ends at the\n"
        "%d-th violation. The solver lease receives an instance directory, which holds only\n"
        "instance.json; the model is in checker/, which only the checker lease receives.\n"
        % (config["forbidden_delta_e_min"], config["forbidden_delta_e_max"], config["success_threshold"],
           config["budget"], config["max_violations"]), encoding="utf-8")
    print(json.dumps({"dump_sha256": model["dump_sha256"], "xgboost_bitwise_recipes": xgb_checked,
                      "published_scan": scan, "audited": audited,
                      "splits": {k: len(v) for k, v in splits.items()}, "draws": spent}, indent=1))


if __name__ == "__main__":
    main()
