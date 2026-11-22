"""Build the solver-checker source of AISLE color_4targets, open loop, from a clone.

Nothing is downloaded here. Clone
https://github.com/MasterAI-EAM/ai-scientists-last-exam (Apache-2.0) at a
commit you checked, then reuse the LightGBM tree dump the colour package
(``aisle_color_001_openloop``) already converted and verified -- the two tasks
ship byte-identical simulator bundles -- which needs only the standard library::

    python3 -I prepare_source.py --repo <clone> \
        --trees <colour source>/checker/model_trees.json --out <new source folder>

or convert the bundle afresh (needs ``joblib``, ``scikit-learn`` and
``lightgbm`` importable; ``joblib.load`` unpickles code from the clone, so only
on a clone whose commit you checked)::

    <venv>/bin/python -I prepare_source.py --repo <clone> --out <new source folder>

Reference objectives come afterwards from
``python -m multivac_rsi_evals_solvers.solver_checker references`` with
``baseline/``, and ``finalize`` then pins the source.

HOW THE CONVERSION AND THE GRADING ARE CHECKED, before anything is written:

* every recipe-to-Lab observation upstream publishes for this frozen bundle
  (``report/data/agent_*.json``, ``report/data/single_color_001_kimi-k3.json``,
  ``tasks/chemistry/color_001/solution/curated_0*.jsonl``) is reproduced by the
  packaged checker's tree walk to 1e-9;
* each published color_4targets agent run in ``report/data/agent_*.json`` is
  replayed plate by plate through the packaged checker's grading, and must
  reproduce that run's recorded verifier diagnostics: reward, targets solved,
  accepted and rejected plates, and per target the best CIEDE2000 (1e-6) and the
  first-success plate index;
* upstream's reference plates (``solution/reference_plates.json``) must score
  the oracle reward ``solution/solution_explanation.md`` states.

Those rows are read out of the clone and written nowhere: the recipe-to-Lab map
is the answer key for the published targets.

TARGETS AND SPLITS. One instance is one plate layout: four target colours, one
per well. Upstream's four published targets (all with public winning recipes)
form one dev instance, in upstream's well order. Every other instance holds
four colours drawn by the colour package's rule (a recipe uniform over the
integer compositions of 200 uL, its simulated Lab rounded to two decimals, kept
if at least ``--min-separation`` CIEDE2000 from every target already kept,
published ones included); kept targets are shuffled, grouped in fours and dealt
dev, validation, test. Every drawn target is reachable by its own recipe, so a
one-plate perfect answer exists for every instance (checked). The draw seed is
secret and written only into ``sealed/``.

PRACTICE. ``--add-practice N --from <finalized source> --out <new folder>`` adds a
``practice`` split; see :func:`add_practice`.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import re
import secrets
import shutil

PACKAGE = Path(__file__).resolve().parent
UPSTREAM = "tasks/chemistry/color_4targets"
UPSTREAM_SINGLE = "tasks/chemistry/color_001"
COMPONENTS = ("Red", "Green", "Blue", "water")
TARGET_COLUMNS = ("measured_L", "measured_a", "measured_b")
ROLE_LETTER = {"dev": "d", "validation": "f", "test": "t"}
INSTANCE_BASE = "aisle-4t-"
WELLS = 4
#: Drawn plate layouts (four targets each) per split; the published layout is added to dev.
DEFAULT_SIZES = {"dev": 2, "validation": 6, "test": 6}
DEFAULT_MIN_SEPARATION = 5.0
MAX_DRAWS = 100000
LAB_TOLERANCE = 1e-9
DELTA_E_TOLERANCE = 1e-6
REWARD_TOLERANCE = 1e-12


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def packaged_checker():
    spec = importlib.util.spec_from_file_location("aisle_4targets_checker", PACKAGE / "checker" / "score.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def canonical_digest(model):
    canonical = json.dumps({k: v for k, v in model.items() if k != "dump_sha256"},
                           sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def dump_boosters(asset):
    """As in aisle_color_001_openloop/prepare_source.py: the three regressors as JSON."""
    import joblib
    bundle = joblib.load(asset)
    if tuple(bundle["feature_columns"]) != COMPONENTS or tuple(bundle["target_columns"]) != TARGET_COLUMNS:
        raise SystemExit("bundle schema is not RGBW to Lab")
    models = bundle["models"]
    if set(models) != set(TARGET_COLUMNS):
        raise SystemExit("bundle does not hold exactly three Lab regressors")
    return {name: getattr(models[name], "booster_", models[name]).dump_model() for name in TARGET_COLUMNS}


def load_trees(path, asset_sha256):
    model = json.loads(Path(path).read_text(encoding="utf-8"))
    if model.get("asset_sha256") != asset_sha256:
        raise SystemExit("--trees was converted from another asset than the clone declares")
    if model.get("dump_sha256") != canonical_digest(model):
        raise SystemExit("--trees does not match its own recorded digest")
    return model


def agent_records(repo):
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted((repo / "report/data").glob("agent_*.json"))]


def published_observations(repo):
    """Recipe-to-Lab rows upstream publishes for this bundle; kept in memory only."""
    rows = {}

    def add(recipe, lab):
        key = tuple(int(recipe[name]) for name in COMPONENTS)
        lab = [float(value) for value in lab]
        if key in rows and max(abs(a - b) for a, b in zip(rows[key], lab)) > LAB_TOLERANCE:
            raise SystemExit("upstream records disagree about one recipe")
        rows.setdefault(key, lab)

    for record in agent_records(repo):
        for plate in record.get("plates") or ():
            for well in plate.get("wells") or ():
                if well.get("observed_lab") and well.get("delta_e_2000") is not None:
                    add(well["recipe"], well["observed_lab"])
    single = repo / "report/data/single_color_001_kimi-k3.json"
    if single.is_file():
        record = json.loads(single.read_text(encoding="utf-8"))
        for event in record.get("events") or record.get("attempts") or ():
            if event.get("observed_lab") and event.get("delta_e_2000") is not None:
                add(event["recipe"], event["observed_lab"])
    for path in sorted((repo / UPSTREAM_SINGLE / "solution").glob("curated_0*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                event = json.loads(line)
                if event.get("status") == "accepted" and event.get("observed_lab"):
                    add(event["recipe"], event["observed_lab"])
    if len(rows) < 50:
        raise SystemExit("this clone publishes only %d observations" % len(rows))
    return rows


def verify(checker, model, repo, published_targets, budget, threshold):
    failures = []
    observations = published_observations(repo)
    for key, lab in sorted(observations.items()):
        error = max(abs(a - b) for a, b in zip(checker.predict_lab(model, dict(zip(COMPONENTS, key))), lab))
        if error > LAB_TOLERANCE:
            failures.append({"kind": "lab", "error": error})
    replayed = []
    for record in agent_records(repo):
        plates = [plate["submitted"] for plate in record["plates"]]
        expected = record["diagnostics"]
        graded = checker.grade(published_targets, plates, model, budget["max_attempts"], budget["total_volume_ul"],
                               threshold)
        problems = []
        if abs(graded["reward"] - expected["reward"]) > REWARD_TOLERANCE:
            problems.append("reward %r vs %r" % (graded["reward"], expected["reward"]))
        for key in ("targets_solved", "accepted_plates", "rejected_plates"):
            if graded[key] != expected[key]:
                problems.append("%s %r vs %r" % (key, graded[key], expected[key]))
        for target_id, row in expected["per_target"].items():
            ours = graded["per_target"][target_id]
            if abs(ours["best_delta_e_2000"] - row["best_delta_e_2000"]) > DELTA_E_TOLERANCE:
                problems.append("%s best %r vs %r" % (target_id, ours["best_delta_e_2000"], row["best_delta_e_2000"]))
            if ours["convergence_iteration"] != row["convergence_iteration"]:
                problems.append("%s first success %r vs %r" % (target_id, ours["convergence_iteration"],
                                                               row["convergence_iteration"]))
        if problems:
            failures.append({"kind": "run", "trial": record.get("trial"), "problems": problems})
        replayed.append({"trial": record.get("trial"), "reward": graded["reward"],
                         "targets_solved": graded["targets_solved"], "plates": len(plates)})
    oracle = re.search(r"oracle ([0-9.]+)\)", (repo / UPSTREAM / "solution/solution_explanation.md")
                       .read_text(encoding="utf-8"))
    plates = json.loads((repo / UPSTREAM / "solution/reference_plates.json").read_text(encoding="utf-8"))
    reference = checker.grade(published_targets, plates, model, budget["max_attempts"], budget["total_volume_ul"],
                              threshold)
    if oracle is None or abs(reference["reward"] - float(oracle.group(1))) > 5e-5:
        failures.append({"kind": "oracle", "computed": reference["reward"],
                         "stated": oracle.group(1) if oracle else None})
    if failures:
        raise SystemExit("the packaged checker does not reproduce upstream's published records:\n"
                         + json.dumps(failures[:5], indent=1))
    return {"model_vectors": len(observations), "replayed_runs": replayed,
            "reference_plates_reward": reference["reward"], "stated_oracle": oracle.group(1)}


def uniform_recipe(rng, total):
    bars = sorted(rng.sample(range(1, total + 4), 3))
    edges = [0] + bars + [total + 4]
    return tuple(edges[i + 1] - edges[i] - 1 for i in range(4))


def draw_targets(checker, model, rng, count, total, kept_labs, min_separation, threshold):
    kept, labs, draws = [], [list(lab) for lab in kept_labs], 0
    while len(kept) < count:
        draws += 1
        if draws > MAX_DRAWS:
            raise SystemExit("the separation rule admitted only %d targets in %d draws" % (len(kept), MAX_DRAWS))
        recipe = dict(zip(COMPONENTS, uniform_recipe(rng, total)))
        simulated = checker.predict_lab(model, recipe)
        lab = [round(value, 2) for value in simulated]
        if not checker.valid_lab(lab):
            continue
        if any(checker.ciede2000(lab, other) < min_separation for other in labs):
            continue
        witness = checker.ciede2000(simulated, lab)
        if witness > threshold:
            raise SystemExit("rounding moved a drawn target past the threshold")
        labs.append(lab)
        kept.append({"lab": lab, "recipe": recipe, "simulated_lab": simulated, "witness_delta_e_2000": witness})
    return kept, {"draws": draws, "rejected": draws - count}


def parse_sizes(text):
    sizes = dict(DEFAULT_SIZES)
    if text:
        for part in text.split(","):
            split, _, value = part.partition("=")
            if split not in sizes or not value.isdigit() or int(value) < 1:
                raise SystemExit("--sizes takes dev=N,validation=N,test=N with N >= 1 plate layouts")
            sizes[split] = int(value)
    return sizes


def target_entry(target_id, lab, threshold):
    return {"id": target_id, "lab": list(lab), "colour_space": "CIELAB", "illuminant": "D65",
            "observer": "CIE 1931 2 degree", "success_threshold": threshold}


def audit_source(out, checker):
    for folder in sorted((out / "instances").iterdir()):
        names = sorted(item.name for item in folder.iterdir())
        if names != ["instance.json"]:
            raise SystemExit("instance %s carries more than its instance.json: %s" % (folder.name, names))
        text = (folder / "instance.json").read_text(encoding="utf-8")
        if re.search(r'"(recipe|recipes|Red|Green|Blue|water|boosters|tree_info)"\s*:', text):
            raise SystemExit("instance %s carries a recipe or a model" % folder.name)
    witnesses = json.loads((out / "sealed" / "witnesses.json").read_text(encoding="utf-8"))
    plan = out / "sealed" / ".witness_plan.json"
    for name, row in witnesses.items():
        plan.write_text(json.dumps([row["plate"]]), encoding="utf-8")
        try:
            result = checker.score(str(out / "instances" / name), str(plan), model_dir=str(out / "checker"))
        finally:
            plan.unlink()
        if result.get("targets_solved") != WELLS:
            raise SystemExit("the witness plate of %s does not solve its four targets" % name)
    return {"instances_checked": len(list((out / "instances").iterdir())), "witness_plates_pass": len(witnesses)}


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
    model = json.loads((out / "checker" / "model_trees.json").read_text(encoding="utf-8"))
    template = json.loads((out / "instances" / splits["validation"][0] / "instance.json").read_text(encoding="utf-8"))
    threshold = float(template["success_threshold"])
    total = int(template["budget"]["total_volume_ul"])
    rng = random.Random(selection["seed"] ^ PRACTICE_SALT)
    drawn, spent = draw_targets(checker, model, rng, WELLS * count, total, existing_labs(out),
                                selection["min_separation"], threshold)
    rng.shuffle(drawn)
    names, witnesses = [], {}
    for index in range(1, count + 1):
        name = INSTANCE_BASE + "p%02d" % index
        group = drawn[(index - 1) * WELLS:index * WELLS]
        targets = [target_entry("%s-w%d" % (name, well), row["lab"], threshold) for well, row in enumerate(group, 1)]
        body = {**template, "instance_id": name, "split_role": "practice", "target_origin": "simulator_drawn",
                "targets": targets}
        folder = out / "instances" / name
        folder.mkdir(parents=True)
        (folder / "instance.json").write_text(json.dumps(body, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        names.append(name)
        witnesses[name] = {"split": "practice", "plate": [row["recipe"] for row in group],
                           "target_labs": [row["lab"] for row in group],
                           "simulated_labs": [row["simulated_lab"] for row in group],
                           "witness_delta_e_2000": [row["witness_delta_e_2000"] for row in group]}
    seal_practice(out, splits, selection, names, witnesses, spent, count, "plate layouts")
    return {"practice": names, "draws": spent, "audited": audit_source(out, checker)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, help="clone of MasterAI-EAM/ai-scientists-last-exam")
    parser.add_argument("--out", required=True, type=Path, help="new, empty source folder")
    parser.add_argument("--trees", type=Path, help="model_trees.json from the colour source (no pickle load)")
    parser.add_argument("--seed", type=int, help="target-draw seed; default: a fresh secret one")
    parser.add_argument("--sizes", help="drawn plate layouts per split, e.g. dev=2,validation=6,test=6")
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
    upstream_input = json.loads((task / "input.json").read_text(encoding="utf-8"))
    for copy in ("tests/input.json", "environment/input.json"):
        if json.loads((task / copy).read_text(encoding="utf-8")) != upstream_input:
            raise SystemExit("the clone's %s differs from input.json" % copy)
    rubric = json.loads((task / "tests/rubric.json").read_text(encoding="utf-8"))
    if (rubric["selection"] != "best_accepted_experiment_per_target"
            or rubric["reward"] != "mean_over_targets_of_gated_weighted_average"
            or rubric["weights"] != {"target_attainment": 80, "convergence_efficiency": 20}):
        raise SystemExit("upstream's rubric changed; re-read tests/score.py before packaging")
    asset = task / "environment/assets/lightgbm_lab_model.joblib"
    asset_sha256 = sha256_file(asset)
    if asset_sha256 != upstream_input["sim"]["asset_sha256"]:
        raise SystemExit("the clone's simulator asset is not the one input.json declares")
    threshold = float(rubric["success_threshold"])
    budget = upstream_input["budget"]
    published = upstream_input["targets"]
    if len(published) != WELLS or any(t["success_threshold"] != threshold for t in published):
        raise SystemExit("upstream no longer publishes four targets at the rubric's threshold")
    published_targets = [target_entry(t["id"], t["lab"], threshold) for t in published]
    checker = packaged_checker()

    if args.trees:
        model = load_trees(args.trees, asset_sha256)
    else:
        model = {"feature_columns": list(COMPONENTS), "target_columns": list(TARGET_COLUMNS),
                 "asset_sha256": asset_sha256, "boosters": dump_boosters(asset)}
        model["dump_sha256"] = canonical_digest(model)
    checked = verify(checker, model, repo, published_targets, budget, threshold)

    seed = args.seed if args.seed is not None else secrets.randbits(63)
    rng = random.Random(seed)
    total = int(budget["total_volume_ul"])
    drawn, spent = draw_targets(checker, model, rng, WELLS * sum(sizes.values()), total,
                                [t["lab"] for t in published_targets], args.min_separation, threshold)
    rng.shuffle(drawn)
    base = {
        "task_id": "color_4targets_openloop",
        "upstream": {"repository": "https://github.com/MasterAI-EAM/ai-scientists-last-exam",
                     "task_path": UPSTREAM, "task_version": upstream_input["version"],
                     "status": upstream_input["status"], "license": "Apache-2.0"},
        "protocol": "open_loop",
        "components": list(COMPONENTS),
        "wells": WELLS,
        "budget": budget,
        "success_threshold": threshold,
        "base_colors": upstream_input["base_colors"],
        "sim": {**upstream_input["sim"], "dump_sha256": model["dump_sha256"]},
        "upstream_rubric": rubric,
    }
    splits, witnesses, start = {}, {}, 0
    for split in ("dev", "validation", "test"):
        layouts = [(published_targets, "upstream_published", None)] if split == "dev" else []
        for _ in range(sizes[split]):
            group = drawn[start:start + WELLS]
            start += WELLS
            layouts.append((None, "simulator_drawn", group))
        splits[split] = []
        for index, (targets, origin, group) in enumerate(layouts, 1):
            name = INSTANCE_BASE + ROLE_LETTER[split] + "%02d" % index
            if targets is None:
                targets = [target_entry("%s-w%d" % (name, well), row["lab"], threshold)
                           for well, row in enumerate(group, 1)]
            folder = out / "instances" / name
            folder.mkdir(parents=True)
            body = {**base, "instance_id": name, "split_role": split, "target_origin": origin, "targets": targets}
            (folder / "instance.json").write_text(json.dumps(body, indent=1, sort_keys=True) + "\n", encoding="utf-8")
            splits[split].append(name)
            if group is not None:
                witnesses[name] = {"split": split, "plate": [row["recipe"] for row in group],
                                   "target_labs": [row["lab"] for row in group],
                                   "simulated_labs": [row["simulated_lab"] for row in group],
                                   "witness_delta_e_2000": [row["witness_delta_e_2000"] for row in group]}
    (out / "splits.json").write_text(json.dumps(splits, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    shutil.copytree(PACKAGE / "checker", out / "checker", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (out / "checker" / "model_trees.json").write_text(json.dumps(model, indent=1, sort_keys=True) + "\n",
                                                       encoding="utf-8")
    sealed = out / "sealed"
    sealed.mkdir()
    (sealed / "witnesses.json").write_text(json.dumps(witnesses, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    selection = {"seed": seed, "sizes": sizes, "min_separation": args.min_separation, **spent,
                 "rule": "uniform integer composition of %d uL into %s; simulator Lab rounded to 2 decimals; kept if "
                         "CIEDE2000 >= %g from every kept and every published target; shuffled with the same "
                         "generator, grouped in fours and dealt dev, validation, test"
                         % (total, "/".join(COMPONENTS), args.min_separation),
                 "published_layout_in_dev": [t["id"] for t in published_targets]}
    (sealed / "selection.json").write_text(json.dumps(selection, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    audited = audit_source(out, checker)
    (out / "SOURCE.md").write_text(
        "# AISLE color_4targets, open loop, multi-layout source\n\n"
        "Built by prepare_source.py from a clone of MasterAI-EAM/ai-scientists-last-exam\n"
        "(Apache-2.0), task " + UPSTREAM + ". The simulator is the frozen PSI-Bench LightGBM bundle\n"
        "sha256:" + asset_sha256 + " as a plain JSON tree dump (dump sha256:" + model["dump_sha256"] + ")\n"
        "in checker/model_trees.json. The dump reproduced " + str(checked["model_vectors"]) + " published\n"
        "recipe-to-Lab observations to " + repr(LAB_TOLERANCE) + "; the checker's grading reproduced the\n"
        "recorded verifier diagnostics of " + str(len(checked["replayed_runs"])) + " published agent runs, and"
        " upstream's reference plates\nscore " + repr(checked["reference_plates_reward"]) + " (stated oracle "
        + checked["stated_oracle"] + ").\n\n"
        "One instance is one 4-well plate layout. Splits hold disjoint target colours: "
        + ", ".join("%s %d" % (k, len(v)) for k, v in splits.items()) + " layouts.\n"
        "Upstream's published layout (test_74, test_156, test_215, test_235) is in dev only; every\n"
        "other target is a simulator colour drawn by the rule and secret seed in sealed/selection.json,\n"
        "with a one-plate witness in sealed/witnesses.json. Nothing in sealed/ is read, staged or frozen\n"
        "by the plugin. The solver lease receives an instance directory, which holds only\n"
        "instance.json; the model is in checker/, which only the checker lease receives.\n", encoding="utf-8")
    print(json.dumps({"asset_sha256": asset_sha256, "dump_sha256": model["dump_sha256"], "verified": checked,
                      "audited": audited, "splits": {k: len(v) for k, v in splits.items()}, "draws": spent},
                     indent=1))


if __name__ == "__main__":
    main()
