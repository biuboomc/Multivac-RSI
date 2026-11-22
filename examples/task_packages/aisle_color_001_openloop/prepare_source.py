"""Build the multi-target solver-checker source of this task from a clone of AISLE.

Nothing is downloaded here. Clone
https://github.com/MasterAI-EAM/ai-scientists-last-exam (Apache-2.0) first,
then either convert the frozen bundle (needs ``joblib``, ``scikit-learn`` and
``lightgbm`` importable)::

    python3 prepare_source.py --repo <clone> --out <new source folder>

or reuse a tree dump an earlier preparation already converted, which needs no
pickle load and only the standard library::

    python3 -I prepare_source.py --repo <clone> --trees <old source>/.../model_trees.json \
        --out <new source folder>

Either way the dump is checked against every published observation before
anything is written. Reference objectives come afterwards from
``python -m multivac_rsi_evals_solvers.solver_checker references`` with
``baseline/``, and ``finalize`` then pins the source, exactly as for the other
solver-checker tasks.

WHAT THIS EXECUTES. ``joblib.load`` unpickles the upstream bundle, which runs
code from the clone. Run that only on a machine where it is acceptable, and
only on a clone whose commit you checked. With ``--trees`` nothing from the
clone is executed; its JSON files are read as data.

TARGETS AND SPLITS (development_records/07_MULTITARGET.md). The splits hold
disjoint target colours, so the held-out split measures whether a planning
method transfers to colours it was not selected on:

* The four targets upstream publishes (``color_001``'s ``test_74`` and
  ``color_4targets``' ``test_156``, ``test_215``, ``test_235``) all have
  published winning recipes, so they go to ``dev`` only -- the split that is
  never staged, never billed and never the final one. They keep the upstream
  curated recipes runnable as a pass sentinel.
* Every other target is drawn by one rule: a recipe uniform over the integer
  compositions of the 200 microlitre volume into the four components, its
  colour predicted by the frozen simulator and rounded to two decimals as
  upstream's targets are. A draw is kept only if it is at least
  ``--min-separation`` CIEDE2000 from every target already kept, upstream ones
  included, so no two instances are the same colour. Kept targets are then
  shuffled and dealt to ``dev``, ``validation`` and ``test`` in that order.
  Every drawn target is reachable by construction (its own recipe reproduces
  it), and nothing about the baseline enters the rule.
* The draws use ``random.Random(seed)``. The seed is **secret**: the solver can
  replay a seeded generator without the simulator, so a committed seed would
  give away the recipe behind every target. It is chosen at preparation time
  unless ``--seed`` is given, and written only into ``sealed/`` in the source.

WHAT IS WRITTEN WHERE. ``instances/<id>/instance.json`` holds one target, the
budget, the reagent table and the rubric -- what a solver may read, since the
backend copies the instance directory into the solver's lease. The frozen tree
dump goes to ``checker/model_trees.json``, which only the checker lease
receives. The recipe behind each drawn target goes to
``sealed/witnesses.json``, which the plugin never reads, stages or freezes.

HOW THE CONVERSION IS CHECKED. The upstream repository publishes its own agent
and reference records: ``report/data/agent_*.json``,
``report/data/single_color_001_kimi-k3.json`` and
``tasks/chemistry/color_001/solution/curated_0*.jsonl`` together give about a
hundred distinct recipe-to-Lab observations produced by this exact frozen
bundle. Every one of them is reproduced from the dump with the packaged checker
before anything is written; a single mismatch beyond ``LAB_TOLERANCE`` aborts.
Those rows are read out of the clone here and written nowhere, because the
recipe-to-Lab map *is* the answer key for the published targets.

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
UPSTREAM = "tasks/chemistry/color_001"
UPSTREAM_MULTI = "tasks/chemistry/color_4targets"
COMPONENTS = ("Red", "Green", "Blue", "water")
TARGET_COLUMNS = ("measured_L", "measured_a", "measured_b")
ROLE_LETTER = {"dev": "d", "validation": "f", "test": "t"}
INSTANCE_BASE = "aisle-color-"
#: Drawn targets per split. Published targets are added to dev on top.
DEFAULT_SIZES = {"dev": 4, "validation": 8, "test": 8}
#: Five times the success threshold: two targets closer than this would be one
#: colour measured twice rather than two instances.
DEFAULT_MIN_SEPARATION = 5.0
#: Give up rather than loop if the separation rule cannot be met.
MAX_DRAWS = 100000
#: Agreement required of the pure-Python traversal against published values.
LAB_TOLERANCE = 1e-9
DELTA_E_TOLERANCE = 1e-6


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def packaged_checker():
    spec = importlib.util.spec_from_file_location("aisle_openloop_checker",
                                                  PACKAGE / "checker" / "score.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dump_boosters(asset):
    """The three regressors as plain JSON, after checking the bundle's schema."""
    import joblib
    bundle = joblib.load(asset)
    if tuple(bundle["feature_columns"]) != COMPONENTS:
        raise SystemExit("bundle feature order is not " + ", ".join(COMPONENTS))
    if tuple(bundle["target_columns"]) != TARGET_COLUMNS:
        raise SystemExit("bundle target schema is not " + ", ".join(TARGET_COLUMNS))
    models = bundle["models"]
    if set(models) != set(TARGET_COLUMNS):
        raise SystemExit("bundle does not hold exactly three Lab regressors")
    boosters = {}
    for name in TARGET_COLUMNS:
        model = models[name]
        booster = getattr(model, "booster_", model)
        boosters[name] = booster.dump_model()
    return boosters


def canonical_digest(model):
    canonical = json.dumps({k: v for k, v in model.items() if k != "dump_sha256"},
                           sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_trees(path, asset_sha256):
    """A dump an earlier preparation wrote, checked to be of this asset and intact."""
    model = json.loads(Path(path).read_text(encoding="utf-8"))
    if model.get("asset_sha256") != asset_sha256:
        raise SystemExit("--trees was converted from another asset than the clone declares")
    if model.get("dump_sha256") != canonical_digest(model):
        raise SystemExit("--trees does not match its own recorded digest")
    return model


def published_observations(repo):
    """Recipe-to-Lab rows the upstream repository publishes, read and kept in memory.

    These are the answer key for the published targets, so they are never
    written out. Duplicate recipes across records must agree.
    """
    rows = {}

    def add(recipe, lab):
        key = tuple(int(recipe[name]) for name in COMPONENTS)
        lab = [float(value) for value in lab]
        if key in rows and max(abs(a - b) for a, b in zip(rows[key], lab)) > LAB_TOLERANCE:
            raise SystemExit("upstream records disagree about recipe " + repr(key))
        rows.setdefault(key, lab)

    report = repo / "report" / "data"
    for path in sorted(report.glob("agent_*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        for plate in record.get("plates") or ():
            for well in plate.get("wells") or ():
                if well.get("observed_lab") and well.get("delta_e_2000") is not None:
                    add(well["recipe"], well["observed_lab"])
    single = report / "single_color_001_kimi-k3.json"
    if single.is_file():
        record = json.loads(single.read_text(encoding="utf-8"))
        for event in record.get("events") or record.get("attempts") or ():
            if event.get("observed_lab") and event.get("delta_e_2000") is not None:
                add(event["recipe"], event["observed_lab"])
    for path in sorted((repo / UPSTREAM / "solution").glob("curated_0*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                event = json.loads(line)
                if event.get("status") == "accepted" and event.get("observed_lab"):
                    add(event["recipe"], event["observed_lab"])
    if len(rows) < 50:
        raise SystemExit("this clone publishes only %d observations; the conversion check needs the "
                         "report/ records as well as the curated witnesses" % len(rows))
    return [(dict(zip(COMPONENTS, key)), lab) for key, lab in sorted(rows.items())]


def verify(checker, model, repo, pairs):
    """Reproduce every published observation, or say exactly which one failed."""
    failures = []
    observations = published_observations(repo)
    for recipe, lab in observations:
        predicted = checker.predict_lab(model, recipe)
        error = max(abs(a - b) for a, b in zip(predicted, lab))
        if error > LAB_TOLERANCE:
            # The recipe is the answer key, so only the error is reported.
            failures.append({"kind": "lab", "error": error})
    for row in pairs["vectors"]:
        value = checker.ciede2000(row["lab"], row["target_lab"])
        error = abs(value - row["delta_e_2000"])
        if error > DELTA_E_TOLERANCE:
            failures.append({"kind": "delta_e", "error": error,
                             "published": row["delta_e_2000"], "computed": value})
    if failures:
        raise SystemExit("the dumped model does not reproduce published observations:\n"
                         + json.dumps(failures[:5], indent=1))
    return {"model_vectors": len(observations), "ciede2000_vectors": len(pairs["vectors"]),
            "lab_tolerance": LAB_TOLERANCE, "delta_e_tolerance": DELTA_E_TOLERANCE}


def uniform_recipe(rng, total):
    """A composition of ``total`` into the four components, uniform over all of them.

    Stars and bars: three bar positions among ``total + 3`` slots, chosen
    without replacement, give every nonnegative integer composition the same
    probability.
    """
    bars = sorted(rng.sample(range(1, total + 4), 3))
    edges = [0] + bars + [total + 4]
    return tuple(edges[i + 1] - edges[i] - 1 for i in range(4))


def draw_targets(checker, model, rng, count, total, kept_labs, min_separation, threshold):
    """``count`` simulator-reachable targets, each separated from every other.

    Returns rows of ``{"lab", "recipe", "simulated_lab", "witness_delta_e_2000"}``
    plus how many draws the rule spent and rejected.
    """
    kept, labs, draws = [], [list(lab) for lab in kept_labs], 0
    while len(kept) < count:
        draws += 1
        if draws > MAX_DRAWS:
            raise SystemExit("the separation rule admitted only %d targets in %d draws"
                             % (len(kept), MAX_DRAWS))
        recipe = uniform_recipe(rng, total)
        simulated = checker.predict_lab(model, dict(zip(COMPONENTS, recipe)))
        lab = [round(value, 2) for value in simulated]
        if not checker.valid_lab(lab):
            continue
        if any(checker.ciede2000(lab, other) < min_separation for other in labs):
            continue
        witness = checker.ciede2000(simulated, lab)
        if witness > threshold:
            raise SystemExit("rounding moved a drawn target past the threshold")
        labs.append(lab)
        kept.append({"lab": lab, "recipe": dict(zip(COMPONENTS, recipe)), "simulated_lab": simulated,
                     "witness_delta_e_2000": witness})
    return kept, {"draws": draws, "rejected": draws - count}


def deal(rng, rows, sizes):
    """Shuffle once, then hand out in split order."""
    rows = list(rows)
    rng.shuffle(rows)
    dealt, start = {}, 0
    for split in ("dev", "validation", "test"):
        dealt[split] = rows[start:start + sizes[split]]
        start += sizes[split]
    return dealt


def target_entry(target_id, lab, threshold):
    return {"id": target_id, "lab": list(lab), "colour_space": "CIELAB", "illuminant": "D65",
            "observer": "CIE 1931 2 degree", "success_threshold": threshold}


def build_instances(upstream_targets, dealt, threshold):
    """``{split: [(instance_id, target, origin, witness_or_None)]}``; ids say nothing of origin."""
    out = {}
    for split in ("dev", "validation", "test"):
        rows = [(target, "upstream_published", None) for target in upstream_targets] if split == "dev" else []
        rows += [(None, "simulator_drawn", row) for row in dealt[split]]
        entries = []
        for index, (target, origin, witness) in enumerate(rows, 1):
            name = INSTANCE_BASE + ROLE_LETTER[split] + "%02d" % index
            if target is None:
                target = target_entry(name, witness["lab"], threshold)
            entries.append((name, target, origin, witness))
        out[split] = entries
    return out


def write_source(out, *, instances, model, base_instance, checker_dir, selection):
    """Write instances, checker (with the dump), splits and the sealed witnesses."""
    splits, witnesses = {}, {}
    for split, entries in instances.items():
        splits[split] = []
        for name, target, origin, witness in entries:
            folder = out / "instances" / name
            folder.mkdir(parents=True)
            body = {**base_instance, "instance_id": name, "split_role": split, "target": target,
                    "target_origin": origin}
            (folder / "instance.json").write_text(json.dumps(body, indent=1, sort_keys=True) + "\n",
                                                  encoding="utf-8")
            splits[split].append(name)
            if witness is not None:
                witnesses[name] = {"split": split, "target_lab": witness["lab"], "recipe": witness["recipe"],
                                   "simulated_lab": witness["simulated_lab"],
                                   "witness_delta_e_2000": witness["witness_delta_e_2000"]}
    (out / "splits.json").write_text(json.dumps(splits, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    shutil.copytree(checker_dir, out / "checker", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (out / "checker" / "model_trees.json").write_text(json.dumps(model, indent=1, sort_keys=True) + "\n",
                                                       encoding="utf-8")
    sealed = out / "sealed"
    sealed.mkdir()
    (sealed / "witnesses.json").write_text(json.dumps(witnesses, indent=1, sort_keys=True) + "\n",
                                           encoding="utf-8")
    (sealed / "selection.json").write_text(json.dumps(selection, indent=1, sort_keys=True) + "\n",
                                           encoding="utf-8")
    return splits, witnesses


def audit_source(out, checker):
    """What a solver lease receives must hold neither the model nor any recipe."""
    for folder in sorted((out / "instances").iterdir()):
        names = sorted(item.name for item in folder.iterdir())
        if names != ["instance.json"]:
            raise SystemExit("instance %s carries more than its instance.json: %s" % (folder.name, names))
        text = (folder / "instance.json").read_text(encoding="utf-8")
        if re.search(r'"(recipe|Red|Green|Blue|water|boosters|tree_info)"\s*:', text):
            raise SystemExit("instance %s carries a recipe or a model" % folder.name)
    witnesses = json.loads((out / "sealed" / "witnesses.json").read_text(encoding="utf-8"))
    model = checker.load_model(str(out / "checker"))
    for name, row in witnesses.items():
        plan = out / "sealed" / ".witness_plan.json"
        plan.write_text(json.dumps([row["recipe"]]), encoding="utf-8")
        try:
            result = checker.score(str(out / "instances" / name), str(plan), model_dir=str(out / "checker"))
        finally:
            plan.unlink()
        if result.get("success") is not True:
            raise SystemExit("the witness of %s does not pass its own target" % name)
    return {"instances_checked": len(list((out / "instances").iterdir())), "witnesses_pass": len(witnesses),
            "model_tree_counts": {k: len(v["tree_info"]) for k, v in model["boosters"].items()}}


def parse_sizes(text):
    sizes = dict(DEFAULT_SIZES)
    if text:
        for part in text.split(","):
            split, _, value = part.partition("=")
            if split not in sizes or not value.isdigit() or int(value) < 1:
                raise SystemExit("--sizes takes dev=N,validation=N,test=N with N >= 1")
            sizes[split] = int(value)
    return sizes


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
    threshold = float(template["target"]["success_threshold"])
    total = int(template["budget"]["total_volume_ul"])
    rng = random.Random(selection["seed"] ^ PRACTICE_SALT)
    drawn, spent = draw_targets(checker, model, rng, count, total, existing_labs(out), selection["min_separation"],
                                threshold)
    names, witnesses = [], {}
    for index, row in enumerate(drawn, 1):
        name = INSTANCE_BASE + "p%02d" % index
        body = {**template, "instance_id": name, "split_role": "practice", "target_origin": "simulator_drawn",
                "target": target_entry(name, row["lab"], threshold)}
        folder = out / "instances" / name
        folder.mkdir(parents=True)
        (folder / "instance.json").write_text(json.dumps(body, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        names.append(name)
        witnesses[name] = {"split": "practice", "target_lab": row["lab"], "recipe": row["recipe"],
                           "simulated_lab": row["simulated_lab"], "witness_delta_e_2000": row["witness_delta_e_2000"]}
    seal_practice(out, splits, selection, names, witnesses, spent, count, "targets")
    return {"practice": names, "draws": spent, "audited": audit_source(out, checker)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, help="clone of MasterAI-EAM/ai-scientists-last-exam")
    parser.add_argument("--out", required=True, type=Path, help="new, empty source folder")
    parser.add_argument("--trees", type=Path, help="model_trees.json from an earlier preparation (no pickle load)")
    parser.add_argument("--seed", type=int, help="target-draw seed; default: a fresh secret one")
    parser.add_argument("--sizes", help="drawn targets per split, e.g. dev=4,validation=8,test=8")
    parser.add_argument("--min-separation", type=float, default=DEFAULT_MIN_SEPARATION,
                        help="minimum CIEDE2000 between any two targets")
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
    multi_input = json.loads((repo / UPSTREAM_MULTI / "input.json").read_text(encoding="utf-8"))
    rubric = json.loads((task / "tests/rubric.json").read_text(encoding="utf-8"))
    asset = task / "environment/assets/lightgbm_lab_model.joblib"
    asset_sha256 = sha256_file(asset)
    declared = upstream_input["sim"]["asset_sha256"]
    if asset_sha256 != declared or multi_input["sim"]["asset_sha256"] != declared:
        raise SystemExit("the clone's simulator asset is not the one both colour tasks declare")
    if multi_input["base_colors"] != upstream_input["base_colors"]:
        raise SystemExit("the two colour tasks publish different reagent tables")
    pairs = json.loads((PACKAGE / "fixtures/ciede2000_reference_pairs.json").read_text(encoding="utf-8"))
    checker = packaged_checker()

    if args.trees:
        model = load_trees(args.trees, asset_sha256)
    else:
        model = {"feature_columns": list(COMPONENTS), "target_columns": list(TARGET_COLUMNS),
                 "asset_sha256": asset_sha256, "boosters": dump_boosters(asset)}
        model["dump_sha256"] = canonical_digest(model)
    checked = verify(checker, model, repo, pairs)

    threshold = float(upstream_input["target"]["success_threshold"])
    published = {upstream_input["target"]["id"]: upstream_input["target"]}
    for target in multi_input["targets"]:
        if target["id"] in published and published[target["id"]]["lab"] != target["lab"]:
            raise SystemExit("upstream publishes two colours under " + target["id"])
        published.setdefault(target["id"], target)
    upstream_targets = [target_entry(t["id"], t["lab"], float(t["success_threshold"]))
                        for _, t in sorted(published.items())]

    seed = args.seed if args.seed is not None else secrets.randbits(63)
    rng = random.Random(seed)
    total = int(upstream_input["budget"]["total_volume_ul"])
    drawn, spent = draw_targets(checker, model, rng, sum(sizes.values()), total,
                                [t["lab"] for t in upstream_targets], args.min_separation, threshold)
    dealt = deal(rng, drawn, sizes)
    instances = build_instances(upstream_targets, dealt, threshold)
    selection = {"seed": seed, "rule": "uniform integer composition of %d uL into %s; simulator Lab rounded to 2 "
                 "decimals; kept if CIEDE2000 >= %g from every kept and every published target; shuffled with "
                 "the same generator and dealt dev, validation, test" % (total, "/".join(COMPONENTS),
                                                                          args.min_separation),
                 "sizes": sizes, "min_separation": args.min_separation, **spent,
                 "published_targets_in_dev": [t["id"] for t in upstream_targets]}
    base_instance = {
        "task_id": "color_openloop_multitarget",
        "upstream": {"repository": "https://github.com/MasterAI-EAM/ai-scientists-last-exam",
                     "task_path": UPSTREAM, "task_version": upstream_input["version"],
                     "status": upstream_input["status"], "license": "Apache-2.0"},
        "protocol": "open_loop",
        "components": list(COMPONENTS),
        "budget": upstream_input["budget"],
        "base_colors": upstream_input["base_colors"],
        "sim": {**upstream_input["sim"], "dump_sha256": model["dump_sha256"]},
        "upstream_rubric": rubric,
    }
    splits, witnesses = write_source(out, instances=instances, model=model, base_instance=base_instance,
                                     checker_dir=PACKAGE / "checker", selection=selection)
    audited = audit_source(out, checker)
    (out / "SOURCE.md").write_text(
        "# AISLE colour matching, open loop, multi-target source\n\n"
        "Built by prepare_source.py from a clone of MasterAI-EAM/ai-scientists-last-exam\n"
        "(Apache-2.0). The simulator is the frozen PSI-Bench LightGBM RGBW-to-Lab bundle\n"
        "sha256:" + asset_sha256 + ", as a plain JSON tree dump (dump sha256:" + model["dump_sha256"] + ")\n"
        "in checker/model_trees.json. The dump reproduced " + str(checked["model_vectors"]) + " published\n"
        "recipe-to-Lab observations to " + repr(LAB_TOLERANCE) + " and " + str(checked["ciede2000_vectors"])
        + " published colour differences to " + repr(DELTA_E_TOLERANCE) + ".\n\n"
        "Splits hold disjoint target colours: " + ", ".join("%s %d" % (k, len(v)) for k, v in splits.items())
        + ". The published\nupstream targets (" + ", ".join(t["id"] for t in upstream_targets) + ") are in dev"
        " only; every other target is a\nsimulator colour drawn by the rule and secret seed in"
        " sealed/selection.json, with the\nrecipe that reaches it in sealed/witnesses.json. Nothing in sealed/ is"
        " read, staged or\nfrozen by the plugin. See development_records/07_MULTITARGET.md.\n\n"
        "The solver lease receives an instance directory, which holds only instance.json; the\n"
        "model is in the checker directory, which only the checker lease receives.\n",
        encoding="utf-8")
    print(json.dumps({"asset_sha256": asset_sha256, "dump_sha256": model["dump_sha256"],
                      "verified": checked, "audited": audited,
                      "splits": {k: len(v) for k, v in splits.items()}, "draws": spent,
                      "next": ["python -m multivac_rsi_evals_solvers.solver_checker references "
                               "--config examples/run_configs/aisle_color_001_openloop_configured.json "
                               "--source " + str(out) + " --solver " + str(PACKAGE / "baseline")
                               + " --work <empty dir>",
                               "python -m multivac_rsi_evals_solvers.solver_checker finalize "
                               + str(out) + " --references <the output above>"]}, indent=1))


if __name__ == "__main__":
    main()
