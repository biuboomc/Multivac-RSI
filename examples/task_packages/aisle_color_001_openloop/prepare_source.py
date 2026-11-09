"""Build the solver-checker source of this task from a clone of AISLE.

Nothing is downloaded here. Clone
https://github.com/MasterAI-EAM/ai-scientists-last-exam (Apache-2.0) first,
then run with ``joblib``, ``scikit-learn`` and ``lightgbm`` importable:

    python3 prepare_source.py --repo <clone> \
        --out $RSI_ROOT/source/sources/aisle_color_001_openloop

Reference objectives come afterwards from
``python -m rsiplat.task_evaluations.solver_checker references`` with
``baseline/``, and ``finalize`` then pins the source, exactly as for the other
solver-checker tasks.

WHAT THIS EXECUTES. ``joblib.load`` unpickles the upstream bundle, which runs
code from the clone. Run this only on a machine where that is acceptable, and
only on a clone whose commit you checked. Everything after the load is ours.

WHAT IT CONVERTS AND WHY. The upstream simulator is
``tasks/chemistry/color_001/environment/assets/lightgbm_lab_model.joblib``: a
dict with ``feature_columns`` (Red, Green, Blue, water), ``target_columns``
(measured_L, measured_a, measured_b) and ``models``, three LightGBM regressors.
Upstream predicts with ``model.booster_.predict(features)``. Loading that
bundle inside an evaluator needs joblib, scikit-learn and lightgbm at
compatible versions, and a pickle is not a thing to hand a scoring lease, so
each booster is dumped once here with ``Booster.dump_model()`` into plain JSON
and the checker walks the trees with the standard library alone.

HOW THE CONVERSION IS CHECKED. The upstream repository publishes its own agent
and reference records: ``report/data/agent_*.json``,
``report/data/single_color_001_kimi-k3.json`` and
``tasks/chemistry/color_001/solution/curated_0*.jsonl`` together give about a
hundred distinct recipe-to-Lab observations produced by this exact frozen
bundle. Every one of them is reproduced from the dump with the packaged checker
before anything is written; a single mismatch beyond ``LAB_TOLERANCE`` aborts,
so a dump this module cannot read exactly never reaches a source tree.

Those recipe-to-Lab rows are read out of the clone here and written nowhere,
because the recipe-to-Lab map *is* this task's answer key. What the package
commits instead is ``fixtures/ciede2000_reference_pairs.json``: the same records
with every recipe removed, which still pins the colour-difference formula
against upstream's colour-science output and discloses nothing.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

PACKAGE = Path(__file__).resolve().parent
UPSTREAM = "tasks/chemistry/color_001"
COMPONENTS = ("Red", "Green", "Blue", "water")
TARGET_COLUMNS = ("measured_L", "measured_a", "measured_b")
#: One scientific instance, so the three splits are the same target under three
#: ids. See development_records/02_SPLITS.md: this is not a generalisation
#: split, and the package says so wherever the number is reported.
SUFFIX = {"dev": "-d", "validation": "-f", "test": "-t"}
INSTANCE_BASE = "aisle-color-001"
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


def published_observations(repo):
    """Recipe-to-Lab rows the upstream repository publishes, read and kept in memory.

    These are the answer key, so they are never written out. Duplicate recipes
    across records must agree: that they do is itself evidence that the frozen
    bundle is deterministic and shared by the two colour tasks.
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


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", required=True, type=Path, help="clone of MasterAI-EAM/ai-scientists-last-exam")
    parser.add_argument("--out", required=True, type=Path, help="new, empty source folder")
    args = parser.parse_args()
    repo, out = args.repo.resolve(), args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit("--out must be a new or empty folder")
    task = repo / UPSTREAM
    upstream_input = json.loads((task / "input.json").read_text(encoding="utf-8"))
    rubric = json.loads((task / "tests/rubric.json").read_text(encoding="utf-8"))
    asset = task / "environment/assets/lightgbm_lab_model.joblib"
    asset_sha256 = sha256_file(asset)
    declared = upstream_input["sim"]["asset_sha256"]
    if asset_sha256 != declared:
        raise SystemExit("the clone's simulator asset is not the one input.json declares: "
                         + asset_sha256 + " != " + declared)
    pairs = json.loads((PACKAGE / "fixtures/ciede2000_reference_pairs.json").read_text(encoding="utf-8"))

    boosters = dump_boosters(asset)
    model = {"feature_columns": list(COMPONENTS), "target_columns": list(TARGET_COLUMNS),
             "asset_sha256": asset_sha256, "boosters": boosters}
    # The dump's own digest, over its canonical form, so the checker can report
    # which conversion it scored with.
    canonical = json.dumps({k: v for k, v in model.items() if k != "dump_sha256"},
                           sort_keys=True, separators=(",", ":"), allow_nan=False)
    model["dump_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    checked = verify(packaged_checker(), model, repo, pairs)

    instance = {
        "task_id": "color_001",
        "upstream": {"repository": "https://github.com/MasterAI-EAM/ai-scientists-last-exam",
                     "task_path": UPSTREAM, "task_version": upstream_input["version"],
                     "status": upstream_input["status"], "license": "Apache-2.0"},
        "protocol": "open_loop",
        "components": list(COMPONENTS),
        "target": upstream_input["target"],
        "budget": upstream_input["budget"],
        "base_colors": upstream_input["base_colors"],
        "sim": {**upstream_input["sim"], "dump_sha256": model["dump_sha256"]},
        "upstream_rubric": rubric,
    }

    splits = {}
    for split, suffix in SUFFIX.items():
        name = INSTANCE_BASE + suffix
        folder = out / "instances" / name
        folder.mkdir(parents=True)
        (folder / "instance.json").write_text(
            json.dumps({**instance, "instance_id": name, "split_role": split}, indent=1,
                       sort_keys=True) + "\n", encoding="utf-8")
        (folder / "model_trees.json").write_text(
            json.dumps(model, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        splits[split] = [name]
    (out / "splits.json").write_text(json.dumps(splits, indent=2, sort_keys=True) + "\n",
                                     encoding="utf-8")
    shutil.copytree(PACKAGE / "checker", out / "checker",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (out / "SOURCE.md").write_text(
        "# AISLE color_001 open-loop source\n\n"
        "Built by prepare_source.py from a clone of MasterAI-EAM/ai-scientists-last-exam\n"
        "(Apache-2.0). The simulator is the frozen PSI-Bench LightGBM RGBW-to-Lab bundle\n"
        "sha256:" + asset_sha256 + ", converted here from joblib to a plain JSON tree dump\n"
        "(dump sha256:" + model["dump_sha256"] + ") so the checker needs only the standard\n"
        "library. The conversion reproduced " + str(checked["model_vectors"]) + " published\n"
        "recipe-to-Lab observations to " + repr(LAB_TOLERANCE) + " and "
        + str(checked["ciede2000_vectors"]) + " published colour differences to "
        + repr(DELTA_E_TOLERANCE) + ".\n\n"
        "The three splits are the same single target (" + str(instance["target"]["id"]) + ") under\n"
        "three instance ids. Upstream declares no splits and ships one target for this task, so\n"
        "the held-out number answers 'did this plan reach the threshold', never 'does this method\n"
        "generalise'. See development_records/02_SPLITS.md.\n\n"
        "The solver never receives model_trees.json: the run configuration sets\n"
        "agent_split to null, so nothing is staged and the twelve-experiment budget is\n"
        "enforced by the checker holding the only copy of the simulator.\n",
        encoding="utf-8")
    print(json.dumps({"asset_sha256": asset_sha256, "dump_sha256": model["dump_sha256"],
                      "verified": checked, "splits": {k: len(v) for k, v in splits.items()},
                      "next": ["python -m rsiplat.task_evaluations.solver_checker references "
                               "--config examples/run_configs/aisle_color_001_openloop_configured.json "
                               "--source " + str(out) + " --solver " + str(PACKAGE / "baseline")
                               + " --work <empty dir>",
                               "python -m rsiplat.task_evaluations.solver_checker finalize "
                               + str(out) + " --references <the output above>"]}, indent=1))


if __name__ == "__main__":
    main()
