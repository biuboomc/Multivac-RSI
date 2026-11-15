"""The AISLE color_4targets open-loop package: plate validation and grading as upstream's service and
verifier do them, the reference solver, source preparation and the run configuration.

Models are LightGBM-dump-shaped and built here, so the right answer is arithmetic. No recipe-to-colour
row from upstream appears in this file.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "examples/task_packages/aisle_color_4targets_openloop"
COLOUR = ROOT / "examples/task_packages/aisle_color_001_openloop"
CONFIG = ROOT / "examples/run_configs/aisle_color_4targets_openloop_configured.json"
COMPONENTS = ("Red", "Green", "Blue", "water")
TARGET_COLUMNS = ("measured_L", "measured_a", "measured_b")
TARGETS = [[72.41, -71.63, 32.26], [70.67, -48.25, 20.2], [66.61, -15.79, -12.81], [64.69, -30.37, 8.42]]


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def checker():
    return _module(PACKAGE / "checker/score.py", "aisle_4t_checker_test")


def _leaf(value):
    return {"leaf_index": 0, "leaf_value": value, "leaf_count": 1}


def _split(feature, threshold, left, right):
    return {"split_index": 0, "split_feature": feature, "threshold": threshold, "decision_type": "<=",
            "default_left": True, "missing_type": "None", "internal_value": 0.0, "internal_count": 2,
            "left_child": left, "right_child": right}


def _booster(tree):
    return {"name": "tree", "version": "v4", "num_class": 1, "num_tree_per_iteration": 1, "label_index": 0,
            "max_feature_idx": 3, "objective": "regression", "average_output": False,
            "feature_names": list(COMPONENTS), "tree_info": [{"num_leaves": 2, "num_cat": 0, "shrinkage": 1,
                                                              "tree_structure": tree}]}


def _model(steps):
    """Lab is ``steps[k]`` for Red in [10k, 10k + 10): a lookup table on the Red volume."""
    def build(axis, lo, hi):
        if hi - lo == 1:
            return _leaf(steps[lo][axis])
        mid = (lo + hi) // 2
        return _split(0, 10 * mid - 0.5, build(axis, lo, mid), build(axis, mid, hi))
    return {"feature_columns": list(COMPONENTS), "target_columns": list(TARGET_COLUMNS), "asset_sha256": "0" * 64,
            "dump_sha256": "1" * 64,
            "boosters": {name: _booster(build(axis, 0, len(steps))) for axis, name in enumerate(TARGET_COLUMNS)}}


#: Red 0-9 -> far from everything; Red 10-19 -> target 1 exactly; 20-29 -> target 2; ...
STEPS = [[95.0, 0.0, 0.0]] + [list(t) for t in TARGETS] + [[50.0, 10.0, 10.0]] * 16


def _instance(tmp_path, model=None, targets=TARGETS):
    folder = tmp_path / "instance"
    folder.mkdir()
    (folder / "instance.json").write_text(json.dumps({
        "instance_id": "aisle-4t-x", "wells": 4, "success_threshold": 1.0,
        "targets": [{"id": "w%d" % i, "lab": lab, "success_threshold": 1.0} for i, lab in enumerate(targets, 1)],
        "budget": {"max_attempts": 20, "total_volume_ul": 200},
        "base_colors": [{"name": "Red", "lab": [67.04, 69.02, 46.97]}, {"name": "Green", "lab": [72.12, -83.52, 60.23]},
                        {"name": "Blue", "lab": [69.63, -31.35, -35.78]}]}))
    (tmp_path / "checker").mkdir(exist_ok=True)
    (tmp_path / "checker/model_trees.json").write_text(json.dumps(model or _model(STEPS)))
    return folder


def _score(checker, folder, plan, tmp_path):
    path = tmp_path / "plan.json"
    path.write_text(plan if isinstance(plan, str) else json.dumps(plan))
    return checker.score(str(folder), str(path), model_dir=str(folder.parent / "checker"))


def _r(red):
    return {"Red": red, "Green": 0, "Blue": 0, "water": 200 - red}


FAR = [_r(0)] * 4
HIT = [_r(10), _r(20), _r(30), _r(40)]


def test_the_two_colour_differences_agree_with_the_colour_package_and_published_pairs(checker):
    designer = _module(PACKAGE / "baseline/design.py", "aisle_4t_design_test")
    colour = _module(COLOUR / "checker/score.py", "aisle_colour_checker_for_4t")
    for row in json.loads((COLOUR / "fixtures/ciede2000_reference_pairs.json").read_text())["vectors"]:
        value = checker.ciede2000(row["lab"], row["target_lab"])
        assert value == pytest.approx(row["delta_e_2000"], abs=1e-6)
        assert value == designer.ciede2000(row["lab"], row["target_lab"]) == colour.ciede2000(row["lab"], row["target_lab"])


def test_hitting_every_target_on_the_first_plate_earns_the_whole_reward(checker, tmp_path):
    result = _score(checker, _instance(tmp_path), [HIT], tmp_path)
    assert result["feasible"] is True and result["objective"] == pytest.approx(0.0, abs=1e-12)
    assert result["targets_solved"] == 4 and result["upstream_reward"] == 1.0


def test_an_invalid_recipe_rejects_the_whole_plate_and_it_still_costs_one(checker, tmp_path):
    bad = [_r(10), _r(20), {**_r(30), "water": 169}, _r(40)]
    result = _score(checker, _instance(tmp_path), [bad, FAR, HIT], tmp_path)
    assert result["rejected_plates"] == 1 and result["accepted_plates"] == 2 and result["attempts_used"] == 3
    for row in result["per_target"].values():
        # t counts accepted plates only: success on the second accepted plate.
        assert row["convergence_iteration"] == 2 and row["reward"] == pytest.approx((80 + 20 * 19 / 20) / 100)
        assert row["best_attempt_id"] == 3


@pytest.mark.parametrize("plate", [
    HIT[:3], HIT + [_r(0)], {"recipes": HIT, "note": "x"}, {"recipes": HIT, "reasoning": 5},
    {"recipes": HIT, "reasoning": "x" * 4001}, [_r(10), _r(20), _r(30), {**_r(40), "Red": 40.0}],
    [_r(10), _r(20), _r(30), {**_r(40), "Red": True}], [_r(10), _r(20), _r(30), {"Red": 201, "Green": 0, "Blue": 0, "water": -1}],
])
def test_every_way_upstream_rejects_a_plate_is_rejected(checker, tmp_path, plate):
    result = _score(checker, _instance(tmp_path), [plate], tmp_path)
    assert result["feasible"] is False and result["reason"] == "no_accepted_plate" and result["rejected_plates"] == 1


def test_a_target_never_reached_scores_zero_reward_but_its_distance_in_the_objective(checker, tmp_path):
    plate = [_r(10), _r(0), _r(0), _r(0)]
    result = _score(checker, _instance(tmp_path), [plate], tmp_path)
    assert result["targets_solved"] == 1 and result["upstream_reward"] == pytest.approx(0.25)
    far = [checker.ciede2000([95.0, 0.0, 0.0], lab) for lab in TARGETS[1:]]
    assert result["objective"] == pytest.approx(sum(far) / 4)


def test_a_twenty_first_plate_fails_the_whole_plan_and_twenty_are_allowed(checker, tmp_path):
    assert _score(checker, _instance(tmp_path), [FAR] * 21, tmp_path)["reason"].startswith("plan:")
    (tmp_path / "b").mkdir()
    assert _score(checker, _instance(tmp_path / "b"), [FAR] * 19 + [HIT], tmp_path)["targets_solved"] == 4


@pytest.mark.parametrize("plan", [[], "not json", {"experiments": [HIT]}])
def test_a_plan_without_an_accepted_plate_is_infeasible(checker, tmp_path, plan):
    result = _score(checker, _instance(tmp_path), plan, tmp_path)
    assert result["feasible"] is False and result["objective"] is None


def test_the_object_form_with_reasoning_is_accepted(checker, tmp_path):
    result = _score(checker, _instance(tmp_path), {"plates": [{"recipes": HIT, "reasoning": "why"}]}, tmp_path)
    assert result["targets_solved"] == 4


def test_the_reference_writes_twenty_valid_plates(checker, tmp_path):
    folder = _instance(tmp_path)
    out = tmp_path / "plan.json"
    subprocess.run(["sh", str(PACKAGE / "baseline/run.sh"), str(folder), str(out), "60"], check=True)
    plates = json.loads(out.read_text())["plates"]
    assert len(plates) == 20 and all(checker.plate_error(p, 4, 200) is None for p in plates)
    assert _score(checker, folder, json.loads(out.read_text()), tmp_path)["accepted_plates"] == 20


# -- source preparation ----------------------------------------------------------------

def _clone(tmp_path, checker, model):
    import hashlib
    root = tmp_path / "clone"
    task = root / "tasks/chemistry/color_4targets"
    for sub in ("tests", "environment/assets", "solution"):
        (task / sub).mkdir(parents=True)
    asset = task / "environment/assets/lightgbm_lab_model.joblib"
    asset.write_bytes(b"not a pickle; never loaded with --trees")
    digest = hashlib.sha256(asset.read_bytes()).hexdigest()
    targets = [{"id": "test_%d" % i, "lab": lab, "success_threshold": 1.0} for i, lab in enumerate(TARGETS)]
    upstream_input = {"task_id": "color_4targets", "version": "1.0.0", "targets": targets,
                      "budget": {"max_attempts": 20, "total_volume_ul": 200},
                      "sim": {"asset_sha256": digest}, "status": "development_sample",
                      "base_colors": [{"name": "Red", "lab": [67.04, 69.02, 46.97]}]}
    for rel in ("input.json", "tests/input.json", "environment/input.json"):
        (task / rel).write_text(json.dumps(upstream_input))
    (task / "tests/rubric.json").write_text(json.dumps({
        "success_threshold": 1.0, "selection": "best_accepted_experiment_per_target",
        "reward": "mean_over_targets_of_gated_weighted_average",
        "weights": {"target_attainment": 80, "convergence_efficiency": 20}}))
    (task / "solution/reference_plates.json").write_text(json.dumps([HIT]))
    (task / "solution/solution_explanation.md").write_text("replays it (oracle 1.0).\n")
    # Fifty-odd published observations and one agent run, all produced by the model built here.
    plates = [[_r(red), _r(red + 1), _r(red + 2), _r(red + 3)] for red in range(0, 200, 13)] + [HIT]
    wells = [{"recipe": recipe, "observed_lab": checker.predict_lab(model, recipe), "delta_e_2000": 0.0}
             for plate in plates for recipe in plate]
    graded = checker.grade([{"id": t["id"], "lab": t["lab"]} for t in targets], plates, model, 20, 200, 1.0)
    record = {"trial": "synthetic", "plates": [{"submitted": plate, "wells": wells[4 * i:4 * i + 4]}
                                               for i, plate in enumerate(plates)],
              "diagnostics": {"reward": graded["reward"], "targets_solved": graded["targets_solved"],
                              "accepted_plates": graded["accepted_plates"],
                              "rejected_plates": graded["rejected_plates"], "per_target": graded["per_target"]}}
    (root / "report/data").mkdir(parents=True)
    (root / "report/data/agent_synthetic.json").write_text(json.dumps(record))
    (root / "tasks/chemistry/color_001/solution").mkdir(parents=True)
    model = {**model, "asset_sha256": digest}
    return root, model


def _prepare(tmp_path, clone, model, out, *extra):
    prep = _module(PACKAGE / "prepare_source.py", "aisle_4t_prepare_test")
    model = dict(model)
    model["dump_sha256"] = prep.canonical_digest(model)
    trees = tmp_path / "trees.json"
    trees.write_text(json.dumps(model))
    return subprocess.run([sys.executable, "-I", str(PACKAGE / "prepare_source.py"), "--repo", str(clone),
                           "--trees", str(trees), "--out", str(out), "--sizes", "dev=1,validation=1,test=1",
                           "--min-separation", "2.0", *extra], capture_output=True, text=True)


def _steps_model():
    steps = [[30.0 + 3.0 * k, (-1) ** k * 2.0 * k, 5.0 - k] for k in range(21)]
    steps[1:5] = [list(t) for t in TARGETS]
    return _model(steps)


def test_preparation_replays_the_published_run_and_writes_layouts_without_recipes(checker, tmp_path):
    clone, model = _clone(tmp_path, checker, _steps_model())
    out = tmp_path / "source"
    done = _prepare(tmp_path, clone, model, out, "--seed", "3")
    assert done.returncode == 0, done.stderr
    report = json.loads(done.stdout)
    assert report["verified"]["reference_plates_reward"] == 1.0 and len(report["verified"]["replayed_runs"]) == 1
    splits = json.loads((out / "splits.json").read_text())
    assert [len(splits[s]) for s in ("dev", "validation", "test")] == [2, 1, 1]
    published = json.loads((out / "instances" / splits["dev"][0] / "instance.json").read_text())
    assert [t["id"] for t in published["targets"]] == ["test_0", "test_1", "test_2", "test_3"]
    for names in splits.values():
        for name in names:
            folder = out / "instances" / name
            assert sorted(p.name for p in folder.iterdir()) == ["instance.json"]
            assert len(json.loads((folder / "instance.json").read_text())["targets"]) == 4


def test_a_run_whose_recorded_reward_the_grading_does_not_reproduce_stops_preparation(checker, tmp_path):
    clone, model = _clone(tmp_path, checker, _steps_model())
    path = clone / "report/data/agent_synthetic.json"
    record = json.loads(path.read_text())
    record["diagnostics"]["reward"] += 0.01
    path.write_text(json.dumps(record))
    done = _prepare(tmp_path, clone, model, tmp_path / "source")
    assert done.returncode != 0 and "does not reproduce" in done.stderr


def test_the_run_configuration_stages_nothing_and_pins_its_source():
    options = json.loads(CONFIG.read_text())["task_setup"]["options"]
    evaluation = options["evaluation"]["options"]
    assert evaluation["agent_split"] is None and evaluation["metric"]["id"] == "mean_best_delta_e_2000"
    assert evaluation["metric"]["objective"] == "minimize" and evaluation["metric"]["score"] == "objective"
    assert evaluation["reference_id"] in options["references"]
    pin = options["sources"]["data"]["files"]["SHA256SUMS"]
    assert len(pin) == 64 and all(c in "0123456789abcdef" for c in pin)
