"""The AISLE color_001 open-loop checker, and the contracts its run configuration must keep.

Three things are worth testing before a run exists.

The colour difference, because the whole task is one number and that number is a CIEDE2000.
``examples/task_packages/aisle_color_001_openloop/fixtures/ciede2000_reference_pairs.json`` holds 84
pairs taken from AISLE's own published records, where each value was produced upstream by
``colour.delta_E(..., method="CIE 2000")`` from ``colour-science==0.4.7``. Agreeing with those to 1e-6
-- upstream's own audit tolerance -- is the only external check this package can make without running
upstream code.

The budget and the rubric, because an open-loop plan is scored entirely by how its twelve entries are
validated and ordered, and because the arithmetic has to come out the same as upstream's. The reward
and first-success index the checker computes for a two-experiment plan are checked against the numbers
upstream recorded in ``tasks/chemistry/color_001/solution/check.json`` for its own curated witness.

The LightGBM traversal, because it is the one piece this package reimplements and the one piece that
has never been run against the real bundle (see the package's ``development_records/05_UNVERIFIED.md``).
It is exercised on dumps built here, where the right answer is arithmetic, and on malformed dumps it
must refuse rather than guess.

No recipe-to-colour row from upstream appears in this file. That map is the task's answer key, and
``test_the_package_commits_no_recipe_to_colour_map`` is here to keep it out of the package too.
"""

from __future__ import annotations

import importlib.util
import json
import re
import math
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "examples/task_packages/aisle_color_001_openloop"
CONFIG = ROOT / "examples/run_configs/aisle_color_001_openloop_configured.json"
COMPONENTS = ("Red", "Green", "Blue", "water")
TARGET_COLUMNS = ("measured_L", "measured_a", "measured_b")
#: AISLE color_001's target, from upstream input.json. Public in instruction.md.
TARGET = [72.41, -71.63, 32.26]


def _module(relative: str, name: str):
    spec = importlib.util.spec_from_file_location(name, PACKAGE / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def checker():
    return _module("checker/score.py", "aisle_openloop_checker")


@pytest.fixture(scope="module")
def designer():
    return _module("baseline/design.py", "aisle_openloop_designer")


@pytest.fixture(scope="module")
def pairs() -> list[dict]:
    data = json.loads((PACKAGE / "fixtures/ciede2000_reference_pairs.json").read_text(encoding="utf-8"))
    return data["vectors"]


def _leaf(value):
    return {"leaf_index": 0, "leaf_value": value, "leaf_count": 1}


def _split(feature, threshold, left, right):
    return {"split_index": 0, "split_feature": feature, "threshold": threshold,
            "decision_type": "<=", "default_left": True, "missing_type": "None",
            "internal_value": 0.0, "internal_count": 2, "left_child": left, "right_child": right}


def _booster(trees, **overrides):
    """A dump_model()-shaped booster over the four volume features."""
    return {"name": "tree", "version": "v4", "num_class": 1, "num_tree_per_iteration": 1,
            "label_index": 0, "max_feature_idx": 3, "objective": "regression",
            "average_output": False, "feature_names": list(COMPONENTS),
            "tree_info": [{"num_leaves": 2, "num_cat": 0, "shrinkage": 1, "tree_structure": tree}
                          for tree in trees],
            **overrides}


def _model(labs_by_branch, feature=1, threshold=120.0):
    """A model returning ``labs_by_branch[0]`` when feature <= threshold, else [1]."""
    low, high = labs_by_branch
    return {"feature_columns": list(COMPONENTS), "target_columns": list(TARGET_COLUMNS),
            "asset_sha256": "0" * 64, "dump_sha256": "1" * 64,
            "boosters": {name: _booster([_split(feature, threshold, _leaf(low[axis]), _leaf(high[axis]))])
                         for axis, name in enumerate(TARGET_COLUMNS)}}


def _instance(tmp_path: Path, model: dict, *, max_attempts=12, total_volume=200) -> Path:
    folder = tmp_path / "instance"
    folder.mkdir()
    (folder / "instance.json").write_text(json.dumps({
        "task_id": "color_001", "instance_id": "aisle-color-001-d", "split_role": "dev",
        "protocol": "open_loop", "components": list(COMPONENTS),
        "target": {"id": "test_74", "lab": TARGET, "success_threshold": 1.0},
        "budget": {"max_attempts": max_attempts, "total_volume_ul": total_volume},
        "base_colors": [{"name": "Red", "lab": [67.04, 69.02, 46.97]},
                        {"name": "Green", "lab": [72.12, -83.52, 60.23]},
                        {"name": "Blue", "lab": [69.63, -31.35, -35.78]}],
        "sim": {"asset_sha256": "0" * 64, "dump_sha256": "1" * 64},
    }), encoding="utf-8")
    # The model sits with the checker, never in the instance: the backend copies the
    # whole instance directory into the solver's lease.
    model_dir = tmp_path / "checker"
    model_dir.mkdir(exist_ok=True)
    (model_dir / "model_trees.json").write_text(json.dumps(model), encoding="utf-8")
    return folder


def _score(checker, folder: Path, plan: Path) -> dict:
    return checker.score(str(folder), str(plan), model_dir=str(folder.parent / "checker"))


def _plan(tmp_path: Path, recipes, name="plan.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps({"experiments": [{"recipe": r, "reasoning": "test"} for r in recipes]}),
                    encoding="utf-8")
    return path


def _recipe(red, green, blue, water):
    return dict(zip(COMPONENTS, (red, green, blue, water)))


# --------------------------------------------------------------------------------------
# the colour difference
# --------------------------------------------------------------------------------------

def test_ciede2000_matches_every_published_reference_pair(checker, pairs):
    """Upstream's audit tolerance is 1e-6; this agrees far inside it.

    The pairs span all four PSI-Bench colour targets and distances from 0.2357 to 78.4422, so a
    formula that is right near the optimum but wrong in the far field does not pass.
    """
    assert len(pairs) >= 80, "the reference fixture lost rows"
    worst = max((abs(checker.ciede2000(row["lab"], row["target_lab"]) - row["delta_e_2000"]), i)
                for i, row in enumerate(pairs))
    assert worst[0] < 1e-6, f"pair {worst[1]} disagrees by {worst[0]}"
    # The disagreement measured when this package was written was 1.4e-14; a regression that
    # pushed it to 1e-7 would still pass the line above and would still be a regression.
    assert worst[0] < 1e-9, f"accuracy regressed: worst disagreement {worst[0]}"


def test_the_two_copies_of_the_colour_difference_agree(checker, designer, pairs):
    """The baseline ships its own copy because its lease has no checker to import.

    That is the drift this asserts against: a fix applied to one copy and not the other would
    make the reference solver optimise a different quantity from the one it is scored on.
    """
    for row in pairs:
        one = checker.ciede2000(row["lab"], row["target_lab"])
        two = designer.ciede2000(row["lab"], row["target_lab"])
        assert one == two, (row["lab"], row["target_lab"], one, two)


def test_the_colour_difference_of_a_colour_with_itself_is_zero(checker, pairs):
    for row in pairs:
        assert checker.ciede2000(row["lab"], row["lab"]) == 0.0


# --------------------------------------------------------------------------------------
# the LightGBM traversal
# --------------------------------------------------------------------------------------

def test_a_prediction_is_the_sum_of_its_trees_leaf_values(checker):
    """Shrinkage is already folded into a dump's leaf values, so nothing rescales them."""
    booster = _booster([_split(1, 100.0, _leaf(2.5), _leaf(-1.0)),
                        _split(0, 10.0, _leaf(0.25), _leaf(10.0))])
    assert checker.predict_one(booster, [0.0, 50.0, 0.0, 150.0]) == pytest.approx(2.75)
    assert checker.predict_one(booster, [50.0, 150.0, 0.0, 0.0]) == pytest.approx(9.0)


def test_a_split_sends_a_value_equal_to_its_threshold_left(checker):
    """LightGBM's numerical decision is ``value <= threshold``, not ``<``."""
    booster = _booster([_split(1, 120.0, _leaf(1.0), _leaf(2.0))])
    assert checker.predict_one(booster, [0.0, 120.0, 0.0, 80.0]) == 1.0
    assert checker.predict_one(booster, [0.0, 121.0, 0.0, 79.0]) == 2.0


def test_a_single_leaf_tree_is_a_constant(checker):
    assert checker.predict_one(_booster([_leaf(7.5)]), [1.0, 2.0, 3.0, 4.0]) == 7.5


def test_the_features_are_read_in_the_bundles_own_order(checker):
    """Red, Green, Blue, water. A permutation here would silently rescore everything."""
    model = _model(([10.0, 0.0, 0.0], [20.0, 0.0, 0.0]), feature=2, threshold=50.0)
    assert checker.predict_lab(model, _recipe(0, 0, 10, 190))[0] == 10.0
    assert checker.predict_lab(model, _recipe(0, 0, 60, 140))[0] == 20.0
    # Blue is feature 2; putting the same volume in Green must not move it.
    assert checker.predict_lab(model, _recipe(0, 60, 10, 130))[0] == 10.0


@pytest.mark.parametrize("overrides, note", [
    ({"num_class": 3}, "multiclass dumps interleave trees"),
    ({"num_tree_per_iteration": 2}, "more than one tree per iteration interleaves too"),
    ({"average_output": True}, "random-forest boosting averages instead of summing"),
    ({"objective": "binary sigmoid:1"}, "a link function would have to be applied"),
])
def test_a_booster_this_traversal_cannot_read_is_refused(checker, overrides, note):
    booster = _booster([_leaf(1.0)], **overrides)
    with pytest.raises(ValueError):
        checker.predict_one(booster, [0.0, 0.0, 0.0, 200.0])


def test_a_categorical_split_is_refused(checker):
    booster = _booster([_split(1, 120.0, _leaf(1.0), _leaf(2.0))])
    booster["tree_info"][0]["num_cat"] = 1
    with pytest.raises(ValueError):
        checker.predict_one(booster, [0.0, 0.0, 0.0, 200.0])


def test_an_unknown_decision_type_is_refused(checker):
    tree = _split(1, 120.0, _leaf(1.0), _leaf(2.0))
    tree["decision_type"] = "=="
    with pytest.raises(ValueError):
        checker.predict_one(_booster([tree]), [0.0, 0.0, 0.0, 200.0])


def test_a_model_whose_schema_is_not_the_bundles_is_refused(checker, tmp_path):
    model = _model(([50.0, 0.0, 0.0], [60.0, 0.0, 0.0]))
    model["feature_columns"] = ["Green", "Red", "Blue", "water"]
    folder = _instance(tmp_path, model)
    with pytest.raises(ValueError):
        checker.load_model(str(folder.parent / "checker"))


# --------------------------------------------------------------------------------------
# the budget and the rubric
# --------------------------------------------------------------------------------------

#: Two published Lab values, from AISLE's own curated witness record. The recipes below are
#: invented for this test: the real ones are the answer key and are not written down here.
LAB_FAR = [71.75600645294396, -81.84904152021225, 49.61159138499945]
LAB_NEAR = [72.11244413624358, -71.38906303435292, 32.06560199953271]


def test_a_two_experiment_plan_reproduces_upstreams_own_recorded_numbers(checker, tmp_path):
    """The arithmetic has to be AISLE's arithmetic, or no number here is comparable.

    Upstream's ``solution/check.json`` records, for a curated two-experiment witness on this
    target: best 0.23573298878431567, convergence_iteration 2, accepted_samples 2,
    reward 0.9833333333333333. Those depend only on the two Lab values and their order, so this
    reproduces them from a model built here with the published Lab values on invented recipes.
    """
    folder = _instance(tmp_path, _model((LAB_NEAR, LAB_FAR)))
    plan = _plan(tmp_path, [_recipe(10, 150, 20, 20), _recipe(10, 90, 60, 40)])
    result = _score(checker, folder, plan)
    assert result["feasible"] is True
    assert result["accepted_samples"] == 2 and result["rejected_proposals"] == 0
    assert result["delta_e_series"][0] == pytest.approx(5.185777914096902, abs=1e-9)
    assert result["best_delta_e_2000"] == pytest.approx(0.23573298878431567, abs=1e-9)
    assert result["objective"] == result["best_delta_e_2000"]
    assert result["success"] is True
    assert result["convergence_iteration"] == 2
    assert result["upstream_reward"] == pytest.approx(0.9833333333333333)


def test_success_on_the_first_experiment_earns_the_whole_reward(checker, tmp_path):
    folder = _instance(tmp_path, _model((LAB_NEAR, LAB_FAR)))
    plan = _plan(tmp_path, [_recipe(10, 90, 60, 40)])
    result = _score(checker, folder, plan)
    assert result["convergence_iteration"] == 1
    assert result["upstream_reward"] == pytest.approx(1.0)


def test_a_plan_that_never_reaches_the_threshold_is_feasible_and_scores_its_distance(checker, tmp_path):
    """The optimised metric is continuous on purpose; the gated reward would be flat zero here."""
    folder = _instance(tmp_path, _model((LAB_FAR, LAB_FAR)))
    plan = _plan(tmp_path, [_recipe(0, 100, 50, 50)])
    result = _score(checker, folder, plan)
    assert result["feasible"] is True
    assert result["success"] is False
    assert result["convergence_iteration"] is None
    assert result["upstream_reward"] == 0.0
    assert result["objective"] == pytest.approx(5.185777914096902, abs=1e-9)


@pytest.mark.parametrize("recipe, why", [
    (_recipe(0, 90, 60, 40), "volumes sum to 190, not 200"),
    (_recipe(0, 90, 75, 36), "volumes sum to 201"),
    ({"Red": 0, "Green": 90, "Blue": 75}, "water is missing"),
    ({"Red": 0, "Green": 90, "Blue": 75, "water": 35, "Yellow": 0}, "an extra component"),
    (_recipe(0, 90.0, 75, 35), "a float volume"),
    (_recipe(-5, 95, 75, 35), "a negative volume"),
    ({"Red": 0, "Green": True, "Blue": 165, "water": 35}, "a boolean volume"),
    ("not a recipe", "not an object"),
])
def test_an_invalid_recipe_spends_budget_and_yields_no_sample(checker, tmp_path, recipe, why):
    """Upstream: 'Invalid submissions consume one attempt but produce no sample.'"""
    folder = _instance(tmp_path, _model((LAB_NEAR, LAB_FAR)))
    plan = _plan(tmp_path, [recipe, _recipe(10, 90, 60, 40)])
    result = _score(checker, folder, plan)
    assert result["rejected_proposals"] == 1, why
    assert result["accepted_samples"] == 1
    assert result["attempts_used"] == 2
    # The rejected proposal did not increment the accepted-experiment index.
    assert result["convergence_iteration"] == 1


def test_a_plan_with_no_valid_recipe_is_infeasible(checker, tmp_path):
    folder = _instance(tmp_path, _model((LAB_NEAR, LAB_FAR)))
    plan = _plan(tmp_path, [_recipe(0, 0, 0, 0)] * 3)
    result = _score(checker, folder, plan)
    assert result["feasible"] is False
    assert result["objective"] is None
    assert result["reason"] == "no_accepted_experiment"


def test_a_thirteenth_experiment_fails_the_whole_plan(checker, tmp_path):
    """Truncating would pay a plan for padding past the budget it is measured under."""
    folder = _instance(tmp_path, _model((LAB_NEAR, LAB_FAR)))
    plan = _plan(tmp_path, [_recipe(10, 90, 60, 40)] * 13)
    result = _score(checker, folder, plan)
    assert result["feasible"] is False
    assert "13 experiments" in result["reason"] and "budget is 12" in result["reason"]


def test_exactly_twelve_experiments_are_allowed(checker, tmp_path):
    folder = _instance(tmp_path, _model((LAB_NEAR, LAB_FAR)))
    plan = _plan(tmp_path, [_recipe(10, 150, 20, 20)] * 11 + [_recipe(10, 90, 60, 40)])
    result = _score(checker, folder, plan)
    assert result["accepted_samples"] == 12
    assert result["convergence_iteration"] == 12
    assert result["upstream_reward"] == pytest.approx((80 + 20 * (1 / 12)) / 100)


@pytest.mark.parametrize("body", ["{", "[]", '{"experiments": {}}', '"a string"', "null"])
def test_an_unreadable_plan_is_infeasible_rather_than_an_error(checker, tmp_path, body):
    folder = _instance(tmp_path, _model((LAB_NEAR, LAB_FAR)))
    plan = tmp_path / "plan.json"
    plan.write_text(body, encoding="utf-8")
    result = _score(checker, folder, plan)
    assert result["feasible"] is False


def test_a_bare_list_of_recipes_is_accepted(checker, tmp_path):
    folder = _instance(tmp_path, _model((LAB_NEAR, LAB_FAR)))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps([_recipe(10, 90, 60, 40)]), encoding="utf-8")
    assert _score(checker, folder, plan)["accepted_samples"] == 1


def test_a_broken_instance_is_a_checker_error_not_an_infeasible_plan(checker, tmp_path, capsys, monkeypatch):
    """A checker that cannot read its own model must not report a scored zero."""
    folder = _instance(tmp_path, _model((LAB_NEAR, LAB_FAR)))
    (tmp_path / "checker" / "model_trees.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(checker, "MODEL_DIR", str(tmp_path / "checker"))
    plan = _plan(tmp_path, [_recipe(10, 90, 60, 40)])
    assert checker.main(["score.py", str(folder), str(plan)]) == 2
    assert "checker_error" in json.loads(capsys.readouterr().out)


def test_the_checker_prints_one_json_line_the_backend_can_read(checker, tmp_path, capsys, monkeypatch):
    folder = _instance(tmp_path, _model((LAB_NEAR, LAB_FAR)))
    monkeypatch.setattr(checker, "MODEL_DIR", str(tmp_path / "checker"))
    plan = _plan(tmp_path, [_recipe(10, 90, 60, 40)])
    assert checker.main(["score.py", str(folder), str(plan)]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(lines) == 1
    result = json.loads(lines[-1])
    assert {"feasible", "objective"} <= set(result)


# --------------------------------------------------------------------------------------
# the reference solver
# --------------------------------------------------------------------------------------

def test_the_reference_solver_writes_a_plan_its_own_checker_accepts(checker, tmp_path):
    """End to end over the entrypoint the backend actually invokes."""
    folder = _instance(tmp_path, _model((LAB_NEAR, LAB_FAR)))
    plan = tmp_path / "plan.json"
    done = subprocess.run(["sh", str(PACKAGE / "baseline/run.sh"), str(folder), str(plan), "900"],
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    result = _score(checker, folder, plan)
    assert result["feasible"] is True
    assert result["rejected_proposals"] == 0, "the reference solver must not waste budget"
    assert result["accepted_samples"] == 12


def test_every_reference_recipe_is_a_valid_200_microlitre_sample(designer, tmp_path):
    instance = json.loads((_instance(tmp_path, _model((LAB_NEAR, LAB_FAR))) / "instance.json")
                          .read_text(encoding="utf-8"))
    chosen = designer.design(instance, step=5, spread=40, plan_size=12)
    assert len(chosen) == 12
    assert len({recipe for _, recipe in chosen}) == 12, "a repeated recipe wastes an experiment"
    for value, recipe in chosen:
        assert sum(recipe) == 200
        assert all(type(volume) is int and volume >= 0 for volume in recipe)
        assert math.isfinite(value)


def test_the_reference_solver_does_not_pile_its_experiments_in_one_place(designer, tmp_path):
    """A prior this task is known to bias has to be hedged, or eleven experiments buy nothing.

    The upstream report measures the same linear-mixing prior's first plate at about 6.6 CIEDE2000
    on this target, so the prior's optimum is not where the answer is.
    """
    instance = json.loads((_instance(tmp_path, _model((LAB_NEAR, LAB_FAR))) / "instance.json")
                          .read_text(encoding="utf-8"))
    chosen = [recipe for _, recipe in designer.design(instance, step=5, spread=40, plan_size=12)]
    separations = [sum(abs(a - b) for a, b in zip(one, two))
                   for i, one in enumerate(chosen) for two in chosen[i + 1:]]
    assert min(separations) >= 40


def test_a_seeded_jitter_keeps_every_recipe_a_valid_sample_and_is_repeatable(designer):
    """The spread measurement in 04_BEST_OF_12_VARIANCE.md depends on these two properties."""
    import random
    recipe = (0, 90, 80, 30)
    one = [designer.jitter(recipe, 10, random.Random(seed)) for seed in range(20)]
    two = [designer.jitter(recipe, 10, random.Random(seed)) for seed in range(20)]
    assert one == two
    assert all(sum(r) == 200 and min(r) >= 0 for r in one)
    assert len(set(one)) > 1


# --------------------------------------------------------------------------------------
# the package and run configuration contracts
# --------------------------------------------------------------------------------------

def test_the_scoring_direction_is_declared_minimize_in_both_places(checker):
    """A colour difference is minimized, and nothing here may infer that.

    The evaluation configuration declares it for the Broker; the run configuration declares it for
    the plugin. Either one alone would leave the other free to disagree.
    """
    evaluation = json.loads((PACKAGE / "evaluation.json").read_text(encoding="utf-8"))
    target, = evaluation["targets"]
    primary, = [m for m in target["metrics"] if m["id"] == "mean_best_delta_e_2000"]
    assert primary["direction"] == "minimize"
    assert evaluation["baseline"]["metric"] == "mean_best_delta_e_2000"

    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    metric = config["task_setup"]["options"]["evaluation"]["options"]["metric"]
    assert metric == {"id": "mean_best_delta_e_2000", "objective": "minimize", "score": "objective",
                      "infeasible_score": 120.0}
    # An infeasible plan must score worse than any feasible one. The largest colour difference in
    # the published records is 78.44, between the target and pure red.
    assert metric["infeasible_score"] > 100


def test_the_run_configuration_stages_nothing_to_the_agent(checker):
    """``agent_split: null`` is what keeps the simulator, and so the budget, out of reach.

    With any agent split set, ``SolverCheckerEvaluation.stage`` copies that split's instances and
    the whole checker directory into the Agent's workspace, and the checker directory is where
    the frozen model lives.
    """
    options = json.loads(CONFIG.read_text(encoding="utf-8"))["task_setup"]["options"]["evaluation"]["options"]
    assert options["agent_split"] is None
    assert options["feedback_split"] == "validation" and options["final_split"] == "test"


def test_the_run_configuration_names_images_through_the_site_profile():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    assert config["agent"]["worker"]["image"] == "{site:agent_runner_image}"
    assert config["task_setup"]["options"]["overrides"]["lease_images"]["worker"] == "{site:agent_runner_image}"
    assert config["task_setup"]["options"]["evaluation"]["options"]["image"] == "{site:agent_runner_image}"
    assert "sha256:" not in CONFIG.read_text(encoding="utf-8")


def test_the_run_configuration_selects_this_package_and_the_solver_checker_plugin():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    assert config["package"] == "../task_packages/aisle_color_001_openloop"
    evaluation = config["task_setup"]["options"]["evaluation"]
    assert evaluation["plugin"] == "solver-checker"
    assert json.loads((PACKAGE / "manifest.json").read_text(encoding="utf-8"))["score_backend"] == "solver_checker"
    assert evaluation["options"]["solver"]["output"] == "plan.json"
    # The checker and solver command lines must be the ones the package's own entry points answer.
    assert evaluation["options"]["checker"]["argv"][:2] == ["python3", "{checker}/score.py"]
    assert evaluation["options"]["solver"]["argv"][:2] == ["sh", "{solver}/run.sh"]
    assert (PACKAGE / "checker/score.py").is_file() and (PACKAGE / "baseline/run.sh").is_file()


#: One object's worth of text. A recipe is the four reagents given amounts
#: close enough together to be one mapping rather than four unrelated mentions.
RECIPE_WINDOW = 200

#: A number, not an ellipsis: ``{"Red": ...}`` is a schema, not a recipe.
_AMOUNT = r'-?(?:\d+(?:\.\d+)?|\.\d+)'
_ASSIGNED = {name: re.compile('"%s"\\s*:\\s*(%s)' % (name, _AMOUNT))
             for name in COMPONENTS}


def recipes_quoted(text):
    """Every four-reagent recipe the text writes down, as tuples of amounts.

    Written out rather than as one regular expression because the first attempt
    built its pattern by ``.replace()`` on a concatenation, which bound to the
    right-hand literal alone -- so the pattern kept a literal ``""``, matched
    nothing, and the guard would have passed with the answer key back in place.
    A test that cannot fail is worse than no test, so this one is checked
    against the exact text that leaked.
    """
    found = {}
    for name in COMPONENTS:
        found[name] = [(m.start(), float(m.group(1)))
                       for m in _ASSIGNED[name].finditer(text)]
        if not found[name]:
            return []
    recipes = []
    for anchor, first in found[COMPONENTS[0]]:
        amounts = [first]
        for name in COMPONENTS[1:]:
            near = [value for place, value in found[name]
                    if abs(place - anchor) < RECIPE_WINDOW]
            if not near:
                break
            amounts.append(near[0])
        if len(amounts) == len(COMPONENTS):
            recipes.append(tuple(amounts))
    return recipes


def carries_no_information(recipe):
    """A recipe that cannot be an answer to any target: all four equal.

    The package needs *a* recipe as a format example -- the Agent is told to
    write JSON and has to be shown the shape. A uniform split is that shape
    without being a hint: equal parts of three dyes and water is the one recipe
    that says nothing about which colour is being matched.
    """
    return len(set(recipe)) == 1


def test_the_recipe_guard_fails_on_the_text_that_actually_leaked():
    """The exact line that was in agent_protocol.md, and the lines that are fine."""
    leaked = ('{"experiments": [{"recipe": {"Red": 0, "Green": 90, "Blue": 75, '
              '"water": 35}, "reasoning": "..."}]}')
    assert [r for r in recipes_quoted(leaked) if not carries_no_information(r)]
    uniform = '{"Red": 50, "Green": 50, "Blue": 50, "water": 50}'
    assert recipes_quoted(uniform) and all(map(carries_no_information,
                                               recipes_quoted(uniform)))
    assert not recipes_quoted('the agent mixes Red, Green, Blue and water to 200 uL')
    assert not recipes_quoted('{"components": ["Red", "Green", "Blue", "water"]}')
    assert not recipes_quoted('{"Red": 0, "Green": 90}')


def test_the_package_commits_no_recipe_to_colour_map():
    """That map is the answer key, and a conversion check wants exactly it.

    An earlier draft of this package committed 102 recipe-to-Lab rows from upstream's published
    records, including recipes reaching CIEDE2000 0.236 on this target. They are read out of the
    clone by ``prepare_source.py`` at preparation time and written nowhere.
    """
    def recipes_in(node, where):
        """Every object anywhere in a JSON document that names all four reagents."""
        if isinstance(node, dict):
            if set(COMPONENTS) <= set(node):
                yield where
            for key, value in node.items():
                yield from recipes_in(value, f"{where}.{key}")
        elif isinstance(node, list):
            for index, value in enumerate(node):
                yield from recipes_in(value, f"{where}[{index}]")

    for path in sorted(PACKAGE.rglob("*.json")):
        found = list(recipes_in(json.loads(path.read_text(encoding="utf-8")), path.name))
        assert not found, f"{path.relative_to(PACKAGE)} commits recipes at {found[:3]}"

    # Every file, not only the JSON. The first version of this guard walked
    # *.json alone, and the published winning recipe was sitting in
    # agent_protocol.md as a format example -- in the one document the run
    # configuration hands the Agent (``package:agent_protocol.md``). A guard
    # against an answer key has to read wherever prose can carry one.
    for path in sorted(PACKAGE.rglob("*")):
        if not path.is_file() or path.suffix == ".pyc":
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for recipe in recipes_quoted(text):
            assert carries_no_information(recipe), (
                f"{path.relative_to(PACKAGE)} quotes the recipe {recipe}, which "
                f"is not a uniform split, so it carries information about the "
                f"target the Agent is supposed to find")
    fixture = json.loads((PACKAGE / "fixtures/ciede2000_reference_pairs.json").read_text(encoding="utf-8"))
    for row in fixture["vectors"]:
        assert set(row) == {"lab", "target_lab", "delta_e_2000"}


def test_the_checker_imports_only_the_standard_library():
    """The evaluator image is the agent runner, so the checker may assume nothing but python3."""
    source = (PACKAGE / "checker/score.py").read_text(encoding="utf-8")
    imported = {line.split()[1].split(".")[0] for line in source.splitlines()
                if line.startswith("import ") or line.startswith("from ")}
    assert imported <= set(sys.stdlib_module_names), imported


def test_the_open_loop_deviation_is_recorded_where_a_reader_meets_a_number():
    """A result from this task is not an AISLE color_001 result, and every entry point says so."""
    spec = json.loads((PACKAGE / "task_spec.json").read_text(encoding="utf-8"))
    assert "open loop" in spec["extra"]["protocol_deviation"]
    assert spec["extra"]["metric_direction"] == "minimize"
    for name in ("README.md", "opening_brief.md", "agent_protocol.md"):
        text = (PACKAGE / name).read_text(encoding="utf-8").lower()
        assert "open loop" in text or "open-loop" in text
    records = PACKAGE / "development_records"
    assert {path.name for path in records.iterdir()} >= {
        "01_UPSTREAM_RESEARCH.md", "02_SPLITS.md", "03_PLATFORM_FIT.md",
        "04_BEST_OF_12_VARIANCE.md", "05_UNVERIFIED.md"}
    # The statistical point has to be in the package's own documentation, not only in a record.
    for name in ("README.md", "opening_brief.md", "agent_protocol.md"):
        text = (PACKAGE / name).read_text(encoding="utf-8")
        assert "minimum" in text or "extremum" in text


# --------------------------------------------------------------------------------------
# disjoint target colours per split (development_records/07_MULTITARGET.md)
# --------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def preparer():
    return _module("prepare_source.py", "aisle_openloop_preparer")


class _LinearSimulator:
    """Stands in for the frozen model in the target draw: linear mixing, so colours spread.

    The real dump is Host-private; the draw only needs ``predict_lab``, ``valid_lab`` and
    ``ciede2000`` from the checker, and the last two are the real ones.
    """

    def __init__(self, checker):
        self.ciede2000, self.valid_lab = checker.ciede2000, checker.valid_lab
        self.labs = [[67.04, 69.02, 46.97], [72.12, -83.52, 60.23], [69.63, -31.35, -35.78], [100.0, 0.0, 0.0]]

    def predict_lab(self, model, recipe):
        return [sum(recipe[name] * lab[axis] for name, lab in zip(COMPONENTS, self.labs)) / 200
                for axis in range(3)]


def test_a_drawn_recipe_is_a_valid_sample_and_the_draw_reaches_every_component(preparer):
    import random
    rng = random.Random(7)
    drawn = [preparer.uniform_recipe(rng, 200) for _ in range(2000)]
    assert all(len(r) == 4 and sum(r) == 200 and min(r) >= 0 for r in drawn)
    # Uniform over compositions: each component's mean share is a quarter of 200.
    for axis in range(4):
        assert abs(sum(r[axis] for r in drawn) / len(drawn) - 50) < 5


def test_drawn_targets_are_separated_reachable_and_dealt_to_disjoint_splits(preparer, checker):
    import random
    simulator = _LinearSimulator(checker)
    published = [[72.41, -71.63, 32.26]]
    rng = random.Random(11)
    drawn, spent = preparer.draw_targets(simulator, None, rng, 20, 200, published, 5.0, 1.0)
    assert len(drawn) == 20 and spent["draws"] >= 20
    labs = published + [row["lab"] for row in drawn]
    assert min(checker.ciede2000(a, b) for i, a in enumerate(labs) for b in labs[i + 1:]) >= 5.0
    for row in drawn:
        assert row["witness_delta_e_2000"] <= 0.01, "rounding to two decimals moves a target by less"
        assert row["lab"] == [round(v, 2) for v in simulator.predict_lab(None, row["recipe"])]
    dealt = preparer.deal(rng, drawn, {"dev": 4, "validation": 8, "test": 8})
    seen = [id(row) for rows in dealt.values() for row in rows]
    assert len(seen) == len(set(seen)) == 20
    upstream = [preparer.target_entry("test_74", published[0], 1.0)]
    instances = preparer.build_instances(upstream, dealt, 1.0)
    origins = {split: {origin for _, _, origin, _ in rows} for split, rows in instances.items()}
    assert origins["validation"] == origins["test"] == {"simulator_drawn"}, \
        "a published target, whose winning recipe is public, must never be scored"
    assert "upstream_published" in origins["dev"]
    names = [name for rows in instances.values() for name, _, _, _ in rows]
    assert len(names) == len(set(names))


def test_the_written_source_gives_the_solver_neither_the_model_nor_a_recipe(preparer, checker, tmp_path):
    """The backend copies a whole instance directory into the solver's lease.

    So the instance directory may hold the target and nothing that answers it: the model goes to
    the checker directory, which only the checker lease receives, and each drawn target's recipe
    goes to ``sealed/``, which the plugin never reads.
    """
    import random
    simulator = _LinearSimulator(checker)
    rng = random.Random(3)
    drawn, spent = preparer.draw_targets(simulator, None, rng, 6, 200, [], 5.0, 1.0)
    dealt = preparer.deal(rng, drawn, {"dev": 2, "validation": 2, "test": 2})
    instances = preparer.build_instances([], dealt, 1.0)
    model = _model(([50.0, 0.0, 0.0], [60.0, 0.0, 0.0]))
    out = tmp_path / "source"
    out.mkdir()
    splits, witnesses = preparer.write_source(
        out, instances=instances, model=model,
        base_instance={"components": list(COMPONENTS), "budget": {"max_attempts": 12, "total_volume_ul": 200},
                       "base_colors": []},
        checker_dir=PACKAGE / "checker", selection={"seed": 3, **spent})
    for folder in (out / "instances").iterdir():
        assert sorted(p.name for p in folder.iterdir()) == ["instance.json"]
        assert not recipes_quoted((folder / "instance.json").read_text(encoding="utf-8"))
    assert (out / "checker" / "model_trees.json").is_file() and (out / "checker" / "score.py").is_file()
    assert set(witnesses) == {name for ids in splits.values() for name in ids}
    sealed = json.loads((out / "sealed" / "witnesses.json").read_text(encoding="utf-8"))
    assert all(set(row["recipe"]) == set(COMPONENTS) for row in sealed.values())
    ids = [name for ids in splits.values() for name in ids]
    assert len(ids) == len(set(ids)) == 6


def test_the_checker_reads_the_model_beside_itself_and_never_from_an_instance(checker, tmp_path):
    folder = _instance(tmp_path, _model((LAB_NEAR, LAB_FAR)))
    # A model planted in the instance is ignored; the checker directory's model decides.
    (folder / "model_trees.json").write_text(json.dumps(_model((LAB_FAR, LAB_FAR))), encoding="utf-8")
    plan = _plan(tmp_path, [_recipe(10, 90, 60, 40)])
    assert _score(checker, folder, plan)["best_delta_e_2000"] == pytest.approx(0.23573298878431567, abs=1e-9)
    assert checker.MODEL_DIR == str((PACKAGE / "checker").resolve())


def test_the_run_configuration_points_at_the_multi_target_source():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    source = config["task_setup"]["options"]["sources"]["data"]
    assert source["path"] == "{site:rsi_root}/source/sources/aisle_color_openloop_multitarget"
    digest = source["files"]["SHA256SUMS"]
    assert re.fullmatch(r"[0-9a-f]{64}", digest) and digest != "0" * 64
    options = config["task_setup"]["options"]["evaluation"]["options"]
    assert options["final_split"] == "test" and options["feedback_split"] == "validation"
    assert "disjoint" in config["task_setup"]["options"]["final"]["report"]["scope"]


def test_no_tracked_file_names_a_scored_target_colour():
    """The gate's and the held-out split's colours are Host-private.

    Only upstream's four published targets may appear in the package; they are in dev, which is
    never scored in a run. A drawn colour written into a tracked file would be readable by the
    Agent, whose runtime is installed from this repository.
    """
    published = {(72.41, -71.63, 32.26), (70.67, -48.25, 20.2), (66.61, -15.79, -12.81), (64.69, -30.37, 8.42)}
    triple = re.compile(r"\[\s*(-?\d+\.\d+)\s*,\s*(-?\d+\.\d+)\s*,\s*(-?\d+\.\d+)\s*\]")
    reagents = {(67.04, 69.02, 46.97), (72.12, -83.52, 60.23), (69.63, -31.35, -35.78), (100.0, 0.0, 0.0)}
    for path in sorted(PACKAGE.rglob("*")):
        if not path.is_file() or path.suffix not in {".md", ".json", ".py"} or path.parent.name == "fixtures":
            continue
        for match in triple.finditer(path.read_text(encoding="utf-8")):
            value = tuple(float(x) for x in match.groups())
            assert value in published | reagents, (path.relative_to(PACKAGE).as_posix(), value)
