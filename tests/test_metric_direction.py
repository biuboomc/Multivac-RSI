"""Which way a score points, from the plugin's target to the broker, and a stop with no target.

The solver-checker target said ``"direction": "minimize"`` for every score
mode. That is right for the gap, ratio and primal-gap modes, which are built
lower-is-better, and wrong for two: a ``lexicographic_pool`` score is points
(more is better) and an ``objective`` score is the problem's own number. The
broker reads the target's direction for the stop, ``improved`` and the
best-scored order, so on the official TASR26 package all three ran upside down
-- found on ``tasr26-layer3-formal-20261128``, whose first attempt tied the
baseline at 2400 points and so did not show it.
"""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.iteration_stop import IterationStop
from multivac_rsi.task_package import load_task_package
from multivac_rsi.task_setups.configured import (ConfiguredTaskSetup, declared_goal_directions,
                                                  refuse_contradicting_directions)
from multivac_rsi_evals_solvers.solver_checker import SolverCheckerEvaluation
from multivac_rsi_evals_solvers.solver_checker_backend import score_direction

from test_solver_checker_evaluation import _vector_references, bound, plugin

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_PACKAGE = ROOT / "examples/task_packages/roadef2026_segment_routing_official"
OFFICIAL_CONFIG = ROOT / "examples/run_configs/roadef2026_segment_routing_official_configured.json"


def _official_scoring():
    """The official configuration's own metric and ``also``, as written."""
    options = json.loads(OFFICIAL_CONFIG.read_text(encoding="utf-8"))["task_setup"]["options"]["evaluation"]["options"]
    return dict(options["metric"]), [dict(item) for item in options.get("also", ())]


def _directions(target):
    return {metric["id"]: metric["direction"] for metric in target["metrics"]}


@pytest.mark.skipif(os.name != "posix", reason="toy solver uses a POSIX shell entrypoint")
def test_a_pool_score_target_says_more_points_is_better(tmp_path):
    """The official metric and ``also`` lists, prepared: points up, MLU down."""
    metric, also = _official_scoring()
    evaluation = plugin(tmp_path, splits={"dev": ["a"], "validation": ["b"], "test": ["c"]},
                        metric=metric, also=also)
    target, _registry = _vector_references(tmp_path, evaluation)
    directions = _directions(target)
    assert directions["official_points"] == "maximize"
    assert directions["worst_instance_mlu"] == directions["mean_instance_mlu"] == "minimize"
    assert directions == evaluation.metric_directions() | {
        name: direction for name, direction in directions.items() if name not in evaluation.metric_directions()}
    evaluation.close(None)


@pytest.mark.skipif(os.name != "posix", reason="toy solver uses a POSIX shell entrypoint")
def test_an_objective_score_points_the_way_its_problem_does(tmp_path):
    """A maximised objective is reported as the number itself, so higher is better."""
    evaluation = plugin(tmp_path, splits={"dev": ["a"], "validation": ["b"], "test": ["c"]},
                        metric={"id": "items", "objective": "maximize", "score": "objective",
                                "infeasible_score": 0.0})
    target, _, _, _ = bound(tmp_path, evaluation)
    assert _directions(target)["items"] == "maximize"
    evaluation.close(None)


@pytest.mark.parametrize("mode,objective,expected", [
    ("relative_gap", "minimize", "minimize"), ("relative_gap", "maximize", "minimize"),
    ("primal_gap", "minimize", "minimize"), ("ratio", "minimize", "minimize"),
    ("objective", "minimize", "minimize"), ("objective", "maximize", "maximize"),
    ("lexicographic_pool", "maximize", "maximize"),
])
def test_each_score_mode_says_which_way_it_points(mode, objective, expected):
    assert score_direction({"score": mode, "objective": objective}) == expected


def test_the_official_package_and_the_official_target_agree():
    """The real package's declared goals against the real configuration's directions."""
    package = load_task_package(OFFICIAL_PACKAGE)
    declared = declared_goal_directions(package)
    assert declared["official_points"] == "maximize", declared
    metric, also = _official_scoring()
    emitted = {metric["id"]: score_direction(metric)}
    emitted.update({item["id"]: score_direction({"score": item["score"],
                                                 "objective": item.get("objective", metric["objective"])})
                    for item in also})
    refuse_contradicting_directions(emitted, package, label="the official target")


def test_a_target_that_contradicts_its_package_is_refused():
    """What the formal run had: ``official_points`` minimised where the package maximises it."""
    package = load_task_package(OFFICIAL_PACKAGE)
    with pytest.raises(ValueError, match="official_points minimize where the task package declares maximize"):
        refuse_contradicting_directions({"official_points": "minimize", "worst_instance_mlu": "minimize"},
                                        package, label="a target")


def test_the_launch_check_refuses_a_plugin_that_points_a_metric_the_wrong_way():
    """``--check-plugins`` reads the plugin's declared directions before anything is leased."""
    package = load_task_package(OFFICIAL_PACKAGE)
    contradicting = SimpleNamespace(metric_directions=lambda: {"official_points": "minimize"})
    setup = SimpleNamespace(plugin=contradicting, evaluation_config={"plugin": "solver-checker"})
    with pytest.raises(ValueError, match="declared metric directions points official_points minimize"):
        ConfiguredTaskSetup.evaluation_capability_check(setup, package, prepared=False)


# ------------------------------------------------------------- a score stop with no target
OPEN = {"mode": "score", "threshold": "none", "min_attempts": 1}


def test_a_none_threshold_holds_research_open_whatever_the_score():
    """No number is a target: neither direction reaches it, and the record reads back the same."""
    stop = IterationStop.from_mapping(OPEN)
    assert stop.threshold is None
    for score in (0.0, 2400.0, -1e300, 1e300):
        assert not stop.reached(score, minimize=False) and not stop.reached(score, minimize=True)
    assert stop.reject_submit(completed_attempts=10_000, elapsed_s=1e9, target_reached=False) is None
    assert stop.to_dict()["threshold"] == "none"
    assert IterationStop.from_mapping(stop.to_dict()) == stop
    assert stop.target_text().startswith("there is no target: research continues") and "does not end because you stopped" in stop.target_text()


def test_an_explicit_null_still_reads_as_no_target():
    """Records written before "none" carry a null; they read back as the same policy."""
    assert IterationStop.from_mapping({**OPEN, "threshold": None}) == IterationStop.from_mapping(OPEN)


def test_no_target_survives_the_merge_patch_a_layer_applies_and_null_does_not():
    """Why "none": a layer's base_patch is a JSON merge patch, and its null deletes the key.

    The formal TASR26 run carried ``"threshold": null`` in a base_patch; bound, its
    lower stop had no threshold and was refused at --check-only.
    """
    from multivac_rsi.child_runs import apply_overlays

    base = {"stop": {"mode": "attempts", "min_attempts": 1, "max_attempts": 4}}
    nulled = apply_overlays(base, [{"stop": {"mode": "score", "threshold": None, "max_attempts": None}}])["stop"]
    assert "threshold" not in nulled
    with pytest.raises(ValueError, match="threshold"):
        IterationStop.from_mapping(nulled)
    kept = apply_overlays(base, [{"stop": {"mode": "score", "threshold": "none", "max_attempts": None}}])["stop"]
    assert IterationStop.from_mapping(kept).threshold is None
    # And a policy written back with to_dict survives a second patch the same way.
    again = apply_overlays(base, [{"stop": IterationStop.from_mapping(kept).to_dict()}])["stop"]
    assert IterationStop.from_mapping(again) == IterationStop.from_mapping(kept)


def test_a_missing_threshold_is_still_refused():
    """Only "none" (or an explicit null) turns the target off; a misspelt key must not."""
    with pytest.raises(ValueError, match="threshold"):
        IterationStop.from_mapping({"mode": "score", "min_attempts": 1, "treshold": 0.3})


def test_a_numeric_threshold_reads_as_before():
    stop = IterationStop.from_mapping({"mode": "score", "threshold": 0.3, "min_attempts": 1})
    assert stop.reached(0.2, minimize=True) and not stop.reached(0.2, minimize=False)
    assert stop.target_text() == "a candidate's primary metric reaches 0.3"


#: The example configurations the inverted target ran upside down, found by the
#: scan below on 2026-11-28. Pinned so the scan cannot pass by checking nothing.
WERE_INVERTED = {"fewshots_p001_kissing_number_11d_configured.json", "fewshots_p003_ramsey_r46_configured.json",
                 "fewshots_p004_shannon_capacity_c7_configured.json", "fewshots_p005_cap_set_8d_configured.json",
                 "roadef2026_segment_routing_official_configured.json", "smoke_tasr26_official.json"}


def test_every_solver_checker_example_points_its_metrics_the_way_its_package_declares():
    """The whole tree, through the plugin's own declaration and the package's own goals."""
    packages, checked, maximised = {}, set(), set()
    for path in sorted((ROOT / "examples/run_configs").glob("*.json")):
        config = json.loads(path.read_text(encoding="utf-8"))
        evaluation = config.get("task_setup", {}).get("options", {}).get("evaluation", {})
        if evaluation.get("plugin") != "solver-checker":
            continue
        options = evaluation["options"]
        declared = SolverCheckerEvaluation.metric_directions(
            SimpleNamespace(metric=dict(options["metric"]), also=[dict(item) for item in options.get("also", ())]))
        root = (path.parent / config["package"]).resolve()
        if root not in packages:
            packages[root] = load_task_package(root)
        refuse_contradicting_directions(declared, packages[root], label=path.name)
        checked.add(path.name)
        if any(value == "maximize" for name, value in declared.items() if name != "feasible_rate"):
            maximised.add(path.name)
    assert WERE_INVERTED <= checked, WERE_INVERTED - checked
    assert WERE_INVERTED <= maximised, "these point a metric up, which is what the old target got wrong"
