"""Every layered example's lower run, read the way a launch binds it.

A layer's lower run is not the file it names: ``launch_example.derive_launch``
binds it inline and the layer applies its ``base_patch`` as JSON merge patches
(``child_runs.apply_overlays``), and only that assembled run is what starts.
Twice on 2026-11-28 a defect lived only there. The official TASR26 target
pointed ``official_points`` down, and the formal run's no-target stop, written
``"threshold": null`` inside a ``base_patch``, lost its key to the merge patch's
"null removes" rule -- so the merged head refused its own relaunch at
``--check-only`` while every test that read the file directly was green.

So this reads every layered example through ``derive_launch``, applies each
layer's patches, and asks two things of every lower run it reaches, at every
depth: its stop parses (``IterationStop.from_mapping``, the parser the broker
and the runner use), and a solver-checker metric points the way its task
package declares (``score_direction`` against ``declared_goal_directions``).
"""
import json
from pathlib import Path

import pytest

from multivac_rsi.child_runs import apply_overlays
from multivac_rsi.iteration_stop import IterationStop
from multivac_rsi.run_config import _is_layered
from multivac_rsi.task_package import load_task_package
from multivac_rsi.task_setups.configured import declared_goal_directions
from multivac_rsi_evals_solvers.solver_checker_backend import score_direction

from test_launch_example import launcher, site

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "examples/run_configs"
LAYERED = sorted(path.stem for path in CONFIGS.glob("*.json")
                 if _is_layered(json.loads(path.read_text(encoding="utf-8"))))
FORMAL = "accept_19_tasr26_layer3_deepseek_dsh"


def bound_lower_runs(config: dict, depth: int = 0):
    """``(depth, lower run)`` for each lower run under ``config``, patches applied."""
    evaluation = ((config.get("task_setup") or {}).get("options") or {}).get("evaluation") or {}
    if evaluation.get("plugin") != "layer":
        return
    options = evaluation.get("options") or {}
    lower = options.get("base_config")
    assert isinstance(lower, dict), (
        "a launch binds the lower run inline; this one is " + type(lower).__name__)
    lower = apply_overlays(lower, options.get("base_patch") or [])
    yield depth, lower
    yield from bound_lower_runs(lower, depth + 1)


def _bound(tmp_path, stem):
    return launcher().derive_launch(site(tmp_path), ROOT, stem, "run-bound")


def test_the_scan_reaches_the_layered_examples_it_is_about():
    """Pinned so an empty glob or a renamed helper cannot pass by checking nothing."""
    assert len(LAYERED) >= 60, LAYERED
    assert FORMAL in LAYERED


@pytest.mark.parametrize("stem", LAYERED)
def test_every_bound_lower_run_has_a_stop_and_a_direction_that_hold(tmp_path, stem):
    seen = 0
    for depth, lower in bound_lower_runs(_bound(tmp_path, stem)):
        seen += 1
        where = f"{stem}, lower run at depth {depth}"
        options = (lower.get("task_setup") or {}).get("options") or {}
        stop = (options.get("overrides") or {}).get("stop")
        try:
            IterationStop.from_mapping(stop)
        except ValueError as error:
            raise AssertionError(f"{where}: its bound stop {stop!r} is refused: {error}") from None
        metric = ((options.get("evaluation") or {}).get("options") or {}).get("metric")
        if isinstance(metric, dict) and "score" in metric and lower.get("package"):
            declared = declared_goal_directions(load_task_package(Path(lower["package"])))
            name = str(metric.get("id"))
            if name in declared:
                assert score_direction(metric) == declared[name], (
                    f"{where}: {name} is scored {score_direction(metric)} where its package "
                    f"declares {declared[name]}")
    assert seen, stem + " is layered and no lower run was reached"


def test_the_formal_run_binds_a_maximized_official_points_with_no_score_target(tmp_path):
    """The run this was found on, as it will start: more points better, no target."""
    (depth, lower), = bound_lower_runs(_bound(tmp_path, FORMAL))
    options = lower["task_setup"]["options"]
    metric = options["evaluation"]["options"]["metric"]
    assert metric["id"] == "official_points" and score_direction(metric) == "maximize"
    stop = IterationStop.from_mapping(options["overrides"]["stop"])
    assert stop.mode == "score" and stop.threshold is None
    assert stop.max_attempts is None and stop.wall_s is None
    assert stop.target_text().startswith("there is no target: research continues") and "does not end because you stopped" in stop.target_text()


def _without_caps(value):
    """``value`` with every ``placeholder_max_s`` removed: the config as the site alone would cap it."""
    if isinstance(value, dict):
        return {key: _without_caps(item) for key, item in value.items() if key != "placeholder_max_s"}
    if isinstance(value, list):
        return [_without_caps(item) for item in value]
    return value


def test_the_formal_run_states_its_own_unit_cap():
    """Formal c's Agent sessions outlive the site's day cap, so the config raises it per layer."""
    raw = json.loads((CONFIGS / f"{FORMAL}.json").read_text(encoding="utf-8"))
    options = raw["task_setup"]["options"]["evaluation"]["options"]
    assert raw["compute"]["options"]["placeholder_max_s"] == 3812195 + 3600 + 600
    assert options["base_patch"][2]["compute"]["options"]["placeholder_max_s"] == 3812195 + 3600 + 600
    assert "placeholder_max_s" not in options["base_patch"][2]["task_setup"]["options"]["evaluation"]["options"][
        "evaluator_compute"]["options"]


def test_the_launch_names_each_unit_caps_source(tmp_path):
    """E.3 reads the bound cap; the launch says whether the run or the site set it."""
    module = launcher()
    profile = site(tmp_path)
    profile["placeholder_max_s"] = 86400
    raw = _without_caps(json.loads((CONFIGS / f"{FORMAL}.json").read_text(encoding="utf-8")))
    module.derive_launch(profile, ROOT, None, "run-bound", config_text=json.dumps(raw))
    rows = {row["section"]: row for row in module.LAST_UNIT_CAPS}
    assert rows["/compute"] == {"section": "/compute", "placeholder_max_s": 86400, "source": "site"}
    base = "/task_setup/options/evaluation/options/base_config/compute"
    assert rows[base]["source"] == "site" and rows[base]["placeholder_max_s"] == 86400
    assert not [row for row in module.LAST_UNIT_CAPS if "base_patch" in row["section"]]


def test_a_run_config_cap_is_named_as_the_run_configs(tmp_path):
    module = launcher()
    profile = site(tmp_path)
    profile["placeholder_max_s"] = 86400
    raw = _without_caps(json.loads((CONFIGS / f"{FORMAL}.json").read_text(encoding="utf-8")))
    raw["compute"]["options"]["placeholder_max_s"] = 3816395
    raw["task_setup"]["options"]["evaluation"]["options"]["base_patch"][2]["compute"]["options"][
        "placeholder_max_s"] = 3816395
    config = module.derive_launch(profile, ROOT, None, "run-bound", config_text=json.dumps(raw))
    rows = {row["section"]: row for row in module.LAST_UNIT_CAPS}
    assert rows["/compute"]["source"] == "run config" and rows["/compute"]["placeholder_max_s"] == 3816395
    patched = [row for row in module.LAST_UNIT_CAPS if "base_patch" in row["section"]]
    assert patched and patched[0]["placeholder_max_s"] == 3816395 and patched[0]["source"] == "run config"
    # And the lower run that starts carries it.
    (depth, lower), *_ = bound_lower_runs(config)
    assert lower["compute"]["options"]["placeholder_max_s"] == 3816395
