"""Contract tests for the package-local RoboCasa365 harness evaluator.

No simulator, GPU or policy runs here: the profile, the episode plan, the
candidate screen, the aggregation and the run config's wiring are checked
against the files the package ships.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from multivac_rsi.plugin_reference import resolve

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "examples/task_packages/robocasa365_harness"
CONFIG = ROOT / "examples/run_configs/robocasa365_harness_configured.json"


def _module():
    entry, = resolve("multivac_rsi.task_evaluations", ("robocasa365-harness",))
    factory = entry.load()
    return __import__(factory.__module__, fromlist=["*"])


def test_profile_splits_tasks_and_kitchens_disjointly():
    profile = _module().load_profile("atomic_seen_v1", package_root=PACKAGE)
    splits = profile["splits"]
    assert set(splits["dev"]["tasks"]) == set(splits["validation"]["tasks"])
    assert not set(splits["dev"]["tasks"]) & set(splits["test"]["tasks"])
    assert len(set(splits["dev"]["tasks"]) | set(splits["test"]["tasks"])) == 18
    kitchens = [set(map(tuple, splits[name]["kitchens"])) for name in ("dev", "validation", "test")]
    assert sum(len(k) for k in kitchens) == len(set().union(*kitchens)) == 10


def test_episodes_are_fixed_and_avoid_unbuildable_kitchens():
    module = _module()
    profile = module.load_profile("atomic_seen_v1", package_root=PACKAGE)
    test = module.episodes(profile, "test")
    assert test == module.episodes(profile, "test")
    blender = [e for e in test if e["task"] == "CloseBlenderLid"]
    assert len(blender) == 20 and {e["layout"] for e in blender} == {7, 8, 10}
    assert len({e["seed"] for e in test}) == len(test) == 240
    dev = module.episodes(profile, "dev")
    assert not {e["seed"] for e in dev} & {e["seed"] for e in test}
    shifted = module.episodes(profile, "dev", seed_offset=500)
    assert not {e["seed"] for e in dev} & {e["seed"] for e in shifted}
    assert all(e["horizon"] == profile["horizons"][e["task"]] for e in dev)


def test_reference_harness_passes_the_candidate_screen(tmp_path):
    module = _module()
    module.validate_harness(PACKAGE / "baseline/harness")
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "harness.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="harness.py"):
        module.validate_harness(bad)
    (bad / "harness.py").write_text("class Harness: pass\n", encoding="utf-8")
    (bad / "run.sh").write_text("true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="only"):
        module.validate_harness(bad)
    (bad / "run.sh").unlink()
    (bad / "nested").mkdir()
    with pytest.raises(ValueError, match="flat"):
        module.validate_harness(bad)


def test_aggregate_is_the_mean_of_task_rates_and_refuses_partial_results():
    module = _module()
    plan = [{"id": "a1", "task": "A"}, {"id": "a2", "task": "A"}, {"id": "b1", "task": "B"}]
    rows = [{"id": "a1", "task": "A", "success": True, "wall_s": 10},
            {"id": "a2", "task": "A", "success": False, "wall_s": 20, "error": "harness: boom"},
            {"id": "b1", "task": "B", "success": False, "wall_s": 30}]
    metrics, table = module.aggregate({"ok": True, "rows": rows}, plan)
    assert metrics["success_rate"] == pytest.approx(0.25)
    assert metrics["episode_error_rate"] == pytest.approx(1 / 3)
    assert table["A"]["measured_value"] == 0.5 and set(table["A"]) == {"measured_value", "seconds", "note"}
    with pytest.raises(RuntimeError):
        module.aggregate({"ok": True, "rows": rows[:2]}, plan)
    with pytest.raises(RuntimeError):
        module.aggregate({"ok": False, "fatal": ["wall budget spent"], "rows": rows}, plan)


def test_run_config_wires_the_plugin_device_and_splits():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    options = config["task_setup"]["options"]
    evaluation = options["evaluation"]["options"]
    assert options["evaluation"]["plugin"] == "robocasa365-harness"
    assert evaluation["render_compute"]["backend"] == "rjob-gpu-render"
    assert evaluation["render_compute"]["options"]["devices"] == ["egl"]
    assert evaluation["split"] == "dev" and options["final"]["target"]["split"] == "test"
    assert options["final"]["candidates"][0] == "generation_harness"
    assert set(evaluation["layout"]) == {"robocasa", "robosuite", "assets", "checkpoint", "vlm_config"}
    named = {str(p).partition("=")[0].rsplit("/", 1)[0] for p in evaluation["layout"]["assets"]}
    assert named <= set(evaluation["pins"])
    from multivac_rsi.compute.backends import available
    assert "rjob-gpu-render" in available()


def test_plugin_options_are_checked_before_any_device():
    module = _module()
    plugin = module.RoboCasaHarnessEvaluation(
        source="robocasa365", split="dev", pins={},
        layout={"robocasa": "a", "robosuite": "b", "assets": [], "checkpoint": "c", "vlm_config": "d"},
        render_compute={"backend": "local", "options": {}},
        render_unit={"image": "registry.test/env@sha256:" + "0" * 64},
        package_root=PACKAGE)
    assert plugin.unit["cpu"] == 48 and plugin.unit_eval["workers"] == 24
    # smolvla_robocasa was trained with the task class name as its instruction, not the episode language
    assert plugin.unit_eval["instruction"] == "task_name"
    with pytest.raises(ValueError, match="instruction"):
        module.instruction_source({"instruction": "free text"})
    with pytest.raises(ValueError, match="layout"):
        module.RoboCasaHarnessEvaluation(source="robocasa365", split="dev", pins={}, layout={},
                                         render_compute={"backend": "local"}, render_unit={"image": "x"})
    with pytest.raises(ValueError, match="split"):
        module.RoboCasaHarnessEvaluation(
            source="robocasa365", split="nope", pins={},
            layout={"robocasa": "a", "robosuite": "b", "assets": [], "checkpoint": "c", "vlm_config": "d"},
            render_compute={"backend": "local"}, render_unit={"image": "x"},
            package_root=PACKAGE)


def test_backend_capabilities_accept_every_package_evaluation_target():
    # c7-harness-20261116f aborted at bind: evaluation.json says modality "embodied" and the
    # backend declared {"agent", "vision"} ("unsupported modality=embodied").
    module = _module()
    config = json.loads((PACKAGE / "evaluation.json").read_text(encoding="utf-8"))
    capabilities = module.backend_capabilities()
    assert config["targets"]
    for target in config["targets"]:
        assert capabilities.unsupported(target) == [], target["id"]
        assert capabilities.unsupported({**target, "split": "test", "feedback": "none"}) == []


def test_results_must_match_the_evaluator_stdout_summary():
    import hashlib
    module = _module()
    rows = [{"id": "a1", "task": "A", "success": True}]
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    results = {"ok": True, "rows": rows, "rows_sha256": digest, "by_task": {"A": {"successes": 1}}}
    stdout = "noise\n" + json.dumps({"ok": True, "rows_sha256": digest, "by_task": {"A": {"successes": 1}}}) + "\n"
    module.check_against_stdout(results, stdout)
    forged = {**results, "rows": [{**rows[0], "success": False}]}
    with pytest.raises(RuntimeError, match="does not match"):
        module.check_against_stdout(forged, stdout)
    with pytest.raises(RuntimeError, match="no summary"):
        module.check_against_stdout(results, "")


def test_required_gpu_leases_declares_single_gpu_render_heval_lease():
    module = _module()
    plugin = module.RoboCasaHarnessEvaluation(
        source="robocasa365",
        split="dev",
        layout={"robocasa": "a", "robosuite": "b", "assets": [], "checkpoint": "c", "vlm_config": "d"},
        pins={},
        render_compute={"backend": "local"},
        render_unit={"image": "x"},
        package_root=PACKAGE,
    )
    assert plugin.required_gpu_leases() == [
        {"gpu": 1, "role": "heval", "label": "RoboCasa365 render evaluation"}
    ]
