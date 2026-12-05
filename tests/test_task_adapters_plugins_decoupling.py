"""Guardrails for extracting task-package adapters into standalone plugins (#1693 / #1694)."""
from __future__ import annotations

import ast
import importlib
import json
from pathlib import Path
import shutil

import pytest

import multivac_rsi  # noqa: F401 - activates plugins/*/src on sys.path
from multivac_rsi import plugin_reference, task_evaluation
from multivac_rsi_evals_harness_support import outer_harness_base

ROOT = Path(__file__).resolve().parents[1]
TASK_PACKAGES = ROOT / "examples/task_packages"
RUN_CONFIGS = ROOT / "examples/run_configs"

EXTRACTED_PLUGINS = (
    "multivac-rsi-evals-osworld",
    "multivac-rsi-evals-wildclaw",
    "multivac-rsi-evals-mubench",
    "multivac-rsi-evals-robocasa",
)

EXPECTED_TASK_EVALUATIONS = {
    "osworld-harness": "OsWorldHarnessEvaluation",
    "osworld-weights": "OsWorldWeightsEvaluation",
    "osworld-outer-harness": "OsWorldOuterHarnessEvaluation",
    "wildclaw-harness": "WildClawBenchEvaluation",
    "wildclaw-weights": "WildClawBenchWeightsEvaluation",
    "wildclaw-outer-harness": "WildClawBenchOuterHarnessEvaluation",
    "mubench-duplex": "MuBenchWeightsEvaluation",
    "robocasa365-harness": "RoboCasaHarnessEvaluation",
}


def test_no_extracted_task_package_adapters_directories_remain():
    leftover = sorted(
        p.relative_to(ROOT).as_posix()
        for p in TASK_PACKAGES.glob("*/adapters")
        if p.exists()
    )
    assert leftover == [], f"unexpected task_packages/*/adapters directories: {leftover}"


def test_no_package_adapters_references_remain_in_run_configs():
    hits = [
        path.name
        for path in sorted(RUN_CONFIGS.glob("*.json"))
        if "package:adapters" in path.read_text(encoding="utf-8")
    ]
    assert hits == [], f"run_configs still reference package:adapters: {hits}"


def _is_file_dunder_expr(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id == "__file__":
            return True
    return False


def _has_parents_attr(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute) and sub.attr in ("parent", "parents"):
            if _is_file_dunder_expr(sub.value):
                # Allow Path(__file__).resolve().parent (single sibling directory lookup),
                # refuse Path(__file__).resolve().parents[...] or HERE.parent escapes.
                if sub.attr == "parents":
                    return True
    return False


def test_extracted_plugins_never_escape_via_file_parents():
    violations: list[str] = []
    for dist_name in EXTRACTED_PLUGINS:
        src_root = ROOT / "plugins" / dist_name / "src"
        assert src_root.is_dir(), f"missing plugin src root {src_root}"
        for py_path in sorted(src_root.rglob("*.py")):
            text = py_path.read_text(encoding="utf-8")
            tree = ast.parse(text, filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Subscript) and _has_parents_attr(node.value):
                    violations.append(f"{py_path.relative_to(ROOT)}:{node.lineno}")
                elif isinstance(node, ast.Attribute) and node.attr == "parents" and _is_file_dunder_expr(node.value):
                    violations.append(f"{py_path.relative_to(ROOT)}:{node.lineno}")
            for lineno, line in enumerate(text.splitlines(), 1):
                if "HERE.parent" in line:
                    violations.append(f"{py_path.relative_to(ROOT)}:{lineno}")
    assert violations == [], f"task-package parent escapes found: {violations}"


def test_all_extracted_entry_points_resolve_and_declare_roles():
    eval_entries = {ep.name: ep for ep in plugin_reference.installed("multivac_rsi.task_evaluations")}
    for ep_name, class_name in EXPECTED_TASK_EVALUATIONS.items():
        assert ep_name in eval_entries, f"missing entry point {ep_name!r}"
        entry = eval_entries[ep_name]
        assert task_evaluation.entry_role(entry) == "scorer", ep_name
        loaded = entry.load()
        assert loaded.__name__ == class_name, (ep_name, loaded)

    action_entries = {ep.name: ep for ep in plugin_reference.installed("multivac_rsi.task_actions")}
    assert "cua_rollout" in action_entries
    assert callable(action_entries["cua_rollout"].load())


def test_profile_and_catalog_loaders_use_explicit_package_root(tmp_path):
    # 1. OSWorld load_task_profile
    osw_runner = importlib.import_module("multivac_rsi_evals_osworld.runner")
    osw_pkg = tmp_path / "osw_pkg"
    shutil.copytree(TASK_PACKAGES / "osworld_harness/eval", osw_pkg / "eval")
    with pytest.raises(TypeError):
        osw_runner.load_task_profile("domains_n3_v1")  # type: ignore[call-arg]
    assert osw_runner.load_task_profile("domains_n3_v1", package_root=osw_pkg)["id"] == "domains_n3_v1"

    # 2. WildClaw _load_task_profile
    wcw_eval = importlib.import_module("multivac_rsi_evals_wildclaw.evaluation")
    wcw_pkg = tmp_path / "wcw_pkg"
    shutil.copytree(TASK_PACKAGES / "wildclawbench_openclaw/eval", wcw_pkg / "eval")
    with pytest.raises(TypeError):
        wcw_eval._load_task_profile("domains_n2_v1")  # type: ignore[call-arg]
    assert wcw_eval._load_task_profile("domains_n2_v1", package_root=wcw_pkg)["id"] == "domains_n2_v1"

    # 3. RoboCasa load_profile
    rc_eval = importlib.import_module("multivac_rsi_evals_robocasa.evaluation")
    rc_pkg = tmp_path / "rc_pkg"
    shutil.copytree(TASK_PACKAGES / "robocasa365_harness/eval", rc_pkg / "eval")
    with pytest.raises(TypeError):
        rc_eval.load_profile("atomic_seen_v1")  # type: ignore[call-arg]
    assert rc_eval.load_profile("atomic_seen_v1", package_root=rc_pkg)["profile_id"] == "atomic_seen_v1"

    # 4. MuBenchWeightsEvaluation catalog via explicit package_root
    mb_eval = importlib.import_module("multivac_rsi_evals_mubench.evaluation")
    mb_pkg = tmp_path / "mb_pkg"
    (mb_pkg / "eval").mkdir(parents=True)
    shutil.copyfile(TASK_PACKAGES / "mu_bench_minicpmo45/eval/catalog.json", mb_pkg / "eval/catalog.json")
    endpoint = tmp_path / "tts.json"
    endpoint.write_text("{\"ready\": true, \"base_url\": \"http://tts.example\"}", encoding="utf-8")
    ev = mb_eval.MuBenchWeightsEvaluation(
        image="example@sha256:" + "0" * 64,
        tts_endpoint=str(endpoint),
        asr_base_url="http://asr.example",
        text_driver={"kind": "openai_compatible", "base_url": "http://model.example/v1",
                     "model": "judge", "api_key_env": "RSI_DRIVER_KEY"},
        driver_transport={"kind": "budgeted_proxy", "bounds_plugin": "declared-api-limits",
                          "options": {"max_output_tokens": 100}},
        package_root=mb_pkg,
    )
    expected_catalog = json.loads((mb_pkg / "eval/catalog.json").read_text(encoding="utf-8"))
    assert ev.catalog == expected_catalog


def test_outer_harness_evaluators_share_base_settings_and_score_classes():
    osw_outer = importlib.import_module("multivac_rsi_evals_osworld.outer_harness_evaluation")
    wcw_outer = importlib.import_module("multivac_rsi_evals_wildclaw.outer_harness_evaluation")

    for mod in (osw_outer, wcw_outer):
        assert mod.OuterWorkerSettings is outer_harness_base.OuterWorkerSettings
        assert mod.OuterHarnessScore is outer_harness_base.OuterHarnessScore
        tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
        defined_classes = {node.name for node in tree.body if isinstance(node, ast.ClassDef)}
        assert "OuterWorkerSettings" not in defined_classes
        assert "OuterHarnessScore" not in defined_classes
