"""An external framework adapted once gives a group of evaluation plugins.

``lm-eval`` is the first group (docs/EVALUATION_PLUGIN_GROUPS.md): a run config
selects ``evaluation.plugin = "lm-eval"`` with its tasks as an option, or the
``lm-eval:<task>`` shorthand, and the task names come from the configuration
and the framework -- never from platform code. The library itself is a stub on
``PYTHONPATH`` here that scores from the candidate's bytes, so a candidate that
did not reach the framework shows up as the wrong number.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.host import Host
from multivac_rsi.run_config import RunConfig
from multivac_rsi import task_evaluation
from multivac_rsi.task_evaluation import load_task_evaluation, registered_roles
from multivac_rsi.task_package import load_task_package
from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
from site_examples import site_patch
from test_run_config import setup_config

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/run_configs/lm_eval_group_score.json"
IMAGE = "lm-eval-image@sha256:" + "b" * 64

_STUB_MAIN = r'''
import argparse, json, pathlib, sys
parser = argparse.ArgumentParser()
for flag in ("--model", "--model_args", "--tasks", "--output_path", "--limit", "--batch_size",
             "--num_fewshot", "--seed", "--device"):
    parser.add_argument(flag)
args, _ = parser.parse_known_args()
model = json.loads(args.model_args)
score = float((pathlib.Path(model["pretrained"]) / "weights.txt").read_text())
import os
if os.environ.get("STUB_ASSET_DIR"):  # data the lease received as an execution asset
    score += float((pathlib.Path(os.environ["STUB_ASSET_DIR"]) / "bonus.txt").read_text())
known = json.loads((pathlib.Path(__file__).parent / "known.json").read_text())
tasks = args.tasks.split(",")
if set(tasks) - set(known):
    print("unknown tasks", sorted(set(tasks) - set(known)), file=sys.stderr)
    sys.exit(2)
out = pathlib.Path(args.output_path) / "model"
out.mkdir(parents=True)
json.dump({"results": {task: {known[task]: score} for task in tasks},
           "configs": {task: {"test_split": "test"} for task in tasks},
           "n-samples": {task: {"original": 10, "effective": int(args.limit or 10)} for task in tasks}},
          open(out / "results_2026-11-16.json", "w"))
'''

_STUB_TASKS = r'''
import json, pathlib
class TaskManager:
    def __init__(self, *args, **kwargs):
        known = json.loads((pathlib.Path(__file__).parents[1] / "known.json").read_text())
        self.all_tasks = sorted(known)
'''


def _stub_library(root: Path) -> Path:
    """A stand-in lm_eval: two tasks, each with its own metric key."""
    package = root / "stub" / "lm_eval"
    (package / "tasks").mkdir(parents=True, exist_ok=True)
    (package / "__init__.py").write_text("")
    (package / "__main__.py").write_text(_STUB_MAIN)
    (package / "tasks/__init__.py").write_text(_STUB_TASKS)
    (package / "known.json").write_text(json.dumps({"mc_demo": "acc,none",
                                                    "gen_demo": "exact_match,strict-match"}))
    return root / "stub"


def _options(tmp_path, **changes):
    stub = _stub_library(tmp_path)
    options = {
        "tasks": ["mc_demo", "gen_demo"],
        "metrics": [{"id": "mc_demo.acc,none", "direction": "maximize"},
                    {"id": "gen_demo.exact_match,strict-match", "direction": "maximize"}],
        "image": IMAGE,
        "python": sys.executable,
        "lm_eval": {"model": "hf", "limit": 4, "batch_size": 1, "seed": 23},
        "env": {"PYTHONPATH": str(stub)},
        "lease": {"gpu": 0, "cpu": 1, "mem_gb": 1, "timeout_s": 120},
        "timeout_s": 60,
        "ready_timeout_s": 60,
    }
    options.update(changes)
    return options


def _package(tmp_path, score="0.625"):
    path, _raw = setup_config(tmp_path)
    config = RunConfig.load(path)
    model = config.package / "model"
    model.mkdir()
    (model / "weights.txt").write_text(score)
    return config, load_task_package(config.package)


def _setup(tmp_path, plugin="lm-eval", **changes):
    options = _options(tmp_path, **changes)
    return ConfiguredTaskSetup(evaluation={"plugin": plugin, "options": options},
                               references={"base": {"from": "package:model", "as": "final_model"}})


# Name resolution ------------------------------------------------------------

def test_the_group_is_a_registered_scorer():
    assert registered_roles()["lm-eval"] == "scorer"
    plugin = load_task_evaluation("lm-eval", {"tasks": ["anything"], "image": IMAGE,
                                              "metrics": ["anything.acc,none"]})
    assert type(plugin).__name__ == "LmEvalTaskGroup"
    assert plugin.tasks == ("anything",)


def test_member_shorthand_resolves_to_the_group_with_the_task_option():
    entry, options = task_evaluation.resolve_task_evaluation("lm-eval:mc_demo", {"image": IMAGE})
    assert entry.name == "lm-eval" and options == {"image": IMAGE, "tasks": ["mc_demo"]}
    entry, options = task_evaluation.resolve_task_evaluation("lm-eval:mc_demo,gen_demo", {})
    assert options["tasks"] == ["mc_demo", "gen_demo"]
    # A plain name and a configured reference pass through untouched.
    entry, options = task_evaluation.resolve_task_evaluation("lm-eval", {"tasks": ["x"]})
    assert entry.name == "lm-eval" and options == {"tasks": ["x"]}
    plugin = load_task_evaluation("lm-eval:mc_demo", {"image": IMAGE, "metrics": ["mc_demo.acc,none"]})
    assert plugin.tasks == ("mc_demo",)


@pytest.mark.parametrize("name,options,message", [
    ("lm-eval:mc_demo", {"tasks": ["gen_demo"]}, "both"),
    ("rsibench-gpqa-weights:diamond", {}, "not a group"),
    ("lm-eval:", {}, "names no member"),
    ("no-such-group:task", {}, "not registered"),
])
def test_member_shorthand_refusals(name, options, message):
    with pytest.raises(ValueError, match=message):
        task_evaluation.resolve_task_evaluation(name, options)


def test_the_option_check_before_launch_reads_the_shorthand():
    from multivac_rsi.run_config import _check_task_evaluation_options
    _check_task_evaluation_options({"evaluation": {"plugin": "lm-eval:mc_demo", "options": {"image": IMAGE}}})
    with pytest.raises(ValueError, match="do not fit"):
        _check_task_evaluation_options({"evaluation": {"plugin": "lm-eval:mc_demo",
                                                       "options": {"imaeg": IMAGE}}})


# Configuration ----------------------------------------------------------------

@pytest.mark.parametrize("changes,message", [
    ({"tasks": []}, "at least one task"),
    ({"tasks": ["ok", "bad name"]}, "task names"),
    ({"image": "lm-eval:latest"}, "digest"),
    ({"metrics": "acc"}, "metrics"),
    ({"lm_eval": {"pretrained": "/elsewhere"}}, "unknown native lm-eval runtime fields"),
    ({"lm_eval": {"model_args": {"pretrained": "/elsewhere"}}}, "pretrained"),
    ({"execution": "remote"}, "execution"),
    ({"lease": {"timeout_s": 30}}, "shorter"),
    ({"score_only": True}, "baseline_reference"),
])
def test_invalid_group_options_are_refused_at_construction(tmp_path, changes, message):
    with pytest.raises((ValueError, RuntimeError), match=message):
        load_task_evaluation("lm-eval", _options(tmp_path, **changes))


def test_prepare_builds_the_framework_target_from_configuration(tmp_path):
    config, package = _package(tmp_path)
    setup = _setup(tmp_path)
    prepared = setup.prepare_package(package)
    target = prepared.host.run_intent.evaluation
    assert target["adapter"] == "lm_eval_harness" and target["suite"] == "mc_demo,gen_demo"
    assert target["modality"] == "llm" and target["candidate_kind"] == "final_model"
    assert [m["id"] for m in target["metrics"]] == ["mc_demo.acc,none", "gen_demo.exact_match,strict-match"]
    runtime = target["evaluator_runtime"]
    assert runtime["image"] == IMAGE and runtime["limit"] == 4 and "fingerprint" in runtime
    execution = runtime["execution"]
    assert execution["transport"] == "compute" and execution["lease"]["image"] == IMAGE
    assert execution["lease"]["role"] == "heval" and execution["python"] == sys.executable
    from multivac_rsi.evaluation_execution import runtime_source_identity
    # The group's own package travels with multivac_rsi and is pinned by the same digest.
    assert list(execution["runtime_packages"]) == ["multivac_rsi_evals_frameworks"]
    assert execution["runtime_source_sha256"] == runtime_source_identity(["multivac_rsi_evals_frameworks"])
    # Every runtime option is in the protocol fingerprint.
    other = _setup(tmp_path, lm_eval={"model": "hf", "limit": 5, "batch_size": 1, "seed": 23})
    other_target = other.prepare_package(load_task_package(config.package)).host.run_intent.evaluation
    assert other_target["evaluator_runtime"]["fingerprint"] != runtime["fingerprint"]
    assert setup.capability_check["unchecked"] == []
    assert {row["role"] for row in setup.capability_check["checked"]} == {"gate"}


def test_task_index_from_the_framework_is_checked_before_any_lease(tmp_path):
    from multivac_rsi_evals_frameworks.lm_eval_group import list_tasks
    stub = _stub_library(tmp_path / "lib")
    index = list_tasks(sys.executable, env={"PYTHONPATH": str(stub)})
    assert index["library"] == "lm_eval" and index["tasks"] == ["gen_demo", "mc_demo"]
    path = tmp_path / "index.json"
    path.write_text(json.dumps(index))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    _config, package = _package(tmp_path)
    good = _setup(tmp_path, task_index={"path": str(path), "sha256": digest})
    assert good.prepare_package(package).host.run_intent.evaluation["suite"] == "mc_demo,gen_demo"
    unknown = _setup(tmp_path, tasks=["mc_demo", "absent_task"], metrics=["mc_demo.acc,none"],
                     task_index={"path": str(path), "sha256": digest})
    with pytest.raises(ValueError, match="absent_task"):
        unknown.prepare_package(package)
    drifted = _setup(tmp_path, task_index={"path": str(path), "sha256": "0" * 64})
    with pytest.raises(ValueError, match="task index"):
        drifted.prepare_package(package)


def test_capabilities_are_declared_once_for_the_group(tmp_path):
    plugin = load_task_evaluation("lm-eval", _options(tmp_path))
    capabilities = plugin.evaluation_capabilities()
    assert capabilities.name == "lm_eval_harness" and capabilities.modalities == frozenset({"llm"})
    assert plugin.evaluation_fields()["adapter"] == capabilities.name
    from multivac_rsi.evaluation_preflight import check_targets
    with pytest.raises(Exception, match="unsupported modality=vlm"):
        check_targets([("gate", {"adapter": "lm_eval_harness", "modality": "vlm",
                                 "candidate_kind": "final_model", "feedback": "aggregate"})], plugin)


# Scoring -------------------------------------------------------------------

def _score_only(tmp_path, setup, package, config):
    prepared = setup.prepare_package(package)
    host = Host.from_task_package(prepared, LocalProcessBackend(tmp_path / "units"), config.run_dir,
                                  defer_evaluation=True)
    try:
        setup.prepare_agent(host, prepared)
        report = setup.run_agentless(host, prepared)
        return host, report, setup.finalize(host, prepared, report)
    finally:
        host.close()
        setup.close(host)


def test_a_score_only_run_scores_the_reference_through_a_compute_lease(tmp_path):
    config, package = _package(tmp_path, score="0.625")
    setup = _setup(tmp_path, score_only=True, baseline_reference="base")
    assert setup.plugin.agentless is True
    host, report, final = _score_only(tmp_path, setup, package, config)
    assert report["ok"] is True and report["stop"] == "references_scored"
    assert final["ok"] is True and final["score_only"] is True
    assert final["metrics"] == {"base": {"mc_demo.acc,none": 0.625,
                                         "gen_demo.exact_match,strict-match": 0.625}}
    events = host.trajectory_journal().path.read_text()
    assert "evaluation_compute_released" in events


def test_the_shorthand_scores_one_member(tmp_path):
    config, package = _package(tmp_path, score="0.25")
    options = _options(tmp_path, score_only=True, baseline_reference="base", metrics=["gen_demo.exact_match,strict-match"])
    options.pop("tasks")
    setup = ConfiguredTaskSetup(evaluation={"plugin": "lm-eval:gen_demo", "options": options},
                                references={"base": {"from": "package:model", "as": "final_model"}})
    _host, _report, final = _score_only(tmp_path, setup, package, config)
    assert final["metrics"] == {"base": {"gen_demo.exact_match,strict-match": 0.25}}


def test_a_task_the_framework_does_not_know_fails_the_score_not_the_platform(tmp_path):
    config, package = _package(tmp_path)
    setup = _setup(tmp_path, score_only=True, baseline_reference="base", tasks=["not_a_task"], metrics=["not_a_task.acc,none"])
    _host, report, final = _score_only(tmp_path, setup, package, config)
    assert report["ok"] is False and final["ok"] is False
    assert final["references"]["base"]["status"] == "failed"


def test_without_score_only_the_group_is_an_ordinary_agent_scorer(tmp_path):
    plugin = load_task_evaluation("lm-eval", _options(tmp_path))
    assert getattr(plugin, "agentless", False) is False


# The shipped example ----------------------------------------------------------

def test_the_shipped_example_passes_the_plugin_preflight(monkeypatch):
    config = RunConfig.load(EXAMPLE, overlay=site_patch(EXAMPLE))
    # The launch check requires the Driver's key variable in the controller's
    # environment (multivac_rsi.launch_readiness); a value stands in for it here.
    from multivac_rsi.agent_process import AgentProcessSpec
    from multivac_rsi.config_snapshot import thaw_json
    key = AgentProcessSpec.from_mapping(thaw_json(config.agent)).driver.api_key_env
    if key:
        monkeypatch.setenv(key, "driver-key-for-the-check")
    findings = {}
    config.check_plugins(findings)
    capability = findings["evaluation_capabilities"]
    assert capability["unchecked"] == [] and capability["checked"][0]["adapter"] == "lm_eval_harness"
    evaluation = dict(config.task_setup_options["evaluation"])
    assert evaluation["plugin"] == "lm-eval"
    assert evaluation["options"]["score_only"] is True


def test_no_benchmark_name_is_written_into_the_group_code():
    source = (ROOT / "plugins/multivac-rsi-evals-frameworks/src/multivac_rsi_evals_frameworks/lm_eval_group.py").read_text(encoding="utf-8")
    source += (ROOT / "plugins/multivac-rsi-evals-frameworks/src/multivac_rsi_evals_frameworks/framework_group.py").read_text(encoding="utf-8")
    example = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    for task in example["task_setup"]["options"]["evaluation"]["options"]["tasks"]:
        assert task not in source


# Assets: framework data that travels into the lease --------------------------

def _asset(tmp_path, bonus="0.25"):
    from multivac_rsi.evaluation_execution import _identity
    cache = tmp_path / "offline-cache"
    cache.mkdir(exist_ok=True)
    (cache / "bonus.txt").write_text(bonus)
    return {"cache": {"source": str(cache), "sha256": _identity(cache)}}


def test_an_asset_reaches_the_lease_and_its_binding_is_expanded_there(tmp_path):
    config, package = _package(tmp_path, score="0.5")
    setup = _setup(tmp_path, score_only=True, baseline_reference="base", assets=_asset(tmp_path),
                   env={"PYTHONPATH": str(_stub_library(tmp_path)), "STUB_ASSET_DIR": "{asset:cache}"})
    _host, _report, final = _score_only(tmp_path, setup, package, config)
    assert final["metrics"] == {"base": {"mc_demo.acc,none": 0.75,
                                         "gen_demo.exact_match,strict-match": 0.75}}


def test_an_asset_whose_bytes_moved_is_refused_before_any_lease(tmp_path):
    config, package = _package(tmp_path)
    assets = _asset(tmp_path)
    (tmp_path / "offline-cache/bonus.txt").write_text("0.9")
    setup = _setup(tmp_path, score_only=True, baseline_reference="base", assets=assets)
    with pytest.raises(ValueError, match="asset cache"):
        setup.prepare_package(package)


def test_assets_need_the_compute_transport(tmp_path):
    with pytest.raises(ValueError, match="assets"):
        load_task_evaluation("lm-eval", _options(tmp_path, execution="local", assets=_asset(tmp_path)))
