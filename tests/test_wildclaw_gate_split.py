"""The set a WildClaw weights attempt is scored on shares no task with the final one.

A weights run makes tens of attempts, and every one of them is a training job
plus a pass over a task set with a card held for the whole pass. So the
attempts cannot be scored on ``domains_n2_v1``: that is the set the final arms
are measured on, and scoring every attempt on it would tune the weights against
the measurement that decides the run.

``gate_n1_v1`` is that attempt set -- one task from each of the six upstream
domains, the lowest-numbered one ``domains_n2_v1`` does not hold. These tests
hold the two properties that make it usable: it is disjoint from the final set,
and its stated rule is the rule that produced it. The second is checked against
the pinned upstream tree when that tree is staged, because a selection rule
nobody re-runs is a sentence rather than a rule.
"""
import importlib
import json
import os
import re
from pathlib import Path

import pytest

evaluation = importlib.import_module(
    "examples.task_packages.wildclawbench_openclaw.adapters.evaluation")

PACKAGE = Path(evaluation.__file__).resolve().parents[1]
GATE = "gate_n1_v1"
FINAL = "domains_n2_v1"
DOMAINS = 6


def _raw(profile_id):
    name = evaluation._TASK_PROFILES[profile_id]
    return json.loads((PACKAGE / "eval" / name).read_text(encoding="utf-8"))


def test_the_gate_profile_loads_through_the_packages_own_loader():
    """It is a profile the evaluation can select, not just a file in eval/."""
    profile = evaluation._load_task_profile(GATE)
    assert profile["id"] == GATE
    assert len(profile["task_paths"]) == DOMAINS
    assert profile["coverage"] == {"task_count": DOMAINS,
                                   "domain_counts": {domain: 1 for domain in
                                                     sorted({Path(path).parts[1]
                                                             for path in profile["task_paths"]})}}


def test_the_gate_and_the_final_split_share_no_task():
    gate = set(evaluation._load_task_profile(GATE)["task_paths"])
    final = set(evaluation._load_task_profile(FINAL)["task_paths"])
    assert len(gate) == DOMAINS and len(final) == 12
    assert not gate & final, sorted(gate & final)


def test_every_gate_task_is_one_of_the_pinned_upstream_tasks():
    """The 60-task profile is every non-template task at the pinned commit."""
    gate = set(evaluation._load_task_profile(GATE)["task_paths"])
    everything = set(evaluation._load_task_profile("all_tasks_v1")["task_paths"])
    assert gate <= everything, sorted(gate - everything)


def test_the_gate_covers_every_domain_the_benchmark_has_exactly_once():
    gate = evaluation._load_task_profile(GATE)["task_paths"]
    domains = [Path(path).parts[1] for path in gate]
    everything = {Path(path).parts[1] for path in
                  evaluation._load_task_profile("all_tasks_v1")["task_paths"]}
    assert sorted(domains) == sorted(everything)
    assert len(set(domains)) == len(domains)


def test_the_three_profiles_pin_the_same_upstream_revision():
    pins = {profile_id: (_raw(profile_id)["upstream"]["git_commit"],
                         _raw(profile_id)["upstream"].get("dataset_revision"))
            for profile_id in (GATE, FINAL, "all_tasks_v1")}
    assert len(set(pins.values())) == 1, pins


def test_the_gate_eval_profile_is_appended_so_the_harness_runs_keep_their_positions():
    """``eval_levels.sealed_by_position`` reads order, so order is not free."""
    manifest = json.loads((PACKAGE / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["eval_profiles"][:2] == ["eval/profile_domains_n2_eval_v1.json",
                                             "eval/profile_all_tasks_eval_v1.json"]
    assert manifest["eval_profiles"][2] == "eval/profile_gate_n1_eval_v1.json"
    profile = json.loads((PACKAGE / "eval/profile_gate_n1_eval_v1.json").read_text(encoding="utf-8"))
    assert profile["official_eval"]["dataset_order"] == GATE
    assert profile["official_eval"]["n_tasks"] == DOMAINS
    assert profile["locked_interfaces"]["task_profile"] == GATE


# ----------------------------------------- the rule, re-run against the source
def _task_number(name):
    found = re.search(r"_task_([0-9]+)_", name)
    assert found, name
    return int(found.group(1))


def test_the_stated_selection_rule_produces_exactly_this_selection():
    """Re-derive the gate set from the pinned tree: a rule nobody re-runs is prose."""
    staged = os.environ.get("RSI_WILDCLAW_SOURCE")
    if not staged:
        pytest.skip("set RSI_WILDCLAW_SOURCE to the staged upstream tree to re-derive the rule")
    tasks = Path(staged) / "tasks"
    final = set(evaluation._load_task_profile(FINAL)["task_paths"])
    derived = []
    for domain in sorted(path for path in tasks.iterdir() if path.is_dir()):
        for path in sorted(domain.glob("*.md"), key=lambda one: _task_number(one.name)):
            relative = "tasks/%s/%s" % (domain.name, path.name)
            if relative in final:
                continue
            derived.append(relative)
            break
    assert derived == list(evaluation._load_task_profile(GATE)["task_paths"]), derived
