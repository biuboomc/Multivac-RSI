"""The set a WildClaw weights attempt is scored on shares no task with the final one.

A weights run makes tens of attempts, and every one of them is a training job
plus a pass over a task set with a card held for the whole pass. So the
attempts cannot be scored on ``domains_n2_v1``: that is the set the final arms
are measured on, and scoring every attempt on it would tune the weights against
the measurement that decides the run.

``gate_n1_v1`` is that attempt set -- one task from each of the six upstream
domains, the lowest-numbered one ``domains_n2_v1`` does not hold and the pinned
commit has a workspace root for. These tests hold the three properties that
make it usable: it is disjoint from the final set, it names no task the runner
cannot stage, and its stated rule is the rule that produced it. The last is
checked against the pinned upstream tree when that tree is staged, because a
selection rule nobody re-runs is a sentence rather than a rule.

The workspace root is in the rule because of what it cost: the pinned commit
has 60 task statements under ``tasks/`` and 57 roots under ``workspace/``, and
the rule first ran over the statements, so two of the six selected tasks had no
root. Both refusals landed four seconds into the first smoke of #15 on
2026-11-23 -- at startup, which is the good case, but only because the runner
stages the root before anything else.
"""
import importlib
import json
import os
import re
from pathlib import Path

import pytest

evaluation = importlib.import_module(
    "multivac_rsi_evals_wildclaw.evaluation")

PACKAGE = Path(evaluation.__file__).resolve().parents[1]
GATE = "gate_n1_v1"
FINAL = "domains_n2_v1"
DOMAINS = 6


def _raw(profile_id):
    name = evaluation._TASK_PROFILES[profile_id]
    return json.loads((PACKAGE / "eval" / name).read_text(encoding="utf-8"))


def test_the_gate_profile_loads_through_the_packages_own_loader():
    """It is a profile the evaluation can select, not just a file in eval/."""
    profile = evaluation._load_task_profile(GATE, package_root=PACKAGE)
    assert profile["id"] == GATE
    assert len(profile["task_paths"]) == DOMAINS
    assert profile["coverage"] == {"task_count": DOMAINS,
                                   "domain_counts": {domain: 1 for domain in
                                                     sorted({Path(path).parts[1]
                                                             for path in profile["task_paths"]})}}


def test_the_gate_and_the_final_split_share_no_task():
    gate = set(evaluation._load_task_profile(GATE, package_root=PACKAGE)["task_paths"])
    final = set(evaluation._load_task_profile(FINAL, package_root=PACKAGE)["task_paths"])
    assert len(gate) == DOMAINS and len(final) == 12
    assert not gate & final, sorted(gate & final)


#: Statements at the pinned commit with no ``workspace/<domain>/<task>`` root,
#: measured from the staged tree on 2026-11-23. ``all_tasks_v1`` lists them,
#: because it is the statement list; the runner cannot stage them.
NO_WORKSPACE_ROOT = ("tasks/01_Productivity_Flow/01_Productivity_Flow_task_1_arxiv_digest.md",
                     "tasks/05_Creative_Synthesis/05_Creative_Synthesis_task_1_match_report.md",
                     "tasks/05_Creative_Synthesis/05_Creative_Synthesis_task_4_video_notes.md")


def test_the_gate_names_no_task_whose_workspace_root_is_missing_upstream():
    """What the first smoke of #15 refused on, held without the tree staged.

    ``runner.task_input_manifest`` stages ``workspace/<domain>/<task>`` and
    raises "WildClaw task root is missing" when it is not there, before any
    lease. Three of the sixty statements have no root, and the gate rule --
    lowest-numbered task per domain outside the final split -- selected two of
    them, because it was re-run over the statement list. ``domains_n2_v1``
    holds none of the three, which is why thirty runs of the harness variants
    never saw this.
    """
    gate = set(evaluation._load_task_profile(GATE, package_root=PACKAGE)["task_paths"])
    assert not gate & set(NO_WORKSPACE_ROOT), sorted(gate & set(NO_WORKSPACE_ROOT))
    # And the final split, so a later edit of it is held to the same thing.
    final = set(evaluation._load_task_profile(FINAL, package_root=PACKAGE)["task_paths"])
    assert not final & set(NO_WORKSPACE_ROOT), sorted(final & set(NO_WORKSPACE_ROOT))
    # The statement list is allowed to carry them: it is what upstream ships.
    everything = set(evaluation._load_task_profile("all_tasks_v1", package_root=PACKAGE)["task_paths"])
    assert set(NO_WORKSPACE_ROOT) <= everything


def test_every_gate_task_is_one_of_the_pinned_upstream_tasks():
    """The 60-task profile is every non-template statement at the pinned commit."""
    gate = set(evaluation._load_task_profile(GATE, package_root=PACKAGE)["task_paths"])
    everything = set(evaluation._load_task_profile("all_tasks_v1", package_root=PACKAGE)["task_paths"])
    assert gate <= everything, sorted(gate - everything)


def test_the_gate_covers_every_domain_the_benchmark_has_exactly_once():
    gate = evaluation._load_task_profile(GATE, package_root=PACKAGE)["task_paths"]
    domains = [Path(path).parts[1] for path in gate]
    everything = {Path(path).parts[1] for path in
                  evaluation._load_task_profile("all_tasks_v1", package_root=PACKAGE)["task_paths"]}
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
    workspace = Path(staged) / "workspace"
    final = set(evaluation._load_task_profile(FINAL, package_root=PACKAGE)["task_paths"])
    derived = []
    for domain in sorted(path for path in tasks.iterdir() if path.is_dir()):
        for path in sorted(domain.glob("*.md"), key=lambda one: _task_number(one.name)):
            relative = "tasks/%s/%s" % (domain.name, path.name)
            if relative in final:
                continue
            # The root the runner stages, not the statement: three statements
            # at this commit have none, and a selection naming one of them
            # refuses the run.
            if not (workspace / domain.name / path.stem[len(domain.name) + 1:]).is_dir():
                continue
            derived.append(relative)
            break
    assert derived == list(evaluation._load_task_profile(GATE, package_root=PACKAGE)["task_paths"]), derived
    # The same tree says which statements have no root, so the pin above is
    # measured here rather than copied.
    absent = sorted("tasks/%s/%s.md" % (domain.name, path.stem)
                    for domain in sorted(one for one in tasks.iterdir() if one.is_dir())
                    for path in sorted(domain.glob("*.md"))
                    if domain.name != "tasks"
                    and not (workspace / domain.name / path.stem[len(domain.name) + 1:]).is_dir())
    assert absent == sorted(NO_WORKSPACE_ROOT), absent
