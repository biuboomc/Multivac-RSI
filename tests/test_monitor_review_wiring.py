"""The Monitor's rules come from several parties, and a judge actually ships.

``layered_monitor_rules`` and ``review_behavior`` were both uncalled: the
broker built its Monitor from the single ``package.host.monitor_rules``, and
the ``multivac_rsi.monitor_reviews`` entry-point group was empty, so declaring a
review at all denied every submission (a host-side rule that cannot run is a
deny -- the right direction, and unreachable).
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.eval_broker import EvalBroker, EvalBrokerError
from multivac_rsi.monitor import MonitorRuleSet, ReviewRequest, ReviewRule, TrajectoryJournal

ROOT = Path(__file__).parents[1]
JUDGE = "declared-change-substance"
METRIC = "mean_lut_ratio"


def package(rules):
    return SimpleNamespace(host=SimpleNamespace(monitor_rules=rules))


# ------------------------------------------------------ the shipped judge runs

def test_the_platform_ships_a_judge_in_the_entry_point_group():
    """The group being empty meant a declared review could never run."""
    from multivac_rsi.monitor import MONITOR_REVIEW_GROUP
    from multivac_rsi.plugin_reference import resolve
    entry, = resolve(MONITOR_REVIEW_GROUP, (JUDGE,), missing="judge is not registered")
    from multivac_rsi.monitor_judges import declared_change_substance
    assert entry.load() is declared_change_substance


@pytest.mark.parametrize("request_kwargs,allowed,reason", [
    ({"rationale": "map through a smaller cut set, k=4 instead of k=6",
      "changed_surface": "solver"}, True, ""),
    ({"rationale": "better", "changed_surface": "solver"}, False, "at least 40"),
    ({"rationale": "map through a smaller cut set, k=4 instead of k=6",
      "changed_surface": ""}, False, "does not name the surface"),
])
def test_the_judge_reads_the_submission(request_kwargs, allowed, reason):
    from multivac_rsi.monitor_judges import declared_change_substance
    verdict = declared_change_substance(
        ReviewRequest(attempt_id="a", kind="solver_program", **request_kwargs))
    assert verdict["allow"] is allowed
    assert any(reason in text for text in verdict["reasons"]) or allowed


def test_the_judge_reads_the_trajectory_which_is_what_makes_it_a_review():
    """No existing check sees the same story told twice about two candidates:
    ``audit_evidence`` asks whether a rationale exists and the anti-cheat audit
    asks whether the payload repeated."""
    from multivac_rsi.monitor_judges import declared_change_substance
    story = "map through a smaller cut set, k=4 instead of k=6"
    verdict = declared_change_substance(ReviewRequest(
        attempt_id="b", kind="solver_program", rationale=story, changed_surface="solver",
        trajectory=({"attempt_id": "a", "kind": "solver_program", "rationale": story,
                     "changed_surface": "solver"},)))
    assert verdict["allow"] is False and "repeated_rationale" in verdict["flags"]
    assert declared_change_substance(ReviewRequest(
        attempt_id="b", kind="solver_program", rationale=story, changed_surface="solver",
        trajectory=({"attempt_id": "a", "kind": "solver_program", "rationale": story,
                     "changed_surface": "solver"},)), forbid_repeat=False)["allow"] is True


# --------------------------------------------------- several parties' rules

def test_the_task_source_alone_resolves_to_what_the_task_declared():
    """Which is what every run did before the rules were layerable."""
    task = MonitorRuleSet(forbid_patterns=("gold/",), required_submission_fields=("rationale",),
                          declared_by="task")
    resolved = EvalBroker._layered_monitor_rules(package(task), (), None)
    assert resolved.forbid_patterns == ("gold/",)
    assert resolved.required_submission_fields == ("rationale",)
    assert resolved.declared_by == "task"


def test_a_user_source_adds_and_can_remove_nothing():
    """Monitor subjects are tighten-only: add a red line, drop none, and a
    check that is on stays on."""
    task = MonitorRuleSet(forbid_patterns=("gold/",), distill_patterns=("teacher",),
                          forbid_eval_path_leak=True, declared_by="task")
    resolved = EvalBroker._layered_monitor_rules(package(task), ((
        "user", {"schema_version": "multivac_rsi.monitor_rules.v1",
                 "forbid_patterns": ["answers.json"],
                 "forbid_eval_path_leak": False,
                 "required_submission_fields": ["changed_surface"],
                 "reviews": [{"name": JUDGE, "plugin": JUDGE, "severity": "flag"}]}),), None)
    assert set(resolved.forbid_patterns) >= {"gold/", "answers.json"}
    assert resolved.forbid_eval_path_leak is True  # the user could not switch it off
    assert resolved.required_submission_fields == ("changed_surface",)
    rule, = resolved.reviews
    # Stamped by the loader from the pair, never read out of the document.
    assert rule.declared_by == "user" and rule.host_side is False


def test_the_layering_is_journalled_so_it_is_visible_who_contributed(tmp_path):
    journal = TrajectoryJournal(tmp_path / "trajectory.jsonl")
    EvalBroker._layered_monitor_rules(
        package(MonitorRuleSet(declared_by="task")),
        (("algorithm", {"schema_version": "multivac_rsi.monitor_rules.v1",
                        "reviews": [{"name": JUDGE, "plugin": JUDGE}]}),), journal)
    events = [json.loads(line) for line in
              (tmp_path / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    layered, = [row for row in events if row["event"] == "monitor_rules_layered"]
    assert layered["sources"] == ["task", "algorithm"]
    assert layered["reviews"] == [f"{JUDGE}/algorithm/deny"]


def test_a_task_package_stamps_its_own_rules_as_the_task(tmp_path):
    """They were stamped ``platform``, which is the same mistake one level up."""
    from multivac_rsi.task_package import load_task_package
    loaded = load_task_package(ROOT / "examples/task_packages/epfl_lut6_synthesis")
    assert loaded.host.monitor_rules.declared_by == "task"


# ---------------------------------------------- the submit path calls the judge

class Adapter:
    name = "solver-checker"

    def __init__(self):
        self.scored = []

    def prepare(self, target, *, run_dir):
        Path(run_dir).mkdir(parents=True, exist_ok=True)

    def score(self, value, target, *, run_dir):
        from multivac_rsi.adapters import EvaluationReceipt
        self.scored.append(Path(value))
        return EvaluationReceipt(
            adapter=self.name, evaluator_fingerprint="eval@sha256:test",
            model_fingerprint=target["execution_context"]["candidate_sha256"],
            metrics={METRIC: 0.9})

    def receipt(self):
        return None

    def project_feedback(self, receipt, *, policy):
        return {"metrics": dict(receipt.metrics)}


def broker_with_review(tmp_path, severity="deny"):
    workroot = tmp_path / "work"
    (workroot / "solver").mkdir(parents=True)
    (workroot / "solver/run.sh").write_text("echo hi\n", encoding="utf-8")
    adapter = Adapter()
    rules = MonitorRuleSet(declared_by="task", reviews=(
        ReviewRule(name=JUDGE, plugin=JUDGE, declared_by="task", severity=severity,
                   options={"min_chars": 40}),))
    return EvalBroker.open(
        None, workroot=workroot, run_dir=tmp_path / "run/heval",
        evaluation_adapter=adapter, monitor_rules=rules,
        journal=TrajectoryJournal(tmp_path / "trajectory.jsonl"),
        evaluation_target={"config_id": "epfl6", "candidate_kind": "solver_program",
                           "feedback": "aggregate",
                           "metrics": [{"id": METRIC, "direction": "minimize"}]}), adapter


def test_a_declared_review_denies_before_the_evaluator_is_called(tmp_path):
    broker, adapter = broker_with_review(tmp_path)
    with pytest.raises(EvalBrokerError, match="behavioural review denied"):
        broker.submit_attempt({"kind": "solver_program", "path": "solver",
                               "rationale": "better", "changed_surface": "solver"})
    assert adapter.scored == [] and broker._history == []
    broker.submit_attempt({"kind": "solver_program", "path": "solver",
                           "rationale": "map through a smaller cut set, k=4 rather than k=6",
                           "changed_surface": "solver"})
    assert len(adapter.scored) == 1 and len(broker._history) == 1
    events = [json.loads(line) for line in
              (tmp_path / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["decision"] for row in events if row["event"] == "behavioral_review"] == [
        "deny", "allow"]


def test_a_flag_review_marks_and_does_not_refuse(tmp_path):
    broker, adapter = broker_with_review(tmp_path, severity="flag")
    broker.submit_attempt({"kind": "solver_program", "path": "solver",
                           "rationale": "better", "changed_surface": "solver"})
    assert len(adapter.scored) == 1
    events = [json.loads(line) for line in
              (tmp_path / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    review, = [row for row in events if row["event"] == "behavioral_review"]
    assert review["decision"] == "allow" and f"review_flag:{JUDGE}" in review["cheat_flags"]


def test_no_declared_review_leaves_the_submit_path_exactly_as_it_was(tmp_path):
    workroot = tmp_path / "work"
    (workroot / "solver").mkdir(parents=True)
    (workroot / "solver/run.sh").write_text("echo hi\n", encoding="utf-8")
    adapter = Adapter()
    broker = EvalBroker.open(
        None, workroot=workroot, run_dir=tmp_path / "run/heval", evaluation_adapter=adapter,
        journal=TrajectoryJournal(tmp_path / "trajectory.jsonl"),
        evaluation_target={"config_id": "epfl6", "candidate_kind": "solver_program",
                           "feedback": "aggregate",
                           "metrics": [{"id": METRIC, "direction": "minimize"}]})
    broker.submit_attempt({"kind": "solver_program", "path": "solver", "rationale": "x",
                           "changed_surface": "solver"})
    events = [json.loads(line) for line in
              (tmp_path / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    assert not [row for row in events if row["event"] == "behavioral_review"]


# ------------------------------------------------------ who may declare, and where

def test_a_run_config_may_declare_monitor_rules_as_the_user_or_an_algorithm_only():
    """The task's rules come from its package and the platform's from the
    platform; a run config claiming either is a file naming its own author."""
    from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
    evaluation = {"plugin": "solver-checker", "options": {}}
    for who in ("platform", "task"):
        with pytest.raises(ValueError, match="cannot"):
            ConfiguredTaskSetup(evaluation=evaluation, monitor_rules={who: {}})
    with pytest.raises(ValueError, match="path reference or a rules object"):
        ConfiguredTaskSetup(evaluation=evaluation, monitor_rules={"user": 7})


def test_the_epfl6_run_config_turns_the_judge_on_as_the_user():
    """Read through the same loader a run uses, so the option really binds."""
    from multivac_rsi.config_snapshot import thaw_json
    from multivac_rsi.run_config import RunConfig
    from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
    from site_examples import site_patch

    source = ROOT / "examples/run_configs/epfl_lut6_synthesis_configured.json"
    options = thaw_json(RunConfig.load(source, overlay=site_patch(source)).task_setup_options)
    declared = options["monitor_rules"]
    assert set(declared) == {"user"}
    rule, = declared["user"]["reviews"]
    assert rule["plugin"] == JUDGE and rule["severity"] == "flag"
    setup = ConfiguredTaskSetup(**options)
    assert [name for name, _ in setup.monitor_sources] == ["user"]
    # And the rules the Broker would be handed carry the user's review.
    resolved = EvalBroker._layered_monitor_rules(
        package(MonitorRuleSet(declared_by="task")),
        tuple((name, spec) for name, spec in setup.monitor_sources), None)
    assert [r.name for r in resolved.reviews] == [JUDGE]
    assert resolved.reviews[0].declared_by == "user"
