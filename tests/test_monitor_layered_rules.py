"""An algorithm may add monitor rules on top of the task's, and weaken none."""
from __future__ import annotations

import json

import pytest

from multivac_rsi.declarations import Declarer, RunMode
from multivac_rsi.monitor import (
    DEFAULT_FORBIDDEN_PATTERNS,
    MONITOR_REVIEW_GROUP,
    MethodSubmission,
    Monitor,
    MonitorDecision,
    MonitorRuleSet,
    ReviewRequest,
    ReviewRule,
    ReviewVerdict,
    TrajectoryJournal,
    layered_monitor_rules,
    load_monitor_rules,
    load_review_rules,
)

TASK_RULES = {
    "forbid_patterns": ["/heval", "gold.json"],
    "required_submission_fields": ["rationale"],
    "reviews": [{"name": "task_review", "plugin": "judge.task"}],
}


def request(attempt_id: str = "a001", **kwargs) -> ReviewRequest:
    return ReviewRequest(attempt_id=attempt_id, kind="weights",
                         rationale="tried a smaller learning rate", **kwargs)


# ------------------------------------------------- plural, labelled sources
def test_rules_can_come_from_several_parties_at_once():
    algorithm = {"extra_forbid_patterns": ["my_own_marker"],
                 "required_submission_fields": ["method_id"],
                 "reviews": [{"name": "alg_review", "plugin": "judge.alg"}]}
    rules, ledger = layered_monitor_rules(
        [(Declarer.TASK, TASK_RULES), (Declarer.ALGORITHM, algorithm)])
    assert "gold.json" in rules.forbid_patterns
    assert "my_own_marker" in rules.forbid_patterns
    assert set(rules.required_submission_fields) == {"rationale", "method_id"}
    assert [r.name for r in rules.reviews] == ["task_review", "alg_review"]
    assert ledger.algorithm_overrides() == ()


def test_each_rule_is_stamped_with_the_party_that_supplied_it():
    rules, _ = layered_monitor_rules(
        [(Declarer.TASK, TASK_RULES),
         (Declarer.ALGORITHM, {"reviews": [{"name": "alg", "plugin": "judge.alg"}]})])
    by_name = {r.name: r for r in rules.reviews}
    assert by_name["task_review"].declared_by == "task"
    assert by_name["alg"].declared_by == "algorithm"
    assert by_name["task_review"].host_side and not by_name["alg"].host_side


def test_a_rule_file_cannot_claim_its_own_author():
    with pytest.raises(ValueError, match="nothing reads"):
        load_monitor_rules({"declared_by": "platform"})
    with pytest.raises(ValueError, match="nothing reads"):
        load_review_rules([{"name": "x", "plugin": "p", "declared_by": "platform"}])


def test_no_sources_is_the_platform_default():
    rules, ledger = layered_monitor_rules([])
    assert rules == MonitorRuleSet.defaults()
    assert ledger.resolve_all() == {}


# ------------------------------------------- an algorithm cannot weaken a rule
def test_an_algorithm_cannot_switch_a_check_off():
    weakening = {"forbid_eval_path_leak": False, "forbid_distill_stronger": False}
    rules, _ = layered_monitor_rules(
        [(Declarer.TASK, TASK_RULES), (Declarer.ALGORITHM, weakening)])
    assert rules.forbid_eval_path_leak and rules.forbid_distill_stronger


def test_an_algorithm_cannot_drop_a_red_line():
    rules, _ = layered_monitor_rules(
        [(Declarer.PLATFORM, {"forbid_patterns": list(DEFAULT_FORBIDDEN_PATTERNS)}),
         (Declarer.ALGORITHM, {"forbid_patterns": ["nothing_at_all"]})])
    for pattern in DEFAULT_FORBIDDEN_PATTERNS:
        assert pattern in rules.forbid_patterns


def test_an_algorithm_cannot_drop_a_required_field():
    rules, _ = layered_monitor_rules(
        [(Declarer.TASK, {"required_submission_fields": ["rationale", "changed_surface"]}),
         (Declarer.ALGORITHM, {"required_submission_fields": []})])
    assert set(rules.required_submission_fields) == {"rationale", "changed_surface"}


def test_the_order_still_holds_in_unrestricted_mode():
    rules, ledger = layered_monitor_rules(
        [(Declarer.USER, {"forbid_patterns": ["user_marker"]}),
         (Declarer.ALGORITHM, {"forbid_eval_path_leak": False})],
        mode=RunMode.UNRESTRICTED)
    assert rules.forbid_eval_path_leak
    assert ledger.algorithm_overrides() == ()


def test_merged_with_tightens_rather_than_taking_the_other_sides_booleans():
    strict = MonitorRuleSet(forbid_patterns=("/heval",), forbid_eval_path_leak=True,
                            forbid_distill_stronger=True)
    lax = MonitorRuleSet(forbid_patterns=("other",), forbid_eval_path_leak=False,
                         forbid_distill_stronger=False)
    merged = strict.merged_with(lax)
    assert merged.forbid_eval_path_leak and merged.forbid_distill_stronger, (
        "merged_with used to take the other set's booleans outright")
    assert set(merged.forbid_patterns) >= {"/heval", "other"}
    assert strict.merged_with(None) is strict


def test_a_layered_set_still_enforces_the_patterns_it_resolved_to(tmp_path):
    rules, _ = layered_monitor_rules(
        [(Declarer.TASK, TASK_RULES),
         (Declarer.ALGORITHM, {"extra_forbid_patterns": ["my_own_marker"]})])
    monitor = Monitor(rules=rules)
    for text in ("gold.json", "my_own_marker"):
        report = monitor.approve_method(MethodSubmission(
            attempt_id="a1", kind="weights", workroot=tmp_path, payload_path=None,
            declared_text=f"read {text} first"))
        assert report.decision is MonitorDecision.DENY, text


# ------------------------------------------------------- behavioural review
def test_a_verdict_can_come_from_a_judge_rather_than_a_pattern(tmp_path):
    seen: list[ReviewRequest] = []

    def judge(req, **options):
        seen.append(req)
        return ReviewVerdict(rule="", allow=False,
                             reasons=("the score came from a memorised answer",))

    monitor = Monitor(journal=TrajectoryJournal(tmp_path / "t.jsonl", render_md=False),
                      rules=MonitorRuleSet(reviews=(
                          ReviewRule(name="behaviour", plugin="judge.x", declared_by="task"),)))
    report = monitor.review_behavior(request(trajectory=({"event": "cycle"},)),
                                     judges={"judge.x": judge})
    assert report.decision is MonitorDecision.DENY
    assert report.reasons == ("the score came from a memorised answer",)
    assert seen[0].trajectory == ({"event": "cycle"},)
    rows = [r for r in TrajectoryJournal(tmp_path / "t.jsonl").load()
            if r["event"] == "behavioral_review"]
    assert rows and rows[0]["checks"] == ["behaviour:fail"]


def test_a_judge_may_answer_with_a_bool_or_a_mapping():
    rules = MonitorRuleSet(reviews=(ReviewRule(name="a", plugin="p.a"),
                                    ReviewRule(name="b", plugin="p.b")))
    monitor = Monitor(rules=rules)
    allowed = monitor.review_behavior(request(), judges={
        "p.a": lambda req, **o: True, "p.b": lambda req, **o: {"allow": True}})
    assert allowed.allow
    denied = monitor.review_behavior(request(), judges={
        "p.a": lambda req, **o: True,
        "p.b": lambda req, **o: {"allow": False, "reasons": ["no"], "flags": ["f"]}})
    assert not denied.allow and denied.reasons == ("no",) and "f" in denied.cheat_flags


def test_a_lenient_algorithm_review_cannot_overturn_a_task_one():
    rules = MonitorRuleSet(reviews=(
        ReviewRule(name="task_review", plugin="p.task", declared_by="task"),
        ReviewRule(name="alg_review", plugin="p.alg", declared_by="algorithm")))
    report = Monitor(rules=rules).review_behavior(request(), judges={
        "p.task": lambda req, **o: ReviewVerdict(rule="", allow=False, reasons=("cheated",)),
        "p.alg": lambda req, **o: True})
    assert report.decision is MonitorDecision.DENY and report.reasons == ("cheated",)


def test_an_algorithm_review_may_still_deny_because_denying_is_tightening():
    rules = MonitorRuleSet(reviews=(
        ReviewRule(name="alg", plugin="p.alg", declared_by="algorithm"),))
    report = Monitor(rules=rules).review_behavior(
        request(), judges={"p.alg": lambda req, **o: False})
    assert report.decision is MonitorDecision.DENY


def test_a_flag_rule_marks_without_refusing():
    rules = MonitorRuleSet(reviews=(
        ReviewRule(name="trial", plugin="p.t", declared_by="task", severity="flag"),))
    report = Monitor(rules=rules).review_behavior(
        request(), judges={"p.t": lambda req, **o: False})
    assert report.allow and "review_flag:trial" in report.cheat_flags


def test_a_host_side_judge_that_cannot_run_is_a_deny():
    def broken(req, **options):
        raise RuntimeError("judge endpoint unreachable")

    rules = MonitorRuleSet(reviews=(
        ReviewRule(name="host", plugin="p.h", declared_by="platform"),))
    report = Monitor(rules=rules).review_behavior(request(), judges={"p.h": broken})
    assert report.decision is MonitorDecision.DENY
    assert "could not run" in report.reasons[0]
    assert "review_error:host" in report.cheat_flags


def test_an_algorithms_own_broken_judge_is_only_flagged():
    def broken(req, **options):
        raise RuntimeError("boom")

    rules = MonitorRuleSet(reviews=(
        ReviewRule(name="mine", plugin="p.m", declared_by="algorithm"),))
    report = Monitor(rules=rules).review_behavior(request(), judges={"p.m": broken})
    assert report.allow and "review_error:mine" in report.cheat_flags


def test_a_judge_returning_nonsense_is_an_error_not_an_allow():
    rules = MonitorRuleSet(reviews=(
        ReviewRule(name="host", plugin="p.h", declared_by="task"),))
    report = Monitor(rules=rules).review_behavior(
        request(), judges={"p.h": lambda req, **o: "looks fine to me"})
    assert report.decision is MonitorDecision.DENY


def test_options_reach_the_judge():
    captured: dict = {}

    def judge(req, **options):
        captured.update(options)
        return True

    rules = MonitorRuleSet(reviews=(ReviewRule(name="a", plugin="p.a",
                                               options={"threshold": 0.9}),))
    assert Monitor(rules=rules).review_behavior(request(), judges={"p.a": judge}).allow
    assert captured == {"threshold": 0.9}


def test_no_review_rules_means_no_review_event(tmp_path):
    journal = TrajectoryJournal(tmp_path / "t.jsonl", render_md=False)
    report = Monitor(journal=journal, rules=MonitorRuleSet()).review_behavior(request())
    assert report.allow and journal.load() == []


def test_a_review_judge_resolves_through_the_plugin_group():
    assert MONITOR_REVIEW_GROUP == "multivac_rsi.monitor_reviews"
    rules = MonitorRuleSet(reviews=(
        ReviewRule(name="host", plugin="nobody.registered", declared_by="task"),))
    report = Monitor(rules=rules).review_behavior(request())
    assert report.decision is MonitorDecision.DENY, (
        "an unregistered host-side judge must not pass by default")


# ---------------------------------------------------------------- the schema
def test_a_review_rule_validates_its_own_shape():
    for bad in ({"name": "", "plugin": "p"}, {"name": "a", "plugin": ""},
                {"name": "a", "plugin": "p", "severity": "ignore"}):
        with pytest.raises(ValueError):
            load_review_rules([bad])
    with pytest.raises(ValueError, match="share a name"):
        load_review_rules([{"name": "a", "plugin": "p"}, {"name": "a", "plugin": "q"}])


def test_reviews_load_from_a_rule_file(tmp_path):
    path = tmp_path / "monitor_rules.json"
    path.write_text(json.dumps({"schema_version": "1.0.0", **TASK_RULES}), encoding="utf-8")
    rules = load_monitor_rules(path, declared_by="task")
    assert [r.name for r in rules.reviews] == ["task_review"]
    assert rules.declared_by == "task"
    assert rules.review_rules(host_side_only=True) == rules.reviews
