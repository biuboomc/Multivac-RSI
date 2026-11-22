"""The first evaluation plugins that classify their items: solver checker, checked-plan harness, WildClaw.

Each receipt keeps exactly the metrics it had; beside them, ``metadata["outcomes"]``
(``multivac_rsi.outcome_classes``) says which items were measured and which timed
out, wrote nothing, were rejected or failed, and the mean over the measured ones.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import os

import pytest

from multivac_rsi import outcome_classes
from multivac_rsi.evaluation_runtime import evaluation_backend_from_config
from multivac_rsi_evals_solvers import plan_harness_backend as plan_module
from multivac_rsi_evals_solvers.solver_checker_backend import instance_outcome, instance_score

import test_plan_harness_evaluation as plan_tests
import test_solver_checker_evaluation as solver_tests
from test_wildclawbench_openclaw import _adapter_module, _outer_module, _workspace

POSIX = pytest.mark.skipif(os.name != "posix", reason="the toy solver and plan program are POSIX shell scripts")


# ---- solver checker -----------------------------------------------------------
@pytest.mark.parametrize("result, expected", [
    ({"feasible": True, "objective": 3, "reason": "checked"}, "scored"),
    ({"feasible": False, "objective": None, "reason": "timeout"}, "timeout"),
    ({"feasible": False, "objective": None, "reason": "no_output"}, "no_submission"),
    ({"feasible": False, "objective": None, "reason": "exit_code"}, "error"),
    ({"feasible": False, "objective": None, "reason": "checker_failed"}, "error"),
    ({"feasible": False, "objective": None, "reason": "infeasible"}, "rejected"),
    ({"feasible": False, "objective": None, "reason": "count_mismatch"}, "rejected"),
    ({"feasible": True, "objective": None, "reason": "checked"}, "rejected"),
])
def test_an_instance_is_scored_exactly_where_its_score_is_not_the_penalty(result, expected):
    metric = {"objective": "minimize", "score": "objective", "infeasible_score": 14.0}
    assert instance_outcome(result) == expected
    assert (instance_score(result, 1.0, metric) != 14.0) == (expected == "scored")


#: One solver per instance outcome: b sleeps past its limit, c exits nonzero,
#: d writes nothing, e writes an answer the checker rejects. a is solved.
MIXED = ('import json, os, sys, time\nname = sys.argv[1].rstrip("/").split("/")[-1]\n'
         'if name == "b": time.sleep(5)\n'
         'elif name == "c": sys.exit(4)\n'
         'elif name == "d": pass\n'
         'elif name == "e": json.dump([0], open(sys.argv[2], "w"))\n'
         'else: json.dump([1, 3], open(sys.argv[2], "w"))\n')


@POSIX
def test_a_solver_checker_receipt_classes_every_instance_and_keeps_its_score(tmp_path, monkeypatch):
    # Two more instances of the toy task, so all five outcomes fit one split.
    for name in ("f", "g"):
        monkeypatch.setitem(solver_tests.INSTANCES, name, ([1, 9, 2, 8], 10))
        monkeypatch.setitem(solver_tests.OPTIMAL, name, 2)
    evaluation = solver_tests.plugin(
        tmp_path, splits={"dev": ["f"], "validation": ["a", "b", "c", "d", "e"], "test": ["g"]},
        solver={"argv": ["python3", "{solver}/solve.py", "{instance}", "{output}"], "time_limit_s": 1,
                "grace_s": 1, "output": "picked.json"})
    target, _, _, registry = solver_tests.bound(tmp_path, evaluation)
    try:
        candidate = solver_tests.solver(tmp_path, "mixed", MIXED)
        backend = evaluation_backend_from_config(target, registry=registry)
        try:
            configured = {**target, "execution_context": {"candidate_sha256": evaluation.candidate_digest(candidate)}}
            handle = backend.evaluate(candidate, configured, run_dir=tmp_path / "eval/mixed")
            assert backend.wait(handle, timeout_s=60).state == "completed"
            receipt = backend.receipt(handle)
        finally:
            backend.close()
    finally:
        evaluation.close(None)
    # The score is what it always was: a is optimal (gap 0) and the other four
    # take the 1.0 penalty, so the mean is 0.8 over five.
    assert dict(receipt.metrics) == {"mean_gap": 0.8, "feasible_rate": 0.2}
    record = receipt.metadata["outcomes"]
    assert record["classes"] == {"a": "scored", "b": "timeout", "c": "error", "d": "no_submission", "e": "rejected"}
    assert record["metric"] == "mean_gap" and record["scored_mean"] == 0.0
    # Everything else in the receipt keeps the shape it had.
    assert set(receipt.metadata) == {"split", "instances", "output_artifact_sha256", "score", "outcomes"}
    written = json.loads((tmp_path / "eval/mixed/receipt.json").read_text())
    assert written["metadata"]["outcomes"] == record
    detail = json.loads((tmp_path / "eval/mixed/private_instance_results.json").read_text())
    assert {name: row["outcome"] for name, row in detail.items()} == record["classes"]


# ---- checked-plan harness -------------------------------------------------------
def _sessions(rows_by_id):
    def sessions(self, candidate, split, ids, run_dir, driver, environment, credential):
        return [{"id": name, **rows_by_id[name]} for name in ids]

    @contextmanager
    def driver(self):
        yield {"base_url": "http://managed.invalid/v1"}, {}, None
    return sessions, driver


@POSIX
def test_a_session_that_ran_out_its_deadline_is_a_timeout_not_a_measurement(tmp_path, monkeypatch):
    """The pKa shape: one session timed out and got the penalty, one answered."""
    evaluation = plan_tests.plugin(tmp_path)
    target, _facts, _stage, registry = plan_tests.bound(tmp_path, evaluation)
    sessions, driver = _sessions({
        "b": {"status": "timeout", "final": "", "error": "session deadline exceeded"},
        "c": {"status": "ok", "final": "```json\n[0, 1, 2, 3]\n```"}})
    monkeypatch.setattr(plan_module.PlanHarnessScorer, "_sessions", sessions)
    monkeypatch.setattr(plan_module.PlanHarnessScorer, "_session_driver", driver)
    candidate = plan_tests.harness(tmp_path / "frozen/candidate")
    runner = evaluation_backend_from_config({**target, "split": "validation"}, registry=registry)
    try:
        configured = {**target, "split": "validation",
                      "execution_context": {"candidate_sha256": evaluation.candidate_digest(candidate)}}
        handle = runner.evaluate(candidate, configured, run_dir=tmp_path / "eval/v")
        assert runner.wait(handle, timeout_s=120).state == "completed"
        receipt = runner.receipt(handle)
    finally:
        runner.close()
        evaluation.close(None)
    # Unchanged: the timed-out b scores the 99.0 penalty and is averaged in.
    assert dict(receipt.metrics) == {"mean_items": 51.5, "feasible_rate": 0.5, "solved": 1.0}
    record = receipt.metadata["outcomes"]
    assert record["classes"] == {"b": "timeout", "c": "scored"}
    assert record["metric"] == "mean_items" and record["scored_mean"] == 4.0
    assert outcome_classes.describe(outcome_classes.report(receipt.metadata)) == (
        "2 items: 1 scored, 1 timeout; mean_items over the 1 scored: 4")


@pytest.mark.parametrize("row, checked, expected", [
    ({"status": "ok", "plan": "extracted"}, "scored", "scored"),
    ({"status": "ok", "plan": "extracted"}, "rejected", "rejected"),
    ({"status": "timeout", "plan": "no_json_block"}, "error", "timeout"),
    ({"status": "error", "plan": "no_json_block"}, "error", "error"),
    ({"status": "ok", "plan": "no_json_block"}, "error", "no_submission"),
    ({"status": "ok", "plan": "invalid_json"}, "error", "rejected"),
    ({"status": "ok", "plan": "plan_too_large"}, "error", "rejected"),
])
def test_a_session_without_a_plan_says_why_before_the_checker_does(row, checked, expected):
    assert plan_module.session_outcome(row, checked) == expected


# ---- WildClaw -------------------------------------------------------------------
def test_a_wildclaw_receipt_classes_tasks_beside_its_unchanged_score(tmp_path):
    module = _adapter_module()
    baseline = _workspace(tmp_path / "baseline")

    class FakeScorer:
        baseline_reference = baseline

        def candidate_digest(self, path):
            return "baseline-digest"

        def __call__(self, path, *, baseline, run_dir):
            return [module.TaskResult("cut-off", 0.0, False, 0, True, "OpenClaw embedded run timed out after 600000 ms",
                                      1.0, {"overall_score": 0.0, "skipped": "agent_error"}),
                    module.TaskResult("crashed", 0.0, False, 2, False, "OpenClaw agent exited 2", 1.0),
                    module.TaskResult("graded", 0.6, True, 0, False, None, 1.0),
                    module.TaskResult("graded-zero", 0.0, True, 0, False, None, 1.0)]

    adapter = module.WildClawBenchAdapter(FakeScorer(), fingerprint="fp", split="smoke",
                                          baseline_receipt_path=tmp_path / "baseline-receipt.json")
    receipt = adapter.score(baseline, {"split": "smoke", "execution_context": {
        "purpose": "reference", "candidate_sha256": "baseline-digest"}}, run_dir=tmp_path / "reference")
    assert receipt.metrics == {"overall_score": 0.15, "scored_task_rate": 0.5, "agent_error_rate": 0.5,
                               "overall_score_gain": 0.0, "paired_scored_gain": 0.0}
    record = receipt.metadata["outcomes"]
    assert record["classes"] == {"crashed": "error", "cut-off": "timeout", "graded": "scored", "graded-zero": "scored"}
    # A graded zero is a measurement; a cut-off zero is not.
    assert record["metric"] == "overall_score" and record["scored_mean"] == pytest.approx(0.3)
    assert json.loads((tmp_path / "baseline-receipt.json").read_text())["metadata"]["outcomes"] == record


def test_the_outer_wildclaw_path_records_the_same_classes(tmp_path):
    outer = _outer_module()
    baseline = _workspace(tmp_path / "baseline")

    class FakeScorer:
        baseline_reference = baseline

        def candidate_digest(self, path):
            return "outer-baseline-digest"

        def __call__(self, path, *, baseline, run_dir):
            return outer.OuterHarnessScore((
                outer.TaskResult("task-a", 0.0, False, 0, True, "OpenClaw embedded run timed out after 600000 ms",
                                 1.0, {"overall_score": 0.0, "skipped": "agent_error"}),
                outer.TaskResult("task-b", 0.8, True, 0, False, None, 1.0)), {"status": "ok", "turn_status": "ok"})

    adapter = outer.WildClawBenchOuterHarnessAdapter(FakeScorer(), fingerprint="outer-fp", split="smoke",
                                                     baseline_receipt_path=tmp_path / "baseline-receipt.json")
    receipt = adapter.score(baseline, {"split": "smoke", "execution_context": {
        "purpose": "reference", "candidate_sha256": "outer-baseline-digest"}}, run_dir=tmp_path / "reference")
    assert receipt.metrics["overall_score"] == 0.4
    record = receipt.metadata["outcomes"]
    assert record["counts"]["scored"] == 1 and record["counts"]["timeout"] == 1
    assert record["scored_mean"] == 0.8
