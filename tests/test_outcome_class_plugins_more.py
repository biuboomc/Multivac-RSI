"""OSWorld, Harbor and GPQA class each evaluated item; AISLE sessions keep their own time.

Every receipt keeps exactly the metrics it had. Beside them, ``outcomes``
records each item's class (``multivac_rsi.outcome_classes``) and the primary metric
over the scored items only; AISLE's checked-plan receipts also record each
session's wall-clock seconds. Neither reaches a score, a gate or the Agent.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi import outcome_classes
from multivac_rsi.adapters import AdapterRegistry
from multivac_rsi.eval_contract import load_eval_profile
from multivac_rsi.evaluation_runtime import evaluation_backend_from_config
from multivac_rsi_evals_harbor.harbor_evaluation import (register_harbor_evaluation, trial_outcome, trial_outcomes,
                                                    trial_results)
from multivac_rsi_evals_rsibench.rsibench_gpqa_evaluation import (SESSION_STATUS, GpqaEvaluationAdapter, item_outcome,
                                                             item_outcomes)
from multivac_rsi_evals_rsibench.rsibench_gpqa_harness import GpqaHarnessScorer
from multivac_rsi_evals_solvers import plan_harness_backend as plan_module

import test_gpqa_harness_evaluation as gpqa_tests
import test_plan_harness_evaluation as plan_tests
from test_osworld_harness import _adapter_module, _outer_module, _outer_harness, _runner_module, _target_harness
from test_outcome_class_plugins import POSIX, _sessions


# ---- OSWorld ------------------------------------------------------------------
def _osworld_results(runner):
    return [runner.TaskResult("chrome", "t-a", 1.0, True, 3, 10.0, None),
            # The loop scores the VM even after a model request failed mid-task;
            # the task is still an error -- the target never answered it.
            runner.TaskResult("chrome", "t-b", 0.0, True, 2, 9.0, "model_request_failed"),
            runner.TaskResult("os", "t-c", 0.0, False, 5, 600.0, "task_timeout", timed_out=True),
            runner.TaskResult("os", "t-d", 0.0, False, 0, 3.0, "vm_attach_failed")]


def test_an_osworld_task_is_scored_where_the_checker_ran_and_the_receipt_still_names_no_task(tmp_path):
    evaluation, runner = _adapter_module(), _runner_module()
    baseline = _target_harness(tmp_path / "baseline")

    class FakeScorer:
        baseline_reference = baseline

        def candidate_digest(self, path):
            return "baseline-digest"

        def __call__(self, path, *, baseline, run_dir, split):
            assert split == "unit"
            return _osworld_results(runner)

    adapter = evaluation.OsWorldHarnessAdapter(FakeScorer(), fingerprint="inner-fp", splits=("unit",),
                                                gate_split="unit",
                                                baseline_receipt_path=tmp_path / "baseline-receipt.json")
    receipt = adapter.score(baseline, {"split": "unit", "execution_context": {"purpose": "reference",
                            "candidate_sha256": "baseline-digest"}}, run_dir=tmp_path / "reference")
    # Unchanged: the unscored tasks average in as 0.0.
    assert receipt.metrics == {"overall_score": 0.25, "scored_task_rate": 0.5, "agent_error_rate": 0.75,
                               "overall_score_gain": 0.0, "paired_scored_gain": 0.0}
    record = receipt.metadata["outcomes"]
    assert record["classes"] == {"task-001": "scored", "task-002": "error", "task-003": "timeout",
                                 "task-004": "error"}
    assert record["scored_mean"] == pytest.approx(1.0) and record["metric"] == "overall_score"
    written = (tmp_path / "reference/receipt.json").read_text(encoding="utf-8")
    assert not any(name in written for name in ("t-a", "t-b", "t-c", "t-d"))


def test_the_outer_osworld_path_records_the_same_classes(tmp_path):
    outer, runner = _outer_module(), _runner_module()
    baseline = _outer_harness(tmp_path / "baseline")

    class FakeScorer:
        baseline_reference = baseline

        def candidate_digest(self, path):
            return "outer-baseline"

        def __call__(self, path, *, baseline, run_dir):
            return outer.OuterHarnessScore(tuple(_osworld_results(runner)),
                                           {"status": "ok", "turn_status": "ok", "generated_harness": {}})

    adapter = outer.OsWorldOuterHarnessAdapter(FakeScorer(), fingerprint="outer-fp", split="unit",
                                                baseline_receipt_path=tmp_path / "baseline-receipt.json")
    receipt = adapter.score(baseline, {"split": "unit", "execution_context": {"purpose": "reference",
                            "candidate_sha256": "outer-baseline"}}, run_dir=tmp_path / "reference")
    assert receipt.metadata["outcomes"]["counts"] == {"scored": 1, "rejected": 0, "no_submission": 0,
                                                      "timeout": 1, "error": 2}


# ---- Harbor (AIME26) -----------------------------------------------------------
def _trial(job: Path, name: str, exception=None, reward=None):
    value = {"trial_name": name, "exception_info": {"exception_type": exception} if exception else None,
             "verifier_result": {"rewards": {"reward": reward}} if reward is not None else None}
    (job / name).mkdir(parents=True)
    (job / name / "result.json").write_text(json.dumps(value), encoding="utf-8")


def test_harbor_trials_are_read_from_harbors_own_records(tmp_path):
    job = tmp_path / "jobs/gen"
    _trial(job, "aime_1__a", reward=1.0)
    _trial(job, "aime_1__b", reward=0.0)
    # Harbor runs the verifier after an agent timeout: a reward of 0, counted as a wrong answer.
    _trial(job, "aime_2__a", "AgentTimeoutError", 0.0)
    _trial(job, "aime_2__b", "SandboxInternalException")
    rows = trial_results(job)
    assert rows["aime_2__a"] == {"exception_type": "AgentTimeoutError", "reward": 0.0}
    assert [trial_outcome(rows[name]) for name in sorted(rows)] == ["scored", "scored", "timeout", "error"]
    assert trial_outcome({"exception_type": None, "reward": None}) == "error"
    assert trial_outcome({"exception_type": "VerifierTimeoutError", "reward": None}) == "error"
    (job / "aime_3__a").mkdir()
    (job / "aime_3__a" / "result.json").write_text("{not json", encoding="utf-8")
    assert trial_results(job) is None


def test_a_harbor_receipt_classes_trials_beside_the_unchanged_accuracy(tmp_path):
    rows = {"t1": {"exception_type": None, "reward": 1.0}, "t2": {"exception_type": None, "reward": 0.0},
            "t3": {"exception_type": "AgentTimeoutError", "reward": 0.0},
            "t4": {"exception_type": "SandboxInternalException", "reward": None}}
    scores = {"harbor_score": 0.25, "n_total": 4, "n_errored_trials": 2,
              "errors_by_type": {"AgentTimeoutError": 1, "SandboxInternalException": 1}, "trial_results": rows}
    registry = AdapterRegistry()
    fingerprint = register_harbor_evaluation(registry, scorer=lambda path, **kw: dict(scores),
                                             protocol={"dataset": {"path": "/d"}}, split="full_30_2026",
                                             baseline_receipt_path=tmp_path / "baseline.json")
    target = {"split": "full_30_2026", "metrics": [{"id": "accuracy"}],
              "evaluator_runtime": {"fingerprint": fingerprint},
              "execution_context": {"purpose": "reference", "reference_id": "pristine_model"}}
    receipt = registry.create("evaluation", "harbor_weights", target=target).score(
        tmp_path / "base", target, run_dir=tmp_path / "r")
    assert receipt.metrics == {"accuracy": 0.25, "errored_trial_rate": 0.5, "accuracy_gain": 0.0}
    assert outcome_classes.describe(outcome_classes.report(receipt.metadata)) == (
        "4 items: 2 scored, 1 timeout, 1 error; accuracy over the 2 scored: 0.5")


def test_a_harbor_receipt_without_every_trial_reads_unclassified(tmp_path):
    assert trial_outcomes({"n_total": 3, "trial_results": {"t1": {"exception_type": None, "reward": 1.0}}}) is None
    assert trial_outcomes({"n_total": 3}) is None


# ---- GPQA -----------------------------------------------------------------------
def _gpqa_profile():
    package = Path(__file__).resolve().parents[1] / "examples/task_packages/rsibench_gpqa_diamond"
    return load_eval_profile(package / "eval/profile_smoke_n2.json")


@pytest.mark.parametrize("letter, status, expected", [
    ("A", None, "scored"), ("", None, "no_submission"), ("E", None, "no_submission"),
    ("", "timeout", "timeout"), ("", "error", "error"), ("B", "ok", "scored")])
def test_a_gpqa_question_is_scored_when_it_has_a_letter(letter, status, expected):
    assert item_outcome(letter, status) == expected


def test_a_gpqa_receipt_classes_questions_beside_the_unchanged_accuracy(tmp_path):
    profile = _gpqa_profile()
    first, second = profile.items

    def scorer(path, profile, *, baseline=False, provenance=None):
        return {first.id: first.answer, second.id: ""}

    adapter = GpqaEvaluationAdapter(scorer, profile, "fp")
    receipt = adapter.score(tmp_path / "c", {"split": profile.official_eval.dataset_order,
                                             "execution_context": {"purpose": "reference", "reference_id": "base"}},
                            run_dir=tmp_path)
    assert receipt.metrics == {"accuracy": 0.5, "invalid_answer_rate": 0.5, "accuracy_gain": 0.0}
    assert receipt.metadata["outcomes"]["classes"] == {first.id: "scored", second.id: "no_submission"}
    assert receipt.metadata["outcomes"]["scored_mean"] == 1.0


def test_a_gpqa_harness_session_that_timed_out_is_a_timeout(tmp_path, monkeypatch):
    profile = _gpqa_profile()
    first, second = profile.items

    class Compute(gpqa_tests.FakeCompute):
        def connect_exec(self, lease, argv, timeout_s=60):
            out = self.tmp / "answers.jsonl"
            out.write_text(json.dumps({"id": first.id, "status": "ok", "final": "FINAL: " + first.answer}) + "\n"
                           + json.dumps({"id": second.id, "status": "timeout", "final": "",
                                         "error": "session deadline exceeded"}) + "\n")
            return SimpleNamespace(exit_code=0, timed_out=False, stdout="", stderr="")

    import contextlib
    import multivac_rsi.agent_cpu as agent_cpu
    import multivac_rsi.compute.readiness as readiness
    import multivac_rsi.driver_proxy as driver_proxy
    import multivac_rsi.driver_transport as driver_transport
    monkeypatch.setattr(agent_cpu, "stage_platform_runtime", lambda compute, lease, root, packages=(): {"PYTHONPATH": "/opt/rt/src"})
    monkeypatch.setattr(readiness, "wait_compute_ready", lambda compute, lease, deadline: None)

    @contextlib.contextmanager
    def client(host, spec, transport, *, purpose=None):
        yield SimpleNamespace(spec=spec)

    class Proxy:
        def __init__(self, driver, *, host, port, on_failure):
            self.listen, self.api_key, self.scope_id = host, "scoped", "scope-1"
            self.server = SimpleNamespace(server_port=4321)

        def start(self):
            return self

        def close(self):
            pass

    monkeypatch.setattr(driver_transport, "configured_model_client", client)
    monkeypatch.setattr(driver_proxy, "DriverStreamProxy", Proxy)
    compute = Compute(tmp_path, profile, [])
    host = gpqa_tests._host(tmp_path, compute)
    (host.run_dir / "heval").mkdir(parents=True)
    scorer = GpqaHarnessScorer(host, image="img@sha256:" + "0" * 64, runtime_source_root=tmp_path,
                               service="configured-driver", protocol=gpqa_tests.PROTOCOL,
                               forbidden_agent_root=tmp_path / "live")
    run_dir = tmp_path / "eval"
    reference = gpqa_tests._harness(tmp_path / "frozen")
    scorer.baseline_reference = reference
    adapter = GpqaEvaluationAdapter(scorer, profile, "fp")
    receipt = adapter.score(reference, {"split": profile.official_eval.dataset_order,
                                        "execution_context": {"purpose": "reference", "reference_id": "base"}},
                            run_dir=run_dir)
    assert json.loads((run_dir / SESSION_STATUS).read_text()) == {first.id: "ok", second.id: "timeout"}
    assert receipt.metrics == {"accuracy": 0.5, "invalid_answer_rate": 0.5, "accuracy_gain": 0.0}
    assert receipt.metadata["outcomes"]["classes"] == {first.id: "scored", second.id: "timeout"}


# ---- AISLE: each session's own time ----------------------------------------------
@POSIX
def test_a_plan_harness_receipt_keeps_each_sessions_wall_clock_apart_from_per_task(tmp_path, monkeypatch):
    """The pKa smoke: per_task seconds timed the plan program (0.0); the sessions took up to an hour."""
    evaluation = plan_tests.plugin(tmp_path)
    target, _facts, _stage, registry = plan_tests.bound(tmp_path, evaluation)
    sessions, driver = _sessions({
        "b": {"status": "timeout", "final": "", "error": "session deadline exceeded", "elapsed_s": 3601.032},
        "c": {"status": "ok", "final": "```json\n[0, 1, 2, 3]\n```", "elapsed_s": 395.942}})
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
    assert dict(receipt.metrics) == {"mean_items": 51.5, "feasible_rate": 0.5, "solved": 1.0}
    assert receipt.metadata["session_seconds"] == {"b": 3601.032, "c": 395.942}


def test_session_seconds_keep_only_measured_sessions_of_the_split():
    rows = [{"id": "a", "elapsed_s": 12.5}, {"id": "b", "elapsed_s": True}, {"id": "c"},
            {"id": "z", "elapsed_s": 1.0}, {"id": "d", "elapsed_s": float("nan")}]
    assert plan_module.session_seconds(rows, ["a", "b", "c", "d"]) == {"a": 12.5}
