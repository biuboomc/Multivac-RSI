"""checked-plan-harness: an evaluation is void only when no session reached the model.

On aisle-pka-smoke-20261118g both final-evaluation sessions ran out their
7200 s after 47 and 59 model calls. The checker had scored both instances at
the infeasible penalty; the platform raised "no harness evaluation session
completed" because no session ended ``ok``, and the run ended without a final
score. A session that reached the model and timed out is a measured instance
that wrote no plan. Only an evaluation where no session reached the model --
the setup failed, not the harness -- is an infrastructure failure.

The sessions are canned rows shaped like the DSH worker's; everything after
them (plans, the checker leases, metrics, the receipt) is real.
"""
import json
import os
from contextlib import contextmanager
from pathlib import Path

import pytest

from multivac_rsi.evaluation_runtime import evaluation_backend_from_config
from multivac_rsi_evals_solvers import plan_harness_backend as backend_module
from multivac_rsi_evals_solvers.plan_harness_backend import reached_model
from test_plan_harness_evaluation import bound, harness, plugin

pytestmark = pytest.mark.skipif(os.name != "posix", reason="the packed plan program is a POSIX shell script")

TIMED_OUT = {"status": "timeout", "final": "", "error": "session deadline exceeded"}


def tokens(calls):
    return {"input_tokens": 1000 * calls, "output_tokens": 100 * calls, "cache_read_tokens": 0,
            "total_tokens": 1100 * calls, "model_calls": calls}


def rows_of(rows):
    """Stand-in for the session lease: the worker's row for each instance, as given."""
    def sessions(self, candidate, split, ids, run_dir, driver, environment, credential):
        return [{"id": name, "elapsed_s": 7201.0, **rows[name]} for name in ids]

    @contextmanager
    def driver(self):
        yield {"base_url": "http://managed.invalid/v1"}, {}, None
    return sessions, driver


def evaluate(tmp_path, monkeypatch, rows):
    evaluation = plugin(tmp_path)
    target, _facts, _stage, registry = bound(tmp_path, evaluation)
    sessions, driver = rows_of(rows)
    monkeypatch.setattr(backend_module.PlanHarnessScorer, "_sessions", sessions)
    monkeypatch.setattr(backend_module.PlanHarnessScorer, "_session_driver", driver)
    candidate = harness(tmp_path / "frozen/candidate")
    runner = evaluation_backend_from_config({**target, "split": "validation"}, registry=registry)
    try:
        configured = {**target, "split": "validation",
                      "execution_context": {"candidate_sha256": evaluation.candidate_digest(candidate)}}
        handle = runner.evaluate(candidate, configured, run_dir=tmp_path / "eval/v")
        status = runner.wait(handle, timeout_s=120)
        receipt = runner.receipt(handle) if status.state == "completed" else None
    finally:
        runner.close()
        evaluation.close(None)
    summary = json.loads((tmp_path / "eval/v/plan_harness.json").read_text())
    return status, receipt, summary


def test_sessions_that_reached_the_model_and_all_timed_out_are_scored(tmp_path, monkeypatch):
    status, receipt, summary = evaluate(tmp_path, monkeypatch, {
        "b": {**TIMED_OUT, "tokens": tokens(47)},
        "c": {**TIMED_OUT, "tokens": tokens(59)}})
    assert status.state == "completed", status.error
    # Both instances at the checker's infeasible penalty: what the run measured.
    assert dict(receipt.metrics) == {"mean_items": 99.0, "feasible_rate": 0.0, "solved": 0.0}
    assert receipt.metadata["sessions_ok"] == 0 and receipt.metadata["plans_extracted"] == 0
    assert receipt.metadata["outcomes"]["classes"] == {"b": "timeout", "c": "timeout"}
    assert summary["sessions_ok"] == 0 and summary["sessions_reached_model"] == 2


def test_an_evaluation_where_no_session_reached_the_model_is_an_infrastructure_failure(tmp_path, monkeypatch):
    status, receipt, summary = evaluate(tmp_path, monkeypatch, {
        # Timed out before any model response; and one whose requests all
        # failed: trajectory events, no usage record.
        "b": {**TIMED_OUT, "tokens": None, "trace_files": []},
        "c": {"status": "error", "final": "", "error": "driver refused", "trace_events": 6,
              "tokens": tokens(0)}})
    assert status.state == "failed" and receipt is None
    assert status.failure.kind == "infrastructure" and status.failure.retryable is True
    assert "reached the model" in status.error
    assert summary["sessions_ok"] == 0 and summary["sessions_reached_model"] == 0


def test_a_partly_timed_out_evaluation_is_scored_as_before(tmp_path, monkeypatch):
    status, receipt, summary = evaluate(tmp_path, monkeypatch, {
        "b": {"status": "ok", "final": "```json\n[3]\n```", "tokens": tokens(3)},
        "c": {**TIMED_OUT, "tokens": None}})
    assert status.state == "completed", status.error
    assert dict(receipt.metrics) == {"mean_items": 50.0, "feasible_rate": 0.5, "solved": 1.0}
    assert receipt.metadata["outcomes"]["classes"] == {"b": "scored", "c": "timeout"}
    assert summary["sessions_ok"] == 1 and summary["sessions_reached_model"] == 1


@pytest.mark.parametrize(("row", "reached"), [
    ({"status": "ok"}, True),
    ({"status": "ok", "tokens": None}, True),
    ({"status": "timeout", "tokens": tokens(47)}, True),
    ({"status": "error", "tokens": tokens(1)}, True),
    ({"status": "timeout", "tokens": tokens(0)}, False),
    ({"status": "timeout", "tokens": None}, False),
    ({"status": "timeout"}, False),
    ({"status": "error", "trace_events": 12, "tokens": tokens(0)}, False),
    ({"status": "timeout", "tokens": {"model_calls": True}}, False),
    ({"status": "timeout", "tokens": {"model_calls": "47"}}, False),
])
def test_reaching_the_model_is_an_ok_session_or_a_recorded_model_call(row, reached):
    assert reached_model(row) is reached
