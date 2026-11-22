"""``feedback_detail: validity``: the Agent learns whether each answer was valid, never how far off it was.

For a task whose every split is the same unknown (the AISLE pKa indicator), a
distance on a feedback split is a distance to the held-out answer. The Host
still measures and records the score; only the Agent's projection narrows.
"""
import os

import pytest

from multivac_rsi.evaluation_runtime import evaluation_backend_from_config
from multivac_rsi_evals_solvers.solver_checker_backend import (FEASIBLE_RATE, MEASURED, PER_TASK, RECORD,
                                                   SolverCheckerAdapter, instance_rows)
from test_solver_checker_checker_only import bound, plugin, solver
from test_solver_checker_evaluation import FIRST


def _receipt(tmp_path, evaluation, target, registry):
    candidate = solver(tmp_path, "first", FIRST)
    backend = evaluation_backend_from_config(target, registry=registry)
    try:
        configured = {**target, "execution_context": {"candidate_sha256": evaluation.candidate_digest(candidate)}}
        handle = backend.evaluate(candidate, configured, run_dir=tmp_path / "eval/first")
        assert backend.wait(handle, timeout_s=60).state == "completed"
        return backend.receipt(handle)
    finally:
        backend.close()


@pytest.mark.skipif(os.name != "posix", reason="toy solver uses a POSIX shell entrypoint")
def test_validity_feedback_projects_feasibility_and_the_host_keeps_the_score(tmp_path):
    evaluation = plugin(tmp_path, feedback_detail="validity")
    target, _stage, registry = bound(tmp_path, evaluation)
    target = {**target, "feedback": PER_TASK}
    try:
        assert evaluation.protocol["feedback_detail"] == "validity"
        public = {goal["id"]: goal["public"] for goal in target["metrics"]}
        assert public == {evaluation.metric["id"]: False, FEASIBLE_RATE: True}
        receipt = _receipt(tmp_path, evaluation, target, registry)
        # The Host's receipt still carries the score ...
        assert evaluation.metric["id"] in receipt.metrics
        rows = receipt.metadata[PER_TASK]
        assert rows and all(set(row) <= {"feasible", "seconds", "note"} for row in rows.values())
        # ... and the Agent's projection does not, whatever the policy asks for.
        adapter = SolverCheckerAdapter(None, evaluation.protocol, evaluation.fingerprint)
        projected = adapter.project_feedback(receipt, policy={
            "feedback": PER_TASK, "metrics": [evaluation.metric["id"], FEASIBLE_RATE]})
        assert set(projected["metrics"]) == {FEASIBLE_RATE}
        assert all(MEASURED not in row and RECORD not in row for row in projected[PER_TASK].values())
    finally:
        evaluation.close(None)


def test_the_default_still_discloses_each_measurement_and_keeps_the_fingerprint(tmp_path):
    protocol = {"metric": {"score": "gap"}, "references": {"a": 2.0}}
    results, runs = {"a": {"feasible": True, "objective": 3.0, "reason": "ok"}}, {"a": {"duration_s": 1.0}}
    assert instance_rows(protocol, results, runs, ["a"])["a"] == {
        "feasible": True, MEASURED: 3.0, RECORD: 2.0, "seconds": 1.0, "note": "ok"}
    assert instance_rows({**protocol, "feedback_detail": "validity"}, results, runs, ["a"])["a"] == {
        "feasible": True, "seconds": 1.0, "note": "ok"}
    evaluation = plugin(tmp_path)
    target, _stage, _registry = bound(tmp_path, evaluation)
    try:
        # Undeclared, the protocol (and so the fingerprint) is what it was before the option existed.
        assert "feedback_detail" not in evaluation.protocol
        assert all(goal["public"] for goal in target["metrics"])
    finally:
        evaluation.close(None)


def test_feedback_detail_is_validated(tmp_path):
    with pytest.raises(ValueError, match="feedback_detail"):
        plugin(tmp_path, feedback_detail="distance")
