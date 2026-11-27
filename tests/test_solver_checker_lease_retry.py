"""Solver-checker on real local leases whose submission the scheduler refuses.

The evaluator of v02cpu-flashrsi-20261114c: a lease that dies before READY is
replaced by a fresh one inside the same evaluation -- one handle, one receipt
-- and only when the replacements fail too is the evaluation failed, as
infrastructure.
"""
import json
import os

import pytest

from multivac_rsi.budget import LedgerKind
from multivac_rsi.compute.backend import BackendError
from multivac_rsi.evaluation_runtime import evaluation_backend_from_config
from test_solver_checker_evaluation import GREEDY, bound, plugin, solver

pytestmark = pytest.mark.skipif(os.name != "posix", reason="toy solver uses a POSIX shell entrypoint")

WEBHOOK = 'failed calling webhook "sys-k8s-controller.kubebrain.svc.rjob": context deadline exceeded'


def refuse_submissions(evaluation, monkeypatch, count):
    """The evaluator backend refuses its next ``count`` submissions."""
    backend = evaluation.backend
    original = backend.provision
    state = {"left": count, "submissions": 0}

    def provision(req):
        state["submissions"] += 1
        if state["left"]:
            state["left"] -= 1
            raise BackendError(WEBHOOK)
        return original(req)
    monkeypatch.setattr(backend, "provision", provision)
    evaluation.eval_host.gateway.lease_retry_backoff_s = 0
    return state


def evaluate(evaluation, target, registry, tmp_path):
    candidate = solver(tmp_path, "greedy", GREEDY)
    backend = evaluation_backend_from_config(target, registry=registry)
    configured = {**target, "execution_context": {"candidate_sha256": evaluation.candidate_digest(candidate)}}
    handle = backend.evaluate(candidate, configured, run_dir=tmp_path / "eval")
    return backend, handle, backend.wait(handle, timeout_s=120)


def test_a_refused_evaluator_lease_is_replaced_and_the_evaluation_completes_once(tmp_path, monkeypatch):
    evaluation = plugin(tmp_path)
    target, _, _, registry = bound(tmp_path, evaluation)
    try:
        state = refuse_submissions(evaluation, monkeypatch, 1)
        backend, handle, status = evaluate(evaluation, target, registry, tmp_path)
        try:
            assert status.state == "completed" and status.failure is None
            assert dict(backend.receipt(handle).metrics) == {"mean_gap": 0.0, "feasible_rate": 1.0}
            # Solver lease: refused once, then a fresh one; checker lease: one.
            assert state["submissions"] == 3
            ledger = evaluation.eval_host.ledger
            failed = [entry for entry in ledger.of_kind(LedgerKind.INFRA_FAILURE) if entry.data]
            assert len(failed) == 1 and failed[0].charged is False
            assert len(ledger.of_kind(LedgerKind.LEASE)) == 2
            retries = [entry for entry in ledger.of_kind(LedgerKind.NOTE)
                       if entry.data.get("operation") == "lease_ready_retry"]
            assert len(retries) == 1 and retries[0].data["label"] == "solver-validation"
        finally:
            backend.close()
    finally:
        evaluation.close(None)


def test_when_every_fresh_lease_is_refused_the_failure_is_infrastructure(tmp_path, monkeypatch):
    evaluation = plugin(tmp_path)
    target, _, _, registry = bound(tmp_path, evaluation)
    try:
        state = refuse_submissions(evaluation, monkeypatch, 100)
        backend, handle, status = evaluate(evaluation, target, registry, tmp_path)
        try:
            assert status.state == "failed" and backend.receipt(handle) is None
            # Not "unknown, not retryable" -- what v02cpu-flashrsi-20261114c recorded.
            assert status.failure.agent_projection() == {"kind": "infrastructure", "retryable": True}
            # The evaluator's own bound: one fresh lease after the first
            # (EVALUATION_LEASE_READY_RETRIES), not the run's lease_ready_retries.
            assert state["submissions"] == 2
            document = json.loads((tmp_path / "eval/backend_state.json").read_text())
            assert document["failure"] == {"kind": "infrastructure", "retryable": True}
            assert document["infrastructure"]["attempts"] == 2
            assert len(document["infrastructure"]["failed_leases"]) == 2
            assert document["infrastructure"]["handle"] is None
        finally:
            backend.close()
    finally:
        evaluation.close(None)
