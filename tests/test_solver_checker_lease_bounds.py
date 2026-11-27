"""The solver-checker evaluator's own lease bounds: 3600 s for READY, one fresh lease.

With a placed lease that never comes up now replaced (request_ready), the
worst wall one evaluation lease can cost is (retries + 1) x ready_timeout_s.
Left at the run's lease_ready_retries (default 2) and the old 7200 s that is
3 x 7200 = 6 h; acc11o-1126a already lost its run to one 7200 s wait. One
fresh lease and 3600 s is 2 x 3600 = 7200 s, no worse than one wait was.

Passed at the evaluator's own call, not through the run's lease_ready_retries,
which also governs train and deploy leases.
"""
import json
import os

import pytest

from multivac_rsi.compute.backend import BackendState
from test_solver_checker_evaluation import bound, plugin
from test_solver_checker_lease_retry import evaluate, refuse_submissions

pytestmark = pytest.mark.skipif(os.name != "posix", reason="toy solver uses a POSIX shell entrypoint")


def test_the_protocol_waits_an_hour_for_an_evaluator_lease_by_default(tmp_path):
    evaluation = plugin(tmp_path)
    assert evaluation.limits["ready_timeout_s"] == 3600


def test_an_evaluator_lease_gets_one_fresh_lease_whatever_the_runs_retries(tmp_path, monkeypatch):
    evaluation = plugin(tmp_path)
    target, _, _, registry = bound(tmp_path, evaluation)
    try:
        assert evaluation.eval_host.gateway.lease_ready_retries == 2   # the run's default
        state = refuse_submissions(evaluation, monkeypatch, 100)
        backend, handle, status = evaluate(evaluation, target, registry, tmp_path)
        try:
            assert status.state == "failed"
            assert state["submissions"] == 2
            document = json.loads((tmp_path / "eval/backend_state.json").read_text())
            assert document["failure"] == {"kind": "infrastructure", "retryable": True}
            assert document["infrastructure"]["attempts"] == 2
        finally:
            backend.close()
    finally:
        evaluation.close(None)


def test_a_lease_that_never_came_up_costs_at_most_two_waits(tmp_path, monkeypatch):
    evaluation = plugin(tmp_path, ready_timeout_s=1)
    target, _, _, registry = bound(tmp_path, evaluation)
    try:
        backend = evaluation.backend
        original = backend.status
        submitted = {"n": 0}
        provision = backend.provision

        def counted(req):
            submitted["n"] += 1
            return provision(req)

        def never_up(handle):
            original(handle)
            return BackendState.STARTING
        monkeypatch.setattr(backend, "provision", counted)
        monkeypatch.setattr(backend, "status", never_up)
        evaluation.eval_host.gateway.lease_retry_backoff_s = 0
        evaluator, handle, status = evaluate(evaluation, target, registry, tmp_path)
        try:
            assert status.state == "failed"
            assert submitted["n"] == 2
        finally:
            evaluator.close()
    finally:
        evaluation.close(None)
