"""A lease its caller stopped waiting for is infrastructure, and one that was placed is replaced.

acc11o-1126a (#11's rerun): the evaluator's solver lease never became READY and
``request_ready`` ended on its caller's 7200 s deadline with a bare
``TimeoutError``. That is not a ``LeaseNotReady``, so the bounded replacement
never applied (its ``except BaseException`` released and re-raised) and
``classify_failure`` fell through to ``unknown``: the run's own
``backend_state.json`` reads ``failure {"kind": "unknown", "retryable": false}``,
the Broker raised "unbilled evaluation did not complete" and the loop ended
``operation_failed``.
"""
import json
import os

import pytest

from fakes import FakeGpuBackend
from multivac_rsi.compute.backend import BackendState
from multivac_rsi.compute.lease import LeaseNotReady, LeaseState
from test_lease_ready_retry import notes, open_host, spec


class StuckBackend(FakeGpuBackend):
    """The first ``stuck`` units are placed and then never come up; later ones do.

    Placed (one poll queued) and then STARTING for good, under a boot bound far
    longer than the caller's wait -- so what ends the wait is the caller's own
    deadline, as it was in the field.
    """

    def __init__(self, stuck=1, queued_for_good=False):
        super().__init__(queue_polls=10 ** 9 if queued_for_good else 1, boot_polls=1)
        self.stuck = stuck
        self.stuck_units: set = set()
        self.submissions = 0

    def provision(self, req):
        handle = super().provision(req)
        self.submissions += 1
        if self.stuck:
            self.stuck -= 1
            self.stuck_units.add(handle)
        return handle

    def status(self, h):
        state = super().status(h)
        if h in self.stuck_units and state == BackendState.RUNNING:
            self.units[h].state = BackendState.STARTING
            return BackendState.STARTING
        return state


def test_the_callers_deadline_raises_a_lease_failure_not_a_bare_timeout(tmp_path):
    backend = StuckBackend(stuck=10)
    host = open_host(tmp_path, backend, lease_ready_retries=0)
    try:
        with pytest.raises(LeaseNotReady) as raised:
            host.host_compute().request_ready(spec(), timeout_s=0.3)
        error = raised.value
        assert not isinstance(error, TimeoutError)
        assert error.infrastructure is True and error.retryable is True
        assert error.state == LeaseState.PROVISIONING.value
        assert error.detail()["phase"] == BackendState.STARTING.value
        assert error.detail()["ready_deadline_s"] == pytest.approx(0.3)
        [live] = host.gateway._live.values()
        assert live.rec.state.terminal   # released, as before
    finally:
        host.close()


def test_a_placed_lease_that_never_came_up_is_replaced_once_per_retry(tmp_path):
    backend = StuckBackend(stuck=1)
    host = open_host(tmp_path, backend, lease_ready_retries=1)
    try:
        lease = host.host_compute().request_ready(spec(), timeout_s=0.5)
        assert host.gateway._live[lease].rec.state in (LeaseState.READY, LeaseState.RUNNING)
        assert backend.submissions == 2
        [retry] = notes(host, "lease_ready_retry")
        assert retry.data["cause"] == "ready_deadline" and retry.data["attempt"] == 1
    finally:
        host.close()


def test_a_lease_still_queued_at_the_deadline_is_not_replaced(tmp_path):
    """A fresh submission would wait in the same queue (the PlacementTimeout rule)."""
    backend = StuckBackend(stuck=10, queued_for_good=True)
    host = open_host(tmp_path, backend, lease_ready_retries=2)
    try:
        with pytest.raises(LeaseNotReady) as raised:
            host.host_compute().request_ready(spec(), timeout_s=0.3)
        assert raised.value.placed is False and raised.value.attempts == 1
        assert backend.submissions == 1 and notes(host, "lease_ready_retry") == []
    finally:
        host.close()


@pytest.mark.skipif(os.name != "posix", reason="toy solver uses a POSIX shell entrypoint")
def test_an_evaluation_whose_lease_never_came_up_is_an_infrastructure_failure(tmp_path, monkeypatch):
    """The field record, on the real solver-checker evaluator and local leases."""
    from test_solver_checker_evaluation import bound, plugin
    from test_solver_checker_lease_retry import evaluate

    evaluation = plugin(tmp_path, ready_timeout_s=2)
    target, _, _, registry = bound(tmp_path, evaluation)
    try:
        backend = evaluation.backend
        original = backend.status

        def never_up(handle):
            original(handle)
            return BackendState.STARTING
        monkeypatch.setattr(backend, "status", never_up)
        evaluation.eval_host.gateway.lease_retry_backoff_s = 0
        evaluator, handle, status = evaluate(evaluation, target, registry, tmp_path)
        try:
            assert status.state == "failed" and evaluator.receipt(handle) is None
            document = json.loads((tmp_path / "eval/backend_state.json").read_text())
            # The field's record was {"kind": "unknown", "retryable": false}.
            assert document["failure"] == {"kind": "infrastructure", "retryable": True}
            assert document["infrastructure"]["phase"] == BackendState.STARTING.value
        finally:
            evaluator.close()
    finally:
        evaluation.close(None)
