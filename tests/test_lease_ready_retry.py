"""A lease that dies before READY is infrastructure, and is replaced by a fresh one.

v02cpu-flashrsi-20261114c: two evaluator solver leases were refused at
submission -- the scheduler's admission webhook timed out ("failed calling
webhook ... context deadline exceeded (InternalError)") -- so no job, no handle
and no node ever existed. ``PolicyGateway.wait`` raised a bare RuntimeError,
the evaluation was recorded ``failure: {kind: unknown, retryable: false}``,
and a one-hour run ended on the probe set.
"""
from types import SimpleNamespace

import pytest

from conftest import make_task
from fakes import FakeGpuBackend
from multivac_rsi.budget import LedgerKind
from multivac_rsi.compute.backend import BackendError, BackendState, Handle
from multivac_rsi.compute.lease import LeaseNotReady, LeaseSpec, LeaseState, Role
from multivac_rsi.host import Host

#: The scheduler's own words for the refusal in that run.
WEBHOOK = ('Error!!! Submit rjob epfl6-eval: Internal error occurred: failed calling webhook '
           '"sys-k8s-controller.kubebrain.svc.rjob": context deadline exceeded (InternalError)')


def spec(label="solver-dev"):
    return LeaseSpec(role=Role.TRAIN, image="registry.example/test@sha256:" + "a" * 64, gpu=0,
                     timeout_s=60, label=label)


class RefusingBackend(FakeGpuBackend):
    """Refuses the next ``refusals`` submissions the way the scheduler did."""

    def __init__(self, refusals=0, **kwargs):
        super().__init__(**kwargs)
        self.refusals = refusals
        self.submissions = 0

    def provision(self, req):
        self.submissions += 1
        if self.refusals:
            self.refusals -= 1
            raise BackendError(WEBHOOK)
        return super().provision(req)


class PlacingBackend(FakeGpuBackend):
    """Places units on named nodes; the first ``losses`` are lost while coming up."""

    def __init__(self, losses=1, **kwargs):
        super().__init__(queue_polls=1, **kwargs)
        self.losses = losses
        self.nodes: dict[str, str] = {}
        self.avoided: list[str] = []

    def provision(self, req):
        handle = super().provision(req)
        self.nodes[str(handle)] = "node-%d" % len(self.nodes)
        if self.losses:
            self.losses -= 1
            self.units[handle].state = BackendState.GONE
        return handle

    def node_of(self, handle):
        return self.nodes.get(str(handle))

    def avoid_node(self, node):
        self.avoided.append(node)
        return True


def open_host(tmp_path, backend, **extra):
    host = Host.create(make_task(strict=False, extra=extra), backend, tmp_path / "run")
    host.gateway.lease_retry_backoff_s = 0
    return host


def notes(host, operation):
    return [entry for entry in host.ledger.of_kind(LedgerKind.NOTE)
            if isinstance(entry.data, dict) and entry.data.get("operation") == operation]


def test_waiting_on_a_lease_the_scheduler_refused_raises_lease_not_ready(tmp_path):
    host = open_host(tmp_path, RefusingBackend(refusals=1))
    try:
        compute = host.host_compute()
        lease = compute.request(spec())
        with pytest.raises(LeaseNotReady) as raised:
            compute.wait(lease, timeout_s=2)
        error = raised.value
        # Still a RuntimeError for every caller that caught that.
        assert isinstance(error, RuntimeError) and "terminal state FAILED before READY" in str(error)
        assert error.infrastructure is True
        assert (error.lease_id, error.state, error.handle, error.node) == (str(lease), "FAILED", None, None)
        assert "InternalError" in error.reason
        assert error.detail() == {"lease_id": str(lease), "lease_state": "FAILED",
                                  "handle": None, "node": None}
    finally:
        host.close()


def test_a_lease_failure_names_its_lease_handle_node_and_reason_in_the_ledger(tmp_path):
    host = open_host(tmp_path, RefusingBackend(refusals=1))
    try:
        lease = host.host_compute().request(spec())
        failures = [entry for entry in host.ledger.of_kind(LedgerKind.INFRA_FAILURE) if entry.ref == str(lease)]
        # The receipt and the diagnostic keep their shapes (budget identity).
        assert [bool(entry.data) for entry in failures] == [True, False]
        assert all(entry.charged is False for entry in failures)
        assert "InternalError" in failures[1].note
        [note] = notes(host, "lease_failed")
        assert note.ref == str(lease)
        assert note.data == {"operation": "lease_failed", "lease_id": str(lease), "role": "train",
                             "label": "solver-dev", "handle": None, "node": None,
                             "became_ready": False, "backend_reason": note.data["backend_reason"]}
        assert "InternalError" in note.data["backend_reason"]
    finally:
        host.close()


def test_request_ready_replaces_a_lease_that_failed_before_ready(tmp_path):
    backend = RefusingBackend(refusals=1)
    host = open_host(tmp_path, backend)
    try:
        compute = host.host_compute()
        lease = compute.request_ready(spec(), timeout_s=2)
        assert compute.state(lease) in (LeaseState.READY, LeaseState.RUNNING)
        assert backend.submissions == 2
        [retry] = notes(host, "lease_ready_retry")
        assert retry.data["attempt"] == 1 and retry.data["attempts"] == 3
        assert retry.data["failed_lease"] != str(lease) and retry.data["label"] == "solver-dev"
        # The failed lease is an unbilled infrastructure failure; the replacement
        # is billed once, on release, like any other lease.
        compute.release(lease)
        rows = host.ledger.of_kind(LedgerKind.LEASE)
        assert [entry.ref for entry in rows] == [str(lease)]
        assert all(entry.charged is False for entry in host.ledger.of_kind(LedgerKind.INFRA_FAILURE))
    finally:
        host.close()


def test_request_ready_gives_up_after_the_configured_fresh_leases(tmp_path):
    backend = RefusingBackend(refusals=10)
    host = open_host(tmp_path, backend, lease_ready_retries=1)
    try:
        with pytest.raises(LeaseNotReady) as raised:
            host.host_compute().request_ready(spec(), timeout_s=2)
        assert backend.submissions == 2
        assert raised.value.attempts == 2 and len(raised.value.failed_leases) == 2
        assert raised.value.failed_leases[-1] == raised.value.lease_id
        assert len(notes(host, "lease_ready_retry")) == 1
        assert len(notes(host, "lease_failed")) == 2
    finally:
        host.close()


def test_zero_lease_ready_retries_turns_replacement_off(tmp_path):
    backend = RefusingBackend(refusals=1)
    host = open_host(tmp_path, backend, lease_ready_retries=0)
    try:
        with pytest.raises(LeaseNotReady):
            host.host_compute().request_ready(spec(), timeout_s=2)
        assert backend.submissions == 1 and notes(host, "lease_ready_retry") == []
    finally:
        host.close()


@pytest.mark.parametrize("value", [-1, 1.5, "2", True])
def test_lease_ready_retries_must_be_a_nonnegative_integer(tmp_path, value):
    with pytest.raises(ValueError, match="lease_ready_retries"):
        Host.create(make_task(strict=False, extra={"lease_ready_retries": value}),
                    FakeGpuBackend(), tmp_path / "run")


def test_a_lease_lost_on_a_known_node_is_replaced_away_from_that_node(tmp_path):
    backend = PlacingBackend(losses=1)
    host = open_host(tmp_path, backend)
    try:
        lease = host.host_compute().request_ready(spec(), timeout_s=2)
        assert backend.avoided == ["node-0"]
        [retry] = notes(host, "lease_ready_retry")
        assert retry.data["node"] == "node-0" and retry.data["avoiding_node"] is True
        assert retry.data["handle"] is not None
        [failed] = notes(host, "lease_failed")
        assert failed.data["node"] == "node-0" and failed.data["handle"] == retry.data["handle"]
        assert host.gateway._live[lease].rec.state in (LeaseState.READY, LeaseState.RUNNING)
    finally:
        host.close()


def test_a_wait_that_times_out_in_the_queue_is_not_retried_and_releases_its_lease(tmp_path):
    # Still queued at the caller's deadline: a fresh submission would wait in
    # the same queue. Raised as a lease failure now, not a bare TimeoutError
    # (test_ready_deadline_is_infrastructure.py says why).
    backend = RefusingBackend(queue_polls=10 ** 9)
    host = open_host(tmp_path, backend)
    try:
        with pytest.raises(LeaseNotReady) as raised:
            host.host_compute().request_ready(spec(), timeout_s=0.2)
        assert raised.value.placed is False
        assert backend.submissions == 1
        [live] = host.gateway._live.values()
        assert live.rec.state.terminal
    finally:
        host.close()


def test_the_device_record_names_the_node_a_unit_was_placed_on(tmp_path):
    import json
    backend = PlacingBackend(losses=0)
    host = open_host(tmp_path, backend)
    try:
        host.host_compute().request_ready(spec(), timeout_s=2)
    finally:
        host.close()
    rows = [json.loads(line) for line in (tmp_path / "run/compute_device.jsonl").read_text().splitlines()]
    placed = [row["data"] for row in rows if row.get("type") == "resource" and row["data"].get("node")]
    assert placed and placed[-1]["node"] == "node-0" and placed[-1]["lease_id"]


def test_a_lease_ended_on_purpose_is_not_replaced(tmp_path, monkeypatch):
    """KILLED (a controller stop, research closing) is somebody's decision, not a failure."""
    backend = RefusingBackend()
    host = open_host(tmp_path, backend)
    try:
        def killed(lid, until="READY", timeout_s=3600, poll_s=0.05, requester=None):
            raise LeaseNotReady(f"lease {lid} reached terminal state KILLED before READY",
                                lease_id=str(lid), state=LeaseState.KILLED.value)
        monkeypatch.setattr(host.gateway, "wait", killed)
        with pytest.raises(LeaseNotReady) as raised:
            host.host_compute().request_ready(spec(), timeout_s=2)
        assert raised.value.state == "KILLED" and raised.value.attempts == 1
        assert backend.submissions == 1 and notes(host, "lease_ready_retry") == []
    finally:
        host.close()
