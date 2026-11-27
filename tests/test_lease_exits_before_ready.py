"""A unit that exits before its lease became READY failed; it does not wait out the caller.

acc11o-1126a (#11's rerun), lease ``lease-3f6ead4b12b5``, role heval: its own
device record (``evaluator_host/compute_device.jsonl``) reads ``pending`` ->
``starting`` (placed on a node) -> ``exited``, and its ledger says
``scheduler_queue_s 29.344``, ``boot_s 271.309``, ``provisioning_s 7207.715``.
The gateway mapped RUNNING to READY and GONE / PREEMPTED to a failure, but had no
branch for EXITED while the lease was still PROVISIONING -- so the lease stayed
PROVISIONING with its open phase ``exited``, which neither the queue bound
(PENDING) nor the boot bound (STARTING) reads. Nothing failed it; the evaluator's
own 7200 s wait ran out instead, with a bare ``TimeoutError`` classified
``unknown``, and the run ended at 8 of its 30 attempts.

A unit that has exited never becomes usable, so the lease failed the moment
the backend says so -- an ``infra_failure``, which ``request_ready`` already
replaces with a fresh lease, away from the node.
"""
import pytest

from fakes import FakeGpuBackend
from multivac_rsi.compute.backend import BackendState
from multivac_rsi.compute.lease import LeaseNotReady, LeaseState
from test_lease_ready_retry import notes, open_host, spec


class ExitingBackend(FakeGpuBackend):
    """Places units on named nodes; the first ``exits`` exit while coming up.

    The phase sequence is the measured one: one poll queued, one poll starting
    (placed), then ``exited`` -- never RUNNING.
    """

    def __init__(self, exits=1):
        super().__init__(queue_polls=1, boot_polls=1)
        self.exits = exits
        self.exiting: set = set()
        self.nodes: dict[str, str] = {}
        self.avoided: list[str] = []

    def provision(self, req):
        handle = super().provision(req)
        self.nodes[str(handle)] = "node-%d" % len(self.nodes)
        if self.exits:
            self.exits -= 1
            self.exiting.add(handle)
        return handle

    def status(self, h):
        state = super().status(h)
        if h in self.exiting and state == BackendState.RUNNING:
            self.units[h].state = BackendState.EXITED
            return BackendState.EXITED
        return state

    def node_of(self, handle):
        return self.nodes.get(str(handle))

    def avoid_node(self, node):
        self.avoided.append(node)
        return True


def test_a_unit_that_exited_before_ready_fails_its_lease_at_once(tmp_path):
    backend = ExitingBackend(exits=1)
    host = open_host(tmp_path, backend)
    try:
        compute = host.host_compute()
        lease = compute.request(spec())
        # Not the caller's deadline: the wait ends on the backend's own report.
        with pytest.raises(LeaseNotReady) as raised:
            compute.wait(lease, timeout_s=5)
        assert not isinstance(raised.value, TimeoutError)
        assert raised.value.state == LeaseState.FAILED.value
        assert raised.value.infrastructure is True
        assert raised.value.node == "node-0"
        assert "exited" in (raised.value.reason or "")
        [note] = notes(host, "lease_failed")
        assert note.data["became_ready"] is False and note.data["node"] == "node-0"
    finally:
        host.close()


def test_request_ready_replaces_it_away_from_the_node(tmp_path):
    backend = ExitingBackend(exits=1)
    host = open_host(tmp_path, backend)
    try:
        lease = host.host_compute().request_ready(spec(), timeout_s=5)
        assert host.gateway._live[lease].rec.state in (LeaseState.READY, LeaseState.RUNNING)
        assert backend.avoided == ["node-0"]
        [retry] = notes(host, "lease_ready_retry")
        assert retry.data["node"] == "node-0" and retry.data["attempt"] == 1
    finally:
        host.close()


def test_every_backend_state_of_a_lease_coming_up_is_bounded_or_ends_it():
    """No state may leave a PROVISIONING lease with no bound at all.

    The hole above was a state nobody read. This pins the whole enum, so a
    backend state added later has to be placed somewhere on purpose.
    """
    bounded = {BackendState.PENDING, BackendState.STARTING}   # queue / boot bounds
    becomes_ready = {BackendState.RUNNING}
    fails = {BackendState.EXITED, BackendState.GONE, BackendState.PREEMPTED}
    assert bounded | becomes_ready | fails == set(BackendState)
    assert not (bounded & fails) and not (becomes_ready & fails)
