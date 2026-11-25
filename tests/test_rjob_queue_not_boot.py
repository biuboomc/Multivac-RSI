"""A replica the scheduler has not placed is the queue, not a boot.

``BackendState.PENDING`` is documented as the scheduler's queue and ``STARTING``
as image pull and container create, and the gateway bounds them apart on
purpose: "a full pool is not a broken image, and one of them is worth waiting
out" (``gateway._enforce_timeout``). ``rjob get`` reports an unplaced replica as
STARTING with no node while the job's own phase is Inqueue, and ``_map_state``
read only the replica's word, so a full pool was charged to the boot bound.

Measured on accept05-osworld-1125a and accept06-osworld-1124a (2026-11-25).
``lease-d842065cf8a2`` is the sharpest witness, and its timeline is the fixture
below: submitted 04:10:24Z, Inqueue until 05:10:15Z, placed on
gpu-l-lg-cmc-h-h200-0298, Starting for 17 seconds, deleted 05:10:32Z by the
platform's own 3600 s boot bound (armed at 04:10:27Z). The run recorded
``scheduler_queue_s 4.403 / boot_s 3601.323`` for a wait that was 3591 s of
queue and 17 s of boot -- the two numbers almost exactly inverted -- and the
verdict was ``unclassified_error`` / ``LeaseNotReady`` rather than the
``placement_timeout`` the platform has for "the pool was full".
"""
from __future__ import annotations

import time

import pytest

from conftest import make_task
from fakes import FakeGpuBackend
from multivac_rsi.compute.backend import BackendState
from multivac_rsi.compute.backends.rjob_rlaunch import RjobRlaunchBackend
from multivac_rsi.compute.gateway import (DEFAULT_PLACEMENT_TIMEOUT_S,
                                          GPU_ROLE_PLACEMENT_TIMEOUT_S)
from multivac_rsi.compute.lease import LeaseSpec, Role
from multivac_rsi.host import Host

IMAGE = "registry.example/test@sha256:" + "a" * 64

#: ``rjob get`` for lease-d842065cf8a2 while it was still Inqueue: the replica
#: says STARTING and names no node.
QUEUED = ("11-25 13:11:02 [INFO] phase Inqueue will refer to unknown\n"
          "11-25 13:11:02 [INFO] rjob self-osworld-harness-27b-20261125-121024-b64-b53b7: Unknown\n"
          "11-25 13:11:02 [INFO]   |- task t0: 1 replicas {'active': 0, 'pending': 0}\n"
          "11-25 13:11:02 [INFO]        |- replica "
          "self-osworld-harness-27b-20261125-121024-b64-b53b7-clq5w: STARTING, \n")

#: The same job seventeen seconds before it was deleted, now placed.
PLACED = ("11-25 13:10:20 [INFO] rjob self-osworld-harness-27b-20261125-121024-b64-b53b7: Unknown\n"
          "11-25 13:10:20 [INFO]   |- task t0: 1 replicas {'active': 1}\n"
          "11-25 13:10:20 [INFO]        |- replica "
          "self-osworld-harness-27b-20261125-121024-b64-b53b7-clq5w: STARTING, "
          "gpu-node-0298.host.example\n")


def backend() -> RjobRlaunchBackend:
    """The parsing and mapping are pure, so no site, transport or key is needed."""
    return RjobRlaunchBackend.__new__(RjobRlaunchBackend)


def mapped(text: str) -> BackendState:
    """What the backend makes of one ``rjob get``, node included."""
    rjob = backend()
    job_state, _replica, replica_state, node = rjob._parse_get_placed(text)
    return rjob._map_state(job_state, replica_state, node)


def test_the_fixture_is_the_real_thing():
    """The two snapshots differ in exactly one thing: whether a node is named."""
    rjob = backend()
    assert rjob._parse_get_placed(QUEUED)[2] == "STARTING"
    assert rjob._parse_get_placed(QUEUED)[3] is None
    assert rjob._parse_get_placed(PLACED)[2] == "STARTING"
    assert rjob._parse_get_placed(PLACED)[3] == "gpu-node-0298.host.example"


def test_an_unplaced_replica_is_the_queue():
    """The hour lease-d842065cf8a2 spent Inqueue belongs to the queue phase."""
    assert mapped(QUEUED) is BackendState.PENDING


def test_a_placed_replica_is_the_boot():
    """Once a machine is assigned, the same STARTING really is coming up."""
    assert mapped(PLACED) is BackendState.STARTING


def test_a_running_replica_is_unaffected():
    """The fix must not reach any state that can only follow placement."""
    running = PLACED.replace("STARTING,", "RUNNING,")
    assert mapped(running) is BackendState.RUNNING


def test_an_unplaced_replica_with_no_node_still_maps_without_one():
    """``_map_state`` keeps working for callers that cannot supply a node."""
    rjob = backend()
    assert rjob._map_state("Unknown", "RUNNING") is BackendState.RUNNING
    assert rjob._map_state("Stopped", "STOPPED") is BackendState.GONE
    # With no node known, a pre-run replica is credited to the queue, which is
    # the generous side and what the gateway already does for an unrecognised
    # state (``_observe_phase``).
    assert rjob._map_state("Unknown", "STARTING") is BackendState.PENDING


def test_the_phase_split_follows_the_real_timeline(tmp_path, monkeypatch):
    """3591 s of queue and 17 s of boot, not the inverse the run recorded."""
    from multivac_rsi.compute import gateway as gateway_module

    clock = {"now": 1000.0}
    monkeypatch.setattr(gateway_module.time, "monotonic", lambda: clock["now"])

    class Live:
        phase_seconds: dict = {}
        phase = None
        phase_at = None

    live = Live()
    live.phase_seconds = {}
    host = Host.create(make_task(strict=False), FakeGpuBackend(), tmp_path / "run")
    try:
        observe = host.gateway._observe_phase
        spent = host.gateway._phase_spent
        observe(live, BackendState.PENDING)              # submitted, 04:10:24Z
        clock["now"] += 3591.0                           # Inqueue the whole hour
        observe(live, mapped(QUEUED))                    # the last poll before placement
        observe(live, mapped(PLACED))                    # placed, 05:10:15Z
        clock["now"] += 17.0                             # Starting, until 05:10:32Z
        assert spent(live, BackendState.PENDING.value) == pytest.approx(3591.0, abs=1.0)
        assert spent(live, BackendState.STARTING.value) == pytest.approx(17.0, abs=1.0)
        # The run recorded the inverse of this: queue 4.403 s, boot 3601.323 s.
        assert spent(live, BackendState.STARTING.value) < 60.0
    finally:
        host.close()


def test_a_card_lease_waits_the_gpu_placement_bound(tmp_path):
    """A deploy lease that holds a card is a GPU wait, whatever its role is called.

    ``GPU_ROLES`` names four roles and ``deploy`` is not one of them, so the
    27B service that both layers of an OSWorld run depend on was bounded by the
    half-hour meant for a lease that holds no device. The reason the GPU bound
    is longer applies to it exactly: "a busy GPU queue ending an evaluation
    after hours of Agent work costs more than two hours of waiting on a dead
    lease" (``GPU_ROLE_PLACEMENT_TIMEOUT_S``).
    """
    host = Host.create(make_task(strict=False), FakeGpuBackend(), tmp_path / "run")
    try:
        bound = host.gateway.placement_timeout_s
        # The role on its own still answers what it always answered: deploy is
        # not one of the four GPU roles.
        assert bound(Role.DEPLOY) == DEFAULT_PLACEMENT_TIMEOUT_S
        # A deploy lease that holds a card waits in the queue a card waits in.
        assert bound(Role.DEPLOY, gpu=1) == GPU_ROLE_PLACEMENT_TIMEOUT_S
        # Asking for no card leaves the short bound in place.
        assert bound(Role.DEPLOY, gpu=0) == DEFAULT_PLACEMENT_TIMEOUT_S
        # A role that was already a GPU role keeps its bound either way.
        assert bound(Role.TRAIN) == GPU_ROLE_PLACEMENT_TIMEOUT_S
        assert bound(Role.TRAIN, gpu=1) == GPU_ROLE_PLACEMENT_TIMEOUT_S
    finally:
        host.close()


def test_the_refresh_path_reports_the_queue(monkeypatch):
    """The backend's own refresh, whose signature never changed, says PENDING.

    This is the witness that does not depend on the new arguments: it asks the
    backend what state the lease is in while the scheduler holds it Inqueue,
    which is the question the gateway's two bounds are drawn on.
    """
    from multivac_rsi.compute.backends import rjob_rlaunch

    rjob = backend()
    job = rjob_rlaunch._Job.__new__(rjob_rlaunch._Job)
    job.job_name = "self-osworld-harness-27b-20261125-121024-b64-b53b7"
    job.namespace = None
    job.replica = None
    job.ssh_user = None
    job.node = None
    job.gpu = 1
    job.state = BackendState.PENDING
    job.destroyed = False
    import threading
    job.lock = threading.RLock()

    monkeypatch.setattr(rjob, "_run_rjob", lambda *a, **k: (QUEUED, ""))
    monkeypatch.setattr(rjob, "_log", lambda *a, **k: None)
    monkeypatch.setattr(rjob, "_ssh_user_for", lambda replica, gpu=0: "user")
    assert rjob._refresh(job) is BackendState.PENDING
    assert job.node is None

    monkeypatch.setattr(rjob, "_run_rjob", lambda *a, **k: (PLACED, ""))
    assert rjob._refresh(job) is BackendState.STARTING
    assert job.node == "gpu-node-0298.host.example"


def test_the_card_bound_is_the_one_the_default_gives(tmp_path, monkeypatch):
    """The card count reaches the bound that is actually applied, not just the helper.

    ``placement_timeout_s`` takes the card count, and the gateway's only
    production call passes it -- but reverting that one keyword left every test
    green, so the second half of this fix had no guard where it is used. The
    two defaults are moved far apart and no run-level override is set, so the
    bound recorded on a real placement timeout says which default was taken.
    """
    from multivac_rsi.compute import gateway as gateway_module
    from multivac_rsi.compute.lease import PlacementTimeout
    from test_placement_timeout import QueuedBackend

    monkeypatch.setattr(gateway_module, "GPU_ROLE_PLACEMENT_TIMEOUT_S", 0.2)
    monkeypatch.setattr(gateway_module, "DEFAULT_PLACEMENT_TIMEOUT_S", 0.02)

    # No placement_timeout_s here: a run-level override would answer before the
    # default is ever consulted, which is why the parametrised test next door
    # cannot reach this.
    host = Host.create(make_task(strict=False), QueuedBackend(), tmp_path / "run")
    try:
        client = host.host_compute()
        lease = client.request(LeaseSpec(role=Role.DEPLOY, image=IMAGE, gpu=1, timeout_s=600,
                                         label="service"))
        time.sleep(0.3)
        with pytest.raises(PlacementTimeout) as caught:
            client.wait(lease, timeout_s=5)
        detail = caught.value.placement_timeout
        # The GPU default, not the bare one -- and it outlived the bare one.
        assert detail["bound_s"] == 0.2
        assert detail["waited_s"] > 0.02
        assert detail["gpu"] == 1 and detail["role"] == "deploy"
    finally:
        host.close()


def test_an_unplaced_rjob_lease_ends_the_run_with_placement_timeout(tmp_path, monkeypatch):
    """One test from the real `rjob get` text to the run's own stop value.

    The phase split and the bound are pinned above; the stop value is pinned by
    tests that drive a backend reporting PENDING directly, which never reaches
    ``_map_state``. This walks the seam: the text the scheduler prints for an
    unplaced replica, through the backend's refresh, to the ending the run
    records.
    """
    from multivac_rsi import run_config
    from multivac_rsi.compute import gateway as gateway_module
    from multivac_rsi.compute.gateway import PLACEMENT_TIMEOUT_STOP
    from multivac_rsi.compute.lease import PlacementTimeout
    from rjob_site import rjob_site
    from test_rjob_rlaunch import CmdResult, FakeTransport

    class Unplaced(FakeTransport):
        """Answers ``get`` the way the scheduler does for a replica it has not placed."""

        def run(self, argv, timeout_s=120, env=None, cwd=None):
            command = argv[1] if len(argv) > 1 else ""
            if command == "get" and (argv[2] if len(argv) > 2 else "job") not in self.stopped:
                name = argv[2] if len(argv) > 2 else "job"
                self.calls.append(list(argv))
                return CmdResult(0, QUEUED.replace(
                    "self-osworld-harness-27b-20261125-121024-b64-b53b7", name), "", 0.01)
            return super().run(argv, timeout_s=timeout_s, env=env, cwd=cwd)

    identity = tmp_path / "id"
    identity.write_text("k\n", encoding="utf-8")
    root = tmp_path / "rsi"
    root.mkdir()
    rjob = RjobRlaunchBackend(**rjob_site(transport=Unplaced(), identity_file=identity,
                                          ready_timeout_s=5, poll_interval_s=0.05,
                                          rsi_host_root=root))
    # placement_timeout_s bounds the queue phase only; the boot phase keeps the
    # 3600 s provisioning bound, far outside this test.
    host = Host.create(make_task(strict=False, extra={"placement_timeout_s": 0.6}), rjob,
                       tmp_path / "run")

    class Clock:
        """The gateway's clock, moved by this test and by the gateway's own sleeps.

        The queue phase opens inside ``request()`` and the first observation
        lands after it. On this host that gap alone measured 0.36 s run alone
        and 1.29 s run behind the rest of the file, so a real-clock version of
        this test reaches any bound it could sleep past before the mapping has
        been consulted even once -- it passed with the node clause reverted.
        Standing the clock still puts in the queue phase only the seconds the
        test puts there, which makes the mapping the one thing that decides it.
        """

        def __init__(self) -> None:
            self.now = 1000.0

        def monotonic(self) -> float:
            return self.now

        def sleep(self, seconds: float) -> None:
            self.now += seconds

        def __getattr__(self, name):
            return getattr(time, name)

    clock = Clock()
    monkeypatch.setattr(gateway_module, "time", clock)
    try:
        client = host.host_compute()
        lease = client.request(LeaseSpec(role=Role.DEPLOY, image=IMAGE, gpu=1, timeout_s=600,
                                         label="service"))
        # One observation while the replica is unplaced, with the clock standing
        # still: this is the seam. _map_state picks the phase the second below is
        # credited to, and only the queue phase is bounded by placement_timeout_s
        # -- read as STARTING, that second goes to the boot phase instead, whose
        # bound is an hour away, and wait() runs out its own deadline.
        client.state(lease)
        assert host.gateway._live_of(lease).phase == BackendState.PENDING.value
        clock.now += 1.0
        with pytest.raises(PlacementTimeout) as caught:
            client.wait(lease, timeout_s=5)
        detail = caught.value.placement_timeout
        # It died on the queue, not on the boot, although the text said STARTING.
        assert detail["bound_s"] == 0.6
        assert detail["waited_s"] == pytest.approx(1.0, abs=0.01)
        ending = run_config._placement_timeout_ending(
            host, None, {**detail, "failure_stage": "provisioning"}, failure_stage="provisioning")
        assert ending["stop"] == PLACEMENT_TIMEOUT_STOP == "placement_timeout"
        assert ending["ok"] is False
    finally:
        host.close()


def test_a_line_after_the_replica_line_is_not_a_node():
    """The node group stops at the end of the replica's line.

    Both readers build their text as ``stdout + "\n" + stderr``, and rjob
    writes to stderr on this host, so a line after the replica line is
    ordinary. With a newline-crossing separator the next line's first token --
    a timestamp -- was read as the node, which would put an unplaced replica
    back on the boot bound.
    """
    rjob = backend()
    trailing = QUEUED + "11-25 13:11:03 [INFO] something else\n"
    assert rjob._parse_get_placed(trailing)[3] is None
    assert mapped(trailing) is BackendState.PENDING
    # No comma at all, and a following line: still no node.
    assert rjob._parse_get_placed("rjob x: Unknown\n  |- replica x-a: STARTING\n"
                                  "11-25 13:11:03 [INFO] tail\n")[3] is None
    # A real node on the replica's own line is still read.
    assert rjob._parse_get_placed(PLACED + "11-25 13:11:03 [INFO] tail\n")[3] == \
        "gpu-node-0298.host.example"
