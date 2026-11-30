"""A lease the scheduler never places is stopped, released, and ends the run.

On 2026-11-16 an AIME26 run's Agent lease waited 60390 s (16.8 h) in the
scheduler's queue -- the quota refused it -- while the controller polled under
a one-day queue bound, until an operator stopped the run. A placement timeout
(default 30 min, configurable per unit and per role, unit > run > site) now
stops such a lease, confirms its release, and ends the run with
``stop: placement_timeout`` naming the lease, its role and the scheduler's last
reason. Both sides of the pool are covered: a 0-card (CPU) lease and a carded
(GPU) one.
"""
from __future__ import annotations

import json
import time

import pytest

from conftest import make_task
from fakes import FakeGpuBackend
from rjob_site import rjob_site
from test_rjob_rlaunch import CmdResult, FakeTransport, _req

from multivac_rsi.budget import LedgerKind
from multivac_rsi.compute.backend import BackendState
from multivac_rsi_runtime_rjob.rjob_rlaunch import RjobRlaunchBackend
from multivac_rsi.compute.gateway import (DEFAULT_PLACEMENT_TIMEOUT_S, GPU_ROLE_PLACEMENT_TIMEOUT_S, GPU_ROLES,
                                    PLACEMENT_TIMEOUT_STOP)
from multivac_rsi.compute.lease import LeaseSpec, LeaseState, PlacementTimeout, Role
from multivac_rsi.compute.resolver import ComputeBackendResolver
from multivac_rsi.evaluation_backend import classify_failure
from multivac_rsi.host import Host
from multivac_rsi.placement import apply_placement, parse_placement_timeout
from multivac_rsi_runtime_rjob.deployment import parse_placement, unit_options

IMAGE = "registry.example/test@sha256:" + "a" * 64
REASON = "0/1936 nodes are available: insufficient quota for charged group"


class QueuedBackend(FakeGpuBackend):
    """Stays PENDING forever and, like the rjob device, can say why."""

    def __init__(self, **kwargs):
        super().__init__(queue_polls=10 ** 9, **kwargs)
        self.reasons_read: list[str] = []
        self.destroyed: list[str] = []

    def scheduler_reason(self, h):
        self.reasons_read.append(str(h))
        # Read before the unit is stopped: a stopped job no longer says why.
        assert self.units[h].state == BackendState.PENDING
        return REASON

    def destroy(self, h):
        self.destroyed.append(str(h))
        return super().destroy(h)


def open_host(tmp_path, backend=None, **extra):
    return Host.create(make_task(strict=False, extra=extra), backend or QueuedBackend(), tmp_path / "run")


def notes(host, name):
    return [entry.data for entry in host.ledger if entry.note == name]


@pytest.mark.parametrize("role,gpu", [(Role.AGENT, 0), (Role.TRAIN, 1)], ids=["cpu", "gpu"])
def test_a_lease_never_placed_is_stopped_released_and_named(tmp_path, role, gpu):
    backend = QueuedBackend()
    host = open_host(tmp_path, backend, placement_timeout_s=0.05)
    try:
        client = host.host_compute()
        lease = client.request(LeaseSpec(role=role, image=IMAGE, gpu=gpu, timeout_s=600, label="probe"))
        time.sleep(0.1)
        with pytest.raises(PlacementTimeout) as caught:
            client.wait(lease, timeout_s=5)
        detail = caught.value.placement_timeout
        assert detail["lease_id"] == str(lease)
        assert detail["role"] == role.value and detail["gpu"] == gpu and detail["label"] == "probe"
        assert detail["scheduler_reason"] == REASON
        assert detail["bound_s"] == 0.05 and detail["waited_s"] > 0.05
        assert detail["release_confirmed"] is True and detail["release_final_state"] == "gone"
        assert backend.destroyed == [detail["handle"]]
        assert host.gateway._live[lease].rec.state == LeaseState.FAILED
        recorded = notes(host, "placement timeout")
        assert len(recorded) == 1 and recorded[0]["operation"] == "placement_timeout"
        assert recorded[0]["scheduler_reason"] == REASON and recorded[0]["role"] == role.value
        # Nothing ran and nothing is billed.
        assert all(entry.charged is False for entry in host.ledger.of_kind(LedgerKind.INFRA_FAILURE))
        # It travels with the failure, so an evaluation that hit it carries it.
        assert caught.value.detail()["placement_timeout"] == detail
    finally:
        host.close()


def test_an_unconfirmed_release_is_said_so(tmp_path):
    class Stuck(QueuedBackend):
        def destroy(self, h):
            from multivac_rsi.compute.backend import DestroyReport
            from multivac_rsi.compute.lease import Usage
            self.destroyed.append(str(h))
            return DestroyReport(h, Usage(), BackendState.PENDING)

    host = open_host(tmp_path, Stuck(), placement_timeout_s=0.05)
    try:
        client = host.host_compute()
        lease = client.request(LeaseSpec(role=Role.TRAIN, image=IMAGE, gpu=1, timeout_s=600))
        time.sleep(0.1)
        with pytest.raises(PlacementTimeout) as caught:
            client.wait(lease, timeout_s=5)
        assert caught.value.placement_timeout["release_confirmed"] is False
        assert caught.value.placement_timeout["release_final_state"] == "pending"
    finally:
        host.close()


def test_a_placement_timeout_is_not_replaced_by_a_fresh_lease(tmp_path):
    """A fresh submission would wait in the same queue; ``request_ready`` raises at once."""
    backend = QueuedBackend()
    host = open_host(tmp_path, backend, placement_timeout_s=0.05, lease_ready_retries=2)
    host.gateway.lease_retry_backoff_s = 0
    try:
        with pytest.raises(PlacementTimeout):
            host.gateway.request_ready(LeaseSpec(role=Role.TRAIN, image=IMAGE, gpu=1, timeout_s=600),
                                       timeout_s=5)
        assert len(backend.provisioned) == 1
    finally:
        host.close()


def test_the_default_bound_is_half_an_hour_and_two_hours_for_gpu_roles(tmp_path):
    host = open_host(tmp_path)
    try:
        assert DEFAULT_PLACEMENT_TIMEOUT_S == 1800.0 and GPU_ROLE_PLACEMENT_TIMEOUT_S == 7200.0
        for role in Role:
            expected = 7200.0 if role.value in GPU_ROLES else 1800.0
            assert host.gateway.placement_timeout_s(role) == expected, role
    finally:
        host.close()


def test_precedence_is_unit_then_run_then_site_and_per_role(tmp_path):
    backend = QueuedBackend()
    backend.placement_timeout_s = {"train": 7200.0}            # unit (run placement merged in)
    backend.site_placement_timeout_s = {"default": 900.0, "heval": 60.0}  # site
    host = open_host(tmp_path, backend, placement_timeout_s={"agent": 600})  # run overrides
    try:
        gateway = host.gateway
        assert gateway.placement_timeout_s(Role.TRAIN) == 7200.0   # the unit names it
        assert gateway.placement_timeout_s(Role.AGENT) == 600.0    # the run names it
        assert gateway.placement_timeout_s(Role.HEVAL) == 60.0     # only the site names it
        assert gateway.placement_timeout_s(Role.INFER) == 900.0    # the site's default
    finally:
        host.close()


def test_the_older_queue_timeout_still_sets_the_run_level(tmp_path):
    backend = QueuedBackend()
    backend.site_placement_timeout_s = {"default": 900.0}
    host = open_host(tmp_path, backend, queue_timeout_s=4321)
    try:
        assert host.gateway.placement_timeout_s(Role.WORKER) == 4321.0
    finally:
        host.close()


def test_zero_disables_the_bound_for_a_role(tmp_path):
    host = open_host(tmp_path, placement_timeout_s={"default": 0.05, "agent": 0})
    try:
        client = host.host_compute()
        lease = client.request(LeaseSpec(role=Role.AGENT, image=IMAGE, gpu=0, timeout_s=600))
        time.sleep(0.1)
        assert client.state(lease) == LeaseState.PROVISIONING
        assert notes(host, "placement timeout") == []
    finally:
        host.close()


@pytest.mark.parametrize("value", ["soon", -1, {"trainer": 5}, {}, True])
def test_a_value_that_is_not_seconds_per_role_is_refused(value):
    with pytest.raises(ValueError):
        parse_placement_timeout(value)


def test_the_placement_section_carries_it_to_units_as_a_block():
    assert parse_placement({"placement_timeout_s": {"default": 1800, "train": 7200}}) == \
        {"placement_timeout_s": {"default": 1800, "train": 7200}}
    assert unit_options({}, {"placement_timeout_s": 600})["placement_timeout_s"] == 600
    # A unit that names its own keeps all of it.
    assert unit_options({"placement_timeout_s": {"heval": 60}}, {"placement_timeout_s": 600}) == \
        {"placement_timeout_s": {"heval": 60}}
    config = apply_placement({"placement": {"placement_timeout_s": 600},
                              "compute": {"backend": "rjob", "options": {}}})
    assert config["compute"]["options"]["placement_timeout_s"] == 600


def test_the_resolver_hands_the_bound_to_the_gateway_not_the_backend(tmp_path):
    backend = ComputeBackendResolver().create({"backend": "local", "options": {
        "root": str(tmp_path / "units"), "placement_timeout_s": {"train": 60},
        "site_placement_timeout_s": 120}})
    assert backend.placement_timeout_s == {"train": 60.0}
    assert backend.site_placement_timeout_s == {"default": 120.0}
    with pytest.raises(ValueError):
        ComputeBackendResolver().create({"backend": "local", "options": {
            "root": str(tmp_path / "units"), "placement_timeout_s": "soon"}})


def test_the_site_profile_names_it():
    from multivac_rsi.site_profile import OPTIONAL_SITE_FIELDS
    assert OPTIONAL_SITE_FIELDS["placement_timeout_s"] == "site_placement_timeout_s"


def test_an_evaluation_that_hit_it_is_infrastructure_and_not_retried():
    error = PlacementTimeout("x", lease_id="lease-1", state="failed",
                             detail={"lease_id": "lease-1", "role": "heval"})
    failure = classify_failure(RuntimeError("wrapped").with_traceback(None))
    assert failure.kind == "unknown"
    try:
        raise RuntimeError("evaluation failed") from error
    except RuntimeError as wrapped:
        failure = classify_failure(wrapped)
    assert failure.kind == "infrastructure" and failure.retryable is False
    assert failure.detail["placement_timeout"] == {"lease_id": "lease-1", "role": "heval"}


# --------------------------------------------------------------- the run's end

def test_the_run_ends_with_stop_placement_timeout(tmp_path):
    from multivac_rsi import run_config
    host = open_host(tmp_path)
    try:
        detail = {"lease_id": "lease-1", "role": "agent", "scheduler_reason": REASON,
                  "waited_s": 1801.0, "bound_s": 1800.0, "release_confirmed": True}
        error = PlacementTimeout("never placed", lease_id="lease-1", state="failed", detail=detail)
        try:
            raise RuntimeError("agent session failed") from error
        except RuntimeError as wrapped:
            found = run_config._placement_timeout_of(wrapped)
        assert found == detail
        report = run_config._placement_timeout_ending(host, None, {**found, "failure_stage": "provisioning"},
                                                      failure_stage="provisioning")
        assert report["stop"] == PLACEMENT_TIMEOUT_STOP == "placement_timeout"
        assert report["ok"] is False and report["agent_stop"] == "not_started"
        assert report["placement_timeout"]["scheduler_reason"] == REASON
        lines = [json.loads(line) for line in
                 (host.run_dir / "monitor_trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
        entry = [line for line in lines if "placement_timeout" in json.dumps(line)]
        assert entry and REASON in json.dumps(entry[-1]) and "lease-1" in json.dumps(entry[-1])
    finally:
        host.close()


def test_an_evaluation_infrastructure_failure_on_it_ends_the_run_the_same_way():
    from multivac_rsi import run_config
    from multivac_rsi.eval_broker import EvaluationInfrastructureError
    detail = {"lease_id": "lease-2", "role": "heval"}
    error = EvaluationInfrastructureError("x", detail={"stage": "evaluation", "placement_timeout": detail})
    assert run_config._placement_timeout_of(error) == detail
    assert run_config._placement_timeout_of(RuntimeError("other")) is None


# ------------------------------------------------------------ the rjob device

class EventsTransport(FakeTransport):
    def __init__(self, events: str):
        super().__init__(get_body="11-16 07:00:00 [INFO] rjob x: Pending\n  |- replica x-a: PENDING\n")
        self.events = events

    def run(self, argv, timeout_s=120, env=None, cwd=None):
        if len(argv) > 1 and argv[1] == "events":
            self.calls.append(list(argv))
            self.envs.append(dict(env) if env else None)
            return CmdResult(0, self.events, "", 0.01)
        return super().run(argv, timeout_s=timeout_s, env=env, cwd=cwd)


def test_the_rjob_device_reads_the_last_scheduler_event(tmp_path):
    identity = tmp_path / "id"
    identity.write_text("k\n", encoding="utf-8")
    root = tmp_path / "rsi"
    root.mkdir()
    transport = EventsTransport("11-16 06:55:00: Created replica (1)\n"
                                "11-16 07:01:02: " + REASON + " (12)\n")
    backend = RjobRlaunchBackend(**rjob_site(transport=transport, identity_file=identity, ready_timeout_s=5,
                                             poll_interval_s=0.05, rsi_host_root=root))
    handle = backend.provision(_req(gpu=0))
    assert backend.status(handle) == BackendState.PENDING
    assert backend.scheduler_reason(handle) == REASON + " (x12)"
    events = [call for call in transport.calls if call[1] == "events"]
    assert events and events[-1][2] == str(handle)
    assert backend.scheduler_reason("no-such-job") is None
    transport.events = ""
    assert backend.scheduler_reason(handle) is None


def test_the_monitor_result_names_it(tmp_path):
    from multivac_rsi.monitoring.runtime import RuntimeObserver
    host = open_host(tmp_path)
    try:
        detail = {"lease_id": "lease-3", "role": "agent", "scheduler_reason": REASON}
        observer = RuntimeObserver(host, interval_s=60).start()
        observer.close(report={"ok": False, "stop": "placement_timeout", "placement_timeout": detail}, failed=True)
        result = json.loads((host.run_dir / "control/monitor_result.json").read_text(encoding="utf-8"))
        assert result["stop"] == "placement_timeout" and result["placement_timeout"] == detail
    finally:
        host.close()
