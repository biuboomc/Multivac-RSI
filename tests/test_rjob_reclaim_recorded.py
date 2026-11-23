"""A second process stops a hard-killed run's rjob jobs by their recorded names.

FIX-B-2 (audit 二.18): `multivac-rsi-reclaim-leases --release` could not
release anything on rjob, because that backend destroys a job through its own
in-memory table and a successor process has none. The held-lease record now
carries the job's namespace; the rjob backend takes on a job by the record's
name and namespace exactly as written and stops that one name. Four gates: the
controller no longer owns the directory, the record names this run, the
scheduler shows the job stopped, and only names written in this run's records
are ever stopped -- nothing is listed, nothing matched by prefix or pattern.
"""
from types import SimpleNamespace

import pytest

from multivac_rsi.compute.backends.rjob_rlaunch import RjobRlaunchBackend
from multivac_rsi.compute.held_leases import HeldLeases, held_dir
from multivac_rsi.compute.lease import ExecResult
from multivac_rsi.run_takeover import reclaim_open_leases_detailed
from rjob_site import rjob_site
from test_rjob_rlaunch import FakeTransport, _req

NAMESPACE = "fixture-jobs"


def _adapter(tmp_path, transport, name, **options):
    identity = tmp_path / "id_ed25519"
    identity.write_text("fake-key\n", encoding="utf-8")
    root = tmp_path / ("rsi-" + name)
    root.mkdir()
    adapter = RjobRlaunchBackend(**rjob_site(transport=transport, identity_file=identity, ready_timeout_s=5,
                                             poll_interval_s=0.01, release_confirm_timeout_s=0.05,
                                             rsi_host_root=root, namespace=NAMESPACE, **options))
    adapter._channel_for = lambda _job: SimpleNamespace(run=lambda *a, **k: ExecResult(0, "", "", 0),
                                                        close=lambda: None)
    return adapter


def _record(run_dir, lease_id, handle, run_id="run-1", **extra):
    HeldLeases(held_dir(run_dir)).record({"lease_id": lease_id, "handle": handle, "run_id": run_id,
                                          "backend": "rjob_rlaunch", "state": "ready", **extra})


def _stops(transport):
    return [(argv, env) for argv, env in zip(transport.wire_calls, transport.envs)
            if len(argv) > 1 and argv[1] in ("stop", "delete")]


@pytest.fixture
def cluster(tmp_path):
    """Jobs a killed controller submitted, and a fresh adapter in another process."""
    transport = FakeTransport()
    killed = _adapter(tmp_path, transport, "killed")
    ours, neighbour = killed.provision(_req()), killed.provision(_req())
    successor = _adapter(tmp_path, transport, "successor")
    run_dir = tmp_path / "run"
    return SimpleNamespace(transport=transport, killed=killed, ours=ours, neighbour=neighbour,
                           successor=successor, run_dir=run_dir)


def test_the_record_carries_the_namespace_the_job_was_submitted_into(cluster):
    assert cluster.killed.unit_namespace(cluster.ours) == NAMESPACE
    assert cluster.successor.unit_namespace(cluster.ours) is None  # never seen there


def test_the_gateway_writes_the_namespace_into_the_held_record(tmp_path):
    from conftest import make_task
    from fakes import FakeGpuBackend
    from multivac_rsi.compute.lease import LeaseSpec, LeaseState, Role
    from multivac_rsi.host import Host
    backend = FakeGpuBackend()
    backend.unit_namespace = lambda handle: NAMESPACE
    host = Host.create(make_task(strict=False), backend, tmp_path / "run")
    try:
        client = host.agent_context().compute
        lid = client.request(LeaseSpec(role=Role.TRAIN, image="registry.example/t@sha256:" + "a" * 64,
                                       gpu=1, timeout_s=600))
        assert client.wait(lid, timeout_s=1) == LeaseState.READY
        record, = [e for e in HeldLeases(held_dir(host.run_dir)).entries() if e["lease_id"] == str(lid)]
        assert record["namespace"] == NAMESPACE and record["handle"]
    finally:
        host.close()


def test_a_successor_stops_exactly_the_recorded_job_in_its_namespace(cluster):
    _record(cluster.run_dir, "lease-1", str(cluster.ours), namespace=NAMESPACE)
    cluster.transport.calls.clear(); cluster.transport.wire_calls.clear(); cluster.transport.envs.clear()
    outcome = reclaim_open_leases_detailed(cluster.run_dir, cluster.successor, run_id="run-1")
    assert outcome == {"reclaimed": ["lease-1"], "needs_inspection": []}
    assert _stops(cluster.transport) == [(["rjob", "stop", str(cluster.ours)], {"KUBEBRAIN_NAMESPACE": NAMESPACE})]
    assert cluster.transport.stopped == {str(cluster.ours)}  # the neighbour, same prefix, untouched
    assert not HeldLeases(held_dir(cluster.run_dir)).entries()


def test_a_record_without_a_namespace_is_reported_and_nothing_is_stopped(cluster):
    _record(cluster.run_dir, "lease-1", str(cluster.ours))  # written before 2026-11-23
    outcome = reclaim_open_leases_detailed(cluster.run_dir, cluster.successor, run_id="run-1")
    item, = outcome["needs_inspection"]
    assert item["reason"] == "missing_namespace_cannot_stop_automatically" and item["handle"] == str(cluster.ours)
    assert _stops(cluster.transport) == [] and HeldLeases(held_dir(cluster.run_dir)).entries()


def test_another_runs_record_is_not_stopped(cluster):
    _record(cluster.run_dir, "lease-2", str(cluster.neighbour), run_id="run-2", namespace=NAMESPACE)
    outcome = reclaim_open_leases_detailed(cluster.run_dir, cluster.successor, run_id="run-1")
    assert outcome["needs_inspection"][0]["reason"] == "belongs_to_another_run"
    assert _stops(cluster.transport) == []


@pytest.mark.parametrize("handle", ["other-team-job-1", "rsi", "rsi-x --force", "-rsi-x"])
def test_a_name_this_adapter_could_not_have_made_is_refused(cluster, handle):
    _record(cluster.run_dir, "lease-1", handle, namespace=NAMESPACE)
    outcome = reclaim_open_leases_detailed(cluster.run_dir, cluster.successor, run_id="run-1")
    assert outcome["needs_inspection"][0]["reason"] == "adopt_refused"
    assert _stops(cluster.transport) == []


def test_an_adapter_that_keeps_jobs_refuses_rather_than_claims_a_release(cluster, tmp_path):
    keeper = _adapter(tmp_path, cluster.transport, "keeper", keep_job_on_destroy=True)
    _record(cluster.run_dir, "lease-1", str(cluster.ours), namespace=NAMESPACE)
    outcome = reclaim_open_leases_detailed(cluster.run_dir, keeper, run_id="run-1")
    assert outcome["needs_inspection"][0]["reason"] == "adopt_refused" and _stops(cluster.transport) == []


def test_a_stop_the_scheduler_does_not_confirm_keeps_the_record(cluster, monkeypatch):
    _record(cluster.run_dir, "lease-1", str(cluster.ours), namespace=NAMESPACE)
    monkeypatch.setattr(cluster.transport, "stopped", type("Ignored", (set,), {"update": lambda self, *a: None})())
    outcome = reclaim_open_leases_detailed(cluster.run_dir, cluster.successor, run_id="run-1")
    assert outcome["needs_inspection"][0]["reason"] == "release_unconfirmed"
    assert HeldLeases(held_dir(cluster.run_dir)).entries()


def test_the_listing_shows_the_namespace_for_a_manual_stop(cluster):
    from multivac_rsi.lease_reclaim import _lines, held_report
    _record(cluster.run_dir, "lease-1", str(cluster.ours), namespace=NAMESPACE)
    report = held_report(cluster.run_dir)
    assert report["leases"][0]["namespace"] == NAMESPACE
    assert "namespace=" + NAMESPACE in "\n".join(_lines(report, released=False))
