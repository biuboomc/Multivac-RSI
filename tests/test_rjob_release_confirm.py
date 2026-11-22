"""A lease is released when the scheduler shows its job stopped, not when ``rjob stop`` returns.

v02gpu-c2-aime26-20261113c (2026-11-13) recorded three H200 leases as
``state: gone, released: true`` while ``rjob get`` showed all three jobs
Running for nine more minutes. Two facts made that possible:

* the carded leases were submitted into ``gpu_namespace`` but every later
  ``get``/``stop`` resolved ``namespace``, where those jobs do not exist; and
* ``rjob stop`` exits 0 for a job it cannot see (the CLI logs
  ``non-existent rjob to stop`` and returns success), and ``destroy``
  reported GONE whatever the stop did.

The fake cluster below keeps jobs per namespace and answers the way the CLI
does: an empty listing with exit 0 for a job it cannot see, and a "successful"
stop that changes nothing.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.compute import scp_profile as profile
from multivac_rsi.compute.backend import BackendState, DestroyReport, Usage
from multivac_rsi.compute.backends.rjob_rlaunch import RjobRlaunchBackend
from multivac_rsi.compute.device_runtime import ComputeDeviceRuntime
from multivac_rsi.compute.lease import ExecResult
from multivac_rsi.compute.transport import CmdResult

from rjob_site import RJOB_SITE, rjob_site
from test_rjob_rlaunch import _req

GPU_GROUP = "fixture_gpu_pool"


class Cluster:
    """Jobs live in a namespace; the CLI sees only the one it resolves."""

    def __init__(self, *, stop_takes_effect: bool = True, stopping_gets: int = 0,
                 get_fails_after_stop: bool = False, invisible: bool = False):
        self.jobs: dict[str, dict] = {}
        self.calls: list[tuple[list[str], str]] = []
        self.stop_takes_effect = stop_takes_effect
        self.stopping_gets = stopping_gets
        self.get_fails_after_stop = get_fails_after_stop
        self.invisible = invisible  # get lists nothing, as from another namespace

    def run(self, argv, timeout_s=120, env=None, cwd=None):
        if len(argv) > 3 and argv[1] == "-c" and "automountServiceAccountToken" in argv[2]:
            argv = ["rjob", *argv[3:]]  # the SDK submit wrapper takes the CLI's arguments
        resolved = (env or {}).get("KUBEBRAIN_NAMESPACE", "workspace-default")
        self.calls.append((list(argv), resolved))
        cmd = argv[1] if len(argv) > 1 else ""
        if cmd == "submit":
            name = next(a.split("=", 1)[1] for a in argv if a.startswith("--name=")) + "-99999999"
            ns = next((a.split("=", 1)[1] for a in argv if a.startswith("--namespace=")), resolved)
            self.jobs[name] = {"ns": ns, "state": "Running", "replica": "RUNNING", "stopping": 0}
            return CmdResult(0, f"created rjob_name: {name}\n", "", 0.01)
        name = argv[2] if len(argv) > 2 else ""
        job = self.jobs.get(name)
        visible = job is not None and job["ns"] == resolved and not self.invisible
        if cmd == "get":
            if job is not None and job.get("stop_requested") and self.get_fails_after_stop:
                return CmdResult(1, "", "connection refused", 0.01)
            if not visible:
                return CmdResult(0, "", "", 0.01)  # what the CLI prints for a job it cannot see
            if job["stopping"] > 0:
                job["stopping"] -= 1
                state, replica = "Stopping", "STOPPING"
            else:
                state, replica = job["state"], job["replica"]
            return CmdResult(0, (
                f"11-13 19:11:05 [INFO] rjob {name}: {state}\n"
                f"11-13 19:11:05 [INFO]   |- task t0: 1 replicas\n"
                f"11-13 19:11:05 [INFO]        |- replica {name}-cdvz9: {replica}, gpu-host\n"), "", 0.01)
        if cmd in ("stop", "delete"):
            if job is not None:
                job["stop_requested"] = True
            if not visible:
                # brainpp/rjob/__main__.py: logging.error(...) and exit 0
                return CmdResult(0, "", f"[ERROR] non-existent rjob to {cmd}: {name}\n", 0.01)
            if self.stop_takes_effect:
                if cmd == "delete":
                    del self.jobs[name]
                else:
                    job.update(state="Stopped", replica="STOPPED", stopping=self.stopping_gets)
            return CmdResult(0, "", f"[INFO] stopped rjob {name}\n", 0.01)
        return CmdResult(0, "", "", 0.01)

    def sent(self, verb: str) -> list[tuple[list[str], str]]:
        return [(argv, ns) for argv, ns in self.calls if len(argv) > 1 and argv[1] == verb]


@pytest.fixture
def identity(tmp_path: Path) -> Path:
    p = tmp_path / "id_ed25519"
    p.write_text("fake-key\n", encoding="utf-8")
    return p


def _backend(identity, tmp_path, monkeypatch, cluster, *, confirm_s: float = 0.0, **options):
    root = tmp_path / "rsi"
    root.mkdir(exist_ok=True)
    b = RjobRlaunchBackend(**rjob_site(
        transport=cluster, identity_file=identity, ready_timeout_s=5,
        poll_interval_s=0.05, rsi_host_root=root, **options))
    monkeypatch.setattr(b, "_channel_for", lambda _: SimpleNamespace(
        run=lambda *a, **k: ExecResult(0, "", "", 0), close=lambda: None))
    # Set on the instance so the same test runs unchanged against the old code.
    monkeypatch.setattr(b, "_release_confirm_timeout_s", confirm_s, raising=False)
    return b


def _split(identity, tmp_path, monkeypatch, cluster, **kw):
    return _backend(identity, tmp_path, monkeypatch, cluster,
                    namespace="zero-card-ns", gpu_charged_group=GPU_GROUP,
                    gpu_namespace="carded-ns", gpu_ssh_namespace="carded-ns", **kw)


# ------------------------------------------------------------- the namespace
def test_a_carded_lease_is_observed_in_the_namespace_it_was_submitted_into(
        identity, tmp_path, monkeypatch):
    """The run's GPU leases sat in PROVISIONING for 2029s while the pod ran."""
    cluster = Cluster()
    b = _split(identity, tmp_path, monkeypatch, cluster)
    h = b.provision(_req(gpu=1))
    assert cluster.jobs[str(h)]["ns"] == "carded-ns"
    assert b.status(h) == BackendState.RUNNING
    assert all(ns == "carded-ns" for _, ns in cluster.sent("get"))


def test_a_carded_lease_is_stopped_where_it_runs(identity, tmp_path, monkeypatch):
    cluster = Cluster()
    b = _split(identity, tmp_path, monkeypatch, cluster)
    h = b.provision(_req(gpu=1))
    report = b.destroy(h)
    assert [ns for _, ns in cluster.sent("stop")] == ["carded-ns"]
    assert cluster.jobs[str(h)]["state"] == "Stopped"
    assert report.final_state == BackendState.GONE


def test_a_zero_card_lease_still_uses_the_zero_card_namespace(identity, tmp_path, monkeypatch):
    cluster = Cluster()
    b = _split(identity, tmp_path, monkeypatch, cluster)
    h = b.provision(_req(gpu=0))
    assert b.status(h) == BackendState.RUNNING
    assert b.destroy(h).final_state == BackendState.GONE
    assert {ns for _, ns in cluster.calls} == {"zero-card-ns"}


# --------------------------------------------------- confirmation, not exit 0
def test_a_stop_that_changed_nothing_is_not_a_release(identity, tmp_path, monkeypatch):
    """``rjob stop`` exits 0 whether or not anything stopped."""
    cluster = Cluster(stop_takes_effect=False)
    b = _backend(identity, tmp_path, monkeypatch, cluster)
    h = b.provision(_req(gpu=1))
    report = b.destroy(h)
    assert cluster.jobs[str(h)]["state"] == "Running"
    assert report.final_state == BackendState.RUNNING
    # The handle is not retired: status still asks the scheduler, and a later
    # destroy tries the stop again instead of answering GONE from memory.
    assert b.status(h) == BackendState.RUNNING
    b.destroy(h)
    assert len(cluster.sent("stop")) == 2


def test_an_empty_listing_after_stop_is_not_a_release(identity, tmp_path, monkeypatch):
    """An empty ``rjob get`` is what a job in another namespace looks like."""
    cluster = Cluster(invisible=True)
    b = _backend(identity, tmp_path, monkeypatch, cluster)
    h = b.provision(_req(gpu=1))
    report = b.destroy(h)
    assert report.final_state != BackendState.GONE
    assert b.status(h) != BackendState.GONE


def test_an_unreachable_scheduler_leaves_the_release_unconfirmed(identity, tmp_path, monkeypatch):
    cluster = Cluster(stop_takes_effect=False, get_fails_after_stop=True)
    b = _backend(identity, tmp_path, monkeypatch, cluster)
    h = b.provision(_req(gpu=1))
    assert b.destroy(h).final_state != BackendState.GONE


def test_release_waits_through_stopping_until_stopped(identity, tmp_path, monkeypatch):
    """STOPPING still holds the pod and its cards; only STOPPED releases."""
    cluster = Cluster(stopping_gets=2)
    b = _backend(identity, tmp_path, monkeypatch, cluster, confirm_s=10.0)
    h = b.provision(_req(gpu=1))
    before = len(cluster.sent("get"))
    assert b.destroy(h).final_state == BackendState.GONE
    assert len(cluster.sent("get")) - before >= 3  # one before stop, two STOPPING, one STOPPED
    assert cluster.jobs[str(h)]["stopping"] == 0


def test_a_delete_is_confirmed_by_the_job_leaving_the_listing(identity, tmp_path, monkeypatch):
    cluster = Cluster()
    b = _backend(identity, tmp_path, monkeypatch, cluster, delete_job_on_destroy=True)
    h = b.provision(_req(gpu=1))
    assert b.destroy(h).final_state == BackendState.GONE
    assert str(h) not in cluster.jobs


def test_a_delete_of_a_job_never_seen_is_not_confirmed(identity, tmp_path, monkeypatch):
    cluster = Cluster(invisible=True)
    b = _backend(identity, tmp_path, monkeypatch, cluster, delete_job_on_destroy=True)
    h = b.provision(_req(gpu=1))
    assert b.destroy(h).final_state != BackendState.GONE


# ------------------------------------------------------------ what is recorded
def test_the_device_journal_records_an_unconfirmed_release_not_gone(
        identity, tmp_path, monkeypatch):
    """compute_device.jsonl said ``state: gone, released: true`` for running jobs."""
    cluster = Cluster(stop_takes_effect=False)
    b = _backend(identity, tmp_path, monkeypatch, cluster)
    journal = tmp_path / "compute_device.jsonl"
    runtime = ComputeDeviceRuntime("compute:fixture", b, journal=journal)
    handle = runtime.call("compute.provision", profile.lease_arguments(_req(gpu=1)))["handle"]
    result = runtime.call("compute.release", {"handle": handle})
    assert result["resource_released"] is False
    assert result["final_state"] == BackendState.RUNNING.value
    last = [json.loads(line) for line in journal.read_text().splitlines()
            if json.loads(line).get("type") == "resource"][-1]["data"]
    assert last["released"] is False and last["release_unconfirmed"] is True
    assert last["state"] == "running"
    state = runtime.state()
    assert state["state"] == "needs_attention"
    # A restarted device reads the same journal and still knows the unit is out there.
    again = ComputeDeviceRuntime("compute:fixture", b, journal=journal)
    assert again.state()["state"] == "needs_attention"


def test_the_gateway_leaves_a_ledger_note_naming_an_unconfirmed_unit():
    from multivac_rsi.budget import LedgerKind
    from multivac_rsi.compute.gateway import PolicyGateway
    from multivac_rsi.compute.lease import Role

    notes = []
    fake = SimpleNamespace(
        backend=SimpleNamespace(destroy=lambda h: DestroyReport(handle=h, usage=Usage(),
                                                                final_state=BackendState.RUNNING)),
        budget=SimpleNamespace(ledger=SimpleNamespace(record=lambda kind, **kw: notes.append((kind, kw)))))
    live = SimpleNamespace(handle="rsi-job-1", rec=SimpleNamespace(id="lease-1", spec=SimpleNamespace(role=Role.TRAIN)))
    report = PolicyGateway._destroy(fake, live)
    assert report.final_state == BackendState.RUNNING
    [(kind, kw)] = notes
    assert kind == LedgerKind.NOTE and kw["ref"] == "lease-1"
    assert kw["data"]["operation"] == "release_unconfirmed"
    assert kw["data"]["handle"] == "rsi-job-1" and kw["data"]["final_state"] == "running"

    notes.clear()
    fake.backend = SimpleNamespace(destroy=lambda h: DestroyReport(handle=h, usage=Usage(),
                                                                   final_state=BackendState.GONE))
    PolicyGateway._destroy(fake, live)
    assert notes == []


def test_the_option_is_a_constructor_argument(identity, tmp_path):
    root = tmp_path / "rsi-opt"
    root.mkdir()
    b = RjobRlaunchBackend(**rjob_site(transport=Cluster(), identity_file=identity,
                                       rsi_host_root=root, release_confirm_timeout_s=42))
    assert b._release_confirm_timeout_s == 42.0
