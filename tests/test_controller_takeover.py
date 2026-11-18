"""A controller that dies must not take its run's compute with it (platform line, 11-19).

**These tests are red by design.** They state what a 39-93 hour run needs from
the platform when the controller process or the control machine goes away, and
the mechanism is not there yet. Each one is a fact an operator needs, not a
shape of an implementation, so a rename of the proposed names
(``control/compute_leases/open/``, ``rsiplat.run_takeover``) leaves them
meaningful.

What is missing today, with the evidence that it is missing:

* **A lease a controller holds is in no file.** ``ledger.jsonl`` gets a row only
  when a lease *settles* (``budget.charge_lease``), so a lease that was
  requested and is still held leaves nothing behind. The hash-chained
  ``control/compute_leases`` journal (``compute/retention_journal.py``) is
  written only when the backend declares ``retained_resources``
  (``compute/gateway.py`` ``_persist_retained``), and no backend in this tree
  declares it -- ``run_facts.py`` says so itself: "control/compute_leases is an
  empty directory once the run is over". A successor therefore cannot find, let
  alone release, the jobs its predecessor holds.
* **Nothing ends a lease unless someone asks.** ``PolicyGateway.sweep()`` has no
  production caller at all, and ``_enforce_timeout`` runs only inside
  ``wait``/``exec``/``state``. A dead controller asks nothing, so the only
  backstop left is the rjob placeholder's own ``sleep(timeout_s + 600)``
  (``compute/placeholder.py``) -- a long double-hold window in a 93 hour run.
* **Nothing says who owns a run directory.** Liveness is inferred by reading
  ``/proc/<pid>/cmdline`` (``run_resume.py``), which a reused pid defeats and a
  dead control machine makes meaningless.

Deliberately not asserted here, because the design question is still open: what
verdict a *different machine's* fresh heartbeat deserves (no automatic
cross-machine arbitration), and what happens to an evaluation that was running
when the controller died (re-score the same candidate, or abandon that attempt).
"""
from __future__ import annotations

import json
import time

import pytest

from rsiplat.budget import LedgerKind
from rsiplat.compute.lease import LeaseSpec, LeaseState, Role
from rsiplat.host import Host

from conftest import make_task
from fakes import FakeGpuBackend

HELD = "control/compute_leases/open"


def _gpu_host(tmp_path, backend, **task_kw):
    task = make_task(strict=True, **task_kw)
    return Host.create(task, backend, tmp_path / "r", secrets={"AGENT_LLM_KEY": "k", "JUDGE_LLM_KEY": "j"})


def _held(run_dir):
    return {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in (run_dir / HELD).glob("*.json")}


# ---- what the run holds, while it holds it ----------------------------------
def test_a_lease_is_on_disk_while_it_is_held(tmp_path):
    """A successor needs the backend handle of every lease its predecessor still holds."""
    backend = FakeGpuBackend()
    host = _gpu_host(tmp_path, backend)
    try:
        context = host.agent_context()
        lease = context.compute.request(LeaseSpec(role=Role.TRAIN, image="x", timeout_s=600, gpu=1))
        assert context.compute.wait(lease, timeout_s=5) == LeaseState.READY
        held = _held(host.run_dir)
        assert str(lease) in held, "a held lease must be recorded where a successor can read it"
        record = held[str(lease)]
        assert record["role"] == Role.TRAIN.value and int(record["gpu"]) == 1
        assert record["backend"] and record["handle"], "the handle is what releases it from outside this process"
        context.compute.release(lease)
        assert str(lease) not in _held(host.run_dir), "a settled lease is no longer held"
    finally:
        host.close()


def test_a_successor_releases_what_its_predecessor_held(tmp_path):
    """The crash case: the predecessor never ran its release path, and the GPU is still charged."""
    from rsiplat.run_takeover import reclaim_open_leases
    backend = FakeGpuBackend()
    host = _gpu_host(tmp_path, backend)
    context = host.agent_context()
    lease = context.compute.request(LeaseSpec(role=Role.TRAIN, image="x", timeout_s=600, gpu=1))
    assert context.compute.wait(lease, timeout_s=5) == LeaseState.READY
    run_dir = host.run_dir
    del host, context  # a controller that was killed: no close(), no release, no abort

    reclaimed = reclaim_open_leases(run_dir, backend)
    assert [str(item) for item in reclaimed] == [str(lease)]
    assert not _held(run_dir), "what was reclaimed is no longer held"
    assert reclaim_open_leases(run_dir, backend) == [], "taking over twice reclaims nothing twice"


def test_a_lease_past_its_timeout_ends_without_anyone_asking(tmp_path):
    """Nothing in this test asks the gateway anything after the lease is ready.

    The ledger is read, never the lease state: asking for the state is itself
    what ends a timed-out lease today, which is exactly the defect.
    """
    backend = FakeGpuBackend()
    host = _gpu_host(tmp_path, backend)
    try:
        context = host.agent_context()
        lease = context.compute.request(LeaseSpec(role=Role.ENV, image="x", timeout_s=1))
        assert context.compute.wait(lease, timeout_s=5) == LeaseState.READY
        deadline = time.time() + 15
        while time.time() < deadline:
            if any("TIMEOUT" in entry.note for entry in host.ledger.of_kind(LedgerKind.LEASE)):
                break
            time.sleep(0.25)
        assert any("TIMEOUT" in entry.note for entry in host.ledger.of_kind(LedgerKind.LEASE)), (
            "a controller nobody is asking anything still has to end a lease past its timeout")
    finally:
        host.close()


# ---- who owns the run directory ---------------------------------------------
def test_a_live_run_refuses_a_second_controller(tmp_path):
    from rsiplat.run_takeover import claim_ownership, owner_verdict
    run_dir = tmp_path / "run"
    (run_dir / "control").mkdir(parents=True)
    owner = claim_ownership(run_dir)
    assert owner["pid"] and owner["host"]
    verdict = owner_verdict(run_dir)
    assert verdict["owned"] is True and verdict["reason"] == "heartbeat_fresh"
    with pytest.raises(ValueError, match="owns"):
        claim_ownership(run_dir)


def test_an_expired_heartbeat_can_be_taken_over_and_the_handover_is_recorded(tmp_path, monkeypatch):
    from rsiplat import run_takeover
    run_dir = tmp_path / "run"
    (run_dir / "control").mkdir(parents=True)
    first = run_takeover.claim_ownership(run_dir)
    # The predecessor stopped writing its heartbeat: its wall clock stands still
    # while this one moves on, which is all a successor can observe.
    monkeypatch.setattr(run_takeover, "now_wall", lambda: time.time() + 10 * run_takeover.HEARTBEAT_INTERVAL_S)
    verdict = run_takeover.owner_verdict(run_dir)
    assert verdict["owned"] is False and verdict["reason"] == "heartbeat_expired"
    second = run_takeover.claim_ownership(run_dir)
    assert second["pid"] == first["pid"], "same process here, but a new ownership record"
    history = [json.loads(line) for line in
               (run_dir / "control/resume_history.jsonl").read_text(encoding="utf-8").splitlines()]
    assert history[-1]["previous"]["started_at_wall"] == first["started_at_wall"]
    assert history[-1]["verdict"]["reason"] == "heartbeat_expired"
