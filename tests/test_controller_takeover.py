"""A controller that dies must not take its run's compute with it (platform line, 11-19).

These state what a 39-93 hour run needs from the platform when the controller
process or the control machine goes away. They were written red, before the
mechanism existed; layer 0 of the resume work (:mod:`multivac_rsi.run_takeover`,
:mod:`multivac_rsi.compute.held_leases`, ``Host.start_maintenance``) is what makes
them pass.

What was missing, and why each test is the fact it is:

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

The ordering of the verdict is itself one of these facts, and it is
conservative in one direction only: **a live controller is never declared
dead.** An expired heartbeat alone must not condemn a process that is still
running, or a second controller would start on a live run and two processes
would hold the same GPUs. What a dead controller leaves behind is decided by
what can be observed -- a reaped pid, a previous boot of this machine -- and
never by the clock alone where something better can be read.

Deliberately not asserted here, because it belongs to the next layer: what
happens to an evaluation that was running when the controller died (re-score
the same candidate as a retry of that attempt, or abandon it).
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import replace
from types import SimpleNamespace
from pathlib import Path

import pytest

import multivac_rsi

from multivac_rsi.budget import LedgerKind
from multivac_rsi.compute.lease import LeaseSpec, LeaseState, Role
from multivac_rsi.host import Host

from conftest import make_task
from fakes import FakeGpuBackend

HELD = "control/compute_leases/open"


class ColdStartBackend(FakeGpuBackend):
    """A backend that can stop a unit some earlier process started.

    The production rjob device cannot: ``destroy`` looks the handle up in the
    table of the process that submitted it. A backend that genuinely can says
    so with ``reclaims_foreign_units``, and nothing in the tree does -- so this
    is the only place a cold release is exercised at all.
    """

    def capabilities(self):
        return replace(super().capabilities(), reclaims_foreign_units=True)


class LongCommandBackend(FakeGpuBackend):
    """A backend whose ``exec`` takes as long as the command it was given.

    ``FakeGpuBackend.exec`` returns immediately, which is the one thing a real
    Agent session is not: what matters here is that the gateway holds that
    lease's lock for the whole of the call, for hours at a time.
    """

    command_s = 5.0

    def exec(self, handle, argv, env, timeout_s, *, inactivity_timeout_s=0):
        time.sleep(self.command_s)
        return super().exec(handle, argv, env, timeout_s, inactivity_timeout_s=inactivity_timeout_s)


def _reaped_process():
    """A pid that really ran and was reaped, with the start ticks it really had.

    Both halves matter: the pid alone can be reused by something else, and the
    start ticks are what say "this is not that process".
    """
    import subprocess
    from multivac_rsi.run_takeover import process_start_ticks
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        ticks = process_start_ticks(child.pid)
    finally:
        child.kill()
        child.wait()
    return child.pid, ticks


def _gpu_host(tmp_path, backend, **task_kw):
    task = make_task(strict=True, **task_kw)
    return Host.create(task, backend, tmp_path / "r", secrets={"AGENT_LLM_KEY": "k", "JUDGE_LLM_KEY": "j"})


def _tree(run_dir):
    """Every path under a run directory, so "it wrote nothing" means nothing at all."""
    return sorted(str(path.relative_to(run_dir)) for path in run_dir.rglob("*"))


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
    """The crash case: the predecessor never ran its release path, and the GPU is still charged.

    The successor is a **new backend instance**, as a new process would be: the
    record on disk is the only thing it has to go on. Reusing the predecessor's
    instance would have tested nothing -- that object already knows the unit.
    """
    from multivac_rsi.run_takeover import reclaim_open_leases
    host = _gpu_host(tmp_path, ColdStartBackend())
    context = host.agent_context()
    lease = context.compute.request(LeaseSpec(role=Role.TRAIN, image="x", timeout_s=600, gpu=1))
    assert context.compute.wait(lease, timeout_s=5) == LeaseState.READY
    run_dir = host.run_dir
    del host, context  # a controller that was killed: no close(), no release, no abort

    successor = ColdStartBackend()
    reclaimed = reclaim_open_leases(run_dir, successor)
    assert [str(item) for item in reclaimed] == [str(lease)]
    assert not _held(run_dir), "what was reclaimed is no longer held"
    assert reclaim_open_leases(run_dir, successor) == [], "taking over twice reclaims nothing twice"


def test_a_backend_that_cannot_stop_a_foreign_unit_reports_instead_of_claiming(tmp_path):
    """What is true today, said out loud, because the alternative is a false release.

    ``FakeGpuBackend.destroy`` answers "gone" for a handle it has never seen,
    and so does the rjob device. A successor that took that answer at face
    value would announce a release that never happened and lease fresh cards
    beside the ones still held. So the record is kept, the lease is reported
    for inspection, and nothing is claimed.
    """
    from multivac_rsi.run_takeover import HISTORY_FILE, reclaim_open_leases
    host = _gpu_host(tmp_path, FakeGpuBackend())
    context = host.agent_context()
    lease = context.compute.request(LeaseSpec(role=Role.TRAIN, image="x", timeout_s=600, gpu=1))
    assert context.compute.wait(lease, timeout_s=5) == LeaseState.READY
    run_dir = host.run_dir
    del host, context

    assert reclaim_open_leases(run_dir, FakeGpuBackend()) == [], "nothing may be reported as released"
    assert str(lease) in _held(run_dir), "a lease nobody could stop stays on the books"
    history = [json.loads(line) for line in
               (run_dir / HISTORY_FILE).read_text(encoding="utf-8").splitlines()]
    pending, = history[-1]["needs_inspection"]
    assert pending["lease_id"] == str(lease)
    assert pending["reason"] == "backend_cannot_reclaim_foreign_units"
    assert pending["handle"], "the operator is told which unit to go and stop"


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
        host.start_maintenance(interval_s=0.5)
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
    from multivac_rsi.run_takeover import OwnershipRefused, claim_ownership, owner_verdict
    run_dir = tmp_path / "run"
    (run_dir / "control").mkdir(parents=True)
    owner = claim_ownership(run_dir)
    assert owner["pid"] and owner["host"] and owner["boot_id"] and owner["pid_namespace"]
    verdict = owner_verdict(run_dir)
    assert verdict["owned"] is True
    # The recorded pid is this process, in this boot and this pid namespace, so
    # it can be asked about directly; the heartbeat is the fallback.
    assert verdict["reason"] == "process_alive" and verdict["pid_comparable"] is True
    with pytest.raises(OwnershipRefused, match="owns"):
        claim_ownership(run_dir)


def test_a_dead_controllers_run_can_be_taken_over_and_the_handover_is_recorded(tmp_path):
    """A controller that is provably gone: its pid was reaped on this very boot."""
    from multivac_rsi import run_takeover
    run_dir = tmp_path / "run"
    (run_dir / "control").mkdir(parents=True)
    first = run_takeover.claim_ownership(run_dir)
    pid, ticks = _reaped_process()
    if ticks is None:
        pytest.skip("this host has no readable /proc: process identity cannot be recorded")
    (run_dir / run_takeover.OWNER_FILE).write_text(
        json.dumps({**first, "pid": pid, "pid_start_ticks": ticks}), encoding="utf-8")

    verdict = run_takeover.owner_verdict(run_dir)
    assert verdict["owned"] is False and verdict["reason"] == "process_gone"
    second = run_takeover.claim_ownership(run_dir)
    assert second["pid"] == os.getpid(), "the successor records itself, not its predecessor"
    history = [json.loads(line) for line in
               (run_dir / run_takeover.HISTORY_FILE).read_text(encoding="utf-8").splitlines()]
    assert history[-1]["previous"]["pid"] == pid
    assert history[-1]["verdict"]["reason"] == "process_gone"


def test_an_expired_heartbeat_does_not_condemn_a_controller_that_is_still_running(tmp_path, monkeypatch):
    """The dangerous half of the verdict, and the reason for its ordering.

    A beat is a write to a shared filesystem inside a process that is also
    driving an Agent session; it can be late for reasons that have nothing to
    do with the controller being dead. Condemning it on the clock alone would
    let a second controller start on a live run, and the two would hold the
    same GPUs. So a beating controller is never condemned, however late its
    beat and however busy it is.

    What a running process is *not* is evidence of progress -- it only proves
    that pid was not reused -- so once nothing has beaten for the expiry window
    this stops being decided here: still refused by default, and takeable with
    an operator's force, because from out here a slow controller and a wedged
    one are the same picture.
    """
    from multivac_rsi import run_takeover
    if run_takeover.process_start_ticks() is None:
        pytest.skip("this host has no readable /proc: liveness cannot be observed")
    run_dir = tmp_path / "run"
    (run_dir / "control").mkdir(parents=True)
    run_takeover.claim_ownership(run_dir)  # this very process, and it is alive
    monkeypatch.setattr(run_takeover, "now_wall",
                        lambda: time.time() + 100 * run_takeover.HEARTBEAT_INTERVAL_S)

    verdict = run_takeover.owner_verdict(run_dir)
    assert verdict["heartbeat_age_s"] > run_takeover.expiry_s(), "the heartbeat is long expired"
    assert verdict["owned"] is True and verdict["reason"] == "process_alive_but_unbeaten", (
        "a live controller is not judged dead")
    with pytest.raises(run_takeover.OwnershipRefused, match="owns"):
        run_takeover.claim_ownership(run_dir)

    # And the force path that did not exist: a controller wedged in its own
    # teardown reads exactly like this one, and before this its run directory
    # could never be claimed by anybody again.
    assert verdict["process_condition"]["state"] in set("RSDTtWXZ"), verdict["process_condition"]
    forced = run_takeover.owner_verdict(run_dir, force=True)
    assert forced["owned"] is False and forced["reason"] == "forced_takeover"

    # A beating controller stays untouchable, force or no force.
    assert run_takeover.beat(run_dir) is True
    monkeypatch.setattr(run_takeover, "now_wall", time.time)
    for force in (False, True):
        again = run_takeover.owner_verdict(run_dir, force=force)
        assert again["owned"] is True and again["reason"] == "process_alive", again["reason"]


def test_a_run_can_be_taken_over_after_the_control_host_reboots(tmp_path, monkeypatch):
    """How a controller mostly dies here: the machine under it goes down.

    A reboot is not read off an id -- no id available here can tell this
    container from the next one. It is read off the heartbeat: nothing has
    beaten since the machine went down, and the hostname is the same logical
    host, so it can be taken over without an operator's word.
    """
    from multivac_rsi import run_takeover
    run_dir = tmp_path / "run"
    (run_dir / "control").mkdir(parents=True)
    first = run_takeover.claim_ownership(run_dir)
    (run_dir / run_takeover.OWNER_FILE).write_text(
        json.dumps({**first, "boot_id": "11111111-1111-4111-8111-111111111111"}), encoding="utf-8")
    monkeypatch.setattr(run_takeover, "now_wall",
                        lambda: time.time() + 10 * run_takeover.HEARTBEAT_INTERVAL_S)

    verdict = run_takeover.owner_verdict(run_dir)
    assert verdict["pid_comparable"] is False and verdict["same_host"] is True
    assert verdict["owned"] is False and verdict["reason"] == "heartbeat_expired"
    second = run_takeover.claim_ownership(run_dir)
    assert second["boot_id"] == run_takeover.boot_id()
    history = [json.loads(line) for line in
               (run_dir / run_takeover.HISTORY_FILE).read_text(encoding="utf-8").splitlines()]
    assert history[-1]["verdict"]["reason"] == "heartbeat_expired"


def test_where_process_identity_cannot_be_read_the_heartbeat_is_all_there_is(tmp_path, monkeypatch):
    """The fallback, which is the only place the clock decides on its own.

    A record with no process identity has nothing to outrank the heartbeat, so
    an expired one is taken at its word -- which is why the record says whether
    it has that identity rather than leaving a reader to guess.
    """
    from multivac_rsi import run_takeover
    run_dir = tmp_path / "run"
    (run_dir / "control").mkdir(parents=True)
    first = run_takeover.claim_ownership(run_dir)
    (run_dir / run_takeover.OWNER_FILE).write_text(
        json.dumps({**first, "pid_start_ticks": None}), encoding="utf-8")
    monkeypatch.setattr(run_takeover, "now_wall",
                        lambda: time.time() + 10 * run_takeover.HEARTBEAT_INTERVAL_S)

    verdict = run_takeover.owner_verdict(run_dir)
    assert verdict["owned"] is False and verdict["reason"] == "heartbeat_expired"
    run_takeover.claim_ownership(run_dir)


def test_another_hosts_expired_heartbeat_needs_an_operators_word(tmp_path, monkeypatch):
    """An expired heartbeat from a host this process cannot see proves nothing.

    That host may be dead, or the network to it may be. There is no automatic
    cross-host arbitration: an operator says so, and that decision is recorded
    like any other.
    """
    from multivac_rsi import run_takeover
    run_dir = tmp_path / "run"
    (run_dir / "control").mkdir(parents=True)
    run_takeover.claim_ownership(run_dir)
    elsewhere = {**run_takeover.owner_record(run_dir), "host": "another-control-host",
                 "boot_id": "another-boot", "pid_namespace": "pid:[4026539999]"}
    (run_dir / run_takeover.OWNER_FILE).write_text(json.dumps(elsewhere), encoding="utf-8")
    monkeypatch.setattr(run_takeover, "now_wall",
                        lambda: time.time() + 10 * run_takeover.HEARTBEAT_INTERVAL_S)

    verdict = run_takeover.owner_verdict(run_dir)
    assert verdict["owned"] is True and verdict["reason"] == "other_host_needs_force"
    with pytest.raises(run_takeover.OwnershipRefused, match="owns"):
        run_takeover.claim_ownership(run_dir)

    forced = run_takeover.owner_verdict(run_dir, force=True)
    assert forced["owned"] is False and forced["reason"] == "forced_takeover"
    run_takeover.claim_ownership(run_dir, force=True)
    history = [json.loads(line) for line in
               (run_dir / run_takeover.HISTORY_FILE).read_text(encoding="utf-8").splitlines()]
    assert history[-1]["verdict"] == {"reason": "forced_takeover", "same_host": False,
                                      "pid_comparable": False, "forced": True}
    assert history[-1]["previous"]["host"] == "another-control-host"


def test_the_takeover_document_does_not_name_this_deployment_s_login():
    """The claim above is in the document too, and there it named the deployment.

    ``docs/CONTROLLER_TAKEOVER.md`` illustrated "the hostname is fixed by the
    deployment" with this deployment's own cluster login name -- the value of
    ``rjob_ssh_cluster_user`` in the git-ignored site profile. The leak check
    could not see it: it compares whole site values, and that one is ten
    lowercase letters with no ``/``, ``.``, ``:``, ``-`` or ``_`` in it, so the
    separator rule that keeps the check from firing on ordinary prose skips it.
    Everywhere else in the repository that name appears only inside a value the
    configurations write as ``{site:...}`` -- 28 of the profile's values contain
    it as a path component -- which is how one document could carry it in the
    clear while every check stayed green.

    Until the check reads values like that too, this is what keeps the
    placeholder in place: the sentence has to still be there, and it has to
    still be a placeholder.
    """
    doc = (Path(__file__).resolve().parents[1] / "docs/CONTROLLER_TAKEOVER.md"
           ).read_text(encoding="utf-8")
    bullets = [line for line in doc.splitlines() if line.startswith("* **hostname ")]
    assert len(bullets) == 1, (
        "the hostname bullet moved or was renamed; it is the one that used to name"
        " this deployment, so look at it again")
    assert "`CLUSTER_USER`" in bullets[0], (
        "the hostname bullet no longer uses a placeholder, so it may be naming a real"
        " login again: %r" % bullets[0][:60])


def test_another_pod_on_this_node_is_not_this_process(tmp_path):
    """The shape this platform actually runs in, and the one that nearly lost a run.

    ``h-dev-new`` is a cri-containerd container: its hostname is fixed by the
    deployment, ``/etc/machine-id`` is baked into the image (so every container
    from it carries the same one), and ``boot_id`` belongs to the node's kernel
    (so every pod on that node shares it). None of the three identifies a pod.

    What does is the pid namespace: another pod's controller pid is not in this
    one, so reading its ``/proc`` entry answers about a different process or
    about nothing at all -- and "nothing at all" read as "that controller is
    gone", which took over a live run with no operator's word.
    """
    from multivac_rsi import run_takeover
    run_dir = tmp_path / "run"
    (run_dir / "control").mkdir(parents=True)
    mine = run_takeover.claim_ownership(run_dir)
    # Same node, same image, same deployment -- a different container.
    neighbour = {**mine, "pid": 2, "pid_start_ticks": "4242", "pid_namespace": "pid:[4026539876]"}
    (run_dir / run_takeover.OWNER_FILE).write_text(json.dumps(neighbour), encoding="utf-8")

    verdict = run_takeover.owner_verdict(run_dir)
    assert verdict["pid_comparable"] is False, "a pid from another namespace is not ours to read"
    assert verdict["same_host"] is True and verdict["owned"] is True
    assert verdict["reason"] == "heartbeat_fresh", "only its heartbeat can speak for it"
    with pytest.raises(run_takeover.OwnershipRefused, match="owns"):
        run_takeover.claim_ownership(run_dir)


def test_a_record_with_this_hostname_and_another_boot_still_needs_a_dead_heartbeat(tmp_path):
    """Same image, same hostname, another node: the heartbeat decides, not the ids.

    ``machine_id`` is kept in the record, but it is not asked: two containers
    from one image carry the same one, so believing it meant believing a live
    controller on another node was this machine after a reboot.
    """
    from multivac_rsi import run_takeover
    run_dir = tmp_path / "run"
    (run_dir / "control").mkdir(parents=True)
    mine = run_takeover.claim_ownership(run_dir)
    elsewhere = {**mine, "boot_id": "33333333-3333-4333-8333-333333333333",
                 "pid_namespace": "pid:[4026531836]"}
    (run_dir / run_takeover.OWNER_FILE).write_text(json.dumps(elsewhere), encoding="utf-8")

    verdict = run_takeover.owner_verdict(run_dir)
    assert verdict["owned"] is True and verdict["reason"] == "heartbeat_fresh"
    assert verdict["previous"]["machine_id"] == mine["machine_id"], "recorded, and not consulted"


def test_the_tick_keeps_beating_and_sweeping_while_a_lease_runs_a_long_command(tmp_path):
    """One lease's lock is held for the whole of a command; everything else goes on.

    An Agent session is one such command, hours long. A sweep that waited for
    that lock would hold its thread for the same hours and no other lease's
    timeout would be enforced; and if the beat shared that thread, the run
    would read as dead to the next controller that looked. So the sweep skips a
    busy lease, and the beat is not in that thread at all.
    """
    import threading
    from multivac_rsi import run_takeover
    host = _gpu_host(tmp_path, LongCommandBackend())
    heartbeat = None
    try:
        run_takeover.claim_ownership(host.run_dir)
        heartbeat = run_takeover.start_heartbeat(host.run_dir, interval_s=0.2)
        context = host.agent_context()
        busy = context.compute.request(LeaseSpec(role=Role.ENV, image="x", timeout_s=600))
        expiring = context.compute.request(LeaseSpec(role=Role.ENV, image="x", timeout_s=1))
        assert context.compute.wait(busy, timeout_s=5) == LeaseState.READY
        assert context.compute.wait(expiring, timeout_s=5) == LeaseState.READY
        result = []
        runner = threading.Thread(target=lambda: result.append(
            context.compute.exec(busy, ["train.py"], timeout_s=120)))
        runner.start()
        try:
            time.sleep(0.3)  # it is inside the command now, holding that lease's lock
            before = run_takeover.owner_record(host.run_dir)["heartbeat_at_wall"]
            host.start_maintenance(interval_s=0.5)
            # Both have to be observed *while* the command is in flight; that
            # the command outlives the observation is the whole point, so the
            # loop ends the moment it does not.
            proved, deadline = False, time.time() + 4
            while runner.is_alive() and time.time() < deadline:
                if (run_takeover.owner_record(host.run_dir)["heartbeat_at_wall"] > before
                        and any("TIMEOUT" in entry.note
                                for entry in host.ledger.of_kind(LedgerKind.LEASE))):
                    proved = True
                    break
                time.sleep(0.2)
            assert proved, ("while one lease runs a command, the heartbeat must keep moving and "
                            "another lease past its timeout must still be ended")
        finally:
            runner.join(timeout=60)
        assert result and result[0].ok, "and the command itself was left alone"
        assert heartbeat.failures == [] and not heartbeat.lost.is_set()
    finally:
        if heartbeat is not None:
            heartbeat.stop()
        host.close()


def test_a_long_command_is_not_released_as_idle_under_the_controller(tmp_path):
    """``idle_gpu_release_s`` had never been enforced, and must not be enforced on a timer.

    Idle is measured as the gap since the last ``Session.run``, which says
    nothing about a command running right now: a worker twenty minutes into a
    training command looks exactly as idle as an abandoned one. Turning the
    knob on with the maintenance tick would have ended live work. So the tick
    asks for timeouts only, and a full sweep -- still what an explicit caller
    gets -- skips a lease that is busy.
    """
    import threading
    backend = LongCommandBackend()
    host = _gpu_host(tmp_path, backend)
    try:
        context = host.agent_context()
        lease = context.compute.request(LeaseSpec(role=Role.WORKER, image="x", timeout_s=3600, gpu=1))
        assert context.compute.wait(lease, timeout_s=5) == LeaseState.READY
        backend.set_gpu_idle(next(iter(backend.units)), 5000.0)  # far past the 900 s policy
        assert host.gateway.sweep(timeouts_only=True) == [], (
            "the periodic tick must never release a GPU for being idle")
        runner = threading.Thread(target=lambda: context.compute.exec(lease, ["train.py"], timeout_s=120))
        runner.start()
        try:
            time.sleep(0.3)
            assert host.gateway.sweep() == [], "a lease running a command is not swept, idle or not"
            assert runner.is_alive(), "the command must still be running, or this proves nothing"
        finally:
            runner.join(timeout=60)
        assert host.gateway.sweep() == [lease], (
            "asked explicitly, with nothing running, the knob still works")
    finally:
        host.close()


def test_the_controller_claims_the_run_directory_before_any_lease(tmp_path, monkeypatch):
    """The wiring: a controller that got as far as its loop has said who owns the run.

    The configuration is the one from ``test_a_part_edit_refusal_in_the_configured_loop_ends_legibly``,
    which reaches the configured loop and fails there -- well past the point
    where leases start being taken.
    """
    from multivac_rsi.loop_operations.part_edit import PartEditRefused
    from multivac_rsi.run_config import RunConfig, run_from_config
    from multivac_rsi import run_takeover
    from test_loop_host import total
    from test_run_abort_ending import RSIHUB_LOOP
    from test_run_config import setup_config, worker_settings

    path, raw = setup_config(tmp_path)
    raw["agent"].update(transport="compute_worker", worker=worker_settings())
    loop = json.loads(json.dumps(RSIHUB_LOOP))
    loop["positions"] = total(loop["positions"])
    raw.update(loop=loop)
    path.write_text(json.dumps(raw), encoding="utf-8")
    monkeypatch.setattr("multivac_rsi.plugin_reference.metadata.entry_points", lambda: {})
    config = RunConfig.load(path)
    monkeypatch.setattr("multivac_rsi.agent_worker.run_configured_worker",
                        lambda host, spec, worker, *, stage_dir, on_ready, finalize_context=None: (
                            on_ready(host.host_compute(), "lease-loop"), {"ok": True, "stop": "agent"})[1])
    # Releasing before the monitor closed left a window in which a successor
    # could start and have its own result overwritten by this one's.
    from multivac_rsi.monitoring.runtime import RuntimeObserver
    closing = {}
    closing_monitor = RuntimeObserver.close

    def observed_close(self, **kw):
        closing["owner"] = run_takeover.owner_record(config.run_dir)
        return closing_monitor(self, **kw)

    monkeypatch.setattr(RuntimeObserver, "close", observed_close)
    with pytest.raises(PartEditRefused):
        run_from_config(config)
    assert closing["owner"].get("released_at_wall") is None, (
        "the run directory is still this controller's while its monitor is writing the result")

    owner = run_takeover.owner_record(config.run_dir)
    assert owner is not None and owner["pid"] == os.getpid()
    # And it gave the directory back on the way out, or continuing this run in
    # this same process would be refused by the record it had just left.
    assert run_takeover.owner_verdict(config.run_dir)["reason"] == "released"
    history = [json.loads(line) for line in
               (config.run_dir / run_takeover.HISTORY_FILE).read_text(encoding="utf-8").splitlines()]
    claims = [entry for entry in history if entry["event"] == "run_owner_claimed"]
    assert len(claims) == 1 and claims[0]["previous"] is None and claims[0]["verdict"]["reason"] == "no_owner"
    assert [entry["event"] for entry in history][-1] == "run_owner_released"


def test_a_refused_controller_has_not_touched_the_run_directory(tmp_path):
    """Refusing late is not refusing.

    The check used to come after the Host was built, by which time the second
    controller had bound its own authority, rewritten ``task_spec.json`` and
    appended to the ledger of a run that was still going. So the verdict is
    read before anything in the directory is written, and a refused controller
    leaves it exactly as it found it.
    """
    from multivac_rsi.run_config import RunConfig, run_from_config
    from multivac_rsi import run_takeover
    from test_run_config import setup_config

    path, raw = setup_config(tmp_path)
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = RunConfig.load(path)
    (config.run_dir / "control").mkdir(parents=True, exist_ok=True)
    run_takeover.claim_ownership(config.run_dir)  # a live controller owns it
    before = _tree(config.run_dir)

    from multivac_rsi.run_takeover import OwnershipRefused
    with pytest.raises(OwnershipRefused, match="owns this run directory"):
        run_from_config(config)
    assert _tree(config.run_dir) == before


def test_two_controllers_starting_together_cannot_both_claim_one_directory(tmp_path):
    """The reason the claim is a claim and not a check.

    Two controllers seconds apart -- an operator and a cron job, or two of the
    planned idempotent ``--resume-run`` -- both read "nobody alive here" from a
    read-only check and both went on to bind an authority, rewrite
    ``task_spec.json`` and append to one run's ledger. The decision and the
    record are one step under one lock, so exactly one of them proceeds.
    """
    import threading
    from multivac_rsi import run_takeover
    run_dir = tmp_path / "run"
    (run_dir / "control").mkdir(parents=True)
    ready, claimed, refused = threading.Barrier(8), [], []

    errors = []

    def race():
        ready.wait(timeout=10)
        try:
            claimed.append(run_takeover.claim_ownership(run_dir))
        except ValueError as error:
            refused.append(str(error))
            errors.append(error)

    threads = [threading.Thread(target=race) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert len(claimed) == 1 and len(refused) == 7, "exactly one controller may hold a run directory"
    assert all(isinstance(error, run_takeover.OwnershipRefused) for error in errors)
    assert all("owns this run directory" in message for message in refused)
    history = [json.loads(line) for line in
               (run_dir / run_takeover.HISTORY_FILE).read_text(encoding="utf-8").splitlines()]
    assert [entry["event"] for entry in history] == ["run_owner_claimed"], "one claim, one row"


def test_the_claim_comes_before_the_first_write_not_after_the_host(tmp_path, monkeypatch):
    """A refused controller must not have written, and a run must still start.

    The claim lands in ``control/`` before the authority is bound, so both the
    authority's own "this must be a new run directory" check and the
    controller's "the run directory is empty" check have to know that a
    directory holding nothing but an ownership claim is not a run.
    """
    from multivac_rsi.run_authority import RunAuthority, RunAuthorityError, bind_run_authority
    from multivac_rsi.run_takeover import OwnershipRefused, claim_ownership, only_ownership_records
    from conftest import make_task
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    claim_ownership(run_dir)
    assert only_ownership_records(run_dir / "control")

    authority = RunAuthority.from_configuration(make_task(strict=True))
    bind_run_authority(run_dir, authority)  # the claim alone is not an existing run
    assert not only_ownership_records(run_dir / "control"), "but the authority beside it is"
    with pytest.raises(RunAuthorityError, match="new run directory"):
        bind_run_authority(run_dir, authority)


def test_an_unreadable_identity_is_not_a_lost_directory(tmp_path, monkeypatch):
    """One failed read stopped the heartbeat for good and called it a takeover.

    ``beat`` returning False means another controller has the directory, and the
    maintenance thread stops on it. A machine whose boot id could not be read
    this once has not lost anything, so it has to be told apart: it raises, and
    the tick treats that as a tick that failed, not as a run that moved on.
    """
    from multivac_rsi import run_takeover
    run_dir = tmp_path / "run"
    (run_dir / "control").mkdir(parents=True)
    run_takeover.claim_ownership(run_dir)
    assert run_takeover.beat(run_dir) is True

    monkeypatch.setattr(run_takeover, "pid_namespace", lambda: None)
    assert run_takeover.owns(run_dir) is False, "it cannot prove ownership either"
    with pytest.raises(OSError, match="undecidable"):
        run_takeover.beat(run_dir)
    assert run_takeover.release_ownership(run_dir) is False, "and it must not release what it cannot prove"
    assert run_takeover.owner_record(run_dir).get("released_at_wall") is None


def test_the_heartbeat_survives_an_identity_it_cannot_read(tmp_path, monkeypatch):
    """A file it could not read this once is not a run it has lost.

    The break has to come after the first beat, because the first beat is now
    taken synchronously and a heartbeat that cannot beat at all refuses to
    start (see ``test_a_heartbeat_that_cannot_land_a_beat_does_not_start``).
    """
    from multivac_rsi import run_takeover
    run_dir = tmp_path / "run"
    (run_dir / "control").mkdir(parents=True)
    run_takeover.claim_ownership(run_dir)
    real, broken = run_takeover.pid_namespace, {"on": False}
    monkeypatch.setattr(run_takeover, "pid_namespace",
                        lambda: None if broken["on"] else real())
    heartbeat = run_takeover.start_heartbeat(run_dir, interval_s=0.2)
    try:
        broken["on"] = True
        deadline = time.time() + 10
        while time.time() < deadline and heartbeat.failures != ["OSError"]:
            time.sleep(0.05)
        assert heartbeat.failures == ["OSError"], "retried, and said once that it could not"
        assert not heartbeat.lost.is_set(), "nothing was taken over"
    finally:
        heartbeat.stop()


def test_the_heartbeat_covers_the_whole_life_of_a_claim(tmp_path):
    """The two gaps that lost runs: before the Host exists, and after it closes.

    The Host's maintenance thread starts once the Host is built and is stopped
    first of all when it closes, so preparing a package, copying weights for a
    resume, verifying images, and the whole of teardown were unbeaten. Three
    intervals of that is all another container on this host needs to read the
    run as dead and take it over without a force.
    """
    from multivac_rsi import run_takeover
    run_dir = tmp_path / "run"
    (run_dir / "control").mkdir(parents=True)
    claimed = run_takeover.claim_ownership(run_dir)
    heartbeat = run_takeover.start_heartbeat(run_dir, interval_s=0.2)
    try:
        # Waited for, not slept through: the claim is beaten while no Host
        # exists and none is going to, and on a loaded machine a 0.8 s sleep is
        # not enough of a 0.2 s interval to be sure of a beat (seen failing
        # with the two stamps equal at load 15).
        def beaten():
            return run_takeover.owner_record(run_dir)["heartbeat_at_wall"] > claimed["heartbeat_at_wall"]

        deadline = time.time() + 30  # a failsafe, not a measurement
        while time.time() < deadline and not beaten():
            time.sleep(0.05)
        assert beaten(), "the claim is beaten with no Host anywhere in sight"
        assert run_takeover.owner_verdict(run_dir)["owned"] is True
    finally:
        heartbeat.stop()


def test_a_heartbeat_that_loses_the_directory_says_so_once_and_stops(tmp_path):
    """What the Host is told, and the only thing that stops this thread.

    Losing ownership is the one case where a controller must stop touching the
    run's leases, so the heartbeat tells the Host (``on_ownership_lost``) and
    ends. Everything else is retried.
    """
    from multivac_rsi import run_takeover
    run_dir = tmp_path / "run"
    (run_dir / "control").mkdir(parents=True)
    mine = run_takeover.claim_ownership(run_dir)
    told = []
    heartbeat = run_takeover.start_heartbeat(run_dir, interval_s=0.2)
    heartbeat.on_lost = lambda: told.append(True)
    try:
        # Another controller's record, in its own pid namespace: a takeover.
        (run_dir / run_takeover.OWNER_FILE).write_text(
            json.dumps({**mine, "pid_namespace": "pid:[4026539123]"}), encoding="utf-8")
        deadline = time.time() + 5
        while time.time() < deadline and not heartbeat.lost.is_set():
            time.sleep(0.1)
        assert heartbeat.lost.is_set() and told == [True]
    finally:
        heartbeat.stop()


@pytest.mark.parametrize("age", ["fresh", "expired"])
def test_a_record_from_another_host_on_this_kernel(tmp_path, monkeypatch, age):
    """The shape a shared run directory on another node has: same kernel, not this pod.

    Same ``boot_id`` can mean nothing more than "the same node's kernel", and a
    different hostname means the record was not written where this process is.
    Fresh, it is a live controller; expired, it is somebody an operator has to
    account for, not a directory to take.
    """
    from multivac_rsi import run_takeover
    run_dir = tmp_path / "run"
    (run_dir / "control").mkdir(parents=True)
    mine = run_takeover.claim_ownership(run_dir)
    (run_dir / run_takeover.OWNER_FILE).write_text(json.dumps(
        {**mine, "host": "another-control-host", "pid_namespace": "pid:[4026539777]"}),
        encoding="utf-8")
    if age == "expired":
        monkeypatch.setattr(run_takeover, "now_wall",
                            lambda: time.time() + 10 * run_takeover.HEARTBEAT_INTERVAL_S)

    verdict = run_takeover.owner_verdict(run_dir)
    assert verdict["previous"]["boot_id"] == run_takeover.boot_id(), "the same node's kernel"
    assert verdict["pid_comparable"] is False and verdict["same_host"] is False
    assert verdict["owned"] is True
    assert verdict["reason"] == ("heartbeat_fresh" if age == "fresh" else "other_host_needs_force")
    with pytest.raises(run_takeover.OwnershipRefused, match="owns"):
        run_takeover.claim_ownership(run_dir)


def test_an_ownership_record_that_cannot_be_read_is_not_an_empty_one(tmp_path):
    """Reading a damaged record as "nobody holds this" is how a live run is stolen."""
    from multivac_rsi import run_takeover
    run_dir = tmp_path / "run"
    (run_dir / "control").mkdir(parents=True)
    run_takeover.claim_ownership(run_dir)
    (run_dir / run_takeover.OWNER_FILE).write_text('{"pid": 4, "host"', encoding="utf-8")

    with pytest.raises(run_takeover.OwnershipRefused, match="cannot be read"):
        run_takeover.claim_ownership(run_dir)


def test_a_chain_holds_its_own_top_level_directory(tmp_path, monkeypatch):
    """Every generation claimed its own directory; the chain's own was claimed by nobody.

    ``control/self_iteration/chain.json`` and the chain's ``control/result.json``
    live there, so a second launch against a live chain replaced both.
    """
    from types import SimpleNamespace
    from multivac_rsi import run_config, run_takeover
    config = SimpleNamespace(run_dir=tmp_path / "chain")
    (config.run_dir / "control").mkdir(parents=True)
    seen = {}

    def generations(given, **kw):
        seen["while_running"] = run_takeover.owner_record(given.run_dir)
        return {"ok": True, "stop": "max_generations"}

    monkeypatch.setattr(run_config, "_run_generations", generations)
    monkeypatch.setattr(run_config, "_record_run_result",
                        lambda given, **kw: seen.__setitem__("while_summarising",
                                                             run_takeover.owner_record(given.run_dir)))

    assert run_config._run_owned_chain(config)["ok"] is True
    assert seen["while_running"]["pid"] == os.getpid(), "the chain's own directory is held"
    assert seen["while_summarising"].get("released_at_wall") is None, "and still held while summarised"
    assert run_takeover.owner_record(config.run_dir)["released_at_wall"], "then given back"


def test_a_chain_does_not_claim_a_directory_that_already_holds_a_run(tmp_path):
    """The claim came before the check that the directory was empty.

    Claimed first, the chain owns a previous run's directory -- and owning it is
    exactly what now permits replacing that run's ``control/result.json`` on the
    way out of the ``ValueError``.
    """
    from types import SimpleNamespace
    from multivac_rsi import run_config, run_takeover
    run_dir = tmp_path / "chain"
    (run_dir / "control").mkdir(parents=True)
    (run_dir / "control" / "result.json").write_text('{"whose": "the previous run"}', encoding="utf-8")
    config = SimpleNamespace(run_dir=run_dir, source_path=None,
                             self_iteration={"section": {"generations": 2}})
    before = _tree(run_dir)

    with pytest.raises(ValueError, match="not empty"):
        run_config._run_owned_chain(config)

    assert _tree(run_dir) == before, "not even an ownership record"
    assert run_takeover.owner_record(run_dir) is None


def test_a_summary_is_not_written_into_a_directory_that_was_taken_over(tmp_path):
    """The window a long Agent session opens, and the write that landed in it.

    A controller whose heartbeat stopped for three intervals during a session
    has a successor by the time it reaches its own ``finally``. ``write_result``
    is an ``os.replace``, so what it writes there is not an extra file -- it is
    the successor's summary, gone. Ending in one's own ``finally`` is not proof
    of still holding the directory; the record under the lock is.
    """
    from types import SimpleNamespace
    from multivac_rsi import run_config, run_takeover
    run_dir = tmp_path / "run"
    (run_dir / "control").mkdir(parents=True)
    mine = run_takeover.claim_ownership(run_dir)
    # The successor: a record this process provably did not write, and fresh.
    (run_dir / run_takeover.OWNER_FILE).write_text(
        json.dumps({**mine, "pid_namespace": "pid:[4026539123]",
                    "heartbeat_at_wall": run_takeover.now_wall()}), encoding="utf-8")
    theirs = run_dir / "control" / "result.json"
    theirs.write_text('{"whose": "the successor"}', encoding="utf-8")

    run_config._record_run_result(SimpleNamespace(run_dir=run_dir))

    assert json.loads(theirs.read_text(encoding="utf-8")) == {"whose": "the successor"}
    journal = [json.loads(line) for line in
               (run_dir / run_takeover.HISTORY_FILE).read_text(encoding="utf-8").splitlines()]
    assert [row for row in journal if row["event"] == "run_write_declined"], (
        "and the attempt is in the ownership journal, which is where a successor "
        "and an auditor look; in memory it would die with the process")


def test_a_run_that_lost_its_directory_stops_at_the_next_stage_boundary(tmp_path):
    """Finding out is the thread's job; stopping is the main path's.

    The beat set ``lost`` and ended, and nothing in ``src`` ever read it. A
    controller that had been taken over therefore went on to build a Host, lease
    a GPU and start an Agent session in a directory that was not its own.
    """
    from multivac_rsi import run_config, run_takeover
    heartbeat = run_takeover.Heartbeat(tmp_path, interval_s=60)  # never started
    run_config._require_directory(heartbeat, "the Agent session started")
    heartbeat.lost.set()
    with pytest.raises(run_takeover.OwnershipLost, match="took this run directory over"):
        run_config._require_directory(heartbeat, "the Agent session started")


def test_a_takeover_before_there_is_a_host_still_reaches_the_controller(tmp_path):
    """``notify`` is not an assignment, because the thread may already have ended.

    The window this thread exists for -- claim, prepare the package, copy
    weights, verify images, build the Host -- is precisely the window in which
    there is no Host to tell. The thread finds the directory gone, sets ``lost``
    and ends; a callback assigned after that was assigned to nobody.
    """
    from multivac_rsi import run_takeover
    run_dir = tmp_path / "run"
    (run_dir / "control").mkdir(parents=True)
    mine = run_takeover.claim_ownership(run_dir)
    heartbeat = run_takeover.start_heartbeat(run_dir, interval_s=0.2)
    told = []
    try:
        (run_dir / run_takeover.OWNER_FILE).write_text(
            json.dumps({**mine, "pid_namespace": "pid:[4026539123]"}), encoding="utf-8")
        deadline = time.time() + 5
        while time.time() < deadline and not heartbeat.lost.is_set():
            time.sleep(0.1)
        assert heartbeat.lost.is_set(), "the thread found out, and ended"
        assert heartbeat.notify(lambda: told.append("stop")) is True
        assert told == ["stop"], "the controller is told although the thread is gone"
        assert heartbeat.notify(lambda: told.append("again")) is False
        assert told == ["stop"], "and told exactly once"
    finally:
        heartbeat.stop()


def test_a_beat_still_in_flight_at_release_does_not_invent_a_takeover(tmp_path):
    """``stop`` joins for five seconds, so a beat can outlive it.

    Beating a released record would re-stamp a freed directory as held, and the
    thread would read its own controller's release as somebody else's takeover
    -- putting a takeover that never happened in the journal.
    """
    from multivac_rsi import run_takeover
    run_dir = tmp_path / "run"
    (run_dir / "control").mkdir(parents=True)
    run_takeover.claim_ownership(run_dir)
    assert run_takeover.release_ownership(run_dir) is True
    stamped = run_takeover.owner_record(run_dir)["heartbeat_at_wall"]

    assert run_takeover.beat_state(run_dir) == "released"
    assert run_takeover.beat(run_dir) is False
    assert run_takeover.owner_record(run_dir)["heartbeat_at_wall"] == stamped, (
        "a released record is not re-stamped as held")

    told = []
    # Built and started directly: ``start_heartbeat`` would refuse this
    # directory outright now, since its first beat finds nothing to beat for --
    # which is the shape of a beat that outlived ``stop()``'s five-second join.
    with pytest.raises(run_takeover.OwnershipRefused, match="released before its first beat"):
        run_takeover.start_heartbeat(run_dir, interval_s=0.2)
    heartbeat = run_takeover.Heartbeat(run_dir, interval_s=0.2).start()
    heartbeat.notify(lambda: told.append("lost"))
    try:
        time.sleep(0.8)
        assert not heartbeat.lost.is_set() and told == [], "its own release is not a takeover"
    finally:
        heartbeat.stop()


def test_a_heartbeat_that_could_not_write_says_so_on_disk_and_again_when_it_recovers(
        tmp_path, monkeypatch):
    """A failure kept in memory dies with the process that could not report it."""
    from multivac_rsi import run_takeover
    run_dir = tmp_path / "run"
    (run_dir / "control").mkdir(parents=True)
    run_takeover.claim_ownership(run_dir)
    real, broken = run_takeover.pid_namespace, {"on": False}
    monkeypatch.setattr(run_takeover, "pid_namespace",
                        lambda: None if broken["on"] else real())
    heartbeat = run_takeover.start_heartbeat(run_dir, interval_s=0.2)
    broken["on"] = True  # after the synchronous first beat, which has to land

    def events():
        return [json.loads(line)["event"] for line in
                (run_dir / run_takeover.HISTORY_FILE).read_text(encoding="utf-8").splitlines()]

    try:
        deadline = time.time() + 5
        while time.time() < deadline and "run_heartbeat_failed" not in events():
            time.sleep(0.1)
        assert heartbeat.failures == ["OSError"] and not heartbeat.lost.is_set()
        broken["on"] = False
        deadline = time.time() + 5
        while time.time() < deadline and "run_heartbeat_recovered" not in events():
            time.sleep(0.1)
        seen = events()
        assert "run_heartbeat_recovered" in seen, seen
        assert seen.count("run_heartbeat_failed") == 1, "one line per kind, not per tick"

        # And the same kind failing again is a second outage, not the same one.
        # Throttled per kind for the whole run, this wrote a second
        # ``recovered`` with no ``failed`` before it: a recovery from nothing.
        broken["on"] = True
        deadline = time.time() + 5
        while time.time() < deadline and events().count("run_heartbeat_failed") < 2:
            time.sleep(0.1)
        broken["on"] = False
        deadline = time.time() + 5
        while time.time() < deadline and events().count("run_heartbeat_recovered") < 2:
            time.sleep(0.1)
        seen = events()
        assert seen.count("run_heartbeat_failed") == 2, seen
        assert seen.count("run_heartbeat_recovered") == 2, seen
    finally:
        heartbeat.stop()


def test_a_controller_refused_through_the_cli_writes_nothing_at_all(tmp_path):
    """The whole point of refusing early, and the half of it that was missed.

    A refused controller started the way controllers are really started --
    ``python -m multivac_rsi.run_config`` -- raised out of ``run_from_config`` into
    ``main``'s ``except BaseException``, which calls ``_record_run_result`` and
    ``os.replace``s ``control/result.json`` *of the live run it was refused
    from*. Refusing to touch a directory has to include the error path that
    reports the refusal.

    The owner here is this pytest process: same boot, same pid namespace, alive,
    which is exactly what the subprocess has to read and respect.
    """
    import subprocess
    from multivac_rsi.run_takeover import claim_ownership
    from test_run_config import setup_config

    path, raw = setup_config(tmp_path)
    path.write_text(json.dumps(raw), encoding="utf-8")
    run_dir = tmp_path / raw["run_dir"]
    (run_dir / "control").mkdir(parents=True)
    claim_ownership(run_dir)
    before = _tree(run_dir)

    source = str(Path(multivac_rsi.__file__).resolve().parents[1])
    done = subprocess.run([sys.executable, "-m", "multivac_rsi.run_config", str(path)],
                          capture_output=True, text=True, timeout=300,
                          env={**os.environ, "PYTHONPATH": source,
                               "TMPDIR": os.environ.get("TMPDIR", "/tmp")})
    assert done.returncode != 0, done.stdout + done.stderr
    assert _tree(run_dir) == before, "a refused controller may not write, not even its own refusal"
    assert "owns this run directory" in done.stdout + done.stderr


def test_a_run_writes_its_result_file_while_it_still_owns_the_directory(tmp_path, monkeypatch):
    """The write ``main`` used to do, on the path that really does it.

    ``write_result`` is an ``os.replace``. Done after the release -- or by a
    controller whose heartbeat had stopped for three intervals somewhere in the
    middle of a multi-hour Agent session -- it lands on a successor's summary.
    So the run writes it itself, in its own ``finally``, through
    ``write_if_owned``: under the ownership lock, and only while the record on
    disk is still this process's. What was tested was that nobody else writes
    it; that the run itself still does was not.
    """
    from multivac_rsi import run_takeover
    from multivac_rsi.run_config import RunConfig, run_from_config
    from multivac_rsi.run_result import RESULT_FILE
    from test_run_config import setup_config

    path, raw = setup_config(tmp_path)
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = RunConfig.load(path)
    monkeypatch.setattr("multivac_rsi.run_config.run_agent_process",
                        lambda host, spec: {"ok": True, "stop": "agent"})

    # Observed from inside the critical section, which is what the guarantee
    # is: the record on disk is still this process's at the moment of the
    # replace. Staging happens outside the lock now (only the replace is in
    # it), so hooking the writer would no longer prove anything.
    seen = {}
    write_if_owned = run_takeover.write_if_owned

    def observed(run_dir, write, **kw):
        def watched():
            seen["owner"] = run_takeover.owner_record(run_dir)
            return write()

        return write_if_owned(run_dir, watched, **kw)

    monkeypatch.setattr(run_takeover, "write_if_owned", observed)
    assert run_from_config(config)["ok"] is True

    assert (config.run_dir / RESULT_FILE).is_file(), "the run wrote its own summary"
    assert seen["owner"] is not None and seen["owner"]["pid"] == os.getpid(), (
        "and it was this process's record on disk at that moment")
    assert seen["owner"].get("released_at_wall") is None, "which had not been released yet"

    history = [json.loads(line) for line in
               (config.run_dir / run_takeover.HISTORY_FILE).read_text(encoding="utf-8").splitlines()]
    assert [row for row in history if row["event"] == "run_write_declined"] == [], (
        "nothing declined the write")
    assert [row["event"] for row in history][-1] == "run_owner_released", (
        "the directory was let go after the write, not before it")
    assert not list((config.run_dir / "control").glob(".result.json.*.tmp")), (
        "and the staged file is not left behind")


def test_a_takeover_during_the_long_startup_stops_before_the_expensive_steps(tmp_path, monkeypatch):
    """The window this heartbeat exists for is the window before there is a Host.

    Between the claim and the Host a run prepares its package, copies weights
    for a resume and verifies images: minutes to hours. The first boundary
    check used to come after ``start_maintenance()``, which is after the Host
    -- and a Host binds the authority, rewrites ``task_spec.json`` and opens
    the ledger of whatever directory it is handed. Asked only once at the end
    of that window it was still too late: a controller taken over at the start
    of a 40-minute weight copy did all 40 minutes of it in the successor's
    directory first. So the boundaries are inside the window, and the one that
    fires here is the one before the package is prepared.
    """
    from multivac_rsi import run_takeover
    from multivac_rsi.host import Host
    from multivac_rsi.run_config import RunConfig, run_from_config
    from multivac_rsi.task_setup import DefaultTaskSetup
    from test_run_config import setup_config

    path, raw = setup_config(tmp_path)
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = RunConfig.load(path)

    def taken_over(run_dir, **kw):
        heartbeat = run_takeover.Heartbeat(run_dir, interval_s=60)  # never started
        heartbeat.lost.set()  # as if a beat had already found the record to be somebody else's
        return heartbeat

    monkeypatch.setattr(run_takeover, "start_heartbeat", taken_over)
    monkeypatch.setattr(DefaultTaskSetup, "prepare_package",
                        lambda self, package: pytest.fail(
                            "the expensive step is not run in a directory this controller lost"))
    monkeypatch.setattr(Host, "from_task_package",
                        classmethod(lambda cls, *args, **kw: pytest.fail(
                            "a controller that has lost the directory must not build a Host in it")))
    with pytest.raises(run_takeover.OwnershipLost, match="before this run's task package was prepared"):
        run_from_config(config)
    # And it gave the claim back, so the successor is not blocked by this record.
    assert run_takeover.owner_verdict(config.run_dir)["reason"] == "released"


def test_a_controller_that_lost_its_directory_reports_a_stop_not_a_traceback(
        tmp_path, monkeypatch, capsys):
    """``OwnershipLost`` is a ``RuntimeError``, so nothing in ``main`` caught it.

    Not ``(ValueError, KeyError, TypeError, OSError)``, not the
    ``OwnershipRefused`` clause: a controller taken over mid-run ended in a
    bare traceback on stderr and an exit code nothing could read. And its own
    ``result.json`` has already been declined by ``write_if_owned``, so this
    line is the only report of the run there is going to be.
    """
    from multivac_rsi import run_config
    from multivac_rsi.run_takeover import OwnershipLost
    from test_run_config import setup_config

    path, raw = setup_config(tmp_path)
    path.write_text(json.dumps(raw), encoding="utf-8")

    def lost(config, resume=None):
        raise OwnershipLost("another controller took this run directory over before "
                            "the Agent session and its worker lease started")

    monkeypatch.setattr(run_config, "run_from_config", lost)
    assert run_config.main([str(path)]) == 1
    printed = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert printed["ok"] is False and printed["stop"] == "ownership_lost"
    assert "took this run directory over" in printed["error"]
    assert not (tmp_path / raw["run_dir"] / "control" / "result.json").exists()


def test_a_disowned_monitor_writes_neither_of_its_files(tmp_path):
    """Both of the observer's files are replaced whole, so both land on a successor.

    ``control/monitor_runtime.json`` every five seconds for as long as the old
    controller takes to notice -- inside an Agent session, hours -- and
    ``monitor_result.json`` on the way out, which is the file ``inbound`` and
    ``run_result`` read as the run's outcome.
    """
    from types import SimpleNamespace
    from multivac_rsi.monitoring.runtime import RuntimeObserver

    host = SimpleNamespace(run_dir=tmp_path, monitor_resources=lambda: [],
                           budget=SimpleNamespace(token_accounting=lambda: {}))
    observer = RuntimeObserver(host, interval_s=0.05).start()
    runtime = tmp_path / "control" / "monitor_runtime.json"
    result = tmp_path / "control" / "monitor_result.json"
    deadline = time.time() + 5
    while time.time() < deadline and not runtime.is_file():
        time.sleep(0.05)
    assert runtime.is_file(), "it writes while the directory is this run's"

    observer.disown()
    observer._thread.join(5)
    assert not observer._thread.is_alive(), "the tick stops with the directory"
    runtime.unlink()  # from here on, anything in control/ is the successor's

    observer.close(report={"ok": True, "stop": "agent"})
    assert not runtime.exists() and not result.exists(), (
        "a controller that lost the directory writes neither file into it")


def test_no_ownership_operation_waits_for_the_lock_for_ever(tmp_path):
    """``flock(LOCK_EX)`` has no "cannot", only "not yet".

    The holder of this lock is a controller, and a controller can wedge: a
    thread joined without a timeout, a mount that stopped answering. Every
    later ownership operation then blocked for ever in the C layer, where the
    signal handler never runs -- so one stuck controller turned into a run
    directory nobody could claim and a teardown that could not give it back.
    """
    import fcntl
    from multivac_rsi import run_takeover
    run_dir = tmp_path / "run"
    (run_dir / "control").mkdir(parents=True)
    limits = run_takeover.OwnershipLimits(lock_timeout_s=0.4, lock_poll_s=0.02)

    # flock belongs to the open file description, so a second descriptor in this
    # same process is a genuine holder as far as the kernel is concerned.
    held = os.open(run_dir / run_takeover.LOCK_FILE, os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(held, fcntl.LOCK_EX)
    try:
        # In a thread with a bound of its own: if the bound under test is ever
        # removed, ``claim_ownership`` blocks in the C layer where no timeout
        # and no signal reach it, and a test that called it directly would hang
        # the whole suite instead of failing (there is no pytest-timeout here).
        import threading
        outcome = []
        began = time.monotonic()

        def attempt():
            try:
                outcome.append(run_takeover.claim_ownership(run_dir, limits=limits))
            except BaseException as error:  # noqa: BLE001 - the point is what it raised
                outcome.append(error)

        worker = threading.Thread(target=attempt, name="claim-under-a-held-lock", daemon=True)
        worker.start()
        worker.join(30)
        assert not worker.is_alive(), ("the claim is still waiting for the lock after 30s: its "
                                       "bound is gone, and a direct call here would have hung "
                                       "the suite rather than failed it")
        waited = time.monotonic() - began
        assert isinstance(outcome[0], run_takeover.OwnershipLockTimeout), outcome
        assert "ownership lock" in str(outcome[0])
        assert 0.4 <= waited < 30, "it waited its bound and then gave up (%.2fs)" % waited
        assert not (run_dir / run_takeover.OWNER_FILE).exists(), "and claimed nothing"

        # The wait is in the run's own files, and it names who was in the way.
        evidence = json.loads((run_dir / run_takeover.LOCK_TIMEOUT_FILE).read_text(encoding="utf-8"))
        assert evidence["operation"] == "claim" and evidence["bound_s"] == 0.4
        assert evidence["blocked_by"]["holder"] == os.getpid(), evidence["blocked_by"]
        rows = [json.loads(line) for line in
                (run_dir / run_takeover.HISTORY_FILE).read_text(encoding="utf-8").splitlines()]
        assert [row["event"] for row in rows] == ["run_owner_lock_timeout"]
    finally:
        fcntl.flock(held, fcntl.LOCK_UN)
        os.close(held)

    # With the lock free again the claim goes through, and the evidence of the
    # earlier timeout is not replaced by anything later.
    run_takeover.claim_ownership(run_dir, limits=limits)
    assert run_takeover.owns(run_dir) is True


def test_who_holds_the_lock_comes_from_the_kernel(tmp_path):
    """``/proc/locks`` lists the holder of an inode and everyone blocked behind it.

    Which is the one fact that makes a lock timeout diagnosable rather than
    mysterious: a process that gave up waiting can say who it waited for.
    """
    import fcntl
    from multivac_rsi import run_takeover
    run_dir = tmp_path / "run"
    (run_dir / "control").mkdir(parents=True)
    path = run_dir / run_takeover.LOCK_FILE
    assert run_takeover.lock_holders(run_dir)["holder"] is None, "nothing holds a file that is not there"

    held = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(held, fcntl.LOCK_EX)
    try:
        found = run_takeover.lock_holders(run_dir)
        if found["inode"] is None or not Path("/proc/locks").exists():
            pytest.skip("this host does not report file locks")
        assert found["holder"] == os.getpid(), found
        assert found["inode"] == path.stat().st_ino
        # Evidence, never a verdict: one sample of the thread group leader.
        assert set(found["holder_condition"]) == {"state", "wchan"}
    finally:
        fcntl.flock(held, fcntl.LOCK_UN)
        os.close(held)


def test_a_heartbeat_that_cannot_land_a_beat_does_not_start(tmp_path, monkeypatch):
    """Starting a thread proves a thread started.

    Whether a beat can land was never asked, and a heartbeat that could never
    write was invisible: ``failures`` is in memory and nothing in the platform
    read it, while the stamp stayed at the claim and aged out -- so a successor
    on this host took the run over without a force, while it was alive and
    working.
    """
    from multivac_rsi import run_takeover
    run_dir = tmp_path / "run"
    (run_dir / "control").mkdir(parents=True)
    run_takeover.claim_ownership(run_dir)
    stamp = run_takeover.owner_record(run_dir)["heartbeat_at_wall"]
    monkeypatch.setattr(run_takeover, "pid_namespace", lambda: None)
    with pytest.raises(OSError, match="own identity"):
        run_takeover.start_heartbeat(run_dir, interval_s=0.2)
    assert run_takeover.owner_record(run_dir)["heartbeat_at_wall"] == stamp, "nothing landed"
    # And the claim can still be given back, which is what the caller does.
    monkeypatch.undo()
    assert run_takeover.release_ownership(run_dir) is True


def test_a_run_whose_own_beat_has_stopped_stops_at_the_next_boundary(tmp_path):
    """A stale beat is a reason to look. What decides is what is on disk.

    Asking the successor's rule about ourselves is the only way a controller
    finds out its own heartbeat has stopped landing -- but the answer to "may
    somebody take this" is not the answer to "has somebody taken this", and
    stopping on the first was a regression: a GPFS wobble over ninety seconds
    would end a 93-hour run that nothing was competing for.
    """
    from multivac_rsi import run_config, run_takeover
    run_dir = tmp_path / "run"
    (run_dir / "control").mkdir(parents=True)
    mine = run_takeover.claim_ownership(run_dir)
    limits = run_takeover.OwnershipLimits(heartbeat_interval_s=0.05, expiry_intervals=2,
                                          lock_timeout_s=0.05, lock_poll_s=0.01)
    heartbeat = run_takeover.Heartbeat(run_dir, interval_s=60, limits=limits)  # never started
    run_config._require_directory(heartbeat, "the Agent session started")  # just claimed

    heartbeat._beat_at -= 10  # ten seconds unbeaten, against a 0.1s window
    assert heartbeat.unbeaten_past_takeover is True
    # Stale, and nobody has claimed it: the run carries on. Raising here on the
    # clock alone would have killed a 93-hour run over a filesystem that was
    # unwell for ninety seconds -- and in this same pid namespace a successor
    # could not have taken the directory anyway.
    run_config._require_directory(heartbeat, "the Agent session started")
    assert run_takeover.another_owner(run_dir) is False

    (run_dir / run_takeover.OWNER_FILE).write_text(
        json.dumps({**mine, "pid_namespace": "pid:[4026539123]"}), encoding="utf-8")
    assert run_takeover.another_owner(run_dir) is True
    with pytest.raises(run_takeover.OwnershipLost, match="another controller's claim is now on disk"):
        run_config._require_directory(heartbeat, "the Agent session started")
    assert not heartbeat.lost.is_set(), "the thread never found out; the boundary did"


def test_a_run_is_judged_by_the_heartbeat_policy_it_is_beating_at(tmp_path):
    """``owner.json`` has carried the writer's interval since the first version.

    It was never read, so a run beating at any other interval was judged by the
    reader's default -- a five-second heartbeat looked long dead after sixteen
    seconds to a reader whose default was thirty.
    """
    from multivac_rsi import run_takeover
    run_dir = tmp_path / "run"
    (run_dir / "control").mkdir(parents=True)
    record = run_takeover.claim_ownership(
        run_dir, limits=run_takeover.OwnershipLimits(heartbeat_interval_s=5, expiry_intervals=4,
                                                     lock_timeout_s=10))
    assert record["heartbeat_interval_s"] == 5 and record["heartbeat_expiry_intervals"] == 4
    assert run_takeover.expiry_s(record) == 20
    assert run_takeover.expiry_s() == (run_takeover.HEARTBEAT_INTERVAL_S
                                       * run_takeover.HEARTBEAT_EXPIRY_INTERVALS)
    assert run_takeover.owner_verdict(run_dir)["heartbeat_expiry_s"] == 20


def test_the_ownership_numbers_come_from_the_run_configuration(tmp_path):
    """None of them may be a constant: a 93-hour run and a smoke test want different ones."""
    from multivac_rsi.run_config import RunConfig, _ownership_limits
    from multivac_rsi.run_takeover import OwnershipLimits
    from test_run_config import setup_config

    path, raw = setup_config(tmp_path)
    raw["ownership"] = {"heartbeat_interval_s": 5, "lock_timeout_s": 2}
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = RunConfig.load(path)
    assert _ownership_limits(config) == OwnershipLimits(heartbeat_interval_s=5, lock_timeout_s=2)
    assert config.to_dict()["ownership"] == {"heartbeat_interval_s": 5, "lock_timeout_s": 2}

    for bad, complaint in (({"lock_timeout_s": 0}, "positive"), ({"typo": 1}, "unknown ownership"),
                           ({"lock_poll_s": 99, "lock_timeout_s": 1}, "cannot exceed")):
        raw["ownership"] = bad
        path.write_text(json.dumps(raw), encoding="utf-8")
        with pytest.raises(ValueError, match=complaint):
            RunConfig.load(path)  # refused at load, not at the first beat

    # And a run that says nothing about it gets the defaults.
    del raw["ownership"]
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert _ownership_limits(RunConfig.load(path)) == OwnershipLimits()
def test_one_callback_stops_everything_a_lost_directory_must_stop(tmp_path):
    """Two callbacks could not work, because the announcement happens once.

    ``_announce`` fires at most once, to whatever is registered at that moment.
    Registering ``host.on_ownership_lost`` first and a second callback once the
    observer existed meant that an announcement landing between the two -- the
    line between them starts the observer -- marked itself announced, made the
    second ``notify`` a no-op, and left ``disown`` never called. The observer
    then went on replacing ``control/monitor_runtime.json`` in the successor's
    directory every five seconds for the rest of the session: the fault the
    observer was taught to stop. So the Host holds the observer and its one
    callback stops both things.
    """
    from multivac_rsi import run_takeover
    host = _gpu_host(tmp_path, FakeGpuBackend())
    try:
        disowned = []
        host.bind_runtime_observer(SimpleNamespace(disown=lambda: disowned.append(True)))
        with pytest.raises(TypeError, match="must provide disown"):
            host.bind_runtime_observer(object())

        heartbeat = run_takeover.Heartbeat(tmp_path, interval_s=60)  # never started
        heartbeat.lost.set()
        assert heartbeat.notify(host.on_ownership_lost) is True, "told although no thread is running"
        assert disowned == [True], "the one callback stopped the observation too"
        assert host._maintenance is None, "and the sweep"
    finally:
        host.close()


def test_an_unclaimed_directory_is_still_written_to_but_somebody_elses_is_not(tmp_path):
    """``write_unless_taken_over`` is the looser half, and the looseness is deliberate.

    Not every writer runs under a claim -- a Host built straight from a task
    package, a child run's directory -- and observation falling silent on
    those would be worse than the fault this prevents. What it refuses is the
    one certain case: a record another process wrote.
    """
    from multivac_rsi import run_takeover
    run_dir = tmp_path / "run"
    (run_dir / "control").mkdir(parents=True)
    written = []

    def write():
        written.append(len(written))

    assert run_takeover.write_unless_taken_over(run_dir, write, what="x") is True, "nobody claimed it"
    mine = run_takeover.claim_ownership(run_dir)
    assert run_takeover.write_unless_taken_over(run_dir, write, what="x") is True, "this process holds it"
    (run_dir / run_takeover.OWNER_FILE).write_text(
        json.dumps({**mine, "pid_namespace": "pid:[4026539123]"}), encoding="utf-8")
    assert run_takeover.write_unless_taken_over(run_dir, write, what="control/x.json") is False
    (run_dir / run_takeover.OWNER_FILE).write_text("{not json", encoding="utf-8")
    assert run_takeover.write_unless_taken_over(run_dir, write, what="x") is True, (
        "a record nobody can read does not prove the directory is anyone else's")
    assert written == [0, 1, 2]
    rows = [json.loads(line) for line in
            (run_dir / run_takeover.HISTORY_FILE).read_text(encoding="utf-8").splitlines()]
    assert [row["what"] for row in rows if row["event"] == "run_write_declined"] == ["control/x.json"]


def test_the_observer_stops_itself_when_the_record_turns_out_to_be_somebody_elses(tmp_path):
    """Checking ``_disowned`` and then replacing the file is two steps.

    Both of these files are replaced whole, so a beat landing in the gap
    between the check and the ``os.replace`` still puts one of them in the
    successor's directory. The decision is made under the ownership lock
    instead -- and an observer refused there disowns itself, which is the only
    mechanism that does not depend on a callback having been registered in
    time.
    """
    from multivac_rsi import run_takeover
    from multivac_rsi.monitoring.runtime import RuntimeObserver
    run_dir = tmp_path / "run"
    (run_dir / "control").mkdir(parents=True)
    mine = run_takeover.claim_ownership(run_dir)
    host = SimpleNamespace(run_dir=run_dir, monitor_resources=lambda: [],
                           budget=SimpleNamespace(token_accounting=lambda: {}))
    observer = RuntimeObserver(host, interval_s=60).start()
    runtime, result = run_dir / "control/monitor_runtime.json", run_dir / "control/monitor_result.json"
    try:
        assert runtime.is_file(), "it writes while the directory is this run's"
        theirs = json.dumps({**mine, "pid_namespace": "pid:[4026539123]"})
        (run_dir / run_takeover.OWNER_FILE).write_text(theirs, encoding="utf-8")
        before = runtime.read_bytes()
        observer._write()
        assert runtime.read_bytes() == before, "the successor's file is left alone"
        assert observer._disowned is True, "and the observer stopped itself, unasked"
    finally:
        observer.close(report={"ok": True, "stop": "agent"})
    assert not result.exists(), "nor is the run's result written into somebody else's directory"
    rows = [json.loads(line) for line in
            (run_dir / run_takeover.HISTORY_FILE).read_text(encoding="utf-8").splitlines()]
    assert [row["what"] for row in rows if row["event"] == "run_write_declined"] == [
        "control/monitor_runtime.json"], "one row, because the tick stopped at the first refusal"


def test_the_limits_refuse_what_would_switch_the_layer_off(tmp_path):
    """Numbers that look harmless and take the whole mechanism with them."""
    import threading
    from multivac_rsi.run_takeover import OwnershipLimits

    for kwargs, complaint in (
            ({"heartbeat_interval_s": float("inf")}, "positive finite"),
            ({"heartbeat_interval_s": float("nan")}, "positive finite"),
            # Event.wait raises OverflowError past TIMEOUT_MAX: the thread dies
            # silently, so there are no beats, no lost detection and no
            # self-check, and the record looks held for ever.
            ({"heartbeat_interval_s": threading.TIMEOUT_MAX + 1}, "TIMEOUT_MAX"),
            ({"lock_timeout_s": 1e12}, "TIMEOUT_MAX"),
            # One interval means a single late beat expires the run.
            ({"expiry_intervals": 1}, "at least 2"),
            # A wait for the lock that outlasts the window in which this run
            # becomes takeable outlives the claim it is waiting to act on.
            ({"heartbeat_interval_s": 5}, "must be shorter than"),
            ({"lock_poll_s": 5, "lock_timeout_s": 1}, "cannot exceed")):
        with pytest.raises(ValueError, match=complaint):
            OwnershipLimits(**kwargs)

    assert OwnershipLimits(heartbeat_interval_s=5, lock_timeout_s=10).lock_timeout_s == 10


def test_a_wedged_teardown_stops_beating_so_its_record_can_expire(tmp_path, monkeypatch):
    """The beat has to stop before the part of teardown that can wedge, not after it.

    It is a daemon thread in the controller's own process. Stopped last, a main
    thread wedged in a join it cannot leave kept the record fresh for ever --
    and a fresh record over a live pid reads as a working controller, so that
    run directory could never be claimed by anybody again.
    """
    from multivac_rsi import run_takeover
    from multivac_rsi.host import Host
    from multivac_rsi.run_config import RunConfig, run_from_config
    from test_run_config import setup_config

    path, raw = setup_config(tmp_path)
    raw["ownership"] = {"heartbeat_interval_s": 0.2, "expiry_intervals": 2,
                        "lock_timeout_s": 0.3, "lock_poll_s": 0.02}
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = RunConfig.load(path)
    monkeypatch.setattr("multivac_rsi.run_config.run_agent_process",
                        lambda host, spec: {"ok": True, "stop": "agent"})

    seen = {}
    closing = Host.close

    def wedged(self):
        # Where the real hang lives: Host.close drains evaluations, and that is
        # what blocked for ever on a device runtime with no timeout.
        stamp = run_takeover.owner_record(config.run_dir)["heartbeat_at_wall"]
        time.sleep(0.8)  # four intervals of this run's heartbeat
        seen["moved"] = run_takeover.owner_record(config.run_dir)["heartbeat_at_wall"] != stamp
        return closing(self)

    monkeypatch.setattr(Host, "close", wedged)
    assert run_from_config(config)["ok"] is True
    assert seen["moved"] is False, ("the beat is already stopped while teardown runs, so a "
                                    "teardown that never returns lets the record expire")


def test_an_operator_can_release_a_wedged_directory_without_launching_anything(tmp_path, monkeypatch):
    """The whole chain: teardown wedged -> beat stopped -> record expires -> rescued.

    ``claim_ownership(force=True)`` takes the directory *by starting a run in
    it*, and rescuing a wedged run's receipts needs nothing started.
    """
    from multivac_rsi import run_control, run_takeover
    run_id = "v02-wedged-20261120a"
    run_dir = tmp_path / run_id
    (run_dir / "control").mkdir(parents=True)
    site = {"runs_root": str(tmp_path)}

    run_takeover.claim_ownership(run_dir)
    heartbeat = run_takeover.start_heartbeat(run_dir, interval_s=0.2)
    heartbeat.stop()  # teardown's first statement; then the main thread wedges

    # A beating controller is nobody's to release, operator or not.
    with pytest.raises(run_takeover.OwnershipRefused, match="stop the run instead"):
        run_control.disown(site, run_id, because="impatience", by="operator")

    monkeypatch.setattr(run_takeover, "now_wall",
                        lambda: time.time() + 100 * run_takeover.HEARTBEAT_INTERVAL_S)
    report = run_control.ownership(site, run_id)
    assert report["verdict"]["reason"] == "process_alive_but_unbeaten", report["verdict"]
    assert report["disownable"] is True
    assert set(report["verdict"]["process_condition"]) == {"state", "wchan"}
    assert report["lock"]["holder"] is None, "nothing is queued on the lock"

    # Both ways out exist now. The force takeover would start a run:
    assert run_takeover.owner_verdict(run_dir, force=True)["owned"] is False
    # and this one starts nothing.
    released = run_control.disown(site, run_id, because="wedged in teardown", by="operator")
    assert released["released"]["disowned_by"] == "operator"
    assert released["released"]["disowned_because"] == "wedged in teardown"
    assert released["released"]["disowned_verdict"] == "process_alive_but_unbeaten"
    assert run_takeover.owner_verdict(run_dir)["reason"] == "released"

    rows = [json.loads(line) for line in
            (run_dir / run_takeover.HISTORY_FILE).read_text(encoding="utf-8").splitlines()]
    disowned = [row for row in rows if row["event"] == "run_owner_disowned"]
    assert len(disowned) == 1 and disowned[0]["by"] == "operator"
    assert disowned[0]["verdict"]["reason"] == "process_alive_but_unbeaten"

    # And the directory is usable again, without a force.
    assert run_takeover.claim_ownership(run_dir)["pid"] == os.getpid()
    for required in ("because", "by"):
        with pytest.raises(ValueError, match="has to"):
            run_takeover.disown_run(run_dir, **{"by": "", "because": "x"} if required == "by"
                                    else {"by": "x", "because": "  "})


def test_an_observer_that_cannot_take_the_lock_writes_nothing_and_stops_asking(tmp_path):
    """A lock it could not take is not permission to write.

    An ``OwnershipLockTimeout`` is precisely the case where a successor may
    already own this directory. The earlier version replaced the file anyway,
    "because observation is best effort".
    """
    import fcntl
    from multivac_rsi import run_takeover
    from multivac_rsi.monitoring.runtime import RuntimeObserver
    run_dir = tmp_path / "run"
    (run_dir / "control").mkdir(parents=True)
    run_takeover.claim_ownership(run_dir)
    limits = run_takeover.OwnershipLimits(lock_timeout_s=0.3, lock_poll_s=0.02)
    host = SimpleNamespace(run_dir=run_dir, monitor_resources=lambda: [],
                           budget=SimpleNamespace(token_accounting=lambda: {}))
    observer = RuntimeObserver(host, interval_s=60, limits=limits)
    runtime = run_dir / "control/monitor_runtime.json"

    held = os.open(run_dir / run_takeover.LOCK_FILE, os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(held, fcntl.LOCK_EX)
    try:
        observer._write()
        assert not runtime.exists(), "it did not write into a directory it could not vouch for"
        assert observer.write_error == "OwnershipLockTimeout"
        assert observer._disowned is False, "a busy lock is not proof this run lost anything"
        assert not list((run_dir / "control").glob("*.tmp")), "and it cleaned up after itself"

        # One wedged holder must not fill the journal: every attempt costs a
        # row, and this writer ticks every five seconds.
        rows = (run_dir / run_takeover.HISTORY_FILE).read_text(encoding="utf-8").splitlines()
        observer._write()
        observer._write()
        assert (run_dir / run_takeover.HISTORY_FILE).read_text(
            encoding="utf-8").splitlines() == rows, "it waits out a bound before asking again"
    finally:
        fcntl.flock(held, fcntl.LOCK_UN)
        os.close(held)


def test_a_disowned_controller_is_told_it_lost_the_directory(tmp_path, monkeypatch):
    """Released by somebody else is a lost directory, not a finished one.

    The scenario is the one the rescue path itself creates: storage stalls
    past the expiry window, an operator disowns the directory to get at the
    run's receipts, and then storage comes back and this controller's
    heartbeat beats again. That beat read its own record's
    ``released_at_wall`` as "this controller finished" and ended the thread
    without a word, so :attr:`Heartbeat.lost` stayed clear and
    ``Host.on_ownership_lost`` was never called -- maintenance and the Agent
    session went on working in a directory a successor could already have
    claimed, until the next stage boundary, hours away in a 93 hour run.
    """
    import threading

    from multivac_rsi import run_takeover
    run_dir = tmp_path / "v02-disowned-20261120a"
    (run_dir / "control").mkdir(parents=True)
    run_takeover.claim_ownership(run_dir)
    heartbeat = run_takeover.Heartbeat(run_dir, interval_s=0.05)
    told = threading.Event()
    heartbeat.notify(told.set)

    # The stall: nothing beats, and the record ages past its expiry window.
    monkeypatch.setattr(run_takeover, "now_wall",
                        lambda: time.time() + 100 * run_takeover.HEARTBEAT_INTERVAL_S)
    released = run_takeover.disown_run(run_dir, by="operator", because="storage stalled")
    assert released["disowned_by"] == "operator"
    assert run_takeover.beat_state(run_dir) == "lost", "a release this controller did not do"

    # Storage comes back and the thread beats again. This is where it finds out.
    heartbeat.start()
    assert told.wait(10), "a disowned controller was never told it lost the directory"
    assert heartbeat.lost.is_set()
    heartbeat.stop()


def test_the_observers_lock_bound_is_the_one_its_run_configured(tmp_path):
    """Deleting ``limits=limits`` from ``write_unless_taken_over`` broke no test.

    The observer's refusal is asserted elsewhere, but on the default bound that
    assertion still holds -- it would just have waited thirty seconds for it,
    while the run that configured three tenths of a second ticked six times.
    Green at a hundred times the cost is not a test of the bound. So this one
    is about the bound: the write runs in a thread with a ceiling on it, and
    has to come back inside it.
    """
    import fcntl
    import threading

    from multivac_rsi import run_takeover
    run_dir = tmp_path / "run"
    (run_dir / "control").mkdir(parents=True)
    run_takeover.claim_ownership(run_dir)
    limits = run_takeover.OwnershipLimits(lock_timeout_s=0.3, lock_poll_s=0.02)
    outcome = []

    def attempt():
        started = time.monotonic()
        try:
            run_takeover.write_unless_taken_over(run_dir, lambda: None,
                                                 what="control/monitor_runtime.json", limits=limits)
            outcome.append(("wrote", time.monotonic() - started))
        except Exception as error:  # noqa: BLE001 - the kind is the assertion
            outcome.append((type(error).__name__, time.monotonic() - started))

    held = os.open(run_dir / run_takeover.LOCK_FILE, os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(held, fcntl.LOCK_EX)
    try:
        thread = threading.Thread(target=attempt, name="bounded-write", daemon=True)
        thread.start()
        thread.join(10)
        assert not thread.is_alive(), "still waiting for a lock this run bounded at 0.3s"
        kind, waited = outcome[0]
        assert kind == "OwnershipLockTimeout", outcome
        assert waited < 5, "it waited out a bound this run never configured: %.1fs" % waited
    finally:
        fcntl.flock(held, fcntl.LOCK_UN)
        os.close(held)


def test_two_controllers_finishing_at_once_stage_their_own_monitor_result(tmp_path):
    """A fixed ``monitor_result.tmp`` is one file shared by two controllers.

    Both stage the run's outcome before replacing it under the lock. The
    predecessor is refused -- the record is the successor's by then -- and on
    its way out it deletes the file it staged, which under a fixed name is the
    successor's. The successor's ``os.replace`` then fails on a file that is no
    longer there, and the run's own outcome is the one thing missing from a
    directory that has everything else.
    """
    from multivac_rsi.monitoring.runtime import RuntimeObserver
    run_dir = tmp_path / "run"
    (run_dir / "control").mkdir(parents=True)
    host = SimpleNamespace(run_dir=run_dir, monitor_resources=lambda: [],
                           budget=SimpleNamespace(token_accounting=lambda: {}))
    staged = []

    def finish():
        observer = RuntimeObserver(host, interval_s=60)
        observer._write = lambda **fields: None
        observer._thread.start()

        def remember(temporary, path):
            staged.append(temporary)
            return True

        observer._replace_if_ours = remember
        observer.close(report={"ok": True})
        return observer

    first_observer, second_observer = finish(), finish()
    first, second = staged
    assert first != second, "two controllers staged the run's outcome under one name"
    assert first.exists() and second.exists()

    # The refused predecessor cleans up after itself, and only after itself.
    first_observer._discard(first)
    assert second.exists(), "the predecessor's cleanup took the successor's staged outcome"
    second_observer._discard(second)


def test_the_command_line_can_report_and_release_ownership(tmp_path, monkeypatch, capsys):
    """Both of these existed only as Python functions.

    A rescue path reachable only by writing a script is one an operator reaches
    at the worst possible moment, and the docstring pointed at
    ``--force-takeover``, which no command line has.
    """
    from multivac_rsi import inbound, run_control, run_takeover
    run_id = "v02-cli-20261120a"
    run_dir = tmp_path / run_id
    (run_dir / "control").mkdir(parents=True)
    site = {"runs_root": str(tmp_path)}
    monkeypatch.setattr(run_control, "site_profile",
                        lambda path=None, repo=None: (Path("site.json"), site))
    run_takeover.claim_ownership(run_dir)
    heartbeat = run_takeover.start_heartbeat(run_dir, interval_s=0.2)
    heartbeat.stop()  # teardown's first statement; then the main thread wedges

    assert inbound.main(["ownership", run_id]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["run_id"] == run_id
    assert report["verdict"]["reason"] in ("process_alive", "heartbeat_fresh"), report["verdict"]
    assert report["disownable"] is False

    # A beating run is refused, and a refusal leaves by the same door as every
    # other answer: one JSON object and a non-zero code.
    assert inbound.main(["disown", run_id, "--because", "impatience"]) == 1
    assert "refused" in json.loads(capsys.readouterr().out)

    monkeypatch.setattr(run_takeover, "now_wall",
                        lambda: time.time() + 100 * run_takeover.HEARTBEAT_INTERVAL_S)
    assert inbound.main(["disown", run_id, "--because", "wedged in teardown",
                         "--by", "operator"]) == 0
    released = json.loads(capsys.readouterr().out)["released"]
    assert released["disowned_by"] == "operator"
    assert released["disowned_because"] == "wedged in teardown"
    assert run_takeover.owner_verdict(run_dir)["reason"] == "released"


def test_the_result_is_derived_outside_the_ownership_lock(tmp_path, monkeypatch):
    """Reverting the staging split broke no test, so here is the one it breaks.

    ``derive_result`` reads the ledger, the monitor's result and every report
    target. Inside the lock, every beat, claim and release in the directory
    queues behind all of it.
    """
    import fcntl
    from multivac_rsi import run_result, run_takeover
    from multivac_rsi.run_config import RunConfig, run_from_config
    from test_run_config import setup_config

    def lock_is_free(run_dir):
        # flock belongs to the open file description, so this answers "does
        # this process hold the lock on another descriptor right now".
        descriptor = os.open(Path(run_dir) / run_takeover.LOCK_FILE, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            return True
        except BlockingIOError:
            return False
        finally:
            os.close(descriptor)

    path, raw = setup_config(tmp_path)
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = RunConfig.load(path)
    monkeypatch.setattr("multivac_rsi.run_config.run_agent_process",
                        lambda host, spec: {"ok": True, "stop": "agent"})
    free, derive = [], run_result.derive_result
    monkeypatch.setattr(run_result, "derive_result",
                        lambda run_dir, *a, **kw: (free.append(lock_is_free(run_dir)),
                                                   derive(run_dir, *a, **kw))[1])
    assert run_from_config(config)["ok"] is True
    assert free == [True], "the lock was not held while the result was being derived"
    assert (config.run_dir / run_result.RESULT_FILE).is_file()


def test_a_staged_result_cannot_be_mistaken_for_another_controllers(tmp_path):
    """A pid is not unique across pid namespaces on one node.

    Two controllers can both be pid 7, and the predecessor's cleanup would then
    delete the successor's staged file -- whose ``os.replace`` fails.
    """
    from multivac_rsi.run_result import RESULT_FILE, stage_result
    run = tmp_path / "run"
    (run / "control").mkdir(parents=True)
    first, target = stage_result(run, {"ok": True})
    second, same = stage_result(run, {"ok": True})
    assert first != second and target == same == run / RESULT_FILE
    assert str(os.getpid()) in first.name and first.name.endswith(".tmp")
    first.unlink()
    assert second.is_file(), "deleting one controller's staged file leaves the other's alone"
