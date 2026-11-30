"""A unit that is gone reads as gone on evidence, and nothing waits under the lease lock for it.

Measured 2026-11-30 on q8s-e3-20261130a, whose L0 Agent rjob was deleted at
06:26:42Z: ``rjob get`` exits 0 and prints nothing for the deleted job -- and
exactly the same for a live job asked about without its namespace, and for a
name that never existed. ``rjob events`` in the job's namespace kept
"Deleted pod: <job>-58ptr ()". The backend read the empty get as PENDING, a
``copy_out`` (the live evidence pull) waited ``ready_timeout_s`` = 172800 s for
it while holding the lease lock, and the session's ``observe_execution`` queued
behind that lock, so neither the dead-unit peeks nor the session's wall ran.

The two shapes are kept apart:
(i)  deleted: not listed at all -- GONE only with the deletion event, never on
     emptiness alone (a wrong namespace or an API hiccup looks the same);
(ii) ended and still listed: Succeeded (formal b's 24 h placeholder), Stopped
     (the idle sweep) -- read from the listing, as before.
"""
from __future__ import annotations

import threading
import time

import pytest

import multivac_rsi.compute.gateway as gateway_module
from multivac_rsi.compute.backend import BackendError, BackendObservationError, BackendState
from multivac_rsi.compute.lease import LeaseSpec, Role
from multivac_rsi.compute.transport import CmdResult

from test_rjob_release_confirm import Cluster, _split, identity  # noqa: F401 (fixture)
from test_rjob_rlaunch import _req


class GoneCluster(Cluster):
    """The fake cluster, with ``rjob events`` and a deletion from outside the run."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.events: dict[str, tuple[str, list[str]]] = {}

    def delete_outside(self, name):
        job = self.jobs.pop(name)
        self.events[name] = (job["ns"], [f"11-30 06:26:43: Deleted pod: {name}-58ptr ()"])

    def run(self, argv, timeout_s=120, env=None, cwd=None):
        if len(argv) > 2 and argv[1] == "events":
            resolved = (env or {}).get("KUBEBRAIN_NAMESPACE", "workspace-default")
            self.calls.append((list(argv), resolved))
            ns, lines = self.events.get(argv[2], (None, []))
            return CmdResult(0, "\n".join(lines) + ("\n" if lines else "") if ns == resolved else "", "", 0.01)
        return super().run(argv, timeout_s=timeout_s, env=env, cwd=cwd)


def _ran(identity, tmp_path, monkeypatch, cluster):
    b = _split(identity, tmp_path, monkeypatch, cluster)
    h = b.provision(_req(gpu=0))
    assert b.status(h) == BackendState.RUNNING
    return b, h


# ------------------------------------------------------------- (i) deleted
def test_a_deleted_job_reads_gone_from_its_deletion_event(identity, tmp_path, monkeypatch):
    cluster = GoneCluster()
    b, h = _ran(identity, tmp_path, monkeypatch, cluster)
    cluster.delete_outside(str(h))
    assert b.status(h) == BackendState.GONE
    # Read where the job lives, never anywhere else.
    assert {ns for _, ns in cluster.sent("get") + cluster.sent("events")} == {"zero-card-ns"}


def test_an_empty_listing_without_a_deletion_is_no_reading(identity, tmp_path, monkeypatch):
    """A live job read from the wrong namespace looks exactly like a deleted one: it must not conclude."""
    cluster = GoneCluster()
    b, h = _ran(identity, tmp_path, monkeypatch, cluster)
    cluster.invisible = True          # get lists nothing, as from another namespace
    with pytest.raises(BackendObservationError) as raised:
        b.status(h)
    assert "record no deletion" in str(raised.value.__cause__)
    cluster.invisible = False         # the read comes back: the job never stopped
    assert b.status(h) == BackendState.RUNNING


def test_a_deletion_event_in_another_namespace_is_not_this_jobs(identity, tmp_path, monkeypatch):
    cluster = GoneCluster()
    b, h = _ran(identity, tmp_path, monkeypatch, cluster)
    cluster.delete_outside(str(h))
    cluster.events[str(h)] = ("carded-ns", cluster.events[str(h)][1])
    with pytest.raises(BackendObservationError):
        b.status(h)


# ------------------------------------------------- (ii) ended, still listed
@pytest.mark.parametrize("job_state,replica,expected", [
    ("Succeeded", "SUCCEED", BackendState.EXITED),   # formal b: the 24 h placeholder ended
    ("Stopped", "STOPPED", BackendState.GONE),       # the idle sweep's final word
    ("Failed", "FAILED", BackendState.EXITED),
])
def test_an_ended_job_that_is_still_listed_reads_terminal(identity, tmp_path, monkeypatch,
                                                          job_state, replica, expected):
    cluster = GoneCluster()
    b, h = _ran(identity, tmp_path, monkeypatch, cluster)
    cluster.jobs[str(h)].update(state=job_state, replica=replica)
    assert b.status(h) == expected


# -------------------------------------------- nothing waits under the lock
@pytest.mark.parametrize("shape", ["deleted", "unlisted", "ended"])
def test_a_job_that_ran_is_not_waited_for_as_if_it_were_booting(identity, tmp_path, monkeypatch, shape):
    cluster = GoneCluster()
    b, h = _ran(identity, tmp_path, monkeypatch, cluster)
    monkeypatch.setattr(b, "_ready_timeout_s", 600.0)
    if shape == "deleted":
        cluster.delete_outside(str(h))
    elif shape == "unlisted":
        cluster.invisible = True
    else:
        cluster.jobs[str(h)].update(state="Succeeded", replica="SUCCEED")
    outcome = []

    def wait():
        try:
            b._wait_running(b._job(h))
        except BackendError as error:
            outcome.append(error)
    worker = threading.Thread(target=wait, daemon=True)
    worker.start()
    worker.join(10)
    assert not worker.is_alive(), "waited for a unit that ran as if it were still booting"
    assert outcome, "a unit that is not running was treated as running"


def test_the_bound_on_a_unit_that_ran_is_the_stated_one():
    from multivac_rsi.compute.backends.rjob_rlaunch import RAN_WAIT_S
    assert RAN_WAIT_S == 60.0 and gateway_module.OBSERVE_LOCK_WAIT_S == 30.0


def test_an_observation_does_not_wait_behind_a_held_lease(tmp_path, monkeypatch):
    """The session's observation counts a busy lease as no reading instead of queueing behind it."""
    from conftest import make_task
    from multivac_rsi.host import Host
    from test_scp_conformance import _Tracking
    monkeypatch.setattr(gateway_module, "OBSERVE_LOCK_WAIT_S", 0.2, raising=False)
    host = Host.create(make_task(strict=False, train_gpu=0), _Tracking(tmp_path / "units"), tmp_path / "run")
    try:
        client = host.agent_context().compute
        lease = client.request(LeaseSpec(Role.TRAIN, "cpu", 60, gpu=0, cpu=1, mem_gb=1))
        client.wait(lease, "READY", 5)
        client.begin_execution(lease, "req-1", ["sh", "-c", "echo tracked"], 30)
        live = next(iter(host.gateway._live.values()))
        held, release = threading.Event(), threading.Event()

        def stuck_transfer():
            with live.lock:
                held.set()
                release.wait(20)
        threading.Thread(target=stuck_transfer, daemon=True).start()
        held.wait(5)
        outcome = []

        def observe():
            try:
                outcome.append(host.gateway.observe_execution(live.rec.id, "req-1"))
            except Exception as error:  # noqa: BLE001
                outcome.append(error)
        began = time.monotonic()
        observer = threading.Thread(target=observe, daemon=True)
        observer.start()
        observer.join(5)
        release.set()
        assert not observer.is_alive(), "the observation queued behind the held lease"
        assert isinstance(outcome[0], BackendObservationError) and time.monotonic() - began < 5
    finally:
        host.close()


# ----------------------------------------- an unreadable unit is surfaced
class _Unreadable:
    """A compute whose session cannot be observed and whose unit reads nothing."""

    def __init__(self, clock, answer_after=None):
        self.clock, self.answer_after, self.observations = clock, answer_after, 0

    def begin_execution(self, *a, **k):
        return None

    def observe_execution(self, lease, request_id):
        self.observations += 1
        if self.answer_after is not None and self.clock() >= self.answer_after:
            from types import SimpleNamespace
            from multivac_rsi.compute.lease import ExecResult
            return SimpleNamespace(state="completed", result=ExecResult(0, "done\n", "", 1.0, False))
        raise BackendObservationError("lease operation is busy")

    def peek_backend(self, lease):
        return None

    def cancel_execution(self, *a):
        return None


def _run_unreadable(tmp_path, answer_after=None, timeout_s=7200):
    import json as _json
    from multivac_rsi import detached_session as ds
    now = [0.0]
    compute = _Unreadable(lambda: now[0], answer_after)

    def sleep(seconds):
        now[0] += seconds
    result = ds.run_detached_session(compute, "lease", ["true"], timeout_s=timeout_s, env=None,
                                     evidence_dir=tmp_path, poll_s=20, sleep=sleep, clock=lambda: now[0])
    return result, _json.loads((tmp_path / ds.RECORD_NAME).read_text())


def test_a_unit_unreadable_past_the_bound_is_surfaced_and_not_concluded(tmp_path, capsys):
    result, record = _run_unreadable(tmp_path)
    # Not concluded early: the session ran out its wall plus grace, as before.
    assert record["state"] == "unreachable" and result.exit_code == 255
    assert "unit_unreadable" in record
    assert record["unit_unreadable"]["since_s"] < 120
    assert "unit_unreadable" in capsys.readouterr().err


def test_a_unit_that_answers_again_clears_the_flag(tmp_path):
    result, record = _run_unreadable(tmp_path, answer_after=4000)
    assert result.exit_code == 0 and "unit_unreadable" not in record
    assert record["unreadable_cleared"][0]["to_s"] >= 4000
