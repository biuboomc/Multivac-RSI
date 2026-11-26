"""A worker lost between the task setup and the session is replaced, once.

acc11o-1124a (2026-11-25) completed all thirty of its attempts and was then
recorded ``ok=False`` / ``candidate=null``. Its configured loop runs inside
``on_ready`` -- "the lease is held: the declared laps run now, before the Agent
session starts" (multivac_rsi.run_config) -- so the agent lease was acquired and
then left untouched for the whole loop: sixteen device records, and *nothing*
between ``state=running`` and the first staging copy 22.5 h later. By then the
unit had been STOPPED or DELETED (``BackendState.GONE``), the gateway failed the
lease, and the staging copy raised. The two sibling runs that reached staging
after 6.2 h and 7.2 h staged fine, so the exposure is the length of the loop.

A lease whose unit is gone is an infrastructure failure, which is the state
``PolicyGateway.request_ready`` already replaces -- but only before READY. These
pin the one window it does not cover: READY, then nothing sent to the unit until
the session is staged.
"""
from pathlib import Path

import pytest

from conftest import make_task
from fakes import FakeGpuBackend, TEST_RUNNER_IMAGE
from multivac_rsi import agent_cpu
from multivac_rsi.agent_cpu import run_agent_cpu_worker
from multivac_rsi.budget import LedgerKind
from multivac_rsi.compute.backend import BackendError, BackendState
from multivac_rsi.compute.lease import LeaseState
from multivac_rsi.host import Host

GONE = "rjob %s left queue into gone before READY"


class LosingBackend(FakeGpuBackend):
    """Loses the unit of the first ``losses`` leases at its first ``copy_in``.

    The way the unit was lost in that run: the job is STOPPED or DELETED, which
    ``rjob_rlaunch._map_state`` maps to ``GONE``, and the Host finds out only
    because the copy it sends next is refused.
    """

    def __init__(self, losses: int = 1, **kwargs):
        super().__init__(**kwargs)
        self.losses = losses
        self.lost: list[str] = []
        self.refused = 0
        self.staged: list[str] = []

    def copy_in(self, h, src: str, dst: str) -> None:
        if str(h) not in self.lost and len(self.lost) < self.losses:
            self.lost.append(str(h))
            self.units[h].state = BackendState.GONE
        if str(h) in self.lost:
            self.refused += 1
            raise BackendError(GONE % h)
        self.staged.append(dst)
        return super().copy_in(h, src, dst)


def open_host(tmp_path, backend):
    host = Host.create(make_task(strict=False), backend, tmp_path / "run")
    host.gateway.lease_retry_backoff_s = 0
    return host


def staged(tmp_path):
    stage = tmp_path / "stage"
    (stage / ".rsi").mkdir(parents=True)
    (stage / ".rsi" / "inventory.json").write_text("{}\n", encoding="utf-8")
    (stage / "brief.md").write_text("task\n", encoding="utf-8")
    return stage


def notes(host, operation):
    return [entry for entry in host.ledger.of_kind(LedgerKind.NOTE)
            if isinstance(entry.data, dict) and entry.data.get("operation") == operation]


def session(host, tmp_path, **kwargs):
    return run_agent_cpu_worker(
        host.host_compute(), harness="dsh", prompt="task", timeout_s=60,
        image=TEST_RUNNER_IMAGE, stage_dir=staged(tmp_path),
        evidence_dir=tmp_path / "evidence", **kwargs)


def test_a_worker_lost_before_the_session_is_staged_is_replaced(tmp_path):
    """The session runs on a fresh lease, and the task setup is not run again.

    ``on_ready`` is where the configured loop lives. Running it twice would
    re-run every attempt the run has already paid for, so the count is the
    load-bearing assertion here, not the lease count.
    """
    backend = LosingBackend(losses=1)
    host = open_host(tmp_path, backend)
    try:
        ready = []
        result = session(host, tmp_path,
                         on_ready=lambda compute, lease: ready.append(str(lease)),
                         on_reacquired=lambda compute, lease: None)
        assert result.exit_code == 0
        assert len(backend.provisioned) == 2
        assert backend.refused == 1
        assert len(ready) == 1
        # The session was staged on the replacement, not on the lost unit.
        assert any(dst.endswith("/.rsi/inventory.json") for dst in backend.staged)
    finally:
        host.close()


def test_a_setup_that_cannot_be_rebound_is_not_given_a_replacement(tmp_path):
    """The refusal that keeps this fix from being worse than the defect.

    ``on_ready`` bound something to the lease that went -- for a configured loop
    the submission workspace holding every candidate it produced -- and the
    caller gave no way to bind it again. A fresh lease has a different per-lease
    mount, so the session would run against an empty workspace and report a
    candidate chosen from nothing.
    """
    backend = LosingBackend(losses=1)
    host = open_host(tmp_path, backend)
    try:
        with pytest.raises(BackendError):
            session(host, tmp_path, on_ready=lambda compute, lease: None)
        assert len(backend.provisioned) == 1
        [refused] = notes(host, "lost_worker_not_replaced")
        assert refused.charged is False and refused.data["stage"] == "staging"
        assert notes(host, "lost_worker_release_retry") == []
    finally:
        host.close()


def test_a_session_that_bound_nothing_is_replaced_without_a_rebinding(tmp_path):
    """No task setup, nothing bound: the fresh lease needs no re-binding."""
    backend = LosingBackend(losses=1)
    host = open_host(tmp_path, backend)
    try:
        result = session(host, tmp_path)
        assert result.exit_code == 0
        assert len(backend.provisioned) == 2
        assert len(notes(host, "lost_worker_release_retry")) == 1
    finally:
        host.close()


def test_the_replacement_is_bounded(tmp_path):
    """Every unit lost: a bounded number of leases, then the original error."""
    backend = LosingBackend(losses=99)
    host = open_host(tmp_path, backend)
    try:
        with pytest.raises(BackendError) as raised:
            session(host, tmp_path, on_ready=lambda compute, lease: None,
                    on_reacquired=lambda compute, lease: None)
        assert "left queue into gone" in str(raised.value)
        # By the count, not by the constant the code reads: two workers for one
        # session, and no third.
        assert len(backend.provisioned) == 2
        assert agent_cpu.LOST_WORKER_RELEASE_RETRIES == 1
        assert getattr(raised.value, "rsi_failure_stage", None) == "staging"
    finally:
        host.close()


def test_the_replacement_is_recorded_in_the_ledger(tmp_path):
    """A run that quietly used two workers must say so where leases are counted."""
    backend = LosingBackend(losses=1)
    host = open_host(tmp_path, backend)
    try:
        session(host, tmp_path, on_ready=lambda compute, lease: None,
                on_reacquired=lambda compute, lease: None)
        [note] = notes(host, "lost_worker_release_retry")
        assert note.charged is False
        assert note.data["attempt"] == 1
        assert note.data["attempts"] == 1 + agent_cpu.LOST_WORKER_RELEASE_RETRIES
        assert note.data["stage"] == "staging"
        assert note.data["failed_lease"] and note.data["role"] == "worker"
    finally:
        host.close()


def test_a_staging_failure_with_the_worker_still_there_is_not_replaced(tmp_path, monkeypatch):
    """Only a lost unit is replaced. A copy that fails on its own is the run's."""
    backend = FakeGpuBackend()
    host = open_host(tmp_path, backend)
    try:
        def broken(*args, **kwargs):
            raise OSError("copy failed")
        monkeypatch.setattr("multivac_rsi.agent_cpu.stage_agent_files", broken)
        # Re-binding offered, so what decides here is the predicate alone: this
        # worker is still there, and only a lost one is replaced.
        with pytest.raises(OSError):
            session(host, tmp_path, on_ready=lambda compute, lease: None,
                    on_reacquired=lambda compute, lease: None)
        assert len(backend.provisioned) == 1
        assert notes(host, "lost_worker_release_retry") == []
        assert notes(host, "lost_worker_not_replaced") == []
    finally:
        host.close()


def test_the_replacement_is_rebound_before_it_is_staged(tmp_path, monkeypatch):
    """The second lease is bound by the caller before anything is copied onto it.

    The submission workspace is a per-lease child of the run directory
    (``PolicyGateway.host_mount_path``: "an exact lease child mount"), so a
    replacement lease has a different mount and whatever ``on_ready`` bound to
    the first one has to be bound again. Only the caller knows how; this pins
    that it is asked, with the new lease, before the staging copies.
    """
    backend = LosingBackend(losses=1)
    host = open_host(tmp_path, backend)
    try:
        order = []
        original = agent_cpu.stage_agent_files

        def watched(compute, lease, src_dir, dest_root, **kwargs):
            order.append(("stage", str(lease)))
            return original(compute, lease, src_dir, dest_root, **kwargs)

        monkeypatch.setattr("multivac_rsi.agent_cpu.stage_agent_files", watched)
        result = session(
            host, tmp_path,
            on_ready=lambda compute, lease: order.append(("ready", str(lease))),
            on_reacquired=lambda compute, lease: order.append(("rebind", str(lease))))
        assert result.exit_code == 0
        kinds = [kind for kind, _ in order]
        assert kinds == ["ready", "stage", "rebind", "stage"]
        first, second = order[0][1], order[2][1]
        assert first != second
        assert order[1][1] == first and order[3][1] == second
    finally:
        host.close()


def test_the_wall_a_replacement_session_is_allowed_counts_the_reserve_and_the_grace():
    """The arithmetic the retry consulted nowhere before (review of c3dd32e7).

    All three parts, each subtracted once: the wall left, the reserve this run
    keeps back for its own finalization, and the grace the lease lives past the
    session's limit (added to the limit, so it is wall the session costs).
    """
    allowance = agent_cpu.replacement_session_allowance_s
    # acc11o-1124a's own shape: 22.5 h of a 150 h wall spent, 30 min reserved.
    assert allowance(remaining_wall_s=459_000, reserve_s=1800, grace_s=3600) == 453_600
    # The arm the review measured: 10 s of wall left, a session that asks 60 s.
    # The old code took a fresh lease here and ended 1.69 s past the wall.
    assert allowance(remaining_wall_s=10, reserve_s=2.5, grace_s=900) < 0
    assert allowance(remaining_wall_s=1000, reserve_s=100, grace_s=200) == 700
    # A caller with no budget to read is not refused on a wall it cannot see.
    assert allowance(remaining_wall_s=None, reserve_s=1800, grace_s=900) is None
    assert allowance(remaining_wall_s=1000, reserve_s=None, grace_s=None) == 1000


def test_what_one_replacement_attempt_costs_the_wall_before_its_session_runs():
    """The floor the gate compares against, and where each part comes from.

    * placement: the run's own ``placement_timeout_s`` for the worker's role --
      the wall a lease request may spend before the gateway gives up on it and
      the run ends ``placement_timeout``. A bound the platform enforces, not a
      median: the ledger's measured ``provisioning_s`` on acc12g-1125a and
      acc14o-1125a is p50 43 s but max 488 s, and gateway's own note records
      healthy placement at 52 to 1309 s.
    * the copy back: ``stage_agent_files`` is one ``put`` per file of the
      retained workspace. Nothing in the platform bounds or records it -- no
      timeout on ``put``, no span in any ledger (checked 2026-11-26) -- so this
      part is a declared allowance and says so: the mirror bound the platform
      already sets for the other in-lease transfer of a session's files,
      ``STOP_EXPORT_TIMEOUT_S``.
    """
    cost = agent_cpu.replacement_attempt_cost_s
    # The shape every one of these runs has: the agent role at gpu 0.
    assert cost(placement_timeout_s=1800) == 1800 + agent_cpu.STOP_EXPORT_TIMEOUT_S == 1980
    # A role that holds a card waits longer to be placed, so it costs more.
    assert cost(placement_timeout_s=7200) == 7380
    assert cost(placement_timeout_s=1800, stage_allowance_s=0) == 1800
    # ``0`` disables the placement timeout, which leaves the attempt unbounded;
    # a gate still has to compare against something, so the platform default
    # stands in for it rather than the floor collapsing to the copy back.
    from multivac_rsi.compute.gateway import DEFAULT_PLACEMENT_TIMEOUT_S
    assert cost(placement_timeout_s=0) == DEFAULT_PLACEMENT_TIMEOUT_S + 180
    assert cost(placement_timeout_s=None) == DEFAULT_PLACEMENT_TIMEOUT_S + 180


def test_a_wall_exactly_as_wide_as_the_attempt_is_not_wide_enough():
    """The boundary itself, which the old gate put at zero.

    At or below the cost the session gets nothing: the wall pays for the
    placement and the copy back and there is no exec left. The review of
    7ff28126 measured that window -- 1200 to 1241 s of remaining wall admitted
    a replacement whose session then got 1 s plus its grace, born with an
    expired deadline -- and its own mutation of ``<=`` to ``<`` survived,
    because no arm sat on the boundary. This one does.
    """
    affordable = agent_cpu.replacement_is_affordable
    assert affordable(allowance_s=1981, attempt_cost_s=1980) is True
    assert affordable(allowance_s=1980, attempt_cost_s=1980) is False
    assert affordable(allowance_s=1979.999, attempt_cost_s=1980) is False
    assert affordable(allowance_s=0, attempt_cost_s=1980) is False
    assert affordable(allowance_s=-5, attempt_cost_s=1980) is False
    # A caller that cannot see a wall is not refused on one.
    assert affordable(allowance_s=None, attempt_cost_s=1980) is True


def test_a_replacements_recomputed_startup_bound_replaces_the_first_leases():
    """The first lease's bound was computed against a wall that has since shrunk.

    ``on_ready`` folds the wall bound into the startup seconds it returns, and
    those are subtracted from the session's limit. A replacement must be bounded
    by the wall as it is *then*, so a caller that recomputes it says so by
    returning the new value; one that returns nothing keeps the first.
    """
    recomputed = agent_cpu._ReadyOnce(lambda compute, lease: 120.0,
                                      lambda compute, lease: 910.0)
    assert recomputed(None, "first") == 120.0
    assert recomputed(None, "replacement") == 910.0

    kept = agent_cpu._ReadyOnce(lambda compute, lease: 120.0, lambda compute, lease: None)
    assert kept(None, "first") == 120.0
    assert kept(None, "replacement") == 120.0


def test_a_staging_failure_after_the_laps_closed_has_an_ending_of_its_own():
    """The word for it, and the classification of that word.

    acc11o-1124a completed thirty attempts and was recorded ``staging_error`` --
    the same word as a run that died before anything ran at all. The two are not
    the same ending, and the one that matters for a re-run decision is the one
    that says the measurements are already on disk.
    """
    from multivac_rsi import event_outcome
    assert agent_cpu.SESSION_FAILURE_STOPS["finalize_staging"] == "finalize_staging_error"
    assert agent_cpu.SESSION_FAILURE_STOPS["staging"] == "staging_error"
    assert event_outcome.stop_outcome("finalize_staging_error") == event_outcome.FAILED


def test_the_ending_says_the_laps_closed_and_how_many_were_measured(tmp_path):
    """The three facts the ending has to carry, on the exception that ends the run.

    The caller is the one that knows the laps closed -- ``agent_cpu`` sees only
    that a task setup returned -- so it says so, and only for the session that
    had nothing left to do but finalize what the laps measured.
    """
    backend = LosingBackend(losses=2)
    host = open_host(tmp_path, backend)
    try:
        with pytest.raises(BackendError) as raised:
            session(host, tmp_path,
                    on_ready=lambda compute, lease: None,
                    on_reacquired=lambda compute, lease: None,
                    finalize_context=lambda: {"loop_closed": True, "rounds_run": 30,
                                              "laps_measured": 30, "loop_stopped": "lower_finished"})
        error = raised.value
        assert agent_cpu.failure_stage(error) == "finalize_staging"
        assert agent_cpu.session_failure_stop(error) == "finalize_staging_error"
        facts = agent_cpu.finalize_context_of(error)
        assert facts["loop_closed"] is True and facts["rounds_run"] == 30
        assert facts["laps_measured"] == 30 and facts["loop_stopped"] == "lower_finished"
    finally:
        host.close()


def test_a_run_whose_laps_did_not_close_keeps_the_ordinary_staging_ending(tmp_path):
    """A run with no configured loop, or one whose loop failed, is unchanged.

    The distinction is the whole value of the new word: if every staging failure
    took it, it would say no more than ``staging_error`` did.
    """
    backend = LosingBackend(losses=2)
    host = open_host(tmp_path, backend)
    try:
        with pytest.raises(BackendError) as raised:
            session(host, tmp_path,
                    on_ready=lambda compute, lease: None,
                    on_reacquired=lambda compute, lease: None,
                    finalize_context=lambda: None)
        assert agent_cpu.failure_stage(raised.value) == "staging"
        assert agent_cpu.session_failure_stop(raised.value) == "staging_error"
        assert agent_cpu.finalize_context_of(raised.value) is None
    finally:
        host.close()


def test_a_session_whose_transport_drops_is_not_replaced(tmp_path, monkeypatch):
    """The session already ran: a fresh worker has nothing to do with it."""
    backend = FakeGpuBackend()
    host = open_host(tmp_path, backend)
    try:
        compute = host.host_compute()
        def dropped(*args, **kwargs):
            raise ConnectionError("remote closed")
        monkeypatch.setattr(type(compute), "exec", dropped)
        with pytest.raises(ConnectionError):
            session(host, tmp_path, on_ready=lambda c, lease: None)
        assert len(backend.provisioned) == 1
    finally:
        host.close()


def test_a_worker_lost_after_the_session_started_is_not_replaced(tmp_path, monkeypatch):
    """Both evidences, not one: gone, **and** found before the session ran.

    Nothing marks a lost worker outside staging today, so this marks one itself.
    Without the stage half of the condition a session that had already started
    would be run a second time on a fresh worker -- the one thing a replacement
    must never do, because the first run's effects are already out there.
    """
    backend = FakeGpuBackend()
    host = open_host(tmp_path, backend)
    try:
        compute = host.host_compute()

        def dropped(*args, **kwargs):
            error = ConnectionError("remote closed")
            setattr(error, agent_cpu.WORKER_LOST_ATTR, "session")
            raise error

        monkeypatch.setattr(type(compute), "exec", dropped)
        with pytest.raises(ConnectionError) as raised:
            session(host, tmp_path, on_ready=lambda c, lease: None)
        assert agent_cpu.worker_lost(raised.value) == "session"
        assert len(backend.provisioned) == 1
        assert notes(host, "lost_worker_release_retry") == []
    finally:
        host.close()


def test_a_session_that_had_already_started_does_not_take_the_finalize_ending(tmp_path, monkeypatch):
    """The stage half of the condition, on its own.

    The laps may well have closed before a session that then died in its own
    exec -- that is the ordinary shape of every configured-loop run. What the
    new ending claims is narrower: the session could not be *staged*. Without
    the stage clause the word would be put on transport failures too, and would
    then say nothing about where the run stopped.
    """
    backend = FakeGpuBackend()
    host = open_host(tmp_path, backend)
    try:
        compute = host.host_compute()

        def dropped(*args, **kwargs):
            raise ConnectionError("remote closed")

        monkeypatch.setattr(type(compute), "exec", dropped)
        with pytest.raises(ConnectionError) as raised:
            session(host, tmp_path, on_ready=lambda c, lease: None,
                    finalize_context=lambda: {"loop_closed": True, "rounds_run": 30})
        assert agent_cpu.failure_stage(raised.value) == "session"
        assert agent_cpu.session_failure_stop(raised.value) == "transport_error"
        assert agent_cpu.finalize_context_of(raised.value) is None
    finally:
        host.close()


def test_the_gateway_fails_the_lease_of_a_unit_that_went_gone(tmp_path):
    """The datum the replacement reads: the lease is FAILED, not RELEASED.

    ``_outlive_backend_error`` sees ``GONE`` and calls ``_fail`` before it
    re-raises, and ``request_ready`` already treats FAILED as the one state
    worth a fresh lease ("somebody ended it on purpose" is KILLED / TIMEOUT /
    REJECTED, and those are not replaced).
    """
    backend = LosingBackend(losses=99)
    host = open_host(tmp_path, backend)
    try:
        compute = host.host_compute()
        lease = compute.request_ready(
            agent_cpu.agent_cpu_lease_spec(timeout_s=60, image=TEST_RUNNER_IMAGE,
                                          cpu=1, mem_gb=2, disk_gb=4), timeout_s=2)
        probe = tmp_path / "probe.json"
        probe.write_text("{}\n", encoding="utf-8")
        with pytest.raises(BackendError):
            compute.put(lease, probe, "/workspace/.rsi/probe.json")
        assert compute.state(lease) is LeaseState.FAILED
    finally:
        host.close()
