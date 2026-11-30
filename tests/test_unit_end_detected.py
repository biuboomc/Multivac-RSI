"""E.2: a session whose unit has ended is detected within a bound, not polled until the wall.

Formal b: all three Agent pods ended 24 h into a 44-day session, and the Host
went on observing over ssh -- failing every time -- because nothing asked the
scheduler. Now each failed observation also *peeks* at the backend
(``peek_backend``: no transition, no ledger row, no destroy; never waits on
the lease lock). Three terminal peeks at least 60 s apart end the poll with
``LeaseRejected(code="state")``, which the session's own-lease reading (Q8 D)
turns into session_lease_expired or worker_lease_lost by asking ``state()``
once -- the one call that advances the record.
"""
from __future__ import annotations

import threading
from dataclasses import replace

import pytest

from multivac_rsi.compute.backend import BackendObservationError, BackendState
from multivac_rsi.compute.lease import LeaseRejected, LeaseSpec, LeaseState, Role
from multivac_rsi.detached_session import TERMINAL_PEEKS, TERMINAL_PEEK_SPACING_S, run_detached_session

from test_detached_session import Clock, FakeCompute


class PeekingCompute(FakeCompute):
    """Every observation fails; each peek answers from ``peeks``."""

    def __init__(self, peeks):
        super().__init__([])
        self.script_end = BackendObservationError("Connection closed by remote host")
        self.peeks = list(peeks)
        self.peeked = 0

    def peek_backend(self, lease):
        self.peeked += 1
        return self.peeks.pop(0) if self.peeks else self.peeks_end

    peeks_end = None


def _run(compute, clock, tmp_path, timeout_s=86400):
    return run_detached_session(compute, "lease", ["runner"], timeout_s=timeout_s, env={}, session_id="s",
                                evidence_dir=tmp_path, poll_s=20, sleep=clock.sleep, clock=clock)


def test_the_constants_are_the_reviewed_ones():
    assert (TERMINAL_PEEKS, TERMINAL_PEEK_SPACING_S) == (3, 60.0)


def test_three_terminal_peeks_end_the_poll_within_the_stated_bound(tmp_path):
    compute = PeekingCompute([])
    compute.peeks_end = BackendState.EXITED
    clock = Clock()
    with pytest.raises(LeaseRejected) as ended:
        _run(compute, clock, tmp_path)
    assert ended.value.code == "state"
    assert "3 terminal backend readings" in str(ended.value)
    # Failure k sleeps min(120, 20 * 2**(k-1)): peeks at 20, 60, 140, 260 s; the
    # third one counted (>= 60 s apart) is at 140 s. R2's bound is 20 + 240 s.
    assert clock.now <= 20 + 240
    assert compute.cancelled == 0


def test_before_e2_the_same_unit_was_polled_until_the_wall(tmp_path):
    """The witness: a compute that cannot peek keeps the old behaviour."""
    compute = FakeCompute([])
    compute.script_end = BackendObservationError("Connection closed by remote host")
    clock = Clock()
    result = _run(compute, clock, tmp_path, timeout_s=3600)
    assert clock.now >= 3600 and result.exit_code == 255


def test_a_live_peek_resets_the_count(tmp_path):
    compute = PeekingCompute([BackendState.EXITED, BackendState.EXITED, BackendState.RUNNING,
                              BackendState.EXITED, BackendState.EXITED])
    compute.peeks_end = BackendState.RUNNING
    clock = Clock()
    result = _run(compute, clock, tmp_path, timeout_s=3600)
    assert result.exit_code == 255 and clock.now >= 3600   # never three in a row: polled to the wall


def test_an_unreadable_peek_neither_counts_nor_resets(tmp_path):
    compute = PeekingCompute([BackendState.GONE, None, BackendState.GONE, None, None, BackendState.GONE])
    compute.peeks_end = None
    with pytest.raises(LeaseRejected, match="3 terminal backend readings"):
        _run(compute, Clock(), tmp_path)


class OutagesCompute(PeekingCompute):
    """Observations from a script (a state, or an exception); each failure peeks."""

    def __init__(self, script, peeks):
        super().__init__(peeks)
        self.script = list(script)

    def observe_execution(self, lease, request_id):
        return FakeCompute.observe_execution(self, lease, request_id)


def test_readings_from_separate_outages_do_not_add_up(tmp_path):
    cut = BackendObservationError("Connection closed by remote host")
    # Outage 1: one terminal reading. Then the unit answers. Outage 2: two more.
    compute = OutagesCompute([cut, "running", "running", cut, cut, "completed"],
                             [BackendState.EXITED, BackendState.EXITED, BackendState.EXITED, BackendState.EXITED])
    clock = Clock()
    result = run_detached_session(compute, "lease", ["runner"], timeout_s=86400, env={}, session_id="s",
                                  evidence_dir=tmp_path, poll_s=60, sleep=clock.sleep, clock=clock)
    assert result.exit_code == 0
    import json
    from multivac_rsi.detached_session import RECORD_NAME
    assert "terminal_peeks" not in json.loads((tmp_path / RECORD_NAME).read_text())


def test_the_same_outages_without_the_answer_between_them_end_the_poll(tmp_path):
    """The witness for the test above: the readings themselves are enough when nothing answers."""
    cut = BackendObservationError("Connection closed by remote host")
    compute = OutagesCompute([cut, cut, cut, "completed"], [BackendState.EXITED] * 3)
    clock = Clock()
    with pytest.raises(LeaseRejected):
        run_detached_session(compute, "lease", ["runner"], timeout_s=86400, env={}, session_id="s",
                             evidence_dir=tmp_path, poll_s=60, sleep=clock.sleep, clock=clock)


def test_terminal_peeks_closer_than_the_spacing_count_once(tmp_path):
    compute = PeekingCompute([])
    compute.peeks_end = BackendState.PREEMPTED
    clock = Clock()
    # poll 1 s: failures sleep 1, 2, 4, 8, 16, 32, 64 ... so early peeks are seconds apart.
    with pytest.raises(LeaseRejected):
        run_detached_session(compute, "lease", ["runner"], timeout_s=86400, env={}, session_id="s",
                             evidence_dir=tmp_path, poll_s=1, sleep=clock.sleep, clock=clock)
    assert clock.now >= 2 * TERMINAL_PEEK_SPACING_S
    assert compute.peeked > TERMINAL_PEEKS


# ------------------------------------------------- the real gateway's peek
from test_bounded_placeholder import _PlaceholderBackend  # noqa: E402
from multivac_rsi.host import Host  # noqa: E402
from conftest import make_task  # noqa: E402
from multivac_rsi.budget import LedgerKind  # noqa: E402


def _ready(tmp_path):
    backend = _PlaceholderBackend(True)
    host = Host.create(make_task(strict=False), backend, tmp_path / "run")
    client = host.agent_context().compute
    lease = client.request(LeaseSpec(role=Role.TRAIN, image="registry.example/test@sha256:" + "a" * 64,
                                     gpu=1, timeout_s=3600))
    client.wait(lease, timeout_s=5)
    return host, backend, client, lease


def test_a_peek_reads_the_backend_and_leaves_the_record_alone(tmp_path):
    host, backend, client, lease = _ready(tmp_path)
    try:
        live = host.gateway._live[lease]
        backend.units[live.handle].state = BackendState.EXITED
        before = (len(host.ledger.of_kind(LedgerKind.NOTE)), len(host.ledger.of_kind(LedgerKind.INFRA_FAILURE)))
        for _ in range(3):
            assert client.peek_backend(lease) is BackendState.EXITED
        assert live.rec.state == LeaseState.READY and live.handle is not None
        assert (len(host.ledger.of_kind(LedgerKind.NOTE)), len(host.ledger.of_kind(LedgerKind.INFRA_FAILURE))) == before
        assert backend.units[live.handle].state is BackendState.EXITED   # not destroyed
        # A flicker: the unit answers again, and nothing was decided on the way.
        backend.units[live.handle].state = BackendState.RUNNING
        assert client.peek_backend(lease) is BackendState.RUNNING
        assert client.state(lease) == LeaseState.READY
        # The one advancing call still does what it did.
        backend.units[live.handle].state = BackendState.EXITED
        assert client.state(lease) == LeaseState.TIMEOUT
    finally:
        host.close()


def test_a_peek_never_waits_for_a_busy_lease(tmp_path):
    host, backend, client, lease = _ready(tmp_path)
    try:
        live = host.gateway._live[lease]
        held, release = threading.Event(), threading.Event()

        def hold():
            with live.lock:
                held.set()
                release.wait(10)

        holder = threading.Thread(target=hold)
        holder.start()
        held.wait(5)
        try:
            import time
            began = time.monotonic()
            assert client.peek_backend(lease) is None
            assert time.monotonic() - began < 1.0
        finally:
            release.set()
            holder.join(10)
    finally:
        host.close()


def test_a_detached_poll_over_the_real_gateway_ends_on_a_unit_that_ended(tmp_path):
    host, backend, client, lease = _ready(tmp_path)
    try:
        live = host.gateway._live[lease]
        backend.units[live.handle].state = BackendState.EXITED

        class Cut:
            """The real client's peek and state; every observation of the session fails."""
            def __getattr__(self, name):
                return getattr(client, name)

            def begin_execution(self, *a, **k):
                return {"request_id": "r"}

            def observe_execution(self, *a, **k):
                raise BackendObservationError("Connection closed by remote host")

        clock = Clock()
        with pytest.raises(LeaseRejected):
            run_detached_session(Cut(), lease, ["runner"], timeout_s=86400, env={}, session_id="s",
                                 evidence_dir=tmp_path, poll_s=20, sleep=clock.sleep, clock=clock)
        # Detection did not advance the record; the session's own-lease reading does.
        assert live.rec.state == LeaseState.READY
        assert client.state(lease) == LeaseState.TIMEOUT
    finally:
        host.close()


def test_a_failed_status_call_is_no_reading(tmp_path, monkeypatch):
    from multivac_rsi.compute.backend import BackendError
    host, backend, client, lease = _ready(tmp_path)
    try:
        def broken(handle):
            raise BackendError("rjob get timed out")
        monkeypatch.setattr(backend, "status", broken)
        assert client.peek_backend(lease) is None
        assert host.gateway._live[lease].rec.state == LeaseState.READY
    finally:
        host.close()


def test_the_gateway_itself_peeks_too(tmp_path):
    """agent_cpu hands run_detached_session the gateway or its client; both can peek."""
    host, backend, client, lease = _ready(tmp_path)
    try:
        backend.units[host.gateway._live[lease].handle].state = BackendState.GONE
        assert host.gateway.peek_backend(lease) is BackendState.GONE
    finally:
        host.close()
