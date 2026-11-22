"""A lease that never becomes ready is bounded by a deadline of its own.

``ready_deadline`` is armed by the PROVISIONING -> READY transition, so until
this deadline existed a lease that never became ready had no deadline at all.
Measured 2026-11-02 on ctrl-epfl6/tasr26/iea37-20261101b: provisioning_s 50072
(13h54m) each, queued_s ~0, no agent_lease_ready.json, zero lease.exec. Nothing
of ours ended them -- the backend losing the lease did. These are CPU arms, so a
GPU-power watchdog could not have seen them either.
"""
import time

import pytest

from conftest import make_task
from fakes import FakeGpuBackend
from multivac_rsi.budget import LedgerKind
from multivac_rsi.compute.backend import BackendState
from multivac_rsi.compute.gateway import DEFAULT_PROVISIONING_TIMEOUT_S, DEFAULT_QUEUE_TIMEOUT_S
from multivac_rsi.compute.lease import LeaseSpec, LeaseState, Role
from multivac_rsi.host import Host


def spec():
    return LeaseSpec(role=Role.TRAIN, image='registry.example/test@sha256:' + 'a' * 64, gpu=1, timeout_s=60)


def open_host(tmp_path, *, provisioning_timeout_s=None, queue_timeout_s=None,
              queue_polls=10 ** 9, boot_polls=0):
    """A host whose backend never reports RUNNING, so a lease stays PROVISIONING.

    ``queue_polls`` keeps it PENDING and ``boot_polls`` then keeps it STARTING,
    which is the distinction the two deadlines are drawn on.
    """
    extra = {name: value for name, value in (('provisioning_timeout_s', provisioning_timeout_s),
                                             ('queue_timeout_s', queue_timeout_s))
             if value is not None}
    return Host.create(make_task(strict=False, extra=extra),
                       FakeGpuBackend(queue_polls=queue_polls, boot_polls=boot_polls), tmp_path / 'run')


def phase(host, lease, state):
    return host.gateway._phase_spent(host.gateway._live[lease], state.value)


def test_a_lease_that_never_becomes_ready_is_failed(tmp_path):
    """This backend reports PENDING, so what bounds it here is the queue."""
    host = open_host(tmp_path, queue_timeout_s=0.05)
    try:
        client = host.agent_context().compute
        lease = client.request(spec())
        assert host.gateway._live[lease].rec.state == LeaseState.PROVISIONING
        assert host.gateway._live[lease].phase == BackendState.PENDING.value
        time.sleep(0.1)
        with pytest.raises(RuntimeError, match='terminal state'):
            client.wait(lease, timeout_s=2)
        assert host.gateway._live[lease].rec.state == LeaseState.FAILED
        notes = [e.note for e in host.ledger.of_kind(LedgerKind.INFRA_FAILURE)]
        assert any('never became ready' in n and 'train' in n for n in notes), notes
    finally:
        host.close()


def test_a_lease_that_never_became_ready_is_not_billed(tmp_path):
    """Nothing was ever held, so this is an infra failure and not a TIMEOUT."""
    host = open_host(tmp_path, queue_timeout_s=0.05)
    try:
        client = host.agent_context().compute
        lease = client.request(spec())
        time.sleep(0.1)
        with pytest.raises(RuntimeError):
            client.wait(lease, timeout_s=2)
        failures = host.ledger.of_kind(LedgerKind.INFRA_FAILURE)
        assert failures and all(entry.charged is False for entry in failures)
        assert host.gateway._live[lease].rec.state != LeaseState.TIMEOUT
    finally:
        host.close()


def test_zero_disables_the_deadline(tmp_path):
    """The convention compute/ssh_channel.py already uses for its inactivity wall."""
    host = open_host(tmp_path, provisioning_timeout_s=0, queue_timeout_s=0)
    try:
        client = host.agent_context().compute
        lease = client.request(spec())
        assert (host.gateway._provisioning_timeout_s, host.gateway._queue_timeout_s) == (0.0, 0.0)
        time.sleep(0.1)
        assert client.state(lease) == LeaseState.PROVISIONING
        assert host.ledger.of_kind(LedgerKind.INFRA_FAILURE) == []
    finally:
        host.close()


def test_a_lease_that_becomes_ready_is_not_subject_to_it(tmp_path):
    """queue_polls=2: request observes PENDING, the next observation is RUNNING.

    The queue budget is generous on purpose. Only the *provisioning* deadline is
    under test, and a one-second queue budget made this the suite's one
    load-dependent test: on a busy machine the two polls and the host's own
    setup can take longer than a second, the queue deadline fires first, and the
    lease is FAILED before line 1 of the assertion -- which is what happened at
    the 36% mark of the full run on 2026-11-11, and never when the file runs
    alone.
    """
    host = open_host(tmp_path, provisioning_timeout_s=1.0, queue_timeout_s=60.0, queue_polls=2)
    try:
        client = host.agent_context().compute
        lease = client.request(spec())
        assert client.state(lease) == LeaseState.READY
        assert host.gateway._live[lease].phase is None
        time.sleep(1.2)  # well past what the provisioning deadline would have been
        assert client.exec(lease, ['python', 'train.py'], timeout_s=5).exit_code == 0
        assert host.ledger.of_kind(LedgerKind.INFRA_FAILURE) == []
    finally:
        host.close()


def test_the_task_package_may_state_either_deadline(tmp_path):
    host = open_host(tmp_path, provisioning_timeout_s=1234, queue_timeout_s=4321)
    try:
        assert host.gateway._provisioning_timeout_s == 1234.0
        assert host.gateway._queue_timeout_s == 4321.0
    finally:
        host.close()


def test_the_defaults_apply_when_nothing_states_them(tmp_path):
    host = open_host(tmp_path)
    try:
        assert host.gateway._provisioning_timeout_s == DEFAULT_PROVISIONING_TIMEOUT_S
        assert host.gateway._queue_timeout_s == DEFAULT_QUEUE_TIMEOUT_S
        # The queue is now the placement timeout (tests/test_placement_timeout.py):
        # half an hour, because a day let a quota-refused Agent lease sit 16.8 h.
        assert host.gateway._queue_timeout_s == 1800.0
    finally:
        host.close()


@pytest.mark.parametrize('name', ['provisioning_timeout_s', 'queue_timeout_s'])
def test_a_value_that_is_not_seconds_is_refused(tmp_path, name):
    with pytest.raises(ValueError, match='number of seconds'):
        open_host(tmp_path, **{name: 'soon'})


def test_a_slow_queue_does_not_spend_the_deadline_meant_for_the_boot(tmp_path):
    """The failure this split exists for.

    ac001-val-ai4ai-double-20261107c reported provisioning_s 1802.5, held_s
    0.0, infra_failure true -- and nothing about which half it was. Its own
    configuration already said ready_timeout_s 172800, so the caller was
    willing to wait 48 hours; a single bound one layer down ended it in half an
    hour. A lease still in the scheduler's queue must not be charged against
    the time allowed for coming up.
    """
    host = open_host(tmp_path, provisioning_timeout_s=0.05, queue_timeout_s=10)
    try:
        client = host.agent_context().compute
        lease = client.request(spec())
        time.sleep(0.2)
        assert client.state(lease) == LeaseState.PROVISIONING
        assert phase(host, lease, BackendState.PENDING) > 0.05
        assert phase(host, lease, BackendState.STARTING) == 0
        assert host.ledger.of_kind(LedgerKind.INFRA_FAILURE) == []
    finally:
        host.close()


def test_a_pod_that_cannot_come_up_is_failed_on_the_boot_bound(tmp_path):
    """queue_polls=1 then STARTING forever: the queue is over, the boot is not."""
    host = open_host(tmp_path, provisioning_timeout_s=0.05, queue_timeout_s=600,
                     queue_polls=1, boot_polls=10 ** 9)
    try:
        client = host.agent_context().compute
        lease = client.request(spec())
        assert host.gateway._live[lease].phase == BackendState.STARTING.value
        time.sleep(0.1)
        with pytest.raises(RuntimeError, match='terminal state'):
            client.wait(lease, timeout_s=2)
        assert host.gateway._live[lease].rec.state == LeaseState.FAILED
        notes = [e.note for e in host.ledger.of_kind(LedgerKind.INFRA_FAILURE)]
        assert any('coming up' in n and 'never became ready' in n for n in notes), notes
    finally:
        host.close()


def test_the_ledger_says_how_long_each_phase_took(tmp_path):
    """So a finished run says whether it waited for a machine or failed to boot.

    A note rather than a receipt field: a settlement entry is pinned to exactly
    {queued_s, provisioning_s, usage}, and a receipt rebuilt from the ledger on
    a resume would bring a field the ledger cannot carry back as 0.
    """
    host = open_host(tmp_path, queue_polls=2, boot_polls=2)
    try:
        client = host.agent_context().compute
        lease = client.request(spec())
        while client.state(lease) != LeaseState.READY:
            pass
        receipt = client.release(lease)
        phases = [e.data for e in host.ledger
                  if e.ref == str(lease) and e.note == 'lease provisioning phases']
        assert len(phases) == 1, phases
        assert phases[0]['scheduler_queue_s'] > 0
        assert phases[0]['boot_s'] > 0
        # Their sum is what provisioning_s measured as one number.
        assert phases[0]['scheduler_queue_s'] + phases[0]['boot_s'] <= receipt.provisioning_s + 0.05
        # And the note is not a settlement, so nothing that reads settlements sees it.
        assert all(e.charged is False for e in host.ledger if e.note == 'lease provisioning phases')
    finally:
        host.close()
