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
from rsiplat.budget import LedgerKind
from rsiplat.compute.gateway import DEFAULT_PROVISIONING_TIMEOUT_S
from rsiplat.compute.lease import LeaseSpec, LeaseState, Role
from rsiplat.host import Host


def spec():
    return LeaseSpec(role=Role.TRAIN, image='registry.example/test@sha256:' + 'a' * 64, gpu=1, timeout_s=60)


def open_host(tmp_path, *, provisioning_timeout_s=None, queue_polls=10 ** 9):
    """A host whose backend never reports RUNNING, so a lease stays PROVISIONING."""
    extra = {} if provisioning_timeout_s is None else {'provisioning_timeout_s': provisioning_timeout_s}
    return Host.create(make_task(strict=False, extra=extra),
                       FakeGpuBackend(queue_polls=queue_polls), tmp_path / 'run')


def test_a_lease_that_never_becomes_ready_is_failed(tmp_path):
    host = open_host(tmp_path, provisioning_timeout_s=0.05)
    try:
        client = host.agent_context().compute
        lease = client.request(spec())
        assert host.gateway._live[lease].rec.state == LeaseState.PROVISIONING
        assert host.gateway._live[lease].provisioning_deadline is not None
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
    host = open_host(tmp_path, provisioning_timeout_s=0.05)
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
    host = open_host(tmp_path, provisioning_timeout_s=0)
    try:
        client = host.agent_context().compute
        lease = client.request(spec())
        assert host.gateway._live[lease].provisioning_deadline is None
        time.sleep(0.1)
        assert client.state(lease) == LeaseState.PROVISIONING
        assert host.ledger.of_kind(LedgerKind.INFRA_FAILURE) == []
    finally:
        host.close()


def test_a_lease_that_becomes_ready_is_not_subject_to_it(tmp_path):
    """queue_polls=2: request observes PENDING, the next observation is RUNNING."""
    host = open_host(tmp_path, provisioning_timeout_s=1.0, queue_polls=2)
    try:
        client = host.agent_context().compute
        lease = client.request(spec())
        assert client.state(lease) == LeaseState.READY
        assert host.gateway._live[lease].provisioning_deadline is None
        time.sleep(1.2)  # well past what the provisioning deadline would have been
        assert client.exec(lease, ['python', 'train.py'], timeout_s=5).exit_code == 0
        assert host.ledger.of_kind(LedgerKind.INFRA_FAILURE) == []
    finally:
        host.close()


def test_the_task_package_may_state_the_deadline(tmp_path):
    host = open_host(tmp_path, provisioning_timeout_s=1234)
    try:
        assert host.gateway._provisioning_timeout_s == 1234.0
    finally:
        host.close()


def test_the_default_applies_when_nothing_states_it(tmp_path):
    host = open_host(tmp_path)
    try:
        assert host.gateway._provisioning_timeout_s == DEFAULT_PROVISIONING_TIMEOUT_S
    finally:
        host.close()


def test_a_value_that_is_not_seconds_is_refused(tmp_path):
    with pytest.raises(ValueError, match='number of seconds'):
        open_host(tmp_path, provisioning_timeout_s='soon')
