"""One failed backend call does not destroy a lease whose unit is still there.

Audit 2026-11-23 (二.19): a scheduler query that timed out, or an ssh copy cut
mid-way, made exec/put/get fail the lease and destroy the unit -- with the
login gateway down for half an hour that day. The gateway now asks the unit's
status again with a bounded back-off, sends a download again (it changes
nothing on the unit), never sends an exec or an upload twice, and fails the
lease only when the unit is seen gone or the queries run out.
"""
import time

import pytest

from conftest import make_task
from fakes import FakeGpuBackend
from multivac_rsi.budget import LedgerKind
from multivac_rsi.compute.backend import BackendError, BackendState
from multivac_rsi.compute.lease import LeaseSpec, LeaseState, Role
from multivac_rsi.host import Host


@pytest.fixture
def lease(tmp_path):
    host = Host.create(make_task(strict=False), FakeGpuBackend(), tmp_path / "run")
    host.gateway._transient_retry_first_delay_s = 0.01
    client = host.agent_context().compute
    lid = client.request(LeaseSpec(role=Role.TRAIN, image="registry.example/t@sha256:" + "a" * 64,
                                   gpu=1, timeout_s=600))
    assert client.wait(lid, timeout_s=1) == LeaseState.READY
    yield host, client, lid
    host.close()


def _flaky(monkeypatch, backend, name, failures, error="ssh: connect to host: Connection timed out"):
    original, calls = getattr(backend, name), []

    def flaky(*args, **kwargs):
        calls.append(args)
        if len(calls) <= failures:
            raise BackendError(error)
        return original(*args, **kwargs)
    monkeypatch.setattr(backend, name, flaky)
    return calls


def _notes(host):
    return [e for e in host.ledger.of_kind(LedgerKind.NOTE) if e.note == "lease outlived a backend error"]


def test_an_exec_error_on_a_live_unit_keeps_the_lease_and_is_not_sent_again(lease, monkeypatch):
    host, client, lid = lease
    calls = _flaky(monkeypatch, host.backend, "exec", failures=1)
    with pytest.raises(BackendError, match="Connection timed out"):
        client.exec(lid, ["python", "train.py"], timeout_s=5)
    assert len(calls) == 1  # it may have reached the unit: never sent twice
    assert client.state(lid) == LeaseState.READY
    assert not host.ledger.of_kind(LedgerKind.INFRA_FAILURE)
    note, = _notes(host)
    assert note.data["op"] == "exec" and note.data["outcome"].startswith("kept")
    assert client.exec(lid, ["python", "train.py"], timeout_s=5).exit_code == 0


def test_a_download_cut_mid_way_is_sent_again(lease, monkeypatch):
    host, client, lid = lease
    unit = host.backend.units[host.gateway._live[lid].handle]
    unit.files["/workspace/out.txt"] = b"result"
    calls = _flaky(monkeypatch, host.backend, "copy_out", failures=2)
    ref = client.get(lid, "/workspace/out.txt")
    assert host.artifacts.resolve(ref).read_bytes() == b"result" and len(calls) == 3
    assert client.state(lid) == LeaseState.READY
    assert _notes(host)[0].data["outcome"].startswith("recovered")


def test_an_upload_error_keeps_the_lease_and_is_not_sent_again(lease, monkeypatch):
    host, client, lid = lease
    calls = _flaky(monkeypatch, host.backend, "copy_in", failures=1)
    with pytest.raises(BackendError):
        client.put(lid, host.artifacts.add_text("x", "x.txt"), "/workspace/x.txt")
    assert len(calls) == 1 and client.state(lid) == LeaseState.READY


def test_a_unit_seen_gone_fails_the_lease_at_once(lease, monkeypatch):
    host, client, lid = lease
    _flaky(monkeypatch, host.backend, "exec", failures=1)
    queries = []
    monkeypatch.setattr(host.backend, "status", lambda h: queries.append(h) or BackendState.PREEMPTED)
    with pytest.raises(BackendError):
        client.exec(lid, ["true"], timeout_s=5)
    assert len(queries) == 1 and host.gateway._live[lid].rec.state == LeaseState.FAILED
    assert "last: preempted" in host.gateway._live[lid].failure_reason


def test_status_queries_that_never_answer_fail_the_lease_after_the_configured_attempts(lease, monkeypatch):
    host, client, lid = lease
    host.gateway._transient_retry_attempts = 3
    _flaky(monkeypatch, host.backend, "exec", failures=1)
    queries = []

    def unobservable(h):
        queries.append(h)
        raise BackendError("rjob timed out: get")
    monkeypatch.setattr(host.backend, "status", unobservable)
    with pytest.raises(BackendError):
        client.exec(lid, ["true"], timeout_s=5)
    assert len(queries) == 3 and host.gateway._live[lid].rec.state == LeaseState.FAILED
    assert host.ledger.of_kind(LedgerKind.INFRA_FAILURE)


def test_the_total_time_bounds_the_queries(lease, monkeypatch):
    host, client, lid = lease
    host.gateway._transient_retry_first_delay_s = 0.2
    host.gateway._transient_retry_total_s = 0.25
    _flaky(monkeypatch, host.backend, "exec", failures=1)
    queries = []
    monkeypatch.setattr(host.backend, "status",
                        lambda h: queries.append(time.monotonic()) or (_ for _ in ()).throw(BackendError("x")))
    with pytest.raises(BackendError):
        client.exec(lid, ["true"], timeout_s=5)
    # At once, after 0.2 s, and a last one at 0.25 s -- not the five attempts' 0.2+0.4+0.8+1.6 s.
    assert len(queries) == 3 and queries[-1] - queries[0] < 0.6


def test_a_command_that_exits_nonzero_is_its_own_result_and_not_retried(lease, monkeypatch):
    host, client, lid = lease
    from multivac_rsi.compute.lease import ExecResult
    calls = []
    monkeypatch.setattr(host.backend, "exec", lambda *a, **k: calls.append(a) or ExecResult(3, "", "boom", 0.01))
    assert client.exec(lid, ["false"], timeout_s=5).exit_code == 3 and len(calls) == 1
    assert not _notes(host)


def test_zero_attempts_is_the_old_behaviour(tmp_path, monkeypatch):
    task = make_task(strict=False)
    task.extra["transient_retry_attempts"] = 0
    host = Host.create(task, FakeGpuBackend(), tmp_path / "run")
    try:
        client = host.agent_context().compute
        lid = client.request(LeaseSpec(role=Role.TRAIN, image="registry.example/t@sha256:" + "a" * 64,
                                       gpu=1, timeout_s=600))
        client.wait(lid, timeout_s=1)
        _flaky(monkeypatch, host.backend, "exec", failures=1)
        with pytest.raises(BackendError):
            client.exec(lid, ["true"], timeout_s=5)
        assert host.gateway._live[lid].rec.state == LeaseState.FAILED
    finally:
        host.close()


@pytest.mark.parametrize("value", [-1, 1.5, "3"])
def test_a_bad_attempt_count_is_refused(tmp_path, value):
    task = make_task(strict=False)
    task.extra["transient_retry_attempts"] = value
    with pytest.raises(ValueError, match="transient_retry_attempts"):
        Host.create(task, FakeGpuBackend(), tmp_path / "run")
