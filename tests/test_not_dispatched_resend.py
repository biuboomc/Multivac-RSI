"""An exec or upload the backend marks as never sent is sent again.

FIX-B-2 (audit 二.19, second half): the gateway kept the lease after a backend
error but never sent an exec or an upload twice, because it could not tell
whether the command had reached the unit. On rjob every exec and upload starts
with an ``rjob get``; when that query fails nothing has been sent. The adapter
now raises ``SchedulerUnavailableBeforeDispatch`` (``dispatched = False``)
there, and the gateway sends the call again only while the error carries that
attribute. Unmarked errors keep the conservative behaviour, whatever their text.
"""
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import make_task
from fakes import FakeGpuBackend
from multivac_rsi.budget import LedgerKind
from multivac_rsi.compute.backend import BackendError
from multivac_rsi.compute.backends import rjob_rlaunch
from multivac_rsi.compute.backends.rjob_rlaunch import RjobRlaunchBackend
from multivac_rsi.compute.lease import ExecResult, LeaseSpec, LeaseState, Role
from multivac_rsi.compute.transport import CmdResult
from multivac_rsi.host import Host
from rjob_site import rjob_site
from test_rjob_rlaunch import FakeTransport, _req


class NotSent(BackendError):
    dispatched = False


@pytest.fixture
def lease(tmp_path):
    host = Host.create(make_task(strict=False), FakeGpuBackend(), tmp_path / "run")
    host.gateway._transient_retry_first_delay_s = 0.01
    host.gateway._transient_retry_attempts = 3
    client = host.agent_context().compute
    lid = client.request(LeaseSpec(role=Role.TRAIN, image="registry.example/t@sha256:" + "a" * 64,
                                   gpu=1, timeout_s=600))
    assert client.wait(lid, timeout_s=1) == LeaseState.READY
    yield host, client, lid
    host.close()


def _failing(monkeypatch, backend, name, errors):
    original, calls, pending = getattr(backend, name), [], list(errors)

    def call(*args, **kwargs):
        calls.append(args)
        if pending:
            raise pending.pop(0)
        return original(*args, **kwargs)
    monkeypatch.setattr(backend, name, call)
    return calls


def _outcomes(host):
    return [e.data["outcome"] for e in host.ledger.of_kind(LedgerKind.NOTE)
            if e.note == "lease outlived a backend error"]


def test_an_exec_marked_not_sent_is_sent_again(lease, monkeypatch):
    host, client, lid = lease
    calls = _failing(monkeypatch, host.backend, "exec", [NotSent("rjob timed out: get")])
    assert client.exec(lid, ["python", "train.py"], timeout_s=5).exit_code == 0
    assert len(calls) == 2 and client.state(lid) == LeaseState.READY
    assert _outcomes(host) == ["recovered: sent again"]


def test_an_upload_marked_not_sent_is_sent_again(lease, monkeypatch):
    host, client, lid = lease
    calls = _failing(monkeypatch, host.backend, "copy_in", [NotSent("rjob timed out: get")])
    client.put(lid, host.artifacts.add_text("x", "x.txt"), "/workspace/x.txt")
    unit = host.backend.units[host.gateway._live[lid].handle]
    assert len(calls) == 2 and unit.files["/workspace/x.txt"] == b"x"


def test_an_unmarked_error_is_not_sent_again_whatever_it_says(lease, monkeypatch):
    host, client, lid = lease
    calls = _failing(monkeypatch, host.backend, "exec", [BackendError("not dispatched; dispatched=False")])
    with pytest.raises(BackendError, match="not dispatched"):
        client.exec(lid, ["true"], timeout_s=5)
    assert len(calls) == 1 and client.state(lid) == LeaseState.READY


def test_a_resend_that_fails_unmarked_is_not_sent_a_third_time(lease, monkeypatch):
    host, client, lid = lease
    calls = _failing(monkeypatch, host.backend, "exec",
                     [NotSent("rjob timed out: get"), BackendError("ssh: connection reset")])
    with pytest.raises(BackendError, match="connection reset"):
        client.exec(lid, ["true"], timeout_s=5)
    assert len(calls) == 2 and client.state(lid) == LeaseState.READY
    assert _outcomes(host) == ["kept: the call was not sent again"]


def test_a_live_unit_whose_resends_all_fail_keeps_its_lease(lease, monkeypatch):
    host, client, lid = lease
    calls = _failing(monkeypatch, host.backend, "exec", [NotSent("rjob timed out: get")] * 10)
    with pytest.raises(NotSent):
        client.exec(lid, ["true"], timeout_s=5)
    assert len(calls) == 4  # the first call and one resend per status query
    assert client.state(lid) == LeaseState.READY
    assert not host.ledger.of_kind(LedgerKind.INFRA_FAILURE)
    assert _outcomes(host) == ["kept: sent again, every attempt failed"]


# ------------------------------------------------------------------ the adapter

class SchedulerDown(FakeTransport):
    down = False

    def run(self, argv, timeout_s=120, env=None, cwd=None):
        if self.down and len(argv) > 1 and argv[1] == "get":
            self.calls.append(list(argv))
            return CmdResult(1, "", "gateway: 502 Bad Gateway", 0.01)
        return super().run(argv, timeout_s=timeout_s, env=env, cwd=cwd)


@pytest.fixture
def rjob(tmp_path):
    identity = tmp_path / "id_ed25519"
    identity.write_text("fake-key\n", encoding="utf-8")
    (tmp_path / "rsi").mkdir()
    transport = SchedulerDown()
    adapter = RjobRlaunchBackend(**rjob_site(transport=transport, identity_file=identity,
                                             ready_timeout_s=5, poll_interval_s=0.05,
                                             rsi_host_root=tmp_path / "rsi"))
    sent = []
    probe = SimpleNamespace(code=0)
    adapter._channel_for = lambda _job: SimpleNamespace(
        run=lambda argv, *a, **k: sent.append(argv) or ExecResult(probe.code, "", "", 0), close=lambda: None)
    return adapter, transport, sent, probe


def test_a_failed_scheduler_query_before_exec_is_marked_not_sent(rjob):
    adapter, transport, sent, _ = rjob
    handle = adapter.provision(_req())
    transport.down = True
    with pytest.raises(rjob_rlaunch.SchedulerUnavailableBeforeDispatch) as caught:
        adapter.exec(handle, ["python", "train.py"], {}, 60)
    assert caught.value.dispatched is False and isinstance(caught.value, BackendError)
    assert "502" in str(caught.value) and sent == []


def test_a_failed_scheduler_query_before_upload_is_marked_not_sent(rjob, tmp_path):
    adapter, transport, sent, _ = rjob
    handle = adapter.provision(_req())
    source = tmp_path / "x.txt"
    source.write_text("x", encoding="utf-8")
    transport.down = True
    with pytest.raises(rjob_rlaunch.SchedulerUnavailableBeforeDispatch):
        adapter.copy_in(handle, str(source), "/workspace/x.txt")
    assert sent == []


def test_a_refusal_after_the_query_is_not_marked(rjob):
    adapter, _, _, probe = rjob
    handle = adapter.provision(_req())
    probe.code = 1  # the credential-boundary probe refuses
    with pytest.raises(BackendError, match="credential boundary") as caught:
        adapter.exec(handle, ["true"], {}, 60)
    assert getattr(caught.value, "dispatched", None) is None
