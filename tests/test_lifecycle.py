"""Lease lifecycle through ComputeClient: local backend (real subprocesses) and
fake GPU backend (queueing, preemption, idle release, timeouts)."""

import time

import pytest

from multivac_rsi.budget import LedgerKind
from multivac_rsi.compute import gateway as gateway_module
from multivac_rsi.compute import lease as lease_module
from multivac_rsi.compute.lease import LeaseSpec, LeaseState, Role
from multivac_rsi.host import Host

from fakes import FakeGpuBackend
from conftest import make_task


def test_local_roundtrip_put_exec_get_release(host: Host):
    ctx = host.agent_context()
    data = ctx.artifacts.add_text("hello\nworld\n", "in.txt")
    spec = LeaseSpec(role=Role.ENV, image=ctx.task.default_image, timeout_s=60)
    lid = ctx.compute.request(spec)
    assert ctx.compute.wait(lid) == LeaseState.READY
    ctx.compute.put(lid, data, "/job/in.txt")
    res = ctx.compute.exec(lid, ["python", "-c",
                                 "import pathlib;t=pathlib.Path('job/in.txt').read_text();"
                                 "pathlib.Path('job/out.txt').write_text(t.upper());print(len(t))"], timeout_s=30)
    assert res.ok and res.stdout.strip() == "12"
    out = ctx.compute.get(lid, "/job/out.txt")
    assert ctx.artifacts.read_text(out) == "HELLO\nWORLD\n"
    with pytest.raises(FileNotFoundError):
        ctx.compute.get(lid, "/job/missing.txt")
    assert ctx.compute.state(lid) == LeaseState.READY  # agent's missing file is not an infra failure
    logs = list(ctx.compute.logs(lid))
    assert any("python" in l for l in logs)
    r = ctx.compute.release(lid)
    assert r.final_state == LeaseState.RELEASED and r.held_s > 0 and not r.infra_failure
    assert ctx.compute.state(lid) == LeaseState.RELEASED
    rem = ctx.budget.remaining()
    assert rem.leases == host.task.budget.lease_count - 1
    assert host.ledger.of_kind(LedgerKind.LEASE)[0].charged


def test_local_exec_timeout_marks_timed_out(host: Host):
    ctx = host.agent_context()
    with ctx.compute.lease(LeaseSpec(role=Role.ENV, image="x", timeout_s=60)) as lid:
        res = ctx.compute.exec(lid, ["python", "-c", "import time;time.sleep(5)"], timeout_s=1)
        assert res.timed_out and not res.ok


class _HandClock:
    """``time`` as the gateway and the lease record see it, with a monotonic clock moved by hand.

    A lease's deadline is the moment it turned READY plus ``timeout_s``, read
    from ``time.monotonic``. On the local backend ``request`` itself turns the
    lease READY, so with the real clock a one-second lease had to be looked at
    again within one second of ``request`` returning, or it was TIMEOUT before
    anyone saw it READY -- which a busy host does not promise. Here time moves
    only when the test says so; everything else on ``time`` is the real thing.

    Under this clock only a receipt's ``held_s`` (and the ledger's ``wall_s``)
    means anything; do not assert the rest. Every state before READY is
    stamped at the same instant, and ``durations()`` looks for a strictly
    later stamp, so ``queued_s`` and ``provisioning_s`` each fall back to the
    whole held time (1.2 here, for a lease that never queued). The backend's
    own usage (``usage.wall_s``) comes from its own clock, and the record's
    ``created_at`` from a ``default_factory`` bound to the real
    ``time.monotonic`` when the class was defined -- neither moves with this.
    """

    def __init__(self):
        self.now = time.monotonic()

    def monotonic(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds

    def __getattr__(self, name):
        return getattr(time, name)


def test_lease_wallclock_timeout_is_billed(host: Host, monkeypatch):
    clock = _HandClock()
    for module in (gateway_module, lease_module):
        monkeypatch.setattr(module, "time", clock)
    ctx = host.agent_context()
    lid = ctx.compute.request(LeaseSpec(role=Role.ENV, image="x", timeout_s=1))
    # READY before its deadline, however long this host took to get here.
    # ``state`` and not ``wait``: on a clock that does not move, a wait that
    # never saw READY would never reach its own deadline either.
    assert ctx.compute.state(lid) == LeaseState.READY
    # Short of the deadline nothing is closed or billed.
    clock.advance(0.9)
    assert host.gateway.sweep() == []
    assert ctx.compute.state(lid) == LeaseState.READY
    assert not host.ledger.of_kind(LedgerKind.LEASE)
    # Past it, the sweep times the lease out and bills the time it was held.
    clock.advance(0.3)
    assert host.gateway.sweep() == [lid]
    assert ctx.compute.state(lid) == LeaseState.TIMEOUT
    entry, = host.ledger.of_kind(LedgerKind.LEASE)
    assert entry.charged and "TIMEOUT" in entry.note
    assert entry.wall_s == pytest.approx(1.2)
    with pytest.raises(RuntimeError):
        ctx.compute.exec(lid, ["echo"], timeout_s=1)


def test_local_session_runs_in_same_unit(host: Host):
    ctx = host.agent_context()
    lid = ctx.compute.request(LeaseSpec(role=Role.WORKER, image="x", timeout_s=60))
    with ctx.compute.session(lid) as sh:
        assert sh.run(["python", "-c", "open('marker','w').write('1')"]).ok
        assert sh.run(["python", "-c", "print(open('marker').read())"]).stdout.strip() == "1"
        assert sh.command_count == 2
    ctx.compute.release(lid)


# ---------------------------------------------------------------- fake GPU backend
def _gpu_host(tmp_path, backend, **task_kw):
    task = make_task(strict=True, **task_kw)
    return Host.create(task, backend, tmp_path / "r", secrets={"AGENT_LLM_KEY": "k", "JUDGE_LLM_KEY": "j"})


def test_queue_time_not_billed(tmp_path):
    be = FakeGpuBackend(queue_polls=3)
    h = _gpu_host(tmp_path, be)
    ctx = h.agent_context()
    lid = ctx.compute.request(LeaseSpec(role=Role.TRAIN, image="x", timeout_s=60, gpu=1))
    assert ctx.compute.state(lid) == LeaseState.PROVISIONING
    time.sleep(0.05)
    assert ctx.compute.wait(lid, timeout_s=5) == LeaseState.READY
    r = ctx.compute.release(lid)
    assert r.provisioning_s > 0
    entry = h.ledger.of_kind(LedgerKind.LEASE)[-1]
    assert entry.gpu_s == pytest.approx(r.held_s * 1)
    assert entry.gpu_s < r.provisioning_s + r.held_s
    h.close()


def test_release_before_ready_bills_nothing(tmp_path):
    be = FakeGpuBackend(queue_polls=10_000)
    h = _gpu_host(tmp_path, be)
    ctx = h.agent_context()
    lid = ctx.compute.request(LeaseSpec(role=Role.TRAIN, image="x", timeout_s=60, gpu=1))
    r = ctx.compute.release(lid)
    assert r.final_state == LeaseState.KILLED and r.held_s == 0
    h.close()


def test_preemption_is_infra_failure_not_charged(tmp_path):
    be = FakeGpuBackend()
    h = _gpu_host(tmp_path, be)
    ctx = h.agent_context()
    lid = ctx.compute.request(LeaseSpec(role=Role.TRAIN, image="x", timeout_s=60, gpu=1))
    handle = next(iter(be.units))
    be.preempt(handle)
    with pytest.raises(RuntimeError, match="terminal state FAILED"):
        ctx.compute.wait(lid, timeout_s=1)
    assert ctx.compute.state(lid) == LeaseState.FAILED
    entries = h.ledger.of_kind(LedgerKind.INFRA_FAILURE)
    assert entries and all(not e.charged for e in entries)
    assert ctx.budget.remaining().gpu_s == h.task.budget.gpu_s  # nothing deducted
    h.close()


def test_provision_error_is_infra_failure(tmp_path):
    from multivac_rsi.compute.backend import BackendError
    be = FakeGpuBackend()
    be.fail_next_provision = True
    h = _gpu_host(tmp_path, be)
    ctx = h.agent_context()
    lid = ctx.compute.request(LeaseSpec(role=Role.TRAIN, image="x", timeout_s=60, gpu=1))
    assert ctx.compute.state(lid) == LeaseState.FAILED
    assert h.ledger.of_kind(LedgerKind.INFRA_FAILURE)
    h.close()


def test_idle_worker_auto_release(tmp_path):
    be = FakeGpuBackend()
    h = _gpu_host(tmp_path, be)
    ctx = h.agent_context()
    lid = ctx.compute.request(LeaseSpec(role=Role.WORKER, image="x", timeout_s=3600, gpu=1))
    handle = next(iter(be.units))
    be.set_gpu_idle(handle, 100.0)
    assert h.gateway.sweep() == []          # 100 s < 900 s policy
    be.set_gpu_idle(handle, 5000.0)
    assert h.gateway.sweep() == [lid]
    assert ctx.compute.state(lid) == LeaseState.KILLED
    entry = h.ledger.of_kind(LedgerKind.LEASE)[-1]
    assert entry.charged                     # held time is billed even though the agent was idle
    h.close()


def test_agent_view_hides_hidden_spec(tmp_path):
    h = _gpu_host(tmp_path, FakeGpuBackend())
    view = h.agent_context().task
    d = vars(view)
    assert "hidden" not in d and "roles" not in d
    assert Role.HEVAL not in view.requestable_roles
    h.close()
