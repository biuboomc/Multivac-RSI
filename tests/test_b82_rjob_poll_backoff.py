"""Batch 82: adaptive lease status polling, deadline clamping, and single-flight coalescing."""
from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import make_task
from fakes import FakeGpuBackend
from multivac_rsi.compute import gateway as gateway_module
from multivac_rsi.compute import readiness as readiness_module
from multivac_rsi.compute.backend import (
    BackendError,
    BackendObservationError,
    BackendState,
    Capabilities,
    Handle,
)
from multivac_rsi.compute.lease import ExecResult, LeaseSpec, LeaseState, PlacementTimeout, Role
from multivac_rsi.compute.readiness import ResourceReadinessError, wait_compute_ready
from multivac_rsi.host import Host
from multivac_rsi_runtime_rjob.rjob_gpu_render import RjobGpuRenderBackend
from multivac_rsi_runtime_rjob.rjob_rlaunch import RjobRlaunchBackend, _Job
from rjob_site import rjob_site
from test_rjob_rlaunch import CmdResult, FakeTransport, _req

IMAGE = "registry.example/test@sha256:" + "a" * 64


class _Clock:
    """Fake monotonic clock + sleep recorder for gateway / readiness tests."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    def __getattr__(self, name: str):
        return getattr(time, name)


def test_capabilities_poll_bounds_defaults_and_validation():
    default_caps = Capabilities(name="default")
    assert default_caps.status_poll_min_s == 0.05
    assert default_caps.status_poll_max_s == 0.05

    adaptive_caps = Capabilities(name="remote", status_poll_min_s=2.0, status_poll_max_s=30.0)
    assert adaptive_caps.status_poll_min_s == 2.0
    assert adaptive_caps.status_poll_max_s == 30.0

    for bad in (0, 0.0, -1.0, float("nan"), float("inf"), float("-inf"), True, "2"):
        with pytest.raises(ValueError):
            Capabilities(name="bad", status_poll_min_s=bad)
        with pytest.raises(ValueError):
            Capabilities(name="bad", status_poll_max_s=bad)

    with pytest.raises(ValueError, match=">="):
        Capabilities(name="bad", status_poll_min_s=5.0, status_poll_max_s=2.0)


def test_rjob_rlaunch_capabilities_and_poll_max_validation():
    backend = RjobRlaunchBackend(**rjob_site(transport=FakeTransport()))
    caps = backend.capabilities()
    assert caps.status_poll_min_s == 2.0
    assert caps.status_poll_max_s == 30.0

    custom = RjobRlaunchBackend(**rjob_site(transport=FakeTransport(), poll_interval_s=3.0, poll_max_interval_s=45.0))
    ccaps = custom.capabilities()
    assert ccaps.status_poll_min_s == 3.0
    assert ccaps.status_poll_max_s == 45.0

    for bad in (0, 0.0, -2.0, float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError):
            RjobRlaunchBackend(**rjob_site(transport=FakeTransport(), poll_max_interval_s=bad))
        with pytest.raises(ValueError):
            RjobRlaunchBackend(**rjob_site(transport=FakeTransport(), poll_interval_s=bad))


def test_gateway_wait_local_backend_stays_flat_50ms(tmp_path, monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(gateway_module, "time", clock)
    backend = FakeGpuBackend(queue_polls=4)
    host = Host.create(make_task(strict=False), backend, tmp_path / "run")
    try:
        client = host.agent_context().compute
        lease = client.request(LeaseSpec(role=Role.TRAIN, image=IMAGE, gpu=1, timeout_s=60))
        client.wait(lease, timeout_s=5.0)
        assert clock.sleeps
        assert all(s == pytest.approx(0.05, abs=1e-9) for s in clock.sleeps)
    finally:
        host.close()


def test_gateway_wait_adaptive_ramp_persists_across_wait_calls_and_fast_tracks_starting(tmp_path, monkeypatch):
    clock = _Clock(start=1000.0)
    monkeypatch.setattr(gateway_module, "time", clock)

    class _RemoteStubBackend(FakeGpuBackend):
        def __init__(self) -> None:
            super().__init__(queue_polls=1000)
            self.forced_state = BackendState.PENDING

        def capabilities(self) -> Capabilities:
            base = super().capabilities()
            return Capabilities(
                name=base.name,
                max_gpu_per_lease=base.max_gpu_per_lease,
                gpu_types=base.gpu_types,
                network_modes=base.network_modes,
                read_only_mounts=base.read_only_mounts,
                read_write_mounts=base.read_write_mounts,
                env_injection=base.env_injection,
                sessions=base.sessions,
                exclusive=base.exclusive,
                may_queue=base.may_queue,
                may_preempt=base.may_preempt,
                status_poll_min_s=2.0,
                status_poll_max_s=30.0,
            )

        def status(self, h: Handle) -> BackendState:
            return self.forced_state

    backend = _RemoteStubBackend()
    task = make_task(strict=False, extra={"placement_timeout_s": 5000.0})
    host = Host.create(task, backend, tmp_path / "run")
    try:
        client = host.host_compute()
        lease = client.request(LeaseSpec(role=Role.TRAIN, image=IMAGE, gpu=1, timeout_s=600))
        live = host.gateway._live_of(lease)

        # Age < 30s -> ~2.0s (clamped [2.0, 2.2])
        d0 = host.gateway._adaptive_poll_delay_s(
            live, now=1005.0, deadline=2000.0, observed=BackendState.PENDING, explicit_poll_s=None
        )
        assert 2.0 <= d0 <= 2.2

        # Age 30..180s -> ~5.0s
        d1 = host.gateway._adaptive_poll_delay_s(
            live, now=1060.0, deadline=2000.0, observed=BackendState.PENDING, explicit_poll_s=None
        )
        assert 4.5 <= d1 <= 5.5

        # Age 180..600s -> ~15.0s
        d2 = host.gateway._adaptive_poll_delay_s(
            live, now=1300.0, deadline=2000.0, observed=BackendState.PENDING, explicit_poll_s=None
        )
        assert 13.5 <= d2 <= 16.5

        # Age >= 600s -> ~30.0s (even across repeated wait() slices!)
        d3 = host.gateway._adaptive_poll_delay_s(
            live, now=1700.0, deadline=2000.0, observed=BackendState.PENDING, explicit_poll_s=None
        )
        assert 27.0 <= d3 <= 30.0

        # Starting fast-tracks back to <= 5.0s even when lease age >= 600s
        d_start = host.gateway._adaptive_poll_delay_s(
            live, now=1700.0, deadline=2000.0, observed=BackendState.STARTING, explicit_poll_s=None
        )
        assert 4.5 <= d_start <= 5.0

        # Explicit poll_s is honored verbatim
        d_explicit = host.gateway._adaptive_poll_delay_s(
            live, now=1700.0, deadline=2000.0, observed=BackendState.PENDING, explicit_poll_s=0.01
        )
        assert d_explicit == pytest.approx(0.01, abs=1e-9)

        # Repeated wait() calls (like wait_compute_ready slices) do NOT reset backoff
        clock.now = 1700.0
        with pytest.raises(TimeoutError):
            host.gateway.wait(lease, timeout_s=35.0)
        assert any(s >= 27.0 for s in clock.sleeps)

        # Deadline and PlacementTimeout bounds strictly clamp delay (zero overshoot)
        clock.now = 1000.0
        live.created_monotonic = 1000.0
        live.phase = BackendState.PENDING.value
        live.phase_at = 1000.0
        live.phase_seconds.clear()
        with pytest.raises(TimeoutError):
            host.gateway.wait(lease, timeout_s=0.75)
        assert clock.now == pytest.approx(1000.75, abs=1e-6)
    finally:
        host.close()


def test_gateway_wait_clamps_to_placement_timeout_without_overshoot(tmp_path, monkeypatch):
    clock = _Clock(start=1000.0)
    monkeypatch.setattr(gateway_module, "time", clock)

    class _PendingRemote(FakeGpuBackend):
        def capabilities(self) -> Capabilities:
            base = super().capabilities()
            return Capabilities(
                name=base.name,
                max_gpu_per_lease=base.max_gpu_per_lease,
                gpu_types=base.gpu_types,
                network_modes=base.network_modes,
                env_injection=base.env_injection,
                sessions=base.sessions,
                exclusive=base.exclusive,
                may_queue=True,
                may_preempt=True,
                status_poll_min_s=2.0,
                status_poll_max_s=30.0,
            )

        def status(self, h: Handle) -> BackendState:
            return BackendState.PENDING

    host = Host.create(
        make_task(strict=False, extra={"placement_timeout_s": 1.0}),
        _PendingRemote(queue_polls=100),
        tmp_path / "run",
    )
    try:
        client = host.host_compute()
        lease = client.request(LeaseSpec(role=Role.DEPLOY, image=IMAGE, gpu=1, timeout_s=600, label="svc"))
        with pytest.raises(PlacementTimeout) as caught:
            client.wait(lease, timeout_s=60.0)
        assert caught.value.placement_timeout["waited_s"] == pytest.approx(1.0, abs=0.01)
    finally:
        host.close()


def test_rjob_single_flight_refresh_coalescing_and_fail_closed(tmp_path):
    class _CountingTransport(FakeTransport):
        def __init__(self) -> None:
            super().__init__()
            self.get_entered = threading.Event()
            self.release_get = threading.Event()
            self.get_calls = 0
            self.fail_get = False
            self._count_lock = threading.Lock()

        def run(self, argv, timeout_s=120, env=None, cwd=None):
            cmd = argv[1] if len(argv) > 1 else ""
            if cmd == "get":
                with self._count_lock:
                    self.get_calls += 1
                self.get_entered.set()
                assert self.release_get.wait(timeout=5.0)
                if self.fail_get:
                    return CmdResult(1, "", "scheduler unreachable", 0.01)
                return super().run(argv, timeout_s=timeout_s, env=env, cwd=cwd)
            return super().run(argv, timeout_s=timeout_s, env=env, cwd=cwd)

    transport = _CountingTransport()
    backend = RjobRlaunchBackend(**rjob_site(transport=transport, rsi_host_root=tmp_path))
    job = _Job("job-coalesce", "lease-1", time.monotonic(), IMAGE, 1, namespace="ns")
    job.state = BackendState.RUNNING
    backend._jobs[job.job_name] = job

    results: list[BackendState] = []
    errors: list[BaseException] = []
    lock = threading.Lock()
    barrier = threading.Barrier(4)

    def worker():
        barrier.wait(timeout=5.0)
        try:
            st = backend.status(Handle(job.job_name))
            with lock:
                results.append(st)
        except BaseException as exc:
            with lock:
                errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    assert transport.get_entered.wait(timeout=5.0)
    # Give other 3 callers a moment to park on inflight.done.wait()
    time.sleep(0.05)
    transport.release_get.set()
    for t in threads:
        t.join(timeout=5.0)

    assert transport.get_calls == 1
    assert errors == []
    assert results == [BackendState.RUNNING] * 4
    assert job.last_status_monotonic > 0.0

    # Fail-closed check: leader failure raises BackendObservationError on ALL 4 callers, never cached RUNNING
    transport.get_calls = 0
    transport.fail_get = True
    transport.get_entered.clear()
    transport.release_get.clear()
    results.clear()
    errors.clear()
    barrier2 = threading.Barrier(4)

    def fail_worker():
        barrier2.wait(timeout=5.0)
        try:
            st = backend.status(Handle(job.job_name))
            with lock:
                results.append(st)
        except BaseException as exc:
            with lock:
                errors.append(exc)

    threads2 = [threading.Thread(target=fail_worker) for _ in range(4)]
    for t in threads2:
        t.start()
    assert transport.get_entered.wait(timeout=5.0)
    time.sleep(0.05)
    transport.release_get.set()
    for t in threads2:
        t.join(timeout=5.0)

    assert transport.get_calls == 1
    assert results == []
    assert len(errors) == 4
    assert all(isinstance(err, BackendObservationError) for err in errors)


def test_rjob_gpu_render_skips_preboot_duplicate_polls_and_exits_on_terminal(tmp_path):
    ident = tmp_path / "id_ed25519"
    ident.write_text("fake\n", encoding="utf-8")
    root = tmp_path / "rsi"
    root.mkdir()
    backend = RjobGpuRenderBackend(
        **rjob_site(transport=FakeTransport(), identity_file=ident, rsi_host_root=root),
        power_sample_s=60.0,
    )

    # 1. Pre-boot fresh last_status_monotonic -> skips status() completely
    job1 = _Job("gpu-job-1", "lease-g1", time.monotonic(), IMAGE, 1, placeholder_s=60)
    job1.ran = False
    job1.state = BackendState.PENDING
    job1.last_status_monotonic = time.monotonic()
    backend._jobs[job1.job_name] = job1

    status_calls: list[Handle] = []
    stop = threading.Event()
    backend._power_sample_s = 0.02

    def unexpected_status(h: Handle) -> BackendState:
        status_calls.append(h)
        return BackendState.PENDING

    backend.status = unexpected_status

    def stop_soon():
        time.sleep(0.05)
        job1.state = BackendState.EXITED

    t = threading.Thread(target=stop_soon)
    t.start()
    backend._sample_until_released(Handle(job1.job_name), stop)
    t.join(timeout=5.0)
    assert status_calls == []

    # 2. Terminal before RUNNING (EXITED / GONE / PREEMPTED) or destroy() exits cleanly with 0 status() calls
    for term in (BackendState.EXITED, BackendState.GONE, BackendState.PREEMPTED):
        job_t = _Job(f"gpu-term-{term.value}", "lease-gt", time.monotonic(), IMAGE, 1, placeholder_s=60)
        job_t.ran = False
        job_t.state = term
        backend._jobs[job_t.job_name] = job_t
        backend._sample_until_released(Handle(job_t.job_name), threading.Event())
    assert status_calls == []

    # 3. Standalone usage with stale/zero last_status_monotonic still transitions to RUNNING and samples
    job2 = _Job("gpu-job-2", "lease-g2", time.monotonic(), IMAGE, 1, placeholder_s=60)
    job2.ran = False
    job2.state = BackendState.PENDING
    job2.last_status_monotonic = 0.0
    backend._jobs[job2.job_name] = job2

    stop2 = threading.Event()
    calls2: list[Handle] = []

    def running_status(h: Handle) -> BackendState:
        calls2.append(h)
        job2.ran = True
        job2.state = BackendState.RUNNING
        return BackendState.RUNNING

    backend.status = running_status
    backend.run_trusted = lambda h, argv, timeout_s, **k: (
        stop2.set() or ExecResult(0, "0, 120.0, 10, 1024\n", "", 0.01)
    )
    backend._sample_until_released(Handle(job2.job_name), stop2)
    assert len(calls2) == 1
    assert len(backend.gpu_samples(Handle(job2.job_name))) == 1


def test_wait_compute_ready_backoff_on_observation_error_and_120s_slice(monkeypatch):
    clock = _Clock(start=2000.0)
    monkeypatch.setattr(readiness_module, "time", clock)

    slices: list[float] = []

    class _FakeCompute:
        def __init__(self) -> None:
            self.calls = 0

        def wait(self, handle, until, timeout_s):
            assert until == "READY"
            slices.append(timeout_s)
            self.calls += 1
            if self.calls == 1:
                raise BackendObservationError("transient outage")
            if self.calls == 2:
                clock.now += timeout_s
                raise TimeoutError("slice elapsed")
            return "READY"

    res = wait_compute_ready(_FakeCompute(), "lease-1", 300.0)
    assert res == "READY"
    assert slices[0] == 120
    assert clock.sleeps[0] == pytest.approx(2.0, abs=1e-9)
    assert clock.sleeps[1] == pytest.approx(0.05, abs=1e-9)

    # Exceeded deadline raises ResourceReadinessError
    clock2 = _Clock(start=3000.0)
    monkeypatch.setattr(readiness_module, "time", clock2)

    class _AlwaysFailing:
        def wait(self, handle, until, timeout_s):
            raise BackendObservationError("down")

    with pytest.raises(ResourceReadinessError):
        wait_compute_ready(_AlwaysFailing(), "lease-2", 3.0)
def test_rjob_wait_running_adaptive_delay_and_clamping(tmp_path):
    backend = RjobRlaunchBackend(
        **rjob_site(transport=FakeTransport(), rsi_host_root=tmp_path),
        poll_interval_s=2.0,
        poll_max_interval_s=30.0,
    )
    job = _Job("job-wait", "lease-w", 1000.0, IMAGE, 1)
    assert backend._wait_running_delay_s(job, BackendState.PENDING, now=1010.0, deadline=2000.0) == 2.0
    assert backend._wait_running_delay_s(job, BackendState.PENDING, now=1050.0, deadline=2000.0) == 5.0
    assert backend._wait_running_delay_s(job, BackendState.PENDING, now=1300.0, deadline=2000.0) == 15.0
    assert backend._wait_running_delay_s(job, BackendState.PENDING, now=1700.0, deadline=2000.0) == 30.0
    assert backend._wait_running_delay_s(job, BackendState.STARTING, now=1700.0, deadline=2000.0) == 2.0
    assert backend._wait_running_delay_s(job, BackendState.PENDING, now=1700.0, deadline=1704.0) == 4.0
def test_gateway_wait_ready_deadline_drain_does_not_spin(tmp_path):
    class _RemoteReadyBackend(FakeGpuBackend):
        def capabilities(self) -> Capabilities:
            base = super().capabilities()
            return Capabilities(
                name=base.name,
                max_gpu_per_lease=base.max_gpu_per_lease,
                gpu_types=base.gpu_types,
                network_modes=base.network_modes,
                env_injection=base.env_injection,
                sessions=base.sessions,
                exclusive=base.exclusive,
                may_queue=True,
                may_preempt=True,
                status_poll_min_s=2.0,
                status_poll_max_s=30.0,
            )

    host = Host.create(make_task(strict=False), _RemoteReadyBackend(queue_polls=0), tmp_path / "run")
    try:
        client = host.host_compute()
        lease = client.request(LeaseSpec(role=Role.DEPLOY, image=IMAGE, gpu=1, timeout_s=60, label="svc"))
        assert client.state(lease) == LeaseState.READY
        live = host.gateway._live_of(lease)
        now = float(live.ready_deadline) + 5.0
        deadline = now + 120.0

        # While a bound service request is still inflight, do NOT collapse to 1us spin
        live.service_inflight["req-1"] = object()
        delay_draining = host.gateway._adaptive_poll_delay_s(
            live, now=now, deadline=deadline, observed=BackendState.RUNNING, explicit_poll_s=None
        )
        assert delay_draining >= 2.0

        # Once service_inflight is empty, clamp tightly to <= 1e-6 so timeout enforces immediately
        live.service_inflight.clear()
        delay_idle = host.gateway._adaptive_poll_delay_s(
            live, now=now, deadline=deadline, observed=BackendState.RUNNING, explicit_poll_s=None
        )
        assert delay_idle <= 1e-5
    finally:
        host.close()
