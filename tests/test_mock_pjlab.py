"""Unit tests for MockRjobBackend and MockOpenSandboxBackend."""

from __future__ import annotations

from pathlib import Path

import pytest

from rsiplat.compute.backend import (
    BackendError,
    BackendState,
    Mount,
    NetworkMode,
    Policy,
    ResolvedLease,
)
from rsiplat.compute.backends import available, get_backend
from rsiplat.compute.backends.mock_pjlab import MockOpenSandboxBackend, MockRjobBackend
from rsiplat.compute.backends.stubs import HarborSandboxBackend, RjobRlaunchBackend
from rsiplat.compute.lease import LeaseId, LeaseSpec, Requester, Role, new_lease_id
from rsiplat.plan_compile import (
    ExecutionMedium,
    LogicalCycleIntent,
    MediumUnsupportedError,
    compile_cycle_plan,
)


def _req(
    *,
    network: NetworkMode = NetworkMode.OPEN,
    mounts: tuple[Mount, ...] = (),
    allow_session: bool = False,
    image: str = "test-image",
    lease_id: str | None = None,
) -> ResolvedLease:
    lid = LeaseId(lease_id) if lease_id else new_lease_id()
    return ResolvedLease(
        id=lid,
        spec=LeaseSpec(role=Role.ENV, image=image, timeout_s=60, gpu=0),
        requester=Requester.HOST,
        task_id="t",
        run_id="r",
        policy=Policy(
            network=network,
            env={"RSIPLAT_TEST": "1"},
            mounts=mounts,
            allow_session=allow_session,
        ),
    )


def _wait_running(backend, h) -> None:
    for _ in range(50):
        if backend.status(h) == BackendState.RUNNING:
            return
    assert backend.status(h) == BackendState.RUNNING


# ---- registry ----------------------------------------------------------------


def test_registry_keys():
    names = available()
    assert "mock-rjob" in names and "mock-sandbox" in names
    assert "rjob" in names and "harbor" in names
    r = get_backend("mock-rjob", root="/tmp/rsi-mock-rjob-reg")
    s = get_backend("mock-sandbox", root="/tmp/rsi-mock-sbx-reg")
    assert r.capabilities().name == "mock-rjob"
    assert s.capabilities().name == "mock-sandbox"
    assert isinstance(r, MockRjobBackend)
    assert isinstance(s, MockOpenSandboxBackend)


# ---- MockRjobBackend ---------------------------------------------------------


def test_rjob_supports_lifecycle(tmp_path: Path):
    b = MockRjobBackend(tmp_path / "rjob")
    assert b.supports("lifecycle") is True
    assert b.supports("sessions") is True
    caps = b.capabilities()
    assert NetworkMode.NONE not in caps.network_modes
    assert NetworkMode.WHITELIST in caps.network_modes
    assert caps.may_queue and caps.may_preempt
    assert caps.measures_gpu_time is False
    assert caps.measures_gpu_idle is False


def test_rjob_provision_exec_copy_destroy(tmp_path: Path):
    b = MockRjobBackend(tmp_path / "rjob")
    h = b.provision(_req())
    _wait_running(b, h)
    r = b.exec(
        h,
        ["python", "-c", "import os;print(os.environ.get('RSIPLAT_TEST'))"],
        {"RSIPLAT_TEST": "1"},
        30,
    )
    assert r.exit_code == 0 and "1" in r.stdout
    src = tmp_path / "payload.bin"
    src.write_bytes(b"\x00mock")
    b.copy_in(h, str(src), "/job/payload.bin")
    out = tmp_path / "out"
    b.copy_out(h, "/job/payload.bin", str(out))
    assert (out / "payload.bin").read_bytes() == b"\x00mock"
    usage = b.usage(h)
    assert usage.wall_s is not None and usage.wall_s >= 0
    assert usage.gpu_s is None and usage.gpu_idle_s is None
    rep = b.destroy(h)
    assert rep.final_state == BackendState.GONE
    assert rep.usage.gpu_s is None
    assert b.status(h) == BackendState.GONE


def test_rjob_path_escape(tmp_path: Path):
    b = MockRjobBackend(tmp_path / "rjob")
    h = b.provision(_req())
    _wait_running(b, h)
    with pytest.raises(BackendError, match="escapes"):
        b.copy_in(h, str(tmp_path / "x"), "/etc/passwd")
    src = tmp_path / "ok.txt"
    src.write_text("ok")
    b.copy_in(h, str(src), "/job/ok.txt")
    with pytest.raises(BackendError, match="escapes"):
        b.copy_out(h, "/job/../outside", str(tmp_path / "o"))


def test_rjob_refuse_workspace_mount(tmp_path: Path):
    b = MockRjobBackend(tmp_path / "rjob")
    workspace = tmp_path / "agent-workspace"
    workspace.mkdir()
    with pytest.raises(BackendError, match="outside adapter staging"):
        b.provision(_req(mounts=(Mount(str(workspace), "/job/ws", True),)))


def test_rjob_queue_then_running(tmp_path: Path):
    b = MockRjobBackend(tmp_path / "rjob", queue_polls=2)
    h = b.provision(_req())
    assert b.status(h) == BackendState.PENDING
    assert b.status(h) == BackendState.RUNNING
    lines = list(b.logs(h))
    assert any("Pending" in ln or "submit" in ln for ln in lines)


def test_rjob_session_channel(tmp_path: Path):
    b = MockRjobBackend(tmp_path / "rjob")
    h = b.provision(_req())
    _wait_running(b, h)
    ch = b.open_channel(h)
    r = ch.run(["python", "-c", "print('hi')"], 30)
    assert r.exit_code == 0 and "hi" in r.stdout
    ch.close()
    b.destroy(h)


def test_rjob_usage_none_not_zero(tmp_path: Path):
    b = MockRjobBackend(tmp_path / "rjob")
    h = b.provision(_req())
    _wait_running(b, h)
    u = b.usage(h)
    assert u.gpu_s is None and u.gpu_idle_s is None
    b.destroy(h)


# ---- MockOpenSandboxBackend --------------------------------------------------


def test_sandbox_supports_lifecycle_no_sessions(tmp_path: Path):
    b = MockOpenSandboxBackend(tmp_path / "sbx")
    assert b.supports("lifecycle") is True
    assert b.supports("sessions") is False
    caps = b.capabilities()
    assert caps.read_only_mounts is False and caps.read_write_mounts is False
    assert caps.sessions is False
    assert caps.measures_gpu_time is False
    assert caps.may_queue is True


def test_sandbox_provision_exec_copy_destroy(tmp_path: Path):
    b = MockOpenSandboxBackend(tmp_path / "sbx")
    h = b.provision(_req())
    _wait_running(b, h)
    r = b.exec(h, ["python", "-c", "print('sbx')"], {}, 30)
    assert r.exit_code == 0 and "sbx" in r.stdout
    src = tmp_path / "in.txt"
    src.write_text("hello")
    b.copy_in(h, str(src), "/job/in.txt")
    out = tmp_path / "out"
    b.copy_out(h, "/job/in.txt", str(out))
    assert (out / "in.txt").read_text() == "hello"
    u = b.usage(h)
    assert u.gpu_s is None and u.gpu_idle_s is None
    rep = b.destroy(h)
    assert rep.final_state == BackendState.EXITED
    assert b.status(h) == BackendState.GONE


def test_sandbox_path_escape(tmp_path: Path):
    b = MockOpenSandboxBackend(tmp_path / "sbx")
    h = b.provision(_req())
    _wait_running(b, h)
    with pytest.raises(BackendError, match="escapes"):
        b.copy_in(h, str(tmp_path / "x"), "/etc/shadow")


def test_sandbox_refuse_mounts(tmp_path: Path):
    b = MockOpenSandboxBackend(tmp_path / "sbx")
    with pytest.raises(BackendError, match="mount"):
        b.provision(_req(mounts=(Mount(str(tmp_path), "/job/x", True),)))


def test_sandbox_reconcile_no_double_create(tmp_path: Path):
    b = MockOpenSandboxBackend(tmp_path / "sbx")
    req = _req(lease_id="lease-reconcil01")
    h1 = b.provision(req)
    h2 = b.provision(req)
    assert h1 == h2
    b.destroy(h1)


def test_sandbox_hard_delete(tmp_path: Path):
    b = MockOpenSandboxBackend(tmp_path / "sbx")
    h = b.provision(_req())
    _wait_running(b, h)
    b.destroy(h)
    assert b.status(h) == BackendState.GONE
    rep = b.hard_delete(h)
    assert rep.final_state == BackendState.GONE
    assert b.status(h) == BackendState.GONE


def test_sandbox_open_channel_refused(tmp_path: Path):
    b = MockOpenSandboxBackend(tmp_path / "sbx")
    h = b.provision(_req())
    _wait_running(b, h)
    with pytest.raises(BackendError, match="sessions"):
        b.open_channel(h)
    b.destroy(h)


def test_sandbox_env_reuse_same_config(tmp_path: Path):
    b = MockOpenSandboxBackend(tmp_path / "sbx")
    h1 = b.provision(_req(lease_id="lease-aaa111111111", image="img-a"))
    h2 = b.provision(_req(lease_id="lease-bbb222222222", image="img-a"))
    assert b._units[h1].env_id == b._units[h2].env_id
    b.destroy(h1)
    b.destroy(h2)


# ---- stubs still refuse; mocks selectable ------------------------------------


def test_stubs_still_refuse_lifecycle():
    assert RjobRlaunchBackend().supports("lifecycle") is False
    assert HarborSandboxBackend().supports("lifecycle") is False


def test_plan_compile_stub_refuses_mock_selectable(tmp_path: Path):
    with pytest.raises(MediumUnsupportedError) as ei:
        compile_cycle_plan(
            LogicalCycleIntent(preferred_medium="rjob"),
            [RjobRlaunchBackend()],
        )
    assert "lifecycle" in ei.value.reason

    plan = compile_cycle_plan(
        LogicalCycleIntent(preferred_medium="mock-rjob"),
        [MockRjobBackend(tmp_path / "rjob")],
    )
    assert plan.backend_id == "mock-rjob"
    assert plan.medium == ExecutionMedium.MOCK_RJOB.value

    plan2 = compile_cycle_plan(
        LogicalCycleIntent(preferred_medium="mock-sandbox"),
        [MockOpenSandboxBackend(tmp_path / "sbx")],
    )
    assert plan2.backend_id == "mock-sandbox"
