"""Acceptance: deploy role, generation record, handover stop, GPU overlap, harness mount."""

from __future__ import annotations

from pathlib import Path

import pytest

from rsiplat.compute.backends.rjob_rlaunch import RSI_GPFS_PREFIX, RSI_MOUNT_DST, RjobRlaunchBackend
from rsiplat.compute.lease import LeaseRejected, LeaseSpec, Requester, Role
from rsiplat.generation import PLATFORM_MOUNT_ROOT, GenerationRegistry
from rsiplat.host import Host
from rsiplat.runner import load_harness
from rsiplat.runner.workspace import HarnessSurface, resolve_harness_base
from rsiplat.spec import BudgetSpec

from conftest import make_task
from fakes import FakeGpuBackend
from test_rjob_rlaunch import FakeTransport


def _spec(role=Role.TRAIN, gpu=0, timeout=60, image="img"):
    return LeaseSpec(role=role, image=image, timeout_s=timeout, gpu=gpu)


def _host(tmp_path, *, max_gpu_per_lease=1, max_concurrent_gpus=1, train_gpu=8):
    budget = BudgetSpec(
        wall_s=600,
        gpu_s=10_000,
        llm_tokens=100_000,
        lease_count=100,
        max_concurrent_leases=8,
        max_gpu_per_lease=max_gpu_per_lease,
        max_concurrent_gpus=max_concurrent_gpus,
    )
    task = make_task(strict=True, train_gpu=train_gpu, budget=budget)
    backend = FakeGpuBackend(max_gpu=8)
    return Host.create(
        task,
        backend,
        tmp_path / "run",
        secrets={"AGENT_LLM_KEY": "sk-agent", "JUDGE_LLM_KEY": "sk-judge"},
    )


# --------------------------------------------------------------------------- GPU handover overlap
def test_handover_overlap_allows_second_deploy_gpu(tmp_path):
    h = _host(tmp_path)
    try:
        host_c = h.host_compute()
        prev = host_c.request(_spec(Role.DEPLOY, gpu=1))
        # Same-RSI deploy handover: second deploy GPU allowed while prev still up.
        nxt = host_c.request(_spec(Role.DEPLOY, gpu=1))
        host_c.release(nxt)
        host_c.release(prev)
    finally:
        h.close()


def test_after_previous_stopped_second_gpu_rejected(tmp_path):
    """After prev deploy is stopped, only next remains — ceiling returns to 1.

    A non-handover second GPU (e.g. WORKER) must be rejected. (A later
    deploy→deploy handover may again use the overlap exception.)
    """
    h = _host(tmp_path)
    try:
        host_c = h.host_compute()
        prev = host_c.request(_spec(Role.DEPLOY, gpu=1))
        nxt = host_c.request(_spec(Role.DEPLOY, gpu=1))
        host_c.release(prev)  # previous stopped → ceiling back to 1
        with pytest.raises(LeaseRejected) as ei:
            h.agent_context().compute.request(_spec(Role.WORKER, gpu=1))
        assert ei.value.code == "resource_limit"
        assert "max_concurrent_gpus" in ei.value.reason
        host_c.release(nxt)
    finally:
        h.close()


def test_second_gpu_not_handover_rejected(tmp_path):
    h = _host(tmp_path)
    try:
        ctx = h.agent_context()
        a = ctx.compute.request(_spec(Role.TRAIN, gpu=1))
        with pytest.raises(LeaseRejected) as ei:
            ctx.compute.request(_spec(Role.WORKER, gpu=1))
        assert ei.value.code == "resource_limit"
        ctx.compute.release(a)
    finally:
        h.close()


def test_third_gpu_rejected_even_during_handover(tmp_path):
    h = _host(tmp_path)
    try:
        host_c = h.host_compute()
        a = host_c.request(_spec(Role.DEPLOY, gpu=1))
        b = host_c.request(_spec(Role.DEPLOY, gpu=1))
        with pytest.raises(LeaseRejected) as ei:
            host_c.request(_spec(Role.DEPLOY, gpu=1))
        assert ei.value.code == "resource_limit"
        host_c.release(a)
        host_c.release(b)
    finally:
        h.close()


def test_gpu_gt_one_on_one_lease_rejected(tmp_path):
    h = _host(tmp_path)
    try:
        with pytest.raises(LeaseRejected) as ei:
            h.host_compute().request(_spec(Role.DEPLOY, gpu=2))
        assert ei.value.code == "resource_limit"
        assert "max_gpu_per_lease" in ei.value.reason
    finally:
        h.close()


# --------------------------------------------------------------------------- generation + handover stop
def test_handover_stop_rejected_unless_served_and_attached(tmp_path):
    h = _host(tmp_path)
    try:
        host_c = h.host_compute()
        h.register_generation("gen-0")
        h.register_generation("gen-1")
        prev = host_c.request(_spec(Role.DEPLOY, gpu=1))
        h.generations.bind_deploy_lease("gen-0", prev)
        nxt = host_c.request(_spec(Role.DEPLOY, gpu=1))
        h.generations.bind_deploy_lease("gen-1", nxt)

        with pytest.raises(LeaseRejected, match="not marked served"):
            h.handover_stop(prev, next_generation="gen-1")

        h.mark_generation_served("gen-1")
        with pytest.raises(LeaseRejected, match="harness not attached"):
            h.handover_stop(prev, next_generation="gen-1")

        h.attach_harness("gen-1")
        receipt = h.handover_stop(prev, next_generation="gen-1")
        assert receipt.final_state.value in ("RELEASED", "FAILED", "KILLED")
        host_c.release(nxt)
    finally:
        h.close()


def test_model_cannot_release_platform_deploy_lease(tmp_path):
    h = _host(tmp_path)
    try:
        prev = h.host_compute().request(_spec(Role.DEPLOY, gpu=1))
        with pytest.raises(LeaseRejected) as ei:
            h.agent_context().compute.release(prev)
        assert ei.value.code == "authz"
        h.host_compute().release(prev)
    finally:
        h.close()


def test_model_cannot_request_deploy_lease(tmp_path):
    h = _host(tmp_path)
    try:
        with pytest.raises(LeaseRejected) as ei:
            h.agent_context().compute.request(_spec(Role.DEPLOY, gpu=1))
        assert ei.value.code == "policy"
        assert "deploy" in ei.value.reason
    finally:
        h.close()


def test_agent_gate_rejects_deploy_request(tmp_path):
    h = _host(tmp_path)
    try:
        gate = h.start_agent_gate()
        handler = h._agent_gate._handler  # noqa: SLF001 — unit surface
        resp = handler.handle(
            {"op": "lease.request", "role": "deploy", "image": "img", "timeout_s": 60, "gpu": 1}
        )
        assert resp["ok"] is False
        assert resp["error"]["code"] == "policy"
        assert "deploy" in resp["error"]["message"]
        assert gate is not None
    finally:
        h.close()


def test_generation_served_is_platform_not_model(tmp_path):
    reg = GenerationRegistry()
    rec = reg.register("g1")
    assert rec.served is False
    # snapshot before platform mark
    snap = reg.snapshot()
    assert snap["generations"][0]["served"] is False
    reg.mark_served("g1")
    assert reg.is_served("g1") is True
    # no agent API mutates served — only mark_served on registry/host


# --------------------------------------------------------------------------- deploy remount
def _deploy_req(**kw):
    from rsiplat.compute.backend import NetworkMode, Policy, ResolvedLease
    from rsiplat.compute.lease import new_lease_id

    return ResolvedLease(
        id=new_lease_id(),
        spec=LeaseSpec(
            role=Role.DEPLOY,
            image=kw.pop("image", "registry.example/img:1"),
            timeout_s=kw.pop("timeout_s", 60),
            gpu=kw.pop("gpu", 1),
            **kw,
        ),
        policy=Policy(network=NetworkMode.OPEN, allow_session=True, mounts=()),
        requester=Requester.HOST,
        task_id="t",
        run_id="r",
    )


def test_deploy_second_machine_remounts_existing_not_new_child(tmp_path):
    identity = tmp_path / "id_ed25519"
    identity.write_text("fake\n", encoding="utf-8")
    root = tmp_path / "rsi"
    root.mkdir()
    tr = FakeTransport()
    b = RjobRlaunchBackend(
        transport=tr,
        identity_file=identity,
        ready_timeout_s=5,
        poll_interval_s=0.05,
        rsi_host_root=root,
    )
    h1 = b.provision(_deploy_req())
    submit1 = next(c for c in tr.calls if c[1] == "submit")
    mount1 = next(p for p in submit1 if p.startswith("--mount="))
    kids1 = sorted(p.name for p in root.iterdir())
    assert len(kids1) == 1
    name = kids1[0]
    assert f"{RSI_GPFS_PREFIX}/{name}:{RSI_MOUNT_DST}" in mount1

    tr.calls.clear()
    h2 = b.provision(_deploy_req())
    submit2 = next(c for c in tr.calls if c[1] == "submit")
    mount2 = next(p for p in submit2 if p.startswith("--mount="))
    kids2 = sorted(p.name for p in root.iterdir())
    assert kids2 == kids1  # no newly created child
    assert mount2 == mount1
    b.destroy(h1)
    b.destroy(h2)


def test_agent_still_cannot_pass_mount_path_on_deploy(tmp_path):
    from rsiplat.compute.backend import BackendError, Mount, NetworkMode, Policy, ResolvedLease
    from rsiplat.compute.lease import new_lease_id

    identity = tmp_path / "id_ed25519"
    identity.write_text("fake\n", encoding="utf-8")
    root = tmp_path / "rsi"
    root.mkdir()
    tr = FakeTransport()
    b = RjobRlaunchBackend(
        transport=tr,
        identity_file=identity,
        ready_timeout_s=5,
        poll_interval_s=0.05,
        rsi_host_root=root,
    )
    bad = ResolvedLease(
        id=new_lease_id(),
        spec=LeaseSpec(role=Role.DEPLOY, image="registry.example/img:1", timeout_s=60, gpu=1),
        policy=Policy(
            network=NetworkMode.OPEN,
            allow_session=True,
            mounts=(Mount(src="gpfs://gpfs1/chenguanxu/rsi/picked-by-agent", dst=RSI_MOUNT_DST, read_only=False),),
        ),
        requester=Requester.HOST,
        task_id="t",
        run_id="r",
    )
    with pytest.raises(BackendError, match="refuses mounts"):
        b.provision(bad)
    assert tr.calls == []


def test_destroy_default_still_stop_not_delete(tmp_path):
    identity = tmp_path / "id_ed25519"
    identity.write_text("fake\n", encoding="utf-8")
    root = tmp_path / "rsi"
    root.mkdir()
    tr = FakeTransport()
    b = RjobRlaunchBackend(
        transport=tr,
        identity_file=identity,
        ready_timeout_s=5,
        poll_interval_s=0.05,
        rsi_host_root=root,
    )
    assert b._delete_job_on_destroy is False
    h = b.provision(_deploy_req(gpu=0))
    tr.calls.clear()
    b.destroy(h)
    assert any(c[1] == "stop" for c in tr.calls)
    assert not any(c[1] == "delete" for c in tr.calls)


# --------------------------------------------------------------------------- harness self-mod mount
def test_harness_self_mod_without_mount_writes_workdir(tmp_path):
    """Default test run: mount_root omitted → workdir/harness (even if prod path exists)."""
    assert resolve_harness_base(tmp_path, mount_root=None) == tmp_path / "harness"
    h = load_harness("stub")
    h.start(workdir=tmp_path, config={})  # no mount_root
    body = "# probe\nTOKEN=no-mount\n"
    r1 = h.run_turn(
        "t1\n[[SELF_MOD_WRITE:skills/nomount.md]]\n" + body + "[[/SELF_MOD_WRITE]]",
        session_id="s",
    )
    assert r1.status == "ok"
    written = tmp_path / "harness" / "stub" / "skills" / "nomount.md"
    assert written.is_file()
    assert "no-mount" in written.read_text()
    # Must not have redirected to production mount.
    assert not (PLATFORM_MOUNT_ROOT / "harness" / "stub" / "skills" / "nomount.md").exists()
    h.stop()


def test_harness_self_mod_with_mount_writes_mount_harness(tmp_path):
    """Opt-in mount: temp stand-in for production root /workspace/mount_space/harness."""
    mount = tmp_path / "mount_space"
    mount.mkdir()
    wd = tmp_path / "wd"
    wd.mkdir()
    # Documented production root: /workspace/mount_space/harness
    assert str(PLATFORM_MOUNT_ROOT / "harness") == "/workspace/mount_space/harness"

    surf = HarnessSurface(wd, "stub", mount_root=mount)
    assert surf.root == mount / "harness" / "stub"

    h = load_harness("stub")
    h.start(workdir=wd, config={"mount_root": str(mount)})
    body = "# probe\nTOKEN=with-mount\n"
    r1 = h.run_turn(
        "t1\n[[SELF_MOD_WRITE:skills/mounted.md]]\n" + body + "[[/SELF_MOD_WRITE]]",
        session_id="s",
    )
    assert r1.status == "ok"
    written = mount / "harness" / "stub" / "skills" / "mounted.md"
    assert written.is_file()
    assert "with-mount" in written.read_text()
    assert not (wd / "harness" / "stub" / "skills" / "mounted.md").exists()
    h.stop()


def test_new_weight_dir_under_self_does_not_overwrite_live(tmp_path):
    mount = tmp_path / "mount_space"
    mount.mkdir()
    reg = GenerationRegistry()
    reg.register("gen-a")
    reg.register("gen-b")
    live = reg.allocate_weight_dir("gen-a", mount_root=mount)
    reg.set_live_weight_dir(live)
    (live / "weights.bin").write_text("live\n", encoding="utf-8")

    fresh = reg.allocate_weight_dir("gen-b", mount_root=mount)
    assert fresh != live
    assert fresh.parent == mount / "self"
    assert fresh.is_dir()
    assert (live / "weights.bin").read_text() == "live\n"
    # allocating again for gen-a must not clobber live
    again = reg.allocate_weight_dir("gen-a", mount_root=mount)
    assert again != live
    assert (live / "weights.bin").read_text() == "live\n"
