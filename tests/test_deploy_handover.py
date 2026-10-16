"""Acceptance: deploy role, generation record, handover stop, GPU overlap, harness mount."""

from __future__ import annotations

from pathlib import Path

import pytest

from rsiplat.compute.backends.rjob_rlaunch import RSI_MOUNT_DST, RjobRlaunchBackend
from rjob_site import RJOB_SITE, rjob_site
from rsiplat.compute.lease import LeaseRejected, LeaseSpec, Requester, Role
from rsiplat.generation import PLATFORM_MOUNT_ROOT, GenerationRegistry
from rsiplat.host import Host
from rsiplat.runner import load_harness
from rsiplat.runner.workspace import HarnessSurface, resolve_harness_base
from rsiplat.spec import BudgetSpec

from conftest import make_task
from fakes import FakeGpuBackend
from test_rjob_rlaunch import FakeTransport


def _spec(role=Role.TRAIN, gpu=0, timeout=60, image="img", rsi_id=None):
    return LeaseSpec(role=role, image=image, timeout_s=timeout, gpu=gpu, rsi_id=rsi_id)


def _host(tmp_path, *, max_gpu_per_lease=1, max_concurrent_gpus=4, train_gpu=8):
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


# --------------------------------------------------------------------------- GPU ceilings (default concurrent=4)
def test_host_can_hold_two_deploys_under_ceiling_four(tmp_path):
    """Handover overlap: Host holds prev+next deploy (2 GPUs) under concurrent=4."""
    h = _host(tmp_path)
    try:
        host_c = h.host_compute()
        prev = host_c.request(_spec(Role.DEPLOY, gpu=1))
        nxt = host_c.request(_spec(Role.DEPLOY, gpu=1))
        host_c.release(nxt)
        host_c.release(prev)
    finally:
        h.close()


def test_concurrent_ceiling_four_allows_four_rejects_fifth(tmp_path):
    h = _host(tmp_path, max_concurrent_gpus=4)
    try:
        host_c = h.host_compute()
        held = [host_c.request(_spec(Role.DEPLOY, gpu=1)) for _ in range(4)]
        with pytest.raises(LeaseRejected) as ei:
            host_c.request(_spec(Role.DEPLOY, gpu=1))
        assert ei.value.code == "resource_limit"
        assert "max_concurrent_gpus" in ei.value.reason
        for lid in held:
            host_c.release(lid)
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


# --------------------------------------------------------------------------- overlap exception when concurrent deliberately set to 1
def test_overlap_exception_when_concurrent_is_one(tmp_path):
    """When a run sets max_concurrent_gpus=1, same-rsi_id deploy→deploy overlap may hold 2."""
    h = _host(tmp_path, max_concurrent_gpus=1)
    try:
        h.set_rsi_id("rsi-test-overlap")
        host_c = h.host_compute()
        prev = host_c.request(_spec(Role.DEPLOY, gpu=1, rsi_id="rsi-test-overlap"))
        nxt = host_c.request(_spec(Role.DEPLOY, gpu=1, rsi_id="rsi-test-overlap"))
        with pytest.raises(LeaseRejected) as ei:
            host_c.request(_spec(Role.DEPLOY, gpu=1))
        assert ei.value.code == "resource_limit"
        host_c.release(prev)
        # After prev stopped, only nxt remains — non-handover second GPU rejected.
        with pytest.raises(LeaseRejected) as ei2:
            h.agent_context().compute.request(_spec(Role.WORKER, gpu=1))
        assert ei2.value.code == "resource_limit"
        assert "max_concurrent_gpus" in ei2.value.reason
        host_c.release(nxt)
    finally:
        h.close()


def test_second_gpu_not_handover_rejected_when_concurrent_one(tmp_path):
    h = _host(tmp_path, max_concurrent_gpus=1)
    try:
        ctx = h.agent_context()
        a = ctx.compute.request(_spec(Role.TRAIN, gpu=1))
        with pytest.raises(LeaseRejected) as ei:
            ctx.compute.request(_spec(Role.WORKER, gpu=1))
        assert ei.value.code == "resource_limit"
        ctx.compute.release(a)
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
    b = RjobRlaunchBackend(**rjob_site(
        transport=tr,
        identity_file=identity,
        ready_timeout_s=5,
        poll_interval_s=0.05,
        rsi_host_root=root,
    ))
    h1 = b.provision(_deploy_req())
    submit1 = next(c for c in tr.calls if c[1] == "submit")
    mount1 = next(p for p in submit1 if p.startswith("--mount="))
    kids1 = sorted(p.name for p in root.iterdir())
    assert len(kids1) == 1
    name = kids1[0]
    assert f"{RJOB_SITE['rsi_gpfs_prefix']}/{name}:{RSI_MOUNT_DST}" in mount1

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
    b = RjobRlaunchBackend(**rjob_site(
        transport=tr,
        identity_file=identity,
        ready_timeout_s=5,
        poll_interval_s=0.05,
        rsi_host_root=root,
    ))
    bad = ResolvedLease(
        id=new_lease_id(),
        spec=LeaseSpec(role=Role.DEPLOY, image="registry.example/img:1", timeout_s=60, gpu=1),
        policy=Policy(
            network=NetworkMode.OPEN,
            allow_session=True,
            mounts=(Mount(src="gpfs://gpfs1/account/rsi/picked-by-agent", dst=RSI_MOUNT_DST, read_only=False),),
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
    b = RjobRlaunchBackend(**rjob_site(
        transport=tr,
        identity_file=identity,
        ready_timeout_s=5,
        poll_interval_s=0.05,
        rsi_host_root=root,
    ))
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
    assert (PLATFORM_MOUNT_ROOT / "harness").as_posix() == "/workspace/mount_space/harness"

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


# --------------------------------------------------------------------------- Host model copy + serve health gate + harness serve_url
def test_copy_base_model_into_allocated_weight_dir(tmp_path):
    from rsiplat.serve import copy_model_tree

    src = tmp_path / "models--openbmb--MiniCPM5-2B"
    src.mkdir()
    (src / "config.json").write_text('{"arch":"minicpm"}\n', encoding="utf-8")
    (src / "weights.bin").write_bytes(b"fake-weights")

    mount = tmp_path / "mount_space"
    mount.mkdir()
    h = _host(tmp_path)
    try:
        h.register_generation("gen-copy")
        dest = h.copy_base_model_into("gen-copy", source=src, mount_root=mount)
        assert dest.is_dir()
        assert dest.parent == mount / "self"
        assert (dest / "config.json").read_text() == '{"arch":"minicpm"}\n'
        assert (dest / "weights.bin").read_bytes() == b"fake-weights"
        rec = h.generations.get("gen-copy")
        assert rec is not None
        assert rec.weight_dir == str(dest)
        # pure helper also works
        dest2 = tmp_path / "other"
        copy_model_tree(src, dest2)
        assert (dest2 / "weights.bin").is_file()
    finally:
        h.close()


def test_mark_served_requires_health_when_serve_url_given(tmp_path):
    h = _host(tmp_path)
    try:
        h.register_generation("gen-h")

        class _Boom:
            def __enter__(self):
                raise OSError("refused")

            def __exit__(self, *a):
                return False

        def bad_open(url, timeout=5.0):  # noqa: ARG001
            return _Boom()

        with pytest.raises(RuntimeError, match="health check failed"):
            h.mark_generation_served(
                "gen-h",
                serve_url="http://127.0.0.1:9",
                require_health=True,
                urlopen=bad_open,
            )
        assert h.generations.is_served("gen-h") is False
        assert h.generations.get("gen-h").serve_url is None

        class _Ok:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return b"{}"

        def good_open(url, timeout=5.0):  # noqa: ARG001
            return _Ok()

        rec = h.mark_generation_served(
            "gen-h",
            serve_url="http://deploy.example:8000",
            require_health=True,
            urlopen=good_open,
        )
        assert rec.served is True
        assert rec.serve_url == "http://deploy.example:8000"
    finally:
        h.close()


def test_harness_config_for_exposes_serve_url(tmp_path):
    h = _host(tmp_path)
    try:
        h.register_generation("gen-s")
        h.generations.set_serve_url("gen-s", "http://10.0.0.2:8000")
        cfg = h.harness_config_for("gen-s")
        assert cfg["serve_url"] == "http://10.0.0.2:8000"
        assert cfg.get("generation_id") == "gen-s"
        assert cfg.get("harness_attached") is not True
        h.attach_harness("gen-s", workdir=tmp_path / "attach-wd", start_harness=True)
        # after attach: registry + on-disk evidence
        assert h.generations.harness_generation == "gen-s"
        assert h.generations.get("gen-s").harness_attached is True
        aw = tmp_path / "attach-wd"
        assert (aw / ".rsi" / "harness_generation").read_text().strip() == "gen-s"
        assert (aw / ".rsi" / "harness_attached").read_text().strip() == "true"
        assert (aw / ".rsi" / "serve_url").read_text().strip() == "http://10.0.0.2:8000"
        cfg2 = h.harness_config_for("gen-s")
        assert cfg2.get("harness_attached") is True
        assert cfg2.get("harness_generation") == "gen-s"
        # stub harness accepts serve_url + attach markers
        from rsiplat.runner import load_harness

        harness = load_harness("stub")
        wd = tmp_path / "wd"
        wd.mkdir()
        harness.start(workdir=wd, config=cfg2)
        assert harness._serve_url == "http://10.0.0.2:8000"
        assert (wd / ".rsi" / "serve_url").read_text().strip() == "http://10.0.0.2:8000"
        assert (wd / ".rsi" / "harness_generation").read_text().strip() == "gen-s"
        assert (wd / ".rsi" / "harness_attached").read_text().strip() == "true"
        harness.stop()
    finally:
        h.close()


def test_request_deploy_binds_lease_and_uses_deploy_image(tmp_path):
    img = "registry.example/rsi:deploy-test"

    h = _host(tmp_path)
    try:
        h.register_generation("gen-d")
        lid = h.request_deploy("gen-d", gpu=1, timeout_s=60, image=img)
        rec = h.generations.get("gen-d")
        assert rec is not None
        assert rec.deploy_lease_id == lid
        # FakeGpuBackend recorded the provisioned image
        provisioned = h.backend.provisioned
        assert provisioned, "expected a provisioned deploy lease"
        assert provisioned[-1].spec.image == img
        assert provisioned[-1].spec.role == Role.DEPLOY
        h.host_compute().release(lid)
    finally:
        h.close()


def test_request_deploy_requires_explicit_image(tmp_path, monkeypatch):
    monkeypatch.delenv("RSI_DEPLOY_IMAGE", raising=False)
    h = _host(tmp_path)
    try:
        h.register_generation("gen-req")
        with pytest.raises(ValueError, match="deploy image required"):
            h.request_deploy("gen-req", gpu=1, timeout_s=60)
    finally:
        h.close()


def test_copy_base_model_into_requires_explicit_source(tmp_path, monkeypatch):
    monkeypatch.delenv("RSI_BASE_MODEL_SOURCE", raising=False)
    mount = tmp_path / "mount_space"
    mount.mkdir()
    h = _host(tmp_path)
    try:
        h.register_generation("gen-src")
        with pytest.raises(ValueError, match="base model source required"):
            h.copy_base_model_into("gen-src", mount_root=mount)
    finally:
        h.close()


def test_launch_vllm_serve_uses_injectable_exec_and_builds_url(tmp_path):
    from rsiplat.serve import build_vllm_serve_argv

    h = _host(tmp_path)
    try:
        h.register_generation("gen-v")
        lid = h.request_deploy("gen-v", gpu=1, timeout_s=60, image="registry.example/rsi:v")
        seen: list[list[str]] = []

        def fake_exec(argv):
            seen.append(list(argv))

        url = h.launch_vllm_serve(
            lid,
            weight_dir="/workspace/mount_space/self/gen-v",
            port=9001,
            public_host="worker.example",
            exec_runner=fake_exec,
        )
        assert url == "http://worker.example:9001"
        assert len(seen) == 1
        assert seen[0] == build_vllm_serve_argv(
            "/workspace/mount_space/self/gen-v", port=9001
        )
        h.host_compute().release(lid)
    finally:
        h.close()



def test_worker_local_health_argv_has_no_curl_or_wget():
    """Worker denylist blocks curl/wget; probe must be python3+urllib only."""
    from rsiplat.serve import worker_local_health_argv

    argv = worker_local_health_argv(port=8000)
    assert isinstance(argv, list)
    assert argv[0] == "python3"
    assert argv[1] == "-c"
    assert len(argv) == 3
    joined = " ".join(argv).lower()
    assert "curl" not in joined
    assert "wget" not in joined
    assert "urllib" in argv[2]
    assert "127.0.0.1:8000" in argv[2]
    assert "/v1/models" in argv[2]
    assert "/health" in argv[2]
    # must not be a bash -lc wrapper
    assert "bash" not in joined


def test_snapshot_includes_serve_url(tmp_path):

    reg = GenerationRegistry()
    reg.register("g1")
    reg.set_serve_url("g1", "http://x:8000")
    snap = reg.snapshot()
    assert snap["generations"][0]["serve_url"] == "http://x:8000"


def test_gateway_wait_raises_on_terminal_failure(tmp_path):
    """PolicyGateway.wait must raise (not silently return) on FAILED before READY."""
    from fakes import FakeGpuBackend
    from rsiplat.compute.lease import LeaseSpec, LeaseState, Role
    from rsiplat.host import Host
    from conftest import make_task

    be = FakeGpuBackend()
    task = make_task(strict=True)
    h = Host.create(
        task, be, tmp_path / "r",
        secrets={"AGENT_LLM_KEY": "k", "JUDGE_LLM_KEY": "j"},
    )
    try:
        ctx = h.agent_context()
        lid = ctx.compute.request(LeaseSpec(role=Role.TRAIN, image="x", timeout_s=60, gpu=1))
        handle = next(iter(be.units))
        be.preempt(handle)
        with pytest.raises(RuntimeError, match="terminal state FAILED"):
            ctx.compute.wait(lid, "READY", timeout_s=2)
        assert ctx.compute.state(lid) == LeaseState.FAILED
    finally:
        h.close()


def test_gateway_wait_raises_on_poll_timeout(tmp_path):
    """PolicyGateway.wait must raise on poll timeout while still provisioning."""
    from fakes import FakeGpuBackend
    from rsiplat.compute.lease import LeaseSpec, LeaseState, Role
    from rsiplat.host import Host
    from conftest import make_task

    be = FakeGpuBackend(queue_polls=10_000)
    task = make_task(strict=True)
    h = Host.create(
        task, be, tmp_path / "r",
        secrets={"AGENT_LLM_KEY": "k", "JUDGE_LLM_KEY": "j"},
    )
    try:
        ctx = h.agent_context()
        lid = ctx.compute.request(LeaseSpec(role=Role.TRAIN, image="x", timeout_s=60, gpu=1))
        with pytest.raises(TimeoutError, match="timed out"):
            ctx.compute.wait(lid, "READY", timeout_s=0.2)
        # still non-terminal (queued/provisioning) — timeout of wait != lease TIMEOUT
        assert not ctx.compute.state(lid).terminal
    finally:
        h.close()


def test_request_deploy_raises_when_wait_fails(tmp_path, monkeypatch):
    """Host.request_deploy must not bind/continue when wait leaves lease non-READY."""
    from fakes import FakeGpuBackend
    from rsiplat.compute.lease import LeaseState, Role
    from rsiplat.host import Host
    from conftest import make_task

    be = FakeGpuBackend(queue_polls=10_000)
    task = make_task(strict=True)
    h = Host.create(
        task, be, tmp_path / "r",
        secrets={"AGENT_LLM_KEY": "k", "JUDGE_LLM_KEY": "j"},
    )
    try:
        h.register_generation("gen-fail")
        with pytest.raises((RuntimeError, TimeoutError), match="timed out|not READY|terminal"):
            h.request_deploy("gen-fail", gpu=1, timeout_s=60, wait_timeout_s=0.2, image="registry.example/rsi:fail")
        rec = h.generations.get("gen-fail")
        assert rec is not None
        # bind must not happen on failed wait
        assert rec.deploy_lease_id is None
    finally:
        h.close()


def test_attach_harness_disk_evidence_required_for_handover_claim(tmp_path):
    """Review: URL-only is not attach; need harness_attached + harness_generation on disk."""
    h = _host(tmp_path)
    try:
        h.register_generation("gen2")
        h.generations.set_serve_url("gen2", "http://worker:8000")
        h.mark_generation_served("gen2")
        # URL recorded but not attached yet
        assert h.generations.harness_generation is None
        wd = tmp_path / "harness-home"
        h.attach_harness("gen2", workdir=wd)
        assert h.generations.harness_generation == "gen2"
        assert h.generations.get("gen2").harness_attached is True
        rsi = wd / ".rsi"
        assert (rsi / "harness_generation").read_text().strip() == "gen2"
        assert (rsi / "harness_attached").read_text().strip() == "true"
        snap = __import__("json").loads((rsi / "generation_snapshot.json").read_text())
        assert snap["harness_generation"] == "gen2"
        gens = {g["generation_id"]: g for g in snap["generations"]}
        assert gens["gen2"]["harness_attached"] is True
        assert gens["gen2"]["served"] is True
        ok, reason = h.generations.can_handover_stop(next_generation="gen2", initiator="platform")
        assert ok, reason
    finally:
        h.close()


def test_overlap_requires_matching_rsi_id(tmp_path):
    """Different rsi_id must not get the deploy overlap exception under concurrent=1."""
    h = _host(tmp_path, max_concurrent_gpus=1)
    try:
        h.set_rsi_id("rsi-a")
        host_c = h.host_compute()
        prev = host_c.request(_spec(Role.DEPLOY, gpu=1, rsi_id="rsi-a"))
        with pytest.raises(LeaseRejected) as ei:
            host_c.request(_spec(Role.DEPLOY, gpu=1, rsi_id="rsi-b"))
        assert ei.value.code == "resource_limit"
        host_c.release(prev)
    finally:
        h.close()


def test_handover_stop_rejects_wrong_initiator(tmp_path):
    h = _host(tmp_path)
    try:
        host_c = h.host_compute()
        h.register_generation("gen-0")
        h.register_generation("gen-1")
        prev = host_c.request(_spec(Role.DEPLOY, gpu=1))
        h.generations.bind_deploy_lease("gen-0", prev)
        nxt = host_c.request(_spec(Role.DEPLOY, gpu=1))
        h.generations.bind_deploy_lease("gen-1", nxt)
        h.mark_generation_served("gen-1")
        h.attach_harness("gen-1")
        with pytest.raises(LeaseRejected, match="initiator"):
            h.handover_stop(prev, next_generation="gen-1", initiator="gen-0")
        # next generation as initiator is allowed
        receipt = h.handover_stop(prev, next_generation="gen-1", initiator="gen-1")
        assert receipt.final_state.value in ("RELEASED", "FAILED", "KILLED")
        host_c.release(nxt)
    finally:
        h.close()


def test_generation_snapshot_includes_rsi_id_and_live_weight(tmp_path):
    reg = GenerationRegistry()
    reg.set_rsi_id("rsi-20260919-demo")
    reg.register("gen2")
    reg.set_live_weight_dir(tmp_path / "self" / "gen2")
    snap = reg.snapshot()
    assert snap["rsi_id"] == "rsi-20260919-demo"
    assert snap["live_weight_dir"] == str(tmp_path / "self" / "gen2")


def test_agent_gate_handover_stop_requires_initiator_eq_next_gen(tmp_path):
    """Gate must pass initiator; only next_generation allowed (not platform)."""
    h = _host(tmp_path)
    try:
        host_c = h.host_compute()
        h.register_generation("gen-0")
        h.register_generation("gen-1")
        prev = host_c.request(_spec(Role.DEPLOY, gpu=1))
        h.generations.bind_deploy_lease("gen-0", prev)
        nxt = host_c.request(_spec(Role.DEPLOY, gpu=1))
        h.generations.bind_deploy_lease("gen-1", nxt)
        h.mark_generation_served("gen-1")
        h.attach_harness("gen-1")

        h.start_agent_gate()
        handler = h._agent_gate._handler  # noqa: SLF001

        # missing initiator
        resp = handler.handle(
            {
                "op": "lease.handover_stop",
                "id": str(prev),
                "next_generation": "gen-1",
            }
        )
        assert resp["ok"] is False
        assert "initiator" in resp["error"]["message"]

        # platform self-claim rejected at gate
        resp2 = handler.handle(
            {
                "op": "lease.handover_stop",
                "id": str(prev),
                "next_generation": "gen-1",
                "initiator": "platform",
            }
        )
        assert resp2["ok"] is False
        assert resp2["error"]["code"] == "policy"
        assert "platform" in resp2["error"]["message"].lower() or "next_generation" in resp2["error"]["message"]

        # wrong gen rejected
        resp3 = handler.handle(
            {
                "op": "lease.handover_stop",
                "id": str(prev),
                "next_generation": "gen-1",
                "initiator": "gen-0",
            }
        )
        assert resp3["ok"] is False
        assert resp3["error"]["code"] == "policy"

        # next generation allowed
        resp4 = handler.handle(
            {
                "op": "lease.handover_stop",
                "id": str(prev),
                "next_generation": "gen-1",
                "initiator": "gen-1",
            }
        )
        assert resp4["ok"] is True, resp4
        host_c.release(nxt)
    finally:
        h.close()


def test_host_handover_stop_still_defaults_platform_initiator(tmp_path):
    """Host path may omit initiator; gateway treats HOST as platform."""
    h = _host(tmp_path)
    try:
        host_c = h.host_compute()
        h.register_generation("gen-0")
        h.register_generation("gen-1")
        prev = host_c.request(_spec(Role.DEPLOY, gpu=1))
        h.generations.bind_deploy_lease("gen-0", prev)
        nxt = host_c.request(_spec(Role.DEPLOY, gpu=1))
        h.generations.bind_deploy_lease("gen-1", nxt)
        h.mark_generation_served("gen-1")
        h.attach_harness("gen-1")
        receipt = h.handover_stop(prev, next_generation="gen-1")
        assert receipt is not None
        host_c.release(nxt)
    finally:
        h.close()
