"""Unit tests for the real rjob adapter (fake transport — no cluster calls)."""

from __future__ import annotations

from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace

import pytest

from multivac_rsi.compute.backend import (
    BackendError,
    BackendState,
    Mount,
    NetworkMode,
    Policy,
    ResolvedLease,
)
from multivac_rsi.compute.backends import available, get_backend
from multivac_rsi.compute.backends.rjob_rlaunch import (
    RSI_MOUNT_DST,
    RjobRlaunchBackend,
)
from rjob_site import RJOB_SITE, rjob_site
from backend_doubles import declared_only
from multivac_rsi.compute.lease import ExecResult, LeaseSpec, Requester, Role, new_lease_id


def test_rjob_env_is_sent_via_ssh_stdin(monkeypatch):
    backend = RjobRlaunchBackend(**rjob_site(transport=FakeTransport()))
    seen = {}

    class Channel:
        def run(self, argv, timeout_s, *, stdin_text=None):
            seen["argv"] = argv
            seen["stdin_text"] = stdin_text
            return ExecResult(0, "ok\n", "", 0.01)

        def close(self):
            seen["closed"] = True

    monkeypatch.setattr(backend, "_job", lambda h: object())
    monkeypatch.setattr(backend, "_wait_running", lambda job: None)
    monkeypatch.setattr(backend, "_channel_for", lambda job: Channel())
    result = backend.exec("fake", ["python3", "-V"], {"OPENAI_API_KEY": "sensitive-test-key"}, 60)
    assert result.exit_code == 0
    assert seen["argv"] == ["bash", "-l", "-s"]
    assert "OPENAI_API_KEY=sensitive-test-key" in seen["stdin_text"]
    assert "sensitive-test-key" not in " ".join(seen["argv"])
    assert seen["closed"] is True


def test_rjob_log_queries_use_installed_cli_target(backend):
    adapter, transport = backend
    handle = adapter.provision(_req())
    try:
        assert "line1" in list(adapter.logs(handle))
        assert list(adapter.agent_logs(handle)) == ["line1"]
        queries = [call for call in transport.calls if call[1] == "logs"]
        assert len(queries) == 2
        assert all(call[2:4] == ["job", str(handle)] for call in queries)
    finally:
        adapter.destroy(handle)


def test_run_scoped_rsi_host_root_maps_to_matching_gpfs_mount(tmp_path):
    shared = tmp_path / "shared"
    run = shared / "rsi" / "runs" / "configured-gpqa-001"
    run.mkdir(parents=True)
    backend = RjobRlaunchBackend(**rjob_site(transport=FakeTransport(), rsi_host_root=run, rsi_gpfs_prefix=None,
                                             gpfs_host_base=shared, gpfs_uri_base="gpfs://fixture-fs/share"))
    name = backend.ensure_platform_rsi_dir()
    assert (run / name).is_dir()
    assert backend._platform_rsi_mount(name).src == (
        "gpfs://fixture-fs/share/rsi/runs/configured-gpqa-001/" + name)
    assert backend._platform_rsi_mount(name).dst == RSI_MOUNT_DST
    with pytest.raises(ValueError, match="outside gpfs_host_base"):
        RjobRlaunchBackend(**rjob_site(rsi_host_root=tmp_path / "elsewhere", rsi_gpfs_prefix=None,
                                       gpfs_host_base=shared, gpfs_uri_base="gpfs://fixture-fs/share"))


def test_external_rsi_host_root_accepts_explicit_gpfs_mapping(tmp_path):
    root = tmp_path / "another-share" / "run-001"
    root.mkdir(parents=True)
    backend = RjobRlaunchBackend(**rjob_site(transport=FakeTransport(), rsi_host_root=root,
                                rsi_gpfs_prefix="gpfs://other/site/runs/run-001"))
    name = backend.ensure_platform_rsi_dir()
    assert backend._platform_rsi_mount(name).src == "gpfs://other/site/runs/run-001/" + name
    with pytest.raises(ValueError, match="canonical GPFS"):
        RjobRlaunchBackend(**rjob_site(transport=FakeTransport(), rsi_host_root=root,
                           rsi_gpfs_prefix="gpfs://other/site/../escaped"))


def test_heval_mount_does_not_replace_research_remount_target(backend):
    adapter, _transport = backend
    research_name = adapter.ensure_platform_rsi_dir()
    request = _req()
    heval_request = replace(request, id=new_lease_id(),
                            spec=replace(request.spec, role=Role.HEVAL))
    handle = adapter.provision(heval_request)
    sealed = adapter.host_mount_path(handle)
    assert adapter.agent_mount_path(handle) == RSI_MOUNT_DST
    assert sealed.is_dir() and sealed.parent == adapter._rsi_host_root
    assert sealed.name != research_name
    assert adapter._platform_rsi_name == research_name
    train_request = replace(request, id=new_lease_id(),
                            spec=replace(request.spec, role=Role.TRAIN))
    train_handle = adapter.provision(train_request)
    assert adapter.host_mount_path(train_handle) == adapter._rsi_host_root / research_name
from multivac_rsi.compute.transport import CmdResult
from multivac_rsi.plan_compile import LogicalCycleIntent, MediumUnsupportedError, compile_cycle_plan


class FakeTransport:
    def __init__(self, get_body: str | None = None):
        self.calls: list[list[str]] = []
        self.wire_calls: list[list[str]] = []
        # One entry per entry of ``calls``, same index.
        self.envs: list[dict[str, str] | None] = []
        self._get_body = get_body
        # What the scheduler has been told: stop/delete change what get shows,
        # as on the cluster, so a release can be confirmed by observation.
        self.stopped: set[str] = set()
        self.deleted: set[str] = set()

    def stopped_body(self, name: str) -> str:
        return (
            f"09-17 22:40:00 [INFO] rjob {name}: Stopped\n"
            f"09-17 22:40:00 [INFO]   |- task t0: 1 replicas\n"
            f"09-17 22:40:00 [INFO]        |- replica {name}-vtjd7: STOPPED, gpu-host\n"
        )

    def run(self, argv, timeout_s=120, env=None, cwd=None):
        self.wire_calls.append(list(argv))
        self.envs.append(dict(env) if env else None)
        if len(argv) > 3 and argv[1] == "-c" and "automountServiceAccountToken" in argv[2]:
            argv = ["rjob", *argv[3:]]  # Simulate the SDK wrapper's CLI parser.
        self.calls.append(list(argv))
        cmd = argv[1] if len(argv) > 1 else ""
        name = argv[2] if len(argv) > 2 else "job"
        if cmd == "submit":
            # mirror control-plane suffixing
            req_name = next((a.split("=",1)[1] for a in argv if a.startswith("--name=")), "job")
            actual = req_name + "-99999999"
            return CmdResult(0, f"created rjob_name: {actual}\n", "", 0.01)
        if cmd == "get" and name in self.deleted:
            return CmdResult(0, "", "", 0.01)
        if cmd == "get" and name in self.stopped:
            return CmdResult(0, self.stopped_body(name), "", 0.01)
        if cmd == "get":
            body = self._get_body or (
                f"09-17 22:34:53 [INFO] rjob {name}: Running\n"
                f"09-17 22:34:53 [INFO]   |- task t0: 1 replicas\n"
                f"09-17 22:34:53 [INFO]        |- replica {name}-vtjd7: RUNNING, gpu-host\n"
            )
            return CmdResult(0, body, "", 0.01)
        if cmd in ("delete", "stop"):
            (self.deleted if cmd == "delete" else self.stopped).update(argv[2:])
            return CmdResult(0, f"{cmd}\n", "", 0.01)
        if cmd == "logs":
            return CmdResult(0, "line1\n", "", 0.01)
        return CmdResult(0, "", "", 0.01)


def _req(**spec_kw) -> ResolvedLease:
    mounts = spec_kw.pop("mounts", ())
    allow_session = spec_kw.pop("allow_session", True)
    gpu_pool = spec_kw.pop("gpu_pool", None)
    return ResolvedLease(
        id=new_lease_id(),
        spec=LeaseSpec(
            role=Role.WORKER,
            image=spec_kw.pop("image", "registry.example/img:1"),
            timeout_s=spec_kw.pop("timeout_s", 60),
            gpu=spec_kw.pop("gpu", 0),
            **spec_kw,
        ),
        policy=Policy(
            network=NetworkMode.OPEN,
            allow_session=allow_session,
            mounts=mounts,
            gpu_pool=gpu_pool,
        ),
        requester=Requester.AGENT,
        task_id="t",
        run_id="r",
    )


@pytest.fixture
def identity(tmp_path: Path) -> Path:
    p = tmp_path / "id_ed25519"
    p.write_text("fake-key\n", encoding="utf-8")
    return p


@pytest.fixture
def backend(identity: Path, tmp_path: Path, monkeypatch) -> tuple[RjobRlaunchBackend, FakeTransport]:
    tr = FakeTransport()
    root = tmp_path / "rsi"
    root.mkdir()
    b = RjobRlaunchBackend(**rjob_site(
        transport=tr,
        identity_file=identity,
        ready_timeout_s=5,
        poll_interval_s=0.05,
        rsi_host_root=root,
    ))
    monkeypatch.setattr(b, "_channel_for", lambda _: SimpleNamespace(
        run=lambda *args, **kwargs: ExecResult(0,"","",0), close=lambda:None))
    return b, tr



def _assert_one_platform_mount(submit: list[str], backend: RjobRlaunchBackend) -> None:
    mounts = [part for part in submit if part.startswith("--mount=")]
    assert len(mounts) == 1
    spec = mounts[0][len("--mount="):]
    src, dst = spec.rsplit(":", 1)
    assert dst == RSI_MOUNT_DST
    assert src.startswith(RJOB_SITE["rsi_gpfs_prefix"] + "/")
    name = src.rsplit("/", 1)[-1]
    assert name != "test_mount"
    assert "/" not in name
    assert (backend._rsi_host_root / name).is_dir()
    kids = [p.name for p in backend._rsi_host_root.iterdir()]
    assert kids == [name]
    assert "test_mount" not in kids
    fuse_at = submit.index("--custom-resources")
    assert submit[fuse_at + 1] == "brainpp.cn/fuse=1"


def test_registry_points_rjob_at_real_adapter(identity: Path):
    assert "rjob" in available() and "rjob-stub" not in available()
    real = get_backend("rjob", **rjob_site(transport=FakeTransport(), identity_file=identity))
    assert isinstance(real, RjobRlaunchBackend)
    assert real.supports("lifecycle") is True


def test_honest_capabilities_zero_mount_gpu1(backend):
    b, _ = backend
    caps = b.capabilities()
    assert caps.name == "rjob-rlaunch"
    assert caps.max_gpu_per_lease == 1
    assert caps.read_only_mounts is False
    assert caps.read_write_mounts is False
    assert caps.measures_gpu_time is False
    assert caps.measures_gpu_idle is False
    assert caps.sessions is True
    assert NetworkMode.NONE not in caps.network_modes


@pytest.mark.parametrize("policy", [
    Policy(network=NetworkMode.WHITELIST, egress_whitelist=("model.example",)),
    Policy(network=NetworkMode.OPEN, read_only_root=True, writable_paths=("/workspace",)),
])
def test_rjob_refuses_isolation_it_cannot_enforce_before_submit(backend, policy):
    runner, transport = backend
    request = replace(_req(), policy=policy)
    assert runner.capabilities().unsupported(request)
    with pytest.raises(BackendError, match="cannot honour"):
        runner.provision(request)
    assert transport.calls == []


def test_refuse_mounts_no_silent_gpfs(backend):
    b, tr = backend
    with pytest.raises(BackendError, match="refuses mounts"):
        b.provision(
            _req(mounts=(Mount(src="/tmp/x", dst="/job/x", read_only=True),))
        )
    assert tr.calls == []


def test_refuse_gpu_above_max_no_clamp(backend):
    b, tr = backend
    with pytest.raises(BackendError, match="exceeds adapter"):
        b.provision(_req(gpu=2))
    assert tr.calls == []


def test_provision_gpu1_submits_gpu_flag(backend):
    b, tr = backend
    h = b.provision(_req(gpu=1))
    submit = next(c for c in tr.calls if c[1] == "submit")
    joined = " ".join(submit)
    assert "--gpu=1" in joined
    _assert_one_platform_mount(submit, b)
    b.destroy(h)


def test_refuse_local_image(backend):
    b, _ = backend
    with pytest.raises(BackendError, match="non-registry|refuses"):
        b.provision(_req(image="local:agent"))


def test_provision_wait_entry_destroy(backend):
    b, tr = backend
    h = b.provision(_req())
    assert b.status(h) == BackendState.RUNNING
    entry = b.machine_entry(h, lease_id="lease-abc")
    assert entry["protocol"] == "ssh"
    assert entry["host"] == RJOB_SITE["ssh_gateway"]
    assert "key" not in str(entry).lower()
    assert "PRIVATE" not in str(entry)
    assert entry["user"].endswith(".fixture-namespace.pod")
    assert ".fixture-user+root." in entry["user"]
    assert "+root." in entry["user"]
    usage = b.usage(h)
    assert usage.gpu_s is None and usage.gpu_idle_s is None
    report = b.destroy(h)
    assert report.final_state == BackendState.GONE
    # submit + get(+maybe more gets) + stop (not delete)
    assert any(c[1] == "submit" for c in tr.calls)
    assert any(c[1] == "stop" for c in tr.calls)
    assert not any(c[1] == "delete" for c in tr.calls)
    submit = next(c for c in tr.calls if c[1] == "submit")
    joined = " ".join(submit)
    assert f"--charged-group={RJOB_SITE['charged_group']}" in joined
    assert "--enable-sshd" in joined
    assert "--gpu=0" in joined
    _assert_one_platform_mount(submit, b)


def test_plan_compile_selects_only_a_runnable_rjob(identity: Path, tmp_path: Path):
    real = RjobRlaunchBackend(**rjob_site(
        transport=FakeTransport(),
        identity_file=identity,
        ready_timeout_s=5,
        poll_interval_s=0.05,
    ))
    declared = declared_only("rjob-rlaunch")
    plan = compile_cycle_plan(
        LogicalCycleIntent(preferred_medium="rjob"),
        [real],
    )
    assert plan.backend_id == "rjob-rlaunch"
    with pytest.raises(MediumUnsupportedError):
        compile_cycle_plan(LogicalCycleIntent(preferred_medium="rjob"), [declared])


@pytest.mark.parametrize("option", ["charged_group", "image", "ssh_gateway", "ssh_namespace",
                                    "ssh_cluster_user", "rsi_host_root"])
@pytest.mark.parametrize("missing", [None, "", "  "])
def test_deployment_values_have_no_platform_default(option, missing):
    options = rjob_site(transport=FakeTransport())
    options.pop(option)
    with pytest.raises(ValueError, match=f"requires option '{option}'.*no platform default"):
        RjobRlaunchBackend(**options)
    with pytest.raises(ValueError, match=f"requires option '{option}'"):
        RjobRlaunchBackend(**{**options, option: missing})


def test_rsi_gpfs_location_has_no_platform_default(tmp_path):
    options = rjob_site(transport=FakeTransport(), rsi_host_root=tmp_path, rsi_gpfs_prefix=None)
    with pytest.raises(ValueError, match="rsi_gpfs_prefix, or gpfs_host_base and gpfs_uri_base"):
        RjobRlaunchBackend(**options)
    with pytest.raises(ValueError, match="rsi_gpfs_prefix, or gpfs_host_base and gpfs_uri_base"):
        RjobRlaunchBackend(**options, gpfs_host_base=tmp_path)
    with pytest.raises(ValueError, match="gpfs_uri_base must be a canonical GPFS"):
        RjobRlaunchBackend(**options, gpfs_host_base=tmp_path, gpfs_uri_base="/not/gpfs")

def test_destroy_default_argv_is_stop_not_delete(backend):
    """Default release argv is rjob stop <job>, never delete, no extra flags."""
    b, tr = backend
    assert b._delete_job_on_destroy is False
    h = b.provision(_req())
    tr.calls.clear()
    report = b.destroy(h)
    assert report.final_state == BackendState.GONE
    stops = [c for c in tr.calls if c[1] == "stop"]
    assert len(stops) == 1
    assert stops[0][0] == "rjob"
    assert stops[0] == ["rjob", "stop", str(h)]
    assert not any(c[1] == "delete" for c in tr.calls)
    assert "--force" not in stops[0]


def test_destroy_delete_only_when_explicit_switch(identity: Path):
    tr = FakeTransport()
    root = identity.parent / "rsi-delete"
    root.mkdir()
    b = RjobRlaunchBackend(**rjob_site(
        transport=tr,
        identity_file=identity,
        ready_timeout_s=5,
        poll_interval_s=0.05,
        delete_job_on_destroy=True,
        rsi_host_root=root,
    ))
    assert b._delete_job_on_destroy is True
    h = b.provision(_req())
    tr.calls.clear()
    b.destroy(h)
    deletes = [c for c in tr.calls if c[1] == "delete"]
    assert deletes == [["rjob", "delete", str(h)]]
    assert not any(c[1] == "stop" for c in tr.calls)


def test_keep_job_on_destroy_skips_stop_and_delete(identity: Path):
    tr = FakeTransport()
    root = identity.parent / "rsi-keep"
    root.mkdir()
    b = RjobRlaunchBackend(**rjob_site(
        transport=tr,
        identity_file=identity,
        ready_timeout_s=5,
        poll_interval_s=0.05,
        keep_job_on_destroy=True,
        rsi_host_root=root,
    ))
    h = b.provision(_req())
    tr.calls.clear()
    b.destroy(h)
    assert not any(c[1] in ("stop", "delete") for c in tr.calls)


def test_delete_and_keep_are_mutually_exclusive(identity: Path):
    with pytest.raises(ValueError, match="mutually exclusive"):
        RjobRlaunchBackend(**rjob_site(
            transport=FakeTransport(),
            identity_file=identity,
            keep_job_on_destroy=True,
            delete_job_on_destroy=True,
        ))


def test_provision_returns_while_starting(identity: Path) -> None:
    """An Unschedulable STARTING replica must not burn ready_timeout inside provision."""
    import time

    class Starting(FakeTransport):
        def run(self, argv, timeout_s=120, env=None, cwd=None):
            cmd = argv[1] if len(argv) > 1 else ""
            if cmd == "get" and (argv[2] if len(argv) > 2 else "job") not in self.stopped:
                name = argv[2] if len(argv) > 2 else "job"
                body = (
                    f"09-23 01:51:56 [INFO] rjob {name}: Unknown\n"
                    f"09-23 01:51:56 [INFO]   |- task t0: 1 replicas\n"
                    f"09-23 01:51:56 [INFO]        |- replica {name}-5zrrd: STARTING, \n"
                )
                self.calls.append(list(argv))
                return CmdResult(0, body, "", 0.01)
            return super().run(argv, timeout_s=timeout_s, env=env, cwd=cwd)

    tr = Starting()
    root = identity.parent / "rsi-starting"
    root.mkdir()
    b = RjobRlaunchBackend(**rjob_site(
        transport=tr,
        identity_file=identity,
        ready_timeout_s=30,
        poll_interval_s=0.05,
        rsi_host_root=root,
    ))
    t0 = time.monotonic()
    h = b.provision(_req(timeout_s=7200))
    assert time.monotonic() - t0 < 2
    # The fixture is a replica reported "STARTING," with no node, which is how
    # the scheduler reports one it has not placed -- this test's own word for
    # it is Unschedulable. An unplaced replica is the queue, not a boot, so
    # that it may be waited out against the placement bound rather than killed
    # by the provisioning one (lease-d842065cf8a2, 2026-11-25).
    assert b.status(h) == BackendState.PENDING
    assert any(c[1] == "submit" for c in tr.calls)
    assert not any(c[1] in ("stop", "delete") for c in tr.calls)
    b.destroy(h)


def test_provision_failure_stops_not_deletes(identity: Path):
    tr = FakeTransport(
        get_body=(
            "09-18 11:00:00 [INFO] rjob job: Failed\n"
            "09-18 11:00:00 [INFO]   |- task t0: 1 replicas\n"
            "09-18 11:00:00 [INFO]        |- replica job-x: FAILED, gpu-host\n"
        )
    )
    root = identity.parent / "rsi-fail"
    root.mkdir()
    b = RjobRlaunchBackend(**rjob_site(
        transport=tr,
        identity_file=identity,
        ready_timeout_s=5,
        poll_interval_s=0.01,
        rsi_host_root=root,
    ))
    with pytest.raises(BackendError):
        b.provision(_req())
    assert any(c[1] == "stop" for c in tr.calls)
    assert not any(c[1] == "delete" for c in tr.calls)


def test_agent_cannot_set_gpfs_path(backend):
    b, tr = backend
    bad = (
        Mount(src="gpfs://gpfs1/account/rsi/test_mount", dst="/workspace/mount_space", read_only=False),
        Mount(src="gpfs://gpfs1/account/rsi", dst="/workspace/mount_space", read_only=False),
        Mount(src="/mnt/shared-storage-user/account", dst="/workspace/mount_space", read_only=False),
        Mount(src="gpfs://gpfs1/account/rsi/picked-by-agent", dst="/workspace/mount_space", read_only=False),
    )
    for mount in bad:
        with pytest.raises(BackendError, match="cannot set a GPFS path"):
            b.provision(_req(mounts=(mount,)))
    assert tr.calls == []
    assert list(b._rsi_host_root.iterdir()) == []


def test_reject_mounts_allows_only_the_directory_this_call_created(backend):
    b, _ = backend
    name = b._create_platform_rsi_dir()
    mount = b._platform_rsi_mount(name)
    b._reject_mounts((mount,), platform_name=name)
    with pytest.raises(BackendError, match="cannot set a GPFS path"):
        b._reject_mounts((mount,))
    with pytest.raises(BackendError, match="cannot set a GPFS path"):
        b._reject_mounts(
            (Mount(src=f"{RJOB_SITE['rsi_gpfs_prefix']}/test_mount", dst=RSI_MOUNT_DST, read_only=False),),
            platform_name=name,
        )


def _role_req(role: Role, **kw):
    return ResolvedLease(
        id=new_lease_id(),
        spec=LeaseSpec(
            role=role,
            image=kw.pop("image", "registry.example/img:1"),
            timeout_s=kw.pop("timeout_s", 60),
            gpu=kw.pop("gpu", 1),
            **kw,
        ),
        policy=Policy(
            network=NetworkMode.OPEN,
            allow_session=True,
            mounts=(),
        ),
        requester=Requester.AGENT,
        task_id="t",
        run_id="r",
    )


def test_ensure_platform_rsi_dir_then_train_remounts(backend):
    b, tr = backend
    name = b.ensure_platform_rsi_dir()
    assert (b._rsi_host_root / name).is_dir()
    kids0 = sorted(p.name for p in b._rsi_host_root.iterdir())
    h = b.provision(_role_req(Role.TRAIN, gpu=1))
    submit = next(c for c in tr.calls if c[1] == "submit")
    mount = next(p for p in submit if p.startswith("--mount="))
    assert f"{RJOB_SITE['rsi_gpfs_prefix']}/{name}:{RSI_MOUNT_DST}" in mount
    kids1 = sorted(p.name for p in b._rsi_host_root.iterdir())
    assert kids1 == kids0
    b.destroy(h)
    assert not any(c[1] == "delete" for c in tr.calls)


@pytest.mark.skipif(__import__("os").name != "posix", reason="POSIX permission contract")
def test_workspace_mode_overrides_umask_only_for_fresh_directories(tmp_path):
    import os
    import stat
    backend = RjobRlaunchBackend(**rjob_site(rsi_host_root=tmp_path, workspace_mode=0o777))
    previous = os.umask(0o077)
    try:
        name = backend.ensure_platform_rsi_dir()
        assert stat.S_IMODE((tmp_path / name).stat().st_mode) == 0o777
        backend.ensure_platform_rsi_dir("named-workspace")
        assert stat.S_IMODE((tmp_path / "named-workspace").stat().st_mode) == 0o777
    finally:
        os.umask(previous)
    existing = tmp_path / "existing"
    existing.mkdir(mode=0o700)
    backend.ensure_platform_rsi_dir("existing")
    assert stat.S_IMODE(existing.stat().st_mode) == 0o700
    link = tmp_path / "linked"
    link.symlink_to(existing, target_is_directory=True)
    with pytest.raises(BackendError, match="ordinary directory"):
        backend.ensure_platform_rsi_dir("linked")


@pytest.mark.parametrize("mode", [True, -1, 0o1777, "777"])
def test_workspace_mode_rejects_invalid_config(mode):
    with pytest.raises(ValueError, match="workspace_mode"):
        RjobRlaunchBackend(**rjob_site(workspace_mode=mode))


def test_train_and_infer_remount_existing_not_new_child(backend):
    b, tr = backend
    h1 = b.provision(_role_req(Role.TRAIN, gpu=1))
    submit1 = next(c for c in tr.calls if c[1] == "submit")
    mount1 = next(p for p in submit1 if p.startswith("--mount="))
    kids1 = sorted(p.name for p in b._rsi_host_root.iterdir())
    assert len(kids1) == 1
    tr.calls.clear()
    h2 = b.provision(_role_req(Role.INFER, gpu=1))
    submit2 = next(c for c in tr.calls if c[1] == "submit")
    mount2 = next(p for p in submit2 if p.startswith("--mount="))
    kids2 = sorted(p.name for p in b._rsi_host_root.iterdir())
    assert kids2 == kids1
    assert mount2 == mount1
    b.destroy(h1)
    b.destroy(h2)


def test_worker_still_creates_new_child(backend):
    b, tr = backend
    h1 = b.provision(_role_req(Role.TRAIN, gpu=1))
    kids1 = sorted(p.name for p in b._rsi_host_root.iterdir())
    tr.calls.clear()
    h2 = b.provision(_req(gpu=0))  # default WORKER
    kids2 = sorted(p.name for p in b._rsi_host_root.iterdir())
    assert len(kids2) == 2
    assert kids1[0] in kids2
    b.destroy(h1)
    b.destroy(h2)


def test_a_failed_artifact_stream_names_the_exit_code_and_the_reason():
    """The exit code separates an ssh failure (255) from a failure in the unit.

    Three runs died together on 2026-11-01 reporting only "control-plane
    diagnostics required", and the 255 that identified the transport as the
    cause had to be recovered from compute_device.jsonl afterwards.
    """
    from multivac_rsi.compute.backend import BackendError
    from multivac_rsi.compute.backends.rjob_rlaunch import RjobRlaunchBackend

    result = ExecResult(exit_code=255, stdout="", stderr="ssh: connect to host ... broken pipe",
                        duration_s=0.4)
    with pytest.raises(BackendError) as caught:
        RjobRlaunchBackend._stream_result(result)
    message = str(caught.value)
    assert "255" in message
    assert "broken pipe" in message


def test_an_artifact_stream_refused_by_the_boundary_keeps_its_own_type():
    """The reason tail must not swallow the cases that have a specific type."""
    from multivac_rsi.compute.backends.rjob_rlaunch import RjobRlaunchBackend
    from multivac_rsi.compute.lease import LeaseRejected

    refused = ExecResult(exit_code=1, stdout="", stderr="permission denied", duration_s=0.1)
    with pytest.raises(LeaseRejected):
        RjobRlaunchBackend._stream_result(refused)

    missing = ExecResult(exit_code=1, stdout="", stderr="no such file or directory",
                         duration_s=0.1)
    with pytest.raises(FileNotFoundError):
        RjobRlaunchBackend._stream_result(missing)


def test_the_submit_asks_for_the_groups_private_machines_by_default(backend):
    """The default is a real scheduling constraint, not a formality.

    When the charged group's private pool is empty the scheduler answers
    "0/1936 nodes are unavailable ... node selector does not match node labels"
    and the pod queues indefinitely. That makes this flag's presence worth
    asserting: it is the whole reason such a pod never starts.
    """
    b, tr = backend
    h = b.provision(_req(gpu=1))
    submit = next(c for c in tr.calls if c[1] == "submit")
    assert "--private-machine=group" in submit
    b.destroy(h)


def test_a_configured_namespace_reaches_the_submit_and_every_observation(
        identity, tmp_path, monkeypatch):
    """Both halves, because either one alone is a silent hang.

    Only ``submit`` takes ``--namespace``; ``get``/``logs``/``stop`` resolve the
    namespace from ``KUBEBRAIN_NAMESPACE``. Submitting into a namespace while
    observing in the default one creates a job the adapter cannot see, which
    looks exactly like a pod that never starts.
    """
    tr = FakeTransport()
    root = tmp_path / "rsi"
    root.mkdir()
    b = RjobRlaunchBackend(**rjob_site(
        transport=tr,
        identity_file=identity,
        ready_timeout_s=5,
        poll_interval_s=0.05,
        rsi_host_root=root,
        namespace="fixture-other-namespace",
    ))
    monkeypatch.setattr(b, "_channel_for", lambda _: SimpleNamespace(
        run=lambda *args, **kwargs: ExecResult(0, "", "", 0), close=lambda: None))
    h = b.provision(_req(gpu=1))
    b.destroy(h)

    submit = next(c for c in tr.calls if c[1] == "submit")
    assert "--namespace=fixture-other-namespace" in submit

    seen = set()
    for call, env in zip(tr.calls, tr.envs):
        if len(call) < 2 or call[0] != "rjob":
            continue
        seen.add(call[1])
        assert env is not None and env.get("KUBEBRAIN_NAMESPACE") == \
            "fixture-other-namespace", f"rjob {call[1]} observed without a namespace"
    # The lease really did read and release the job, not only create it.
    assert {"submit", "get"} <= seen
    assert seen & {"stop", "delete"}


def test_an_empty_namespace_emits_no_flag_and_sets_no_variable(
        identity, tmp_path, monkeypatch):
    """The default has to leave existing deployments byte-identical.

    Empty is the same escape ``private_machine`` uses: no flag on submit, and
    no ``KUBEBRAIN_NAMESPACE`` in the environment either, so the CLI keeps
    resolving the workspace's own namespace.
    """
    tr = FakeTransport()
    root = tmp_path / "rsi"
    root.mkdir()
    b = RjobRlaunchBackend(**rjob_site(
        transport=tr,
        identity_file=identity,
        ready_timeout_s=5,
        poll_interval_s=0.05,
        rsi_host_root=root,
    ))
    monkeypatch.setattr(b, "_channel_for", lambda _: SimpleNamespace(
        run=lambda *args, **kwargs: ExecResult(0, "", "", 0), close=lambda: None))
    h = b.provision(_req(gpu=1))
    b.destroy(h)

    submit = next(c for c in tr.calls if c[1] == "submit")
    assert not [part for part in submit if part.startswith("--namespace")]
    for env in tr.envs:
        assert env is None or "KUBEBRAIN_NAMESPACE" not in env


def test_a_namespace_that_would_be_mangled_on_the_wire_is_refused(
        identity, tmp_path):
    """A padded or split namespace reaches the CLI as something else."""
    root = tmp_path / "rsi"
    root.mkdir()
    for bad in (" fixture-ns", "fixture ns"):
        with pytest.raises(ValueError, match="whitespace"):
            RjobRlaunchBackend(**rjob_site(
                transport=FakeTransport(),
                identity_file=identity,
                rsi_host_root=root,
                namespace=bad,
            ))


def test_an_empty_private_machine_sends_no_node_constraint_at_all(
        identity, tmp_path, monkeypatch):
    """Empty is the escape: no flag, so the pod queues against every node.

    A gpu=0 solver job does not need a dedicated node, so this is how such a
    run keeps going while the private pool is unavailable.
    """
    tr = FakeTransport()
    root = tmp_path / "rsi"
    root.mkdir()
    b = RjobRlaunchBackend(**rjob_site(
        transport=tr,
        identity_file=identity,
        ready_timeout_s=5,
        poll_interval_s=0.05,
        rsi_host_root=root,
        private_machine="",
    ))
    monkeypatch.setattr(b, "_channel_for", lambda _: SimpleNamespace(
        run=lambda *args, **kwargs: ExecResult(0, "", "", 0), close=lambda: None))
    h = b.provision(_req(gpu=1))
    submit = next(c for c in tr.calls if c[1] == "submit")
    assert not [part for part in submit if part.startswith("--private-machine")]
    b.destroy(h)
