"""Unit + optional integration tests for DockerSiblingBackend.

Most tests mock subprocess / inject docker_bin so they run without a daemon.
The integration test is skipped unless DOCKER_AVAILABLE is set *and* the CLI
can reach a daemon (see docker_available()).
"""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest

from multivac_rsi.compute.backend import (
    BackendError,
    BackendState,
    Mount,
    NetworkMode,
    Policy,
    ResolvedLease,
)
from multivac_rsi.compute.backends import get_backend
from multivac_rsi.compute.backends.docker import (
    DEFAULT_RUNNER_IMAGE,
    DockerSiblingBackend,
    build_cp_in_argv,
    build_cp_out_argv,
    build_exec_argv,
    build_inspect_status_argv,
    build_rm_argv,
    build_run_argv,
    default_runner_image,
    docker_available,
    map_docker_status,
    resolve_lease_image,
)
from multivac_rsi.compute.lease import LeaseSpec, Requester, Role, new_lease_id


# ---------------------------------------------------------------------------
# Pure argv / helpers (no daemon)
# ---------------------------------------------------------------------------

def test_build_run_argv_drops_caps_no_privileged_no_host_net():
    argv = build_run_argv(
        sleep_s=3600,
        docker_bin=["docker"],
        name="multivac-rsi-abc",
        image="multivac-rsi-agent-runner:full",
        mem_gb=4,
        cpu=1.5,
        network=NetworkMode.NONE,
        env={"MULTIVAC_RSI_ROLE": "worker"},
        mounts=(Mount("/tmp/data", "/job/data", True),),
        gpu=0,
    )
    assert argv[:3] == ["docker", "run", "-d"]
    assert "--privileged" not in argv
    assert "--network" in argv and argv[argv.index("--network") + 1] == "none"
    assert "host" not in argv  # never --network=host
    assert "--cap-drop" in argv and argv[argv.index("--cap-drop") + 1] == "ALL"
    assert "--security-opt" in argv and "no-new-privileges" in argv
    assert "--entrypoint" in argv and argv[argv.index("--entrypoint") + 1] == "sleep"
    # The placeholder is finite: the sleep the caller bounded it to.
    assert argv[-2:] == ["multivac-rsi-agent-runner:full", "3600"]
    assert "--restart" not in argv
    assert "-e" in argv and "MULTIVAC_RSI_ROLE=worker" in argv
    assert "-v" in argv and "/tmp/data:/job/data:ro" in argv
    joined = " ".join(argv)
    assert "docker.sock" not in joined


def test_build_run_argv_open_skips_host_network():
    argv = build_run_argv(
        sleep_s=3600,
        docker_bin=["sudo", "-n", "docker"],
        name="n",
        image="img",
        mem_gb=2,
        cpu=1.0,
        network=NetworkMode.OPEN,
        env={},
    )
    assert argv[0:3] == ["sudo", "-n", "docker"]
    assert "--network" not in argv  # unrestricted default bridge, explicitly OPEN
    assert "--gpus" not in argv


def test_build_run_argv_gpu_flag():
    argv = build_run_argv(
        sleep_s=3600,
        docker_bin=["docker"],
        name="n",
        image="img",
        mem_gb=2,
        cpu=1.0,
        network=NetworkMode.OPEN,
        env={},
        gpu=2,
    )
    assert "--gpus" in argv and argv[argv.index("--gpus") + 1] == "2"


def test_build_run_argv_skips_uri_mounts():
    argv = build_run_argv(
        sleep_s=3600,
        docker_bin=["docker"],
        name="n",
        image="img",
        mem_gb=1,
        cpu=1.0,
        network=NetworkMode.OPEN,
        env={},
        mounts=(Mount("vault://heval", "/heval", True), Mount("archive://x", "/a", True)),
    )
    assert "-v" not in argv


def test_build_exec_cp_rm_inspect_argv():
    assert build_exec_argv(
        docker_bin=["docker"],
        container_id="cid",
        argv=["python", "-c", "print(1)"],
        env={"A": "1"},
    ) == ["docker", "exec", "-w", "/workspace", "-e", "A=1", "cid", "python", "-c", "print(1)"]
    assert build_cp_in_argv(docker_bin=["docker"], container_id="c", src="/a", dst="/b") == [
        "docker", "cp", "/a", "c:/b",
    ]
    assert build_cp_out_argv(docker_bin=["docker"], container_id="c", src="/a", dst="/out") == [
        "docker", "cp", "c:/a", "/out",
    ]
    assert build_rm_argv(docker_bin=["docker"], container_id="c") == ["docker", "rm", "-f", "c"]
    assert "inspect" in build_inspect_status_argv(docker_bin=["docker"], container_id="c")


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("running", BackendState.RUNNING),
        ("created", BackendState.STARTING),
        ("exited", BackendState.EXITED),
        ("dead", BackendState.EXITED),
        ("removing", BackendState.GONE),
        ("", BackendState.GONE),
        ("weird", BackendState.GONE),
    ],
)
def test_map_docker_status(raw, expected):
    assert map_docker_status(raw) == expected


def test_resolve_lease_image_prefers_spec(monkeypatch):
    monkeypatch.setenv("RSI_RUNNER_IMAGE", "from-env:tag")
    assert resolve_lease_image("spec:image") == "spec:image"
    assert resolve_lease_image("") == "from-env:tag"
    monkeypatch.delenv("RSI_RUNNER_IMAGE", raising=False)
    assert resolve_lease_image("") == DEFAULT_RUNNER_IMAGE
    assert default_runner_image() == DEFAULT_RUNNER_IMAGE


def test_get_backend_docker_factory():
    b = get_backend("docker", docker_bin=["docker"], detect=False, max_gpu=0)
    assert isinstance(b, DockerSiblingBackend)
    caps = b.capabilities()
    assert caps.name == "docker-sibling"
    assert caps.measures_gpu_time is False
    assert caps.measures_gpu_idle is False
    assert NetworkMode.NONE in caps.network_modes


# ---------------------------------------------------------------------------
# State machine with mocked CLI
# ---------------------------------------------------------------------------

def _resolved(image: str = "multivac-rsi-agent-runner:full", network=NetworkMode.OPEN) -> ResolvedLease:
    spec = LeaseSpec(role=Role.WORKER, image=image, timeout_s=60, cpu=1.0, mem_gb=2, gpu=0)
    return ResolvedLease(
        id=new_lease_id(),
        spec=spec,
        policy=Policy(network=network, env={"MULTIVAC_RSI_TEST": "1"}, allow_session=True),
        requester=Requester.HOST,
        task_id="t",
        run_id="r",
    )


def test_provision_exec_destroy_state_machine_mocked():
    backend = DockerSiblingBackend(docker_bin=["docker"], detect=False)

    def fake_run(argv, **kwargs):
        cmd = argv
        # strip to docker subcommand
        if "run" in cmd:
            return MagicMock(returncode=0, stdout="deadbeefcid\n", stderr="")
        if "inspect" in cmd:
            return MagicMock(returncode=0, stdout="running\n", stderr="")
        if "exec" in cmd:
            return MagicMock(returncode=0, stdout="ok\n", stderr="")
        if "rm" in cmd:
            return MagicMock(returncode=0, stdout="", stderr="")
        if "cp" in cmd:
            return MagicMock(returncode=0, stdout="", stderr="")
        if "logs" in cmd:
            return MagicMock(returncode=0, stdout="logline\n", stderr="")
        return MagicMock(returncode=1, stdout="", stderr="unexpected")

    with patch("multivac_rsi.compute.backends.docker.subprocess.run", side_effect=fake_run):
        h = backend.provision(_resolved())
        assert h.startswith("docker-")
        assert backend.status(h) == BackendState.RUNNING
        # exec uses subprocess.run directly as well
        res = backend.exec(h, ["echo", "hi"], {"A": "1"}, timeout_s=10)
        assert res.exit_code == 0 and "ok" in res.stdout
        usage = backend.usage(h)
        assert usage.wall_s is not None and usage.wall_s >= 0
        assert usage.gpu_s is None  # stubbed / honest
        rep = backend.destroy(h)
        assert rep.final_state == BackendState.GONE
        assert backend.status(h) == BackendState.GONE


def test_provision_failure_raises_backend_error():
    backend = DockerSiblingBackend(docker_bin=["docker"], detect=False)

    def fake_run(argv, **kwargs):
        return MagicMock(returncode=125, stdout="", stderr="image not found")

    with patch("multivac_rsi.compute.backends.docker.subprocess.run", side_effect=fake_run):
        with pytest.raises(BackendError, match="docker run failed"):
            backend.provision(_resolved())


def test_provision_binds_retained_host_workspace_for_configured_worker(tmp_path):
    """A configured task can seed a Host-visible, worker-writable child mount."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    backend = DockerSiblingBackend(
        docker_bin=["docker"],
        detect=False,
        workspace_root=run_dir,
        workspace_mount="/workspace/mount_space",
    )
    run_argv: list[str] = []

    def fake_run(argv, **kwargs):
        if "run" in argv:
            run_argv.extend(argv)
            return MagicMock(returncode=0, stdout="deadbeefcid\n", stderr="")
        if "rm" in argv:
            return MagicMock(returncode=0, stdout="", stderr="")
        return MagicMock(returncode=1, stdout="", stderr="unexpected")

    with patch("multivac_rsi.compute.backends.docker.subprocess.run", side_effect=fake_run):
        handle = backend.provision(_resolved())
        workspace = backend.host_mount_path(handle)
        assert workspace.parent == run_dir.resolve()
        assert workspace.is_dir()
        assert backend.agent_mount_path(handle) == "/workspace/mount_space"
        assert f"{workspace}:/workspace/mount_space:rw" in run_argv
        backend.destroy(handle)

    # Evaluation and the final frozen candidate outlive the worker container.
    assert workspace.is_dir()


def test_workspace_mapping_rejects_relative_host_root():
    with pytest.raises(ValueError, match="workspace_root must be an absolute"):
        DockerSiblingBackend(docker_bin=["docker"], detect=False, workspace_root="relative")


def test_copy_out_missing_maps_to_file_not_found(tmp_path):
    backend = DockerSiblingBackend(docker_bin=["docker"], detect=False)
    # Seed a fake unit without going through provision.
    from multivac_rsi.compute.backend import Handle
    from multivac_rsi.compute.backends.docker import _Unit
    import time

    h = Handle("docker-test")
    backend._units[h] = _Unit(
        container_id="cid", name="n", image="img", created=time.monotonic()
    )

    def fake_run(argv, **kwargs):
        if "cp" in argv:
            return MagicMock(returncode=1, stdout="", stderr="Error: No such container:path: cid:/missing")
        return MagicMock(returncode=0, stdout="", stderr="")

    with patch("multivac_rsi.compute.backends.docker.subprocess.run", side_effect=fake_run):
        with pytest.raises(FileNotFoundError):
            backend.copy_out(h, "/missing", str(tmp_path / "out"))


def test_detect_docker_argv_tries_sudo(monkeypatch):
    calls: list[list[str]] = []

    def fake_run(argv, **kwargs):
        calls.append(list(argv))
        if argv[:2] == ["sudo", "-n"]:
            return MagicMock(returncode=0, stdout="24.0\n", stderr="")
        raise FileNotFoundError("docker")

    with patch("multivac_rsi.compute.backends.docker.subprocess.run", side_effect=fake_run):
        from multivac_rsi.compute.backends.docker import detect_docker_argv

        assert detect_docker_argv() == ["sudo", "-n", "docker"]
    assert calls[0][0] == "docker"
    assert calls[1][:2] == ["sudo", "-n"]


def test_open_channel_runs_via_exec():
    backend = DockerSiblingBackend(docker_bin=["docker"], detect=False)
    from multivac_rsi.compute.backend import Handle
    from multivac_rsi.compute.backends.docker import _Unit
    import time

    h = Handle("docker-ch")
    backend._units[h] = _Unit(
        container_id="cid",
        name="n",
        image="img",
        created=time.monotonic(),
        state=BackendState.RUNNING,
        policy_env={"P": "1"},
    )

    with patch.object(backend, "exec") as ex:
        from multivac_rsi.compute.lease import ExecResult

        ex.return_value = ExecResult(0, "hi\n", "", 0.01)
        ch = backend.open_channel(h)
        r = ch.run(["python", "-c", "print('hi')"], 30)
        assert r.ok
        ex.assert_called_once()
        ch.close()


# ---------------------------------------------------------------------------
# Integration (optional)
# ---------------------------------------------------------------------------

_docker_ok = docker_available()
_want_integration = os.environ.get("DOCKER_AVAILABLE", "").lower() in {"1", "true", "yes"}


@pytest.mark.skipif(
    not (_want_integration and _docker_ok),
    reason="set DOCKER_AVAILABLE=1 with a working docker daemon to run",
)
def test_integration_provision_exec_copy_destroy(tmp_path):
    """Real daemon smoke: sleep container, exec, copy round-trip, destroy.

    Uses a tiny public image if RSI_RUNNER_IMAGE / agent-runner is absent —
    prefer python:3.12-slim for CI without the full runner image.
    """
    image = os.environ.get("RSI_INTEGRATION_IMAGE") or os.environ.get(
        "RSI_RUNNER_IMAGE", "python:3.12-slim"
    )
    backend = DockerSiblingBackend(default_image=image)
    h = None
    try:
        h = backend.provision(_resolved(image=image, network=NetworkMode.NONE))
        assert backend.status(h) == BackendState.RUNNING
        r = backend.exec(h, ["python", "-c", "print(40+2)"], {}, timeout_s=30)
        assert r.exit_code == 0 and "42" in r.stdout
        src = tmp_path / "payload.txt"
        src.write_text("sibling-ok", encoding="utf-8")
        backend.copy_in(h, str(src), "/tmp/payload.txt")
        out = tmp_path / "out"
        backend.copy_out(h, "/tmp/payload.txt", str(out))
        assert (out / "payload.txt").read_text(encoding="utf-8") == "sibling-ok"
    finally:
        if h is not None:
            backend.destroy(h)
            assert backend.status(h) == BackendState.GONE


def test_write_normalized_tar_normalizes_uid_gid_and_owner_permissions(tmp_path):
    import io
    import tarfile
    from multivac_rsi.compute.backends.docker import _write_normalized_tar

    src_dir = tmp_path / "inst"
    src_dir.mkdir()
    script = src_dir / "run.sh"
    script.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    script.chmod(0o555)
    readonly = src_dir / "data.txt"
    readonly.write_text("hello", encoding="utf-8")
    readonly.chmod(0o444)

    buf = io.BytesIO()
    _write_normalized_tar(src_dir, arcname="inst", uid=0, gid=0, stream=buf)
    with tarfile.open(fileobj=buf, mode="r") as tar:
        members = {m.name: m for m in tar.getmembers()}
    assert set(members) == {"inst", "inst/run.sh", "inst/data.txt"}
    for m in members.values():
        assert m.uid == 0 and m.gid == 0
        assert m.uname == "" and m.gname == ""
    assert (members["inst"].mode & 0o700) == 0o700
    assert (members["inst/run.sh"].mode & 0o700) == 0o700
    assert (members["inst/data.txt"].mode & 0o600) == 0o600


def test_copy_in_streams_normalized_tar_for_container_runtime_uid(tmp_path):
    import io
    import tarfile
    import time
    from multivac_rsi.compute.backend import Handle
    from multivac_rsi.compute.backends.docker import _Unit, build_cp_in_stream_argv

    backend = DockerSiblingBackend(docker_bin=["docker"], detect=False)
    h = Handle("docker-norm")
    backend._units[h] = _Unit(
        container_id="cid123", name="n", image="img", created=time.monotonic(),
        state=BackendState.RUNNING,
    )
    src = tmp_path / "inst"
    src.mkdir()
    (src / "a.txt").write_text("payload", encoding="utf-8")

    seen_calls: list[list[str]] = []
    captured_members: list[tarfile.TarInfo] = []

    def fake_run(argv, **kwargs):
        seen_calls.append(list(argv))
        if "exec" in argv and "id -u; id -g" in " ".join(argv):
            return MagicMock(returncode=0, stdout="10001\n10001\n", stderr="")
        if "cp" in argv and "-" in argv:
            with tarfile.open(fileobj=io.BytesIO(kwargs["stdin"].read()), mode="r") as tar:
                captured_members.extend(tar.getmembers())
            return MagicMock(returncode=0, stdout="", stderr="")
        return MagicMock(returncode=0, stdout="", stderr="")

    with patch("multivac_rsi.compute.backends.docker.subprocess.run", side_effect=fake_run):
        backend.copy_in(h, str(src), "/job/instances/a")
        backend.copy_in(h, str(src), "/job/instances/b")

    assert build_cp_in_stream_argv(
        docker_bin=["docker"], container_id="cid123", dst_parent="/job/instances"
    ) in seen_calls
    assert sum(1 for c in seen_calls if "id -u; id -g" in " ".join(c)) == 1
    assert captured_members
    assert all(m.uid == 10001 and m.gid == 10001 for m in captured_members)
