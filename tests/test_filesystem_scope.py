"""Configured persistent writes must be constrained by the execution backend."""

from __future__ import annotations

import dataclasses
import subprocess

import pytest

from conftest import make_task
from multivac_rsi.compute.backend import BackendError, Mount, NetworkMode, Policy, ResolvedLease
from multivac_rsi.compute.backends.docker import DockerSiblingBackend, build_run_argv
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.lease import LeaseRejected, LeaseSpec, Requester, Role, new_lease_id
from multivac_rsi.host import Host
from multivac_rsi.spec import RolePolicySpec


def test_local_backend_rejects_required_filesystem_scope_before_execution(tmp_path):
    task = make_task(strict=False, train_gpu=0)
    roles = dict(task.roles)
    roles[Role.TRAIN] = dataclasses.replace(roles[Role.TRAIN], read_only_root=True, writable_paths=("/job", "/tmp"))
    task = dataclasses.replace(task, roles=roles)
    host = Host.create(task, LocalProcessBackend(tmp_path / "units"), tmp_path / "run")
    try:
        with pytest.raises(LeaseRejected) as denied:
            host.agent_context().compute.request(LeaseSpec(role=Role.TRAIN, image="local", timeout_s=30))
        assert denied.value.code == "capability"
        assert list((tmp_path / "units").iterdir()) == []
    finally:
        host.close()


def test_docker_provision_applies_frozen_role_filesystem_scope(tmp_path, monkeypatch):
    task = make_task(strict=False, train_gpu=0)
    roles = dict(task.roles)
    roles[Role.TRAIN] = dataclasses.replace(roles[Role.TRAIN], read_only_root=True, writable_paths=("/workspace", "/tmp"))
    backend = DockerSiblingBackend(docker_bin=["docker"], detect=False)
    invocations = []

    def daemon(argv, **kwargs):
        invocations.append(list(argv))
        if "run" in argv:
            return subprocess.CompletedProcess(argv, 0, "container-1\n", "")
        return subprocess.CompletedProcess(argv, 0, "running\n", "")

    monkeypatch.setattr(backend, "_run_cli", daemon)
    host = Host.create(dataclasses.replace(task, roles=roles), backend, tmp_path / "run")
    try:
        agent = host.agent_context().compute
        lease = agent.request(LeaseSpec(role=Role.TRAIN, image="trusted", timeout_s=30))
        run = next(argv for argv in invocations if "run" in argv)
        assert "--read-only" in run
        temp_mounts = [run[index + 1] for index, value in enumerate(run[:-1]) if value == "--tmpfs"]
        assert set(temp_mounts) == {"/workspace:rw,nosuid,nodev", "/tmp:rw,nosuid,nodev"}
        public = host.workspace / "solver.py"
        public.write_text("print(42)", encoding="utf-8")
        before = len(invocations)
        for destination in ("/etc/solver.py", "/workspace/../etc/solver.py", "relative.py"):
            with pytest.raises(LeaseRejected):
                agent.put(lease, public, destination)
        assert len(invocations) == before
        agent.put(lease, public, "/workspace/solver.py")
        assert "cp" in invocations[-1]
        assert invocations[-1][-1] == "container-1:/workspace/solver.py"
    finally:
        host.close()


@pytest.mark.parametrize("paths", [("/",), ("relative",), ("/workspace/../etc",), ("/proc",), ("/job", "/job"), ("/job:rw",), ("//proc",), (["/job"],)])
def test_filesystem_scope_rejects_unsafe_writable_roots(paths):
    with pytest.raises(ValueError):
        RolePolicySpec(read_only_root=True, writable_paths=paths)


def test_writable_scope_requires_readonly_root_and_covers_rw_mounts():
    with pytest.raises(ValueError):
        RolePolicySpec(writable_paths=("/job",))
    with pytest.raises(ValueError):
        RolePolicySpec(read_only_root=True, writable_paths=("/job",), rw_mounts=(Mount("/host/data", "/other", False),))


def test_filesystem_scope_rejects_noncanonical_mount_destination():
    with pytest.raises(ValueError):
        RolePolicySpec(read_only_root=True, writable_paths=("/job",), rw_mounts=(Mount("/host/data", "/job/../etc", False),))


def test_filesystem_scope_cannot_be_expanded_by_mutating_input_paths():
    paths = ["/job"]
    role = RolePolicySpec(read_only_root=True, writable_paths=paths)
    paths.append("/etc")
    assert role.writable_paths == ("/job",)


def test_task_spec_filesystem_scope_roundtrips():
    task = make_task(strict=False, train_gpu=0)
    roles = dict(task.roles)
    roles[Role.TRAIN] = dataclasses.replace(roles[Role.TRAIN], read_only_root=True, writable_paths=("/job",))
    scoped = dataclasses.replace(task, roles=roles)
    restored = type(task).from_dict(scoped.to_dict())
    assert restored.roles[Role.TRAIN].read_only_root is True
    assert restored.roles[Role.TRAIN].writable_paths == ("/job",)


def test_docker_refuses_whitelist_instead_of_using_unfiltered_bridge():
    backend = DockerSiblingBackend(docker_bin=["docker"], detect=False)
    request = ResolvedLease(
        id=new_lease_id(), spec=LeaseSpec(role=Role.TRAIN, image="trusted", timeout_s=30),
        policy=Policy(network=NetworkMode.WHITELIST, egress_whitelist=("model.example",)),
        requester=Requester.AGENT, task_id="task", run_id="run",
    )
    assert any("network=whitelist" in reason for reason in backend.capabilities().unsupported(request))
    with pytest.raises(BackendError, match="whitelist"):
        build_run_argv(sleep_s=60, docker_bin=["docker"], name="n", image="trusted", mem_gb=1,
                       cpu=1, network=NetworkMode.WHITELIST, env={})


def test_scoped_docker_rejects_unresolved_mount_instead_of_losing_workspace():
    with pytest.raises(BackendError, match="unresolved"):
        build_run_argv(sleep_s=60, docker_bin=["docker"], name="n", image="trusted", mem_gb=1,
                       cpu=1, network=NetworkMode.NONE, env={}, read_only_root=True,
                       writable_paths=("/workspace",), mounts=(Mount("workspace://", "/workspace", False),))
