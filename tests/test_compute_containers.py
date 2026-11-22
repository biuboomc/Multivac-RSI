"""Nested containers are an optional device capability, plugged in by a separate backend.

``rjob-container`` is loaded the way a third-party device is (a ``module:attr``
plugin reference) and declares ``kvm``/``container`` plus
``compute.container.*``. The gateway lets only the Host call a declared
capability, and only on its own lease's handle.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.compute import scp_profile
from multivac_rsi.compute.backend import BackendError
from multivac_rsi.compute.containers import (ContainerCommandError, LeaseContainers, NestedContainerOps,
                                        container_capabilities, redact)
from multivac_rsi.compute.lease import ExecResult
from multivac_rsi.compute.resolver import ComputeBackendResolver
from multivac_rsi.plugin_reference import resolve

from rjob_site import rjob_site
from test_rjob_rlaunch import FakeTransport, _req

REFERENCE = "rjob-container = multivac_rsi.compute.backends.rjob_container:RjobContainerBackend"


def _ops(results=None):
    runs, puts, fetches, ensured = [], [], [], []

    def run(handle, argv, timeout_s, stdin_text):
        runs.append((handle, list(argv), stdin_text))
        return (results or {}).get(argv[1] if len(argv) > 1 else "", ExecResult(0, "out", "", 0.1))

    ops = NestedContainerOps(run, lambda h, src, dst: puts.append((h, src, dst)),
                             lambda h, src, dst: fetches.append((h, src, dst)),
                             staging_root="/tmp/rsi-nested", ensure_daemon=ensured.append)
    return ops, runs, puts, fetches, ensured


def test_staging_root_has_no_default():
    with pytest.raises(TypeError, match="staging_root"):
        NestedContainerOps(lambda *a: None, lambda *a: None, lambda *a: None)


def test_capabilities_are_declared_with_a_required_handle_and_trusted_host_paths():
    declared = {item["capability_id"]: item for item in container_capabilities()}
    assert set(declared) == {"compute.container." + name for name in ("run", "exec", "copy_in", "copy_out",
                                                                       "stop", "remove")}
    for item in declared.values():
        assert "handle" in item["input_schema"]["required"]
        assert item[scp_profile.DECLARED_BY_BACKEND] is True
    assert declared["compute.container.copy_in"]["input_schema"]["properties"]["src"]["x-scp-caller"] == "trusted"
    assert declared["compute.container.exec"]["input_schema"]["properties"]["input_text"]["x-scp-sensitive"]


def test_run_builds_a_bounded_docker_argv_in_the_unit():
    ops, runs, *_ , ensured = _ops()
    ops.call("compute.container.run", {"handle": "h", "name": "box", "image": "img", "cpus": 2, "mem_gb": 4,
                                       "pids_limit": 64, "network": "none", "devices": ["kvm"],
                                       "mounts": [{"src": "/workspace/b", "dst": "/bridge"}],
                                       "command": ["sleep", "9"]})
    assert ensured == ["h"]
    argv = runs[0][1]
    assert argv[:2] == ["docker", "run"] and "--device" in argv and "/dev/kvm" in argv
    assert "--network" in argv and argv[argv.index("--network") + 1] == "none"
    assert argv[-3:] == ["img", "sleep", "9"]


def test_exec_sends_stdin_and_never_puts_it_in_argv():
    ops, runs, *_ = _ops()
    ops.call("compute.container.exec", {"handle": "h", "name": "box", "argv": ["cat"], "input_text": "secret-in",
                                        "timeout_s": 5})
    handle, argv, stdin = runs[-1]
    assert "-i" in argv and "secret-in" not in " ".join(argv) and stdin == "secret-in"


def test_copy_in_stages_through_the_unit_and_always_cleans_up():
    ops, runs, puts, *_ = _ops(results={"cp": ExecResult(1, "", "no such container", 0.1)})
    body = ops.call("compute.container.copy_in", {"handle": "h", "name": "box", "src": "/host/x", "dst": "/in",
                                                  "contents": False})
    assert body["exit_code"] == 1
    staged = puts[0][2]
    assert staged.startswith("/tmp/rsi-nested/")
    assert runs[-1][1] == ["rm", "-rf", "--", staged.rsplit("/", 1)[0]]


def test_lease_containers_redact_real_secrets_and_remove_on_failure():
    calls = []

    def call(capability_id, **arguments):
        calls.append(capability_id)
        if capability_id.endswith("exec"):
            return {"exit_code": 2, "stdout": "", "stderr": "token=abcd-secret leaked"}
        return {"exit_code": 0}

    boxes = LeaseContainers(call, label="t")
    with pytest.raises(ContainerCommandError) as raised:
        with boxes.lease("box-1", "img", cpus=1, mem_gb=1):
            boxes.exec("box-1", ["false"], secrets=("abcd-secret",))
    assert "abcd-secret" not in str(raised.value) and "[REDACTED]" in str(raised.value)
    assert calls == ["compute.container.run", "compute.container.exec", "compute.container.remove"]
    assert not boxes.started
    assert redact("abc", ("abc",)) == "abc"  # too short to be a real secret


def test_on_lease_refuses_a_device_without_the_container_capabilities():
    from multivac_rsi.compute.devices import DeviceRequirementError
    compute = SimpleNamespace(device_capabilities=lambda: frozenset())
    with pytest.raises(DeviceRequirementError, match="compute.container.run"):
        LeaseContainers.on_lease(compute, "lease-1")


@pytest.fixture
def identity(tmp_path: Path) -> Path:
    path = tmp_path / "id_ed25519"
    path.write_text("fake-key\n", encoding="utf-8")
    return path


def _device(identity, tmp_path, **options):
    entry, = resolve("multivac_rsi.backends", (REFERENCE,))
    transport = FakeTransport()
    backend = ComputeBackendResolver({entry.name: entry.load()}).create({"backend": "rjob-container", "options": {
        **rjob_site(transport=transport, identity_file=identity, ready_timeout_s=5, poll_interval_s=0.05,
                    rsi_host_root=tmp_path / "rsi"),
        "devices": ["container", "kvm"], "privileged": True, **options}})
    return backend, transport


def test_the_device_is_plugged_in_through_a_plugin_reference(identity, tmp_path):
    backend, transport = _device(identity, tmp_path)
    caps = backend.capabilities()
    assert caps.name == "rjob-container" and caps.devices == frozenset({"container", "kvm"})
    descriptor = scp_profile.describe("d", backend)
    assert descriptor["model_id"] == "rjob-container" and descriptor["compute"]["devices"] == ["container", "kvm"]
    assert {"compute.container.run", "compute.exec"} <= {c["capability_id"] for c in descriptor["capabilities"]}
    (tmp_path / "rsi").mkdir()
    backend._channel_for = lambda _job: SimpleNamespace(run=lambda *a, **k: ExecResult(0, "", "", 0),
                                                        close=lambda: None)
    handle = backend.provision(_req())
    submitted = " ".join(next(call for call in transport.calls if call[1] == "submit"))
    assert "--privileged true" in submitted
    backend.destroy(handle)


def test_the_device_refuses_unsafe_declarations(identity, tmp_path):
    with pytest.raises(ValueError, match="kvm only for privileged"):
        _device(identity, tmp_path, privileged=False)
    with pytest.raises(ValueError, match="sets --privileged"):
        _device(identity, tmp_path, extra_submit_args=["--privileged", "true"])
    with pytest.raises(ValueError, match="dockerd_args must be a list of --flags"):
        _device(identity, tmp_path, dockerd_args="--storage-driver=vfs")
    with pytest.raises(ValueError, match="proc_runtime_writes"):
        _device(identity, tmp_path, proc_runtime_writes=True)
    backend, _ = _device(identity, tmp_path, devices=["container"])
    with pytest.raises(BackendError, match="does not offer"):
        backend.call_device_capability("compute.container.run", {"handle": "h", "devices": ["kvm"]})


def test_only_the_host_calls_a_declared_capability_and_only_on_its_lease(tmp_path, monkeypatch):
    from dataclasses import replace

    from conftest import make_task
    from multivac_rsi.compute.backends.local import LocalProcessBackend
    from multivac_rsi.compute.lease import LeaseSpec, Requester, Role
    from multivac_rsi.host import Host

    seen = []

    class Local(LocalProcessBackend):
        def capabilities(self):
            return replace(super().capabilities(), devices=frozenset({"container"}))

        def device_capabilities(self):
            return container_capabilities()

        def call_device_capability(self, capability_id, arguments):
            seen.append((capability_id, dict(arguments)))
            return {"exit_code": 0, "stdout": "", "stderr": "", "timed_out": False}

    task = make_task(strict=False, train_gpu=0)
    host = Host.create(task, Local(tmp_path / "units"), tmp_path / "run")
    try:
        compute = host.host_compute()
        assert "compute.container.run" in compute.device_capabilities()
        lease = compute.request(LeaseSpec(Role.WORKER, "img", 60))
        compute.wait(lease, timeout_s=30)
        compute.call_device_capability(lease, "compute.container.stop", name="box")
        assert seen[-1][0] == "compute.container.stop" and seen[-1][1]["handle"]
        with pytest.raises(Exception, match="handle"):
            compute.call_device_capability(lease, "compute.container.stop", name="box", handle="other")
        with pytest.raises(Exception, match="does not declare"):
            compute.call_device_capability(lease, "compute.container.teleport", name="box")
        agent = type(compute)(host.gateway, Requester.AGENT)
        with pytest.raises(Exception, match="Host"):
            agent.call_device_capability(lease, "compute.container.stop", name="box")
        compute.release(lease)
    finally:
        host.close()


def test_a_registry_credential_reaches_the_unit_only_on_stdin_and_is_fenced(identity, tmp_path):
    with pytest.raises(ValueError, match="registry_credential_file"):
        _device(identity, tmp_path, registry_credential_file=str(tmp_path / "missing.json"))
    credential = tmp_path / "docker-config.json"
    credential.write_text('{"auths": {"registry.test": {"auth": "c2VjcmV0LXZhbHVl"}}}', encoding="utf-8")
    backend, _ = _device(identity, tmp_path, registry_credential_file=str(credential))
    calls = []
    backend.run_trusted = lambda h, argv, timeout_s, stdin_text=None: (
        calls.append((list(argv), stdin_text)) or ExecResult(0, "", "", 0))
    backend._ensure_daemon("h")
    backend._ensure_daemon("h")  # once per unit
    assert len(calls) == 2
    argv, stdin = calls[1]
    assert "c2VjcmV0LXZhbHVl" not in " ".join(argv) and "c2VjcmV0LXZhbHVl" in stdin
    assert argv[-1] == "/var/lib/rsi-docker/client"  # inside the fenced daemon root


def test_every_daemon_endpoint_lives_in_one_fenced_root_outside_research_writes(identity, tmp_path):
    from multivac_rsi.compute.backends import rjob_container

    backend, _ = _device(identity, tmp_path, daemon_root="/var/lib/rsi-docker")
    assert list(backend._containers.docker_bin) == ["docker", "--config", "/var/lib/rsi-docker/client",
                                                    "-H", "unix:///var/lib/rsi-docker/docker.sock"]
    script = rjob_container._ENSURE_DAEMON
    for flag in ('--host="unix://$root/docker.sock"', '--exec-root="$root/exec"', '--data-root="$root/data"'):
        assert flag in script
    assert 'chown "$guard:$guard" "$root" && chmod 0700 "$root"' in script
    assert rjob_container.GUARD_UID != 0
    calls = []
    backend.run_trusted = lambda h, argv, timeout_s, stdin_text=None: (
        calls.append(list(argv)) or ExecResult(0, "", "", 0))
    backend._ensure_daemon("h")
    assert calls[0][4:6] == ["/var/lib/rsi-docker", str(rjob_container.GUARD_UID)]
    for unsafe in ("/tmp/docker", "/workspace", "relative", "/", "/var/../tmp/x"):
        with pytest.raises(ValueError, match="daemon_root"):
            _device(identity, tmp_path, daemon_root=unsafe)


def test_copies_stage_inside_the_fence_through_trusted_streams(identity, tmp_path):
    """Graders copied to a container never pass through a research-writable directory."""
    import subprocess

    backend, _ = _device(identity, tmp_path, daemon_root="/var/lib/rsi-docker")
    assert backend._containers.staging_root == "/var/lib/rsi-docker/staging"
    assert backend._containers._unit_put == backend._trusted_put
    assert backend._containers._unit_fetch == backend._trusted_fetch
    unit = tmp_path / "unit"  # stands in for the unit's filesystem
    calls = []

    def run_trusted_io(h, argv, timeout_s, *, input_path=None, output_path=None):
        calls.append(list(argv))
        argv = [part.replace("/var/lib/rsi-docker", str(unit)) for part in argv]
        with open(input_path or "/dev/null", "rb") as stdin, open(output_path or "/dev/null", "wb") as stdout:
            done = subprocess.run(argv, stdin=stdin, stdout=stdout, stderr=subprocess.PIPE)
        return ExecResult(done.returncode, "", done.stderr.decode(), 0)

    backend.run_trusted_io = run_trusted_io
    source = tmp_path / "gt"
    (source / "deep").mkdir(parents=True)
    (source / "deep/answer.txt").write_text("private\n")
    (unit / "staging/abc").mkdir(parents=True)
    backend._trusted_put("h", str(source), "/var/lib/rsi-docker/staging/abc/payload")
    assert (unit / "staging/abc/payload/deep/answer.txt").read_text() == "private\n"
    assert calls[-1][:2] == ["tar", "-x"] and calls[-1][-3] == "/var/lib/rsi-docker/staging/abc"
    back = tmp_path / "back"
    back.mkdir()
    backend._trusted_fetch("h", "/var/lib/rsi-docker/staging/abc/payload", str(back))
    assert (back / "payload/deep/answer.txt").read_text() == "private\n"
    (unit / "staging/abc/payload/link").symlink_to("/etc/passwd")
    with pytest.raises(BackendError, match="unsafe member"):
        backend._trusted_fetch("h", "/var/lib/rsi-docker/staging/abc/payload", str(tmp_path / "again"))


def test_staging_retries_a_dead_transport_but_not_a_unit_failure(identity, tmp_path, monkeypatch):
    """A transport that dies mid-stream is retried; the unit's own failure is reported at once."""
    import tarfile

    from multivac_rsi.compute.backends import rjob_container

    monkeypatch.setattr(rjob_container, "STAGING_BACKOFF_S", (0.0,))
    backend, _ = _device(identity, tmp_path, daemon_root="/var/lib/rsi-docker")
    source = tmp_path / "payload"
    source.mkdir()
    (source / "answer.txt").write_text("private\n")

    attempts = []

    def flaky(h, argv, timeout_s, *, input_path=None, output_path=None):
        attempts.append(list(argv))
        if len(attempts) == 1:
            return ExecResult(255, "", "kex_exchange_identification: read: Connection reset by peer\n", 0)
        return ExecResult(0, "", "", 0)

    backend.run_trusted_io = flaky
    backend._trusted_put("h", str(source), "/var/lib/rsi-docker/staging/abc/payload")
    assert len(attempts) == 2

    refusals = []

    def refuses(h, argv, timeout_s, *, input_path=None, output_path=None):
        refusals.append(list(argv))
        return ExecResult(2, "", "tar: /var/lib/rsi-docker/staging/abc: No space left on device\n", 0)

    backend.run_trusted_io = refuses
    with pytest.raises(BackendError, match="No space left on device"):
        backend._trusted_put("h", str(source), "/var/lib/rsi-docker/staging/abc/payload")
    assert len(refusals) == 1

    outs = []

    def flaky_out(h, argv, timeout_s, *, input_path=None, output_path=None):
        outs.append(list(argv))
        if len(outs) < rjob_container.STAGING_ATTEMPTS:
            return ExecResult(255, "", "ssh: handshake failed: read tcp 10.0.0.1:22: i/o timeout\n", 0)
        with tarfile.open(output_path, "w") as stream:
            stream.add(source, arcname="payload")
        return ExecResult(0, "", "", 0)

    backend.run_trusted_io = flaky_out
    back = tmp_path / "back"
    back.mkdir()
    backend._trusted_fetch("h", "/var/lib/rsi-docker/staging/abc/payload", str(back))
    assert len(outs) == rjob_container.STAGING_ATTEMPTS
    assert (back / "payload/answer.txt").read_text() == "private\n"

    # The archiver's own "Broken pipe" is not transport evidence: a file that
    # vanished under tar reads exactly like this, and retrying it three times
    # only delays the report.
    archiver = []

    def archiver_failure(h, argv, timeout_s, *, input_path=None, output_path=None):
        archiver.append(list(argv))
        return ExecResult(2, "", "tar: payload/answer.txt: File removed before we read it\n"
                                 "tar: write error: Broken pipe\n", 0)

    backend.run_trusted_io = archiver_failure
    with pytest.raises(BackendError, match="Broken pipe"):
        backend._trusted_put("h", str(source), "/var/lib/rsi-docker/staging/abc/payload")
    assert len(archiver) == 1
    # The same message with ssh's own line in it is still retried.
    assert rjob_container._transport_failure(
        ExecResult(2, "", "tar: write error: Broken pipe\nClient_loop: send disconnect: "
                          "Connection reset by peer\n", 0)) is True
    assert rjob_container._transport_failure(ExecResult(255, "", "", 0)) is True


def test_a_nested_container_without_a_command_sleeps_no_longer_than_its_unit(identity, tmp_path):
    """Placeholders must be finite, nested ones included."""
    (tmp_path / "rsi").mkdir(exist_ok=True)
    backend, transport = _device(identity, tmp_path)
    handle = backend.provision(_req(timeout_s=120))
    seen = []
    backend._containers.call = lambda capability_id, arguments: seen.append(dict(arguments)) or {"exit_code": 0}
    backend.call_device_capability("compute.container.run", {"handle": str(handle), "name": "box", "image": "img",
                                                             "cpus": 1, "mem_gb": 1, "network": "default"})
    submitted = " ".join(next(c for c in transport.calls if c[1] == "submit"))
    unit_sleep = int(submitted.rsplit("exec sleep ", 1)[1].split()[0])
    assert seen[-1]["command"] == ["sleep", str(unit_sleep)]
    sent = []
    LeaseContainers(lambda capability_id, **arguments: sent.append(arguments) or {"exit_code": 0},
                    label="t").start("box-2", "img", cpus=1, mem_gb=1)
    assert "command" not in sent[-1]
    with pytest.raises(ValueError, match="command"):
        _ops()[0].run_argv({"name": "x", "image": "img", "cpus": 1, "mem_gb": 1, "network": "default"})


def test_run_takes_read_only_mounts_plain_env_and_a_sibling_network():
    """A VM container: its disk read-only, its own settings, on a sibling's loopback."""
    ops, runs, *_ = _ops()
    ops.call("compute.container.run", {"handle": "h", "name": "vm", "image": "img", "cpus": 4, "mem_gb": 6,
                                       "network": "container:loop-1", "devices": ["kvm"],
                                       "mounts": [{"src": "/data/disk.qcow2", "dst": "/System.qcow2",
                                                   "read_only": True},
                                                  {"src": "/workspace/b", "dst": "/bridge"}],
                                       "env": {"USER_PORTS": "5000,9222", "NETWORK": "user"},
                                       "command": ["sleep", "9"]})
    argv = runs[0][1]
    assert argv[argv.index("--network") + 1] == "container:loop-1"
    volumes = [argv[index + 1] for index, part in enumerate(argv) if part == "--volume"]
    assert volumes == ["/data/disk.qcow2:/System.qcow2:ro", "/workspace/b:/bridge:rw"]
    environment = [argv[index + 1] for index, part in enumerate(argv) if part == "--env"]
    assert environment == ["NETWORK=user", "USER_PORTS=5000,9222"]
    declared = {item["capability_id"]: item for item in container_capabilities()}["compute.container.run"]
    properties = declared["input_schema"]["properties"]
    assert properties["env"]["x-scp-sensitive"] is True
    assert scp_profile.validate(declared["input_schema"], {
        "handle": "h", "name": "vm", "image": "img", "cpus": 1, "mem_gb": 1, "network": "container:loop-1",
        "env": {"A": "b"}, "mounts": [{"src": "/a", "dst": "/b", "read_only": True}]}) == []
    assert scp_profile.validate(declared["input_schema"], {
        "handle": "h", "name": "vm", "image": "img", "cpus": 1, "mem_gb": 1, "network": "bridge"})
    for bad in ({"network": "container:../x"}, {"network": "bridge"}, {"env": {"BAD NAME": "x"}},
                {"env": {"A": "nul\x00"}}):
        with pytest.raises(ValueError):
            ops.run_argv({"name": "x", "image": "img", "cpus": 1, "mem_gb": 1, "network": "default",
                          "command": ["true"], **bad})
    with pytest.raises(ValueError, match="network"):
        LeaseContainers(lambda capability_id, **arguments: {"exit_code": 0}).start("x", "img", cpus=1, mem_gb=1,
                                                                                  network="container:")


def test_removal_takes_the_containers_anonymous_volumes_with_it():
    ops, runs, *_ = _ops()
    ops.call("compute.container.remove", {"handle": "h", "name": "vm"})
    assert runs[-1][1] == ["docker", "rm", "-f", "-v", "vm"]
    sent = []
    boxes = LeaseContainers(lambda capability_id, **arguments: sent.append(arguments) or {"exit_code": 0})
    boxes.start("vm", "img", cpus=1, mem_gb=1, read_only_mounts=[("/d/disk", "/System.qcow2")],
                env={"NETWORK": "user"})
    assert sent[-1]["mounts"] == [{"src": "/d/disk", "dst": "/System.qcow2", "read_only": True}]
    assert sent[-1]["env"] == {"NETWORK": "user"}


def test_host_data_dirs_are_mounted_at_their_host_paths(identity, tmp_path):
    base = tmp_path / "gpfs-home"
    data = base / "source/vms/one"
    data.mkdir(parents=True)
    (tmp_path / "rsi").mkdir(exist_ok=True)
    gpfs = {"rsi_gpfs_prefix": None, "gpfs_host_base": str(base), "gpfs_uri_base": "gpfs://fs1/home",
            "rsi_host_root": base / "runs"}
    (base / "runs").mkdir()
    backend, transport = _device(identity, tmp_path, host_data_dirs=[str(data)], **gpfs)
    handle = backend.provision(_req())
    submitted = next(call for call in transport.calls if call[1] == "submit")
    assert "--mount=gpfs://fs1/home/source/vms/one:" + str(data) in submitted
    assert "host data dirs" in backend.capabilities().notes
    backend.destroy(handle)
    for unsafe, match in (([str(tmp_path)], "outside gpfs_host_base"), ([str(base)], "below gpfs_host_base"),
                          ([str(base / "missing")], "not a Host directory"), (["relative"], "plain absolute"),
                          (str(data), "a list")):
        with pytest.raises(ValueError, match=match):
            _device(identity, tmp_path, host_data_dirs=unsafe, **gpfs)
    with pytest.raises(ValueError, match="gpfs_host_base and gpfs_uri_base"):
        _device(identity, tmp_path, host_data_dirs=[str(data)])
    with pytest.raises(ValueError, match="host_data_dirs option"):
        _device(identity, tmp_path, extra_submit_args=["--mount=gpfs://x/y:/z"])


# -- hardening options (compute.container.run) --------------------------------

_SIM = {"handle": "h", "name": "sim-s1", "image": "img", "cpus": 1, "mem_gb": 2, "pids_limit": 128, "network": "none",
        "entrypoint": "", "add_hosts": [{"host": "simulator", "ip": "127.0.0.1"}], "read_only_rootfs": True,
        "tmpfs": [{"path": "/data", "size_mb": 16}, {"path": "/control", "size_mb": 1, "mode": "0700"}],
        "ulimits": {"nofile": {"soft": 4096, "hard": 4096}}, "cap_drop": ["ALL"], "no_new_privileges": True,
        "user": "65534:65534", "command": ["python3", "-I", "/opt/service/server.py"]}


def _run_schema():
    return {item["capability_id"]: item for item in container_capabilities()}["compute.container.run"]["input_schema"]


def test_hardening_options_are_declared_and_the_session_shapes_validate():
    agent = {"handle": "h", "name": "agent-s1", "image": "img", "cpus": 2, "mem_gb": 3, "pids_limit": 512,
             "network": "container:sim-s1", "entrypoint": "", "read_only_rootfs": True,
             "tmpfs": [{"path": "/work", "size_mb": 1024, "exec": True}, {"path": "/tmp", "size_mb": 256}],
             "ulimits": {"nofile": {"soft": 1024, "hard": 1024}}, "cap_drop": ["ALL"], "no_new_privileges": True}
    assert scp_profile.validate(_run_schema(), _SIM) == []
    assert scp_profile.validate(_run_schema(), agent) == []


@pytest.mark.parametrize("change", [
    {"ulimits": {"rtprio": {"soft": 1, "hard": 1}}},
    {"tmpfs": [{"path": "/data"}]},
    {"tmpfs": [{"path": "/data", "size_mb": 1, "mode": "x0700"}]},
    {"cap_drop": ["net_raw"]},
    {"user": "root;id"},
    {"add_hosts": [{"host": "-bad", "ip": "127.0.0.1"}]},
    {"cap_add": ["SYS_ADMIN"]},
    {"privileged": True},
])
def test_the_schema_refuses_bad_or_widening_options(change):
    assert scp_profile.validate(_run_schema(), {**_SIM, **change})


def test_hardening_becomes_docker_flags_before_the_image():
    ops, runs, *_ = _ops()
    ops.call("compute.container.run", dict(_SIM))
    argv = runs[0][1]
    image_at = argv.index("img")
    flags = argv[:image_at]
    assert "--entrypoint=" in flags
    assert flags[flags.index("--add-host") + 1] == "simulator:127.0.0.1"
    assert "--read-only" in flags
    tmpfs = [flags[i + 1] for i, item in enumerate(flags) if item == "--tmpfs"]
    assert tmpfs == ["/data:rw,nosuid,nodev,noexec,size=16m", "/control:rw,nosuid,nodev,noexec,size=1m,mode=0700"]
    assert flags[flags.index("--ulimit") + 1] == "nofile=4096:4096"
    assert flags[flags.index("--cap-drop") + 1] == "ALL"
    assert flags[flags.index("--security-opt") + 1] == "no-new-privileges"
    assert flags[flags.index("--user") + 1] == "65534:65534"
    assert argv[image_at:] == ["img", "python3", "-I", "/opt/service/server.py"]


def test_a_tmpfs_is_noexec_unless_asked_and_ipv6_hosts_are_bracketed():
    ops, runs, *_ = _ops()
    ops.call("compute.container.run", {**_SIM, "tmpfs": [{"path": "/work", "size_mb": 1024, "exec": True}],
                                       "add_hosts": [{"host": "sim.local", "ip": "::1"}]})
    argv = runs[0][1]
    assert argv[argv.index("--tmpfs") + 1] == "/work:rw,nosuid,nodev,exec,size=1024m"
    assert argv[argv.index("--add-host") + 1] == "sim.local:[::1]"


def test_without_hardening_options_the_argv_is_unchanged():
    ops, runs, *_ = _ops()
    ops.call("compute.container.run", {"handle": "h", "name": "box", "image": "img", "cpus": 2, "mem_gb": 4,
                                       "network": "none", "command": ["sleep", "9"]})
    assert runs[0][1] == ["docker", "run", "-d", "--name", "box", "--cpus", "2", "--memory", "4g",
                          "--network", "none", "img", "sleep", "9"]


@pytest.mark.parametrize("change, message", [
    ({"network": "container:sim-s0"}, "owns the network namespace"),
    ({"add_hosts": [{"host": "simulator", "ip": "not-an-ip"}]}, "not an IP address"),
    ({"tmpfs": [{"path": "/a,b", "size_mb": 1}]}, "without ':' or ','"),
    ({"tmpfs": [{"path": "/a", "size_mb": 0}]}, "whole size"),
    ({"tmpfs": [{"path": "/a", "size_mb": 1, "mode": "rwx"}]}, "octal"),
    ({"ulimits": {"nofile": {"soft": 9, "hard": 1}}}, "soft <= hard"),
    ({"ulimits": {"rtprio": {"soft": 1, "hard": 1}}}, "ulimit is one of"),
    ({"cap_drop": ["net_raw"]}, "upper-case"),
    ({"user": "a b"}, "name or id"),
    ({"entrypoint": "sh\n-c"}, "one line"),
])
def test_the_device_refuses_bad_hardening_without_the_gateway(change, message):
    ops, runs, *_ = _ops()
    with pytest.raises(ValueError, match=message):
        ops.call("compute.container.run", {**_SIM, **change})
    assert not any(argv[1:2] == ["run"] for _h, argv, _s in runs)


def test_lease_containers_pass_hardening_and_refuse_before_starting():
    from multivac_rsi.compute.containers import Tmpfs
    calls = []

    def call(capability_id, **arguments):
        calls.append((capability_id, arguments))
        return {"exit_code": 0}

    boxes = LeaseContainers(call)
    boxes.start("sim-s1", "img", cpus=1, mem_gb=2, network="none", entrypoint="",
                add_hosts={"simulator": "127.0.0.1"}, read_only_rootfs=True,
                tmpfs=(Tmpfs("/data", 16), Tmpfs("/control", 1, mode="0700")), ulimits={"nofile": 4096},
                cap_drop=("ALL",), no_new_privileges=True, user="65534:65534", command=["true"])
    sent = calls[0][1]
    assert sent["add_hosts"] == [{"host": "simulator", "ip": "127.0.0.1"}]
    assert sent["tmpfs"] == [{"path": "/data", "size_mb": 16, "exec": False},
                             {"path": "/control", "size_mb": 1, "exec": False, "mode": "0700"}]
    assert sent["ulimits"] == {"nofile": {"soft": 4096, "hard": 4096}}
    assert sent["entrypoint"] == "" and sent["user"] == "65534:65534" and sent["no_new_privileges"] is True
    assert scp_profile.validate(_run_schema(), {"handle": "h", **sent}) == []
    calls.clear()
    with pytest.raises(ValueError, match="owns the network namespace"):
        boxes.start("agent-s1", "img", cpus=2, mem_gb=3, network="container:sim-s1",
                    add_hosts={"simulator": "127.0.0.1"})
    assert calls == [] and boxes.started == frozenset({"sim-s1"})
