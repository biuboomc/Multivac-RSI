"""Every adapter as an SCP-Lab compute device: honest descriptors, upstream conformance, gateway records."""

from __future__ import annotations

import json
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

from rjob_site import rjob_site
from test_scp_compute_profile import _UPSTREAM_DESCRIPTOR, _UPSTREAM_STATE

from multivac_rsi.compute import scp_profile as profile
from multivac_rsi.compute.backend import NetworkMode, Policy, ResolvedLease, TransferCancelled, TransferControl
from multivac_rsi.compute.backends.docker import DockerSiblingBackend
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.backends.mock_pjlab import MockOpenSandboxBackend, MockRjobBackend
from multivac_rsi.compute.backends.rjob_rlaunch import RjobRlaunchBackend
from multivac_rsi.compute.device_runtime import RuntimeBackend
from multivac_rsi.compute.execution import ExecutionHandle, ExecutionObservation
from multivac_rsi.compute.lease import LeaseSpec, Requester, Role, new_lease_id
from multivac_rsi.compute.ssh_channel import SshSessionChannel, SshTarget
from multivac_rsi.host import Host

from conftest import make_task

ADAPTERS = {
    "local": lambda tmp: LocalProcessBackend(tmp / "units"),
    "docker": lambda tmp: DockerSiblingBackend(docker_bin=["docker"], detect=False),
    "mock-rjob": lambda tmp: MockRjobBackend(tmp / "rjob"),
    "mock-sandbox": lambda tmp: MockOpenSandboxBackend(tmp / "sbx"),
    "rjob": lambda tmp: RjobRlaunchBackend(**rjob_site()),
    "rjob-direct-ssh": lambda tmp: RjobRlaunchBackend(**rjob_site(direct_ssh_port=2222)),
}


def _accepted_lease(caps) -> ResolvedLease:
    """A lease the gateway's capability check would pass for this backend."""
    network = sorted(caps.network_modes, key=lambda mode: mode.value)[0]
    lease = ResolvedLease(id=new_lease_id(), spec=LeaseSpec(role=Role.ENV, image="img", timeout_s=60,
                                                           exclusive=caps.exclusive),
                          policy=Policy(network=network, env={"MULTIVAC_RSI_LEASE_ID": "x"} if caps.env_injection else {}),
                          requester=Requester.HOST, task_id="t", run_id="r")
    assert caps.unsupported(lease) == []
    return lease


@pytest.mark.parametrize("name", sorted(ADAPTERS))
def test_adapter_descriptor_is_honest_and_conforms(name, tmp_path):
    backend = ADAPTERS[name](tmp_path)
    caps = backend.capabilities()
    descriptor = profile.describe(f"dev-{name}", backend, options={"name": name})
    assert profile.validate(_UPSTREAM_DESCRIPTOR, profile.strip_extensions(descriptor, "descriptor")) == []
    by_id = {item["capability_id"]: item for item in descriptor["capabilities"]}
    supports = getattr(backend, "supports", lambda _: False)
    assert ("compute.ssh_grant" in by_id) == bool(caps.direct_ssh and hasattr(backend, "ssh_grant"))
    assert ("compute.execution_begin" in by_id) == bool(caps.tracked_executions)
    assert ("compute.session_entry" in by_id) == bool(caps.sessions and hasattr(backend, "machine_entry"))
    assert by_id["compute.copy_in"]["cancellation_supported"] == bool(supports("transfer_control"))
    for capability in descriptor["capabilities"]:
        schema = capability["input_schema"]
        json.dumps(schema)
        assert profile.annotated_paths(schema, "x-scp-resource") in ([("handle",)], [])
        missing = profile.validate(schema, {})
        assert all("missing" in error for error in missing)
    arguments = profile.lease_arguments(_accepted_lease(caps))
    assert profile.validate(by_id["compute.provision"]["input_schema"], arguments) == []
    assert descriptor["compute"]["direct_ssh"] == caps.direct_ssh


def test_rjob_direct_ssh_needs_a_site_port():
    assert not RjobRlaunchBackend(**rjob_site()).capabilities().direct_ssh
    assert RjobRlaunchBackend(**rjob_site(direct_ssh_port=2222)).capabilities().direct_ssh
    with pytest.raises(ValueError):
        RjobRlaunchBackend(**rjob_site(direct_ssh_port="2222"))


class _ShellChannel:
    """Host channel stand-in: ``sh -c <command>`` is what the unit's sshd runs."""

    def __init__(self, located="/opt/py/bin/python3"):
        self.located, self.calls = located, []

    def _ssh_base(self):
        return ["sh", "-c"]

    def run(self, argv, timeout_s):
        from multivac_rsi.compute.lease import ExecResult
        self.calls.append(argv)
        return ExecResult(0 if self.located else 1, (self.located or "") + "\n", "", 0.0)


def _rjob_unit(backend, channel, monkeypatch):
    from multivac_rsi.compute.backends.rjob_rlaunch import _Job
    backend._jobs["h1"] = _Job("job-1", "lease-1", time.time(), backend._default_image, 0)
    monkeypatch.setattr(backend, "_host_channel", lambda job: channel)
    return "h1"


def test_rjob_ssh_relay_is_one_quoted_command_through_the_unit_shell(monkeypatch):
    from test_direct_ssh import EchoServer
    echo = EchoServer()
    backend = RjobRlaunchBackend(**rjob_site(direct_ssh_port=echo.port, worker_python=sys.executable))
    tunnel = backend.open_ssh_tunnel(_rjob_unit(backend, _ShellChannel(), monkeypatch))
    try:
        tunnel.send(b"ssh-2.0 hello\n")
        assert tunnel.recv(64) == b"SSH-2.0 HELLO\n"
    finally:
        tunnel.close()


def test_rjob_ssh_relay_finds_the_unit_python_once(monkeypatch):
    backend = RjobRlaunchBackend(**rjob_site(direct_ssh_port=22))
    channel = _ShellChannel()
    h = _rjob_unit(backend, channel, monkeypatch)
    job = backend._job(h)
    assert backend._relay_python(job, channel) == backend._relay_python(job, channel) == "/opt/py/bin/python3"
    assert channel.calls == [["sh", "-lc", "command -v python3"]]
    missing = _ShellChannel(located=None)
    job.relay_python = None
    with pytest.raises(Exception, match="worker_python"):
        backend._relay_python(job, missing)


# ----------------------------------------------------------- gateway records
def test_gateway_calls_are_device_records_without_secret_values(tmp_path):
    host = Host.create(make_task(strict=False, train_gpu=0), LocalProcessBackend(tmp_path / "units"), tmp_path / "run")
    try:
        assert isinstance(host.gateway.backend, RuntimeBackend)
        client = host.agent_context().compute
        lease = client.request(LeaseSpec(role=Role.ENV, image="local", timeout_s=60))
        client.wait(lease, "READY", 10)
        result = client.exec(lease, ["sh", "-c", 'test "${#AGENT_VALUE}" -eq 12'], 30, {"AGENT_VALUE": "zz-private-1"})
        assert result.exit_code == 0
        client.release(lease)
        device = host.gateway.device
        records = [device.get(run_id) for run_id in list(device._runs)]
        kinds = [record["request"]["capability_id"] for record in records]
        assert {"compute.provision", "compute.exec", "compute.release"} <= set(kinds)
        assert all(record["status"] == "succeeded" for record in records)
        state = device.state()
        assert state["state"] == "idle" and state["observation"]["values"]["unreleased_resources"] == []
        assert profile.validate(_UPSTREAM_STATE, profile.strip_extensions(state, "state")) == []
        journal = (host.run_dir / "compute_device.jsonl").read_text()
        assert "zz-private-1" not in journal and "zz-private-1" not in json.dumps(records)
        assert '"compute.status"' not in journal  # queries are not journaled
    finally:
        host.close()


class _Tracking(LocalProcessBackend):
    def __init__(self, root):
        super().__init__(root)
        self.started = {}

    def capabilities(self):
        return replace(super().capabilities(), tracked_executions=True)

    def begin_execution(self, resource, request):
        if request.request_id not in self.started:
            self.started[request.request_id] = (ExecutionHandle("exec-" + request.request_id, request.sha256),
                                                self.exec(resource, list(request.argv), dict(request.env),
                                                          request.timeout_s))
        return self.started[request.request_id][0]

    def lookup_execution(self, resource, request_id):
        entry = self.started.get(request_id)
        return entry and entry[0]

    def observe_execution(self, resource, handle):
        return ExecutionObservation(handle, "completed", self.started[handle.id.removeprefix("exec-")][1])

    cancel_execution = observe_execution


def test_tracked_executions_are_device_records(tmp_path):
    host = Host.create(make_task(strict=False, train_gpu=0), _Tracking(tmp_path / "units"), tmp_path / "run")
    try:
        client = host.agent_context().compute
        lease = client.request(LeaseSpec(Role.TRAIN, "cpu", 60, gpu=0, cpu=1, mem_gb=1))
        client.wait(lease, "READY", 5)
        client.begin_execution(lease, "req-1", ["sh", "-c", "echo tracked"], 30)
        observed = client.observe_execution(lease, "req-1")
        assert observed.state == "completed" and observed.result.stdout.strip() == "tracked"
        kinds = [r["request"]["capability_id"] for r in map(host.gateway.device.get, list(host.gateway.device._runs))]
        assert "compute.execution_begin" in kinds and "compute.execution_observe" in kinds
        client.release(lease)
    finally:
        host.close()


# --------------------------------------------------- rjob transfer control
class _PipeChannel(SshSessionChannel):
    """The real controlled stream with a local command standing in for ssh."""

    def __init__(self, script):
        super().__init__(SshTarget(host="unit", user="root"))
        self._script = script

    def _ssh_base(self):
        return [sys.executable, "-c", self._script]


def test_ssh_stream_reports_progress_and_cancels(tmp_path):
    payload = tmp_path / "payload.tar"
    payload.write_bytes(b"x" * (3 << 20))
    seen = []
    sink = _PipeChannel("import sys; print(len(sys.stdin.buffer.read()), file=sys.stderr)")
    result = sink.run_io(["receive"], 60, input_path=payload,
                         control=TransferControl(progress=lambda done, total: seen.append((done, total))))
    assert result.exit_code == 0 and result.stderr.strip() == str(3 << 20)
    assert seen[0] == (0, 3 << 20) and seen[-1] == (3 << 20, 3 << 20)

    cancel = threading.Event()
    slow = _PipeChannel("import sys, time\nwhile True:\n    sys.stdout.buffer.write(b'y' * 65536)\n"
                        "    sys.stdout.flush()\n    time.sleep(0.05)")
    progress = []

    def note(done, total):
        progress.append(done)
        if done > 200_000:
            cancel.set()

    started = time.monotonic()
    with pytest.raises(TransferCancelled):
        slow.run_io(["pack"], 60, output_path=tmp_path / "out.tar",
                    control=TransferControl(cancelled=cancel.is_set, progress=note))
    assert time.monotonic() - started < 10 and progress[-1] > 200_000

    stalled = _PipeChannel("import time; time.sleep(30)")
    result = stalled.run_io(["pack"], 1, output_path=tmp_path / "late.tar", control=TransferControl())
    assert result.timed_out


def test_rjob_declares_transfer_control_only_for_the_confined_stream():
    assert RjobRlaunchBackend(**rjob_site()).supports("transfer_control")
    assert not RjobRlaunchBackend(**rjob_site(automount_service_account_token=True)).supports("transfer_control")


def test_mediated_session_commands_are_exec_records(tmp_path):
    host = Host.create(make_task(strict=False, train_gpu=0), LocalProcessBackend(tmp_path / "units"), tmp_path / "run")
    try:
        lease = host.gateway.request(LeaseSpec(role=Role.WORKER, image="local", timeout_s=60), Requester.HOST)
        host.gateway.wait(lease, "READY", 10)
        session = host.gateway.open_session(lease)
        assert session.run(["sh", "-c", "echo in-session"]).stdout.strip() == "in-session"
        device = host.gateway.device
        records = [device.get(r) for r in list(device._runs)]
        session_runs = [r for r in records if r["request"]["arguments"].get("channel")]
        assert len(session_runs) == 1 and session_runs[0]["request"]["capability_id"] == "compute.exec"
        assert session_runs[0]["completion_evidence"]["details"]["channel"] == "session"
        session.close()
        assert device._channels == {}
        host.gateway.release(lease)
    finally:
        host.close()
