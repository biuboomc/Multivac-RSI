"""Detached tracked executions on the rjob backend, run for real on this machine.

The unit is replaced by a channel that runs the supervisor locally, so every
test here starts real processes: the supervisor double-forks, owns its command
and writes its record exactly as it does on a pod.
"""
import json
import os
import signal
import subprocess
import sys
import time

import pytest

from multivac_rsi.compute.backend import BackendError, BackendObservationError
from multivac_rsi.compute.backends.rjob_rlaunch import RjobRlaunchBackend
from multivac_rsi.compute.detached_exec import INACTIVITY_ENV
from multivac_rsi.compute.execution import ExecutionRequest
from multivac_rsi.compute.lease import ExecResult
from rjob_site import rjob_site


class LocalChannel:
    """A unit channel that runs each command on this machine."""
    calls = 0

    def run(self, argv, timeout_s, *, stdin_text=None):
        LocalChannel.calls += 1
        proc = subprocess.run(argv, input=stdin_text, capture_output=True, text=True, timeout=timeout_s)
        return ExecResult(proc.returncode, proc.stdout, proc.stderr, 0.0, False)

    def close(self):
        pass


class DeadChannel(LocalChannel):
    def run(self, argv, timeout_s, *, stdin_text=None):
        return ExecResult(255, "", "Connection to gateway closed by remote host.", 0.0, False)


@pytest.fixture
def backend(monkeypatch, tmp_path):
    b = RjobRlaunchBackend(**rjob_site())
    monkeypatch.setattr(b, "_job", lambda h: object())
    monkeypatch.setattr(b, "_wait_running", lambda job: None)
    monkeypatch.setattr(b, "_channel_for", lambda job: LocalChannel())
    monkeypatch.setattr(b, "_relay_python", lambda job, channel: sys.executable)
    monkeypatch.setattr(b, "_log", lambda job, line: None)
    b._process_boundary_policy = {**b._process_boundary_policy, "writable_roots": ["/workspace"]}
    b._detached_state_root = str(tmp_path / "exec")
    return b


def request(request_id, argv, *, env=None, timeout_s=60):
    return ExecutionRequest(request_id, tuple(argv), env or {}, timeout_s)


def wait_terminal(backend, handle, limit=30.0):
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        seen = backend.observe_execution("h", handle)
        if seen.terminal:
            return seen
        time.sleep(0.2)
    raise AssertionError("execution did not end")


def test_capability_is_declared_with_the_session_channel():
    assert RjobRlaunchBackend(**rjob_site()).capabilities().tracked_executions
    assert not RjobRlaunchBackend(**rjob_site(enable_sshd=False)).capabilities().tracked_executions


def test_begin_returns_while_the_command_runs_and_observe_reports_its_end(backend, tmp_path):
    release = tmp_path / "release"
    script = f"while [ ! -e {release} ]; do sleep 0.1; done; echo done; echo err >&2; exit 3"
    handle = backend.begin_execution("h", request("s1", ["sh", "-c", script]))
    # begin has returned and the command is still waiting for its release.
    assert backend.observe_execution("h", handle).state == "running"
    release.write_text("go")
    seen = wait_terminal(backend, handle)
    assert seen.state == "completed"
    assert (seen.result.exit_code, seen.result.stdout, seen.result.stderr) == (3, "done\n", "err\n")
    assert not seen.result.timed_out


def test_exported_environment_reaches_the_command_and_never_the_disk(backend, tmp_path):
    secret = "sk-test-" + "x" * 24
    handle = backend.begin_execution("h", request("s2", ["sh", "-c", "echo ${VISIBLE}"],
                                                  env={"VISIBLE": "shown", "API_KEY": secret}))
    seen = wait_terminal(backend, handle)
    assert seen.result.stdout == "shown\n"
    for path in (tmp_path / "exec").rglob("*"):
        if path.is_file():
            assert secret not in path.read_text(errors="replace")


def test_begin_is_idempotent_and_refuses_a_different_request_under_the_same_id(backend, tmp_path):
    marker = tmp_path / "count"
    argv = ["sh", "-c", f"echo x >> {marker}"]
    first = backend.begin_execution("h", request("s3", argv))
    again = backend.begin_execution("h", request("s3", argv))
    assert first == again
    wait_terminal(backend, first)
    assert marker.read_text() == "x\n"
    with pytest.raises(BackendError, match="different request"):
        backend.begin_execution("h", request("s3", ["true"]))


def test_lookup_never_starts_a_command(backend):
    assert backend.lookup_execution("h", "nothing-here") is None
    handle = backend.begin_execution("h", request("s4", ["true"]))
    assert backend.lookup_execution("h", "s4") == handle


def test_cancel_stops_the_whole_process_group(backend, tmp_path):
    child = tmp_path / "child.pid"
    handle = backend.begin_execution("h", request("s5", ["sh", "-c", f"sleep 300 & echo $! > {child}; wait"]))
    deadline = time.monotonic() + 10
    while not child.exists() and time.monotonic() < deadline:
        time.sleep(0.1)
    seen = backend.cancel_execution("h", handle)
    assert seen.state == "cancelled" and seen.result is None
    pid = int(child.read_text())
    time.sleep(0.5)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_wall_and_inactivity_bounds_are_applied_on_the_unit(backend):
    wall = wait_terminal(backend, backend.begin_execution("h", request("s6", ["sleep", "60"], timeout_s=2)))
    assert (wall.result.exit_code, wall.result.timed_out) == (124, True)
    assert "timed out" in wall.result.stderr
    quiet = wait_terminal(backend, backend.begin_execution("h", request(
        "s7", ["sh", "-c", "echo start; sleep 60"], env={INACTIVITY_ENV: "3", "A": "b"})))
    assert (quiet.result.exit_code, quiet.result.timed_out) == (124, True)
    assert quiet.result.stdout == "start\n" and "no progress" in quiet.result.stderr


def test_a_supervisor_that_dies_without_a_record_is_failed_not_running(backend, tmp_path):
    handle = backend.begin_execution("h", request("s8", ["sleep", "60"]))
    record = json.loads((tmp_path / "exec" / "s8" / "pid.json").read_text())
    os.killpg(record["pid"], signal.SIGKILL)
    os.kill(record["supervisor"], signal.SIGKILL)
    time.sleep(0.5)
    seen = backend.observe_execution("h", handle)
    assert seen.state == "failed" and seen.result is None


def test_an_unreachable_unit_is_an_observation_error_not_a_verdict(backend, monkeypatch):
    handle = backend.begin_execution("h", request("s9", ["sleep", "3"]))
    monkeypatch.setattr(backend, "_channel_for", lambda job: DeadChannel())
    with pytest.raises(BackendObservationError):
        backend.observe_execution("h", handle)
    monkeypatch.setattr(backend, "_channel_for", lambda job: LocalChannel())
    assert wait_terminal(backend, handle).state == "completed"


def test_state_root_inside_a_research_writable_root_is_refused(backend):
    backend._detached_state_root = "/workspace/.rsi/exec"
    with pytest.raises(BackendError, match="outside research-writable"):
        backend.begin_execution("h", request("s10", ["true"]))
