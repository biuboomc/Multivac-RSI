"""A launch's and an image probe's timeout end what they started, within a bound.

FIX-B-2 (item 4 remainder; notes/local-exec-timeout-unbounded-1123.md):
run_control.launch and agent_runner_gate.probe_image_tip_semantics used
subprocess.run(timeout=), which on a timeout kills only the direct child --
what it started keeps running -- and then waits for it without a bound. Both
now run the command in its own process group, kill the group on a timeout and
wait for its pipes at most a fixed time.
"""
import os
import stat
import sys
import time

import pytest

from multivac_rsi import agent_runner_gate, run_control


def _gone(pid_file, within_s=5.0):
    deadline = time.monotonic() + within_s
    pid = int(pid_file.read_text())
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        try:  # a zombie still answers kill(0); it holds nothing
            with open(f"/proc/{pid}/stat") as status:
                if status.read().split(")")[-1].split()[0] == "Z":
                    return True
        except OSError:
            return True
        time.sleep(0.05)
    os.kill(pid, 9)
    return False


def test_a_launch_that_times_out_ends_what_the_script_started(tmp_path, monkeypatch):
    pid_file = tmp_path / "grandchild.pid"
    script = tmp_path / "scripts" / "launch_example.py"
    script.parent.mkdir()
    script.write_text("import subprocess, sys, time\n"
                      f"p = subprocess.Popen(['sleep', '60'])\nopen({str(pid_file)!r}, 'w').write(str(p.pid))\n"
                      "time.sleep(60)\n", encoding="utf-8")
    monkeypatch.setattr(run_control, "plan_launch", lambda *a, **k: {})
    began = time.monotonic()
    with pytest.raises(run_control.ControlError, match="did not complete"):
        run_control.launch(tmp_path / "site.json", {}, "demo", "r1", repo=tmp_path, timeout_s=1.5)
    assert time.monotonic() - began < 1.5 + getattr(run_control, "LAUNCH_KILL_WAIT_S", 10.0)
    assert _gone(pid_file), "the script's child outlived the launch's timeout"


def test_a_launch_that_finishes_reports_as_before(tmp_path, monkeypatch):
    script = tmp_path / "scripts" / "launch_example.py"
    script.parent.mkdir()
    script.write_text("import json\nprint('noise')\nprint(json.dumps({'run_dir': 'x'}))\n", encoding="utf-8")
    monkeypatch.setattr(run_control, "plan_launch", lambda *a, **k: {"run_id": "r1"})
    result = run_control.launch(tmp_path / "site.json", {}, "demo", "r1", repo=tmp_path, timeout_s=30)
    assert result["ok"] is True and result["run_dir"] == "x" and result["run_id"] == "r1"


def _docker(tmp_path, body):
    docker = tmp_path / "docker"
    docker.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    docker.chmod(docker.stat().st_mode | stat.S_IXUSR)
    return str(docker)


def test_an_image_probe_that_times_out_ends_what_it_started(tmp_path):
    pid_file = tmp_path / "grandchild.pid"
    docker = _docker(tmp_path, f"sleep 60 &\necho $! > {pid_file}\nsleep 60\n")
    began = time.monotonic()
    with pytest.raises(agent_runner_gate.AgentRunnerImageGateError, match="timed out after 1s"):
        agent_runner_gate.probe_image_tip_semantics("registry.example/r@sha256:" + "a" * 64,
                                                    docker_bin=docker, timeout_s=1)
    assert time.monotonic() - began < 1 + getattr(agent_runner_gate, "PROBE_KILL_WAIT_S", 10.0)
    assert _gone(pid_file), "the probe's child outlived its timeout"


def test_a_probe_with_no_docker_binary_is_named(tmp_path):
    with pytest.raises(agent_runner_gate.AgentRunnerImageGateError, match="not found"):
        agent_runner_gate.probe_image_tip_semantics("img", docker_bin=str(tmp_path / "absent"), timeout_s=5)


def test_a_failing_probe_still_reports_its_exit(tmp_path):
    docker = _docker(tmp_path, "echo boom >&2\nexit 3\n")
    with pytest.raises(agent_runner_gate.AgentRunnerImageGateError, match=r"exit 3\): boom"):
        agent_runner_gate.probe_image_tip_semantics("img", docker_bin=docker, timeout_s=5)
