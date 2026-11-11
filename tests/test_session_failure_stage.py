"""A worker session that fails is named for the stage it failed in.

Every exception out of a configured worker session used to be recorded as
``agent_session_end`` stop_reason "transport_error". Of 27 runs that ended so,
19 ended within an hour: they died acquiring the lease, binding the task or
copying files onto the worker, before a session existed whose transport could
be lost. Only an exception from the session's own exec stays "transport_error".
"""
import json
from dataclasses import replace

import pytest

from fakes import TEST_RUNNER_IMAGE
from rsiplat.agent_driver import AgentDriverSpec
from rsiplat.agent_process import AgentProcessSpec
from rsiplat.agent_worker import run_configured_worker
from rsiplat.compute.backend import NetworkMode
from rsiplat.compute.lease import Role


def _staged(tmp_path):
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "brief.md").write_text("task\n", encoding="utf-8")
    return stage


def _stage_of(compute, tmp_path, **kwargs):
    from rsiplat.agent_cpu import run_agent_cpu_worker
    with pytest.raises(Exception) as raised:
        run_agent_cpu_worker(compute, harness="dsh", prompt="task", image=TEST_RUNNER_IMAGE,
                             evidence_dir=tmp_path / "evidence", **kwargs)
    return raised.value


def test_a_lease_that_never_arrives_is_provisioning(gpu_host, tmp_path, monkeypatch):
    compute = gpu_host.host_compute()
    def refuse(*args, **kwargs):
        raise RuntimeError("no capacity")
    monkeypatch.setattr(type(compute), "request", refuse)
    error = _stage_of(compute, tmp_path)
    assert getattr(error, "rsi_failure_stage", None) == "provisioning"


def test_a_task_binding_failure_is_task_setup(gpu_host, tmp_path):
    def on_ready(compute, lease):
        raise ValueError("evaluation not bound")
    error = _stage_of(gpu_host.host_compute(), tmp_path, on_ready=on_ready)
    assert getattr(error, "rsi_failure_stage", None) == "task_setup"


def test_a_copy_onto_the_worker_that_fails_is_staging(gpu_host, tmp_path, monkeypatch):
    def broken(*args, **kwargs):
        raise OSError("copy failed")
    monkeypatch.setattr("rsiplat.agent_cpu.stage_agent_files", broken)
    error = _stage_of(gpu_host.host_compute(), tmp_path, stage_dir=_staged(tmp_path))
    assert getattr(error, "rsi_failure_stage", None) == "staging"


def test_a_session_exec_that_drops_is_session(gpu_host, tmp_path, monkeypatch):
    compute = gpu_host.host_compute()
    def dropped(*args, **kwargs):
        raise ConnectionError("remote closed")
    monkeypatch.setattr(type(compute), "exec", dropped)
    error = _stage_of(compute, tmp_path)
    assert getattr(error, "rsi_failure_stage", None) == "session"


def _configured(gpu_host, monkeypatch):
    roles = dict(gpu_host.gateway.task.roles)
    roles[Role.AGENT] = replace(roles[Role.AGENT], network=NetworkMode.OPEN)
    gpu_host.gateway.task = replace(gpu_host.gateway.task, roles=roles)
    monkeypatch.setenv("SELECTED_KEY", "selected-test-key")
    spec = AgentProcessSpec(harness="dsh", python="python", timeout_s=60, session_id="run-agent",
        driver=AgentDriverSpec(kind="local_serve", base_url="http://model.internal:8000/v1",
                               model="controller", api_key_env="SELECTED_KEY", timeout_s=60))
    worker = {"image": TEST_RUNNER_IMAGE, "workdir": "/workspace",
              "gate": {"listen": "tcp://127.0.0.1:0", "advertise_host": "192.0.2.1"},
              "resources": {"cpu": 1, "mem_gb": 2, "disk_gb": 4}}
    return spec, worker


def _session_end(gpu_host):
    rows = [json.loads(line) for line
            in (gpu_host.run_dir / "monitor_trajectory.jsonl").read_text().splitlines()]
    ends = [row for row in rows if row.get("event") == "agent_session_end"]
    assert len(ends) == 1
    return ends[0]


def test_a_staging_failure_is_not_recorded_as_transport(gpu_host, tmp_path, monkeypatch):
    spec, worker = _configured(gpu_host, monkeypatch)
    def broken(*args, **kwargs):
        raise OSError("copy failed")
    monkeypatch.setattr("rsiplat.agent_cpu.stage_agent_files", broken)
    with pytest.raises(OSError):
        run_configured_worker(gpu_host, spec, worker, stage_dir=_staged(tmp_path))
    end = _session_end(gpu_host)
    assert end["ok"] is False
    assert end["stop_reason"] == "staging_error"
    assert end["failure_stage"] == "staging" and end["error_type"] == "OSError"


def test_a_dropped_session_is_still_transport(gpu_host, tmp_path, monkeypatch):
    spec, worker = _configured(gpu_host, monkeypatch)
    compute = gpu_host.host_compute()
    def dropped(*args, **kwargs):
        raise ConnectionError("remote closed")
    monkeypatch.setattr(type(compute), "exec", dropped)
    with pytest.raises(ConnectionError):
        run_configured_worker(gpu_host, spec, worker, stage_dir=_staged(tmp_path))
    end = _session_end(gpu_host)
    assert end["stop_reason"] == "transport_error" and end["failure_stage"] == "session"
