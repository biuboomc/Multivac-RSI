"""Tests for automatic mid-session worker lease recovery on leaf (non-layer) runs."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi import agent_cpu
from multivac_rsi.compute.backend import BackendState
from multivac_rsi.compute.lease import ExecResult, LeaseRejected
from multivac_rsi.run_config import RunConfig, run_from_config

from tests.test_session_worker_lease_recovery import (
    _LayerSessionSetup,
    _RetainedLayerBackend,
    setup_config,
    worker_settings,
)


def _make_leaf_setup_cls():
    class _LeafSetup(_LayerSessionSetup):
        plugin = SimpleNamespace(is_layer=False)

        def bind_worker(self, host, package, compute, lease):
            from multivac_rsi.eval_broker import EvalBroker
            from multivac_rsi.task_setups.submission_workspace import (
                publish_submission_workspace,
                resolve_submission_workspace,
            )
            mount, public = resolve_submission_workspace(host, compute, lease)
            publish_submission_workspace(host.run_dir / "agent_stage", public, staging_prefix=".")
            self.workspace = mount
            (mount / "marker.txt").write_text("kept\n", encoding="utf-8")
            host.bind_eval_session(
                broker=EvalBroker.open_from_package(
                    package,
                    workroot=mount,
                    run_dir=host.run_dir / "heval",
                    journal=host.trajectory_journal(),
                    resume=host.resumed,
                )
            )

    return _LeafSetup


def test_leaf_run_recovers_automatically_on_worker_lease_lost_fresh_session(tmp_path, monkeypatch):
    """By default, a leaf run on a retained-workspace backend replaces an evicted CPU worker and resumes."""
    path, raw = setup_config(tmp_path)
    task_path = tmp_path / "package" / "task.json"
    task_spec = json.loads(task_path.read_text(encoding="utf-8"))
    task_spec["budget"]["wall_s"] = 5000
    task_spec.setdefault("extra", {})["placement_timeout_s"] = 60
    task_path.write_text(json.dumps(task_spec), encoding="utf-8")

    raw["agent"].update(
        harness="dsh",
        timeout_s=3600,
        transport="compute_worker",
        worker=worker_settings(),
        evidence={"native_trace": "disabled", "native_checkpoint": "disabled"},
    )
    raw["task_setup"] = {"plugin": "leaf-recovery-test"}
    path.write_text(json.dumps(raw), encoding="utf-8")

    leaf_cls = _make_leaf_setup_cls()

    class _Entry:
        name = "leaf-recovery-test"

        def load(self):
            return leaf_cls

    backend_holder: list[_RetainedLayerBackend] = []
    exec_calls: list[dict] = []

    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {"multivac_rsi.task_setups": [_Entry()]},
    )
    monkeypatch.setattr(
        "multivac_rsi.compute.resolver.ComputeBackendResolver.create",
        lambda _r, _o: (backend_holder.append(_RetainedLayerBackend(tmp_path)) or backend_holder[-1]),
    )

    def fake_exec(self, handle, argv, env, timeout_s, *, inactivity_timeout_s=0):
        idx = len(exec_calls)
        exec_calls.append({"handle": handle, "env": dict(env), "timeout_s": timeout_s})
        if idx == 0:
            # Simulate cluster deleting/evicting the first worker pod mid-session
            self.units[handle].state = BackendState.GONE
            raise LeaseRejected("execution lease is terminal", "state")
        # Second worker lease runs cleanly to completion on the same retained workspace
        return ExecResult(
            exit_code=0,
            stdout=json.dumps({"ok": True, "stop": "selected", "session_id": "s-leaf"}) + "\n",
            stderr="",
            duration_s=1.0,
        )

    monkeypatch.setattr(_RetainedLayerBackend, "exec", fake_exec)
    for name in (
        "ensure_workspace_git_for_codex_sandbox",
        "ensure_workspace_agents_for_codex_sandbox",
        "_pull_worker_live_env",
    ):
        monkeypatch.setattr("multivac_rsi.agent_cpu." + name, lambda *a, **k: None)

    report = run_from_config(RunConfig.load(path))
    assert report["ok"] is True
    assert len(backend_holder[0].provisioned) == 2
    assert len(exec_calls) == 2

    # Second lease received fresh_session_recovery context for leaf_worker_lease_lost
    runtime_cfg = json.loads(exec_calls[1]["env"]["RSI_AGENT_RUNTIME_CONFIG"])
    assert runtime_cfg["fresh_session"] is True
    assert runtime_cfg["fresh_session_recovery"]["kind"] == "leaf_worker_lease_lost"
    assert runtime_cfg["fresh_session_recovery"]["workspace_retained"] is True

    # Trajectory records agent_worker_replaced with agent session wording
    traj = (tmp_path / "run" / "monitor_trajectory.jsonl").read_text(encoding="utf-8")
    events = [json.loads(line) for line in traj.splitlines() if line.strip()]
    replaced = [e for e in events if e.get("event") == "agent_worker_replaced"]
    assert len(replaced) == 1
    assert replaced[0]["recovery_mode"] == "fresh_session"
    assert replaced[0]["workspace_retained"] is True
    assert "agent session" in replaced[0]["reason"]


def test_leaf_run_exhausted_recovery_raises_for_infrastructure_handover(tmp_path, monkeypatch):
    """Repeated worker evictions stop cleanly at the sliding-window budget limit."""
    path, raw = setup_config(tmp_path)
    task_path = tmp_path / "package" / "task.json"
    task_spec = json.loads(task_path.read_text(encoding="utf-8"))
    task_spec["budget"]["wall_s"] = 5000
    task_spec.setdefault("extra", {})["placement_timeout_s"] = 60
    task_path.write_text(json.dumps(task_spec), encoding="utf-8")

    raw["agent"].update(
        harness="dsh",
        timeout_s=3600,
        transport="compute_worker",
        worker=worker_settings(),
        evidence={"native_trace": "disabled", "native_checkpoint": "disabled"},
    )
    raw["task_setup"] = {"plugin": "leaf-exhaust-test"}
    path.write_text(json.dumps(raw), encoding="utf-8")

    leaf_cls = _make_leaf_setup_cls()

    class _Entry:
        name = "leaf-exhaust-test"

        def load(self):
            return leaf_cls

    backend_holder: list[_RetainedLayerBackend] = []
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {"multivac_rsi.task_setups": [_Entry()]},
    )
    monkeypatch.setattr(
        "multivac_rsi.compute.resolver.ComputeBackendResolver.create",
        lambda _r, _o: (backend_holder.append(_RetainedLayerBackend(tmp_path)) or backend_holder[-1]),
    )

    def always_evict(self, handle, argv, env, timeout_s, *, inactivity_timeout_s=0):
        self.units[handle].state = BackendState.GONE
        raise LeaseRejected("execution lease is terminal", "state")

    monkeypatch.setattr(_RetainedLayerBackend, "exec", always_evict)
    for name in (
        "ensure_workspace_git_for_codex_sandbox",
        "ensure_workspace_agents_for_codex_sandbox",
        "_pull_worker_live_env",
    ):
        monkeypatch.setattr("multivac_rsi.agent_cpu." + name, lambda *a, **k: None)

    with pytest.raises(LeaseRejected) as exc_info:
        run_from_config(RunConfig.load(path))

    # 1 initial lease + SESSION_RECOVERY_WINDOW_LIMIT (2) replacements = 3 total leases, then stop
    assert len(backend_holder[0].provisioned) == 1 + agent_cpu.SESSION_RECOVERY_WINDOW_LIMIT
    infra = getattr(exc_info.value, "infrastructure_failure", {})
    assert infra.get("kind") == "worker_lease_lost"
    assert infra.get("exhausted_reason") == "window_budget_exhausted"


def test_worker_session_recovery_config_validation(tmp_path):
    """agent.worker.session_recovery must be boolean when provided."""
    path, raw = setup_config(tmp_path)
    raw["agent"].update(
        harness="dsh",
        timeout_s=3600,
        transport="compute_worker",
        worker={**worker_settings(), "session_recovery": "yes"},
    )
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="agent.worker.session_recovery must be a boolean"):
        RunConfig.load(path)
