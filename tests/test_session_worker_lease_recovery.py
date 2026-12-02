"""Bounded layer-session lease recovery on worker_lease_lost (RED-first)."""
from __future__ import annotations

import hashlib
import io
import json
import tarfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import make_task
from fakes import FakeGpuBackend, TEST_RUNNER_IMAGE
from multivac_rsi import agent_cpu
from multivac_rsi.agent_cpu import (
    LOST_WORKER_RELEASE_RETRIES,
    WORKER_LEASE_LOST,
    run_agent_cpu_worker,
)
from multivac_rsi.budget import LedgerKind
from multivac_rsi.compute.backend import BackendObservationError, BackendState
from multivac_rsi.compute.lease import ExecResult, LeaseRejected, LeaseState, Role
from multivac_rsi.controller_stop import _STOP
from multivac_rsi.host import Host
from multivac_rsi.loop_operations.layer import LayerCoordinator
from multivac_rsi.runner.trace_evidence import AgentEvidenceSpec
from multivac_rsi.task_setup import DefaultTaskSetup
from multivac_rsi.trace_retention import CHECKPOINT_SNAPSHOT_REL
from test_detached_session import Clock
from test_run_config import setup_config, worker_settings


def _write_dsh_checkpoint_archive(
    path: Path, *, session_id: str, workdir: str = "/workspace", minimum_seq: int = 3
) -> tuple[Path, dict]:
    records = [
        {"type": "session", "id": session_id, "version": 3, "cwd": workdir},
        {"type": "user/message", "seq": 0, "data": {"source": {"kind": "user"}, "content": [{"type": "text", "text": "opening"}]}},
        {"type": "turn/start", "seq": 1},
        {"type": "turn/end", "seq": 2},
    ]
    for seq in range(3, minimum_seq):
        records.append({"type": "turn/note", "seq": seq})
    data = ("\n".join(json.dumps(row) for row in records) + "\n").encode("utf-8")
    rel = f"sessions/day/{session_id}/session.v3.jsonl.zstd"
    manifest = {
        "schema_version": "multivac_rsi.native_checkpoint.v1",
        "engine": "dsh",
        "session_id": session_id,
        "format": "dsh_native_text",
        "session_relative_path": rel,
        "session_sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "minimum_seq": minimum_seq,
        "cwd": workdir,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as archive:
        for name, blob in [("manifest.json", (json.dumps(manifest) + "\n").encode("utf-8")), (rel, data)]:
            entry = tarfile.TarInfo(name)
            entry.size = len(blob)
            archive.addfile(entry, io.BytesIO(blob))
    return path, manifest


def _staged(tmp_path: Path, *, layer: bool = True) -> Path:
    stage = tmp_path / "stage"
    (stage / ".rsi").mkdir(parents=True, exist_ok=True)
    inventory = {"layer": {"role": "layer"}} if layer else {}
    (stage / ".rsi" / "inventory.json").write_text(json.dumps(inventory) + "\n", encoding="utf-8")
    (stage / ".rsi" / "opening_brief.md").write_text("layer brief\n", encoding="utf-8")
    (stage / "extra_seed.txt").write_text("do not restage\n", encoding="utf-8")
    return stage


def _notes(host: Host, operation: str) -> list:
    return [
        entry
        for entry in host.ledger.of_kind(LedgerKind.NOTE)
        if isinstance(entry.data, dict) and entry.data.get("operation") == operation
    ]


class _RetainedLayerBackend(FakeGpuBackend):
    def __init__(self, root: Path, **kwargs):
        super().__init__(**kwargs)
        self.workspace = Path(root) / "run" / "retained-ws"
        self.prepared: list[str] = []
        self.handles: list = []

    def capabilities(self):
        return replace(super().capabilities(), retained_workspace_restore=True)

    def host_mount_path(self, handle):
        return self.workspace

    def agent_mount_path(self, handle):
        return "/workspace/mount_space"

    def prepare_workspace_restore(self, path, role):
        assert Path(path) == self.workspace
        self.prepared.append(getattr(role, "value", str(role)))

    def provision(self, req):
        self.workspace.mkdir(parents=True, exist_ok=True)
        handle = super().provision(req)
        self.handles.append(handle)
        return handle


class _LayerSessionSetup(DefaultTaskSetup):
    plugin = SimpleNamespace(is_layer=True)
    evaluation_binding = "worker_ready"
    rebound: list[str] = []

    def __init__(self, coordinator=None):
        self._coordinator = coordinator
        self.workspace = None

    def prepare_agent(self, host, package):
        stage = host.run_dir / "agent_stage"
        rsi = stage / ".rsi"
        rsi.mkdir(parents=True, exist_ok=True)
        (rsi / "inventory.json").write_text(json.dumps({"layer": {"role": "layer"}}) + "\n", encoding="utf-8")
        (rsi / "opening_brief.md").write_text("upper brief\n", encoding="utf-8")
        (rsi / "run_intent.json").write_text("{}\n", encoding="utf-8")
        (stage / "user_asset.txt").write_text("initial only\n", encoding="utf-8")
        return stage

    def bind_worker(self, host, package, compute, lease):
        from multivac_rsi.eval_broker import EvalBroker
        from multivac_rsi.task_setups.submission_workspace import publish_submission_workspace, resolve_submission_workspace
        mount, public = resolve_submission_workspace(host, compute, lease)
        publish_submission_workspace(host.run_dir / "agent_stage", public, staging_prefix=".")
        self.workspace = mount
        (mount / "marker.txt").write_text("kept\n", encoding="utf-8")
        host.bind_eval_session(broker=EvalBroker.open_from_package(
            package, workroot=mount, run_dir=host.run_dir / "heval",
            journal=host.trajectory_journal(), resume=host.resumed))
        from multivac_rsi.layer_link import LayerAction
        host.bind_layer_action(LayerAction(self._coordinator))

    def rebind_worker(self, host, package, compute, lease):
        mount = compute.host_mount_path(lease)
        assert Path(mount) == Path(self.workspace)
        assert (mount / "marker.txt").read_text(encoding="utf-8") == "kept\n"
        type(self).rebound.append(str(lease))
        return mount


def _layer_coordinator_stub(tmp_path: Path, host: Host) -> LayerCoordinator:
    from multivac_rsi.layer_link import AgentProfile
    from multivac_rsi.loop_operations.layer import declare
    lower_harness = tmp_path / "lower_harness"
    lower_harness.mkdir(parents=True, exist_ok=True)
    return LayerCoordinator(
        host,
        structure=declare([{"activation": {"plugin": "schedule", "options": {"every": 1}}}]),
        index=1,
        level=1,
        origin=0,
        service=SimpleNamespace(start=lambda *a, **k: SimpleNamespace(child_id="lower-1"), poll=lambda *a, **k: None, close=lambda: None),
        lower_harness=lower_harness,
        workspace=tmp_path / "coord_ws",
        profile=AgentProfile(host, "dsh", None),
        link=None,
    )


def test_session_worker_lost_constant_is_exported():
    assert agent_cpu.SESSION_WORKER_LOST_RETRIES == 2


def test_layer_coordinator_recovery_state_transitions(tmp_path):
    host = Host.create(make_task(strict=False), FakeGpuBackend(), tmp_path / "run")
    try:
        coord = _layer_coordinator_stub(tmp_path, host)
        assert coord.recovery_state() == "idle_initial"

        act = {
            "id": "a001",
            "round": 1,
            "kind": "round",
            "state": "open",
            "brief": "review round 1",
            "turns": 0,
            "answered_turns": 0,
            "lower_version": "v0",
        }
        with coord._cond:
            coord.current = act
        assert coord.recovery_state() == "active"

        got = coord.await_activation(0.05)
        assert got["state"] == "activation"
        assert coord.recovery_state() == "active"

        with coord._cond:
            act["state"] = "closed"
            coord.activations.append(act)
            coord.current = None
        assert coord.recovery_state() == "idle_between"
    finally:
        host.close()


@pytest.mark.parametrize("harness", ["dsh", "codex"])
def test_session_worker_lease_lost_idle_initial_recovers_losslessly_via_run_config(tmp_path, monkeypatch, harness):
    """Test 1: turns == 0 layer session worker_lease_lost replaces lease cleanly for dsh and non-dsh."""
    path, raw = setup_config(tmp_path)
    task_path = tmp_path / "package" / "task.json"
    task_spec = json.loads(task_path.read_text(encoding="utf-8"))
    task_spec["budget"]["wall_s"] = 5000
    task_spec.setdefault("extra", {})["placement_timeout_s"] = 60
    task_path.write_text(json.dumps(task_spec), encoding="utf-8")

    raw["agent"].update(
        harness=harness,
        timeout_s=3600,
        transport="compute_worker",
        worker=worker_settings(),
        evidence={"native_trace": "disabled", "native_checkpoint": "disabled"},
    )
    if harness == "codex":
        raw["agent"]["driver"] = {**raw["agent"]["driver"], "api_protocol": "responses", "output_limit_parameter": "max_output_tokens"}
    raw["task_setup"] = {"plugin": "layer-test"}
    path.write_text(json.dumps(raw), encoding="utf-8")

    backend_holder: list[_RetainedLayerBackend] = []
    seen_calls: list[dict] = []
    coord_holder: list[LayerCoordinator] = []
    gate_ids: list[int] = []
    deadlines_set: list[float] = []

    class _TestSetup(_LayerSessionSetup):
        def bind_worker(self, host, package, compute, lease):
            if self._coordinator is None:
                self._coordinator = _layer_coordinator_stub(tmp_path, host)
                coord_holder.append(self._coordinator)
            super().bind_worker(host, package, compute, lease)

    class _Entry:
        name = "layer-test"

        def load(self):
            return _TestSetup

    monkeypatch.setattr("multivac_rsi.plugin_reference.metadata.entry_points", lambda: {"multivac_rsi.task_setups": [_Entry()]})
    monkeypatch.setattr(
        "multivac_rsi.compute.resolver.ComputeBackendResolver.create",
        lambda _r, _o: (backend_holder.append(_RetainedLayerBackend(tmp_path)) or backend_holder[-1]),
    )

    original_start_gate = Host.start_agent_gate

    def tracked_start_gate(self, *args, **kwargs):
        res = original_start_gate(self, *args, **kwargs)
        gate_ids.append(id(self._agent_gate))
        orig_set_deadline = self._agent_gate.set_session_deadline

        def spy_deadline(val):
            deadlines_set.append(float(val))
            return orig_set_deadline(val)

        self._agent_gate.set_session_deadline = spy_deadline
        return res

    monkeypatch.setattr(Host, "start_agent_gate", tracked_start_gate)

    orig_inner = agent_cpu._run_agent_cpu_worker
    call_count = {"n": 0}

    def wrapped_inner(compute, **kwargs):
        call_count["n"] += 1
        env = dict(kwargs.get("env") or {})
        runtime = json.loads(env.get("RSI_AGENT_RUNTIME_CONFIG") or "{}")
        seen_calls.append({
            "attempt": call_count["n"],
            "timeout_s": kwargs.get("timeout_s"),
            "stage_metadata_only": kwargs.get("stage_metadata_only"),
            "opening_sent": runtime.get("opening_sent"),
            "native_session_restore": runtime.get("native_session_restore"),
            "gate_id": id(coord_holder[0].host._agent_gate) if coord_holder else None,
        })
        return orig_inner(compute, **kwargs)

    def fake_exec(self, handle, argv, env, timeout_s, *, inactivity_timeout_s=0):
        if handle == self.handles[0]:
            self.units[handle].state = BackendState.GONE
            raise LeaseRejected("execution lease is terminal", "state")
        return ExecResult(
            0,
            json.dumps({"ok": True, "stop": "lower_finished", "session_id": "agent", "harness": harness}) + "\n",
            "",
            0.1,
        )

    monkeypatch.setattr(_RetainedLayerBackend, "exec", fake_exec)
    monkeypatch.setattr("multivac_rsi.agent_cpu._run_agent_cpu_worker", wrapped_inner)
    for name in ("ensure_workspace_git_for_codex_sandbox", "ensure_workspace_agents_for_codex_sandbox", "_pull_worker_live_env"):
        monkeypatch.setattr("multivac_rsi.agent_cpu." + name, lambda *a, **k: None)

    from multivac_rsi.run_config import RunConfig, run_from_config
    _LayerSessionSetup.rebound = []
    report = run_from_config(RunConfig.load(path))

    assert report["ok"] is True
    assert len(seen_calls) == 2
    assert seen_calls[1]["stage_metadata_only"] is True
    assert bool(seen_calls[1]["opening_sent"]) is False
    assert seen_calls[1]["native_session_restore"] is None
    assert seen_calls[1]["timeout_s"] <= seen_calls[0]["timeout_s"]
    assert len(gate_ids) == 1
    assert seen_calls[1]["gate_id"] == gate_ids[0]
    assert len(deadlines_set) == 2
    assert len(_LayerSessionSetup.rebound) == 1
    assert backend_holder[0].prepared == ["agent"]

    config = RunConfig.load(path)
    start_doc = json.loads((config.run_dir / "agent_stage" / ".rsi" / "start.json").read_text(encoding="utf-8"))
    assert start_doc["opening_sent"] is False
    assert start_doc["native_session_restore"] is None
    events = [json.loads(line) for line in (config.run_dir / "monitor_trajectory.jsonl").read_text().splitlines()]
    replaced = [row for row in events if row["event"] == "agent_worker_replaced"]
    assert len(replaced) == 1
    assert replaced[0]["stage"] == "session"
    assert replaced[0]["restored_checkpoint"] is False
    assert replaced[0]["failed_lease"]
    assert replaced[0]["reason"] != "the worker was lost before the session was staged"


def test_session_worker_lease_lost_idle_between_restores_dsh_checkpoint(tmp_path, monkeypatch):
    """Test 2: turns > 0 with valid DSH native checkpoint restores native_session_restore & opening_sent=True."""
    monkeypatch.setattr("multivac_rsi.runner.native_checkpoint._decode", lambda raw, *a: raw)
    path, raw = setup_config(tmp_path)
    task_path = tmp_path / "package" / "task.json"
    task_spec = json.loads(task_path.read_text(encoding="utf-8"))
    task_spec["budget"]["wall_s"] = 5000
    task_spec.setdefault("extra", {})["placement_timeout_s"] = 60
    task_path.write_text(json.dumps(task_spec), encoding="utf-8")

    raw["agent"].update(
        harness="dsh",
        session_id="layer-sid",
        timeout_s=3600,
        transport="compute_worker",
        worker=worker_settings(),
        evidence={"native_trace": "disabled", "native_checkpoint": "required", "max_bytes": 65536, "stream_interval_s": 1},
    )
    raw["task_setup"] = {"plugin": "layer-test-ckpt"}
    path.write_text(json.dumps(raw), encoding="utf-8")

    backend_holder: list[_RetainedLayerBackend] = []
    seen_calls: list[dict] = []

    class _TestSetup(_LayerSessionSetup):
        def bind_worker(self, host, package, compute, lease):
            if self._coordinator is None:
                coord = _layer_coordinator_stub(tmp_path, host)
                with coord._cond:
                    coord._delivered.add("a001")
                    coord.activations.append({"id": "a001", "state": "closed"})
                self._coordinator = coord
            super().bind_worker(host, package, compute, lease)

    class _Entry:
        name = "layer-test-ckpt"

        def load(self):
            return _TestSetup

    monkeypatch.setattr("multivac_rsi.plugin_reference.metadata.entry_points", lambda: {"multivac_rsi.task_setups": [_Entry()]})
    monkeypatch.setattr(
        "multivac_rsi.compute.resolver.ComputeBackendResolver.create",
        lambda _r, _o: (backend_holder.append(_RetainedLayerBackend(tmp_path)) or backend_holder[-1]),
    )

    orig_inner = agent_cpu._run_agent_cpu_worker
    expected_manifest_box: list[dict] = []

    def wrapped_inner(compute, **kwargs):
        env = dict(kwargs.get("env") or {})
        runtime = json.loads(env.get("RSI_AGENT_RUNTIME_CONFIG") or "{}")
        seen_calls.append({
            "stage_metadata_only": kwargs.get("stage_metadata_only"),
            "opening_sent": runtime.get("opening_sent"),
            "native_session_restore": runtime.get("native_session_restore"),
            "timeout_s": kwargs.get("timeout_s"),
        })
        return orig_inner(compute, **kwargs)

    def fake_exec(self, handle, argv, env, timeout_s, *, inactivity_timeout_s=0):
        if handle == self.handles[0]:
            if not expected_manifest_box:
                _, m = _write_dsh_checkpoint_archive(
                    (path.parent / raw["run_dir"]) / "agent_process" / "native_checkpoint" / CHECKPOINT_SNAPSHOT_REL,
                    session_id="layer-sid",
                    workdir="/workspace",
                )
                expected_manifest_box.append(m)
            self.units[handle].state = BackendState.GONE
            raise LeaseRejected("execution lease is terminal", "state")
        return ExecResult(
            0,
            json.dumps({"ok": True, "stop": "lower_finished", "session_id": "layer-sid", "harness": "dsh"}) + "\n",
            "",
            0.1,
        )

    monkeypatch.setattr(_RetainedLayerBackend, "exec", fake_exec)
    monkeypatch.setattr("multivac_rsi.agent_cpu._run_agent_cpu_worker", wrapped_inner)
    for name in ("ensure_workspace_git_for_codex_sandbox", "ensure_workspace_agents_for_codex_sandbox", "_pull_worker_live_env"):
        monkeypatch.setattr("multivac_rsi.agent_cpu." + name, lambda *a, **k: None)
    monkeypatch.setattr("multivac_rsi.trace_retention.retain_worker_native_checkpoint", lambda *a, **k: {"retained": True})

    from multivac_rsi.run_config import RunConfig, run_from_config
    _LayerSessionSetup.rebound = []
    report = run_from_config(RunConfig.load(path))

    assert report["ok"] is True
    assert len(seen_calls) == 2
    assert seen_calls[1]["stage_metadata_only"] is True
    assert seen_calls[1]["opening_sent"] is True
    expected_manifest = expected_manifest_box[0]
    assert seen_calls[1]["native_session_restore"] == {
        "session_id": "layer-sid",
        "session_relative_path": expected_manifest["session_relative_path"],
        "session_sha256": expected_manifest["session_sha256"],
        "minimum_seq": expected_manifest["minimum_seq"],
    }
    config = RunConfig.load(path)
    start_doc = json.loads((config.run_dir / "agent_stage" / ".rsi" / "start.json").read_text(encoding="utf-8"))
    assert start_doc["opening_sent"] is True
    assert start_doc["native_session_restore"] == seen_calls[1]["native_session_restore"]

    events = [json.loads(line) for line in (config.run_dir / "monitor_trajectory.jsonl").read_text().splitlines()]
    [replaced] = [row for row in events if row["event"] == "agent_worker_replaced"]
    assert replaced["stage"] == "session"
    assert replaced["restored_checkpoint"]


@pytest.mark.parametrize("case", ["non_dsh_turns", "missing_ckpt", "corrupt_ckpt", "active_activation", "billed_upper_llm"])
def test_session_worker_lease_lost_fail_closed_when_unsafe_or_missing_checkpoint(tmp_path, monkeypatch, case):
    """Test 3: turns > 0 without valid checkpoint, non-dsh, or active activation MUST fail closed."""
    monkeypatch.setattr("multivac_rsi.runner.native_checkpoint._decode", lambda raw, *a: raw)
    path, raw = setup_config(tmp_path)
    task_path = tmp_path / "package" / "task.json"
    task_spec = json.loads(task_path.read_text(encoding="utf-8"))
    task_spec["budget"]["wall_s"] = 5000
    task_spec.setdefault("extra", {})["placement_timeout_s"] = 60
    task_path.write_text(json.dumps(task_spec), encoding="utf-8")

    harness = "codex" if case == "non_dsh_turns" else "dsh"
    raw["agent"].update(
        harness=harness,
        session_id="layer-sid",
        timeout_s=3600,
        transport="compute_worker",
        worker=worker_settings(),
        evidence={"native_trace": "disabled", "native_checkpoint": "disabled" if harness != "dsh" else "required", "max_bytes": 65536},
    )
    if harness == "codex":
        raw["agent"]["driver"] = {**raw["agent"]["driver"], "api_protocol": "responses", "output_limit_parameter": "max_output_tokens"}
    plugin_name = f"layer-fail-{case}"
    raw["task_setup"] = {"plugin": plugin_name}
    path.write_text(json.dumps(raw), encoding="utf-8")

    backend_holder: list[_RetainedLayerBackend] = []

    class _TestSetup(_LayerSessionSetup):
        def bind_worker(self, host, package, compute, lease):
            if self._coordinator is None:
                coord = _layer_coordinator_stub(tmp_path, host)
                with coord._cond:
                    if case == "active_activation":
                        coord.current = {"id": "a001", "state": "open"}
                    elif case != "billed_upper_llm":
                        coord._delivered.add("a001")
                        coord.activations.append({"id": "a001", "state": "closed"})
                if case == "billed_upper_llm":
                    host.ledger.record(LedgerKind.LLM, ref="req-1", tokens=10, data={"purpose": "agent"})
                self._coordinator = coord
            super().bind_worker(host, package, compute, lease)

    class _Entry:
        name = plugin_name

        def load(self):
            return _TestSetup

    monkeypatch.setattr("multivac_rsi.plugin_reference.metadata.entry_points", lambda: {"multivac_rsi.task_setups": [_Entry()]})
    monkeypatch.setattr(
        "multivac_rsi.compute.resolver.ComputeBackendResolver.create",
        lambda _r, _o: (backend_holder.append(_RetainedLayerBackend(tmp_path)) or backend_holder[-1]),
    )

    ckpt_path = (path.parent / raw["run_dir"]) / "agent_process" / "native_checkpoint" / CHECKPOINT_SNAPSHOT_REL

    def fake_exec(self, handle, argv, env, timeout_s, *, inactivity_timeout_s=0):
        if case == "active_activation":
            _write_dsh_checkpoint_archive(ckpt_path, session_id="layer-sid")
        elif case == "corrupt_ckpt":
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            ckpt_path.write_bytes(b"not-a-valid-tar-gz")
        self.units[handle].state = BackendState.GONE
        raise LeaseRejected("execution lease is terminal", "state")

    monkeypatch.setattr(_RetainedLayerBackend, "exec", fake_exec)
    for name in ("ensure_workspace_git_for_codex_sandbox", "ensure_workspace_agents_for_codex_sandbox", "_pull_worker_live_env"):
        monkeypatch.setattr("multivac_rsi.agent_cpu." + name, lambda *a, **k: None)

    from multivac_rsi.run_config import RunConfig, run_from_config
    with pytest.raises(LeaseRejected):
        run_from_config(RunConfig.load(path))

    assert len(backend_holder[0].provisioned) == 1
    assert backend_holder[0].prepared == []


@pytest.mark.parametrize("case", ["timeout", "killed", "rejected", "unknown", "stop", "non_lease_rejected", "non_state_lease_rejected", "no_callback", "unaffordable", "exhausted"])
def test_session_recovery_never_replaces_disallowed_cases(tmp_path, monkeypatch, case):
    """Test 4: TIMEOUT, KILLED, REJECTED, unknown, stop, non-LeaseRejected, no hook, unaffordable, exhausted retries."""
    backend = _RetainedLayerBackend(tmp_path)
    host = Host.create(make_task(strict=False), backend, tmp_path / "run")
    host.gateway.lease_retry_backoff_s = 0
    _STOP.clear()
    try:
        compute = host.host_compute()
        attempts = {"n": 0}

        def fake_exec(self, lease, argv, **kwargs):
            attempts["n"] += 1
            if case == "stop":
                _STOP.set()
            if case == "non_lease_rejected":
                raise ConnectionError("ssh closed")
            if case == "non_state_lease_rejected":
                raise LeaseRejected("budget exceeded", "budget")
            raise LeaseRejected("execution lease is terminal", "state")

        monkeypatch.setattr(type(compute), "exec", fake_exec)
        if case == "timeout":
            monkeypatch.setattr(type(compute), "state", lambda self, lease: LeaseState.TIMEOUT)
        elif case == "killed":
            monkeypatch.setattr(type(compute), "state", lambda self, lease: LeaseState.KILLED)
        elif case == "rejected":
            monkeypatch.setattr(type(compute), "state", lambda self, lease: LeaseState.REJECTED)
        elif case == "unknown":
            monkeypatch.setattr(type(compute), "state", lambda self, lease: (_ for _ in ()).throw(KeyError(lease)))
        else:
            monkeypatch.setattr(type(compute), "state", lambda self, lease: LeaseState.FAILED)

        replacing_calls = {"n": 0}

        def on_session_replacing(comp, info):
            replacing_calls["n"] += 1
            if case == "unaffordable":
                raise ValueError("not enough wall left")
            return {"stage_metadata_only": True, "opening_sent": False}

        kwargs = {
            "harness": "dsh",
            "prompt": "task",
            "timeout_s": 60,
            "image": TEST_RUNNER_IMAGE,
            "stage_dir": _staged(tmp_path),
            "evidence_dir": tmp_path / "evidence",
            "on_ready": lambda c, l: None,
            "on_reacquired": lambda c, l: None,
        }
        if case != "no_callback":
            kwargs["on_session_replacing"] = on_session_replacing

        expected_exc = ConnectionError if case == "non_lease_rejected" else LeaseRejected
        with pytest.raises(expected_exc):
            run_agent_cpu_worker(compute, **kwargs)

        if case == "exhausted":
            assert attempts["n"] == 1 + agent_cpu.SESSION_WORKER_LOST_RETRIES == 3
            assert len(backend.provisioned) == 3
        else:
            assert attempts["n"] == 1
            assert len(backend.provisioned) == 1
        if case == "unaffordable":
            assert replacing_calls["n"] == 1
            assert len(_notes(host, "lost_worker_not_replaced")) == 1
    finally:
        _STOP.clear()
        host.close()


def test_run_layer_session_opening_sent_and_runner_main_restore_guard(tmp_path, monkeypatch):
    """Test 5: run_layer_session(opening_sent=True) skips opening; runner/main allows empty native_resume_input in layer mode."""
    from multivac_rsi.runner.own_loop import run_layer_session
    from multivac_rsi.runner import main as runner_main

    prompts: list[str] = []

    class _Harness:
        def run_turn(self, prompt, session_id=None):
            prompts.append(prompt)
            return SimpleNamespace(status="ok")

        def stop(self):
            pass

    replies = iter([
        {"ok": True, "result": {"state": "activation", "activation": "a002", "prompt": "brief 2", "round": 2}},
        {"ok": True, "result": {"activation_open": False}},
        {"ok": True, "result": {"state": "finished", "lower": {"state": "completed"}}},
    ])
    report = run_layer_session(
        _Harness(),
        prompt="opening",
        workdir=tmp_path,
        call=lambda _req: next(replies),
        sleep=lambda _s: None,
        opening_sent=True,
    )
    assert report["stop"] == "lower_finished"
    assert prompts == ["brief 2"]

    prompts.clear()
    replies2 = iter([
        {"ok": True, "result": {"state": "activation", "activation": "a001", "prompt": "brief 1", "round": 1}},
        {"ok": True, "result": {"activation_open": False}},
        {"ok": True, "result": {"state": "finished", "lower": {"state": "completed"}}},
    ])
    run_layer_session(
        _Harness(),
        prompt="opening",
        workdir=tmp_path,
        call=lambda _req: next(replies2),
        sleep=lambda _s: None,
        opening_sent=False,
    )
    assert prompts == ["opening\n\nbrief 1"]

    (tmp_path / ".rsi").mkdir(exist_ok=True)
    (tmp_path / ".rsi" / "inventory.json").write_text(json.dumps({"layer": {"role": "layer"}}) + "\n", encoding="utf-8")
    (tmp_path / ".rsi" / "opening_brief.md").write_text("opening\n", encoding="utf-8")

    captured: dict = {}

    def fake_layer_session(harness, **kw):
        captured.update(kw)
        return {"stop": "lower_finished", "turns": 0, "activations": 0, "lower": {"state": "completed"}}

    monkeypatch.setattr("multivac_rsi.runner.own_loop.run_layer_session", fake_layer_session)
    monkeypatch.setattr(runner_main, "_at_rest_hooks", lambda *a, **k: None)
    monkeypatch.setattr(runner_main, "_live_stream", lambda *a, **k: SimpleNamespace(stop=lambda: None))
    monkeypatch.setattr(runner_main, "_with_snapshot_counts", lambda r, *a, **k: r)
    args = SimpleNamespace(harness="dsh", session_id="layer-sid", prompt=None)
    caps = SimpleNamespace(name="dsh")
    rc = runner_main._run_started(
        _Harness(),
        caps,
        args,
        tmp_path,
        {"native_session_restore": {"session_id": "layer-sid"}, "opening_sent": True},
        evidence=AgentEvidenceSpec(native_trace="disabled"),
        sensitive=(),
    )
    assert rc == 0
    assert captured["opening_sent"] is True

    with pytest.raises(ValueError, match="native continuation requires its original recorded input"):
        runner_main._run_started(
            _Harness(),
            caps,
            args,
            tmp_path,
            {"native_session_restore": {"session_id": "layer-sid"}, "opening_sent": False},
            evidence=AgentEvidenceSpec(native_trace="disabled"),
            sensitive=(),
        )

    (tmp_path / ".rsi" / "inventory.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="native continuation requires its original recorded input"):
        runner_main._run_started(
            _Harness(),
            caps,
            args,
            tmp_path,
            {"native_session_restore": {"session_id": "other"}, "opening_sent": True},
            evidence=AgentEvidenceSpec(native_trace="disabled"),
            sensitive=(),
        )


def test_detached_session_json_reset_on_session_replacement(tmp_path, monkeypatch):
    """Test 6: dead lease's detached_session.json ('unit_ended') is archived/cleared so replacement runs cleanly."""
    backend = _RetainedLayerBackend(tmp_path)
    host = Host.create(make_task(strict=False), backend, tmp_path / "run")
    host.gateway.lease_retry_backoff_s = 0
    try:
        compute = host.host_compute()
        clock = Clock()
        evid = tmp_path / "evidence"
        first_lease: list[str] = []

        class _DetachedProxy:
            def __init__(self, inner):
                self._inner = inner

            def __getattr__(self, name):
                return getattr(self._inner, name)

            def require_tracked_execution(self):
                return True

            def begin_execution(self, lease, request_id, argv, timeout_s, env):
                if not first_lease:
                    first_lease.append(str(lease))

            def observe_execution(self, lease, request_id):
                if str(lease) == first_lease[0]:
                    raise BackendObservationError("Connection closed")
                return SimpleNamespace(
                    state="completed",
                    terminal=True,
                    result=ExecResult(0, json.dumps({"ok": True, "stop": "lower_finished"}) + "\n", "", 0.1),
                )

            def cancel_execution(self, lease, request_id):
                return SimpleNamespace(state="cancelled", terminal=True)

            def peek_backend(self, lease):
                if str(lease) == first_lease[0]:
                    return BackendState.GONE
                return BackendState.RUNNING

            def state(self, lease):
                if first_lease and str(lease) == first_lease[0]:
                    return LeaseState.FAILED
                return self._inner.state(lease)

        from multivac_rsi import detached_session as _ds
        orig_detached = _ds.run_detached_session

        def fast_detached(*a, **kw):
            kw.setdefault("sleep", clock.sleep)
            kw.setdefault("clock", clock)
            return orig_detached(*a, **kw)

        monkeypatch.setattr("multivac_rsi.detached_session.run_detached_session", fast_detached)
        for name in ("ensure_workspace_git_for_codex_sandbox", "ensure_workspace_agents_for_codex_sandbox", "_pull_worker_live_env"):
            monkeypatch.setattr("multivac_rsi.agent_cpu." + name, lambda *a, **k: None)

        proxy = _DetachedProxy(compute)
        result = run_agent_cpu_worker(
            proxy,
            harness="dsh",
            prompt="task",
            timeout_s=3600,
            image=TEST_RUNNER_IMAGE,
            stage_dir=_staged(tmp_path),
            evidence_dir=evid,
            on_ready=lambda c, l: None,
            on_reacquired=lambda c, l: None,
            on_session_replacing=lambda c, info: {"stage_metadata_only": True, "opening_sent": False},
        )
        assert result.exit_code == 0
        assert len(backend.provisioned) == 2
        archived = json.loads((evid / "detached_session.attempt-1.json").read_text(encoding="utf-8"))
        assert archived["state"] == "unit_ended"
        fresh = json.loads((evid / "detached_session.json").read_text(encoding="utf-8"))
        assert fresh["state"] == "completed"
        assert fresh["request_id"] != archived["request_id"]
    finally:
        host.close()


def test_non_layer_run_does_not_wire_session_replacement(tmp_path, monkeypatch):
    """Non-layer runs must never receive on_session_replacing and must fail on session worker_lease_lost."""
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
    raw["task_setup"] = {"plugin": "non-layer-test"}
    path.write_text(json.dumps(raw), encoding="utf-8")

    class _NonLayerSetup(_LayerSessionSetup):
        plugin = SimpleNamespace(is_layer=False)

        def bind_worker(self, host, package, compute, lease):
            from multivac_rsi.eval_broker import EvalBroker
            from multivac_rsi.task_setups.submission_workspace import publish_submission_workspace, resolve_submission_workspace
            mount, public = resolve_submission_workspace(host, compute, lease)
            publish_submission_workspace(host.run_dir / "agent_stage", public, staging_prefix=".")
            self.workspace = mount
            host.bind_eval_session(broker=EvalBroker.open_from_package(
                package, workroot=mount, run_dir=host.run_dir / "heval",
                journal=host.trajectory_journal(), resume=host.resumed))

    class _Entry:
        name = "non-layer-test"

        def load(self):
            return _NonLayerSetup

    backend_holder: list[_RetainedLayerBackend] = []
    seen_hooks: list[object] = []

    monkeypatch.setattr("multivac_rsi.plugin_reference.metadata.entry_points", lambda: {"multivac_rsi.task_setups": [_Entry()]})
    monkeypatch.setattr(
        "multivac_rsi.compute.resolver.ComputeBackendResolver.create",
        lambda _r, _o: (backend_holder.append(_RetainedLayerBackend(tmp_path)) or backend_holder[-1]),
    )

    orig_worker = agent_cpu.run_agent_cpu_worker

    def spy_worker(compute, **kwargs):
        seen_hooks.append(kwargs.get("on_session_replacing"))
        return orig_worker(compute, **kwargs)

    def fake_exec(self, handle, argv, env, timeout_s, *, inactivity_timeout_s=0):
        self.units[handle].state = BackendState.GONE
        raise LeaseRejected("execution lease is terminal", "state")

    monkeypatch.setattr("multivac_rsi.agent_worker.run_agent_cpu_worker", spy_worker)
    monkeypatch.setattr(_RetainedLayerBackend, "exec", fake_exec)
    for name in ("ensure_workspace_git_for_codex_sandbox", "ensure_workspace_agents_for_codex_sandbox", "_pull_worker_live_env"):
        monkeypatch.setattr("multivac_rsi.agent_cpu." + name, lambda *a, **k: None)

    from multivac_rsi.run_config import RunConfig, run_from_config
    with pytest.raises(LeaseRejected):
        run_from_config(RunConfig.load(path))

    assert seen_hooks == [None]
    assert len(backend_holder[0].provisioned) == 1



def test_consecutive_idle_between_recoveries_archive_receipt_and_restore_patch(tmp_path, monkeypatch):
    """Two consecutive idle_between recoveries (1 -> 2 -> 3) archive native_resume_receipt.json and pass native_restore_patch."""
    from multivac_rsi.runner.dsh_restore import native_restore_patch

    monkeypatch.setattr("multivac_rsi.runner.native_checkpoint._decode", lambda raw, *a: raw)
    path, raw = setup_config(tmp_path)
    task_path = tmp_path / "package" / "task.json"
    task_spec = json.loads(task_path.read_text(encoding="utf-8"))
    task_spec["budget"]["wall_s"] = 5000
    task_spec.setdefault("extra", {})["placement_timeout_s"] = 60
    task_path.write_text(json.dumps(task_spec), encoding="utf-8")

    raw["agent"].update(
        harness="dsh",
        session_id="layer-sid",
        timeout_s=3600,
        transport="compute_worker",
        worker=worker_settings(),
        evidence={"native_trace": "disabled", "native_checkpoint": "required", "max_bytes": 65536, "stream_interval_s": 1},
    )
    raw["task_setup"] = {"plugin": "layer-test-two-idle-between"}
    path.write_text(json.dumps(raw), encoding="utf-8")

    backend_holder: list[_RetainedLayerBackend] = []
    seen_restores: list[dict] = []
    manifests: list[dict] = []

    class _TestSetup(_LayerSessionSetup):
        def bind_worker(self, host, package, compute, lease):
            if self._coordinator is None:
                coord = _layer_coordinator_stub(tmp_path, host)
                with coord._cond:
                    coord._delivered.add("a001")
                    coord.activations.append({"id": "a001", "state": "closed"})
                self._coordinator = coord
            super().bind_worker(host, package, compute, lease)

    class _Entry:
        name = "layer-test-two-idle-between"

        def load(self):
            return _TestSetup

    monkeypatch.setattr("multivac_rsi.plugin_reference.metadata.entry_points", lambda: {"multivac_rsi.task_setups": [_Entry()]})
    monkeypatch.setattr(
        "multivac_rsi.compute.resolver.ComputeBackendResolver.create",
        lambda _r, _o: (backend_holder.append(_RetainedLayerBackend(tmp_path)) or backend_holder[-1]),
    )

    ckpt_snapshot = (path.parent / raw["run_dir"]) / "agent_process" / "native_checkpoint" / CHECKPOINT_SNAPSHOT_REL

    def fake_exec(self, handle, argv, env, timeout_s, *, inactivity_timeout_s=0):
        runtime = json.loads(env.get("RSI_AGENT_RUNTIME_CONFIG") or "{}")
        if handle == self.handles[0]:
            _, m1 = _write_dsh_checkpoint_archive(ckpt_snapshot, session_id="layer-sid", workdir="/workspace", minimum_seq=3)
            manifests.append(m1)
            self.units[handle].state = BackendState.GONE
            raise LeaseRejected("execution lease is terminal", "state")
        if handle == self.handles[1]:
            restore_cfg = runtime["native_session_restore"]
            seen_restores.append(restore_cfg)
            profile = self.workspace / "harness" / "dsh" / "profile"
            overlay = native_restore_patch(profile, self.workspace, restore_cfg)
            assert overlay.is_file()
            receipt = self.workspace / ".rsi" / "native_resume_receipt.json"
            receipt.parent.mkdir(parents=True, exist_ok=True)
            receipt.write_text(json.dumps({"attempt": 2, "session_id": "layer-sid"}) + "\n", encoding="utf-8")
            _, m2 = _write_dsh_checkpoint_archive(ckpt_snapshot, session_id="layer-sid", workdir="/workspace", minimum_seq=5)
            manifests.append(m2)
            self.units[handle].state = BackendState.GONE
            raise LeaseRejected("execution lease is terminal", "state")
        restore_cfg = runtime["native_session_restore"]
        seen_restores.append(restore_cfg)
        profile = self.workspace / "harness" / "dsh" / "profile"
        overlay = native_restore_patch(profile, self.workspace, restore_cfg)
        assert overlay.is_file()
        return ExecResult(
            0,
            json.dumps({"ok": True, "stop": "lower_finished", "session_id": "layer-sid", "harness": "dsh"}) + "\n",
            "",
            0.1,
        )

    monkeypatch.setattr(_RetainedLayerBackend, "exec", fake_exec)
    for name in ("ensure_workspace_git_for_codex_sandbox", "ensure_workspace_agents_for_codex_sandbox", "_pull_worker_live_env"):
        monkeypatch.setattr("multivac_rsi.agent_cpu." + name, lambda *a, **k: None)
    monkeypatch.setattr("multivac_rsi.trace_retention.retain_worker_native_checkpoint", lambda *a, **k: {"retained": True})

    from multivac_rsi.run_config import RunConfig, run_from_config
    _LayerSessionSetup.rebound = []
    report = run_from_config(RunConfig.load(path))

    assert report["ok"] is True
    assert len(backend_holder[0].handles) == 3
    assert backend_holder[0].prepared == ["agent", "agent"]
    assert len(seen_restores) == 2
    assert seen_restores[0]["minimum_seq"] == 3
    assert seen_restores[0]["session_sha256"] == manifests[0]["session_sha256"]
    assert seen_restores[1]["minimum_seq"] == 5
    assert seen_restores[1]["session_sha256"] == manifests[1]["session_sha256"]

    ws = backend_holder[0].workspace
    assert not (ws / ".rsi" / "native_resume_receipt.json").exists()
    archived = json.loads((ws / ".rsi" / "native_resume_receipt.attempt-2.json").read_text(encoding="utf-8"))
    assert archived == {"attempt": 2, "session_id": "layer-sid"}

    config = RunConfig.load(path)
    start_doc = json.loads((config.run_dir / "agent_stage" / ".rsi" / "start.json").read_text(encoding="utf-8"))
    assert start_doc["opening_sent"] is True
    assert start_doc["native_session_restore"] == seen_restores[1]

    events = [json.loads(line) for line in (config.run_dir / "monitor_trajectory.jsonl").read_text().splitlines()]
    replaced = [row for row in events if row["event"] == "agent_worker_replaced"]
    assert len(replaced) == 2
    assert [row["stage"] for row in replaced] == ["session", "session"]


def test_mixed_session_then_staging_replacement_preserves_wall_math(tmp_path, monkeypatch):
    """Attempt 1 dies mid-session (shrinking timeout_s), attempt 2 dies in staging, attempt 3 keeps non-collapsed timeout."""
    path, raw = setup_config(tmp_path)
    task_path = tmp_path / "package" / "task.json"
    task_spec = json.loads(task_path.read_text(encoding="utf-8"))
    task_spec["budget"]["wall_s"] = 2500
    task_spec.setdefault("extra", {})["placement_timeout_s"] = 60
    task_path.write_text(json.dumps(task_spec), encoding="utf-8")

    raw["agent"].update(
        harness="dsh",
        session_id="layer-sid",
        timeout_s=3600,
        transport="compute_worker",
        worker=worker_settings(),
        evidence={"native_trace": "disabled", "native_checkpoint": "disabled"},
    )
    raw["task_setup"] = {"plugin": "layer-test-mixed-wall"}
    path.write_text(json.dumps(raw), encoding="utf-8")

    backend_holder: list[_RetainedLayerBackend] = []
    seen_calls: list[dict] = []

    class _TestSetup(_LayerSessionSetup):
        def bind_worker(self, host, package, compute, lease):
            if self._coordinator is None:
                self._coordinator = _layer_coordinator_stub(tmp_path, host)
            super().bind_worker(host, package, compute, lease)

    class _Entry:
        name = "layer-test-mixed-wall"

        def load(self):
            return _TestSetup

    monkeypatch.setattr("multivac_rsi.plugin_reference.metadata.entry_points", lambda: {"multivac_rsi.task_setups": [_Entry()]})
    monkeypatch.setattr(
        "multivac_rsi.compute.resolver.ComputeBackendResolver.create",
        lambda _r, _o: (backend_holder.append(_RetainedLayerBackend(tmp_path)) or backend_holder[-1]),
    )
    monkeypatch.setattr("multivac_rsi.run_config._startup_node", lambda *a, **k: 200.0)

    orig_inner = agent_cpu._run_agent_cpu_worker

    def wrapped_inner(compute, **kwargs):
        seen_calls.append({"outer_timeout_s": kwargs.get("timeout_s")})
        return orig_inner(compute, **kwargs)

    monkeypatch.setattr("multivac_rsi.agent_cpu._run_agent_cpu_worker", wrapped_inner)

    orig_stage = agent_cpu.stage_agent_files
    staging_killed = {"done": False}

    def fake_stage(compute, lid, src, dst, **kwargs):
        backend = backend_holder[0]
        if len(backend.handles) == 2 and not staging_killed["done"]:
            staging_killed["done"] = True
            backend.units[backend.handles[1]].state = BackendState.GONE
            raise LeaseRejected("unit gone during staging", "state")
        return orig_stage(compute, lid, src, dst, **kwargs)

    monkeypatch.setattr("multivac_rsi.agent_cpu.stage_agent_files", fake_stage)

    exec_timeouts: list[int] = []

    def fake_exec(self, handle, argv, env, timeout_s, *, inactivity_timeout_s=0):
        exec_timeouts.append(int(timeout_s))
        if handle == self.handles[0]:
            self.units[handle].state = BackendState.GONE
            raise LeaseRejected("execution lease is terminal", "state")
        return ExecResult(
            0,
            json.dumps({"ok": True, "stop": "lower_finished", "session_id": "layer-sid", "harness": "dsh"}) + "\n",
            "",
            0.1,
        )

    monkeypatch.setattr(_RetainedLayerBackend, "exec", fake_exec)
    for name in ("ensure_workspace_git_for_codex_sandbox", "ensure_workspace_agents_for_codex_sandbox", "_pull_worker_live_env"):
        monkeypatch.setattr("multivac_rsi.agent_cpu." + name, lambda *a, **k: None)

    from multivac_rsi.run_config import RunConfig, run_from_config
    _LayerSessionSetup.rebound = []
    report = run_from_config(RunConfig.load(path))

    assert report["ok"] is True
    assert len(backend_holder[0].handles) == 3
    assert len(seen_calls) == 3
    # Attempt 1 had spec.timeout_s=3600; attempt 2 shrank to ~1300-1600 (wall_s=2500 - reserve - 900 grace).
    assert seen_calls[0]["outer_timeout_s"] == 3600
    assert 700 <= seen_calls[1]["outer_timeout_s"] <= 1700
    # Attempt 3 (after staging replacement) kept the reduced timeout_s and did not collapse to 1 + grace.
    assert seen_calls[2]["outer_timeout_s"] == seen_calls[1]["outer_timeout_s"]
    assert len(exec_timeouts) == 2
    assert exec_timeouts[1] > 1800

    config = RunConfig.load(path)
    events = [json.loads(line) for line in (config.run_dir / "monitor_trajectory.jsonl").read_text().splitlines()]
    replaced = [row for row in events if row["event"] == "agent_worker_replaced"]
    assert [row["stage"] for row in replaced] == ["session", "staging"]
    assert replaced[1]["session_spent_s"] < 50


@pytest.mark.parametrize(
    "symlink_case",
    [
        "retained_ws_harness",
        "retained_ws_harness_dsh",
        "retained_ws_profile",
        "checkpoint_dest",
        "native_resume_receipt",
        "checkpoint_snapshot",
        "stage_dir_rsi",
        "stage_dir_start_json",
    ],
)
def test_session_replacement_symlink_paths_fail_closed_before_prepare_restore(tmp_path, monkeypatch, symlink_case):
    """All symlinked workspace/checkpoint/stage paths fail closed with backend.prepared == []."""
    import shutil

    monkeypatch.setattr("multivac_rsi.runner.native_checkpoint._decode", lambda raw, *a: raw)
    path, raw = setup_config(tmp_path)
    task_path = tmp_path / "package" / "task.json"
    task_spec = json.loads(task_path.read_text(encoding="utf-8"))
    task_spec["budget"]["wall_s"] = 5000
    task_spec.setdefault("extra", {})["placement_timeout_s"] = 60
    task_path.write_text(json.dumps(task_spec), encoding="utf-8")

    raw["agent"].update(
        harness="dsh",
        session_id="layer-sid",
        timeout_s=3600,
        transport="compute_worker",
        worker=worker_settings(),
        evidence={"native_trace": "disabled", "native_checkpoint": "required", "max_bytes": 65536, "stream_interval_s": 1},
    )
    plugin_name = f"layer-symlink-{symlink_case}"
    raw["task_setup"] = {"plugin": plugin_name}
    path.write_text(json.dumps(raw), encoding="utf-8")

    backend_holder: list[_RetainedLayerBackend] = []

    class _TestSetup(_LayerSessionSetup):
        def bind_worker(self, host, package, compute, lease):
            if self._coordinator is None:
                coord = _layer_coordinator_stub(tmp_path, host)
                with coord._cond:
                    coord._delivered.add("a001")
                    coord.activations.append({"id": "a001", "state": "closed"})
                self._coordinator = coord
            super().bind_worker(host, package, compute, lease)

    class _Entry:
        name = plugin_name

        def load(self):
            return _TestSetup

    monkeypatch.setattr("multivac_rsi.plugin_reference.metadata.entry_points", lambda: {"multivac_rsi.task_setups": [_Entry()]})
    monkeypatch.setattr(
        "multivac_rsi.compute.resolver.ComputeBackendResolver.create",
        lambda _r, _o: (backend_holder.append(_RetainedLayerBackend(tmp_path)) or backend_holder[-1]),
    )

    run_dir = path.parent / raw["run_dir"]
    ckpt_snapshot = run_dir / "agent_process" / "native_checkpoint" / CHECKPOINT_SNAPSHOT_REL
    decoy_dir = tmp_path / "decoy_dir"
    decoy_dir.mkdir(parents=True, exist_ok=True)
    decoy_file = tmp_path / "decoy_file"
    decoy_file.write_text("decoy\n", encoding="utf-8")

    def fake_exec(self, handle, argv, env, timeout_s, *, inactivity_timeout_s=0):
        _, manifest = _write_dsh_checkpoint_archive(ckpt_snapshot, session_id="layer-sid", workdir="/workspace")
        ws = self.workspace
        if symlink_case == "retained_ws_harness":
            (ws / "harness").symlink_to(decoy_dir)
        elif symlink_case == "retained_ws_harness_dsh":
            (ws / "harness").mkdir(parents=True, exist_ok=True)
            (ws / "harness" / "dsh").symlink_to(decoy_dir)
        elif symlink_case == "retained_ws_profile":
            (ws / "harness" / "dsh").mkdir(parents=True, exist_ok=True)
            (ws / "harness" / "dsh" / "profile").symlink_to(decoy_dir)
        elif symlink_case == "checkpoint_dest":
            dest = ws / "harness" / "dsh" / "profile" / manifest["session_relative_path"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.symlink_to(decoy_file)
        elif symlink_case == "native_resume_receipt":
            (ws / ".rsi").mkdir(parents=True, exist_ok=True)
            (ws / ".rsi" / "native_resume_receipt.json").symlink_to(decoy_file)
        elif symlink_case == "checkpoint_snapshot":
            real_archive = tmp_path / "outside_archive.tar.gz"
            ckpt_snapshot.replace(real_archive)
            ckpt_snapshot.symlink_to(real_archive)
        elif symlink_case == "stage_dir_rsi":
            stage_rsi = run_dir / "agent_stage" / ".rsi"
            shutil.rmtree(stage_rsi)
            stage_rsi.symlink_to(decoy_dir)
        elif symlink_case == "stage_dir_start_json":
            (run_dir / "agent_stage" / ".rsi" / "start.json").symlink_to(decoy_file)
        self.units[handle].state = BackendState.GONE
        raise LeaseRejected("execution lease is terminal", "state")

    monkeypatch.setattr(_RetainedLayerBackend, "exec", fake_exec)
    for name in ("ensure_workspace_git_for_codex_sandbox", "ensure_workspace_agents_for_codex_sandbox", "_pull_worker_live_env"):
        monkeypatch.setattr("multivac_rsi.agent_cpu." + name, lambda *a, **k: None)

    from multivac_rsi.run_config import RunConfig, run_from_config
    with pytest.raises(LeaseRejected):
        run_from_config(RunConfig.load(path))

    assert len(backend_holder[0].provisioned) == 1
    assert backend_holder[0].prepared == []


def test_apply_session_replacement_patch_rejects_symlinks(tmp_path):
    """_apply_session_replacement_patch rejects symlinked stage_dir, .rsi, start.json, and uses atomic_write."""
    stage_link = tmp_path / "stage_link"
    real_stage = tmp_path / "real_stage"
    (real_stage / ".rsi").mkdir(parents=True)
    stage_link.symlink_to(real_stage)
    with pytest.raises(ValueError, match="stage_dir cannot be a symlink"):
        agent_cpu._apply_session_replacement_patch({"stage_dir": stage_link}, {"opening_sent": True})

    stage2 = tmp_path / "stage2"
    stage2.mkdir()
    decoy_dir = tmp_path / "decoy_dir"
    decoy_dir.mkdir()
    (stage2 / ".rsi").symlink_to(decoy_dir)
    with pytest.raises(ValueError, match="staged .rsi directory cannot be a symlink"):
        agent_cpu._apply_session_replacement_patch({"stage_dir": stage2}, {"opening_sent": True})

    stage3 = tmp_path / "stage3"
    (stage3 / ".rsi").mkdir(parents=True)
    decoy_file = tmp_path / "decoy_file"
    decoy_file.write_text("x", encoding="utf-8")
    (stage3 / ".rsi" / "start.json").symlink_to(decoy_file)
    with pytest.raises(ValueError, match="staged .rsi/start.json cannot be a symlink"):
        agent_cpu._apply_session_replacement_patch({"stage_dir": stage3}, {"opening_sent": True})


def test_start_config_and_agent_worker_continuation_precedence(tmp_path, monkeypatch):
    """_start_config loads start.json, respects RSI_AGENT_RUNTIME_CONFIG & native_resume_input, rejects symlinks; continuation sets opening_sent=False."""
    from multivac_rsi.agent_driver import AgentDriverSpec
    from multivac_rsi.agent_process import AgentProcessSpec
    from multivac_rsi.agent_worker import _run_configured_worker
    from multivac_rsi.runner import main as runner_main
    from multivac_rsi.runner.trace_evidence import AgentEvidenceSpec

    args = SimpleNamespace(harness="dsh", session_id="layer-sid", prompt=None)
    workdir = tmp_path / "workdir"
    rsi_dir = workdir / ".rsi"
    rsi_dir.mkdir(parents=True)
    (rsi_dir / "inventory.json").write_text(json.dumps({"layer": {"role": "layer"}}) + "\n", encoding="utf-8")
    (rsi_dir / "opening_brief.md").write_text("brief\n", encoding="utf-8")
    (rsi_dir / "start.json").write_text(
        json.dumps({"opening_sent": True, "native_session_restore": {"session_id": "from-file"}}) + "\n",
        encoding="utf-8",
    )

    monkeypatch.delenv("RSI_AGENT_RUNTIME_CONFIG", raising=False)
    monkeypatch.delenv("RSI_AGENT_GATE", raising=False)
    monkeypatch.delenv("RSI_AGENT_BASE_URL", raising=False)

    cfg = runner_main._start_config(args, workdir=workdir)
    assert cfg["opening_sent"] is True
    assert cfg["native_session_restore"] == {"session_id": "from-file"}

    monkeypatch.setenv(
        "RSI_AGENT_RUNTIME_CONFIG",
        json.dumps({"opening_sent": False, "native_session_restore": {"session_id": "from-env"}}),
    )
    cfg_env = runner_main._start_config(args, workdir=workdir)
    assert cfg_env["opening_sent"] is False
    assert cfg_env["native_session_restore"] == {"session_id": "from-env"}

    # Even without opening_sent in env, native_resume_input prevents stale start.json opening_sent=True.
    monkeypatch.setenv(
        "RSI_AGENT_RUNTIME_CONFIG",
        json.dumps({"native_resume_input": "continue turn", "native_session_restore": {"session_id": "from-env"}}),
    )
    cfg_resume = runner_main._start_config(args, workdir=workdir)
    assert "opening_sent" not in cfg_resume

    # agent_worker continuation explicitly writes opening_sent=False into RSI_AGENT_RUNTIME_CONFIG.
    backend = _RetainedLayerBackend(tmp_path)
    host = Host.create(make_task(strict=False), backend, tmp_path / "run")
    try:
        ep = tmp_path / "ep"
        ep.mkdir()
        captured_env: dict[str, str] = {}

        def fake_worker(compute, **kwargs):
            captured_env.update(kwargs["env"])
            return ExecResult(0, json.dumps({"ok": True, "stop": "lower_finished"}) + "\n", "", 0.1)

        monkeypatch.setattr("multivac_rsi.agent_worker.run_agent_cpu_worker", fake_worker)
        monkeypatch.setattr("multivac_rsi.agent_worker.bind_agent_runtime_authority", lambda h, e: None)
        spec = AgentProcessSpec(
            harness="dsh",
            driver=AgentDriverSpec(base_url="http://127.0.0.1:9", api_key_env="", model="m", api_protocol="chat_completions"),
            python="python3",
            session_id="layer-sid",
            timeout_s=600,
            evidence=AgentEvidenceSpec(native_trace="disabled", native_checkpoint="required"),
        )
        worker_cfg = {
            "role": "agent",
            "workdir": "/workspace",
            "image": TEST_RUNNER_IMAGE,
            "gate": {"listen": "127.0.0.1:0", "advertise_host": "host.docker.internal"},
            "resources": {},
        }
        _run_configured_worker(
            host,
            spec,
            worker_cfg,
            stage_dir=workdir,
            opening_sent=True,
            continuation={
                "binding": {"session_id": "layer-sid"},
                "prompt": "resume input prompt",
                "episode": str(ep),
                "checkpoint_sha256": "0" * 64,
                "runtime_source_root": None,
            },
        )
        runtime_out = json.loads(captured_env["RSI_AGENT_RUNTIME_CONFIG"])
        assert runtime_out["opening_sent"] is False
        assert runtime_out["native_resume_input"] == "resume input prompt"

        # Feed that exact runtime env back into _start_config + _run_started against stale start.json(opening_sent=True).
        monkeypatch.setenv("RSI_AGENT_RUNTIME_CONFIG", captured_env["RSI_AGENT_RUNTIME_CONFIG"])
        monkeypatch.setenv("RSI_AGENT_GATE", "tcp://127.0.0.1:9")
        monkeypatch.setenv("RSI_AGENT_GATE_TOKEN", "tok")
        resumed_cfg = runner_main._start_config(args, workdir=workdir)
        assert resumed_cfg["opening_sent"] is False

        seen_prompts: list[str] = []

        class _Harness:
            def run_turn(self, prompt, session_id=None):
                seen_prompts.append(prompt)
                return SimpleNamespace(status="ok")

            def stop(self):
                pass

        replies = iter([
            {"ok": True, "result": {"state": "activation", "activation": "a001", "prompt": "brief 1", "round": 1}},
            {"ok": True, "result": {"activation_open": False}},
            {"ok": True, "result": {"state": "finished", "lower": {"state": "completed"}}},
        ])
        monkeypatch.setattr(runner_main, "_gate_call", lambda _req: next(replies))
        monkeypatch.setattr(runner_main, "_at_rest_hooks", lambda *a, **k: None)
        monkeypatch.setattr(runner_main, "_live_stream", lambda *a, **k: SimpleNamespace(stop=lambda: None))
        monkeypatch.setattr(runner_main, "_with_snapshot_counts", lambda r, *a, **k: r)
        rc = runner_main._run_started(
            _Harness(),
            SimpleNamespace(name="dsh"),
            args,
            workdir,
            resumed_cfg,
            evidence=AgentEvidenceSpec(native_trace="disabled"),
            sensitive=(),
        )
        assert rc == 0
        assert seen_prompts == ["resume input prompt\n\nbrief 1"]
    finally:
        host.close()

    # Symlinked .rsi and start.json rejections in _start_config.
    bad_start = tmp_path / "bad_start"
    (bad_start / ".rsi").mkdir(parents=True)
    decoy_file = tmp_path / "decoy_file"
    decoy_file.write_text("{}", encoding="utf-8")
    (bad_start / ".rsi" / "start.json").symlink_to(decoy_file)
    with pytest.raises(ValueError, match="staged .rsi/start.json cannot be a symlink"):
        runner_main._start_config(args, workdir=bad_start)

    bad_rsi = tmp_path / "bad_rsi"
    bad_rsi.mkdir()
    decoy_dir = tmp_path / "decoy_dir"
    decoy_dir.mkdir()
    (bad_rsi / ".rsi").symlink_to(decoy_dir)
    with pytest.raises(ValueError, match="staged .rsi directory cannot be a symlink"):
        runner_main._start_config(args, workdir=bad_rsi)


# ---------------------------------------------------------------------------
# Batch 58 Track 58-A: sliding-window budget, active_uncommitted, on_recovery_exhausted
# ---------------------------------------------------------------------------


def test_session_recovery_constants_and_option_validation(tmp_path):
    assert agent_cpu.SESSION_RECOVERY_WINDOW_LIMIT == 2
    assert agent_cpu.SESSION_RECOVERY_WINDOW_S == 3600.0
    assert agent_cpu.SESSION_RECOVERY_MAX_TOTAL == 20
    assert agent_cpu.SESSION_ACTIVATION_MAX_RETRIES == 2
    assert agent_cpu.SESSION_WORKER_LOST_RETRIES == agent_cpu.SESSION_RECOVERY_WINDOW_LIMIT == 2

    backend = _RetainedLayerBackend(tmp_path)
    host = Host.create(make_task(strict=False), backend, tmp_path / "run")
    try:
        compute = host.host_compute()
        base = {
            "harness": "dsh",
            "prompt": "task",
            "timeout_s": 60,
            "image": TEST_RUNNER_IMAGE,
        }
        bad_cases = [
            {"session_recovery_window_limit": -1},
            {"session_recovery_window_limit": True},
            {"session_recovery_window_limit": 1.5},
            {"session_recovery_window_s": 0},
            {"session_recovery_window_s": -10.0},
            {"session_recovery_window_s": float("nan")},
            {"session_recovery_window_s": float("inf")},
            {"session_recovery_window_s": True},
            {"session_recovery_max_total": -1},
            {"session_recovery_max_total": True},
            {"session_activation_max_retries": -1},
            {"session_activation_max_retries": True},
            {"recovery_clock": "not-callable"},
            {"on_recovery_exhausted": "not-callable"},
        ]
        for extra in bad_cases:
            with pytest.raises(ValueError):
                run_agent_cpu_worker(compute, **{**base, **extra})
        assert len(backend.provisioned) == 0
    finally:
        host.close()


def test_session_recovery_sliding_window_and_total_cap(tmp_path, monkeypatch):
    # A. 2 replacements within 3600s succeed; 3rd within 3600s fails with window_budget_exhausted.
    backend = _RetainedLayerBackend(tmp_path / "win")
    host = Host.create(make_task(strict=False), backend, tmp_path / "win_run")
    host.gateway.lease_retry_backoff_s = 0
    try:
        compute = host.host_compute()
        rec_clock = Clock()
        seen_info: list[dict] = []

        def fake_exec(self, lease, argv, **kwargs):
            rec_clock.sleep(100.0)
            raise LeaseRejected("execution lease is terminal", "state")

        monkeypatch.setattr(type(compute), "exec", fake_exec)
        monkeypatch.setattr(type(compute), "state", lambda self, lease: LeaseState.FAILED)
        for name in ("ensure_workspace_git_for_codex_sandbox", "ensure_workspace_agents_for_codex_sandbox", "_pull_worker_live_env"):
            monkeypatch.setattr("multivac_rsi.agent_cpu." + name, lambda *a, **k: None)

        def on_replacing(_c, info):
            seen_info.append(dict(info))
            return {"stage_metadata_only": True, "opening_sent": False}

        with pytest.raises(LeaseRejected) as exc_info:
            run_agent_cpu_worker(
                compute,
                harness="dsh",
                prompt="task",
                timeout_s=60,
                image=TEST_RUNNER_IMAGE,
                stage_dir=_staged(tmp_path / "win"),
                evidence_dir=tmp_path / "win_evid",
                on_ready=lambda c, l: None,
                on_reacquired=lambda c, l: None,
                on_session_replacing=on_replacing,
                recovery_clock=rec_clock,
            )

        assert len(backend.provisioned) == 3
        assert len(seen_info) == 2
        assert seen_info[0]["attempt"] == 1
        assert seen_info[0]["max_attempts"] == agent_cpu.SESSION_RECOVERY_MAX_TOTAL == 20
        assert seen_info[0]["recovery_budget"] == {
            "replacements_in_window": 1,
            "window_limit": 2,
            "window_s": 3600.0,
            "total_replacements": 1,
            "max_total_replacements": 20,
        }
        assert seen_info[1]["recovery_budget"]["replacements_in_window"] == 2
        assert seen_info[1]["recovery_budget"]["total_replacements"] == 2
        detail = exc_info.value.infrastructure_failure
        assert detail["replacements_in_window"] == 2
        assert detail["window_s"] == 3600.0
        assert detail["total_replacements"] == 2
        assert detail["max_total_replacements"] == 20
        assert detail["exhausted_reason"] == "window_budget_exhausted"

        retry_notes = _notes(host, "lost_worker_release_retry")
        assert len(retry_notes) == 2
        assert retry_notes[1].data["replacements_in_window"] == 2
        assert retry_notes[1].data["total_replacements"] == 2
        [not_rep] = _notes(host, "lost_worker_not_replaced")
        assert not_rep.data["exhausted_reason"] == "window_budget_exhausted"
        assert not_rep.data["replacements_in_window"] == 2
    finally:
        host.close()

    # B. Advancing recovery_clock > 3600s allows 5+ spaced replacements across windows.
    backend_b = _RetainedLayerBackend(tmp_path / "spaced")
    host_b = Host.create(make_task(strict=False), backend_b, tmp_path / "spaced_run")
    host_b.gateway.lease_retry_backoff_s = 0
    try:
        compute_b = host_b.host_compute()
        rec_clock_b = Clock()
        calls = {"n": 0}
        spaced_budgets: list[dict] = []

        def fake_exec_b(self, lease, argv, **kwargs):
            calls["n"] += 1
            if calls["n"] <= 5:
                rec_clock_b.sleep(3601.0)
                raise LeaseRejected("execution lease is terminal", "state")
            return ExecResult(0, json.dumps({"ok": True, "stop": "lower_finished"}) + "\n", "", 0.1)

        monkeypatch.setattr(type(compute_b), "exec", fake_exec_b)
        monkeypatch.setattr(type(compute_b), "state", lambda self, lease: LeaseState.FAILED)

        result = run_agent_cpu_worker(
            compute_b,
            harness="dsh",
            prompt="task",
            timeout_s=60,
            image=TEST_RUNNER_IMAGE,
            stage_dir=_staged(tmp_path / "spaced"),
            evidence_dir=tmp_path / "spaced_evid",
            on_ready=lambda c, l: None,
            on_reacquired=lambda c, l: None,
            on_session_replacing=lambda _c, info: (spaced_budgets.append(dict(info["recovery_budget"])) or {"stage_metadata_only": True}),
            recovery_clock=rec_clock_b,
        )
        assert result.exit_code == 0
        assert len(backend_b.provisioned) == 6
        assert [b["replacements_in_window"] for b in spaced_budgets] == [1, 1, 1, 1, 1]
        assert [b["total_replacements"] for b in spaced_budgets] == [1, 2, 3, 4, 5]
    finally:
        host_b.close()

    # C. Explicit session_recovery_max_total=3 and default SESSION_RECOVERY_MAX_TOTAL=20 stop with total_budget_exhausted.
    for max_total in (3, None):
        sub = tmp_path / f"cap_{max_total}"
        sub.mkdir()
        backend_c = _RetainedLayerBackend(sub)
        host_c = Host.create(make_task(strict=False), backend_c, sub / "run")
        host_c.gateway.lease_retry_backoff_s = 0
        try:
            compute_c = host_c.host_compute()
            rec_clock_c = Clock()
            expected_cap = 20 if max_total is None else max_total

            def fake_exec_c(self, lease, argv, **kwargs):
                rec_clock_c.sleep(3601.0)
                raise LeaseRejected("execution lease is terminal", "state")

            monkeypatch.setattr(type(compute_c), "exec", fake_exec_c)
            monkeypatch.setattr(type(compute_c), "state", lambda self, lease: LeaseState.FAILED)

            kw = {}
            if max_total is not None:
                kw["session_recovery_max_total"] = max_total
            with pytest.raises(LeaseRejected) as exc_c:
                run_agent_cpu_worker(
                    compute_c,
                    harness="dsh",
                    prompt="task",
                    timeout_s=60,
                    image=TEST_RUNNER_IMAGE,
                    stage_dir=_staged(sub),
                    evidence_dir=sub / "evid",
                    on_ready=lambda c, l: None,
                    on_reacquired=lambda c, l: None,
                    on_session_replacing=lambda _c, _info: {"stage_metadata_only": True},
                    recovery_clock=rec_clock_c,
                    **kw,
                )
            assert len(backend_c.provisioned) == expected_cap + 1
            detail_c = exc_c.value.infrastructure_failure
            assert detail_c["exhausted_reason"] == "total_budget_exhausted"
            assert detail_c["total_replacements"] == expected_cap
            assert detail_c["max_total_replacements"] == expected_cap
        finally:
            host_c.close()


def test_session_recovery_active_uncommitted_per_activation_cap_and_guards(tmp_path, monkeypatch):
    for name in ("ensure_workspace_git_for_codex_sandbox", "ensure_workspace_agents_for_codex_sandbox", "_pull_worker_live_env"):
        monkeypatch.setattr("multivac_rsi.agent_cpu." + name, lambda *a, **k: None)

    # 1. Per-activation cap <= 2: attempts 1 & 2 call prepare_active_retry; 3rd refuses BEFORE patch or prepare_active_retry.
    sub1 = tmp_path / "cap2"
    sub1.mkdir()
    stage1 = _staged(sub1)
    (stage1 / ".rsi" / "start.json").write_text(json.dumps({"opening_sent": False}) + "\n", encoding="utf-8")
    backend1 = _RetainedLayerBackend(sub1)
    host1 = Host.create(make_task(strict=False), backend1, sub1 / "run")
    host1.gateway.lease_retry_backoff_s = 0
    try:
        compute1 = host1.host_compute()
        clock1 = Clock()
        prep_calls = {"n": 0}
        seen_retries: list[dict] = []

        def fake_exec1(self, lease, argv, **kwargs):
            clock1.sleep(3601.0)
            raise LeaseRejected("execution lease is terminal", "state")

        monkeypatch.setattr(type(compute1), "exec", fake_exec1)
        monkeypatch.setattr(type(compute1), "state", lambda self, lease: LeaseState.FAILED)

        def prepare_cb():
            prep_calls["n"] += 1

        def on_replacing1(_c, info):
            seen_retries.append(dict(info["activation_retries"]))
            assert info["activation_max_retries"] == 2
            return {
                "activation_key": "a002:1",
                "prepare_active_retry": prepare_cb,
                "stage_metadata_only": True,
                "opening_sent": True,
                "native_session_restore": {"session_id": "layer-sid"},
            }

        with pytest.raises(LeaseRejected) as exc1:
            run_agent_cpu_worker(
                compute1,
                harness="dsh",
                prompt="task",
                timeout_s=60,
                image=TEST_RUNNER_IMAGE,
                stage_dir=stage1,
                evidence_dir=sub1 / "evid",
                on_ready=lambda c, l: None,
                on_reacquired=lambda c, l: None,
                on_session_replacing=on_replacing1,
                recovery_clock=clock1,
            )
        assert prep_calls["n"] == 2
        assert seen_retries == [{}, {"a002:1": 1}, {"a002:1": 2}]
        assert len(backend1.provisioned) == 3
        assert exc1.value.infrastructure_failure["exhausted_reason"] == "activation_retry_exhausted"
        assert exc1.value.infrastructure_failure["activation_key"] == "a002:1"
        start_doc = json.loads((stage1 / ".rsi" / "start.json").read_text(encoding="utf-8"))
        assert "activation_key" not in start_doc
        assert "prepare_active_retry" not in start_doc
        [not_rep] = _notes(host1, "lost_worker_not_replaced")
        assert not_rep.data["exhausted_reason"] == "activation_retry_exhausted"
        assert not_rep.data["activation_key"] == "a002:1"
    finally:
        host1.close()

    # 2. Fresh activation_key gets its own 2 retries; a001 lossless fresh restart works too.
    sub2 = tmp_path / "fresh_key"
    sub2.mkdir()
    backend2 = _RetainedLayerBackend(sub2)
    host2 = Host.create(make_task(strict=False), backend2, sub2 / "run")
    host2.gateway.lease_retry_backoff_s = 0
    try:
        compute2 = host2.host_compute()
        clock2 = Clock()
        exec_n = {"n": 0}
        prep_log: list[str] = []

        def fake_exec2(self, lease, argv, env=None, **kwargs):
            exec_n["n"] += 1
            if exec_n["n"] <= 4:
                clock2.sleep(3601.0)
                raise LeaseRejected("execution lease is terminal", "state")
            runtime = json.loads((env or {}).get("RSI_AGENT_RUNTIME_CONFIG") or "{}")
            assert "activation_key" not in runtime
            assert "prepare_active_retry" not in runtime
            return ExecResult(0, json.dumps({"ok": True, "stop": "lower_finished"}) + "\n", "", 0.1)

        monkeypatch.setattr(type(compute2), "exec", fake_exec2)
        monkeypatch.setattr(type(compute2), "state", lambda self, lease: LeaseState.FAILED)

        def on_replacing2(_c, info):
            key = "a001:1" if info["attempt"] <= 2 else "a002:2"
            return {
                "activation_key": key,
                "prepare_active_retry": lambda k=key: prep_log.append(k),
                "stage_metadata_only": True,
                "opening_sent": key != "a001:1",
                "native_session_restore": None if key == "a001:1" else {"session_id": "layer-sid"},
            }

        res2 = run_agent_cpu_worker(
            compute2,
            harness="dsh",
            prompt="task",
            timeout_s=60,
            image=TEST_RUNNER_IMAGE,
            stage_dir=_staged(sub2),
            evidence_dir=sub2 / "evid",
            on_ready=lambda c, l: None,
            on_reacquired=lambda c, l: None,
            on_session_replacing=on_replacing2,
            recovery_clock=clock2,
        )
        assert res2.exit_code == 0
        assert prep_log == ["a001:1", "a001:1", "a002:2", "a002:2"]
    finally:
        host2.close()

    # 3. Failing prepare_active_retry, hook-raised recovery_reason, and non-recoverable "active" all fail closed without mutating options.
    for mode in ("prep_fails", "hook_cap_err", "active_refused"):
        sub3 = tmp_path / mode
        sub3.mkdir()
        stage3 = _staged(sub3)
        initial_start = json.dumps({"opening_sent": False, "native_session_restore": None}) + "\n"
        (stage3 / ".rsi" / "start.json").write_text(initial_start, encoding="utf-8")
        backend3 = _RetainedLayerBackend(sub3)
        host3 = Host.create(make_task(strict=False), backend3, sub3 / "run")
        host3.gateway.lease_retry_backoff_s = 0
        try:
            compute3 = host3.host_compute()
            seen_exhaust: list[dict] = []

            def fake_exec3(self, lease, argv, **kwargs):
                raise LeaseRejected("execution lease is terminal", "state")

            monkeypatch.setattr(type(compute3), "exec", fake_exec3)
            monkeypatch.setattr(type(compute3), "state", lambda self, lease: LeaseState.FAILED)

            def on_replacing3(_c, _info):
                if mode == "hook_cap_err":
                    err = ValueError("cap reached in hook")
                    err.recovery_reason = "activation_retry_exhausted"
                    err.activation_key = "a004:3"
                    raise err
                if mode == "active_refused":
                    raise ValueError("layer coordinator has an active open activation")
                return {
                    "activation_key": "a002:1",
                    "timeout_s": 30,
                    "opening_sent": True,
                    "native_session_restore": {"session_id": "should-not-write"},
                    "prepare_active_retry": lambda: (_ for _ in ()).throw(RuntimeError("rollback failed")),
                }

            with pytest.raises(LeaseRejected) as exc3:
                run_agent_cpu_worker(
                    compute3,
                    harness="dsh",
                    prompt="task",
                    timeout_s=60,
                    image=TEST_RUNNER_IMAGE,
                    stage_dir=stage3,
                    evidence_dir=sub3 / "evid",
                    on_ready=lambda c, l: None,
                    on_reacquired=lambda c, l: None,
                    on_session_replacing=on_replacing3,
                    on_recovery_exhausted=lambda _c, info: (seen_exhaust.append(info) or None),
                )
            assert len(backend3.provisioned) == 1
            assert len(seen_exhaust) == 1
            if mode == "hook_cap_err":
                assert seen_exhaust[0]["reason"] == "activation_retry_exhausted"
                assert seen_exhaust[0]["activation_key"] == "a004:3"
                assert exc3.value.infrastructure_failure["exhausted_reason"] == "activation_retry_exhausted"
            elif mode == "prep_fails":
                assert seen_exhaust[0]["reason"] == "non_recoverable"
                assert seen_exhaust[0]["activation_key"] == "a002:1"
                assert seen_exhaust[0]["total_replacements"] == 0
                assert (stage3 / ".rsi" / "start.json").read_text(encoding="utf-8") == initial_start
            else:
                assert seen_exhaust[0]["reason"] == "non_recoverable"
        finally:
            host3.close()


@pytest.mark.parametrize(
    "exhaust_case",
    [
        "total_budget_exhausted",
        "window_budget_exhausted",
        "activation_retry_exhausted",
        "not_replaceable",
        "non_recoverable",
        "timeout",
        "killed",
        "rejected",
        "unknown",
    ],
)
def test_session_recovery_on_recovery_exhausted_returns_synthetic_result_and_never_replaces_terminal(
    tmp_path, monkeypatch, exhaust_case
):
    for name in ("ensure_workspace_git_for_codex_sandbox", "ensure_workspace_agents_for_codex_sandbox", "_pull_worker_live_env"):
        monkeypatch.setattr("multivac_rsi.agent_cpu." + name, lambda *a, **k: None)

    backend = _RetainedLayerBackend(tmp_path)
    host = Host.create(make_task(strict=False), backend, tmp_path / "run")
    host.gateway.lease_retry_backoff_s = 0
    _STOP.clear()
    try:
        compute = host.host_compute()
        clock = Clock()
        seen_exhaust: list[dict] = []

        def fake_exec(self, lease, argv, **kwargs):
            clock.sleep(10.0)
            raise LeaseRejected("execution lease is terminal", "state")

        monkeypatch.setattr(type(compute), "exec", fake_exec)
        if exhaust_case == "timeout":
            monkeypatch.setattr(type(compute), "state", lambda self, lease: LeaseState.TIMEOUT)
        elif exhaust_case == "killed":
            monkeypatch.setattr(type(compute), "state", lambda self, lease: LeaseState.KILLED)
        elif exhaust_case == "rejected":
            monkeypatch.setattr(type(compute), "state", lambda self, lease: LeaseState.REJECTED)
        elif exhaust_case == "unknown":
            monkeypatch.setattr(type(compute), "state", lambda self, lease: (_ for _ in ()).throw(KeyError(lease)))
        else:
            monkeypatch.setattr(type(compute), "state", lambda self, lease: LeaseState.FAILED)

        def on_replacing(_c, _info):
            if exhaust_case == "non_recoverable":
                raise ValueError("active activation")
            if exhaust_case == "activation_retry_exhausted":
                return {"activation_key": "a002:1", "stage_metadata_only": True}
            return {"stage_metadata_only": True}

        synthetic = ExecResult(0, json.dumps({"ok": True, "stop": "graceful_finish"}) + "\n", "", 0.2)

        def on_exhausted(_c, info):
            seen_exhaust.append(info)
            return synthetic

        kwargs = {
            "harness": "dsh",
            "prompt": "task",
            "timeout_s": 60,
            "image": TEST_RUNNER_IMAGE,
            "stage_dir": _staged(tmp_path),
            "evidence_dir": tmp_path / "evid",
            "on_ready": lambda c, l: None,
            "on_session_replacing": on_replacing,
            "on_recovery_exhausted": on_exhausted,
            "recovery_clock": clock,
        }
        if exhaust_case != "not_replaceable":
            kwargs["on_reacquired"] = lambda c, l: None
        if exhaust_case == "total_budget_exhausted":
            kwargs["session_recovery_max_total"] = 0
        elif exhaust_case == "window_budget_exhausted":
            kwargs["session_recovery_window_limit"] = 0
        elif exhaust_case == "activation_retry_exhausted":
            kwargs["session_activation_max_retries"] = 0

        res = run_agent_cpu_worker(compute, **kwargs)
        assert res is synthetic
        assert len(backend.provisioned) == 1
        assert len(seen_exhaust) == 1
        expected_reason = (
            "non_recoverable"
            if exhaust_case in ("timeout", "killed", "rejected", "unknown")
            else exhaust_case
        )
        assert seen_exhaust[0]["reason"] == expected_reason
        assert seen_exhaust[0]["evidence_dir"] == tmp_path / "evid"
        assert isinstance(seen_exhaust[0]["error"], LeaseRejected)
    finally:
        _STOP.clear()
        host.close()


def test_session_recovery_on_recovery_exhausted_none_raise_and_stop_guards(tmp_path, monkeypatch):
    for name in ("ensure_workspace_git_for_codex_sandbox", "ensure_workspace_agents_for_codex_sandbox", "_pull_worker_live_env"):
        monkeypatch.setattr("multivac_rsi.agent_cpu." + name, lambda *a, **k: None)

    # 1. Returning None re-raises original error; raising callback notes error & re-raises original error.
    for cb_mode in ("returns_none", "raises_cb", "bad_return"):
        sub = tmp_path / cb_mode
        sub.mkdir()
        backend = _RetainedLayerBackend(sub)
        host = Host.create(make_task(strict=False), backend, sub / "run")
        host.gateway.lease_retry_backoff_s = 0
        try:
            compute = host.host_compute()
            monkeypatch.setattr(type(compute), "exec", lambda *a, **k: (_ for _ in ()).throw(LeaseRejected("execution lease is terminal", "state")))
            monkeypatch.setattr(type(compute), "state", lambda self, lease: LeaseState.FAILED)

            def on_exhausted(_c, _info):
                if cb_mode == "returns_none":
                    return None
                if cb_mode == "bad_return":
                    return "not-an-exec-result"
                raise RuntimeError("exhaust callback failed")

            with pytest.raises(LeaseRejected) as exc:
                run_agent_cpu_worker(
                    compute,
                    harness="dsh",
                    prompt="task",
                    timeout_s=60,
                    image=TEST_RUNNER_IMAGE,
                    stage_dir=_staged(sub),
                    evidence_dir=sub / "evid",
                    on_ready=lambda c, l: None,
                    on_reacquired=lambda c, l: None,
                    on_session_replacing=lambda _c, _i: {},
                    on_recovery_exhausted=on_exhausted,
                    session_recovery_max_total=0,
                )
            if cb_mode == "raises_cb":
                assert isinstance(exc.value.__cause__, RuntimeError)
                assert len(_notes(host, "lost_worker_not_replaced")) == 2
            elif cb_mode == "bad_return":
                assert isinstance(exc.value.__cause__, TypeError)
                assert len(_notes(host, "lost_worker_not_replaced")) == 2
            else:
                assert exc.value.__cause__ is None
                assert len(_notes(host, "lost_worker_not_replaced")) == 1
        finally:
            host.close()

    # 2. stop_requested() NEVER invokes on_recovery_exhausted (for both FAILED and TIMEOUT).
    for lease_state in (LeaseState.FAILED, LeaseState.TIMEOUT):
        sub_stop = tmp_path / f"stop_{lease_state.value}"
        sub_stop.mkdir()
        backend_s = _RetainedLayerBackend(sub_stop)
        host_s = Host.create(make_task(strict=False), backend_s, sub_stop / "run")
        host_s.gateway.lease_retry_backoff_s = 0
        _STOP.clear()
        try:
            compute_s = host_s.host_compute()
            exhaust_calls = {"n": 0}

            def fake_exec_stop(self, lease, argv, **kwargs):
                _STOP.set()
                raise LeaseRejected("execution lease is terminal", "state")

            monkeypatch.setattr(type(compute_s), "exec", fake_exec_stop)
            monkeypatch.setattr(type(compute_s), "state", lambda self, lease: lease_state)
            with pytest.raises(LeaseRejected):
                run_agent_cpu_worker(
                    compute_s,
                    harness="dsh",
                    prompt="task",
                    timeout_s=60,
                    image=TEST_RUNNER_IMAGE,
                    stage_dir=_staged(sub_stop),
                    evidence_dir=sub_stop / "evid",
                    on_ready=lambda c, l: None,
                    on_reacquired=lambda c, l: None,
                    on_session_replacing=lambda _c, _i: {},
                    on_recovery_exhausted=lambda _c, _i: exhaust_calls.__setitem__("n", exhaust_calls["n"] + 1),
                )
            assert exhaust_calls["n"] == 0
            assert len(backend_s.provisioned) == 1
        finally:
            _STOP.clear()
            host_s.close()


def test_agent_worker_forwards_recovery_options_and_exhaust_result(tmp_path, monkeypatch):
    from multivac_rsi.agent_driver import AgentDriverSpec
    from multivac_rsi.agent_process import AgentProcessSpec
    from multivac_rsi.agent_worker import _run_configured_worker
    from multivac_rsi.runner.trace_evidence import AgentEvidenceSpec

    for name in ("ensure_workspace_git_for_codex_sandbox", "ensure_workspace_agents_for_codex_sandbox", "_pull_worker_live_env"):
        monkeypatch.setattr("multivac_rsi.agent_cpu." + name, lambda *a, **k: None)

    # 1. Non-None overrides forwarded; None numeric overrides omitted so agent_cpu defaults stay authoritative.
    backend = _RetainedLayerBackend(tmp_path / "fwd")
    host = Host.create(make_task(strict=False), backend, tmp_path / "fwd_run")
    try:
        seen_kwargs: dict = {}

        def spy_worker(compute, **kwargs):
            seen_kwargs.update(kwargs)
            return ExecResult(0, json.dumps({"ok": True, "stop": "lower_finished"}) + "\n", "", 0.1)

        from multivac_rsi import agent_worker as _aw
        orig_worker = _aw.run_agent_cpu_worker
        monkeypatch.setattr("multivac_rsi.agent_worker.run_agent_cpu_worker", spy_worker)
        monkeypatch.setattr("multivac_rsi.agent_worker.bind_agent_runtime_authority", lambda h, e: None)
        spec = AgentProcessSpec(
            harness="dsh",
            driver=AgentDriverSpec(base_url="http://127.0.0.1:9", api_key_env="", model="m", api_protocol="chat_completions"),
            python="python3",
            session_id="layer-sid",
            timeout_s=600,
            evidence=AgentEvidenceSpec(native_trace="disabled", native_checkpoint="required"),
        )
        worker_cfg = {
            "role": "agent",
            "workdir": "/workspace",
            "image": TEST_RUNNER_IMAGE,
            "gate": {"listen": "127.0.0.1:0", "advertise_host": "host.docker.internal"},
            "resources": {},
        }
        exhaust_cb = lambda _c, _i: None
        clk = Clock()
        _run_configured_worker(
            host,
            spec,
            worker_cfg,
            stage_dir=_staged(tmp_path / "fwd"),
            on_recovery_exhausted=exhaust_cb,
            recovery_clock=clk,
            session_recovery_window_limit=4,
            session_recovery_window_s=None,
            session_recovery_max_total=12,
            session_activation_max_retries=None,
        )
        assert seen_kwargs["on_recovery_exhausted"] is exhaust_cb
        assert seen_kwargs["recovery_clock"] is clk
        assert seen_kwargs["session_recovery_window_limit"] == 4
        assert seen_kwargs["session_recovery_max_total"] == 12
        assert "session_recovery_window_s" not in seen_kwargs
        assert "session_activation_max_retries" not in seen_kwargs
    finally:
        host.close()

    monkeypatch.setattr("multivac_rsi.agent_worker.run_agent_cpu_worker", orig_worker)

    # 2. End-to-end through agent_worker._run_configured_worker returning synthetic ExecResult on exhaustion.
    backend2 = _RetainedLayerBackend(tmp_path / "e2e")
    host2 = Host.create(make_task(strict=False), backend2, tmp_path / "e2e_run")
    host2.gateway.lease_retry_backoff_s = 0
    try:
        monkeypatch.setattr("multivac_rsi.agent_worker.bind_agent_runtime_authority", lambda h, e: None)
        def _die_exec(self, handle, argv, env, timeout_s, *, inactivity_timeout_s=0):
            self.units[handle].state = BackendState.GONE
            raise LeaseRejected("execution lease is terminal", "state")

        monkeypatch.setattr(_RetainedLayerBackend, "exec", _die_exec)
        spec2 = AgentProcessSpec(
            harness="dsh",
            driver=AgentDriverSpec(base_url="http://127.0.0.1:9", api_key_env="", model="m", api_protocol="chat_completions"),
            python="python3",
            session_id="layer-sid",
            timeout_s=600,
            evidence=AgentEvidenceSpec(native_trace="disabled", native_checkpoint="disabled"),
        )
        worker_cfg2 = {
            "role": "agent",
            "workdir": "/workspace",
            "image": TEST_RUNNER_IMAGE,
            "gate": {"listen": "127.0.0.1:0", "advertise_host": "host.docker.internal"},
            "resources": {},
        }
        report = _run_configured_worker(
            host2,
            spec2,
            worker_cfg2,
            stage_dir=_staged(tmp_path / "e2e"),
            on_ready=lambda c, l: None,
            on_reacquired=lambda c, l: None,
            on_session_replacing=lambda _c, _i: {"stage_metadata_only": True},
            session_recovery_max_total=0,
            on_recovery_exhausted=lambda _c, info: ExecResult(
                0,
                json.dumps({"ok": True, "stop": "graceful_finish", "exhausted_reason": info["reason"], "session_id": "layer-sid", "harness": "dsh"}) + "\n",
                "",
                0.1,
            ),
        )
        assert report["ok"] is True
        assert report["stop"] == "graceful_finish"
        assert report["exhausted_reason"] == "total_budget_exhausted"
    finally:
        host2.close()

    # 3. Host-authored upper_graceful_finish / upper_degraded stay ok=True even when native_trace/native_checkpoint are required.
    for stop_name in ("upper_graceful_finish", "upper_degraded"):
        sub_req = tmp_path / f"req_{stop_name}"
        sub_req.mkdir()
        backend3 = _RetainedLayerBackend(sub_req)
        host3 = Host.create(make_task(strict=False), backend3, sub_req / "run")
        host3.gateway.lease_retry_backoff_s = 0
        try:
            monkeypatch.setattr("multivac_rsi.agent_worker.bind_agent_runtime_authority", lambda h, e: None)
            spec3 = AgentProcessSpec(
                harness="dsh",
                driver=AgentDriverSpec(base_url="http://127.0.0.1:9", api_key_env="", model="m", api_protocol="chat_completions"),
                python="python3",
                session_id="layer-sid",
                timeout_s=600,
                evidence=AgentEvidenceSpec(native_trace="required", native_checkpoint="required"),
            )
            worker_cfg3 = {
                "role": "agent",
                "workdir": "/workspace",
                "image": TEST_RUNNER_IMAGE,
                "gate": {"listen": "127.0.0.1:0", "advertise_host": "host.docker.internal"},
                "resources": {},
            }
            report3 = _run_configured_worker(
                host3,
                spec3,
                worker_cfg3,
                stage_dir=_staged(sub_req),
                on_ready=lambda c, l: None,
                on_reacquired=lambda c, l: None,
                on_session_replacing=lambda _c, _i: {"stage_metadata_only": True},
                session_recovery_max_total=0,
                on_recovery_exhausted=lambda _c, info: ExecResult(
                    0,
                    json.dumps({
                        "ok": True,
                        "stop": stop_name,
                        "host_authored": True,
                        "exhausted_reason": info["reason"],
                        "session_id": "layer-sid",
                        "harness": "dsh",
                    }) + "\n",
                    "",
                    0.1,
                ),
            )
            assert report3["ok"] is True
            assert report3["stop"] == stop_name
            assert report3["host_authored"] is True
        finally:
            host3.close()


def test_reset_detached_session_record_preserves_archives_and_refuses_symlinks(tmp_path):
    evid = tmp_path / "evid"
    evid.mkdir()
    rec = evid / "detached_session.json"

    # Existing detached_session.attempt-1.json is preserved; new records land at -1, -2.
    (evid / "detached_session.attempt-1.json").write_text(json.dumps({"n": 0}), encoding="utf-8")
    rec.write_text(json.dumps({"n": 1}), encoding="utf-8")
    agent_cpu._reset_detached_session_record(evid, 1)
    assert json.loads((evid / "detached_session.attempt-1.json").read_text()) == {"n": 0}
    assert json.loads((evid / "detached_session.attempt-1-1.json").read_text()) == {"n": 1}
    assert not rec.exists()

    rec.write_text(json.dumps({"n": 2}), encoding="utf-8")
    agent_cpu._reset_detached_session_record(evid, 1)
    assert json.loads((evid / "detached_session.attempt-1-2.json").read_text()) == {"n": 2}

    # Symlinked archive target is refused/skipped without touching decoy target.
    evid2 = tmp_path / "evid_sym"
    evid2.mkdir()
    decoy = tmp_path / "decoy.json"
    decoy.write_text("KEEP_ME", encoding="utf-8")
    (evid2 / "detached_session.attempt-1.json").symlink_to(decoy)
    rec2 = evid2 / "detached_session.json"
    rec2.write_text(json.dumps({"n": 9}), encoding="utf-8")
    agent_cpu._reset_detached_session_record(evid2, 1)
    assert (evid2 / "detached_session.attempt-1.json").is_symlink()
    assert decoy.read_text(encoding="utf-8") == "KEEP_ME"
    assert json.loads((evid2 / "detached_session.attempt-1-1.json").read_text()) == {"n": 9}
