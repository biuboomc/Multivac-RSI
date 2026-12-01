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
