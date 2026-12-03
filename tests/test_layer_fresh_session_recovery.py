"""Batch 66: Fresh-session seamless recovery for non-checkpoint upper-layer harnesses."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import make_task
from fakes import FakeGpuBackend
from multivac_rsi import agent_cpu
from multivac_rsi.agent_cpu import _apply_session_replacement_patch
from multivac_rsi.budget import LedgerKind
from multivac_rsi.compute.backend import BackendState
from multivac_rsi.compute.lease import ExecResult, LeaseRejected
from multivac_rsi.host import Host
from multivac_rsi.loop_operations.layer import LayerCoordinator, declare
from multivac_rsi.runner.engines import (
    ClaudeCodeHarness,
    CodexHarness,
    OpenCodeHarness,
    PiHarness,
)
from multivac_rsi.runner.harness import HarnessAdapterBridge
from multivac_rsi.runner.main import _run_started, _start_config
from multivac_rsi.runner.own_loop import (
    LAYER_FRESH_SESSION_RECOVERY_NOTICE,
    layer_fresh_session_recovery_notice,
)
from multivac_rsi.runner.trace_evidence import (
    ARCHIVE_REL,
    RECEIPT_REL,
    AgentEvidenceSpec,
    TraceSource,
    export_native_trace,
)
from multivac_rsi.run_config import RunConfig, _archive_prior_native_trace, run_from_config
from multivac_rsi.trace_retention import (
    SNAPSHOT_RECORD_REL,
    SNAPSHOT_REL,
    retain_worker_native_trace,
)
from test_run_config import setup_config, worker_settings
from test_session_worker_lease_recovery import (
    _LayerSessionSetup,
    _RetainedLayerBackend,
    _layer_coordinator_stub,
)


def _configure_harness_raw(raw: dict, harness: str, *, evidence: dict | None = None) -> None:
    raw["agent"].update(
        harness=harness,
        session_id="layer-sid",
        timeout_s=3600,
        transport="compute_worker",
        worker=worker_settings(),
        evidence=evidence or {"native_trace": "disabled", "native_checkpoint": "disabled", "max_bytes": 65536},
    )
    if harness == "codex":
        raw["agent"]["driver"] = {
            **raw["agent"]["driver"],
            "api_protocol": "responses",
            "output_limit_parameter": "max_output_tokens",
        }
    elif harness == "claude-code":
        raw["agent"]["driver"] = {
            **raw["agent"]["driver"],
            "api_protocol": "messages",
            "output_limit_parameter": "max_tokens",
        }
        raw["agent"].setdefault("env", {})["RSI_ACCEPTED_PROPRIETARY_HARNESSES"] = "claude-code"


def _prepare_layer_budget(path: Path) -> None:
    task_path = path.parent / "package" / "task.json"
    task_spec = json.loads(task_path.read_text(encoding="utf-8"))
    task_spec["budget"]["wall_s"] = 5000
    task_spec.setdefault("extra", {})["placement_timeout_s"] = 60
    task_path.write_text(json.dumps(task_spec), encoding="utf-8")


def _export_real_trace(root: Path, *, session_id: str, engine: str) -> tuple[Path, Path]:
    src_file = root / "trace.jsonl"
    src_file.parent.mkdir(parents=True, exist_ok=True)
    src_file.write_text(
        json.dumps({"type": "session", "id": session_id}) + "\n"
        + json.dumps({"type": "assistant", "message": {"stop_reason": "end_turn"}}) + "\n",
        encoding="utf-8",
    )
    fake_harness = SimpleNamespace(
        capabilities=lambda: SimpleNamespace(name=engine, native_trace_export=True),
        trace_sources=lambda sid: (TraceSource(root, "trace.jsonl", "native/session.jsonl"),),
    )
    tar_path = root / ARCHIVE_REL
    receipt_path = root / RECEIPT_REL
    receipt = export_native_trace(
        fake_harness,
        session_id=session_id,
        destination=tar_path,
        spec=AgentEvidenceSpec(native_trace="required", native_checkpoint="disabled", max_bytes=1024 * 1024),
    )
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt) + "\n", encoding="utf-8")
    return tar_path, receipt_path


def _patch_sandbox_helpers(monkeypatch) -> None:
    for name in ("ensure_workspace_git_for_codex_sandbox", "ensure_workspace_agents_for_codex_sandbox", "_pull_worker_live_env"):
        monkeypatch.setattr("multivac_rsi.agent_cpu." + name, lambda *a, **k: None)


# ---------------------------------------------------------------------------
# 1. idle_between fresh-session recovery, archival, and patch propagation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("harness", ["codex", "claude-code"])
def test_non_checkpoint_idle_between_recovers_via_fresh_session_and_archives_trace(tmp_path, monkeypatch, harness):
    monkeypatch.setenv("RSI_ACCEPTED_PROPRIETARY_HARNESSES", "claude-code")
    path, raw = setup_config(tmp_path)
    _prepare_layer_budget(path)
    _configure_harness_raw(raw, harness)
    plugin_name = f"layer-fresh-idle-{harness}"
    raw["task_setup"] = {"plugin": plugin_name}
    path.write_text(json.dumps(raw), encoding="utf-8")

    backend_holder: list[_RetainedLayerBackend] = []
    seen_calls: list[dict] = []

    class _TestSetup(_LayerSessionSetup):
        def bind_worker(self, host, package, compute, lease):
            if self._coordinator is None:
                coord = _layer_coordinator_stub(tmp_path, host)
                with coord._cond:
                    coord._delivered.add("a001")
                    coord.activations.append({"id": "a001", "round": 3, "state": "closed"})
                    coord.handled_round = 3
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

    orig_inner = agent_cpu._run_agent_cpu_worker

    def wrapped_inner(compute, **kwargs):
        env = dict(kwargs.get("env") or {})
        runtime = json.loads(env.get("RSI_AGENT_RUNTIME_CONFIG") or "{}")
        seen_calls.append({
            "stage_metadata_only": kwargs.get("stage_metadata_only"),
            "opening_sent": runtime.get("opening_sent"),
            "native_session_restore": runtime.get("native_session_restore"),
            "fresh_session": runtime.get("fresh_session"),
            "fresh_session_recovery": runtime.get("fresh_session_recovery"),
        })
        return orig_inner(compute, **kwargs)

    run_dir = path.parent / raw["run_dir"]
    trace_dir = run_dir / "agent_process" / "native_trace"

    def fake_exec(self, handle, argv, env, timeout_s, *, inactivity_timeout_s=0):
        if handle == self.handles[0]:
            trace_dir.mkdir(parents=True, exist_ok=True)
            (trace_dir / "session_evidence.tar.gz").write_bytes(b"prior-retained")
            (trace_dir / SNAPSHOT_REL).write_bytes(b"prior-snapshot")
            (trace_dir / SNAPSHOT_RECORD_REL).write_text(json.dumps({"ok": True}) + "\n", encoding="utf-8")
            self.units[handle].state = BackendState.GONE
            raise LeaseRejected("execution lease is terminal", "state")
        return ExecResult(
            0,
            json.dumps({"ok": True, "stop": "lower_finished", "session_id": "layer-sid", "harness": harness}) + "\n",
            "",
            0.1,
        )

    monkeypatch.setattr(_RetainedLayerBackend, "exec", fake_exec)
    monkeypatch.setattr("multivac_rsi.agent_cpu._run_agent_cpu_worker", wrapped_inner)
    _patch_sandbox_helpers(monkeypatch)

    _LayerSessionSetup.rebound = []
    report = run_from_config(RunConfig.load(path))
    assert report["ok"] is True
    assert len(seen_calls) == 2
    assert seen_calls[1]["stage_metadata_only"] is True
    assert seen_calls[1]["opening_sent"] is False
    assert seen_calls[1]["native_session_restore"] is None
    assert seen_calls[1]["fresh_session"] is True
    assert seen_calls[1]["fresh_session_recovery"] == {
        "attempt": 1,
        "completed_activations": 1,
        "handled_round": 3,
        "coord_state": "idle_between",
    }

    config = RunConfig.load(path)
    start_doc = json.loads((config.run_dir / "agent_stage" / ".rsi" / "start.json").read_text(encoding="utf-8"))
    assert start_doc["opening_sent"] is False
    assert start_doc["native_session_restore"] is None
    assert start_doc["fresh_session"] is True
    assert start_doc["fresh_session_recovery"] == seen_calls[1]["fresh_session_recovery"]

    # Prior trace files archived non-destructively so replacement retain_worker_native_trace never collides
    assert not (trace_dir / "session_evidence.tar.gz").exists()
    assert not (trace_dir / SNAPSHOT_REL).exists()
    assert not (trace_dir / SNAPSHOT_RECORD_REL).exists()
    assert (trace_dir / "session_evidence.attempt-1.tar.gz").read_bytes() == b"prior-retained"
    assert (trace_dir / "session_evidence_snapshot.attempt-1.tar.gz").read_bytes() == b"prior-snapshot"
    assert json.loads((trace_dir / "snapshot.attempt-1.json").read_text(encoding="utf-8")) == {"ok": True}

    # Subsequent retain_worker_native_trace succeeds cleanly without FileExistsError
    new_tar, new_receipt = _export_real_trace(tmp_path / "replacement_export", session_id="layer-sid", engine=harness)

    class _FakeCompute:
        def get(self, lease, rel):
            return new_receipt if rel.endswith("receipt.json") else new_tar

    retained = retain_worker_native_trace(
        _FakeCompute(),
        "lease-2",
        workdir="/workspace",
        destination=trace_dir,
        engine=harness,
        session_id="layer-sid",
        spec=AgentEvidenceSpec(native_trace="required", native_checkpoint="disabled", max_bytes=1024 * 1024),
        resolver=lambda ref: ref,
    )
    assert retained["retained"] is True
    assert (trace_dir / "session_evidence.tar.gz").is_file()

    events = [json.loads(line) for line in (config.run_dir / "monitor_trajectory.jsonl").read_text().splitlines()]
    [replaced] = [row for row in events if row["event"] == "agent_worker_replaced"]
    assert replaced["stage"] == "session"
    assert replaced["restored_checkpoint"] is False
    assert replaced["recovery_mode"] == "fresh_session"
    assert replaced["completed_activations"] == 1


def test_apply_session_replacement_patch_propagates_and_clears_fresh_session(tmp_path):
    stage = tmp_path / "stage"
    (stage / ".rsi").mkdir(parents=True)
    run_options = {
        "timeout_s": 1000,
        "stage_dir": str(stage),
        "env": {"RSI_AGENT_RUNTIME_CONFIG": json.dumps({"opening_sent": True})},
    }
    _apply_session_replacement_patch(
        run_options,
        {
            "opening_sent": False,
            "native_session_restore": None,
            "fresh_session": True,
            "fresh_session_recovery": {"attempt": 1, "completed_activations": 2, "handled_round": 2, "coord_state": "idle_between"},
        },
    )
    runtime1 = json.loads(run_options["env"]["RSI_AGENT_RUNTIME_CONFIG"])
    assert runtime1["fresh_session"] is True
    assert runtime1["fresh_session_recovery"]["completed_activations"] == 2
    start1 = json.loads((stage / ".rsi" / "start.json").read_text(encoding="utf-8"))
    assert start1["fresh_session"] is True
    assert start1["fresh_session_recovery"]["handled_round"] == 2

    # Subsequent recovery without fresh_session MUST clear stale flags from both env & start.json
    _apply_session_replacement_patch(
        run_options,
        {"opening_sent": True, "native_session_restore": {"session_id": "s", "session_relative_path": "a", "session_sha256": "b", "minimum_seq": 1}},
    )
    runtime2 = json.loads(run_options["env"]["RSI_AGENT_RUNTIME_CONFIG"])
    assert "fresh_session" not in runtime2
    assert "fresh_session_recovery" not in runtime2
    start2 = json.loads((stage / ".rsi" / "start.json").read_text(encoding="utf-8"))
    assert "fresh_session" not in start2
    assert "fresh_session_recovery" not in start2


def test_archive_prior_native_trace_collision_suffix_and_symlink_refusal(tmp_path):
    evid = tmp_path / "agent_process"
    trace_dir = evid / "native_trace"
    trace_dir.mkdir(parents=True)
    (trace_dir / "session_evidence.tar.gz").write_bytes(b"first")
    (trace_dir / "session_evidence.attempt-1.tar.gz").write_bytes(b"existing")
    _archive_prior_native_trace(evid, 1)
    assert (trace_dir / "session_evidence.attempt-1-1.tar.gz").read_bytes() == b"first"

    # Symlink on candidate file
    decoy = tmp_path / "decoy.tar.gz"
    decoy.write_bytes(b"decoy")
    (trace_dir / "session_evidence.tar.gz").symlink_to(decoy)
    with pytest.raises(ValueError, match="symlink"):
        _archive_prior_native_trace(evid, 2)
    (trace_dir / "session_evidence.tar.gz").unlink()

    # Symlink on archive target
    (trace_dir / "session_evidence.tar.gz").write_bytes(b"second")
    (trace_dir / "session_evidence.attempt-2.tar.gz").symlink_to(decoy)
    with pytest.raises(ValueError, match="symlink"):
        _archive_prior_native_trace(evid, 2)
    (trace_dir / "session_evidence.attempt-2.tar.gz").unlink()
    (trace_dir / "session_evidence.tar.gz").unlink()

    # Symlink on native_trace dir and evidence dir
    real_trace = tmp_path / "real_trace"
    real_trace.mkdir()
    sym_evid = tmp_path / "sym_evid"
    sym_evid.mkdir()
    (sym_evid / "native_trace").symlink_to(real_trace)
    with pytest.raises(ValueError, match="symlink"):
        _archive_prior_native_trace(sym_evid, 1)

    evid_link = tmp_path / "evid_link"
    evid_link.symlink_to(evid)
    with pytest.raises(ValueError, match="symlink"):
        _archive_prior_native_trace(evid_link, 1)


# ---------------------------------------------------------------------------
# 2. LayerCoordinator + active_uncommitted (completed_acts == 0 and >= 1)
# ---------------------------------------------------------------------------


def test_layer_coordinator_fresh_session_recovery_flag_and_handled_round(tmp_path):
    host = Host.create(make_task(strict=False), FakeGpuBackend(), tmp_path / "run")
    try:
        coord = LayerCoordinator(
            host,
            structure=declare([{"activation": {"plugin": "schedule", "options": {"every": 1}}}]),
            index=1,
            level=1,
            origin=0,
            service=SimpleNamespace(start=lambda *a, **k: None, poll=lambda *a, **k: None, close=lambda: None),
            lower_harness=tmp_path / "lh",
            workspace=tmp_path / "ws",
            profile=None,
            link=None,
        )
        assert coord.recovery_context()["handled_round"] is None

        # Open a002 after a001 completed without pre-activation checkpoint
        with coord._cond:
            coord.activations.append({"id": "a001", "round": 4, "state": "closed"})
            coord.handled_round = 4
            coord.current = {
                "id": "a002",
                "round": 5,
                "kind": "round",
                "state": "open",
                "committed": False,
                "side_effect_mutated": False,
                "boundary_seq": 5,
            }
        # Default False -> strictly fails closed to "active"
        ctx_default = coord.recovery_context()
        assert ctx_default["state"] == "active"
        assert ctx_default["handled_round"] == 4

        # Opt-in True -> returns "active_uncommitted" while committed/mutated still return "active"
        coord.set_fresh_session_recovery(True)
        assert coord.recovery_context()["state"] == "active_uncommitted"

        with coord._cond:
            coord.current["side_effect_mutated"] = True
        assert coord.recovery_context()["state"] == "active"

        with coord._cond:
            coord.current["side_effect_mutated"] = False
            coord.current["committed"] = True
        assert coord.recovery_context()["state"] == "active"
    finally:
        host.close()


@pytest.mark.parametrize("harness", ["codex", "claude-code"])
@pytest.mark.parametrize("completed_acts", [0, 1])
def test_non_checkpoint_active_uncommitted_recovery_and_retry_cap(tmp_path, monkeypatch, harness, completed_acts):
    monkeypatch.setenv("RSI_ACCEPTED_PROPRIETARY_HARNESSES", "claude-code")
    path, raw = setup_config(tmp_path)
    _prepare_layer_budget(path)
    _configure_harness_raw(raw, harness)
    plugin_name = f"layer-active-fresh-{harness}-{completed_acts}"
    raw["task_setup"] = {"plugin": plugin_name}
    path.write_text(json.dumps(raw), encoding="utf-8")

    backend_holder: list[_RetainedLayerBackend] = []
    coord_holder: list[LayerCoordinator] = []
    seen_calls: list[dict] = []

    class _TestSetup(_LayerSessionSetup):
        def bind_worker(self, host, package, compute, lease):
            if self._coordinator is None:
                coord = _layer_coordinator_stub(tmp_path, host)
                coord.lower_harness.mkdir(parents=True, exist_ok=True)
                (coord.lower_harness / "AGENTS.md").write_text("# base\n", encoding="utf-8")
                v0 = coord.versions.add(coord.lower_harness, round_=0, kind="initial", note="seed", author="platform")
                act_ws = coord.workspace / "layer" / "a002" / "lower_harness"
                act_ws.mkdir(parents=True, exist_ok=True)
                (act_ws / "dirty.txt").write_text("uncommitted edit\n", encoding="utf-8")
                with coord._cond:
                    if completed_acts > 0:
                        coord._delivered.add("a001")
                        coord.activations.append({"id": "a001", "round": 1, "state": "closed"})
                        coord.handled_round = 1
                    coord.current = {
                        "id": "a002",
                        "round": 2,
                        "kind": "round",
                        "state": "open",
                        "committed": False,
                        "side_effect_mutated": False,
                        "boundary_seq": 2,
                        "lower_version": v0["version"],
                        "workdir": "layer/a002/lower_harness",
                        "retry_count": 0,
                        "turns": 2,
                        "answered_turns": 2,
                        "agent_ops": 1,
                    }
                coord_holder.append(coord)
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

    orig_inner = agent_cpu._run_agent_cpu_worker

    def wrapped_inner(compute, **kwargs):
        env = dict(kwargs.get("env") or {})
        runtime = json.loads(env.get("RSI_AGENT_RUNTIME_CONFIG") or "{}")
        seen_calls.append({
            "opening_sent": runtime.get("opening_sent"),
            "fresh_session": runtime.get("fresh_session"),
            "fresh_session_recovery": runtime.get("fresh_session_recovery"),
        })
        return orig_inner(compute, **kwargs)

    def fake_exec(self, handle, argv, env, timeout_s, *, inactivity_timeout_s=0):
        if handle == self.handles[0]:
            self.units[handle].state = BackendState.GONE
            raise LeaseRejected("execution lease is terminal", "state")
        return ExecResult(
            0,
            json.dumps({"ok": True, "stop": "lower_finished", "session_id": "layer-sid", "harness": harness}) + "\n",
            "",
            0.1,
        )

    monkeypatch.setattr(_RetainedLayerBackend, "exec", fake_exec)
    monkeypatch.setattr("multivac_rsi.agent_cpu._run_agent_cpu_worker", wrapped_inner)
    _patch_sandbox_helpers(monkeypatch)

    _LayerSessionSetup.rebound = []
    report = run_from_config(RunConfig.load(path))
    assert report["ok"] is True
    assert len(seen_calls) == 2
    assert seen_calls[1]["opening_sent"] is False
    assert seen_calls[1]["fresh_session"] is True
    assert seen_calls[1]["fresh_session_recovery"] == {
        "attempt": 1,
        "completed_activations": completed_acts,
        "handled_round": 1 if completed_acts else None,
        "coord_state": "active_uncommitted",
    }
    coord = coord_holder[0]
    assert coord.current["retry_count"] == 1
    assert not (coord.workspace / "layer" / "a002" / "lower_harness" / "dirty.txt").exists()

    config = RunConfig.load(path)
    events = [json.loads(line) for line in (config.run_dir / "monitor_trajectory.jsonl").read_text().splitlines()]
    [replaced] = [row for row in events if row["event"] == "agent_worker_replaced"]
    assert replaced["restored_checkpoint"] is False
    assert replaced["recovery_mode"] == "fresh_session"
    assert replaced["completed_activations"] == completed_acts
    assert replaced["activation_key"] == "a002:2"


def test_non_checkpoint_active_uncommitted_respects_per_activation_retry_cap(tmp_path, monkeypatch):
    # Ensure window_limit does not trip before activation_max_retries (default 2)
    orig_run = agent_cpu.run_agent_cpu_worker
    monkeypatch.setattr(
        "multivac_rsi.agent_worker.run_agent_cpu_worker",
        lambda *a, **k: orig_run(*a, **{**k, "session_recovery_window_limit": 5, "session_recovery_max_total": 10}),
    )
    path, raw = setup_config(tmp_path)
    _prepare_layer_budget(path)
    _configure_harness_raw(raw, "codex")
    raw["task_setup"] = {"plugin": "layer-active-cap-codex"}
    path.write_text(json.dumps(raw), encoding="utf-8")

    backend_holder: list[_RetainedLayerBackend] = []
    exhausted_calls: list[dict] = []

    class _TestSetup(_LayerSessionSetup):
        def bind_worker(self, host, package, compute, lease):
            if self._coordinator is None:
                coord = _layer_coordinator_stub(tmp_path, host)
                with coord._cond:
                    coord._delivered.add("a001")
                    coord.activations.append({"id": "a001", "round": 1, "state": "closed"})
                    coord.handled_round = 1
                    coord.current = {
                        "id": "a002",
                        "round": 2,
                        "kind": "round",
                        "state": "open",
                        "committed": False,
                        "side_effect_mutated": False,
                        "boundary_seq": 2,
                        "retry_count": 0,
                    }
                coord.lower_id = "lower-1"
                coord.enter_graceful_finish = lambda **k: (
                    exhausted_calls.append(dict(k))
                    or {"state": "completed"}
                )
                self._coordinator = coord
            super().bind_worker(host, package, compute, lease)

    class _Entry:
        name = "layer-active-cap-codex"

        def load(self):
            return _TestSetup

    monkeypatch.setattr("multivac_rsi.plugin_reference.metadata.entry_points", lambda: {"multivac_rsi.task_setups": [_Entry()]})
    monkeypatch.setattr(
        "multivac_rsi.compute.resolver.ComputeBackendResolver.create",
        lambda _r, _o: (backend_holder.append(_RetainedLayerBackend(tmp_path)) or backend_holder[-1]),
    )

    def fake_exec(self, handle, argv, env, timeout_s, *, inactivity_timeout_s=0):
        self.units[handle].state = BackendState.GONE
        raise LeaseRejected("execution lease is terminal", "state")

    monkeypatch.setattr(_RetainedLayerBackend, "exec", fake_exec)
    _patch_sandbox_helpers(monkeypatch)

    _LayerSessionSetup.rebound = []
    report = run_from_config(RunConfig.load(path))
    # Default activation_max_retries=2: initial + 2 retries, then activation_retry_exhausted triggers _on_recovery_exhausted
    assert report["ok"] is True
    assert report["stop"] == "upper_graceful_finish"
    assert report["upper_exhausted"]["reason"] == "activation_retry_exhausted"
    assert len(backend_holder[0].prepared) == 2
    assert len(exhausted_calls) == 1
    assert exhausted_calls[0]["reason"] == "activation_retry_exhausted"


# ---------------------------------------------------------------------------
# 3. Engine prepare_fresh_session() + HarnessAdapterBridge + trace_sources()
# ---------------------------------------------------------------------------


def test_codex_prepare_fresh_session_and_trace_collision_guard(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_ACCEPTED_PROPRIETARY_HARNESSES", "codex")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://gateway.example/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    monkeypatch.setenv("OPENAI_MODEL", "m1")
    monkeypatch.delenv("RSI_CODEX_RESUME", raising=False)

    old_rollout = tmp_path / ".codex" / "sessions" / "2026" / "12" / "02" / "rollout-old.jsonl"
    old_rollout.parent.mkdir(parents=True)
    old_rollout.write_text(json.dumps({"type": "session_meta", "payload": {"id": "old"}}) + "\n", encoding="utf-8")

    # Also simulate a second directory with the same rollout filename to prove collision guard
    dup_rollout = tmp_path / ".codex" / "sessions" / "2026" / "12" / "03" / "rollout-old.jsonl"
    dup_rollout.parent.mkdir(parents=True)
    dup_rollout.write_text(json.dumps({"type": "session_meta", "payload": {"id": "dup"}}) + "\n", encoding="utf-8")

    engine = CodexHarness()
    monkeypatch.setattr(type(engine), "resolve_binary", lambda self: "/bin/codex")
    bridge = HarnessAdapterBridge(engine)
    bridge.start(workdir=tmp_path, config={})
    bridge.prepare_fresh_session("agent-sid")

    calls: list[list[str]] = []

    def invoke(argv, **kwargs):
        calls.append(list(argv))
        if len(calls) == 1:
            new_rollout = tmp_path / ".codex" / "sessions" / "2026" / "12" / "03" / "rollout-new.jsonl"
            new_rollout.write_text(json.dumps({"type": "session_meta", "payload": {"id": "new"}}) + "\n", encoding="utf-8")
        return subprocess.CompletedProcess(argv, 0, "ok", "")

    monkeypatch.setattr(engine, "invoke", invoke)
    assert bridge.run_turn("turn0", session_id="agent-sid").status == "ok"
    assert "resume" not in calls[0]
    assert bridge.run_turn("turn1", session_id="agent-sid").status == "ok"
    assert "resume" in calls[1] and "--last" in calls[1]

    sources = bridge.trace_sources("agent-sid")
    labels = [src.label for src in sources]
    assert len(labels) == 3
    assert len(set(labels)) == 3
    assert "native/rollout-old.jsonl" in labels
    assert "native/rollout-old-1.jsonl" in labels
    assert "native/rollout-new.jsonl" in labels

    exported = export_native_trace(
        bridge,
        session_id="agent-sid",
        destination=tmp_path / "export.tar.gz",
        spec=AgentEvidenceSpec(native_trace="required", native_checkpoint="disabled", max_bytes=1024 * 1024),
    )
    assert exported["ok"] is True
    assert exported["files"] == 3


def test_claude_code_prepare_fresh_session_via_bridge(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_ACCEPTED_PROPRIETARY_HARNESSES", "claude-code")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://gateway.example/v1")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "fixture-key")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-test")

    engine = ClaudeCodeHarness()
    monkeypatch.setattr(type(engine), "resolve_binary", lambda self: "/bin/claude")
    bridge = HarnessAdapterBridge(engine)
    bridge.start(workdir=tmp_path, config={})

    uuid0 = engine._session_uuid_for_epoch("agent-sid", 0)
    uuid1 = engine._session_uuid_for_epoch("agent-sid", 1)
    proj = tmp_path / ".home" / ".claude" / "projects" / "-work"
    proj.mkdir(parents=True)
    (proj / f"{uuid0}.jsonl").write_text(json.dumps({"type": "assistant", "message": {"stop_reason": "end_turn"}}) + "\n", encoding="utf-8")

    bridge.prepare_fresh_session("agent-sid")
    calls: list[list[str]] = []

    def invoke(argv, **kwargs):
        calls.append(list(argv))
        if len(calls) == 1:
            (proj / f"{uuid1}.jsonl").write_text(json.dumps({"type": "assistant", "message": {"stop_reason": "end_turn"}}) + "\n", encoding="utf-8")
        return subprocess.CompletedProcess(argv, 0, json.dumps({"result": "ok", "is_error": False}) + "\n", "")

    monkeypatch.setattr(engine, "invoke", invoke)
    assert bridge.run_turn("turn0", session_id="agent-sid").status == "ok"
    assert "--session-id" in calls[0] and "--resume" not in calls[0]
    assert calls[0][calls[0].index("--session-id") + 1] == uuid1

    assert bridge.run_turn("turn1", session_id="agent-sid").status == "ok"
    assert "--resume" in calls[1]
    assert calls[1][calls[1].index("--resume") + 1] == uuid1

    labels = [src.label for src in bridge.trace_sources("agent-sid")]
    assert labels == ["native/session.jsonl", "native/session-r1.jsonl"]


def test_opencode_prepare_fresh_session_ignores_old_and_exports_all(tmp_path, monkeypatch):
    for name in ("config", "data", "state"):
        monkeypatch.setenv(f"XDG_{name.upper()}_HOME", str(tmp_path / ".xdg" / name))
    monkeypatch.setenv("OPENAI_BASE_URL", "http://gateway.example/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    monkeypatch.setenv("OPENAI_MODEL", "m1")
    monkeypatch.delenv("RSI_OPENCODE_RESUME", raising=False)

    engine = OpenCodeHarness()
    monkeypatch.setattr(type(engine), "resolve_binary", lambda self: "/bin/opencode")
    bridge = HarnessAdapterBridge(engine)
    bridge.start(workdir=tmp_path, config={})

    sessions = [{"id": "ses_old", "directory": str(tmp_path), "created": 100}]

    def fake_cli(binary, *args, timeout_s=30.0):
        if args[:2] == ("session", "list"):
            return json.dumps(sessions)
        if args[0] == "export":
            sid = args[1]
            return json.dumps({"info": {"id": sid}, "messages": [{"id": f"m-{sid}", "role": "assistant"}]})
        return None

    monkeypatch.setattr(engine, "_cli", fake_cli)
    bridge.prepare_fresh_session("agent-sid")

    calls: list[list[str]] = []

    def invoke(argv, **kwargs):
        calls.append(list(argv))
        if len(calls) == 1:
            sessions.append({"id": "ses_new", "directory": str(tmp_path), "created": 200})
        return subprocess.CompletedProcess(argv, 0, "ok", "")

    monkeypatch.setattr(engine, "invoke", invoke)
    assert bridge.run_turn("turn0", session_id="agent-sid").status == "ok"
    assert "--session" not in calls[0] and "--continue" not in calls[0]

    assert bridge.run_turn("turn1", session_id="agent-sid").status == "ok"
    assert "--session" in calls[1]
    assert calls[1][calls[1].index("--session") + 1] == "ses_new"

    labels = [src.label for src in bridge.trace_sources("agent-sid")]
    assert sorted(labels) == ["native/opencode-ses_new.jsonl", "native/opencode-ses_old.jsonl"]


def test_pi_prepare_fresh_session_epochs_symlinks_and_trace_sources(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_BASE_URL", "http://gateway.example/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    monkeypatch.setenv("OPENAI_MODEL", "m1")
    monkeypatch.delenv("PI_CODING_AGENT_DIR", raising=False)
    monkeypatch.delenv("RSI_PI_RESUME", raising=False)

    engine = PiHarness()
    monkeypatch.setattr(type(engine), "resolve_binary", lambda self: "/bin/pi")
    bridge = HarnessAdapterBridge(engine)
    bridge.start(workdir=tmp_path, config={})

    sess_dir = tmp_path / ".rsi" / "pi-sessions"
    sess_dir.mkdir(parents=True)
    uuid0 = engine._session_uuid("agent-sid")
    (sess_dir / f"20261202_{uuid0}.jsonl").write_text(json.dumps({"type": "session", "id": uuid0}) + "\n", encoding="utf-8")

    bridge.prepare_fresh_session("agent-sid")
    epochs_path = sess_dir / "multivac_session_epochs.json"
    assert epochs_path.is_file()
    assert json.loads(epochs_path.read_text(encoding="utf-8")) == {"agent-sid": 1}
    assert (epochs_path.stat().st_mode & 0o777) == 0o600

    uuid1 = engine._session_uuid("agent-sid")
    assert uuid1 != uuid0

    calls: list[list[str]] = []

    def invoke(argv, **kwargs):
        calls.append(list(argv))
        if len(calls) == 1:
            (sess_dir / f"20261203_{uuid1}.jsonl").write_text(json.dumps({"type": "session", "id": uuid1}) + "\n", encoding="utf-8")
        return subprocess.CompletedProcess(argv, 0, "ok", "")

    monkeypatch.setattr(engine, "invoke", invoke)
    assert bridge.run_turn("turn0", session_id="agent-sid").status == "ok"
    assert calls[0][calls[0].index("--session-id") + 1] == uuid1

    assert bridge.run_turn("turn1", session_id="agent-sid").status == "ok"
    assert calls[1][calls[1].index("--session-id") + 1] == uuid1

    labels = [src.label for src in bridge.trace_sources("agent-sid")]
    assert labels == [f"native/pi-20261202_{uuid0}.jsonl", f"native/pi-20261203_{uuid1}.jsonl"]

    # Restarted PiHarness discovers epoch 1 from disk and from session files
    restarted = PiHarness()
    restarted.start(workdir=tmp_path, config={})
    assert restarted._current_epoch("agent-sid") == 1
    assert restarted._session_uuid("agent-sid") == uuid1
    epochs_path.unlink()
    restarted_no_file = PiHarness()
    restarted_no_file.start(workdir=tmp_path, config={})
    assert restarted_no_file._current_epoch("agent-sid") == 1

    # Symlink rejection
    decoy = tmp_path / "decoy.json"
    decoy.write_text('{"agent-sid": 0}\n', encoding="utf-8")
    epochs_path.symlink_to(decoy)
    with pytest.raises(ValueError, match="symlink"):
        engine.prepare_fresh_session("agent-sid")


# ---------------------------------------------------------------------------
# 4. runner/main.py _start_config + _run_started + LAYER_FRESH_SESSION_RECOVERY_NOTICE
# ---------------------------------------------------------------------------


def test_runner_main_prepares_fresh_session_and_injects_layer_notice(tmp_path, monkeypatch):
    (tmp_path / ".rsi").mkdir(parents=True)
    (tmp_path / ".rsi" / "inventory.json").write_text(json.dumps({"layer": {"role": "layer"}}) + "\n", encoding="utf-8")
    (tmp_path / ".rsi" / "opening_brief.md").write_text("Layer opening brief.", encoding="utf-8")
    (tmp_path / ".rsi" / "start.json").write_text(
        json.dumps({
            "opening_sent": False,
            "native_session_restore": None,
            "fresh_session": True,
            "fresh_session_recovery": {
                "attempt": 1,
                "completed_activations": 2,
                "handled_round": 5,
                "coord_state": "idle_between",
            },
        }) + "\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("RSI_AGENT_RUNTIME_CONFIG", raising=False)
    args = SimpleNamespace(harness="codex", prompt=None, session_id="layer-sid")
    start_cfg = _start_config(args, workdir=tmp_path)
    assert start_cfg["fresh_session"] is True
    assert start_cfg["opening_sent"] is False
    assert start_cfg["fresh_session_recovery"]["handled_round"] == 5

    order: list[str] = []
    captured: dict = {}

    class _FakeHarness:
        def prepare_fresh_session(self, session_id):
            order.append(f"prepare:{session_id}")

        def stop(self):
            pass

    def fake_watched(h, **kwargs):
        order.append("watched")
        return h

    def fake_run_layer_session(harness, *, prompt, **kwargs):
        captured["prompt"] = prompt
        captured["opening_sent"] = kwargs.get("opening_sent")
        return {"stop": "lower_finished", "turns": 1, "activations": 1}

    monkeypatch.setattr("multivac_rsi.runner.turn_watch.watched", fake_watched)
    monkeypatch.setattr("multivac_rsi.runner.main._live_stream", lambda *a, **k: SimpleNamespace(stop=lambda: None))
    monkeypatch.setattr("multivac_rsi.runner.main._at_rest_hooks", lambda *a, **k: None)
    monkeypatch.setattr("multivac_rsi.runner.main._with_snapshot_counts", lambda report, *a, **k: report)
    monkeypatch.setattr("multivac_rsi.runner.own_loop.run_layer_session", fake_run_layer_session)

    rc = _run_started(
        _FakeHarness(),
        SimpleNamespace(name="codex"),
        args,
        tmp_path,
        start_cfg,
        evidence=AgentEvidenceSpec(native_trace="disabled", native_checkpoint="disabled"),
        sensitive=(),
    )
    assert rc == 0
    assert order == ["prepare:layer-sid", "watched"]
    assert captured["opening_sent"] is False
    assert LAYER_FRESH_SESSION_RECOVERY_NOTICE in captured["prompt"]
    assert "2 prior completed activation(s) (last handled round: 5)" in captured["prompt"]
    assert "layer/history.json" in captured["prompt"]
    assert "multivac-rsi layer describe" in captured["prompt"]
    assert "multivac-rsi layer read" in captured["prompt"]

    # Zero completed activations branch + pure infrastructure wording check
    notice_zero = layer_fresh_session_recovery_notice({"completed_activations": 0, "handled_round": None})
    assert "initial activation was interrupted" in notice_zero
    for combined in (captured["prompt"], notice_zero):
        low = combined.lower()
        for forbidden in ("rjob", "pjlab", "slurm", "kubernetes", "k8s", "codex", "claude"):
            assert forbidden not in low


# ---------------------------------------------------------------------------
# 5. Regression guards: DSH & active & idle_initial+billed & budget exhaustion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["active_committed", "active_mutated", "idle_initial_billed_llm", "dsh_active_uncommitted_missing_ckpt"])
def test_fail_closed_regressions_for_non_checkpoint_and_dsh(tmp_path, monkeypatch, case):
    path, raw = setup_config(tmp_path)
    _prepare_layer_budget(path)
    harness = "dsh" if case == "dsh_active_uncommitted_missing_ckpt" else "codex"
    _configure_harness_raw(
        raw,
        harness,
        evidence={"native_trace": "disabled", "native_checkpoint": "required" if harness == "dsh" else "disabled", "max_bytes": 65536},
    )
    plugin_name = f"layer-reg-{case}"
    raw["task_setup"] = {"plugin": plugin_name}
    path.write_text(json.dumps(raw), encoding="utf-8")

    backend_holder: list[_RetainedLayerBackend] = []

    class _TestSetup(_LayerSessionSetup):
        def bind_worker(self, host, package, compute, lease):
            if self._coordinator is None:
                coord = _layer_coordinator_stub(tmp_path, host)
                with coord._cond:
                    if case in ("active_committed", "active_mutated"):
                        coord.current = {
                            "id": "a002",
                            "round": 2,
                            "kind": "round",
                            "state": "open",
                            "committed": case == "active_committed",
                            "side_effect_mutated": case == "active_mutated",
                            "boundary_seq": 2,
                        }
                    elif case == "idle_initial_billed_llm":
                        host.ledger.record(LedgerKind.LLM, ref="req-1", tokens=10, data={"purpose": "agent"})
                    elif case == "dsh_active_uncommitted_missing_ckpt":
                        coord._delivered.add("a001")
                        coord.activations.append({"id": "a001", "round": 1, "state": "closed"})
                        coord.current = {
                            "id": "a002",
                            "round": 2,
                            "kind": "round",
                            "state": "open",
                            "committed": False,
                            "side_effect_mutated": False,
                            "boundary_seq": 2,
                        }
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

    def fake_exec(self, handle, argv, env, timeout_s, *, inactivity_timeout_s=0):
        self.units[handle].state = BackendState.GONE
        raise LeaseRejected("execution lease is terminal", "state")

    monkeypatch.setattr(_RetainedLayerBackend, "exec", fake_exec)
    _patch_sandbox_helpers(monkeypatch)

    with pytest.raises(LeaseRejected):
        run_from_config(RunConfig.load(path))
    assert len(backend_holder[0].provisioned) == 1
    assert backend_holder[0].prepared == []


def test_non_checkpoint_recovery_budget_exhaustion_triggers_on_recovery_exhausted(tmp_path, monkeypatch):
    path, raw = setup_config(tmp_path)
    _prepare_layer_budget(path)
    _configure_harness_raw(raw, "codex")
    raw["task_setup"] = {"plugin": "layer-budget-exhaust-codex"}
    path.write_text(json.dumps(raw), encoding="utf-8")

    backend_holder: list[_RetainedLayerBackend] = []
    exhausted_calls: list[dict] = []

    class _TestSetup(_LayerSessionSetup):
        def bind_worker(self, host, package, compute, lease):
            if self._coordinator is None:
                coord = _layer_coordinator_stub(tmp_path, host)
                with coord._cond:
                    coord._delivered.add("a001")
                    coord.activations.append({"id": "a001", "round": 1, "state": "closed"})
                    coord.handled_round = 1
                coord.lower_id = "lower-1"
                coord.enter_graceful_finish = lambda **k: (
                    exhausted_calls.append(dict(k))
                    or {"state": "completed"}
                )
                self._coordinator = coord
            super().bind_worker(host, package, compute, lease)

    class _Entry:
        name = "layer-budget-exhaust-codex"

        def load(self):
            return _TestSetup

    monkeypatch.setattr("multivac_rsi.plugin_reference.metadata.entry_points", lambda: {"multivac_rsi.task_setups": [_Entry()]})
    monkeypatch.setattr(
        "multivac_rsi.compute.resolver.ComputeBackendResolver.create",
        lambda _r, _o: (backend_holder.append(_RetainedLayerBackend(tmp_path)) or backend_holder[-1]),
    )

    def fake_exec(self, handle, argv, env, timeout_s, *, inactivity_timeout_s=0):
        self.units[handle].state = BackendState.GONE
        raise LeaseRejected("execution lease is terminal", "state")

    monkeypatch.setattr(_RetainedLayerBackend, "exec", fake_exec)
    _patch_sandbox_helpers(monkeypatch)

    _LayerSessionSetup.rebound = []
    report = run_from_config(RunConfig.load(path))
    assert report["ok"] is True
    assert report["stop"] == "upper_graceful_finish"
    assert report["upper_exhausted"]["reason"] == "window_budget_exhausted"
    assert len(backend_holder[0].prepared) == 2
    assert len(exhausted_calls) == 1
    assert exhausted_calls[0]["reason"] == "window_budget_exhausted"


# ---------------------------------------------------------------------------
# 6. Turn-0 failure guards & prepare_fresh_session startup cleanup
# ---------------------------------------------------------------------------


def test_codex_turn0_failure_without_new_rollout_does_not_resume_dead_rollout(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_ACCEPTED_PROPRIETARY_HARNESSES", "codex")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://gateway.example/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    monkeypatch.setenv("OPENAI_MODEL", "m1")
    monkeypatch.delenv("RSI_CODEX_RESUME", raising=False)

    old_rollout = tmp_path / ".codex" / "sessions" / "2026" / "12" / "02" / "rollout-old.jsonl"
    old_rollout.parent.mkdir(parents=True)
    old_rollout.write_text(json.dumps({"type": "session_meta", "payload": {"id": "old"}}) + "\n", encoding="utf-8")

    engine = CodexHarness()
    monkeypatch.setattr(type(engine), "resolve_binary", lambda self: "/bin/codex")
    bridge = HarnessAdapterBridge(engine)
    bridge.start(workdir=tmp_path, config={})
    bridge.prepare_fresh_session("agent-sid")

    calls: list[list[str]] = []

    def invoke(argv, **kwargs):
        calls.append(list(argv))
        if len(calls) == 1:
            # Turn 0 fails before creating any new rollout file
            return subprocess.CompletedProcess(argv, 1, "", "502 bad gateway")
        if len(calls) == 2:
            # Turn 1 succeeds and writes a new rollout
            new_rollout = tmp_path / ".codex" / "sessions" / "2026" / "12" / "03" / "rollout-new.jsonl"
            new_rollout.parent.mkdir(parents=True, exist_ok=True)
            new_rollout.write_text(json.dumps({"type": "session_meta", "payload": {"id": "new"}}) + "\n", encoding="utf-8")
        return subprocess.CompletedProcess(argv, 0, "ok", "")

    monkeypatch.setattr(engine, "invoke", invoke)
    assert bridge.run_turn("turn0", session_id="agent-sid").status == "error"
    assert "resume" not in calls[0]

    assert bridge.run_turn("turn1", session_id="agent-sid").status == "ok"
    assert "resume" not in calls[1]

    assert bridge.run_turn("turn2", session_id="agent-sid").status == "ok"
    assert "resume" in calls[2] and "--last" in calls[2]


def test_opencode_turn0_failure_without_new_session_does_not_pass_continue(tmp_path, monkeypatch):
    for name in ("config", "data", "state"):
        monkeypatch.setenv(f"XDG_{name.upper()}_HOME", str(tmp_path / ".xdg" / name))
    monkeypatch.setenv("OPENAI_BASE_URL", "http://gateway.example/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    monkeypatch.setenv("OPENAI_MODEL", "m1")
    monkeypatch.delenv("RSI_OPENCODE_RESUME", raising=False)

    engine = OpenCodeHarness()
    monkeypatch.setattr(type(engine), "resolve_binary", lambda self: "/bin/opencode")
    bridge = HarnessAdapterBridge(engine)
    bridge.start(workdir=tmp_path, config={})

    sessions = [{"id": "ses_old", "directory": str(tmp_path), "created": 100}]

    def fake_cli(binary, *args, timeout_s=30.0):
        if args[:2] == ("session", "list"):
            return json.dumps(sessions)
        return None

    monkeypatch.setattr(engine, "_cli", fake_cli)
    bridge.prepare_fresh_session("agent-sid")

    calls: list[list[str]] = []

    def invoke(argv, **kwargs):
        calls.append(list(argv))
        if len(calls) == 1:
            # Turn 0 fails before OpenCode creates a new session
            return subprocess.CompletedProcess(argv, 1, "", "502 bad gateway")
        if len(calls) == 2:
            sessions.append({"id": "ses_new", "directory": str(tmp_path), "created": 200})
        return subprocess.CompletedProcess(argv, 0, "ok", "")

    monkeypatch.setattr(engine, "invoke", invoke)
    assert bridge.run_turn("turn0", session_id="agent-sid").status == "error"
    assert "--session" not in calls[0] and "--continue" not in calls[0]

    assert bridge.run_turn("turn1", session_id="agent-sid").status == "ok"
    assert "--session" not in calls[1] and "--continue" not in calls[1]

    assert bridge.run_turn("turn2", session_id="agent-sid").status == "ok"
    assert "--session" in calls[2]
    assert calls[2][calls[2].index("--session") + 1] == "ses_new"


def test_runner_main_prepare_fresh_session_error_cleans_up_and_returns_startup_exit(tmp_path, monkeypatch, capsys):
    stopped: list[str] = []

    class _FailingHarness:
        def prepare_fresh_session(self, session_id):
            raise ValueError("session epochs link blocked secret-token-value")

        def stop(self):
            stopped.append("stopped")

    args = SimpleNamespace(harness="codex", prompt=None, session_id="layer-sid")
    rc = _run_started(
        _FailingHarness(),
        SimpleNamespace(name="codex"),
        args,
        tmp_path,
        {"fresh_session": True, "native_session_restore": None},
        evidence=AgentEvidenceSpec(native_trace="disabled", native_checkpoint="disabled"),
        sensitive=("secret-token-value",),
    )
    assert rc == 2
    assert stopped == ["stopped"]
    out = json.loads(capsys.readouterr().out.strip())
    assert out["ok"] is False
    assert out["stop"] == "harness_start_error"
    assert out["error_kind"] == "startup"
    assert out["error_type"] == "ValueError"
    assert "secret-token-value" not in out["error"]
    receipt = json.loads((tmp_path / RECEIPT_REL).read_text(encoding="utf-8"))
    assert receipt["startup_stop"] == "harness_start_error"
    assert receipt["native_session"] is False
