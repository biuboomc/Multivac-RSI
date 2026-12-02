"""Tests for Batch 56 Gap B: zombie RUNNING execution-unit detection and recovery (RED-first)."""
from __future__ import annotations

import json
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import make_task
from fakes import TEST_RUNNER_IMAGE
from multivac_rsi import agent_cpu
from multivac_rsi.agent_cpu import WORKER_LEASE_LOST, run_agent_cpu_worker
from multivac_rsi.budget import LedgerKind
from multivac_rsi.compute.backend import BackendObservationError, BackendState
from multivac_rsi.compute.execution import ExecutionHandle, ExecutionObservation
from multivac_rsi.compute.lease import ExecResult, LeaseRejected, LeaseState
from multivac_rsi.controller_stop import _STOP
from multivac_rsi.detached_session import (
    LAYER_ACTIVE_UNRESPONSIVE_S,
    LAYER_IDLE_UNRESPONSIVE_S,
    RECORD_NAME,
    ZOMBIE_MIN_FAILURES,
    ZOMBIE_MIN_TIMEOUT_S,
    ZOMBIE_TIMEOUT_ENV,
    UnitUnresponsiveError,
    parse_zombie_timeout_env,
    run_detached_session,
)
from multivac_rsi.host import Host
from multivac_rsi.trace_retention import CHECKPOINT_SNAPSHOT_REL
from test_detached_session import Clock
from test_run_config import setup_config, worker_settings
from test_session_worker_lease_recovery import (
    _LayerSessionSetup,
    _RetainedLayerBackend,
    _layer_coordinator_stub,
    _staged,
    _write_dsh_checkpoint_archive,
)

HANDLE = ExecutionHandle("z", "0" * 64)
REPORT = json.dumps({"ok": True, "stop": "lower_finished"})


class _ZombieCompute:
    """Fake detached compute client with controllable observe_execution and peek_backend."""

    def __init__(self, *, observe_script=None, peek_script=None):
        self.observe_script = list(observe_script or [])
        self.peek_script = list(peek_script or [])
        self.observe_default = BackendObservationError("Connection closed")
        self.peek_default = "running"
        self.cancelled = 0
        self.begun = []

    def require_tracked_execution(self):
        return None

    def begin_execution(self, lease, request_id, argv, timeout_s, env=None):
        self.begun.append((lease, request_id))
        return {"request_id": request_id}

    def observe_execution(self, lease, request_id):
        step = self.observe_script.pop(0) if self.observe_script else self.observe_default
        if isinstance(step, Exception):
            raise step
        if step == "completed":
            return ExecutionObservation(HANDLE, "completed", ExecResult(0, REPORT + "\n", "", 1.0, False))
        return ExecutionObservation(HANDLE, step)

    def peek_backend(self, lease):
        if self.peek_script:
            return self.peek_script.pop(0)
        return self.peek_default

    def cancel_execution(self, lease, request_id):
        self.cancelled += 1
        return ExecutionObservation(HANDLE, "cancelled")


class _DetachedRetainedLayerBackend(_RetainedLayerBackend):
    """Retained-workspace backend implementing ExecutionTrackingBackend for run_from_config."""

    def __init__(self, root: Path, *, observe_fn=None, **kwargs):
        super().__init__(root, **kwargs)
        self.observe_fn = observe_fn
        self.exec_handles: dict[tuple[object, str], ExecutionHandle] = {}
        self.cancelled: list[tuple[object, str]] = []
        self.destroyed: list[object] = []

    def capabilities(self):
        return replace(super().capabilities(), retained_workspace_restore=True, tracked_executions=True)

    def begin_execution(self, handle, request):
        eh = ExecutionHandle(id=f"exec-{handle}", request_sha256=request.sha256)
        self.exec_handles[(handle, request.request_id)] = eh
        return eh

    def lookup_execution(self, handle, request_id):
        return self.exec_handles.get((handle, request_id))

    def observe_execution(self, handle, exec_handle):
        if self.observe_fn is not None:
            return self.observe_fn(self, handle, exec_handle)
        return ExecutionObservation(
            exec_handle,
            "completed",
            ExecResult(0, json.dumps({"ok": True, "stop": "lower_finished"}) + "\n", "", 0.1, False),
        )

    def cancel_execution(self, handle, exec_handle):
        self.cancelled.append((handle, exec_handle.id))
        return ExecutionObservation(exec_handle, "cancelled")

    def destroy(self, handle):
        self.destroyed.append(handle)
        return super().destroy(handle)


# ---------------------------------------------------------------------------
# Test 1: detached_session 4-way corroboration unit tests & env parser
# ---------------------------------------------------------------------------


def test_parse_zombie_timeout_env(monkeypatch):
    monkeypatch.delenv(ZOMBIE_TIMEOUT_ENV, raising=False)
    assert parse_zombie_timeout_env() == (False, None)

    monkeypatch.setenv(ZOMBIE_TIMEOUT_ENV, "   ")
    assert parse_zombie_timeout_env() == (False, None)

    monkeypatch.setenv(ZOMBIE_TIMEOUT_ENV, "0")
    assert parse_zombie_timeout_env() == (True, None)

    monkeypatch.setenv(ZOMBIE_TIMEOUT_ENV, "600")
    assert parse_zombie_timeout_env() == (True, 600.0)
    assert ZOMBIE_MIN_TIMEOUT_S == 600.0
    assert ZOMBIE_MIN_FAILURES == 10
    assert LAYER_IDLE_UNRESPONSIVE_S == 1800.0
    assert LAYER_ACTIVE_UNRESPONSIVE_S == 3600.0

    for bad in ("599", "-5", "nan", "inf", "-inf", "abc"):
        monkeypatch.setenv(ZOMBIE_TIMEOUT_ENV, bad)
        with pytest.raises(ValueError, match=ZOMBIE_TIMEOUT_ENV):
            parse_zombie_timeout_env()


def test_zombie_escalation_requires_all_4_corroboration_gates(tmp_path):
    # Gate A: even if silence_s >= timeout (100s), must wait for running_failures >= 10.
    compute = _ZombieCompute()
    clock = Clock()
    active: dict = {}
    with pytest.raises(UnitUnresponsiveError) as exc_info:
        run_detached_session(
            compute,
            "lease-1",
            ["runner"],
            timeout_s=7200,
            env=None,
            session_id="z1",
            evidence_dir=tmp_path / "case1",
            poll_s=10,
            sleep=clock.sleep,
            clock=clock,
            active=active,
            unresponsive_timeout_s=100.0,
            is_worker_live=lambda _s: False,
        )
    err = exc_info.value
    assert isinstance(err, LeaseRejected)
    assert err.code == "unresponsive"
    assert err.evidence["failures"] == ZOMBIE_MIN_FAILURES
    assert err.evidence["peek_state"] == "running"
    assert err.evidence["error"] == "BackendObservationError"
    assert err.evidence["outage_s"] >= 100.0
    assert active == {}
    assert compute.cancelled == 1
    record = json.loads((tmp_path / "case1" / RECORD_NAME).read_text(encoding="utf-8"))
    assert record["state"] == "unit_unresponsive"
    assert record["unit_unresponsive"] == err.evidence

    # Gate B: even if running_failures >= 10 (at ~760s), must wait for silence_s >= 1800s.
    compute2 = _ZombieCompute()
    clock2 = Clock()
    with pytest.raises(UnitUnresponsiveError) as exc_info2:
        run_detached_session(
            compute2,
            "lease-2",
            ["runner"],
            timeout_s=7200,
            env=None,
            session_id="z2",
            evidence_dir=tmp_path / "case2",
            poll_s=10,
            sleep=clock2.sleep,
            clock=clock2,
            unresponsive_timeout_s=1800.0,
            is_worker_live=lambda _s: False,
        )
    assert exc_info2.value.evidence["outage_s"] >= 1800.0
    assert exc_info2.value.evidence["failures"] > ZOMBIE_MIN_FAILURES


def test_zombie_escalation_holds_off_on_live_worker_probe_error_partition_stop_or_disabled(tmp_path):
    # 1. is_worker_live returning True resets timer and failure count; unit then recovers.
    compute_live = _ZombieCompute(
        observe_script=[BackendObservationError("cut")] * 12 + ["completed"]
    )
    clock_live = Clock()
    live_calls = {"n": 0}

    def probe_once_live(_silence_s):
        live_calls["n"] += 1
        return live_calls["n"] in (5, 10)

    res = run_detached_session(
        compute_live,
        "lease-live",
        ["runner"],
        timeout_s=7200,
        env=None,
        session_id="live",
        evidence_dir=tmp_path / "live",
        poll_s=10,
        sleep=clock_live.sleep,
        clock=clock_live,
        unresponsive_timeout_s=100.0,
        is_worker_live=probe_once_live,
    )
    assert res.exit_code == 0
    assert compute_live.cancelled == 0

    # 2. is_worker_live raising an exception is fail-safe (treated as live, never kills).
    compute_boom = _ZombieCompute(observe_script=[BackendObservationError("cut")] * 12 + ["completed"])
    res_boom = run_detached_session(
        compute_boom,
        "lease-boom",
        ["runner"],
        timeout_s=7200,
        env=None,
        session_id="boom",
        evidence_dir=tmp_path / "boom",
        poll_s=10,
        sleep=Clock().sleep,
        clock=Clock(),
        unresponsive_timeout_s=100.0,
        is_worker_live=lambda _s: (_ for _ in ()).throw(RuntimeError("probe failed")),
    )
    assert res_boom.exit_code == 0

    # 3. peek_backend returning None (network partition) or "starting" resets running_failures & timer.
    # 9 running failures, then None, then 9 running failures, then "starting", then completed -> never escalates.
    peeks = ["running"] * 9 + [None] + ["running"] * 9 + ["starting"]
    compute_part = _ZombieCompute(
        observe_script=[BackendObservationError("cut")] * 20 + ["completed"],
        peek_script=peeks,
    )
    clock_part = Clock()
    res_part = run_detached_session(
        compute_part,
        "lease-part",
        ["runner"],
        timeout_s=7200,
        env=None,
        session_id="part",
        evidence_dir=tmp_path / "part",
        poll_s=10,
        sleep=clock_part.sleep,
        clock=clock_part,
        unresponsive_timeout_s=100.0,
        is_worker_live=lambda _s: False,
    )
    assert res_part.exit_code == 0

    # 4. stop_requested() prevents escalation and falls through to wall ("unreachable").
    _STOP.set()
    try:
        compute_stop = _ZombieCompute()
        clock_stop = Clock()
        res_stop = run_detached_session(
            compute_stop,
            "lease-stop",
            ["runner"],
            timeout_s=600,
            unreachable_grace_s=100,
            env=None,
            session_id="stop",
            evidence_dir=tmp_path / "stop",
            poll_s=10,
            sleep=clock_stop.sleep,
            clock=clock_stop,
            unresponsive_timeout_s=100.0,
            is_worker_live=lambda _s: False,
        )
        assert res_stop.exit_code == 255
        assert json.loads((tmp_path / "stop" / RECORD_NAME).read_text(encoding="utf-8"))["state"] == "unreachable"
    finally:
        _STOP.clear()

    # 5. unresponsive_timeout_s=None or is_worker_live=None disables zombie escalation.
    for kw in (
        {"unresponsive_timeout_s": None, "is_worker_live": lambda _s: False},
        {"unresponsive_timeout_s": 100.0, "is_worker_live": None},
    ):
        compute_off = _ZombieCompute()
        clock_off = Clock()
        res_off = run_detached_session(
            compute_off,
            "lease-off",
            ["runner"],
            timeout_s=600,
            unreachable_grace_s=100,
            env=None,
            session_id="off",
            poll_s=10,
            sleep=clock_off.sleep,
            clock=clock_off,
            **kw,
        )
        assert res_off.exit_code == 255


# ---------------------------------------------------------------------------
# Test 2: agent_cpu UnitUnresponsiveError handling & lease-state guardrails
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lease_state", [LeaseState.RUNNING, LeaseState.READY, LeaseState.FAILED])
def test_agent_cpu_replaces_unit_unresponsive_and_destroys_zombie_lease(tmp_path, monkeypatch, lease_state):
    backend = _DetachedRetainedLayerBackend(tmp_path)
    host = Host.create(make_task(strict=False), backend, tmp_path / "run")
    host.gateway.lease_retry_backoff_s = 0
    try:
        compute = host.host_compute()
        clock = Clock()
        evid = tmp_path / "evidence"
        seen_replacing: list[dict] = []

        def observe_fn(_b, handle, exec_handle):
            if handle == backend.handles[0]:
                raise BackendObservationError("ssh dead")
            return ExecutionObservation(
                exec_handle,
                "completed",
                ExecResult(0, json.dumps({"ok": True, "stop": "lower_finished"}) + "\n", "", 0.1, False),
            )

        backend.observe_fn = observe_fn

        orig_state = type(compute).state
        first_lease: list[str] = []
        orig_begin = type(compute).begin_execution

        def tracked_begin(self, lid, request_id, argv, timeout_s, env=None):
            if not first_lease:
                first_lease.append(str(lid))
            return orig_begin(self, lid, request_id, argv, timeout_s, env)

        monkeypatch.setattr(type(compute), "begin_execution", tracked_begin)
        monkeypatch.setattr(
            type(compute),
            "state",
            lambda self, lid: lease_state if first_lease and str(lid) == first_lease[0] else orig_state(self, lid),
        )

        from multivac_rsi import detached_session as _ds
        orig_detached = _ds.run_detached_session
        monkeypatch.setattr(
            "multivac_rsi.detached_session.run_detached_session",
            lambda *a, **kw: orig_detached(*a, **{**kw, "sleep": clock.sleep, "clock": clock, "poll_s": 10}),
        )
        for name in ("ensure_workspace_git_for_codex_sandbox", "ensure_workspace_agents_for_codex_sandbox", "_pull_worker_live_env"):
            monkeypatch.setattr("multivac_rsi.agent_cpu." + name, lambda *a, **k: None)

        def on_session_replacing(_c, info):
            seen_replacing.append(info)
            return {"stage_metadata_only": True, "opening_sent": False}

        result = run_agent_cpu_worker(
            compute,
            harness="dsh",
            prompt="task",
            timeout_s=3600,
            image=TEST_RUNNER_IMAGE,
            stage_dir=_staged(tmp_path),
            evidence_dir=evid,
            on_ready=lambda c, l: None,
            on_reacquired=lambda c, l: None,
            on_session_replacing=on_session_replacing,
            unresponsive_timeout_s=100.0,
            is_worker_live=lambda _s: False,
        )
        assert result.exit_code == 0
        assert len(backend.provisioned) == 2
        assert backend.handles[0] in backend.destroyed
        assert backend.units[backend.handles[0]].state == BackendState.GONE
        assert len(seen_replacing) == 1
        err = seen_replacing[0]["error"]
        assert isinstance(err, UnitUnresponsiveError)
        assert agent_cpu.worker_lost(err) == "session"
        assert err.infrastructure_failure["kind"] == WORKER_LEASE_LOST
        assert err.infrastructure_failure["reason"] == "unit_unresponsive"
        assert err.infrastructure_failure["lease_state"] == lease_state.value
        archived = json.loads((evid / "detached_session.attempt-1.json").read_text(encoding="utf-8"))
        assert archived["state"] == "unit_unresponsive"
        fresh = json.loads((evid / "detached_session.json").read_text(encoding="utf-8"))
        assert fresh["state"] == "completed"
    finally:
        host.close()


@pytest.mark.parametrize("bad_state", [LeaseState.TIMEOUT, LeaseState.KILLED, LeaseState.REJECTED, None])
def test_agent_cpu_never_replaces_terminal_or_unreadable_state_on_unit_unresponsive(tmp_path, monkeypatch, bad_state):
    backend = _DetachedRetainedLayerBackend(
        tmp_path,
        observe_fn=lambda _b, _h, _eh: (_ for _ in ()).throw(BackendObservationError("ssh dead")),
    )
    host = Host.create(make_task(strict=False), backend, tmp_path / "run")
    host.gateway.lease_retry_backoff_s = 0
    try:
        compute = host.host_compute()
        clock = Clock()
        replacing_calls = {"n": 0}

        def fake_state(self, lid):
            if bad_state is None:
                raise KeyError(lid)
            return bad_state

        monkeypatch.setattr(type(compute), "state", fake_state)
        from multivac_rsi import detached_session as _ds
        orig_detached = _ds.run_detached_session
        monkeypatch.setattr(
            "multivac_rsi.detached_session.run_detached_session",
            lambda *a, **kw: orig_detached(*a, **{**kw, "sleep": clock.sleep, "clock": clock, "poll_s": 10}),
        )
        for name in ("ensure_workspace_git_for_codex_sandbox", "ensure_workspace_agents_for_codex_sandbox", "_pull_worker_live_env"):
            monkeypatch.setattr("multivac_rsi.agent_cpu." + name, lambda *a, **k: None)

        with pytest.raises(UnitUnresponsiveError) as exc_info:
            run_agent_cpu_worker(
                compute,
                harness="dsh",
                prompt="task",
                timeout_s=3600,
                image=TEST_RUNNER_IMAGE,
                stage_dir=_staged(tmp_path),
                evidence_dir=tmp_path / "evidence",
                on_ready=lambda c, l: None,
                on_reacquired=lambda c, l: None,
                on_session_replacing=lambda c, info: (replacing_calls.__setitem__("n", replacing_calls["n"] + 1) or {}),
                unresponsive_timeout_s=100.0,
                is_worker_live=lambda _s: False,
            )
        assert agent_cpu.worker_lost(exc_info.value) is None
        if bad_state is None:
            detail = getattr(exc_info.value, "infrastructure_failure", None)
            assert isinstance(detail, dict) and detail["lease_state"] == "unknown"
        assert replacing_calls["n"] == 0
        assert len(backend.provisioned) == 1
    finally:
        host.close()


def test_agent_cpu_ordinary_lease_rejected_state_on_running_still_never_replaced(tmp_path, monkeypatch):
    backend = _DetachedRetainedLayerBackend(
        tmp_path,
        observe_fn=lambda _b, _h, _eh: (_ for _ in ()).throw(LeaseRejected("execution lease is terminal", "state")),
    )
    host = Host.create(make_task(strict=False), backend, tmp_path / "run")
    host.gateway.lease_retry_backoff_s = 0
    try:
        compute = host.host_compute()
        clock = Clock()
        replacing_calls = {"n": 0}
        monkeypatch.setattr(type(compute), "state", lambda self, lid: LeaseState.RUNNING)
        from multivac_rsi import detached_session as _ds
        orig_detached = _ds.run_detached_session
        monkeypatch.setattr(
            "multivac_rsi.detached_session.run_detached_session",
            lambda *a, **kw: orig_detached(*a, **{**kw, "sleep": clock.sleep, "clock": clock, "poll_s": 10}),
        )
        for name in ("ensure_workspace_git_for_codex_sandbox", "ensure_workspace_agents_for_codex_sandbox", "_pull_worker_live_env"):
            monkeypatch.setattr("multivac_rsi.agent_cpu." + name, lambda *a, **k: None)

        with pytest.raises(LeaseRejected) as exc_info:
            run_agent_cpu_worker(
                compute,
                harness="dsh",
                prompt="task",
                timeout_s=3600,
                image=TEST_RUNNER_IMAGE,
                stage_dir=_staged(tmp_path),
                evidence_dir=tmp_path / "evidence",
                on_ready=lambda c, l: None,
                on_reacquired=lambda c, l: None,
                on_session_replacing=lambda c, info: (replacing_calls.__setitem__("n", replacing_calls["n"] + 1) or {}),
                unresponsive_timeout_s=100.0,
                is_worker_live=lambda _s: False,
            )
        assert not isinstance(exc_info.value, UnitUnresponsiveError)
        assert agent_cpu.worker_lost(exc_info.value) is None
        assert replacing_calls["n"] == 0
        assert len(backend.provisioned) == 1
    finally:
        host.close()


# ---------------------------------------------------------------------------
# Test 3: End-to-end run_from_config integration tests
# ---------------------------------------------------------------------------


def _configure_layer_run(tmp_path: Path, monkeypatch, *, layer: bool = True, coord_mode: str = "idle_initial",
                         checkpoint: bool = False, observe_fn=None, timeout_s: int = 7200):
    path, raw = setup_config(tmp_path)
    task_path = tmp_path / "package" / "task.json"
    task_spec = json.loads(task_path.read_text(encoding="utf-8"))
    task_spec["budget"]["wall_s"] = max(timeout_s + 2000, 10000)
    task_spec.setdefault("extra", {})["placement_timeout_s"] = 60
    task_path.write_text(json.dumps(task_spec), encoding="utf-8")

    raw["agent"].update(
        harness="dsh",
        session_id="layer-sid",
        timeout_s=timeout_s,
        transport="compute_worker",
        worker=worker_settings(),
        evidence={
            "native_trace": "disabled",
            "native_checkpoint": "required" if checkpoint else "disabled",
            **({"max_bytes": 65536, "stream_interval_s": 1} if checkpoint else {}),
        },
    )
    plugin_name = "zombie-layer-test" if layer else "zombie-nonlayer-test"
    raw["task_setup"] = {"plugin": plugin_name}
    path.write_text(json.dumps(raw), encoding="utf-8")

    holder: dict = {"backend": None, "host": None, "coord": None}

    class _TestSetup(_LayerSessionSetup):
        plugin = SimpleNamespace(is_layer=layer)

        def bind_worker(self, host, package, compute, lease):
            holder["host"] = host
            if layer:
                if self._coordinator is None:
                    coord = _layer_coordinator_stub(tmp_path, host)
                    with coord._cond:
                        if coord_mode == "idle_between":
                            coord._delivered.add("a001")
                            coord.activations.append({"id": "a001", "state": "closed"})
                        elif coord_mode == "active":
                            coord.current = {
                                "id": "a001",
                                "round": 1,
                                "kind": "round",
                                "state": "activation",
                                "brief": "active",
                                "turns": 0,
                                "answered_turns": 0,
                                "lower_version": "v0",
                            }
                    self._coordinator = coord
                    holder["coord"] = coord
                super().bind_worker(host, package, compute, lease)
            else:
                from multivac_rsi.eval_broker import EvalBroker
                from multivac_rsi.task_setups.submission_workspace import (
                    publish_submission_workspace,
                    resolve_submission_workspace,
                )
                mount, public = resolve_submission_workspace(host, compute, lease)
                publish_submission_workspace(host.run_dir / "agent_stage", public, staging_prefix=".")
                self.workspace = mount
                host.bind_eval_session(
                    broker=EvalBroker.open_from_package(
                        package, workroot=mount, run_dir=host.run_dir / "heval",
                        journal=host.trajectory_journal(), resume=host.resumed,
                    )
                )

    class _Entry:
        name = plugin_name

        def load(self):
            return _TestSetup

    monkeypatch.setattr("multivac_rsi.plugin_reference.metadata.entry_points", lambda: {"multivac_rsi.task_setups": [_Entry()]})
    monkeypatch.setattr(
        "multivac_rsi.compute.resolver.ComputeBackendResolver.create",
        lambda _r, _o: (holder.__setitem__("backend", _DetachedRetainedLayerBackend(tmp_path, observe_fn=observe_fn)) or holder["backend"]),
    )
    for name in ("ensure_workspace_git_for_codex_sandbox", "ensure_workspace_agents_for_codex_sandbox", "_pull_worker_live_env"):
        monkeypatch.setattr("multivac_rsi.agent_cpu." + name, lambda *a, **k: None)
    return path, raw, holder


@pytest.mark.parametrize("coord_mode", ["idle_initial", "idle_between"])
def test_run_from_config_idle_layer_zombie_running_destroys_and_replaces_cleanly(tmp_path, monkeypatch, coord_mode):
    if coord_mode == "idle_between":
        monkeypatch.setattr("multivac_rsi.runner.native_checkpoint._decode", lambda raw, *a: raw)
        monkeypatch.setattr("multivac_rsi.trace_retention.retain_worker_native_checkpoint", lambda *a, **k: {"retained": True})
    clock = Clock()
    wrote_ckpt = {"done": False}

    def observe_fn(backend, handle, exec_handle):
        if handle == backend.handles[0]:
            if coord_mode == "idle_between" and not wrote_ckpt["done"]:
                wrote_ckpt["done"] = True
                _write_dsh_checkpoint_archive(
                    tmp_path / "run" / "agent_process" / "native_checkpoint" / CHECKPOINT_SNAPSHOT_REL,
                    session_id="layer-sid",
                    workdir="/workspace",
                )
            raise BackendObservationError("ssh dead")
        return ExecutionObservation(
            exec_handle,
            "completed",
            ExecResult(0, json.dumps({"ok": True, "stop": "lower_finished", "session_id": "layer-sid", "harness": "dsh"}) + "\n", "", 0.1, False),
        )

    path, _raw, holder = _configure_layer_run(
        tmp_path, monkeypatch, layer=True, coord_mode=coord_mode, checkpoint=(coord_mode == "idle_between"), observe_fn=observe_fn,
    )
    from multivac_rsi import detached_session as _ds
    orig_detached = _ds.run_detached_session
    monkeypatch.setattr(
        "multivac_rsi.detached_session.run_detached_session",
        lambda *a, **kw: orig_detached(*a, **{**kw, "sleep": clock.sleep, "clock": clock, "poll_s": 60}),
    )

    from multivac_rsi.run_config import RunConfig, run_from_config
    _LayerSessionSetup.rebound = []
    report = run_from_config(RunConfig.load(path))
    assert report["ok"] is True
    backend = holder["backend"]
    assert len(backend.provisioned) == 2
    assert backend.handles[0] in backend.destroyed
    assert backend.units[backend.handles[0]].state == BackendState.GONE

    config = RunConfig.load(path)
    events = [json.loads(line) for line in (config.run_dir / "monitor_trajectory.jsonl").read_text().splitlines()]
    [replaced] = [row for row in events if row["event"] == "agent_worker_replaced"]
    assert "unresponsive" in replaced["reason"]
    assert replaced["unresponsive_outage_s"] >= LAYER_IDLE_UNRESPONSIVE_S


def test_run_from_config_active_layer_zombie_running_destroys_and_fails_closed(tmp_path, monkeypatch):
    clock = Clock()
    path, _raw, holder = _configure_layer_run(
        tmp_path,
        monkeypatch,
        layer=True,
        coord_mode="active",
        observe_fn=lambda _b, _h, _eh: (_ for _ in ()).throw(BackendObservationError("ssh dead")),
    )
    from multivac_rsi import detached_session as _ds
    orig_detached = _ds.run_detached_session
    monkeypatch.setattr(
        "multivac_rsi.detached_session.run_detached_session",
        lambda *a, **kw: orig_detached(*a, **{**kw, "sleep": clock.sleep, "clock": clock, "poll_s": 60}),
    )

    from multivac_rsi.run_config import RunConfig, run_from_config
    with pytest.raises(UnitUnresponsiveError):
        run_from_config(RunConfig.load(path))

    backend = holder["backend"]
    assert len(backend.provisioned) == 1
    assert backend.prepared == []
    assert backend.handles[0] in backend.destroyed
    assert backend.units[backend.handles[0]].state == BackendState.GONE


@pytest.mark.parametrize("liveness_mode", ["recent_calls_open", "stale_half_open_calls_open", "eval_in_flight", "agent_llm_ledger"])
def test_run_from_config_worker_liveness_and_half_open_socket_protection(tmp_path, monkeypatch, liveness_mode):
    clock = Clock()
    polls = {"n": 0}
    holder_ref: dict = {}

    def observe_fn(backend, handle, exec_handle):
        if handle == backend.handles[0]:
            polls["n"] += 1
            if liveness_mode == "agent_llm_ledger" and polls["n"] in (10, 22) and holder_ref.get("host") is not None:
                holder_ref["host"].ledger.record(LedgerKind.LLM, tokens=10, data={"purpose": "agent"})
            if liveness_mode != "stale_half_open_calls_open" and polls["n"] >= 35:
                return ExecutionObservation(
                    exec_handle,
                    "completed",
                    ExecResult(0, json.dumps({"ok": True, "stop": "lower_finished", "session_id": "layer-sid", "harness": "dsh"}) + "\n", "", 0.1, False),
                )
            raise BackendObservationError("ssh cut")
        return ExecutionObservation(
            exec_handle,
            "completed",
            ExecResult(0, json.dumps({"ok": True, "stop": "lower_finished", "session_id": "layer-sid", "harness": "dsh"}) + "\n", "", 0.1, False),
        )

    path, _raw, holder = _configure_layer_run(
        tmp_path, monkeypatch, layer=True, coord_mode="idle_initial", observe_fn=observe_fn,
    )
    holder_ref = holder

    orig_start_gate = Host.start_agent_gate

    def patched_start_gate(self, *args, **kwargs):
        res = orig_start_gate(self, *args, **kwargs)

        def fake_activity():
            if liveness_mode == "recent_calls_open":
                return {"calls_open": 1, "last_call_age_s": 5.0, "evaluations_in_flight": 0}
            if liveness_mode == "stale_half_open_calls_open":
                # Half-open dead socket: calls_open > 0, but last_call_age_s >= silence_s!
                return {"calls_open": 1, "last_call_age_s": 5000.0, "evaluations_in_flight": 0}
            if liveness_mode == "eval_in_flight":
                return {"calls_open": 0, "last_call_age_s": 5000.0, "evaluations_in_flight": 1}
            return {"calls_open": 0, "last_call_age_s": None, "evaluations_in_flight": 0}

        self._agent_gate.activity = fake_activity
        return res

    monkeypatch.setattr(Host, "start_agent_gate", patched_start_gate)
    from multivac_rsi import detached_session as _ds
    orig_detached = _ds.run_detached_session
    monkeypatch.setattr(
        "multivac_rsi.detached_session.run_detached_session",
        lambda *a, **kw: orig_detached(*a, **{**kw, "sleep": clock.sleep, "clock": clock, "poll_s": 60}),
    )

    from multivac_rsi.run_config import RunConfig, run_from_config
    _LayerSessionSetup.rebound = []
    report = run_from_config(RunConfig.load(path))
    assert report["ok"] is True
    backend = holder["backend"]
    if liveness_mode == "stale_half_open_calls_open":
        assert len(backend.provisioned) == 2
        assert backend.handles[0] in backend.destroyed
    else:
        assert len(backend.provisioned) == 1
        events = [json.loads(line) for line in (RunConfig.load(path).run_dir / "monitor_trajectory.jsonl").read_text().splitlines()]
        assert not any(row["event"] == "agent_worker_replaced" for row in events)


def test_run_from_config_non_layer_default_disabled_and_env_override(tmp_path, monkeypatch):
    # 1. Non-layer default: disabled (None) -> no UnitUnresponsiveError, polls until unreachable.
    clock1 = Clock()
    (tmp_path / "nonlayer_default").mkdir()
    path1, _raw1, holder1 = _configure_layer_run(
        tmp_path / "nonlayer_default",
        monkeypatch,
        layer=False,
        timeout_s=1500,
        observe_fn=lambda _b, _h, _eh: (_ for _ in ()).throw(BackendObservationError("ssh dead")),
    )
    from multivac_rsi import detached_session as _ds
    orig_detached = _ds.run_detached_session
    monkeypatch.setattr(
        "multivac_rsi.detached_session.run_detached_session",
        lambda *a, **kw: orig_detached(*a, **{**kw, "sleep": clock1.sleep, "clock": clock1, "poll_s": 60}),
    )
    from multivac_rsi.run_config import RunConfig, run_from_config
    report1 = run_from_config(RunConfig.load(path1))
    assert report1["ok"] is False
    assert report1["stop"] == "transport_lost"
    assert len(holder1["backend"].provisioned) == 1

    # 2. Layer run with MULTIVAC_RSI_DETACHED_ZOMBIE_S=0 -> disables zombie escalation too.
    monkeypatch.setenv(ZOMBIE_TIMEOUT_ENV, "0")
    clock2 = Clock()
    (tmp_path / "layer_disabled").mkdir()
    path2, _raw2, holder2 = _configure_layer_run(
        tmp_path / "layer_disabled",
        monkeypatch,
        layer=True,
        coord_mode="idle_initial",
        timeout_s=1500,
        observe_fn=lambda _b, _h, _eh: (_ for _ in ()).throw(BackendObservationError("ssh dead")),
    )
    report2 = run_from_config(RunConfig.load(path2))
    assert report2["ok"] is False
    assert report2["stop"] == "transport_lost"
    assert len(holder2["backend"].provisioned) == 1

    # 3. Invalid env value (< 600s floor) fails fast at startup before provisioning any worker.
    monkeypatch.setenv(ZOMBIE_TIMEOUT_ENV, "5")
    (tmp_path / "layer_bad_env").mkdir()
    path3, _raw3, holder3 = _configure_layer_run(
        tmp_path / "layer_bad_env",
        monkeypatch,
        layer=True,
        coord_mode="idle_initial",
        timeout_s=1500,
        observe_fn=lambda _b, _h, _eh: (_ for _ in ()).throw(BackendObservationError("ssh dead")),
    )
    with pytest.raises(ValueError, match=ZOMBIE_TIMEOUT_ENV):
        run_from_config(RunConfig.load(path3))
    assert len(holder3["backend"].provisioned) == 0


# ---------------------------------------------------------------------------
# Batch 58 Track 58-A: poll #1 silence_s==0.0, zombie sliding-window & callbacks
# ---------------------------------------------------------------------------


def test_detached_session_poll_1_silence_is_strictly_zero_under_real_monotonic(tmp_path):
    import time as _time

    compute = _ZombieCompute(observe_script=[BackendObservationError("cut"), "completed"])
    seen_silence: list[float] = []
    res = run_detached_session(
        compute,
        "lease-mono",
        ["runner"],
        timeout_s=600,
        env=None,
        session_id="mono-1",
        evidence_dir=tmp_path / "mono",
        poll_s=0.001,
        sleep=lambda _s: None,
        clock=_time.monotonic,
        unresponsive_timeout_s=100.0,
        is_worker_live=lambda s: (seen_silence.append(s) or True),
    )
    assert res.exit_code == 0
    assert seen_silence == [0.0]


def test_zombie_unit_sliding_window_and_spaced_recovery(tmp_path, monkeypatch):
    for name in ("ensure_workspace_git_for_codex_sandbox", "ensure_workspace_agents_for_codex_sandbox", "_pull_worker_live_env"):
        monkeypatch.setattr("multivac_rsi.agent_cpu." + name, lambda *a, **k: None)

    # 1. Two zombie replacements within 3600s succeed; 3rd fails with window_budget_exhausted.
    backend = _DetachedRetainedLayerBackend(
        tmp_path / "zwin",
        observe_fn=lambda _b, _h, _eh: (_ for _ in ()).throw(BackendObservationError("ssh dead")),
    )
    host = Host.create(make_task(strict=False), backend, tmp_path / "zwin_run")
    host.gateway.lease_retry_backoff_s = 0
    try:
        compute = host.host_compute()
        poll_clock = Clock()
        rec_clock = Clock()
        monkeypatch.setattr(type(compute), "state", lambda self, lid: LeaseState.RUNNING)
        from multivac_rsi import detached_session as _ds
        orig_detached = _ds.run_detached_session
        monkeypatch.setattr(
            "multivac_rsi.detached_session.run_detached_session",
            lambda *a, **kw: orig_detached(*a, **{**kw, "sleep": poll_clock.sleep, "clock": poll_clock, "poll_s": 10}),
        )

        with pytest.raises(UnitUnresponsiveError) as exc_info:
            run_agent_cpu_worker(
                compute,
                harness="dsh",
                prompt="task",
                timeout_s=3600,
                image=TEST_RUNNER_IMAGE,
                stage_dir=_staged(tmp_path / "zwin"),
                evidence_dir=tmp_path / "zwin_evid",
                on_ready=lambda c, l: None,
                on_reacquired=lambda c, l: None,
                on_session_replacing=lambda _c, _i: (rec_clock.sleep(100.0) or {"stage_metadata_only": True}),
                recovery_clock=rec_clock,
                unresponsive_timeout_s=100.0,
                is_worker_live=lambda _s: False,
            )
        assert len(backend.provisioned) == 3
        detail = exc_info.value.infrastructure_failure
        assert detail["exhausted_reason"] == "window_budget_exhausted"
        assert detail["replacements_in_window"] == 2
        assert detail["total_replacements"] == 2
    finally:
        host.close()

    # 2. Spaced > 3600s allows 3+ zombie replacements across windows.
    sub2 = tmp_path / "zspaced"
    sub2.mkdir()
    backend2 = _DetachedRetainedLayerBackend(sub2)
    host2 = Host.create(make_task(strict=False), backend2, sub2 / "run")
    host2.gateway.lease_retry_backoff_s = 0
    try:
        compute2 = host2.host_compute()
        poll_clock2 = Clock()
        rec_clock2 = Clock()

        def observe_spaced(b, handle, exec_handle):
            if len(b.provisioned) <= 3:
                raise BackendObservationError("ssh dead")
            return ExecutionObservation(
                exec_handle,
                "completed",
                ExecResult(0, json.dumps({"ok": True, "stop": "lower_finished"}) + "\n", "", 0.1, False),
            )

        backend2.observe_fn = observe_spaced
        orig_state2 = type(compute2).state
        monkeypatch.setattr(
            type(compute2),
            "state",
            lambda self, lid: LeaseState.RUNNING if len(backend2.provisioned) <= 3 else orig_state2(self, lid),
        )
        from multivac_rsi import detached_session as _ds
        orig_detached2 = _ds.run_detached_session
        monkeypatch.setattr(
            "multivac_rsi.detached_session.run_detached_session",
            lambda *a, **kw: orig_detached2(*a, **{**kw, "sleep": poll_clock2.sleep, "clock": poll_clock2, "poll_s": 10}),
        )

        def on_rep2(_c, _i):
            rec_clock2.sleep(3601.0)
            return {"stage_metadata_only": True}

        res2 = run_agent_cpu_worker(
            compute2,
            harness="dsh",
            prompt="task",
            timeout_s=3600,
            image=TEST_RUNNER_IMAGE,
            stage_dir=_staged(sub2),
            evidence_dir=sub2 / "evid",
            on_ready=lambda c, l: None,
            on_reacquired=lambda c, l: None,
            on_session_replacing=on_rep2,
            recovery_clock=rec_clock2,
            unresponsive_timeout_s=100.0,
            is_worker_live=lambda _s: False,
        )
        assert res2.exit_code == 0
        assert len(backend2.provisioned) == 4
    finally:
        host2.close()


def test_zombie_unit_active_uncommitted_and_on_recovery_exhausted(tmp_path, monkeypatch):
    from multivac_rsi import detached_session as _ds
    orig_detached = _ds.run_detached_session
    for name in ("ensure_workspace_git_for_codex_sandbox", "ensure_workspace_agents_for_codex_sandbox", "_pull_worker_live_env"):
        monkeypatch.setattr("multivac_rsi.agent_cpu." + name, lambda *a, **k: None)

    # 1. active_uncommitted per-activation cap <= 2 on zombie UnitUnresponsiveError + on_recovery_exhausted.
    sub1 = tmp_path / "zact"
    sub1.mkdir()
    backend1 = _DetachedRetainedLayerBackend(
        sub1,
        observe_fn=lambda _b, _h, _eh: (_ for _ in ()).throw(BackendObservationError("ssh dead")),
    )
    host1 = Host.create(make_task(strict=False), backend1, sub1 / "run")
    host1.gateway.lease_retry_backoff_s = 0
    try:
        compute1 = host1.host_compute()
        poll_clock1 = Clock()
        rec_clock1 = Clock()
        prep_calls = {"n": 0}
        seen_exhaust: list[dict] = []
        monkeypatch.setattr(type(compute1), "state", lambda self, lid: LeaseState.RUNNING)
        monkeypatch.setattr(
            "multivac_rsi.detached_session.run_detached_session",
            lambda *a, **kw: orig_detached(*a, **{**kw, "sleep": poll_clock1.sleep, "clock": poll_clock1, "poll_s": 10}),
        )

        def on_replacing1(_c, _i):
            rec_clock1.sleep(3601.0)
            return {
                "activation_key": "a002:1",
                "prepare_active_retry": lambda: prep_calls.__setitem__("n", prep_calls["n"] + 1),
                "stage_metadata_only": True,
            }

        synthetic = ExecResult(0, json.dumps({"ok": True, "stop": "degrade_continue"}) + "\n", "", 0.1)
        res1 = run_agent_cpu_worker(
            compute1,
            harness="dsh",
            prompt="task",
            timeout_s=3600,
            image=TEST_RUNNER_IMAGE,
            stage_dir=_staged(sub1),
            evidence_dir=sub1 / "evid",
            on_ready=lambda c, l: None,
            on_reacquired=lambda c, l: None,
            on_session_replacing=on_replacing1,
            on_recovery_exhausted=lambda _c, info: (seen_exhaust.append(info) or synthetic),
            recovery_clock=rec_clock1,
            unresponsive_timeout_s=100.0,
            is_worker_live=lambda _s: False,
        )
        assert res1 is synthetic
        assert prep_calls["n"] == 2
        assert len(backend1.provisioned) == 3
        assert len(seen_exhaust) == 1
        assert seen_exhaust[0]["reason"] == "activation_retry_exhausted"
        assert seen_exhaust[0]["activation_key"] == "a002:1"
        assert isinstance(seen_exhaust[0]["error"], UnitUnresponsiveError)
    finally:
        host1.close()

    # 2. TIMEOUT/KILLED/REJECTED zombie NEVER replaces (provisioned==1) AND invokes on_recovery_exhausted(non_recoverable); stop_requested() never invokes it.
    for state_case in (LeaseState.TIMEOUT, LeaseState.KILLED, LeaseState.REJECTED, "stop"):
        sub2 = tmp_path / f"z_{state_case}"
        sub2.mkdir()
        backend2 = _DetachedRetainedLayerBackend(
            sub2,
            observe_fn=lambda _b, _h, _eh: (_ for _ in ()).throw(BackendObservationError("ssh dead")),
        )
        host2 = Host.create(make_task(strict=False), backend2, sub2 / "run")
        host2.gateway.lease_retry_backoff_s = 0
        _STOP.clear()
        try:
            compute2 = host2.host_compute()
            poll_clock2 = Clock()
            seen_exhaust2: list[dict] = []
            if state_case == "stop":
                monkeypatch.setattr(type(compute2), "state", lambda self, lid: LeaseState.RUNNING)
            else:
                monkeypatch.setattr(type(compute2), "state", lambda self, lid: state_case)
            monkeypatch.setattr(
                "multivac_rsi.detached_session.run_detached_session",
                lambda *a, _clk=poll_clock2, **kw: orig_detached(*a, **{**kw, "sleep": _clk.sleep, "clock": _clk, "poll_s": 10}),
            )

            # When stop_requested() is set before zombie threshold, detached_session suppresses UnitUnresponsiveError and goes unreachable.
            # Set _STOP inside _mark_session_lease_ended only when testing post-UnitUnresponsiveError stop guard:
            if state_case == "stop":
                orig_mark = agent_cpu._mark_session_lease_ended
                def mark_and_stop(err, comp, lid):
                    orig_mark(err, comp, lid)
                    _STOP.set()
                monkeypatch.setattr(agent_cpu, "_mark_session_lease_ended", mark_and_stop)
                live_cb = lambda _s: False
                with pytest.raises(UnitUnresponsiveError):
                    run_agent_cpu_worker(
                        compute2,
                        harness="dsh",
                        prompt="task",
                        timeout_s=3600,
                        image=TEST_RUNNER_IMAGE,
                        stage_dir=_staged(sub2),
                        evidence_dir=sub2 / "evid",
                        on_ready=lambda c, l: None,
                        on_reacquired=lambda c, l: None,
                        on_session_replacing=lambda _c, _i: {},
                        on_recovery_exhausted=lambda _c, info: (seen_exhaust2.append(info) or None),
                        unresponsive_timeout_s=100.0,
                        is_worker_live=live_cb,
                    )
                assert seen_exhaust2 == []
            else:
                syn = ExecResult(0, json.dumps({"ok": True, "stop": "graceful_finish"}) + "\n", "", 0.1)
                res = run_agent_cpu_worker(
                    compute2,
                    harness="dsh",
                    prompt="task",
                    timeout_s=3600,
                    image=TEST_RUNNER_IMAGE,
                    stage_dir=_staged(sub2),
                    evidence_dir=sub2 / "evid",
                    on_ready=lambda c, l: None,
                    on_reacquired=lambda c, l: None,
                    on_session_replacing=lambda _c, _i: {},
                    on_recovery_exhausted=lambda _c, info: (seen_exhaust2.append(info) or syn),
                    unresponsive_timeout_s=100.0,
                    is_worker_live=lambda _s: False,
                )
                assert res is syn
                assert len(seen_exhaust2) == 1
                assert seen_exhaust2[0]["reason"] == "non_recoverable"
            assert len(backend2.provisioned) == 1
        finally:
            _STOP.clear()
            host2.close()
