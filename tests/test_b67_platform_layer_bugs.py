"""Comprehensive regression tests for Batch 67 (P0 pure platform layer bugs)."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi import evidence_failures
from multivac_rsi.adapters import ArtifactStoreAdapter, EvaluationReceipt
from multivac_rsi.agent_gate import PROBE_FIELD, AgentGateHandler
from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.compute.backend import BackendObservationError
from multivac_rsi.compute.lease import ExecResult, LeaseRejected, Requester, Role
from multivac_rsi.detached_session import (
    ACTIVATION_FAST_UNRESPONSIVE_S,
    ACTIVATION_PROBE_FAILURES,
    ACTIVATION_PULL_FAIL_MIN_SILENCE_S,
    LAYER_ACTIVE_UNRESPONSIVE_S,
    LAYER_IDLE_UNRESPONSIVE_S,
    ZOMBIE_MIN_FAILURES,
    UnitUnresponsiveError,
    run_detached_session,
)
from multivac_rsi.eval_broker import EvalBroker
from multivac_rsi.evaluation_backend import (
    EvaluationCapabilities,
    EvaluationFailure,
    EvaluationHandle,
    EvaluationStatus,
    ThreadedEvaluationBackend,
)
from multivac_rsi.idle_boundary import IdleTracker
from multivac_rsi.iteration_stop import IdleBound, IterationStop
from multivac_rsi.layer_link import (
    AgentProfile,
    BaseLayerAction,
    LayerLink,
    _hold_reply,
    _workspace_fingerprint,
)
from multivac_rsi.loop_operations.layer import DEFAULT_ACTIVATION_TIMEOUT_S, LayerCoordinator
from multivac_rsi.monitor import Monitor
from multivac_rsi.runner import main as runner_main
from multivac_rsi.runner.gate_wait import RunnerGate, SessionDeadline
from multivac_rsi.runner.harness import HarnessMessage, HarnessTurnResult
from multivac_rsi.runner.own_loop import run_layer_session, run_owned_session
from test_idle_boundary import NO_TARGET, NO_TARGET_END, _Clock, _Host, _StatusBroker, _harness, _idle_turns
from test_layers import _Service, _declare


# ---------------------------------------------------------------------------
# 1. Eliminate layer_review spin deadlock
# ---------------------------------------------------------------------------


def test_layer_above_wording_has_no_contradictory_submit_claim_and_surfaces_round_and_idle(tmp_path, monkeypatch):
    layer_link_src = Path("src/multivac_rsi/layer_link.py").read_text(encoding="utf-8")
    assert "or you submit a new candidate" not in layer_link_src

    clock = _Clock(monkeypatch)
    broker = _StatusBroker(completed=1, stop=NO_TARGET)
    host = _Host(tmp_path / "L0", broker)
    link = LayerLink(host, AgentProfile(host, "dsh", _harness(tmp_path / "h0")), index=0)
    action = BaseLayerAction(link, host, long_poll_s=0.0)

    # Pending round review (completed=1 > released_round=0)
    review_pending = action.review_status()
    assert review_pending is not None
    assert review_pending["state"] == "reviewing"
    assert review_pending["kind"] == "round"
    assert "submissions are blocked" in review_pending["note"]
    assert "or you submit a new candidate" not in review_pending["note"]

    # Held round boundary
    held = action.call("turn_end", {})
    assert held == {"hold": True, "round": 1, "kind": "round", "seq": 1}
    review_held = action.review_status()
    assert review_held is not None
    assert review_held["state"] == "reviewing"
    assert review_held["kind"] == "round"
    assert review_held["seq"] == 1

    # Release round 1, then open idle boundary
    link.release(1, None)
    idle_replies = _idle_turns(action, clock, 5)
    assert idle_replies[-1]["kind"] == "idle"
    review_idle = action.review_status()
    assert review_idle is not None
    assert review_idle["state"] == "reviewing"
    assert review_idle["kind"] == "idle"
    assert review_idle["seq"] == idle_replies[-1]["seq"]
    assert "or you submit a new candidate" not in review_idle["note"]


def test_agent_gate_eval_status_attaches_layer_above_for_runner_requester_without_perturbing_idle(tmp_path, monkeypatch):
    clock = _Clock(monkeypatch)
    broker = _StatusBroker(completed=1, stop=NO_TARGET)
    host = _Host(tmp_path / "L0", broker)
    link = LayerLink(host, AgentProfile(host, "dsh", _harness(tmp_path / "h0")), index=0)
    action = BaseLayerAction(link, host, long_poll_s=0.0)
    action.call("turn_end", {})
    link.release(1, None)

    gate = AgentGateHandler(None, eval_broker=broker, layer_action=action)
    # Runner / probe calls read layer_above when reviewing without perturbing idle_turns.
    broker.completed = 2
    broker.submitted = 2
    for req in (
        {"op": "eval.status", "requester": "runner"},
        {"op": "eval.status", PROBE_FIELD: True},
    ):
        reply = gate.handle(req)
        assert reply["ok"] is True
        assert reply["result"]["layer_above"]["state"] == "reviewing"
        assert reply["result"]["layer_above"]["kind"] == "round"
    tracker = action._idle_tracker()
    assert tracker is not None and tracker.idle_turns == 0


def test_base_layer_action_idle_refuses_to_mask_pending_round(tmp_path, monkeypatch):
    clock = _Clock(monkeypatch)
    broker = _StatusBroker(completed=1, stop=NO_TARGET_END)
    host = _Host(tmp_path / "L0", broker)
    link = LayerLink(host, AgentProfile(host, "dsh", _harness(tmp_path / "h0")), index=0)
    action = BaseLayerAction(link, host, long_poll_s=0.0)
    action.call("turn_end", {})
    link.release(1, None)

    # Round 2 completed while released_round is still 1; advancing clock/turns must never open idle.
    broker.submitted = 2
    broker.completed = 2
    for _ in range(6):
        clock.now += 500.0
        assert action._idle("polling") is None
    assert link.boundary["state"] == "released"
    assert link.boundary["kind"] == "round"


def test_wait_release_never_bounces_while_boundary_held_and_hold_reply_carries_seq_and_kind(tmp_path, monkeypatch):
    clock = _Clock(monkeypatch)
    broker = _StatusBroker(completed=1, stop=NO_TARGET)
    host = _Host(tmp_path / "L0", broker)
    link = LayerLink(host, AgentProfile(host, "dsh", _harness(tmp_path / "h0")), index=0)
    action = BaseLayerAction(link, host, long_poll_s=0.0)

    round_hold = action.call("turn_end", {})
    assert round_hold == {"hold": True, "round": 1, "kind": "round", "seq": 1}
    assert _hold_reply({"round": 1, "seq": 1, "kind": "round"}) == round_hold

    # wait_release with seq=None must NOT return immediately while held
    t0 = time.monotonic()
    assert link.wait_release(1, 0.08, seq=None) is None
    assert time.monotonic() - t0 >= 0.06
    # wait_release with seq=1 must NOT return immediately while held
    assert link.wait_release(1, 0.05, seq=1) is None

    link.release(1, "proceed to round 2")
    resumed = action.call("resume", {"round": 1, "seq": 1, "timeout": 0.1})
    assert resumed["released"] is True
    assert resumed["seq"] == 1
    assert "proceed to round 2" in resumed["notice"]

    # Now open an idle boundary at round=1, seq=2: wait_release(1, ..., seq=None) must STILL wait!
    idle_hold = _idle_turns(action, clock, 5)[-1]
    assert idle_hold == {"hold": True, "round": 1, "kind": "idle", "seq": 2}
    assert link.wait_release(1, 0.08, seq=None) is None
    assert link.wait_release(1, 0.05, seq=2) is None
    link.release(1, "try new heuristic", seq=2)
    assert link.wait_release(1, 0.05, seq=2)["state"] == "released"


def test_runner_layer_hold_passes_seq_for_round_and_respects_session_deadline(tmp_path, monkeypatch):
    seen_reqs: list[dict] = []
    RealRunnerGate = RunnerGate

    def fake_connect(_ep, request, timeout_s=60.0):
        seen_reqs.append(dict(request))
        op = request["op"]
        if op == "layer.describe":
            return {"ok": True, "result": {"role": "base"}}
        if op == "layer.turn_end":
            return {"ok": True, "result": {"hold": True, "round": 3, "seq": 7, "kind": "round"}}
        if op == "layer.resume":
            return {"ok": True, "result": {"released": False, "round": 3, "seq": 7}}
        raise AssertionError(op)

    monkeypatch.setattr(
        "multivac_rsi.runner.gate_wait.RunnerGate",
        lambda **kw: RealRunnerGate(endpoint="inproc", connect=fake_connect, **kw),
    )

    now = [100.0]

    def fake_sleep(dt: float):
        now[0] += dt

    hold = runner_main._layer_hold(
        sleep=fake_sleep,
        session_deadline_at=105.0,
        clock=lambda: now[0],
    )
    assert callable(hold)
    # First resume returns released=False, advance clock past deadline on next iteration -> SessionDeadline
    def fake_connect_tick(_ep, request, timeout_s=60.0):
        seen_reqs.append(dict(request))
        op = request["op"]
        if op == "layer.describe":
            return {"ok": True, "result": {"role": "base"}}
        if op == "layer.turn_end":
            return {"ok": True, "result": {"hold": True, "round": 3, "seq": 7, "kind": "round"}}
        if op == "layer.resume":
            now[0] += 6.0
            return {"ok": True, "result": {"released": False, "round": 3, "seq": 7}}
        raise AssertionError(op)

    monkeypatch.setattr(
        "multivac_rsi.runner.gate_wait.RunnerGate",
        lambda **kw: RealRunnerGate(endpoint="inproc", connect=fake_connect_tick, **kw),
    )
    hold2 = runner_main._layer_hold(
        sleep=fake_sleep,
        session_deadline_at=105.0,
        clock=lambda: now[0],
    )
    with pytest.raises(SessionDeadline):
        hold2()
    resume_reqs = [r for r in seen_reqs if r["op"] == "layer.resume"]
    assert resume_reqs and resume_reqs[0]["seq"] == 7


@pytest.mark.parametrize("turn_mode", ["missing_next", "stop_requested", "continue_prompt"])
def test_run_owned_session_parks_via_layer_hold_when_reviewing_without_burning_turns(tmp_path, turn_mode):
    prompts: list[str] = []
    hold_calls: list[str | None] = []
    backoff_sleeps: list[float] = []

    class _Harness:
        def run_turn(self, prompt, session_id=None):
            prompts.append(prompt)
            next_file = tmp_path / ".rsi" / "agent_next.json"
            next_file.parent.mkdir(parents=True, exist_ok=True)
            if len(prompts) == 1:
                if turn_mode == "missing_next":
                    if next_file.exists():
                        next_file.unlink()
                elif turn_mode == "stop_requested":
                    next_file.write_text(json.dumps({"stop": True}), encoding="utf-8")
                else:
                    next_file.write_text(json.dumps({"prompt": "continue work"}), encoding="utf-8")
            else:
                next_file.write_text(json.dumps({"stop": True}), encoding="utf-8")
            return HarnessTurnResult(status="ok", messages=[HarnessMessage(role="assistant", content="done")])

    turn_state = {"reviewing": True, "selected": None}

    def progress():
        base = {
            "completed_attempts": 1,
            "feedback_read": True,
            "selected_attempt_id": turn_state["selected"],
        }
        if turn_state["reviewing"]:
            base["layer_above"] = {"state": "reviewing", "kind": "round", "round": 1}
        return base

    def hold(stated=None):
        hold_calls.append(stated)
        turn_state["reviewing"] = False
        turn_state["selected"] = "att-1"
        return "[platform notice] layer 1 approved round 1"

    from multivac_rsi.runner.own_loop import EmptyTurnBackoff

    report = run_owned_session(
        _Harness(),
        prompt="start",
        workdir=tmp_path,
        stop=IterationStop.from_mapping({"mode": "score", "threshold": "none", "min_attempts": 1}),
        progress_reader=progress,
        continuation_retries=3,
        score_stop_retries=3,
        layer_hold=hold,
        sleep=backoff_sleeps.append,
        empty_turn_backoff=EmptyTurnBackoff(first_s=30.0, cap_s=60.0, poll_s=10.0, short_turn_s=999.0),
        max_turns=5,
    )
    assert report["stop"] == "selected"
    assert len(hold_calls) == 1
    assert len(prompts) == 2
    assert "layer 1 approved round 1" in prompts[1]
    assert backoff_sleeps == [], "must park immediately without burning empty_turn_backoff"
    retry_log = tmp_path / ".rsi" / "harness_trajectory.jsonl"
    if retry_log.exists():
        events = [json.loads(line)["event"] for line in retry_log.read_text().splitlines()]
        assert "continuation_retry" not in events
        assert "score_stop_continue" not in events


# ---------------------------------------------------------------------------
# 2. Eliminate round-boundary unaccounted ghost submissions
# ---------------------------------------------------------------------------


def _make_async_broker(tmp_path: Path, state_kind: str):
    work = tmp_path / "work"
    work.mkdir(parents=True, exist_ok=True)
    (work / "solver.py").write_text("x = 1\n", encoding="utf-8")
    run = tmp_path / "heval"
    store = ArtifactStoreAdapter(ArtifactStore(tmp_path / "store"))
    target = {
        "adapter": "fixture",
        "candidate_kind": "code",
        "modality": "llm",
        "execution_mode": "async",
        "feedback": "per_task" if state_kind == "reject" else "aggregate",
        "metrics": [{"id": "score", "public": True}],
    }

    class _Adapter:
        def score(self, candidate, target_cfg, *, run_dir):
            if state_kind == "fail":
                raise RuntimeError("evaluator crashed")
            if state_kind == "cancel":
                time.sleep(2.0)
            # rejected: valid receipt, but per_task mode with no per_task rows -> EvaluationProjectionError
            return EvaluationReceipt("fixture", "fixed", target_cfg["execution_context"]["candidate_sha256"], {"score": 1.0})

    backend = ThreadedEvaluationBackend(
        lambda _t: _Adapter(),
        EvaluationCapabilities(
            "fixture",
            modalities=frozenset({"llm"}),
            candidate_kinds=frozenset({"code"}),
            feedback_modes=frozenset({"aggregate", "per_task"}),
            cancel_pending=True,
        ),
    )
    broker = EvalBroker.open(
        None,
        workroot=work,
        run_dir=run,
        evaluation_target=target,
        evaluation_backend=backend,
        artifact_adapter=store,
        iteration_stop=IterationStop(mode="score", threshold="none", min_attempts=1),
    )
    return work, run, store, target, backend, broker


@pytest.mark.parametrize("case", ["failed", "rejected", "cancelled"])
def test_async_failed_rejected_cancelled_never_leak_into_unaccounted_live_or_restored(tmp_path, case):
    adapter_kind = "fail" if case == "failed" else "cancel" if case == "cancelled" else "reject"
    work, run, store, target, backend, broker = _make_async_broker(tmp_path, adapter_kind)
    second_backend = None
    try:
        if case == "cancelled":
            # Block worker pool briefly or cancel immediately while queued/pending
            ack = broker.submit_attempt({"kind": "code", "path": "solver.py", "rationale": "r", "changed_surface": "s"})
            aid = ack["attempt_id"]
            handle = broker._pending_evaluations[aid]["handle"]
            # Force backend entry to cancelled if already running, or cancel cleanly
            if backend.status(handle).state == "pending":
                backend.cancel(handle)
            else:
                entry = backend._entry(handle)
                with entry.lock:
                    entry.status = EvaluationStatus(
                        handle=handle,
                        state="cancelled",
                        created_at=entry.status.created_at,
                        started_at=entry.status.started_at,
                        ended_at=time.time(),
                    )
                    backend._persist(entry)
        else:
            ack = broker.submit_attempt({"kind": "code", "path": "solver.py", "rationale": "r", "changed_surface": "s"})
            aid = ack["attempt_id"]
            handle = broker._pending_evaluations[aid]["handle"]
            backend.wait(handle, timeout_s=5.0)
            if case == "failed":
                # Ensure backend status has error=None on broker entry to test the exact bug
                assert broker._pending_evaluations[aid]["error"] is None

        st = broker.attempt_status({"attempt_id": aid})
        assert st["status"] == case
        counts = broker.submission_counts()
        assert set(counts.keys()) == {"submitted", "completed", "running", "failed", "refused", "unaccounted"}
        assert counts["submitted"] == 1
        assert counts["unaccounted"] == 0
        assert counts["running"] == 0
        if case in {"failed", "rejected"}:
            assert counts["failed"] == 1 and counts["refused"] == 0
        else:
            assert counts["refused"] == 1 and counts["failed"] == 0

        # Persist & restore must keep exact zero unaccounted and not fail backend.resume
        saved = json.loads((run / "broker_state.json").read_text(encoding="utf-8"))
        assert aid not in saved["candidate_evaluations"]
        second_backend = ThreadedEvaluationBackend(
            lambda _t: None,
            EvaluationCapabilities("fixture", modalities=frozenset({"llm"}), candidate_kinds=frozenset({"code"}), feedback_modes=frozenset({"aggregate", "per_task"})),
        )
        restored = EvalBroker.open(
            None,
            workroot=work,
            run_dir=run,
            evaluation_target=target,
            evaluation_backend=second_backend,
            artifact_adapter=store,
            iteration_stop=IterationStop(mode="score", threshold="none", min_attempts=1),
            resume=True,
        )
        rcounts = restored.submission_counts()
        assert rcounts == counts
        assert rcounts["unaccounted"] == 0
    finally:
        backend.close()
        if second_backend is not None:
            second_backend.close()


def test_boundary_submit_rejected_with_layer_review_creates_zero_claims_or_unaccounted(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "solver.py").write_text("x = 1\n", encoding="utf-8")
    run = tmp_path / "heval"
    store = ArtifactStoreAdapter(ArtifactStore(tmp_path / "store"))
    target = {
        "adapter": "fixture",
        "candidate_kind": "code",
        "modality": "llm",
        "execution_mode": "async",
        "feedback": "aggregate",
        "metrics": [{"id": "score", "public": True}],
    }

    class _PassAdapter:
        def score(self, candidate, target_cfg, *, run_dir):
            return EvaluationReceipt("fixture", "fixed", target_cfg["execution_context"]["candidate_sha256"], {"score": 1.0})

    backend = ThreadedEvaluationBackend(
        lambda _t: _PassAdapter(),
        EvaluationCapabilities("fixture", modalities=frozenset({"llm"}), candidate_kinds=frozenset({"code"})),
    )
    try:
        broker = EvalBroker.open(
            None,
            workroot=work,
            run_dir=run,
            evaluation_target=target,
            evaluation_backend=backend,
            artifact_adapter=store,
            iteration_stop=IterationStop(mode="score", threshold="none", min_attempts=1),
        )
        host = _Host(tmp_path / "L0", broker)
        link = LayerLink(host, AgentProfile(host, "dsh", _harness(tmp_path / "h0")), index=0)
        action = BaseLayerAction(link, host, long_poll_s=0.0)
        gate = AgentGateHandler(None, eval_broker=broker, layer_action=action)

        ack = broker.submit_attempt(
            {"kind": "code", "path": "solver.py", "rationale": "r1", "changed_surface": "s1"},
            requester=Requester.AGENT,
        )
        backend.wait(broker._pending_evaluations[ack["attempt_id"]]["handle"], timeout_s=5.0)
        # Do NOT call attempt_status beforehand — check_round_start refreshes completed evaluations!
        (work / "solver.py").write_text("x = 2\n", encoding="utf-8")
        resp = gate.handle({
            "op": "eval.submit_attempt",
            "kind": "code",
            "path": "solver.py",
            "attempt_id": "att-blocked-boundary",
            "rationale": "r2",
            "changed_surface": "s2",
        })
        assert resp["ok"] is False
        assert resp["error"]["code"] == "layer_review"
        assert "no candidate was claimed or queued" in resp["error"]["message"]
        assert not (run / "attempt_claims" / "att-blocked-boundary").exists()
        assert "att-blocked-boundary" not in broker._claimed_attempt_ids
        assert broker.submission_counts()["unaccounted"] == 0
    finally:
        backend.close()


# ---------------------------------------------------------------------------
# 3. Activation timeout, fast circuit-breaker, LLM retry wall-clock cap
# ---------------------------------------------------------------------------


def test_default_activation_timeout_is_3600_with_override_and_exposed_in_await(tmp_path):
    assert DEFAULT_ACTIVATION_TIMEOUT_S == 3600.0
    host = _Host(tmp_path / "L1", _StatusBroker(completed=1))
    coord = LayerCoordinator(
        host,
        structure=_declare(1),
        index=1,
        service=_Service(host, lambda: False),
        lower_harness=tmp_path / "lh",
        workspace=host.workspace,
        profile=AgentProfile(host, "dsh", None),
        link=None,
        poll_s=0.02,
    )
    assert coord.activation_timeout_s == 3600.0
    coord_override = LayerCoordinator(
        host,
        structure=_declare(1, {"activation_timeout_s": 1200}),
        index=1,
        service=_Service(host, lambda: False),
        lower_harness=tmp_path / "lh2",
        workspace=host.workspace,
        profile=AgentProfile(host, "dsh", None),
        link=None,
        poll_s=0.02,
    )
    assert coord_override.activation_timeout_s == 1200.0
    lh2 = _harness(tmp_path / "lh2")
    coord_override.versions.add(lh2, round_=0, kind="initial", note="init", author="config")
    t = threading.Thread(target=coord_override._activate, args=(1, "round"), daemon=True)
    t.start()
    deadline = time.monotonic() + 5.0
    while coord_override.current is None and time.monotonic() < deadline:
        time.sleep(0.01)
    awaited = coord_override.await_activation(0.2)
    assert awaited["state"] == "activation"
    assert awaited["activation_timeout_s"] == 1200.0
    coord_override.pass_("done")
    t.join(timeout=5.0)


def test_detached_session_counts_none_peek_for_fast_fail_probe_and_triggers_unit_unresponsive(tmp_path):
    class _Clock:
        def __init__(self):
            self.now = 1000.0

        def __call__(self):
            return self.now

        def sleep(self, dt):
            self.now += dt

    class _Compute:
        def __init__(self, peeks):
            self.peeks = list(peeks)
            self.cancelled = 0

        def require_tracked_execution(self):
            return None

        def begin_execution(self, *a, **kw):
            return None

        def observe_execution(self, *a, **kw):
            raise BackendObservationError("unreachable")

        def peek_lease(self, _lease):
            return self.peeks.pop(0) if self.peeks else None

        def cancel_execution(self, *a, **kw):
            self.cancelled += 1

    seen_probes: list[tuple[int, float, str | None]] = []

    def probe(running_failures: int, silence_s: float, seen_state: str | None):
        seen_probes.append((running_failures, silence_s, seen_state))
        if running_failures >= ACTIVATION_PROBE_FAILURES and seen_state is None:
            return {"fast_circuit_breaker": True, "snapshot_pull_failures": 0}
        return None

    clk = _Clock()
    comp = _Compute(["running", None, None])
    with pytest.raises(UnitUnresponsiveError) as exc_info:
        run_detached_session(
            comp,
            "lease-1",
            ["runner"],
            timeout_s=3600,
            env=None,
            session_id="fast-1",
            evidence_dir=tmp_path / "ev1",
            poll_s=10,
            sleep=clk.sleep,
            clock=clk,
            unresponsive_timeout_s=LAYER_ACTIVE_UNRESPONSIVE_S,
            is_worker_live=lambda _s: False,
            fast_fail_probe=probe,
        )
    assert comp.cancelled == 1
    assert exc_info.value.evidence["failures"] == 3
    assert exc_info.value.evidence["fast_circuit_breaker"] is True
    assert [x[0] for x in seen_probes] == [1, 2, 3]
    assert seen_probes[-1][2] is None


def test_run_config_activation_fast_fail_probe_guards_and_triggers(tmp_path, monkeypatch):
    from multivac_rsi.run_config import RunConfig, _archive_prior_native_trace, run_from_config
    from test_layer_active_rollback_and_finish import _setup_layer_run_config

    captured: dict = {}

    def driver(*, host, spec, compute, lease, stage_dir, on_ready, on_replacing, on_reacquired,
               on_session_replacing, on_recovery_exhausted, unresponsive_timeout_s,
               is_worker_live, fast_fail_probe, holder):
        coord: LayerCoordinator = holder["coord"]
        svc = holder["svc"]
        svc.status_payload = {"layer": {"rounds": [{"round": 1}], "boundary": {"state": "held", "kind": "round", "round": 1, "seq": 1}}}

        pulls_dir = host.run_dir / "agent_process" / "native_trace"
        pulls_dir.mkdir(parents=True, exist_ok=True)
        pulls_file = pulls_dir / "snapshot_pulls.json"

        # Simulate stale snapshot_pulls.json from prior pod before on_ready/reacquired
        now_wall = time.time()
        pulls_file.write_text(json.dumps({
            "rsi-trace-stream": {
                "consecutive_failures": 5,
                "failed": 5,
                "last_failure": {"at": now_wall - 120.0, "error_type": "ConnectionResetError"},
            }
        }))
        # on_reacquired sets lease_wall_at = time.time() (after the stale failure)
        on_reacquired(compute, lease)

        # Open uncommitted active activation
        coord.current = {
            "id": "a001",
            "round": 1,
            "kind": "round",
            "state": "open",
            "opened_at": "2026-12-04T00:00:00Z",
            "turns": 0,
            "answered_turns": 0,
            "agent_ops": 0,
            "lower_version": "v000",
            "committed": False,
            "side_effect_mutated": False,
            "brief": "review r1",
            "boundary_seq": 1,
        }
        assert coord.recovery_state() == "active_uncommitted"

        # Stale prior-pod pull failures (before lease_wall_at) are ignored even at running_failures=2, silence=60s
        captured["stale_prior_lease"] = fast_fail_probe(2, ACTIVATION_PULL_FAIL_MIN_SILENCE_S, "running")

        # Verify _archive_prior_native_trace archives snapshot_pulls.json
        _archive_prior_native_trace(host.run_dir / "agent_process", attempt=1)
        assert not pulls_file.exists()
        assert (pulls_dir / "snapshot_pulls.attempt-1.json").is_file()

        # Old pull failure from hours ago on same pod (> max(600, silence+120)) is ignored
        pulls_file.write_text(json.dumps({
            "rsi-trace-stream": {
                "consecutive_failures": 4,
                "failed": 4,
                "last_failure": {"at": now_wall - 3600.0, "error_type": "ConnectionResetError"},
            }
        }))
        captured["old_same_pod"] = fast_fail_probe(2, 60.0, "running")

        # Fresh failures on current lease
        pulls_file.unlink()
        for _ in range(ACTIVATION_PROBE_FAILURES):
            evidence_failures.note(pulls_file, "rsi-trace-stream", "failed", ConnectionResetError("cut"))
        # Trap A: running_failures=1 / silence=0.0 must NOT trigger!
        captured["pull_1_fail_0s"] = fast_fail_probe(1, 0.0, "running")
        # silence < ACTIVATION_PULL_FAIL_MIN_SILENCE_S (60s) must NOT trigger!
        captured["pull_2_fail_30s"] = fast_fail_probe(2, 30.0, "running")
        # Corroborated: pull_failures>=3 AND running_failures>=2 AND silence>=60s -> triggers!
        captured["pull_2_fail_60s"] = fast_fail_probe(2, ACTIVATION_PULL_FAIL_MIN_SILENCE_S, "running")

        # After recovery, pull failures clear; Trap B: seen_state=None still requires silence >= 180s!
        evidence_failures.note(pulls_file, "rsi-trace-stream", "taken")
        captured["none_3_fail_20s"] = fast_fail_probe(3, 20.0, None)
        captured["none_3_fail_180s"] = fast_fail_probe(3, ACTIVATION_FAST_UNRESPONSIVE_S, None)
        captured["running_3_fail_180s"] = fast_fail_probe(3, ACTIVATION_FAST_UNRESPONSIVE_S, "running")

        # Symlinked snapshot_pulls.json fails safe to 0
        pulls_file.unlink()
        target_outside = tmp_path / "outside.json"
        target_outside.write_text(json.dumps({"rsi-trace-stream": {"consecutive_failures": 99, "last_failure": {"at": time.time()}}}))
        pulls_file.symlink_to(target_outside)
        captured["symlink_2_fail_60s"] = fast_fail_probe(2, ACTIVATION_PULL_FAIL_MIN_SILENCE_S, "running")

        # Non-recoverable state == 'active' (committed/side_effect_mutated) must NEVER fast-fail!
        coord.current["committed"] = True
        assert coord.recovery_state() == "active"
        captured["non_recoverable_active"] = fast_fail_probe(5, 300.0, None)

        svc.child.state = "completed"
        svc.child.result = {"ok": True, "stop": "selected"}
        coord.pass_("done")
        return {"ok": True, "stop": "lower_finished"}

    path, _holder = _setup_layer_run_config(tmp_path, monkeypatch, policy="graceful_finish", driver_fn=driver)
    seen_probe = {}

    def kw_worker(host, spec, worker_cfg, *, stage_dir, on_ready=None, finalize_context=None,
                  unresponsive_timeout_s=None, is_worker_live=None, fast_fail_probe=None, **kwargs):
        from multivac_rsi.compute.lease import LeaseSpec
        seen_probe["probe"] = fast_fail_probe
        compute = host.host_compute()
        lease = compute.request(LeaseSpec(role=Role.AGENT, image=worker_cfg["image"], timeout_s=spec.timeout_s))
        compute.wait(lease, timeout_s=5.0)
        on_ready(compute, lease)
        return driver(
            host=host, spec=spec, compute=compute, lease=lease, stage_dir=stage_dir,
            on_ready=on_ready, on_replacing=kwargs.get("on_replacing"), on_reacquired=kwargs.get("on_reacquired"),
            on_session_replacing=kwargs.get("on_session_replacing"),
            on_recovery_exhausted=kwargs.get("on_recovery_exhausted"),
            unresponsive_timeout_s=unresponsive_timeout_s, is_worker_live=is_worker_live,
            fast_fail_probe=fast_fail_probe, holder=_holder,
        )

    monkeypatch.setattr("multivac_rsi.agent_worker.run_configured_worker", kw_worker)
    report = run_from_config(RunConfig.load(path))
    assert report["ok"] is True
    assert callable(seen_probe["probe"])
    assert captured["stale_prior_lease"] is None
    assert captured["old_same_pod"] is None
    assert captured["pull_1_fail_0s"] is None
    assert captured["pull_2_fail_30s"] is None
    assert captured["pull_2_fail_60s"]["fast_circuit_breaker"] is True
    assert captured["pull_2_fail_60s"]["snapshot_pull_failures"] == 3
    assert captured["pull_2_fail_60s"]["activation_state"] == "active_uncommitted"
    assert captured["none_3_fail_20s"] is None
    assert captured["none_3_fail_180s"]["fast_circuit_breaker"] is True
    assert captured["running_3_fail_180s"]["fast_circuit_breaker"] is True
    assert captured["symlink_2_fail_60s"] is None
    assert captured["non_recoverable_active"] is None


def test_run_layer_session_driver_retry_wall_cap_auto_passes_and_unblocks_lower(tmp_path):
    now = [1000.0]
    sleeps: list[float] = []
    calls: list[dict] = []

    def fake_sleep(dt):
        sleeps.append(dt)
        now[0] += dt

    class _FailHarness:
        def run_turn(self, prompt, session_id=None):
            return HarnessTurnResult(
                status="error",
                error="503 gateway unavailable",
                error_kind="driver_upstream_failed",
                messages=[],
            )

    def fake_call(req):
        calls.append(dict(req))
        op = req["op"]
        if op == "layer.await":
            if not any(c["op"] == "layer.pass" for c in calls):
                return {
                    "ok": True,
                    "result": {
                        "state": "activation",
                        "activation": "a001",
                        "round": 1,
                        "kind": "round",
                        "prompt": "review r1",
                        "activation_timeout_s": 100.0,  # auto-cap = min(900, 0.25*100) = 25s
                    },
                }
            return {"ok": True, "result": {"state": "finished", "lower": {"state": "completed"}}}
        if op == "layer.pass":
            return {"ok": True, "result": {"passed": "a001"}}
        raise AssertionError(op)

    report = run_layer_session(
        _FailHarness(),
        prompt="opening",
        workdir=tmp_path,
        call=fake_call,
        driver_retries=20,
        driver_backoff_s=10.0,
        driver_backoff_cap_s=20.0,
        wall_clock=lambda: now[0],
        sleep=fake_sleep,
    )
    assert report["stop"] == "lower_finished"
    # Backoff steps: 10s (elapsed=10 <= 25), next wait=20s -> 10+20=30 > 25 -> auto-pass without sleeping!
    assert sleeps == [10.0]
    pass_calls = [c for c in calls if c["op"] == "layer.pass"]
    assert len(pass_calls) == 1
    assert "auto-pass: upstream driver retry wall budget exhausted" in pass_calls[0]["message"]
    retry_events = [json.loads(line)["event"] for line in (tmp_path / ".rsi" / "harness_trajectory.jsonl").read_text().splitlines()]
    assert retry_events == ["driver_retry", "driver_retry_budget_pass"]


# ---------------------------------------------------------------------------
# 4. Progress-aware idle refinement
# ---------------------------------------------------------------------------


def test_idle_tracker_defers_for_workspace_edits_up_to_cap_and_flags_repeated_refusal(tmp_path):
    now = [1000.0]
    state_path = tmp_path / "idle_state.json"
    tracker = IdleTracker(IdleBound(3, 600, 3), path=state_path, clock=lambda: now[0], max_work_extensions=2)

    base = {"submissions": {"submitted": 1, "completed": 1, "running": 0, "failed": 0, "refused": 0}}
    assert tracker.observe(base, workspace_fingerprint="fp-1")["verdict"] == "none"

    # Window 1: agent edits workspace -> defers idle (work_extensions=1)
    for i in range(3):
        now[0] += 250.0
        v = tracker.observe(base, workspace_fingerprint=f"fp-edit-{i}")
        assert v["verdict"] == "none"
    assert tracker.work_extensions == 1
    assert tracker.workspace_edits == 3
    assert tracker.last_progress_kind == "workspace_edit"

    # Window 2: agent edits again -> defers idle (work_extensions=2)
    for i in range(3):
        now[0] += 250.0
        v = tracker.observe(base, workspace_fingerprint=f"fp-edit2-{i}")
        assert v["verdict"] == "none"
    assert tracker.work_extensions == 2

    # Window 3: even with more edits, cap reached -> fires idle with stalled_without_submit
    fired = None
    for i in range(3):
        now[0] += 250.0
        v = tracker.observe(base, workspace_fingerprint=f"fp-edit3-{i}")
        if v["verdict"] == "idle":
            fired = v
    assert fired is not None
    assert fired["facts"]["idle_reason"] == "stalled_without_submit"
    assert fired["facts"]["work_extensions"] == 2
    assert fired["facts"]["workspace_edits"] >= 6

    # Real progress resets workspace_edits, work_extensions, refused_since_progress
    now[0] += 10.0
    prog = {"submissions": {"submitted": 2, "completed": 1, "running": 1, "failed": 0, "refused": 0}}
    assert tracker.observe(prog, workspace_fingerprint="fp-sub")["verdict"] == "none"
    assert tracker.workspace_edits == 0 and tracker.work_extensions == 0 and tracker.refused_since_progress == 0

    # Repeated refusals NEVER extend window (even if workspace_fingerprint changed!) and set repeated_refusal
    done2 = {"submissions": {"submitted": 2, "completed": 2, "running": 0, "failed": 0, "refused": 0}}
    assert tracker.observe(done2, workspace_fingerprint="fp-sub")["verdict"] == "none"
    ref_count = 0
    fired_ref = None
    for i in range(3):
        now[0] += 250.0
        ref_count += 1
        st_ref = {"submissions": {"submitted": 2 + ref_count, "completed": 2, "running": 0, "failed": 0, "refused": ref_count}}
        v = tracker.observe(st_ref, workspace_fingerprint=f"fp-ignored-{i}")
        if v["verdict"] == "idle":
            fired_ref = v
    assert fired_ref is not None
    assert fired_ref["facts"]["idle_reason"] == "repeated_refusal"
    assert fired_ref["facts"]["refused_since_progress"] == 3
    assert fired_ref["facts"]["work_extensions"] == 0

    # Persistence / restore keeps fields
    restored = IdleTracker(IdleBound(3, 600, 3), path=state_path, clock=lambda: now[0], max_work_extensions=2)
    assert restored.restored is True
    assert restored.refused_since_progress == 3


def test_workspace_fingerprint_skips_host_dirs_and_symlinks(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "solver.py").write_text("v1", encoding="utf-8")
    fp1 = _workspace_fingerprint(ws)
    assert isinstance(fp1, str) and len(fp1) == 16

    # Host-owned, platform, and top-level hidden runtime dirs/files do not change fingerprint
    for ignored in (".rsi", ".xdg", ".home", ".rsi-harness", "eval", "layer", "harness", "mount_space", "adapters", ".git", "__pycache__", "observations"):
        d = ws / ignored
        d.mkdir()
        (d / "noise.txt").write_text("x", encoding="utf-8")
    (ws / ".hidden-runtime-file").write_text("runtime", encoding="utf-8")
    assert _workspace_fingerprint(ws) == fp1

    # Symlinks inside workspace are ignored safely
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    (ws / "link_file.txt").symlink_to(outside)
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "a.py").write_text("z", encoding="utf-8")
    (ws / "link_dir").symlink_to(outside_dir)
    assert _workspace_fingerprint(ws) == fp1

    # Editing mutable file changes fingerprint
    (ws / "solver.py").write_text("v2_longer", encoding="utf-8")
    fp2 = _workspace_fingerprint(ws)
    assert fp2 != fp1

    # Symlinked workroot returns None
    sym_ws = tmp_path / "sym_ws"
    sym_ws.symlink_to(ws)
    assert _workspace_fingerprint(sym_ws) is None


def test_run_owned_session_exits_selected_even_if_layer_above_present(tmp_path):
    class _DoneHarness:
        def run_turn(self, prompt, session_id=None):
            return HarnessTurnResult(status="ok", messages=[HarnessMessage(role="assistant", content="selected")])

    hold_called = []
    report = run_owned_session(
        _DoneHarness(),
        prompt="start",
        workdir=tmp_path,
        stop=IterationStop.from_mapping({"mode": "score", "threshold": "none", "min_attempts": 1}),
        progress_reader=lambda: {
            "completed_attempts": 1,
            "feedback_read": True,
            "selected_attempt_id": "att-1",
            "layer_above": {"state": "reviewing", "kind": "round", "round": 1},
        },
        layer_hold=lambda **_kw: hold_called.append(True),
        max_turns=3,
    )
    assert report["stop"] == "selected"
    assert hold_called == []


def test_run_layer_session_auto_pass_closes_real_layer_action_and_falls_back_on_pass_error(tmp_path):
    from multivac_rsi.layer_link import LayerAction

    host = _Host(tmp_path / "L1", _StatusBroker(completed=1))
    svc = _Service(host, lambda: False)
    coord = LayerCoordinator(
        host,
        structure=_declare(1, {"activation_timeout_s": 100.0}),
        index=1,
        service=svc,
        lower_harness=tmp_path / "lh",
        workspace=host.workspace,
        profile=AgentProfile(host, "dsh", None),
        link=None,
        poll_s=0.02,
    )
    action = LayerAction(coord)
    lh = _harness(tmp_path / "lh")
    coord.versions.add(lh, round_=0, kind="initial", note="init", author="config")
    act_thread = threading.Thread(target=coord._activate, args=(1, "round"), daemon=True)
    act_thread.start()
    wait_until = time.monotonic() + 5.0
    while coord.current is None and time.monotonic() < wait_until:
        time.sleep(0.01)
    assert coord.current is not None
    now = [1000.0]

    def fake_sleep(dt):
        now[0] += dt

    class _FailHarness:
        def run_turn(self, prompt, session_id=None):
            return HarnessTurnResult(
                status="error",
                error="upstream 502",
                error_kind="driver_upstream_failed",
                messages=[],
            )

    def real_call(req):
        op = req["op"]
        assert op.startswith("layer.")
        payload = {k: v for k, v in req.items() if k != "op"}
        if op == "layer.await" and coord.current is None:
            coord.finished = True
            coord.lower_result = {"state": "completed"}
        try:
            return {"ok": True, "result": action.call(op.removeprefix("layer."), payload)}
        except Exception as exc:
            return {"ok": False, "error": {"message": str(exc)}}

    report = run_layer_session(
        _FailHarness(),
        prompt="opening",
        workdir=tmp_path / "w1",
        call=real_call,
        driver_retries=10,
        driver_backoff_s=15.0,
        driver_backoff_cap_s=30.0,
        wall_clock=lambda: now[0],
        sleep=fake_sleep,
    )
    act_thread.join(timeout=5.0)
    assert not act_thread.is_alive()
    assert report["stop"] == "lower_finished"
    assert coord.current is None
    assert len(coord.activations) == 1
    assert coord.activations[0]["decision"]["kind"] == "pass"
    assert "auto-pass: upstream driver retry wall budget exhausted" in coord.activations[0]["decision"]["note"]

    # Fallback: if layer.pass returns ok=False, layer.turn_end is still sent so error is recorded.
    seen_ops: list[dict] = []

    def failing_pass_call(req):
        seen_ops.append(dict(req))
        if req["op"] == "layer.await":
            if not any(c["op"] == "layer.turn_end" for c in seen_ops):
                return {
                    "ok": True,
                    "result": {
                        "state": "activation",
                        "activation": "a001",
                        "round": 1,
                        "kind": "round",
                        "prompt": "p",
                        "activation_timeout_s": 20.0,
                    },
                }
            return {"ok": True, "result": {"state": "finished", "lower": {"state": "completed"}}}
        if req["op"] == "layer.pass":
            return {"ok": False, "error": {"code": "invalid"}}
        if req["op"] == "layer.turn_end":
            return {"ok": True, "result": {"activation_open": False}}
        raise AssertionError(req)

    report2 = run_layer_session(
        _FailHarness(),
        prompt="opening",
        workdir=tmp_path / "w2",
        call=failing_pass_call,
        driver_retries=5,
        driver_backoff_s=10.0,  # 10s > 0.25*20 = 5s -> triggers immediately
        wall_clock=lambda: 1000.0,
        sleep=lambda _dt: None,
    )
    assert report2["stop"] == "lower_finished"
    assert [c["op"] for c in seen_ops if c["op"] in {"layer.pass", "layer.turn_end"}] == ["layer.pass", "layer.turn_end"]


def test_idle_tracker_edit_then_refusal_in_same_window_never_extends():
    now = [1000.0]
    tracker = IdleTracker(IdleBound(3, 600, 3), clock=lambda: now[0], max_work_extensions=2)
    base = {"submissions": {"submitted": 1, "completed": 1, "running": 0, "failed": 0, "refused": 0}}
    assert tracker.observe(base, workspace_fingerprint="fp-0")["verdict"] == "none"

    # Turn 1: edits file
    now[0] += 250.0
    assert tracker.observe(base, workspace_fingerprint="fp-1")["verdict"] == "none"
    assert tracker.edits_in_window == 1

    # Turn 2: refused submit clears edits_in_window and sets refused_in_window
    now[0] += 250.0
    ref1 = {"submissions": {"submitted": 2, "completed": 1, "running": 0, "failed": 0, "refused": 1}}
    assert tracker.observe(ref1, workspace_fingerprint="fp-1")["verdict"] == "none"
    assert tracker.edits_in_window == 0 and tracker.refused_in_window == 1

    # Turn 3: another edit in the same window STILL cannot grant an extension because refused_in_window > 0
    now[0] += 250.0
    verdict = tracker.observe(ref1, workspace_fingerprint="fp-2")
    assert verdict["verdict"] == "idle"
    assert verdict["facts"]["work_extensions"] == 0
    assert tracker.refused_in_window == 0
