"""Kernel ↔ harness executor wiring and real observe/improve cycle semantics."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rsiplat.compute.backends.local import LocalProcessBackend
from rsiplat.compute.lease import LeaseRejected, LeaseSpec, Role
from rsiplat.host import Host
from rsiplat.kernel import ThreeBlockKernel
from rsiplat.loop import InnerLoop
from rsiplat.runner import (
    CheckSpec,
    HarnessExecutor,
    ImprovementPlan,
    KernelCycleImprover,
    Observation,
    WorkspaceObserver,
    load_harness,
)
from rsiplat.runner.harness import HarnessMessage, HarnessTurnResult
from rsiplat.runner.loop_exec import (
    NextPlanImprover,
    PassThroughObserver,
    TemplatePlanImprover,
)

from conftest import make_task


def _host(tmp_path: Path) -> Host:
    return Host.create(make_task(strict=False), LocalProcessBackend(tmp_path / "u"), tmp_path / "r")


def test_harness_executor_uses_stub_run_turn(tmp_path: Path):
    host = _host(tmp_path)
    ctx = host.agent_context()
    ex = HarnessExecutor("stub")
    result = ex.execute(ctx, "ping-loop")
    assert result.status == "ok"
    assert "ping-loop" in result.messages[-1].content
    ex.stop()
    host.close()


def test_three_block_kernel_execute_is_harness_turn(tmp_path: Path):
    host = _host(tmp_path)
    ctx = host.agent_context()
    kernel = ThreeBlockKernel(HarnessExecutor("stub"), PassThroughObserver(), NextPlanImprover())
    cycle = kernel.run_once(ctx, "do-work")
    assert cycle.execution.status == "ok"
    assert cycle.observation is cycle.execution
    host.close()


def test_inner_loop_steps_are_kernel_cycles(tmp_path: Path):
    host = _host(tmp_path)
    improver = KernelCycleImprover("stub")
    rep = InnerLoop(host, improver, max_steps=2).run()
    assert rep.stop_reason == "max_steps"
    assert rep.steps == 2 and rep.errors == 0
    assert improver.last is not None
    assert improver.last.execution.status == "ok"
    assert isinstance(improver.last.observation, Observation)
    assert isinstance(improver.last.improvement, ImprovementPlan)
    improver.stop()
    host.close()


def test_unknown_harness_still_rejected():
    try:
        load_harness("closed-source-thing")
        raise AssertionError("should have rejected")
    except ValueError as e:
        assert "unknown harness" in str(e)


def test_execute_result_reaches_observe(tmp_path: Path):
    host = _host(tmp_path)
    ctx = host.agent_context()
    observer = WorkspaceObserver(checks=(), discover=False)
    kernel = ThreeBlockKernel(HarnessExecutor("stub"), observer, TemplatePlanImprover())
    cycle = kernel.run_once(ctx, "observe-me")
    assert isinstance(cycle.observation, Observation)
    assert cycle.observation.execution is cycle.execution
    assert cycle.execution.status == "ok"
    assert "observe-me" in cycle.execution.messages[-1].content
    assert cycle.observation.meta.get("heval_requested") is False
    host.close()


def test_workspace_checks_capture_success_and_failure(tmp_path: Path):
    host = _host(tmp_path)
    ctx = host.agent_context()
    ws = ctx.workspace
    rsi = ws / ".rsi"
    rsi.mkdir(parents=True, exist_ok=True)
    (rsi / "checks.json").write_text(
        json.dumps(
            [
                {"name": "ok-check", "argv": ["python", "-c", "print('pass')"]},
                {"name": "fail-check", "argv": ["python", "-c", "raise SystemExit(2)"]},
            ]
        ),
        encoding="utf-8",
    )
    observer = WorkspaceObserver()  # discovers .rsi/checks.json
    fake_exec = HarnessTurnResult(
        messages=(HarnessMessage(role="assistant", content="did work"),),
        status="ok",
    )
    obs = observer.test_observe(ctx, fake_exec)
    assert isinstance(obs, Observation)
    assert obs.execution is fake_exec
    assert len(obs.checks) == 2
    by_name = {c.name: c for c in obs.checks}
    assert by_name["ok-check"].ok and by_name["ok-check"].exit_code == 0
    assert not by_name["fail-check"].ok and by_name["fail-check"].exit_code == 2
    assert obs.ok is False
    assert "fail-check" in obs.summary
    host.close()


def test_improvement_feeds_next_cycle_prompt(tmp_path: Path):
    host = _host(tmp_path)
    ctx = host.agent_context()
    checks = (
        CheckSpec(name="unit", argv=("python", "-c", "raise SystemExit(1)")),
    )
    improver = KernelCycleImprover("stub", checks=checks)
    assert improver.step(ctx, 0) is True
    assert isinstance(improver.last.observation, Observation)
    assert improver.last.observation.ok is False
    plan = improver.last.improvement
    assert isinstance(plan, ImprovementPlan)
    assert plan.based_on_ok is False
    assert "FAIL" in plan.prompt or "needs fixes" in plan.prompt
    assert "unit" in plan.prompt

    # Second cycle must receive the improvement as the execute prompt.
    assert improver.step(ctx, 1) is True
    echoed = improver.last.execution.messages[-1].content
    # Stub echoes the prompt; improvement text must appear.
    assert "needs fixes" in echoed or "unit" in echoed or "Previous cycle" in echoed
    improver.stop()
    host.close()


def test_executor_error_stops_safely(tmp_path: Path):
    host = _host(tmp_path)
    ctx = host.agent_context()

    class BoomExecutor:
        def execute(self, ctx, plan):
            return HarnessTurnResult(messages=(), status="error", error="boom")

    kci = KernelCycleImprover("stub", stop_on_executor_error=True)
    kci.executor = BoomExecutor()  # type: ignore[assignment]
    kci.kernel = ThreeBlockKernel(kci.executor, WorkspaceObserver(checks=()), TemplatePlanImprover())
    assert kci.step(ctx, 0) is False
    assert kci.last is not None
    assert kci.last.execution.status == "error"
    # Observation still ran; loop policy stopped without raising.
    assert isinstance(kci.last.observation, Observation)
    host.close()


def test_observe_does_not_request_heval(tmp_path: Path):
    host = _host(tmp_path)
    ctx = host.agent_context()
    (ctx.workspace / ".rsi").mkdir(parents=True, exist_ok=True)
    (ctx.workspace / ".rsi" / "checks.json").write_text(
        json.dumps([{"name": "smoke", "argv": ["python", "-c", "print(1)"]}]),
        encoding="utf-8",
    )
    improver = KernelCycleImprover("stub")
    improver.step(ctx, 0)
    # Agent still cannot request HEVAL; observe path must not have done so either.
    with pytest.raises(LeaseRejected):
        ctx.compute.request(LeaseSpec(role=Role.HEVAL, image="x", timeout_s=10))
    assert host.gateway.active_leases() == []
    assert improver.last.observation.meta.get("heval_requested") is False
    # No HEVAL lease was ever accepted on the gateway ledger notes from observe.
    from rsiplat.budget import LedgerKind
    notes = [e.note for e in host.ledger.of_kind(LedgerKind.NOTE) if e.ref == "agent"]
    assert any(n == "observe" for n in notes)
    improver.stop()
    host.close()


def test_explicit_check_specs_override_discovery(tmp_path: Path):
    host = _host(tmp_path)
    ctx = host.agent_context()
    (ctx.workspace / ".rsi").mkdir(parents=True, exist_ok=True)
    (ctx.workspace / ".rsi" / "checks.json").write_text(
        json.dumps([{"name": "from-file", "argv": ["python", "-c", "print('file')"]}]),
        encoding="utf-8",
    )
    observer = WorkspaceObserver(
        checks=[CheckSpec(name="injected", argv=("python", "-c", "print('inj')"))],
    )
    obs = observer.test_observe(ctx, HarnessTurnResult(messages=(), status="ok"))
    assert [c.name for c in obs.checks] == ["injected"]
    assert obs.checks[0].ok
    host.close()
