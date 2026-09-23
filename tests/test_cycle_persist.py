"""Multi-round InnerLoop cycle persistence under ``.rsi/cycles.jsonl``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rsiplat.compute.backends.local import LocalProcessBackend
from rsiplat.compute.lease import LeaseRejected, LeaseSpec, Role
from rsiplat.host import Host
from rsiplat.loop import InnerLoop
from rsiplat.runner import (
    CYCLES_REL,
    LAST_CYCLE_REL,
    CheckSpec,
    CycleRecord,
    HarnessExecutor,
    ImprovementPlan,
    KernelCycleImprover,
    Observation,
    read_cycles,
)
from rsiplat.runner.cycle_history import format_history_for_prompt, persist_cycle
from rsiplat.runner.harness import HarnessMessage, HarnessTurnResult
from rsiplat.runner.legacy_improve import TemplatePlanImprover
from rsiplat.runner.loop_exec import WorkspaceObserver

from conftest import make_task


def _host(tmp_path: Path) -> Host:
    return Host.create(make_task(strict=False), LocalProcessBackend(tmp_path / "u"), tmp_path / "r")


def test_multi_step_writes_n_jsonl_lines(tmp_path: Path):
    host = _host(tmp_path)
    improver = KernelCycleImprover(executor=HarnessExecutor("stub"), checks=())
    rep = InnerLoop(host, improver, max_steps=3).run()
    assert rep.stop_reason == "max_steps"
    assert rep.steps == 3

    ws = host.agent_context().workspace
    path = ws / CYCLES_REL
    assert path.is_file()
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 3

    records = read_cycles(ws)
    assert len(records) == 3
    assert [r.cycle for r in records] == [0, 1, 2]
    assert all(isinstance(r, CycleRecord) for r in records)
    assert all(r.heval_requested is False for r in records)
    assert all(r.execution_status == "ok" for r in records)

    last = json.loads((ws / LAST_CYCLE_REL).read_text(encoding="utf-8"))
    assert last["cycle"] == 2
    traj = host.run_dir / "monitor_trajectory.jsonl"
    assert traj.is_file()
    events = [json.loads(ln)["event"] for ln in traj.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert events[0] == "loop_start"
    assert events.count("cycle") == 3
    assert events[-1] == "loop_stop"
    assert not (ws / "monitor_trajectory.jsonl").exists()
    improver.stop()
    host.close()


def test_next_plan_mentions_prior_fail_or_pass(tmp_path: Path):
    host = _host(tmp_path)
    ctx = host.agent_context()
    # Cycle 0: failing internal check → fail record.
    fail_checks = (CheckSpec(name="unit", argv=("python", "-c", "raise SystemExit(1)")),)
    improver = KernelCycleImprover(
        executor=HarnessExecutor("stub"),
        checks=fail_checks,
        agent_owned=False,
        improver=TemplatePlanImprover(),
    )
    assert improver.step(ctx, 0) is True
    assert improver.last.observation.ok is False

    records = read_cycles(ctx.workspace)
    assert len(records) == 1
    assert records[0].ok is False
    assert any(c.get("name") == "unit" and not c.get("ok") for c in records[0].checks)

    # Cycle 1: TemplatePlanImprover must see prior fail in the enriched prompt
    # *before* this cycle is appended (history is prior cycles only).
    # Switch to passing checks so we can also see a pass later.
    improver.kernel.tester = WorkspaceObserver(
        checks=(CheckSpec(name="unit", argv=("python", "-c", "print('ok')")),),
    )
    assert improver.step(ctx, 1) is True
    plan = improver.last.improvement
    assert isinstance(plan, ImprovementPlan)
    assert "Recent cycles:" in plan.prompt
    assert "#0 fail" in plan.prompt or "fail:" in plan.prompt
    assert "unit" in plan.prompt

    # After cycle 1 pass, a third step should mention both fail and pass.
    assert improver.step(ctx, 2) is True
    plan2 = improver.last.improvement
    assert "#0 fail" in plan2.prompt
    assert "#1 pass" in plan2.prompt

    records = read_cycles(ctx.workspace)
    assert len(records) == 3
    assert records[0].ok is False and records[1].ok is True
    improver.stop()
    host.close()


def test_cycle_persist_does_not_request_heval(tmp_path: Path):
    host = _host(tmp_path)
    ctx = host.agent_context()
    improver = KernelCycleImprover(executor=HarnessExecutor("stub"), checks=())
    assert improver.step(ctx, 0) is True
    with pytest.raises(LeaseRejected):
        ctx.compute.request(LeaseSpec(role=Role.HEVAL, image="x", timeout_s=10))
    records = read_cycles(ctx.workspace)
    assert len(records) == 1
    assert records[0].heval_requested is False
    assert host.gateway.active_leases() == []
    improver.stop()
    host.close()


def test_read_cycles_api_and_format_history(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    obs = Observation(
        execution=HarnessTurnResult(
            messages=(HarnessMessage(role="assistant", content="hi"),),
            status="ok",
        ),
        checks=(),
        summary="exec=ok; checks=none",
        ok=True,
        meta={"heval_requested": False},
    )
    plan = ImprovementPlan(prompt="next", rationale="exec=ok", based_on_ok=True)
    persist_cycle(ws, cycle=0, observation=obs, improvement=plan, execution=obs.execution)
    persist_cycle(
        ws,
        cycle=1,
        observation=Observation(
            execution=HarnessTurnResult(messages=(), status="ok"),
            checks=(),
            summary="exec=ok; checks_failed=unit",
            ok=False,
            meta={"heval_requested": False},
        ),
        improvement=ImprovementPlan(prompt="fix unit", based_on_ok=False),
    )
    got = read_cycles(ws)
    assert len(got) == 2
    assert read_cycles(ws, limit=1)[0].cycle == 1
    block = format_history_for_prompt(got)
    assert "Recent cycles:" in block
    assert "#0 pass" in block
    assert "#1 fail" in block


def test_persist_cycles_false_skips_jsonl(tmp_path: Path):
    host = _host(tmp_path)
    ctx = host.agent_context()
    improver = KernelCycleImprover(executor=HarnessExecutor("stub"), checks=(), persist_cycles=False)
    assert improver.step(ctx, 0) is True
    assert not (ctx.workspace / CYCLES_REL).exists()
    improver.stop()
    host.close()


def test_pass_through_path_still_works_with_persist(tmp_path: Path):
    """Legacy observers still get a record when KernelCycleImprover persists."""
    from rsiplat.kernel import ThreeBlockKernel
    from rsiplat.runner.loop_exec import HarnessExecutor, NextPlanImprover, PassThroughObserver

    host = _host(tmp_path)
    ctx = host.agent_context()
    kci = KernelCycleImprover(executor=HarnessExecutor("stub"), persist_cycles=True)
    kci.kernel = ThreeBlockKernel(
        HarnessExecutor("stub"),
        PassThroughObserver(),
        NextPlanImprover(),
    )
    assert kci.step(ctx, 0) is True
    records = read_cycles(ctx.workspace)
    assert len(records) == 1
    assert records[0].cycle == 0
    kci.stop()
    host.close()


def test_template_history_disabled(tmp_path: Path):
    host = _host(tmp_path)
    ctx = host.agent_context()
    # Seed a prior fail line.
    persist_cycle(
        ctx.workspace,
        cycle=0,
        observation=Observation(
            execution=HarnessTurnResult(messages=(), status="ok"),
            summary="exec=ok; checks_failed=unit",
            ok=False,
        ),
        improvement=ImprovementPlan(prompt="fix", based_on_ok=False),
    )
    tpl = TemplatePlanImprover(use_history=False)
    obs = Observation(
        execution=HarnessTurnResult(messages=(), status="ok"),
        summary="exec=ok; checks=none",
        ok=True,
    )
    plan = tpl.reflect_improve(ctx, obs)
    assert "Recent cycles:" not in plan.prompt
    host.close()
