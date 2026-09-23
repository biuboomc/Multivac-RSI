"""Phase 5 Iteration 7: recursive RecursiveSubject wrapping."""

from __future__ import annotations

from pathlib import Path

import pytest

from rsiplat.budget import LedgerKind
from rsiplat.compute.backends.local import LocalProcessBackend
from rsiplat.compute.lease import LeaseRejected, LeaseSpec, Role
from rsiplat.host import Host
from rsiplat.kernel import ThreeBlockKernel
from rsiplat.loop import InnerLoop
from rsiplat.recursive import (
    DEFAULT_MAX_DEPTH,
    ChildCycleReport,
    DepthLimitExceeded,
    RecursiveSubject,
    wrap_improver_as_subject,
)
from rsiplat.runner import HarnessExecutor, KernelCycleImprover, PassThroughObserver
from rsiplat.runner.legacy_improve import TemplatePlanImprover
from rsiplat.runner.cycle_history import persist_cycle, read_cycles
from rsiplat.runner.loop_exec import Observation
from rsiplat.spec import BudgetSpec
from rsiplat.targets import TargetCatalog, TargetDescriptor, TargetMode, TargetScope

from conftest import make_task


def _host(tmp_path: Path, **kw) -> Host:
    budget = kw.get("budget")
    task = (
        make_task(strict=False, train_gpu=0, budget=budget)
        if budget is not None
        else make_task(strict=False, train_gpu=0)
    )
    return Host.create(task, LocalProcessBackend(tmp_path / "u"), tmp_path / "r")


class _CountingImprover:
    """Stub child Improver: counts steps, stops after ``stop_after`` calls."""

    def __init__(self, stop_after: int | None = None):
        self.calls: list[int] = []
        self.stop_after = stop_after

    def step(self, ctx, i: int) -> bool:
        self.calls.append(i)
        if self.stop_after is not None and len(self.calls) >= self.stop_after:
            return False
        return True


def test_level0_kernel_cycle_still_works(tmp_path: Path):
    """Level 0 path unchanged: KernelCycleImprover + stub harness."""
    host = _host(tmp_path)
    improver = KernelCycleImprover(executor=HarnessExecutor("stub"))
    rep = InnerLoop(host, improver, max_steps=2).run()
    assert rep.stop_reason == "max_steps"
    assert rep.steps == 2 and rep.errors == 0
    assert improver.last is not None
    assert improver.last.execution.status == "ok"
    improver.stop()
    host.close()


def test_level1_steps_with_stub_child(tmp_path: Path):
    """Level 1 execute runs N child Improver steps via the same kernel shape."""
    host = _host(tmp_path)
    child = _CountingImprover()
    subject = RecursiveSubject(
        child, level=1, max_depth=2, child_cycles=3, target_id="rsi-l1"
    )
    l1 = KernelCycleImprover(
        executor=subject,
        tester=PassThroughObserver(),
        improver=TemplatePlanImprover(),
    )
    rep = InnerLoop(host, l1, max_steps=1).run()
    assert rep.errors == 0
    assert len(child.calls) == 3
    assert isinstance(l1.last.execution, ChildCycleReport)
    assert l1.last.execution.child_steps == 3
    assert l1.last.execution.stop_reason == "max_cycles"
    assert l1.last.execution.heval_requested is False
    l1.stop()
    host.close()


def test_depth_cap_rejects_over_limit():
    child = _CountingImprover()
    with pytest.raises(DepthLimitExceeded, match="exceeds max_depth"):
        RecursiveSubject(child, level=3, max_depth=2)
    ok = RecursiveSubject(child, level=2, max_depth=2)
    assert ok.level == 2 == ok.max_depth
    assert DEFAULT_MAX_DEPTH == 2


def test_nested_subject_level_ordering():
    base = _CountingImprover()
    l1 = RecursiveSubject(base, level=1, max_depth=2, child_cycles=1)
    with pytest.raises(ValueError, match="strictly below"):
        RecursiveSubject(l1, level=1, max_depth=2)


def test_fixed_allowlist_can_include_recursive_subject_ids():
    catalog = TargetCatalog(
        (
            TargetDescriptor("code", kind="algorithm"),
            TargetDescriptor("rsi-l1", kind="rsi-process", meta={"recursive": True}),
        )
    )
    subject = RecursiveSubject(_CountingImprover(), level=1, target_id="rsi-l1")
    subject.register(catalog)

    fixed = TargetScope(TargetMode.FIXED, ("rsi-l1", "missing"))
    visible = catalog.describe(fixed)
    assert [t.id for t in visible] == ["rsi-l1"]
    assert visible[0].kind == "rsi-process"
    assert visible[0].meta.get("recursive") is True

    open_ids = {t.id for t in catalog.describe(TargetScope(TargetMode.OPEN))}
    assert open_ids == {"code", "rsi-l1"}


def test_wrap_helper_registers_on_catalog():
    cat = TargetCatalog()
    subject = wrap_improver_as_subject(
        _CountingImprover(), level=1, target_id="meta-rsi", catalog=cat
    )
    assert subject.target_id == "meta-rsi"
    assert cat.describe()[0].id == "meta-rsi"


def test_parent_budget_gates_child_steps(tmp_path: Path):
    """Parent BudgetView.exhausted stops further child steps (inheritance)."""
    budget = BudgetSpec(
        wall_s=600, gpu_s=10_000, llm_tokens=100_000, lease_count=0, max_concurrent_leases=1
    )
    host = _host(tmp_path, budget=budget)
    child = _CountingImprover()
    subject = RecursiveSubject(child, level=1, child_cycles=5)
    report = subject.execute(host.agent_context(), plan=None)
    assert report.stop_reason == "budget"
    assert report.child_steps == 0
    assert child.calls == []
    host.close()


def test_optional_cycles_channel(tmp_path: Path):
    """Higher level may read child .rsi/cycles.jsonl; platform only offers channel."""
    host = _host(tmp_path)
    ctx = host.agent_context()
    workspace = host.workspace
    persist_cycle(
        workspace,
        cycle=0,
        observation=Observation(execution={"stub": True}, summary="child-ok", ok=True),
        improvement=None,
        execution=None,
    )
    child = _CountingImprover(stop_after=1)
    subject = RecursiveSubject(
        child, level=1, child_cycles=2, child_workspace=workspace
    )
    report = subject.execute(ctx)
    assert report.child_steps == 1
    assert report.stop_reason == "child_stop"
    assert report.cycles_observed >= 1
    seen = subject.read_child_cycles(ctx)
    assert len(seen) >= 1
    assert all(rec.heval_requested is False for rec in seen)
    assert all(r.heval_requested is False for r in read_cycles(workspace))
    host.close()


def test_no_heval_via_recursive_path(tmp_path: Path):
    """Recursive execute never requests HEVAL; agent HEVAL lease still rejected."""
    host = _host(tmp_path)
    child = KernelCycleImprover(executor=HarnessExecutor("stub"))
    subject = RecursiveSubject(child, level=1, child_cycles=1, target_id="rsi-l1")
    l1 = KernelCycleImprover(executor=subject)
    InnerLoop(host, l1, max_steps=1).run()

    assert subject.last is not None
    assert subject.last.heval_requested is False
    assert subject.last.meta.get("heval_requested") is False

    with pytest.raises(LeaseRejected):
        host.agent_context().compute.request(
            LeaseSpec(role=Role.HEVAL, image="x", timeout_s=10)
        )

    notes = [
        e for e in host.ledger.of_kind(LedgerKind.NOTE) if e.note == "recursive_execute"
    ]
    assert notes
    assert all(e.data.get("heval") is False for e in notes)

    l1.stop()
    host.close()


def test_three_block_kernel_direct_wiring(tmp_path: Path):
    """RecursiveSubject plugs into ThreeBlockKernel without KernelCycleImprover."""
    host = _host(tmp_path)
    ctx = host.agent_context()
    child = _CountingImprover(stop_after=2)
    subject = RecursiveSubject(child, level=1, child_cycles=5)
    kernel = ThreeBlockKernel(subject, PassThroughObserver(), TemplatePlanImprover())
    result = kernel.run_once(ctx, None)
    assert isinstance(result.execution, ChildCycleReport)
    assert result.execution.child_steps == 2
    assert len(child.calls) == 2
    host.close()
