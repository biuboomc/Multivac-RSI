from pathlib import Path

from rsiplat.compute.backends.local import LocalProcessBackend
from rsiplat.host import Host
from rsiplat.kernel import ThreeBlockKernel
from rsiplat.loop import InnerLoop
from rsiplat.runner import KernelCycleImprover, HarnessExecutor, load_harness
from rsiplat.runner.loop_exec import NextPlanImprover, PassThroughObserver

from conftest import make_task


def test_harness_executor_uses_stub_run_turn(tmp_path: Path):
    host = Host.create(make_task(strict=False), LocalProcessBackend(tmp_path / "u"), tmp_path / "r")
    ctx = host.agent_context()
    ex = HarnessExecutor("stub")
    result = ex.execute(ctx, "ping-loop")
    assert result.status == "ok"
    assert "ping-loop" in result.messages[-1].content
    ex.stop()
    host.close()


def test_three_block_kernel_execute_is_harness_turn(tmp_path: Path):
    host = Host.create(make_task(strict=False), LocalProcessBackend(tmp_path / "u"), tmp_path / "r")
    ctx = host.agent_context()
    kernel = ThreeBlockKernel(HarnessExecutor("stub"), PassThroughObserver(), NextPlanImprover())
    cycle = kernel.run_once(ctx, "do-work")
    assert cycle.execution.status == "ok"
    assert cycle.observation is cycle.execution
    host.close()


def test_inner_loop_steps_are_kernel_cycles(tmp_path: Path):
    host = Host.create(make_task(strict=False), LocalProcessBackend(tmp_path / "u"), tmp_path / "r")
    improver = KernelCycleImprover("stub")
    rep = InnerLoop(host, improver, max_steps=2).run()
    assert rep.stop_reason == "max_steps"
    assert rep.steps == 2 and rep.errors == 0
    assert improver.last is not None
    assert improver.last.execution.status == "ok"
    improver.stop()
    host.close()


def test_unknown_harness_still_rejected():
    try:
        load_harness("closed-source-thing")
        raise AssertionError("should have rejected")
    except ValueError as e:
        assert "unknown harness" in str(e)
