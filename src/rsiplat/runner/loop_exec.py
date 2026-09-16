"""Glue the three-block RSI kernel to a pluggable harness *executor*.

The loop owns semantics. A harness (stub/dsh/codex/opencode/pi) is only the
execute-step worker: ``run_turn`` does one unit of work inside the workspace.
This is not a Host chatting with an agent.
"""

from __future__ import annotations

import os
from typing import Any

from rsiplat.agent import AgentContext
from rsiplat.kernel import CycleResult, ThreeBlockKernel
from rsiplat.runner.engines import ENGINE_CLASSES
from rsiplat.runner.harness import HarnessTurnResult


def _plan_prompt(plan: Any) -> str:
    if plan is None:
        return os.environ.get("RSI_PROMPT", "continue")
    if isinstance(plan, str):
        return plan
    if isinstance(plan, dict) and plan.get("prompt"):
        return str(plan["prompt"])
    result = getattr(plan, "execution", None)
    if isinstance(result, HarnessTurnResult) and result.messages:
        last = result.messages[-1].content
        return f"Continue. Last executor output:\n{last[:800]}"
    return str(plan)


class HarnessExecutor:
    """``Executor.execute`` → selected open-source harness ``run_turn``."""

    def __init__(self, engine_id: str | None = None):
        self.engine_id = (engine_id or os.environ.get("RSI_HARNESS") or "stub").strip().lower()
        self._harness = None

    def execute(self, ctx: AgentContext, plan: Any) -> HarnessTurnResult:
        if self._harness is None:
            try:
                cls = ENGINE_CLASSES[self.engine_id]
            except KeyError as e:
                known = ", ".join(sorted(ENGINE_CLASSES))
                raise ValueError(
                    f"unknown harness {self.engine_id!r}; known open-source adapters: {known}"
                ) from e
            self._harness = cls()
            workdir = ctx.workspace
            if ctx.work is not None:
                # Work container root if the compatibility layer already opened one.
                root = getattr(ctx.work, "root", None) or getattr(ctx.work, "workdir", None)
                if root is not None:
                    workdir = root
            self._harness.start(workdir=workdir, config={})
        prompt = _plan_prompt(plan)
        return self._harness.run_turn(prompt, session_id=os.environ.get("RSI_SESSION_ID"))

    def stop(self) -> None:
        if self._harness is not None:
            self._harness.stop()
            self._harness = None


class PassThroughObserver:
    """Observe = the executor result itself (agent may replace this)."""

    def test_observe(self, ctx: AgentContext, execution: Any) -> Any:
        return execution


class NextPlanImprover:
    """Next execute plan is derived from the last executor output (agent may replace)."""

    def reflect_improve(self, ctx: AgentContext, observation: Any) -> Any:
        return observation


class KernelCycleImprover:
    """One ``InnerLoop.step`` = one Execute → Observe → Improve cycle.

    Execute is a harness turn. Observe/improve default to pass-through so tests
    and early wiring do not depend on a particular agent strategy.
    """

    def __init__(
        self,
        engine_id: str | None = None,
        *,
        tester=None,
        improver=None,
        stop_on_executor_error: bool = True,
    ) -> None:
        self.executor = HarnessExecutor(engine_id)
        self.kernel = ThreeBlockKernel(
            self.executor,
            tester or PassThroughObserver(),
            improver or NextPlanImprover(),
        )
        self.stop_on_executor_error = stop_on_executor_error
        self.last: CycleResult | None = None
        self._next_plan: Any = None

    def step(self, ctx: AgentContext, i: int) -> bool:
        self.last = self.kernel.run_once(ctx, self._next_plan)
        self._next_plan = self.last.improvement
        execution = self.last.execution
        if self.stop_on_executor_error and isinstance(execution, HarnessTurnResult):
            if execution.status != "ok":
                return False
        return True

    def stop(self) -> None:
        self.executor.stop()


__all__ = [
    "HarnessExecutor",
    "KernelCycleImprover",
    "NextPlanImprover",
    "PassThroughObserver",
]
