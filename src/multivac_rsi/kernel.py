"""The deliberately small three-block RSI kernel.

The kernel fixes only the workflow shape.  The agent supplies the contents of
each block; adapters decide how a block is split across real media.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from multivac_rsi.agent import AgentContext


class Executor(Protocol):
    def execute(self, ctx: AgentContext, plan: Any) -> Any: ...


class TesterObserver(Protocol):
    def test_observe(self, ctx: AgentContext, execution: Any) -> Any: ...


class ReflectorImprover(Protocol):
    def reflect_improve(self, ctx: AgentContext, observation: Any) -> Any: ...


@dataclass(frozen=True)
class CycleResult:
    execution: Any
    observation: Any
    improvement: Any


class ThreeBlockKernel:
    """Run one Execute → Test/Observe → Reflect/Improve cycle."""

    def __init__(self, executor: Executor, tester: TesterObserver, improver: ReflectorImprover):
        self.executor = executor
        self.tester = tester
        self.improver = improver

    def run_once(self, ctx: AgentContext, plan: Any = None) -> CycleResult:
        execution = self.executor.execute(ctx, plan)
        observation = self.tester.test_observe(ctx, execution)
        improvement = self.improver.reflect_improve(ctx, observation)
        return CycleResult(execution, observation, improvement)


__all__ = [
    "CycleResult",
    "Executor",
    "ReflectorImprover",
    "TesterObserver",
    "ThreeBlockKernel",
]
