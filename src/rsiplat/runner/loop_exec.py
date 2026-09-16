"""Glue the three-block RSI kernel to a pluggable harness *executor*.

The loop owns semantics. A harness (stub/dsh/codex/opencode/pi) is only the
execute-step worker: ``run_turn`` does one unit of work inside the workspace.
This is not a Host chatting with an agent.

Default observe/improve are real loop steps (workspace checks + next-plan
prompt), still fully replaceable via ``tester`` / ``improver`` / planner
strategy injection. They never request hidden HEVAL.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from rsiplat.agent import AgentContext
from rsiplat.kernel import CycleResult, ThreeBlockKernel
from rsiplat.runner.engines import ENGINE_CLASSES
from rsiplat.runner.harness import AgentHarness, HarnessTurnResult

# ---------------------------------------------------------------------------
# Typed cycle payloads
# ---------------------------------------------------------------------------

CHECKS_REL = Path(".rsi") / "checks.json"


@dataclass(frozen=True)
class CheckSpec:
    """One agent-visible internal check to run inside the workspace."""

    name: str
    argv: tuple[str, ...]
    timeout_s: float = 60.0


@dataclass(frozen=True)
class CheckResult:
    name: str
    ok: bool
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    error: str | None = None


@dataclass(frozen=True)
class Observation:
    """Structured output of Test/Observe: executor result + internal checks."""

    execution: Any
    checks: tuple[CheckResult, ...] = ()
    summary: str = ""
    ok: bool = True
    workspace: str | None = None
    meta: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class ImprovementPlan:
    """Concrete next Execute plan (prompt) produced by Reflect/Improve."""

    prompt: str
    rationale: str = ""
    based_on_ok: bool | None = None
    meta: Mapping[str, object] = field(default_factory=dict)


class PlannerStrategy(Protocol):
    """Optional injectable planner; must not nest ``KernelCycleImprover``."""

    def plan(self, ctx: AgentContext, observation: Observation) -> ImprovementPlan: ...


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _workspace_of(ctx: AgentContext) -> Path:
    workdir = ctx.workspace
    if ctx.work is not None:
        root = getattr(ctx.work, "root", None) or getattr(ctx.work, "workdir", None)
        if root is not None:
            workdir = root
    return Path(workdir)


def _execution_ok(execution: Any) -> bool:
    if isinstance(execution, HarnessTurnResult):
        return execution.status == "ok"
    return True


def _plan_prompt(plan: Any) -> str:
    if plan is None:
        return os.environ.get("RSI_PROMPT", "continue")
    if isinstance(plan, ImprovementPlan):
        return plan.prompt
    if isinstance(plan, str):
        return plan
    if isinstance(plan, dict) and plan.get("prompt"):
        return str(plan["prompt"])
    if isinstance(plan, Observation):
        return _plan_prompt(
            ImprovementPlan(
                prompt=_default_next_prompt(plan),
                rationale=plan.summary,
                based_on_ok=plan.ok,
            )
        )
    result = getattr(plan, "execution", None)
    if isinstance(result, HarnessTurnResult) and result.messages:
        last = result.messages[-1].content
        return f"Continue. Last executor output:\n{last[:800]}"
    return str(plan)


def _parse_check_specs(data: Any) -> tuple[CheckSpec, ...]:
    if not isinstance(data, list):
        raise ValueError("checks manifest must be a JSON list")
    out: list[CheckSpec] = []
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"checks[{i}] must be an object")
        name = str(item.get("name") or f"check-{i}")
        argv = item.get("argv")
        if not isinstance(argv, (list, tuple)) or not argv:
            raise ValueError(f"checks[{i}].argv must be a non-empty list")
        timeout = float(item.get("timeout_s", 60.0))
        out.append(CheckSpec(name=name, argv=tuple(str(a) for a in argv), timeout_s=timeout))
    return tuple(out)


def discover_checks(workspace: Path) -> tuple[CheckSpec, ...]:
    """Load internal checks from env or ``<workspace>/.rsi/checks.json``.

    Never consults HEVAL or host-hidden evaluators.
    """
    raw = os.environ.get("RSI_INTERNAL_CHECKS")
    if raw:
        return _parse_check_specs(json.loads(raw))
    path = Path(workspace) / CHECKS_REL
    if path.is_file():
        return _parse_check_specs(json.loads(path.read_text(encoding="utf-8")))
    return ()


def run_check(spec: CheckSpec, workspace: Path) -> CheckResult:
    """Run one check as a local subprocess in the workspace (agent-visible)."""
    try:
        proc = subprocess.run(
            list(spec.argv),
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=spec.timeout_s,
            env=os.environ.copy(),
        )
        return CheckResult(
            name=spec.name,
            ok=proc.returncode == 0,
            exit_code=proc.returncode,
            stdout=(proc.stdout or "")[-4000:],
            stderr=(proc.stderr or "")[-4000:],
        )
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or "") if isinstance(e.stdout, str) else ""
        err = (e.stderr or "") if isinstance(e.stderr, str) else ""
        return CheckResult(
            name=spec.name,
            ok=False,
            exit_code=None,
            stdout=out[-4000:],
            stderr=err[-4000:],
            error=f"timeout after {spec.timeout_s}s",
        )
    except OSError as e:
        return CheckResult(name=spec.name, ok=False, error=str(e))


def _default_next_prompt(observation: Observation) -> str:
    lines: list[str] = []
    if observation.ok:
        lines.append("Previous cycle succeeded.")
    else:
        lines.append("Previous cycle needs fixes.")
    if observation.summary:
        lines.append(f"Summary: {observation.summary}")
    if observation.checks:
        for c in observation.checks:
            status = "ok" if c.ok else "FAIL"
            bit = f"Check {c.name}: {status}"
            if c.exit_code is not None:
                bit += f" exit={c.exit_code}"
            if c.error:
                bit += f" error={c.error}"
            lines.append(bit)
            if not c.ok and c.stderr.strip():
                lines.append(f"  stderr: {c.stderr.strip()[:400]}")
    execution = observation.execution
    if isinstance(execution, HarnessTurnResult):
        lines.append(f"Executor status: {execution.status}")
        if execution.error:
            lines.append(f"Executor error: {execution.error}")
        if execution.messages:
            last = execution.messages[-1].content
            lines.append(f"Last executor output:\n{last[:800]}")
    lines.append("Produce the next concrete improvement and apply it in the workspace.")
    return "\n".join(lines)


def _summarize(execution: Any, checks: Sequence[CheckResult]) -> str:
    exec_bit = "exec=ok"
    if isinstance(execution, HarnessTurnResult):
        exec_bit = f"exec={execution.status}"
        if execution.error:
            exec_bit += f"({execution.error})"
    if not checks:
        return exec_bit + "; checks=none"
    failed = [c.name for c in checks if not c.ok]
    if failed:
        return f"{exec_bit}; checks_failed={','.join(failed)}"
    return f"{exec_bit}; checks_ok={len(checks)}"


# ---------------------------------------------------------------------------
# Execute
# ---------------------------------------------------------------------------


class HarnessExecutor:
    """``Executor.execute`` → selected open-source harness ``run_turn``."""

    def __init__(self, engine_id: str | None = None):
        self.engine_id = (engine_id or os.environ.get("RSI_HARNESS") or "stub").strip().lower()
        self._harness: AgentHarness | None = None
        self._workdir: Path | None = None

    def _ensure_started(self, ctx: AgentContext) -> AgentHarness:
        if self._harness is None:
            try:
                cls = ENGINE_CLASSES[self.engine_id]
            except KeyError as e:
                known = ", ".join(sorted(ENGINE_CLASSES))
                raise ValueError(
                    f"unknown harness {self.engine_id!r}; known open-source adapters: {known}"
                ) from e
            self._harness = cls()
            self._workdir = _workspace_of(ctx)
            self._harness.start(workdir=self._workdir, config={})
        return self._harness

    def run_turn(self, ctx: AgentContext, prompt: str) -> HarnessTurnResult:
        """One harness turn after a single start. Safe for optional planners."""
        harness = self._ensure_started(ctx)
        return harness.run_turn(prompt, session_id=os.environ.get("RSI_SESSION_ID"))

    def execute(self, ctx: AgentContext, plan: Any) -> HarnessTurnResult:
        return self.run_turn(ctx, _plan_prompt(plan))

    def stop(self) -> None:
        if self._harness is not None:
            self._harness.stop()
            self._harness = None
            self._workdir = None


# ---------------------------------------------------------------------------
# Observe
# ---------------------------------------------------------------------------


class PassThroughObserver:
    """Legacy observe = the executor result itself (agent may still inject this)."""

    def test_observe(self, ctx: AgentContext, execution: Any) -> Any:
        return execution


class WorkspaceObserver:
    """Run agent-visible internal checks in the workspace; never HEVAL.

    Checks come from (in order): constructor ``checks``, else discovery via
    ``RSI_INTERNAL_CHECKS`` env or ``<workspace>/.rsi/checks.json``.
    """

    def __init__(
        self,
        checks: Sequence[CheckSpec] | None = None,
        *,
        discover: bool = True,
    ) -> None:
        self._fixed = tuple(checks) if checks is not None else None
        self._discover = discover

    def test_observe(self, ctx: AgentContext, execution: Any) -> Observation:
        workspace = _workspace_of(ctx)
        if self._fixed is not None:
            specs = self._fixed
        elif self._discover:
            specs = discover_checks(workspace)
        else:
            specs = ()
        results = tuple(run_check(spec, workspace) for spec in specs)
        ok = _execution_ok(execution) and all(c.ok for c in results)
        summary = _summarize(execution, results)
        ctx.log(
            "observe",
            summary=summary,
            n_checks=len(results),
            ok=ok,
            heval=False,
        )
        return Observation(
            execution=execution,
            checks=results,
            summary=summary,
            ok=ok,
            workspace=str(workspace),
            meta={"heval_requested": False, "check_source": "workspace"},
        )


# ---------------------------------------------------------------------------
# Reflect / Improve
# ---------------------------------------------------------------------------


class NextPlanImprover:
    """Legacy: next plan is the observation object itself."""

    def reflect_improve(self, ctx: AgentContext, observation: Any) -> Any:
        return observation


class TemplatePlanImprover:
    """Deterministic next-prompt from an Observation (no model vendor)."""

    def reflect_improve(self, ctx: AgentContext, observation: Any) -> ImprovementPlan:
        if not isinstance(observation, Observation):
            observation = Observation(
                execution=observation,
                checks=(),
                summary=_summarize(observation, ()),
                ok=_execution_ok(observation),
            )
        plan = ImprovementPlan(
            prompt=_default_next_prompt(observation),
            rationale=observation.summary,
            based_on_ok=observation.ok,
            meta={"planner": "template"},
        )
        ctx.log("improve", planner="template", based_on_ok=plan.based_on_ok)
        return plan


class StrategyPlanImprover:
    """Reflect/improve via an injectable ``PlannerStrategy`` (no nested loop)."""

    def __init__(self, strategy: PlannerStrategy) -> None:
        self.strategy = strategy

    def reflect_improve(self, ctx: AgentContext, observation: Any) -> ImprovementPlan:
        if not isinstance(observation, Observation):
            observation = Observation(
                execution=observation,
                checks=(),
                summary=_summarize(observation, ()),
                ok=_execution_ok(observation),
            )
        return self.strategy.plan(ctx, observation)


class ExecutorPlanImprover:
    """Optional: refine the next prompt with one extra harness turn.

    Reuses the *same* ``HarnessExecutor`` instance (already started by execute)
    so there is no second ``start`` and no nested ``KernelCycleImprover``.
    Falls back to the template plan if the planner turn errors.
    """

    def __init__(self, executor: HarnessExecutor) -> None:
        self.executor = executor
        self._template = TemplatePlanImprover()

    def reflect_improve(self, ctx: AgentContext, observation: Any) -> ImprovementPlan:
        draft = self._template.reflect_improve(ctx, observation)
        ask = (
            "Reply with ONLY the next execute prompt for the RSI loop.\n\n"
            f"{draft.prompt[:2000]}"
        )
        result = self.executor.run_turn(ctx, ask)
        if result.status != "ok" or not result.messages:
            return draft
        content = result.messages[-1].content.strip() or draft.prompt
        return ImprovementPlan(
            prompt=content,
            rationale=draft.rationale,
            based_on_ok=draft.based_on_ok,
            meta={"planner": "executor-turn", "fallback": "template"},
        )


# ---------------------------------------------------------------------------
# InnerLoop Improver: one kernel cycle per step
# ---------------------------------------------------------------------------


class KernelCycleImprover:
    """One ``InnerLoop.step`` = one Execute → Observe → Improve cycle.

    Defaults:
    * observe = ``WorkspaceObserver`` (workspace checks; no HEVAL)
    * improve = ``TemplatePlanImprover`` (deterministic next prompt)

    Set ``planner_via_executor=True`` to refine the next prompt with one
    extra turn on the same harness (still no nested cycle / double-start).
    """

    def __init__(
        self,
        engine_id: str | None = None,
        *,
        tester=None,
        improver=None,
        stop_on_executor_error: bool = True,
        planner_via_executor: bool = False,
        checks: Sequence[CheckSpec] | None = None,
    ) -> None:
        self.executor = HarnessExecutor(engine_id)
        if tester is None:
            tester = WorkspaceObserver(checks=checks)
        if improver is None:
            if planner_via_executor:
                improver = ExecutorPlanImprover(self.executor)
            else:
                improver = TemplatePlanImprover()
        self.kernel = ThreeBlockKernel(self.executor, tester, improver)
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
    "CHECKS_REL",
    "CheckResult",
    "CheckSpec",
    "ExecutorPlanImprover",
    "HarnessExecutor",
    "ImprovementPlan",
    "KernelCycleImprover",
    "NextPlanImprover",
    "Observation",
    "PassThroughObserver",
    "PlannerStrategy",
    "StrategyPlanImprover",
    "TemplatePlanImprover",
    "WorkspaceObserver",
    "discover_checks",
    "run_check",
]
