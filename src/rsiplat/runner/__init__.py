"""Agent runner: pluggable open-source harness adapters + iterable surfaces."""

from rsiplat.runner.engines import ENGINE_CLASSES, KNOWN_ENGINES
from rsiplat.runner.harness import (
    AgentHarness,
    HarnessAdapterBridge,
    HarnessCapabilities,
    HarnessMessage,
    HarnessSession,
    HarnessTurnResult,
    require_open_source,
)
from rsiplat.runner.cycle_history import (
    CYCLES_REL,
    LAST_CYCLE_REL,
    CycleRecord,
    append_cycle,
    format_history_for_prompt,
    persist_cycle,
    read_cycles,
)
from rsiplat.runner.loop_exec import (
    CheckResult,
    CheckSpec,
    ConnectCliExecutor,
    EXECUTE_MODE_ENV,
    ExecutorPlanImprover,
    HarnessExecutor,
    ImprovementPlan,
    KeepGoalImprover,
    KernelCycleImprover,
    NextPlanImprover,
    Observation,
    PassThroughObserver,
    StrategyPlanImprover,
    WorkspaceObserver,
    build_executor,
    discover_checks,
    harness_session_env,
    resolve_execute_mode,
    run_check,
)
from rsiplat.runner.persist import restore_surface, snapshot_all_surfaces, snapshot_surface
from rsiplat.runner.stub import StubHarness
from rsiplat.runner.workspace import HarnessSurface, ensure_all_surfaces
from rsiplat.runner.skills import (
    PLATFORM_COMPUTE_SKILL,
    PLATFORM_SKILLS,
    load_platform_compute_skill,
    load_platform_skill,
    seed_platform_skills,
    seed_workspace_skill_docs,
    skill_loaded,
)

HARNESS_REGISTRY = dict(ENGINE_CLASSES)


def load_harness(name: str):
    key = (name or "stub").strip().lower()
    try:
        cls = HARNESS_REGISTRY[key]
    except KeyError as e:
        known = ", ".join(sorted(HARNESS_REGISTRY))
        raise ValueError(f"unknown harness {name!r}; known open-source adapters: {known}") from e
    return cls()


def list_harnesses() -> list[str]:
    return sorted(HARNESS_REGISTRY)


__all__ = [
    "AgentHarness",
    "HarnessAdapterBridge",
    "HarnessCapabilities",
    "HarnessMessage",
    "HarnessSession",
    "HarnessTurnResult",
    "StubHarness",
    "HarnessSurface",
    "HARNESS_REGISTRY",
    "KNOWN_ENGINES",
    "load_harness",
    "list_harnesses",
    "ensure_all_surfaces",
    "PLATFORM_COMPUTE_SKILL",
    "PLATFORM_SKILLS",
    "load_platform_compute_skill",
    "load_platform_skill",
    "seed_platform_skills",
    "seed_workspace_skill_docs",
    "skill_loaded",
    "snapshot_surface",
    "restore_surface",
    "snapshot_all_surfaces",
    "require_open_source",
    "ConnectCliExecutor",
    "EXECUTE_MODE_ENV",
    "HarnessExecutor",
    "KeepGoalImprover",
    "KernelCycleImprover",
    "build_executor",
    "harness_session_env",
    "resolve_execute_mode",
    "CheckSpec",
    "CheckResult",
    "Observation",
    "ImprovementPlan",
    "PassThroughObserver",
    "WorkspaceObserver",
    "NextPlanImprover",
    "StrategyPlanImprover",
    "ExecutorPlanImprover",
    "discover_checks",
    "run_check",
    "CYCLES_REL",
    "LAST_CYCLE_REL",
    "CycleRecord",
    "append_cycle",
    "format_history_for_prompt",
    "persist_cycle",
    "read_cycles",
]
