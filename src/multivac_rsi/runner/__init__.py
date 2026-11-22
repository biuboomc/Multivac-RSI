"""Agent runner: pluggable open-source harness adapters + iterable surfaces."""

from multivac_rsi.runner.harness import (
    AgentHarness,
    HarnessAdapterBridge,
    HarnessCapabilities,
    HarnessMessage,
    HarnessSession,
    HarnessTurnResult,
    require_open_source,
)
from multivac_rsi.runner.cycle_history import (
    CYCLES_REL,
    LAST_CYCLE_REL,
    CycleRecord,
    append_cycle,
    format_history_for_prompt,
    persist_cycle,
    read_cycles,
)
from multivac_rsi.runner.loop_exec import (
    CheckResult,
    CheckSpec,
    ConnectCliExecutor,
    EXECUTE_MODE_ENV,
    HarnessExecutor,
    ImprovementPlan,
    Observation,
    PassThroughObserver,
    WorkspaceObserver,
    build_executor,
    discover_checks,
    harness_session_env,
    resolve_execute_mode,
    run_check,
)
from multivac_rsi.runner.persist import restore_surface, snapshot_all_surfaces, snapshot_surface
from multivac_rsi.runner.workspace import HarnessSurface, ensure_all_surfaces
from multivac_rsi.runner.skills import (
    PLATFORM_COMPUTE_SKILL,
    PLATFORM_SKILLS,
    load_platform_compute_skill,
    load_platform_skill,
    seed_platform_skills,
    seed_workspace_skill_docs,
    skill_loaded,
)

# ``HARNESS_REGISTRY`` and ``KNOWN_ENGINES`` are the one registry in
# :mod:`multivac_rsi.harness_engine`, not copies of it.  ``dict(ENGINE_CLASSES)``
# snapshotted it at import time, so an engine registered after that reached
# the executor and stayed unknown to ``load_harness`` -- which is exactly what
# happened to the test double.  Resolved on use, so importing this package
# still reads no distribution metadata.
def __getattr__(name):
    from multivac_rsi.harness_engine import harness_engine_classes, harness_engine_names

    if name == "HARNESS_REGISTRY":
        return harness_engine_classes()
    if name == "KNOWN_ENGINES":
        return harness_engine_names()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def load_harness(name: str):
    """Instantiate the harness the name selects; an unknown name is refused."""
    from multivac_rsi.harness_engine import load_harness_engine

    return load_harness_engine(name)


def list_harnesses() -> list[str]:
    """Every registered harness name."""
    from multivac_rsi.harness_engine import harness_engine_names

    return list(harness_engine_names())


__all__ = [
    "AgentHarness",
    "HarnessAdapterBridge",
    "HarnessCapabilities",
    "HarnessMessage",
    "HarnessSession",
    "HarnessTurnResult",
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
    "build_executor",
    "harness_session_env",
    "resolve_execute_mode",
    "CheckSpec",
    "CheckResult",
    "Observation",
    "ImprovementPlan",
    "PassThroughObserver",
    "WorkspaceObserver",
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
