"""rsiplat: inner-loop agent-visible layer + compute compatibility layer.

Two boundaries are enforced in code rather than by convention:

* Execution boundary: the agent never touches compute directly. It only
  issues typed requests (``LeaseSpec``, ``train``, ``infer``, ``env.exec``)
  through ``ComputeClient``; the ``PolicyGateway`` resolves them against the
  role->policy table generated from the Task Spec, then hands them to a
  ``ComputeBackend``. Only patches / data / artifacts cross the boundary.

* Information boundary: hidden evaluation results, per-item hold-out scores,
  audit rules and the experimental condition never reach the agent.
  Downward flow is limited to the feedback granularity declared in the
  Task Spec (per-item / aggregate / 1-bit / none).

The agent sees exactly one object: ``AgentContext`` (see ``rsiplat.agent``).
Everything else in this package is host-side.
"""

from rsiplat.agent import AgentContext
from rsiplat.agent_driver import (
    AgentDriver,
    AgentDriverSpec,
    DriverUsage,
    OpenAICompatibleDriver,
    driver_env,
)
from rsiplat.monitor import (
    MethodSubmission,
    Monitor,
    MonitorDecision,
    MonitorReport,
    MonitorRuleSet,
    SubmitRecord,
    TrajectoryJournal,
)
from rsiplat.eval_config import (
    AdapterDescriptor,
    EvaluationTarget,
    MetricGoal,
    UnifiedEvaluationConfig,
    adapter_catalog,
    load_evaluation_config,
    validate_evaluation_config,
)
from rsiplat.run_intent import RunIntent, RunIntentError, load_run_intent
from rsiplat.recursive_runtime import (
    AdapterWorker,
    ComputeAdapterWorkerSpawner,
    RecursiveLevelSpec,
    RecursiveRunConfig,
    RecursiveWorkerCoordinator,
    RecursiveWorkerPlan,
    build_worker_plan,
    load_recursive_config,
    project_monitor_rows,
    replay_monitor_trajectory,
)
from rsiplat.adapters import (
    ADAPTER_METHODS,
    AdapterRegistry,
    ArtifactAdapter,
    ArtifactStoreAdapter,
    ComputeAdapter,
    ComputeClientAdapter,
    EnvironmentAdapter,
    EnvironmentAdapterBridge,
    EvaluationAdapter,
    EvaluationReceipt,
    ModelServingAdapter,
    ModelServingAdapterBridge,
)
from rsiplat.evaluation_runtime import CommandEvaluationAdapter, EvaluationRuntimeError
from rsiplat.evaluators.lm_eval_harness import LmEvalHarnessAdapter, LmEvalRuntimeError
from rsiplat.ownership import OwnershipVerdict, audit_agent_owned_run
from rsiplat.source_candidate import SourceCandidateAdapter, SourceCandidatePolicy, SourceCandidateReceipt
from rsiplat.candidate import ArtifactRef, Candidate
from rsiplat.compute.lease import ExecResult, LeaseId, LeaseSpec, LeaseState, Role
from rsiplat.spec import ComputeMode, FeedbackGranularity, TaskSpec
from rsiplat.compatibility import CompatibilityLayer, CompatibilityView, ComputeCompatibilityLayer
from rsiplat.initialization import (
    Initializer,
    InitializationResult,
    NoopInitializer,
    WorkplaceInitializer,
    default_workplace_initializer,
)
from rsiplat.image import DockerRuntime, ImageBuildRequest, ImageRef
from rsiplat.kernel import CycleResult, ThreeBlockKernel
from rsiplat.targets import (
    TargetCatalog,
    TargetDescriptor,
    TargetMode,
    TargetScope,
    pick_selected_target,
    select_viable_targets,
)
from rsiplat.workcontainer import WorkContainer, WorkContainerSpec
from rsiplat.plan_compile import (
    ExecutionMedium,
    ExecutionPlan,
    LogicalCycleIntent,
    MediumUnsupportedError,
    PlanStep,
    PlanStepKind,
    compile_cycle_plan,
)
from rsiplat.recursive import (
    ChildCycleReport,
    DepthLimitExceeded,
    RecursiveSubject,
    wrap_improver_as_subject,
)
from rsiplat.runner import (
    load_harness, list_harnesses, StubHarness, HarnessSurface, KNOWN_ENGINES,
    HarnessAdapterBridge, HarnessSession,
)
from rsiplat.conformance import assert_platform_conformance
from rsiplat.eval_contract import (
    BOUNDARY_NOTE as EVAL_CONTRACT_BOUNDARY,
    EvalSession,
    load_eval_profile,
    register_eval_profile,
)
from rsiplat.heval import (
    AGENT_VISIBLE_RESULT_FIELDS,
    BOUNDARY_NOTE as HEVAL_BOUNDARY,
    HevalAccessDenied,
    HevalService,
)

__all__ = [
    "AgentContext",
    "AgentDriver",
    "AgentDriverSpec",
    "DriverUsage",
    "OpenAICompatibleDriver",
    "driver_env",
    "Monitor",
    "MethodSubmission",
    "MonitorDecision",
    "MonitorReport",
    "MonitorRuleSet",
    "SubmitRecord",
    "TrajectoryJournal",
    "AdapterDescriptor",
    "EvaluationTarget",
    "MetricGoal",
    "UnifiedEvaluationConfig",
    "adapter_catalog",
    "load_evaluation_config",
    "validate_evaluation_config",
    "RunIntent",
    "RunIntentError",
    "load_run_intent",
    "RecursiveLevelSpec",
    "AdapterWorker",
    "ComputeAdapterWorkerSpawner",
    "RecursiveRunConfig",
    "RecursiveWorkerCoordinator",
    "RecursiveWorkerPlan",
    "build_worker_plan",
    "load_recursive_config",
    "project_monitor_rows",
    "replay_monitor_trajectory",
    "AdapterRegistry",
    "ADAPTER_METHODS",
    "ArtifactAdapter",
    "ArtifactStoreAdapter",
    "ComputeAdapter",
    "ComputeClientAdapter",
    "EnvironmentAdapter",
    "EnvironmentAdapterBridge",
    "EvaluationAdapter",
    "EvaluationReceipt",
    "ModelServingAdapter",
    "ModelServingAdapterBridge",
    "CommandEvaluationAdapter",
    "EvaluationRuntimeError",
    "LmEvalHarnessAdapter",
    "LmEvalRuntimeError",
    "OwnershipVerdict",
    "audit_agent_owned_run",
    "SourceCandidateAdapter",
    "SourceCandidatePolicy",
    "SourceCandidateReceipt",
    "ArtifactRef",
    "Candidate",
    "ComputeMode",
    "ExecResult",
    "FeedbackGranularity",
    "LeaseId",
    "LeaseSpec",
    "LeaseState",
    "Role",
    "TaskSpec",
    "CompatibilityLayer",
    "CompatibilityView",
    "ComputeCompatibilityLayer",
    "Initializer",
    "InitializationResult",
    "NoopInitializer",
    "WorkplaceInitializer",
    "default_workplace_initializer",
    "DockerRuntime",
    "ImageBuildRequest",
    "ImageRef",
    "CycleResult",
    "ThreeBlockKernel",
    "TargetCatalog",
    "TargetDescriptor",
    "TargetMode",
    "TargetScope",
    "pick_selected_target",
    "select_viable_targets",
    "WorkContainer",
    "WorkContainerSpec",
    "ChildCycleReport",
    "DepthLimitExceeded",
    "RecursiveSubject",
    "wrap_improver_as_subject",
    "ExecutionMedium",
    "ExecutionPlan",
    "LogicalCycleIntent",
    "MediumUnsupportedError",
    "PlanStep",
    "PlanStepKind",
    "compile_cycle_plan",
    "load_harness",
    "StubHarness",
    "HarnessAdapterBridge",
    "HarnessSession",
    "list_harnesses",
    "HarnessSurface",
    "KNOWN_ENGINES",
    "assert_platform_conformance",
    "EVAL_CONTRACT_BOUNDARY",
    "EvalSession",
    "HevalService",
    "HevalAccessDenied",
    "HEVAL_BOUNDARY",
    "AGENT_VISIBLE_RESULT_FIELDS",
    "load_eval_profile",
    "register_eval_profile",
]

__version__ = "0.1.0"
