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
from rsiplat.improvement_object import (
    ObjectDeclaration,
    ObjectKind,
    ObjectPart,
    ObjectVersion,
    PartRole,
    VersionLedger,
    VersionManifest,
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
from rsiplat.runner import (
    load_harness, list_harnesses, HarnessSurface,
    HarnessAdapterBridge, HarnessSession,
)


# ``KNOWN_ENGINES`` is the harness registry's own list of names, resolved when
# it is read: importing rsiplat reads no distribution metadata, as before.
def __getattr__(name):
    if name == "KNOWN_ENGINES":
        from rsiplat.harness_engine import harness_engine_names

        return harness_engine_names()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
from rsiplat.conformance import assert_platform_conformance
from rsiplat.eval_contract import (
    BOUNDARY_NOTE as EVAL_CONTRACT_BOUNDARY,
    load_eval_profile,
    register_eval_profile,
)
from rsiplat.heval import (
    AGENT_VISIBLE_RESULT_FIELDS,
    BOUNDARY_NOTE as HEVAL_BOUNDARY,
    HevalAccessDenied,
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
    "ObjectDeclaration",
    "ObjectKind",
    "ObjectPart",
    "ObjectVersion",
    "PartRole",
    "VersionLedger",
    "VersionManifest",
    "RunIntent",
    "RunIntentError",
    "load_run_intent",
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
    "ExecutionMedium",
    "ExecutionPlan",
    "LogicalCycleIntent",
    "MediumUnsupportedError",
    "PlanStep",
    "PlanStepKind",
    "compile_cycle_plan",
    "load_harness",
    "HarnessAdapterBridge",
    "HarnessSession",
    "list_harnesses",
    "HarnessSurface",
    "KNOWN_ENGINES",
    "assert_platform_conformance",
    "EVAL_CONTRACT_BOUNDARY",
    "HevalAccessDenied",
    "HEVAL_BOUNDARY",
    "AGENT_VISIBLE_RESULT_FIELDS",
    "load_eval_profile",
    "register_eval_profile",
]

__version__ = "0.1.0"
