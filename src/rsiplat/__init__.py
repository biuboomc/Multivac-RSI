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

The product is **Multivac** and this development release is **AC001**; the
Python package is and stays ``rsiplat``. See :data:`PRODUCT_NAME` and
:data:`RELEASE_NAME`.
"""

#: The product's name. The import name, the distribution name, the
#: ``src/rsiplat/`` directory and the prefix of the ten entry-point groups all
#: stay ``rsiplat``; renaming the package is a separate pass and is not this
#: release.
PRODUCT_NAME = "Multivac"

#: This development release. Releases are numbered AC001, AC002, ... (the ACs
#: are Multivac's successors in Asimov). This is **not** a PEP 440 version and
#: nothing resolves a dependency against it: the distribution version a wheel
#: reports is ``version`` in ``pyproject.toml``, which stays PEP 440.
RELEASE_NAME = "AC001"

# These two are declared above the imports on purpose: importing rsiplat pulls
# in the whole host-side package, and a caller that only wants to print the
# product's name should not depend on that having succeeded.

# A source tree may carry plugin distributions as source (``plugins/<dist>/``),
# and a snapshot's plugins have to be the snapshot's commit's plugins. This only
# extends ``sys.path``; no plugin is imported or named (rsiplat.plugin_trees).
from rsiplat.plugin_trees import activate as _activate_plugin_trees  # noqa: E402

_activate_plugin_trees()

from rsiplat.agent import AgentContext  # noqa: E402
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
    "PRODUCT_NAME",
    "RELEASE_NAME",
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
