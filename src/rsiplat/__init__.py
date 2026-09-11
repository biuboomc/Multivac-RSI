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
from rsiplat.candidate import ArtifactRef, Candidate
from rsiplat.compute.lease import ExecResult, LeaseId, LeaseSpec, LeaseState, Role
from rsiplat.spec import ComputeMode, FeedbackGranularity, TaskSpec

__all__ = [
    "AgentContext",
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
]

__version__ = "0.1.0"
