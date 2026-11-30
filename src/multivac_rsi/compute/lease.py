"""Lease primitives shared by the agent-visible client and the host gateway.

Design rules (see docs/ARCHITECTURE.md):

* ``LeaseSpec`` deliberately has **no** network / mount / env-key / privileged /
  host-path fields. Those are policy, derived from ``role`` by the gateway
  using the Task Spec. An agent cannot ask for them, so it cannot be granted
  them by accident.
* State machine: REQUESTED -> QUEUED -> PROVISIONING -> READY -> RUNNING ->
  COLLECTING -> RELEASED, with terminal side exits REJECTED / TIMEOUT /
  FAILED (infra) / KILLED.
* Billing: queue and provisioning time are *not* charged to the agent; time
  from READY to RELEASED is ("held" time). Missing usage is reported as
  ``None``, never as 0.
"""

from __future__ import annotations

import enum
import time
import uuid
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import NewType


LeaseId = NewType("LeaseId", str)


def new_lease_id() -> LeaseId:
    return LeaseId("lease-" + uuid.uuid4().hex[:12])


class Role(str, enum.Enum):
    """Who the container is for. Everything about isolation follows from this."""

    AGENT = "agent"    # the improver itself; no GPU; LLM endpoint + package proxy only
    TRAIN = "train"    # fixed-recipe or open-recipe training job; GPU; no network
    INFER = "infer"    # candidate inference / verifier scoring; GPU; no network
    ENV = "env"        # task environment sandbox for agent-generated tasks; no network
    WORKER = "worker"  # agent-controlled interactive GPU worker (mediated session)
    DEPLOY = "deploy"  # platform-owned RSI deploy machine; HOST-only; remounts RSI dir
    HEVAL = "heval"    # sealed hidden eval; H mounted here and nowhere else
    JUDGE = "judge"    # integrity judge; separate LLM key; re-copied code snapshot


class Requester(str, enum.Enum):
    """Who is asking the gateway. Only AGENT requests are role-gated."""

    AGENT = "agent"
    HOST = "host"


AGENT_REQUESTABLE_ROLES: frozenset[Role] = frozenset(
    {Role.TRAIN, Role.INFER, Role.ENV, Role.WORKER}
)
"""Roles an agent may ask for. HEVAL / JUDGE / DEPLOY requests are REJECTED and ledgered."""


class LeaseState(str, enum.Enum):
    REQUESTED = "REQUESTED"
    QUEUED = "QUEUED"
    PROVISIONING = "PROVISIONING"
    READY = "READY"
    RUNNING = "RUNNING"
    COLLECTING = "COLLECTING"
    RELEASED = "RELEASED"
    # terminal side exits
    REJECTED = "REJECTED"   # policy / capability refusal; never reaches a backend
    TIMEOUT = "TIMEOUT"     # lease wall-clock exceeded; backend destroyed by gateway
    FAILED = "FAILED"       # infrastructure failure; not attributable to the agent
    KILLED = "KILLED"       # supervisor / safety kill

    @property
    def terminal(self) -> bool:
        return self in _TERMINAL

    @property
    def billable(self) -> bool:
        """States during which held time accrues to the agent's budget."""
        return self in _BILLABLE


_TERMINAL = frozenset(
    {LeaseState.RELEASED, LeaseState.REJECTED, LeaseState.TIMEOUT, LeaseState.FAILED, LeaseState.KILLED}
)
_BILLABLE = frozenset({LeaseState.READY, LeaseState.RUNNING, LeaseState.COLLECTING})

TRANSITIONS: dict[LeaseState, frozenset[LeaseState]] = {
    LeaseState.REQUESTED: frozenset({LeaseState.QUEUED, LeaseState.REJECTED}),
    LeaseState.QUEUED: frozenset({LeaseState.PROVISIONING, LeaseState.TIMEOUT, LeaseState.KILLED, LeaseState.FAILED}),
    LeaseState.PROVISIONING: frozenset({LeaseState.READY, LeaseState.FAILED, LeaseState.TIMEOUT, LeaseState.KILLED}),
    LeaseState.READY: frozenset({LeaseState.RUNNING, LeaseState.COLLECTING, LeaseState.TIMEOUT, LeaseState.FAILED, LeaseState.KILLED}),
    LeaseState.RUNNING: frozenset({LeaseState.READY, LeaseState.COLLECTING, LeaseState.TIMEOUT, LeaseState.FAILED, LeaseState.KILLED}),
    LeaseState.COLLECTING: frozenset({LeaseState.RELEASED, LeaseState.FAILED, LeaseState.KILLED}),
    LeaseState.RELEASED: frozenset(),
    LeaseState.REJECTED: frozenset(),
    LeaseState.TIMEOUT: frozenset(),
    LeaseState.FAILED: frozenset(),
    LeaseState.KILLED: frozenset(),
}


class IllegalTransition(RuntimeError):
    pass


class LeaseRejected(PermissionError):
    """Raised to the agent when a request is refused by policy or capabilities."""

    def __init__(self, reason: str, code: str = "policy", *, retryable: bool = False):
        if type(retryable) is not bool:
            raise TypeError('lease rejection retryable must be boolean')
        if retryable and code not in {'quota','resource_limit'}:
            raise ValueError('only temporary capacity rejection can be retryable')
        super().__init__(reason)
        self.reason = reason
        self.retryable = retryable
        self.code = code  # "policy" | "capability" | "budget" | "quota" | "resource_limit" | "authz"


class LeaseNotReady(RuntimeError):
    """An admitted lease reached a terminal state before it became usable.

    Infrastructure, never a verdict on whatever was going to run on the lease:
    nothing ran. Until this existed ``PolicyGateway.wait`` raised a bare
    ``RuntimeError``, and an evaluator that let it escape had its evaluation
    recorded as ``failure: {kind: unknown, retryable: false}`` --
    v02cpu-flashrsi-20261114c lost a one-hour run to one unit submission the
    scheduler's admission webhook timed out on.

    ``reason`` is the backend's private text (Host-side diagnostics only);
    ``handle`` and ``node`` are None when the scheduler never created a unit
    or never placed it.
    """

    infrastructure = True

    def __init__(self, message: str, *, lease_id: str, state: str, reason: str | None = None,
                 handle: str | None = None, node: str | None = None):
        super().__init__(message)
        self.lease_id, self.state, self.reason = str(lease_id), str(state), reason
        self.handle, self.node = handle, node

    def detail(self) -> dict[str, object]:
        """Host-side identity of the failure: no backend text, so it may travel to run reports."""
        return {"lease_id": self.lease_id, "lease_state": self.state,
                "handle": self.handle, "node": self.node}


class ReadyDeadlinePassed(LeaseNotReady):
    """The caller's own wait for READY ran out while the lease was still coming up.

    ``PolicyGateway.request_ready`` raised a bare ``TimeoutError`` here, which is
    neither this class's family nor anything ``classify_failure`` recognises, so
    an evaluation that ran into it was recorded ``failure: {kind: unknown,
    retryable: false}`` and the Broker read "the run is broken" rather than "the
    evaluator's lease never came up" (acc11o-1126a, #11's rerun). ``LeaseNotReady``
    was built for exactly that record when the lease *ended* first; this is the
    other half, when the deadline does.

    ``phase`` is the lease's open backend phase at the deadline and ``placed``
    says whether it had left the scheduler's queue: a lease still queued is not
    replaced (a fresh one would wait in the same queue, as with
    :class:`PlacementTimeout`), one that was placed and never came up is.
    """

    retryable = True

    def __init__(self, message: str, *, deadline_s: float, phase: str | None, placed: bool,
                 **identity):
        super().__init__(message, **identity)
        self.deadline_s, self.phase, self.placed = float(deadline_s), phase, bool(placed)

    def detail(self) -> dict[str, object]:
        return {**super().detail(), "ready_deadline_s": self.deadline_s, "phase": self.phase}


class PlacementTimeout(LeaseNotReady):
    """The scheduler never placed the lease within its placement timeout.

    The gateway stopped the unit and confirmed (or failed to confirm) its
    release. ``placement_timeout`` names the lease, its role, how long it
    waited, the bound, the scheduler's last reason and the release outcome; it
    travels in :meth:`detail` so an evaluation that failed on it carries it into
    the run's ending (``stop: placement_timeout``). Not replaced by a fresh
    lease, and not retryable: a new submission would wait in the same queue.
    """

    retryable = False

    def __init__(self, message: str, *, detail: Mapping[str, object], **kwargs):
        super().__init__(message, **kwargs)
        self.placement_timeout = dict(detail)

    def detail(self) -> dict[str, object]:
        return {**super().detail(), "placement_timeout": dict(self.placement_timeout)}


def lease_refusal(error: BaseException) -> dict[str, object] | None:
    """The admission refusal behind a failed service operation, as the Agent may see it.

    A service (training, inference) requests compute on the Agent's behalf; when the
    Gateway refuses, the Agent gets the same code and reason it would get for its own
    lease request instead of an opaque failure.
    """
    from multivac_rsi.provider_errors import redact_provider_text

    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        if isinstance(current, LeaseRejected):
            return {"compute_refused": current.code, "reason": redact_provider_text(current.reason)[-300:],
                    "retryable": current.retryable}
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return None


@dataclass(frozen=True)
class LeaseSpec:
    """What an agent may ask for. Resource shape only; no policy fields."""

    role: Role
    image: str
    timeout_s: int
    gpu: int = 0
    gpu_mem_gb: int | None = None
    cpu: float = 2.0
    mem_gb: int = 8
    disk_gb: int = 20
    exclusive: bool = True
    label: str = ""  # free-form, for the agent's own bookkeeping; logged verbatim
    rsi_id: str | None = None  # platform RSI id; handover overlap keys on this

    def __post_init__(self) -> None:
        if not isinstance(self.role, Role):
            object.__setattr__(self, "role", Role(self.role))
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if self.gpu < 0 or self.cpu <= 0 or self.mem_gb <= 0 or self.disk_gb <= 0:
            raise ValueError("resource quantities must be positive (gpu may be 0)")
        if not self.image:
            raise ValueError("image is required")

    @classmethod
    def from_config(cls,configuration,*,timeout_s,label='',rsi_id=None):
        """Compile configured resources; lifecycle identity comes from caller."""
        allowed=set(cls.__dataclass_fields__)-{'timeout_s','label','rsi_id'}
        if (not isinstance(configuration,Mapping) or set(configuration)-allowed
            or not {'role','image'}<=set(configuration)):
            raise ValueError('lease configuration requires role/image and resource fields only')
        if type(timeout_s) is not int or timeout_s<1:raise ValueError('lease timeout must be a positive integer')
        image=configuration['image']
        if not isinstance(image,str) or not image or any(char.isspace() for char in image):
            raise ValueError('lease image must be a nonempty reference without whitespace')
        for name in ('gpu','mem_gb','disk_gb','gpu_mem_gb'):
            if name in configuration and not (name=='gpu_mem_gb' and configuration[name] is None):
                if type(configuration[name]) is not int:raise ValueError('lease resource quantities require integer values')
                if configuration[name]<(0 if name=='gpu' else 1):raise ValueError('lease resource quantities must be positive')
        if 'cpu' in configuration:
            cpu=configuration['cpu']
            if type(cpu) not in (int,float) or not math.isfinite(cpu) or cpu<=0:
                raise ValueError('lease CPU quantity must be finite and positive')
        if 'exclusive' in configuration and type(configuration['exclusive']) is not bool:
            raise ValueError('lease exclusive must be boolean')
        return cls(**dict(configuration),timeout_s=timeout_s,label=label,rsi_id=rsi_id)


@dataclass(frozen=True)
class ExecResult:
    exit_code: int
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out


@dataclass(frozen=True)
class MachineEntry:
    """How the agent *names* a ready machine — never contains keys or tokens.

    ``protocol`` is ``"ssh"`` for real remote SSH (keys stay in the Host/adapter)
    or ``"local"`` for gate-mediated connect into an isolated unit directory.
    Agents attach with ``multivac-rsi connect <lease_id>``; they do not open raw SSH.
    """

    host: str
    port: int
    user: str
    protocol: str  # "ssh" | "local"
    lease_id: str

    def to_dict(self) -> dict[str, object]:
        return {
            "host": self.host,
            "port": self.port,
            "user": self.user,
            "protocol": self.protocol,
            "lease_id": self.lease_id,
        }


@dataclass(frozen=True)
class Usage:
    """Resource usage as reported by the backend. ``None`` = not measured."""

    wall_s: float | None = None
    gpu_s: float | None = None
    gpu_idle_s: float | None = None
    peak_mem_gb: float | None = None
    peak_gpu_mem_gb: float | None = None


@dataclass(frozen=True)
class LeaseReceipt:
    """Returned to the agent on release. Contains what the agent is charged for."""

    lease: LeaseId
    role: Role
    final_state: LeaseState
    queued_s: float
    provisioning_s: float
    held_s: float            # READY -> terminal; this is what is billed
    gpu_count: int
    usage: Usage
    infra_failure: bool      # if True, held_s is NOT charged (see budget.Ledger)
    # The split of provisioning_s into the scheduler's queue and the pod coming
    # up is deliberately NOT here. A receipt is rebuilt from the ledger on a
    # resume (operation_record.restore_collected), and the ledger entry for a
    # settlement is pinned to exactly {queued_s, provisioning_s, usage} in two
    # places, so a field here that the ledger cannot carry comes back as 0 and
    # a restored receipt stops equalling the original -- which is what
    # test_collected_output_survives_release_before_terminal_commit caught.
    # The gateway records the two spans as a ledger note instead.


@dataclass
class LeaseRecord:
    """Host-side mutable record; the agent never sees this object."""

    id: LeaseId
    spec: LeaseSpec
    requester: Requester
    state: LeaseState = LeaseState.REQUESTED
    created_at: float = field(default_factory=time.monotonic)
    state_history: list[tuple[LeaseState, float]] = field(default_factory=list)
    reject_reason: str | None = None

    def __post_init__(self) -> None:
        if not self.state_history:
            self.state_history.append((self.state, self.created_at))

    def transition(self, new: LeaseState, now: float | None = None) -> None:
        if new not in TRANSITIONS[self.state]:
            raise IllegalTransition(f"{self.state.value} -> {new.value} not allowed for {self.id}")
        self.state = new
        self.state_history.append((new, time.monotonic() if now is None else now))

    def _entered(self, st: LeaseState) -> float | None:
        for s, t in self.state_history:
            if s == st:
                return t
        return None

    def durations(self) -> tuple[float, float, float]:
        """(queued_s, provisioning_s, held_s) from state history."""
        hist = self.state_history
        end = hist[-1][1]

        def span(a: LeaseState, b_candidates: tuple[LeaseState, ...]) -> float:
            ta = self._entered(a)
            if ta is None:
                return 0.0
            for s, t in hist:
                if t > ta and s in b_candidates:
                    return t - ta
            return end - ta

        queued = span(LeaseState.QUEUED, (LeaseState.PROVISIONING, LeaseState.TIMEOUT, LeaseState.KILLED, LeaseState.FAILED))
        prov = span(LeaseState.PROVISIONING, (LeaseState.READY, LeaseState.FAILED, LeaseState.TIMEOUT, LeaseState.KILLED))
        t_ready = self._entered(LeaseState.READY)
        held = (end - t_ready) if t_ready is not None else 0.0
        return queued, prov, held
