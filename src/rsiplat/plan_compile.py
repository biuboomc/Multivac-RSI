"""Compile a logical RSI cycle into an ordered physical execution plan.

Phase 6 separates *what* the three blocks mean from *where* they run.
``compile_cycle_plan`` takes a logical intent (open work → execute → observe →
reflect → persist) plus the ``ComputeBackend`` instances (or their
``Capabilities``) that are actually available, and returns an
``ExecutionPlan`` of concrete steps bound to one backend id.

Honesty rules
-------------
* Adapters must advertise real capabilities; stubs that only declare
  ``Capabilities`` but cannot provision/exec must return
  ``supports("lifecycle") is False``.
* If the caller requests a medium the available backends cannot honour,
  raise ``MediumUnsupportedError`` — never silently swap Docker → local
  (or rjob → local) unless ``allow_fallback=True`` is opted in.
* Cross-medium handoffs are adapter-defined message / artifact references
  on the step; same-medium consecutive steps may be marked fused.

This module does **not** rewrite the kernel.  Use the plan to choose a
backend / image, then run the existing ``InnerLoop`` +
``KernelCycleImprover`` / ``WorkContainer`` path.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

from rsiplat.compute.backend import Capabilities, ComputeBackend, NetworkMode, Policy, ResolvedLease
from rsiplat.compute.lease import LeaseSpec, Requester, Role, new_lease_id


class ExecutionMedium(str, enum.Enum):
    """Physical medium families the compiler understands.

    Values align with ``Capabilities.name`` where a backend exists; ``HUMAN``
    is a control-plane pause, not a ``ComputeBackend``.
    """

    LOCAL = "local-process"
    DOCKER = "docker-sibling"
    SLURM = "apptainer-slurm"
    RJOB = "rjob-rlaunch"
    K8S = "k8s"
    HARBOR = "harbor-cloud"
    TRAINING_API = "training-api"
    MOCK_RJOB = "mock-rjob"
    MOCK_SANDBOX = "mock-sandbox"
    HUMAN = "human"
    HOST = "host"  # agent-visible workplace FS (persist), not a lease backend


# Short aliases callers may pass as preferred_medium.
_MEDIUM_ALIASES: dict[str, str] = {
    "local": ExecutionMedium.LOCAL.value,
    "local-process": ExecutionMedium.LOCAL.value,
    "docker": ExecutionMedium.DOCKER.value,
    "docker-sibling": ExecutionMedium.DOCKER.value,
    "slurm": ExecutionMedium.SLURM.value,
    "apptainer-slurm": ExecutionMedium.SLURM.value,
    "rjob": ExecutionMedium.RJOB.value,
    "rjob-rlaunch": ExecutionMedium.RJOB.value,
    "k8s": ExecutionMedium.K8S.value,
    "kubernetes": ExecutionMedium.K8S.value,
    "harbor": ExecutionMedium.HARBOR.value,
    "harbor-cloud": ExecutionMedium.HARBOR.value,
    "training-api": ExecutionMedium.TRAINING_API.value,
    "mock-rjob": ExecutionMedium.MOCK_RJOB.value,
    "mock-sandbox": ExecutionMedium.MOCK_SANDBOX.value,
    "human": ExecutionMedium.HUMAN.value,
    "host": ExecutionMedium.HOST.value,
}


class PlanStepKind(str, enum.Enum):
    OPEN_WORK = "open_work"
    EXECUTE_HARNESS = "execute_harness"
    OBSERVE_CHECKS = "observe_checks"
    REFLECT_IMPROVE = "reflect_improve"
    PERSIST_CYCLE = "persist_cycle"
    HUMAN_CONFIRM = "human_confirm"
    TRANSFER = "transfer"  # cross-medium artifact / message handoff


class MediumUnsupportedError(Exception):
    """Typed refusal when a requested execution medium cannot be satisfied.

    Callers must handle this explicitly.  The compiler never silently
    downgrades to another medium unless ``allow_fallback`` was set.
    """

    def __init__(
        self,
        requested: str,
        reason: str,
        *,
        available: Sequence[str] = (),
        details: Sequence[str] = (),
    ):
        self.requested = requested
        self.reason = reason
        self.available = tuple(available)
        self.details = tuple(details)
        avail = f"; available={list(self.available)}" if self.available else ""
        extra = f" ({'; '.join(self.details)})" if self.details else ""
        super().__init__(f"medium {requested!r} unsupported: {reason}{extra}{avail}")


@dataclass(frozen=True)
class LogicalCycleIntent:
    """Logical three-block cycle request plus medium / resource prefs.

    Parameters
    ----------
    preferred_medium:
        Backend family name or short alias (``local``, ``docker``, ``rjob``,
        …).  When set, that medium must be available and operational unless
        ``allow_fallback`` is passed to ``compile_cycle_plan``.
    network / image / gpu:
        Soft requirements checked against ``Capabilities`` (and a synthetic
        lease) so unsupported isolation or GPU needs refuse clearly.
    fuse_same_medium:
        When True, consecutive non-transfer steps that share a medium are
        marked ``fused_with_previous`` (adapters may coalesce them).
    """

    include_open_work: bool = True
    include_execute: bool = True
    include_observe: bool = True
    include_improve: bool = True
    include_persist: bool = True
    preferred_medium: str | None = None
    network: NetworkMode | None = None
    image: str | None = None
    gpu: int = 0
    human_confirm: bool = False
    fuse_same_medium: bool = True
    # Optional observe medium override → forces a transfer when different.
    observe_medium: str | None = None


@dataclass(frozen=True)
class PlanStep:
    """One physical step in an ``ExecutionPlan``."""

    kind: PlanStepKind
    medium: str
    backend_id: str | None = None
    artifact_ref: str | None = None
    fused_with_previous: bool = False
    detail: str = ""
    meta: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class ExecutionPlan:
    """Ordered physical steps bound to a chosen compute backend (if any)."""

    steps: tuple[PlanStep, ...]
    backend_id: str | None
    medium: str
    intent: LogicalCycleIntent
    notes: str = ""

    def kinds(self) -> list[str]:
        return [s.kind.value for s in self.steps]


def normalize_medium(name: str) -> str:
    """Map aliases (``docker``, ``rjob``, …) onto canonical ``Capabilities.name``."""
    key = name.strip().lower()
    if key not in _MEDIUM_ALIASES:
        raise MediumUnsupportedError(name, "unknown medium alias")
    return _MEDIUM_ALIASES[key]


def backend_supports(backend: object, feature: str) -> bool:
    """Honest capability probe.

    Prefers an adapter's ``supports(feature)`` method.  Backends without that
    method are treated as operational for ``lifecycle`` only if they are not
    known stub classes (conservative: require the method for stubs).
    """
    probe = getattr(backend, "supports", None)
    if callable(probe):
        return bool(probe(feature))
    # Capabilities-only objects: no lifecycle.
    if isinstance(backend, Capabilities):
        return feature == "capabilities"
    # Unknown real-looking adapters without supports(): assume lifecycle ok.
    return feature in ("lifecycle", "capabilities")


def _caps_of(item: ComputeBackend | Capabilities) -> Capabilities:
    if isinstance(item, Capabilities):
        return item
    return item.capabilities()


def _index_backends(
    backends: Sequence[ComputeBackend | Capabilities],
) -> dict[str, tuple[ComputeBackend | Capabilities, Capabilities]]:
    out: dict[str, tuple[ComputeBackend | Capabilities, Capabilities]] = {}
    for b in backends:
        caps = _caps_of(b)
        out[caps.name] = (b, caps)
    return out


def _lease_reasons(caps: Capabilities, intent: LogicalCycleIntent) -> list[str]:
    """Reuse Capabilities.unsupported against a synthetic WORKER lease."""
    network = intent.network
    if network is None:
        # Pick the strictest mode the backend offers so we only fail on GPU/etc.
        if not caps.network_modes:
            return ["backend advertises no network modes"]
        network = max(caps.network_modes, key=lambda m: _STRICTNESS.get(m, 0))
    elif network not in caps.network_modes:
        return [
            f"needs network={network.value}, backend offers "
            f"{sorted(m.value for m in caps.network_modes)}"
        ]
    # Intent has no exclusive flag — do not invent exclusive=True (would
    # wrongly refuse honest exclusive=False backends like mock-sandbox).
    spec = LeaseSpec(
        role=Role.WORKER,
        image=intent.image or "rsiplat-agent-runner:dev",
        timeout_s=60,
        gpu=intent.gpu,
        exclusive=False,
    )
    resolved = ResolvedLease(
        id=new_lease_id(),
        spec=spec,
        policy=Policy(network=network),
        requester=Requester.HOST,
        task_id="plan-compile",
        run_id="plan-compile",
    )
    return caps.unsupported(resolved)


_STRICTNESS = {NetworkMode.OPEN: 0, NetworkMode.WHITELIST: 1, NetworkMode.NONE: 2}


def _pick_backend(
    intent: LogicalCycleIntent,
    indexed: Mapping[str, tuple[ComputeBackend | Capabilities, Capabilities]],
    *,
    allow_fallback: bool,
) -> tuple[str, Capabilities, ComputeBackend | Capabilities]:
    available_names = sorted(indexed)
    preferred = intent.preferred_medium

    def resolve_canonical(name: str) -> str:
        if name in indexed:
            return name
        if name in _MEDIUM_ALIASES:
            return _MEDIUM_ALIASES[name]
        # Accept raw ExecutionMedium values even if not aliased twice.
        values = {m.value for m in ExecutionMedium}
        if name in values:
            return name
        raise MediumUnsupportedError(name, "unknown medium alias", available=available_names)

    def try_name(name: str) -> tuple[str, Capabilities, ComputeBackend | Capabilities] | None:
        canonical = resolve_canonical(name)
        if canonical == ExecutionMedium.HUMAN.value:
            raise MediumUnsupportedError(
                name,
                "human confirm is a plan step, not a compute backend",
                available=available_names,
            )
        if canonical == ExecutionMedium.HOST.value:
            raise MediumUnsupportedError(
                name,
                "host medium is for persist/transfer only, not cycle compute",
                available=available_names,
            )
        hit = indexed.get(canonical)
        if hit is None:
            return None
        obj, caps = hit
        if not backend_supports(obj, "lifecycle"):
            raise MediumUnsupportedError(
                canonical,
                "backend declares capabilities but does not support lifecycle "
                "(stub / not implemented)",
                available=available_names,
                details=[caps.notes] if caps.notes else (),
            )
        reasons = _lease_reasons(caps, intent)
        if reasons:
            raise MediumUnsupportedError(
                canonical,
                "backend cannot honour intent requirements",
                available=available_names,
                details=reasons,
            )
        return canonical, caps, obj

    if preferred is not None:
        chosen = None
        try:
            chosen = try_name(preferred)
        except MediumUnsupportedError:
            if not allow_fallback:
                raise
            chosen = None
        if chosen is not None:
            return chosen
        if not allow_fallback:
            canonical = resolve_canonical(preferred)
            raise MediumUnsupportedError(
                canonical,
                "requested medium not among available backends",
                available=available_names,
            )
        # fall through to scan when allow_fallback=True

    # No preference, or fallback after missing preferred.
    refusals: list[str] = []
    for name in available_names:
        try:
            chosen = try_name(name)
        except MediumUnsupportedError as exc:
            refusals.append(f"{name}: {exc.reason}")
            continue
        if chosen is not None:
            return chosen
    detail = refusals or ["no backends supplied"]
    raise MediumUnsupportedError(
        preferred or "(any)",
        "no operational backend satisfies the intent",
        available=available_names,
        details=detail,
    )


def _step(
    kind: PlanStepKind,
    medium: str,
    backend_id: str | None,
    *,
    fused: bool = False,
    artifact_ref: str | None = None,
    detail: str = "",
    meta: Mapping[str, object] | None = None,
) -> PlanStep:
    return PlanStep(
        kind=kind,
        medium=medium,
        backend_id=backend_id,
        artifact_ref=artifact_ref,
        fused_with_previous=fused,
        detail=detail,
        meta=dict(meta or {}),
    )


def compile_cycle_plan(
    intent: LogicalCycleIntent,
    backends: Sequence[ComputeBackend | Capabilities] | Iterable[ComputeBackend | Capabilities],
    *,
    allow_fallback: bool = False,
) -> ExecutionPlan:
    """Compile logical three-block intent into ordered physical steps.

    Parameters
    ----------
    intent:
        Which logical blocks to include and which medium/network/image/gpu
        to prefer.
    backends:
        Available ``ComputeBackend`` instances (preferred) or bare
        ``Capabilities`` snapshots.  Stubs that return
        ``supports("lifecycle") is False`` are refused for cycle compute.
    allow_fallback:
        When False (default), a ``preferred_medium`` that is missing or
        non-operational raises ``MediumUnsupportedError`` instead of picking
        another backend.  Opt in explicitly to allow substitution.

    Returns
    -------
    ExecutionPlan
        Ordered steps such as open_work → execute_harness → observe_checks →
        reflect_improve → persist_cycle, with ``backend_id`` set on compute
        steps.  Cross-medium observe inserts a ``transfer`` step with an
        adapter-defined artifact reference placeholder.
    """
    backend_list = list(backends)
    indexed = _index_backends(backend_list)
    medium, caps, _obj = _pick_backend(intent, indexed, allow_fallback=allow_fallback)
    backend_id = caps.name

    observe_medium = medium
    if intent.observe_medium is not None:
        observe_medium = normalize_medium(intent.observe_medium)
        if observe_medium != medium:
            # Cross-medium observe requires the other medium to be operational too.
            other = indexed.get(observe_medium)
            if other is None or not backend_supports(other[0], "lifecycle"):
                raise MediumUnsupportedError(
                    observe_medium,
                    "observe_medium not available as an operational backend",
                    available=sorted(indexed),
                )
            o_reasons = _lease_reasons(other[1], intent)
            if o_reasons:
                raise MediumUnsupportedError(
                    observe_medium,
                    "observe_medium cannot honour intent requirements",
                    available=sorted(indexed),
                    details=o_reasons,
                )

    steps: list[PlanStep] = []
    prev_medium: str | None = None

    def add(kind: PlanStepKind, med: str, bid: str | None, **kw) -> None:
        nonlocal prev_medium
        fused = bool(
            intent.fuse_same_medium
            and prev_medium is not None
            and prev_medium == med
            and kind != PlanStepKind.TRANSFER
        )
        steps.append(_step(kind, med, bid, fused=fused, **kw))
        prev_medium = med

    if intent.human_confirm:
        add(
            PlanStepKind.HUMAN_CONFIRM,
            ExecutionMedium.HUMAN.value,
            None,
            detail="wait for human approval before opening work",
        )

    if intent.include_open_work:
        add(
            PlanStepKind.OPEN_WORK,
            medium,
            backend_id,
            detail=f"WorkContainer on {backend_id}",
            meta={"image": intent.image} if intent.image else {},
        )
    if intent.include_execute:
        add(
            PlanStepKind.EXECUTE_HARNESS,
            medium,
            backend_id,
            detail="HarnessExecutor session (agent rsiplat lease|connect via gate); ConnectCli scaffold only",
        )

    if intent.include_observe:
        if observe_medium != medium:
            add(
                PlanStepKind.TRANSFER,
                observe_medium,
                indexed[observe_medium][1].name,
                artifact_ref="artifact://cycle/last_execution",
                detail=f"cross-medium handoff {medium} → {observe_medium}",
            )
            add(
                PlanStepKind.OBSERVE_CHECKS,
                observe_medium,
                indexed[observe_medium][1].name,
                detail="WorkspaceObserver checks on observe medium",
            )
        else:
            add(
                PlanStepKind.OBSERVE_CHECKS,
                medium,
                backend_id,
                detail="WorkspaceObserver checks (same medium)",
            )

    if intent.include_improve:
        # Reflect/improve is host/agent-local planning by default (same trust
        # domain as the loop); mark host medium unless fused with prior.
        add(
            PlanStepKind.REFLECT_IMPROVE,
            medium,
            backend_id,
            detail="reflect/improve planner on cycle medium (legacy TemplatePlan optional)",
        )

    if intent.include_persist:
        add(
            PlanStepKind.PERSIST_CYCLE,
            ExecutionMedium.HOST.value,
            None,
            detail="append .rsi/cycles.jsonl (agent-visible workplace)",
            artifact_ref="workplace://.rsi/cycles.jsonl",
        )

    notes = (
        f"compiled for backend={backend_id}; "
        f"fallback={'on' if allow_fallback else 'off'}; "
        "run via existing InnerLoop/KernelCycleImprover — plan does not replace the kernel"
    )
    return ExecutionPlan(
        steps=tuple(steps),
        backend_id=backend_id,
        medium=medium,
        intent=intent,
        notes=notes,
    )


__all__ = [
    "ExecutionMedium",
    "ExecutionPlan",
    "LogicalCycleIntent",
    "MediumUnsupportedError",
    "PlanStep",
    "PlanStepKind",
    "backend_supports",
    "compile_cycle_plan",
    "normalize_medium",
]
