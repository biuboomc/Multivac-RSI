"""Recursive RSI subject: wrap a lower-level Improver as an improvable target.

Phase 5 keeps one kernel language at every level:

* Level 0 improves a target algo / agent (``KernelCycleImprover`` + harness)
* Level 1 improves the Level 0 workflow
* Level n improves the Level n-1 RSI process

A higher level still runs ``initialization → Execute → Test/Observe →
Reflect/Improve``.  The only change is what **Execute** means: this module's
``RecursiveSubject.execute`` drives up to *N* steps of a wrapped child
``Improver`` (typically another ``KernelCycleImprover``).  Observing the
child's ``.rsi/cycles.jsonl`` is an **optional access channel** — the platform
offers it; the higher agent chooses whether to use it.

Composition, not inheritance: ``RecursiveSubject`` does not subclass the
kernel or invent a second loop.  Depth is capped at construction; the parent
``AgentContext.budget`` gates every child step.  HEVAL and host secrets stay
outside the agent-visible write surface (same rules as Level 0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol

from rsiplat.agent import AgentContext
from rsiplat.runner.cycle_history import CycleRecord, read_cycles
from rsiplat.recursive_runtime import replay_monitor_trajectory
from rsiplat.targets import TargetCatalog, TargetDescriptor

# Free adapter label — not a hardcoded enum (see TargetDescriptor.kind).
DEFAULT_SUBJECT_KIND = "rsi-process"
DEFAULT_MAX_DEPTH = 2


class DepthLimitExceeded(ValueError):
    """Raised when a recursive subject would exceed the configured depth cap."""


class _ChildImprover(Protocol):
    """Anything the higher Execute block may step (KernelCycleImprover, stubs)."""

    def step(self, ctx: AgentContext, i: int) -> bool: ...


@dataclass(frozen=True)
class ChildCycleReport:
    """Opaque summary returned by a higher-level Execute over N child steps.

    Typed enough for observe/improve to inspect, but not a second cycle
    language — just an execution payload for ``ThreeBlockKernel``.
    """

    level: int
    child_steps: int
    child_continued: bool
    stop_reason: str
    heval_requested: bool = False
    cycles_observed: int = 0
    meta: Mapping[str, object] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """Execute is ok when we did not stop for depth/budget errors mid-flight.

        ``child_stop`` / ``complete`` / ``max_cycles`` are normal finishes.
        """
        return (
            self.stop_reason in ("complete", "child_stop", "max_cycles")
            and not self.heval_requested
        )


class RecursiveSubject:
    """Wrap a lower-level Improver as a catalog target + kernel Executor.

    Typical wiring::

        l0 = KernelCycleImprover(executor=HarnessExecutor("stub"))
        subject = RecursiveSubject(l0, level=1, max_depth=2, child_cycles=2)
        catalog.register(subject.descriptor())

        # Same kernel shape at Level 1 — only the executor differs:
        l1 = KernelCycleImprover(executor=subject)
        InnerLoop(host, l1, max_steps=1).run()

    Parameters
    ----------
    child:
        Lower-level ``Improver`` (``step(ctx, i) -> bool``).  May itself be a
        ``RecursiveSubject`` used via ``KernelCycleImprover(executor=...)``.
    level:
        This subject's RSI level (0 = base target; 1+ = meta).  Must be
        ``<= max_depth``.
    max_depth:
        Inclusive depth cap.  Construction fails if ``level > max_depth``.
    child_cycles:
        Max child ``step`` calls per higher-level ``execute``.
    target_id / kind:
        Catalog identity.  ``kind`` is a free string (default ``rsi-process``).
    child_workspace:
        Optional path for the cycles channel.  When omitted, ``execute`` /
        ``read_child_cycles`` resolve the workspace from the live
        ``AgentContext`` (same rules as ``KernelCycleImprover``).
    """

    def __init__(
        self,
        child: _ChildImprover,
        *,
        level: int = 1,
        max_depth: int = DEFAULT_MAX_DEPTH,
        child_cycles: int = 1,
        target_id: str | None = None,
        kind: str = DEFAULT_SUBJECT_KIND,
        child_workspace: str | Path | None = None,
    ) -> None:
        if level < 0:
            raise ValueError(f"level must be >= 0, got {level}")
        if max_depth < 0:
            raise ValueError(f"max_depth must be >= 0, got {max_depth}")
        if level > max_depth:
            raise DepthLimitExceeded(
                f"recursive subject level {level} exceeds max_depth {max_depth}"
            )
        if child_cycles < 1:
            raise ValueError(f"child_cycles must be >= 1, got {child_cycles}")
        if isinstance(child, RecursiveSubject):
            if child.level >= level:
                raise ValueError(
                    f"child level ({child.level}) must be strictly below "
                    f"parent level ({level})"
                )
            # Nested subjects share the parent's cap (stricter wins).
            if child.max_depth < max_depth:
                max_depth = child.max_depth
            if level > max_depth:
                raise DepthLimitExceeded(
                    f"nested subject level {level} exceeds effective "
                    f"max_depth {max_depth}"
                )
        self.child = child
        self.level = int(level)
        self.max_depth = int(max_depth)
        self.child_cycles = int(child_cycles)
        self.target_id = target_id or f"rsi-l{self.level}"
        self.kind = kind
        self._child_workspace = Path(child_workspace) if child_workspace else None
        self.last: ChildCycleReport | None = None

    # ---- catalog ------------------------------------------------------------

    def descriptor(self) -> TargetDescriptor:
        """Build a register-able ``TargetDescriptor`` (kind is a free label)."""
        return TargetDescriptor(
            id=self.target_id,
            kind=self.kind,
            available=True,
            observable=True,
            mutable=True,
            operations=("run_cycles", "observe_cycles"),
            meta={
                "level": self.level,
                "max_depth": self.max_depth,
                "child_cycles": self.child_cycles,
                "recursive": True,
            },
        )

    def register(self, catalog: TargetCatalog) -> TargetDescriptor:
        """Register this subject on a catalog; return the descriptor."""
        desc = self.descriptor()
        catalog.register(desc)
        return desc

    # ---- optional observation channel --------------------------------------

    def _resolve_workspace(self, ctx: AgentContext | None = None) -> Path | None:
        if self._child_workspace is not None:
            return self._child_workspace
        if ctx is None:
            return None
        workdir = getattr(ctx, "workspace", None)
        work = getattr(ctx, "work", None)
        if work is not None:
            root = getattr(work, "root", None) or getattr(work, "workdir", None)
            if root is not None:
                workdir = root
        return Path(workdir) if workdir is not None else None

    def read_child_cycles(
        self,
        ctx: AgentContext | None = None,
        *,
        limit: int | None = None,
    ) -> list[CycleRecord]:
        """Optional channel: read the child's agent-visible ``.rsi/cycles.jsonl``.

        Returns an empty list when no workspace is known or the file is absent.
        Never consults HEVAL or host ledgers.
        """
        workspace = self._resolve_workspace(ctx)
        if workspace is None:
            return []
        return read_cycles(workspace, limit=limit)

    def replay_child_monitor(
        self,
        source: str | Path,
        destination: str | Path,
        *,
        limit: int = 128,
    ) -> dict[str, object]:
        """Project a child Host Monitor journal for this parent level.

        The existing ``read_child_cycles`` channel is agent-workspace local.
        This explicit method is the safe bridge for the multi-worker shape:
        only aggregate method/evidence/stop fields cross the level boundary.
        """
        return replay_monitor_trajectory(
            source,
            destination,
            level=self.level - 1,
            limit=limit,
        )

    # ---- Executor protocol (higher-level Execute block) --------------------

    def execute(self, ctx: AgentContext, plan: Any = None) -> ChildCycleReport:
        """Run up to ``child_cycles`` of the wrapped child Improver.

        Parent budget gates each child step.  Does not request HEVAL and does
        not inject host secrets into the workplace beyond whatever ``ctx``
        already exposes under existing work-container rules.
        """
        del plan  # higher plan is agent-owned; child has its own seed/history
        if self.level > self.max_depth:
            report = ChildCycleReport(
                level=self.level,
                child_steps=0,
                child_continued=False,
                stop_reason="depth",
                heval_requested=False,
                meta={"max_depth": self.max_depth},
            )
            self.last = report
            ctx.log(
                "recursive_execute",
                level=self.level,
                stop_reason="depth",
                heval=False,
            )
            return report

        steps = 0
        continued = True
        stop_reason = "complete"
        for i in range(self.child_cycles):
            remaining = ctx.budget.remaining()
            if remaining.exhausted:
                stop_reason = "budget"
                continued = False
                break
            cont = self.child.step(ctx, i)
            steps += 1
            continued = bool(cont)
            if cont is False:
                stop_reason = "child_stop"
                break
        else:
            stop_reason = "max_cycles" if steps >= self.child_cycles else "complete"

        prior = self.read_child_cycles(ctx)
        cycles_observed = len(prior)

        report = ChildCycleReport(
            level=self.level,
            child_steps=steps,
            child_continued=continued,
            stop_reason=stop_reason,
            heval_requested=False,
            cycles_observed=cycles_observed,
            meta={
                "target_id": self.target_id,
                "child_cycles_budget": self.child_cycles,
                "heval_requested": False,
            },
        )
        self.last = report
        ctx.log(
            "recursive_execute",
            level=self.level,
            child_steps=steps,
            stop_reason=stop_reason,
            cycles_observed=cycles_observed,
            heval=False,
        )
        return report

    def stop(self) -> None:
        """Forward stop to the child when it exposes one (e.g. harness cleanup)."""
        stop = getattr(self.child, "stop", None)
        if callable(stop):
            stop()


def wrap_improver_as_subject(
    child: _ChildImprover,
    *,
    level: int = 1,
    max_depth: int = DEFAULT_MAX_DEPTH,
    child_cycles: int = 1,
    target_id: str | None = None,
    kind: str = DEFAULT_SUBJECT_KIND,
    catalog: TargetCatalog | None = None,
) -> RecursiveSubject:
    """Convenience: build a ``RecursiveSubject`` and optionally register it."""
    subject = RecursiveSubject(
        child,
        level=level,
        max_depth=max_depth,
        child_cycles=child_cycles,
        target_id=target_id,
        kind=kind,
    )
    if catalog is not None:
        subject.register(catalog)
    return subject


__all__ = [
    "DEFAULT_MAX_DEPTH",
    "DEFAULT_SUBJECT_KIND",
    "ChildCycleReport",
    "DepthLimitExceeded",
    "RecursiveSubject",
    "wrap_improver_as_subject",
]
