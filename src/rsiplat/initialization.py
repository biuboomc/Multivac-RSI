"""Optional agent-owned initialization before the improvement loop.

Initialization is a bootstrap/recomposition step, not a blank-slate setup.
The agent receives a work container and may arrange the resources, tools,
tests, memory, and workflow it wants to use.  The platform only requires a
small readiness result; the contents of the environment remain agent-owned.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Protocol

from rsiplat.agent import AgentContext
from rsiplat.workcontainer import WorkContainer


@dataclass(frozen=True)
class InitializationResult:
    """Result of bootstrap; ``state`` is optional agent-chosen metadata."""

    ready: bool
    note: str = ""
    state: Mapping[str, object] = field(default_factory=dict)


class Initializer(Protocol):
    """Agent-supplied bootstrap procedure."""

    def initialize(self, ctx: AgentContext, work: WorkContainer) -> InitializationResult: ...


class NoopInitializer:
    """Compatibility initializer for existing improvers."""

    def initialize(self, ctx: AgentContext, work: WorkContainer) -> InitializationResult:
        return InitializationResult(ready=True, note="no-op bootstrap")


__all__ = ["Initializer", "InitializationResult", "NoopInitializer"]
