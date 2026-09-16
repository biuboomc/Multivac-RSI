"""Pluggable open-source agent harness adapter contract.

The RSI platform does not embed a specific product (DeepSeek Harness, Codex,
…).  A runner image selects one open-source harness via configuration and
talks to it only through this protocol.  Closed-source runtimes are out of
scope.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Protocol, Sequence


@dataclass(frozen=True)
class HarnessCapabilities:
    """Honest declaration of what the selected harness adapter supports."""

    name: str
    open_source: bool
    sessions: bool = True
    tools: bool = True
    subagents: bool = False
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class HarnessMessage:
    role: str
    content: str
    meta: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class HarnessTurnResult:
    messages: tuple[HarnessMessage, ...]
    status: str = "ok"
    error: str | None = None


class AgentHarness(Protocol):
    """Adapter boundary between rsiplat runner and an open-source harness."""

    def capabilities(self) -> HarnessCapabilities:
        """Return an honest capability declaration (never invent support)."""

    def start(self, *, workdir: Path, config: Mapping[str, object]) -> None:
        """Boot the harness process/runtime inside the work container."""

    def stop(self) -> None:
        """Tear down the harness; idempotent."""

    def run_turn(self, prompt: str, *, session_id: str | None = None) -> HarnessTurnResult:
        """Run one agent turn; host/RSI loop drives turns, not the harness kernel."""


def require_open_source(caps: HarnessCapabilities) -> None:
    if not caps.open_source:
        raise ValueError(f"harness {caps.name!r} is not open source; refused by rsiplat policy")


__all__ = [
    "AgentHarness",
    "HarnessCapabilities",
    "HarnessMessage",
    "HarnessTurnResult",
    "require_open_source",
]
