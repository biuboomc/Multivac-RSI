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
    native_trace_export: bool = False
    #: The adapter exports a resumable native checkpoint of the session
    #: (``multivac_rsi.runner.native_checkpoint``), not only a trace of it.
    native_checkpoint_export: bool = False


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
    error_kind: str | None = None


class AgentHarness(Protocol):
    """Adapter boundary between multivac_rsi runner and an open-source harness."""

    def capabilities(self) -> HarnessCapabilities:
        """Return an honest capability declaration (never invent support)."""

    def start(self, *, workdir: Path, config: Mapping[str, object]) -> None:
        """Boot the harness process/runtime inside the work container."""

    def stop(self) -> None:
        """Tear down the harness; idempotent."""

    def run_turn(self, prompt: str, *, session_id: str | None = None) -> HarnessTurnResult:
        """Run one agent turn; host/RSI loop drives turns, not the harness kernel."""

    @property
    def workspace(self) -> Path | None:
        """Return the active workspace when the harness exposes one."""

    def tools(self) -> tuple[str, ...]:
        """Return stable tool capability names, without provider secrets."""

    def session(self, session_id: str | None = None) -> "HarnessSession":
        """Return a resumable session facade."""

    def resume(self, session_id: str, prompt: str) -> HarnessTurnResult:
        """Continue an existing session without starting a second harness."""

    def trace_sources(self, session_id: str) -> tuple:
        """Optional native evidence extension; capability must declare support."""


class HarnessSession:
    """Small stable facade for one resumable AgentHarness session."""

    def __init__(self, harness: "HarnessAdapterBridge", session_id: str):
        self._harness = harness
        self.session_id = session_id

    def run_turn(self, prompt: str) -> HarnessTurnResult:
        return self._harness.run_turn(prompt, session_id=self.session_id)

    def resume(self, prompt: str) -> HarnessTurnResult:
        return self.run_turn(prompt)


class HarnessAdapterBridge:
    """Expose the full AgentHarness contract around an existing harness.

    Older open-source harness adapters only implement start/stop/run_turn.
    This bridge adds workspace, tool and resumable-session semantics without
    changing those adapters or embedding a provider-specific SDK in multivac_rsi.
    """

    _REQUIRED = ("capabilities", "start", "stop", "run_turn")

    def __init__(self, harness: object):
        missing = [name for name in self._REQUIRED if not callable(getattr(harness, name, None))]
        if missing:
            raise TypeError("harness is missing required methods: " + ", ".join(missing))
        self.harness = harness
        self._workspace: Path | None = None

    def capabilities(self) -> HarnessCapabilities:
        return self.harness.capabilities()  # type: ignore[attr-defined]

    def start(self, *, workdir: Path, config: Mapping[str, object]) -> None:
        self._workspace = Path(workdir)
        self.harness.start(workdir=workdir, config=config)  # type: ignore[attr-defined]

    def stop(self) -> None:
        self.harness.stop()  # type: ignore[attr-defined]

    @property
    def workspace(self) -> Path | None:
        return self._workspace

    def tools(self) -> tuple[str, ...]:
        return ("tools",) if self.capabilities().tools else ()

    def session(self, session_id: str | None = None) -> HarnessSession:
        return HarnessSession(self, str(session_id or "default"))

    def run_turn(self, prompt: str, *, session_id: str | None = None) -> HarnessTurnResult:
        return self.harness.run_turn(prompt, session_id=session_id)  # type: ignore[attr-defined]

    def resume(self, session_id: str, prompt: str) -> HarnessTurnResult:
        return self.run_turn(prompt, session_id=session_id)

    def trace_sources(self, session_id: str) -> tuple:
        exporter = getattr(self.harness, "trace_sources", None)
        return tuple(exporter(session_id)) if callable(exporter) else ()

    def reset_session_for_refusal(self, session_id: str | None = None) -> int | None:
        rotator = getattr(self.harness, "reset_session_for_refusal", None)
        return rotator(session_id) if callable(rotator) else None

    def active_session_id(self, session_id: str) -> str:
        resolver = getattr(self.harness, "active_session_id", None)
        return resolver(session_id) if callable(resolver) else session_id

    def prepare_fresh_session(self, session_id: str | None = None) -> None:
        prep = getattr(self.harness, "prepare_fresh_session", None)
        if callable(prep):
            prep(session_id)


# Comma-separated harness names whose non-open-source licence the run
# configuration explicitly accepts; the capability itself stays honest.
ACCEPTED_PROPRIETARY_ENV = "RSI_ACCEPTED_PROPRIETARY_HARNESSES"


def accepted_proprietary_harnesses(environ: Mapping[str, str]) -> tuple[str, ...]:
    return tuple(name.strip() for name in environ.get(ACCEPTED_PROPRIETARY_ENV, "").split(",") if name.strip())


def require_open_source(caps: HarnessCapabilities, accepted: Sequence[str] = ()) -> None:
    if not caps.open_source and caps.name not in accepted:
        raise ValueError(f"harness {caps.name!r} is not open source; refused by multivac_rsi policy "
                         f"unless {ACCEPTED_PROPRIETARY_ENV} names it")


__all__ = [
    "AgentHarness",
    "HarnessAdapterBridge",
    "HarnessCapabilities",
    "HarnessMessage",
    "HarnessSession",
    "HarnessTurnResult",
    "accepted_proprietary_harnesses",
    "require_open_source",
]
