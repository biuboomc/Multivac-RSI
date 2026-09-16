"""Minimal open-source-compatible stub harness for image smoke tests."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

from rsiplat.runner.harness import (
    HarnessCapabilities,
    HarnessMessage,
    HarnessTurnResult,
    require_open_source,
)


class StubHarness:
    """Deterministic harness used when RSI_HARNESS=stub.

    It is not a real coding agent; it proves the runner image boots, loads a
    harness adapter, and answers a turn without host Docker socket access.
    """

    def __init__(self) -> None:
        self._workdir: Path | None = None
        self._started = False

    def capabilities(self) -> HarnessCapabilities:
        return HarnessCapabilities(
            name="stub",
            open_source=True,
            sessions=True,
            tools=False,
            subagents=False,
            notes=("smoke-test harness only",),
        )

    def start(self, *, workdir: Path, config: Mapping[str, object]) -> None:
        require_open_source(self.capabilities())
        workdir.mkdir(parents=True, exist_ok=True)
        self._workdir = workdir
        self._started = True
        (workdir / ".rsi-harness").write_text("stub\n", encoding="utf-8")

    def stop(self) -> None:
        self._started = False

    def run_turn(self, prompt: str, *, session_id: str | None = None) -> HarnessTurnResult:
        if not self._started or self._workdir is None:
            return HarnessTurnResult(messages=(), status="error", error="harness not started")
        reply = f"[stub] workdir={self._workdir} session={session_id or '-'} echo={prompt[:200]}"
        return HarnessTurnResult(
            messages=(
                HarnessMessage(role="user", content=prompt),
                HarnessMessage(role="assistant", content=reply),
            )
        )


__all__ = ["StubHarness"]
