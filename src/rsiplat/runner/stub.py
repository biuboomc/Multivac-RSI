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
from rsiplat.runner.workspace import HarnessSurface


class StubHarness:
    """Deterministic harness used when RSI_HARNESS=stub."""

    def __init__(self) -> None:
        self._workdir: Path | None = None
        self._surface: HarnessSurface | None = None
        self._started = False

    def capabilities(self) -> HarnessCapabilities:
        return HarnessCapabilities(
            name="stub",
            open_source=True,
            sessions=True,
            tools=False,
            subagents=False,
            notes=("smoke-test harness only", "surface=harness/stub"),
        )

    def start(self, *, workdir: Path, config: Mapping[str, object]) -> None:
        require_open_source(self.capabilities())
        self._workdir = Path(workdir)
        self._surface = HarnessSurface(self._workdir, "stub")
        self._surface.ensure()
        self._started = True
        (self._workdir / ".rsi-harness").write_text("stub\n", encoding="utf-8")

    def stop(self) -> None:
        self._started = False

    def run_turn(self, prompt: str, *, session_id: str | None = None) -> HarnessTurnResult:
        if not self._started or self._workdir is None or self._surface is None:
            return HarnessTurnResult(messages=(), status="error", error="harness not started")
        files = self._surface.list_files()
        reply = (
            f"[stub] workdir={self._workdir} surface_files={len(files)} "
            f"session={session_id or '-'} echo={prompt[:200]}"
        )
        return HarnessTurnResult(
            messages=(
                HarnessMessage(role="user", content=prompt),
                HarnessMessage(role="assistant", content=reply, meta={"surface_files": files}),
            )
        )


__all__ = ["StubHarness"]
