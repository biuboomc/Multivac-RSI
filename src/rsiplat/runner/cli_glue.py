"""Shared glue base: unified AgentHarness → open-source CLI/SDK engines.

Glue is platform-owned wiring. Agents iterate the HarnessSurface tree, not
this module (unless a future overlay explicitly allows it).
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Mapping, Sequence

from rsiplat.runner.harness import (
    HarnessCapabilities,
    HarnessMessage,
    HarnessTurnResult,
    require_open_source,
)
from rsiplat.runner.workspace import HarnessSurface


class CliHarnessGlue:
    """Base adapter that binds an engine id to a command and a surface tree."""

    engine_id: str = "stub"
    open_source: bool = True
    license_note: str = "MIT/Apache-2.0 (verify per package)"
    # Candidate executables searched on PATH / optional install prefixes.
    binary_candidates: tuple[str, ...] = ()
    # Optional env pointing at install root, e.g. /opt/harness/codex
    install_env: str = ""

    def __init__(self) -> None:
        self._workdir: Path | None = None
        self._surface: HarnessSurface | None = None
        self._started = False
        self._binary: str | None = None

    def capabilities(self) -> HarnessCapabilities:
        present = self.resolve_binary() is not None
        notes = [self.license_note, f"surface=harness/{self.engine_id}"]
        if not present:
            notes.append("engine binary not installed in this image yet; surface still iterable")
        return HarnessCapabilities(
            name=self.engine_id,
            open_source=self.open_source,
            sessions=True,
            tools=True,
            subagents=False,
            notes=tuple(notes),
        )

    def resolve_binary(self) -> str | None:
        prefixes: list[Path] = []
        if self.install_env and os.environ.get(self.install_env):
            prefixes.append(Path(os.environ[self.install_env]))
        prefixes.append(Path(f"/opt/harness/{self.engine_id}"))
        for cand in self.binary_candidates:
            p = Path(cand)
            if p.is_file() and os.access(p, os.X_OK):
                return str(p)
            which = shutil.which(cand)
            if which:
                return which
            for root in prefixes:
                for sub in (root / "bin" / cand, root / cand):
                    if sub.is_file() and os.access(sub, os.X_OK):
                        return str(sub)
        return None

    def start(self, *, workdir: Path, config: Mapping[str, object]) -> None:
        require_open_source(self.capabilities())
        self._workdir = Path(workdir)
        self._surface = HarnessSurface(self._workdir, self.engine_id)
        self._surface.ensure()
        self._binary = self.resolve_binary()
        self._started = True
        marker = self._workdir / ".rsi-harness"
        marker.write_text(self.engine_id + "\n", encoding="utf-8")

    def stop(self) -> None:
        self._started = False

    @property
    def surface(self) -> HarnessSurface | None:
        return self._surface

    def run_turn(self, prompt: str, *, session_id: str | None = None) -> HarnessTurnResult:
        if not self._started or self._workdir is None or self._surface is None:
            return HarnessTurnResult(messages=(), status="error", error="harness not started")
        files = self._surface.list_files()
        binary = self._binary
        if binary is None:
            # Surface-first: still succeed with a diagnostic turn so RSI can
            # iterate configs before the engine binary is present in the image.
            reply = (
                f"[{self.engine_id}] surface_ready files={len(files)} "
                f"binary=missing session={session_id or '-'} "
                f"echo={prompt[:160]}"
            )
            return HarnessTurnResult(
                messages=(
                    HarnessMessage(role="user", content=prompt),
                    HarnessMessage(role="assistant", content=reply,
                                   meta={"surface_files": files, "binary": None}),
                ),
                status="ok",
            )
        return self._run_engine(binary, prompt, session_id=session_id, surface_files=files)

    def turn_timeout_s(self) -> int:
        try:
            return max(1, int(os.environ.get("RSI_TURN_TIMEOUT_S", "600")))
        except ValueError:
            return 600

    def invoke(self, argv: Sequence[str], *, timeout_s: int | None = None) -> subprocess.CompletedProcess[str]:
        assert self._workdir is not None
        # Close stdin: several CLIs (e.g. codex exec) otherwise wait for piped input.
        return subprocess.run(
            list(argv),
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=self.turn_timeout_s() if timeout_s is None else timeout_s,
            cwd=str(self._workdir),
            env=self._engine_env(),
        )

    def _result_from_process(
        self,
        prompt: str,
        proc: subprocess.CompletedProcess[str],
        *,
        binary: str,
        surface_files: Sequence[str],
        reply: str | None = None,
    ) -> HarnessTurnResult:
        text = reply if reply is not None else (proc.stdout or "").strip()
        if not text:
            text = (proc.stderr or "").strip() or f"[{self.engine_id}] empty output"
        status = "ok" if proc.returncode == 0 else "error"
        err = None if proc.returncode == 0 else (proc.stderr or f"exit {proc.returncode}")
        return HarnessTurnResult(
            messages=(
                HarnessMessage(role="user", content=prompt),
                HarnessMessage(
                    role="assistant",
                    content=text,
                    meta={
                        "surface_files": list(surface_files),
                        "binary": binary,
                        "exit_code": proc.returncode,
                    },
                ),
            ),
            status=status,
            error=err,
        )

    def _run_engine(
        self,
        binary: str,
        prompt: str,
        *,
        session_id: str | None,
        surface_files: Sequence[str],
    ) -> HarnessTurnResult:
        """Subclasses override with a real non-interactive CLI. Default: --version only."""
        try:
            proc = self.invoke([binary, "--version"], timeout_s=30)
            return self._result_from_process(
                prompt, proc, binary=binary, surface_files=surface_files,
                reply=(
                    f"[{self.engine_id}] no turn argv configured; version="
                    f"{(proc.stdout or proc.stderr or '').strip().splitlines()[:1]!r}"
                ),
            )
        except Exception as e:  # noqa: BLE001 — glue must not crash the runner
            return HarnessTurnResult(messages=(), status="error", error=str(e))

    def _engine_env(self) -> dict[str, str]:
        env = os.environ.copy()
        assert self._surface is not None
        # Common convention: point engines at the iterable surface when they
        # support config/project dirs. Specific engines may remap in subclasses.
        env["RSI_HARNESS_SURFACE"] = str(self._surface.root)
        env["RSI_HARNESS_PROFILE"] = str(self._surface.paths.profile)
        env["RSI_HARNESS_PLUGINS"] = str(self._surface.paths.plugins)
        env["RSI_HARNESS_SKILLS"] = str(self._surface.paths.skills)
        # Option A: in-session rsiplat CLI needs the Host agent gate socket.
        gate = os.environ.get("RSI_AGENT_GATE")
        if gate:
            env["RSI_AGENT_GATE"] = gate
        return env


__all__ = ["CliHarnessGlue"]
