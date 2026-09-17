"""Minimal open-source-compatible stub harness for image smoke tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Mapping

from rsiplat.runner.harness import (
    HarnessCapabilities,
    HarnessMessage,
    HarnessTurnResult,
    require_open_source,
)
from rsiplat.runner.skills import PLATFORM_COMPUTE_SKILL, seed_platform_skills, skill_loaded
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
        seed_platform_skills(self._surface)
        gate = config.get("agent_gate") if config else None
        if gate:
            os.environ.setdefault("RSI_AGENT_GATE", str(gate))
        self._started = True
        (self._workdir / ".rsi-harness").write_text("stub\n", encoding="utf-8")

    def stop(self) -> None:
        self._started = False

    def run_turn(self, prompt: str, *, session_id: str | None = None) -> HarnessTurnResult:
        if not self._started or self._workdir is None or self._surface is None:
            return HarnessTurnResult(messages=(), status="error", error="harness not started")
        files = self._surface.list_files()
        gate = os.environ.get("RSI_AGENT_GATE") or ""
        skill_ok = skill_loaded(self._surface)
        want_smoke = (
            os.environ.get("RSI_STUB_COMPUTE_SMOKE") == "1"
            or "RSI_COMPUTE_SMOKE" in (prompt or "")
        )
        if want_smoke:
            return self._smoke_lease_connect(
                prompt, files=files, session_id=session_id, gate=gate, skill_ok=skill_ok
            )
        reply = (
            f"[stub] workdir={self._workdir} surface_files={len(files)} "
            f"session={session_id or '-'} gate={'set' if gate else 'unset'} "
            f"skill={PLATFORM_COMPUTE_SKILL if skill_ok else 'missing'} "
            f"echo={prompt[:200]}"
        )
        return HarnessTurnResult(
            messages=(
                HarnessMessage(role="user", content=prompt),
                HarnessMessage(
                    role="assistant",
                    content=reply,
                    meta={
                        "surface_files": files,
                        "agent_gate_set": bool(gate),
                        "platform_skill": skill_ok,
                    },
                ),
            )
        )

    def _smoke_lease_connect(
        self,
        prompt: str,
        *,
        files: list[str],
        session_id: str | None,
        gate: str,
        skill_ok: bool,
    ) -> HarnessTurnResult:
        """Initiate lease/wait/connect/release from the harness session (not Host ConnectCli)."""
        if not gate:
            return HarnessTurnResult(
                messages=(),
                status="error",
                error="RSI_AGENT_GATE unset; cannot smoke compute from harness",
            )
        image = (os.environ.get("RSI_CONNECT_IMAGE") or "local:stub-compute-smoke").strip()
        role = (os.environ.get("RSI_CONNECT_ROLE") or "env").strip()
        env = os.environ.copy()
        env["RSI_AGENT_GATE"] = gate
        py = sys.executable
        marker = "harness_side_connect.txt"

        def _cli(args: list[str], *, timeout: float = 90.0) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [py, "-m", "rsiplat.agent_cli", *args],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=str(self._workdir),
                env=env,
            )

        try:
            r = _cli(
                ["lease", "request", "--role", role, "--image", image, "--timeout", "60", "--json"],
                timeout=30.0,
            )
            if r.returncode != 0:
                return HarnessTurnResult(
                    messages=(),
                    status="error",
                    error=f"harness-side lease.request failed: {r.stderr or r.stdout}",
                )
            lid = json.loads(r.stdout)["id"]
            r = _cli(["lease", "wait", lid, "--until", "READY", "--timeout", "30"], timeout=60.0)
            if r.returncode != 0:
                _cli(["lease", "release", lid], timeout=30.0)
                return HarnessTurnResult(
                    messages=(),
                    status="error",
                    error=f"harness-side lease.wait failed: {r.stderr or r.stdout}",
                )
            wait_body = json.loads(r.stdout)
            entry = wait_body.get("entry")
            code = (
                "from pathlib import Path; "
                f"Path({marker!r}).write_text('harness-side-ok\\n'); "
                "print('harness-side-ok')"
            )
            r = _cli(["connect", lid, "--quiet-entry", "--", "python", "-c", code], timeout=90.0)
            connect_out = r.stdout or ""
            if r.returncode != 0 or "harness-side-ok" not in connect_out:
                _cli(["lease", "release", lid], timeout=30.0)
                return HarnessTurnResult(
                    messages=(),
                    status="error",
                    error=f"harness-side connect failed: rc={r.returncode} out={connect_out!r} err={r.stderr!r}",
                )
            _cli(["lease", "release", lid], timeout=30.0)

            rsi = self._workdir / ".rsi"
            rsi.mkdir(parents=True, exist_ok=True)
            (rsi / "connect_marker.txt").write_text("harness-side-ok\n", encoding="utf-8")
            last = {
                "ok": True,
                "lease_id": lid,
                "role": role,
                "image": image,
                "entry": entry,
                "execute_mode": "harness",
                "initiated_from": "stub-harness",
                "heval_requested": False,
                "platform_skill": skill_ok,
            }
            (rsi / "last_connect.json").write_text(
                json.dumps(last, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            reply = (
                f"[stub] harness-side connect ok lease={lid} "
                f"session={session_id or '-'} skill={PLATFORM_COMPUTE_SKILL} "
                f"gate=set echo={prompt[:120]}"
            )
            return HarnessTurnResult(
                messages=(
                    HarnessMessage(role="user", content=prompt),
                    HarnessMessage(
                        role="assistant",
                        content=reply,
                        meta={
                            "surface_files": files,
                            "agent_gate_set": True,
                            "platform_skill": skill_ok,
                            "lease_id": lid,
                            "initiated_from": "stub-harness",
                        },
                    ),
                ),
                status="ok",
            )
        except Exception as e:  # noqa: BLE001 — harness must not crash the loop
            return HarnessTurnResult(
                messages=(),
                status="error",
                error=f"harness-side compute smoke failed: {e}",
            )


__all__ = ["StubHarness"]
