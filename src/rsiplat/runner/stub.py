"""Minimal open-source-compatible stub harness for image smoke tests."""

from __future__ import annotations

import json
import re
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


def _echo_prompt(prompt: str, *, limit: int = 240) -> str:
    """Truncate for stub logs while keeping head (brief) and tail (caller)."""
    text = prompt or ""
    if len(text) <= limit:
        return text
    head = max(80, limit // 2)
    tail = max(80, limit - head - 5)
    return text[:head] + " ... " + text[-tail:]


class StubHarness:
    """Deterministic harness used when RSI_HARNESS=stub."""

    def __init__(self) -> None:
        self._workdir: Path | None = None
        self._surface: HarnessSurface | None = None
        self._started = False
        self._serve_url: str | None = None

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
        # mount_root injectable; omit/None → workdir/harness (unit-test safe).
        # Production passes PLATFORM_MOUNT_ROOT (/workspace/mount_space).
        mr = config.get("mount_root") if config else None
        self._surface = HarnessSurface(self._workdir, "stub", mount_root=mr)  # type: ignore[arg-type]
        self._surface.ensure()
        seed_platform_skills(self._surface)
        gate = config.get("agent_gate") if config else None
        if gate:
            os.environ.setdefault("RSI_AGENT_GATE", str(gate))
        # Host-attached generation serve endpoint (plumbing; engines may ignore).
        self._serve_url = None
        serve_url = config.get("serve_url") if config else None
        if serve_url:
            self._serve_url = str(serve_url)
            os.environ.setdefault("RSI_SERVE_URL", self._serve_url)
            rsi = self._workdir / ".rsi"
            rsi.mkdir(parents=True, exist_ok=True)
            (rsi / "serve_url").write_text(self._serve_url + "\n", encoding="utf-8")
        # Platform attach markers (Host.attach_harness); URL alone is not enough.
        gen = None
        if config:
            gen = config.get("harness_generation") or config.get("generation_id")
        if gen:
            rsi = self._workdir / ".rsi"
            rsi.mkdir(parents=True, exist_ok=True)
            (rsi / "harness_generation").write_text(str(gen) + "\n", encoding="utf-8")
            if config.get("harness_attached"):
                (rsi / "harness_attached").write_text("true\n", encoding="utf-8")
        self._started = True
        (self._workdir / ".rsi-harness").write_text("stub\n", encoding="utf-8")

    def stop(self) -> None:
        self._started = False

    _SELF_MOD_RE = re.compile(
        r"\[\[SELF_MOD_WRITE:(?P<rel>[^\]]+)\]\](?P<body>.*?)\[\[/SELF_MOD_WRITE\]\]",
        re.DOTALL,
    )

    def _skills_digest(self) -> dict[str, str]:
        """Read skill file bodies (prefix) — proves surface skills were opened this turn."""
        assert self._surface is not None
        out: dict[str, str] = {}
        skills = self._surface.paths.skills
        if not skills.is_dir():
            return out
        for p in sorted(skills.glob("*.md")):
            try:
                out[p.name] = p.read_text(encoding="utf-8")[:240]
            except OSError:
                out[p.name] = "<unreadable>"
        return out

    def _maybe_self_mod_write(self, prompt: str) -> str | None:
        """In-session agent write under harness/stub/{skills,profile,plugins}/.

        Applied *after* this turn's list_files so the write is visible on the
        *next* turn without stop/start (same started StubHarness instance).
        """
        if self._surface is None:
            return None
        m = self._SELF_MOD_RE.search(prompt or "")
        if not m:
            return None
        rel = m.group("rel").strip().lstrip("/").replace("\\", "/")
        allowed = ("skills/", "profile/", "plugins/")
        if not rel.startswith(allowed) or ".." in rel.split("/"):
            return None
        body = m.group("body")
        if body.startswith("\n"):
            body = body[1:]
        dest = self._surface.root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(body, encoding="utf-8")
        return rel

    def run_turn(self, prompt: str, *, session_id: str | None = None) -> HarnessTurnResult:
        if not self._started or self._workdir is None or self._surface is None:
            return HarnessTurnResult(messages=(), status="error", error="harness not started")
        # Re-list from disk each turn (no cached blob) — same-session pickup.
        files = self._surface.list_files()
        digest = self._skills_digest()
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
        # Write AFTER listing so next turn proves pickup (not same-turn cache cheat).
        wrote = self._maybe_self_mod_write(prompt)
        reply = (
            f"[stub] workdir={self._workdir} surface_files={len(files)} "
            f"session={session_id or '-'} gate={'set' if gate else 'unset'} "
            f"skill={PLATFORM_COMPUTE_SKILL if skill_ok else 'missing'} "
            f"self_mod_wrote={wrote or '-'} "
            f"skills_read={len(digest)} "
            f"echo={_echo_prompt(prompt)}"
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
                        "skills_digest": digest,
                        "self_mod_wrote": wrote,
                        "executor_path": "HarnessExecutor/stub",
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
