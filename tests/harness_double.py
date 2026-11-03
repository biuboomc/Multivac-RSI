"""Test-only harness adapter.

Registered as engine ``double`` by the autouse fixture in ``conftest.py`` so
kernel, executor and surface plumbing can be exercised without a model.  It
is not part of the product: production harnesses are the real engines in
``rsiplat.runner.engines``.

``[[WRITE:skills/x.md]]body[[/WRITE]]`` in a prompt plays the role of an
agent editing its own surface with a tool: the file is written after this
turn lists the surface, so the next turn must pick it up from disk.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Mapping

from rsiplat.runner.harness import HarnessCapabilities, HarnessMessage, HarnessTurnResult, require_open_source
from rsiplat.runner.skills import PLATFORM_COMPUTE_SKILL, seed_platform_skills, skill_loaded
from rsiplat.runner.workspace import HarnessSurface

ENGINE = "double"
_WRITE = re.compile(r"\[\[WRITE:(?P<rel>[^\]]+)\]\](?P<body>.*?)\[\[/WRITE\]\]", re.DOTALL)


class DoubleHarness:
    # Seeded the platform skills like the real CLI engines, which is what the
    # surface assertions below read back.
    platform_skills = True

    def __init__(self) -> None:
        self._workdir: Path | None = None
        self._surface: HarnessSurface | None = None
        self.config: dict = {}
        self._started = False

    def capabilities(self) -> HarnessCapabilities:
        return HarnessCapabilities(name=ENGINE, open_source=True, sessions=True, tools=False,
                                   subagents=False, notes=("test double",))

    def start(self, *, workdir: Path, config: Mapping[str, object]) -> None:
        require_open_source(self.capabilities())
        self.config = dict(config or {})
        self._workdir = Path(workdir)
        self._surface = HarnessSurface(self._workdir, ENGINE, mount_root=self.config.get("mount_root"))
        self._surface.ensure()
        seed_platform_skills(self._surface)
        if self.config.get("agent_gate"):
            os.environ.setdefault("RSI_AGENT_GATE", str(self.config["agent_gate"]))
        self._started = True

    def stop(self) -> None:
        self._started = False

    def _skills(self) -> dict[str, str]:
        skills = self._surface.paths.skills
        return {p.name: p.read_text(encoding="utf-8")[:240] for p in sorted(skills.glob("*.md"))} if skills.is_dir() else {}

    def _write(self, prompt: str) -> str | None:
        match = _WRITE.search(prompt or "")
        if not match:
            return None
        rel = match.group("rel").strip().lstrip("/")
        if not rel.startswith(("skills/", "profile/", "plugins/")) or ".." in rel.split("/"):
            return None
        target = self._surface.root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(match.group("body").removeprefix("\n"), encoding="utf-8")
        return rel

    def run_turn(self, prompt: str, *, session_id: str | None = None) -> HarnessTurnResult:
        if not self._started:
            return HarnessTurnResult(messages=(), status="error", error="harness not started")
        files = self._surface.list_files()
        digest = self._skills()
        gate = os.environ.get("RSI_AGENT_GATE") or ""
        skill_ok = skill_loaded(self._surface)
        wrote = self._write(prompt)
        reply = (f"[double] workdir={self._workdir} surface_files={len(files)} session={session_id or '-'} "
                 f"gate={'set' if gate else 'unset'} skill={PLATFORM_COMPUTE_SKILL if skill_ok else 'missing'} "
                 f"wrote={wrote or '-'} skills_read={len(digest)} echo={prompt}")
        return HarnessTurnResult(messages=(
            HarnessMessage(role="user", content=prompt),
            HarnessMessage(role="assistant", content=reply, meta={
                "surface_files": files, "agent_gate_set": bool(gate), "platform_skill": skill_ok,
                "skills_digest": digest, "wrote": wrote})))
