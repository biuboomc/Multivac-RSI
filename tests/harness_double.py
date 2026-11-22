"""Test-only harness adapter.

Registered as engine ``double`` by the autouse fixture in ``conftest.py`` so
kernel, executor and surface plumbing can be exercised without a model.  It
is not part of the product: production harnesses are the real engines in
``multivac_rsi.runner.engines``.

``[[WRITE:skills/x.md]]body[[/WRITE]]`` in a prompt plays the role of an
agent editing its own surface with a tool: the file is written after this
turn lists the surface, so the next turn must pick it up from disk.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Mapping

from multivac_rsi.runner.harness import HarnessCapabilities, HarnessMessage, HarnessTurnResult, require_open_source
from multivac_rsi.runner.skills import PLATFORM_COMPUTE_SKILL, seed_platform_skills, skill_loaded
from multivac_rsi.runner.workspace import HarnessSurface

ENGINE = "double"
_WRITE = re.compile(r"\[\[WRITE:(?P<rel>[^\]]+)\]\](?P<body>.*?)\[\[/WRITE\]\]", re.DOTALL)


class _NeedsPtyOfWhatItDoubles:
    """``needs_pty`` read off the engine a double stands in for.

    Not a constant, because the question a double has to answer is whether the
    thing it stands in for needs a terminal: ``opencode`` and ``pi`` do, and a
    double over either of them is as terminal-driven as they are.  This class
    declared nothing at all, so the registry read the base default ``False``
    for it, and the one check that holds a run configuration to granting
    ``pseudo_terminal_devices`` had to reach for it through ``getattr(cls,
    'needs_pty', False)`` -- which reads the same ``False`` for a class that
    declares nothing as for one that declares ``False``.  A double over a
    terminal-driven engine would have been missed as the second, and the
    worker would have failed its first turn with ``out of pty devices``, which
    is Landlock refusing ``/dev/ptmx`` and names neither the device nor the
    boundary.

    A descriptor rather than a ``property`` because the registry reads
    declarations off the *class* (:meth:`multivac_rsi.harness_engine.HarnessEngine.
    describe` does ``getattr(engine_class, "needs_pty", False)``), and a
    ``property`` object reached that way is truthy, so every double would
    claim to need a terminal.
    """

    def __get__(self, instance, owner):
        name = getattr(owner if instance is None else type(instance), "doubles", None)
        if not name or name == ENGINE:
            # The plain double runs no engine: it answers in-process and
            # starts no subprocess at all, so it needs no terminal.
            return False
        from multivac_rsi.harness_engine import harness_engine_classes

        return bool(getattr(harness_engine_classes().get(name), "needs_pty", False))


class DoubleHarness:
    # Seeded the platform skills like the real CLI engines, which is what the
    # surface assertions below read back.
    platform_skills = True
    #: The engine id this double stands in for, when it stands in for one.
    #: ``None`` is the plain double, which stands in for no engine.
    doubles: str | None = None
    #: Whatever ``doubles`` needs -- see :class:`_NeedsPtyOfWhatItDoubles`.
    needs_pty = _NeedsPtyOfWhatItDoubles()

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
