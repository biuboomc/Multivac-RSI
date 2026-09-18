"""Platform-owned skills seeded into harness surfaces.

Product Option A: the main agent (model + harness) requests machines itself
via ``rsiplat lease|wait|connect|release``. This module seeds a loadable
skill that teaches that flow into engine surfaces (at least stub / opencode).
"""

from __future__ import annotations

from pathlib import Path

from rsiplat.runner.workspace import HarnessSurface

PLATFORM_COMPUTE_SKILL = "rsiplat-compute.md"
_SKILL_ENGINES = frozenset({"stub", "opencode", "codex"})


def platform_skill_source_path() -> Path:
    return Path(__file__).resolve().parent / "skills_data" / PLATFORM_COMPUTE_SKILL


def load_platform_compute_skill() -> str:
    """Return the rsiplat-compute skill markdown (raises if packaged file missing)."""
    path = platform_skill_source_path()
    return path.read_text(encoding="utf-8")


def seed_platform_skills(surface: HarnessSurface, *, force: bool = False) -> list[Path]:
    """Seed platform skills into ``harness/<engine>/skills/``.

    Currently seeds ``rsiplat-compute.md`` for stub / opencode / codex surfaces.
    Returns paths written or already present. Idempotent unless ``force``.
    """
    if surface.engine not in _SKILL_ENGINES:
        return []
    surface.ensure()
    dest = surface.paths.skills / PLATFORM_COMPUTE_SKILL
    if force or not dest.is_file():
        dest.write_text(load_platform_compute_skill(), encoding="utf-8")
    return [dest]


def skill_loaded(surface: HarnessSurface, name: str = PLATFORM_COMPUTE_SKILL) -> bool:
    """True if ``skills/<name>`` exists on the surface."""
    return (surface.paths.skills / name).is_file()


__all__ = [
    "PLATFORM_COMPUTE_SKILL",
    "load_platform_compute_skill",
    "platform_skill_source_path",
    "seed_platform_skills",
    "skill_loaded",
]
