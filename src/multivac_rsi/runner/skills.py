"""Platform-owned skills seeded into harness surfaces.

Product Option A: the main agent (model + harness) requests machines itself
via ``multivac-rsi lease|wait|connect|release``. Eval / observe / iterate are
optional skills — Host does not force those steps.
"""

from __future__ import annotations

from pathlib import Path

from multivac_rsi.runner.workspace import HarnessSurface

PLATFORM_SKILLS: tuple[str, ...] = (
    "multivac-rsi-compute.md",
    "multivac-rsi-eval.md",
    "multivac-rsi-observe.md",
    "multivac-rsi-iterate.md",
    "multivac-rsi-startup.md",
)
PLATFORM_COMPUTE_SKILL = PLATFORM_SKILLS[0]
PLATFORM_STARTUP_SKILL = "multivac-rsi-startup.md"


def _skill_engines() -> frozenset[str]:
    """Engines whose surface the packaged platform skills are seeded into.

    Off the one harness registry: this was a set of engine names here, which
    an added engine was silently missing from.  Resolved on use, because the
    engines import this module and would otherwise import it in a cycle.
    """
    from multivac_rsi.harness_engine import harness_engines

    return frozenset(name for name, engine in harness_engines().items() if engine.platform_skills)

_SKILLS_DIR = Path(__file__).resolve().parent / "skills_data"


def platform_skill_source_path(name: str = PLATFORM_COMPUTE_SKILL) -> Path:
    return _SKILLS_DIR / name


def load_platform_skill(name: str) -> str:
    """Return a packaged skill markdown (raises if missing)."""
    path = platform_skill_source_path(name)
    return path.read_text(encoding="utf-8")


def load_platform_compute_skill() -> str:
    """Return the multivac-rsi-compute skill markdown (raises if packaged file missing)."""
    return load_platform_skill(PLATFORM_COMPUTE_SKILL)


def seed_platform_skills(surface: HarnessSurface, *, force: bool = False) -> list[Path]:
    """Seed platform skills into ``harness/<engine>/skills/``.

    Seeds operation skills for every engine that declares ``platform_skills``.
    Returns paths written or already present. Idempotent unless ``force``.
    """
    if surface.engine not in _skill_engines():
        return []
    surface.ensure()
    written: list[Path] = []
    for name in PLATFORM_SKILLS:
        dest = surface.paths.skills / name
        if force or not dest.is_file():
            dest.write_text(load_platform_skill(name), encoding="utf-8")
        written.append(dest)
    return written


def seed_discoverable_skills(root: Path, *, force: bool = False) -> list[Path]:
    """Copy frontmatter skills as flat ``<name>.md`` into a harness skill root.

    The first-turn prompt inlines ``multivac-rsi-startup`` with its frontmatter, so
    models call the harness skill tool by that name; the root must resolve it.
    Skills without ``name``/``description`` frontmatter are not discoverable.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name in PLATFORM_SKILLS:
        text = load_platform_skill(name)
        if not text.startswith("---\n"):
            continue
        dest = root / name
        if force or not dest.is_file():
            dest.write_text(text, encoding="utf-8")
        written.append(dest)
    return written


def seed_workspace_skill_docs(workspace: Path, *, force: bool = True) -> list[Path]:
    """Copy optional skills into ``<workspace>/docs/skill/`` (agent-visible)."""
    dest_dir = Path(workspace) / "docs" / "skill"
    dest_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name in PLATFORM_SKILLS:
        dest = dest_dir / name
        if force or not dest.is_file():
            dest.write_text(load_platform_skill(name), encoding="utf-8")
        written.append(dest)
    return written


def skill_loaded(surface: HarnessSurface, name: str = PLATFORM_COMPUTE_SKILL) -> bool:
    """True if ``skills/<name>`` exists on the surface."""
    return (surface.paths.skills / name).is_file()


__all__ = [
    "PLATFORM_COMPUTE_SKILL",
    "PLATFORM_STARTUP_SKILL",
    "PLATFORM_SKILLS",
    "load_platform_compute_skill",
    "load_platform_skill",
    "platform_skill_source_path",
    "seed_discoverable_skills",
    "seed_platform_skills",
    "seed_workspace_skill_docs",
    "skill_loaded",
]
