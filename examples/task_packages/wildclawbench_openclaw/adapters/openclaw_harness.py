"""The sealed layout for an OpenClaw target-Agent harness.

WildClawBench calls a submitted workspace a "lobster".  It is not merely an
``AGENTS.md`` file: OpenClaw reads workspace instructions, installed skills
and optional lifecycle hooks from different locations in its home directory.
This module gives that harness a small, deterministic on-disk contract before
an evaluator copies it into an isolated OpenClaw container.

The contract intentionally excludes OpenClaw's mutable configuration and
auth-profile files.  An evaluator, not a candidate, supplies the model
provider and its short-lived proxy credential.  Candidate files are all UTF-8
text so a workspace cannot hide credentials or an opaque executable payload in
the artifact that later generations promote.
"""
from __future__ import annotations

import stat
from pathlib import Path, PurePosixPath
import re


WORKSPACE_DOCUMENTS = frozenset({"AGENTS.md", "SOUL.md", "TOOLS.md", "USER.md", "MEMORY.md"})
"""Allowed files directly under a candidate root."""

WORKSPACE_DIRECTORIES = frozenset({"memory", "skills", "hooks"})
"""Allowed directories directly under a candidate root."""

WORKSPACE_REQUIRED_DOCUMENT = "AGENTS.md"
WORKSPACE_MAX_FILES = 1_024
WORKSPACE_MAX_BYTES = 8 << 20
WORKSPACE_MAX_FILE_BYTES = 1 << 20
WORKSPACE_MAX_DEPTH = 8

_COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_TEXT_SUFFIXES = frozenset({
    ".bash", ".cjs", ".cfg", ".css", ".csv", ".html", ".ini", ".js", ".json", ".md", ".mjs",
    ".py", ".sh", ".svg", ".toml", ".ts", ".txt", ".xml", ".yaml", ".yml",
})


def _fail(message: str, relative: str | None = None) -> None:
    suffix = "" if relative is None else ": " + relative
    raise ValueError("OpenClaw harness " + message + suffix)


def _safe_component(value: str, *, relative: str) -> None:
    if not _COMPONENT.fullmatch(value) or value in {".", ".."}:
        _fail("has an unsafe path component", relative)


def _valid_directory(parts: tuple[str, ...], *, relative: str) -> None:
    top = parts[0]
    if top not in WORKSPACE_DIRECTORIES:
        _fail("may contain only workspace documents, memory/, skills/, and hooks/", relative)
    if len(parts) == 1:
        return
    if top == "memory":
        if len(parts) > 3:
            _fail("memory/ may be at most two levels deep", relative)
        for part in parts[1:]:
            _safe_component(part, relative=relative)
        return
    # A skill/hook is one named bundle.  Its descendants may hold references
    # and source files, but a second anonymous bundle would make the surface
    # ambiguous to OpenClaw.
    _safe_component(parts[1], relative=relative)
    for part in parts[2:]:
        _safe_component(part, relative=relative)


def _valid_file(parts: tuple[str, ...], *, relative: str) -> None:
    if len(parts) == 1:
        if parts[0] not in WORKSPACE_DOCUMENTS:
            _fail("may contain only documented root files", relative)
        return
    _valid_directory(parts[:-1], relative=relative)
    top = parts[0]
    name = parts[-1]
    _safe_component(name, relative=relative)
    if top == "memory":
        if Path(name).suffix.lower() not in {".json", ".md", ".txt"}:
            _fail("memory files must be .md, .txt, or .json", relative)
        return
    if Path(name).suffix.lower() not in _TEXT_SUFFIXES:
        _fail("skill and hook files must be recognized text files", relative)


def validate_openclaw_harness(path: str | Path) -> list[str]:
    """Validate an OpenClaw target-Agent harness and return its files.

    The caller owns freezing the returned directory.  This function is used
    both before submission and again by a Host-side scorer, so an Agent cannot
    cause a promoted candidate to acquire configuration, links, or a secret
    file between those two boundaries.
    """
    root = Path(path)
    if root.is_symlink() or not root.is_dir():
        _fail("must be a directory")

    files: list[str] = []
    total = 0
    skill_roots: set[str] = set()
    hook_roots: set[str] = set()
    skill_entrypoints: set[str] = set()
    hook_entrypoints: set[str] = set()
    for item in sorted(root.rglob("*")):
        relative = item.relative_to(root).as_posix()
        parts = PurePosixPath(relative).parts
        if len(parts) > WORKSPACE_MAX_DEPTH:
            _fail("is nested too deeply", relative)
        mode = item.lstat().st_mode
        if stat.S_ISLNK(mode):
            _fail("may not contain links", relative)
        if stat.S_ISDIR(mode):
            _valid_directory(parts, relative=relative)
            if len(parts) == 2 and parts[0] == "skills":
                skill_roots.add(parts[1])
            if len(parts) == 2 and parts[0] == "hooks":
                hook_roots.add(parts[1])
            continue
        if not stat.S_ISREG(mode):
            _fail("may not contain special files", relative)
        _valid_file(parts, relative=relative)
        size = item.stat().st_size
        if size > WORKSPACE_MAX_FILE_BYTES:
            _fail("has a file above its size limit", relative)
        total += size
        if total > WORKSPACE_MAX_BYTES:
            _fail("exceeds its total size limit")
        if len(files) >= WORKSPACE_MAX_FILES:
            _fail("exceeds its file-count limit")
        try:
            text = item.read_text(encoding="utf-8")
        except UnicodeDecodeError as error:
            raise ValueError("OpenClaw harness files must be UTF-8 text: " + relative) from error
        if "\0" in text:
            _fail("may not contain NUL bytes", relative)
        if len(parts) == 3 and parts[:1] == ("skills",) and parts[-1] == "SKILL.md":
            skill_entrypoints.add(parts[1])
        if len(parts) == 3 and parts[:1] == ("hooks",) and parts[-1] == "HOOK.md":
            hook_entrypoints.add(parts[1])
        files.append(relative)
    if WORKSPACE_REQUIRED_DOCUMENT not in files:
        _fail("requires AGENTS.md")
    missing_skills = sorted(skill_roots - skill_entrypoints)
    if missing_skills:
        _fail("each skills/<name>/ directory requires SKILL.md", "skills/" + missing_skills[0])
    missing_hooks = sorted(hook_roots - hook_entrypoints)
    if missing_hooks:
        _fail("each hooks/<name>/ directory requires HOOK.md", "hooks/" + missing_hooks[0])
    return files


def openclaw_harness_manifest(path: str | Path) -> dict[str, object]:
    """A value-free target-harness manifest for evaluator evidence."""
    root = Path(path)
    files = validate_openclaw_harness(root)
    return {"files": files, "size_bytes": sum((root / name).stat().st_size for name in files)}


# The names below remain an implementation-compatibility alias for callers
# that speak OpenClaw's own "workspace" terminology.  They are not RSI
# subjects: platform self-iteration calls this an ``openclaw`` harness runtime.
validate_openclaw_workspace = validate_openclaw_harness
openclaw_workspace_manifest = openclaw_harness_manifest
