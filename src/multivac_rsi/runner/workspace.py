"""Iterable harness behavior surface under the work container.

Layout (per engine id)::

    <workdir>/harness/<engine>/          # when platform mount is absent
    <mount_root>/harness/<engine>/       # when mount_root is present (injected)

        profile/          # engine profiles / cordis configs / settings
        plugins/          # plugins / extensions
        skills/           # skills / prompts / playbooks
        state.json        # small runner-owned metadata

Production mount root is ``/workspace/mount_space`` (see ``PLATFORM_MOUNT_ROOT``).
Detection is under test control via the injectable ``mount_root`` argument:
default ``None`` keeps writes at ``workdir/harness/<engine>`` so unit tests on
a machine that happens to have ``/workspace/mount_space`` are not redirected.
Pass an existing directory (temp stand-in or the production path) to opt in.

``RSI_HARNESS`` selects which *engine* binary/SDK to talk to; this tree is
what the agent may edit across RSI cycles. Snapshot/restore is plain bytes
(tar) so Host Archive / ArtifactStore can persist it without image rebuilds.
"""

from __future__ import annotations

import io
import inspect
import json
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from multivac_rsi.generation import PLATFORM_MOUNT_ROOT

SURFACE_DIRS = ("profile", "plugins", "skills")


@dataclass(frozen=True)
class HarnessSurfacePaths:
    root: Path
    profile: Path
    plugins: Path
    skills: Path
    state: Path


def resolve_harness_base(workdir: Path, *, mount_root: Path | str | None = None) -> Path:
    """Return the harness parent directory.

    * ``mount_root`` is injectable; production default to pass is
      ``PLATFORM_MOUNT_ROOT`` (``/workspace/mount_space``).
    * When ``mount_root`` is set *and* that path is an existing directory,
      return ``<mount_root>/harness``.
    * Otherwise return ``<workdir>/harness`` (default for unit tests).
    """
    if mount_root is not None:
        mr = Path(mount_root)
        if mr.is_dir():
            return mr / "harness"
    return Path(workdir) / "harness"


class HarnessSurface:
    """Manage one engine's editable behavior tree inside a workdir."""

    def __init__(
        self,
        workdir: Path,
        engine: str,
        *,
        mount_root: Path | str | None = None,
    ):
        self.engine = (engine or "").strip().lower()
        if not self.engine:
            raise ValueError("harness surface requires an engine id")
        self.workdir = Path(workdir)
        # Injectable; default None → workdir/harness (safe for unit tests).
        # Production callers pass PLATFORM_MOUNT_ROOT (/workspace/mount_space).
        self.mount_root = Path(mount_root) if mount_root is not None else None
        self._harness_base = resolve_harness_base(self.workdir, mount_root=self.mount_root)
        self.root = self._harness_base / self.engine
        self.paths = HarnessSurfacePaths(
            root=self.root,
            profile=self.root / "profile",
            plugins=self.root / "plugins",
            skills=self.root / "skills",
            state=self.root / "state.json",
        )

    def ensure(self) -> HarnessSurfacePaths:
        for d in (self.paths.profile, self.paths.plugins, self.paths.skills):
            d.mkdir(parents=True, exist_ok=True)
        if not self.paths.state.exists():
            self.write_state({"engine": self.engine, "created_at": time.time(), "notes": []})
        # Seed README so the tree is never empty / mysterious.
        readme = self.root / "README.md"
        if not readme.exists():
            readme.write_text(
                f"# harness/{self.engine}\n\n"
                "Editable behavior surface for this open-source engine.\n"
                "Agent may modify `profile/`, `plugins/`, and `skills/`.\n"
                "Engine binary selection is via RSI_HARNESS; do not require image rebuilds to iterate.\n",
                encoding="utf-8",
            )
        return self.paths

    def write_state(self, data: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.paths.state.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def read_state(self) -> dict:
        if not self.paths.state.exists():
            return {}
        return json.loads(self.paths.state.read_text(encoding="utf-8"))

    def list_files(self) -> list[str]:
        if not self.root.exists():
            return []
        out: list[str] = []
        for p in sorted(self.root.rglob("*")):
            if p.is_file():
                out.append(str(p.relative_to(self.root)).replace("\\", "/"))
        return out

    def snapshot_tar_bytes(self) -> bytes:
        """Pack the surface into a tar.gz byte blob for Archive/ArtifactStore."""
        self.ensure()
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            tar.add(self.root, arcname=self.engine)
        return buf.getvalue()

    def restore_tar_bytes(self, blob: bytes) -> None:
        """Replace this engine's surface from a previous snapshot."""
        if self.root.exists():
            # Remove files but keep parent harness/ dir.
            for p in sorted(self.root.rglob("*"), reverse=True):
                if p.is_file():
                    p.unlink()
                elif p.is_dir():
                    try:
                        p.rmdir()
                    except OSError:
                        pass
        self.root.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO(blob)
        with tarfile.open(fileobj=buf, mode="r:gz") as tar:
            # Safety: only extract under expected engine name prefix.
            for m in tar.getmembers():
                name = m.name.replace("\\", "/")
                if (
                    name.startswith("/")
                    or name.startswith("../")
                    or "/../" in name
                    or ":" in name.split("/", 1)[0]
                    or not (name == self.engine or name.startswith(self.engine + "/"))
                ):
                    raise ValueError(f"refusing unsafe tar member: {name}")
                if not (m.isfile() or m.isdir()):
                    raise ValueError(f"refusing non-file tar member: {name}")
            if "filter" in inspect.signature(tar.extractall).parameters:
                tar.extractall(self._harness_base, filter="data")
            else:  # Python 3.10 on Windows lacks extraction filters.
                tar.extractall(self._harness_base)
        self.ensure()


def ensure_all_surfaces(
    workdir: Path,
    engines: Iterable[str],
    *,
    mount_root: Path | str | None = None,
) -> dict[str, HarnessSurface]:
    out: dict[str, HarnessSurface] = {}
    for eng in engines:
        surf = HarnessSurface(workdir, eng, mount_root=mount_root)
        surf.ensure()
        out[eng] = surf
    return out


__all__ = [
    "SURFACE_DIRS",
    "PLATFORM_MOUNT_ROOT",
    "HarnessSurface",
    "HarnessSurfacePaths",
    "ensure_all_surfaces",
    "resolve_harness_base",
]
