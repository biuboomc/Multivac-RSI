"""Agent-facing mutable workspace snapshots under ``<workspace>/.rsi/snapshots``."""
from __future__ import annotations

import json
import os
import re
import shutil
import stat
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROTECTED_TOP_LEVEL: frozenset[str] = frozenset({
    ".rsi",
    ".home",
    ".codex",
    ".xdg",
    ".rsi-harness",
    ".rsi-last-message.txt",
    "eval",
    "adapters",
    "layer",
    "harness",
    "mount_space",
    "observations",
})

DEFAULT_MAX_SNAPSHOTS = 20
DEFAULT_MAX_SNAPSHOT_BYTES = 256 * 1024 * 1024
DEFAULT_MAX_TOTAL_BYTES = 1024 * 1024 * 1024
DEFAULT_MAX_FILES = 10_000

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def validate_snapshot_name(name: str) -> str:
    if (
        not isinstance(name, str)
        or not name
        or name in {".", "..", ".meta"}
        or name.startswith(".tmp-")
        or ".." in name
        or "/" in name
        or "\\" in name
        or "\x00" in name
        or not _NAME_RE.fullmatch(name)
    ):
        raise ValueError(f"invalid snapshot name: {name!r}")
    return name


def _check_workspace(workspace: Path) -> Path:
    ws = Path(workspace)
    if ws.is_symlink():
        raise PermissionError("workspace path must not be a symlink")
    if not ws.exists():
        raise FileNotFoundError(f"workspace does not exist: {ws}")
    if not ws.is_dir():
        raise ValueError(f"workspace is not a directory: {ws}")
    return ws


def _snapshots_paths(ws: Path, *, create: bool = False) -> tuple[Path, Path]:
    rsi_dir = ws / ".rsi"
    snaps_dir = rsi_dir / "snapshots"
    meta_dir = snaps_dir / ".meta"
    for candidate in (rsi_dir, snaps_dir, meta_dir):
        if candidate.is_symlink():
            raise PermissionError(f"snapshot storage path must not be a symlink: {candidate}")
    if create:
        rsi_dir.mkdir(exist_ok=True)
        snaps_dir.mkdir(exist_ok=True)
        meta_dir.mkdir(exist_ok=True)
        for candidate in (rsi_dir, snaps_dir, meta_dir):
            if candidate.is_symlink() or not candidate.is_dir():
                raise PermissionError(f"invalid snapshot storage directory: {candidate}")
    ws_resolved = ws.resolve()
    for candidate in (rsi_dir, snaps_dir, meta_dir):
        if candidate.exists() and not candidate.resolve().is_relative_to(ws_resolved):
            raise PermissionError(f"snapshot storage escapes workspace: {candidate}")
    return snaps_dir, meta_dir


def _rmtree_safe(path: Path) -> None:
    if path.is_symlink():
        raise PermissionError(f"refusing to remove symlinked snapshot directory: {path}")
    if not path.exists():
        return
    if path.is_dir():
        os.chmod(path, stat.S_IMODE(path.lstat().st_mode) | 0o700)
        for dirpath, dirnames, _filenames in os.walk(path, topdown=True, followlinks=False):
            kept: list[str] = []
            for name in dirnames:
                sub = Path(dirpath) / name
                if sub.is_symlink():
                    continue
                os.chmod(sub, stat.S_IMODE(sub.lstat().st_mode) | 0o700)
                kept.append(name)
            dirnames[:] = kept
    shutil.rmtree(path)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    if path.is_symlink():
        raise PermissionError(f"refusing to overwrite symlink: {path}")
    raw = (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", suffix=".json", dir=path.parent)
    tmp_path = Path(tmp_name)
    closed = False
    try:
        os.fchmod(fd, 0o644)
        with os.fdopen(fd, "wb") as stream:
            closed = True
            stream.write(raw)
            stream.flush()
        os.replace(tmp_path, path)
    finally:
        if not closed:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _copy_file_with_mode(src: Path, dst: Path, mode: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-copy-", dir=dst.parent)
    tmp_path = Path(tmp_name)
    closed = False
    try:
        with src.open("rb") as reader, os.fdopen(fd, "wb") as writer:
            closed = True
            shutil.copyfileobj(reader, writer, length=65_536)
            writer.flush()
        os.chmod(tmp_path, mode & 0o777)
        os.replace(tmp_path, dst)
    finally:
        if not closed:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_path.exists():
            try:
                os.chmod(tmp_path, 0o600)
                tmp_path.unlink()
            except OSError:
                pass


def _iter_workspace_mutable_files(ws: Path) -> tuple[list[tuple[str, Path, os.stat_result]], list[str]]:
    ws_resolved = ws.resolve()
    files: list[tuple[str, Path, os.stat_result]] = []
    skipped_symlinks: list[str] = []

    def _walk(directory: Path) -> None:
        entries = sorted(os.scandir(directory), key=lambda e: e.name)
        for entry in entries:
            if directory == ws and entry.name in PROTECTED_TOP_LEVEL:
                continue
            entry_path = Path(entry.path)
            st = entry_path.lstat()
            if stat.S_ISLNK(st.st_mode):
                skipped_symlinks.append(entry_path.relative_to(ws).as_posix())
                continue
            resolved = entry_path.resolve()
            if not resolved.is_relative_to(ws_resolved):
                raise PermissionError(f"workspace entry escapes root: {entry_path}")
            if stat.S_ISDIR(st.st_mode):
                _walk(entry_path)
            elif stat.S_ISREG(st.st_mode):
                files.append((entry_path.relative_to(ws).as_posix(), entry_path, st))

    _walk(ws)
    return files, skipped_symlinks


def _collect_snapshot_files(snap_dir: Path) -> list[tuple[str, Path, os.stat_result]]:
    snap_resolved = snap_dir.resolve()
    files: list[tuple[str, Path, os.stat_result]] = []

    def _walk(directory: Path) -> None:
        for entry in sorted(os.scandir(directory), key=lambda e: e.name):
            entry_path = Path(entry.path)
            st = entry_path.lstat()
            if stat.S_ISLNK(st.st_mode):
                raise PermissionError(f"snapshot contains forbidden symlink: {entry_path.relative_to(snap_dir)}")
            resolved = entry_path.resolve()
            if not resolved.is_relative_to(snap_resolved):
                raise PermissionError(f"snapshot entry escapes snapshot directory: {entry_path}")
            rel = entry_path.relative_to(snap_dir)
            if rel.parts and rel.parts[0] in PROTECTED_TOP_LEVEL:
                raise PermissionError(f"snapshot contains protected top-level path: {rel.parts[0]}")
            if stat.S_ISDIR(st.st_mode):
                _walk(entry_path)
            elif stat.S_ISREG(st.st_mode):
                files.append((rel.as_posix(), entry_path, st))
            else:
                raise ValueError(f"snapshot contains unsupported entry type: {rel}")

    _walk(snap_dir)
    return files


def _read_snapshot_meta(snaps_dir: Path, meta_dir: Path, name: str) -> dict[str, Any]:
    snap_dir = snaps_dir / name
    meta_path = meta_dir / f"{name}.json"
    if snap_dir.is_symlink() or meta_path.is_symlink():
        raise PermissionError(f"snapshot path must not be a symlink: {name}")
    if meta_path.is_file():
        try:
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return {
                    "name": str(raw.get("name") or name),
                    "created_at": str(raw.get("created_at") or ""),
                    "note": str(raw.get("note") or ""),
                    "files": int(raw.get("files") or 0),
                    "bytes": int(raw.get("bytes") or 0),
                }
        except (OSError, ValueError, TypeError):
            pass
    files = _collect_snapshot_files(snap_dir)
    return {
        "name": name,
        "created_at": "",
        "note": "",
        "files": len(files),
        "bytes": sum(st.st_size for _, _, st in files),
    }


def list_snapshots(workspace: Path) -> dict[str, Any]:
    ws = _check_workspace(workspace)
    snaps_dir, meta_dir = _snapshots_paths(ws, create=False)
    if not snaps_dir.exists():
        return {"snapshots": [], "count": 0, "total_bytes": 0}
    if not snaps_dir.is_dir():
        raise ValueError(f"snapshot storage is not a directory: {snaps_dir}")
    rows: list[dict[str, Any]] = []
    for entry in sorted(os.scandir(snaps_dir), key=lambda e: e.name):
        if entry.name == ".meta" or entry.name.startswith(".tmp-"):
            continue
        entry_path = Path(entry.path)
        if entry_path.is_symlink():
            raise PermissionError(f"snapshot entry must not be a symlink: {entry.name}")
        if entry_path.is_dir():
            validate_snapshot_name(entry.name)
            rows.append(_read_snapshot_meta(snaps_dir, meta_dir, entry.name))
    return {
        "snapshots": rows,
        "count": len(rows),
        "total_bytes": sum(int(r["bytes"]) for r in rows),
    }


def create_snapshot(
    workspace: Path,
    name: str,
    *,
    force: bool = False,
    note: str = "",
    max_snapshots: int = DEFAULT_MAX_SNAPSHOTS,
    max_snapshot_bytes: int = DEFAULT_MAX_SNAPSHOT_BYTES,
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES,
    max_files: int = DEFAULT_MAX_FILES,
) -> dict[str, Any]:
    snap_name = validate_snapshot_name(name)
    ws = _check_workspace(workspace)
    snaps_dir, meta_dir = _snapshots_paths(ws, create=True)
    target_dir = snaps_dir / snap_name
    meta_path = meta_dir / f"{snap_name}.json"
    if target_dir.is_symlink() or meta_path.is_symlink():
        raise PermissionError(f"snapshot target must not be a symlink: {snap_name}")
    exists = target_dir.exists() or meta_path.exists()
    if exists and not force:
        raise FileExistsError(f"snapshot {snap_name!r} already exists")

    existing = list_snapshots(ws)["snapshots"]
    other_rows = [row for row in existing if row["name"] != snap_name]
    if len(other_rows) >= max_snapshots:
        raise ValueError(f"snapshot count cap reached (max_snapshots={max_snapshots})")

    files, skipped_symlinks = _iter_workspace_mutable_files(ws)
    if len(files) > max_files:
        raise ValueError(f"workspace file count exceeds cap ({len(files)} > max_files={max_files})")
    total_bytes = sum(st.st_size for _, _, st in files)
    if total_bytes > max_snapshot_bytes:
        raise ValueError(
            f"snapshot size exceeds cap ({total_bytes} > max_snapshot_bytes={max_snapshot_bytes})"
        )
    other_bytes = sum(int(row["bytes"]) for row in other_rows)
    if other_bytes + total_bytes > max_total_bytes:
        raise ValueError(
            f"total snapshot storage exceeds cap ({other_bytes + total_bytes} > max_total_bytes={max_total_bytes})"
        )

    note_str = str(note or "")
    created_at = _now_iso()
    staging_dir = snaps_dir / f".tmp-{uuid.uuid4().hex}"
    old_dir: Path | None = None
    staging_dir.mkdir(parents=False, exist_ok=False)
    try:
        for rel, src_path, st in files:
            _copy_file_with_mode(src_path, staging_dir / rel, st.st_mode)
        meta_payload = {
            "name": snap_name,
            "created_at": created_at,
            "note": note_str,
            "files": len(files),
            "bytes": total_bytes,
            "skipped_symlinks": len(skipped_symlinks),
        }
        if target_dir.exists():
            old_dir = snaps_dir / f".tmp-old-{uuid.uuid4().hex}"
            os.replace(target_dir, old_dir)
        os.replace(staging_dir, target_dir)
        _atomic_write_json(meta_path, meta_payload)
        if old_dir is not None and old_dir.exists():
            _rmtree_safe(old_dir)
    except BaseException:
        if old_dir is not None and old_dir.exists():
            try:
                if target_dir.exists():
                    _rmtree_safe(target_dir)
                os.replace(old_dir, target_dir)
            except OSError:
                pass
        if staging_dir.exists():
            _rmtree_safe(staging_dir)
        raise

    return {
        "name": snap_name,
        "created_at": created_at,
        "note": note_str,
        "files": len(files),
        "bytes": total_bytes,
        "skipped_symlinks": len(skipped_symlinks),
    }


def _ensure_mutable_dir_writable(directory: Path, ws: Path) -> None:
    if directory == ws or directory.is_symlink():
        return
    try:
        rel = directory.relative_to(ws)
    except ValueError:
        return
    if not rel.parts or rel.parts[0] in PROTECTED_TOP_LEVEL:
        return
    st = directory.lstat()
    if stat.S_ISDIR(st.st_mode) and (st.st_mode & 0o700) != 0o700:
        os.chmod(directory, (st.st_mode & 0o777) | 0o700)


def _ensure_parent_dirs_no_symlink(ws: Path, rel_parent: Path) -> None:
    cursor = ws
    for part in rel_parent.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise PermissionError(f"refusing to traverse symlink during checkout: {cursor.relative_to(ws)}")
        if cursor.exists() and not cursor.is_dir():
            _ensure_mutable_dir_writable(cursor.parent, ws)
            cursor.unlink()
        if cursor.exists() and cursor.is_dir():
            _ensure_mutable_dir_writable(cursor, ws)
        cursor.mkdir(exist_ok=True)
        _ensure_mutable_dir_writable(cursor, ws)


def checkout_snapshot(workspace: Path, name: str) -> dict[str, Any]:
    snap_name = validate_snapshot_name(name)
    ws = _check_workspace(workspace)
    snaps_dir, _ = _snapshots_paths(ws, create=False)
    if not snaps_dir.exists():
        raise FileNotFoundError(f"snapshot {snap_name!r} not found")
    snap_dir = snaps_dir / snap_name
    if snap_dir.is_symlink():
        raise PermissionError(f"snapshot path must not be a symlink: {snap_name}")
    if not snap_dir.exists():
        raise FileNotFoundError(f"snapshot {snap_name!r} not found")
    if not snap_dir.is_dir():
        raise ValueError(f"snapshot path is not a directory: {snap_name}")
    if not snap_dir.resolve().is_relative_to(snaps_dir.resolve()):
        raise PermissionError(f"snapshot path escapes snapshots directory: {snap_name}")

    snap_files = _collect_snapshot_files(snap_dir)
    wanted_rels = {rel for rel, _, _ in snap_files}

    current_files, skipped_symlinks = _iter_workspace_mutable_files(ws)
    removed_files = 0
    for rel, file_path, _ in current_files:
        if rel not in wanted_rels:
            if file_path.is_symlink():
                continue
            _ensure_mutable_dir_writable(file_path.parent, ws)
            file_path.unlink()
            removed_files += 1

    # Prune empty mutable directories bottom-up (never touching protected roots or symlinks).
    for entry in sorted(os.scandir(ws), key=lambda e: e.name):
        if entry.name in PROTECTED_TOP_LEVEL:
            continue
        top = Path(entry.path)
        if top.is_symlink() or not top.is_dir():
            continue
        for root, dirs, files in os.walk(top, topdown=False, followlinks=False):
            root_path = Path(root)
            if root_path.is_symlink():
                continue
            if not any(True for _ in os.scandir(root_path)):
                _ensure_mutable_dir_writable(root_path.parent, ws)
                _ensure_mutable_dir_writable(root_path, ws)
                root_path.rmdir()

    restored_files = 0
    checkout_skipped_symlinks = len(skipped_symlinks)
    for rel, src_path, st in snap_files:
        rel_path = Path(rel)
        if rel_path.parent != Path("."):
            _ensure_parent_dirs_no_symlink(ws, rel_path.parent)
        dst = ws / rel_path
        if dst.is_symlink():
            checkout_skipped_symlinks += 1
            continue
        _ensure_mutable_dir_writable(dst.parent, ws)
        if dst.exists() and dst.is_dir():
            _rmtree_safe(dst)
        _copy_file_with_mode(src_path, dst, st.st_mode)
        restored_files += 1

    return {
        "checked_out": snap_name,
        "restored_files": restored_files,
        "removed_files": removed_files,
        "skipped_symlinks": checkout_skipped_symlinks,
    }


def delete_snapshot(workspace: Path, name: str) -> dict[str, Any]:
    snap_name = validate_snapshot_name(name)
    ws = _check_workspace(workspace)
    snaps_dir, meta_dir = _snapshots_paths(ws, create=False)
    snap_dir = snaps_dir / snap_name
    meta_path = meta_dir / f"{snap_name}.json"
    if snap_dir.is_symlink() or meta_path.is_symlink():
        raise PermissionError(f"snapshot path must not be a symlink: {snap_name}")
    if not snap_dir.exists() and not meta_path.exists():
        raise FileNotFoundError(f"snapshot {snap_name!r} not found")
    if snap_dir.exists():
        if not snap_dir.is_dir():
            raise ValueError(f"snapshot path is not a directory: {snap_name}")
        _rmtree_safe(snap_dir)
    if meta_path.exists():
        meta_path.unlink()
    return {"deleted": snap_name}


__all__ = [
    "DEFAULT_MAX_FILES",
    "DEFAULT_MAX_SNAPSHOTS",
    "DEFAULT_MAX_SNAPSHOT_BYTES",
    "DEFAULT_MAX_TOTAL_BYTES",
    "PROTECTED_TOP_LEVEL",
    "checkout_snapshot",
    "create_snapshot",
    "delete_snapshot",
    "list_snapshots",
    "validate_snapshot_name",
]
