"""Path-jailed snapshot isolation and ImprovementObject staging for upstream RSIHub."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
import difflib
from fnmatch import fnmatchcase
import hashlib
import os
from pathlib import Path
import re
import shutil
import stat
from types import MappingProxyType
from typing import Any

from multivac_rsi.algorithm_library import AlgorithmLibraryError
from multivac_rsi.loop_operations.part_edit import (
    PartEditRefused,
    already_staged,
    declaration_of,
    mutable_part,
    part_path,
    remember_staged,
)

_DRIVE_RE = re.compile(r"^[A-Za-z]:")


@dataclass(frozen=True)
class SnapshotFile:
    """Immutable file bytes captured in a PartSnapshot."""

    content: bytes
    executable: bool = False


def _match_glob(rel_path: str, pattern: str) -> bool:
    if pattern in ("**/*", "**", "*"):
        return True
    if pattern.endswith("/**"):
        prefix = pattern[:-3]
        return rel_path == prefix or rel_path.startswith(prefix + "/")
    if fnmatchcase(rel_path, pattern):
        return True
    if "**/" in pattern:
        suffix = pattern.split("**/", 1)[1]
        if fnmatchcase(rel_path, suffix):
            return True
    return False


def surface_allows(
    rel_path: str,
    *,
    include: Sequence[str],
    exclude: Sequence[str],
) -> bool:
    """Return True iff *rel_path* matches at least one include glob and no exclude glob."""
    if include and not any(_match_glob(rel_path, pat) for pat in include):
        return False
    if exclude and any(_match_glob(rel_path, pat) for pat in exclude):
        return False
    return True


def validate_relative_path(raw_path: Any, *, field: str = "path") -> str:
    """Validate a canonical relative POSIX path, failing closed on traversal or control chars."""
    if not isinstance(raw_path, str):
        raise AlgorithmLibraryError(f"{field} must be a string, got {type(raw_path).__name__}")
    if not raw_path or not raw_path.strip() or raw_path != raw_path.strip():
        raise AlgorithmLibraryError(
            f"{field} must be a non-empty relative path without surrounding whitespace"
        )
    if "\x00" in raw_path or "\r" in raw_path or "\n" in raw_path:
        raise AlgorithmLibraryError(f"{field} contains forbidden control characters: {raw_path!r}")
    if "\\" in raw_path:
        raise AlgorithmLibraryError(
            f"{field} must use POSIX '/' separators, not backslashes: {raw_path!r}"
        )
    if _DRIVE_RE.match(raw_path):
        raise AlgorithmLibraryError(f"{field} must not include a drive prefix: {raw_path!r}")
    if raw_path.startswith("/"):
        raise AlgorithmLibraryError(f"{field} must be relative, not absolute: {raw_path!r}")
    parts = raw_path.split("/")
    if any(seg in ("", ".", "..") for seg in parts):
        raise AlgorithmLibraryError(f"{field} contains forbidden path segment: {raw_path!r}")
    try:
        raw_path.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise AlgorithmLibraryError(f"{field} must be valid UTF-8") from exc
    return raw_path


def resolve_jailed_path(working_dir: Path, raw_path: Any, *, field: str = "path") -> Path:
    """Resolve *raw_path* strictly inside *working_dir*, rejecting any symlink component."""
    rel = validate_relative_path(raw_path, field=field)
    if not isinstance(working_dir, Path):
        working_dir = Path(working_dir)
    if working_dir.is_symlink() or not working_dir.is_dir():
        raise AlgorithmLibraryError("working_dir must be a real directory, not a symlink")
    root = working_dir.resolve()
    cursor = working_dir
    parts = rel.split("/")
    for idx, segment in enumerate(parts):
        cursor = cursor / segment
        try:
            st = cursor.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(st.st_mode):
            raise AlgorithmLibraryError(
                f"refusing symlink component along path {rel!r}: {segment!r}"
            )
        if idx < len(parts) - 1:
            if not stat.S_ISDIR(st.st_mode):
                raise AlgorithmLibraryError(f"parent component is not a directory: {rel!r}")
        else:
            if stat.S_ISDIR(st.st_mode) or not stat.S_ISREG(st.st_mode):
                raise AlgorithmLibraryError(f"target path must be a regular file: {rel!r}")
    resolved = cursor.resolve()
    if resolved == root or not resolved.is_relative_to(root):
        raise AlgorithmLibraryError(f"path escapes working_dir: {rel!r}")
    return cursor


def _existing_part_files(working_dir: Path) -> set[str]:
    """Enumerate existing regular files inside *working_dir* without following symlinks."""
    files: set[str] = set()
    for root, dirs, names in os.walk(working_dir, followlinks=False):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for name in names:
            candidate = Path(root) / name
            try:
                st = candidate.lstat()
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode):
                files.add(candidate.relative_to(working_dir).as_posix())
    return files


def _check_prefix_collisions(paths: Iterable[str]) -> None:
    """Reject any pair of relative paths where one is a directory prefix of another."""
    path_set = set(paths)
    for rel in sorted(path_set):
        parts = rel.split("/")
        for idx in range(1, len(parts)):
            prefix = "/".join(parts[:idx])
            if prefix in path_set:
                raise AlgorithmLibraryError(
                    f"path collision between file {prefix!r} and descendant {rel!r}"
                )


def _reject_symlinks_in_tree(root: Path) -> None:
    """Fail closed with AlgorithmLibraryError if *root* or any entry inside it is a symlink."""
    try:
        root_st = root.lstat()
    except OSError as exc:
        raise AlgorithmLibraryError(f"cannot stat source path {root}: {exc}") from exc
    if stat.S_ISLNK(root_st.st_mode):
        raise AlgorithmLibraryError(f"refusing symlink source path: {root}")
    if not stat.S_ISDIR(root_st.st_mode):
        return
    for cur_root, dirs, files in os.walk(root, followlinks=False):
        cur_path = Path(cur_root)
        for name in dirs:
            entry = cur_path / name
            try:
                st = entry.lstat()
            except OSError as exc:
                raise AlgorithmLibraryError(f"cannot stat source entry {entry}: {exc}") from exc
            if stat.S_ISLNK(st.st_mode):
                rel = entry.relative_to(root).as_posix()
                raise AlgorithmLibraryError(f"refusing symlink in source directory: {rel!r}")
            if not stat.S_ISDIR(st.st_mode):
                rel = entry.relative_to(root).as_posix()
                raise AlgorithmLibraryError(f"refusing non-directory entry in source: {rel!r}")
        for name in files:
            entry = cur_path / name
            try:
                st = entry.lstat()
            except OSError as exc:
                raise AlgorithmLibraryError(f"cannot stat source entry {entry}: {exc}") from exc
            if stat.S_ISLNK(st.st_mode):
                rel = entry.relative_to(root).as_posix()
                raise AlgorithmLibraryError(f"refusing symlink in source directory: {rel!r}")
            if not stat.S_ISREG(st.st_mode):
                rel = entry.relative_to(root).as_posix()
                raise AlgorithmLibraryError(f"refusing non-regular file in source: {rel!r}")


def _compute_snapshot_id(files: Mapping[str, SnapshotFile]) -> str:
    h = hashlib.sha256()
    for rel in sorted(files):
        entry = files[rel]
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(entry.content)
        h.update(b"\x00")
        h.update(b"1" if entry.executable else b"0")
        h.update(b"\x00")
    return h.hexdigest()


@dataclass(frozen=True)
class PartSnapshot:
    """Path-jailed immutable snapshot of a mutable ImprovementObject part."""

    files: Mapping[str, SnapshotFile]
    id: str
    parent_id: str | None = None
    surface_include: tuple[str, ...] = ("**/*",)
    surface_exclude: tuple[str, ...] = ()

    @classmethod
    def create(
        cls,
        files: Mapping[str, SnapshotFile],
        *,
        parent_id: str | None = None,
        surface_include: tuple[str, ...] = ("**/*",),
        surface_exclude: tuple[str, ...] = (),
    ) -> "PartSnapshot":
        if not files:
            raise AlgorithmLibraryError("cannot create an empty PartSnapshot")
        clean: dict[str, SnapshotFile] = {}
        for rel, entry in sorted(files.items()):
            clean_rel = validate_relative_path(rel, field="snapshot file path")
            clean[clean_rel] = entry
        _check_prefix_collisions(clean)
        snap_id = _compute_snapshot_id(clean)
        return cls(
            files=MappingProxyType(clean),
            id=snap_id,
            parent_id=parent_id,
            surface_include=tuple(surface_include),
            surface_exclude=tuple(surface_exclude),
        )

    def writable(self, rel_path: str) -> bool:
        try:
            clean = validate_relative_path(rel_path, field="path")
        except AlgorithmLibraryError:
            return False
        return surface_allows(clean, include=self.surface_include, exclude=self.surface_exclude)

    def readable(self, rel_path: str) -> bool:
        return self.writable(rel_path)

    def materialize(self, working_dir: Path) -> None:
        if working_dir.is_symlink() or not working_dir.is_dir():
            raise AlgorithmLibraryError("working_dir must be a real directory, not a symlink")
        root = working_dir.resolve()
        for rel, entry in sorted(self.files.items()):
            dest = resolve_jailed_path(working_dir, rel, field="snapshot file path")
            cursor = working_dir
            for seg in rel.split("/")[:-1]:
                cursor = cursor / seg
                if cursor.exists() or cursor.is_symlink():
                    if cursor.is_symlink() or not cursor.is_dir():
                        raise AlgorithmLibraryError(
                            f"unsafe parent directory in working_dir: {rel!r}"
                        )
                else:
                    cursor.mkdir(exist_ok=True)
            resolved = dest.resolve()
            if resolved == root or not resolved.is_relative_to(root):
                raise AlgorithmLibraryError(f"snapshot path escapes working_dir: {rel!r}")
            dest.write_bytes(entry.content)
            dest.chmod(0o755 if entry.executable else 0o644)

    def commit(
        self,
        working_dir: Path,
        *,
        writable_predicate: Callable[[str], bool] | None = None,
    ) -> "PartSnapshot":
        _reject_symlinks_in_tree(working_dir)
        files: dict[str, SnapshotFile] = {}
        for rel in sorted(_existing_part_files(working_dir)):
            clean_rel = validate_relative_path(rel, field="committed path")
            target = resolve_jailed_path(working_dir, clean_rel, field="committed path")
            content = target.read_bytes()
            executable = bool(target.lstat().st_mode & 0o111)
            old = self.files.get(clean_rel)
            changed = old is None or old.content != content
            if changed:
                checker = writable_predicate if writable_predicate is not None else self.writable
                if not checker(clean_rel):
                    raise AlgorithmLibraryError(
                        f"commit refused outside writable surface scope: {clean_rel!r}"
                    )
            files[clean_rel] = SnapshotFile(content=content, executable=executable)
        for old_rel in self.files:
            if old_rel not in files:
                checker = writable_predicate if writable_predicate is not None else self.writable
                if not checker(old_rel):
                    raise AlgorithmLibraryError(
                        f"delete refused outside writable surface scope: {old_rel!r}"
                    )
        if not files:
            raise AlgorithmLibraryError("cannot commit an empty snapshot")
        return PartSnapshot.create(
            files,
            parent_id=self.id,
            surface_include=self.surface_include,
            surface_exclude=self.surface_exclude,
        )


def compute_snapshot_diff(parent: PartSnapshot, candidate: PartSnapshot) -> str:
    """Compute a deterministic unified diff between *parent* and *candidate*."""
    chunks: list[str] = []
    all_paths = sorted(set(parent.files) | set(candidate.files))
    for rel in all_paths:
        old_entry = parent.files.get(rel)
        new_entry = candidate.files.get(rel)
        if old_entry == new_entry:
            continue
        old_lines = (
            old_entry.content.decode("utf-8", errors="replace").splitlines(keepends=True)
            if old_entry is not None
            else []
        )
        new_lines = (
            new_entry.content.decode("utf-8", errors="replace").splitlines(keepends=True)
            if new_entry is not None
            else []
        )
        diff = difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"a/{rel}",
            tofile=f"b/{rel}",
        )
        chunks.extend(diff)
    return "".join(chunks)


def apply_file_edits(
    working_dir: Path,
    *,
    writes: Mapping[str, str],
    deletes: Sequence[str],
    max_edited_files: int,
    max_edit_bytes: int,
    writable_predicate: Callable[[str], bool] | None = None,
) -> tuple[list[str], list[str]]:
    """Validate and apply bounded writes/deletes strictly inside *working_dir*."""
    if not isinstance(writes, Mapping):
        raise AlgorithmLibraryError("writes must be a mapping of relative path -> text")
    if not isinstance(deletes, (list, tuple)) or isinstance(deletes, (str, bytes)):
        raise AlgorithmLibraryError("deletes must be a list of relative paths")
    if isinstance(max_edited_files, bool) or not isinstance(max_edited_files, int) or max_edited_files < 0:
        raise AlgorithmLibraryError("max_edited_files must be a non-negative integer")
    if isinstance(max_edit_bytes, bool) or not isinstance(max_edit_bytes, int) or max_edit_bytes < 0:
        raise AlgorithmLibraryError("max_edit_bytes must be a non-negative integer")

    resolved_writes: dict[str, tuple[Path, bytes]] = {}
    total_bytes = 0
    for raw_rel, content in writes.items():
        rel = validate_relative_path(raw_rel, field="writes path")
        if not isinstance(content, str):
            raise AlgorithmLibraryError(f"write content for {rel!r} must be a string")
        target = resolve_jailed_path(working_dir, rel, field="writes path")
        if writable_predicate is not None and not writable_predicate(rel):
            raise AlgorithmLibraryError(f"edit refused outside writable surface scope: {rel!r}")
        if target.exists() and not (target.lstat().st_mode & 0o200):
            raise AlgorithmLibraryError(f"target file is read-only: {rel!r}")
        encoded = content.encode("utf-8")
        total_bytes += len(encoded)
        resolved_writes[rel] = (target, encoded)

    resolved_deletes: dict[str, Path] = {}
    for raw_rel in deletes:
        rel = validate_relative_path(raw_rel, field="deletes path")
        if rel in resolved_writes:
            raise AlgorithmLibraryError(
                f"path cannot appear in both writes and deletes: {rel!r}"
            )
        target = resolve_jailed_path(working_dir, rel, field="deletes path")
        if writable_predicate is not None and not writable_predicate(rel):
            raise AlgorithmLibraryError(f"delete refused outside writable surface scope: {rel!r}")
        if target.exists() and not (target.lstat().st_mode & 0o200):
            raise AlgorithmLibraryError(f"target file is read-only: {rel!r}")
        resolved_deletes[rel] = target

    _check_prefix_collisions(resolved_writes)

    if len(resolved_writes) + len(resolved_deletes) > max_edited_files:
        raise AlgorithmLibraryError(
            f"edit touches {len(resolved_writes) + len(resolved_deletes)} files, "
            f"exceeding max_edited_files={max_edited_files}"
        )
    if total_bytes > max_edit_bytes:
        raise AlgorithmLibraryError(
            f"edit payload is {total_bytes} UTF-8 bytes, exceeding max_edit_bytes={max_edit_bytes}"
        )

    existing = _existing_part_files(working_dir)
    resulting = (existing - set(resolved_deletes)) | set(resolved_writes)
    if not resulting:
        raise AlgorithmLibraryError("refusing to delete all files in working_dir")

    # Apply only after all validations pass.
    for rel, (target, encoded) in resolved_writes.items():
        parts = rel.split("/")
        cursor = working_dir
        for seg in parts[:-1]:
            cursor = cursor / seg
            if cursor.exists():
                if cursor.is_symlink() or not cursor.is_dir():
                    raise AlgorithmLibraryError(
                        f"unsafe parent directory in working_dir: {rel!r}"
                    )
            else:
                cursor.mkdir(exist_ok=True)
        target.write_bytes(encoded)

    for _rel, target in resolved_deletes.items():
        if target.exists():
            if target.is_symlink() or not target.is_file():
                raise AlgorithmLibraryError(f"refusing to delete non-regular path: {target}")
            target.unlink()

    return sorted(resolved_writes), sorted(resolved_deletes)


def normalize_surface_rules(raw_rules: Any) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Validate and normalize explicit options.surface_rules ({include: [...], exclude: [...]})."""
    if not isinstance(raw_rules, Mapping) or not raw_rules:
        raise AlgorithmLibraryError("surface_rules must be a non-empty mapping")
    unknown = set(raw_rules) - {"include", "exclude"}
    if unknown:
        bad = ", ".join(sorted(str(k) for k in unknown))
        raise AlgorithmLibraryError(f"surface_rules contains unsupported key(s): {bad}")

    def _norm_list(key: str, *, required_nonempty: bool) -> tuple[str, ...]:
        raw = raw_rules.get(key)
        if raw is None:
            if required_nonempty:
                raise AlgorithmLibraryError(f"surface_rules.{key} must be a non-empty sequence")
            return ()
        if isinstance(raw, (str, bytes)) or not isinstance(raw, Iterable):
            raise AlgorithmLibraryError(f"surface_rules.{key} must be a sequence of relative globs")
        pats = tuple(str(p) for p in raw)
        if required_nonempty and not pats:
            raise AlgorithmLibraryError(f"surface_rules.{key} must be non-empty")
        for pat in pats:
            validate_relative_path(pat, field=f"surface_rules.{key} pattern")
        return pats

    include = _norm_list("include", required_nonempty=True)
    exclude = _norm_list("exclude", required_nonempty=False)
    return include, exclude


def resolve_mutable_part(call: Mapping[str, Any], options: Mapping[str, Any]):
    """Resolve the single mutable ObjectPart and verify part.mutable is True."""
    declaration = declaration_of(call)
    wanted = str(options.get("part_role") or "").strip().lower() or None
    part = mutable_part(declaration, role_wanted=wanted)
    if not getattr(part, "mutable", False):
        raise PartEditRefused(f"part {part.name!r} is not mutable")
    source = part_path(call, declaration, part)
    if source.is_symlink() or not source.exists():
        raise PartEditRefused(f"mutable part path does not exist or is a symlink: {source}")
    return declaration, part, source


def build_initial_snapshot(
    call: Mapping[str, Any],
    options: Mapping[str, Any],
) -> tuple[Any, Any, Path, PartSnapshot, str | None]:
    """Build the initial PartSnapshot and primary target file from the ImprovementObject part."""
    declaration, part, source = resolve_mutable_part(call, options)
    try:
        src_st = source.lstat()
    except OSError as exc:
        raise AlgorithmLibraryError(f"cannot stat mutable part path {source}: {exc}") from exc
    if stat.S_ISLNK(src_st.st_mode):
        raise AlgorithmLibraryError(f"refusing symlink mutable part path: {source}")

    is_dir = source.is_dir()
    named_file = str(options.get("file") or "").strip()
    explicit_surface = options.get("surface_rules")

    if explicit_surface is not None:
        surface_include, surface_exclude = normalize_surface_rules(explicit_surface)
    elif not is_dir:
        scoped_file = validate_relative_path(source.name, field="part filename")
        surface_include, surface_exclude = (scoped_file,), ()
    elif named_file:
        scoped_file = validate_relative_path(named_file, field="options.file")
        surface_include, surface_exclude = (scoped_file,), ()
    else:
        surface_include, surface_exclude = ("**/*",), ()

    if is_dir:
        _reject_symlinks_in_tree(source)
        files: dict[str, SnapshotFile] = {}
        for rel in sorted(_existing_part_files(source)):
            clean_rel = validate_relative_path(rel, field="part file path")
            fpath = resolve_jailed_path(source, clean_rel, field="part file path")
            files[clean_rel] = SnapshotFile(
                content=fpath.read_bytes(),
                executable=bool(fpath.lstat().st_mode & 0o111),
            )
        if not files:
            raise PartEditRefused(f"mutable directory part {part.name!r} contains no regular files")
        snapshot = PartSnapshot.create(
            files,
            surface_include=surface_include,
            surface_exclude=surface_exclude,
        )
        if named_file:
            rel = validate_relative_path(named_file, field="options.file")
            if rel not in snapshot.files:
                raise PartEditRefused(
                    f"options.file {rel!r} does not exist in directory part {part.name!r}",
                    recoverable=True,
                )
            target_file: str | None = rel
        elif len(snapshot.files) == 1:
            target_file = next(iter(snapshot.files))
        else:
            target_file = None
    else:
        if named_file and named_file != source.name:
            raise PartEditRefused(
                f"part {part.name!r} is single file {source.name!r}, not {named_file!r}",
                recoverable=True,
            )
        rel = validate_relative_path(source.name, field="part filename")
        sf = SnapshotFile(
            content=source.read_bytes(),
            executable=bool(src_st.st_mode & 0o111),
        )
        snapshot = PartSnapshot.create(
            {rel: sf},
            surface_include=surface_include,
            surface_exclude=surface_exclude,
        )
        target_file = rel

    return declaration, part, source, snapshot, target_file


def _branch_prefix(call: Mapping[str, Any], name: str) -> str:
    step_branches = re.findall(r"(?:^|/)branch/(\d+)(?=/|$)", str(call.get("step") or ""))
    if step_branches:
        return f"branch-{'-'.join(step_branches)}/{name}"
    branch = call.get("branch")
    if branch is not None and not isinstance(branch, bool):
        return f"branch-{int(branch)}/{name}"
    return name


def write_snapshot_to_workspace(
    call: Mapping[str, Any],
    *,
    source: Path,
    snapshot: PartSnapshot,
    rel_name: str,
) -> str:
    """Materialize *snapshot* safely under call['workspace']/<rel_name> and return relative path."""
    workspace = Path(call["workspace"])
    if workspace.is_symlink():
        raise AlgorithmLibraryError("workspace root must not be a symlink")
    workspace.mkdir(parents=True, exist_ok=True)
    scoped_name = _branch_prefix(call, validate_relative_path(rel_name, field="staged name"))
    staged = workspace / scoped_name
    staged_resolved_parent = staged.parent.resolve()
    ws_resolved = workspace.resolve()
    if staged_resolved_parent != ws_resolved and not staged_resolved_parent.is_relative_to(ws_resolved):
        raise AlgorithmLibraryError(f"staged path escapes workspace: {scoped_name!r}")

    files = dict(snapshot.files)
    if not files:
        raise AlgorithmLibraryError("cannot stage an empty snapshot")

    clean_entries: list[tuple[str, SnapshotFile]] = []
    for rel, entry in sorted(files.items()):
        clean_rel = validate_relative_path(rel, field="snapshot file path")
        clean_entries.append((clean_rel, entry))
    _check_prefix_collisions(rel for rel, _entry in clean_entries)

    if not source.is_dir():
        if len(files) != 1 or source.name not in files:
            raise AlgorithmLibraryError(
                f"single-file part {source.name!r} cannot stage multi-file snapshot {sorted(files)}"
            )

    # Verify existing ancestors under workspace are not symlinks before creating parent dirs.
    cursor = workspace
    for seg in scoped_name.split("/")[:-1]:
        cursor = cursor / seg
        try:
            st = cursor.lstat()
        except FileNotFoundError:
            cursor.mkdir(exist_ok=True)
            continue
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise AlgorithmLibraryError(
                f"unsafe staged parent path in workspace: {scoped_name!r}"
            )

    if staged.exists() or staged.is_symlink():
        if staged.is_dir() and not staged.is_symlink():
            shutil.rmtree(staged)
        else:
            staged.unlink()

    if not source.is_dir():
        entry = files[source.name]
        if staged.is_symlink():
            raise AlgorithmLibraryError(f"refusing symlink staged target: {scoped_name!r}")
        staged.write_bytes(entry.content)
        staged.chmod(0o755 if entry.executable else 0o644)
        return scoped_name

    staged.mkdir(parents=True, exist_ok=True)
    if staged.is_symlink() or not staged.is_dir():
        raise AlgorithmLibraryError(f"staged dir must be a real directory: {scoped_name!r}")
    staged_root = staged.resolve()
    for clean_rel, entry in clean_entries:
        dest = resolve_jailed_path(staged, clean_rel, field="snapshot file path")
        dir_cursor = staged
        for seg in clean_rel.split("/")[:-1]:
            dir_cursor = dir_cursor / seg
            if dir_cursor.exists() or dir_cursor.is_symlink():
                if dir_cursor.is_symlink() or not dir_cursor.is_dir():
                    raise AlgorithmLibraryError(
                        f"unsafe parent directory in staged dir: {clean_rel!r}"
                    )
            else:
                dir_cursor.mkdir(exist_ok=True)
        if dest.is_symlink():
            raise AlgorithmLibraryError(f"refusing symlink destination in staged dir: {clean_rel!r}")
        resolved = dest.resolve()
        if resolved == staged_root or not resolved.is_relative_to(staged_root):
            raise AlgorithmLibraryError(f"snapshot path escapes staged dir: {clean_rel!r}")
        dest.write_bytes(entry.content)
        dest.chmod(0o755 if entry.executable else 0o644)
    return scoped_name


def snapshot_payload_digest(snapshot: PartSnapshot) -> str:
    """Canonical SHA-256 digest of snapshot file bytes (ignoring parent lineage)."""
    h = hashlib.sha256()
    for rel in sorted(snapshot.files):
        entry = snapshot.files[rel]
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(entry.content)
        h.update(b"\x00")
    return h.hexdigest()


def stage_snapshot_candidate(
    call: Mapping[str, Any],
    *,
    part: Any,
    source: Path,
    baseline_snapshot: PartSnapshot,
    winning_snapshot: PartSnapshot,
    rel_name: str,
) -> tuple[dict[str, Any] | None, bool, str]:
    """Stage winning_snapshot under workspace if modified and novel."""
    digest = snapshot_payload_digest(winning_snapshot)
    if dict(winning_snapshot.files) == dict(baseline_snapshot.files):
        return None, False, digest
    if digest in already_staged(call):
        return None, True, digest
    staged_rel = write_snapshot_to_workspace(
        call,
        source=source,
        snapshot=winning_snapshot,
        rel_name=rel_name,
    )
    remember_staged(call, digest)
    return (
        {
            "path": staged_rel,
            "changed_surface": part.role.value,
            "repeats_earlier": False,
        },
        False,
        digest,
    )


__all__ = [
    "PartSnapshot",
    "SnapshotFile",
    "apply_file_edits",
    "build_initial_snapshot",
    "compute_snapshot_diff",
    "normalize_surface_rules",
    "resolve_jailed_path",
    "resolve_mutable_part",
    "snapshot_payload_digest",
    "stage_snapshot_candidate",
    "surface_allows",
    "validate_relative_path",
    "write_snapshot_to_workspace",
]
