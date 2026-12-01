"""Snapshot <-> ImprovementObject mapping and strict path-jailed file editing."""
from __future__ import annotations

import hashlib
import importlib
import os
from pathlib import Path
import re
import shutil
import stat
from typing import Any, Callable, Iterable, Mapping, Sequence

from multivac_rsi.algorithm_library import AlgorithmLibraryError
from multivac_rsi.improvement_object import flashrsi_role
from multivac_rsi.loop_operations.part_edit import (
    PartEditRefused,
    already_staged,
    declaration_of,
    mutable_part,
    part_path,
    remember_staged,
)

_DRIVE_RE = re.compile(r"^[A-Za-z]:")


def validate_relative_path(raw_path: Any, *, field: str = "path") -> str:
    """Validate a canonical relative POSIX path, failing closed on any traversal or control chars."""
    if not isinstance(raw_path, str):
        raise AlgorithmLibraryError(f"{field} must be a string, got {type(raw_path).__name__}")
    if not raw_path or not raw_path.strip() or raw_path != raw_path.strip():
        raise AlgorithmLibraryError(f"{field} must be a non-empty relative path without surrounding whitespace")
    if "\x00" in raw_path or "\r" in raw_path or "\n" in raw_path:
        raise AlgorithmLibraryError(f"{field} contains forbidden control characters: {raw_path!r}")
    if "\\" in raw_path:
        raise AlgorithmLibraryError(f"{field} must use POSIX '/' separators, not backslashes: {raw_path!r}")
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
            raise AlgorithmLibraryError(f"refusing symlink component along path {rel!r}: {segment!r}")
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
        rel_root = Path(root).relative_to(working_dir)
        # Skip temporary history directories created by algorithms such as MetaHarness.
        dirs[:] = [d for d in dirs if not (rel_root == Path(".") and d.startswith("history-")) and d != "__pycache__"]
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
            raise AlgorithmLibraryError(f"edit refused outside writable component scope: {rel!r}")
        if target.exists() and not (target.lstat().st_mode & 0o200):
            raise AlgorithmLibraryError(f"target file is read-only: {rel!r}")
        encoded = content.encode("utf-8")
        total_bytes += len(encoded)
        resolved_writes[rel] = (target, encoded)

    resolved_deletes: dict[str, Path] = {}
    for raw_rel in deletes:
        rel = validate_relative_path(raw_rel, field="deletes path")
        if rel in resolved_writes:
            raise AlgorithmLibraryError(f"path cannot appear in both writes and deletes: {rel!r}")
        target = resolve_jailed_path(working_dir, rel, field="deletes path")
        if writable_predicate is not None and not writable_predicate(rel):
            raise AlgorithmLibraryError(f"delete refused outside writable component scope: {rel!r}")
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
                    raise AlgorithmLibraryError(f"unsafe parent directory in working_dir: {rel!r}")
            else:
                cursor.mkdir(exist_ok=True)
        target.write_bytes(encoded)

    for _rel, target in resolved_deletes.items():
        if target.exists():
            if target.is_symlink() or not target.is_file():
                raise AlgorithmLibraryError(f"refusing to delete non-regular path: {target}")
            target.unlink()

    return sorted(resolved_writes), sorted(resolved_deletes)


def normalize_component_rules(raw_rules: Any) -> dict[str, tuple[str, ...]]:
    """Validate and normalize explicit component_rules option."""
    if not isinstance(raw_rules, Mapping) or not raw_rules:
        raise AlgorithmLibraryError("component_rules must be a non-empty mapping")
    normalized: dict[str, tuple[str, ...]] = {}
    for comp, patterns in raw_rules.items():
        if not isinstance(comp, str) or not comp.strip():
            raise AlgorithmLibraryError("component name must be a non-empty string")
        if isinstance(patterns, str) or not isinstance(patterns, Iterable):
            raise AlgorithmLibraryError(f"component_rules[{comp!r}] must be a sequence of glob patterns")
        pat_tuple = tuple(str(p) for p in patterns)
        if not pat_tuple:
            raise AlgorithmLibraryError(f"component_rules[{comp!r}] must be non-empty")
        for pat in pat_tuple:
            validate_relative_path(pat, field=f"component_rules[{comp!r}] pattern")
        normalized[comp.strip()] = pat_tuple
    return normalized


def derive_component_rules(
    part_role: Any,
    algo_cls: type[Any],
    explicit_rules: Any = None,
    *,
    single_file_name: str | None = None,
) -> dict[str, tuple[str, ...]]:
    """Derive Snapshot component_rules from flashrsi_role(part.role) or explicit options."""
    if explicit_rules is not None:
        return normalize_component_rules(explicit_rules)
    primary = flashrsi_role(part_role)
    if single_file_name is not None:
        scoped_file = validate_relative_path(single_file_name, field="part filename")
        rules: dict[str, tuple[str, ...]] = {primary: (scoped_file,)}
    else:
        rules = {primary: ("**/*",)}
    obs_scope = getattr(algo_cls, "observation_scope", frozenset()) or frozenset()
    for comp in sorted(str(c) for c in obs_scope if str(c) != "*"):
        if comp not in rules:
            rules[comp] = (f"__flashrsi_unused_{comp}__/**",)
    return rules


def resolve_mutable_part(call: Mapping[str, Any], options: Mapping[str, Any]):
    """Resolve the single mutable ObjectPart and verify part.mutable is True."""
    declaration = declaration_of(call)
    wanted = str(options.get("part_role") or "").strip().lower() or None
    part = mutable_part(declaration, flashrsi_role_wanted=wanted)
    if not getattr(part, "mutable", False):
        raise PartEditRefused(f"part {part.name!r} is not mutable")
    source = part_path(call, declaration, part)
    if source.is_symlink() or not source.exists():
        raise PartEditRefused(f"mutable part path does not exist or is a symlink: {source}")
    return declaration, part, source


def build_initial_snapshot(
    call: Mapping[str, Any],
    options: Mapping[str, Any],
    algo_cls: type[Any],
    *,
    agent_type: str = "platform-target",
):
    """Build the initial upstream Snapshot and instruction_file from the ImprovementObject part."""
    snap_mod = importlib.import_module("flashrsi.core.snapshot")
    Snapshot = snap_mod.Snapshot
    SnapshotFile = snap_mod.SnapshotFile
    create_snapshot = snap_mod._create_snapshot
    classify = snap_mod._classify

    declaration, part, source = resolve_mutable_part(call, options)
    try:
        src_st = source.lstat()
    except OSError as exc:
        raise AlgorithmLibraryError(f"cannot stat mutable part path {source}: {exc}") from exc
    if stat.S_ISLNK(src_st.st_mode):
        raise AlgorithmLibraryError(f"refusing symlink mutable part path: {source}")
    is_dir = source.is_dir()
    rules = derive_component_rules(
        part.role,
        algo_cls,
        options.get("component_rules"),
        single_file_name=None if is_dir else source.name,
    )
    named_file = str(options.get("file") or "").strip()

    if is_dir:
        _reject_symlinks_in_tree(source)
        snapshot = Snapshot.from_directory(source, agent_type=agent_type, component_rules=rules)
        if named_file:
            rel = validate_relative_path(named_file, field="options.file")
            if rel not in snapshot.files:
                raise PartEditRefused(
                    f"options.file {rel!r} does not exist in directory part {part.name!r}",
                    recoverable=True,
                )
            instruction_file: str | None = rel
        elif len(snapshot.files) == 1:
            instruction_file = next(iter(snapshot.files))
        else:
            instruction_file = None
    else:
        if named_file and named_file != source.name:
            raise PartEditRefused(
                f"part {part.name!r} is single file {source.name!r}, not {named_file!r}",
                recoverable=True,
            )
        rel = source.name
        validate_relative_path(rel, field="part filename")
        comp = classify(rel, rules)
        sf = SnapshotFile(
            content=source.read_bytes(),
            component=comp,
            executable=bool(source.stat().st_mode & 0o111),
        )
        snapshot = create_snapshot({rel: sf}, agent_type=agent_type, component_rules=rules)
        instruction_file = rel

    return declaration, part, source, snapshot, instruction_file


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
    snapshot: Any,
    rel_name: str,
) -> str:
    """Materialize *snapshot* safely under call['workspace']/<rel_name> and return workspace-relative path."""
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

    clean_entries: list[tuple[str, Any]] = []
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
            raise AlgorithmLibraryError(f"unsafe staged parent path in workspace: {scoped_name!r}")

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
        mode = 0o755 if entry.executable else 0o644
        staged.chmod(mode)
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
                    raise AlgorithmLibraryError(f"unsafe parent directory in staged dir: {clean_rel!r}")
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


def snapshot_payload_digest(snapshot: Any) -> str:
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
    baseline_snapshot: Any,
    winning_snapshot: Any,
    rel_name: str,
) -> tuple[dict[str, Any] | None, bool, str]:
    """Stage winning_snapshot under workspace if modified and novel; return (candidate_dict, is_repeat, digest)."""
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
