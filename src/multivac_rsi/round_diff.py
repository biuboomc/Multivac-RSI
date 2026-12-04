"""Pure, read-only, symlink-safe diff over Host-recorded round candidate snapshots."""
from __future__ import annotations

import difflib
import hashlib
import os
import re
import stat
from pathlib import Path
from typing import Any, Mapping, Sequence

from multivac_rsi.layer_link import round_scores, scrub

MAX_LISTED_FILES = 200
MAX_SCAN_FILES = 2_000
MAX_TEXT_BYTES = 262_144
DEFAULT_MAX_CHARS = 32_768
MIN_MAX_CHARS = 256
MAX_MAX_CHARS = 131_072

_ATTEMPT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_ROUND_REF_RE = re.compile(r"^([Rr])?([0-9]+)$")


def _validate_attempt_id(attempt_id: str) -> str:
    if (
        not isinstance(attempt_id, str)
        or not attempt_id
        or ".." in attempt_id
        or "/" in attempt_id
        or "\\" in attempt_id
        or "\x00" in attempt_id
        or not _ATTEMPT_ID_RE.fullmatch(attempt_id)
    ):
        raise ValueError(f"invalid attempt_id: {attempt_id!r}")
    return attempt_id


def _frozen_root(run_dir: Path) -> tuple[Path, Path]:
    run_path = Path(run_dir)
    heval_dir = run_path / "heval"
    frozen_dir = heval_dir / "frozen_candidates"
    if run_path.is_symlink() or heval_dir.is_symlink() or frozen_dir.is_symlink():
        raise PermissionError("frozen_candidates path must not cross symlinks")
    if not frozen_dir.is_dir():
        raise FileNotFoundError("frozen_candidates directory not found")
    return frozen_dir, frozen_dir.resolve()


def _resolve_round_ref(
    ref: Any,
    rounds: Sequence[Mapping[str, Any]],
    frozen_dir: Path,
) -> tuple[str, int | None]:
    if ref is None or isinstance(ref, bool):
        raise ValueError("round reference is required")
    if isinstance(ref, int):
        if ref < 1:
            raise ValueError(f"round number must be >= 1: {ref}")
        for idx, row in enumerate(rounds, start=1):
            rnum = row.get("round")
            if (rnum == ref) or (rnum is None and idx == ref):
                aid = row.get("attempt_id")
                if isinstance(aid, str) and aid:
                    return _validate_attempt_id(aid), ref
        raise FileNotFoundError(f"round {ref} not found")
    if not isinstance(ref, str):
        raise ValueError(f"invalid round reference type: {type(ref).__name__}")
    text = ref.strip()
    if not text or "/" in text or "\\" in text or "\x00" in text or ".." in text:
        raise ValueError(f"invalid round or attempt reference: {ref!r}")
    match = _ROUND_REF_RE.fullmatch(text)
    if match:
        prefix, digits = match.group(1), match.group(2)
        n = int(digits)
        if n < 1:
            raise ValueError(f"round number must be >= 1: {ref!r}")
        for idx, row in enumerate(rounds, start=1):
            rnum = row.get("round")
            if (rnum == n) or (rnum is None and idx == n):
                aid = row.get("attempt_id")
                if isinstance(aid, str) and aid:
                    return _validate_attempt_id(aid), n
        if prefix is None and _ATTEMPT_ID_RE.fullmatch(text) and (frozen_dir / text).is_dir():
            return text, None
        raise FileNotFoundError(f"round {n} not found")
    attempt_id = _validate_attempt_id(text)
    matched_round = next(
        (
            int(row["round"])
            for row in rounds
            if row.get("attempt_id") == attempt_id
            and isinstance(row.get("round"), int)
            and not isinstance(row.get("round"), bool)
        ),
        None,
    )
    return attempt_id, matched_round


def _snapshot_dir(frozen_dir: Path, frozen_root: Path, attempt_id: str) -> Path:
    _validate_attempt_id(attempt_id)
    snap = frozen_dir / attempt_id
    if snap.is_symlink():
        raise PermissionError(f"snapshot path must not be a symlink: {attempt_id}")
    if not snap.exists():
        raise FileNotFoundError(f"frozen candidate snapshot not found: {attempt_id}")
    if not snap.is_dir():
        raise ValueError(f"frozen candidate snapshot is not a directory: {attempt_id}")
    resolved = snap.resolve()
    if resolved == frozen_root or not resolved.is_relative_to(frozen_root):
        raise PermissionError(f"snapshot path escapes frozen_candidates: {attempt_id}")
    return snap


def _collect_regular_files(snap_dir: Path, frozen_root: Path) -> tuple[dict[str, dict[str, Any]], bool]:
    """Collect regular files under ``snap_dir``, skipping symlinks and refusing escapes."""
    files: dict[str, dict[str, Any]] = {}
    scan_truncated = False
    for root, dirs, filenames in os.walk(snap_dir, followlinks=False):
        root_path = Path(root)
        if root_path.is_symlink():
            dirs[:] = []
            continue
        resolved_dir = root_path.resolve()
        if not resolved_dir.is_relative_to(frozen_root):
            raise PermissionError("snapshot directory escapes frozen_candidates")
        # Prune symlinked subdirectories before descending.
        kept_dirs: list[str] = []
        for d in sorted(dirs):
            sub = root_path / d
            if sub.is_symlink():
                continue
            if not sub.resolve().is_relative_to(frozen_root):
                raise PermissionError("snapshot subdirectory escapes frozen_candidates")
            kept_dirs.append(d)
        dirs[:] = kept_dirs
        for name in sorted(filenames):
            file_path = root_path / name
            try:
                st = file_path.lstat()
            except OSError:
                continue
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                continue
            resolved_file = file_path.resolve()
            if not resolved_file.is_relative_to(frozen_root):
                raise PermissionError("snapshot file escapes frozen_candidates")
            if len(files) >= MAX_SCAN_FILES:
                scan_truncated = True
                dirs[:] = []
                break
            rel = file_path.relative_to(snap_dir).as_posix()
            if st.st_size > MAX_TEXT_BYTES:
                # Never read or hash multi-GB binary weights/artifacts on activation or diff.
                files[rel] = {
                    "binary": True,
                    "size": st.st_size,
                    "mtime_ns": st.st_mtime_ns,
                    "sha256": None,
                    "hashed": False,
                    "data": None,
                }
            else:
                data = file_path.read_bytes()
                is_bin = b"\x00" in data
                files[rel] = {
                    "binary": is_bin,
                    "size": len(data),
                    "mtime_ns": st.st_mtime_ns,
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "hashed": True,
                    "data": None if is_bin else data,
                }
        if scan_truncated:
            break
    return files, scan_truncated


def _scrubbed_lines(entry: dict[str, Any] | None) -> list[str]:
    if entry is None or entry["data"] is None:
        return []
    text = scrub(entry["data"].decode("utf-8", errors="replace"))
    return text.splitlines()


def diff_rounds(
    run_dir: Path,
    round_a: Any,
    round_b: Any,
    *,
    stat_only: bool = False,
    max_chars: int = DEFAULT_MAX_CHARS,
    rounds: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute a symlink-safe stat and optional scrubbed unified diff between two rounds."""
    frozen_dir, frozen_root = _frozen_root(Path(run_dir))
    score_rows = list(rounds) if rounds is not None else round_scores(Path(run_dir))
    attempt_a, round_num_a = _resolve_round_ref(round_a, score_rows, frozen_dir)
    attempt_b, round_num_b = _resolve_round_ref(round_b, score_rows, frozen_dir)
    snap_a = _snapshot_dir(frozen_dir, frozen_root, attempt_a)
    snap_b = _snapshot_dir(frozen_dir, frozen_root, attempt_b)

    files_a, truncated_a = _collect_regular_files(snap_a, frozen_root)
    files_b, truncated_b = _collect_regular_files(snap_b, frozen_root)

    all_paths = sorted(set(files_a) | set(files_b))
    changed_entries: list[dict[str, Any]] = []
    diff_chunks: list[str] = []
    files_added = 0
    files_removed = 0
    files_modified = 0
    total_insertions = 0
    total_deletions = 0

    for rel in all_paths:
        ent_a = files_a.get(rel)
        ent_b = files_b.get(rel)
        if ent_a is None:
            status = "added"
        elif ent_b is None:
            status = "removed"
        elif ent_a["sha256"] is None or ent_b["sha256"] is None:
            if ent_a["size"] == ent_b["size"] and ent_a["mtime_ns"] == ent_b["mtime_ns"]:
                continue
            status = "modified"
        elif ent_a["sha256"] == ent_b["sha256"] and ent_a["size"] == ent_b["size"]:
            continue
        else:
            status = "modified"

        is_binary = bool((ent_a and ent_a["binary"]) or (ent_b and ent_b["binary"]))
        ins = 0
        dels = 0
        if is_binary:
            if not stat_only:
                diff_chunks.append(f"Binary files a/{rel} and b/{rel} differ")
        else:
            lines_a = _scrubbed_lines(ent_a)
            lines_b = _scrubbed_lines(ent_b)
            udiff = list(
                difflib.unified_diff(
                    lines_a,
                    lines_b,
                    fromfile=f"a/{rel}",
                    tofile=f"b/{rel}",
                    lineterm="",
                )
            )
            for line in udiff:
                if line.startswith("+") and not line.startswith("+++"):
                    ins += 1
                elif line.startswith("-") and not line.startswith("---"):
                    dels += 1
            if not stat_only and udiff:
                diff_chunks.append("\n".join(udiff))

        if status == "added":
            files_added += 1
        elif status == "removed":
            files_removed += 1
        else:
            files_modified += 1
        total_insertions += ins
        total_deletions += dels
        is_hashed = bool(
            (ent_a["hashed"] if ent_a is not None else True)
            and (ent_b["hashed"] if ent_b is not None else True)
        )
        changed_entries.append(
            {
                "path": rel,
                "status": status,
                "insertions": ins,
                "deletions": dels,
                "binary": is_binary,
                "hashed": is_hashed,
            }
        )

    diff_stat: dict[str, Any] = {
        "files_changed": len(changed_entries),
        "files_added": files_added,
        "files_removed": files_removed,
        "files_modified": files_modified,
        "insertions": total_insertions,
        "deletions": total_deletions,
        "files": changed_entries[:MAX_LISTED_FILES],
    }
    if truncated_a or truncated_b:
        diff_stat["scan_truncated"] = True
    result: dict[str, Any] = {
        "round_a": round_num_a,
        "round_b": round_num_b,
        "attempt_a": attempt_a,
        "attempt_b": attempt_b,
        "diff_stat": diff_stat,
    }
    if not stat_only:
        clamped = max(MIN_MAX_CHARS, min(MAX_MAX_CHARS, int(max_chars)))
        full_diff = scrub("\n".join(diff_chunks))
        truncated = len(full_diff) > clamped
        result["diff"] = full_diff[:clamped] if truncated else full_diff
        result["truncated"] = truncated
    return result


def recent_round_diff_stat(run_dir: Path, rounds: Sequence[Mapping[str, Any]] | None) -> dict[str, Any] | None:
    """Return compact diff_stat for the last two completed rounds, or None gracefully."""
    try:
        if not rounds or len(rounds) < 2:
            return None
        row_a, row_b = rounds[-2], rounds[-1]
        attempt_a = row_a.get("attempt_id")
        attempt_b = row_b.get("attempt_id")
        if not isinstance(attempt_a, str) or not attempt_a or not isinstance(attempt_b, str) or not attempt_b:
            return None
        res = diff_rounds(Path(run_dir), attempt_a, attempt_b, stat_only=True, rounds=rounds)
        round_a = row_a.get("round")
        round_b = row_b.get("round")
        if not isinstance(round_a, int) or isinstance(round_a, bool):
            round_a = len(rounds) - 1
        if not isinstance(round_b, int) or isinstance(round_b, bool):
            round_b = len(rounds)
        return {
            "round_a": round_a,
            "round_b": round_b,
            "attempt_a": attempt_a,
            "attempt_b": attempt_b,
            "diff_stat": res["diff_stat"],
        }
    except Exception:  # noqa: BLE001 - brief enrichment must never break activation
        return None


__all__ = ["diff_rounds", "recent_round_diff_stat"]
