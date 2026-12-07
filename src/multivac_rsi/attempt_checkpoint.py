"""Unified per-attempt checkpoints, session attempt-boundary truncation, and legacy synthesis.

Pure-core module with zero hardcoded plugin names. Stores lightweight attempt
checkpoint manifests under ``heval/attempt_checkpoints/<attempt_id>/``, creates
bounded workspace archives (skipping/referencing huge weight files >50 MB and
never following symlinks outside the workdir), truncates native DSH / Codex /
Claude Code session transcripts cleanly at any completed attempt K, and
synthesizes validated restore bundles from interrupted legacy runs without
mutating the source run directory.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tarfile
import tempfile
import time
from typing import Any, Mapping

from multivac_rsi.runner.native_checkpoint import (
    DEFAULT_MAX_BYTES,
    SCHEMA as NATIVE_CKPT_V1,
    _is_valid_epoch_session_id,
    _safe_read_tar_member,
    _write_checkpoint_tar,
    canonical_engine_name,
    is_safe_session_uuid,
    is_valid_opencode_session_id,
    pack_native_checkpoint_v2,
    validate_native_checkpoint,
    zstd_compress,
    zstd_compress_dsh_session,
)
from multivac_rsi.runner.trace_evidence import _decode, _relative

ATTEMPT_CHECKPOINT_SCHEMA = "multivac_rsi.attempt_checkpoint.v1"
CHECKPOINTS_REL = "heval/attempt_checkpoints"
DEFAULT_LARGE_FILE_BYTES = 50 * 1024 * 1024  # 50 MiB

_ATTEMPT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_ATTEMPT_FIELD_RE = re.compile(r'"attempt_id"\s*:\s*"([A-Za-z0-9][A-Za-z0-9_.-]{1,127})"')
_ATTEMPT_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_-])((?:att|fin)-[A-Za-z0-9][A-Za-z0-9_.-]{1,120})(?![A-Za-z0-9_-])")
_SUBMIT_HINT_RE = re.compile(
    r"(?:attempt_id|submit_attempt|eval[._ -]?submit|attempt[._ -]?status|eval[._ -]?status|score|completed|accepted|receipt|frozen_candidate)",
    re.IGNORECASE,
)


def _validate_attempt_id(attempt_id: str) -> str:
    if not isinstance(attempt_id, str) or not _ATTEMPT_ID_RE.fullmatch(attempt_id):
        raise ValueError(f"invalid attempt_id: {attempt_id!r}")
    return attempt_id


def _reject_symlink_chain(root: Path, *parts: str) -> Path:
    cursor = Path(root)
    if cursor.is_symlink():
        raise ValueError(f"path cannot be a symlink: {cursor}")
    for part in parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ValueError(f"path cannot traverse a symlink: {cursor}")
    return cursor


def _atomic_write_json(path: Path, payload: Mapping[str, Any], *, mode: int = 0o600) -> None:
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f"refusing to overwrite symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    if tmp.is_symlink():
        raise ValueError(f"refusing to write through symlink: {tmp}")
    with tmp.open("w", encoding="utf-8") as stream:
        os.chmod(tmp, mode)
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(tmp, path)
    os.chmod(path, mode)


def _atomic_copy_file(source: Path, destination: Path, *, mode: int = 0o600) -> tuple[int, str]:
    source = Path(source)
    destination = Path(destination)
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"source must be a regular file (not symlink): {source}")
    if destination.is_symlink():
        raise ValueError(f"destination cannot be a symlink: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(f".{destination.name}.tmp.{os.getpid()}")
    if tmp.is_symlink():
        raise ValueError(f"staging path cannot be a symlink: {tmp}")
    hasher = hashlib.sha256()
    total = 0
    with source.open("rb") as inp, tmp.open("wb") as out:
        os.chmod(tmp, mode)
        while True:
            chunk = inp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            hasher.update(chunk)
            total += len(chunk)
    os.replace(tmp, destination)
    os.chmod(destination, mode)
    return total, hasher.hexdigest()


def _sha256_file(path: Path) -> tuple[int, str]:
    hasher = hashlib.sha256()
    total = 0
    with Path(path).open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
            total += len(chunk)
    return total, hasher.hexdigest()


def _pack_bounded_workspace(
    workspace_source: Path,
    destination: Path,
    *,
    large_file_bytes: int = DEFAULT_LARGE_FILE_BYTES,
    object_store: Path | None = None,
) -> dict[str, Any]:
    """Pack regular files under ``workspace_source`` into ``destination`` tar.gz.

    Never follows symlinks (especially never outside ``workspace_source``), and
    skips/references files larger than ``large_file_bytes`` instead of bloating
    the checkpoint archive with multi-GB weights.
    """
    ws_root = Path(workspace_source)
    if ws_root.is_symlink():
        raise ValueError("workspace_source cannot be a symlink")
    if not ws_root.exists():
        raise FileNotFoundError(f"workspace_source does not exist: {ws_root}")
    ws_real = ws_root.resolve(strict=True)
    obj_root = Path(object_store).resolve() if object_store is not None else None

    destination = Path(destination)
    if destination.is_symlink():
        raise ValueError("workspace archive destination cannot be a symlink")
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(f".{destination.name}.tmp.{os.getpid()}")

    large_refs: list[dict[str, Any]] = []
    skipped_files: list[dict[str, Any]] = []
    included_count = 0
    included_raw_bytes = 0

    def _add_single_file(file_path: Path, rel_posix: str, tar: tarfile.TarFile) -> None:
        nonlocal included_count, included_raw_bytes
        st = os.lstat(file_path)
        if stat.S_ISLNK(st.st_mode):
            target_str = os.readlink(file_path)
            try:
                resolved_target = (file_path.parent / target_str).resolve(strict=False)
                outside = not resolved_target.is_relative_to(ws_real)
            except OSError:
                outside = True
            skipped_files.append(
                {
                    "path": rel_posix,
                    "reason": "symlink_outside_workdir" if outside else "symlink",
                    "link_target": target_str,
                }
            )
            return
        if not stat.S_ISREG(st.st_mode):
            skipped_files.append({"path": rel_posix, "reason": "non_regular_file"})
            return
        try:
            real_file = file_path.resolve(strict=True)
        except OSError:
            skipped_files.append({"path": rel_posix, "reason": "unreadable"})
            return
        if not real_file.is_relative_to(ws_real):
            skipped_files.append({"path": rel_posix, "reason": "escapes_workdir"})
            return
        if st.st_size > large_file_bytes:
            ref: dict[str, Any] = {
                "path": rel_posix,
                "size_bytes": int(st.st_size),
                "mtime": float(st.st_mtime),
                "source_path": str(real_file),
                "reason": "exceeds_large_file_limit",
            }
            if obj_root is not None:
                candidate_obj = obj_root / rel_posix
                if candidate_obj.is_file() and not candidate_obj.is_symlink():
                    ref["object_store_path"] = str(candidate_obj)
            large_refs.append(ref)
            return
        with file_path.open("rb") as inp:
            info = tarfile.TarInfo(name=rel_posix)
            info.size = st.st_size
            info.mode = stat.S_IMODE(st.st_mode) or 0o644
            info.mtime = int(st.st_mtime)
            tar.addfile(info, inp)
        included_count += 1
        included_raw_bytes += int(st.st_size)

    with tmp.open("wb") as stream:
        os.chmod(tmp, 0o600)
        with tarfile.open(fileobj=stream, mode="w:gz") as tar:
            if ws_root.is_file():
                _add_single_file(ws_root, ws_root.name, tar)
            else:
                for dirpath, dirnames, filenames in os.walk(ws_root, topdown=True, followlinks=False):
                    cur = Path(dirpath)
                    kept_dirs: list[str] = []
                    for dname in sorted(dirnames):
                        if dname == ".rsi":
                            continue
                        child = cur / dname
                        rel = child.relative_to(ws_root).as_posix()
                        try:
                            dst = os.lstat(child)
                        except OSError:
                            continue
                        if stat.S_ISLNK(dst.st_mode):
                            target_str = os.readlink(child)
                            try:
                                resolved_target = (child.parent / target_str).resolve(strict=False)
                                outside = not resolved_target.is_relative_to(ws_real)
                            except OSError:
                                outside = True
                            skipped_files.append(
                                {
                                    "path": rel,
                                    "reason": "symlink_outside_workdir" if outside else "symlink",
                                    "link_target": target_str,
                                }
                            )
                            continue
                        kept_dirs.append(dname)
                    dirnames[:] = kept_dirs
                    for fname in sorted(filenames):
                        child = cur / fname
                        rel = child.relative_to(ws_root).as_posix()
                        _add_single_file(child, rel, tar)

    os.replace(tmp, destination)
    os.chmod(destination, 0o600)
    archive_bytes, archive_sha = _sha256_file(destination)
    return {
        "archive": destination.name,
        "archive_bytes": archive_bytes,
        "archive_sha256": archive_sha,
        "file_count": included_count,
        "uncompressed_bytes": included_raw_bytes,
        "large_file_limit_bytes": int(large_file_bytes),
        "large_file_references": large_refs,
        "skipped_files": skipped_files,
    }


DEFAULT_MAX_RESTORE_BYTES = 512 * 1024 * 1024  # 512 MiB decompressed cap
DEFAULT_MAX_RESTORE_FILES = 10_000


def restore_workspace_archive(
    archive_path: Path,
    destination: Path,
    *,
    max_bytes: int = DEFAULT_MAX_RESTORE_BYTES,
    max_files: int = DEFAULT_MAX_RESTORE_FILES,
) -> dict[str, Any]:
    """Safely extract a bounded workspace checkpoint archive into ``destination``.

    Enforces ``max_bytes`` (streaming actual decompressed bytes to stop gzip
    bombs), ``max_files``, symlink containment, and refuses ``.rsi`` paths.
    """
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer")
    if type(max_files) is not int or max_files <= 0:
        raise ValueError("max_files must be a positive integer")
    archive_path = Path(archive_path)
    destination = Path(destination)
    if destination.is_symlink():
        raise ValueError("workspace restore destination cannot be a symlink")
    destination.mkdir(parents=True, exist_ok=True)
    dest_real = destination.resolve(strict=True)
    restored = 0
    total_bytes = 0
    with tarfile.open(archive_path, "r:gz") as tar:
        members = tar.getmembers()
        if len(members) > max_files:
            raise ValueError(f"workspace archive exceeds max_files limit ({len(members)} > {max_files})")
        for member in members:
            if not member.isfile():
                raise ValueError(f"workspace archive contains non-regular member: {member.name!r}")
            rel = _relative(member.name)
            if ".rsi" in rel.parts:
                raise ValueError(f"workspace archive cannot contain .rsi paths: {member.name!r}")
            cursor = destination
            for part in rel.parts[:-1]:
                cursor = cursor / part
                if cursor.is_symlink():
                    raise ValueError(f"workspace restore cannot traverse symlink: {cursor}")
                cursor.mkdir(exist_ok=True)
            target = cursor / rel.name
            if target.is_symlink():
                raise ValueError(f"workspace restore cannot overwrite symlink: {target}")
            if not target.parent.resolve().is_relative_to(dest_real):
                raise ValueError("workspace restore path escapes destination")
            extracted = tar.extractfile(member)
            assert extracted is not None
            try:
                with target.open("wb") as out:
                    while True:
                        chunk = extracted.read(65536)
                        if not chunk:
                            break
                        total_bytes += len(chunk)
                        if total_bytes > max_bytes:
                            raise ValueError(
                                f"workspace archive exceeds max_bytes decompressed limit ({max_bytes} bytes)"
                            )
                        out.write(chunk)
            except BaseException:
                try:
                    target.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            os.chmod(target, (member.mode & 0o777) or 0o644)
            restored += 1
    return {
        "ok": True,
        "destination": str(destination),
        "restored_files": restored,
        "restored_bytes": total_bytes,
    }


def record_attempt_checkpoint(
    run_dir: Path,
    attempt_id: str,
    *,
    workspace_source: Path | None = None,
    session_archive: Path | None = None,
    harness: str,
    session_id: str,
    broker_state_path: Path | None = None,
    ledger_path: Path | None = None,
    object_store: Path | None = None,
    large_file_bytes: int = DEFAULT_LARGE_FILE_BYTES,
) -> Path:
    """Record a unified attempt checkpoint under ``heval/attempt_checkpoints/<attempt_id>/``."""
    attempt_id = _validate_attempt_id(attempt_id)
    engine = canonical_engine_name(harness)
    if not engine:
        raise ValueError("harness is required for attempt checkpoint")
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("session_id is required for attempt checkpoint")

    run_root = Path(run_dir)
    ckpt_dir = _reject_symlink_chain(run_root, *PurePosixPath(CHECKPOINTS_REL).parts, attempt_id)
    ckpt_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(ckpt_dir, 0o700)

    workspace_meta = None
    if workspace_source is not None:
        workspace_meta = _pack_bounded_workspace(
            Path(workspace_source),
            ckpt_dir / "workspace.tar.gz",
            large_file_bytes=large_file_bytes,
            object_store=object_store,
        )

    session_meta = None
    if session_archive is not None:
        src_archive = Path(session_archive)
        size, digest = _atomic_copy_file(src_archive, ckpt_dir / "native_session.tar.gz", mode=0o600)
        session_meta = {
            "archive": "native_session.tar.gz",
            "bytes": size,
            "sha256": digest,
        }

    broker_meta = None
    if broker_state_path is not None:
        src_broker = Path(broker_state_path)
        size, digest = _atomic_copy_file(src_broker, ckpt_dir / "broker_state.json", mode=0o600)
        broker_meta = {
            "file": "broker_state.json",
            "bytes": size,
            "sha256": digest,
        }

    ledger_meta = None
    if ledger_path is not None:
        src_ledger = Path(ledger_path)
        if src_ledger.is_symlink() or not src_ledger.is_file():
            raise ValueError(f"ledger_path must be a regular file: {src_ledger}")
        raw_ledger = src_ledger.read_bytes()
        line_count = sum(1 for line in raw_ledger.split(b"\n") if line.strip())
        ledger_meta = {
            "path": str(src_ledger),
            "byte_offset": len(raw_ledger),
            "line_count": line_count,
            "sha256": hashlib.sha256(raw_ledger).hexdigest(),
        }

    manifest = {
        "schema_version": ATTEMPT_CHECKPOINT_SCHEMA,
        "attempt_id": attempt_id,
        "harness": engine,
        "session_id": session_id,
        "recorded_at_wall": time.time(),
        "workspace": workspace_meta,
        "native_session": session_meta,
        "broker_state": broker_meta,
        "ledger_offset": ledger_meta,
    }
    manifest_path = ckpt_dir / "checkpoint.json"
    _atomic_write_json(manifest_path, manifest, mode=0o600)
    return manifest_path


def load_attempt_checkpoint(run_dir: Path, attempt_id: str) -> dict[str, Any]:
    """Load and validate an attempt checkpoint manifest and resolve its artifact paths."""
    attempt_id = _validate_attempt_id(attempt_id)
    run_root = Path(run_dir)
    ckpt_dir = _reject_symlink_chain(run_root, *PurePosixPath(CHECKPOINTS_REL).parts, attempt_id)
    manifest_path = ckpt_dir / "checkpoint.json"
    if manifest_path.is_symlink():
        raise ValueError(f"checkpoint manifest cannot be a symlink: {manifest_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"attempt checkpoint not found: {manifest_path}")
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != ATTEMPT_CHECKPOINT_SCHEMA:
        raise ValueError("invalid attempt checkpoint manifest schema")
    if raw.get("attempt_id") != attempt_id:
        raise ValueError("attempt checkpoint identity mismatch")

    result = dict(raw)
    result["checkpoint_dir"] = str(ckpt_dir)
    result["manifest_path"] = str(manifest_path)
    ws = raw.get("workspace")
    result["workspace_archive_path"] = (
        str(ckpt_dir / ws["archive"]) if isinstance(ws, dict) and ws.get("archive") else None
    )
    ns = raw.get("native_session")
    result["session_archive_path"] = (
        str(ckpt_dir / ns["archive"]) if isinstance(ns, dict) and ns.get("archive") else None
    )
    bs = raw.get("broker_state")
    result["broker_state_snapshot_path"] = (
        str(ckpt_dir / bs["file"]) if isinstance(bs, dict) and bs.get("file") else None
    )
    return result


def list_attempt_checkpoints(run_dir: Path) -> list[dict[str, Any]]:
    """List all valid attempt checkpoints under ``run_dir / CHECKPOINTS_REL``, oldest first."""
    run_root = Path(run_dir)
    base = run_root / CHECKPOINTS_REL
    if base.is_symlink() or not base.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    for child in sorted(base.iterdir()):
        if child.is_symlink() or not child.is_dir():
            continue
        if not _ATTEMPT_ID_RE.fullmatch(child.name):
            continue
        manifest_path = child / "checkpoint.json"
        if manifest_path.is_symlink() or not manifest_path.is_file():
            continue
        try:
            entries.append(load_attempt_checkpoint(run_root, child.name))
        except (OSError, ValueError):
            continue
    entries.sort(key=lambda item: (float(item.get("recorded_at_wall") or 0.0), str(item.get("attempt_id") or "")))
    return entries


# ---------------------------------------------------------------------------
# Deterministic attempt-boundary JSONL truncation for DSH, Codex, Claude Code
# ---------------------------------------------------------------------------

def _mentions_attempt(text: str, attempt_id: str) -> bool:
    if not text or attempt_id not in text:
        return False
    return re.search(rf"(?<![A-Za-z0-9_-]){re.escape(attempt_id)}(?![A-Za-z0-9_-])", text) is not None


def _extract_attempt_ids(text: str) -> set[str]:
    found = set(_ATTEMPT_FIELD_RE.findall(text))
    found.update(_ATTEMPT_TOKEN_RE.findall(text))
    return found


def _row_text(row: Mapping[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False)


def _dsh_call_id(row: Mapping[str, Any]) -> str | None:
    kind = row.get("type")
    data = row.get("data") if isinstance(row.get("data"), dict) else {}
    if kind == "tool/call":
        cid = data.get("callId") or data.get("call_id") or data.get("id")
        return str(cid) if isinstance(cid, str) and cid else None
    if kind == "tool/result":
        msg = data.get("message") if isinstance(data.get("message"), dict) else {}
        src = msg.get("source") if isinstance(msg.get("source"), dict) else {}
        cid = src.get("callId") or data.get("callId") or data.get("call_id")
        return str(cid) if isinstance(cid, str) and cid else None
    return None


def _is_dsh_tool_result(row: Mapping[str, Any]) -> bool:
    return row.get("type") == "tool/result"


def _is_codex_call(row: Mapping[str, Any]) -> tuple[bool, str | None]:
    if row.get("type") != "response_item":
        return False, None
    payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
    ptype = str(payload.get("type") or "")
    cid = payload.get("call_id")
    if cid and ptype.endswith("_call"):
        return True, str(cid)
    return False, None


def _is_codex_call_output(row: Mapping[str, Any]) -> tuple[bool, str | None]:
    if row.get("type") != "response_item":
        return False, None
    payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
    ptype = str(payload.get("type") or "")
    cid = payload.get("call_id")
    if cid and ptype.endswith("_call_output"):
        return True, str(cid)
    return False, None


def _claude_tool_use_ids(row: Mapping[str, Any]) -> list[str]:
    if row.get("type") != "assistant":
        return []
    msg = row.get("message") if isinstance(row.get("message"), dict) else {}
    content = msg.get("content")
    if not isinstance(content, list):
        return []
    return [
        str(block["id"])
        for block in content
        if isinstance(block, dict) and block.get("type") == "tool_use" and isinstance(block.get("id"), str) and block["id"]
    ]


def _claude_tool_result_ids(row: Mapping[str, Any]) -> list[str]:
    if row.get("type") != "user":
        return []
    msg = row.get("message") if isinstance(row.get("message"), dict) else {}
    content = msg.get("content")
    if not isinstance(content, list):
        return []
    return [
        str(block["tool_use_id"])
        for block in content
        if isinstance(block, dict)
        and block.get("type") == "tool_result"
        and isinstance(block.get("tool_use_id"), str)
        and block["tool_use_id"]
    ]


def _find_attempt_result_index(
    rows: list[dict[str, Any]],
    after_attempt: str,
    *,
    is_result_fn,
    is_new_turn_fn,
) -> int:
    """Locate the last tool_result / output row belonging to ``after_attempt`` before any newer attempt."""
    seen_before: set[str] = set()
    match_idx: int | None = None
    fallback_idx: int | None = None

    for idx, row in enumerate(rows):
        text = _row_text(row)
        is_res = is_result_fn(row)
        mentions = _mentions_attempt(text, after_attempt)
        found_ids = _extract_attempt_ids(text) if is_res else set()

        if match_idx is None:
            if is_res:
                if mentions:
                    match_idx = idx
                    seen_before.update(found_ids)
                else:
                    seen_before.update(found_ids)
            elif mentions and fallback_idx is None:
                fallback_idx = idx
        else:
            if is_new_turn_fn(row):
                break
            if is_res:
                newer_ids = {aid for aid in found_ids if aid != after_attempt and aid not in seen_before}
                if newer_ids and (_SUBMIT_HINT_RE.search(text) or any(aid.startswith(("att-", "fin-")) for aid in newer_ids)):
                    break
                if mentions:
                    match_idx = idx
                seen_before.update(found_ids)

    if match_idx is not None:
        return match_idx
    if fallback_idx is not None:
        return fallback_idx
    raise ValueError(f"attempt {after_attempt!r} not found in session transcript")


def _truncate_dsh(rows: list[dict[str, Any]], after_attempt: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not rows or rows[0].get("type") != "session" or rows[0].get("version") != 3:
        raise ValueError("invalid DSH v3 session header")
    match_idx = _find_attempt_result_index(
        rows,
        after_attempt,
        is_result_fn=_is_dsh_tool_result,
        is_new_turn_fn=lambda r: r.get("type") == "turn/start",
    )
    open_calls: set[str] = set()
    done_calls: set[str] = set()
    for row in rows[1 : match_idx + 1]:
        if row.get("type") == "tool/call":
            cid = _dsh_call_id(row)
            if cid:
                open_calls.add(cid)
        elif row.get("type") == "tool/result":
            cid = _dsh_call_id(row)
            if cid:
                done_calls.add(cid)

    cut_idx = match_idx
    # Include sibling tool/result rows belonging to calls already opened before match_idx.
    while cut_idx + 1 < len(rows):
        nxt = rows[cut_idx + 1]
        if nxt.get("type") == "tool/result":
            cid = _dsh_call_id(nxt)
            if cid and cid in open_calls and cid not in done_calls:
                done_calls.add(cid)
                cut_idx += 1
                continue
        break
    # Include trailing step/end or clean closing assistant/message + turn/end if no further tool calls follow.
    if cut_idx + 1 < len(rows) and rows[cut_idx + 1].get("type") == "step/end":
        cut_idx += 1
    if cut_idx + 1 < len(rows) and rows[cut_idx + 1].get("type") == "turn/end":
        cut_idx += 1
    else:
        probe = cut_idx + 1
        saw_turn_end = False
        while probe < len(rows):
            ptype = rows[probe].get("type")
            if ptype in {"tool/call", "tool/result", "turn/start"}:
                break
            if ptype == "turn/end":
                saw_turn_end = True
                break
            probe += 1
        if saw_turn_end:
            cut_idx = probe

    kept_raw = [copy.deepcopy(r) for r in rows[: cut_idx + 1]]
    completed_ids = {_dsh_call_id(r) for r in kept_raw[1:] if r.get("type") == "tool/result"} - {None}
    dropped_dangling: list[str] = []
    kept: list[dict[str, Any]] = [kept_raw[0]]
    for row in kept_raw[1:]:
        if row.get("type") == "tool/call":
            cid = _dsh_call_id(row)
            if cid and cid not in completed_ids:
                dropped_dangling.append(cid)
                continue
        kept.append(row)

    transitions = [r.get("type") for r in kept[1:] if r.get("type") in {"turn/start", "turn/end"}]
    synthesized_turn_end = False
    if not transitions or transitions[-1] != "turn/end":
        last_time = int(kept[0].get("createdAt") or 0)
        last_turn = 1
        for prev in reversed(kept[1:]):
            if isinstance(prev.get("time"), int):
                last_time = int(prev["time"])
                break
        for prev in reversed(kept[1:]):
            pdata = prev.get("data")
            if isinstance(pdata, dict) and isinstance(pdata.get("turn"), int):
                last_turn = int(pdata["turn"])
                break
        kept.append(
            {
                "type": "turn/end",
                "seq": 0,
                "time": last_time + 1,
                "data": {"turn": last_turn, "reason": {"kind": "completed"}},
            }
        )
        synthesized_turn_end = True

    for seq_idx, row in enumerate(kept[1:]):
        row["seq"] = seq_idx

    meta = {
        "cut_line_index": cut_idx,
        "dropped_dangling_calls": dropped_dangling,
        "synthesized_turn_end": synthesized_turn_end,
        "minimum_seq": len(kept) - 1,
        "cwd": kept[0].get("cwd"),
        "native_session_id": kept[0].get("id"),
    }
    return kept, meta


def _truncate_codex(rows: list[dict[str, Any]], after_attempt: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    def _is_new_user_turn(row: Mapping[str, Any]) -> bool:
        if row.get("type") == "turn_context":
            return True
        if row.get("type") == "response_item":
            payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
            if payload.get("type") == "message" and payload.get("role") == "user":
                return True
        return False

    match_idx = _find_attempt_result_index(
        rows,
        after_attempt,
        is_result_fn=lambda r: _is_codex_call_output(r)[0],
        is_new_turn_fn=_is_new_user_turn,
    )
    open_calls: set[str] = set()
    done_calls: set[str] = set()
    for row in rows[: match_idx + 1]:
        is_c, cid = _is_codex_call(row)
        if is_c and cid:
            open_calls.add(cid)
        is_o, oid = _is_codex_call_output(row)
        if is_o and oid:
            done_calls.add(oid)

    cut_idx = match_idx
    while cut_idx + 1 < len(rows):
        nxt = rows[cut_idx + 1]
        is_o, oid = _is_codex_call_output(nxt)
        if is_o and oid and oid in open_calls and oid not in done_calls:
            done_calls.add(oid)
            cut_idx += 1
            continue
        break
    while cut_idx + 1 < len(rows):
        nxt = rows[cut_idx + 1]
        kind = nxt.get("type")
        payload = nxt.get("payload") if isinstance(nxt.get("payload"), dict) else {}
        if kind == "token_usage_record" or (
            kind == "event_msg" and payload.get("type") in {"token_count", "turn_complete", "task_complete"}
        ):
            cut_idx += 1
            continue
        break

    kept_raw = [copy.deepcopy(r) for r in rows[: cut_idx + 1]]
    completed_ids: set[str] = set()
    for row in kept_raw:
        is_o, oid = _is_codex_call_output(row)
        if is_o and oid:
            completed_ids.add(oid)

    dropped_dangling: list[str] = []
    kept_pass1: list[dict[str, Any]] = []
    kept_call_ids: set[str] = set()
    for row in kept_raw:
        is_c, cid = _is_codex_call(row)
        if is_c and cid:
            if cid not in completed_ids:
                dropped_dangling.append(cid)
                continue
            kept_call_ids.add(cid)
        kept_pass1.append(row)

    kept: list[dict[str, Any]] = []
    for row in kept_pass1:
        is_o, oid = _is_codex_call_output(row)
        if is_o and oid and oid not in kept_call_ids:
            continue
        kept.append(row)

    thread_id = None
    cwd = None
    for row in kept:
        payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
        if row.get("type") == "session_meta":
            thread_id = payload.get("id") or thread_id
            cwd = payload.get("cwd") or cwd
        elif row.get("type") == "turn_context" and cwd is None:
            cwd = payload.get("cwd")
    meta = {
        "cut_line_index": cut_idx,
        "dropped_dangling_calls": dropped_dangling,
        "thread_id": thread_id,
        "native_session_id": thread_id,
        "cwd": cwd,
    }
    return kept, meta


def _truncate_claude(rows: list[dict[str, Any]], after_attempt: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    def _is_claude_user_prompt(row: Mapping[str, Any]) -> bool:
        return row.get("type") == "user" and not _claude_tool_result_ids(row)

    match_idx = _find_attempt_result_index(
        rows,
        after_attempt,
        is_result_fn=lambda r: bool(_claude_tool_result_ids(r)),
        is_new_turn_fn=_is_claude_user_prompt,
    )
    open_calls: set[str] = set()
    done_calls: set[str] = set()
    for row in rows[: match_idx + 1]:
        open_calls.update(_claude_tool_use_ids(row))
        done_calls.update(_claude_tool_result_ids(row))

    cut_idx = match_idx
    while cut_idx + 1 < len(rows):
        nxt_rids = _claude_tool_result_ids(rows[cut_idx + 1])
        if nxt_rids and any(rid in open_calls and rid not in done_calls for rid in nxt_rids):
            done_calls.update(nxt_rids)
            cut_idx += 1
            continue
        break

    probe = cut_idx + 1
    pure_assistant_end = None
    while probe < len(rows):
        row = rows[probe]
        rtype = row.get("type")
        if rtype == "assistant":
            if _claude_tool_use_ids(row):
                pure_assistant_end = None
                break
            pure_assistant_end = probe
            probe += 1
            continue
        if rtype == "user":
            break
        probe += 1
    if pure_assistant_end is not None:
        cut_idx = pure_assistant_end

    orig_parent: dict[str, str | None] = {}
    for row in rows:
        u = row.get("uuid")
        if isinstance(u, str) and u:
            p = row.get("parentUuid")
            orig_parent[u] = p if isinstance(p, str) and p else None

    kept_raw = [copy.deepcopy(r) for r in rows[: cut_idx + 1]]
    completed_ids: set[str] = set()
    for row in kept_raw:
        completed_ids.update(_claude_tool_result_ids(row))

    dropped_dangling: list[str] = []
    kept_pass1: list[dict[str, Any]] = []
    kept_tool_use_ids: set[str] = set()
    for row in kept_raw:
        if row.get("type") == "assistant":
            msg = row.get("message")
            if isinstance(msg, dict) and isinstance(msg.get("content"), list):
                new_content = []
                for block in msg["content"]:
                    if isinstance(block, dict) and block.get("type") == "tool_use":
                        tid = str(block.get("id") or "")
                        if tid and tid not in completed_ids:
                            dropped_dangling.append(tid)
                            continue
                        if tid:
                            kept_tool_use_ids.add(tid)
                    new_content.append(block)
                if not new_content:
                    continue
                msg["content"] = new_content
        kept_pass1.append(row)

    kept: list[dict[str, Any]] = []
    for row in kept_pass1:
        if row.get("type") == "user":
            msg = row.get("message")
            if isinstance(msg, dict) and isinstance(msg.get("content"), list):
                has_tr = any(isinstance(b, dict) and b.get("type") == "tool_result" for b in msg["content"])
                if has_tr:
                    new_content = [
                        b
                        for b in msg["content"]
                        if not (
                            isinstance(b, dict)
                            and b.get("type") == "tool_result"
                            and str(b.get("tool_use_id") or "") not in kept_tool_use_ids
                        )
                    ]
                    if not new_content:
                        continue
                    msg["content"] = new_content
        kept.append(row)

    surviving_uuids: set[str] = set()
    last_uuid: str | None = None
    session_uuid: str | None = None
    cwd: str | None = None
    for row in kept:
        if session_uuid is None and isinstance(row.get("sessionId"), str) and row["sessionId"].strip():
            session_uuid = row["sessionId"].strip()
        if cwd is None and isinstance(row.get("cwd"), str) and row["cwd"].strip():
            cwd = row["cwd"]
        if "parentUuid" in row and row["parentUuid"] is not None:
            parent = row["parentUuid"]
            if not isinstance(parent, str) or parent not in surviving_uuids:
                cursor = orig_parent.get(parent) if isinstance(parent, str) else None
                visited: set[str] = set()
                repaired = None
                while cursor is not None and cursor not in visited:
                    if cursor in surviving_uuids:
                        repaired = cursor
                        break
                    visited.add(cursor)
                    cursor = orig_parent.get(cursor)
                row["parentUuid"] = repaired if repaired is not None else last_uuid
        u = row.get("uuid")
        if isinstance(u, str) and u:
            surviving_uuids.add(u)
            last_uuid = u

    meta = {
        "cut_line_index": cut_idx,
        "dropped_dangling_calls": dropped_dangling,
        "last_uuid": last_uuid,
        "session_uuid": session_uuid,
        "native_session_id": session_uuid,
        "cwd": cwd,
    }
    return kept, meta


def _pi_tool_call_ids(row: Mapping[str, Any]) -> list[str]:
    if row.get("type") != "message":
        return []
    msg = row.get("message") if isinstance(row.get("message"), dict) else {}
    if msg.get("role") != "assistant":
        return []
    content = msg.get("content")
    if not isinstance(content, list):
        return []
    return [
        str(block["id"])
        for block in content
        if isinstance(block, dict)
        and block.get("type") == "toolCall"
        and isinstance(block.get("id"), str)
        and block["id"]
    ]


def _pi_tool_result_id(row: Mapping[str, Any]) -> str | None:
    if row.get("type") != "message":
        return None
    msg = row.get("message") if isinstance(row.get("message"), dict) else {}
    if msg.get("role") != "toolResult":
        return None
    cid = msg.get("toolCallId")
    return str(cid) if isinstance(cid, str) and cid else None


def _is_pi_tool_result(row: Mapping[str, Any]) -> bool:
    if row.get("type") != "message":
        return False
    msg = row.get("message") if isinstance(row.get("message"), dict) else {}
    return msg.get("role") == "toolResult"


def _is_pi_user_turn(row: Mapping[str, Any]) -> bool:
    if row.get("type") != "message":
        return False
    msg = row.get("message") if isinstance(row.get("message"), dict) else {}
    return msg.get("role") == "user"


def _truncate_pi(rows: list[dict[str, Any]], after_attempt: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    match_idx = _find_attempt_result_index(
        rows,
        after_attempt,
        is_result_fn=_is_pi_tool_result,
        is_new_turn_fn=_is_pi_user_turn,
    )
    open_calls: set[str] = set()
    done_calls: set[str] = set()
    for row in rows[: match_idx + 1]:
        open_calls.update(_pi_tool_call_ids(row))
        rid = _pi_tool_result_id(row)
        if rid:
            done_calls.add(rid)

    cut_idx = match_idx
    while cut_idx + 1 < len(rows):
        nxt_rid = _pi_tool_result_id(rows[cut_idx + 1])
        if nxt_rid and nxt_rid in open_calls and nxt_rid not in done_calls:
            done_calls.add(nxt_rid)
            cut_idx += 1
            continue
        break

    probe = cut_idx + 1
    pure_assistant_end = None
    while probe < len(rows):
        row = rows[probe]
        if row.get("type") == "message":
            msg = row.get("message") if isinstance(row.get("message"), dict) else {}
            role = msg.get("role")
            if role == "assistant":
                if _pi_tool_call_ids(row):
                    pure_assistant_end = None
                    break
                pure_assistant_end = probe
                probe += 1
                continue
            if role in {"user", "toolResult"}:
                break
        probe += 1
    if pure_assistant_end is not None:
        cut_idx = pure_assistant_end

    orig_parent: dict[str, str | None] = {}
    for row in rows:
        if row.get("type") == "session":
            continue
        eid = row.get("id")
        if isinstance(eid, str) and eid:
            pid = row.get("parentId")
            orig_parent[eid] = pid if isinstance(pid, str) and pid else None

    kept_raw = [copy.deepcopy(r) for r in rows[: cut_idx + 1]]
    completed_ids = {_pi_tool_result_id(r) for r in kept_raw} - {None}

    dropped_dangling: list[str] = []
    kept_pass1: list[dict[str, Any]] = []
    kept_call_ids: set[str] = set()
    for row in kept_raw:
        if row.get("type") == "message":
            msg = row.get("message")
            if isinstance(msg, dict) and msg.get("role") == "assistant" and isinstance(msg.get("content"), list):
                new_content = []
                for block in msg["content"]:
                    if isinstance(block, dict) and block.get("type") == "toolCall":
                        cid = str(block.get("id") or "")
                        if cid and cid not in completed_ids:
                            dropped_dangling.append(cid)
                            continue
                        if cid:
                            kept_call_ids.add(cid)
                    new_content.append(block)
                if not new_content:
                    continue
                msg["content"] = new_content
        kept_pass1.append(row)

    kept: list[dict[str, Any]] = []
    for row in kept_pass1:
        rid = _pi_tool_result_id(row)
        if rid and rid not in kept_call_ids:
            continue
        kept.append(row)

    surviving_ids: set[str] = set()
    last_entry_id: str | None = None
    session_uuid: str | None = None
    cwd: str | None = None
    for row in kept:
        if row.get("type") == "session":
            if isinstance(row.get("id"), str) and row["id"].strip():
                session_uuid = row["id"].strip()
            if isinstance(row.get("cwd"), str) and row["cwd"].strip():
                cwd = row["cwd"]
            continue
        if "parentId" in row and row["parentId"] is not None:
            parent = row["parentId"]
            if not isinstance(parent, str) or parent not in surviving_ids:
                cursor = orig_parent.get(parent) if isinstance(parent, str) else None
                visited: set[str] = set()
                repaired = None
                while cursor is not None and cursor not in visited:
                    if cursor in surviving_ids:
                        repaired = cursor
                        break
                    visited.add(cursor)
                    cursor = orig_parent.get(cursor)
                row["parentId"] = repaired if repaired is not None else last_entry_id
        eid = row.get("id")
        if isinstance(eid, str) and eid:
            surviving_ids.add(eid)
            last_entry_id = eid

    meta = {
        "cut_line_index": cut_idx,
        "dropped_dangling_calls": dropped_dangling,
        "last_entry_id": last_entry_id,
        "session_uuid": session_uuid,
        "native_session_id": session_uuid,
        "cwd": cwd,
    }
    return kept, meta


def _is_opencode_tool_result(row: Mapping[str, Any]) -> bool:
    if row.get("type") != "message":
        return False
    parts = row.get("parts")
    if not isinstance(parts, list):
        return False
    for part in parts:
        if not isinstance(part, dict) or part.get("type") != "tool":
            continue
        state = part.get("state") if isinstance(part.get("state"), dict) else {}
        if state.get("status") in {"completed", "error"} or "output" in state:
            return True
    return False


def _is_opencode_user_turn(row: Mapping[str, Any]) -> bool:
    if row.get("type") != "message":
        return False
    info = row.get("info") if isinstance(row.get("info"), dict) else {}
    return info.get("role") == "user"


def _truncate_opencode(rows: list[dict[str, Any]], after_attempt: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    match_idx = _find_attempt_result_index(
        rows,
        after_attempt,
        is_result_fn=_is_opencode_tool_result,
        is_new_turn_fn=_is_opencode_user_turn,
    )
    cut_idx = match_idx

    probe = cut_idx + 1
    pure_assistant_end = None
    while probe < len(rows):
        row = rows[probe]
        if row.get("type") == "message":
            info = row.get("info") if isinstance(row.get("info"), dict) else {}
            role = info.get("role")
            if role == "assistant":
                parts = row.get("parts") if isinstance(row.get("parts"), list) else []
                has_tool = any(isinstance(p, dict) and p.get("type") == "tool" for p in parts)
                if has_tool:
                    pure_assistant_end = None
                    break
                pure_assistant_end = probe
                probe += 1
                continue
            if role == "user":
                break
        probe += 1
    if pure_assistant_end is not None:
        cut_idx = pure_assistant_end

    # Track attempt IDs seen before match_idx so intra-message multi-tool rows can trim post-K tool parts cleanly.
    seen_before: set[str] = set()
    for row in rows[:match_idx]:
        seen_before.update(_extract_attempt_ids(_row_text(row)))

    kept_raw = [copy.deepcopy(r) for r in rows[: cut_idx + 1]]
    dropped_dangling: list[str] = []
    kept: list[dict[str, Any]] = []

    for idx, row in enumerate(kept_raw):
        if row.get("type") == "message" and isinstance(row.get("parts"), list):
            parts = row["parts"]
            if idx == match_idx:
                last_k_part = None
                for p_idx, part in enumerate(parts):
                    if _mentions_attempt(_row_text(part), after_attempt):
                        last_k_part = p_idx
                if last_k_part is not None:
                    trimmed_parts = list(parts[: last_k_part + 1])
                    for part in parts[last_k_part + 1 :]:
                        if isinstance(part, dict) and part.get("type") == "tool":
                            ptext = _row_text(part)
                            found_ids = _extract_attempt_ids(ptext)
                            newer = {aid for aid in found_ids if aid != after_attempt and aid not in seen_before}
                            if newer:
                                break
                        trimmed_parts.append(part)
                    parts = trimmed_parts

            cleaned_parts = []
            had_parts = bool(parts)
            for part in parts:
                if isinstance(part, dict) and part.get("type") == "tool":
                    state = part.get("state") if isinstance(part.get("state"), dict) else {}
                    status = state.get("status")
                    if status not in {"completed", "error"}:
                        cid = str(part.get("callID") or part.get("id") or "tool")
                        dropped_dangling.append(cid)
                        continue
                cleaned_parts.append(part)
            info = row.get("info") if isinstance(row.get("info"), dict) else {}
            if had_parts and not cleaned_parts and info.get("role") == "assistant":
                continue
            row["parts"] = cleaned_parts
        kept.append(row)

    opencode_sid: str | None = None
    cwd: str | None = None
    for row in kept:
        info = row.get("info") if isinstance(row.get("info"), dict) else {}
        if row.get("type") == "session":
            if isinstance(info.get("id"), str) and info["id"].strip():
                opencode_sid = info["id"].strip()
            rcwd = info.get("directory") or info.get("cwd")
            if isinstance(rcwd, str) and rcwd.strip():
                cwd = rcwd
        elif row.get("type") == "message" and opencode_sid is None:
            if isinstance(info.get("sessionID"), str) and info["sessionID"].strip():
                opencode_sid = info["sessionID"].strip()

    meta = {
        "cut_line_index": cut_idx,
        "dropped_dangling_calls": dropped_dangling,
        "opencode_session_id": opencode_sid,
        "native_session_id": opencode_sid,
        "cwd": cwd,
    }
    return kept, meta


#: Fail-closed attempt-boundary truncation registry (all 5 shipped engines).
_TRUNCATE_HANDLERS = {
    "dsh": _truncate_dsh,
    "codex": _truncate_codex,
    "claude-code": _truncate_claude,
    "pi": _truncate_pi,
    "opencode": _truncate_opencode,
}


def truncate_session_after_attempt(
    harness: str,
    raw_bytes: bytes,
    *,
    after_attempt: str,
    encoding: str = "jsonl",
) -> tuple[bytes, dict[str, Any]]:
    """Deterministically truncate a native session transcript at attempt K."""
    after_attempt = _validate_attempt_id(after_attempt)
    engine = canonical_engine_name(harness)
    handler = _TRUNCATE_HANDLERS.get(engine)
    if handler is None:
        raise ValueError(f"unsupported harness for attempt-boundary truncation: {harness!r}")
    if encoding not in {"jsonl", "zstd_jsonl"}:
        raise ValueError(f"unsupported session encoding: {encoding!r}")

    decode_limit = max(DEFAULT_MAX_BYTES, len(raw_bytes) * 16)
    decoded = _decode(raw_bytes, encoding, decode_limit)
    try:
        rows = [json.loads(line) for line in decoded.split(b"\n") if line.strip()]
    except ValueError as error:
        raise ValueError(f"invalid JSONL session records: {error}") from None
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError("session contains no valid JSON object records")

    kept, engine_meta = handler(rows, after_attempt)

    encoded_jsonl = ("\n".join(json.dumps(row, ensure_ascii=False) for row in kept) + "\n").encode("utf-8")
    out_bytes = zstd_compress_dsh_session(encoded_jsonl) if encoding == "zstd_jsonl" else encoded_jsonl
    metadata = {
        "harness": engine,
        "after_attempt": after_attempt,
        "encoding": encoding,
        "original_records": len(rows),
        "kept_records": len(kept),
        "dropped_records": len(rows) - len(kept),
        **engine_meta,
    }
    return out_bytes, metadata


# ---------------------------------------------------------------------------
# Legacy run synthesis (strictly READ-ONLY on source run_dir)
# ---------------------------------------------------------------------------

def _read_json_if_regular(path: Path) -> dict[str, Any] | None:
    if path.is_symlink() or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _discover_legacy_session_archive(run_dir: Path) -> tuple[Path, str]:
    """Find the best available native checkpoint or trace archive in a legacy run."""
    candidates: list[tuple[Path, str]] = [
        (run_dir / "agent_process" / "native_checkpoint" / "native_checkpoint.tar.gz", "native_checkpoint"),
        (run_dir / "agent_process" / "native_checkpoint" / "native_checkpoint_snapshot.tar.gz", "native_checkpoint_snapshot"),
        (run_dir / "agent_process" / "native_trace" / "session_evidence.tar.gz", "native_trace"),
        (run_dir / "agent_process" / "native_trace" / "session_evidence_snapshot.tar.gz", "native_trace_snapshot"),
    ]
    resumes_dir = run_dir / "control" / "resumes"
    if resumes_dir.is_dir() and not resumes_dir.is_symlink():
        episode_dirs = sorted(
            (p for p in resumes_dir.glob("*/*") if p.is_dir() and not p.is_symlink()),
            key=lambda p: p.stat().st_mtime_ns,
            reverse=True,
        )
        for ep in episode_dirs:
            candidates.extend(
                [
                    (ep / "agent_process" / "native_checkpoint" / "native_checkpoint.tar.gz", "native_checkpoint"),
                    (ep / "agent_process" / "native_checkpoint" / "native_checkpoint_snapshot.tar.gz", "native_checkpoint_snapshot"),
                    (ep / "agent_process" / "native_trace" / "session_evidence.tar.gz", "native_trace"),
                    (ep / "agent_process" / "native_trace" / "session_evidence_snapshot.tar.gz", "native_trace_snapshot"),
                ]
            )
    for candidate, kind in candidates:
        if candidate.is_file() and not candidate.is_symlink():
            return candidate, kind
    raise FileNotFoundError(f"no native checkpoint or trace archive found in legacy run: {run_dir}")


def _extract_primary_session_from_archive(
    archive_path: Path,
    source_kind: str,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> tuple[bytes, str, str, dict[str, Any]]:
    """Return ``(raw_bytes, member_rel_path, encoding, archive_manifest)`` with bounded tar reads."""
    with tarfile.open(archive_path, "r:gz") as tar:
        manifest_member = tar.getmember("manifest.json")
        if not manifest_member.isfile():
            raise ValueError("legacy session archive manifest is not a regular file")
        manifest_raw = _safe_read_tar_member(tar, manifest_member, 512 * 1024)
        try:
            manifest = json.loads(manifest_raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise ValueError("legacy session archive has invalid manifest") from None
        if not isinstance(manifest, dict):
            raise ValueError("legacy session archive has invalid manifest")

        meta = manifest.get("metadata") if isinstance(manifest.get("metadata"), dict) else {}
        preferred_sid = str(
            meta.get("opencode_session_id")
            or manifest.get("native_session_id")
            or meta.get("session_uuid")
            or ""
        ).strip()

        if source_kind.startswith("native_checkpoint"):
            rel = str(manifest.get("session_relative_path") or "")
            files = manifest.get("files")
            if not rel and isinstance(files, list) and files and isinstance(files[0], dict):
                rel = str(files[0].get("path") or "")
            if not rel:
                raise ValueError("legacy checkpoint manifest lacks session_relative_path")
            encoding = "zstd_jsonl" if rel.endswith(".zstd") else "jsonl"
            if isinstance(files, list):
                for item in files:
                    if isinstance(item, dict) and item.get("path") == rel and item.get("format"):
                        encoding = str(item["format"])
                        break
                if encoding not in {"jsonl", "zstd_jsonl"}:
                    jsonl_items = [
                        item
                        for item in files
                        if isinstance(item, dict)
                        and item.get("format") in {"jsonl", "zstd_jsonl"}
                        and item.get("path")
                    ]
                    chosen_jsonl = None
                    if preferred_sid:
                        for item in jsonl_items:
                            if preferred_sid in str(item.get("path") or ""):
                                chosen_jsonl = item
                                break
                    if chosen_jsonl is None and jsonl_items:
                        chosen_jsonl = jsonl_items[0]
                    if chosen_jsonl is not None:
                        rel = str(chosen_jsonl["path"])
                        encoding = str(chosen_jsonl["format"])
            _relative(rel)
            member = tar.getmember(rel)
            if not member.isfile():
                raise ValueError("legacy checkpoint member is not a regular file")
            raw = _safe_read_tar_member(tar, member, max_bytes)
            return raw, rel, encoding, manifest

        files = manifest.get("files")
        if not isinstance(files, list) or not files:
            raise ValueError("legacy trace archive has no files")
        jsonl_candidates = [item for item in files if isinstance(item, dict) and item.get("kind") == "native_jsonl"]
        if not jsonl_candidates:
            jsonl_candidates = [item for item in files if isinstance(item, dict) and item.get("path")]
        if not jsonl_candidates:
            raise ValueError("legacy trace archive has no readable files")
        chosen = None
        if preferred_sid:
            for item in jsonl_candidates:
                if preferred_sid in str(item.get("path") or ""):
                    chosen = item
                    break
        if chosen is None:
            chosen = jsonl_candidates[0]
        rel = str(chosen["path"])
        _relative(rel)
        member = tar.getmember(rel)
        if not member.isfile():
            raise ValueError("legacy trace member is not a regular file")
        raw = _safe_read_tar_member(tar, member, max_bytes)
        return raw, rel, "jsonl", manifest


def _extract_dsh_session_meta(raw_session: bytes, encoding: str, fallback_sid: str) -> dict[str, Any]:
    from multivac_rsi.runner.trace_evidence import _decode

    decoded = _decode(raw_session, encoding, DEFAULT_MAX_BYTES)
    max_seq = -1
    cwd = "/workspace"
    header_sid = fallback_sid
    for line in decoded.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line.decode("utf-8", errors="replace"))
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        if row.get("type") == "session" and row.get("version") == 3:
            if isinstance(row.get("id"), str) and row["id"].strip():
                header_sid = row["id"].strip()
            if isinstance(row.get("cwd"), str) and row["cwd"].strip():
                cwd = row["cwd"].strip()
        elif isinstance(row.get("seq"), int) and row["seq"] > max_seq:
            max_seq = row["seq"]
    return {
        "native_session_id": header_sid,
        "minimum_seq": max_seq + 1,
        "cwd": cwd,
    }


def _extract_codex_session_meta(raw_session: bytes, _encoding: str, fallback_sid: str) -> dict[str, Any]:
    thread_id = fallback_sid
    cwd = "/workspace"
    for line in raw_session.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line.decode("utf-8", errors="replace"))
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("type") == "session_meta" and isinstance(row.get("payload"), dict):
            payload = row["payload"]
            if isinstance(payload.get("id"), str) and payload["id"].strip():
                thread_id = payload["id"].strip()
            if isinstance(payload.get("cwd"), str) and payload["cwd"].strip():
                cwd = payload["cwd"].strip()
            break
    return {"thread_id": thread_id, "native_session_id": thread_id, "cwd": cwd}


def _extract_claude_session_meta(raw_session: bytes, _encoding: str, fallback_sid: str) -> dict[str, Any]:
    session_uuid = fallback_sid
    cwd = "/workspace"
    for line in raw_session.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line.decode("utf-8", errors="replace"))
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        if isinstance(row.get("sessionId"), str) and row["sessionId"].strip():
            session_uuid = row["sessionId"].strip()
            if isinstance(row.get("cwd"), str) and row["cwd"].strip():
                cwd = row["cwd"].strip()
            break
    return {"session_uuid": session_uuid, "native_session_id": session_uuid, "cwd": cwd}


def _pack_dsh_synthesized(
    *,
    session_id: str,
    raw_session: bytes,
    destination: Path,
    source_rel: str,
    source_kind: str,
    source_encoding: str,
    session_meta: Mapping[str, Any],
    max_bytes: int,
    secrets,
    allow_auto_redact: bool,
) -> tuple[str, bool]:
    zstd_payload = raw_session if source_encoding == "zstd_jsonl" else zstd_compress_dsh_session(raw_session)
    header_sid = str(session_meta.get("native_session_id") or session_id)
    effective_sid = header_sid
    rel_path = (
        source_rel
        if (
            source_kind.startswith("native_checkpoint")
            and source_rel.startswith("sessions/")
            and PurePosixPath(source_rel).parent.name == effective_sid
            and source_rel.endswith("session.v3.jsonl.zstd")
        )
        else f"sessions/synthesized/{effective_sid}/session.v3.jsonl.zstd"
    )
    manifest = {
        "schema_version": NATIVE_CKPT_V1,
        "engine": "dsh",
        "session_id": effective_sid,
        "format": "dsh_native_text",
        "session_relative_path": rel_path,
        "session_sha256": hashlib.sha256(zstd_payload).hexdigest(),
        "bytes": len(zstd_payload),
        "minimum_seq": int(session_meta["minimum_seq"]),
        "cwd": str(session_meta.get("cwd") or "/workspace"),
    }
    _write_checkpoint_tar(destination, manifest, [(rel_path, zstd_payload)])
    validate_sid = session_id if _is_valid_epoch_session_id(effective_sid, session_id) else effective_sid
    return validate_sid, False


def _pack_v2_synthesized(
    *,
    engine: str,
    session_id: str,
    native_session_id: str,
    rel_path: str,
    raw_session: bytes,
    destination: Path,
    max_bytes: int,
    secrets,
    allow_auto_redact: bool,
    checkpoint_format: str | None = None,
) -> tuple[str, bool]:
    from multivac_rsi.runner.native_checkpoint import NativeCheckpointCredentialError

    redacted = False
    try:
        pack_native_checkpoint_v2(
            engine=engine,
            session_id=session_id,
            native_session_id=native_session_id,
            files=[{"path": rel_path, "data": raw_session, "format": "jsonl", "role": "primary"}],
            destination=destination,
            max_bytes=max_bytes,
            secrets=secrets,
            checkpoint_format=checkpoint_format,
        )
    except NativeCheckpointCredentialError:
        if not allow_auto_redact:
            raise
        pack_native_checkpoint_v2(
            engine=engine,
            session_id=session_id,
            native_session_id=native_session_id,
            files=[{"path": rel_path, "data": raw_session, "format": "jsonl", "role": "primary"}],
            destination=destination,
            max_bytes=max_bytes,
            secrets=secrets,
            checkpoint_format=checkpoint_format,
            redact_credentials=True,
        )
        redacted = True
    return session_id, redacted


_CODEX_CANONICAL_ROLLOUT_RE = re.compile(
    r"^rollout-(\d{4})-(\d{2})-(\d{2})T(\d{2})-(\d{2})-(\d{2})-.+\.jsonl$"
)
_ISO_TS_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})")


def _canonical_codex_rollout_rel_path(source_rel: str, thread_id: str, raw_session: bytes) -> str:
    """Return a Codex-canonical ``sessions/YYYY/MM/DD/rollout-YYYY-MM-DDTHH-MM-SS-<id>.jsonl`` path."""
    basename = PurePosixPath(source_rel).name if source_rel else ""
    m = _CODEX_CANONICAL_ROLLOUT_RE.match(basename)
    if source_rel.startswith("sessions/") and m:
        return source_rel
    if m:
        return f"sessions/{m.group(1)}/{m.group(2)}/{m.group(3)}/{basename}"
    y, mo, d, hh, mm, ss = "2026", "01", "01", "00", "00", "00"
    first_line = raw_session.split(b"\n", 1)[0].strip()
    if first_line:
        try:
            obj = json.loads(first_line)
            ts = obj.get("timestamp") if isinstance(obj, dict) else None
            if not ts and isinstance(obj, dict) and isinstance(obj.get("payload"), dict):
                ts = obj["payload"].get("timestamp")
            if isinstance(ts, str):
                tm = _ISO_TS_RE.match(ts)
                if tm:
                    y, mo, d, hh, mm, ss = tm.groups()
        except ValueError:
            pass
    return f"sessions/{y}/{mo}/{d}/rollout-{y}-{mo}-{d}T{hh}-{mm}-{ss}-{thread_id}.jsonl"


def _pack_codex_synthesized(
    *,
    session_id: str,
    raw_session: bytes,
    destination: Path,
    source_rel: str,
    source_kind: str,
    source_encoding: str,
    session_meta: Mapping[str, Any],
    max_bytes: int,
    secrets,
    allow_auto_redact: bool,
) -> tuple[str, bool]:
    thread_id = str(session_meta.get("thread_id") or session_meta.get("native_session_id") or session_id)
    rel_path = _canonical_codex_rollout_rel_path(source_rel, thread_id, raw_session)
    return _pack_v2_synthesized(
        engine="codex",
        session_id=session_id,
        native_session_id=thread_id,
        rel_path=rel_path,
        raw_session=raw_session,
        destination=destination,
        max_bytes=max_bytes,
        secrets=secrets,
        allow_auto_redact=allow_auto_redact,
    )


def _pack_claude_synthesized(
    *,
    session_id: str,
    raw_session: bytes,
    destination: Path,
    source_rel: str,
    source_kind: str,
    source_encoding: str,
    session_meta: Mapping[str, Any],
    max_bytes: int,
    secrets,
    allow_auto_redact: bool,
) -> tuple[str, bool]:
    session_uuid = str(session_meta.get("session_uuid") or session_meta.get("native_session_id") or session_id)
    rel_path = (
        source_rel
        if source_rel.startswith("projects/") and source_rel.endswith(".jsonl")
        else f"projects/synthesized/{session_uuid}.jsonl"
    )
    return _pack_v2_synthesized(
        engine="claude-code",
        session_id=session_id,
        native_session_id=session_uuid,
        rel_path=rel_path,
        raw_session=raw_session,
        destination=destination,
        max_bytes=max_bytes,
        secrets=secrets,
        allow_auto_redact=allow_auto_redact,
    )


def _extract_pi_session_meta(raw_session: bytes, _encoding: str, fallback_sid: str) -> dict[str, Any]:
    session_uuid = fallback_sid
    cwd = "/workspace"
    last_entry_id = None
    for line in raw_session.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line.decode("utf-8", errors="replace"))
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        if row.get("type") == "session":
            if isinstance(row.get("id"), str) and row["id"].strip():
                session_uuid = row["id"].strip()
            if isinstance(row.get("cwd"), str) and row["cwd"].strip():
                cwd = row["cwd"].strip()
        elif isinstance(row.get("id"), str) and row["id"].strip():
            last_entry_id = row["id"].strip()
    return {
        "session_uuid": session_uuid,
        "native_session_id": session_uuid,
        "cwd": cwd,
        "last_entry_id": last_entry_id,
    }


def _extract_opencode_session_meta(raw_session: bytes, _encoding: str, fallback_sid: str) -> dict[str, Any]:
    opencode_sid = fallback_sid
    cwd = "/workspace"
    for line in raw_session.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line.decode("utf-8", errors="replace"))
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        info = row.get("info") if isinstance(row.get("info"), dict) else {}
        if row.get("type") == "session":
            if isinstance(info.get("id"), str) and info["id"].strip():
                opencode_sid = info["id"].strip()
            rcwd = info.get("directory") or info.get("cwd")
            if isinstance(rcwd, str) and rcwd.strip():
                cwd = rcwd.strip()
            break
        if row.get("type") == "message" and isinstance(info.get("sessionID"), str) and info["sessionID"].strip():
            opencode_sid = info["sessionID"].strip()
    return {
        "opencode_session_id": opencode_sid,
        "native_session_id": opencode_sid,
        "cwd": cwd,
    }


def _pack_pi_synthesized(
    *,
    session_id: str,
    raw_session: bytes,
    destination: Path,
    source_rel: str,
    source_kind: str,
    source_encoding: str,
    session_meta: Mapping[str, Any],
    max_bytes: int,
    secrets,
    allow_auto_redact: bool,
) -> tuple[str, bool]:
    session_uuid = str(session_meta.get("session_uuid") or session_meta.get("native_session_id") or session_id).strip()
    if not is_safe_session_uuid(session_uuid):
        raise ValueError(f"invalid pi session_uuid: {session_uuid!r}")
    src_name = PurePosixPath(source_rel).name if source_rel else ""
    rel_path = src_name if (src_name.endswith(".jsonl") and session_uuid in src_name) else f"{session_uuid}.jsonl"
    return _pack_v2_synthesized(
        engine="pi",
        session_id=session_id,
        native_session_id=session_uuid,
        rel_path=rel_path,
        raw_session=raw_session,
        destination=destination,
        max_bytes=max_bytes,
        secrets=secrets,
        allow_auto_redact=allow_auto_redact,
        checkpoint_format="pi_session_jsonl",
    )


def _pack_opencode_synthesized(
    *,
    session_id: str,
    raw_session: bytes,
    destination: Path,
    source_rel: str,
    source_kind: str,
    source_encoding: str,
    session_meta: Mapping[str, Any],
    max_bytes: int,
    secrets,
    allow_auto_redact: bool,
) -> tuple[str, bool]:
    opencode_sid = str(session_meta.get("opencode_session_id") or session_meta.get("native_session_id") or session_id).strip()
    if opencode_sid.startswith("ses_"):
        if not is_valid_opencode_session_id(opencode_sid):
            raise ValueError(f"invalid opencode session id: {opencode_sid!r}")
    elif not is_safe_session_uuid(opencode_sid):
        raise ValueError(f"invalid opencode session id: {opencode_sid!r}")
    safe_name = re.sub(r"[^A-Za-z0-9_-]", "_", opencode_sid) or "session"
    rel_path = f"opencode_trace/{safe_name}.jsonl"
    return _pack_v2_synthesized(
        engine="opencode",
        session_id=session_id,
        native_session_id=opencode_sid,
        rel_path=rel_path,
        raw_session=raw_session,
        destination=destination,
        max_bytes=max_bytes,
        secrets=secrets,
        allow_auto_redact=allow_auto_redact,
        checkpoint_format="opencode_export_jsonl",
    )


#: Single fail-closed engine dispatch registry for all 5 shipped engines
#: (DSH, Codex, Claude Code, Pi, OpenCode) with zero fallback to DSH.
_META_EXTRACTORS = {
    "dsh": _extract_dsh_session_meta,
    "codex": _extract_codex_session_meta,
    "claude-code": _extract_claude_session_meta,
    "pi": _extract_pi_session_meta,
    "opencode": _extract_opencode_session_meta,
}

_PACK_HANDLERS = {
    "dsh": _pack_dsh_synthesized,
    "codex": _pack_codex_synthesized,
    "claude-code": _pack_claude_synthesized,
    "pi": _pack_pi_synthesized,
    "opencode": _pack_opencode_synthesized,
}


def pack_synthesized_session_archive(
    *,
    engine: str,
    session_id: str,
    raw_session: bytes,
    destination: Path,
    source_rel: str = "",
    source_kind: str = "session_evidence",
    source_encoding: str = "jsonl",
    session_meta: Mapping[str, Any] | None = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
    secrets=(),
    allow_auto_redact: bool = False,
) -> dict[str, Any]:
    """Pack and validate a synthesized native checkpoint archive via the fail-closed engine registry.

    Raises :class:`ValueError` for unsupported engines (never silently falls back
    to ``dsh``). Surfaces ``redacted=True`` when ``allow_auto_redact=True``
    triggers credential redaction on a legacy trace.
    """
    canonical = canonical_engine_name(engine)
    handler = _PACK_HANDLERS.get(canonical)
    meta_extractor = _META_EXTRACTORS.get(canonical)
    if handler is None or meta_extractor is None:
        raise ValueError(f"unsupported checkpoint engine: {engine!r}")
    resolved_meta = dict(session_meta) if session_meta is not None else meta_extractor(
        raw_session, source_encoding, session_id
    )
    effective_sid = str(session_id or resolved_meta.get("native_session_id") or "").strip()
    if not effective_sid:
        raise ValueError("session_id is required to pack a synthesized checkpoint archive")
    validate_sid, redacted = handler(
        session_id=effective_sid,
        raw_session=raw_session,
        destination=Path(destination),
        source_rel=source_rel,
        source_kind=source_kind,
        source_encoding=source_encoding,
        session_meta=resolved_meta,
        max_bytes=max_bytes,
        secrets=secrets,
        allow_auto_redact=allow_auto_redact,
    )
    verified = validate_native_checkpoint(
        Path(destination),
        session_id=validate_sid,
        max_bytes=max_bytes,
        secrets=secrets,
        engine=canonical,
    )
    return {
        "engine": canonical,
        "session_id": verified["session_id"],
        "verified": verified,
        "redacted": redacted,
        "session_meta": resolved_meta,
    }


def synthesize_attempt_checkpoint_from_legacy(
    run_dir: Path,
    *,
    after_attempt: str | None = None,
    harness: str | None = None,
    session_id: str | None = None,
    output_dir: Path | None = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
    secrets=(),
) -> dict[str, Any]:
    """Build a validated restore bundle from an interrupted legacy run (strictly read-only on ``run_dir``)."""
    run_root = Path(run_dir)
    if run_root.is_symlink() or not run_root.is_dir():
        raise ValueError(f"legacy run_dir must be an existing directory: {run_root}")

    broker_path = run_root / "heval" / "broker_state.json"
    broker_state = _read_json_if_regular(broker_path)
    completed_ids: list[str] = []
    if broker_state and isinstance(broker_state.get("history"), list):
        for entry in broker_state["history"]:
            if isinstance(entry, dict) and isinstance(entry.get("attempt_id"), str):
                completed_ids.append(entry["attempt_id"])

    frozen_root = run_root / "heval" / "frozen_candidates"
    if after_attempt is None:
        if completed_ids:
            after_attempt = completed_ids[-1]
        elif frozen_root.is_dir() and not frozen_root.is_symlink():
            cands = sorted(
                p.name for p in frozen_root.iterdir()
                if not p.is_symlink() and _ATTEMPT_ID_RE.fullmatch(p.name)
            )
            if cands:
                after_attempt = cands[-1]
    if after_attempt is None:
        raise ValueError("no completed attempt found in legacy run")
    after_attempt = _validate_attempt_id(after_attempt)
    if completed_ids and after_attempt not in completed_ids:
        raise ValueError(f"attempt {after_attempt!r} is not a completed attempt in broker_state.json")

    frozen_candidate_path: Path | None = None
    if frozen_root.is_dir() and not frozen_root.is_symlink():
        cand_path = frozen_root / after_attempt
        if cand_path.exists() and not cand_path.is_symlink():
            frozen_candidate_path = cand_path

    source_archive, source_kind = _discover_legacy_session_archive(run_root)
    raw_session, source_rel, source_encoding, archive_manifest = _extract_primary_session_from_archive(
        source_archive, source_kind, max_bytes=max_bytes
    )
    if source_encoding not in {"jsonl", "zstd_jsonl"}:
        for fallback_rel, fallback_kind in (
            ("agent_process/native_trace/session_evidence.tar.gz", "native_trace"),
            ("agent_process/native_trace/session_evidence_snapshot.tar.gz", "native_trace_snapshot"),
        ):
            fb_path = run_root / fallback_rel
            if fb_path.is_file() and not fb_path.is_symlink():
                source_archive, source_kind = fb_path, fallback_kind
                raw_session, source_rel, source_encoding, archive_manifest = _extract_primary_session_from_archive(
                    source_archive, source_kind, max_bytes=max_bytes
                )
                break

    run_cfg = _read_json_if_regular(run_root / "control" / "run_config.json") or {}
    report = _read_json_if_regular(run_root / "agent_process" / "report.json") or {}
    resolved_harness = canonical_engine_name(
        harness
        or archive_manifest.get("engine")
        or (run_cfg.get("agent") or {}).get("harness")
        or report.get("harness")
    )
    if not resolved_harness:
        raise ValueError("could not determine harness for legacy run")

    resolved_session_id = str(
        session_id
        or archive_manifest.get("session_id")
        or report.get("session_id")
        or (run_cfg.get("agent") or {}).get("session_id")
        or "legacy-session"
    )

    truncated_raw, trunc_meta = truncate_session_after_attempt(
        resolved_harness,
        raw_session,
        after_attempt=after_attempt,
        encoding=source_encoding,
    )

    with tempfile.TemporaryDirectory(prefix="rsi-legacy-synth-") as tmpdir:
        synth_path = Path(tmpdir) / "native_checkpoint.tar.gz"
        packed_meta = pack_synthesized_session_archive(
            engine=resolved_harness,
            session_id=resolved_session_id,
            raw_session=truncated_raw,
            destination=synth_path,
            source_rel=source_rel,
            source_kind=source_kind,
            source_encoding=source_encoding,
            session_meta=trunc_meta,
            max_bytes=max_bytes,
            secrets=secrets,
            allow_auto_redact=False,
        )
        verified = packed_meta["verified"]
        archive_bytes = synth_path.read_bytes()

        written_archive_path: str | None = None
        if output_dir is not None:
            out_root = Path(output_dir)
            if out_root.is_symlink():
                raise ValueError("output_dir cannot be a symlink")
            out_root.mkdir(parents=True, exist_ok=True, mode=0o700)
            dest = out_root / "native_checkpoint.tar.gz"
            _atomic_copy_file(synth_path, dest, mode=0o600)
            written_archive_path = str(dest)

    ws_source: Path | None = None
    for candidate_ws in (run_root / "workspace", run_root / "agent_workspace"):
        if candidate_ws.is_dir() and not candidate_ws.is_symlink():
            ws_source = candidate_ws
            break

    return {
        "schema_version": ATTEMPT_CHECKPOINT_SCHEMA,
        "synthesized": True,
        "run_dir": str(run_root),
        "after_attempt": after_attempt,
        "harness": resolved_harness,
        "session_id": verified["session_id"],
        "native_session_id": str(
            verified.get("native_session_id")
            or trunc_meta.get("native_session_id")
            or verified["session_id"]
        ),
        "source_archive": str(source_archive),
        "source_kind": source_kind,
        "frozen_candidate_path": str(frozen_candidate_path) if frozen_candidate_path else None,
        "workspace_source_path": str(ws_source) if ws_source else None,
        "broker_state_path": str(broker_path) if broker_path.is_file() else None,
        "checkpoint_manifest": verified,
        "archive_sha256": verified["archive_sha256"],
        "archive_bytes": archive_bytes,
        "archive_path": written_archive_path,
        "truncation": trunc_meta,
    }


__all__ = [
    "ATTEMPT_CHECKPOINT_SCHEMA",
    "CHECKPOINTS_REL",
    "DEFAULT_LARGE_FILE_BYTES",
    "DEFAULT_MAX_RESTORE_BYTES",
    "DEFAULT_MAX_RESTORE_FILES",
    "list_attempt_checkpoints",
    "load_attempt_checkpoint",
    "pack_synthesized_session_archive",
    "record_attempt_checkpoint",
    "restore_workspace_archive",
    "synthesize_attempt_checkpoint_from_legacy",
    "truncate_session_after_attempt",
]
