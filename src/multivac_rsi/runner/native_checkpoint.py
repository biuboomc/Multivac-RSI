"""Exact private native text-session checkpoints, separate from sanitized audit logs.

Checkpoint restoration never recreates research files or resets run authority.
Supports backward-compatible DSH v1 checkpoints (``multivac_rsi.native_checkpoint.v1``)
and multi-engine v2 checkpoints (``multivac_rsi.native_checkpoint.v2``) for DSH,
Codex, Claude Code, and any Phase-2/plugin engine implementing the engine
checkpoint protocol (``checkpoint_sources`` / ``restore_checkpoint``).
"""
from __future__ import annotations

import ctypes
import hashlib
import inspect
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import sqlite3
import tarfile
import tempfile
from typing import Mapping, Sequence
from urllib.parse import quote

from multivac_rsi import legacy_identifiers
from multivac_rsi.runner.trace_evidence import (
    BEARER_PATTERN,
    SK_TOKEN_PATTERN,
    TraceEvidenceError,
    _decode,
    _read_source,
    _redact,
    _relative,
    _text_values,
    _zstd_library,
)

SCHEMA = "multivac_rsi.native_checkpoint.v1"
SCHEMA_V2 = "multivac_rsi.native_checkpoint.v2"
ARCHIVE_REL = ".rsi/native_checkpoint.tar.gz"
RECEIPT_REL = ".rsi/native_checkpoint_receipt.json"
DEFAULT_MAX_BYTES = 64 * 1024 * 1024

#: Where the worker leaves the newest checkpoint while the session runs, beside
#: the native-trace stream snapshot (runner.trace_evidence.STREAM_ARCHIVE_REL).
STREAM_ARCHIVE_REL = ".rsi/native_checkpoint_stream.tar.gz"
STREAM_RECEIPT_REL = ".rsi/native_checkpoint_stream_receipt.json"

_ENGINE_ALIASES = {
    "claude": "claude-code",
    "claude_code": "claude-code",
    "claude-code": "claude-code",
    "codex": "codex",
    "dsh": "dsh",
    "opencode": "opencode",
    "opencode-ai": "opencode",
    "pi": "pi",
}

_V2_DEFAULT_FORMATS = {
    "dsh": "dsh_native_text",
    "codex": "codex_rollout_jsonl",
    "claude-code": "claude_session_jsonl",
    "pi": "pi_session_jsonl",
    "opencode": "opencode_session_store",
}

_CODEX_ROLLOUT_UUID_RE = re.compile(
    r"([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})\.jsonl$"
)
_PI_SESSION_UUID_RE = _CODEX_ROLLOUT_UUID_RE
_SAFE_SESSION_UUID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_OPENCODE_SID_RE = re.compile(r"(ses_[A-Za-z0-9_-]+)")
_OPENCODE_SID_FULL_RE = re.compile(r"^ses_[A-Za-z0-9_-]{1,128}$")
_SQLITE_MAGIC = b"SQLite format 3\x00"
_SQLITE_VIRTUAL_TABLE_RE = re.compile(r"^\s*CREATE\s+VIRTUAL\s+TABLE\b", re.IGNORECASE)


def is_safe_session_uuid(value: object) -> bool:
    """Return True iff ``value`` is a safe single-segment session identifier (no traversal or CLI flags)."""
    return (
        isinstance(value, str)
        and bool(_SAFE_SESSION_UUID_RE.fullmatch(value))
        and ".." not in value
    )


def is_valid_opencode_session_id(value: object) -> bool:
    """Return True iff ``value`` matches a strict OpenCode ``ses_...`` session identifier."""
    return (
        isinstance(value, str)
        and bool(_OPENCODE_SID_FULL_RE.fullmatch(value))
        and ".." not in value
    )


def _sqlite_ro_uri(db_path: Path, *, immutable: bool = False) -> str:
    encoded = quote(str(Path(db_path).resolve()), safe="/:")
    suffix = "?mode=ro&immutable=1" if immutable else "?mode=ro"
    return f"file:{encoded}{suffix}"


class NativeCheckpointCredentialError(TraceEvidenceError):
    """Safe diagnostic metadata; matched text is never retained on the error."""

    def __init__(self, *, known_values_checked, known_value_matched, pattern_families):
        super().__init__("checkpoint contains credentials; exact bytes cannot be redacted")
        self.known_values_checked = bool(known_values_checked)
        self.known_value_matched = bool(known_value_matched)
        self.pattern_families = tuple(pattern_families)


def canonical_engine_name(name: str | None) -> str:
    """Normalize an engine name or common alias (e.g. ``claude`` -> ``claude-code``)."""
    raw = str(name or "").strip().lower()
    if not raw:
        return ""
    return _ENGINE_ALIASES.get(raw, raw)


def zstd_compress(data: bytes, level: int = 3) -> bytes:
    """Compress raw bytes with libzstd for DSH ``session.v3.jsonl.zstd`` checkpoints."""
    lib = _zstd_library()
    lib.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
    lib.ZSTD_compressBound.restype = ctypes.c_size_t
    lib.ZSTD_compress.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    lib.ZSTD_compress.restype = ctypes.c_size_t
    lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
    lib.ZSTD_isError.restype = ctypes.c_uint
    bound = int(lib.ZSTD_compressBound(len(data)))
    buf = ctypes.create_string_buffer(max(1, bound))
    written = lib.ZSTD_compress(buf, len(buf), data, len(data), int(level))
    if lib.ZSTD_isError(written):
        raise TraceEvidenceError("cannot compress native zstd checkpoint")
    return buf.raw[:written]


def zstd_compress_dsh_session(data: bytes, level: int = 3) -> bytes:
    """Compress a DSH v3 JSONL session with Frame 0 = single header line, Frame 1 = body."""
    nl = data.find(b"\n")
    if nl == -1 or nl == len(data) - 1:
        return zstd_compress(data, level=level)
    return zstd_compress(data[: nl + 1], level=level) + zstd_compress(data[nl + 1 :], level=level)


def _safe_read_tar_member(archive: tarfile.TarFile, member: tarfile.TarInfo, limit_bytes: int) -> bytes:
    """Extract a single tar member enforcing a strict decompressed byte bound."""
    if limit_bytes < 0 or member.size > limit_bytes:
        raise TraceEvidenceError("checkpoint member exceeds limit")
    stream = archive.extractfile(member)
    if stream is None:
        raise TraceEvidenceError("invalid checkpoint archive members")
    data = stream.read(limit_bytes + 1)
    if len(data) > limit_bytes:
        raise TraceEvidenceError("checkpoint member exceeds limit")
    return data


def _scan_text_values(values: Sequence[str], *, secrets=()) -> None:
    known_values = tuple(secret for secret in secrets if secret)
    known_value_matched = any(secret in value for secret in known_values for value in values)
    families = tuple(
        name
        for name, pattern in (
            ("sk_token", SK_TOKEN_PATTERN),
            ("bearer", BEARER_PATTERN),
        )
        if any(re.search(pattern, value) for value in values)
    )
    if known_value_matched or families:
        raise NativeCheckpointCredentialError(
            known_values_checked=bool(known_values),
            known_value_matched=known_value_matched,
            pattern_families=families,
        )


def _scan_credentials(text: str, rows: Sequence[object], *, secrets=()) -> None:
    values = (text, *_text_values(list(rows)))
    _scan_text_values(values, secrets=secrets)


def _parse_jsonl_rows(decoded: bytes) -> tuple[str, list[dict]]:
    try:
        text = decoded.decode("utf-8")
    except UnicodeDecodeError:
        raise TraceEvidenceError("invalid native session encoding") from None

    def constant(value):
        raise ValueError("nonfinite native record")

    try:
        rows = [
            json.loads(line, parse_constant=constant)
            for line in decoded.split(b"\n")
            if line.strip()
        ]
    except ValueError:
        raise TraceEvidenceError("invalid native session records") from None
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise TraceEvidenceError("invalid native session records")
    return text, rows


def _has_attachment_dependencies(value) -> bool:
    if isinstance(value, dict):
        if "attachment" in value or value.get("type") in {"image", "audio", "video"}:
            return True
        return any(_has_attachment_dependencies(child) for child in value.values())
    return isinstance(value, list) and any(_has_attachment_dependencies(child) for child in value)


def _session(raw, *, session_id, max_bytes, secrets=()):
    """Validate an exact DSH v3 zstd-JSONL session payload."""
    if len(raw) > max_bytes:
        raise TraceEvidenceError("checkpoint exceeds compressed byte limit")
    decoded = _decode(raw, "zstd_jsonl", max_bytes)
    text, rows = _parse_jsonl_rows(decoded)
    _scan_credentials(text, rows, secrets=secrets)
    header = rows[0]
    if (
        header.get("type") != "session"
        or header.get("version") != 3
        or header.get("id") != session_id
        or not isinstance(header.get("cwd"), str)
    ):
        raise TraceEvidenceError("native checkpoint header identity differs")
    if header.get("parentSession") is not None or header.get("delegationDepth", 0) != 0:
        raise TraceEvidenceError("checkpoint must describe a root session")
    sequences = [row.get("seq") for row in rows[1:]]
    if (
        not sequences
        or any(type(seq) is not int for seq in sequences)
        or sequences != list(range(len(sequences)))
    ):
        raise TraceEvidenceError("native checkpoint sequence is not a complete prefix")
    transitions = [row["type"] for row in rows[1:] if row.get("type") in {"turn/start", "turn/end"}]
    if not transitions or transitions[-1] != "turn/end":
        raise TraceEvidenceError("native checkpoint has a running or unfinished turn")
    if _has_attachment_dependencies(rows):
        raise TraceEvidenceError("native checkpoint requires unsupported attachment dependencies")
    return {"minimum_seq": len(sequences), "cwd": header["cwd"]}


def _validate_codex_session(
    raw: bytes,
    *,
    session_id: str,
    max_bytes: int,
    secrets=(),
    file_format: str = "jsonl",
    relative_path: str = "",
) -> dict:
    if len(raw) > max_bytes:
        raise TraceEvidenceError("checkpoint exceeds compressed byte limit")
    decoded = _decode(raw, file_format, max_bytes)
    text, rows = _parse_jsonl_rows(decoded)
    _scan_credentials(text, rows, secrets=secrets)
    thread_id = None
    cwd = None
    for row in rows:
        kind = row.get("type")
        payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
        if kind == "session_meta":
            if isinstance(payload.get("id"), str) and payload["id"].strip():
                thread_id = payload["id"].strip()
            if isinstance(payload.get("cwd"), str) and payload["cwd"].strip():
                cwd = payload["cwd"]
        elif kind == "turn_context" and cwd is None:
            if isinstance(payload.get("cwd"), str) and payload["cwd"].strip():
                cwd = payload["cwd"]
    if not thread_id and relative_path:
        match = _CODEX_ROLLOUT_UUID_RE.search(relative_path)
        if match:
            thread_id = match.group(1)
    state: dict[str, object] = {"records_count": len(rows)}
    if thread_id:
        state["thread_id"] = thread_id
    if cwd is not None:
        state["cwd"] = cwd
    return state


def _validate_claude_session(
    raw: bytes,
    *,
    session_id: str,
    max_bytes: int,
    secrets=(),
    file_format: str = "jsonl",
    relative_path: str = "",
) -> dict:
    if len(raw) > max_bytes:
        raise TraceEvidenceError("checkpoint exceeds compressed byte limit")
    decoded = _decode(raw, file_format, max_bytes)
    text, rows = _parse_jsonl_rows(decoded)
    _scan_credentials(text, rows, secrets=secrets)
    native_sid = None
    cwd = None
    seen_uuids: set[str] = set()
    parent_by_uuid: dict[str, str | None] = {}
    last_uuid = None
    for row in rows:
        sid = row.get("sessionId")
        if isinstance(sid, str) and sid.strip():
            if native_sid is None:
                native_sid = sid.strip()
            elif native_sid != sid.strip():
                raise TraceEvidenceError("claude checkpoint contains mixed sessionId values")
        row_cwd = row.get("cwd")
        if cwd is None and isinstance(row_cwd, str) and row_cwd.strip():
            cwd = row_cwd
        row_uuid = row.get("uuid")
        parent_uuid = row.get("parentUuid")
        if isinstance(row_uuid, str) and row_uuid:
            if parent_uuid == row_uuid:
                raise TraceEvidenceError("claude checkpoint contains self-referential parentUuid")
            seen_uuids.add(row_uuid)
            parent_by_uuid[row_uuid] = parent_uuid if isinstance(parent_uuid, str) else None
            last_uuid = row_uuid
    # Verify parentUuid chain has no cycles.
    for node in parent_by_uuid:
        visited: set[str] = set()
        cursor: str | None = node
        while cursor is not None and cursor in parent_by_uuid:
            if cursor in visited:
                raise TraceEvidenceError("claude checkpoint contains cyclic parentUuid chain")
            visited.add(cursor)
            cursor = parent_by_uuid.get(cursor)
    if not native_sid and relative_path:
        stem = PurePosixPath(relative_path).stem
        if stem:
            native_sid = stem
    state: dict[str, object] = {"records_count": len(rows)}
    if native_sid:
        state["session_uuid"] = native_sid
    if cwd is not None:
        state["cwd"] = cwd
    if last_uuid is not None:
        state["last_uuid"] = last_uuid
    return state


def _validate_json_payload(raw: bytes, *, max_bytes: int, secrets=()) -> dict:
    if len(raw) > max_bytes:
        raise TraceEvidenceError("checkpoint exceeds compressed byte limit")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise TraceEvidenceError("invalid native checkpoint json encoding") from None

    def constant(value):
        raise ValueError("nonfinite native record")

    try:
        obj = json.loads(text, parse_constant=constant)
    except ValueError:
        raise TraceEvidenceError("invalid native checkpoint json payload") from None
    if not isinstance(obj, (dict, list)):
        raise TraceEvidenceError("invalid native checkpoint json payload")
    _scan_credentials(text, [obj], secrets=secrets)
    state: dict[str, object] = (
        {"json_keys": len(obj)} if isinstance(obj, dict) else {"json_items": len(obj)}
    )
    if isinstance(obj, dict) and "opencode_session_id" in obj and obj["opencode_session_id"] is not None:
        oc_sid = obj["opencode_session_id"]
        if not is_valid_opencode_session_id(oc_sid):
            raise TraceEvidenceError("invalid opencode session id in checkpoint metadata")
        state["opencode_session_id"] = oc_sid
    return state


def _validate_pi_session(
    raw: bytes,
    *,
    session_id: str,
    max_bytes: int,
    secrets=(),
    file_format: str = "jsonl",
    relative_path: str = "",
    role: str = "primary",
) -> dict:
    if file_format == "json":
        return _validate_json_payload(raw, max_bytes=max_bytes, secrets=secrets)
    if len(raw) > max_bytes:
        raise TraceEvidenceError("checkpoint exceeds compressed byte limit")
    decoded = _decode(raw, file_format, max_bytes)
    text, rows = _parse_jsonl_rows(decoded)
    _scan_credentials(text, rows, secrets=secrets)
    session_uuid = None
    cwd = None
    parent_by_id: dict[str, str | None] = {}
    last_entry_id = None
    for row in rows:
        rtype = row.get("type")
        if rtype == "session":
            rid = row.get("id")
            if isinstance(rid, str) and rid.strip():
                cand = rid.strip()
                if not is_safe_session_uuid(cand):
                    raise TraceEvidenceError("invalid pi session_uuid identity")
                session_uuid = cand
            elif rid is not None:
                raise TraceEvidenceError("invalid pi session_uuid identity")
            rcwd = row.get("cwd")
            if isinstance(rcwd, str) and rcwd.strip():
                cwd = rcwd
            continue
        entry_id = row.get("id")
        parent_id = row.get("parentId")
        if isinstance(entry_id, str) and entry_id:
            if parent_id == entry_id:
                raise TraceEvidenceError("pi checkpoint contains self-referential parentId")
            parent_by_id[entry_id] = parent_id if isinstance(parent_id, str) and parent_id else None
            last_entry_id = entry_id
    for node in parent_by_id:
        visited: set[str] = set()
        cursor: str | None = node
        while cursor is not None and cursor in parent_by_id:
            if cursor in visited:
                raise TraceEvidenceError("pi checkpoint contains cyclic parentId chain")
            visited.add(cursor)
            cursor = parent_by_id.get(cursor)
    if not session_uuid and relative_path:
        match = _PI_SESSION_UUID_RE.search(relative_path)
        if match:
            session_uuid = match.group(1)
        else:
            stem = PurePosixPath(relative_path).stem
            if stem:
                if not is_safe_session_uuid(stem):
                    raise TraceEvidenceError("invalid pi session_uuid identity")
                session_uuid = stem
    state: dict[str, object] = {"records_count": len(rows)}
    if session_uuid:
        state["session_uuid"] = session_uuid
    if cwd is not None:
        state["cwd"] = cwd
    if last_entry_id is not None:
        state["last_entry_id"] = last_entry_id
    return state


def _validate_sqlite_payload(raw: bytes, *, max_bytes: int, secrets=()) -> dict:
    """Validate a SQLite database payload read-only/immutable and scan DDL, rows, and raw pages for credentials."""
    if len(raw) > max_bytes:
        raise TraceEvidenceError("checkpoint exceeds compressed byte limit")
    if len(raw) < len(_SQLITE_MAGIC) or raw[: len(_SQLITE_MAGIC)] != _SQLITE_MAGIC:
        raise TraceEvidenceError("invalid sqlite checkpoint database")
    # Scan raw SQLite bytes first so credentials in DDL, indices, or unvacuumed freelist/deleted pages
    # can never bypass credential scanning.
    _scan_text_values((raw.decode("utf-8", errors="ignore"),), secrets=secrets)
    scan_budget = max(max_bytes * 4, 8 * 1024 * 1024)
    scanned_bytes = 0
    total_rows = 0
    first_opencode_sid: str | None = None
    cwd: str | None = None
    with tempfile.TemporaryDirectory(prefix="rsi-sqlite-val-") as tmpdir:
        db_path = Path(tmpdir) / "snapshot.db"
        with db_path.open("wb") as out:
            os.chmod(db_path, 0o600)
            out.write(raw)
        try:
            conn = sqlite3.connect(_sqlite_ro_uri(db_path, immutable=True), uri=True)
        except sqlite3.Error:
            raise TraceEvidenceError("cannot open sqlite checkpoint database") from None
        try:
            conn.execute("PRAGMA trusted_schema = OFF")
            conn.execute("PRAGMA query_only = ON")
            try:
                qc = conn.execute("PRAGMA quick_check").fetchall()
            except sqlite3.Error:
                raise TraceEvidenceError("corrupt sqlite checkpoint database") from None
            if not qc or qc[0][0] != "ok":
                raise TraceEvidenceError("corrupt sqlite checkpoint database")
            master_rows = conn.execute(
                "SELECT type, name, sql FROM sqlite_master ORDER BY type, name"
            ).fetchall()
            ddl_texts: list[str] = []
            table_names: list[str] = []
            for mtype, mname, msql in master_rows:
                if isinstance(msql, str) and msql:
                    if _SQLITE_VIRTUAL_TABLE_RE.search(msql):
                        raise TraceEvidenceError("sqlite checkpoint cannot contain virtual tables")
                    ddl_texts.append(msql)
                if mtype == "table" and isinstance(mname, str) and not mname.startswith("sqlite_"):
                    table_names.append(mname)
            if ddl_texts:
                _scan_text_values(ddl_texts, secrets=secrets)
            for tname in table_names:
                quoted = '"' + tname.replace('"', '""') + '"'
                col_rows = conn.execute(f"PRAGMA table_info({quoted})").fetchall()
                col_names = [str(c[1]) for c in col_rows]
                is_session_table = tname.lower() == "session"
                id_col = col_names.index("id") if is_session_table and "id" in col_names else -1
                dir_col = col_names.index("directory") if is_session_table and "directory" in col_names else -1
                order_clause = " ORDER BY rowid ASC" if is_session_table else ""
                try:
                    cursor = conn.execute(f"SELECT * FROM {quoted}{order_clause}")
                except sqlite3.Error:
                    cursor = conn.execute(f"SELECT * FROM {quoted}")
                while True:
                    batch = cursor.fetchmany(256)
                    if not batch:
                        break
                    text_batch: list[str] = []
                    for row in batch:
                        total_rows += 1
                        if is_session_table and id_col >= 0:
                            cand_id = row[id_col]
                            if isinstance(cand_id, str) and cand_id.startswith("ses_"):
                                if not is_valid_opencode_session_id(cand_id):
                                    raise TraceEvidenceError("invalid opencode session id in sqlite database")
                                if first_opencode_sid is None:
                                    first_opencode_sid = cand_id
                                    if dir_col >= 0 and isinstance(row[dir_col], str) and row[dir_col].strip():
                                        cwd = row[dir_col]
                        for val in row:
                            if isinstance(val, str):
                                scanned_bytes += len(val.encode("utf-8", errors="ignore"))
                                text_batch.append(val)
                            elif isinstance(val, (bytes, bytearray, memoryview)):
                                bval = bytes(val)
                                scanned_bytes += len(bval)
                                text_batch.append(bval.decode("utf-8", errors="ignore"))
                    if scanned_bytes > scan_budget:
                        raise TraceEvidenceError("sqlite checkpoint text exceeds scan limit")
                    if text_batch:
                        _scan_text_values(text_batch, secrets=secrets)
        except sqlite3.Error:
            raise TraceEvidenceError("corrupt sqlite checkpoint database") from None
        finally:
            conn.close()
    state: dict[str, object] = {
        "sqlite_tables": len(table_names),
        "sqlite_rows": total_rows,
    }
    if first_opencode_sid:
        state["sqlite_first_session_id"] = first_opencode_sid
    if cwd is not None:
        state["cwd"] = cwd
    return state


def _validate_opencode_jsonl(
    raw: bytes,
    *,
    session_id: str,
    max_bytes: int,
    secrets=(),
    file_format: str = "jsonl",
    relative_path: str = "",
) -> dict:
    if len(raw) > max_bytes:
        raise TraceEvidenceError("checkpoint exceeds compressed byte limit")
    decoded = _decode(raw, file_format, max_bytes)
    text, rows = _parse_jsonl_rows(decoded)
    _scan_credentials(text, rows, secrets=secrets)
    opencode_sid = None
    cwd = None
    for row in rows:
        rtype = row.get("type")
        info = row.get("info") if isinstance(row.get("info"), dict) else {}
        if rtype == "session":
            cand = info.get("id")
            if isinstance(cand, str) and cand.strip():
                stripped = cand.strip()
                if not is_valid_opencode_session_id(stripped):
                    raise TraceEvidenceError("invalid opencode session id in session header")
                opencode_sid = stripped
            elif cand is not None:
                raise TraceEvidenceError("invalid opencode session id in session header")
            rcwd = info.get("directory") or info.get("cwd")
            if isinstance(rcwd, str) and rcwd.strip():
                cwd = rcwd
        elif rtype == "message" and opencode_sid is None:
            cand = info.get("sessionID")
            if isinstance(cand, str) and cand.strip():
                stripped = cand.strip()
                if not is_valid_opencode_session_id(stripped):
                    raise TraceEvidenceError("invalid opencode session id in message")
                opencode_sid = stripped
    if not opencode_sid and relative_path:
        match = _OPENCODE_SID_RE.search(relative_path)
        if match and is_valid_opencode_session_id(match.group(1)):
            opencode_sid = match.group(1)
    state: dict[str, object] = {"records_count": len(rows)}
    if opencode_sid:
        state["opencode_session_id"] = opencode_sid
    if cwd is not None:
        state["cwd"] = cwd
    return state


def _validate_opencode_file(
    raw: bytes,
    *,
    session_id: str,
    max_bytes: int,
    secrets=(),
    file_format: str = "jsonl",
    relative_path: str = "",
    role: str = "primary",
) -> dict:
    if file_format == "sqlite":
        return _validate_sqlite_payload(raw, max_bytes=max_bytes, secrets=secrets)
    if file_format == "json":
        return _validate_json_payload(raw, max_bytes=max_bytes, secrets=secrets)
    if file_format in {"jsonl", "zstd_jsonl"}:
        return _validate_opencode_jsonl(
            raw,
            session_id=session_id,
            max_bytes=max_bytes,
            secrets=secrets,
            file_format=file_format,
            relative_path=relative_path,
        )
    if len(raw) > max_bytes:
        raise TraceEvidenceError("checkpoint exceeds compressed byte limit")
    _scan_text_values((raw.decode("utf-8", errors="ignore"),), secrets=secrets)
    return {"bytes": len(raw)}


def _validate_generic_jsonl_session(
    raw: bytes,
    *,
    session_id: str,
    max_bytes: int,
    secrets=(),
    file_format: str = "jsonl",
    relative_path: str = "",
) -> dict:
    if file_format == "json":
        return _validate_json_payload(raw, max_bytes=max_bytes, secrets=secrets)
    if len(raw) > max_bytes:
        raise TraceEvidenceError("checkpoint exceeds compressed byte limit")
    decoded = _decode(raw, file_format, max_bytes)
    text, rows = _parse_jsonl_rows(decoded)
    _scan_credentials(text, rows, secrets=secrets)
    return {"records_count": len(rows)}


def _validate_engine_file(
    engine: str,
    raw: bytes,
    *,
    session_id: str,
    max_bytes: int,
    secrets=(),
    file_format: str = "jsonl",
    relative_path: str = "",
    role: str = "primary",
) -> dict:
    canonical = canonical_engine_name(engine)
    if canonical == "dsh" and role == "primary":
        return _session(raw, session_id=session_id, max_bytes=max_bytes, secrets=secrets)
    if canonical == "codex":
        return _validate_codex_session(
            raw,
            session_id=session_id,
            max_bytes=max_bytes,
            secrets=secrets,
            file_format=file_format,
            relative_path=relative_path,
        )
    if canonical == "claude-code":
        return _validate_claude_session(
            raw,
            session_id=session_id,
            max_bytes=max_bytes,
            secrets=secrets,
            file_format=file_format,
            relative_path=relative_path,
        )
    if canonical == "pi":
        return _validate_pi_session(
            raw,
            session_id=session_id,
            max_bytes=max_bytes,
            secrets=secrets,
            file_format=file_format,
            relative_path=relative_path,
            role=role,
        )
    if canonical == "opencode":
        return _validate_opencode_file(
            raw,
            session_id=session_id,
            max_bytes=max_bytes,
            secrets=secrets,
            file_format=file_format,
            relative_path=relative_path,
            role=role,
        )
    return _validate_generic_jsonl_session(
        raw,
        session_id=session_id,
        max_bytes=max_bytes,
        secrets=secrets,
        file_format=file_format,
        relative_path=relative_path,
    )


def _redact_jsonl_payload(raw: bytes, *, file_format: str, max_bytes: int, secrets=()) -> bytes:
    if file_format == "json":
        text = raw.decode("utf-8")
        obj = json.loads(text)
        redacted_obj = _redact(obj, secrets)
        return (json.dumps(redacted_obj, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    if file_format not in {"jsonl", "zstd_jsonl"}:
        return raw
    decoded = _decode(raw, file_format, max_bytes)
    _, rows = _parse_jsonl_rows(decoded)
    redacted_rows = [_redact(row, secrets) for row in rows]
    encoded = ("\n".join(json.dumps(row, ensure_ascii=False) for row in redacted_rows) + "\n").encode("utf-8")
    if file_format == "zstd_jsonl":
        return zstd_compress_dsh_session(encoded)
    return encoded


def _is_valid_epoch_session_id(candidate: object, base_session_id: str) -> bool:
    if not isinstance(base_session_id, str) or not base_session_id:
        return False
    return isinstance(candidate, str) and (
        candidate == base_session_id
        or re.fullmatch(re.escape(base_session_id) + r"-r[1-9][0-9]*", candidate) is not None
    )


def _write_checkpoint_tar(destination: Path, manifest: dict, blobs: Sequence[tuple[str, bytes]]) -> dict:
    destination = Path(destination)
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with destination.open("xb") as stream:
        os.chmod(destination, 0o600)
        with tarfile.open(fileobj=stream, mode="w:gz") as archive:
            manifest_bytes = (json.dumps(manifest, sort_keys=True) + "\n").encode("utf-8")
            for name, blob in [("manifest.json", manifest_bytes), *blobs]:
                entry = tarfile.TarInfo(name)
                entry.size = len(blob)
                entry.mode = 0o600
                archive.addfile(entry, io.BytesIO(blob))
    return {"ok": True, **manifest, "archive_sha256": hashlib.sha256(destination.read_bytes()).hexdigest()}


def pack_native_checkpoint_v2(
    *,
    engine: str,
    session_id: str,
    files: Sequence[Mapping[str, object]],
    destination: Path,
    max_bytes: int = DEFAULT_MAX_BYTES,
    secrets=(),
    native_session_id: str | None = None,
    checkpoint_format: str | None = None,
    metadata: Mapping[str, object] | None = None,
    redact_credentials: bool = False,
) -> dict:
    """Validate and pack one or more engine session files into a ``SCHEMA_V2`` tar.gz."""
    canonical = canonical_engine_name(engine)
    if not canonical:
        raise TraceEvidenceError("checkpoint engine name is required")
    if not isinstance(session_id, str) or not session_id:
        raise TraceEvidenceError("checkpoint session_id is required")
    if not files:
        raise TraceEvidenceError("native checkpoint source is missing or ambiguous")

    manifest_files: list[dict[str, object]] = []
    blobs: list[tuple[str, bytes]] = []
    seen_paths: set[str] = set()
    total_bytes = 0
    primary_state: dict[str, object] = {}
    primary_entry: dict[str, object] | None = None

    for idx, item in enumerate(files):
        rel = _relative(str(item["path"]))
        rel_str = rel.as_posix()
        if rel_str == "manifest.json" or rel_str in seen_paths:
            raise TraceEvidenceError("invalid checkpoint archive members")
        seen_paths.add(rel_str)
        raw = bytes(item["data"])  # type: ignore[arg-type]
        if item.get("format"):
            file_format = str(item["format"])
        elif rel_str.endswith(".zstd"):
            file_format = "zstd_jsonl"
        elif rel_str.endswith((".db", ".sqlite", ".sqlite3")):
            file_format = "sqlite"
        elif rel_str.endswith(".json"):
            file_format = "json"
        else:
            file_format = "jsonl"
        role = str(item.get("role") or ("primary" if idx == 0 else "auxiliary"))
        if redact_credentials:
            raw = _redact_jsonl_payload(raw, file_format=file_format, max_bytes=max_bytes, secrets=secrets)
        total_bytes += len(raw)
        if total_bytes > max_bytes:
            raise TraceEvidenceError("checkpoint exceeds compressed byte limit")
        state = _validate_engine_file(
            canonical,
            raw,
            session_id=session_id,
            max_bytes=max_bytes,
            secrets=secrets,
            file_format=file_format,
            relative_path=rel_str,
            role=role,
        )
        file_meta: dict[str, object] = {
            "path": rel_str,
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "format": file_format,
            "role": role,
        }
        manifest_files.append(file_meta)
        blobs.append((rel_str, raw))
        if role == "primary" and primary_entry is None:
            primary_entry = file_meta
            primary_state = dict(state)

    if primary_entry is None:
        primary_entry = manifest_files[0]
    resolved_native_sid = (
        native_session_id
        or (metadata.get("native_session_id") if metadata else None)
        or (metadata.get("opencode_session_id") if metadata else None)
        or primary_state.get("thread_id")
        or primary_state.get("session_uuid")
        or primary_state.get("opencode_session_id")
        or primary_state.get("sqlite_first_session_id")
        or (metadata.get("session_uuid") if metadata else None)
        or session_id
    )
    combined_meta = dict(primary_state)
    if metadata:
        for k, v in metadata.items():
            combined_meta.setdefault(str(k), v)
    if canonical == "pi" and combined_meta.get("session_uuid") is not None:
        if not is_safe_session_uuid(combined_meta["session_uuid"]):
            raise TraceEvidenceError("invalid pi session_uuid identity")
    if canonical == "opencode" and combined_meta.get("opencode_session_id") is not None:
        if not is_valid_opencode_session_id(combined_meta["opencode_session_id"]):
            raise TraceEvidenceError("invalid opencode session id in checkpoint metadata")
    if redact_credentials:
        combined_meta["redacted"] = True

    manifest: dict[str, object] = {
        "schema_version": SCHEMA_V2,
        "engine": canonical,
        "session_id": session_id,
        "native_session_id": str(resolved_native_sid),
        "format": checkpoint_format or _V2_DEFAULT_FORMATS.get(canonical, f"{canonical}_native_jsonl"),
        "files": manifest_files,
        "session_relative_path": primary_entry["path"],
        "session_sha256": primary_entry["sha256"],
        "bytes": primary_entry["bytes"],
        "total_bytes": total_bytes,
        "metadata": combined_meta,
    }
    if "minimum_seq" in primary_state:
        manifest["minimum_seq"] = primary_state["minimum_seq"]
    if "cwd" in primary_state:
        manifest["cwd"] = primary_state["cwd"]

    return _write_checkpoint_tar(destination, manifest, blobs)


def _export_dsh_v1(harness, *, session_id: str, active_sid: str, destination: Path, max_bytes: int, secrets=()):
    source_fn = getattr(harness, "checkpoint_sources", None)
    if callable(source_fn):
        raw_sources = list(source_fn(session_id))
    else:
        raw_sources = list(harness.trace_sources(session_id))
    sources = [
        source
        for source in raw_sources
        if source.kind == "native_jsonl"
        and source.format == "zstd_jsonl"
        and _relative(source.relative_path).parent.name == active_sid
    ]
    if len(sources) != 1:
        raise TraceEvidenceError("native checkpoint source is missing or ambiguous")
    source = sources[0]
    relative = _relative(source.relative_path)
    if (
        relative.parts[0] != "sessions"
        or relative.parent.name != active_sid
        or relative.name != "session.v3.jsonl.zstd"
    ):
        raise TraceEvidenceError("native checkpoint path identity differs")
    raw = _read_source(source, max_bytes)
    state = _session(raw, session_id=active_sid, max_bytes=max_bytes, secrets=secrets)
    manifest = {
        "schema_version": SCHEMA,
        "engine": "dsh",
        "session_id": active_sid,
        "format": "dsh_native_text",
        "session_relative_path": relative.as_posix(),
        "session_sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
        **state,
    }
    return _write_checkpoint_tar(destination, manifest, [(relative.as_posix(), raw)])


def export_native_checkpoint(
    harness,
    *,
    session_id,
    destination,
    max_bytes,
    secrets=(),
    schema_version: str | None = None,
    redact_credentials: bool = False,
):
    caps = harness.capabilities()
    if not getattr(caps, "native_checkpoint_export", False):
        raise TraceEvidenceError("native checkpoint is unsupported by this harness")
    engine = canonical_engine_name(getattr(caps, "name", None) or getattr(harness, "engine_id", None) or "dsh")
    active_fn = getattr(harness, "active_session_id", None)
    active_sid = active_fn(session_id) if callable(active_fn) else session_id
    if not _is_valid_epoch_session_id(active_sid, session_id):
        raise TraceEvidenceError("native checkpoint session identity differs")

    if engine == "dsh" and schema_version in (None, SCHEMA) and not redact_credentials:
        return _export_dsh_v1(
            harness,
            session_id=session_id,
            active_sid=active_sid,
            destination=Path(destination),
            max_bytes=max_bytes,
            secrets=secrets,
        )

    source_fn = getattr(harness, "checkpoint_sources", None)
    if callable(source_fn):
        sources = list(source_fn(session_id))
    else:
        sources = [s for s in harness.trace_sources(session_id) if s.kind == "native_jsonl"]
    if not sources:
        raise TraceEvidenceError("native checkpoint source is missing or ambiguous")

    cleanup_fn = getattr(harness, "cleanup_checkpoint_staging", None)
    try:
        packed_files: list[dict[str, object]] = []
        for idx, source in enumerate(sources):
            relative = _relative(source.relative_path)
            raw = _read_source(source, max_bytes)
            packed_files.append(
                {
                    "path": relative.as_posix(),
                    "data": raw,
                    "format": getattr(source, "format", "jsonl"),
                    "role": "primary" if idx == 0 else "auxiliary",
                }
            )
        meta_fn = getattr(harness, "checkpoint_metadata", None)
        extra_meta = dict(meta_fn(session_id)) if callable(meta_fn) else None
    finally:
        if callable(cleanup_fn):
            try:
                cleanup_fn()
            except Exception:
                pass
    ckpt_format = None
    native_sid = None
    if extra_meta:
        if extra_meta.get("format"):
            ckpt_format = str(extra_meta.pop("format"))
        if extra_meta.get("native_session_id"):
            native_sid = str(extra_meta["native_session_id"])
    return pack_native_checkpoint_v2(
        engine=engine,
        session_id=active_sid,
        files=packed_files,
        destination=Path(destination),
        max_bytes=max_bytes,
        secrets=secrets,
        native_session_id=native_sid,
        checkpoint_format=ckpt_format,
        metadata=extra_meta,
        redact_credentials=redact_credentials,
    )


def _validate_v1(archive: tarfile.TarFile, members, manifest: dict, path: Path, *, session_id, max_bytes, secrets, engine):
    if engine is not None and canonical_engine_name(engine) != "dsh":
        raise TraceEvidenceError("checkpoint identity differs")
    if len(members) != 2:
        raise TraceEvidenceError("invalid checkpoint archive members")
    if (
        (manifest.get("engine"), manifest.get("format")) != ("dsh", "dsh_native_text")
        or not _is_valid_epoch_session_id(manifest.get("session_id"), session_id)
    ):
        raise TraceEvidenceError("checkpoint identity differs")
    manifest_sid = manifest["session_id"]
    relative = _relative(manifest["session_relative_path"])
    if (
        relative.parts[0] != "sessions"
        or relative.parent.name != manifest_sid
        or relative.name != "session.v3.jsonl.zstd"
    ):
        raise TraceEvidenceError("checkpoint path identity differs")
    entry = archive.getmember(relative.as_posix())
    raw = _safe_read_tar_member(archive, entry, max_bytes)
    if manifest.get("bytes") != len(raw) or manifest.get("session_sha256") != hashlib.sha256(raw).hexdigest():
        raise TraceEvidenceError("checkpoint content digest differs")
    state = _session(raw, session_id=manifest_sid, max_bytes=max_bytes, secrets=secrets)
    if any(manifest.get(key) != value for key, value in state.items()):
        raise TraceEvidenceError("checkpoint native state metadata differs")
    return {"ok": True, **manifest, "archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _validate_v2(archive: tarfile.TarFile, members, manifest: dict, path: Path, *, session_id, max_bytes, secrets, engine):
    manifest_engine = canonical_engine_name(manifest.get("engine"))
    if not manifest_engine:
        raise TraceEvidenceError("checkpoint identity differs")
    if engine is not None and canonical_engine_name(engine) != manifest_engine:
        raise TraceEvidenceError("checkpoint identity differs")
    if not _is_valid_epoch_session_id(manifest.get("session_id"), session_id):
        raise TraceEvidenceError("checkpoint identity differs")
    files = manifest.get("files")
    if not isinstance(files, list) or not files or any(not isinstance(item, dict) for item in files):
        raise TraceEvidenceError("invalid checkpoint archive members")
    declared_paths = {item.get("path") for item in files}
    member_names = {item.name for item in members}
    if len(declared_paths) != len(files) or declared_paths | {"manifest.json"} != member_names:
        raise TraceEvidenceError("invalid checkpoint archive members")

    manifest_sid = manifest["session_id"]
    total = 0
    primary_state: dict[str, object] = {}
    primary_checked = False
    for item in files:
        rel = _relative(item.get("path"))
        member = archive.getmember(rel.as_posix())
        remaining = max_bytes - total
        raw = _safe_read_tar_member(archive, member, remaining)
        total += len(raw)
        if item.get("bytes") != len(raw) or item.get("sha256") != hashlib.sha256(raw).hexdigest():
            raise TraceEvidenceError("checkpoint content digest differs")
        role = str(item.get("role") or "primary")
        file_format = str(item.get("format") or "jsonl")
        state = _validate_engine_file(
            manifest_engine,
            raw,
            session_id=manifest_sid,
            max_bytes=max_bytes,
            secrets=secrets,
            file_format=file_format,
            relative_path=rel.as_posix(),
            role=role,
        )
        if role == "primary" and not primary_checked:
            primary_checked = True
            primary_state = state
            if (
                manifest.get("session_relative_path") != rel.as_posix()
                or manifest.get("session_sha256") != item["sha256"]
                or manifest.get("bytes") != len(raw)
            ):
                raise TraceEvidenceError("checkpoint content digest differs")

    if not primary_checked:
        raise TraceEvidenceError("checkpoint primary file missing")
    if manifest.get("total_bytes") != total:
        raise TraceEvidenceError("checkpoint content digest differs")
    meta = manifest.get("metadata")
    if not isinstance(meta, dict):
        raise TraceEvidenceError("checkpoint native state metadata differs")
    if manifest_engine == "pi":
        suid = meta.get("session_uuid")
        if suid is not None and not is_safe_session_uuid(suid):
            raise TraceEvidenceError("invalid pi session_uuid identity")
        nsid = manifest.get("native_session_id")
        if nsid is not None and not is_safe_session_uuid(nsid):
            raise TraceEvidenceError("invalid pi session_uuid identity")
    elif manifest_engine == "opencode":
        osid = meta.get("opencode_session_id")
        if osid is not None and not is_valid_opencode_session_id(osid):
            raise TraceEvidenceError("invalid opencode session id in checkpoint metadata")
        nsid = manifest.get("native_session_id")
        if isinstance(nsid, str) and nsid.startswith("ses_") and not is_valid_opencode_session_id(nsid):
            raise TraceEvidenceError("invalid opencode session id in checkpoint manifest")
    for key, value in primary_state.items():
        if meta.get(key) != value:
            raise TraceEvidenceError("checkpoint native state metadata differs")
        if key in ("minimum_seq", "cwd") and key in manifest and manifest.get(key) != value:
            raise TraceEvidenceError("checkpoint native state metadata differs")
    return {"ok": True, **manifest, "archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def validate_native_checkpoint(path, *, session_id, max_bytes, secrets=(), engine: str | None = None):
    path = Path(path)
    if path.stat().st_size > max_bytes + 1024 * 1024:
        raise TraceEvidenceError("checkpoint archive exceeds transfer limit")
    with tarfile.open(path, "r:gz") as archive:
        members = archive.getmembers()
        if len(members) < 2 or len({item.name for item in members}) != len(members) or any(
            not item.isfile() for item in members
        ):
            raise TraceEvidenceError("invalid checkpoint archive members")
        for item in members:
            _relative(item.name)
        entry = archive.getmember("manifest.json")
        manifest_raw = _safe_read_tar_member(archive, entry, 512 * 1024)
        try:
            manifest = json.loads(manifest_raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise TraceEvidenceError("checkpoint manifest is invalid JSON") from None
        if not isinstance(manifest, dict):
            raise TraceEvidenceError("checkpoint identity differs")
        schema = legacy_identifiers.current(manifest.get("schema_version"))
        if schema == SCHEMA:
            return _validate_v1(
                archive, members, manifest, path, session_id=session_id, max_bytes=max_bytes, secrets=secrets, engine=engine
            )
        if schema == SCHEMA_V2:
            return _validate_v2(
                archive, members, manifest, path, session_id=session_id, max_bytes=max_bytes, secrets=secrets, engine=engine
            )
        raise TraceEvidenceError("checkpoint identity differs")


def _write_restored_file(root: Path, relative: PurePosixPath | str, raw: bytes, *, overwrite: bool = False) -> Path:
    """Safely extract ``raw`` under ``root / relative``, refusing traversal and symlinks."""
    rel = _relative(relative.as_posix() if isinstance(relative, PurePosixPath) else str(relative))
    root = Path(root)
    if root.is_symlink():
        raise TraceEvidenceError("checkpoint restore root cannot be a symlink")
    root.mkdir(parents=True, exist_ok=True)
    root_resolved = root.resolve()
    cursor = root
    for part in rel.parts[:-1]:
        cursor = cursor / part
        if cursor.is_symlink():
            raise TraceEvidenceError("checkpoint install cannot traverse symlinks")
        cursor.mkdir(exist_ok=True)
    if not cursor.resolve().is_relative_to(root_resolved):
        raise TraceEvidenceError("checkpoint restore path escapes target root")
    destination = cursor / rel.name
    if destination.is_symlink():
        raise TraceEvidenceError("checkpoint cannot overwrite a symlink")
    if not destination.parent.resolve().is_relative_to(root_resolved):
        raise TraceEvidenceError("checkpoint restore path escapes target root")
    if destination.exists() and not overwrite:
        raise TraceEvidenceError("checkpoint cannot overwrite an existing session")
    if overwrite and destination.exists():
        staging = destination.with_name(f".{destination.name}.restore.partial")
        if staging.is_symlink():
            raise TraceEvidenceError("checkpoint staging path cannot be a symlink")
        with staging.open("wb") as output:
            os.chmod(staging, 0o600)
            output.write(raw)
        os.replace(staging, destination)
        os.chmod(destination, 0o600)
    else:
        with destination.open("xb") as output:
            os.chmod(destination, 0o600)
            output.write(raw)
    return destination


def install_native_checkpoint(path, *, profile, session_id, max_bytes, secrets=()):
    verified = validate_native_checkpoint(path, session_id=session_id, max_bytes=max_bytes, secrets=secrets, engine="dsh")
    profile = Path(profile)
    if profile.is_symlink():
        raise TraceEvidenceError("checkpoint profile cannot be a symlink")
    relative = PurePosixPath(verified["session_relative_path"])
    with tarfile.open(path, "r:gz") as archive:
        raw = archive.extractfile(relative.as_posix()).read()
    if hashlib.sha256(raw).hexdigest() != verified["session_sha256"]:
        raise TraceEvidenceError("checkpoint changed after validation")
    _write_restored_file(profile, relative, raw, overwrite=False)
    return {key: verified[key] for key in ("session_id", "session_relative_path", "session_sha256", "minimum_seq")}


def restore_native_checkpoint(
    archive_path,
    *,
    harness,
    workdir,
    session_id: str,
    env: Mapping[str, str] | None = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
    secrets=(),
    overwrite: bool = False,
) -> dict:
    """Validate and restore a native checkpoint (v1 or v2) via the engine protocol."""
    archive_path = Path(archive_path)
    workdir = Path(workdir)
    if isinstance(harness, str):
        engine_name = canonical_engine_name(harness)
        from multivac_rsi.harness_engine import load_harness_engine

        engine_obj = load_harness_engine(engine_name)
    else:
        engine_obj = harness
        caps = engine_obj.capabilities() if callable(getattr(engine_obj, "capabilities", None)) else None
        engine_name = canonical_engine_name(
            getattr(caps, "name", None) or getattr(engine_obj, "engine_id", None) or ""
        )

    validate_native_checkpoint(
        archive_path,
        session_id=session_id,
        max_bytes=max_bytes,
        secrets=secrets,
        engine=engine_name or None,
    )
    restore_fn = getattr(engine_obj, "restore_checkpoint", None)
    if not callable(restore_fn):
        raise TraceEvidenceError("native checkpoint restore is unsupported by this harness")
    sig = inspect.signature(restore_fn)
    kwargs: dict[str, object] = {}
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_var_kw or "max_bytes" in params:
        kwargs["max_bytes"] = max_bytes
    if has_var_kw or "secrets" in params:
        kwargs["secrets"] = secrets
    if has_var_kw or "env" in params:
        kwargs["env"] = env
    if has_var_kw or "overwrite" in params:
        kwargs["overwrite"] = overwrite
    return restore_fn(archive_path, workdir, session_id, **kwargs)


def export_native_checkpoint_snapshot(harness, *, session_id, workdir, max_bytes, secrets=()):
    """Write the newest checkpoint of this session at a turn boundary, atomically."""
    workdir = Path(workdir)
    archive = workdir / STREAM_ARCHIVE_REL
    archive.parent.mkdir(parents=True, exist_ok=True)
    staging = archive.with_suffix(archive.suffix + ".partial")
    if staging.exists():
        staging.unlink()
    receipt = export_native_checkpoint(
        harness, session_id=session_id, destination=staging, max_bytes=max_bytes, secrets=secrets
    )
    os.replace(staging, archive)
    os.chmod(archive, 0o600)
    path = workdir / STREAM_RECEIPT_REL
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8") as output:
        os.chmod(temporary, 0o600)
        json.dump(receipt, output)
        output.write("\n")
    os.replace(temporary, path)
    return receipt


def checkpoint_snapshot_writer(harness, *, session_id, workdir, spec, secrets=(), clock=None):
    """A per-turn callable writing a checkpoint snapshot at most once per stream interval."""
    import time

    clock = clock or time.monotonic
    written = [0.0]

    def write(turn=0):
        if spec.native_checkpoint == "disabled" or spec.stream_interval_s <= 0:
            return False
        now = clock()
        if written[0] and now - written[0] < spec.stream_interval_s:
            return False
        try:
            export_native_checkpoint_snapshot(
                harness,
                session_id=session_id,
                workdir=workdir,
                max_bytes=spec.max_bytes,
                secrets=secrets,
            )
        except Exception:
            return False
        written[0] = now
        return True

    return write
