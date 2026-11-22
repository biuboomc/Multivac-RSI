"""Evaluated DSH sessions: their native traces and token totals, kept by the Host.

A harness evaluation runs one DSH session per instance in a Host-owned lease
(``dsh_harness_worker``). Each session leaves its native trace in the lease at
``qNNNN/harness/dsh/profile/sessions/<cwd>/<session>/session.v3.jsonl.zstd`` --
DSH names a directory for the session's cwd above the session's own, so the
trace is two levels under ``sessions/``, not one -- and until 11-16 that trace
went away with the lease: an evaluation said which plans came back and nothing
about how a session reached them, or what it cost.

Two halves, one on each side of the lease:

* in the lease, :func:`session_trace_summary` lists a session's trace files
  with their sizes and sums its model usage from them (``assistant/message``
  and ``compaction/summary`` records carry ``data.usage``); the worker puts both
  on the session's row;
* on the Host, before the lease is released, :func:`retain_session_traces`
  copies each listed trace to ``<evaluation run>/sessions/<instance>/``, in
  instance order, until the evaluation's size cap
  (``session_trace_max_bytes``, default :data:`DEFAULT_SESSION_TRACE_MAX_BYTES`;
  ``0`` keeps none) is reached, and writes ``sessions/retention.json`` saying
  what was kept and what was not. :func:`token_receipt` is what the evaluation
  receipt records: per-session token totals and their sum.

Token totals are diagnostics: the run is charged by the Host's metered Driver
proxy, which counts every call, and these are read from traces written inside
the lease.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil

#: Bytes of traces one evaluation keeps on the Host, summed over its sessions.
DEFAULT_SESSION_TRACE_MAX_BYTES = 256 * 1024 * 1024
#: Where a session's native traces are, relative to its workdir. DSH writes
#: each one under a directory named for the session's cwd, so a trace sits at
#: ``<TRACE_DIR>/<cwd>/<session>/<TRACE_NAME>``; the engine's own
#: ``trace_sources`` walks this recursively and so must anything reading it.
TRACE_DIR = "harness/dsh/profile/sessions"
TRACE_NAME = "session.v3.jsonl.zstd"
#: Decoded bytes read from one trace to sum its usage.
DECODE_MAX_BYTES = 256 * 1024 * 1024
#: Native records whose ``data.usage`` is one model call's usage.
USAGE_RECORDS = ("assistant/message", "compaction/summary")
#: DSH usage fields and the receipt names they are summed under.
TOKEN_FIELDS = {"inputTokens": "input_tokens", "outputTokens": "output_tokens",
                "cacheReadTokens": "cache_read_tokens", "totalTokens": "total_tokens"}
_SAFE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


def parse_trace_cap(value, label: str = "session_trace_max_bytes") -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(label + " must be a non-negative integer number of bytes (0 keeps no trace)")
    return value


def token_totals(records) -> dict:
    """Summed model usage of one session's native records, with the call count."""
    totals = {name: 0 for name in TOKEN_FIELDS.values()}
    calls = 0
    for record in records:
        if not isinstance(record, Mapping) or record.get("type") not in USAGE_RECORDS:
            continue
        usage = (record.get("data") or {}).get("usage") if isinstance(record.get("data"), Mapping) else None
        if not isinstance(usage, Mapping):
            continue
        calls += 1
        for field, name in TOKEN_FIELDS.items():
            value = usage.get(field)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                totals[name] += value
    return {**totals, "model_calls": calls}


def decode_trace(path: Path, max_bytes: int = DECODE_MAX_BYTES) -> list:
    """The records of one ``session.v3.jsonl.zstd``, decoded within ``max_bytes``."""
    raw = Path(path).read_bytes()
    try:
        import zstandard
    except ImportError:
        from multivac_rsi.runner.trace_evidence import _decode
        data = _decode(raw, "zstd_jsonl", max_bytes)
    else:
        chunks, size = [], 0
        with zstandard.ZstdDecompressor().stream_reader(raw, read_across_frames=True) as reader:
            while True:
                chunk = reader.read(1 << 20)
                if not chunk:
                    break
                size += len(chunk)
                if size > max_bytes:
                    raise ValueError("native trace is larger than the decode bound")
                chunks.append(chunk)
        data = b"".join(chunks)
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def _trace_files(root: Path) -> list:
    """Every native trace under ``root``, at whatever depth DSH wrote it.

    ``root.glob("*/" + TRACE_NAME)`` matched one level and so matched nothing a
    real lease contains: DSH writes ``sessions/<cwd>/<session>/<TRACE_NAME>``
    (``sessions/--workspace--/<session id>/...`` in every run that kept a
    native trace). The glob was one level short, the fixture that covered it
    was built the same way, and every evaluation reported ``trace_files: []``.
    Walk it as ``engines.DshHarness.trace_sources`` does, and refuse any path
    reached through a symlink: the lease writes here, the Host reads it.
    """
    root = Path(root)
    if root.is_symlink():
        return []
    found = []
    for path in root.rglob(TRACE_NAME):
        if not path.is_file() or path.is_symlink():
            continue
        relative, cursor, linked = path.relative_to(root), root, False
        for part in relative.parts[:-1]:
            cursor = cursor / part
            if cursor.is_symlink():
                linked = True
                break
        if not linked:
            found.append(path)
    return sorted(found)


def session_trace_summary(workdir: Path) -> dict:
    """In the lease: a session's trace files (absolute path, bytes) and its token totals."""
    root = Path(workdir) / TRACE_DIR
    files = _trace_files(root)
    summary = {"trace_files": [{"path": str(path), "session": path.parent.name, "bytes": path.stat().st_size}
                               for path in files]}
    if not files:
        summary["tokens"] = None
        return summary
    try:
        totals = None
        for path in files:
            one = token_totals(decode_trace(path))
            totals = one if totals is None else {key: totals[key] + one[key] for key in totals}
        summary["tokens"] = totals
    except Exception as error:  # noqa: BLE001 - a diagnostic must not fail the session
        summary["tokens"] = None
        summary["tokens_error"] = type(error).__name__
    return summary


def token_receipt(rows) -> dict:
    """Per-session token totals and their sum, for an evaluation receipt."""
    sessions = {str(row.get("id")): row.get("tokens") for row in rows}
    counted = [tokens for tokens in sessions.values() if isinstance(tokens, Mapping)]
    total = {key: sum(int(tokens.get(key) or 0) for tokens in counted)
             for key in (*TOKEN_FIELDS.values(), "model_calls")}
    return {"sessions": sessions, "total": total, "sessions_counted": len(counted)}


def _component(name: str) -> str:
    name = str(name)
    if _SAFE.fullmatch(name) and name not in {".", ".."}:
        return name
    return "id-" + hashlib.sha256(name.encode("utf-8")).hexdigest()[:16]


def retain_session_traces(compute, lease, rows, destination: Path, *, max_bytes: int, resolve) -> dict:
    """On the Host, before release: copy each session's traces into ``destination/<instance>/``.

    ``rows`` are the worker's rows, in instance order; each lists its traces
    (``trace_files``). Traces are kept in that order while the evaluation's
    total stays within ``max_bytes``; one that would pass it is skipped and
    named. A copy that fails is named too and does not fail the evaluation.
    Returns (and writes as ``destination/retention.json``) what was kept.
    """
    destination = Path(destination)
    kept, skipped, failed, used = [], [], [], 0
    for row in rows:
        instance = _component(row.get("id"))
        for item in row.get("trace_files") or ():
            if not isinstance(item, Mapping):
                continue
            source = str(item.get("path") or "")
            session = _component(item.get("session") or PurePosixPath(source).parent.name)
            size = item.get("bytes")
            entry = {"instance": row.get("id"), "session": session, "bytes": size}
            if (PurePosixPath(source).name != TRACE_NAME or not isinstance(size, int) or isinstance(size, bool)
                    or size < 0):
                failed.append({**entry, "reason": "not_a_session_trace"})
                continue
            if used + size > max_bytes:
                skipped.append({**entry, "reason": "size_cap"})
                continue
            target = destination / instance / session / TRACE_NAME
            try:
                pulled = Path(resolve(compute.get(lease, source)))
                actual = pulled.stat().st_size
                if used + actual > max_bytes:
                    skipped.append({**entry, "bytes": actual, "reason": "size_cap"})
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(pulled, target)
            except Exception as error:  # noqa: BLE001 - retention must not fail the evaluation
                failed.append({**entry, "reason": type(error).__name__})
                continue
            used += actual
            kept.append({**entry, "bytes": actual, "path": str(target.relative_to(destination))})
    record = {"schema_version": "multivac_rsi.harness_session_traces.v1", "max_bytes": max_bytes, "kept_bytes": used,
              "kept": kept, "skipped": skipped, "failed": failed}
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "retention.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


__all__ = ["DEFAULT_SESSION_TRACE_MAX_BYTES", "TRACE_DIR", "TRACE_NAME", "decode_trace", "parse_trace_cap",
           "retain_session_traces", "session_trace_summary", "token_receipt", "token_totals"]
