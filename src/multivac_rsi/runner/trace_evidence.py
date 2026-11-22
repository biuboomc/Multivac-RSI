"""Private native-session export. File discovery belongs to Harness adapters."""
from __future__ import annotations

import ctypes
import ctypes.util
from dataclasses import asdict, dataclass, replace
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tarfile
import time
from typing import Mapping
from multivac_rsi import legacy_identifiers

SCHEMA = "multivac_rsi.native_trace.v1"
ARCHIVE_REL = ".rsi/session_evidence.tar.gz"
RECEIPT_REL = ".rsi/session_evidence_receipt.json"
#: Where the worker leaves the newest snapshot of the same export while the
#: session is still running, for the Host to pull as the session goes rather
#: than once at the end. Each snapshot is the whole session so far, so it is a
#: complete archive of a prefix of the session and ``validate_native_trace``
#: reads it with no change.
STREAM_ARCHIVE_REL = ".rsi/session_evidence_stream.tar.gz"
STREAM_RECEIPT_REL = ".rsi/session_evidence_stream_receipt.json"
CONFIG_ENV = "RSI_AGENT_EVIDENCE_CONFIG"
#: The live chunks' interval, given to the runner apart from :data:`CONFIG_ENV` (see ``worker_env``).
LIVE_STREAM_ENV = "RSI_AGENT_LIVE_STREAM_S"
#: The range of ``live_stream_interval_s`` other than 0 (off). The lower bound is there because each pull
#: is a remote fetch over the lease's transport with a fixed cost of its own.
LIVE_STREAM_MIN_S, LIVE_STREAM_MAX_S = 5, 300
SK_TOKEN_PATTERN = r"(?<![A-Za-z0-9_])sk-[A-Za-z0-9_-]{8,}"
BEARER_PATTERN = r"(?i:Bearer\s+[A-Za-z0-9._~+/=-]+)"


@dataclass(frozen=True)
class AgentEvidenceSpec:
    native_trace: str = "optional"
    max_bytes: int = 64 * 1024 * 1024
    native_checkpoint: str = "disabled"
    trace_content: str = "original"
    #: Seconds between snapshots of the native trace while the session runs.
    #: The engine writes its trace as append-only JSONL inside the worker, so a
    #: snapshot is cheap and each one supersedes the last. ``0`` keeps the
    #: historical behaviour, where the only copy is taken at session end -- and
    #: ac001-val-ai4ai-double-20261107a is what that costs: its trace was
    #: complete in the pod at 19:05:13 and the session channel died at
    #: 02:31:58, so a session that had already been recorded was lost whole.
    stream_interval_s: int = 300
    #: Seconds between the chunks a running session writes for the Host to show while a turn is still going
    #: (:mod:`multivac_rsi.runner.live_stream`). ``stream_interval_s`` above is the other job: the least time
    #: between the whole-session snapshots taken after a turn. ``0`` turns the chunks off; otherwise a whole
    #: number from :data:`LIVE_STREAM_MIN_S` to :data:`LIVE_STREAM_MAX_S`. Chunks are for the live view only:
    #: they are not evidence, not scored, and the session's own export at its end is unchanged.
    live_stream_interval_s: int = 20

    def __post_init__(self):
        if self.trace_content not in {"original", "sanitized"}:
            raise ValueError("trace_content must select original or sanitized")
        if self.native_trace not in {"disabled", "optional", "required"}:
            raise ValueError("native_trace must select disabled, optional or required")
        if type(self.max_bytes) is not int or self.max_bytes < 1:
            raise ValueError("evidence max_bytes must be a positive integer")
        if self.native_checkpoint not in {"disabled", "optional", "required"}:
            raise ValueError("native_checkpoint must select disabled, optional or required")
        if type(self.stream_interval_s) is not int or self.stream_interval_s < 0:
            raise ValueError("evidence stream_interval_s must be a non-negative integer of seconds")
        live = self.live_stream_interval_s
        if type(live) is not int or not (live == 0 or LIVE_STREAM_MIN_S <= live <= LIVE_STREAM_MAX_S):
            raise ValueError("evidence live_stream_interval_s must be 0 (off) or a whole number of seconds "
                             "from %d to %d" % (LIVE_STREAM_MIN_S, LIVE_STREAM_MAX_S))

    @classmethod
    def from_mapping(cls, value):
        if not isinstance(value, Mapping) or set(value) - {"native_trace", "max_bytes", "native_checkpoint",
                                                           "trace_content", "stream_interval_s",
                                                           "live_stream_interval_s"}:
            raise ValueError("invalid Agent evidence configuration")
        return cls(**dict(value))

    def to_dict(self):
        return asdict(self)

    def worker_env(self) -> dict[str, str]:
        """What the Host gives the session's runner: the evidence settings, and the live interval apart.

        The live interval travels in its own variable, not in :data:`CONFIG_ENV`: a runner from before it
        existed refuses any key it does not know there ("invalid Agent evidence configuration") and would
        not start, while it ignores a variable it does not read.
        """
        settings = self.to_dict()
        live = settings.pop("live_stream_interval_s")
        return {CONFIG_ENV: json.dumps(settings), LIVE_STREAM_ENV: str(live)}

    @classmethod
    def from_worker_env(cls, environ: Mapping[str, str]) -> "AgentEvidenceSpec":
        """The settings :meth:`worker_env` gave; a Host that did not send the live interval leaves the default."""
        spec = cls.from_mapping(json.loads(environ.get(CONFIG_ENV, '{"native_trace":"disabled"}')))
        raw = (environ.get(LIVE_STREAM_ENV) or "").strip()
        if not raw:
            return spec
        if not raw.isdigit():
            raise ValueError("invalid Agent evidence configuration")
        return replace(spec, live_stream_interval_s=int(raw))


@dataclass(frozen=True)
class TraceSource:
    root: Path
    relative_path: str
    label: str
    format: str = "jsonl"
    kind: str = "native_jsonl"


class TraceEvidenceError(RuntimeError):
    pass


def credential_values(environment: Mapping[str, str]) -> tuple[str, ...]:
    selected = environment.get("RSI_AGENT_API_KEY_ENV")
    names = {"OPENAI_API_KEY", "DSH_API_KEY", "DEEPSEEK_API_KEY", "RSI_LLM_API_KEY", "RSI_AGENT_API_KEY", "RSI_AGENT_GATE_TOKEN"}
    if selected:
        names.add(selected)
    names.update(name for name in environment if name.endswith(("_API_KEY", "_TOKEN", "_PASSWORD", "_SECRET")))
    return tuple(sorted({environment[name] for name in names if environment.get(name)}, key=len, reverse=True))


def _text_values(value):
    """Inspect JSON strings after unescaping, including dictionary keys."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, child in value.items():
            yield key
            yield from _text_values(child)
    elif isinstance(value, list):
        for child in value:
            yield from _text_values(child)


def _redact(value, secrets):
    if isinstance(value, str):
        for secret in secrets:
            value = value.replace(secret, "[REDACTED]")
        value = re.sub(SK_TOKEN_PATTERN, "[REDACTED]", value)
        return re.sub(BEARER_PATTERN, "Bearer [REDACTED]", value)
    if isinstance(value, list):
        return [_redact(item, secrets) for item in value]
    if isinstance(value, dict):
        return {_redact(key, secrets): "[REDACTED]" if re.search(r"(?i)(api_key|authorization|password|secret|(?:^|_)token$)", key)
                else _redact(item, secrets) for key, item in value.items()}
    return value


def _relative(value):
    path = PurePosixPath(value)
    if not value or not path.parts or path.is_absolute() or ".." in path.parts or "\\" in value:
        raise TraceEvidenceError("invalid native trace relative path")
    return path


def open_source(source) -> io.BufferedReader:
    """Source ``source`` opened for reading, never through a link, and only when it is a regular file.

    The caller closes it. Shared by the export (which reads it whole) and the live chunks (which read it
    from an offset).
    """
    relative = _relative(source.relative_path)
    root = Path(source.root)
    if root.is_symlink() or getattr(root, "is_junction", lambda: False)():
        raise TraceEvidenceError("native trace root is a link")
    if os.name == "posix":
        descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            for index, part in enumerate(relative.parts):
                flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
                if index < len(relative.parts) - 1:
                    flags |= os.O_DIRECTORY
                next_fd = os.open(part, flags, dir_fd=descriptor)
                os.close(descriptor)
                descriptor = next_fd
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise TraceEvidenceError("native trace is not a regular file")
            return os.fdopen(os.dup(descriptor), "rb")
        finally:
            os.close(descriptor)
    path = root
    for part in relative.parts:
        path = path / part
        if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
            raise TraceEvidenceError("native trace contains a link")
    if not path.is_file():
        raise TraceEvidenceError("native trace is not a regular file")
    return path.open("rb")


def _read_source(source, max_bytes):
    try:
        stream = open_source(source)
    except TraceEvidenceError as error:
        raise TraceEvidenceError("native trace is not a bounded regular file") if "regular" in str(error) else error
    with stream:
        if os.fstat(stream.fileno()).st_size > max_bytes:
            raise TraceEvidenceError("native trace is not a bounded regular file")
        data = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise TraceEvidenceError("native trace exceeds byte limit")
    return data


def _zstd_library():
    # Worker images are Linux, but retention and recovery can run on a macOS
    # Host.  A Linux-only soname made a perfectly valid worker-exported DSH
    # checkpoint impossible to verify after it was pulled back to that Host.
    # Prefer the platform loader's discovery result, then retain portable
    # fallbacks for minimal Linux images where ``find_library`` returns None.
    candidates = (
        ctypes.util.find_library("zstd"),
        "libzstd.so.1",
        "libzstd.so",
        "libzstd.dylib",
        "zstd.dll",
    )
    lib = None
    for candidate in candidates:
        if not candidate:
            continue
        try:
            lib = ctypes.CDLL(candidate)
            break
        except OSError:
            continue
    if lib is None:
        raise TraceEvidenceError("native zstd decoder is unavailable")
    return lib


def _decode(data, format, max_bytes):
    if format == "jsonl":
        return data
    if format != "zstd_jsonl":
        raise TraceEvidenceError("unsupported native trace encoding")
    lib = _zstd_library()
    lib.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
    lib.ZSTD_decompress.restype = ctypes.c_size_t
    lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
    lib.ZSTD_isError.restype = ctypes.c_uint
    buffer = ctypes.create_string_buffer(max_bytes)
    size = lib.ZSTD_decompress(buffer, len(buffer), data, len(data))
    if lib.ZSTD_isError(size):
        raise TraceEvidenceError("cannot decode bounded native zstd trace")
    return buffer.raw[:size]


def _native_records(rows, kind):
    if kind == "sdk_events":
        return sum(row.get("event") == "sdk_event" and isinstance(row.get("data"), dict) and bool(row["data"].get("type")) for row in rows)
    if kind == "native_jsonl":
        return sum(bool(row.get("type")) for row in rows)
    raise TraceEvidenceError("unsupported native trace record kind")


def redact_records(blob: bytes, *, kind: str, session_id: str, sanitized: bool, secrets=()) -> tuple[bytes, list, int]:
    """The retained bytes of whole JSONL records ``blob``, their rows, and how many credentials were replaced.

    The one redaction both the session's export (:func:`export_native_trace`, the whole source at once) and
    the live chunks (:mod:`multivac_rsi.runner.live_stream`, the records added since the last chunk) use.
    It works on records, so it gives the same bytes for a source read whole or in pieces cut between
    records. That rests on JSONL: every record is one line, and a line break inside a JSON string is the
    escape ``\\n``, so no value -- a PEM key included -- spans two lines and no cut between lines splits
    one. A known credential that cannot be replaced in place (one that appears only once JSON escapes are
    read) raises, and the caller keeps none of ``blob``.
    """
    # JSONL records are delimited by byte LF. Unicode line separators may
    # occur inside a JSON string and str.splitlines() would corrupt it.
    original_lines = blob.split(b"\n")
    selected_lines = [line for line in original_lines if line.strip()]
    rows = [json.loads(line) for line in selected_lines]
    if any(not isinstance(row, dict) for row in rows):
        raise TraceEvidenceError("native trace records must be JSON objects")
    if kind == "sdk_events":
        selected = [(line, row) for line, row in zip(selected_lines, rows) if row.get("session_id") == session_id]
        selected_lines, rows = [v[0] for v in selected], [v[1] for v in selected]
    redacted = 0
    if sanitized:
        # The rows returned are the redacted ones: the caller gets nothing back that the payload does not say.
        rows = [_redact(row, secrets) for row in rows]
        payload = ("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n").encode()
    else:
        # Preserve original session record bytes; do not regenerate JSON or
        # truncate tool arguments/results to create the human full view.
        payload = (b"\n".join(selected_lines) + b"\n") if kind == "sdk_events" else blob
        # The Agent's own tools see its scoped driver credential, so a
        # session that printed its environment contains it. Replace each
        # occurrence in place rather than losing the whole session.
        for secret in secrets:
            if secret:
                redacted += payload.count(secret.encode())
                payload = payload.replace(secret.encode(), b"[REDACTED]")
        if redacted:
            try:
                rows = [json.loads(line) for line in payload.split(b"\n") if line.strip()]
            except ValueError:
                rows = None
            if rows is None or any(not isinstance(row, dict) for row in rows):
                raise TraceEvidenceError("known credential in original trace could not be redacted")
        values = (payload.decode("utf-8"), *_text_values(rows))
        if any(secret and secret in value for secret in secrets for value in values):
            raise TraceEvidenceError("known credential in original trace could not be redacted")
    return payload, rows, redacted


def export_native_trace(harness, *, session_id: str, destination: Path, spec: AgentEvidenceSpec, secrets=()) -> dict:
    engine = harness.capabilities().name
    if spec.native_trace == "disabled":
        return {"ok": True, "mode": "disabled", "retained": False, "engine": engine, "session_id": session_id}
    if not getattr(harness.capabilities(), "native_trace_export", False):
        raise TraceEvidenceError("selected Harness does not declare native trace export")
    sources = harness.trace_sources(session_id)
    if not sources:
        raise TraceEvidenceError("selected Harness has no native session sources")
    files, members, total, retained_total = [], {}, 0, 0
    for source in sources:
        label = _relative(source.label).as_posix()
        if label == "manifest.json" or label in members:
            raise TraceEvidenceError("duplicate or reserved native trace label")
        raw = _read_source(source, spec.max_bytes)
        decoded = _decode(raw, source.format, spec.max_bytes)
        total += len(decoded)
        if total > spec.max_bytes:
            raise TraceEvidenceError("native session exceeds total byte limit")
        payload, rows, redacted = redact_records(decoded, kind=source.kind, session_id=session_id,
                                                 sanitized=spec.trace_content == "sanitized", secrets=secrets)
        retained_total += len(payload)
        if retained_total > spec.max_bytes:
            raise TraceEvidenceError("sanitized native session exceeds total byte limit")
        members[label] = payload
        files.append({"path": label, "sha256": hashlib.sha256(payload).hexdigest(), "source_sha256": hashlib.sha256(raw).hexdigest(),
                      "bytes": len(payload), "rows": len(rows), "kind": source.kind, "native_records": _native_records(rows, source.kind),
                      "redacted_credentials": redacted})
    if not any(item["native_records"] > 0 for item in files):
        raise TraceEvidenceError("native trace contains no SDK/session events")
    manifest = {"schema_version": SCHEMA, "engine": engine, "session_id": session_id,
                "sanitized": spec.trace_content == "sanitized", "files": files, "decoded_source_bytes": total}
    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    members["manifest.json"] = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode()
    with destination.open("xb") as stream:
        os.chmod(destination, 0o600)
        with tarfile.open(fileobj=stream, mode="w:gz") as archive:
            for name, payload in members.items():
                info = tarfile.TarInfo(name)
                info.size, info.mode = len(payload), 0o600
                archive.addfile(info, io.BytesIO(payload))
    return {"ok": True, "schema_version": SCHEMA, "engine": engine, "session_id": session_id,
            "archive_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
            "files": len(files), "native_records": sum(item["native_records"] for item in files),
            "redacted_credentials": sum(item["redacted_credentials"] for item in files)}


def export_native_trace_snapshot(harness, *, session_id: str, workdir: Path,
                                 spec: AgentEvidenceSpec, secrets=()) -> dict:
    """Write the newest snapshot of this session's native trace, atomically.

    The same export the session end performs, run while the session is still
    going. The archive is renamed into place before its receipt is written, so
    a Host that reads the receipt and then the archive either sees a matching
    pair or sees an older receipt against a newer archive -- a mismatch it
    discards and retries, never a half-written file it trusts.
    """
    archive = workdir / STREAM_ARCHIVE_REL
    archive.parent.mkdir(parents=True, exist_ok=True)
    staging = archive.with_suffix(archive.suffix + ".partial")
    if staging.exists():
        staging.unlink()
    receipt = export_native_trace(harness, session_id=session_id, destination=staging,
                                  spec=spec, secrets=secrets)
    os.replace(staging, archive)
    os.chmod(archive, 0o600)
    path = workdir / STREAM_RECEIPT_REL
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8") as stream:
        os.chmod(temporary, 0o600)
        json.dump(receipt, stream)
        stream.write("\n")
    os.replace(temporary, path)
    return receipt


def snapshot_writer(harness, *, session_id: str, workdir: Path, spec: AgentEvidenceSpec,
                    secrets=(), clock=time.monotonic):
    """A per-turn callable that snapshots the native trace, at most once per interval.

    Rate limited rather than written every turn: a turn can be seconds long --
    both activations in ac001-val-ai4ai-double-20261107a ran 40 turns in four
    minutes -- and each snapshot re-reads the session's whole JSONL.

    The callable never raises. A snapshot is evidence taken beside the session,
    and a session must not fail because one could not be written; the export
    taken at session end is unaffected either way.

    It also keeps count, on ``write.stats``. Its answer alone was not enough:
    the only caller wraps it in ``session_liveness.at_rest``, which discards
    every hook's return value (``runner.main._at_rest_hooks``), so a snapshot
    that had been failing every interval for two hours and one that was never
    asked to run were the same thing -- no snapshot and no record of trying.
    ``requested`` separates those two; ``failed`` and ``last_error_type`` say
    what has been happening.
    """
    written = [0.0]
    stats: dict[str, object] = {"requested": False, "written": 0, "failed": 0,
                                "last_error_type": None, "last_error_turn": None}

    def write(turn: int = 0) -> bool:
        if spec.native_trace == "disabled" or spec.stream_interval_s <= 0:
            # Never asked to run. Nothing counted, and ``requested`` stays
            # false, which is the whole distinction this records.
            return False
        stats["requested"] = True
        now = clock()
        if written[0] and now - written[0] < spec.stream_interval_s:
            return False
        written[0] = now
        try:
            export_native_trace_snapshot(harness, session_id=session_id, workdir=workdir,
                                         spec=spec, secrets=secrets)
        except Exception as error:
            stats["failed"] = int(stats["failed"]) + 1
            # The type only. The message can name a path, and this travels to
            # the Host record and from there into a published result.
            stats["last_error_type"] = type(error).__name__
            stats["last_error_turn"] = int(turn)
            return False
        stats["written"] = int(stats["written"]) + 1
        return True

    write.stats = stats
    return write


def validate_native_trace(path: Path, *, engine: str, session_id: str, max_bytes: int, secrets=()) -> dict:
    with tarfile.open(path) as archive:
        members = archive.getmembers()
        if len({item.name for item in members}) != len(members) or any(not item.isfile() for item in members):
            raise TraceEvidenceError("invalid native trace archive members")
        for item in members:
            _relative(item.name)
        manifest_item = archive.getmember("manifest.json")
        if manifest_item.size > 512 * 1024:
            raise TraceEvidenceError("native trace manifest exceeds limit")
        manifest = json.load(archive.extractfile(manifest_item))
        if ((legacy_identifiers.current(manifest.get("schema_version")), manifest.get("engine"), manifest.get("session_id")) != (SCHEMA, engine, session_id)
                or type(manifest.get("sanitized")) is not bool):
            raise TraceEvidenceError("native trace identity or sanitization mismatch")
        files = manifest["files"]
        if {item["path"] for item in files} | {"manifest.json"} != {item.name for item in members} or len(files) + 1 != len(members):
            raise TraceEvidenceError("native trace manifest member mismatch")
        total, native = 0, 0
        for item in files:
            member = archive.getmember(item["path"])
            total += member.size
            if total > max_bytes:
                raise TraceEvidenceError("retained native trace exceeds limit")
            payload = archive.extractfile(member).read()
            if len(payload) != item["bytes"] or hashlib.sha256(payload).hexdigest() != item["sha256"]:
                raise TraceEvidenceError("native trace integrity mismatch")
            text = payload.decode("utf-8")
            rows = [json.loads(line) for line in payload.split(b"\n") if line.strip()]
            values = (text, *_text_values(rows))
            if any(secret and secret in value for secret in secrets for value in values):
                raise TraceEvidenceError("configured credential remains in native trace")
            if manifest['sanitized'] and any(re.search(pattern, value) for pattern in (SK_TOKEN_PATTERN, BEARER_PATTERN) for value in values):
                raise TraceEvidenceError("credential-shaped value remains in native trace")
            if any(not isinstance(row, dict) for row in rows) or len(rows) != item["rows"] or _native_records(rows, item["kind"]) != item["native_records"]:
                raise TraceEvidenceError("native trace row metadata mismatch")
            native += item["native_records"]
        if native < 1:
            raise TraceEvidenceError("retained native trace has no session events")
    return {"ok": True, "engine": engine, "session_id": session_id,
            "archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "files": len(files), "native_records": native}
