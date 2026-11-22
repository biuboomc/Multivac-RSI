"""Chunks of the native trace written while a turn runs, for the Host to show before the turn ends.

Before this, nothing of a turn in progress left the worker: the snapshot is taken between turns
(``trace_evidence.snapshot_writer``, called as ``after_turn``) and the export at the session's end. A turn
can run for many minutes, and the pages showed nothing of it.

:class:`LiveStream` runs a timer for the session's life, every ``live_stream_interval_s``. Each tick reads
what each live source (``harness.live_trace_sources``) gained since the last tick -- whole records only: a
last line with no LF yet waits for the next tick -- passes it through the same redaction as the session's
export (:func:`~multivac_rsi.runner.trace_evidence.redact_records`) and writes it as one chunk,
``.rsi/stream/<seq>.jsonl.gz``. After the chunks, the receipt ``.rsi/stream/receipt.json`` is replaced
whole (written aside, renamed in), naming each chunk with its source, the source offsets it covers and the
sha256 of its file. A Host reads the receipt and then pulls only chunks it has not taken.

Chunks are for the live view only. They are not evidence, are not scored, never enter ``self_distill``;
the session's export at its end is unchanged and is what the Host keeps.

Limits and failures:

* A record bigger than :data:`CHUNK_LIMIT` is never cut: it is replaced by the line
  ``{"stream_truncated": true, "bytes": N, "sha256": ...}`` so no cut can fall inside a credential; the
  session's export has it whole.
* A chunk whose records cannot be redacted, or in which a known credential is still found once redacted,
  is never written and is counted (``dropped``); the stream goes on after it. A dropped chunk takes no
  sequence number, so the receipt still names one chunk per number with no gap -- a Host reads a gap as
  chunks deleted before it pulled them (``behind``), which a drop is not. And a source whose first chunk
  was dropped still starts with a reset.
* A source smaller than the offset already sent (``dsh_live_events`` cut it back, or it was replaced) is
  read again from its start, and that chunk says ``reset``: the reader starts that source over. The first
  chunk of each source in a runner process is a reset too, so a resumed session never adds to a stale view.
* Nothing here raises into the session; exceptions are counted (``failed``, ``last_error_type``).
* After :data:`SESSION_CHUNK_LIMIT` chunks the stream stops (``stopped: "limit"``).

Which engines have live sources: dsh (its events file, which ``dsh_live_events`` now writes as the turn
goes) and pi (its session JSONL, which pi appends as it goes). opencode's trace exists only through a full
``opencode export`` and is not streamed; codex and claude-code are not streamed until it is checked that
their files grow during a turn.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import threading
import time
import uuid
from pathlib import Path

from multivac_rsi.runner.trace_evidence import (AgentEvidenceSpec, TraceEvidenceError, _text_values, open_source,
                                                redact_records)

STREAM_DIR_REL = ".rsi/stream"
RECEIPT_NAME = "receipt.json"
SCHEMA = "multivac_rsi.live_stream.v1"
#: The most bytes of records one chunk reads from a source, and the size above which one record is replaced
#: by a ``stream_truncated`` line.
CHUNK_LIMIT = 4 * 1024 * 1024
#: Chunks per source in one tick; the rest waits for the next.
CHUNKS_PER_TICK = 4
#: How many of the newest chunks the receipt names; older chunk files are deleted.
RECEIPT_KEEP = 64
#: Chunks one session writes at most.
SESSION_CHUNK_LIMIT = 2000
#: How much of an oversize record is read to find where it ends.
_SCAN_BLOCK = 1024 * 1024


def chunk_name(seq: int) -> str:
    return "%d.jsonl.gz" % seq


def truncated_line(record: bytes) -> bytes:
    return (json.dumps({"stream_truncated": True, "bytes": len(record),
                        "sha256": hashlib.sha256(record).hexdigest()}) + "\n").encode()


class LiveStream:
    """The session's live chunks: :meth:`start` at the session's start, :meth:`stop` at its end."""

    def __init__(self, harness, *, session_id: str, workdir: Path, spec: AgentEvidenceSpec, secrets=(),
                 engine: str | None = None):
        self.harness, self.session_id, self.spec, self.secrets = harness, session_id, spec, tuple(secrets)
        self.folder = Path(workdir) / STREAM_DIR_REL
        self.engine = engine
        self.stats: dict[str, object] = {"requested": False, "chunks": 0, "dropped": 0, "failed": 0,
                                         "resets": 0, "truncated": 0, "last_error_type": None, "stopped": None}
        self._offsets: dict[str, int] = {}
        self._identity: dict[str, tuple] = {}
        #: Sources whose next chunk must say ``reset``: never sent by this process yet, or started over.
        self._reset_pending: set[str] = set()
        self._entries: list[dict] = []
        self._seq = 0
        self._stream_id = uuid.uuid4().hex
        self._halt = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------ control
    def enabled(self) -> bool:
        return self.spec.native_trace != "disabled" and self.spec.live_stream_interval_s > 0

    def start(self) -> "LiveStream":
        if not self.enabled():
            return self
        self.stats["requested"] = True
        try:
            self._resume_numbering()
        except Exception as error:  # noqa: BLE001
            self._failed(error)
        self._thread = threading.Thread(target=self._run, name="rsi-live-stream", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict:
        self._halt.set()
        if self._thread is not None:
            self._thread.join(timeout=30)
        return dict(self.stats)

    def _run(self) -> None:
        while not self._halt.wait(self.spec.live_stream_interval_s):
            self.tick()
            if self.stats["stopped"]:
                return

    def _failed(self, error: BaseException) -> None:
        self.stats["failed"] = int(self.stats["failed"]) + 1
        # The type only: a message can name a path.
        self.stats["last_error_type"] = type(error).__name__

    def _resume_numbering(self) -> None:
        """Number after the chunks a previous runner of this session left, so no name is used twice."""
        receipt = self.folder / RECEIPT_NAME
        if receipt.is_file() and not receipt.is_symlink():
            previous = json.loads(receipt.read_text(encoding="utf-8"))
            if isinstance(previous.get("next_seq"), int) and previous["next_seq"] > 0:
                self._seq = previous["next_seq"] - 1

    def sources(self) -> tuple:
        live = getattr(self.harness, "live_trace_sources", None)
        if not callable(live):
            return ()
        return tuple(source for source in live(self.session_id) if source.format == "jsonl")

    # --------------------------------------------------------------- tick
    def tick(self) -> int:
        """Write a chunk of what each source gained; the number written. Never raises."""
        written = 0
        with self._lock:
            try:
                sources = self.sources()
            except Exception as error:  # noqa: BLE001
                self._failed(error)
                return 0
            for source in sources:
                for _ in range(CHUNKS_PER_TICK):
                    if int(self.stats["chunks"]) >= SESSION_CHUNK_LIMIT:
                        self.stats["stopped"] = "limit"
                        break
                    try:
                        made = self._chunk(source)
                    except Exception as error:  # noqa: BLE001
                        self._failed(error)
                        break
                    if made is None:
                        break
                    written += made
            if written:
                try:
                    self._write_receipt()
                except Exception as error:  # noqa: BLE001
                    self._failed(error)
        return written

    def _chunk(self, source) -> int | None:
        """One chunk of ``source``: 1 written, 0 read but not kept (dropped), None nothing new."""
        label = source.label
        with open_source(source) as stream:
            info = os.fstat(stream.fileno())
            identity = (info.st_dev, info.st_ino)
            offset = self._offsets.get(label, 0)
            if label not in self._identity:
                self._reset_pending.add(label)
            elif self._identity[label] != identity or info.st_size < offset:
                offset = 0
                self._reset_pending.add(label)
                self.stats["resets"] = int(self.stats["resets"]) + 1
            reset = label in self._reset_pending
            if info.st_size <= offset and not reset:
                self._identity[label] = identity
                return None
            stream.seek(offset)
            data = stream.read(CHUNK_LIMIT)
            cut = data.rfind(b"\n")
            records: list[bytes] = []
            truncated = 0
            if cut >= 0:
                end = offset + cut + 1
                records.append(data[:cut + 1])
            elif len(data) >= CHUNK_LIMIT:
                # One record larger than a chunk: find where it ends, and send a line saying so in its place.
                record, end = self._whole_record(stream, offset, data)
                if record is None:
                    return self._waiting(label, identity, offset)
                if self._belongs(source, record):
                    records.append(truncated_line(record))
                    truncated = 1
            else:
                # Only a record still being written (or nothing): it waits for the next tick.
                if not reset:
                    return None
                end = offset
        self._identity[label], self._offsets[label] = identity, end
        payload, rows = b"", []
        try:
            if records and not truncated:
                payload, rows, _ = redact_records(records[0], kind=source.kind, session_id=self.session_id,
                                                  sanitized=self.spec.trace_content == "sanitized",
                                                  secrets=self.secrets)
            elif truncated:
                payload, rows = records[0], [json.loads(records[0])]
        except (TraceEvidenceError, ValueError):
            self.stats["dropped"] = int(self.stats["dropped"]) + 1
            return 0
        if not rows and not reset:
            return 0
        if not rows:
            # Nothing to add, but the reader must still drop what it held of a source that started over.
            payload = b""
        # Checked once more on exactly the bytes to be written, before a sequence number is taken and before
        # the source's reset is spent: a credential found now costs this chunk -- never the session, never a
        # gap in the numbering, never a chunk on disk.
        if self._carries_secret(payload):
            self.stats["dropped"] = int(self.stats["dropped"]) + 1
            return 0
        self._reset_pending.discard(label)
        return self._write_chunk(source, payload, rows, offset, end, reset, truncated)

    def _carries_secret(self, payload: bytes) -> bool:
        text = payload.decode("utf-8", "replace")
        written = [json.loads(line) for line in payload.split(b"\n") if line.strip()]
        values = (text, *_text_values(written))
        return any(secret and secret in value for secret in self.secrets for value in values)

    def _waiting(self, label, identity, offset) -> None:
        self._identity[label], self._offsets[label] = identity, offset
        return None

    def _whole_record(self, stream, offset: int, head: bytes) -> tuple[bytes | None, int]:
        """The oversize record at ``offset`` and the offset after it, or None while it has no LF yet."""
        parts, size = [head], len(head)
        while True:
            block = stream.read(_SCAN_BLOCK)
            if not block:
                return None, offset
            at = block.find(b"\n")
            if at >= 0:
                parts.append(block[:at + 1])
                size += at + 1
                return b"".join(parts), offset + size
            parts.append(block)
            size += len(block)
            if size > self.spec.max_bytes:
                raise TraceEvidenceError("native trace record exceeds byte limit")

    def _belongs(self, source, record: bytes) -> bool:
        if source.kind != "sdk_events":
            return True
        try:
            row = json.loads(record)
        except ValueError:
            return False
        return isinstance(row, dict) and row.get("session_id") == self.session_id

    def _write_chunk(self, source, payload: bytes, rows: list, offset: int, end: int, reset: bool,
                     truncated: int) -> int:
        self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._seq += 1
        seq = self._seq
        path = self.folder / chunk_name(seq)
        staging = path.with_name(path.name + ".partial")
        packed = gzip.compress(payload, mtime=0)
        with staging.open("wb") as stream:
            os.chmod(staging, 0o600)
            stream.write(packed)
        os.replace(staging, path)
        self.stats["chunks"] = int(self.stats["chunks"]) + 1
        self.stats["truncated"] = int(self.stats["truncated"]) + truncated
        self._entries.append({"seq": seq, "source": source.label, "kind": source.kind, "from_offset": offset,
                              "to_offset": end, "reset": reset, "rows": len(rows), "bytes": len(payload),
                              "truncated": truncated, "sha256": hashlib.sha256(packed).hexdigest()})
        return 1

    def _write_receipt(self) -> None:
        for old in self._entries[:-RECEIPT_KEEP]:
            (self.folder / chunk_name(old["seq"])).unlink(missing_ok=True)
        self._entries = self._entries[-RECEIPT_KEEP:]
        receipt = {"schema_version": SCHEMA, "ok": True, "engine": self.engine, "session_id": self.session_id,
                   "stream_id": self._stream_id, "sanitized": self.spec.trace_content == "sanitized",
                   "next_seq": self._seq + 1, "chunks": list(self._entries),
                   "written_at": time.time(), "stopped": self.stats["stopped"]}
        path = self.folder / RECEIPT_NAME
        temporary = path.with_name(path.name + ".partial")
        with temporary.open("w", encoding="utf-8") as stream:
            os.chmod(temporary, 0o600)
            json.dump(receipt, stream, ensure_ascii=False)
            stream.write("\n")
        os.replace(temporary, path)


__all__ = ["CHUNK_LIMIT", "LiveStream", "RECEIPT_NAME", "SCHEMA", "SESSION_CHUNK_LIMIT", "STREAM_DIR_REL",
           "chunk_name", "truncated_line"]
