"""The Host's side of the live chunks (:mod:`multivac_rsi.runner.live_stream`): pull only new chunks, trust none.

The chunks come from ``.rsi/stream/`` in the Agent's working directory, which the Agent's own tools can
write. So everything read here is untrusted data:

* Names are made here from the sequence number (``<seq>.jsonl.gz``, decimal), never taken from the
  receipt; sequence numbers must rise strictly.
* A pulled file must be a regular file (``lstat``: a link is refused) and must match the sha256 the
  receipt declared for it.
* A chunk is decompressed in bounded steps and abandoned the moment it passes a limit -- never read whole
  first. Per pull at most :data:`PULL_CHUNKS` chunks and :data:`PULL_BYTES` decompressed bytes; per session
  at most :data:`SESSION_CHUNKS` chunks and :data:`SESSION_BYTES`.
* Every record must be a JSON object, and no known credential value may appear in it.

Past a limit the session's live view stops (``stopped: "limit"``); a failed check stops it too
(``stopped: "verification"``), and so does falling so far behind that the worker deleted a chunk not yet
pulled (``stopped: "behind"``). The session goes on either way, and its export at the end is taken as
always. A worker that writes no chunks (one from before them) has no receipt: that is no stream, not a
stopped one, and nothing is recorded.

What is pulled is laid out as one more form of the session's trace, beside the snapshot and the final
archive: ``<native_trace>/session_evidence_live/`` holds one file per source, the records in order, and a
``manifest.json`` in the archive's own format plus a ``live`` record (what was pulled, and why it stopped
when it did). :mod:`multivac_rsi.activity` reads it as it reads an archive. ``manifest.json`` is replaced
last on each pull, so a reader never sees a member without its manifest.

Each pull that reached a receipt is timed on the monotonic clock, the whole of it: from asking for the
receipt to the last chunk verified and written. The latest :data:`PULL_SAMPLES` times are kept (memory does
not grow with the session) and the manifest's ``live`` carries ``pulls``, ``pull_s_median``,
``pull_s_p90`` and ``pull_s_max``. They describe the transport, not the session: nothing hashes them and
they are not evidence. A manifest written before they existed has none, which reads as not measured.

At the session's end :meth:`LivePull.close` writes the manifest once more, so the last pulls' times are in
it, and from then on nothing more lands: a pull still running then (its transport outlived the session
stop's wait) lands no further chunk and writes no manifest, and a pull that starts later takes nothing.
``close()`` waits for such a pull at most :data:`CLOSE_WAIT_S`; past that it writes nothing, the manifest
stays the one the last finished pull wrote, and the chunks that pull had already appended may be past what
that manifest names -- the final archive replaces the whole view anyway. A session whose pulls never laid
anything out gets no manifest at its end either: an empty live view would stand in front of the snapshot.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import stat
import threading
import time
from collections import deque
import zlib
from pathlib import Path, PurePosixPath

# The live view's folder and manifest are named where they are read (multivac_rsi.activity).
from multivac_rsi.activity import LIVE_DIR, LIVE_MANIFEST as MANIFEST
from multivac_rsi.runner.live_stream import RECEIPT_NAME, SCHEMA as STREAM_SCHEMA, STREAM_DIR_REL, chunk_name
from multivac_rsi.runner.trace_evidence import SCHEMA as TRACE_SCHEMA, _relative, _text_values

PULL_CHUNKS, PULL_BYTES = 8, 16 * 1024 * 1024
SESSION_CHUNKS, SESSION_BYTES = 2000, 256 * 1024 * 1024
#: The largest receipt read, and the largest chunk file pulled (compressed).
RECEIPT_LIMIT = 512 * 1024
CHUNK_FILE_LIMIT = 16 * 1024 * 1024
LIMIT, VERIFICATION, BEHIND = "limit", "verification", "behind"
#: How many pull times are kept, the latest: the median and p90 are of these.
PULL_SAMPLES = 512
#: How long the session's end waits for a pull still running before it lets it be (seconds).
CLOSE_WAIT_S = 5
_STEP = 256 * 1024


class _Stop(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _regular(path: Path, limit: int) -> None:
    info = os.lstat(path)
    if not stat.S_ISREG(info.st_mode):
        raise _Stop(VERIFICATION)
    if info.st_size > limit:
        raise _Stop(LIMIT)


def _inflate(packed: bytes, limit: int) -> bytes:
    """``packed`` decompressed, stopping as soon as the output passes ``limit``."""
    inflater = zlib.decompressobj(16 + zlib.MAX_WBITS)
    out, size = [], 0
    view = memoryview(packed)
    for start in range(0, len(view), _STEP):
        piece = inflater.decompress(view[start:start + _STEP], limit - size + 1)
        out.append(piece)
        size += len(piece)
        while inflater.unconsumed_tail and size <= limit:
            piece = inflater.decompress(inflater.unconsumed_tail, limit - size + 1)
            out.append(piece)
            size += len(piece)
        if size > limit:
            raise _Stop(LIMIT)
    rest = inflater.flush()
    size += len(rest)
    if size > limit:
        raise _Stop(LIMIT)
    if not inflater.eof:
        raise _Stop(VERIFICATION)
    return b"".join(out) + rest


class LivePull:
    """One session's live chunks, pulled into ``<destination>/session_evidence_live``."""

    def __init__(self, compute, lease, *, workdir: str, destination: Path, engine: str, session_id: str,
                 secrets=(), resolver=None):
        self.compute, self.lease, self.workdir = compute, lease, str(workdir)
        self.folder = Path(destination) / LIVE_DIR
        self.engine, self.session_id, self.secrets, self.resolver = engine, session_id, tuple(secrets), resolver
        self.last_seq = 0
        self.chunks = 0
        self.bytes = 0
        self.stopped: str | None = None
        self.files: dict[str, dict] = {}
        self.sanitized: bool | None = None
        #: Every timed pull is counted; the latest PULL_SAMPLES of their times are kept.
        self.pulls = 0
        self._pull_s: deque = deque(maxlen=PULL_SAMPLES)
        #: A manifest has been written: only then does close() write one.
        self._laid_out = False
        # One pull or close at a time; and once close() has begun, nothing more lands, whatever the order
        # the two threads get there in (a lock alone would let a late pull write after close()).
        self._lock = threading.Lock()
        self._closed = threading.Event()

    def _get(self, rel: str) -> Path:
        from multivac_rsi.trace_retention import _resolve
        ref = self.compute.get(self.lease, str(PurePosixPath(self.workdir) / STREAM_DIR_REL / rel))
        return _resolve(self.compute, ref, self.resolver)

    @contextlib.contextmanager
    def _pull_file(self, rel: str):
        from multivac_rsi.trace_retention import _ephemeral_pull, _supports_ephemeral
        if getattr(self._get, "__func__", None) is not LivePull._get or not _supports_ephemeral(self.compute):
            yield self._get(rel)
            return
        with _ephemeral_pull(
            self.compute,
            self.lease,
            str(PurePosixPath(self.workdir) / STREAM_DIR_REL / rel),
            self.resolver,
        ) as path:
            yield path

    def pull(self) -> int | None:
        """Pull what is new: the number of chunks taken, or None when there is no stream to take from.

        Never raises. A pull that cannot reach the worker takes nothing and is tried again next time; a
        chunk that fails a check or passes a limit stops this session's live view for good.

        The number is not "how many chunks landed": a pull that stops the view returns 0 even when chunks
        before the one that stopped it were laid out (the manifest it then writes counts them), and so does a
        pull cut short by the session's end. What landed is in :attr:`chunks` and the manifest.
        """
        if self._closed.is_set():
            return 0
        with self._lock:
            if self.stopped or self._closed.is_set():
                return 0
            started = time.monotonic()
            cm = self._pull_file(RECEIPT_NAME)
            try:
                receipt_path = cm.__enter__()
            except Exception:  # noqa: BLE001 - no receipt (an older worker, or none written yet) is no stream
                return None
            try:
                return self._take(receipt_path, started)
            except _Stop as stop:
                self.stopped = stop.reason
                self._timed(started)
                if not self._closed.is_set():
                    self._write_manifest()
                return 0
            except Exception:  # noqa: BLE001 - an unreachable worker this time; the next pull tries again
                self._timed(started)
                return 0
            finally:
                cm.__exit__(None, None, None)

    def close(self) -> None:
        """The session's end: write the manifest once more, so the times of the last pulls (which took no
        chunk, and so wrote nothing) are in it, and let nothing land after it. Waits at most
        :data:`CLOSE_WAIT_S` for a pull still running, and writes nothing past that. Nothing for a session
        whose pulls never laid anything out. Never raises."""
        self._closed.set()
        if not self._lock.acquire(timeout=CLOSE_WAIT_S):
            return
        try:
            if self._laid_out:
                self._write_manifest()
        except Exception:  # noqa: BLE001 - a live view that cannot be written is only a live view
            pass
        finally:
            self._lock.release()

    def _timed(self, started: float) -> None:
        self.pulls += 1
        self._pull_s.append(max(0.0, time.monotonic() - started))

    def timing(self) -> dict:
        """``pulls`` and the median, p90 and largest of the kept pull times (seconds).

        No time kept: all three None (not measured). One: all three are that one. Two: the median is their
        mean, p90 and the largest are the larger. p90 is by nearest rank: of n kept times, smallest first,
        the one at rank ceil(0.9 n)."""
        kept = sorted(self._pull_s)
        if not kept:
            return {"pulls": self.pulls, "pull_s_median": None, "pull_s_p90": None, "pull_s_max": None}
        middle = len(kept) // 2
        median = kept[middle] if len(kept) % 2 else (kept[middle - 1] + kept[middle]) / 2
        p90 = kept[max(0, -(-len(kept) * 9 // 10) - 1)]  # nearest rank
        return {"pulls": self.pulls, "pull_s_median": round(median, 4), "pull_s_p90": round(p90, 4),
                "pull_s_max": round(kept[-1], 4)}

    def _take(self, receipt_path: Path, started: float) -> int:
        _regular(receipt_path, RECEIPT_LIMIT)
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except ValueError:
            raise _Stop(VERIFICATION)
        # Compared as it is, not through legacy_identifiers.current: a receipt is a live exchange within one
        # session, never kept (tests/test_legacy_identifiers.py LIVE says why).
        if (not isinstance(receipt, dict) or receipt.get("schema_version") != STREAM_SCHEMA
                or receipt.get("session_id") != self.session_id or receipt.get("ok") is not True
                or (receipt.get("engine") not in (None, self.engine))):
            # A receipt for another session, or of a shape this Host does not read: nothing to take.
            self._timed(started)
            return 0
        entries = receipt.get("chunks")
        if not isinstance(entries, list):
            raise _Stop(VERIFICATION)
        seqs = [entry.get("seq") if isinstance(entry, dict) else None for entry in entries]
        if any(type(seq) is not int or seq < 1 for seq in seqs) or any(b <= a for a, b in zip(seqs, seqs[1:])):
            raise _Stop(VERIFICATION)
        new = [entry for entry in entries if entry["seq"] > self.last_seq]
        if new and self.last_seq and new[0]["seq"] != self.last_seq + 1:
            raise _Stop(BEHIND)
        self.sanitized = bool(receipt.get("sanitized"))
        taken, pulled_bytes = 0, 0
        for entry in new[:PULL_CHUNKS]:
            if self._closed.is_set():
                break  # the session ended while this pull ran: nothing more lands
            if self.chunks >= SESSION_CHUNKS:
                raise _Stop(LIMIT)
            declared = entry.get("bytes")
            left = PULL_BYTES - pulled_bytes
            if type(declared) is not int or declared < 0:
                raise _Stop(VERIFICATION)
            if declared > left:
                if taken:
                    break  # the rest of this pull's budget is too small for it: the next pull takes it
                raise _Stop(LIMIT)  # bigger than a whole pull's budget: no pull could ever take it
            # The declared size only decides whether to start a chunk; the receipt is the Agent's to write, so
            # what a chunk may decompress to is bounded by what this pull and this session have left.
            payload = self._chunk(entry, min(left, SESSION_BYTES - self.bytes))
            if self._closed.is_set():
                break  # the session ended while this chunk was in transit
            self._apply(entry, payload)
            taken += 1
            pulled_bytes += len(payload)
            self.bytes += len(payload)
            self.chunks += 1
            self.last_seq = entry["seq"]
            if pulled_bytes >= PULL_BYTES:
                break
        # Timed before the manifest is written, so the manifest carries this pull: the path measured ends
        # with the last chunk verified and written.
        self._timed(started)
        if taken and not self._closed.is_set():
            self._write_manifest()
        return taken

    def _chunk(self, entry: dict, limit: int) -> bytes:
        declared = entry.get("sha256")
        if not isinstance(declared, str) or len(declared) != 64:
            raise _Stop(VERIFICATION)
        with self._pull_file(chunk_name(entry["seq"])) as path:
            _regular(path, CHUNK_FILE_LIMIT)
            packed = path.read_bytes()
        if hashlib.sha256(packed).hexdigest() != declared:
            raise _Stop(VERIFICATION)
        if limit <= 0:
            raise _Stop(LIMIT)
        payload = _inflate(packed, limit)
        try:
            text = payload.decode("utf-8")
            rows = [json.loads(line) for line in payload.split(b"\n") if line.strip()]
        except ValueError:
            raise _Stop(VERIFICATION)
        if any(not isinstance(row, dict) for row in rows):
            raise _Stop(VERIFICATION)
        values = (text, *_text_values(rows))
        if any(secret and secret in value for secret in self.secrets for value in values):
            raise _Stop(VERIFICATION)
        entry["_rows"] = len(rows)
        return payload

    def _apply(self, entry: dict, payload: bytes) -> None:
        label = entry.get("source")
        kind = entry.get("kind")
        if not isinstance(label, str) or label == MANIFEST or not isinstance(kind, str):
            raise _Stop(VERIFICATION)
        try:
            relative = _relative(label)
        except Exception:  # noqa: BLE001
            raise _Stop(VERIFICATION)
        self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        target = self.folder.joinpath(*relative.parts)
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        held = self.files.get(label)
        reset = entry.get("reset") is True
        if held is None and not reset:
            # The first chunk of a source a worker sends is a reset. Without it this view would start
            # in the middle of the source: chunks before it were deleted before they were pulled.
            raise _Stop(BEHIND)
        with target.open("wb" if reset else "ab") as stream:
            os.chmod(target, 0o600)
            stream.write(payload)
        rows = int(entry.pop("_rows", 0))
        self.files[label] = {"path": label, "kind": kind,
                             "rows": rows + (0 if reset else held["rows"]),
                             "bytes": len(payload) + (0 if reset else held["bytes"])}

    def _write_manifest(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        manifest = {"schema_version": TRACE_SCHEMA, "engine": self.engine, "session_id": self.session_id,
                    "sanitized": bool(self.sanitized), "files": list(self.files.values()),
                    "live": {"last_seq": self.last_seq, "chunks": self.chunks, "bytes": self.bytes,
                             "stopped": self.stopped, "pulled_at": time.time(), **self.timing()}}
        path = self.folder / MANIFEST
        temporary = path.with_name(path.name + ".partial")
        with temporary.open("w", encoding="utf-8") as stream:
            os.chmod(temporary, 0o600)
            json.dump(manifest, stream, ensure_ascii=False)
            stream.write("\n")
        os.replace(temporary, path)
        self._laid_out = True


def live_record(native_trace: Path) -> dict | None:
    """The ``live`` record of a session's pulled live view, or None when nothing was pulled."""
    try:
        manifest = json.loads((Path(native_trace) / LIVE_DIR / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    live = manifest.get("live") if isinstance(manifest, dict) else None
    return dict(live) if isinstance(live, dict) else None


__all__ = ["BEHIND", "CLOSE_WAIT_S", "LIMIT", "LIVE_DIR", "LivePull", "MANIFEST", "PULL_BYTES", "PULL_CHUNKS", "PULL_SAMPLES",
           "SESSION_BYTES",
           "SESSION_CHUNKS", "VERIFICATION", "live_record"]
