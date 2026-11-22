"""A run's activity for a page that stays open: every row once, then only what changed.

:func:`multivac_rsi.activity.read_run` numbers its rows afresh on every read (``seq``), and a row can arrive in
the middle -- a trace snapshot brings calls older than the last gate operation -- or change in place: a
tool call read from a snapshot while it ran is ``open``, and the same call read from the next snapshot or
the final archive has ended. So a page cannot ask for "the rows after ``seq`` N".

A :class:`Feed` gives each row an id that does not move (:func:`row_id`), re-reads the whole run with
``read_run`` whenever one of its source files changed (:func:`signature`), and answers "what changed since
generation G" by comparing ids. No second reader: what a page holds is always what one ``read_run`` of the
same files returns -- the same redaction, the same cuts, the same inference.

The answer (:data:`SCHEMA`) to :meth:`Feed.answer`::

    {"schema", "run", "gen", "full", "rows_upsert": [{"id", "row"}], "removed": [id], "order": [id] (sometimes),
     "inferred": {id: call}, "inferred_section": {...}, "summary": {...}, "read_at", "trace_updated_at"}

How a page applies it, in this order:

1. ``full`` is true: forget everything held; ``rows_upsert`` is every row, in order.
2. Drop every id in ``removed``.
3. For each entry of ``rows_upsert``: an id already held is replaced where it stands (a call that ended
   is the same row, changed -- never one row more); a new id goes after the rows held, in the order sent.
   Its inferred call is ``inferred[id]``, and an upserted id absent from ``inferred`` has none.
   When a session's final archive replaces its snapshot, every row of that session is upserted once:
   each row's ``source`` names the archive it was read from, and that name changed. Same ids, same count.
4. When ``order`` is present, put the rows in that order. It is sent only when step 3 alone would leave
   them out of order (a row arrived in the middle); the server's order is the one ``read_run`` gave, which a
   page cannot rebuild itself (a row with no time of its own takes the time of the row before it).

A row in a feed is the ``read_run`` row with two changes, both made here and nowhere else: ``seq`` is
dropped (it is the row's number in one read only, and the id replaces it), and what a tool gave back or
what the Agent thought is folded to its size, as ``python -m multivac_rsi.activity`` prints it
(:func:`multivac_rsi.activity.__main__.folded`). The inferred calls are the ones ``read_run`` gave, each with its
``seq`` replaced by the id of its row; the section's other fields are sent as they are.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path

from multivac_rsi.activity import (AGENT_TEXT, ARCHIVES, GATE, GENERATION_TRACE_DIRS, LIVE_DIR, LIVE_MANIFEST,
                                   PLATFORM_CMD, TOOL, TRACE_DIRS, instant, read_run)
from multivac_rsi import event_outcome
from multivac_rsi.activity.__main__ import folded
from multivac_rsi.activity.inferred import UNKNOWN
from multivac_rsi.activity.native import TEXT

SCHEMA = "multivac_rsi.activity.feed.v1"
#: The run's own files a read takes rows from, besides the trace archives.
JOURNALS = ("gate_audit.jsonl", "ledger.jsonl", "monitor_trajectory.jsonl", "loop/steps.jsonl")
#: How many generations a feed remembers; a page further behind is sent everything (``full``).
KEEP = 20
#: What :meth:`Feed.last` says is cut to this many characters.
LAST_LIMIT = 160
#: A feed nobody asked for in this many seconds is dropped from :class:`Feeds`.
IDLE_S = 600.0


# ------------------------------------------------------------------ ids
def place(source: dict) -> str:
    """Where a row was read from. A trace archive counts as its folder, so a snapshot and the final archive
    of one session are one place, and a row read from both is one row."""
    name = str(source.get("file") or "")
    for archive in (*ARCHIVES, LIVE_DIR):
        if name == archive or name.endswith("/" + archive):
            return name[: -len(archive)] + "#trace"
    return name


def stable_key(row: dict) -> tuple:
    """``(place, member, line, kind, name, call_id)``: measured unique over every run recorded on the host
    (2026-11-21, 204,675 rows, 0 shared; notes/ui-ring-measure/RESULT.md)."""
    source = row.get("source") or {}
    return (place(source), str(source.get("member") or ""), source.get("line"), row.get("kind"),
            row.get("name"), source.get("call_id"))


def row_id(row: dict) -> str:
    """A row's id: the first 16 hex digits of the sha1 of its :func:`stable_key`."""
    return hashlib.sha1(json.dumps(stable_key(row), ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


# ------------------------------------------------------------ signature
def source_files(run: Path) -> list[Path]:
    """Every file a read of ``run`` could take rows from, whether or not it exists yet."""
    run = Path(run)
    folders = [run / name for name in TRACE_DIRS] + sorted(run.glob(GENERATION_TRACE_DIRS))
    # A live view's manifest is replaced last on every pull (multivac_rsi.live_pull), so it changes whenever
    # anything in the view does.
    return ([folder / name for folder in folders for name in ARCHIVES]
            + [folder / LIVE_DIR / LIVE_MANIFEST for folder in folders] + [run / name for name in JOURNALS])


def signature(run: Path) -> tuple:
    """Size and modification time of every file in :func:`source_files` that exists: a read is due when
    this changes, and only then."""
    found = []
    for path in source_files(run):
        try:
            stat = path.stat()
        except OSError:
            continue
        found.append((path.relative_to(run).as_posix(), stat.st_size, stat.st_mtime_ns))
    return tuple(found)


def _trace_updated(run: Path, files: tuple) -> str | None:
    archives = [mtime for rel, _size, mtime in files
                if rel.rsplit("/", 1)[-1] in ARCHIVES or rel.endswith("/" + LIVE_DIR + "/" + LIVE_MANIFEST)]
    return instant(max(archives) / 1e9) if archives else None


# ---------------------------------------------------------------- words
#: A sentence ends at ``.``, ``!`` or ``?`` followed by a space or the end, or at a full-width stop.
_SENTENCE = re.compile(r"(.+?(?:[.!?](?=\s|$)|[。！？]))", re.S)


def first_sentence(text: str) -> str:
    """The first sentence of ``text``, or its first line when no sentence ends in it."""
    text = (text or "").strip()
    found = _SENTENCE.match(text)
    sentence = found.group(1) if found and "\n" not in found.group(1) else text.split("\n", 1)[0]
    return " ".join(sentence.split())


def _cut(text: str, limit: int = LAST_LIMIT) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def said(row: dict) -> str | None:
    """One line saying what a row did, from the row's own (already redacted) fields only, or None for a
    row that is not something done or said: a model turn, a loop step, a thought."""
    kind = row.get("kind")
    if kind == TOOL:
        return _cut(" ".join(part for part in (row.get("name"), row.get("target")) if part))
    if kind == AGENT_TEXT and row.get("name") == TEXT:
        text = (row.get("output") or {}).get("text")
        return _cut(first_sentence(text)) if text else None
    if kind == GATE:
        # What came of it, in the one word both views use (multivac_rsi.event_outcome.WORDS); "done" goes unsaid.
        ended = row.get("outcome_word") if row.get("outcome_word") != event_outcome.WORDS[event_outcome.OK] else None
        return _cut(" ".join(part for part in ("gate", row.get("name"), row.get("target"),
                                                "· " + ended if ended else None) if part))
    if kind == PLATFORM_CMD:
        return _cut(" ".join(part for part in ("platform ran", row.get("target")) if part))
    return None


# ----------------------------------------------------------------- feed
def _digest(row: dict, call: dict | None) -> str:
    return hashlib.sha1(json.dumps([row, call], sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


class Feed:
    """One run's rows, kept by id across reads. :meth:`refresh` reads; :meth:`answer` never does."""

    def __init__(self, run: Path, *, layer: int | None = None, secrets=None, site=None, reader=read_run,
                 keep: int = KEEP) -> None:
        self.run, self.layer, self.secrets, self.site = Path(run), layer, secrets, site
        self.reader, self.keep = reader, keep
        self._lock = threading.Lock()
        self.gen = 0
        self._signature: tuple | None = None
        self._rows: dict[str, dict] = {}
        self._calls: dict[str, dict] = {}
        self._order: list[str] = []
        self._section: dict | None = None
        self._summary: dict | None = None
        self._read_at: str | None = None
        self._trace_updated_at: str | None = None
        self._error: str | None = None
        #: gen -> {id: digest} as it stood at that generation.
        self._gens: OrderedDict[int, dict[str, str]] = OrderedDict()
        self._orders: dict[int, list[str]] = {}

    # -------------------------------------------------------- reading
    def refresh(self) -> bool:
        """Read the run again if one of its files changed. True when that made a new generation."""
        files = signature(self.run)
        if files == self._signature:
            return False
        try:
            answer = self.reader(self.run, layer=self.layer, secrets=self.secrets, site=self.site)
        except Exception as error:  # noqa: BLE001 - a page says the read failed and keeps what it had
            with self._lock:
                self._error = "reading the run raised " + type(error).__name__
            return False
        rows: dict[str, dict] = {}
        order: list[str] = []
        by_seq: dict[int, str] = {}
        for row in answer["rows"]:
            ident = row_id(row)
            by_seq[row["seq"]] = ident
            kept = folded({name: value for name, value in row.items() if name != "seq"},
                          show_output=False, show_thinking=False)
            if ident in rows:
                # Measured never to happen; if it does, the later row gets an id of its own rather than
                # silently replacing the earlier one.
                ident = row_id({**row, "source": {**row["source"], "repeat": len(order)}})
                by_seq[row["seq"]] = ident
            rows[ident] = kept
            order.append(ident)
        section = answer.get("inferred")
        calls: dict[str, dict] = {}
        if section is not None:
            for call in section["calls"]:
                ident = by_seq.get(call["seq"])
                if ident is not None:
                    calls[ident] = {name: value for name, value in call.items() if name != "seq"}
            section = {name: value for name, value in section.items() if name != "calls"}
        digests = {ident: _digest(rows[ident], calls.get(ident)) for ident in order}
        with self._lock:
            if self._gens and digests == self._gens[self.gen] and order == self._orders[self.gen]:
                self._signature, self._error = files, None
                self._section, self._summary = section, answer["summary"]
                return False
            self.gen += 1
            self._signature, self._error = files, None
            self._rows, self._calls, self._order = rows, calls, order
            self._section, self._summary = section, answer["summary"]
            self._read_at = instant(time.time())
            self._trace_updated_at = _trace_updated(self.run, files)
            self._gens[self.gen] = digests
            self._orders[self.gen] = order
            while len(self._gens) > self.keep:
                old, _ = self._gens.popitem(last=False)
                self._orders.pop(old, None)
        return True

    # -------------------------------------------------------- answering
    def answer(self, since: int = 0) -> dict:
        """What changed after generation ``since`` (0: everything). Reads nothing."""
        with self._lock:
            head = {"schema": SCHEMA, "run": self.run.name, "gen": self.gen, "read_at": self._read_at,
                    "trace_updated_at": self._trace_updated_at, "error": self._error,
                    "inferred_section": self._section, "summary": self._summary}
            if self.gen == 0:
                return {**head, "pending": True, "full": True, "rows_upsert": [], "removed": [], "inferred": {}}
            then = self._gens.get(since) if since else None
            if then is None:
                changed = list(self._order)
                return {**head, "pending": False, "full": True,
                        "rows_upsert": [{"id": ident, "row": self._rows[ident]} for ident in changed],
                        "removed": [], "inferred": {ident: self._calls[ident] for ident in changed
                                                    if ident in self._calls}}
            now = self._gens[self.gen]
            removed = [ident for ident in self._orders[since] if ident not in now]
            changed = [ident for ident in self._order if then.get(ident) != now[ident]]
            out = {**head, "pending": False, "full": False,
                   "rows_upsert": [{"id": ident, "row": self._rows[ident]} for ident in changed],
                   "removed": removed,
                   "inferred": {ident: self._calls[ident] for ident in changed if ident in self._calls}}
            gone = set(removed)
            applied = [ident for ident in self._orders[since] if ident not in gone]
            applied += [ident for ident in changed if ident not in then]
            if applied != self._order:
                out["order"] = list(self._order)
            return out

    # ------------------------------------------------- what a card shows
    def live_stopped(self) -> str | None:
        """``live stream stopped (...)`` when a session's live view stopped (activity.live_stopped_text)."""
        from multivac_rsi.activity import live_stopped_text
        with self._lock:
            return live_stopped_text(self._summary)

    def session_ended(self) -> str | None:
        """What the run's session ends say about turns that did not finish (activity.session_end_text), or
        None: ``1 turn cut at the session time limit``."""
        from multivac_rsi.activity import session_end_text
        with self._lock:
            return session_end_text(self._summary)

    def last(self) -> dict | None:
        """``{"text", "at"}``: the latest row that is something done or said (:func:`said`), or None."""
        with self._lock:
            for ident in reversed(self._order):
                row = self._rows[ident]
                text = said(row)
                if text:
                    return {"text": text, "at": row.get("ended_at") or row.get("started_at")}
        return None

    def recent(self, count: int) -> list:
        """The latest ``count`` rows that say something (:func:`said`), oldest first, each as
        ``{"text", "at", "block", "how_known"}``: the place the platform recorded or matched by time, else the
        block a rule inferred from the tool call (``inferred``), else ``unknown``. For the terminal's run screen.
        """
        out = []
        with self._lock:
            for ident in reversed(self._order):
                if len(out) >= count:
                    break
                row = self._rows[ident]
                text = said(row)
                if not text:
                    continue
                where, call = row.get("where") or {}, self._calls.get(ident) or {}
                if where.get("position") and where.get("how_known") not in (None, UNKNOWN):
                    block, known = where["position"], where["how_known"]
                elif call.get("block") not in (None, UNKNOWN):
                    block, known = call["block"], "inferred"
                else:
                    block, known = "", UNKNOWN
                out.append({"text": text, "at": row.get("ended_at") or row.get("started_at"),
                             "block": block, "how_known": known})
        return out[::-1]

    def last_inferred(self) -> dict | None:
        """``{"block", "how_known": "inferred", "at"}`` of the latest tool call a rule placed, or None.

        For a ring on a run with no configured loop: the place is inferred, and says so."""
        with self._lock:
            for ident in reversed(self._order):
                call = self._calls.get(ident)
                if call and call.get("block") not in (None, UNKNOWN):
                    row = self._rows[ident]
                    return {"block": call["block"], "how_known": "inferred",
                            "at": row.get("ended_at") or row.get("started_at")}
        return None

    def last_place(self) -> dict | None:
        """``{"block", "how_known", "at"}`` of the latest row with a place that is not recorded: a gate
        operation placed by definition (``defined``) or a tool call a rule placed (``inferred``), or None.

        For a ring on a run with no configured loop; each place says how it is known."""
        with self._lock:
            for ident in reversed(self._order):
                row, call = self._rows[ident], self._calls.get(ident)
                at = row.get("ended_at") or row.get("started_at")
                where = row.get("where") or {}
                if where.get("how_known") == "defined" and where.get("position"):
                    return {"block": where["position"], "how_known": "defined", "at": at}
                if call and call.get("block") not in (None, UNKNOWN):
                    return {"block": call["block"], "how_known": "inferred", "at": at}
        return None


class Feeds:
    """The feeds of the runs pages are looking at, read by one background thread.

    A request takes a feed with :meth:`feed` and answers from it; it never reads a file. A feed nobody
    has taken for :data:`IDLE_S` seconds is dropped, so a run that ended and is no longer open anywhere
    stops being read.
    """

    def __init__(self, *, secrets=None, site=None, reader=read_run, idle_s: float = IDLE_S, clock=time.monotonic):
        self.secrets, self.site, self.reader, self.idle_s, self.clock = secrets, site, reader, idle_s, clock
        self._lock = threading.Lock()
        self._feeds: dict[Path, Feed] = {}
        self._used: dict[Path, float] = {}
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def feed(self, run: Path, *, layer: int | None = None) -> Feed:
        run = Path(run)
        with self._lock:
            found = self._feeds.get(run)
            if found is None:
                found = self._feeds[run] = Feed(run, layer=layer, secrets=self.secrets, site=self.site,
                                                reader=self.reader)
                self._wake.set()
            self._used[run] = self.clock()
            return found

    def held(self) -> list[Path]:
        with self._lock:
            return sorted(self._feeds)

    def refresh_once(self) -> int:
        """Drop idle feeds, then refresh the rest. Returns how many made a new generation."""
        now = self.clock()
        with self._lock:
            for run in [run for run, used in self._used.items() if now - used > self.idle_s]:
                self._feeds.pop(run, None)
                self._used.pop(run, None)
            feeds = list(self._feeds.values())
        return sum(feed.refresh() for feed in feeds)

    def start(self, interval: float = 2.0) -> threading.Thread:
        if self._thread is None or not self._thread.is_alive():
            def loop() -> None:
                while not self._stop.is_set():
                    try:
                        self.refresh_once()
                    except Exception:  # noqa: BLE001 - the thread outlives one bad pass
                        pass
                    self._wake.wait(interval)
                    self._wake.clear()

            self._thread = threading.Thread(target=loop, name="activity-feeds", daemon=True)
            self._thread.start()
        return self._thread

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
