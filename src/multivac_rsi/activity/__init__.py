"""What a run did, as one timeline: every tool call, every Gate operation, every command, every step.

A run's consoles could show that the Agent "called a tool" and not which tool,
with what, for how long, or at which point of the loop. None of that was
missing from the run directory. It sat in four places that nothing read
together:

* the engine's own session trace -- the tools the Agent itself used, what
  they gave back, and what the Agent said -- archived per session and read by
  :mod:`multivac_rsi.activity.native`;
* ``gate_audit.jsonl`` -- what the Agent asked the platform to do;
* ``ledger.jsonl`` -- the commands the platform ran on a lease;
* ``monitor_trajectory.jsonl`` and ``loop/steps.jsonl`` -- which step of the
  loop was running.

:func:`read_run` reads the four and returns them as rows of one format,
:data:`SCHEMA`, ordered by when they happened. It reads only what a finished
or running run has already written, starts nothing and writes nothing.

Three things a row never does:

* **Show a credential.** Command lines and arguments are shown as recorded --
  that is the point -- after :func:`multivac_rsi.redaction.shown` has
  removed secrets by value and by name.
* **Invent where it happened.** ``where.how_known`` says whether a row's place
  in the loop was ``recorded`` by the platform, matched by ``time_window``
  against a recorded step, ``defined`` (a gate operation, whose block follows
  from what the operation is: :mod:`multivac_rsi.activity.gate_places`), or is
  ``unknown``. A view may draw a matched place; it must be able to draw it
  differently from a recorded one.
* **Hide what it could not read.** A trace whose engine has no reader, a
  manifest of a format this was not written for, a line that is not JSON, a
  record kind a reader has never seen: each is counted in the summary with its
  file, so an empty timeline is never the only sign that something was skipped.
"""
from __future__ import annotations

import json
import re
import tarfile
from collections import Counter
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from multivac_rsi import event_outcome
from multivac_rsi.activity import block_inputs, gate_places, inferred, native
from multivac_rsi.redaction import (ADDRESS_CLASS, KEY_BLOCK_CLASS, TOKEN_SHAPE_CLASS, SiteAddresses, machine_site_addresses,
                               shown, shown_arguments)

#: The format of one row. A new identifier, so it carries the product's new
#: package name from the start rather than being renamed with everything else.
SCHEMA = "multivac_rsi.activity.v1"

#: What a row is.
TOOL = "tool"                  # a tool the Agent itself used (the engine's trace)
GATE = "gate"                  # an operation the Agent asked the platform for
PLATFORM_CMD = "platform_cmd"  # a command the platform ran on a lease
MODEL_TURN = "model_turn"      # one reply of the model
LOOP_STEP = "loop_step"        # one step of the configured loop
AGENT_TEXT = "agent_text"      # something the Agent wrote: its reply text, or its reasoning in words
KINDS = (TOOL, GATE, PLATFORM_CMD, MODEL_TURN, LOOP_STEP, AGENT_TEXT)

#: How a row's place in the loop is known.
RECORDED, TIME_WINDOW, DEFINED, UNKNOWN = "recorded", "time_window", "defined", "unknown"

#: How a row ended. ``open`` has not ended in what was read; ``orphan`` is a
#: tool result nobody is recorded as having asked for.
OK, FAILED, DENIED, OPEN, ORPHAN = "ok", "failed", "denied", native.OPEN, native.ORPHAN

#: Where a run keeps a session's archived trace, relative to the run directory.
#: ``generations/*`` is globbed; a child run is a run directory of its own.
TRACE_DIRS = ("agent_process/native_trace", "evidence/native_trace")
GENERATION_TRACE_DIRS = "generations/*/agent_process/native_trace"
#: The archive of a finished session, then the one written while it ran.
ARCHIVES = ("session_evidence.tar.gz", "session_evidence_snapshot.tar.gz")
#: The trace archive's manifest format, as the part after the product's name.
#: Runs recorded before the product was renamed say ``rsiplat.`` in front of
#: it and later ones will say the new name; both are the same format, so only
#: the suffix is compared, here and nowhere else in this package.
TRACE_FORMAT = "native_trace.v1"
#: The manifest's name for a member that is the engine's own session file.
NATIVE_MEMBER = "native_jsonl"
#: A member holding the SDK's events (dsh's events file); read only from a live view.
SDK_MEMBER = "sdk_events"
#: Where a session's live view is laid out (multivac_rsi.live_pull), beside its archives, and its manifest.
LIVE_DIR, LIVE_MANIFEST = "session_evidence_live", "manifest.json"
#: ``source["via"]`` of a row read from a trace: pulled while the session ran, or from an archive.
STREAM, ARCHIVE = "stream", "archive"

#: The most of a command line, of a tool's arguments, and of an error a row keeps.
TARGET_LIMIT = 4000
INPUT_LIMIT = 4000
ERROR_LIMIT = 300
#: How much of a tool's output, or of what the Agent said, a row keeps: its
#: head and its tail (an error, a test summary, an exit status are usually at
#: the end). Text up to :data:`native.KEEP` long is redacted whole and only
#: then cut, so no cut can leave part of a secret showing; a longer one keeps
#: only its head, read through the cut-safe limit of
#: :func:`multivac_rsi.redaction.shown`, and says its end is not shown.
OUTPUT_HEAD = 3000
OUTPUT_TAIL = 1000

#: Which argument of a tool call is what it was aimed at, most telling first.
TARGETS = (
    ("command", ("command", "cmd", "script")),
    ("path", ("file_path", "path", "filePath", "filename")),
    ("url", ("url",)),
    ("query", ("query", "queries", "pattern")),
    ("name", ("name",)),
    ("handle", ("job_id", "session_id")),
    ("text", ("chars", "input")),
)
#: What a model call is named: an ordinary reply, or the engine summarising
#: its own context to make room (which spends tokens like any other call).
REPLY, COMPACTION = native.REPLY, native.COMPACTION
#: Trajectory events that each record one step of the loop
#: (:data:`multivac_rsi.run_facts.STEP_EVENTS`): a declared operation announces its
#: start, the harness's own evaluation is written when it ends.
STEP_STARTED, FRAMEWORK_EVALUATION = "loop_step_started", "loop_framework_evaluation"
#: The trajectory row a session ends with (agent_process), and the turn counters it carries from the runner
#: (``harness_events_rewrites``, runner.dsh_live_events). A counter a row does not carry was not counted by
#: the runner that wrote it -- a report from before it existed -- and stays absent here: never read as 0.
SESSION_END = "agent_session_end"
TURN_COUNTS = ("turns_rewritten", "turns_abandoned", "turns_at_deadline", "callback_errors")
#: What the step the harness itself performs is called (as the consoles do).
FRAMEWORK_STEP = "(harness evaluates)"
#: Rows that begin at the same instant keep this order: the step, then the
#: reply, then what the reply asked for.
_RANK = {LOOP_STEP: 0, MODEL_TURN: 1, AGENT_TEXT: 2, GATE: 3, TOOL: 4, PLATFORM_CMD: 5}


def same_format(recorded, suffix: str) -> bool:
    """Whether a recorded format name is ``<product>.<suffix>``, whatever the product was called."""
    name = str(recorded or "")
    return name == suffix or name.endswith("." + suffix)


def instant(seconds) -> str | None:
    """An epoch time as ``2026-11-15T10:33:55.100Z``, or None."""
    if not isinstance(seconds, (int, float)) or isinstance(seconds, bool):
        return None
    moment = datetime.fromtimestamp(seconds, tz=timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.") + "%03dZ" % (moment.microsecond // 1000)


def _cut(text: str, limit: int, whole: int | None = None) -> str:
    """``text`` at most ``limit`` long, saying how much of the ``whole`` is not shown."""
    whole = len(text) if whole is None else whole
    return text if whole <= limit and len(text) <= limit else text[:limit] + "… (+%d chars)" % (whole - limit)


def _json(value) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return str(value)


def aim(arguments) -> tuple[str | None, str | None, dict | None]:
    """A tool call's ``(target, target_kind, more)`` from its recorded arguments.

    ``target`` is the one argument that says what the call was aimed at -- the
    command, the path, the query -- and ``more`` is all of the arguments, given
    only when they say more than the target does. Nothing is redacted here.
    """
    if arguments is None:
        return None, None, None
    if isinstance(arguments, str):
        return arguments, "text", None
    if not isinstance(arguments, dict):
        return _json(arguments), "arguments", None
    for target_kind, names in TARGETS:
        for name in names:
            value = arguments.get(name)
            if isinstance(value, list) and value and all(isinstance(item, str) for item in value):
                value = ", ".join(value)
            if isinstance(value, str) and value:
                return value, target_kind, (arguments if len(arguments) > 1 else None)
    return (_json(arguments), "arguments", None) if arguments else (None, None, None)


class _Reading:
    """One :func:`read_run`: the rows so far and everything it has to say about them."""

    def __init__(self, run: Path, layer, secrets, site, infer: bool = False) -> None:
        self.run, self.layer, self.infer = run, layer, infer
        #: ``seq`` -> what the block rules read of that tool call, when it is not the row's own fields.
        self.for_rules: dict[int, dict] = {}
        if secrets is None:
            from multivac_rsi import failure_text
            secrets = failure_text.secret_values()
        self.secrets = set(secrets)
        self.site: SiteAddresses = machine_site_addresses() if site is None else site
        self.rows: list[dict] = []
        #: What redaction removed, per kind of row: ``("value",)``, ``(class, NAME)`` or
        #: ``(ADDRESS_CLASS, what it is shown as)`` -> count.
        self.masked: dict[str, Counter] = {}
        self.unread: list[dict] = []
        self.traces: list[dict] = []
        self.session_ends: list[dict] = []
        self._order = 0

    def text(self, value, limit: int, kind: str, tally: Counter | None = None) -> str | None:
        if value is None or value == "":
            return None
        tally = self.masked.setdefault(kind, Counter()) if tally is None else tally
        value = str(value)
        return _cut(shown(value, secrets=self.secrets, tally=tally, limit=limit, site=self.site), limit, len(value))

    def output(self, value, kind: str, tally: Counter | None = None, head_limit: int | None = None,
               tail_limit: int | None = None) -> dict | None:
        """``{"text", "chars", "cut"}`` for a ``(text, length)`` a reader kept, or None.

        ``chars`` is the length of what was recorded; ``cut`` whether the text
        shown is less than all of it.
        """
        if value is None:
            return None
        text, length = value
        tally = self.masked.setdefault(kind, Counter()) if tally is None else tally
        head_limit = OUTPUT_HEAD if head_limit is None else head_limit
        tail_limit = OUTPUT_TAIL if tail_limit is None else tail_limit
        if len(text) == length:
            whole = shown(text, secrets=self.secrets, tally=tally, site=self.site)
            if len(whole) <= head_limit + tail_limit:
                return {"text": whole, "chars": length, "cut": False}
            left_out = len(whole) - head_limit - tail_limit
            return {"text": whole[:head_limit] + "\n… (%d characters not shown) …\n" % left_out + whole[-tail_limit:],
                    "chars": length, "cut": True}
        head = shown(text, secrets=self.secrets, tally=tally, limit=head_limit, site=self.site)
        return {"text": head + "\n… (%d more characters; too long to show its end) …" % (length - len(head)),
                "chars": length, "cut": True}

    def arguments(self, value, kind: str, tally: Counter | None = None, limit: int | None = None) -> str | None:
        """All of a call's arguments as JSON text, redacted leaf by leaf before they are text."""
        if value is None:
            return None
        tally = self.masked.setdefault(kind, Counter()) if tally is None else tally
        limit = INPUT_LIMIT if limit is None else limit
        kept = shown_arguments(value, secrets=self.secrets, tally=tally, limit=limit, site=self.site)
        return _cut(_json(kept), limit)

    def as_measured(self, target, input, output) -> dict | None:
        """What the block rules read of one tool call, at the shape they were measured at (:mod:`.block_inputs`).

        None while the display limits are that shape: then the row's own fields are exactly that. When they
        differ, the call is redacted again at the measured limits, so a display limit raised or lowered later
        never changes an inferred answer. What redaction removes the second time is not counted again.
        """
        if (TARGET_LIMIT, INPUT_LIMIT, OUTPUT_HEAD, OUTPUT_TAIL) == (
                block_inputs.INPUT_LIMIT, block_inputs.INPUT_LIMIT, block_inputs.OUTPUT_HEAD, block_inputs.OUTPUT_TAIL):
            return None
        scratch: Counter = Counter()
        return {"target": self.text(target, block_inputs.INPUT_LIMIT, TOOL, scratch),
                "input": self.arguments(input, TOOL, scratch, block_inputs.INPUT_LIMIT),
                "output": self.output(output, TOOL, scratch, block_inputs.OUTPUT_HEAD, block_inputs.OUTPUT_TAIL)}

    def add(self, kind: str, name: str, *, at, started=None, ended=None, status=None, who=None,
            engine=None, model=None, generation=None, target=None, target_kind=None, input=None,
            exit_code=None, error=None, tokens=None, source=None, where=None, output=None, outcome=None,
            outcome_word=None) -> dict:
        duration = (round(ended - started, 3) if isinstance(started, (int, float)) and isinstance(ended, (int, float))
                    else None)
        place = {"round": None, "position": None, "step": None, "phase": None, "attempt_id": None,
                 "how_known": UNKNOWN}
        place.update(where or {})
        row = {
            "schema": SCHEMA, "seq": None, "run": self.run.name, "layer": self.layer, "generation": generation,
            "where": place, "who": who, "engine": engine, "model": model or None,
            "kind": kind, "name": str(name or ""),
            "target": self.text(target, TARGET_LIMIT, kind), "target_kind": target_kind if target else None,
            "input": self.arguments(input, kind),
            "started_at": instant(started), "ended_at": instant(ended), "duration_s": duration,
            "status": status, "exit_code": exit_code, "error": self.text(error, ERROR_LIMIT, kind),
            "outcome": outcome if outcome in event_outcome.VALUES else None, "outcome_word": outcome_word,
            "output": self.output(output, kind),
            "tokens": tokens, "source": source or {},
        }
        self._order += 1
        row["_at"], row["_order"] = at, self._order
        if kind == TOOL and self.infer:
            row["_as_measured"] = self.as_measured(target, input, output)
        self.rows.append(row)
        return row

    def skipped(self, file: str, reason: str) -> None:
        self.unread.append({"file": file, "reason": reason})


def _lines(stream, on_bad) -> Iterator[tuple[int, dict]]:
    """``(line_number, record)`` for every JSON object of a JSONL stream."""
    for number, raw in enumerate(stream, start=1):
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
        except ValueError:
            on_bad()
            continue
        if isinstance(record, dict):
            yield number, record
        else:
            on_bad()


def _file_lines(path: Path, on_bad) -> Iterator[tuple[int, dict]]:
    try:
        with path.open(encoding="utf-8", errors="replace") as stream:
            yield from _lines(stream, on_bad)
    except OSError:
        return


def trace_archives(run: Path) -> list[tuple[Path, int | None]]:
    """Every session trace archive of a run, with the generation its place names."""
    folders: list[tuple[Path, int | None]] = [(run / name, None) for name in TRACE_DIRS]
    for folder in sorted(run.glob(GENERATION_TRACE_DIRS)):
        found = re.fullmatch(r"gen(\d+)", folder.parent.parent.name)
        folders.append((folder, int(found.group(1)) if found else None))
    archives = []
    for folder, generation in folders:
        chosen = chosen_trace(folder)
        if chosen is not None:
            archives.append((chosen, generation))
    return archives


def _live_stopped(live: Path) -> bool:
    try:
        return bool((json.loads((live / LIVE_MANIFEST).read_text(encoding="utf-8")).get("live") or {}).get("stopped"))
    except (OSError, ValueError, AttributeError):
        return True


def chosen_trace(folder: Path) -> Path | None:
    """Which of a session's traces is read: the final archive; else the live view while it is pulled; else
    the newest between-turn snapshot; else a live view that stopped.

    One at a time, never two merged: each is the whole session as far as it goes. The live view is
    preferred to the snapshot while it is being pulled because it is the newer of the two, and is not
    swapped with it at every pull because the two number a dsh session's records differently (the live
    view reads the events file, the snapshot the runtime's own session file), so swapping would give every
    row a new id each time.
    """
    final, snapshot, live = folder / ARCHIVES[0], folder / ARCHIVES[1], folder / LIVE_DIR
    if final.is_file():
        return final
    pulled = (live / LIVE_MANIFEST).is_file()
    if pulled and not _live_stopped(live):
        return live
    if snapshot.is_file():
        return snapshot
    return live if pulled else None


class _LiveView:
    """A live view laid out as files (multivac_rsi.live_pull), opened the way an archive is."""

    def __init__(self, folder: Path):
        self.folder = folder

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def extractfile(self, name: str):
        path = self.folder.joinpath(*PurePosixPath(name).parts)
        if ".." in PurePosixPath(name).parts or path.is_symlink() or not path.is_file():
            raise KeyError(name)
        return path.open("rb")


def _sdk_events(records):
    """A live dsh view's events file as the session records it carries (``data`` of each ``sdk_event``).

    The SDK's events are the runtime's own session records, byte for byte: in iea37-uiverify-202611220610 all
    596 events of the events file were records of ``native/session.jsonl``, tool calls in the same order.
    """
    for line, record in records:
        if record.get("event") == "sdk_event" and isinstance(record.get("data"), dict):
            yield line, record["data"]


def _not_cut(records, cut: Counter):
    """Records other than the lines a live chunk put in place of a record too large to send."""
    for line, record in records:
        if record.get("stream_truncated") is True:
            cut["records"] += 1
            continue
        yield line, record


def _read_trace(reading: _Reading, archive: Path, generation) -> None:
    """One archived session: every native member, through its engine's reader."""
    from multivac_rsi.harness_engine import native_activity_reader

    rel = archive.relative_to(reading.run).as_posix()
    live = archive.is_dir()
    try:
        opened = _LiveView(archive) if live else tarfile.open(archive, "r:*")
    except (OSError, tarfile.TarError) as error:
        reading.skipped(rel, "the archive cannot be opened (%s)" % type(error).__name__)
        return
    with opened:
        try:
            manifest = json.load(opened.extractfile("manifest.json"))
        except (KeyError, ValueError, OSError, tarfile.TarError, AttributeError):
            reading.skipped(rel, "the archive has no readable manifest.json")
            return
        if not isinstance(manifest, dict) or not same_format(manifest.get("schema_version"), TRACE_FORMAT):
            reading.skipped(rel, "its manifest says format %r, which this reader was not written for"
                            % (manifest.get("schema_version") if isinstance(manifest, dict) else None))
            return
        engine = str(manifest.get("engine") or "")
        # Why a live view stopped being pulled (multivac_rsi.live_pull: limit, verification, behind), or None.
        stopped = ((manifest.get("live") or {}).get("stopped") or None) if live else None
        try:
            reader = native_activity_reader(engine)
        except Exception as error:  # noqa: BLE001 - a misdeclared reader is reported, not raised into a console
            reader, why = None, "engine %r names an activity reader that cannot be loaded (%s)" % (
                engine, type(error).__name__)
        else:
            why = "engine %r declares no activity reader (native_activity)" % engine
        if reader is None:
            reading.skipped(rel, why)
            return
        members = [item for item in manifest.get("files") or () if isinstance(item, dict)]
        # A live view of a dsh session has the events file only (the runtime's own file is compressed and
        # not streamed); its events are read as the session records they carry.
        native_members = [item for item in members if item.get("kind") == NATIVE_MEMBER
                          or (live and item.get("kind") == SDK_MEMBER)]
        if not native_members:
            reading.skipped(rel, "the archive holds no member of kind " + NATIVE_MEMBER)
        for item in native_members:
            member = str(item.get("path") or "")
            found = native.Trace()
            bad = Counter()
            try:
                stream = opened.extractfile(member)
                if stream is None:
                    raise KeyError(member)
            except (KeyError, OSError, tarfile.TarError) as error:
                reading.skipped(rel + "!" + member, "the member cannot be read (%s)" % type(error).__name__)
                continue
            records = _lines(stream, lambda: bad.update(["line"]))
            cut = Counter()
            if live:
                records = _not_cut(records, cut)
                if item.get("kind") == SDK_MEMBER:
                    records = _sdk_events(records)
            via = STREAM if live else ARCHIVE
            try:
                reader(records, found)
            except Exception as error:  # noqa: BLE001 - one strange trace must not take a console down
                # What the reader had found before it failed is kept and the
                # failure is reported beside it, never instead of it.
                reading.skipped(rel + "!" + member, "its reader stopped part way (%s)" % type(error).__name__)
            tools = turns = 0
            for held in found.tools():
                target, target_kind, more = aim(held.get("arguments"))
                reading.add(TOOL, held.get("name"), at=held.get("started"), started=held.get("started"),
                            ended=held.get("ended"), status=held["status"], who="agent", engine=engine,
                            model=held.get("model"), generation=generation, target=target,
                            target_kind=target_kind, input=more, exit_code=held.get("exit_code"),
                            error=held.get("error"), output=held.get("output"),
                            source={"file": rel, "member": member, "line": held.get("line"),
                                    "end_line": held.get("end_line"), "call_id": held.get("call_id"),
                                    "via": via})
                tools += 1
            for held in found.turns():
                begins = held.get("started")
                reading.add(MODEL_TURN, held.get("label") or REPLY, at=begins if begins is not None else held.get("ended"),
                            started=begins, ended=held.get("ended"), status=OK, who="model", engine=engine,
                            model=held.get("model"), generation=generation, tokens=held.get("tokens"),
                            source={"file": rel, "member": member, "line": held.get("line"),
                                    "turn_id": held.get("turn_id"), "via": via})
                turns += 1
            said = 0
            for held in found.texts():
                reading.add(AGENT_TEXT, held["kind"], at=held.get("at"), started=held.get("at"), status=OK,
                            who="agent", engine=engine, model=held.get("model"), generation=generation,
                            output=held["output"], source={"file": rel, "member": member, "line": held.get("line"),
                                                           "via": via})
                said += 1
            reading.traces.append({
                "file": rel, "member": member, "engine": engine, "generation": generation,
                "snapshot": archive.name != ARCHIVES[0], "live": live, "live_stopped": stopped,
                "too_large_for_live": cut["records"],
                "tools": tools, "model_turns": turns,
                "agent_texts": said, "thinking_withheld": found.thinking_withheld,
                "unpaired": found.unpaired(), "repeated_calls": found.repeated_calls,
                "undecodable_lines": bad["line"], "unrecognized": dict(sorted(found.unknown.items()))})


def _trace_rows(folder: Path, trace: Path, secrets) -> list[dict]:
    # Both sides through the same redaction, so a difference is one in what was recorded, not in masking.
    reading = _Reading(folder, None, secrets, None)
    _read_trace(reading, trace, None)
    return reading.rows


#: What a comparison of a live view with the final archive looks at in each row: what the block rules read
#: (the tool, its command or target, its arguments, its output) and what the Agent said.
COMPARED_FIELDS = ("kind", "name", "target", "input", "output", "status")


def _keyed(rows: list[dict]) -> dict:
    keyed, texts = {}, 0
    for row in rows:
        source = row.get("source") or {}
        if row["kind"] == TOOL and source.get("call_id"):
            keyed[(TOOL, source["call_id"])] = row
        elif row["kind"] == MODEL_TURN and source.get("turn_id"):
            keyed[(MODEL_TURN, source["turn_id"])] = row
        elif row["kind"] == AGENT_TEXT:
            texts += 1
            keyed[(AGENT_TEXT, texts)] = row
    return keyed


def session_end(counts: dict) -> dict:
    """A session's turn counters as its end reported them, plus ``said`` (:func:`turns_text`).

    Only the counters the report carries, and only whole numbers: one it does not carry is left out, so that a
    reader cannot take "not counted" for 0."""
    kept = {key: counts[key] for key in TURN_COUNTS
            if isinstance(counts.get(key), int) and not isinstance(counts.get(key), bool)}
    return {**kept, "said": turns_text(kept)}


def _turns(count: int) -> str:
    return "%d turn%s" % (count, "" if count == 1 else "s")


def turns_text(counts: dict) -> str | None:
    """What a session's end says about turns that did not finish, in words, or None when every turn did.

    ``1 turn cut at the session time limit`` -- a dsh session is usually one turn, and that is what
    ``turns_abandoned: 1`` meant in the 11-22 verification run, though the name says "given up". A report from
    before ``turns_at_deadline`` was counted says the turn did not return and that why was not recorded.
    """
    abandoned = counts.get("turns_abandoned") or 0
    if abandoned <= 0:
        return None
    deadline = counts.get("turns_at_deadline")
    if deadline is None:
        return "%s did not return (whether the session time limit stopped it was not recorded)" % _turns(abandoned)
    parts = []
    if deadline > 0:
        parts.append("%s cut at the session time limit" % _turns(deadline))
    if abandoned - deadline > 0:
        parts.append("%s ended without returning" % _turns(abandoned - deadline))
    return "; ".join(parts) or None


def session_end_text(summary: dict | None) -> str | None:
    """Every session's :func:`turns_text` in a run's summary, joined, or None when none has one."""
    said = [entry.get("said") for entry in (summary or {}).get("session_ends") or ()
            if isinstance(entry, dict) and entry.get("said")]
    return "; ".join(said) if said else None


def live_stopped_text(summary: dict | None) -> str | None:
    """``live stream stopped (limit)`` when a session's live view stopped before its turn ended, else None.

    Read from ``summary["traces"]`` (each trace's ``live_stopped``: limit, verification or behind; see
    multivac_rsi.live_pull). The session goes on and its archive still arrives; what stops is seeing it
    turn by turn, and a console showing the rows as they were would otherwise look merely quiet."""
    reasons = sorted({str(trace.get("live_stopped")) for trace in (summary or {}).get("traces") or ()
                      if isinstance(trace, dict) and trace.get("live_stopped")})
    return "live stream stopped (%s)" % ", ".join(reasons) if reasons else None


def compare_live(folder: Path, *, secrets: Iterable[str] | None = None) -> dict | None:
    """A session's live view against its final archive, once both are in ``folder`` (its ``native_trace``).

    ``{"rows_compared", "mismatched", "rows_archived", "not_streamed"}``, or None when one of the two is
    missing. Rows are matched by what names them in both -- a tool call by its call id, a model turn by its
    id, the Agent's words by their order -- not by line, because a dsh live view numbers the events file and
    the archive the runtime's own file. A call still open in the live view and ended in the archive is the
    ordinary difference and is not compared. Any other difference means the stream did not carry what the
    session recorded: nothing in the platform should cause one.

    ``mismatched`` looks one way only, from the stream: a row the stream never sent is not in it. That side
    is ``not_streamed``, the archive's rows with no row of the stream under the same name, beside
    ``rows_archived``. It is shown and never judged: a dsh archive is the runtime's own file, a superset of
    the events file the stream carries, so a gap there is the ordinary case; it is also where a stream that
    left rows out would show.

    Both names hold for tool calls and model turns, which have ids. The Agent's words have none and are
    matched by their order, so one left out midway shifts every later one: they count as ``mismatched``,
    not ``not_streamed`` -- still caught, and more strictly, but not what the names say.
    """
    folder = Path(folder)
    live, final = folder / LIVE_DIR, folder / ARCHIVES[0]
    if not (live / LIVE_MANIFEST).is_file() or not final.is_file():
        return None
    streamed, archived = _keyed(_trace_rows(folder, live, secrets)), _keyed(_trace_rows(folder, final, secrets))
    compared = mismatched = 0
    for key, row in streamed.items():
        other = archived.get(key)
        if row.get("status") == OPEN and (other is None or other.get("status") != OPEN):
            continue
        compared += 1
        if other is None or any(row.get(name) != other.get(name) for name in COMPARED_FIELDS):
            mismatched += 1
    return {"rows_compared": compared, "mismatched": mismatched, "rows_archived": len(archived),
            "not_streamed": sum(1 for key in archived if key not in streamed)}


def _epoch(value) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return native.seconds_from_iso(value)


def _read_gate(reading: _Reading) -> int:
    """``gate_audit.jsonl``: what the Agent asked the platform for, and whether it got it."""
    rel, count, bad = "gate_audit.jsonl", 0, Counter()
    for line, record in _file_lines(reading.run / rel, lambda: bad.update(["line"])):
        at = _epoch(record.get("ts"))
        about = " ".join("%s=%s" % (name, record[name]) for name in ("kind", "path", "role", "mode", "image", "id")
                         if record.get(name) not in (None, ""))
        failed = record.get("ok") is False
        op = str(record.get("op") or "")
        error = ": ".join(str(record[name]) for name in ("error_type", "error") if record.get(name)) if failed else None
        # A Host-only operation the gate refused did nothing: a refusal, shown with the gate's own words.
        status = (DENIED if gate_places.refused(op) else FAILED) if failed else OK
        where = {"attempt_id": record.get("attempt_id") or None}
        block = gate_places.block(op)
        if block is not None:
            where.update({"position": block, "how_known": DEFINED})
        reading.add(GATE, op, at=at, started=at, status=status,
                    who=str(record.get("requester") or "") or None, target=about, target_kind="details",
                    error=error, where=where, source={"file": rel, "line": line}, outcome=record.get("outcome"),
                    outcome_word=event_outcome.word(record, refused=gate_places.refused(op)))
        count += 1
    if bad["line"]:
        reading.skipped(rel, "%d lines are not JSON objects" % bad["line"])
    return count


def _read_ledger(reading: _Reading) -> int:
    """``ledger.jsonl``: each command the platform ran on a lease (``session_cmd``).

    The entry is written when the command returns, so its time is the end and
    the start is that less the recorded duration. A refused command never ran:
    its one time is when it was refused, and it has no end.
    """
    rel, count, bad = "ledger.jsonl", 0, Counter()
    for line, record in _file_lines(reading.run / rel, lambda: bad.update(["line"])):
        if record.get("kind") != "session_cmd":
            continue
        data = record.get("data") if isinstance(record.get("data"), dict) else {}
        written = _epoch(record.get("ts"))
        took = data.get("duration_s")
        took = float(took) if isinstance(took, (int, float)) and not isinstance(took, bool) else None
        code = data.get("exit") if isinstance(data.get("exit"), int) and not isinstance(data.get("exit"), bool) else None
        denied = data.get("denied") is True
        if denied:
            started, ended = written, None
        else:
            started, ended = (written - took if written is not None and took is not None else None), written
        status = DENIED if denied else None if code is None else OK if code == 0 else FAILED
        reading.add(PLATFORM_CMD, "session_cmd", at=started if started is not None else written, started=started,
                    ended=ended, status=status, who="platform", target=data.get("cmd"),
                    target_kind="command", exit_code=code, error=record.get("note") if denied else None,
                    source={"file": rel, "line": line, "lease": str(record.get("ref") or "") or None})
        count += 1
    if bad["line"]:
        reading.skipped(rel, "%d lines are not JSON objects" % bad["line"])
    return count


def place(step_id) -> dict | None:
    """The round, position, index and nesting a step id names, or None.

    A step id is ``round/N/position/index``, prefixed by the id of the step it
    ran inside when it is nested; the place is read from the last ``round``.
    """
    parts = str(step_id or "").split("/")
    marks = [index for index, part in enumerate(parts) if part == "round"]
    if not marks or len(parts) - marks[-1] < 4:
        return None
    head = marks[-1]
    try:
        return {"round": int(parts[head + 1]), "position": parts[head + 2], "index": int(parts[head + 3]),
                "nested": len(marks) - 1}
    except ValueError:
        return None


def _read_loop(reading: _Reading) -> tuple[int, list]:
    """The loop's steps: when each began (the trajectory) and how long it took (``loop/steps.jsonl``).

    Returns the number of rows and the spans other rows are matched against.
    """
    took: dict[str, list] = {}
    for _line, record in _file_lines(reading.run / "loop/steps.jsonl", lambda: None):
        seconds = record.get("seconds")
        if isinstance(seconds, (int, float)) and not isinstance(seconds, bool):
            took.setdefault(str(record.get("step") or ""), []).append(float(seconds))
    rel, count, spans, bad = "monitor_trajectory.jsonl", 0, [], Counter()
    for line, record in _file_lines(reading.run / rel, lambda: bad.update(["line"])):
        event = record.get("event")
        if event == SESSION_END and isinstance(record.get("harness_events_rewrites"), dict):
            reading.session_ends.append(session_end(record["harness_events_rewrites"]))
            continue
        if event not in (STEP_STARTED, FRAMEWORK_EVALUATION):
            continue
        step = str(record.get("step") or "")
        named = place(step)
        if named is None:
            continue
        at = _epoch(record.get("ts"))
        seconds = took[step].pop(0) if took.get(step) else None
        framework = event == FRAMEWORK_EVALUATION
        if framework:
            started, ended = (at - seconds if at is not None and seconds is not None else None), at
        else:
            started, ended = at, (at + seconds if at is not None and seconds is not None else None)
        failed = record.get("ok") is False
        status = FAILED if failed else OK if ended is not None else OPEN
        reading.add(LOOP_STEP, FRAMEWORK_STEP if framework else record.get("operation"),
                    at=started if started is not None else at, started=started, ended=ended, status=status,
                    who="framework" if framework else str(record.get("performer") or "") or None,
                    error=record.get("error") if failed else None,
                    where={"round": named["round"], "position": named["position"], "step": step,
                           "attempt_id": record.get("attempt_id") or None, "how_known": RECORDED},
                    source={"file": rel, "line": line}, outcome=record.get("outcome"),
                    outcome_word=event_outcome.word(record) if "ok" in record else None)
        if started is not None:
            spans.append({"started": started, "ended": ended, "step": step, "nested": named["nested"], **named})
        count += 1
    if bad["line"]:
        reading.skipped(rel, "%d lines are not JSON objects" % bad["line"])
    return count, spans


def _settle(reading: _Reading, spans: list) -> None:
    """Order the rows, number them, and match each against the step it fell in.

    A row with no time of its own (an engine that does not stamp a record)
    takes the time of the row before it in the same file, so it stays where it
    was written. A step that has not ended runs until the next one starts.
    """
    previous: dict = {}
    for row in reading.rows:
        key = (row["source"].get("file"), row["source"].get("member"))
        if row["_at"] is None:
            row["_at"] = previous.get(key, 0.0)
        previous[key] = row["_at"]
    reading.rows.sort(key=lambda row: (row["_at"], _RANK.get(row["kind"], 9), row["_order"]))
    spans = sorted(spans, key=lambda span: span["started"])
    starts = [span["started"] for span in spans]
    for index, span in enumerate(spans):
        if span["ended"] is None:
            later = [start for start in starts[index + 1:] if start > span["started"]]
            span["until"] = later[0] if later else float("inf")
        else:
            span["until"] = span["ended"]
    for seq, row in enumerate(reading.rows, start=1):
        row["seq"] = seq
        at = row.pop("_at")
        row.pop("_order")
        measured = row.pop("_as_measured", None)
        if measured is not None:
            reading.for_rules[seq] = measured
        if row["where"]["how_known"] == RECORDED or not spans:
            continue
        inside = [span for span in spans if span["started"] <= at <= span["until"]]
        if inside:
            # The innermost: the most deeply nested, then the latest to start.
            span = max(inside, key=lambda item: (item["nested"], item["started"]))
            row["where"].update({"round": span["round"], "position": span["position"], "step": span["step"],
                                 "how_known": TIME_WINDOW})


def read_run(run: Path, *, layer: int | None = None, secrets: Iterable[str] | None = None,
             site: SiteAddresses | None = None, infer: bool = True) -> dict:
    """Everything recorded about what ``run`` did, as rows of :data:`SCHEMA` in time order.

    ``layer`` is passed by a caller that knows it (a child run is a run
    directory of its own and does not say which layer it is). ``secrets`` are
    the values to redact by value; left out they are read from this process's
    environment. ``site`` is the site profile's addresses
    (:func:`multivac_rsi.redaction.site_addresses`); left out they are this
    machine's (:func:`multivac_rsi.redaction.machine_site_addresses`).

    The answer is ``{"schema", "run", "rows", "summary"}``. ``summary`` counts
    the rows by kind and says, for every trace read, how many calls had no
    result and which record kinds its reader did not know; ``unread`` lists
    what could not be read at all, each with its file and the reason; and
    ``masked`` counts what redaction removed -- in all and per kind of row --
    by the name of the slot it was removed from: names and counts, never a
    value. Hidden addresses are counted apart, under ``addresses``, by what
    each is now shown as (``{site:NAME}``, ``private``); private-key blocks
    under ``key_blocks``, by the label of their BEGIN line; credentials of a
    published shape under ``token_shapes``, by their kind (``github``, ``jwt``, ...); and
    ``site_addresses`` says whether this machine's site profile was read.

    With ``infer`` (the default) the answer also has ``inferred``: which of
    the three blocks each tool call was doing, by rule, beside the rows and
    never in them (:mod:`multivac_rsi.activity.inferred`); its calls point at rows
    by ``seq`` of this answer only. ``summary["inferred"]`` counts them. The
    rows are the same with and without it.
    """
    run = Path(run)
    reading = _Reading(run, layer, secrets, site, infer)
    for archive, generation in trace_archives(run):
        _read_trace(reading, archive, generation)
    gate = _read_gate(reading)
    commands = _read_ledger(reading)
    steps, spans = _read_loop(reading)
    _settle(reading, spans)
    kinds = Counter(row["kind"] for row in reading.rows)
    known = Counter(row["where"]["how_known"] for row in reading.rows)
    masked = {"by_value": 0, "by_name": {}, "addresses": {}, "key_blocks": {}, "token_shapes": {}, "by_kind": {},
              "site_addresses": reading.site.state}
    for kind, tally in sorted(reading.masked.items()):
        if not tally:
            continue
        here = masked["by_kind"].setdefault(kind, {"by_value": 0, "by_name": {}, "addresses": {}, "key_blocks": {},
                                                    "token_shapes": {}})
        for key, found in sorted(tally.items()):
            for into in (masked, here):
                if key == ("value",):
                    into["by_value"] += found
                elif key[0] == ADDRESS_CLASS:
                    into["addresses"][key[1]] = into["addresses"].get(key[1], 0) + found
                elif key[0] == KEY_BLOCK_CLASS:
                    into["key_blocks"][key[1]] = into["key_blocks"].get(key[1], 0) + found
                elif key[0] == TOKEN_SHAPE_CLASS:
                    into["token_shapes"][key[1]] = into["token_shapes"].get(key[1], 0) + found
                else:
                    names = into["by_name"].setdefault(key[0], {})
                    names[key[1]] = names.get(key[1], 0) + found
    answer = {
        "schema": SCHEMA, "run": run.name, "rows": reading.rows,
        "summary": {
            "rows": len(reading.rows), "kinds": {kind: kinds.get(kind, 0) for kind in KINDS},
            "how_known": dict(sorted(known.items())), "traces": reading.traces,
            "sources": {"gate_audit.jsonl": gate, "ledger.jsonl": commands, "monitor_trajectory.jsonl": steps},
            "unread": reading.unread, "masked": masked,
            # One entry per session that reported its turns: the counters it carried, and what they say.
            "session_ends": reading.session_ends,
        },
    }
    if infer:
        answer["inferred"] = inferred.infer(reading.rows, reading.for_rules)
        answer["summary"]["inferred"] = inferred.counts(answer["inferred"], reading.rows)
    return answer


def run_directories(root: Path) -> Iterator[Path]:
    """Every run directory under a runs root: each run, then the child runs inside it."""
    def children(run: Path) -> Iterator[Path]:
        for child in sorted((run / "children").glob("*/run")):
            if child.is_dir():
                yield child
                yield from children(child)

    for run in sorted(path for path in Path(root).iterdir() if path.is_dir()):
        yield run
        yield from children(run)


def survey(root: Path, *, secrets: Iterable[str] | None = None, site: SiteAddresses | None = None) -> dict:
    """How well every recorded run under ``root`` can be read: counts, never content.

    One :func:`read_run` per run directory, added up. The question it answers
    is the one a green test suite cannot: were the readers ever run on what
    engines really wrote here, and what did they fail to make sense of? So it
    reports, per engine, how many traces its reader read and what it left
    unpaired or unrecognised; which registered engines no recorded trace
    reached at all; and every file that could not be read, by reason.
    """
    from multivac_rsi.harness_engine import harness_engine_names, native_activity_reader

    engines: dict[str, dict] = {}
    unread: Counter = Counter()
    kinds: Counter = Counter()
    how_known: Counter = Counter()
    masked: dict[str, Counter] = {}
    runs = failed = with_rows = 0
    site = machine_site_addresses() if site is None else site
    for run in run_directories(Path(root)):
        runs += 1
        try:
            summary = read_run(run, secrets=secrets, site=site, infer=False)["summary"]
        except Exception as error:  # noqa: BLE001 - a survey reports what it could not read
            failed += 1
            unread[("(the whole run)", "reading it raised " + type(error).__name__)] += 1
            continue
        with_rows += bool(summary["rows"])
        kinds.update(summary["kinds"])
        how_known.update(summary["how_known"])
        for trace in summary["traces"]:
            seen = engines.setdefault(trace["engine"], {
                "traces": 0, "tools": 0, "model_turns": 0, "agent_texts": 0, "thinking_withheld": 0,
                "open": 0, "orphan": 0, "repeated_calls": 0,
                "undecodable_lines": 0, "snapshots": 0, "unrecognized": {}})
            seen["traces"] += 1
            seen["tools"] += trace["tools"]
            seen["model_turns"] += trace["model_turns"]
            seen["agent_texts"] += trace["agent_texts"]
            seen["thinking_withheld"] += trace["thinking_withheld"]
            seen["open"] += trace["unpaired"][OPEN]
            seen["orphan"] += trace["unpaired"][ORPHAN]
            seen["repeated_calls"] += trace["repeated_calls"]
            seen["undecodable_lines"] += trace["undecodable_lines"]
            seen["snapshots"] += bool(trace["snapshot"])
            for kind, found in trace["unrecognized"].items():
                seen["unrecognized"][kind] = seen["unrecognized"].get(kind, 0) + found
        for item in summary["unread"]:
            file = item["file"].split("!")[0].rsplit("/", 1)[-1]
            unread[(file, re.sub(r"\d+", "N", item["reason"]))] += 1
        for kind, here in summary["masked"]["by_kind"].items():
            tally = masked.setdefault(kind, Counter())
            tally["by value"] += here["by_value"]
            for group, names in here["by_name"].items():
                for name, found in names.items():
                    tally[group + " " + name] += found
            for shown_as, found in here["addresses"].items():
                tally[ADDRESS_CLASS + " " + shown_as] += found
            for label, found in here["key_blocks"].items():
                tally[KEY_BLOCK_CLASS + " " + label] += found
            for shape, found in here["token_shapes"].items():
                tally[TOKEN_SHAPE_CLASS + " " + shape] += found
    readable = sorted(name for name in harness_engine_names() if native_activity_reader(name) is not None)
    return {
        "runs": runs, "runs_with_rows": with_rows, "runs_that_could_not_be_read": failed,
        "kinds": {kind: kinds.get(kind, 0) for kind in KINDS}, "how_known": dict(sorted(how_known.items())),
        "engines": dict(sorted(engines.items())),
        "engines_with_a_reader_no_trace_reached": [name for name in readable if name not in engines],
        "unread": [{"file": file, "reason": reason, "times": times}
                   for (file, reason), times in sorted(unread.items(), key=lambda item: (-item[1], item[0]))],
        "masked": {kind: {name: found for name, found in sorted(tally.items()) if found}
                   for kind, tally in sorted(masked.items()) if any(tally.values())},
        "site_addresses": site.state,
    }
