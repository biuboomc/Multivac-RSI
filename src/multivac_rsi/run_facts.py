"""What a run says about itself: the facts a reader needs before touching it.

Only descriptive fields are read. A run config also carries the site's model
gateway and the worker's environment, and none of that is read here, so nothing
this module returns can put a credential on a terminal or into a log.

Scores are read from the whole journal, not its tail: a long run's early
attempts are at the top of the file, and a tail-only reader would quietly
undercount them. The journals are megabytes, so the cost is a cached pass that
repeats only when the file changes.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

from multivac_rsi import outcome_classes
from multivac_rsi.eval_levels import OFFICIAL_RECEIPT_ROOTS, SAME_CANDIDATE_FILE
from multivac_rsi.loop_structure import CYCLE_ORDER, FRAMEWORK_OWNED_POSITION, Position

#: Journals whose mtime says a run is still doing something.
ACTIVITY = ("ledger.jsonl", "monitor_trajectory.jsonl", "gate_audit.jsonl")
#: How much of a journal's end the recent-events pane reads.
TAIL_BYTES = 256 * 1024
#: Events that carry an attempt's own score.
RESULT_EVENTS = ("eval.last_result", "last_result", "eval.attempt_completed")
#: Metric names an attempt's score may arrive under, in order of preference.
SCORE_KEYS = ("accuracy", "score", "mean_gap", "relative_gap")

#: The one zone both consoles show every time in, and the label they print
#: beside it. The trajectory and the step chart write UTC and the ledger writes
#: epoch seconds; the list and the detail used to read the first as UTC and the
#: second as the console's local zone, so one run showed 03:07 and 11:07 for one
#: moment depending on the panel.
ZONE = "UTC"
#: What ``run_control.stop`` leaves in a run directory before it signals, so
#: the controller and both consoles can say who stopped the run and when.
STOP_REQUEST = "control/stop_request.json"
#: The stop reason an operator's stop is recorded under.
OPERATOR_STOP = "operator_stop"
#: What ``run_control.finish`` leaves in a run directory -- and in every nested
#: child run of it -- to close the research without stopping the controller. A
#: stop skips finalization entirely (``run_config``: "A stop skips finalize
#: entirely … this selects nothing"), so an operator who wants the best
#: candidate measured on the held-out split asks for this instead: no new
#: submits, the evaluation in flight still counts, the Agent may select, and the
#: fixed final protocol runs. No signal is sent.
#:
#: One-way, and that is a property of the file rather than of the code that
#: writes it: a broker reads the request again on a resume, so resuming a run
#: that was finished finds its research closed and accepts no submission. The
#: only way back is to delete these files -- one per level of a stack, which is
#: why ``run_control.finish`` returns every path it wrote.
FINISH_REQUEST = "control/finish_request.json"
#: The ending of a session the operator closed research on and that selected
#: nothing: finalization hands over the gate's best scored attempt under this
#: trigger, the same path the session clock and the loop deadline use.
OPERATOR_FINISH = "operator_finish"
#: The stop reason of a controller that was signalled with no console recording
#: who did it (:func:`verdict` names it from the failure record).
CONTROLLER_SIGNAL = "controller_signal"
#: Stops that mean someone ended the run from outside, as opposed to the run
#: reaching an ending of its own.
STOPPED_FROM_OUTSIDE = (OPERATOR_STOP, CONTROLLER_SIGNAL)

#: The one word a list shows for a run (:attr:`RunFacts.state`), and the ink a
#: console draws it in. ``running`` is not decided here: it needs a process
#: check, which each console does and then overrides the word with.
#:
#: The words for an ending are the verdict's own (``ok``/``failed``/``unknown``,
#: see :func:`verdict`), so the list and the detail cannot disagree about one
#: run. ``unrecorded`` is the run-level counterpart of
#: ``outcome_classes.UNCLASSIFIED`` and of ``run_result``'s ``recorded: false``:
#: the run left no record of how it ended, and a reader says exactly that
#: rather than inferring an ending from the silence.
RUNNING, ACTIVE, RELEASED, STOPPED = "running", "active", "released", "stopped"
OK, FAILED, UNKNOWN, UNRECORDED = "ok", "failed", "unknown", "unrecorded"
STATE_INK = {RUNNING: "good", ACTIVE: "accent", OK: "", FAILED: "bad", STOPPED: "warn",
             UNKNOWN: "warn", UNRECORDED: "warn", RELEASED: "muted"}
#: Seconds without activity after which a run with no recorded ending stops
#: being called ``active``.
ACTIVE_WITHIN_S = 900

#: Whole-journal passes, one entry per (files, label): ``{key: (signature, value)}``. An entry is replaced
#: when its files change; the table is never emptied wholesale. It used to hold 256 entries and be cleared when
#: full, while one console refresh asks for about two a run (401 runs: 714), so it was cleared two or three
#: times in every pass and never answered one -- each refresh re-parsed every journal (measured 2026-11-22 on
#: the control host: 3.9 s a pass, 2.3 s once entries were kept). :data:`CACHE_LIMIT` bounds it by dropping
#: the least recently used entry.
_cache: OrderedDict = OrderedDict()
_cache_lock = threading.Lock()
CACHE_LIMIT = 8192
_MISSING = object()


def _recall(key, signature):
    """The value remembered under ``key`` for files that still have ``signature``, else :data:`_MISSING`."""
    with _cache_lock:
        hit = _cache.get(key)
        if hit is None or hit[0] != signature:
            return _MISSING
        _cache.move_to_end(key)
        return hit[1]


def _remember(key, signature, value):
    with _cache_lock:
        _cache[key] = (signature, value)
        _cache.move_to_end(key)
        while len(_cache) > CACHE_LIMIT:
            _cache.popitem(last=False)
    return value


@dataclass
class _IncrementalEntry:
    """Cached incremental JSONL fold state keyed by (path, label) inside :data:`_cache`."""

    ino: int = 0
    offset: int = 0
    size: int = 0
    mtime_ns: int = 0
    committed_state: object = None
    effective_state: object = None
    absent: bool = False


def _incremental_jsonl(path: Path, label: str, init, fold, *, copy_state, byte_filter=None):
    """Fold a JSONL journal incrementally across appends using :data:`_cache`.

    Unchanged files (matching inode, size, and mtime_ns) and repeatedly absent files
    return immediately without opening or reading any bytes. Appended files (matching
    inode and larger size) seek to the last newline-committed offset and fold only the
    delta bytes, keeping partial trailing lines in ``effective_state`` without advancing
    ``committed_state`` or ``offset`` until the terminating newline arrives.
    """
    path = Path(path)
    key = (str(path), label)
    try:
        st = path.stat()
    except OSError:
        with _cache_lock:
            hit = _cache.get(key)
            if isinstance(hit, _IncrementalEntry) and hit.absent:
                _cache.move_to_end(key)
                return init()
        meta: dict = {}
        for _ in stream_lines(path, _start_offset=0, _byte_filter=byte_filter, _meta=meta):
            pass
        empty_committed = init()
        empty_effective = init()
        entry = _IncrementalEntry(
            absent=True,
            committed_state=empty_committed,
            effective_state=empty_effective,
        )
        with _cache_lock:
            _cache[key] = entry
            _cache.move_to_end(key)
            while len(_cache) > CACHE_LIMIT:
                _cache.popitem(last=False)
        return init()

    start_offset = 0
    expected_ino: int | None = None
    state = None
    with _cache_lock:
        hit = _cache.get(key)
        if isinstance(hit, _IncrementalEntry) and not hit.absent:
            if (
                hit.ino == st.st_ino
                and hit.size == st.st_size
                and hit.mtime_ns == st.st_mtime_ns
            ):
                _cache.move_to_end(key)
                return hit.effective_state
            if (
                hit.ino == st.st_ino
                and st.st_size > hit.size
                and hit.offset <= st.st_size
            ):
                start_offset = hit.offset
                expected_ino = hit.ino
                state = copy_state(hit.committed_state)

    if state is None:
        state = init()

    meta = {}
    reset_applied = False
    for row in stream_lines(
        path,
        _start_offset=start_offset,
        _expected_ino=expected_ino,
        _byte_filter=byte_filter,
        _meta=meta,
    ):
        if meta.get("reset") and not reset_applied:
            state = init()
            reset_applied = True
        fold(state, row)
    if meta.get("reset") and not reset_applied:
        state = init()

    if meta.get("absent"):
        empty_committed = init()
        empty_effective = init()
        entry = _IncrementalEntry(
            absent=True,
            committed_state=empty_committed,
            effective_state=empty_effective,
        )
        with _cache_lock:
            _cache[key] = entry
            _cache.move_to_end(key)
            while len(_cache) > CACHE_LIMIT:
                _cache.popitem(last=False)
        return init()

    effective_state = state
    trailing_row = meta.get("trailing_row")
    if trailing_row is not None:
        effective_state = copy_state(state)
        fold(effective_state, trailing_row)

    new_entry = _IncrementalEntry(
        ino=meta["ino"],
        offset=meta["committed_offset"],
        size=meta["recorded_size"],
        mtime_ns=meta["mtime_ns"],
        committed_state=state,
        effective_state=effective_state,
        absent=False,
    )
    with _cache_lock:
        existing = _cache.get(key)
        if (
            existing is hit
            or not isinstance(existing, _IncrementalEntry)
            or existing.absent
            or existing.ino != new_entry.ino
            or new_entry.size >= existing.size
            or new_entry.mtime_ns > existing.mtime_ns
        ):
            _cache[key] = new_entry
            _cache.move_to_end(key)
            while len(_cache) > CACHE_LIMIT:
                _cache.popitem(last=False)
        else:
            _cache.move_to_end(key)
    return effective_state


def _load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def stream_lines(
    path: Path,
    *,
    _start_offset: int = 0,
    _expected_ino: int | None = None,
    _byte_filter=None,
    _meta: dict | None = None,
):
    """Every decodable JSON object of a journal, in order."""
    path = Path(path)
    if _meta is None and _start_offset == 0 and _byte_filter is None:
        try:
            with path.open(encoding="utf-8", errors="replace") as stream:
                for line in stream:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(row, dict):
                        yield row
        except OSError:
            return
        return

    meta = _meta if _meta is not None else {}
    meta.clear()
    meta["absent"] = False
    meta["reset"] = False
    meta["trailing_row"] = None
    start_offset = _start_offset
    try:
        with path.open("rb") as fh:
            fd_stat = os.fstat(fh.fileno())
            if start_offset and (
                (_expected_ino is not None and fd_stat.st_ino != _expected_ino)
                or fd_stat.st_size < start_offset
            ):
                start_offset = 0
                meta["reset"] = True
            if start_offset:
                fh.seek(start_offset)
            committed_offset = start_offset
            bytes_read = 0
            trailing = b""
            for raw_line in fh:
                bytes_read += len(raw_line)
                if trailing:
                    raw_line = trailing + raw_line
                    trailing = b""
                if not raw_line.endswith(b"\n"):
                    trailing = raw_line
                    continue
                committed_offset += len(raw_line)
                if _byte_filter is not None and not _byte_filter(raw_line):
                    continue
                try:
                    row = json.loads(raw_line.decode("utf-8", "replace"))
                except ValueError:
                    continue
                if isinstance(row, dict):
                    yield row
            fd_after = os.fstat(fh.fileno())
    except OSError:
        meta["absent"] = True
        return

    trailing_row = None
    if trailing and (_byte_filter is None or _byte_filter(trailing)):
        try:
            row = json.loads(trailing.decode("utf-8", "replace"))
        except ValueError:
            row = None
        if isinstance(row, dict):
            trailing_row = row

    meta["ino"] = fd_after.st_ino
    meta["committed_offset"] = committed_offset
    meta["recorded_size"] = start_offset + bytes_read
    meta["mtime_ns"] = fd_after.st_mtime_ns
    meta["trailing"] = bool(trailing)
    meta["trailing_row"] = trailing_row


def tail_lines(path: Path, limit: int = 400) -> list:
    """The last decodable JSON objects of a journal, oldest first."""
    try:
        size = path.stat().st_size
        with path.open("rb") as stream:
            if size > TAIL_BYTES:
                stream.seek(size - TAIL_BYTES)
                stream.readline()
            raw = stream.read().decode("utf-8", "replace")
    except OSError:
        return []
    rows = []
    for line in raw.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows[-limit:]


#: Every trajectory row carries these; a row with nothing else to say said nothing.
ENVELOPE = ("event", "schema", "ts", "ok")


def quiet_row(row: dict) -> bool:
    """Whether a trajectory row reports an event without reporting anything about it.

    This is computed from the row rather than matched against a list of event
    names, because the names that poll are not fixed: ``eval.wait`` and
    ``layer.await`` are two of them today, and a reader that listed names would
    stop collapsing the next one. A row that carries only the envelope said
    "I called, it was fine" and nothing more. A row whose ``ok`` is false is
    never quiet however little it carries, because a call that failed is news.
    """
    if row.get("ok") is False:
        return False
    return not [key for key in row if key not in ENVELOPE]


def narrative(path: Path, limit: int = 200) -> list:
    """A trajectory read as what happened, with runs of quiet rows collapsed.

    Read from the start of the journal and not its tail, because the rows that
    say what a run decided are outnumbered: of one layered run's 712 rows, 619
    were ``layer.await`` and the two rows carrying its layer decisions sat above
    any tail window. Each collapsed run becomes a single entry with
    ``quiet=True``, the number of rows it stands for and the seconds it spanned,
    so the waiting stays visible as waiting instead of as content.
    """

    def compute():
        out: list = []
        run: list = []

        def flush():
            if not run:
                return
            kinds: dict = {}
            for row in run:
                name = str(row.get("event") or "")
                kinds[name] = kinds.get(name, 0) + 1
            out.append({
                "quiet": True,
                "count": len(run),
                "kinds": kinds,
                "ts": run[0].get("ts"),
                "until": run[-1].get("ts"),
                "span_s": _span_seconds(run[0].get("ts"), run[-1].get("ts")),
            })
            run.clear()

        for row in stream_lines(path):
            if quiet_row(row):
                run.append(row)
                continue
            flush()
            out.append(dict(row, quiet=False))
        flush()
        return out

    rows = _cached(path, "narrative", compute)
    return rows[-limit:] if limit and limit > 0 else list(rows)


#: What a trajectory entry is about, in the order a reader wants to be told.
#:
#: Ordered so that the entry's own words come before its numbers and its numbers
#: before its identifiers: an Agent's ``declared`` reason is why the row exists,
#: and ``attempt_id`` only says which row it was. Every name here was measured
#: on recorded trajectories rather than guessed, so a field that no event emits
#: is not listed and no event's own content is dropped into an identifier slot.
NOTABLE = (
    "declared", "rationale", "reason", "stop_reason", "decision", "outcome",
    "error", "reasons", "aggregate", "metrics", "returncode", "gpu_s",
    "label", "kind", "changed_surface", "path", "level", "state",
    "object_id", "version_id", "round", "index", "turns", "answered_turns",
    "attempt_id", "child_id", "session_id",
    # The four a loop step is: measured on two real runs, 24 of one run's 198
    # rows reached every reader with no field at all, 20 of them
    # ``loop_step_started``, whose whole content is these four. Appended rather
    # than inserted because a summary line renders every match in this order,
    # so appending adds to rows that had nothing and reorders nothing.
    "step", "operation", "position", "performer",
)
#: How much of one field a summary line carries before it is cut.
FIELD_CHARS = 220


def _render(value) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, bool) or value is None:
        return json.dumps(value)
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, dict):
        return ", ".join(f"{key}={_render(item)}" for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return ", ".join(_render(item) for item in value)
    return str(value)


def highlights(entry: dict) -> list:
    """The (name, text) pairs that say what one trajectory entry was about.

    Shared rather than written once per console: the CLI, the terminal console
    and the web console must not each decide what a row is about, or the same
    run reads differently depending on where it is read. A collapsed run of
    quiet rows answers with how long the wait was, which is the only thing it
    knows.
    """
    if entry.get("quiet"):
        pairs = [("waited", f"{int(entry.get('count') or 0)}x")]
        span = entry.get("span_s")
        if isinstance(span, (int, float)) and not isinstance(span, bool):
            pairs.append(("over", ago(float(span))))
        kinds = entry.get("kinds")
        if isinstance(kinds, dict) and kinds:
            pairs.append(("on", ", ".join(sorted(kinds))))
        return pairs
    out = []
    for name in NOTABLE:
        if name not in entry:
            continue
        text = _render(entry[name])
        if not text:
            continue
        out.append((name, text[:FIELD_CHARS] + "…" if len(text) > FIELD_CHARS else text))
    if entry.get("ok") is False and not any(name in ("error", "reasons") for name, _ in out):
        out.insert(0, ("ok", "false"))
    return out


def _span_seconds(first, last):
    start, end = _stamp(first), _stamp(last)
    if start is None or end is None:
        return None
    return max(0.0, end - start)


def _stamp(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if not isinstance(value, str) or not value:
        return None
    text = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        from datetime import datetime

        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        return None


def _signature(paths) -> tuple:
    """Size and mtime of each file that exists; a missing file counts as absent."""
    found = []
    for path in paths:
        try:
            info = path.stat()
        except OSError:
            found.append(None)
            continue
        found.append((info.st_size, info.st_mtime))
    return tuple(found)


def _cached(path, label: str, compute):
    """Recompute a whole-journal pass only when that journal changed.

    ``path`` may be several files, and then any of them changing recomputes. A file that is not there is
    remembered as absent, so a run with no ledger is not read again on every pass; its appearing is a change.
    """
    paths = tuple(path) if isinstance(path, (list, tuple)) else (path,)
    signature = _signature(paths)
    key = (tuple(str(item) for item in paths), label)
    found = _recall(key, signature)
    if found is _MISSING:
        found = _remember(key, signature, compute())
    return found


@dataclass
class RunFacts:
    """One run as the console lists it."""

    name: str
    path: Path
    task: str = "?"
    harness: str = "-"
    model: str = "-"
    layers: int = 1
    started: float | None = None
    ended: float | None = None
    stop: str = ""
    scores: tuple = ()
    rounds: tuple = ()
    activations: tuple = ()
    children: int = 0
    pinned: bool = False
    released: bool = False
    last_activity: float = 0.0
    # Filled in by the size scan, which runs separately because it is slow.
    total_bytes: int | None = None
    reclaim_bytes: int | None = None
    #: How the run ended, from its own result: see :func:`verdict`.
    verdict: dict = field(default_factory=dict)
    #: The list's score columns, from the same step chart the detail draws;
    #: ``None`` until :class:`AttemptSummaries` has read it.
    attempts: dict | None = None
    #: Optional fork provenance from ``control/fork_lineage.json`` (descriptive fields only).
    fork_lineage: dict | None = None
    #: Count of ``run_resumed`` events recorded in ``control/resume_history.jsonl``.
    resume_count: int = 0

    @property
    def hours(self) -> float | None:
        if self.started is None or self.ended is None:
            return None
        return (self.ended - self.started) / 3600.0

    @property
    def idle_s(self) -> float:
        return time.time() - self.last_activity if self.last_activity else 0.0

    @property
    def state(self) -> str:
        """What this run is, in one word, before any process check.

        How it ended is read from what it recorded and never from the absence
        of a record. This used to answer ``stopped`` for any run with a stop
        reason and ``finished`` for an idle run with none, which read backwards:
        on this site's 391 runs every one of the 97 that ended with a selected
        result said ``stopped``, and of the 107 that said ``finished`` not one
        had recorded a successful ending -- 39 had failed before they recorded
        a stop, and the rest had recorded nothing at all.

        When a run recorded both a verdict and a stop from outside, the stop
        wins: someone or something ending the run is what happened last and is
        what a reader of the list needs first, and the verdict is still in the
        run's own view. A review of this rule counted the 41 runs it calls
        ``stopped`` on this site: every one had also recorded a failing
        verdict and none a successful one, so today the order hides no
        success -- and this is the line that decides it if one ever is.
        """
        if self.released:
            return RELEASED
        recorded = self.verdict or {}
        if not recorded and not self.stop:
            if self.idle_s and self.idle_s < ACTIVE_WITHIN_S:
                return ACTIVE
            return UNRECORDED
        if self.stop in STOPPED_FROM_OUTSIDE:
            return STOPPED
        ok = recorded.get("ok")
        return OK if ok is True else FAILED if ok is False else UNKNOWN


def _init_span() -> list:
    return [None, None]


def _fold_span(state: list, row: dict) -> None:
    ts = _number(row.get("ts"))
    if ts is not None:
        if state[0] is None:
            state[0] = ts
        state[1] = ts


def _span(run: Path) -> tuple:
    """First and last timestamp in the budget ledger."""
    first, last = _incremental_jsonl(
        Path(run) / "ledger.jsonl",
        "span",
        _init_span,
        _fold_span,
        copy_state=list,
    )
    return first, last


def _fold_plain_scores(state: dict, row: dict) -> None:
    if row.get("event") not in RESULT_EVENTS:
        return
    metrics = row.get("metrics") if isinstance(row.get("metrics"), dict) else {}
    value = _number(row.get("aggregate"))
    for key in SCORE_KEYS:
        if value is None:
            value = _number(metrics.get(key))
    if value is not None:
        state[str(row.get("attempt_id"))] = value


def _plain_scores(run: Path) -> tuple:
    """Attempt scores for a run with no layer above it, de-duplicated by attempt."""
    by_attempt = _incremental_jsonl(
        Path(run) / "monitor_trajectory.jsonl",
        "scores",
        dict,
        _fold_plain_scores,
        copy_state=dict,
        byte_filter=lambda b: b"last_result" in b or b"attempt_completed" in b or b"\\u" in b,
    )
    return tuple(by_attempt.values())


def _bottom_package(config) -> str:
    """The task a stack is really working on: the package of its lowest config.

    Every layer of a stack is configured with the layer plugin, whose own package
    is the layer task. The task worth listing is the one at the bottom, which the
    top config carries nested inside its evaluation options.
    """
    node = config
    while isinstance(node, dict):
        evaluation = ((node.get("task_setup") or {}).get("options") or {}).get("evaluation") or {}
        lower = (evaluation.get("options") or {}).get("base_config")
        if evaluation.get("plugin") != "layer" or not isinstance(lower, dict):
            return Path(str(node.get("package") or "")).name
        node = lower
    return ""


FORK_LINEAGE_REL = "control/fork_lineage.json"
RESUME_HISTORY_REL = "control/resume_history.jsonl"


def _safe_control_file(run: Path, filename: str) -> Path | None:
    base = Path(run)
    if base.is_symlink():
        return None
    ctrl = base / "control"
    if ctrl.is_symlink() or not ctrl.is_dir():
        return None
    target = ctrl / filename
    if target.is_symlink() or not target.is_file():
        return None
    try:
        base_resolved = base.resolve()
        target_resolved = target.resolve()
    except OSError:
        return None
    if base_resolved not in target_resolved.parents:
        return None
    return target


def read_fork_lineage(run: Path) -> dict | None:
    """Read descriptive fork provenance from optional ``control/fork_lineage.json``."""
    path = _safe_control_file(run, "fork_lineage.json")
    if path is None:
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    parent_run_id = raw.get("parent_run_id")
    parent_str = parent_run_id.strip() if isinstance(parent_run_id, str) else ""
    attempt = raw.get("forked_after_attempt")
    attempt_str = attempt.strip() if isinstance(attempt, str) else ""
    forked_at_wall = _number(raw.get("forked_at_wall"))
    if not parent_str and not attempt_str:
        return None
    out = {
        "parent_run_id": parent_str,
        "forked_after_attempt": attempt_str,
        "forked_at_wall": forked_at_wall,
    }
    depth = raw.get("depth")
    if isinstance(depth, int) and not isinstance(depth, bool) and depth >= 0:
        out["depth"] = depth
    return out


def read_resume_count(run: Path) -> int:
    """Count ``run_resumed`` events in optional ``control/resume_history.jsonl``."""
    path = _safe_control_file(run, "resume_history.jsonl")
    if path is None:
        return 0
    count = 0
    try:
        with path.open("r", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                kind = row.get("event") if "event" in row else (row.get("kind") or row.get("type"))
                if kind == "run_resumed":
                    count += 1
    except OSError:
        return 0
    return count


def read_facts(run: Path) -> RunFacts:
    """Describe one run directory without walking its payload."""
    facts = RunFacts(name=run.name, path=run)
    config = _load(run / "control" / "run_config.json") or {}
    agent = config.get("agent") or {}
    driver = agent.get("driver") or {}
    facts.harness = str(agent.get("harness") or "-")
    facts.model = str(driver.get("model") or "-")
    facts.task = _bottom_package(config)
    if not facts.task:
        facts.task = str((_load(run / "task_spec.json") or {}).get("task_id") or "?")

    # A layer stack nests through child runs, so its height is the top layer's own
    # index -- the config has one wrapper however tall the stack is.
    history = _load(run / "control" / "layer" / "history.json")
    index = _number((history or {}).get("index"))
    facts.layers = int(index) + 1 if index is not None else 1
    if history:
        rounds = [item for item in (history.get("rounds") or ()) if isinstance(item, dict)]
        facts.rounds = tuple(rounds)
        facts.scores = tuple(score for score in (_number(item.get("score")) for item in rounds)
                             if score is not None)
    else:
        facts.scores = _plain_scores(run)
        facts.rounds = tuple({"round": n + 1, "score": score}
                             for n, score in enumerate(facts.scores))

    monitor = _load(run / "control" / "monitor_result.json") or {}
    facts.verdict = verdict(run, monitor)
    facts.stop = facts.verdict.get("stop") or ""
    final = monitor.get("task_finalization") or {}
    facts.activations = tuple(item for item in (final.get("activations") or ()) if isinstance(item, dict))

    children = run / "children"
    facts.children = sum(1 for _ in children.iterdir()) if children.is_dir() else 0
    facts.pinned = (run / "control" / "storage_pin.json").is_file()
    facts.released = (run / "control" / "storage_release.json").is_file()
    facts.started, facts.ended = _span(run)
    times = [(run / name).stat().st_mtime for name in ACTIVITY if (run / name).exists()]
    facts.last_activity = max(times, default=0.0)
    facts.fork_lineage = read_fork_lineage(run)
    facts.resume_count = read_resume_count(run)
    return facts


def verdict(run: Path, monitor: dict | None = None) -> dict:
    """How a run ended, from its own records: ``ok``, its ``stop`` and one reason line.

    Empty while there is nothing to say -- a run still going has no result yet.
    A stop is never left unnamed: a controller that predates recording the
    operator's stop wrote ``stop: null`` with a ``ControllerStop`` failure,
    and both consoles then listed a run an operator had stopped as active.
    The request file ``run_control.stop`` leaves names that stop even then.
    """
    run = Path(run)
    if monitor is None:
        monitor = _load(run / "control" / "monitor_result.json") or {}
    request = _load(run / STOP_REQUEST)
    request = request if isinstance(request, dict) else (monitor.get("stop_request") or None)
    failure = _load(run / "control" / "runtime_failure.json") or {}
    if not (monitor or request or failure):
        return {}
    stop = str(monitor.get("stop") or "")
    error_type = str(failure.get("error_type") or "")
    if not stop and isinstance(request, dict):
        stop = OPERATOR_STOP
    elif not stop and error_type == "ControllerStop":
        stop = "controller_signal"
    ok = monitor.get("ok") if isinstance(monitor.get("ok"), bool) else None
    if ok is None and (failure or stop in (OPERATOR_STOP, "controller_signal")):
        ok = False
    reasons = []
    if stop == OPERATOR_STOP and isinstance(request, dict):
        by = str(request.get("by") or "an operator")
        via = str(request.get("via") or "")
        reasons.append(f"stopped by {by}" + (f" from the {via}" if via else "")
                       + (f" at {clock(request.get('at'), '%m-%d %H:%M:%S')} {ZONE}"
                          if request.get("at") else ""))
    elif stop == "controller_signal":
        reasons.append("the controller was signalled; no console recorded who stopped it")
    agent_stop = monitor.get("agent_stop")
    from multivac_rsi.monitoring.runtime import AGENT_STOP_ENDINGS, recorded_ending
    ending = recorded_ending(monitor)
    if ending is not None:
        reasons.append(AGENT_STOP_ENDINGS[ending])
    elif stop == "task_finalization_failed":
        reasons.append("the final evaluation did not complete"
                       + (f" after the agent stopped with {agent_stop}" if agent_stop else ""))
    stage = monitor.get("failure_stage") or failure.get("failure_stage")
    if stage:
        reasons.append(f"failed at {stage}")
    if error_type and error_type != "ControllerStop":
        reasons.append(error_type + (f" (HTTP {failure['http_status']})"
                                     if failure.get("http_status") else ""))
    if not reasons and ok:
        reasons.append("finished with a result" + (f": {stop}" if stop else ""))
    word = "ok" if ok else ("failed" if ok is False else "unknown")
    reason = "; ".join(reasons)
    return {"ok": ok, "stop": stop, "reason": reason,
            "line": f"{word} \u00b7 stop {stop or '-'}" + (f" \u2014 {reason}" if reason else "")}


def _chart_files(run: Path) -> list:
    """The journals and broker state a step chart is read from; any changing redraws it."""
    files = []
    for _, folder in _tree(Path(run)):
        files.extend((
            folder / "gate_audit.jsonl",
            folder / "monitor_trajectory.jsonl",
            folder / "ledger.jsonl",
            folder / "heval/broker_state.json",
            folder / FORK_LINEAGE_REL,
            folder / RESUME_HISTORY_REL,
        ))
    return files


#: How many points of the step chart a summary carries for a small chart in a list or a card.
SUMMARY_STEPS = 32


def summary_steps(curve: dict, limit: int = SUMMARY_STEPS) -> list:
    """``[stack_tokens, best]`` of the step chart's best-so-far line, at most ``limit`` of them.

    The line only moves where the best changes, so those corners are what is kept, with the first and the
    last point; when even the corners are more than ``limit``, an even spread of them is kept, first and last
    included. Points with no best yet, or no token count, are not drawn by the chart either.
    """
    line = [[float(point["stack_tokens"]), float(point["best"])] for point in (curve.get("points") or ())
            if _number(point.get("best")) is not None and _number(point.get("stack_tokens")) is not None]
    if len(line) <= limit:
        return line
    corners = [point for index, point in enumerate(line)
               if index in (0, len(line) - 1) or point[1] != line[index - 1][1]]
    if len(corners) <= limit:
        return corners
    picked = sorted({round(index * (len(corners) - 1) / (limit - 1)) for index in range(limit)})
    return [corners[index] for index in picked]


def attempt_summary_from_curve(curve: dict) -> dict:
    """Compute the attempt summary dict from an already-computed :func:`chart` dict."""
    points = [point for point in (curve.get("points") or ())
              if point.get("kind") != "reference" and _number(point.get("score")) is not None]
    direction = curve.get("direction") if curve.get("direction") in ("maximize", "minimize") else None
    scores = [float(point["score"]) for point in points]
    best = None
    if scores and direction:
        best = max(scores) if direction == "maximize" else min(scores)
    first = scores[0] if scores else None
    gain = None
    if best is not None and first is not None:
        gain = best - first if direction == "maximize" else first - best
    out = {"attempts": len(scores), "best": best, "first": first, "gain": gain,
           "direction": direction, "metric": curve.get("metric"),
           "status": curve.get("status") or "unavailable",
           # The best-so-far line, thinned, for the small step chart a list row or a card draws.
           "steps": summary_steps(curve)}
    if curve.get("pool_rescored"):
        out["pool_rescored"] = True
        out["pool_size"] = curve.get("pool_size")
    return out


def attempt_summary(run: Path) -> dict:
    """The list's score columns, read from the same step chart the detail draws.

    The list took the larger of the history's round scores, which is the worse
    one for a minimised metric, and for a layered run it counted the rounds the
    layer recorded rather than the attempts the base made -- "2 scored, best
    0.8516" beside a detail page with 4 attempts and a best of 0.8594. Both now
    come from :func:`chart`: the same attempts, the declared direction, and
    therefore the same best. A run whose direction is not declared has no
    best, rather than one picked by guessing which way is better.
    """
    return attempt_summary_from_curve(chart(Path(run)))


class AttemptSummaries:
    """Fill each listed run's :func:`attempt_summary` off the drawing path.

    A step chart reads a stack's journals and ledgers; for this site's 226 runs
    the first pass is about 45 s, so neither console may compute it inside a
    refresh. A worker reads what is missing or changed, one run at a time, and
    each refresh applies what has landed. Until a run's summary lands, its
    previous one (if any) is shown, and otherwise nothing.
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.found: dict = {}
        self.worker: threading.Thread | None = None

    def apply_to(self, facts) -> None:
        wanted = []
        with self.lock:
            for item in facts:
                stamp = _signature(_chart_files(item.path))
                hit = self.found.get(str(item.path))
                if hit is not None:
                    item.attempts = hit[1]
                if hit is None or hit[0] != stamp:
                    wanted.append((item.path, stamp))
            if wanted and (self.worker is None or not self.worker.is_alive()):
                self.worker = threading.Thread(target=self._work, args=(wanted,),
                                               name="attempt-summaries", daemon=True)
                self.worker.start()

    def fill(self, facts) -> None:
        """Copy what the worker has finished onto ``facts``, reading nothing: no file is looked at, so a
        request may call it. :meth:`apply_to` is the one that notices a changed run (one stat per run)."""
        with self.lock:
            for item in facts:
                hit = self.found.get(str(item.path))
                if hit is not None:
                    item.attempts = hit[1]

    def _work(self, wanted) -> None:
        for path, stamp in wanted:
            try:
                summary = attempt_summary(path)
            except Exception as error:  # noqa: BLE001 - one bad run must not stop the rest
                summary = {"attempts": 0, "best": None, "first": None, "gain": None,
                           "direction": None, "metric": None,
                           "status": f"unavailable: {type(error).__name__}", "steps": []}
            with self.lock:
                self.found[str(path)] = (stamp, summary)

    def wait(self, timeout: float = 60.0) -> None:
        """Let the worker finish; for a caller that needs every summary now."""
        worker = self.worker
        if worker is not None:
            worker.join(timeout)


def list_facts(runs_root: Path) -> list:
    """Every run directly under the runs root, newest activity first."""
    runs = sorted(path for path in Path(runs_root).iterdir() if path.is_dir())
    facts = [read_facts(run) for run in runs]
    facts.sort(key=lambda item: -(item.last_activity or 0.0))
    return facts


_COUNT_KEYS = (
    "llm_request",
    "llm",
    "lease",
    "turn_error",
    "driver_upstream_failure",
    "driver_client_disconnect",
    "refusal",
)


def _init_counts() -> dict:
    return {key: 0 for key in _COUNT_KEYS}


def _fold_counts_ledger(state: dict, row: dict) -> None:
    kind = str(row.get("kind") or "")
    if kind in state:
        state[kind] += 1


def _fold_counts_traj(state: dict, row: dict) -> None:
    event = str(row.get("event") or "")
    if event in state:
        state[event] += 1
    elif "refus" in event:
        state["refusal"] += 1


def counts(run: Path) -> dict:
    """Driver health and lease traffic over the run's whole journals."""
    run = Path(run)
    ledger_counts = _incremental_jsonl(
        run / "ledger.jsonl",
        "counts_ledger",
        _init_counts,
        _fold_counts_ledger,
        copy_state=dict,
    )
    traj_counts = _incremental_jsonl(
        run / "monitor_trajectory.jsonl",
        "counts_traj",
        _init_counts,
        _fold_counts_traj,
        copy_state=dict,
    )
    return {key: ledger_counts[key] + traj_counts[key] for key in _COUNT_KEYS}


def _init_budget() -> dict:
    return {"wall_s": 0.0, "gpu_s": 0.0, "tokens": 0.0}


def _fold_budget(state: dict, row: dict) -> None:
    state["wall_s"] = max(state["wall_s"], _number(row.get("wall_s")) or 0.0)
    state["gpu_s"] += _number(row.get("gpu_s")) or 0.0
    state["tokens"] += _number(row.get("tokens")) or 0.0


def budget(run: Path) -> dict:
    """What the run charged: wall from the furthest entry, gpu and tokens summed."""
    return dict(
        _incremental_jsonl(
            Path(run) / "ledger.jsonl",
            "budget",
            _init_budget,
            _fold_budget,
            copy_state=dict,
        )
    )


#: What a ledger entry's own ``data`` is worth saying, in reading order.
#:
#: A lease entry carries how long it waited and what it used, and those are the
#: only record of a lease a finished run keeps. ``control/compute_leases/open``
#: holds a record *while* a lease is held (``compute/held_leases.py``, for a
#: successor controller to release), and drops it at settlement -- except where
#: the backend never confirmed the unit stopped, when the record stays behind
#: marked ``unconfirmed_release`` for someone to go and look.
#:
#: ``scheduler_queue_s`` and ``boot_s`` are here because they are what says
#: *which* deadline ended a lease, and the pair above them does not.
#: ``queued_s``/``provisioning_s`` are the aggregate: a job the cluster never
#: placed reports a queue of almost nothing and the whole wait as provisioning,
#: so the aggregate alone reads as a machine that failed to boot. The split
#: says the truth -- 5s in the scheduler's queue against 3600s "coming up" --
#: and without it an operator cannot tell a slow boot from a job that was never
#: scheduled at all.
#:
#: ``cmd``, ``exit``, ``duration_s`` and ``denied`` are what a ``session_cmd``
#: entry is: the command the platform ran on a lease, how it ended and how long
#: it took (``compute.gateway._on_session_cmd``). They were recorded and not
#: listed here, so 399 of one run's 735 entries reached every screen as the
#: bare word ``session_cmd`` -- a reader saw that something was run, over and
#: over, and never what.
SPENT = ("cmd", "exit", "duration_s", "denied",
         "state", "role", "model", "reason", "error", "status",
         "queued_s", "provisioning_s", "scheduler_queue_s", "boot_s",
         "usage", "exit_code", "run_id", "task_id")

def command_text(text, limit: int | None = None) -> str:
    """A recorded command line as a console may show it.

    The ledger keeps the command as it was run. Before it reaches a screen it
    loses every secret this process holds, by value, and the value of every
    slot whose name says it is a credential or a proxy
    (:func:`multivac_rsi.redaction.shown`, which the activity timeline
    uses for the Agent's own commands too, so the two never disagree about
    what may be shown). ``limit`` is how much of it the caller will show: a
    command can be megabytes, and only that much is then read by the name
    rules. Addresses go too: this machine's site profile's by the name each
    has there, and any private-range address as ``[ADDRESS]``.
    """
    from multivac_rsi.redaction import machine_site_addresses, shown

    return shown(text, limit=limit, site=machine_site_addresses())


#: The fields of :data:`SPENT` that describe a command the platform ran.
_COMMAND_FIELDS = ("cmd", "exit", "duration_s", "denied")


def _seconds_text(value: float) -> str:
    """A duration at the precision a reader can use: 0.79, 58.9, 600."""
    size = abs(value)
    return f"{value:.2f}" if size < 10 else f"{value:.1f}" if size < 100 else f"{value:.0f}"


def about_entry(row: dict) -> list:
    """The (name, text) pairs that say what one ledger entry was for.

    Shared for the reason :func:`highlights` is: the charges screen, the page's
    panel and the terminal's recent pane must not each decide what an entry is
    about.
    """
    data = row.get("data") if isinstance(row.get("data"), dict) else {}
    about = []
    for name in SPENT:
        if name not in data:
            continue
        value = data[name]
        if name in _COMMAND_FIELDS and (value is None or value is False):
            # A refused command has no exit and no duration, and every command
            # that ran carries ``denied: false``: neither is worth a field.
            # ``exit`` is an integer, so a zero exit is not caught here.
            continue
        if name == "cmd":
            # One character more than is shown, so the cut below still marks it.
            text = command_text(value, FIELD_CHARS + 1).strip()
        elif name == "duration_s" and isinstance(value, (int, float)) and not isinstance(value, bool):
            text = _seconds_text(float(value))
        else:
            text = _render(value)
        if text:
            about.append((name, text[:FIELD_CHARS] + "…"
                          if len(text) > FIELD_CHARS else text))
    return about


def entry_line(row: dict) -> str:
    """One ledger entry as one line: its note, else what its data says.

    The command goes last. A line is cut at the screen's edge and a command
    can be a thousand characters, so with the command first its exit and its
    duration were the part that never fitted.
    """
    note = str(row.get("note") or "").strip()
    if note:
        return note
    about = about_entry(row)
    about = [pair for pair in about if pair[0] != "cmd"] + [pair for pair in about if pair[0] == "cmd"]
    return "   ".join(f"{name} {text}" for name, text in about)


#: The ledger kinds one model request writes, in order: ``llm_request`` reserved, ``llm_request`` dispatched,
#: then ``llm`` settled -- three rows a request, all with the same ``data.request_id``.
LLM_KINDS = ("llm_request", "llm")


def fold_requests(rows: list, now: float | None = None) -> list:
    """``rows`` with each model request's rows folded into one, where the request is: its first row.

    The recent pane showed every request three times (reserved, dispatched, settled) and nothing else fit.
    A folded row says ``llm call · <how long> · <tokens> tokens`` once settled, ``llm call in progress``
    before, and ``llm call · <state>`` for any other last state; its ``tokens`` is the sum of the
    request's rows, so no token is lost. A row of these kinds with no request id is left as it is.
    """
    groups: dict = {}
    out: list = []
    for row in rows:
        data = row.get("data") if isinstance(row.get("data"), dict) else {}
        key = data.get("request_id") if row.get("kind") in LLM_KINDS else None
        if not isinstance(key, str) or not key:
            out.append(row)
            continue
        if key not in groups:
            groups[key] = []
            out.append(key)
        groups[key].append(row)
    folded = []
    for item in out:
        if not isinstance(item, str):
            folded.append(item)
            continue
        group = groups[item]
        first, last = group[0], group[-1]
        state = str((last.get("data") or {}).get("state") or "")
        tokens = sum(_number(row.get("tokens")) or 0 for row in group)
        start, end = _number(first.get("ts")), _number(last.get("ts"))
        if state == "settled":
            span = max(0.0, end - start) if start is not None and end is not None else None
            took = "-" if span is None else f"{span:.1f}s" if span < 90 else ago(span)
            note = f"llm call \u00b7 {took} \u00b7 {tokens:,.0f} tokens"
        elif state in ("reserved", "dispatched"):
            note = "llm call in progress" + (f" \u00b7 {ago((time.time() if now is None else now) - start)}"
                                            if start is not None else "")
        else:
            note = f"llm call \u00b7 {state or 'no state'}" + (f" \u00b7 {tokens:,.0f} tokens" if tokens else "")
        folded.append({"ts": first.get("ts"), "kind": "llm", "tokens": tokens, "note": note,
                       "data": {"request_id": item, "state": state, "rows": len(group)}})
    return folded


def spend(run: Path, limit: int = 200) -> list:
    """The ledger as entries, newest last, each with what it charged for.

    The consoles showed a run's spending as three totals, or as a tail carrying
    only a timestamp, a kind and a note. An entry's ``ref`` says which budget
    it was charged against and its ``data`` says what happened, and a reader
    with neither cannot tell a released lease from a refused request.
    """
    path = run / "ledger.jsonl"
    # tail_lines reads the last 256 KiB only, and a lease is granted at the top
    # of a run whose ledger can be megabytes, so a whole-journal read is what
    # leases() needs -- the same reason budget() sums from the whole file.
    rows = tail_lines(path, limit) if limit and limit > 0 else list(stream_lines(path))
    out = []
    for row in rows:
        about = about_entry(row)
        out.append({
            "ts": row.get("ts"),
            # Formatted here because clock() is the one formatter every console
            # shares; a page writing its own would show a different time.
            "when": clock(row.get("ts"), "%m-%d %H:%M:%S"),
            "kind": str(row.get("kind") or ""),
            "ref": str(row.get("ref") or ""),
            "note": str(row.get("note") or "").strip(),
            "charged": bool(row.get("charged")),
            "wall_s": _number(row.get("wall_s")) or 0.0,
            "gpu_s": _number(row.get("gpu_s")) or 0.0,
            "tokens": _number(row.get("tokens")) or 0.0,
            "about": about,
        })
    return out


#: Where a run keeps its receipts: the roots :mod:`multivac_rsi.eval_levels` declares
#: official, not a copy of them. Bounded subtrees rather than a walk of the whole
#: run, which also holds the Agent's workspace.
#:
#: A hand-written copy here had already drifted. It named ``final_evaluation``
#: and ``heval`` but not ``formal_evaluation``, which is where ai4ai writes its
#: held-out receipt -- so both consoles showed every ai4ai run's gate numbers
#: and never the number its acceptance rested on. On
#: ac001-val-ai4ai-single-20261105c, the run that passed R20's fifth item, this
#: reader reported three gate receipts and omitted
#: ``formal_evaluation/selected/`` entirely.
RECEIPT_ROOTS = OFFICIAL_RECEIPT_ROOTS

#: What a receipt records about the set its number was measured on. **Two
#: vocabularies**, because two adapters write it and neither is wrong:
#: ``solver_checker`` says ``split`` / ``instances`` / ``score`` (a *kind*, e.g.
#: ``"ratio"``), ai4ai says ``phase`` / ``samples``. A reader that knew only the
#: first showed ai4ai's metrics with no scale at all, which is the one thing
#: this function exists to prevent.
SCALE = ("split", "instances", "score", "phase", "samples")

#: What the evaluator's own receipt says about the measurement, at top level
#: rather than under ``metadata``. ``direction`` is here because a metric
#: without it cannot be read at all: 0.397 beats 0.385 only if higher is
#: better, and half this platform's targets minimize.
MEASURED = ("metric", "direction", "n", "stderr", "stderr_kind")

#: The evaluator writes the substantive half of a receipt *beside* the
#: platform's. They are one measurement in two files: the platform's names the
#: adapter and the evaluator fingerprint, the evaluator's carries the number's
#: direction, sample count and error. ai4ai's own ``receipt.json`` has six keys
#: and **no score at all** -- the 0.39709443099273606 that R20's fifth item
#: turns on is in the file next to it.
EVALUATOR_RECEIPT = "private_replay_receipt.json"

#: The roots whose receipts are held out rather than billed. ``heval`` is the
#: gate; these two are what a result is reported on.
HELD_OUT_ROOTS = ("final_evaluation", "formal_evaluation")


def _scale_text(value) -> str:
    """A scale says the shape of the set, not a second copy of every number.

    ai4ai's ``split`` nests a whole sub-receipt under each of ``final``,
    ``proxy`` and ``held_out``, repeating the figures the scalars beside them
    already give. Rendered whole it put two thousand characters on one console
    line, so only the scalar leaves are kept -- which for that receipt is
    exactly the useful part: the three scores, the three row counts, the
    overlap fraction and the overfitting gap.
    """
    if isinstance(value, dict):
        flat = {key: item for key, item in value.items()
                if not isinstance(item, (dict, list, tuple))}
        if flat:
            # Stop at a field, never inside one: slicing the joined text cut
            # ``score_held_out=0.3684210526315789`` down to ``=0.3``, which
            # reads as a different number rather than as a missing one.
            kept, used = [], 0
            for key, item in flat.items():
                piece = key + "=" + _render(item)
                if kept and used + len(piece) > FIELD_CHARS:
                    kept.append("...")
                    break
                kept.append(piece)
                used += len(piece) + 2
            return ", ".join(kept)
        return _render(value)[:FIELD_CHARS]
    return _render(value)[:FIELD_CHARS]


def receipts(run: Path) -> list:
    """Every receipt the run produced: what was measured, on what, at what scale.

    A score without its scale is not reportable. A receipt carries the split it
    was measured on, how many instances that split holds and what kind of
    number it is, and those three travel with the metric here so that no
    console can show the figure alone.
    """
    out = []
    for base in RECEIPT_ROOTS:
        root = run / base
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*receipt*.json")):
            # The evaluator's half is merged into the platform's below, so it is
            # not a row of its own -- unless it stands alone, as a run's
            # re-measured baseline does.
            if path.name == EVALUATOR_RECEIPT and (path.parent / "receipt.json").is_file():
                continue
            payload = _load(path)
            if not isinstance(payload, dict):
                continue
            # One measurement, two files. When the platform's receipt is the
            # thin one, the number's direction and sample count are beside it.
            rich = payload
            if path.name == "receipt.json":
                beside = _load(path.parent / EVALUATOR_RECEIPT)
                if isinstance(beside, dict):
                    rich = beside
            meta = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
            metrics = payload.get("metrics") if isinstance(payload.get("metrics"), dict) else {}
            if not metrics and isinstance(rich.get("metrics"), dict):
                metrics = rich["metrics"]
            where = path.parent.relative_to(run)
            # The directory a receipt sits in is what it was for: a label under
            # final_evaluation, an attempt id under heval. A probe fans out and
            # numbers its arms, so its own directory is a bare index -- on
            # ac001-val-gepa-20261106a that made all seven probe receipts read
            # "0" and the list unusable, so a numbered arm is named by the
            # probe above it instead.
            named = [part for part in where.parts if not part.isdigit()]
            # A receipt the adapter named itself (``baseline_receipt.json``) is
            # its own measurement and sits directly in the root, where the
            # directory name would say only which root it was -- so it is named
            # and located by its file.
            stem = path.name[: -len("_receipt.json")] if path.name.endswith("_receipt.json") else ""
            # An adapter may record the set under metadata or at top level; the
            # kind under ``score`` is metadata's alone, because the evaluator's
            # top-level ``score`` is the value and would read as a scale.
            spot = {name: rich[name] for name in SCALE
                    if name != "score" and name in rich}
            spot.update(meta)
            # How many of the items behind the number were measured, and the
            # mean over those alone; ``unclassified`` when the evaluation does
            # not say. Both consoles print ``outcome_line`` as is.
            outcome = outcome_classes.report(meta)
            out.append({
                "where": str(path.relative_to(run)) if stem else str(where),
                "label": stem or (named[-1] if named else where.name),
                "final": base in HELD_OUT_ROOTS,
                "probe": "probe_evaluation" in where.parts,
                "adapter": str(payload.get("adapter") or ""),
                "evaluator": str(payload.get("evaluator_fingerprint") or ""),
                "metrics": {name: value for name, value in metrics.items()},
                "scale": ([(name, _scale_text(spot[name])) for name in SCALE if name in spot]
                          + [(name, _scale_text(rich[name])) for name in MEASURED if name in rich]),
                "outcomes": outcome,
                "outcome_line": outcome_classes.describe(outcome),
                # The split by name, when the receipt names one plainly
                # (``split_reuse`` compares these; ``scale`` is display text).
                "split": meta["split"] if isinstance(meta.get("split"), str) and meta["split"] else None,
                # Which measurement this is: the digest of the receipt's own
                # content. An adapter's baseline copy (``heval/baseline_receipt.json``)
                # is byte for byte the receipt it copies, so a reader that
                # counts measurements counts the two once (``run_compare.outcomes``).
                "measurement": _content_digest(payload),
            })
        # A final label evaluated once, as another label: its own row, carrying
        # that label's receipt and saying so, so no console shows two
        # measurements where there was one.
        for marker in sorted(root.glob("*/" + SAME_CANDIDATE_FILE)):
            same = _load(marker)
            first = same.get("same_candidate_as") if isinstance(same, dict) else None
            at = same.get("receipt_dir") if isinstance(same, dict) else None
            # The directory that measurement wrote, which with ``final.repeats``
            # is ``label.repeat-k`` rather than the bare label.
            where = at if isinstance(at, str) and at and "/" not in at else first
            label = marker.parent.name
            measured = next((row for row in out if row["final"] and row["where"] == f"{base}/{where}"), None)
            if not isinstance(first, str) or measured is None:
                continue
            out.append({**measured, "label": label, "same_candidate_as": first,
                        "where": f"{base}/{label} (same candidate as {first}: {measured['where']})"})
    return out


def _content_digest(payload) -> str:
    """sha256 of a receipt's canonical JSON, the identity of the measurement it records."""
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _declared_split(run: Path) -> str | None:
    """The split the run's own evaluation was configured on (``task_spec.json`` run intent)."""
    spec = _load(run / "task_spec.json")
    extra = spec.get("extra") if isinstance(spec, dict) else None
    intent = extra.get("run_intent") if isinstance(extra, dict) else None
    evaluation = intent.get("evaluation") if isinstance(intent, dict) else None
    split = evaluation.get("split") if isinstance(evaluation, dict) else None
    return split if isinstance(split, str) and split else None


def split_reuse(run: Path, rows: list | None = None) -> dict:
    """Whether the held-out split is one the run practised on.

    ``held_out`` is a name for where the final receipts are, not a promise:
    AIME26 measures its final candidates on ``full_30_2026``, the same thirty
    problems every attempt was scored on, so its "held-out" score is a
    practice score. Practice splits are those of every receipt measured
    before the final evaluation (attempts, references, probes) and the split
    the run's evaluation was configured on; final splits are those of the
    held-out receipts. ``same_as_practice`` is ``True`` when every final split
    was practised on, ``False`` when none was or only some were (``shared``
    names those), and ``None`` when either side is not recorded. A reading
    only: nothing scores, gates or selects on it.
    """
    run = Path(run)
    rows = receipts(run) if rows is None else rows
    final = {row["split"] for row in rows if row.get("final") and row.get("split")}
    practice = {row["split"] for row in rows if not row.get("final") and row.get("split")}
    declared = _declared_split(run)
    if declared:
        practice.add(declared)
    shared = sorted(final & practice)
    same = None if not final or not practice else final <= practice
    if same is None:
        line = ("" if not final else
                "the split practised on is not recorded, so whether the held-out split was practised on is unknown")
    elif same:
        line = (f"held-out split {', '.join(sorted(final))} is the split the run practised on:"
                " the final score is a practice score, not a held-out one")
    elif shared:
        line = (f"held-out splits {', '.join(sorted(final))} include {', '.join(shared)},"
                " which the run practised on")
    else:
        line = (f"held-out split {', '.join(sorted(final))} differs from the practice split"
                f" {', '.join(sorted(practice))}")
    return {"final_splits": sorted(final), "practice_splits": sorted(practice), "shared": shared,
            "same_as_practice": same, "line": line}


#: The kinds under which a lease's outcome is written down.
#:
#: A lease that was held and released is ``lease``; one that never became ready
#: is ``infra_failure``. Both name the lease in ``ref``, and a reader that knew
#: only the first reported that a run which never got a machine had held no
#: lease at all -- which is the one case an operator most needs to see.
LEASE_KINDS = ("lease", "infra_failure")


def leases(run: Path) -> list:
    """Every lease outcome this run recorded, oldest first.

    Read from the ledger because that is where a lease *outcome* is written
    down. What a running run holds right now is in its host's gateway, and on
    disk in ``control/compute_leases/open`` -- but that is a successor's
    teardown list, not an accounting record: it says what to release, never
    what anything cost. A finished run's is empty, bar a release the backend
    never confirmed.

    Both a held lease and a failed one are reported. ``queued_s`` against
    ``provisioning_s`` in a failed row says which deadline ended it: a job the
    cluster never gave a machine to reads as nearly no queue time and an hour
    of "coming up", because the gateway counts an unscheduled job as
    provisioning rather than as queueing.
    """
    return [entry for entry in spend(run, limit=0)
            if entry["kind"] in LEASE_KINDS and entry["ref"].startswith("lease-")]


#: Lease states that mean the run is waiting to be given a machine (compute.backend.BackendState): asked for
#: and not yet given (``None``, before the first state), queued, or coming up.
PLACEMENT_WAITING = (None, "pending", "starting")


def _iso_seconds(value) -> float | None:
    from datetime import datetime
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError):
        return None


def _fold_placement(state: dict, row: dict) -> None:
    if row.get("type") == "resource" and isinstance(row.get("data"), dict):
        state[str(row.get("handle"))] = row["data"]


def placement(run: Path, now: float | None = None) -> dict | None:
    """The lease this run is waiting to be given a machine for, or None when it is not waiting on one.

    Read from ``compute_device.jsonl``, where the device runtime writes a ``resource`` line each time a
    lease's state changes (compute.device_runtime); the newest line of a lease is its state now. A lease
    not released whose state is still :data:`PLACEMENT_WAITING` is waiting. It waits since it was asked
    for (``created_at``): the line of the state change carries no time of its own. Only how long is said;
    what the scheduler said about it is not on disk (iea37-uiverify-202611220530 waited 25 minutes on a
    node selector no node matched, and nothing but the time showed it).
    """
    latest = _incremental_jsonl(
        Path(run) / "compute_device.jsonl",
        "placement",
        dict,
        _fold_placement,
        copy_state=dict,
        byte_filter=lambda b: b"resource" in b or b"\\u" in b,
    )
    waiting = [data for data in latest.values()
               if not data.get("released") and data.get("state") in PLACEMENT_WAITING]
    since = [(_iso_seconds(data.get("created_at")), data) for data in waiting]
    since = [(at, data) for at, data in since if at is not None]
    if not since:
        return None
    at, data = min(since, key=lambda item: item[0])
    return {"lease_id": data.get("lease_id"), "role": data.get("role"), "state": data.get("state") or "requested",
            "since": at, "waiting_s": max(0.0, (time.time() if now is None else now) - at)}


def placement_text(waiting: dict | None) -> str | None:
    """The one sentence both consoles show for a run waiting on a machine."""
    if not waiting:
        return None
    return "waiting for compute: lease %s for %s" % (waiting["state"], ago(waiting["waiting_s"]) if waiting["waiting_s"] else "0s")


def window(facts, live: bool, now: float | None = None) -> dict:
    """Where a run's window ends, and how long it is: ``{"end", "hours", "so_far"}``.

    An ended run's window ends at its last ledger row. A live run's ends now, and says so (``so_far``): its
    last row is only the last thing it did, and a run idle for half an hour has still been running for that
    half hour. A run with no ledger row yet has no window (``hours`` None), live or not.
    """
    if not live or facts.started is None:
        return {"end": facts.ended, "hours": facts.hours, "so_far": False}
    end = max(time.time() if now is None else now, facts.ended or facts.started)
    return {"end": end, "hours": (end - facts.started) / 3600.0, "so_far": True}


#: Trajectory events that each record one atomic operation of a lap.
#:
#: Two, not one. The declared operations announce themselves as
#: ``loop_step_started``; the one position no operator fills --
#: :data:`loop_structure.FRAMEWORK_OWNED_POSITION`, where the harness evaluates
#: the candidate -- leaves ``loop_framework_evaluation`` behind instead. A
#: reader of only the first sees five of the six positions and reports the
#: sixth as never reached, which on ac001-val-gepa-20261106a would have hidden
#: all four of its evaluations.
STEP_EVENTS = ("loop_step_started", "loop_framework_evaluation")
#: What one atomic operation says about itself beyond where in the cycle it ran.
#: Measured on recorded trajectories: a declared step carries ``performer`` and
#: a framework evaluation carries the ``attempt_id`` it scored.
STEPPED = ("performer", "attempt_id")
#: What a view calls the step at :data:`loop_structure.FRAMEWORK_OWNED_POSITION`.
#: Not an operation name -- no operator declares one there, which is what that
#: position means -- but both consoles must call it the same thing.
FRAMEWORK_STEP = "(harness evaluates)"
#: How many positions one lap passes through, named so a view can say "4 of 6"
#: without counting.
CYCLE_LENGTH = len(CYCLE_ORDER)
#: Why a position holds no step, in the words a view may use for it.
#:
#: ``ran`` and ``framework`` are read off the steps and off a module constant.
#: The other three are read off ``loop_started``, and ``empty`` deliberately
#: claims less than that event's ``free_positions`` field does, because that
#: field has carried two different meanings: until da6bf738 (2026-11-06 23:47)
#: it meant "no operation is accountable for this position" and after it means
#: "declared nobody, with a reason". Both agree that no operation of the
#: algorithm's sits there and nothing else, so that is all this says; the
#: reason, when ``loop_started`` recorded one, travels beside it.
VACANCIES = {
    "ran": "operations ran here",
    "framework": "the harness evaluates the candidate here",
    "agent": "the Agent acts here",
    "empty": "no operation of the algorithm's is here",
    "unreached": "declared, but no step recorded yet",
}


def _place(step_id):
    """The lap, position, index and nesting depth a step id names, or None.

    ``loop_structure.Step.id`` is ``round/N/position/index``, optionally
    prefixed by the id of the step it ran inside, so
    ``round/1/change/0/round/1/observe/0`` is one nesting. The place is read
    from the *last* ``round`` segment, and the segments before it are how deep
    in a nested loop the step sat.
    """
    parts = str(step_id or "").split("/")
    marks = [index for index, part in enumerate(parts) if part == "round"]
    if not marks or len(parts) - marks[-1] < 4:
        return None
    head = marks[-1]
    try:
        return (int(parts[head + 1]), Position(parts[head + 2]),
                int(parts[head + 3]), len(marks) - 1)
    except ValueError:
        return None


def _init_cycle() -> dict:
    return {"started": None, "finished": None, "replacements": [], "patches": [], "steps": []}


def _copy_cycle(state: dict) -> dict:
    return {
        "started": state["started"],
        "finished": state["finished"],
        "replacements": list(state["replacements"]),
        "patches": list(state["patches"]),
        "steps": list(state["steps"]),
    }


def _fold_cycle(state: dict, row: dict) -> None:
    event = str(row.get("event") or "")
    if event == "loop_started":
        if state["started"] is None:
            state["started"] = row
    elif event == "loop_finished":
        state["finished"] = row
    elif event == "loop_structure_patched":
        state["patches"].append({
            "round": _number(row.get("round")),
            "version": str(row.get("version") or ""),
            "parent": str(row.get("parent") or ""),
            "author": str(row.get("author") or ""),
            "when": clock(row.get("ts"), "%m-%d %H:%M:%S"),
            "ops": [str(op) for op in (row.get("ops") or ())]})
    elif event == "loop_structure_replaced":
        state["replacements"].append({
            "round": _number(row.get("round")),
            "version": str(row.get("version") or ""),
            "depth": _number(row.get("depth")),
            "when": clock(row.get("ts"), "%m-%d %H:%M:%S"),
            "operations": [str(name) for name in (row.get("operations") or ())]})
    elif event in STEP_EVENTS:
        place = _place(row.get("step"))
        if place is None:
            return
        lap, position, index, nested = place
        framework = event == "loop_framework_evaluation"
        state["steps"].append({
            "ts": row.get("ts"),
            "when": clock(row.get("ts"), "%m-%d %H:%M:%S"),
            "step": str(row.get("step") or ""),
            "round": lap,
            "position": position.value,
            "index": index,
            "nested": nested,
            "operation": FRAMEWORK_STEP if framework
                         else str(row.get("operation") or ""),
            "framework": framework,
            "ok": row.get("ok") is not False,
            "about": [(name, _render(row[name])) for name in STEPPED
                      if name in row and _render(row[name])]})


def cycle(run: Path) -> dict:
    """Where this run's loop has got to in the six positions, and every step taken.

    The two consoles were able to say what a run charged and what it said, and
    not what it was *doing*: an improvement loop is three blocks and the three
    connections between them (:data:`loop_structure.CYCLE_ORDER`), and a reader
    had no way to see which of the six a run was in, what was declared to
    happen at each, who carries it out, or which atomic operations have run.

    Nothing new is recorded for this. ``loop_started`` declares the shape,
    ``loop_step_started`` and ``loop_framework_evaluation`` each record one
    atomic operation and where in the cycle it sat, and ``loop_finished``
    closes it. Read from the start of the journal and not its tail, because
    ``loop_started`` is written before the first lap and is the only row that
    says what the structure was.

    A run with no loop at all answers ``configured`` false with the reason, and
    not an error or an empty table of six: an agent-driven run and a layered
    run both decide their own order, so "this run has no configured loop" is a
    true description of them rather than a failure to read one.
    Positions count only the steps of *this* loop; a step from a nested loop
    keeps its own place in the list, where its ``nested`` depth says so.
    """

    acc = _incremental_jsonl(
        Path(run) / "monitor_trajectory.jsonl",
        "cycle",
        _init_cycle,
        _fold_cycle,
        copy_state=_copy_cycle,
        byte_filter=lambda b: b"loop_" in b or b"\\u" in b,
    )
    started = acc["started"]
    finished = acc["finished"]
    replacements = list(acc["replacements"])
    patches = list(acc["patches"])
    steps = list(acc["steps"])

    if started is None:
        return {"configured": False, "steps": [], "positions": [],
                "reason": "this run's trajectory records no loop_started, so no "
                          "loop was configured for it: an agent-driven run and a "
                          "layer above one both choose their own order",
                "depth": 0, "rounds_declared": None, "rounds_run": None,
                "laps_seen": 0, "stopped": "", "finished": False,
                "at": None, "at_round": None, "at_step": None, "of": CYCLE_LENGTH,
                "operations": [], "unreached": [], "accounted": False,
                "replacements": [], "patches": []}

    own = [step for step in steps if not step["nested"]]
    free = {str(name) for name in (started.get("free_positions") or ())}
    agent = {str(name) for name in (started.get("agent_positions") or ())}
    reasons = started.get("unoccupied")
    reasons = reasons if isinstance(reasons, dict) else {}
    declared = [str(name) for name in (started.get("operations") or ())]
    last = own[-1] if own else None

    positions = []
    for order, position in enumerate(CYCLE_ORDER, start=1):
        here = [step for step in own if step["position"] == position.value]
        named = _unique(step["operation"] for step in here if not step["framework"])
        if named:
            state = "ran"
        elif position is FRAMEWORK_OWNED_POSITION:
            state = "framework"
        elif position.value in agent:
            state = "agent"
        elif position.value in free:
            state = "empty"
        else:
            state = "unreached"
        positions.append({
            "position": position.value,
            "order": order,
            "block": position.block.value if position.is_fill else "",
            "fill": position.is_fill,
            "state": state,
            "says": VACANCIES[state],
            "operations": named,
            "performers": _unique(name for step in here
                                  for key, name in step["about"] if key == "performer"),
            "reason": str(reasons.get(position.value) or ""),
            "steps": len(here),
            "laps": len({step["round"] for step in here}),
            "current": bool(last and last["position"] == position.value)})

    ran = {step["operation"] for step in steps}
    return {
        "configured": True, "reason": "",
        "depth": int(_number(started.get("depth")) or 1),
        "rounds_declared": started.get("rounds"),
        "rounds_run": None if finished is None
                      else _number(finished.get("rounds_run")),
        "laps_seen": max((step["round"] for step in own), default=0),
        "stopped": str((finished or {}).get("stopped") or ""),
        "finished": finished is not None,
        "at": last["position"] if last else None,
        "at_round": last["round"] if last else None,
        "at_step": CYCLE_ORDER.index(Position(last["position"])) + 1 if last else None,
        "of": CYCLE_LENGTH,
        "operations": declared,
        "unreached": [name for name in declared if name not in ran],
        # Whether loop_started said *why* a position holds nothing. Runs
        # launched before da6bf738 record no reasons at all, and a view
        # that showed an empty reason as "no reason given" would be making
        # a claim about the declaration that the journal cannot support.
        "accounted": bool(reasons),
        # A layer above a running loop may hand it a different structure at
        # a round boundary, so the positions above are not necessarily the
        # ones the configuration asked for. These rows are what says so.
        "replacements": replacements,
        "patches": patches,
        "positions": positions,
        "steps": steps}


def _unique(values) -> list:
    """The values in first-seen order, without repeats and without blanks."""
    out: list = []
    for value in values:
        if value and value not in out:
            out.append(value)
    return out


def chart(run: Path) -> dict:
    """The Monitor's step chart for this run: attempts, effort, best-so-far, rationales.

    Reading it costs a pass over the submission audit, the trajectory and every
    ledger of the stack, so it is recomputed only when the run's own journals
    change. A run with no scored submission answers with its status, not an error.
    """
    def compute():
        from multivac_rsi.monitoring.curves import step_chart
        try:
            result = step_chart(run)
        except (OSError, ValueError, KeyError, TypeError) as error:
            result = {"status": "unavailable", "reason": f"{type(error).__name__}: {error}"}
        if isinstance(result, dict):
            lineage = read_fork_lineage(run)
            resumed = read_resume_count(run)
            if lineage is not None or resumed > 0:
                result = dict(result)
                if lineage is not None:
                    result["fork_lineage"] = lineage
                if resumed > 0:
                    result["resume_count"] = resumed
        return result
    return _cached(_chart_files(run), "chart", compute)


def live_runs() -> set:
    """Run directories a controller process is working on right now.

    One /proc scan answers for the whole list, which is why the console asks for
    the set rather than for one run at a time.
    """
    from multivac_rsi.storage import selected_run_dirs
    try:
        return selected_run_dirs()
    except OSError:
        return set()


def owner_live_runs(facts) -> set:
    """Run directories held by a live controller according to ``control/owner.json``.

    Complements :func:`live_runs` (local ``/proc`` scan) so runs driven from another
    host sharing the same runs root still register as running. Only checks non-terminal
    runs so steady-state refreshes stay O(active).
    """
    from multivac_rsi.run_takeover import owner_verdict

    owned = set()
    for item in facts:
        state = getattr(item, "state", None)
        resumed_after_result = False
        mr_mtime = 0.0
        if state not in ("active", "unrecorded"):
            mr = item.path / "control" / "monitor_result.json"
            owner_path = item.path / "control" / "owner.json"
            if not owner_path.is_file() or getattr(item, "resume_count", 0) <= 0:
                continue
            try:
                mr_mtime = mr.stat().st_mtime if mr.is_file() else 0.0
            except OSError:
                mr_mtime = 0.0
            resumed_after_result = True
        try:
            verdict = owner_verdict(item.path)
            if verdict.get("owned") and verdict.get("reason") in ("process_alive", "heartbeat_fresh"):
                if resumed_after_result:
                    owner_doc = verdict.get("previous") or {}
                    started = _number(owner_doc.get("started_at_wall"))
                    hb = _number(owner_doc.get("heartbeat_at_wall"))
                    latest_owner_ts = max((t for t in (started, hb) if t is not None), default=0.0)
                    if latest_owner_ts <= mr_mtime:
                        continue
                owned.add(item.path.resolve())
        except OSError:
            continue
    return owned


def human(value) -> str:
    """Bytes as a short string; an unmeasured value reads as a dash."""
    if value is None:
        return "-"
    size = float(value)
    for unit in ("B", "K", "M", "G"):
        if abs(size) < 1024.0:
            return f"{size:.0f}{unit}" if unit == "B" or size >= 100 else f"{size:.1f}{unit}"
        size /= 1024.0
    return f"{size:.1f}T"


def clock(ts, fmt: str = "%m-%d %H:%M") -> str:
    """A stamp in :data:`ZONE`, whether it arrived as seconds or as ISO text.

    The ledger writes seconds and the trajectory writes ``2026-11-06T03:07:44Z``,
    and one reader shows both, so the conversion belongs here rather than in
    each console. It is UTC and not the console's own zone: the trajectory and
    the step chart are UTC already, and a console started under another TZ
    must not print a third reading of the same moment.
    """
    stamp = _stamp(ts) if isinstance(ts, str) else ts
    return time.strftime(fmt, time.gmtime(stamp)) if stamp else "-"


def ago(seconds: float) -> str:
    if not seconds:
        return "-"
    if seconds < 90:
        return f"{seconds:.0f}s"
    if seconds < 5400:
        return f"{seconds / 60:.0f}m"
    if seconds < 172800:
        return f"{seconds / 3600:.1f}h"
    return f"{seconds / 86400:.1f}d"


__all__ = ["AttemptSummaries", "FINISH_REQUEST", "OPERATOR_FINISH", "OPERATOR_STOP",
           "STOP_REQUEST", "ZONE", "attempt_summary", "attempt_summary_from_curve",
           "verdict", "ACTIVITY", "CYCLE_LENGTH", "ENVELOPE", "FIELD_CHARS", "FRAMEWORK_STEP", "NOTABLE",
           "EVALUATOR_RECEIPT", "HELD_OUT_ROOTS", "MEASURED", "RECEIPT_ROOTS", "RunFacts",
           "SCALE", "SPENT", "STEPPED", "STEP_EVENTS", "VACANCIES",
           "ago", "budget", "chart", "clock", "counts", "cycle", "highlights", "human",
           "leases", "LEASE_KINDS", "list_facts", "placement", "placement_text", "window", "fold_requests", "LLM_KINDS", "live_runs", "owner_live_runs", "narrative", "quiet_row", "FORK_LINEAGE_REL", "RESUME_HISTORY_REL", "read_facts", "read_fork_lineage", "read_resume_count",
           "receipts", "split_reuse", "spend", "stream_lines", "tail_lines"]


# ----------------------------------------------------- structure, stack, opdefs

#: Events of the stack, from every journal of a run's tree.
STACK_EVENTS = ("layer_added", "layer_removed", "stack_levels_recomputed", "child_adopted",
                "driver_claimed", "driver_transferred", "driver_released", "child_run_started",
                "child_run_finished")
#: How deep below a run its child runs are read (root, L1, L0 and one more).
TREE_DEPTH = 4


def _tree(run: Path, depth: int = TREE_DEPTH) -> list:
    """``(label, run_dir)`` for a run and its child runs, top first."""
    out = [("", run)]
    if depth <= 0:
        return out
    children = run / "children"
    try:
        names = sorted(path.name for path in children.iterdir() if (path / "run").is_dir())
    except OSError:
        names = []
    for name in names:
        for label, path in _tree(children / name / "run", depth - 1):
            out.append((name + (">" + label if label else ""), path))
    return out


def _layer_label(item) -> str:
    """One level of ``stack_levels_recomputed.layers`` as "L2 l002-946a35".

    The journal has carried these as the repr of a dict, so a string that reads
    as one is parsed (literally, never evaluated) before it is labelled.
    """
    if isinstance(item, str) and item.startswith("{"):
        import ast
        try:
            item = ast.literal_eval(item)
        except (ValueError, SyntaxError):
            return item
    if isinstance(item, dict):
        level = item.get("level")
        return (f"L{level} " if level is not None else "") + str(item.get("key") or "?")
    return str(item)


def _structure_signature(paths) -> tuple:
    """Path, size and mtime of each file, for the structure view's cache key.

    Not :func:`_signature`: that one marks a missing file ``None`` so that
    ``_cached`` can tell "nothing there yet" from a change, and a second
    definition under the same name silently replaced it module-wide.
    """
    out = []
    for path in paths:
        try:
            info = path.stat()
            out.append((str(path), info.st_size, info.st_mtime))
        except OSError:
            out.append((str(path), None, None))
    return tuple(out)


def _operations_by_position(loop: dict) -> dict:
    """position -> [(name, plugin, options digest)], from a stored structure."""
    import hashlib
    out = {}
    for position, rows in dict((loop or {}).get("positions") or {}).items():
        named = []
        for row in rows or ():
            if not isinstance(row, dict):
                continue
            options = json.dumps(row.get("options") or {}, sort_keys=True, default=str)
            named.append((str(row.get("name") or ""), str(row.get("plugin") or ""),
                          hashlib.sha256(options.encode("utf-8")).hexdigest()[:8]))
        out[str(position)] = named
    return out


def structure_diff(before: dict | None, after: dict | None) -> list:
    """What changed between two stored structures, position by position."""
    a, b = _operations_by_position(before or {}), _operations_by_position(after or {})
    changes = []
    for position in [*a, *[name for name in b if name not in a]]:
        old = {name: (plugin, options) for name, plugin, options in a.get(position, [])}
        new = {name: (plugin, options) for name, plugin, options in b.get(position, [])}
        for name in new:
            if name not in old:
                changes.append({"position": position, "change": "added", "operation": name,
                                "plugin": new[name][0]})
            elif new[name][0] != old[name][0]:
                changes.append({"position": position, "change": "plugin", "operation": name,
                                "from": old[name][0], "to": new[name][0]})
            elif new[name][1] != old[name][1]:
                changes.append({"position": position, "change": "options", "operation": name})
        for name in old:
            if name not in new:
                changes.append({"position": position, "change": "removed", "operation": name,
                                "plugin": old[name][0]})
    return changes


def _chain(run: Path) -> list:
    """The run's structure versions, each with what changed from its parent."""
    root = run / "loop/structures"
    rows = [row for row in stream_lines(root / "versions.jsonl")]
    structures = {}
    for row in rows:
        version = str(row.get("version") or "")
        structures[version] = _load(root / f"{version}.json") if version else None
    out = []
    for row in rows:
        version = str(row.get("version") or "")
        parent = str(row.get("parent") or "")
        # The chain names its parent by version; a digest is accepted too.
        parent_version = parent if parent in structures else next(
            (str(item.get("version")) for item in rows if parent and item.get("digest") == parent), "")
        out.append({"version": version, "digest": str(row.get("digest") or "")[:19],
                    "kind": str(row.get("kind") or ""), "author": str(row.get("author") or ""),
                    "round": _number(row.get("round")), "note": str(row.get("note") or ""),
                    "parent": parent_version,
                    "diff": structure_diff(structures.get(parent_version),
                                           structures.get(version)) if parent_version else []})
    return out


def structure(run: Path) -> dict:
    """How a run's loop and stack changed: what a reader needs to replay a layered run.

    Every layer of the tree (this run and its child runs) contributes its
    structure version chain, each version with its diff from the parent; the
    stack's own edits and recomputed levels give the topology over rounds;
    ``child_adopted`` and the ``driver_*`` events say who drove whom; op
    definitions come with the review each got and the leases their scripts ran
    in; refused patches come with their reason. Nothing new is recorded for
    this -- it is all already in the journals and ``loop/`` files.
    """
    tree = _tree(run)
    files = [path / name for _label, path in tree
             for name in ("monitor_trajectory.jsonl", "loop/structures/versions.jsonl",
                          "loop/opdefs/opdefs.jsonl", "loop/script_leases.jsonl", "loop/steps.jsonl")]
    key, signature = ("structure", tuple(str(path) for path in files)), _structure_signature(files)
    found = _recall(key, signature)
    if found is not _MISSING:
        return found
    layers, events, refused, defined, reviewed, patched = [], [], [], [], {}, []
    leases_run, op_rows = [], []
    for label, path in tree:
        chain = _chain(path)
        if chain:
            layers.append({"run": label or "(this run)", "versions": chain})
        for row in stream_lines(path / "monitor_trajectory.jsonl"):
            event = str(row.get("event") or "")
            where = label or "(this run)"
            when = clock(row.get("ts"), "%m-%d %H:%M:%S")
            if event in STACK_EVENTS:
                events.append({"ts": row.get("ts"), "when": when, "run": where, "event": event,
                               "round": _number(row.get("round")),
                               **{name: row[name] for name in (
                                   "child_id", "label", "version", "author", "height", "index",
                                   "level", "from", "to", "holder", "reason", "owner", "adopter",
                                   "pid", "state", "layers", "paths") if name in row}})
            elif event == "loop_patch_refused":
                refused.append({"when": when, "run": where, "round": _number(row.get("round")),
                                "author": str(row.get("author") or ""), "code": str(row.get("code") or ""),
                                "op_index": row.get("op_index"),
                                "error": str(row.get("error") or row.get("reason") or "")[:300]})
            elif event == "loop_op_defined":
                defined.append({"when": when, "run": where, "round": _number(row.get("round")),
                                "name": str(row.get("name") or ""), "ref": str(row.get("ref") or ""),
                                "kind": str(row.get("kind") or ""), "author": str(row.get("author") or ""),
                                "new": bool(row.get("new"))})
            elif event == "loop_op_reviewed":
                reviewed[str(row.get("ref") or "")] = list(row.get("flags") or [])
            elif event == "loop_structure_patched":
                patched.append({"when": when, "run": where, "round": _number(row.get("round")),
                                "version": str(row.get("version") or ""),
                                "author": str(row.get("author") or ""),
                                "ops": [str(op) for op in (row.get("ops") or ())]})
        for row in stream_lines(path / "loop/script_leases.jsonl"):
            leases_run.append({"run": label or "(this run)", **{name: row.get(name) for name in (
                "round", "definition", "lease_id", "role", "cpu", "gpu", "mem_gb", "network", "mounts",
                "phases", "exit_codes", "ok", "error")}})
        for row in stream_lines(path / "loop/steps.jsonl"):
            if not row.get("plugin"):
                continue
            place = _place(row.get("step"))
            op_rows.append({"run": label or "(this run)", "step": str(row.get("step") or ""),
                            "round": place[0] if place else None,
                            "position": place[1].value if place else "",
                            "operation": str(row.get("operation") or ""),
                            "plugin": str(row.get("plugin") or ""),
                            "definition": str(row.get("definition") or ""),
                            "structure_version": str(row.get("structure_version") or ""),
                            "options_digest": str(row.get("options_digest") or "")})
    events.sort(key=lambda item: str(item.get("ts") or ""))
    for item in defined:
        item["flags"] = reviewed.get(item["ref"])
    edits = [{"round": item.get("round"), "op": "insert" if item["event"] == "layer_added" else "remove",
              "label": item.get("label"), "child_id": item.get("child_id"),
              "version": item.get("version"), "author": item.get("author"),
              "height": item.get("height"), "when": item["when"]}
             for item in events
             if item["event"] in ("layer_added", "layer_removed") and item["run"] == "(this run)"]
    topology = [{"round": item.get("round"), "when": item["when"], "height": item.get("height"),
                 "index": item.get("index"),
                 "layers": [_layer_label(layer) for layer in (item.get("layers") or ())],
                 "paths": item.get("paths")}
                for item in events if item["event"] == "stack_levels_recomputed" and item["run"] == "(this run)"]
    drivers = [{key: item.get(key) for key in ("when", "run", "event", "round", "child_id", "from", "to",
                                               "holder", "reason", "owner", "adopter")}
               for item in events if item["event"].startswith("driver_") or item["event"] == "child_adopted"]
    result = {"layers": layers, "stack_edits": edits, "topology": topology, "drivers": drivers,
              "events": [{key: value for key, value in item.items() if key != "ts"} for item in events],
              "patches": patched, "refused": refused, "definitions": defined,
              "script_leases": leases_run, "operations": op_rows,
              "flagged": [item for item in defined if item.get("flags")]
                         + [item for item in leases_run if item.get("gpu") or (item.get("cpu") or 0) > 4
                            or item.get("mounts")]}
    return _remember(key, signature, result)
