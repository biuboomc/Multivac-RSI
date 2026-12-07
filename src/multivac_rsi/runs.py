"""The runs console: list a site's runs in a terminal, watch one, reclaim its space.

This is the interactive front end of ``multivac_rsi.storage``, and is not the Monitor
console (``multivac_rsi.monitoring.server``), which serves one run's curves over HTTP.

One screen lists every run with what drove it, what it scored and what it holds;
Enter watches one the way ``top`` watches processes; ``d`` releases one the way
``ncdu`` deletes a directory -- except that releasing goes through
``multivac_rsi.storage``, which refuses a pinned run, a run whose controller is alive,
and a run whose evidence changed within the quiet period, and which knows that a
frozen payload shared with other runs comes back only once nothing links it.

Sizes are asked for, not assumed: measuring a full volume reads every file of
every run, so the plain listing neither scans nor shows them, and ``--sizes``
(or ``z`` once open) turns them on. They then arrive while you read, starting
from what the last scan measured. ``size`` is what the run holds; ``reclaim`` is
what releasing it would actually free, and it stays a dash until the whole
volume has been attributed -- the two differ by however much the run shares with
its neighbours.

Nothing is removed without a confirmation typed here, and deleting a run asks for
its name in full.

usage: python -m multivac_rsi.runs            # list runs; no disk scan
       python -m multivac_rsi.runs --sizes   # also measure what each one holds
       python -m multivac_rsi.runs --runs-root RUNS --store STORE
"""

from __future__ import annotations

import argparse
import curses
import fcntl
import hashlib
import json
import locale
import os
import shutil
import sys
import textwrap
import threading
import time
from pathlib import Path

from multivac_rsi import storage
from multivac_rsi.runs_web import DEFAULT_PORT, ssh_session
from multivac_rsi.run_chart import area, axis, sparkline, step_samples, ticks
from multivac_rsi.run_facts import (RUNNING, STATE_INK, ZONE, AttemptSummaries, RunFacts, ago, budget,
                               chart, clock, counts, cycle, entry_line, highlights, human, leases,
                               fold_requests, list_facts, live_runs, owner_live_runs, narrative, placement, placement_text,
                               read_facts, receipts, spend, split_reuse, tail_lines)
from multivac_rsi.run_facts import window as run_window

#: How many trajectory entries the trail screen reads. Waiting collapses, so
#: this counts things that happened rather than rows that were written.
TRAIL_ENTRIES = 400
#: How many ledger entries the charges screen reads, newest last.
CHARGE_ENTRIES = 400
#: The list's state column: the longest state word (``unrecorded``) plus the
#: ``P``/``R`` marks and a space. At nine it cut ``unrecorded`` to ``unrecord``.
STATE_WIDTH = 15
#: How a collapsed run of quiet rows is marked. The palette signals nothing by
#: colour alone, so waiting carries this and the word as well as a dim attribute.
WAITED = "\u22ef"
#: How the cycle screen marks the position the loop is in, one that operations
#: have run at, and one that holds nothing. Each is a glyph *and* a word on the
#: same line, because the palette signals nothing by colour alone; they are
#: module constants because a 3.10 f-string expression may not hold an escape.
HERE = "\u25b6"
RUNG = "\u25cf"
VACANT = "\u25cb"

REFRESH_MS = 1000
#: How often the list, idle, picks up attempt summaries the worker has read.
SUMMARY_TICK_S = 3.0
#: How long the list keeps looking for a run it has just launched. The launch
#: returns before the controller has made the run directory, so the reload
#: right after it found nothing and the new run was missing until ``r``.
LAUNCH_WATCH_S = 180.0
#: Between key hints in a footer.
SEPARATOR = " \u00b7 "
#: Sort orders the list cycles through; "size" only once sizes are measured.
ORDERS = ("activity", "size", "name", "scores")
#: What a run can be grouped under; each is a field of its own facts.
GROUPS = {"none": None, "task": lambda item: item.task,
          "driver": lambda item: f"{item.harness} / {item.model}",
          "agent": lambda item: item.harness}
#: The improvement column's heading; an f-string expression may not hold an escape.
DELTA = "\u0394"
#: Distinguishes "not looked up yet" from "looked up and there is none".
_UNSET = object()
#: Where a finished scan leaves its numbers for the next console (as this process started; see
#: :func:`cache_home`, which is what the paths below are built from).
CACHE_HOME = Path(os.environ.get("XDG_CACHE_HOME") or "~/.cache").expanduser() / "multivac-rsi"
#: A volume scan starts no sooner than this after the last one finished: it reads every file of every
#: run on a shared volume, and a second "on" right after the first finished would read it all again.
SCAN_INTERVAL_S = 600.0


def cache_home() -> Path:
    """The console's own cache directory: ``multivac-rsi`` under ``XDG_CACHE_HOME`` (or ``~/.cache``).

    Never the runs root and never the store: those are a shared volume, and a console creates no file there.
    """
    return Path(os.environ.get("XDG_CACHE_HOME") or "~/.cache").expanduser() / "multivac-rsi"


def site_profiles(site: Path | None = None):
    """Every readable site profile, in the order they are searched.

    A site profile is local to its deployment and is not committed. It lives
    outside every checkout, one per machine; ``multivac_rsi.site_profile.find_profiles``
    is the resolver, and it reads a checkout's own leftover copy after the
    machine's own. The committed template is never read: it carries placeholder
    values on purpose.
    """
    from multivac_rsi.site_profile import find_profiles

    if site:
        profiles: list = [site]
    else:
        profiles, _state, _searched = find_profiles(Path(__file__).resolve().parents[2])
    for profile in profiles:
        try:
            yield json.loads(Path(profile).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue


def operator_ssh(site: Path | None = None) -> str:
    """The destination an operator's own ssh reaches this host by, if recorded.

    The console prints a tunnel command, and the running process cannot work
    out what to put in it: SSH_CONNECTION holds the address the client arrived
    on, which behind a gateway is carrier-NAT and times out when dialled again.
    The route in belongs to the deployment, so the site profile states it.
    """
    for values in site_profiles(site):
        destination = values.get("operator_ssh")
        if isinstance(destination, str) and destination:
            return destination
    return ""


def web_public_base(site: Path | None = None) -> str:
    """An explicitly configured reverse-proxy URL, otherwise ordinary SSH."""
    for values in site_profiles(site):
        base = values.get("web_public_base")
        if isinstance(base, str) and base:
            return base
    return ""


def site_roots(site: Path | None = None) -> tuple:
    """This site's runs root and object store, as its own profile records them."""
    for values in site_profiles(site):
        runs_root = values.get("runs_root")
        rsi_root = (values.get("values") or {}).get("rsi_root")
        if runs_root and rsi_root:
            # The store is where every run config puts it: {site:rsi_root}/artifact_objects.
            return Path(runs_root), Path(rsi_root) / "artifact_objects"
    return None, None


def open_browser(url: str) -> None:
    """Open the page where there is a browser to open it in.

    A control host usually has none, and the page is reached through a tunnel
    from the machine that does, so failing to open one is not a failure.
    """
    if ssh_session():
        return
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
            or os.environ.get("BROWSER") or sys.platform in ("darwin", "win32")):
        return
    import webbrowser
    try:
        webbrowser.open(url)
    except Exception:  # noqa: BLE001 - a missing browser must not end the console
        pass


def _pair_key(runs_root: Path, store: Path) -> str:
    return hashlib.sha256(f"{Path(runs_root).resolve()}\0{Path(store).resolve()}".encode()).hexdigest()[:16]


def cache_path(runs_root: Path, store: Path) -> Path:
    """One cache file per (runs root, store) pair."""
    return cache_home() / f"sizes-{_pair_key(runs_root, store)}.json"


def lock_path(runs_root: Path, store: Path) -> Path:
    """The lock a volume scan of this (runs root, store) pair holds while it runs, beside :func:`cache_path`.

    Built by the same rule whether or not a console was given a cache file, so two consoles -- the terminal
    one and a web one, two processes -- always meet at the same lock.
    """
    return cache_home() / f"sizes-{_pair_key(runs_root, store)}.lock"


def _hold(path: Path):
    """An open file holding an exclusive lock on ``path``, or None when another process holds it.

    OSError when the lock cannot be taken for any other reason -- a cache directory that cannot be written,
    a file system without locks. That is not another console, and :meth:`ScanGuard.start` says which it is.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    except OSError:
        handle.close()
        raise
    return handle


def load_sizes(path: Path) -> dict:
    """The last scan's numbers, or empty when there is nothing usable."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict) or not isinstance(raw.get("total"), dict):
        return {}
    return raw


def save_sizes(path: Path, payload: dict) -> None:
    """Leave the numbers for the next console; losing them is not an error."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps(payload), encoding="utf-8")
        temporary.replace(path)
    except OSError:
        pass


class SizeScan(threading.Thread):
    """Measure runs one at a time, publishing each as it lands.

    The exclusive share of the object store is only known once every run has
    been walked, so ``reclaim`` appears for all runs at the end rather than one
    by one. ``total`` appears per run immediately.
    """

    def __init__(self, runs_root: Path, store: Path, *, cache: Path | None = None, hold=None):
        super().__init__(daemon=True)
        self.runs_root, self.store = Path(runs_root), Path(store)
        self.cache = cache
        #: The lock file this scan holds (:class:`ScanGuard`); released when the scan ends, however it ends.
        self.hold = hold
        #: When the scan measured every run; None while it runs, and for a scan stopped part way.
        self.completed_at: float | None = None
        self.lock = threading.Lock()
        self.total: dict[str, int] = {}
        self.reclaim: dict[str, int] = {}
        self.store_summary: dict = {}
        self.done = 0
        self.planned = 0
        self.indexed = False
        self.error = ""
        self.finished = False
        self.stopped = threading.Event()

    def run(self) -> None:
        try:
            index = storage.store_index(self.store)
            runs = sorted(path for path in self.runs_root.iterdir() if path.is_dir())
            with self.lock:
                self.planned = len(runs)
                objects = self.store / "objects"
                self.indexed = True
                self.store_summary = {"objects": sum(1 for _ in objects.iterdir()) if objects.is_dir() else 0,
                                      "bytes": sum(size for _sha, size, _path in index.values())}
            usage = {}
            for run in runs:
                if self.stopped.is_set():
                    return  # asked to stop: partial numbers are not worth remembering
                measured = storage.run_usage(run, index)
                usage[run.name] = measured
                with self.lock:
                    self.total[run.name] = measured["total_bytes"]
                    self.done += 1
            split = storage.attribute(usage, index)
            with self.lock:
                for name, measured in usage.items():
                    self.reclaim[name] = measured["run_unique_bytes"] + split["exclusive"][name]
                self.store_summary["unlinked_bytes"] = sum(
                    size for key, (_sha, size, _path) in index.items() if key not in split["linked"])
                self.store_summary["shared_bytes"] = split["shared_bytes"]
                measured = {"measured_at": time.time(), "total": dict(self.total),
                            "reclaim": dict(self.reclaim), "store": dict(self.store_summary)}
            if self.cache is not None:
                save_sizes(self.cache, measured)
            with self.lock:
                self.completed_at = measured["measured_at"]
        except OSError as error:
            with self.lock:
                self.error = str(error)
        finally:
            with self.lock:
                self.finished = True
            if self.hold is not None:
                try:
                    fcntl.flock(self.hold.fileno(), fcntl.LOCK_UN)
                    self.hold.close()
                except (OSError, ValueError):
                    pass

    def apply_to(self, facts: list[RunFacts]) -> None:
        with self.lock:
            for item in facts:
                item.total_bytes = self.total.get(item.name, item.total_bytes)
                item.reclaim_bytes = self.reclaim.get(item.name, item.reclaim_bytes)

    def progress(self) -> str:
        """Which phase the scan is in; indexing the store comes first and is silent."""
        with self.lock:
            if self.error:
                return "scan failed: " + self.error[:40]
            if self.finished:
                return ""
            if not self.indexed:
                return "indexing store"
            if self.done < self.planned:
                return f"sizing {self.done}/{self.planned}"
            return "attributing shared payloads"

    def summary(self) -> dict:
        with self.lock:
            return dict(self.store_summary)


class ScanGuard:
    """Whether a volume scan may start now: at most one at a time, and not again within 10 minutes.

    * In this process, a scan whose thread is still alive -- even one asked to stop and not yet out -- is
      the scan; asking again starts nothing.
    * Across processes (the terminal console and a web one), a scan holds a lock file in the console's
      cache directory (:func:`lock_path`); when another process holds it, nothing starts here.
    * A scan that measured every run less than :data:`SCAN_INTERVAL_S` ago -- this process's, or the one
      the cache file remembers -- is not repeated; its numbers are the answer.
    """

    def __init__(self, runs_root: Path, store: Path, *, cache: Path | None = None, scan_class=None,
                 clock=time.time, interval_s: float = SCAN_INTERVAL_S):
        self.runs_root, self.store, self.cache = Path(runs_root), Path(store), cache
        self.scan_class = scan_class or SizeScan
        self.clock, self.interval_s = clock, interval_s
        #: The latest scan this process started, running or not.
        self.last = None

    def start(self) -> tuple:
        """``(scan, note)``: the scan to show -- one started now, one still running, or the last one when it
        is recent -- or None, and what to tell the operator."""
        last = self.last
        if last is not None and last.is_alive():
            # Asked to stop and asked again before it got out: let it carry on.
            last.stopped.clear()
            return last, "measuring"
        ended = [stamp for stamp in ((last.completed_at if last is not None else None),
                                     (load_sizes(self.cache).get("measured_at") if self.cache else None))
                 if isinstance(stamp, (int, float))]
        if ended and self.clock() - max(ended) < self.interval_s:
            minutes = max(0.0, (self.clock() - max(ended)) / 60.0)
            note = (f"measured {minutes:.0f} min ago; not measuring again within "
                    f"{self.interval_s / 60.0:.0f} min")
            return (last if last is not None and last.completed_at == max(ended) else None), note
        try:
            hold = _hold(lock_path(self.runs_root, self.store))
        except OSError as error:
            # Not another console: sent to look for one, an operator whose cache cannot be written finds none.
            return None, ("not measuring: the scan lock cannot be taken in this console's cache directory ("
                          + (error.strerror or type(error).__name__) + ")")
        if hold is None:
            return None, "another console is measuring this volume"
        scan = self.scan_class(self.runs_root, self.store, cache=self.cache, hold=hold)
        self.last = scan
        scan.start()
        return scan, "measuring"


def fit_hints(parts, width: int) -> str:
    """Join key hints with the separator, dropping the least useful to fit.

    The footer is cut to the terminal's width, and it had grown to 237
    characters: ``o desk`` needed a 190-column terminal to be on screen at
    all, so a key nobody could see was a key nobody had. ``parts`` is in
    falling order of usefulness, and what does not fit is replaced by ``...``
    rather than sliced through the middle of a hint.

    An empty or ``None`` part is skipped, so a caller can offer one
    conditionally without building the list twice.
    """
    parts = [str(part) for part in parts if part]
    room = max(0, int(width))
    kept: list[str] = []
    for part in parts:
        candidate = kept + [part]
        length = len(SEPARATOR.join(candidate))
        rest = len(SEPARATOR) + 3 if len(candidate) < len(parts) else 0
        if length + rest > room:
            break
        kept.append(part)
    if len(kept) < len(parts):
        kept.append("...")
    return SEPARATOR.join(kept)[:room]


def child_choices(parent: Path, found) -> list:
    """One line per child a run can be descended into: its number, then its id.

    The id is the one ``child_runs.child_run_id`` gives, which is also what the
    page's journal view takes, so the two consoles name a child the same way.
    """
    from multivac_rsi.child_runs import child_run_id
    return [f"  {index:>2}  {child_run_id(parent, child)}" for index, child in enumerate(found, 1)]


#: The README's eight colours (docs/assets/readme), and the only ones this console draws in.
EIGHT = {"night": "#1B2C56", "mid": "#243D6C", "steel": "#4D7298", "mist": "#93A8C7",
         "sky": "#B5D2EC", "ochre": "#C89F32", "gold": "#F2C94C", "cream": "#F3EAD0"}


def thousandths(colour: str) -> tuple:
    """``#rrggbb`` as curses' ``init_color`` takes it: each channel out of 1000."""
    value = colour.lstrip("#")
    return tuple(round(int(value[i:i + 2], 16) * 1000 / 255) for i in (0, 2, 4))


def xterm_rgb(index: int) -> tuple:
    """The colour xterm's 256-colour palette gives ``index`` (16 and up: the 6x6x6 cube, then the greys)."""
    if index >= 232:
        grey = 8 + 10 * (index - 232)
        return grey, grey, grey
    levels = (0, 95, 135, 175, 215, 255)
    index -= 16
    return levels[index // 36], levels[index // 6 % 6], levels[index % 6]


def nearest_xterm(colour: str) -> int:
    """The xterm-256 index nearest ``colour``, from 16 up: 0-15 are whatever the user's theme made them."""
    value = colour.lstrip("#")
    wanted = tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))
    return min(range(16, 256), key=lambda index: sum((a - b) ** 2 for a, b in zip(xterm_rgb(index), wanted)))


class Palette:
    """Named inks in the README's eight colours, and the same names as plain attributes where there are none.

    A terminal that can define colours is given the eight themselves; a 256-colour one the nearest xterm
    entries; an 8-colour one, ``NO_COLOR``, ``TERM=dumb`` or a terminal with no colour gets no colour pair at
    all, only bold and dim. Every distinction the screen makes survives that: a place recorded or inferred is
    a glyph and a word, a direction an arrow, and what failed is bold and says so. Nothing is signalled by
    colour alone, and there is no red or green to signal it with.
    """

    NAMES = ("head", "good", "warn", "bad", "accent", "muted", "observe", "change", "experiment")
    #: Which of the eight each ink is. The three blocks: observe sky, change gold, experiment cream.
    COLOURS = {"head": "cream", "good": "gold", "warn": "ochre", "bad": "cream", "accent": "gold",
               "muted": "mist", "observe": "sky", "change": "gold", "experiment": "cream"}
    #: Inks drawn bold whatever the terminal can do: a failure is told by weight and words, not hue.
    BOLD = frozenset({"bad"})

    def __init__(self, environ=None):
        environ = os.environ if environ is None else environ
        self.pairs = {}
        #: How the colours were made: none, attributes (bold and dim only), defined, or xterm-256.
        self.mode = "none"
        if environ.get("TERM") == "dumb":
            return
        try:
            if not curses.has_colors():
                return
            # Even with no colour wanted: without these, curses' pair 0 is white on black and every line is
            # drawn as ESC[37m/ESC[40m (seen through a pty, NO_COLOR=1 on xterm-256color) instead of in the
            # terminal's own colours.
            curses.start_color()
            curses.use_default_colors()
            if environ.get("NO_COLOR"):
                return
            slots = self._slots()
            if slots is None:
                self.mode = "attributes"
                return
            for index, name in enumerate(self.NAMES, start=1):
                curses.init_pair(index, slots[self.COLOURS[name]], -1)
                self.pairs[name] = curses.color_pair(index)
        except curses.error:
            self.pairs, self.mode = {}, "none"

    def _slots(self) -> dict | None:
        """Each of the eight's colour number, or None where the terminal has no room for them."""
        count = curses.COLORS
        if curses.can_change_color() and count >= 16:
            # Above the sixteen a theme sets where there is room; otherwise the bright eight.
            first = 16 if count >= 16 + len(EIGHT) else count - len(EIGHT)
            slots = {}
            for offset, (name, colour) in enumerate(EIGHT.items()):
                curses.init_color(first + offset, *thousandths(colour))
                slots[name] = first + offset
            self.mode = "defined"
            return slots
        if count >= 256:
            self.mode = "xterm-256"
            return {name: nearest_xterm(colour) for name, colour in EIGHT.items()}
        return None

    def __call__(self, name: str = "", attr: int = 0) -> int:
        return self.pairs.get(name, 0) | attr | (curses.A_BOLD if name in self.BOLD else 0)


class Glyphs:
    """Whether the screen is drawn in ASCII: a terminal whose encoding is not UTF-8 cannot draw the rules,
    bars and arrows, and showed them as question marks."""

    ascii = False


def unicode_terminal(encoding: str | None = None) -> bool:
    """Whether the locale's encoding (or ``encoding``) is UTF-8, so the console's glyphs can be drawn."""
    name = (encoding if encoding is not None else locale.getpreferredencoding(False)) or ""
    return name.lower().replace("-", "").replace("_", "").startswith("utf8")


#: What each glyph the console draws becomes in ASCII. The bars go through `` .:-=+*#``; a place the platform
#: recorded keeps ``|`` and one a rule inferred ``:``, so the difference survives without colour or Unicode.
ASCII_GLYPHS = str.maketrans({
    "\u2500": "-", "\u2502": "|", "\u2506": ":", "\u2570": "`", "\u2577": "'", "\u00b7": ".",
    "\u2191": "^", "\u2193": "v", "\u2013": "-", "\u2014": "-", "\u2026": "...", "\u2192": "->",
    "\u2190": "<-", "\u2605": "*", "\u25cf": "*", "\u25c9": "( )", "\u0394": "d", "\u2591": ".",
    "\u2581": ".", "\u2582": ":", "\u2583": "-", "\u2584": "=", "\u2585": "+", "\u2586": "*",
    "\u2587": "#", "\u2588": "#",
})


def ascii_text(text: str) -> str:
    """``text`` in ASCII: the console's glyphs by :data:`ASCII_GLYPHS`, anything else as ``?``."""
    return text.translate(ASCII_GLYPHS).encode("ascii", "replace").decode("ascii")


#: Characters curses would act on rather than draw. A ledger note holding a
#: newline continued on the next screen line at column 0, under the line drawn
#: there, which is how the recent pane came to read "Co20:27:44 child_run".
_CONTROL = {code: " " for code in (*range(0, 32), 127)}


#: Where a number would be and there is none (a best with no scored attempt).
NO_VALUE = "\u2014"
#: The last cell of a line :func:`put` cut short.
CUT = "\u2026"


def cut_mark() -> str:
    """:data:`CUT`, or ``~`` in ASCII (where the ellipsis would become three cells)."""
    return "~" if Glyphs.ascii else CUT


def put(window, y: int, x: int, text: str, attr: int = 0) -> None:
    """Write clipped to the window; the bottom-right cell would otherwise raise.

    Control characters are drawn as spaces: one line of text stays one line. A line cut short ends in
    :data:`CUT` (``~`` in ASCII), so a cut line never reads as a whole one; trailing spaces cut off are
    padding and get no mark.
    """
    height, width = window.getmaxyx()
    if not 0 <= y < height or x >= width:
        return
    text = str(text).translate(_CONTROL)
    if Glyphs.ascii:
        text = ascii_text(text)
    room = max(0, width - x - 1)
    if 0 < room < len(text.rstrip()):
        text = text[:room - 1] + cut_mark()
    try:
        window.addnstr(y, x, text, room, attr)
    except curses.error:
        pass


#: From this many columns a run's screen sets its step chart beside what the run did; narrower, above it.
SIDE_BY_SIDE = 100


class Region:
    """Columns ``x0 .. x0 + width`` of a window, drawn into as if they were the whole of it.

    :func:`put` clips to the region's own width, so a line written into the left never runs into the
    right."""

    def __init__(self, window, x0: int, width: int):
        self.window, self.x0, self.width = window, x0, max(0, width)

    def getmaxyx(self):
        return self.window.getmaxyx()[0], self.width

    def addnstr(self, y, x, text, n, attr=0):
        self.window.addnstr(y, self.x0 + x, text, max(0, min(n, self.width - x - 1)), attr)


def put_pieces(window, y: int, x: int, pieces) -> int:
    """Write ``(text, attr)`` pieces one after another from ``x``; returns the column after the last.

    Each piece starts where the one before it ended as drawn, so a glyph that is wider in ASCII (``( )``
    for the ring) moves what follows it rather than being written over."""
    for text, attr in pieces:
        put(window, y, x, text, attr)
        x += len(ascii_text(str(text)) if Glyphs.ascii else str(text))
    return x


#: The census bar's glyph; an f-string expression may not hold an escape, so
#: the character is named here rather than written inside the format string.
BLOCK = "\u2588"
#: The separator between the parts of one line, for the same reason: an
#: f-string expression may not hold an escape.
DOT = "\u00b7"
#: The envelope every trajectory row carries. The journal screen prints it
#: once, at the head of the row, rather than again among the row's own fields.
JOURNAL_ENVELOPE = ("ts", "event", "schema", "ok")


def figure(value) -> str:
    """A measured number as a column, or a dash where there is none.

    A comparison's columns are all optional -- a run with no reference has no
    gain, a run that never beat its start has no candidate of its own -- and a
    zero in such a column would be a claim nobody measured.
    """
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return "-"
    return f"{value:.6g}"


def tick_labels(top: float, bottom: float, least: int = 4, most: int = 10) -> tuple:
    """The value axis's two labels, told apart.

    Both were printed to four significant digits, so a run whose best and lowest scores agree in those four
    showed ``0.4`` at the top and ``0.4`` at the bottom of a curve that plainly moved. Digits are added one at a
    time until the two differ, up to ``most``; two values that are really equal get one label, at the top.
    """
    if top == bottom:
        return f"{top:.{least}g}", ""
    for digits in range(least, most + 1):
        upper, lower = f"{top:.{digits}g}", f"{bottom:.{digits}g}"
        if upper != lower:
            break
    return upper, lower


def field_text(value) -> str:
    """One field of a journal row as a line of text, without interpreting it.

    Deliberately not ``run_facts``' own renderer: that one is for a summary
    line and flattens a mapping into ``key=value`` pairs. Here the row is being
    shown as it was written, so a structure stays JSON and a reader can tell
    a list of one from a string.
    """
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def score_text(facts: RunFacts) -> str:
    """The scored column: the step chart's attempts and best once it is read.

    That is the same attempt set and the same best as the run's own screen, in
    the direction the task declares. Before the summary lands, or for a run
    that declares no direction, it is the count and the range, which claims
    no direction at all.
    """
    summary = facts.attempts
    if summary and summary.get("attempts"):
        if summary.get("best") is not None:
            arrow = "\u2193" if summary.get("direction") == "minimize" else "\u2191"
            return f"{summary['attempts']} best {summary['best']:.4g}{arrow}"
        return f"{summary['attempts']} scored"
    if not facts.scores:
        return "0"
    if len(facts.scores) == 1:
        return f"1 @{facts.scores[0]:.4g}"
    return f"{len(facts.scores)} {min(facts.scores):.4g}…{max(facts.scores):.4g}"


#: The list's columns and their widths, in the order they are drawn.
COLUMN_WIDTHS = {"run": 34, "task": 22, "driver": 26, "L": 3, "state": STATE_WIDTH, "started": 13,
                 "h": 6, "scored": 16, "trend": 10, "best": 16}
FULL_COLUMNS = ("run", "task", "driver", "L", "state", "started", "h", "scored", "trend")


def list_columns(width: int) -> tuple:
    """The list's columns that fit ``width``: every one from 120 up; below that the task goes first and then
    the start time; below 80 only the run, its state and its best."""
    if width < 80:
        return ("run", "state", "best")
    if width >= 120:
        return FULL_COLUMNS
    without_task = tuple(name for name in FULL_COLUMNS if name != "task")
    if sum(COLUMN_WIDTHS[name] for name in without_task) < width:
        return without_task
    return tuple(name for name in without_task if name != "started")


def column_heading(name: str) -> str:
    size = COLUMN_WIDTHS[name]
    if name == "L":
        return f"{'L':>2} "
    if name == "h":
        return f"{'h':>5} "
    return f"{('started ' + ZONE) if name == 'started' else name:<{size}}"


#: How a place on the loop is known, as a mark that needs no colour (plan §六.2).
KNOWN_MARK = {"recorded": "\u2502 recorded", "matched": "\u2502 matched", "defined": "\u2502 by definition",
              "inferred": "\u2506 inferred"}


def ring_text(ring: dict | None) -> tuple:
    """(the ring glyph and block, how it is known) for a card's ``ring``."""
    if not ring or not ring.get("block"):
        return "\u25c9 -", "  no place"
    return f"\u25c9 {ring['block']}", KNOWN_MARK.get(ring.get("how_known"), "  " + str(ring.get("how_known")))


def step_bar(steps, direction, width: int) -> str:
    """The best-so-far line of a card's ``steps`` as one line, higher meaning better either way."""
    values = [point[1] for point in steps or () if isinstance(point, (list, tuple)) and len(point) == 2]
    if direction == "minimize":
        values = [-value for value in values if isinstance(value, (int, float))]
    return sparkline(values, width)


def budget_bar(tokens: dict | None, width: int) -> str:
    """Tokens spent, as a bar of the declared cap where one is declared, else just the count."""
    tokens = tokens or {}
    spent, limit = tokens.get("spent"), tokens.get("limit")
    if not isinstance(spent, (int, float)):
        return "tokens -"
    if not limit:
        return f"{spent / 1e6:.1f}M tok"
    filled = max(0, min(width, round(width * spent / limit)))
    return "\u2588" * filled + "\u2591" * (width - filled) + f" {spent / 1e6:.3g}M/{limit / 1e6:.3g}M"


def card_lines(card: dict, width: int) -> list:
    """A running run as the list draws it: one line from 120 columns, two from 80 (plan §六.1).

    Each line is ``(text, ring_at, ring_text)``: where the ring glyph and its block sit, so it can be drawn
    in its block's colour over the line.
    """
    ring, known = ring_text(card.get("ring"))
    lap = card.get("ring", {}).get("lap") if card.get("ring") and card["ring"].get("lap") is not None else card.get("lap")
    arrow = "\u2193" if card.get("direction") == "minimize" else "\u2191" if card.get("direction") == "maximize" else ""
    best = ("reading\u2026" if not card.get("summarised") else "no score yet" if card.get("best") is None
            else f"best {card['best']:.4g}{arrow}")
    last = (card.get("last") or {}).get("text") or ""
    name = f"{str(card.get('run'))[:27]:<28}"
    head = f"{name} {ring:<12} {known:<12} lap {lap if lap is not None else '-'!s:<3}"
    tail = f"{best:<13} {step_bar(card.get('steps'), card.get('direction'), 8):<8} " \
           f"{budget_bar(card.get('tokens'), 8):<18}"
    at = len(name) + 1
    if width >= 120:
        text = f"{head} {tail} "
        return [(text + last[:max(0, width - len(text) - 1)], at, ring)]
    text = "   " + tail + " "
    return [(head, at, ring), (text + last[:max(0, width - len(text) - 1)], None, "")]


class Volume:
    """A volume's own numbers, read away from the drawing path.

    ``shutil.disk_usage`` is one ``statvfs``, which on a shared network volume
    can block for a long time and can fail outright. Inside a redraw that froze
    a console and then ended it with a traceback over the screen. Here the
    answer is sampled by a worker at most every ``every_s``, the last good one
    is kept, and a stalled sample leaves the screen drawing.
    """

    def __init__(self, path: Path, every_s: float = 10.0):
        self.path, self.every_s = Path(path), float(every_s)
        self._usage = None
        self._unreadable = ""
        self._at = 0.0
        self._worker = None
        self._lock = threading.Lock()

    def read(self):
        """The last good usage and why the last sample failed, starting one if due."""
        with self._lock:
            due = (time.monotonic() - self._at) >= self.every_s
            busy = self._worker is not None and self._worker.is_alive()
            if due and not busy:
                self._worker = threading.Thread(target=self._sample, daemon=True)
                self._worker.start()
            return self._usage, self._unreadable

    def _sample(self) -> None:
        try:
            usage, unreadable = shutil.disk_usage(self.path), ""
        except OSError as problem:
            usage, unreadable = None, type(problem).__name__
        with self._lock:
            self._at = time.monotonic()
            if usage is not None:
                self._usage, self._unreadable = usage, ""
            else:
                self._unreadable = unreadable


class Console:
    """The screen, its selection, and the actions reachable from it."""

    def __init__(self, runs_root: Path, store: Path, *, quiet_s: float, cache: Path | None = None,
                 sizes: bool = False, web_release: bool = False, web_launch: bool = False,
                 web_port: int = 0, operator_ssh: str = "", public_base: str = ""):
        self.runs_root, self.store = Path(runs_root), Path(store)
        #: The runs volume, sampled off the drawing path.
        self.volume = Volume(self.store)
        #: The web console this one opened, while it is open.
        self.web = None
        #: The site a launch acts on, looked up once when first needed.
        self._site = _UNSET
        #: The task roll-up, computed by a worker when the screen is asked for (run_compare.TaskRollup):
        #: run inside the key loop it froze the console for 184 s on a cold cache.
        from multivac_rsi.run_compare import TaskRollup
        self.rollups = TaskRollup()
        #: Whether ``w`` opens a page that may reclaim storage.
        self.web_release = bool(web_release)
        #: Whether ``w`` opens a page that may start and stop runs.
        self.web_launch = bool(web_launch)
        #: The port ``w`` asks for; a fixed one keeps a tunnel usable across sessions.
        self.web_port = int(web_port)
        #: How an operator reaches this host, so the tunnel command is runnable.
        self.operator_ssh = str(operator_ssh)
        #: How a browser reaches a port of this host, when something fronts it.
        self.public_base = str(public_base)
        self.quiet_s = quiet_s
        self.cache = cache
        self.show_sizes = sizes
        self.remembered = load_sizes(cache) if (cache and sizes) else {}
        self.facts: list[RunFacts] = []
        self.live: set = set()
        self.order = "activity"
        self.group = "none"
        self.filter = ""
        #: The runs picked for comparison, by name. Names and not facts, because
        #: a reload replaces every RunFacts object this console holds.
        self.picked: set = set()
        self.cursor = 0
        self.offset = 0
        self.message = ""
        #: The step chart's summary of each run, read off the drawing path.
        self.summaries = AttemptSummaries()
        #: A run launched from here that the list has not seen yet, and until when to look.
        self.expecting: tuple | None = None
        self.scan: SizeScan | None = None
        #: Decides whether a scan may start (one at a time, here and in a web console; 10 minutes apart).
        self.guard = ScanGuard(self.runs_root, self.store, cache=self.cache)
        #: What the guard said the last time sizes were asked for.
        self.scan_note = ""
        # Replaced with a Palette once curses has a terminal; until then every
        # name resolves to its plain attribute, which is what a pipe or a test gets.
        self.ink = lambda name="", attr=0: attr
        #: The activity feeds (multivac_rsi.activity.feed) the running runs' cards read, started when one runs.
        self._feeds = None
        #: One card per running run (runs_web.card), rebuilt on a reload and on the summary tick.
        self.cards: list = []
        self.reload()

    # Data ------------------------------------------------------------------

    def reload(self) -> None:
        self.facts = list_facts(self.runs_root)
        self.live = live_runs() | owner_live_runs(self.facts)
        # Start from what the last scan measured, so the columns are not empty
        # for the tens of minutes a fresh pass over a full volume takes.
        for item in self.facts:
            item.total_bytes = (self.remembered.get("total") or {}).get(item.name)
            item.reclaim_bytes = (self.remembered.get("reclaim") or {}).get(item.name)
        if self.show_sizes and (self.scan is None or self.scan.finished):
            scan, self.scan_note = self.guard.start()
            if scan is not None:
                self.scan = scan
        # A pick of a run that is gone is not a pick. list_facts is a directory
        # walk, so a name missing from it means the run directory is missing --
        # released with `delete`, most likely from this console a moment ago.
        self.picked &= {item.name for item in self.facts}
        self.summaries.apply_to(self.facts)
        self.resort()
        self.refresh_cards()

    def activity(self):
        """The activity feeds, read by their own thread; started on first use."""
        if self._feeds is None:
            from multivac_rsi.activity.feed import Feeds
            self._feeds = Feeds()
            self._feeds.start()
        return self._feeds

    def refresh_cards(self) -> None:
        """The cards of the runs a controller is working on: the web overview's, from the same function, so
        the two consoles name one place on the ring and one last step. Nothing running reads nothing."""
        running = [item for item in self.facts if self.is_live(item)]
        if not running:
            self.cards = []
            return
        from multivac_rsi.runs_web import card
        feeds = self.activity()
        self.cards = [card(item, feeds) for item in running]

    def close(self) -> None:
        """Stop the feeds' reader, if one was started."""
        if self._feeds is not None:
            self._feeds.stop()
            self._feeds = None

    def measure(self, on: bool) -> None:
        """Turn the size columns on or off, starting or stopping the scan with them."""
        self.show_sizes = on
        if on:
            self.remembered = load_sizes(self.cache) if self.cache else {}
            self.scan_note = ""
            self.reload()
            self.message = ("measuring; the columns fill in as runs are counted"
                            if self.scan_note == "measuring" else self.scan_note or "sizes on")
            return
        if self.scan is not None and not self.scan.finished:
            self.scan.stopped.set()
        self.scan = None
        for item in self.facts:
            item.total_bytes = item.reclaim_bytes = None
        if self.order == "size":
            self.order = "activity"
        self.message = "sizes off; nothing is reading the disk"

    # Lifecycle -------------------------------------------------------------

    def site(self):
        """The site a launch acts on, found once; absent is not an error here."""
        if self._site is _UNSET:
            from multivac_rsi.run_control import ControlError, site_profile
            try:
                self._site = site_profile()
            except ControlError:
                self._site = None
        return self._site

    def start_run(self, window) -> None:
        """Launch a run: name the example, name the run, check, then confirm.

        The check writes the bound configuration and runs the plugin check
        without starting a controller, so the confirmation is asked after the
        configuration has been proved rather than before.
        """
        from multivac_rsi.run_control import ControlError, examples, launch
        found = self.site()
        if found is None:
            self.message = "no site profile, so there is nothing to launch on"
            return
        site_path, site = found
        example = self.ask(window, "example (tab is not completion; type the name):")
        if example not in examples():
            self.message = "cancelled" if not example else f"unknown run config {example!r}"
            return
        run_id = self.ask(window, f"{example} — new run id:")
        if not run_id:
            self.message = "cancelled"
            return
        patches = [name for name in
                   self.ask(window, "config fragments, comma separated (empty for none):").split(",")
                   if name.strip()]
        # scripts/launch_example.py takes --parent-run and --from-node, and
        # run_control.launch has always passed both on. The console asked for
        # neither, so a continuation could be started by hand and not from here.
        # An empty answer is no answer: launch is handed None, never "".
        parent = self.ask(window, "continue a finished generation"
                                  " (its run id, empty for none):").strip() or None
        node = self.ask(window, "start from a recorded node"
                                " (RUN[:NODE], empty for the beginning):").strip() or None
        try:
            self.message = "checking; this snapshots the committed tree first"
            self.draw_list(window)
            curses.doupdate()
            checked = launch(site_path, site, example, run_id,
                             patches=tuple(name.strip() for name in patches),
                             parent_run=parent, from_node=node, check_only=True)
        except ControlError as error:
            self.message = f"refused: {error}"
            return
        if not checked.get("check_ok"):
            said = checked.get("check_tail") or []
            if checked.get("failure_stage"):
                said = [f"{checked['failure_stage']}: {checked.get('error') or ''}".strip()]
            self.message = (f"check failed for {run_id}; nothing started and the run id is free: "
                            + " / ".join(said or ["no output"]))
            return
        if self.ask(window, f"check passed — launch {run_id}? [yes/no]:") != "yes":
            self.message = "cancelled; nothing was recorded, so the run id is still free"
            return
        try:
            started = launch(site_path, site, example, run_id,
                             patches=tuple(name.strip() for name in patches),
                             parent_run=parent, from_node=node)
        except ControlError as error:
            self.message = f"refused: {error}"
            return
        self.message = f"launched {run_id}" + (f" (pid {started['pid']})" if started.get("pid") else "")
        self.expecting = (run_id, time.time() + LAUNCH_WATCH_S)
        self.reload()
        self.look_for_launch()

    def look_for_launch(self) -> None:
        """Reload until the run just launched is listed, then put the cursor on it.

        The controller makes its run directory a moment after the launch has
        returned, so one reload right after it does not find it; the list then
        showed the old rows, and a stop typed against what looked like the new
        run went to whichever row the cursor was on.
        """
        if self.expecting is None:
            return
        name, until = self.expecting
        if not any(item.name == name for item in self.facts):
            if time.time() > until:
                self.expecting = None
                self.message = f"{name} has not appeared under the runs root; press r to look again"
                return
            self.reload()
        for index, row in enumerate(self.shown):
            if row[0] == "run" and row[1].name == name:
                self.cursor = index
                self.expecting = None
                self.message = f"{name} is listed"
                return

    def refuse(self, message: str) -> None:
        """Say why nothing was asked, and drop what was typed ahead for the question.

        A key that opens a prompt is usually followed straight away by the
        answer. When the prompt is refused instead, those keystrokes reached
        the list as shortcuts: a run name typed for a stop that was never asked
        toggled the grouping and sorted the list.
        """
        self.message = message
        try:
            curses.flushinp()
        except curses.error:
            pass

    def stop_run(self, window, facts: RunFacts) -> None:
        from multivac_rsi.run_control import ControlError, controller, stop
        found = self.site()
        if found is None:
            self.refuse("no site profile, so no controller was recorded")
            return
        _path, site = found
        state = controller(site, facts.name)
        if not state["recorded"]:
            self.refuse(f"no controller was recorded for {facts.name}; nothing was asked")
            return
        if not state["alive"]:
            self.refuse(f"the controller for {facts.name} is already gone; nothing was asked")
            return
        if self.ask(window, f"stop {facts.name} (pid {state['pid']}) — type the run name:") != facts.name:
            self.message = "cancelled"
            return
        try:
            result = stop(site, facts.name, wait_s=5.0, via="terminal console")
        except ControlError as error:
            self.message = f"refused: {error}"
            return
        self.message = (f"SIGTERM sent to {facts.name}; it unwinds through cleanup"
                        + ("" if result["alive"] else " — already exited"))
        self.reload()

    def finish_run(self, window, facts: RunFacts) -> None:
        """Close a run's research and let it report, which a stop does not do.

        Beside :meth:`stop_run` because it answers the same wish -- end this run
        -- and gives a different thing: a stop signals the controller, which
        skips finalization and selects nothing, while a finish leaves a request
        the gate reads, so the Agent selects (or the best scored attempt is
        handed over after the grace) and the held-out split is measured. An
        operator with no way to ask for this from a console has to reach for the
        stop, and loses the result of however long the run has been going.

        No live controller is required: the request is a file, so a run whose
        controller is wedged can still be asked, and the gate reads it on resume.
        """
        from multivac_rsi.run_control import ControlError, finish
        found = self.site()
        if found is None:
            self.refuse("no site profile, so no run directory is recorded")
            return
        _path, site = found
        if self.ask(window, f"finish the research of {facts.name} — type the run name:") != facts.name:
            self.message = "cancelled"
            return
        try:
            result = finish(site, facts.name, via="terminal console")
        except ControlError as error:
            self.message = f"refused: {error}"
            return
        self.message = ("research closing for %s at the next gate call (%d level%s asked, %.0f min grace); "
                        "the final protocol runs either way"
                        % (facts.name, len(result["finish_requests"]),
                           "" if len(result["finish_requests"]) == 1 else "s",
                           float(result["grace_s"]) / 60.0))
        self.reload()

    def clone_run(self, window, facts: RunFacts) -> None:
        from multivac_rsi.run_control import ControlError, clone, launch_inputs
        found = self.site()
        if found is None:
            self.message = "no site profile, so there is nothing to launch on"
            return
        site_path, site = found
        inputs = launch_inputs(site, facts.name)
        if inputs is None:
            self.message = (f"{facts.name} predates recorded launch inputs; "
                            "press n and launch from an example instead")
            return
        new_id = self.ask(window, f"repeat {inputs.get('example')} — new run id:")
        if not new_id:
            self.message = "cancelled"
            return
        try:
            self.message = "checking"
            self.draw_list(window)
            curses.doupdate()
            checked = clone(site_path, site, facts.name, new_id, check_only=True)
        except ControlError as error:
            self.message = f"refused: {error}"
            return
        if not checked.get("check_ok"):
            self.message = (f"check failed for {new_id}; nothing started: "
                            + " / ".join(checked.get("check_tail") or ["no output"]))
            return
        if self.ask(window, f"check passed — launch {new_id}? [yes/no]:") != "yes":
            self.message = "cancelled"
            return
        try:
            started = clone(site_path, site, facts.name, new_id)
        except ControlError as error:
            self.message = f"refused: {error}"
            return
        self.message = f"launched {new_id} from {facts.name}'s inputs"
        self.reload()

    def draw_tasks(self, window) -> None:
        """What each task's runs add up to, grouped by how tall the stack was."""
        window.erase()
        height, width = window.getmaxyx()
        state = self.rollups.answer()
        title = "what each task's runs reached" + ("  (reading every run's curve…)" if state["computing"]
                                                   and state["tasks"] is not None else "")
        put(window, 0, 0, title.ljust(width - 1), self.ink("head", curses.A_REVERSE | curses.A_BOLD))
        if state["tasks"] is None:
            put(window, 2, 0, "reading every run's curve…" if state["computing"] or not state["error"]
                else "the roll-up failed: " + state["error"], self.ink("muted"))
            window.noutrefresh()
            return
        line = 1
        put(window, line, 0, f"{'task':<30}{'metric':<18}{'dir':<9}{'L':>2}{'runs':>5}"
                             f"{'reference':>12}{'reached':>10}{'gained':>10}{'up':>5}",
            self.ink("muted", curses.A_BOLD))
        line += 1
        for item in state["tasks"]:
            if line >= height - 1:
                break
            for row in item["by_layers"]:
                if line >= height - 1:
                    break
                references = ", ".join(f"{value:.4g}" for value in row["references"]) or "-"
                reached = "-" if row["best_candidate"] is None else f"{row['best_candidate']:.4g}"
                gained = "-" if row["gained_best"] is None else f"{row['gained_best']:+.4g}"
                attr = self.ink("good") if (row["gained_best"] or 0) > 0 else 0
                put(window, line, 0,
                    f"{item['task'][:29]:<30}{str(item['metric'])[:17]:<18}"
                    f"{str(item['direction'])[:8]:<9}{row['layers']:>2}{row['runs']:>5}"
                    f"{references[:11]:>12}{reached:>10}{gained:>10}"
                    f"{row['improved_runs']:>2}/{row['runs']:<2}", attr)
                line += 1
        put(window, height - 1, 0,
            ("reached = the best a candidate got to · gained = the furthest one run moved from "
             "its own reference · q back")[:width - 1].ljust(width - 1),
            self.ink("head", curses.A_REVERSE))
        window.noutrefresh()

    def web_console(self, on: bool) -> None:
        """Open or close the page, and say how to reach it from another machine."""
        if not on:
            if self.web is not None:
                self.web.stop()
                self.web = None
            self.message = "web console closed"
            return
        if self.web is not None:
            self.message = f"web console is already at {self.web.url}"
            return
        from multivac_rsi import runs_web
        try:
            self.web = runs_web.serve(self.runs_root, self.store, quiet_s=self.quiet_s,
                                      cache=self.cache, sizes=self.show_sizes,
                                      port=self.web_port,
                                      allow_release=self.web_release,
                                      allow_launch=self.web_launch)
        except OSError as error:
            self.message = f"could not open the web console: {error}"
            return
        public = self.web.public_url(self.public_base)
        open_browser(public or self.web.url)
        if public:
            # Something authenticated already fronts this host, so there is one
            # address and no step before it.
            self.message = f"no tunnel needed - the page is at {public}"
            return
        self.message = ("open the address above; if unreachable press ? for SSH config / connection command"
                        if runs_web.ssh_session() else f"open {self.web.url}")

    def web_banner(self) -> str:
        """The line the list keeps while the page is open; it holds the secret."""
        service = self.web
        if service is None:
            return ""
        # Reclaiming storage and spending compute are separate permissions, so
        # one of them granted does not make the page read-only; saying so of a
        # page that can stop a run would be the wrong way round.
        allowed = [name for name, on in (("reclaim", service.allow_release),
                                         ("start and stop runs", service.allow_launch)) if on]
        read_only = f" (may {' and '.join(allowed)})" if allowed else " (read-only)"
        public = service.public_url(self.public_base)
        if public:
            return f"web · open {public}{read_only} · w closes it"
        return (f"web · open {service.url}{read_only}"
                + (" · SSH forwarding help: ?" if ssh_session() else "")
                + " · w closes it")

    def web_help(self, window) -> None:
        """Show copyable connection instructions without crowding the status line."""
        if self.web is None:
            self.message = "press w to open the web console first"
            return
        lines = self.web.connection_help(self.operator_ssh, public_base=self.public_base).splitlines()
        offset = 0
        while True:
            window.erase()
            height, width = window.getmaxyx()
            put(window, 0, 0, "web console connection help"[:width - 1])
            for y, line in enumerate(lines[offset:offset + max(1, height - 3)], 1):
                put(window, y, 0, line[:width - 1])
            put(window, height - 1, 0, "up/down scroll · q/Esc return"[:width - 1])
            window.refresh()
            key = window.getch()
            if key in (ord("q"), 27):
                return
            if key in (curses.KEY_DOWN, ord("j")):
                offset = min(offset + 1, max(0, len(lines) - max(1, height - 3)))
            elif key in (curses.KEY_UP, ord("k")):
                offset = max(0, offset - 1)

    def trail_display(self, facts, width: int) -> list:
        """A trajectory as display lines, oldest first, newest last.

        Flattened before it is windowed so that scrolling is a slice and a
        wrapped field cannot be cut in half by the viewport.
        """
        out = []
        for entry in narrative(facts.path / "monitor_trajectory.jsonl", TRAIL_ENTRIES):
            pairs = highlights(entry)
            if entry.get("quiet"):
                body = "   ".join(f"{name} {text}" for name, text in pairs)
                out.append((f"{WAITED:<10}{'waiting':<18}{body}", "dim"))
                continue
            ink = "bad" if entry.get("ok") is False else "accent"
            out.append((f"{clock(entry.get('ts'), '%H:%M:%S'):<10}"
                        f"{str(entry.get('event') or '')}", ink))
            for name, text in pairs:
                label = name
                for chunk in textwrap.wrap(text, max(20, width - 32)) or [""]:
                    out.append((f"{'':<12}{label:<17}{chunk}", "muted"))
                    label = ""
        return out

    def journal_display(self, facts, width: int) -> list:
        """The trajectory as its own rows, after what the file is made of.

        ``trail_display`` above is a *reading* of the trajectory: the waiting is
        collapsed and each row is reduced to the fields
        :func:`multivac_rsi.run_facts.highlights` knows how to name. That is the
        right default and it is not the whole row. Measured on
        ac001-val-gepa-20261106a, 69 of its 198 rows carry no field
        ``run_facts.NOTABLE`` names -- 45 ``eval.wait`` and 12 ``eval.status``
        lead, and rows like ``monitor_rules_layered`` whose whole content is
        what the monitor was told to enforce reach the trail as a bare event
        name, with what they say in the file and nowhere on any screen.
        (``loop_step_started`` was the twenty this was first written about,
        until ``NOTABLE`` gained the four fields a loop step is.)

        The census comes first because on a layered run it is the single most
        informative line there is: 619 of ac001-val-ai4ai-double-20261107d's 712
        rows were the same wait, and being told that is what stops a reader
        scrolling through them. Each row is numbered by its place in the whole
        file, because that is the only stable way to say which row.
        """
        from multivac_rsi.runs_web import JOURNAL_ROWS, journal as read_journal

        read = read_journal(facts.path / "monitor_trajectory.jsonl", start=0,
                            limit=JOURNAL_ROWS)
        out = [(f"{read['total']} rows recorded", "accent")]
        if not read["total"]:
            return out
        label_width = min(28, max(len(item["event"]) for item in read["census"]))
        for item in read["census"]:
            filled = max(1, round(24 * item["count"] / read["total"]))
            out.append((f"  {item['event'][:label_width]:<{label_width}}"
                        f"{item['count']:>7}  {BLOCK * filled}", "muted"))
        if read["matched"] > len(read["rows"]):
            out.append((f"  showing the first {len(read['rows'])}; the page's journal view"
                        f" reads any window of the file", "dim"))
        out.append(("", "muted"))
        for item in read["rows"]:
            row = item["row"]
            ink = "bad" if row.get("ok") is False else "accent"
            out.append((f"{'#' + str(item['n']):<7}{clock(row.get('ts'), '%H:%M:%S'):<10}"
                        f"{str(row.get('event') or '?')}", ink))
            own = [(name, value) for name, value in row.items()
                   if name not in JOURNAL_ENVELOPE]
            if not own:
                out.append((f"{'':<7}{'(no fields of its own)'}", "dim"))
            for name, value in own:
                head = name
                for chunk in textwrap.wrap(field_text(value), max(20, width - 32)) or [""]:
                    out.append((f"{'':<7}{head:<17}{chunk}", "muted"))
                    head = ""
        return out

    def spend_display(self, facts, width: int) -> list:
        """A run's ledger as display lines: the leases it held, then every charge.

        The watch screen showed three totals and a tail carrying a timestamp, a
        kind and a note. An entry's ``ref`` says which budget it was charged
        against and its ``data`` says what happened, and the lease entries are
        the only record a finished run keeps of the compute it held.
        """
        out = []
        held = leases(facts.path)
        out.append(("leases it held" if held else
                    "the ledger records no lease for this run", "accent"))
        for row in held:
            out.append((f"  {clock(row['ts'], '%m-%d %H:%M:%S'):<19}{row['ref']:<24}"
                        f"{row['note']}", ""))
            out.append((f"{'':<21}wall {row['wall_s'] / 3600:.2f}h   "
                        f"gpu {row['gpu_s'] / 3600:.2f}h", "muted"))
            for name, text in row["about"]:
                for chunk in textwrap.wrap(text, max(20, width - 40)) or [""]:
                    out.append((f"{'':<21}{name:<16}{chunk}", "muted"))
                    name = ""
        out.append(("", ""))
        out.append(("every charge", "accent"))
        for row in self.charges(facts):
            cost = "   ".join(filter(None, (
                f"tokens {row['tokens']:,.0f}" if row["tokens"] else "",
                f"gpu {row['gpu_s'] / 3600:.2f}h" if row["gpu_s"] else "",
                "" if row["charged"] else "not charged")))
            ref = row["ref"] if len(row["ref"]) <= 30 else row["ref"][:29] + WAITED
            out.append((f"  {clock(row['ts'], '%H:%M:%S'):<10}{row['kind']:<13}{ref:<32}{cost}",
                        "" if row["charged"] else "muted"))
            trailing = "   ".join(filter(None, (
                row["note"], *(f"{name} {text}" for name, text in row["about"]))))
            for chunk in textwrap.wrap(trailing, max(20, width - 26)):
                out.append((f"{'':<14}{chunk}", "muted"))
        return out

    def cycle_display(self, facts, width: int) -> list:
        """Where the loop stands in its six positions, then every step it took.

        Two readings of one thing. The cycle as a standing shape says what each
        of the three blocks and the three connections between them is declared
        to be and who carries it out; the steps in the order they happened say
        how far round the run actually got. Which fields either of those is
        made of is ``run_facts.cycle``'s decision, so that the web console's
        panel reads the same run the same way.
        """
        out = []
        loop = cycle(facts.path)
        if not loop["configured"]:
            out.append(("this run has no configured loop", "accent"))
            for chunk in textwrap.wrap(loop["reason"], max(20, width - 6)):
                out.append((f"  {chunk}", "muted"))
            return out
        declared = loop["rounds_declared"]
        out.append(("   ".join(filter(None, (
            f"{declared} rounds declared" if isinstance(declared, int)
            else f"rounds {declared}",
            f"{loop['rounds_run']} run" if loop["rounds_run"] is not None
            else f"{loop['laps_seen']} started",
            f"depth {loop['depth']}",
            "finished" if loop["finished"] else "still looping",
            f"stopped {loop['stopped']}" if loop["stopped"] else ""))), "accent"))
        if loop["at"]:
            # "now at" would be a claim about a run that stopped two days ago.
            out.append((f"{HERE} {'ended at' if loop['finished'] else 'now at'}"
                        f" {loop['at']} — step {loop['at_step']}"
                        f" of {loop['of']} in round {loop['at_round']}", "good"))
        else:
            out.append(("no step recorded yet", "warn"))
        if loop["unreached"]:
            out.append((f"declared but not yet run: {', '.join(loop['unreached'])}", "warn"))
        for row in loop["replacements"]:
            out.append((f"round {row['round']}: a layer replaced the structure"
                        f" ({row['version'] or 'no version'})", "warn"))

        out.append(("", ""))
        out.append(("one lap, in order", "accent"))
        for row in loop["positions"]:
            mark = HERE if row["current"] else (RUNG if row["steps"] else VACANT)
            kind = row["block"] if row["fill"] else "connection"
            out.append((f"  {mark} {row['order']} {row['position']:<21}{kind:<12}"
                        f"{row['says']}", "good" if row["current"] else ""))
            for label, text in (("ran", ", ".join(row["operations"])),
                                ("by", ", ".join(row["performers"])),
                                ("reached", f"{row['steps']} steps over {row['laps']}"
                                            f" lap{'' if row['laps'] == 1 else 's'}"
                                 if row["steps"] else ""),
                                ("because", row["reason"])):
                if not text:
                    continue
                for chunk in textwrap.wrap(text, max(20, width - 26)) or [""]:
                    out.append((f"{'':<8}{label:<15}{chunk}", "muted"))
                    label = ""
        if not loop["accounted"]:
            out.append(("", ""))
            for chunk in textwrap.wrap(
                    "This run recorded no reason for a position it left empty: the reasons "
                    "were added to loop_started after it was launched, so an empty position "
                    "above means no operation of the algorithm's sat there, and not that "
                    "the declaration said why.", max(20, width - 6)):
                out.append((f"  {chunk}", "muted"))

        out.append(("", ""))
        out.append((f"every atomic operation ({len(loop['steps'])})", "accent"))
        for step in loop["steps"]:
            body = "   ".join(filter(None, (
                *(f"{name} {text}" for name, text in step["about"]),
                f"nested {step['nested']} deep" if step["nested"] else "")))
            out.append((f"  {step['when']:<16}r{step['round']:<3}"
                        f"{step['position']:<21}{step['operation']:<22}{body}",
                        "muted" if step["framework"] else ""))
        return out

    def measured_display(self, facts, width: int) -> list:
        """Every receipt the run produced, each beside the scale it was measured on.

        A score alone is not reportable: ``1.9255725086499347`` is that number
        on the *test* split, over *7* instances, as a *ratio*, and the same run
        reports 1.41 on a five-instance validation split. Neither console could
        show any of the three before, so neither could be read without opening
        the receipt files by hand.
        """
        out = []
        rows = receipts(facts.path)
        if not rows:
            out.append(("this run has produced no receipt", "accent"))
            return out
        # Before the final receipts are read as held out: whether they are.
        reuse = split_reuse(facts.path, rows)
        if reuse["line"]:
            for chunk in textwrap.wrap(reuse["line"], max(20, width - 2)):
                out.append((chunk, "warn" if reuse["same_as_practice"] or reuse["shared"] else "muted"))
            out.append(("", "muted"))
        for row in rows:
            label = "final" if row["final"] else ("probe" if row["probe"] else "attempt")
            out.append((f"{label:<9}{row['label']}", "accent"))
            scale = "   ".join(f"{name} {text}" for name, text in row["scale"])
            out.append((f"{'':<9}measured on {scale}" if scale else
                        f"{'':<9}on no recorded scale, so this number is not reportable",
                        "" if scale else "bad"))
            for name, value in row["metrics"].items():
                out.append((f"{'':<11}{name:<24}{value}", ""))
            # Beside the numbers: how many of the items they average were measured.
            outcome = row.get("outcomes") or {}
            unscored = outcome.get("status") == "classified" and outcome["counts"]["scored"] < outcome["items"]
            for chunk in textwrap.wrap(row.get("outcome_line") or "", max(20, width - 14)):
                out.append((f"{'':<11}{chunk}", "warn" if unscored else "muted"))
            for chunk in textwrap.wrap(row["where"], max(20, width - 14)):
                out.append((f"{'':<11}{chunk}", "muted"))
        return out

    def compare_display(self, width: int) -> list:
        """The picked runs on one axis, with what makes them incomparable named.

        :func:`multivac_rsi.run_compare.compare` decides both of those, and it is the
        same call the page's compare view makes, so the two consoles cannot come
        to different conclusions about whether two runs may be read against each
        other. This lays the answer out and decides nothing.
        """
        from multivac_rsi.run_compare import compare

        chosen = [item for item in self.facts if item.name in self.picked]
        if not chosen:
            return [("nothing picked", "accent"), ("", "muted"),
                    ("  press c on a run to pick it, C to come back here.", "muted"),
                    ("  One run is not a comparison; two on different tasks are not"
                     " one either, and this says so when they are not.", "muted")]
        reading = compare([item.path for item in chosen],
                          {item.name: item for item in chosen})
        out = [(f"{reading['scored']} of {reading['asked']} picked runs have a curve"
                f"  {DOT}  {reading.get('metric') or 'mixed metrics'}"
                f"  {DOT}  {reading.get('direction') or 'mixed directions'}", "accent")]
        if reading["comparable"]:
            out.append((f"  comparable: one task ({reading['task']}), one metric,"
                        " one reference", "good"))
        else:
            out.append(("  not comparable", "warn"))
            if reading["scored"] < 2:
                out.append(("    fewer than two curves, so there is nothing to compare"
                            " against", "warn"))
            for reason in reading["reasons"]:
                for chunk in textwrap.wrap(reason, max(20, width - 6)) or [""]:
                    out.append((f"    {chunk}", "warn"))
        out.append(("", "muted"))
        out.append((f"{'run':<34}{'L':>2} {'driver':<24}{'from':>10}{'best':>10}"
                    f"{'its own':>10}{'gained':>9}{'tries':>6}{'up':>4}  trend", "muted"))
        for line in reading["series"]:
            # Built here rather than read from the series, because run_compare
            # sets "driver" only on a run that has a curve and the column would
            # otherwise be spaced one way for a scored run and another for a
            # run with no scores -- which is what it looked like on
            # layered2-loop-epfl6-20261109b.
            driver = f"{line['harness']} / {line['model']}"[:23]
            if line["status"] != "ok":
                out.append((f"{line['run'][:33]:<34}{line['layers']:>2} {driver:<24}"
                            f"no curve {DOT} {line.get('reason') or line['status']}", "dim"))
                continue
            out.append((f"{line['run'][:33]:<34}{line['layers']:>2} {driver:<24}"
                        f"{figure(line['reference']):>10}{figure(line['best']):>10}"
                        f"{figure(line['best_candidate']):>10}{figure(line['gained']):>9}"
                        f"{line['attempts']:>6}{line['improved']:>4}  "
                        + sparkline([point["best"] for point in line["points"]], 12), ""))
        # How each run's measured items came out, by class: counts beside the
        # curves, never folded into them (run_compare.outcomes).
        out.append(("", "muted"))
        out.append(("how the measured items came out", "muted"))
        for line in reading["series"]:
            outcome = line.get("outcomes") or {}
            out.append((f"  {line['run'][:60]}", ""))
            for title, key in (("held-out", "final"), ("every receipt", "all")):
                total = outcome.get(key) or {}
                counts = total.get("counts") or {}
                unscored = total.get("status") == "classified" and counts.get("scored", 0) < total.get("items", 0)
                text = f"{title}: {outcome.get(key + '_line') or 'no receipt'}"
                for chunk in textwrap.wrap(text, max(20, width - 6)) or [""]:
                    out.append((f"    {chunk}", "warn" if unscored else "muted"))
        return out

    def charges(self, facts) -> list:
        """The ledger entries the charges screen shows; split out so it is read once."""
        return spend(facts.path, CHARGE_ENTRIES)

    def scroll_screen(self, window, title: str, make_lines, *, top: bool = False) -> None:
        """A screen that is a list too long for a pane, with the end shown first.

        Shared by the two readings of a run that are longer than the watch
        screen: what it did and what it charged.
        """
        offset = 0 if top else None
        while True:
            window.erase()
            height, width = window.getmaxyx()
            lines = make_lines(width)
            room = max(1, height - 3)
            bottom = max(0, len(lines) - room)
            if offset is None:
                offset = bottom
            offset = max(0, min(offset, bottom))
            put(window, 0, 0, f" {title} ".ljust(width - 1),
                self.ink("head", curses.A_REVERSE | curses.A_BOLD))
            if not lines:
                put(window, 2, 2, "nothing written yet", self.ink("muted"))
            for y, (text, ink) in enumerate(lines[offset:offset + room], 1):
                put(window, y, 0, text[:width - 1],
                    self.ink("muted", curses.A_DIM) if ink == "dim" else self.ink(ink))
            put(window, height - 1, 0,
                (f"{offset + 1}-{min(len(lines), offset + room)} of {len(lines)}"
                 "   j/k arrows scroll \u00b7 PgUp/PgDn \u00b7 Home/End"
                 " \u00b7 r reload \u00b7 q back")[:width - 1].ljust(width - 1),
                self.ink("head", curses.A_REVERSE))
            window.refresh()
            key = window.getch()
            if key in (ord("q"), 27):
                return
            if key in (curses.KEY_DOWN, ord("j")):
                offset += 1
            elif key in (curses.KEY_UP, ord("k")):
                offset -= 1
            elif key == curses.KEY_NPAGE:
                offset += room
            elif key == curses.KEY_PPAGE:
                offset -= room
            elif key == curses.KEY_HOME:
                offset = 0
            elif key in (curses.KEY_END, ord("r")):
                offset = None

    def trail(self, window, facts) -> None:
        """What the run did, with its waiting collapsed into how long it waited.

        A separate screen rather than another pane on the watch screen: the
        trajectory is the longest thing a run writes, and it is the thing a
        reader scrolls. Of one layered run's 712 rows, 619 were ``layer.await``,
        so a pane showing the last few lines of it would show only waiting.
        """
        self.scroll_screen(window, f"{facts.name} \u00b7 what happened",
                           lambda width: self.trail_display(facts, width))

    def journal_screen(self, window, facts) -> None:
        """Every row of the trajectory as it was written, and the census of them."""
        self.scroll_screen(window, f"{facts.name} \u00b7 the journal itself",
                           lambda width: self.journal_display(facts, width))

    def compare_screen(self, window) -> None:
        """The picked runs read against each other, through run_compare."""
        self.scroll_screen(window,
                           f"comparing {len(self.picked)} picked"
                           f" run{'' if len(self.picked) == 1 else 's'}",
                           self.compare_display)

    def charges_screen(self, window, facts) -> None:
        """What the run charged, entry by entry, and the leases it held."""
        self.scroll_screen(window, f"{facts.name} \u00b7 what it charged",
                           lambda width: self.spend_display(facts, width))

    def cycle_screen(self, window, facts) -> None:
        """How far round the loop the run has got, and every step of every lap.

        A screen rather than a pane for the same reason the trail is one: a
        four-lap run writes two dozen steps and a long one writes hundreds, and
        the six positions above them have to stay on screen while those scroll.
        """
        self.scroll_screen(window, f"{facts.name} \u00b7 the loop",
                           lambda width: self.cycle_display(facts, width))

    def measured_screen(self, window, facts) -> None:
        """Every receipt, each with the split, the instance count and the kind of number."""
        self.scroll_screen(window, f"{facts.name} \u00b7 what it measured",
                           lambda width: self.measured_display(facts, width))

    @property
    def orders(self) -> tuple:
        """Sorting by size means nothing until something has measured it."""
        return ORDERS if self.show_sizes else tuple(name for name in ORDERS if name != "size")

    def resort(self) -> None:
        if self.scan:
            self.scan.apply_to(self.facts)
        keys = {
            "activity": lambda item: -(item.last_activity or 0.0),
            "size": lambda item: -(item.total_bytes if item.total_bytes is not None else -1),
            "name": lambda item: item.name,
            "scores": lambda item: (-((item.attempts or {}).get("attempts") or len(item.scores)),
                                    item.name),
        }
        self.facts.sort(key=keys[self.order])

    @property
    def matching(self) -> list:
        """The runs the filter leaves, ungrouped."""
        if not self.filter:
            return self.facts
        needle = self.filter.lower()
        return [item for item in self.facts
                if needle in item.name.lower() or needle in item.task.lower()
                or needle in item.model.lower()]

    @property
    def shown(self) -> list:
        """Rows to draw: ("run", facts) throughout, with ("group", name) headings when grouped.

        The runs keep the order the sort put them in; a group's heading goes
        before the first of its runs, so grouping never reshuffles within a group.
        """
        runs = self.matching
        key = GROUPS[self.group]
        if key is None:
            return [("run", item) for item in runs]
        rows, seen = [], set()
        for name in dict.fromkeys(key(item) for item in runs):
            rows.append(("group", name))
            rows.extend(("run", item) for item in runs if key(item) == name and item.name not in seen)
            seen.update(item.name for item in runs if key(item) == name)
        return rows

    def group_runs(self, name: str) -> list:
        """The runs under one heading, as the screen shows them."""
        key = GROUPS[self.group]
        return [item for kind, item in self.shown
                if kind == "run" and key is not None and key(item) == name]

    @property
    def selected(self):
        """The row under the cursor: a RunFacts, or a group name as ("group", name)."""
        rows = self.shown
        if not 0 <= self.cursor < len(rows):
            return None
        kind, value = rows[self.cursor]
        return value if kind == "run" else (kind, value)

    @property
    def selected_run(self) -> RunFacts | None:
        found = self.selected
        return found if isinstance(found, RunFacts) else None

    def is_live(self, facts: RunFacts) -> bool:
        return facts.path.resolve() in self.live

    # Drawing ---------------------------------------------------------------

    def draw_list(self, window) -> None:
        window.erase()
        height, width = window.getmaxyx()
        rows = self.shown
        usage, unreadable = self.volume.read()
        store = (self.scan.summary() if self.scan else {}) or (self.remembered.get("store") or {})
        head = f"{len(self.facts)} runs"
        if usage is not None:
            head += (f" · volume {human(usage.total)} used {human(usage.used)} "
                     f"free {human(usage.free)}")
        if unreadable:
            # Keeping the last good numbers and saying the volume did not answer
            # is better than a traceback over the screen, which is what reading
            # it inside the redraw gave when the shared volume stalled.
            head += f" · volume unreadable ({unreadable})"
        elif usage is None:
            head += " · volume reading"
        if store.get("bytes"):
            head += f" · store {human(store['bytes'])}"
            if "unlinked_bytes" in store:
                head += f" (unlinked {human(store['unlinked_bytes'])})"
        if self.group != "none":
            head += f" · by {self.group}"
        progress = self.scan.progress() if self.scan else ""
        measured_at = self.remembered.get("measured_at")
        if progress and measured_at:
            head += f" · sizes {ago(time.time() - measured_at)} old · {progress}"
        elif progress:
            head += " · " + progress
        put(window, 0, 0, head.ljust(width - 1), self.ink("head", curses.A_REVERSE | curses.A_BOLD))
        top = 1
        if self.cards:
            # What is running, above the table: a line a run from 120 columns, two from 80, a count below.
            if width < 80:
                put(window, top, 0, f"{len(self.cards)} running", self.ink("good", curses.A_BOLD))
                top += 1
            else:
                for card in self.cards[:max(1, (height - 6) // 3)]:
                    block = (card.get("ring") or {}).get("block") or ""
                    ink = self.ink(block if block in Palette.COLOURS else "muted", curses.A_BOLD)
                    for text, at, ring in card_lines(card, width):
                        if at is None:
                            put(window, top, 0, text, curses.A_BOLD)
                        else:
                            put_pieces(window, top, 0, [(text[:at], curses.A_BOLD), (ring, ink),
                                                        (text[at + len(ring):], curses.A_BOLD)])
                        top += 1
        shown_columns = list_columns(width)
        columns = "".join(column_heading(name) for name in shown_columns)
        if self.show_sizes and width >= 80:
            columns += f"{'size':>7}{'reclaim':>9}"
        put(window, top, 0, columns, self.ink("muted", curses.A_BOLD))
        top += 1

        banner = self.web_banner()
        body = max(1, height - top - 2 - (1 if banner else 0))
        self.cursor = max(0, min(self.cursor, max(0, len(rows) - 1)))
        self.offset = max(min(self.offset, self.cursor), self.cursor - body + 1, 0)
        for line, (kind, item) in enumerate(rows[self.offset:self.offset + body]):
            if kind == "group":
                members = self.group_runs(item)
                measured = [run.reclaim_bytes for run in members if run.reclaim_bytes is not None]
                scored = sum(1 for run in members if run.scores)
                tail = (f"{len(members)} run{'' if len(members) == 1 else 's'}"
                        f" · {scored} with scores"
                        + (f" · reclaim {human(sum(measured))}" if measured else ""))
                attr = self.ink("accent", curses.A_BOLD)
                if self.offset + line == self.cursor:
                    attr = curses.A_REVERSE | curses.A_BOLD
                put(window, line + top, 0, f"{item:<56}{tail}"[:width - 1].ljust(width - 1), attr)
                continue
            state = RUNNING if self.is_live(item) else item.state
            marks = (" P" if item.pinned else "") + (" R" if item.released else "")
            span = run_window(item, state == RUNNING)
            hours = f"{span['hours']:.1f}" if span["hours"] is not None else "-"
            picked = "\u25cf" if item.name in self.picked else " "
            cells = {
                "run": f"{picked}{item.name[:32]:<33}", "task": f"{item.task[:21]:<22}",
                "driver": f"{(item.harness + '/' + item.model)[:25]:<26}", "L": f"{item.layers:>2} ",
                "state": f"{(state + marks)[:STATE_WIDTH - 1]:<{STATE_WIDTH}}",
                "started": f"{clock(item.started):<13}", "h": f"{hours:>5} ",
                "scored": f"{score_text(item)[:15]:<16}", "trend": f"{sparkline(item.scores, 9):<10}",
                "best": f"{score_text(item)[:15]:<16}",
            }
            text = "".join(cells[name] for name in shown_columns)
            if self.show_sizes and width >= 80:
                text += f"{human(item.total_bytes):>7}{human(item.reclaim_bytes):>9}"
            selected = self.offset + line == self.cursor
            # By how the run ended, not by whether it recorded a stop: every
            # run that selected a result has a stop, and drawing those in the
            # warning ink made the list's calm rows the failed ones.
            attr = self.ink(STATE_INK.get(state, ""))
            if self.is_live(item):
                attr |= curses.A_BOLD
            if selected:
                attr = curses.A_REVERSE | (curses.A_BOLD if self.is_live(item) else 0)
            put(window, line + top, 0, ("  " + text) if self.group != "none" else text, attr)

        if banner:
            put(window, height - 2, 0, banner[:width - 1].ljust(width - 1),
                self.ink("accent", curses.A_BOLD))
        # Falling order of usefulness: what a narrow terminal loses is the
        # tail, not whichever hint the cut happened to land in.
        footer = self.message or fit_hints([
            "enter watch", "d release", "o desk", "n new", "x stop", "X finish",
            "/ filter", "s sort:" + self.order, "t by:" + self.group,
            "z sizes:" + ("on" if self.show_sizes else "off"),
            f"c/C compare:{len(self.picked)}" if self.picked else "c pick",
            "y clone", "T tasks", "p pin", "P keep", "g collect", "G restore",
            "D reclaim all", "w web", "? connection help", "r reload", "q quit",
        ], width - 1)
        put(window, height - 1, 0, footer[:width - 1].ljust(width - 1),
            self.ink("head", curses.A_REVERSE))
        window.noutrefresh()

    def pane(self, window, line: int, title: str, right: str = "") -> int:
        """A titled rule across the window (a column, when split); returns the next line to write on.

        The title is cut to what is left beside the right-hand note, ending in :data:`CUT`, rather than
        written under it: drawn whole, the note landed in the middle of the title."""
        _height, width = window.getmaxyx()
        room = max(0, width - 1)
        tail = f" {right} \u2500\u2500" if right else ""
        if title and len(title) + 4 + len(tail) > room:
            # Keep at least a few cells of title; past that the note is what gives way.
            if room - 4 - len(tail) < 8:
                right, tail = "", ""
            fits = max(1, room - 4 - len(tail))
            if len(title) > fits:
                title = title[:fits - 1] + cut_mark()
        left = f"\u2500\u2500 {title} " if title else "\u2500" * 3
        middle = "\u2500" * max(0, room - len(left) - len(tail))
        put(window, line, 0, (left + middle + tail)[:room], self.ink("muted"))
        if title:
            put(window, line, 3, title, self.ink("accent", curses.A_BOLD))
        if right:
            put(window, line, max(0, room - len(tail) + 1), right, self.ink("muted"))
        return line + 1

    def draw_curve(self, window, line: int, curve: dict, width: int, height: int,
                   summary: dict | None = None) -> int:
        """Best-so-far score against the tokens the whole stack had spent by then.

        The heading's best is ``summary``'s when given -- the list's own -- so
        the two screens never name different bests for one run.
        """
        points = [point for point in (curve.get("points") or ())
                  if isinstance(point.get("best"), (int, float))
                  or isinstance(point.get("score"), (int, float))]
        if not points:
            reason = curve.get("status") or "no scores yet"
            put(window, line, 2, f"no research curve yet ({reason})", self.ink("muted"))
            return line + 1
        def value(point):
            return float(point["best"] if isinstance(point.get("best"), (int, float)) else point["score"])

        # A reference is the baseline the attempts are measured against, not an attempt: it is drawn as
        # that line and never counted, so a run whose only point is its reference has no best.
        references = [point for point in points if point.get("kind") == "reference"]
        attempted = [point for point in points if point.get("kind") != "reference"]
        reference = (float(references[-1]["score"]) if isinstance(references[-1].get("score"), (int, float))
                     else value(references[-1])) if references else None
        series = [(float(point.get("stack_tokens") or 0), value(point)) for point in attempted]
        metric = str(curve.get("metric") or "score")
        direction = str(curve.get("direction") or "")
        best = series[-1][1] if series else None
        attempts = len(attempted)
        if summary is not None and summary.get("best") is not None:
            best, attempts = summary["best"], summary["attempts"]
        shown = NO_VALUE if best is None else format(best, ".6g")
        line = self.pane(window, line, f"{metric} · best {shown} · against the stack's tokens",
                         f"{attempts} attempts · {direction}" if direction else f"{attempts} attempts")
        if not series:
            # Nothing to plot but the baseline: say so in one line rather than draw a curve of it.
            at = float(references[-1].get("stack_tokens") or 0)
            put(window, line, 2, f"reference {reference:.6g} at {at / 1e6:.3g}M tok \u00b7 no scored attempt yet",
                self.ink("muted"))
            return line + 1
        plot_width = max(10, width - 12)
        samples = step_samples(series, plot_width)
        numbers = [value for value in samples if value is not None]
        if reference is not None:
            numbers.append(reference)
        low, high = (min(numbers), max(numbers)) if numbers else (0.0, 1.0)
        # Height means "better", not "larger": a minimised metric is plotted
        # upside down so progress still rises. The labels stay the real numbers.
        falling = direction == "minimize"
        drawn = [None if value is None else -value for value in samples] if falling else samples
        top, bottom = (low, high) if falling else (high, low)
        rows = area(drawn, width=plot_width, height=height,
                    low=-high if falling else low, high=-low if falling else high)
        upper, lower = tick_labels(top, bottom)
        for index, row in enumerate(rows):
            # Label the top and bottom of the value axis, nothing in between.
            label = upper if index == 0 else (lower if index == len(rows) - 1 else "")
            put(window, line, 0, f"{label:>9} \u2502", self.ink("muted"))
            put(window, line, 11, row, self.ink("good"))
            line += 1
        left, right = series[0][0], series[-1][0]
        put(window, line, 0, " " * 9 + " \u2570" + "\u2500" * plot_width, self.ink("muted"))
        line += 1
        put(window, line, 11, ticks([x for x, _ in series], left, right, plot_width), self.ink("accent"))
        line += 1
        put(window, line, 11, axis(left, right, plot_width, unit=lambda value: f"{value / 1e6:.3g}M tok"),
            self.ink("muted"))
        if reference is not None:
            line += 1
            put(window, line, 11, f"reference {reference:.6g} (baseline, not an attempt)", self.ink("muted"))
        return line + 1

    def where_line(self, facts) -> tuple | None:
        """(the run's place on the ring as a line, its block), or None for a run that is not running.

        The same place the list's card and the web overview show (runs_web.ring): the loop's recorded
        position, else the block of the latest tool call a rule placed, marked inferred."""
        if not self.is_live(facts):
            return None
        from multivac_rsi.runs_web import ring
        place = ring(facts.path, self.activity())
        glyph, known = ring_text(place)
        lap = (place or {}).get("lap")
        return f"{glyph}   {known.strip()}" + (f"   lap {lap}" if lap is not None else ""), (place or {}).get("block") or ""

    def draw_attempts(self, window, line: int, curve: dict, width: int, room: int) -> int:
        """Every submission with its score, whether it improved, and what it changed."""
        points = list(curve.get("points") or ())
        if not points:
            return line
        line = self.pane(window, line, "attempts")
        put(window, line, 2, f"{'#':>3}  {'at ' + ZONE:<13}{'score':<12}{DELTA:<3}what changed",
            self.ink("muted", curses.A_BOLD))
        line += 1
        for point in points[-max(1, room - 2):]:
            improved, kind = point.get("improved"), str(point.get("kind") or "")
            mark, ink = (" ", "muted")
            if improved is True:
                mark, ink = "\u2191", "good"
            elif improved is False:
                mark, ink = "\u2013", "muted"
            index = "ref" if kind == "reference" else str(point.get("index") or "?")
            score = point.get("score")
            label = str(point.get("label") or point.get("changed_surface") or "")
            if point.get("selected"):
                label = "\u2605 " + label
            put(window, line, 2,
                f"{index:>3}  {clock(point.get('submitted_at')):<13}"
                f"{(format(score, '.6g') if isinstance(score, (int, float)) else '-'):<12}"
                f"{mark:<3}{label}",
                self.ink(ink if kind != "reference" else "muted"))
            line += 1
        for item in curve.get("pending") or ():
            put(window, line, 2, f"{'':>3}  {'submitted':<13}{'pending':<12}   "
                                 f"{str(item.get('attempt_id') or '')[:40]}", self.ink("warn"))
            line += 1
        return line

    def draw_run(self, window, facts: RunFacts) -> None:
        window.erase()
        height, width = window.getmaxyx()
        live = self.is_live(facts)
        tally = counts(facts.path)
        charged = budget(facts.path)
        curve = chart(facts.path)
        stack_tokens = curve.get("total_tokens") if isinstance(curve.get("total_tokens"), (int, float)) else 0
        state = RUNNING if live else facts.state
        state_ink = STATE_INK.get(state, "")
        span = run_window(facts, live)
        waiting = placement_text(placement(facts.path)) if live else None

        put(window, 0, 0, f" {facts.name} ".ljust(width - 1),
            self.ink("head", curses.A_REVERSE | curses.A_BOLD))
        put(window, 0, max(0, width - 2 - len(state) - len(ago(facts.idle_s)) - 9),
            f" {state} \u00b7 idle {ago(facts.idle_s)} ", self.ink("head", curses.A_REVERSE))

        line = 2
        marks = "  ".join(filter(None, (f"{facts.layers} layers" if facts.layers > 1 else "single layer",
                                        f"{facts.children} child runs" if facts.children else "",
                                        "pinned" if facts.pinned else "",
                                        "released" if facts.released else "")))
        for label, body, ink in (
            ("task", facts.task, "accent"),
            ("driver", f"{facts.harness} / {facts.model}   {marks}", ""),
            ("state", f"{state}" + (f" ({facts.stop})" if facts.stop else "")
                      + (f"   {waiting}" if waiting else ""), "warn" if waiting else state_ink),
            ("verdict", (facts.verdict or {}).get("line") or "no result yet",
             "good" if (facts.verdict or {}).get("ok") else
             "bad" if (facts.verdict or {}).get("ok") is False else "muted"),
            ("window", f"{clock(facts.started)} \u2192 {clock(span['end'])} {ZONE}"
                       + (" (now)" if span["so_far"] else "")
                       + (f"   {span['hours']:.1f}h" + (" so far" if span["so_far"] else "")
                          if span["hours"] is not None else "")
                       + f"   wall {charged['wall_s'] / 3600:.1f}h   gpu {charged['gpu_s'] / 3600:.1f}h", ""),
            ("tokens", f"{charged['tokens']:,.0f} this layer"
                       + (f"   {stack_tokens:,.0f} whole stack" if stack_tokens else ""), ""),
            ("calls", f"{tally['llm_request']} requests   {tally['llm']} answers"
                      + ("   (this layer; each layer keeps its own ledger)"
                         if facts.layers > 1 else ""), ""),
            ("health", f"{tally['turn_error']} turn_error   {tally['driver_upstream_failure']}"
                       f" upstream_failure   {tally['refusal']} refusals",
             "bad" if tally["turn_error"] or tally["driver_upstream_failure"] else "good"),
        ):
            put(window, line, 2, f"{label:<9}", self.ink("muted"))
            put(window, line, 12, body, self.ink(ink))
            line += 1
        if self.show_sizes:
            put(window, line, 2, f"{'holds':<9}", self.ink("muted"))
            put(window, line, 12, f"{human(facts.total_bytes)}   reclaim on release "
                                  f"{human(facts.reclaim_bytes)}", self.ink())
            line += 1

        place = self.where_line(facts)
        if place is not None:
            text, block = place
            put(window, line, 2, f"{'where':<9}", self.ink("muted"))
            put(window, line, 12, text, self.ink(block if block in Palette.COLOURS else "", curses.A_BOLD))
            line += 1

        line += 1
        # From SIDE_BY_SIDE columns the step chart and the attempts take the left and what the run did the
        # right, both from this line down, and the ledger runs the whole width below the longer of the two;
        # narrower, everything is stacked in that order.
        left = right = window
        top = line
        if width >= SIDE_BY_SIDE:
            split = width // 2
            left, right = Region(window, 0, split), Region(window, split + 1, width - split - 1)
        left_width = left.getmaxyx()[1]

        if height - line > 12:
            from multivac_rsi.run_facts import attempt_summary
            line = self.draw_curve(left, line, curve, left_width, min(5, (height - line) // 4),
                                   summary=attempt_summary(facts.path)) + 1

        activations = facts.activations
        room = height - line - 2 - (len(activations[-4:]) + 2 if activations else 0) - 4
        if room > 3:
            line = self.draw_attempts(left, line, curve, left_width, min(room, 10)) + 1

        if activations and height - line > 4:
            line = self.pane(left, line, "layer activations")
            for item in activations[-4:]:
                decision = item.get("decision") or {}
                kind = str(decision.get("kind") or "")
                put(left, line, 2, f"{str(item.get('id') or ''):<6}{str(item.get('kind') or ''):<7}"
                                   f"{kind:<11} {str(decision.get('note') or '')[:max(0, left_width - 30)]}",
                    self.ink("good" if kind == "commit" else "muted"))
                line += 1
            line += 1

        left_end = line
        if right is not window:
            line = top
        feed = self.activity().feed(facts.path)
        said = feed.recent(
            max(0, min(8, (height - line) // 3) if right is window else min(16, (height - line - 4) // 2)))
        if said and height - line > 6:
            line = self.pane(right, line, "what it did", "\u2502 recorded  \u2506 inferred")
            stopped = getattr(feed, "live_stopped", lambda: None)()
            if stopped:
                put(right, line, 2, stopped, self.ink("warn"))
                line += 1
            # A turn that did not finish, in words (activity.session_end_text), where the session's rows end.
            ended = getattr(feed, "session_ended", lambda: None)()
            if ended:
                put(right, line, 2, ended, self.ink("warn"))
                line += 1
            for item in said:
                block, known = item["block"], item["how_known"]
                mark = "\u2506" if known == "inferred" else "\u2502" if block else " "
                put(right, line, 2, mark, self.ink(block if block in Palette.COLOURS else "muted", curses.A_BOLD))
                # Cut by put, which marks the cut.
                put(right, line, 4, f"{clock(item['at'], '%H:%M:%S'):<9}{block[:10]:<11}{item['text']}",
                    self.ink("muted" if not block else ""))
                line += 1
            line += 1
        line = max(line, left_end)

        if height - line > 3:
            line = self.pane(window, line, "recent", ZONE)
            shown = max(1, height - line - 2)
            # A model request writes three rows; read three times as many and fold each request to one.
            rows = fold_requests(tail_lines(facts.path / "ledger.jsonl", limit=3 * shown))[-shown:]
            for row in rows:
                # The note, else what the entry's own data says: a command the
                # platform ran has no note, and this pane showed it as the
                # bare word session_cmd, a dozen rows at a time.
                note = entry_line(row)
                # Cut by put, which marks the cut: a recent row cut silently read as whole.
                put(window, line, 2, f"{clock(row.get('ts'), '%H:%M:%S'):<10}"
                                     f"{str(row.get('kind') or ''):<14}{note}",
                    self.ink("warn" if "error" in note or "FAILED" in note else "muted"))
                line += 1
                if line >= height - 1:
                    break

        footer = self.message or fit_hints([
            "q back", "v what happened", "J the journal itself",
            "c open its child" if facts.children else "",
            "m what it measured", "l the loop", "b what it charged",
            "d release", "p pin", "P keep a node", "r reload",
        ], width - 1)
        put(window, height - 1, 0, footer[:width - 1].ljust(width - 1),
            self.ink("head", curses.A_REVERSE))
        window.noutrefresh()

    # Actions ---------------------------------------------------------------

    def ask(self, window, prompt: str) -> str:
        """Read a line from the footer, with the cursor visible while typing."""
        height, width = window.getmaxyx()
        put(window, height - 1, 0, prompt[:width - 1].ljust(width - 1), curses.A_REVERSE)
        window.refresh()
        curses.echo()
        curses.curs_set(1)
        window.nodelay(False)
        try:
            raw = window.getstr(height - 1, min(len(prompt) + 1, width - 2), 64)
            return raw.decode("utf-8", "replace").strip() if raw else ""
        except (curses.error, KeyboardInterrupt):
            return ""
        finally:
            curses.noecho()
            curses.curs_set(0)
            # Back to the list's own pace. nodelay(True) alone left getch
            # returning at once, so after any prompt the console redrew as
            # fast as it could instead of once a second.
            window.nodelay(True)
            window.timeout(REFRESH_MS)

    def release(self, window, facts: RunFacts) -> None:
        level = self.ask(window, f"release {facts.name} — level [compact/payload/delete]:")
        if level not in storage.LEVELS:
            self.message = "cancelled" if not level else f"unknown level {level!r}"
            return
        try:
            plan = storage.release(facts.path, level, runs_root=self.runs_root, store=self.store,
                                   apply=False, quiet_s=self.quiet_s)
        except storage.StorageError as error:
            self.message = f"refused: {error}"
            return
        if level == "delete":
            summary = f"delete removes the whole run directory ({human(plan['bytes'])})"
            answer = self.ask(window, f"{summary} — type the run name to confirm:")
            if answer != facts.name:
                self.message = "cancelled"
                return
        else:
            summary = (f"{level}: relink {plan['relinked']['files']} files "
                       f"({human(plan['relinked']['bytes'])}), drop {plan['dropped']['files']} "
                       f"({human(plan['dropped']['bytes'])})")
            if self.ask(window, summary + " — apply? [yes/no]:") != "yes":
                self.message = "cancelled"
                return
        try:
            done = storage.release(facts.path, level, runs_root=self.runs_root, store=self.store,
                                   apply=True, quiet_s=self.quiet_s)
        except storage.StorageError as error:
            self.message = f"refused: {error}"
            return
        if level == "delete":
            self.message = f"deleted {facts.name} ({human(done['bytes'])})"
        else:
            self.message = (f"{level} on {facts.name}: freed up to "
                            f"{human(done['relinked']['bytes'] + done['dropped']['bytes'])}"
                            " — run collect to return dropped payloads")
        self.reload()

    def release_group(self, window, name: str) -> None:
        """Release every run under one heading, each through the same guards."""
        members = self.group_runs(name)
        if not members:
            self.message = "nothing in that group"
            return
        level = self.ask(window, f"release {len(members)} runs of {name} "
                                 f"— level [compact/payload/delete]:")
        if level not in storage.LEVELS:
            self.message = "cancelled" if not level else f"unknown level {level!r}"
            return
        plans, refused = [], []
        for item in members:
            try:
                plans.append((item, storage.release(item.path, level, runs_root=self.runs_root,
                                                    store=self.store, apply=False,
                                                    quiet_s=self.quiet_s)))
            except storage.StorageError as error:
                refused.append(f"{item.name}: {error}")
        if not plans:
            self.message = f"all {len(refused)} refused: " + "; ".join(refused)[:120]
            return
        total = sum(plan.get("bytes", 0)
                    + plan.get("relinked", {}).get("bytes", 0)
                    + plan.get("dropped", {}).get("bytes", 0) for _item, plan in plans)
        summary = (f"{level} {len(plans)} runs of {name} ({human(total)})"
                   + (f", {len(refused)} refused" if refused else ""))
        if self.ask(window, summary + " — type the group name to confirm:") != name:
            self.message = "cancelled" + (f"; {len(refused)} would have been refused" if refused else "")
            return
        done, failed = 0, list(refused)
        for item, _plan in plans:
            try:
                storage.release(item.path, level, runs_root=self.runs_root, store=self.store,
                                apply=True, quiet_s=self.quiet_s)
                done += 1
            except storage.StorageError as error:
                failed.append(f"{item.name}: {error}")
        self.message = (f"{level} on {done} runs of {name}"
                        + (f"; refused: {'; '.join(failed)[:100]}" if failed else ""))
        self.reload()

    def toggle_pick(self, facts: RunFacts) -> None:
        """Pick or unpick a run for the comparison screen."""
        if facts.name in self.picked:
            self.picked.discard(facts.name)
            verb = "unpicked"
        else:
            self.picked.add(facts.name)
            verb = "picked"
        self.message = (f"{verb} {facts.name} {DOT} {len(self.picked)} picked"
                        f" {DOT} C to compare them")

    def restore(self, window) -> None:
        """Put one object back: the undo for a collect, and it removes nothing.

        ``storage.restore`` globs the trash with whatever it is handed, so the
        digest is checked against the store's own rule first -- the one
        ``artifacts.ObjectStore.lookup`` enforces -- and that check lives in
        ``runs_web`` so the page and this screen apply one rule and not two.
        """
        from multivac_rsi.runs_web import OBJECT_ID

        digest = self.ask(window, "object digest to restore from trash:").strip()
        if not digest:
            self.message = "cancelled"
            return
        if not OBJECT_ID.fullmatch(digest):
            self.message = ("sha256 must be 64 lowercase hex digits, as the collect"
                            " plan lists them")
            return
        try:
            storage.restore(self.store, digest)
        except (storage.StorageError, OSError) as error:
            self.message = f"refused: {error}"
            return
        self.message = f"restored {digest[:12]}... into the store"
        self.reload()

    def pin_node(self, window, facts: RunFacts) -> None:
        """Keep the run, or one node of it, with a reason: ``pin --node --reason``.

        ``p`` is the toggle that asks nothing and records nothing. This is the
        rest of the command line's pin. A node of a run is a different object
        from the run -- pinning one does not pin the other -- so an empty answer
        means the run itself, a named one means that node, and whether it is
        already kept is read from its own marker rather than from the run's facts.
        """
        from multivac_rsi.run_nodes import NODES_DIR, PIN
        from multivac_rsi.runs_web import RUN_NAME, recorded_nodes

        found = recorded_nodes(facts.path)
        offer = ", ".join(item["node_id"] for item in found) or "none recorded"
        node = self.ask(window, f"node to keep ({offer}), empty for the whole run:").strip()
        if node and not RUN_NAME.fullmatch(node):
            # Without this a typed ../.. would write a marker outside the run.
            self.message = "a node id is letters, digits, dot, dash or underscore"
            return
        marker = ((facts.path / NODES_DIR / node / PIN) if node
                  else (facts.path / storage.PIN_FILE))
        kept = marker.is_file()
        reason = ""
        if not kept:
            reason = self.ask(window, "why keep it (empty for no reason):").strip()
        try:
            storage.pin(facts.path, node=node or None, reason=reason, remove=kept)
        except (storage.StorageError, OSError) as error:
            self.message = f"refused: {error}"
            return
        what = node or facts.name
        self.message = (f"{what} is no longer kept" if kept
                        else f"keeping {what}" + (f": {reason}" if reason else ""))
        if not node:
            facts.pinned = not kept
        self.reload()

    def pin(self, facts: RunFacts) -> None:
        try:
            storage.pin(facts.path, remove=facts.pinned)
        except (storage.StorageError, OSError) as error:
            self.message = f"refused: {error}"
            return
        self.message = ("unpinned " if facts.pinned else "pinned ") + facts.name
        facts.pinned = not facts.pinned

    def choose_child(self, window, facts):
        """Descend into a layered run's child, where its work actually is.

        A layered run's own journal is mostly ``layer.await`` -- 628 of
        ac001-val-ai4ai-double-20261109b's 679 rows -- while the 256 rows that
        hold the leases, the resumes and the evaluation attempts are in the
        child. Neither console listed them: 113 children under this site's 176
        runs, 47521 trajectory rows nobody could open from here.

        Returns the child's facts, or ``None`` to stay where we are.
        """
        from multivac_rsi.child_runs import child_run_id, child_runs
        found = child_runs(facts.path)
        if not found:
            self.message = "this run has no child runs"
            return None
        if len(found) == 1:
            chosen = found[0]
        else:
            # Each number beside what it opens, drawn above the prompt. The
            # names used to be assigned to the status line one after another,
            # each replacing the last, and the prompt was asked before any
            # redraw -- so it offered "[1-2]" and never said which was which.
            height, width = window.getmaxyx()
            lines = child_choices(facts.path, found)[:max(0, height - 2)]
            top = max(0, height - 1 - len(lines))
            for offset, text in enumerate(lines):
                put(window, top + offset, 0, text[:width - 1].ljust(width - 1),
                    self.ink("accent", curses.A_BOLD))
            answer = self.ask(window, f"child to open [1-{len(found)}]:").strip()
            if not answer.isdigit() or not 1 <= int(answer) <= len(found):
                self.message = "cancelled"
                return None
            chosen = found[int(answer) - 1]
        child = read_facts(chosen)
        if child is None:
            self.message = "that child run has no facts to read"
            return None
        self.message = f"watching {child_run_id(facts.path, chosen)}"
        return self.named_child(facts, child)

    @staticmethod
    def named_child(parent: RunFacts, child: RunFacts) -> RunFacts:
        """A child's directory is always called ``run``, so name it by where it is.

        Its screen was titled "run", which does not say which layer or child of
        which run it is; the title is now ``PARENT/children/<id>/run``, the
        same id ``/api/journal/<run>?child=<id>`` takes.
        """
        from multivac_rsi.child_runs import child_run_id
        child.name = f"{parent.name}/{child_run_id(parent.path, child.path)}"
        return child

    def desk(self, window) -> None:
        """Answer an outside step a run is waiting on.

        A loop with a position the platform does not perform posts a request
        under the run and waits. Until now the only way to answer one was
        ``python -m multivac_rsi.human_step report`` at a shell, so a console could
        watch a run stop to ask a question and not reply to it.

        The desk belongs to one run, but whoever answers is looking at the
        host, so this collects every open request and names the run beside
        each. A request carries what happens if nobody answers -- that is the
        one thing the reader cannot work out for themselves.
        """
        from multivac_rsi import human_step
        open_requests = []
        for item in self.facts:
            try:
                pending = human_step.pending_for_run(item.path)
            except (OSError, ValueError):
                continue
            open_requests.extend((item, request) for request in pending)
        if not open_requests:
            self.message = "no run is waiting on an outside step"
            return
        for index, (item, request) in enumerate(open_requests, 1):
            self.message = (f"[{index}/{len(open_requests)}] {item.name} · {request.step}"
                            f" · {request.asks[:60]} · unanswered: {request.unreturned.value}")
            answer = self.ask(window, f"{request.step} — a number, 'decline', or enter to skip: ")
            answer = answer.strip()
            if not answer:
                continue
            declined = answer.lower() == "decline"
            try:
                human_step.report(human_step.desk_for_run(item.path).root, request.step,
                                  value=None if declined else answer, declined=declined,
                                  reported_by="terminal console")
            except (human_step.HumanStepError, OSError, ValueError) as error:
                self.message = f"refused: {error}"
                return
            self.message = (f"{'declined' if declined else 'reported ' + answer}"
                            f" for {request.step} on {item.name}")
            self.reload()
            return
        self.message = "nothing reported"

    def reclaim_all(self, window) -> None:
        """Reclaim every run under this root, through the same guards as the CLI.

        ``d`` releases one run or one heading; this is the whole root, which is
        the one storage action here not addressed to anything a reader has in
        front of them. So the plan is drawn first and the confirmation is the
        root's **full path**, typed -- a run name would be the wrong promise,
        and a short word is one a reader can type without reading.

        ``multivac_rsi.storage.CONSOLE_RECLAIM`` says what a console may ask for.
        This one is a terminal on the host, so it may delete runs outright and
        remove strays; ``now`` is refused from here too, because it collects
        without the grace periods and nothing can be restored afterwards.
        """
        keep = self.ask(window, "reclaim the whole root — keep "
                                "[trajectories/selected/nothing]:").strip() or "trajectories"
        strays = self.ask(window, "also remove directories that are not runs? [yes/no]:") == "yes"
        refusal = storage.console_reclaim_refusal(
            "terminal", runs_root=self.runs_root, keep=keep, strays=strays)
        if refusal is not None:
            self.message = f"refused: {refusal}"
            return
        # The first pass names every run and what would refuse it, and sizes
        # them from the last size scan: no file is walked, so it is on the
        # screen at once. The exact plan walks every file of every run -- 17
        # minutes on this site, during which the screen used to freeze -- and
        # is computed only when asked for, with its progress shown.
        self.message = "listing the runs under the root"
        self.draw_list(window)
        curses.doupdate()
        try:
            outline = storage.reclaim_outline(self.runs_root, quiet_s=self.quiet_s)
        except (storage.StorageError, OSError) as error:
            self.message = f"refused: {error}"
            return
        sizes = self.remembered if self.remembered.get("reclaim") else (
            load_sizes(self.cache) if self.cache else {})
        self.scroll_screen(window, "reclaim the whole root: first pass, nothing removed",
                           lambda width: self.outline_lines(outline, sizes, keep, strays, width), top=True)
        answer = self.ask(window, "type the runs root to confirm, 'exact' for the exact plan"
                                  " first, empty to cancel: ")
        if answer == "exact":
            try:
                plan = storage.reclaim(self.runs_root, self.store, keep=keep, apply=False,
                                       strays=strays, quiet_s=self.quiet_s,
                                       progress=lambda done, total, name:
                                       self.planning(window, done, total, name))
            except (storage.StorageError, OSError) as error:
                self.message = f"refused: {error}"
                return
            self.scroll_screen(window, "reclaim the whole root: exact plan, nothing removed",
                               lambda width: self.plan_lines(plan, keep, width), top=True)
            summary = (f"{len(plan.get('runs') or ())} runs, "
                       f"{len(plan.get('refused') or ())} refused, "
                       f"{len(plan.get('strays') or ())} strays, "
                       f"{human(storage.reclaim_freed_bytes(plan))}, keep={keep}")
            answer = self.ask(window, summary + " — type the runs root to confirm: ")
        refusal = storage.console_reclaim_refusal(
            "terminal", runs_root=self.runs_root, keep=keep, strays=strays,
            apply=True, confirm=answer)
        if refusal is not None:
            self.message = "cancelled"
            return
        try:
            done = storage.reclaim(self.runs_root, self.store, keep=keep, apply=True,
                                   strays=strays, quiet_s=self.quiet_s,
                                   controllers_alive=bool(live_runs()))
        except (storage.StorageError, OSError) as error:
            self.message = f"refused: {error}"
            return
        self.message = (f"reclaimed {len(done.get('runs') or ())} runs "
                        f"({human(storage.reclaim_freed_bytes(done))}); "
                        f"refused {len(done.get('refused') or ())}")
        self.reload()

    def planning(self, window, done: int, total: int, name: str) -> None:
        """The exact plan's progress, on the footer while it is computed."""
        height, width = window.getmaxyx()
        put(window, height - 1, 0,
            f"planning {done}/{total}: {name}"[:width - 1].ljust(width - 1),
            self.ink("head", curses.A_REVERSE))
        window.refresh()

    @staticmethod
    def outline_lines(outline: list, sizes: dict, keep: str, strays: bool, width: int) -> list:
        """One line per run of the first pass, refusals named, sizes from the last scan."""
        measured = (sizes or {}).get("reclaim") or {}
        at = (sizes or {}).get("measured_at")
        released = [row for row in outline if not row["stray"] and not row["refused"]]
        refused = [row for row in outline if row["refused"]]
        stray = [row for row in outline if row["stray"]]
        known = sum(measured.get(row["run"]) or 0 for row in released)
        out = [(f"{len(released)} runs would be released (keep={keep}), {len(refused)} refused,"
                f" {len(stray)} not runs" + (" (would be removed)" if strays else " (left alone)"), "accent"),
               ((f"sizes from the size scan of {ago(time.time() - at)} ago: about {human(known)}"
                 if at else "no size scan recorded, so no sizes; 'exact' computes them")
                + "; nothing is removed until the runs root is typed", "muted"),
               ("", "")]
        for row in released:
            out.append((f"  release  {row['run'][:60]:<62}{human(measured.get(row['run'])):>8}", ""))
        for row in refused:
            out.append((f"  refused  {row['run'][:60]:<62}{row['refused']}", "warn"))
        for row in stray:
            out.append((f"  {'remove' if strays else 'stray':<7}  {row['run'][:60]:<62}", "muted"))
        return [(text[:max(1, width - 1)], ink) for text, ink in out]

    @staticmethod
    def plan_lines(plan: dict, keep: str, width: int) -> list:
        """One line per run of the exact plan, with what each would free."""
        out = [(f"{len(plan.get('runs') or ())} runs, {len(plan.get('refused') or ())} refused,"
                f" {len(plan.get('strays') or ())} strays,"
                f" {human(storage.reclaim_freed_bytes(plan))} in all, keep={keep}", "accent"),
               ("", "")]
        for item in plan.get("runs") or ():
            freed = (int(item.get("bytes") or 0) + int((item.get("dropped") or {}).get("bytes") or 0)
                     + int((item.get("relinked") or {}).get("bytes") or 0))
            out.append((f"  release  {str(item.get('run'))[:60]:<62}{human(freed):>8}", ""))
        for item in plan.get("refused") or ():
            out.append((f"  refused  {str(item.get('run'))[:60]:<62}{item.get('error')}", "warn"))
        for item in plan.get("strays") or ():
            out.append((f"  stray    {str(item.get('path'))[:60]:<62}{human(item.get('bytes')):>8}", "muted"))
        if plan.get("collected_objects"):
            out.append((f"  collect  {plan['collected_objects']} store objects"
                        f" ({human(plan.get('collected_bytes'))})", ""))
        return [(text[:max(1, width - 1)], ink) for text, ink in out]

    def collect(self, window) -> None:
        try:
            plan = storage.gc(self.store, apply=False)
        except (storage.StorageError, OSError) as error:
            self.message = f"refused: {error}"
            return
        if not (plan["to_trash"] or plan["staging"] or plan["deleted"]):
            self.message = "nothing to collect: every payload is still linked by a run"
            return
        summary = (f"collect: {len(plan['to_trash'])} objects "
                   f"({human(plan['to_trash_bytes'])}) to trash, {len(plan['staging'])} staging, "
                   f"{len(plan['deleted'])} trash entries deleted")
        if self.ask(window, summary + " — apply? [yes/no]:") != "yes":
            self.message = "cancelled"
            return
        try:
            done = storage.gc(self.store, apply=True, controllers_alive=bool(live_runs()))
        except (storage.StorageError, OSError) as error:
            self.message = f"refused: {error}"
            return
        self.message = (f"collected {len(done['to_trash'])} objects "
                        f"({human(done['to_trash_bytes'])}); trash entries deleted: "
                        f"{len(done['deleted'])}")
        self.reload()

    # Loop ------------------------------------------------------------------

    def loop(self, window) -> None:
        self.ink = Palette()
        curses.curs_set(0)
        window.nodelay(True)
        window.timeout(REFRESH_MS)
        watching: RunFacts | None = None
        #: Runs descended through, so ``q`` climbs back to the parent rather
        #: than dropping to the list from four layers down.
        descent: list[RunFacts] = []
        tasks = False
        ticked = time.time()
        while True:
            if tasks:
                self.draw_tasks(window)
            elif watching is not None:
                self.draw_run(window, watching)
            else:
                self.resort()
                self.draw_list(window)
            curses.doupdate()
            key = window.getch()
            if key == -1:
                if not tasks and watching is None and time.time() - ticked >= SUMMARY_TICK_S:
                    ticked = time.time()
                    self.summaries.apply_to(self.facts)
                    self.look_for_launch()
                    self.refresh_cards()
                if tasks:
                    pass  # the roll-up is computed by its worker; the next redraw shows what landed
                elif watching is not None:
                    refreshed = read_facts(watching.path) if watching.path.is_dir() else None
                    if refreshed is None:
                        watching = None
                    else:
                        refreshed.total_bytes, refreshed.reclaim_bytes = (watching.total_bytes,
                                                                         watching.reclaim_bytes)
                        # A child keeps the name it was opened under.
                        refreshed.name, refreshed.attempts = watching.name, watching.attempts
                        watching = refreshed
                        self.live = live_runs() | owner_live_runs([watching])
                continue
            self.message = ""
            if key in (ord("q"), 27):
                if tasks:
                    tasks = False
                    continue
                if watching is not None:
                    watching = descent.pop() if descent else None
                    continue
                self.web_console(False)
                return
            if key == curses.KEY_RESIZE:
                continue
            if key == ord("?"):
                self.web_help(window)
                continue
            if tasks:
                if key == ord("r"):
                    self.reload()
                    self.rollups.request(self.facts)
                continue
            if watching is not None:
                if key == ord("d"):
                    self.release(window, watching)
                    if not watching.path.is_dir():
                        watching = None
                elif key == ord("p"):
                    self.pin(watching)
                elif key == ord("P"):
                    self.pin_node(window, watching)
                elif key == ord("x"):
                    self.stop_run(window, watching)
                elif key == ord("X"):
                    self.finish_run(window, watching)
                elif key == ord("y"):
                    self.clone_run(window, watching)
                elif key == ord("c"):
                    child = self.choose_child(window, watching)
                    if child is not None:
                        descent.append(watching)
                        watching = child
                elif key in (ord("v"), ord("b"), ord("l"), ord("m"), ord("J")):
                    # Five long readings of one run, one scrolling screen: a
                    # scroll fixed in scroll_screen is fixed in all of them.
                    if key == ord("v"):
                        self.trail(window, watching)
                    elif key == ord("J"):
                        self.journal_screen(window, watching)
                    elif key == ord("b"):
                        self.charges_screen(window, watching)
                    elif key == ord("l"):
                        self.cycle_screen(window, watching)
                    else:
                        self.measured_screen(window, watching)
                    window.nodelay(True)
                    window.timeout(REFRESH_MS)
                elif key == ord("r"):
                    self.reload()
                continue
            rows = self.shown
            if key in (curses.KEY_DOWN, ord("j")):
                self.cursor += 1
            elif key in (curses.KEY_UP, ord("k")):
                self.cursor -= 1
            elif key == curses.KEY_NPAGE:
                self.cursor += max(1, window.getmaxyx()[0] - 5)
            elif key == curses.KEY_PPAGE:
                self.cursor -= max(1, window.getmaxyx()[0] - 5)
            elif key == curses.KEY_HOME:
                self.cursor = 0
            elif key == curses.KEY_END:
                self.cursor = len(rows) - 1
            elif key in (curses.KEY_ENTER, 10, 13):
                watching = self.selected_run
            elif key == ord("s"):
                orders = self.orders
                self.order = orders[(orders.index(self.order) + 1) % len(orders)]
            elif key == ord("z"):
                self.measure(not self.show_sizes)
            elif key == ord("w"):
                self.web_console(self.web is None)
            elif key == ord("T"):
                tasks = True
                self.rollups.request(self.facts)
            elif key == ord("n"):
                self.start_run(window)
            elif key == ord("x") and self.selected_run:
                self.stop_run(window, self.selected_run)
            elif key == ord("X") and self.selected_run:
                self.finish_run(window, self.selected_run)
            elif key == ord("y") and self.selected_run:
                self.clone_run(window, self.selected_run)
            elif key == ord("t"):
                names = tuple(GROUPS)
                self.group = names[(names.index(self.group) + 1) % len(names)]
                self.cursor = 0
            elif key == ord("/"):
                self.filter = self.ask(window, "filter:")
                self.cursor = 0
            elif key == ord("r"):
                self.reload()
            elif key == ord("g"):
                self.collect(window)
            elif key == ord("D"):
                self.reclaim_all(window)
            elif key == ord("o"):
                self.desk(window)
            elif key == ord("p") and self.selected_run:
                self.pin(self.selected_run)
            elif key == ord("P") and self.selected_run:
                self.pin_node(window, self.selected_run)
            elif key == ord("c") and self.selected_run:
                self.toggle_pick(self.selected_run)
            elif key == ord("C"):
                self.compare_screen(window)
                window.nodelay(True)
                window.timeout(REFRESH_MS)
            elif key == ord("G"):
                self.restore(window)
            elif key == ord("d"):
                chosen = self.selected
                if isinstance(chosen, RunFacts):
                    self.release(window, chosen)
                elif isinstance(chosen, tuple):
                    self.release_group(window, chosen[1])
            self.cursor = max(0, min(self.cursor, max(0, len(self.shown) - 1)))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-root", help="default: the site profile's runs_root")
    parser.add_argument("--store", help="default: the site profile's rsi_root/artifact_objects")
    parser.add_argument("--site", help="a site profile to read the roots from")
    parser.add_argument("--group", choices=tuple(GROUPS), default="none",
                        help="group the listing by task, by driver or by agent harness")
    parser.add_argument("--sizes", action="store_true",
                        help="also measure what each run holds and what releasing it would free;"
                             " this reads every file under the runs root, which takes minutes")
    parser.add_argument("--quiet-s", type=float, default=3600.0,
                        help="a run whose evidence changed this recently is not released")
    parser.add_argument("--list", action="store_true",
                        help="print the table once and exit, instead of opening the console")
    parser.add_argument("--web", action="store_true",
                        help="serve the console as a page instead of opening the terminal one;"
                             " the terminal console opens the same page with w")
    parser.add_argument("--web-port", type=int, default=DEFAULT_PORT,
                        help=f"the loopback port to serve on (default: {DEFAULT_PORT}); "
                             "use the same port in your SSH LocalForward")
    parser.add_argument("--web-allow-release", action="store_true",
                        help="let the page pin runs and reclaim storage, through the same guards"
                             " and the same typed confirmation; without it the page is read-only")
    parser.add_argument("--web-behind-proxy", action="store_true",
                        help="serve without the secret in the path, for use behind a proxy that "
                             "authenticates; loopback bind only")
    parser.add_argument("--web-allow-launch", action="store_true",
                        help="let the page start, stop and repeat runs; it spends the site's"
                             " compute, so it is a separate permission from reclaiming")
    parser.add_argument("--web-allow-desk", action="store_true",
                        help="let the page answer an outside step a run is waiting"
                             " on; reading the desk needs no rights, answering one"
                             " changes what the run does next")
    args = parser.parse_args(argv)
    found_runs, found_store = site_roots(Path(args.site) if args.site else None)
    runs_root = Path(args.runs_root) if args.runs_root else found_runs
    store = Path(args.store) if args.store else found_store
    if runs_root is None or store is None:
        print("no site profile records runs_root and rsi_root; pass --runs-root and --store",
              file=sys.stderr)
        return 2
    if not runs_root.is_dir():
        print(f"runs root not found: {runs_root}", file=sys.stderr)
        return 2
    chosen_site = Path(args.site) if args.site else None
    destination, public_base = operator_ssh(chosen_site), web_public_base(chosen_site)
    if args.web:
        from multivac_rsi import runs_web
        try:
            service = runs_web.serve(runs_root, store, quiet_s=args.quiet_s,
                                     cache=cache_path(runs_root, store), sizes=args.sizes,
                                     port=args.web_port, allow_release=args.web_allow_release,
                                     allow_launch=args.web_allow_launch,
                                     allow_desk=args.web_allow_desk,
                                     path_secret=not args.web_behind_proxy)
        except OSError as error:
            print(f"could not open web console on port {args.web_port}: {error}; "
                  "close the existing console or choose --web-port PORT and update LocalForward",
                  file=sys.stderr)
            return 2
        if args.web_behind_proxy and not public_base:
            # The proxy in front owns the address, and it is the one the browser
            # already has; printing a loopback URL here would only mislead.
            print(f"serving on {service.url} with no secret in the path, for the proxy in front")
            print("open it at whatever path that proxy serves this port under")
        else:
            print(service.connection_help(destination, public_base=public_base))
        if not args.web_allow_release:
            print("read-only; pass --web-allow-release to pin runs and reclaim storage from the page")
        if not args.web_allow_launch:
            print("pass --web-allow-launch to start, stop and repeat runs from the page")
        open_browser(service.public_url(public_base) or service.url)
        try:
            service.thread.join()
        except KeyboardInterrupt:
            pass
        service.stop()
        return 0
    if args.list:
        listed = list_facts(runs_root)
        live = live_runs() | owner_live_runs(listed)
        print(f"{'run':<36}{'task':<24}{'driver':<28}{'L':>2} {'state':<11}{'started':<13}"
              f"{'h':>6} scored")
        for item in listed:
            state = RUNNING if item.path.resolve() in live else item.state
            span = run_window(item, state == RUNNING)
            hours = f"{span['hours']:.1f}" if span["hours"] is not None else "-"
            print(f"{item.name[:35]:<36}{item.task[:23]:<24}"
                  f"{(item.harness + '/' + item.model)[:27]:<28}{item.layers:>2} "
                  f"{state:<11}{clock(item.started):<13}{hours:>6} {score_text(item)}")
        return 0
    console = Console(runs_root, store, quiet_s=args.quiet_s, sizes=args.sizes,
                      cache=cache_path(runs_root, store),
                      web_release=args.web_allow_release, web_launch=args.web_allow_launch,
                      web_port=args.web_port, operator_ssh=destination, public_base=public_base)
    console.group = args.group
    Glyphs.ascii = not unicode_terminal()
    try:
        curses.wrapper(console.loop)
    finally:
        console.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
