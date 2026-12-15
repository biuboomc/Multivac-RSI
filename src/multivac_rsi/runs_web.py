"""The run console as a page, for when a terminal is not where you are.

The same facts, the same chart and the same storage guards as ``python -m
multivac_rsi.runs``: this answers them over HTTP and draws them in a browser instead
of in curses.  Both read through :mod:`multivac_rsi.run_facts`, so a run has one
description and not two, and releasing one goes through :mod:`multivac_rsi.storage`
here exactly as it does there -- plan first, then the run's own name typed back.

With ``--web-behind-proxy`` the secret is left out for an explicitly configured,
authenticated reverse proxy forwarding to the loopback port. The proxy decides
who may reach it. A non-loopback bind is refused in that mode. This service
does not discover or depend on any deployment's proxy.

By default the server binds to the loopback address and puts a secret in the path, because
a listing names a site's tasks, models and endpoints, and releasing a run
deletes evidence.  Reaching it from another machine is an SSH tunnel, which the
console prints for you; nothing here opens a port to a network.  Destructive
actions stay refused unless the run that started the server was told to allow
them, so a page left open in a browser cannot delete a site's evidence.
"""

from __future__ import annotations

import copy
import hmac
import ipaddress
import html as _html
import json
import os
import re
import secrets
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from multivac_rsi import storage
from multivac_rsi.run_compare import TaskRollup, compare
from multivac_rsi.run_facts import (ZONE, AttemptSummaries, budget, chart, clock, counts, cycle,
                               human, leases, list_facts, live_runs, owner_live_runs, highlights, narrative,
                               placement, placement_text, read_facts, receipts, spend, split_reuse,
                               stream_lines, structure, window)

#: A run directory name, as the only thing a request may name.  Anything else
#: cannot reach the filesystem: no request builds a path from request text.
RUN_NAME = re.compile(r"[A-Za-z0-9._-]{1,128}")
#: A store object's identity. ``storage.restore`` globs the trash with whatever
#: it is handed, so the digest is checked here against the store's own rule --
#: the one ``artifacts.ObjectStore.lookup`` enforces, 64 lowercase hex digits --
#: before any of it reaches the filesystem.
OBJECT_ID = re.compile(r"[0-9a-f]{64}")
#: How stale a listing may be before a fresh one is read. A served console reads it in its own thread
#: (:meth:`Catalog.start_refresher`), so a request never pays for it; a catalog used on its own still does.
MIN_REFRESH_S = 1.5
#: How old the task roll-up may be before a request starts a newer one (in the background).
ROLLUP_FRESH_S = 60.0
#: How many trajectory entries a run's detail carries. Waiting collapses,
#: so this counts things that happened rather than rows that were written.
TRAJECTORY_ENTRIES = 200
#: How many ledger entries a run's detail carries, newest last.
LEDGER_ENTRIES = 200
#: A stable port lets an ordinary SSH LocalForward work across console sessions.
DEFAULT_PORT = 8765
#: How many raw journal rows one request may carry. A window, not a tail: the
#: rows that say what a run decided are outnumbered by its waiting, so a reader
#: needs to move through the file rather than be handed the end of it.
JOURNAL_ROWS = 400


def ssh_session() -> bool:
    """Whether this process was started in a standard SSH session."""
    return any(os.environ.get(key) for key in ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY"))


def describe(facts, live: set, *, running: bool | None = None) -> dict:
    """One run as the page lists it: descriptive fields only, no payload read.

    ``best``, ``first`` and ``delta`` are the step chart's (see
    ``run_facts.attempt_summary``), so the list and the detail page count the
    same attempts and name the same best; ``delta`` is the gain in the declared
    direction, so a positive one is an improvement for a minimised metric too.
    Until the chart has been read they are absent rather than guessed.

    ``running``, when the caller already knows it (:attr:`Catalog.running`), saves resolving the run's path
    against ``live``: for a whole listing that was 401 resolves on every request.
    """
    summary = facts.attempts or {}
    best = summary.get("best")
    first = summary.get("first")
    running = facts.path.resolve() in live if running is None else bool(running)
    span = window(facts, running)
    return {
        "name": facts.name,
        "task": facts.task,
        "harness": facts.harness,
        "model": facts.model,
        "driver": f"{facts.harness} / {facts.model}",
        "layers": facts.layers,
        "state": "running" if running else facts.state,
        "stop": facts.stop,
        "started": facts.started,
        # A live run's window ends now, not at its last row: see run_facts.window.
        "ended": span["end"],
        "hours": span["hours"],
        "so_far": span["so_far"],
        "idle_s": facts.idle_s,
        # "waiting for compute: lease starting for 25m" while a live run's lease has no machine yet.
        "placement": placement_text(placement(facts.path)) if running else None,
        "scores": list(facts.scores),
        "rounds": len(facts.rounds),
        "attempts": summary.get("attempts"),
        "summarised": facts.attempts is not None,
        "direction": summary.get("direction"),
        "metric": summary.get("metric"),
        "best": best,
        "first": first,
        "delta": summary.get("gain"),
        # At most 32 [stack_tokens, best] points of the step chart, for the list's small chart.
        "steps": summary.get("steps") or [],
        **({"pool_rescored": True, "pool_size": summary.get("pool_size")}
           if summary.get("pool_rescored") else {}),
        "verdict": dict(facts.verdict),
        "children": facts.children,
        "activations": len(facts.activations),
        "pinned": facts.pinned,
        "released": facts.released,
        "total_bytes": facts.total_bytes,
        "reclaim_bytes": facts.reclaim_bytes,
        "total_human": human(facts.total_bytes),
        "reclaim_human": human(facts.reclaim_bytes),
        "fork_lineage": dict(facts.fork_lineage) if getattr(facts, "fork_lineage", None) else None,
        "resume_count": int(getattr(facts, "resume_count", 0) or 0),
    }


def render_lineage_badges_html(fork_lineage: dict | None, resume_count: int = 0) -> str:
    """Render read-only fork-lineage and resume-count pill badges with strict HTML escaping."""
    parts: list[str] = []
    if isinstance(fork_lineage, dict):
        parent_raw = fork_lineage.get("parent_run_id")
        attempt_raw = fork_lineage.get("forked_after_attempt")
        parent_str = str(parent_raw) if parent_raw else ""
        attempt_str = str(attempt_raw) if attempt_raw else ""
        if parent_str or attempt_str:
            parent_esc = _html.escape(parent_str or "?", quote=True)
            attempt_esc = "@" + _html.escape(attempt_str, quote=True) if attempt_str else ""
            wall = fork_lineage.get("forked_at_wall")
            title_attr = ""
            if isinstance(wall, (int, float)) and not isinstance(wall, bool):
                title_attr = f' title="forked {_html.escape(clock(wall), quote=True)}"'
            parts.append(f'<span class="pill lineage"{title_attr}>forked from {parent_esc}{attempt_esc}</span>')
    if isinstance(resume_count, int) and not isinstance(resume_count, bool) and resume_count > 0:
        parts.append(f'<span class="pill resumed">resumed \u00d7{_html.escape(str(resume_count), quote=True)}</span>')
    return " ".join(parts)



def _volume_report(store: Path) -> dict:
    """Disk usage for ``store``, read with one ``statvfs`` and no directory walks."""
    store = Path(store)
    volume: dict = {"unreadable": ""}
    try:
        usage = shutil.disk_usage(store)
    except OSError as problem:
        # A shared network volume can refuse a statvfs outright. Saying so is
        # not the same as reporting a volume with no free space on it.
        volume["unreadable"] = type(problem).__name__
    else:
        volume.update(total_bytes=usage.total, used_bytes=usage.used, free_bytes=usage.free,
                      total_human=human(usage.total), used_human=human(usage.used),
                      free_human=human(usage.free))
    return volume


def storage_report(runs_root: Path, store: Path) -> dict:
    """What the volume holds, read without walking it.

    Deliberately not :func:`multivac_rsi.storage.status`, which attributes every byte
    to a run and therefore reads every file under the runs root -- minutes on a
    site's volume, and that is what "measure volume" is for. The one number an
    operator reclaims against is the volume's free space, and it must not be
    behind a walk: everything here is one ``statvfs`` and three directory
    listings.

    ``defaults`` is :data:`multivac_rsi.storage.STORAGE_DEFAULTS`, the limits a run's
    :class:`~multivac_rsi.storage.StorageGuard` is given unless its own configuration
    overrides them. It is reported because free space below that floor is not a
    number but an event: a launch is refused and a running Agent's submissions
    are refused with it, and an operator reading this page is the person who
    then frees space.
    """
    runs_root, store = Path(runs_root), Path(store)
    volume = _volume_report(store)

    def count(path: Path) -> int:
        try:
            return sum(1 for _entry in path.iterdir())
        except OSError:
            return 0

    return {
        "volume": volume,
        "store": {"objects": count(store / "objects"), "staging": count(store / "staging"),
                  "trash": count(store / "trash")},
        "defaults": dict(storage.STORAGE_DEFAULTS),
        "defaults_human": {name: human(value)
                           for name, value in storage.STORAGE_DEFAULTS.items()},
        "levels": list(storage.LEVELS),
    }


def recorded_nodes(run_dir: Path) -> list:
    """The nodes a run sealed: an id, what kind, how big, whether it is pinned.

    ``run_nodes.list_nodes`` answers with the node's path as well, and a path
    under the runs root is the site's, so it is dropped here rather than in each
    caller. A node matters to a reader for two reasons and this carries both: it
    is a point a new run can be started from (``--from-node``), and it can be
    pinned so that releasing the run keeps it.
    """
    from multivac_rsi.run_nodes import list_nodes

    try:
        found = list_nodes(Path(run_dir))
    except (OSError, ValueError, KeyError):
        return []
    return [{"node_id": str(item.get("node_id") or ""), "kind": item.get("kind"),
             "bytes": item.get("bytes"), "pinned": bool(item.get("pinned"))}
            for item in found]


def journal(path: Path, *, start: int = 0, limit: int = JOURNAL_ROWS, event: str = "") -> dict:
    """The raw trajectory: every row as it was written, numbered and censused.

    A run's detail carries a *reading* of the trajectory -- waiting collapsed,
    and each row reduced to the fields :func:`multivac_rsi.run_facts.highlights`
    knows how to name. That is the right default and it is not the whole row.
    Measured on ac001-val-gepa-20261106a, 69 of its 198 rows carry no field
    ``run_facts.NOTABLE`` names -- 45 ``eval.wait``, 12 ``eval.status``, 4
    ``eval.last_result``, 2 ``eval.task_view``, and one each of
    ``monitor_rules_layered``, ``reference_bound``, ``loop_started``,
    ``loop_finished``, ``describe`` and ``eval.request_final``. Those rows
    reach the page as a bare event name with nothing beside them, and what
    they say is in the file and nowhere on the screen. (``loop_step_started``
    was the twenty of them this was first written about, until ``NOTABLE``
    gained the four fields a loop step is; the rest did not go away.)

    So this answers with the rows, not a reading of them, and it answers three
    questions a reader of a real journal has:

    ``census``
        what the file is made of, every event with its count, commonest first.
        On a layered run this is the single most informative line there is:
        619 of 712 rows were ``layer.await``.
    ``event``
        one event's rows only, so the 93 rows that are not the waiting can be
        read as a sequence.
    ``start``
        where in the file to read from, numbered from the beginning. Negative
        means the newest window, because a live run is read from its end.

    ``n`` is a row's place in the whole file and does not change when the window
    or the event filter does: it is the only stable way to say which row.
    """
    path = Path(path)
    census: dict = {}
    total, matched = 0, 0
    rows: list = []
    width = max(1, min(int(limit), JOURNAL_ROWS))
    newest = int(start) < 0
    begin = 0 if newest else max(0, int(start))
    for index, row in enumerate(stream_lines(path)):
        total = index + 1
        name = str(row.get("event") or "")
        census[name] = census.get(name, 0) + 1
        if event and name != event:
            continue
        place = matched
        matched += 1
        if newest:
            rows.append({"n": index, "row": row})
            if len(rows) > width:
                rows.pop(0)
        elif begin <= place < begin + width:
            rows.append({"n": index, "row": row})
    return {
        "rows": rows, "total": total, "matched": matched, "event": event, "limit": width,
        "start": max(0, matched - len(rows)) if newest else begin,
        "census": [{"event": name, "count": count}
                   for name, count in sorted(census.items(), key=lambda pair: (-pair[1], pair[0]))],
    }


class _SingleFlight:
    """Coalesce concurrent in-flight calls on the same key with zero post-completion TTL."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._inflight: dict = {}

    def run(self, key, compute):
        with self._lock:
            slot = self._inflight.get(key)
            if slot is None:
                slot = {"event": threading.Event(), "result": None, "error": None, "waiters": 0}
                self._inflight[key] = slot
                leader = True
            else:
                slot["waiters"] += 1
                leader = False
        if not leader:
            slot["event"].wait()
            if slot["error"] is not None:
                raise slot["error"]
            return copy.deepcopy(slot["result"])
        failed = False
        result = None
        try:
            result = compute()
        except BaseException as exc:
            failed = True
            slot["error"] = exc
            raise
        finally:
            try:
                with self._lock:
                    if self._inflight.get(key) is slot:
                        del self._inflight[key]
                    has_waiters = slot["waiters"] > 0
                if not failed:
                    slot["result"] = result
                    leader_out = copy.deepcopy(result) if has_waiters else result
            except BaseException as exc:
                slot["error"] = exc
                raise
            finally:
                slot["event"].set()
        return leader_out


class Catalog:
    """The listing the page reads, refreshed on demand and shared by its requests.

    Its own snapshot rather than a terminal console's, so the page serves
    whether or not one is open, and so an HTTP thread never reads half of what
    the drawing thread is changing.

    A served console reads the runs root in one thread of its own (:meth:`start_refresher`); a request only
    asks for a pass (:meth:`ensure`) and answers from the last one. Before, every request that found the
    listing older than :data:`MIN_REFRESH_S` read all of it while holding :attr:`lock`, and every other
    request waited: on the control host (401 runs, 2026-11-22) a pass took 4-5 s, the page asks four things
    every 4 s, and answers took 3-17 s -- past the page's 30 s limit in a run's first minutes, which emptied
    the overview.
    """

    #: Set by the service that owns this catalog; the page shows what it may do.
    can_launch = False
    #: Likewise for reclaiming: the listing draws group headings, and whether a
    #: heading may be reclaimed as one is a fact the listing has to carry.
    can_release = False

    def __init__(self, runs_root: Path, store: Path, *, quiet_s: float = 3600.0,
                 cache: Path | None = None, sizes: bool = False):
        from multivac_rsi.runs import ScanGuard, SizeScan, load_sizes

        self._load_sizes = load_sizes
        self.runs_root, self.store = Path(runs_root), Path(store)
        self.quiet_s = quiet_s
        self.cache = cache
        self.lock = threading.RLock()
        self.facts: list = []
        self.live: set = set()
        self.at = 0.0
        self.scan = None
        self.summaries = AttemptSummaries()
        #: The per-task roll-up, computed off the request path (run_compare.TaskRollup).
        self.rollups = TaskRollup()
        self.remembered = load_sizes(cache) if (cache and sizes) else {}
        self.show_sizes = False
        #: Whether a scan may start now: one at a time here and across consoles, 10 minutes apart.
        self.guard = ScanGuard(self.runs_root, self.store, cache=cache, scan_class=SizeScan)
        #: What the guard said the last time sizes were turned on.
        self.scan_note = ""
        self._site = None
        self._feeds = None
        self._semantic = None
        #: The listed paths a controller is working on, from the last pass: what :attr:`live` (resolved
        #: paths) says about each run, worked out once a pass rather than once a request.
        self.running: set = set()
        #: How many passes have read the runs root.
        self.passes = 0
        #: One pass at a time; it reads outside :attr:`lock`.
        self._passing = threading.Lock()
        self._flight = _SingleFlight()
        self._refresher: threading.Thread | None = None
        self._asked = threading.Event()
        self._halt = threading.Event()
        if sizes:
            self.measure(True)
        else:
            self.refresh(force=True)

    def refresh(self, *, force: bool = False) -> None:
        """Read the runs root again, unless the last pass is younger than :data:`MIN_REFRESH_S` (``force``:
        read it anyway, as a write does before it answers).

        One pass at a time: a caller that finds one under way waits for it and then decides afresh. The pass
        reads outside :attr:`lock`, and the lock is held only to swap the result in, so a request reading the
        last pass is never held up by the next.
        """
        with self._passing:
            with self.lock:
                if not force and time.time() - self.at < MIN_REFRESH_S:
                    return
                remembered, scan = self.remembered, self.scan
            facts = list_facts(self.runs_root)
            live = live_runs() | owner_live_runs(facts)
            running = {item.path for item in facts if item.path.resolve() in live}
            for item in facts:
                item.total_bytes = (remembered.get("total") or {}).get(item.name)
                item.reclaim_bytes = (remembered.get("reclaim") or {}).get(item.name)
            if scan is not None:
                scan.apply_to(facts)
            self.summaries.apply_to(facts)
            with self.lock:
                self.facts, self.live, self.running, self.at = facts, live, running, time.time()
                self.passes += 1

    def ensure(self) -> None:
        """What a request calls instead of :meth:`refresh`.

        With the refresher running it reads nothing: it asks for a pass and the request answers from the last
        one, at most :data:`MIN_REFRESH_S` plus one pass old. Without it (a catalog used on its own) it is
        :meth:`refresh`, as before.
        """
        if self._refresher is not None and self._refresher.is_alive():
            self._asked.set()
            return
        self.refresh()

    def start_refresher(self) -> None:
        """Read the runs root in a thread of this catalog's own, when a request has asked since the last pass
        and the last pass is at least :data:`MIN_REFRESH_S` old. A console nobody is reading reads nothing."""
        if self._refresher is not None and self._refresher.is_alive():
            return
        self._halt.clear()

        def loop() -> None:
            while not self._halt.is_set():
                self._asked.wait()
                if self._halt.is_set():
                    return
                self._asked.clear()
                with self.lock:
                    early = MIN_REFRESH_S - (time.time() - self.at)
                if early > 0 and self._halt.wait(early):
                    return
                try:
                    self.refresh(force=True)
                except Exception:  # noqa: BLE001 - the thread outlives one bad pass; the next request asks again
                    pass

        self._refresher = threading.Thread(target=loop, name="catalog-refresh", daemon=True)
        self._refresher.start()

    def measure(self, on: bool) -> None:
        """Start or stop the volume scan, which is the only thing here that reads the disk."""
        with self.lock:
            self.show_sizes = bool(on)
            if not on:
                if self.scan is not None and not self.scan.finished:
                    self.scan.stopped.set()
                self.scan = None
                self.remembered = {}
            else:
                self.remembered = self._load_sizes(self.cache) if self.cache else {}
                if self.scan is None or self.scan.finished:
                    scan, self.scan_note = self.guard.start()
                    if scan is not None:
                        self.scan = scan
        # Outside the lock: a pass takes the lock only after it has read, and one under way in the refresher
        # holds _passing, which this waits for.
        self.refresh(force=True)

    def activity(self):
        """The activity feeds (:mod:`multivac_rsi.activity.feed`) the pages read a run's timeline from.

        Started on first use. One background thread reads them; a request only takes a feed's
        current answer, so opening a run's conversation never reads its files on the request path.
        """
        with self.lock:
            if self._feeds is None:
                from multivac_rsi.activity.feed import Feeds
                self._feeds = Feeds()
                self._feeds.start()
            return self._feeds

    def semantic(self):
        """Driver-backed semantic trajectory summarizer (:mod:`multivac_rsi.activity.semantic`)."""
        with self.lock:
            if self._semantic is None:
                from multivac_rsi.activity.semantic import SemanticService
                def _load_site():
                    try:
                        _p, s = self.site()
                        return s
                    except Exception:
                        return None
                self._semantic = SemanticService(site_loader=_load_site, max_workers=3)
            return self._semantic

    def close(self) -> None:
        self._halt.set()
        self._asked.set()
        with self.lock:
            if self._feeds is not None:
                self._feeds.stop()
                self._feeds = None
            if self._semantic is not None:
                self._semantic.close()
                self._semantic = None

    def site(self):
        """The site profile a launch acts on, loaded once and kept.

        A console that cannot find one still lists and reclaims runs; it just
        cannot start them, which is what it then says.
        """
        if self._site is None:
            from multivac_rsi.run_control import site_profile
            self._site = site_profile()
        return self._site

    def listing(self) -> dict:
        def compute() -> dict:
            self.ensure()
            with self.lock:
                # What the summary worker has finished since the last pass; reads no file.
                self.summaries.fill(self.facts)
                facts = list(self.facts)
                live = set(self.live)
                running = set(self.running)
                show_sizes = self.show_sizes
                scan_note = self.scan_note if show_sizes else ""
                scan_progress = self.scan.progress() if self.scan else ""
                scan_store = self.scan.summary() if self.scan else {}
            return {
                "runs": [describe(item, live, running=item.path in running) for item in facts],
                "zone": ZONE,
                "roots": {"runs": str(self.runs_root), "store": str(self.store)},
                "sizes": {"on": show_sizes,
                          # Why no scan is running when one was asked for: another console holds
                          # the volume's scan, or the last one finished less than 10 minutes ago.
                          "note": scan_note,
                          "progress": scan_progress,
                          "store": scan_store},
                "quiet_s": self.quiet_s,
                "can_launch": self.can_launch,
                "can_release": self.can_release,
            }

        flight = getattr(self, "_flight", None)
        return flight.run("listing", compute) if flight is not None else compute()

    def find(self, name: str):
        """The run a request named, or ``None``; the name never builds a path by itself."""
        self.ensure()
        with self.lock:
            for item in self.facts:
                if item.name == name:
                    return item
        return None


class Quiet(ThreadingHTTPServer):
    """A server that reports nothing on stderr.

    The terminal console is drawn with curses, and a traceback printed over it
    leaves the screen unreadable until the next full redraw; the request gets a
    500 and the page shows it instead.
    """

    daemon_threads = True

    def handle_error(self, request, client_address) -> None:
        return


#: How often the serving loop looks for a stop (socketserver's poll interval); :meth:`Service.stop` waits up
#: to this long. socketserver's own 0.5 s cost every stop half a second, and the test suite stops a
#: console in about a hundred tests.
STOP_POLL_S = 0.1


class Service:
    """A bound, running web console: its URL, its secret and how to stop it."""

    def __init__(self, catalog: Catalog, *, host: str = "127.0.0.1", port: int = 0,
                 allow_release: bool = False, allow_launch: bool = False,
                 allow_desk: bool = False, path_secret: bool = True):
        self.catalog = catalog
        if not path_secret and host not in ("127.0.0.1", "::1", "localhost"):
            # Without the secret the only thing between the page and a caller is
            # whatever is proxying it, and nothing proxies a public bind.
            raise ValueError("serving without the path secret needs a loopback bind")
        #: Empty when something in front of this server does the authenticating.
        self.token = secrets.token_urlsafe(24) if path_secret else ""
        self.allow_release = bool(allow_release)
        # Starting a run spends a site's compute and stopping one ends work in
        # progress, so it is its own permission and not part of reclaiming.
        self.allow_launch = bool(allow_launch)
        self.allow_desk = allow_desk
        catalog.can_launch = self.allow_launch
        catalog.can_release = self.allow_release
        # Requests answer from the last pass; this thread reads the runs root (Catalog.ensure).
        catalog.start_refresher()
        # Proactively index live runs' semantic episodes into monitor_semantic.jsonl in the background
        # so opening the UI hits pre-cached summaries instead of computing on request.
        if not os.environ.get("PYTEST_CURRENT_TEST"):
            catalog.semantic().start_watcher(catalog)
        self.server = Quiet((host, port), _handler(self))
        self.host, self.port = self.server.server_address[:2]
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": STOP_POLL_S},
                                       daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/" + (f"{self.token}/" if self.token else "")

    def tunnel(self, user_host: str = "") -> str:
        """The command that reaches this console from another machine.

        The destination is the site profile's ``operator_ssh`` when it has one,
        because only the deployment knows the name an operator's ssh config
        reaches it by; failing that, the address this shell arrived on, when
        the client could dial it again; failing that, a placeholder, because a
        wrong destination is worse than an obvious blank.
        """
        return (f"ssh -N -L {self.port}:127.0.0.1:{self.port} "
                f"{user_host or ssh_destination() or '<how you reach this host>'}")

    def connection_help(self, user_host: str = "", *, public_base: str = "") -> str:
        """An address, and standard SSH instructions when viewed remotely.

        The remote process cannot inspect the browser machine's SSH config or
        know whether it already forwards a port. Explain the fallback without
        declaring a working forwarding session broken.
        """
        public = self.public_url(public_base)
        if public:
            return f"Open in your browser: {public}"
        if not ssh_session():
            return f"Open in your browser: {self.url}"
        destination = user_host or ssh_destination()
        alias = destination.rsplit("@", 1)[-1] if destination else "your-ssh-alias"
        return "\n".join([
            "Open in your LOCAL browser:",
            f"  {self.url}",
            "Already forwarding this port? Open the address above.",
            "This remote process cannot check your local SSH forwarding.",
            "If it does not open, edit the SSH config on your LOCAL computer:",
            "  ~/.ssh/config  (Windows: %USERPROFILE%\\.ssh\\config)",
            "Add LocalForward under the Host entry you normally connect to:",
            f"  Host {alias}",
            f"      LocalForward 127.0.0.1:{self.port} 127.0.0.1:{self.port}",
            f"Then reconnect: ssh {destination or alias}",
            "Editing config does not change an existing SSH connection.",
            "Or leave this session open and run in another LOCAL terminal:",
            f"  {self.tunnel(user_host)}",
            "If the local port is busy, check for an existing forwarding session.",
        ])

    def public_url(self, base: str) -> str:
        """Where a browser reaches this page when a proxy fronts this host.

        Some deployments already expose this machine's loopback ports through
        something that authenticates, which makes the tunnel redundant and the
        page an address one can simply open. Only the site knows the shape of
        that address, so it supplies the template and this fills in the port
        and the page's own secret. A proxy that serves one fixed path has no
        port to fill in, and then the address is used as it was written.
        """
        if not base:
            return ""
        prefix = base.format(port=self.port) if "{port}" in base else base
        if not prefix.endswith("/"):
            prefix += "/"
        return prefix + (f"{self.token}/" if self.token else "")

    def authorized(self, token: str) -> bool:
        # An empty secret is not a secret every caller happens to know: the
        # no-secret mode never asks this, and nothing else may pass by guessing.
        return bool(self.token) and hmac.compare_digest(token, self.token)

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.catalog.close()


def _handler(service: Service):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "multivac-rsi-runs"

        def log_message(self, *_args) -> None:
            """Say nothing: a line on stderr lands on top of the curses console."""

        # Request plumbing ---------------------------------------------------

        def _send(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            # Nothing on the page comes from anywhere else, and nothing it
            # holds may be embedded by anything else.
            self.send_header("Content-Security-Policy",
                             "default-src 'none'; style-src 'unsafe-inline'; "
                             "script-src 'unsafe-inline'; img-src data:; connect-src 'self'")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload) -> None:
            self._send(status, json.dumps(payload).encode("utf-8") + b"\n", "application/json")

        def _route(self) -> str | None:
            """The path under the secret, or ``None`` when the secret is wrong."""
            path = urlparse(self.path).path
            if not service.token:
                # Served behind something that authenticated the caller already,
                # so the whole path is the route and there is nothing to check.
                return path or "/"
            parts = path.split("/", 2)
            if len(parts) < 2 or not service.authorized(parts[1]):
                return None
            return "/" + (parts[2] if len(parts) > 2 else "")

        def _body(self) -> dict:
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return {}
            if length <= 0 or length > 64_000:
                return {}
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
            except (OSError, UnicodeDecodeError, ValueError):
                return {}
            return payload if isinstance(payload, dict) else {}

        def _named_run(self, payload: dict):
            name = str(payload.get("run") or "")
            return self.catalog.find(name) if RUN_NAME.fullmatch(name) else None

        @property
        def catalog(self) -> Catalog:
            return service.catalog

        # Requests -----------------------------------------------------------

        def do_GET(self) -> None:  # noqa: N802 - the base class names it
            self._guard(self._get)

        def do_POST(self) -> None:  # noqa: N802 - the base class names it
            self._guard(self._post)

        def _guard(self, answer) -> None:
            """Answer, and turn anything unexpected into a 500 the page can show."""
            try:
                answer()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as error:  # noqa: BLE001 - a bad request must not take the server
                try:
                    self._json(500, {"error": f"{type(error).__name__}: {error}"})
                except OSError:
                    pass

        def _get(self) -> None:
            route = self._route()
            if route is None:
                self._json(404, {"error": "not found"})
                return
            if route in ("/", ""):
                self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
                return
            if route == "/api/runs":
                self._json(200, self.catalog.listing())
                return
            if route == "/api/storage":
                # Counted from this catalog's own runs and not from live_runs()
                # whole: that set is every controller on the host, including
                # ones under another runs root, and this panel is about this one.
                self.catalog.ensure()
                with self.catalog.lock:
                    found = list(self.catalog.facts)
                    running = set(self.catalog.running)
                self._json(200, {
                    **storage_report(self.catalog.runs_root, self.catalog.store),
                    "runs": {"count": len(found),
                             "live": sum(1 for item in found if item.path in running),
                             "pinned": sum(1 for item in found if item.pinned),
                             "released": sum(1 for item in found if item.released)},
                    "roots": {"runs": str(self.catalog.runs_root),
                              "store": str(self.catalog.store)},
                    "quiet_s": self.catalog.quiet_s,
                    "can_release": service.allow_release,
                })
                return
            if route == "/api/desk":
                # Reading a desk is reading the run's own record, so it needs
                # no rights beyond the listing's; answering it is the POST.
                self.catalog.ensure()
                with self.catalog.lock:
                    found = list(self.catalog.facts)
                self._json(200, {"open": _desk_rows(found),
                                 "can_answer": service.allow_desk})
                return
            if route == "/api/tasks":
                # Every run's curve, read by a worker: the answer is the last
                # roll-up, marked computing while a newer one is read.
                self.catalog.ensure()
                with self.catalog.lock:
                    found = list(self.catalog.facts)
                self.catalog.rollups.request(found, older_than=ROLLUP_FRESH_S)
                state = self.catalog.rollups.answer()
                self._json(200, {"tasks": state["tasks"] or [], "computing": state["computing"],
                                 "ready": state["tasks"] is not None, "at": state["at"],
                                 "error": state["error"]})
                return
            if route == "/api/launch/options":
                if not service.allow_launch:
                    self._json(403, {"error": "this console was opened without launch rights"})
                    return
                from multivac_rsi.run_control import examples, fragments
                # A recorded node is what makes "start from where that run got
                # to" possible, and only the run directory knows which of its
                # nodes were sealed. The page cannot offer --from-node unless it
                # is told, which is why the browser could not start a run the
                # launch script has always been able to start.
                self.catalog.ensure()
                with self.catalog.lock:
                    found = list(self.catalog.facts)
                nodes = {}
                for item in found:
                    recorded = [node["node_id"] for node in recorded_nodes(item.path)]
                    if recorded:
                        nodes[item.name] = recorded
                self._json(200, {"examples": examples(), "fragments": fragments(),
                                 "nodes": nodes})
                return
            if route.startswith("/api/journal/"):
                name = unquote(route[len("/api/journal/"):])
                facts = self.catalog.find(name) if RUN_NAME.fullmatch(name) else None
                if facts is None:
                    self._json(404, {"error": "no such run"})
                    return
                query = parse_qs(urlparse(self.path).query)

                def asked(field: str, fallback: str = "") -> str:
                    values = query.get(field) or []
                    return values[0] if values else fallback

                def number(field: str, fallback: int) -> int:
                    try:
                        return int(asked(field) or fallback)
                    except ValueError:
                        return fallback

                # ``child`` reads a nested run's own journal. A layered run
                # does its work in a child -- on this site 67 of 176 runs have
                # one, and the parent's journal is mostly ``layer.await`` --
                # so without this the page shows the waiting and not the work.
                # The id never builds a path: it is matched against the
                # children actually found under the run.
                where = facts.path
                child_id = asked("child")
                if child_id:
                    from multivac_rsi.child_runs import child_run_path
                    where = child_run_path(facts.path, child_id)
                    if where is None:
                        self._json(404, {"error": "no such child run"})
                        return
                self._json(200, {"child": child_id,
                                 **journal(where / "monitor_trajectory.jsonl",
                                           start=number("start", 0),
                                           limit=number("limit", JOURNAL_ROWS),
                                           event=asked("event"))})
                return
            if route == "/api/overview":
                self._json(200, overview(self.catalog))
                return
            if route.startswith("/api/activity/"):
                # What the run did, row by row, for a page that stays open: the
                # first answer (since=0) is every row, later ones only what
                # changed since the generation the page holds. The rows are
                # read_run's, already redacted; see multivac_rsi.activity.feed for
                # how a page applies an answer.
                name = unquote(route[len("/api/activity/"):])
                facts = self.catalog.find(name) if RUN_NAME.fullmatch(name) else None
                if facts is None:
                    self._json(404, {"error": "no such run"})
                    return
                query = parse_qs(urlparse(self.path).query)
                child_id = (query.get("child") or [""])[0]
                where = facts.path
                if child_id:
                    # Matched against the children found under the run, as
                    # /api/journal does: the id never builds a path.
                    from multivac_rsi.child_runs import child_run_path
                    where = child_run_path(facts.path, child_id)
                    if where is None:
                        self._json(404, {"error": "no such child run"})
                        return
                try:
                    since = max(0, int((query.get("since") or ["0"])[0]))
                except ValueError:
                    since = 0
                answer = self.catalog.activity().feed(where).answer(since)
                self._json(200, {"child": child_id, **answer})
                return
            if route.startswith("/api/semantic/"):
                name = unquote(route[len("/api/semantic/"):])
                facts = self.catalog.find(name) if RUN_NAME.fullmatch(name) else None
                if facts is None:
                    self._json(404, {"error": "no such run"})
                    return
                query = parse_qs(urlparse(self.path).query)
                child_id = (query.get("child") or [""])[0]
                where = facts.path
                if child_id:
                    from multivac_rsi.child_runs import child_run_path
                    where = child_run_path(facts.path, child_id)
                    if where is None:
                        self._json(404, {"error": "no such child run"})
                        return
                summarize = (query.get("summarize") or ["1"])[0] not in ("0", "false", "no")
                refresh = (query.get("refresh") or ["0"])[0] in ("1", "true", "yes")
                try:
                    raw_limit = int((query.get("limit") or ["50"])[0])
                except ValueError:
                    raw_limit = 50
                limit = None if raw_limit <= 0 else raw_limit
                with self.catalog.lock:
                    is_live = facts.path in self.catalog.running
                feed = self.catalog.activity().feed(where)
                answer = self.catalog.semantic().build_view(
                    where, feed, summarize=summarize, refresh=refresh, is_live=is_live, limit=limit
                )
                self._json(200, {"child": child_id, **answer})
                return
            if route.startswith("/api/run/"):
                name = unquote(route[len("/api/run/"):])
                facts = self.catalog.find(name) if RUN_NAME.fullmatch(name) else None
                if facts is None:
                    self._json(404, {"error": "no such run"})
                    return

                def compute() -> dict:
                    control = {"recorded": False, "alive": False}
                    inputs = None
                    try:
                        _site_path, site = self.catalog.site()
                        from multivac_rsi.run_control import controller, launch_inputs
                        control, inputs = controller(site, name), launch_inputs(site, name)
                    except Exception:  # noqa: BLE001 - a console without a site still lists runs
                        pass
                    # The detail draws the chart anyway, so its summary is read
                    # here rather than waited for: the header and the list then
                    # agree from the first time the panel opens.
                    from multivac_rsi.run_facts import attempt_summary_from_curve
                    curve = chart(facts.path)
                    facts.attempts = attempt_summary_from_curve(curve)
                    with self.catalog.lock:
                        live = set(self.catalog.live)
                        is_running = facts.path in self.catalog.running
                    return {
                        "zone": ZONE,
                        "facts": describe(facts, live, running=is_running),
                        # A layered run's work is in its children, and the ids here
                        # are what /api/journal/<run>?child=<id> takes.
                        "children": _child_rows(facts.path),
                        "counts": counts(facts.path), "budget": budget(facts.path),
                        "token_limit": token_limit(facts.path),
                        "chart": shown_chart(curve),
                        "controller": control,
                        # Only the inputs, never the bound configuration: that one
                        # carries the site's paths and endpoints.
                        "launch_inputs": None if inputs is None else {
                            "example": inputs.get("example"), "patches": inputs.get("patches") or [],
                            "parent_run": inputs.get("parent_run"), "from_node": inputs.get("from_node"),
                            "commit": inputs.get("commit")},
                        "can_launch": service.allow_launch,
                        # A point this run can be started again from, and a thing
                        # that can be kept when the run is released. Both of those
                        # are now reachable from the page, so what they are has to be.
                        "nodes": recorded_nodes(facts.path),
                        "rounds": [dict(item) for item in facts.rounds],
                        "activations": [dict(item) for item in facts.activations],
                        # The narrative, not the tail: of one layered run's 712
                        # rows 619 were layer.await, and a 60-row tail of it held
                        # 55 of those and neither row carrying a layer decision.
                        # highlights() runs here so the page does not hold a second
                        # opinion about what a row is about.
                        "trajectory": [{
                            "ts": entry.get("ts"), "event": entry.get("event"),
                            # Formatted by the one formatter both consoles use, in
                            # ZONE and with its date: a bare HH:MM:SS read
                            # "12:27:44" after "23:03:29" with nothing to say a
                            # day had passed.
                            "when": clock(entry.get("ts"), "%m-%d %H:%M:%S"),
                            "quiet": bool(entry.get("quiet")),
                            "highlights": [list(pair) for pair in highlights(entry)],
                        } for entry in narrative(
                            facts.path / "monitor_trajectory.jsonl", TRAJECTORY_ENTRIES)],
                        # Where the run is in the three blocks and the three
                        # connections between them, and every atomic operation it
                        # has performed. The shape is decided in run_facts so this
                        # panel and the terminal console's screen read one run the
                        # same way; the page below only lays it out.
                        "cycle": cycle(facts.path),
                        # How the loop and the stack changed: every layer's
                        # structure versions with their diffs, the stack's edits
                        # and topology, who drove whom, op definitions with their
                        # review and script leases, and refused patches. Shaped in
                        # run_facts.structure, as the cycle is.
                        "structure": structure(facts.path),
                        # What was measured, on what, at what scale. A score is
                        # carried beside its split, its instance count and its kind
                        # because none of the three is optional for reporting it.
                        "receipts": receipts(facts.path),
                        # Whether the final receipts are held out at all
                        # (run_facts.split_reuse); measuredPanel prints its line.
                        "split_reuse": split_reuse(facts.path),
                        # The totals said what a run charged; these say what for.
                        # A lease *outcome* is only in the ledger.
                        # control/compute_leases/open lists what a running run
                        # holds, for a successor controller to release, and says
                        # nothing about cost.
                        "spend": spend(facts.path, LEDGER_ENTRIES),
                        "leases": leases(facts.path),
                        "can_release": service.allow_release,
                    }

                flight = getattr(self.catalog, "_flight", None)
                payload = flight.run(("run_detail", name), compute) if flight is not None else compute()
                self._json(200, payload)
                return
            self._json(404, {"error": "not found"})

        def _post(self) -> None:
            route = self._route()
            if route is None:
                self._json(404, {"error": "not found"})
                return
            # A form on another site cannot set a header, so this is what keeps
            # a page elsewhere from posting here with the browser's credentials.
            if self.headers.get("X-Multivac-Rsi-Console") != "1":
                self._json(403, {"error": "this endpoint only answers the console's own requests"})
                return
            payload = self._body()
            if route == "/api/sizes":
                self.catalog.measure(bool(payload.get("on")))
                self._json(200, {"ok": True, "on": self.catalog.show_sizes,
                                 "note": self.catalog.scan_note if self.catalog.show_sizes else ""})
                return
            if route == "/api/pin" and not service.allow_release:
                # A pin is a write into the run directory, and unpinning one is
                # what lets a release take the run. It was routed above the
                # permission checks, so a console that announced itself as
                # read-only still wrote the marker for anyone who clicked.
                self._json(403, {"error": "this console is read-only; start it with"
                                          " --web-allow-release to pin or unpin from here"})
                return
            if route == "/api/pin":
                facts = self._named_run(payload)
                if facts is None:
                    self._json(404, {"error": "no such run"})
                    return
                # ``storage pin --node`` pins one recorded node rather than the
                # run, which are different objects: pinning one does not pin the
                # other, and whether a node is pinned is read from its own marker
                # and not from the run's facts.
                node = str(payload.get("node") or "")
                if node and not RUN_NAME.fullmatch(node):
                    self._json(400, {"error": "a node id is letters, digits, dot,"
                                              " dash or underscore"})
                    return
                reason = str(payload.get("reason") or "")[:500]
                if node:
                    from multivac_rsi.run_nodes import NODES_DIR, PIN
                    was = (facts.path / NODES_DIR / node / PIN).is_file()
                    try:
                        storage.pin(facts.path, node=node, reason=reason, remove=was)
                    except (storage.StorageError, OSError) as error:
                        self._json(409, {"error": str(error)})
                        return
                    self._json(200, {"ok": True, "pinned": not was, "node": node})
                    return
                try:
                    storage.pin(facts.path, reason=reason, remove=facts.pinned)
                except (storage.StorageError, OSError) as error:
                    self._json(409, {"error": str(error)})
                    return
                facts.pinned = not facts.pinned
                self._json(200, {"ok": True, "pinned": facts.pinned, "node": ""})
                return
            if route == "/api/compare":
                names = [str(name) for name in (payload.get("runs") or [])][:16]
                chosen = [facts for facts in (self.catalog.find(name) for name in names)
                          if facts is not None]
                if not chosen:
                    self._json(404, {"error": "no such run"})
                    return
                self._json(200, compare([facts.path for facts in chosen],
                                        {facts.name: facts for facts in chosen}))
                return
            # /api/finish ends a run's research and is gated with the stop it is
            # the alternative to: both end the work an operator started, and a
            # console without launch rights may not do either.
            if (route in ("/api/launch", "/api/stop", "/api/finish", "/api/clone")
                    and not service.allow_launch):
                self._json(403, {"error": "this console was opened without launch rights;"
                                          " start it with --web-allow-launch to run them from here"})
                return
            if route in ("/api/launch", "/api/stop", "/api/finish", "/api/clone"):
                self._lifecycle(route, payload)
                return
            if route == "/api/desk" and not service.allow_desk:
                self._json(403, {"error": "this console was opened without desk rights;"
                                          " start it with --web-allow-desk to answer an"
                                          " outside step from here"})
                return
            if route == "/api/desk":
                self._desk_report(payload)
                return
            if route in ("/api/release", "/api/release-group", "/api/reclaim", "/api/collect",
                         "/api/restore") and not service.allow_release:
                self._json(403, {"error": "this console was opened read-only;"
                                          " start it with --web-allow-release to reclaim from here"})
                return
            if route == "/api/release":
                self._release(payload)
                return
            if route == "/api/release-group":
                self._release_group(payload)
                return
            if route == "/api/reclaim":
                self._reclaim(payload)
                return
            if route == "/api/restore":
                # The undo for a collect, and the only storage operation here
                # that removes nothing: it moves one object back out of trash.
                # Gated with the rest anyway -- it writes into the store, and a
                # read-only page writes nothing.
                digest = str(payload.get("sha256") or "")
                if not OBJECT_ID.fullmatch(digest):
                    self._json(400, {"error": "sha256 must be 64 lowercase hex digits,"
                                              " as the collect plan lists them"})
                    return
                try:
                    restored = storage.restore(self.catalog.store, digest)
                except (storage.StorageError, OSError) as error:
                    self._json(409, {"error": str(error)})
                    return
                self.catalog.refresh(force=True)
                # The path is the site's, so what comes back is the identity.
                self._json(200, {"ok": True, "sha256": digest,
                                 "restored": restored.name})
                return
            if route == "/api/collect":
                apply = bool(payload.get("apply"))
                try:
                    plan = storage.gc(self.catalog.store, apply=apply)
                except (storage.StorageError, OSError) as error:
                    self._json(409, {"error": str(error)})
                    return
                self.catalog.refresh(force=True)
                self._json(200, {"ok": True, "applied": apply, "plan": plan})
                return
            self._json(404, {"error": "not found"})

        def _lifecycle(self, route: str, payload: dict) -> None:
            """Start, stop, finish or repeat a run, through multivac_rsi.run_control.

            Every one of these is two requests: the page asks what would happen
            and only then asks for it. A launch checks its plugins without
            starting a controller; a stop and a finish want the run's own name
            typed back, because both of them end what an operator started.

            A finish is the one that keeps the result: it closes the research and
            lets finalization select and measure the held-out split, where a stop
            signals the controller and skips finalization entirely.
            """
            from multivac_rsi.run_control import ControlError, clone, finish, launch, stop
            try:
                site_path, site = self.catalog.site()
            except Exception as error:  # noqa: BLE001 - the reason is what helps here
                self._json(409, {"error": f"no site profile: {error}"})
                return
            try:
                if route == "/api/launch":
                    # parent_run and from_node are what launch_example.py takes
                    # as --parent-run and --from-node, and run_control.launch has
                    # always passed both through. Only the page was not sending
                    # them, so a continuation could be started from a terminal
                    # and not from a browser.
                    result = launch(site_path, site, str(payload.get("example") or ""),
                                    str(payload.get("run_id") or ""),
                                    patches=tuple(str(p) for p in (payload.get("patches") or [])),
                                    parent_run=str(payload.get("parent_run") or "") or None,
                                    from_node=str(payload.get("from_node") or "") or None,
                                    check_only=bool(payload.get("check_only")))
                elif route == "/api/clone":
                    result = clone(site_path, site, str(payload.get("run") or ""),
                                   str(payload.get("new_run_id") or ""),
                                   check_only=bool(payload.get("check_only")))
                else:
                    name = str(payload.get("run") or "")
                    if str(payload.get("confirm") or "") != name:
                        self._json(400, {"error": "type the run's name to confirm"})
                        return
                    if route == "/api/finish":
                        result = finish(site, name, via="web console")
                    else:
                        result = stop(site, name, via="web console")
            except ControlError as error:
                self._json(409, {"error": str(error)})
                return
            self.catalog.refresh(force=True)
            self._json(200, {"ok": True, **result})

        def _release(self, payload: dict) -> None:
            facts = self._named_run(payload)
            level = str(payload.get("level") or "")
            if facts is None:
                self._json(404, {"error": "no such run"})
                return
            if level not in storage.LEVELS:
                self._json(400, {"error": f"level must be one of {', '.join(storage.LEVELS)}"})
                return
            apply = bool(payload.get("apply"))
            # The same confirmation the terminal console asks for: the run's own
            # name, typed, before anything is removed.
            if apply and str(payload.get("confirm") or "") != facts.name:
                self._json(400, {"error": "type the run's name to confirm"})
                return
            try:
                plan = storage.release(facts.path, level, runs_root=self.catalog.runs_root,
                                       store=self.catalog.store, apply=apply,
                                       quiet_s=self.catalog.quiet_s)
            except storage.StorageError as error:
                self._json(409, {"error": str(error)})
                return
            if apply:
                self.catalog.refresh(force=True)
            self._json(200, {"ok": True, "applied": apply, "level": level, "plan": plan,
                             "freed_human": human(plan.get("bytes")
                                                  or plan.get("relinked", {}).get("bytes", 0)
                                                  + plan.get("dropped", {}).get("bytes", 0))})

        def _desk_report(self, payload: dict) -> None:
            """Answer one outside step: a number, or a refusal.

            ``python -m multivac_rsi.human_step report`` was the only way to answer
            a run that had stopped to ask something, so a loop with an outside
            position could be watched from here and not replied to. The two
            sides of the desk are not the same permission: reading it is the
            run's own record and goes with the listing, while answering it
            changes what the run does next, so it waits for ``--web-allow-desk``.
            """
            from multivac_rsi import human_step
            facts = self._named_run(payload)
            if facts is None:
                self._json(404, {"error": "no such run"})
                return
            step = str(payload.get("step") or "")
            declined = bool(payload.get("declined"))
            try:
                path = human_step.report(human_step.desk_for_run(facts.path).root, step,
                                         value=None if declined else payload.get("value"),
                                         declined=declined,
                                         reported_by=str(payload.get("by") or "web console"),
                                         note=str(payload.get("note") or ""))
            except (human_step.HumanStepError, OSError, ValueError) as error:
                self._json(409, {"error": str(error)})
                return
            self._json(200, {"ok": True, "run": facts.name, "step": step,
                             "declined": declined, "result": path.name})

        def _reclaim(self, payload: dict) -> None:
            """Reclaim the whole runs root, through the same guards as the CLI.

            The one storage action here not addressed to a run: it walks the
            root, so a slip is every run at once. What this page may ask for is
            :data:`multivac_rsi.storage.CONSOLE_RECLAIM`, which refuses
            ``keep="nothing"`` and ``strays`` here and ``now`` everywhere, and
            the confirmation is the runs root's full path typed -- a run's name
            would be the wrong promise for an action about all of them.

            The plan comes back from the same :func:`multivac_rsi.storage.reclaim`
            the terminal console and the command line call, so the page cannot
            show a reader a plan the other two would not have produced.
            """
            keep = str(payload.get("keep") or "trajectories")
            apply = bool(payload.get("apply"))
            refusal = storage.console_reclaim_refusal(
                "page", runs_root=self.catalog.runs_root, keep=keep,
                strays=bool(payload.get("strays")), now=bool(payload.get("now")),
                apply=apply, confirm=payload.get("confirm"))
            if refusal is not None:
                self._json(400, {"error": refusal})
                return
            try:
                plan = storage.reclaim(self.catalog.runs_root, self.catalog.store,
                                       keep=keep, apply=apply, quiet_s=self.catalog.quiet_s)
            except (storage.StorageError, OSError) as error:
                self._json(409, {"error": str(error)})
                return
            if apply:
                self.catalog.refresh(force=True)
            freed = storage.reclaim_freed_bytes(plan)
            self._json(200, {"ok": True, "applied": apply, "keep": keep, "plan": plan,
                             "runs_root": str(self.catalog.runs_root),
                             "freed_bytes": freed, "freed_human": human(freed)})

        def _release_group(self, payload: dict) -> None:
            """Reclaim a whole heading at once, as the terminal console's ``d`` does.

            What a group *is* stays the page's business -- it is the heading the
            listing already draws, and the grouping vocabulary lives in
            ``multivac_rsi.runs.GROUPS`` -- so the request names its members and the
            server never has a second opinion about what a group contains. What
            may be released stays the server's business: every member goes
            through :func:`multivac_rsi.storage.release` on its own, and a refusal is
            reported beside the run it refused rather than ending the batch.

            Confirmed by typing the heading, not a run's name: the heading is
            what the summary in front of the reader says, and a run's name
            confirming a batch of forty would be the wrong promise.
            """
            level = str(payload.get("level") or "")
            if level not in storage.LEVELS:
                self._json(400, {"error": f"level must be one of {', '.join(storage.LEVELS)}"})
                return
            names = [str(name) for name in (payload.get("runs") or [])][:512]
            chosen = [facts for facts in (self.catalog.find(name) for name in names)
                      if facts is not None]
            if not chosen:
                self._json(404, {"error": "no such run"})
                return
            heading = str(payload.get("name") or "")
            apply = bool(payload.get("apply"))
            if apply and (not heading or str(payload.get("confirm") or "") != heading):
                self._json(400, {"error": "type the group's name to confirm"})
                return
            released, refused, freed = [], [], 0
            for facts in chosen:
                try:
                    plan = storage.release(facts.path, level, runs_root=self.catalog.runs_root,
                                           store=self.catalog.store, apply=apply,
                                           quiet_s=self.catalog.quiet_s)
                except (storage.StorageError, OSError) as error:
                    refused.append({"run": facts.name, "error": str(error)})
                    continue
                freed += ((plan.get("bytes") or 0)
                          + plan.get("relinked", {}).get("bytes", 0)
                          + plan.get("dropped", {}).get("bytes", 0))
                released.append({"run": facts.name, "plan": plan})
            if apply:
                self.catalog.refresh(force=True)
            self._json(200, {"ok": bool(released), "applied": apply, "level": level,
                             "name": heading, "released": released, "refused": refused,
                             "freed_bytes": freed, "freed_human": human(freed)})

    return Handler


def ssh_destination() -> str:
    """``user@host`` for this shell's own arrival address, when that can be dialled.

    SSH_CONNECTION records which of the server's addresses the client reached,
    which is not always one the client can reach again: on a cluster behind a
    gateway it is a carrier-NAT address, and an operator who copied it got a
    connection timeout. A suggestion that looks authoritative and fails is
    worse than none, so only a globally routable address is offered; otherwise
    the destination is the operator's own alias, which only they know.
    """
    connection = (os.environ.get("SSH_CONNECTION") or "").split()
    if len(connection) < 3:
        return ""
    try:
        address = ipaddress.ip_address(connection[2])
    except ValueError:
        return ""
    if not address.is_global:
        return ""
    user = os.environ.get("USER") or os.environ.get("LOGNAME") or ""
    return f"{user}@{address}" if user else str(address)


def _child_rows(run_dir) -> list:
    """A layered run's nested runs, with enough to decide which to open.

    Measured on this site: 113 children under 176 top-level runs, nesting
    three deep, holding 47521 trajectory rows that no console listed.
    """
    from multivac_rsi.child_runs import child_run_id, child_runs
    out = []
    for child in child_runs(run_dir):
        trajectory = child / "monitor_trajectory.jsonl"
        try:
            with trajectory.open(encoding="utf-8", errors="replace") as handle:
                lines = sum(1 for _ in handle)
        except OSError:
            lines = 0
        identifier = child_run_id(run_dir, child)
        out.append({"id": identifier, "name": child.parent.name,
                    "depth": identifier.count("children"), "rows": lines})
    return out


def shown_chart(value, *, secrets=None, site=None):
    """``value`` (a run's step chart) with every string in it passed through :func:`multivac_rsi.redaction.shown`.

    A chart carries words an Agent wrote -- an attempt's label and rationale, the surface it says it changed,
    an upper layer's note on a decision -- and the page draws them. They are redacted here, the way the
    activity rows are when they are read, rather than trusted to have been clean when they were written.
    Keys are left as they are; the secrets and the site's addresses are read once for the whole chart.
    """
    from multivac_rsi import failure_text
    from multivac_rsi.redaction import machine_site_addresses, shown
    held = failure_text.secret_values() if secrets is None else secrets
    where = machine_site_addresses() if site is None else site

    def walk(item):
        if isinstance(item, str):
            return shown(item, secrets=held, site=where)
        if isinstance(item, dict):
            return {key: walk(inner) for key, inner in item.items()}
        if isinstance(item, (list, tuple)):
            return [walk(inner) for inner in item]
        return item
    return walk(value)


def token_limit(run: Path) -> int | None:
    """The run's declared cap on LLM tokens (``budget.llm_tokens`` in its ``task_spec.json``), or None.

    None when it declares none, or one that is not a positive whole number: a card then shows what was spent
    and draws no bar, rather than a share of a denominator nobody declared.
    """
    try:
        spec = json.loads((Path(run) / "task_spec.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    value = (spec.get("budget") or {}).get("llm_tokens") if isinstance(spec, dict) else None
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def ring(run: Path, feeds) -> dict | None:
    """Where a running run is in the loop, and how that is known.

    A configured loop records its place (``run_facts.cycle``): ``recorded``. A run with none -- an
    Agent-driven run, a layer above one -- gets the block of its latest row with a place from the activity
    feed: a gate operation, ``defined``, or a tool call a rule placed, ``inferred``; each is drawn as what it
    is. Neither: None.
    """
    loop = cycle(Path(run))
    if loop.get("configured") and loop.get("at"):
        block = next((item["block"] for item in loop.get("positions") or () if item["position"] == loop["at"]), "")
        return {"position": loop["at"], "block": block, "how_known": "recorded", "lap": loop.get("at_round"),
                "step": loop.get("at_step"), "of": loop.get("of"), "at": None}
    placed = feeds.feed(Path(run)).last_place()
    if placed is None:
        return None
    return {"position": placed["block"], "block": placed["block"], "how_known": placed["how_known"], "lap": None,
            "step": None, "of": None, "at": placed["at"]}


def last_step(run: Path, feeds) -> dict | None:
    """The latest thing done or said in the run or any of its children (``multivac_rsi.activity.feed``), read
    from rows that were redacted when they were read. A layered run does its work in a child."""
    from multivac_rsi.child_runs import child_runs
    found = [feeds.feed(place).last() for place in [Path(run), *child_runs(Path(run))]]
    found = [item for item in found if item]
    return max(found, key=lambda item: item.get("at") or "") if found else None


def card(facts, feeds) -> dict:
    """One running run, as the overview's card draws it.

    It reads three things. The run's facts (:mod:`multivac_rsi.run_facts`), which take only descriptive fields
    from the run's configuration -- harness, model, the task package's name -- and never a slot that can
    carry a credential, such as the model gateway or the worker's environment. read_run's redacted rows: the
    place on the ring and the last thing the run did. And the token budget its ``task_spec.json`` declares.
    A field added here keeps to that: descriptive fields only, never a credential-bearing slot."""
    summary = facts.attempts or {}
    return {
        "run": facts.name, "task": facts.task, "driver": f"{facts.harness} / {facts.model}",
        "layers": facts.layers, "lap": len(facts.rounds),
        "best": summary.get("best"), "direction": summary.get("direction"), "metric": summary.get("metric"),
        "attempts": summary.get("attempts"), "summarised": facts.attempts is not None,
        "steps": summary.get("steps") or [],
        **({"pool_rescored": True, "pool_size": summary.get("pool_size")}
           if summary.get("pool_rescored") else {}),
        "placement": placement_text(placement(facts.path)),
        "ring": ring(facts.path, feeds),
        "tokens": {"spent": budget(facts.path).get("tokens"), "limit": token_limit(facts.path)},
        "last": last_step(facts.path, feeds),
        "fork_lineage": dict(facts.fork_lineage) if getattr(facts, "fork_lineage", None) else None,
        "resume_count": int(getattr(facts, "resume_count", 0) or 0),
    }


def overview(catalog) -> dict:
    """The all-runs page's top: four counts, the volume, a card per running run, the open requests.

    Only the runs a controller is working on now get a card, so the work done here is bounded by what is
    running, not by how many runs the root holds.
    """
    def compute() -> dict:
        catalog.ensure()
        with catalog.lock:
            found = list(catalog.facts)
            live = set(catalog.running)
            catalog.summaries.fill(found)
        running = [item for item in found if item.path in live]
        waiting = _desk_rows(found)
        feeds = catalog.activity()
        return {
            "counts": {"running": len(running), "waiting": len(waiting), "runs": len(found),
                       "tasks": len({item.task for item in found})},
            "volume": _volume_report(catalog.store),
            "running": [card(item, feeds) for item in running],
            "waiting": waiting,
        }

    flight = getattr(catalog, "_flight", None)
    return flight.run("overview", compute) if flight is not None else compute()


def _desk_rows(found) -> list:
    """Every open outside request across these runs.

    A desk belongs to one run, but whoever answers one is looking at the host
    and not at a run, so the console collects them.
    """
    from multivac_rsi import human_step
    out = []
    for item in found:
        try:
            pending = human_step.pending_for_run(item.path)
        except (OSError, ValueError):
            continue
        for request in pending:
            row = request.to_dict()
            row["run"] = item.name
            out.append(row)
    return out


def serve(runs_root: Path, store: Path, *, quiet_s: float = 3600.0, cache: Path | None = None,
          sizes: bool = False, host: str = "127.0.0.1", port: int = 0,
          allow_release: bool = False, allow_launch: bool = False,
          allow_desk: bool = False, path_secret: bool = True) -> Service:
    """Open the web console on a loopback port and return the running service."""
    catalog = Catalog(runs_root, store, quiet_s=quiet_s, cache=cache, sizes=sizes)
    return Service(catalog, host=host, port=port, allow_release=allow_release,
                   allow_launch=allow_launch, allow_desk=allow_desk,
                   path_secret=path_secret)


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Multivac-RSI runs</title>
<style>
:root {
  /* Multivac-RSI white-paper editorial palette (aligned with the project homepage). */
  color-scheme: light;
  --bg: #FFFFFF; --panel: #FFFFFF; --surface: #F8FAFC; --sub: #F1F5F9;
  --line: #E2E8F0; --line-strong: #CBD5E1; --grid: #F1F5F9;
  --ink: #0F172A; --ink-soft: #334155; --soft: #475569; --faint: #64748B;
  --accent: #B45309; --accent-warm: #D97706; --accent-bg: #FEF3C7; --accent-ink: #92400E;
  --warn: #D97706; --bad: #DC2626; --bad-bg: #FEF2F2;
  --live: #0F766E; --live-bg: #F0FDFA;
  --up: #15803D; --up-bg: #F0FDF4;
  /* Ring & trajectory phase accents: observe teal, change blue, experiment amber, layer violet. */
  --observe: #0F766E; --observe-bg: #F0FDFA;
  --change: #1D4ED8; --change-bg: #EFF6FF;
  --experiment: #B45309; --experiment-bg: #FEF3C7;
  --layer: #6D28D9; --layer-bg: #F5F3FF;
  /* Sticky header height, measured at runtime. */
  --head: 58px;
  /* Series colours for comparisons, in fixed order. */
  --s0: #B45309; --s1: #0F766E; --s2: #1D4ED8; --s3: #6D28D9;
  --s4: #15803D; --s5: #DC2626; --s6: #B45309; --s7: #0F766E;
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}
* { box-sizing: border-box; }
body {
  margin: 0; background: var(--bg); color: var(--ink);
  font: 13.5px/1.55 Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Noto Sans SC", Helvetica, Arial, sans-serif;
  -webkit-font-smoothing: antialiased;
}
header {
  display: flex; flex-wrap: wrap; gap: 10px 16px; align-items: center;
  padding: 11px 22px; border-top: 2px solid var(--accent); border-bottom: 1px solid var(--line);
  background: var(--panel); box-shadow: 0 1px 10px rgb(15 23 42 / 0.04);
  position: sticky; top: 0; z-index: 3;
}
h1 {
  font-size: 15.5px; font-weight: 700; letter-spacing: -0.02em; margin: 0;
  color: var(--ink); display: inline-flex; align-items: center; gap: 8px;
}
nav { display: flex; gap: 4px; background: var(--surface); padding: 3px; border-radius: 999px; border: 1px solid var(--line); }
nav button {
  border: 1px solid transparent; border-radius: 999px; padding: 4px 12px;
  color: var(--soft); background: transparent; font-size: 12.5px; font-weight: 500;
}
nav button:hover { color: var(--ink); border-color: transparent; background: var(--sub); }
nav button[aria-current="true"] {
  color: var(--bg); border-color: var(--ink); background: var(--ink); font-weight: 600;
}
.meta { color: var(--faint); font-size: 12px; font-family: var(--mono); }
.meta b { color: var(--ink); font-weight: 600; }
.grow { flex: 1 1 auto; }
input, select, button {
  font: inherit; font-size: 12.5px; color: var(--ink); background: var(--bg);
  border: 1px solid var(--line-strong); border-radius: 999px; padding: 5px 11px;
  transition: border-color .15s, background-color .15s, color .15s;
}
input, select { border-radius: 8px; background: var(--surface); }
input:focus, select:focus { outline: none; border-color: var(--accent); background: var(--bg); }
button { cursor: pointer; font-weight: 500; }
button:hover { border-color: var(--accent-warm); background: var(--surface); }
button[aria-pressed="true"] { background: var(--ink); border-color: var(--ink); color: var(--bg); }
button.danger { color: var(--bad); border-color: var(--bad); background: var(--bad-bg); }
button.danger:hover { background: var(--bad); color: var(--bg); }
button:disabled { opacity: .45; cursor: default; }
.error, .down, .pill.failed, button.danger, ol.raw li.failed .what { font-weight: 700; }
main { display: grid; grid-template-columns: minmax(0, 1fr); }
@media (min-width: 1100px) {
  main.open { grid-template-columns: minmax(0, 1fr) minmax(0, 560px); }
  aside { position: sticky; top: var(--head); align-self: start;
          max-height: calc(100vh - var(--head)); overflow: auto; }
}
section { min-width: 0; padding: 14px 22px 56px; overflow-x: clip; max-width: 1560px; width: 100%; margin: 0 auto; }
table { width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 10px; }
th, td { text-align: left; padding: 8px 10px 8px 0; white-space: nowrap; }
th {
  position: sticky; top: var(--head); background: var(--surface); color: var(--faint);
  font-family: var(--mono); font-size: 11px; text-transform: uppercase; letter-spacing: .04em;
  font-weight: 600; cursor: pointer; border-top: 1px solid var(--line); border-bottom: 1px solid var(--line);
  z-index: 2; padding: 8px 10px 8px 6px;
}
td { padding: 8px 10px 8px 6px; color: var(--ink-soft); }
th.num, td.num { text-align: right; font-family: var(--mono); font-variant-numeric: tabular-nums; }
th.clip, td.clip { max-width: 28ch; overflow: hidden; text-overflow: ellipsis; }
th.pick, td.pick { width: 2ch; cursor: default; }
@media (max-width: 900px) {
  th.low, td.low { display: none; }
  th.clip, td.clip { max-width: 18ch; }
}
tbody tr { border-bottom: 1px solid var(--line); cursor: pointer; transition: background-color .12s; }
tbody tr:hover { background: var(--surface); }
tbody tr[aria-selected="true"] { background: var(--accent-bg); outline: 1px solid var(--accent-warm); }
tr.group td { color: var(--soft); padding-top: 16px; cursor: default; font-weight: 600; background: var(--bg); }
tr.group:hover { background: none; }
tr.at td { color: var(--accent); }
td.wrap { white-space: normal; min-width: 22ch; }
.pill {
  display: inline-block; min-width: 64px; text-align: center; padding: 1px 8px;
  border-radius: 999px; border: 1px solid var(--line-strong); color: var(--soft);
  background: var(--surface); font-family: var(--mono); font-size: 10.5px; font-weight: 600;
}
.pill.running { border-color: var(--live); color: var(--live); background: var(--live-bg); }
.pill.active { border-color: var(--accent-warm); color: var(--accent-ink); background: var(--accent-bg); }
.pill.released { border-color: var(--line); color: var(--faint); background: var(--sub); }
.pill.ok { border-color: var(--up); color: var(--up); background: var(--up-bg); }
.pill.failed { border-color: var(--bad); color: var(--bad); background: var(--bad-bg); }
.pill.stopped { border-color: var(--line-strong); color: var(--soft); background: var(--sub); }
.pill.unknown { border-color: var(--line-strong); color: var(--faint); border-style: dashed; }
.pill.unrecorded { border-color: var(--line-strong); color: var(--faint); border-style: dashed; }
.pill.lineage { min-width: 0; border-color: var(--change); color: var(--change); background: var(--change-bg);
                max-width: 30ch; overflow: hidden; text-overflow: ellipsis; vertical-align: middle; }
.pill.resumed { min-width: 0; border-color: var(--accent-warm); color: var(--accent-ink); background: var(--accent-bg); vertical-align: middle; }
.name { color: var(--ink); font-weight: 600; }
.up { color: var(--up); font-weight: 600; }
.down { color: var(--bad); }
.dim { color: var(--faint); }
.warn { color: var(--accent-ink); font-weight: 600; }
.error { color: var(--bad); }
.ok { color: var(--up); font-weight: 600; }
aside {
  border-left: 1px solid var(--line); padding: 16px 20px 36px; background: var(--surface);
  min-width: 0;
}
@media (max-width: 1099px) { aside { border-left: none; border-top: 1px solid var(--line); } }
aside h2 { margin: 0 0 8px; font-size: 16px; color: var(--ink); letter-spacing: -0.01em; overflow-wrap: anywhere; }
aside h3, section h3 {
  margin: 18px 0 8px; font-family: var(--mono); font-size: 10.5px; letter-spacing: .1em;
  text-transform: uppercase; color: var(--faint); font-weight: 600;
}
dl { display: grid; grid-template-columns: max-content minmax(0, 1fr); gap: 5px 14px; margin: 0; font-size: 12.5px; }
dt { color: var(--faint); font-family: var(--mono); font-size: 11.5px; }
dd { margin: 0; color: var(--ink-soft); overflow-wrap: anywhere; }
svg { display: block; width: 100%; height: auto; }
.row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 8px 0; }
.note { color: var(--soft); font-size: 12.5px; margin: 6px 0; white-space: normal; }
pre.log {
  background: var(--bg); border: 1px solid var(--line); border-radius: 8px; padding: 10px 12px;
  font-family: var(--mono); font-size: 11px; line-height: 1.5; max-height: 280px; overflow: auto;
  white-space: pre-wrap; overflow-wrap: anywhere; color: var(--ink-soft);
}
footer { padding: 12px 0; color: var(--faint); font-size: 12px; font-family: var(--mono); }
.card {
  border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px;
  background: var(--bg); box-shadow: 0 4px 16px rgb(15 23 42 / 0.04); margin: 12px 0;
}
.card h2 { margin: 0 0 8px; font-size: 15px; color: var(--ink); }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 14px; }
.bar { height: 7px; background: var(--sub); border-radius: 999px; overflow: hidden; margin: 4px 0; }
.bar > i { display: block; height: 100%; background: var(--accent); border-radius: 999px; }
.swatch { display: inline-block; width: 10px; height: 10px; border-radius: 3px; vertical-align: -1px; margin-right: 6px; }
.legend { display: flex; flex-wrap: wrap; gap: 10px 18px; margin: 8px 0; font-size: 12px; }
.choices { display: flex; flex-wrap: wrap; gap: 6px; }
.choices label {
  display: inline-flex; align-items: center; gap: 5px; border: 1px solid var(--line-strong);
  border-radius: 999px; padding: 3px 10px; cursor: pointer; background: var(--bg); font-size: 12px;
}
fieldset { border: 1px solid var(--line); border-radius: 10px; padding: 12px 14px; margin: 10px 0; background: var(--bg); }
legend { color: var(--soft); font-weight: 600; padding: 0 6px; font-size: 12px; }
.desk-row { display: flex; flex-wrap: wrap; gap: 10px 14px; align-items: center;
            justify-content: space-between; padding: 8px 0; border-top: 1px solid var(--line); }
.desk-row:first-of-type { border-top: none; }
.desk-row > div:last-child { display: flex; flex-wrap: wrap; gap: 6px; }
details { margin: 8px 0; }
summary { cursor: pointer; color: var(--soft); font-weight: 500; }
summary:hover { color: var(--ink); }
ol.raw { list-style: none; margin: 0; padding: 0; max-height: 540px; overflow: auto;
         font-family: var(--mono); font-size: 11px; }
ol.raw li { padding: 6px 0 7px; border-bottom: 1px solid var(--line); white-space: normal; }
ol.raw li.failed { border-left: 2px solid var(--bad); padding-left: 8px; }
ol.raw .n { color: var(--faint); margin-right: 6px; font-variant-numeric: tabular-nums; }
ol.raw .when { color: var(--faint); margin-right: 6px; }
ol.raw .what { color: var(--accent); margin-right: 8px; font-weight: 600; }
ol.raw li.failed .what { color: var(--bad); }
dl.fields { grid-template-columns: max-content minmax(0, 1fr); margin: 3px 0 0; gap: 0 12px; }
dl.fields dt { color: var(--faint); }
dl.fields dd { color: var(--ink-soft); overflow-wrap: anywhere; }
.descent button[aria-pressed="true"] { font-weight: 600; }
ul.census { list-style: none; margin: 4px 0 10px; padding: 0; font-family: var(--mono); font-size: 11px; }
ul.census li { display: grid; grid-template-columns: minmax(0, 18ch) 1fr 6ch; gap: 10px;
               align-items: center; padding: 2px 0; }
ul.census .count { color: var(--faint); text-align: right; font-variant-numeric: tabular-nums; }
ul.nodes { list-style: none; margin: 4px 0 6px; padding: 0; font-family: var(--mono); font-size: 11px; }
ul.nodes li { padding: 3px 0; border-bottom: 1px solid var(--line); white-space: normal; }
ul.nodes button.link { margin-right: 8px; }
ul.nodes button.link[aria-pressed="true"]::before { content: "◆ "; }
input.digest { font-family: var(--mono); min-width: 0; flex: 1 1 32ch; }
button.link { background: none; border: none; padding: 0; font: inherit; cursor: pointer;
              color: var(--accent); font-weight: 600; text-align: left; overflow: hidden;
              text-overflow: ellipsis; white-space: nowrap; border-radius: 0; }
button.link:hover { color: var(--accent-warm); background: none; text-decoration: underline; }
button.link[aria-pressed="true"] { color: var(--ink); text-decoration: underline; }
.hide { display: none !important; }
#logo svg { width: 22px; height: 22px; display: inline-block; vertical-align: -5px; }
/* Overview strip and running cards: clean white-paper figure plates. */
.strip {
  display: flex; flex-wrap: wrap; gap: 8px 24px; padding: 8px 0 12px; color: var(--soft);
  font-size: 13px; border-bottom: 1px solid var(--line); margin-bottom: 14px;
}
.strip b { color: var(--ink); font-size: 16px; font-weight: 700; margin-right: 2px; font-family: var(--mono); }
.cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 12px; }
.runcard {
  border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; background: var(--bg);
  box-shadow: 0 4px 16px rgb(15 23 42 / 0.04);
  display: grid; grid-template-columns: 74px minmax(0, 1fr); gap: 3px 14px; cursor: pointer;
  transition: border-color .15s, box-shadow .15s, transform .15s;
}
.runcard:hover, .runcard:focus {
  border-color: var(--accent-warm); box-shadow: 0 6px 20px rgb(15 23 42 / 0.08);
  transform: translateY(-1px); outline: none;
}
.runcard svg.mini { width: 74px; height: 74px; grid-row: span 3; }
.runcard .said {
  grid-column: 1 / -1; color: var(--soft); white-space: normal; overflow-wrap: anywhere;
  font-size: 12px; border-top: 1px solid var(--line); padding-top: 8px; margin-top: 6px;
}
.runcard .name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; display: block; font-size: 13.5px; }
.tok { height: 5px; background: var(--sub); border-radius: 999px; position: relative; margin-top: 5px; }
.tok > i { position: absolute; inset: 0 auto 0 0; border-radius: 999px; background: var(--accent); }
.tasks-row { display: flex; flex-wrap: wrap; gap: 6px; margin: 14px 0 8px; }
.tasks-row button { border-radius: 999px; font-size: 12px; padding: 4px 12px; background: var(--surface); }
.tasks-row button[aria-pressed="true"] { background: var(--ink); color: var(--bg); border-color: var(--ink); }
svg.spark { width: 90px; height: 18px; display: inline-block; vertical-align: middle; }
.runcard svg.spark { width: 120px; height: 22px; }
/* One run view: editorial figure plate on the left, semantic story / raw stream on the right. */
.conv-topbar {
  display: flex; flex-wrap: wrap; gap: 10px 14px; align-items: center;
  padding: 6px 0 14px; border-bottom: 1px solid var(--line); margin-bottom: 16px;
}
.conv-topbar .name { font-size: 17px; font-weight: 700; letter-spacing: -0.015em; }
.conv { display: grid; grid-template-columns: minmax(0, 360px) minmax(0, 1fr); gap: 22px; align-items: start; }
@media (max-width: 960px) { .conv { grid-template-columns: minmax(0, 1fr); } }
.conv-side {
  background: var(--surface); border: 1px solid var(--line); border-radius: 12px;
  padding: 16px 18px 20px; box-shadow: 0 2px 12px rgb(15 23 42 / 0.03);
}
.conv-side svg { max-width: 320px; margin: 0 auto; }
.chart-plate {
  background: var(--bg); border: 1px solid var(--line); border-radius: 10px; padding: 10px 10px 6px;
}
ol.laps { list-style: none; margin: 0; padding: 0; font-family: var(--mono); font-size: 11.5px; color: var(--soft); }
ol.laps li { padding: 4px 0; border-bottom: 1px solid var(--line); display: flex; justify-content: space-between; }
ol.laps li:last-child { border-bottom: none; }
/* Right pane Activity panel: clean connected vertical timeline matching reference layout in light white-paper theme. */
.act-panel {
  background: var(--bg); border: 1px solid var(--line); border-radius: 12px;
  box-shadow: 0 2px 12px rgb(15 23 42 / 0.03); overflow: hidden;
}
.act-head {
  display: flex; flex-wrap: wrap; gap: 10px 16px; align-items: center; justify-content: space-between;
  padding: 15px 20px; border-bottom: 1px solid var(--line); background: var(--bg);
}
.act-head-left { display: inline-flex; align-items: baseline; gap: 10px; }
.act-head-left h2 { margin: 0; font-size: 16px; font-weight: 700; color: var(--ink); letter-spacing: -0.015em; }
.act-head-left .act-count { font-size: 13px; color: var(--faint); font-weight: 400; }
.act-head-right { display: inline-flex; flex-wrap: wrap; gap: 10px; align-items: center; }
.act-select {
  background: transparent; border: 1px solid transparent; border-radius: 6px;
  padding: 4px 8px; font-size: 12.5px; color: var(--soft); cursor: pointer;
}
.act-select:hover, .act-select:focus { border-color: var(--line); background: var(--surface); color: var(--ink); outline: none; }
.act-btn {
  background: transparent; border: 1px solid transparent; border-radius: 6px;
  padding: 4px 8px; font-size: 12.5px; color: var(--soft); font-weight: 500;
  display: inline-flex; align-items: center; gap: 5px;
}
.act-btn:hover { background: var(--surface); border-color: var(--line); color: var(--ink); }
.act-btn[aria-pressed="true"] { background: var(--ink); border-color: var(--ink); color: var(--bg); }
.act-body {
  max-height: calc(100vh - var(--head) - 210px); overflow: auto; padding: 6px 20px 10px;
}
.act-date-row {
  display: flex; align-items: center; gap: 12px; padding: 12px 0 8px;
}
.act-date-label {
  font-size: 12.5px; font-weight: 600; color: var(--ink); white-space: nowrap;
}
.act-date-line { flex: 1 1 auto; height: 1px; background: var(--line); }
.act-date-meta {
  font-family: var(--mono); font-size: 11.5px; color: var(--faint); white-space: nowrap;
}
.act-item {
  display: grid; grid-template-columns: 70px 26px minmax(0, 1fr); gap: 0 12px;
  align-items: stretch;
}
@media (max-width: 680px) { .act-item { grid-template-columns: 58px 22px minmax(0, 1fr); gap: 0 8px; } }
.act-time {
  text-align: right; font-family: var(--mono); font-variant-numeric: tabular-nums;
  padding: 13px 0 14px; line-height: 1.45;
}
.act-clock { display: block; font-size: 11.5px; color: var(--soft); }
.act-idx { display: block; font-size: 11px; color: var(--faint); margin-top: 2px; }
.act-axis {
  display: flex; flex-direction: column; align-items: center; padding-top: 13px;
}
.act-icon {
  width: 20px; height: 20px; display: inline-flex; align-items: center; justify-content: center;
  flex: 0 0 auto; color: var(--faint);
}
.act-icon svg { width: 17px; height: 17px; display: block; }
.act-icon.ok { color: var(--up); }
.act-icon.observe { color: var(--observe); }
.act-icon.change { color: var(--change); }
.act-icon.experiment { color: var(--experiment); }
.act-icon.layer { color: var(--layer); }
.act-icon.failed { color: var(--bad); }
.act-icon.running { color: var(--live); }
.act-spine {
  width: 1px; flex: 1 1 auto; background: var(--line); margin-top: 5px; min-height: 14px;
}
.act-item.last-in-group .act-spine { display: none; }
.act-content {
  min-width: 0; border-bottom: 1px solid var(--line); padding: 12px 0 14px;
}
.act-item.last-in-group .act-content { border-bottom: none; }
.act-trigger {
  width: 100%; background: none; border: none; border-radius: 0; padding: 0;
  text-align: left; display: flex; gap: 12px; align-items: flex-start; justify-content: space-between;
  cursor: pointer;
}
.act-trigger:hover { background: none; border-color: transparent; }
.act-trigger:hover .act-title { color: var(--accent); }
.act-main { min-width: 0; flex: 1 1 auto; }
.act-title {
  margin: 0; font-size: 14.5px; font-weight: 600; line-height: 1.38; color: var(--ink);
  letter-spacing: -0.01em; transition: color .12s;
}
.act-sub {
  margin-top: 3px; font-size: 12.5px; color: var(--faint); line-height: 1.4;
}
.act-right {
  display: inline-flex; align-items: center; gap: 10px; flex: 0 0 auto;
  font-size: 12.5px; font-weight: 500; color: var(--faint); padding-top: 2px; white-space: nowrap;
}
.act-status-ok { color: var(--up); font-weight: 600; }
.act-status-bad { color: var(--bad); font-weight: 600; }
.act-status-live { color: var(--live); font-weight: 600; }
.act-chev {
  display: inline-flex; width: 16px; height: 16px; align-items: center; justify-content: center;
  color: var(--faint); transition: transform .15s;
}
.act-chev svg { width: 14px; height: 14px; }
.act-item[data-open="true"] .act-chev { transform: rotate(90deg); color: var(--ink); }
/* Expanded inset sub-card (matches reference inner detail table). */
.act-detail {
  margin-top: 11px; background: var(--surface); border: 1px solid var(--line);
  border-radius: 8px; overflow: hidden;
}
.act-detail-summary {
  padding: 10px 14px; font-size: 13px; line-height: 1.55; color: var(--ink-soft);
  border-bottom: 1px solid var(--line); background: var(--bg);
}
.act-subrows { list-style: none; margin: 0; padding: 0; }
.act-subrows li {
  display: flex; gap: 14px; align-items: baseline; justify-content: space-between;
  padding: 9px 14px; border-bottom: 1px solid var(--line); font-size: 13px;
}
.act-subrows li:last-child { border-bottom: none; }
.act-subrows .sr-desc { color: var(--ink-soft); min-width: 0; flex: 1 1 auto; overflow-wrap: anywhere; }
.act-subrows .sr-ref {
  font-family: var(--mono); font-size: 12px; color: var(--ink); flex: 0 0 auto;
  max-width: 44%; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; text-align: right;
}
.act-raw-toggle {
  padding: 7px 14px; border-top: 1px solid var(--line); background: var(--bg);
}
.act-raw-toggle summary {
  font-family: var(--mono); font-size: 11px; color: var(--faint); font-weight: 400;
}
.act-raw-toggle summary:hover { color: var(--ink); }
.sem-raw-list {
  list-style: none; margin: 8px 0 0; font-family: var(--mono); font-size: 11px;
  max-height: 240px; overflow: auto; background: var(--surface); border: 1px solid var(--line);
  border-radius: 6px; padding: 6px 10px;
}
.sem-raw-list li { padding: 4px 0; border-bottom: 1px solid var(--line); color: var(--ink-soft); overflow-wrap: anywhere; }
.sem-raw-list li:last-child { border-bottom: none; }
.sem-raw-list .r-time { color: var(--faint); margin-right: 6px; }
.sem-raw-list .r-op { color: var(--ink); font-weight: 600; margin-right: 6px; }
.sem-raw-list .r-bad { color: var(--bad); font-weight: 700; }
.act-foot {
  display: flex; flex-wrap: wrap; gap: 8px 16px; align-items: center; justify-content: space-between;
  padding: 11px 20px; border-top: 1px solid var(--line); background: var(--bg);
  font-size: 12px; color: var(--faint);
}
.act-foot-model { font-family: var(--mono); font-size: 11.5px; color: var(--faint); }
.act-foot button.subtle {
  background: none; border: none; padding: 0; border-radius: 0; font: inherit;
  color: var(--accent); font-weight: 500;
}
.act-foot button.subtle:hover { text-decoration: underline; background: none; }
/* Raw activity stream (preserved when toggled to Raw Events or Replay). */
.stream {
  max-height: calc(100vh - var(--head) - 185px); overflow: auto; padding: 8px 12px;
  background: var(--bg); border: 1px solid var(--line); border-radius: 10px;
  font-family: var(--mono); font-size: 12px;
}
.stream .row { display: grid; grid-template-columns: 4px minmax(0, 1fr); gap: 10px; margin: 0;
               padding: 6px 0; align-items: stretch; flex-wrap: nowrap; border-bottom: 1px solid var(--line); }
.stream .gutter { background: var(--c); border-radius: 2px; }
.stream .gutter.inf { background: none; border-left: 2px dashed var(--c); }
.stream .who { color: var(--faint); font-size: 11px; }
.stream .who time { margin-left: 8px; }
.stream .who .tag { margin-left: 8px; border: 1px dashed var(--faint); border-radius: 999px; padding: 0 6px; }
.stream .say { white-space: pre-wrap; overflow-wrap: anywhere; color: var(--ink); font-family: inherit; }
.stream .quiet { color: var(--faint); white-space: pre-wrap; overflow-wrap: anywhere; }
.stream details.tool summary { cursor: pointer; display: flex; gap: 10px; min-width: 0; }
.stream .tname { color: var(--accent); font-weight: 600; }
.stream .targs { color: var(--ink-soft); overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
                 flex: 1 1 auto; min-width: 0; }
.stream .tres { color: var(--faint); white-space: nowrap; }
.stream .tres.bad { color: var(--bad); font-weight: 700; }
.stream pre { white-space: pre-wrap; overflow-wrap: anywhere; color: var(--ink-soft); background: var(--surface);
              border: 1px solid var(--line); border-radius: 6px; padding: 8px 10px; margin: 4px 0; max-height: 300px; overflow: auto; }
.stream .host.row { display: block; color: var(--faint); font-size: 11px; text-align: center;
                    border-top: 1px dashed var(--line); border-bottom: none; margin: 4px 0; padding: 4px 0; }
.stream .divider { font-size: 11px; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; margin: 14px 0 4px;
                   border-bottom: 1px solid currentColor; padding-bottom: 2px; }
</style>
</head>
<body>
<header>
  <h1><span id="logo"></span>Multivac-RSI runs</h1>
  <nav>
    <button data-view="runs" aria-current="true">runs</button>
    <button data-view="tasks">tasks</button>
    <button data-view="compare">compare</button>
    <button data-view="storage">storage</button>
  </nav>
  <span class="meta" id="summary"></span>
  <span class="grow"></span>
  <input id="filter" placeholder="filter" size="14" autocomplete="off">
  <select id="group">
    <option value="none">no grouping</option>
    <option value="task">by task</option>
    <option value="driver">by driver</option>
    <option value="agent">by agent</option>
  </select>
  <button id="sizes" aria-pressed="false" title="walks every file under the runs root">measure volume</button>
  <button id="new-run">new run</button>
  <button id="reload">reload</button>
</header>
<main id="main">
  <section id="view-runs">
    <div id="overview"></div>
    <div id="desk"></div>
    <div id="launcher"></div>
    <div id="bulk"></div>
    <table>
      <thead><tr id="head"></tr></thead>
      <tbody id="rows"></tbody>
    </table>
    <footer id="foot"></footer>
  </section>
  <section id="view-tasks" hidden></section>
  <section id="view-compare" hidden></section>
  <section id="view-storage" hidden></section>
  <section id="view-run" hidden></section>
  <aside id="detail" hidden></aside>
</main>
<script>
"use strict";
// The ring, the conversation and the step chart (monitoring/static/ring_components.js), written in here.
/*@RING_COMPONENTS@*/
const BASE = location.pathname.replace(/\/?$/, "/");
const SERIES = 8;
// The three score columns are filled from a summary a worker reads off the
// drawing path (run_facts.AttemptSummaries), so a listing can be served before
// that worker has reached a run. READING is that state; an empty cell is "the
// summary was read and holds no number". A reader who cannot tell the two
// apart reads a console's first page as a site where nothing ever scored.
const READING = '<span class="dim" title="this run\'s score summary has not been read yet">\u2026</span>';
const COLUMNS = [
  { key: "pick", label: "", pick: true,
    cell: r => `<input type="checkbox" data-pick="${esc(r.name)}"${state.picked.has(r.name) ? " checked" : ""}>` },
  { key: "state", label: "state", cell: r => `<span class="pill ${r.state}">${r.state}</span>` },
  { key: "name", label: "run", clip: true, cell: r => `<span class="name">${esc(r.name)}</span>`
      + (r.pinned ? ' <span class="dim" title="pinned">pin</span>' : "")
      + (lineageBadgesHTML(r.fork_lineage, r.resume_count) ? " " + lineageBadgesHTML(r.fork_lineage, r.resume_count) : "") },
  { key: "task", label: "task", clip: true, cell: r => esc(r.task) },
  { key: "driver", label: "driver", clip: true, cell: r => esc(r.driver) },
  { key: "layers", label: "L", num: true, low: true, cell: r => r.layers },
  { key: "started", label: "started", zoned: true, low: true, cell: r => stamp(r.started) },
  { key: "hours", label: "h", num: true, low: true,
    cell: r => r.hours == null ? "-" : r.hours.toFixed(1) + (r.so_far ? " so far" : "") },
  { key: "attempts", label: "scored", num: true,
    cell: r => !r.summarised ? READING : (r.attempts || "") },
  { key: "best", label: "best", num: true, cell: r => !r.summarised ? READING
      : r.best == null ? ""
      : `<span title="${esc((r.metric || "score") + ", " + (r.direction || "")
          + (r.pool_rescored && r.pool_size != null ? ", same-pool (" + r.pool_size + ")" : ""))}">${fmt(r.best)}`
        + `${r.direction === "minimize" ? " \u2193" : r.direction === "maximize" ? " \u2191" : ""}`
        + `${r.pool_rescored && r.pool_size != null ? ` <span class="dim">\u00b7 pool ${esc(r.pool_size)}</span>` : ""}</span>` },
  { key: "delta", label: "Δ", num: true, cell: r => !r.summarised ? READING
      : r.delta == null ? ""
      : `<span class="${r.delta > 0 ? "up" : r.delta < 0 ? "down" : "dim"}">${signed(r.delta)}</span>` },
  // The best-so-far line, from at most 32 of its corners (run_facts.summary_steps).
  { key: "spark", label: "curve", low: true, cell: r => !r.summarised ? READING
      : r.steps && r.steps.length ? `<svg class="spark" data-spark-run="${esc(r.name)}"></svg>` : "" },
  { key: "total_bytes", label: "size", num: true, sizes: true, cell: r => r.total_human },
  { key: "reclaim_bytes", label: "free", num: true, sizes: true, cell: r => r.reclaim_human },
];
const state = { zone: "UTC", acting: 0, runs: [], sort: "started", desc: true, group: "none", filter: "",
                selected: null, sizes: false, detail: null, busy: false, view: "runs",
                picked: new Set(), tasks: null, comparison: null, canLaunch: false,
                canRelease: false, options: null, storage: null, bulk: null,
                journal: { name: "", start: -1, only: "", child: "", open: false },
                desk: { open: [], canAnswer: false, busy: "" },
                overview: null, overviewError: "", overviewBusy: false };
const JOURNAL_WINDOW = 60;

const esc = s => String(s == null ? "" : s).replace(/[&<>"']/g,
  c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const lineageBadgesHTML = (lineage, resumeCount) => {
  if (typeof MultivacRsiUI !== "undefined" && MultivacRsiUI.lineageBadgesHTML) {
    return MultivacRsiUI.lineageBadgesHTML(lineage, resumeCount);
  }
  const parts = [];
  if (lineage && (lineage.parent_run_id || lineage.forked_after_attempt)) {
    const parent = esc(lineage.parent_run_id || "?");
    const attempt = lineage.forked_after_attempt ? "@" + esc(lineage.forked_after_attempt) : "";
    const wall = lineage.forked_at_wall != null ? ` title="forked ${esc(stamp(lineage.forked_at_wall))}"` : "";
    parts.push(`<span class="pill lineage"${wall}>forked from ${parent}${attempt}</span>`);
  }
  const count = Number(resumeCount || 0);
  if (Number.isFinite(count) && count > 0) {
    parts.push(`<span class="pill resumed">resumed \u00d7${esc(Math.trunc(count))}</span>`);
  }
  return parts.join(" ");
};
const fmt = n => n == null ? "-" : Math.abs(n) >= 1000 || Number.isInteger(n)
  ? String(n) : Number(n.toPrecision(4)).toString();
const signed = n => (n > 0 ? "+" : "") + fmt(n);
// Every time on the page is in one zone, the one run_facts.clock formats in
// (state.zone, from the server), and the zone is printed beside it.
const stamp = t => t ? new Date(t * 1000).toISOString().slice(5, 16).replace("T", " ") : "-";
const isoWhen = ts => ts ? String(ts).slice(5, 19).replace("T", " ") : "-";
const big = n => n == null ? "-" : n.toLocaleString();

function bytes(n) {
  const units = ["B", "K", "M", "G", "T"];
  let i = 0, v = n;
  while (v >= 1024 && i < units.length - 1) { v /= 1024; i += 1; }
  return (v >= 100 || i === 0 ? v.toFixed(0) : v.toFixed(1)) + units[i];
}

// A read that has not answered in this long is given up. load() holds state.busy while it waits, so one
// request that never answered stopped every later refresh, and the overview's cards stayed as they were.
const READ_TIMEOUT_MS = 30000;

async function api(path, body) {
  const options = body ? { method: "POST", body: JSON.stringify(body),
    headers: { "Content-Type": "application/json", "X-Multivac-Rsi-Console": "1" } } : {};
  // Only reads: a write (a launch, a release) is left to finish however long it takes.
  if (!body && typeof AbortController === "function") {
    const abort = new AbortController();
    options.signal = abort.signal;
    setTimeout(() => abort.abort(), READ_TIMEOUT_MS);
  }
  let response;
  try {
    response = await fetch(BASE + path, options);
  } catch (error) {
    if (error && error.name === "AbortError") throw new Error(`no answer in ${READ_TIMEOUT_MS / 1000}s: ${path}`);
    throw error;
  }
  const payload = await response.json().catch(() => ({ error: response.statusText }));
  if (!response.ok) throw new Error(payload.error || response.statusText);
  return payload;
}

function groupOf(run) {
  if (state.group === "task") return run.task;
  if (state.group === "driver") return run.driver;
  if (state.group === "agent") return run.harness;
  return null;
}

function visible() {
  const needle = state.filter.trim().toLowerCase();
  let rows = state.runs.filter(r => !needle
    || [r.name, r.task, r.driver, r.state].join(" ").toLowerCase().includes(needle));
  const key = state.sort;
  rows.sort((a, b) => {
    const x = a[key], y = b[key];
    if (x == null && y == null) return a.name < b.name ? -1 : 1;
    if (x == null) return 1;
    if (y == null) return -1;
    const order = typeof x === "number" ? x - y : String(x) < String(y) ? -1 : x === y ? 0 : 1;
    return state.desc ? -order : order;
  });
  if (state.group === "none") return rows.map(run => ({ run }));
  const seen = new Map();
  for (const run of rows) {
    const name = groupOf(run) || "?";
    if (!seen.has(name)) seen.set(name, []);
    seen.get(name).push(run);
  }
  const out = [];
  for (const [name, members] of seen) {
    out.push({ heading: name, members });
    for (const run of members) out.push({ run });
  }
  return out;
}

const columns = () => COLUMNS.filter(c => !c.sizes || state.sizes);
const classOf = c => [c.num ? "num" : c.clip ? "clip" : c.pick ? "pick" : "",
                      c.low ? "low" : ""].join(" ").trim();

function drawHead() {
  document.getElementById("head").innerHTML = columns().map(column =>
    `<th class="${classOf(column)}" data-key="${column.key}">`
    + esc(column.label + (column.zoned ? " " + state.zone : ""))
    + (state.sort === column.key ? (state.desc ? " ▾" : " ▴") : "") + "</th>").join("");
}

function drawRows() {
  const cols = columns();
  const html = visible().map(row => {
    if (row.heading !== undefined) {
      // One best for a heading only when its runs agree on which way is better.
      const ways = new Set(row.members.filter(m => m.best != null).map(m => m.direction));
      const best = ways.size === 1 ? row.members.map(m => m.best).filter(v => v != null) : [];
      const pickBest = ways.has("minimize") ? Math.min : Math.max;
      const free = row.members.reduce((t, m) => t + (m.reclaim_bytes || 0), 0);
      return `<tr class="group"><td colspan="${cols.length}">${esc(row.heading)}`
        + ` <span class="dim">${row.members.length} runs`
        + (best.length ? `, best ${fmt(pickBest(...best))}` : "")
        + (state.sizes && free ? `, ${esc(bytes(free))} reclaimable` : "")
        + `</span>`
        + (state.canRelease
            ? ` <button class="link" data-group="${esc(row.heading)}">reclaim all</button>` : "")
        + `</td></tr>`;
    }
    const run = row.run;
    return `<tr data-run="${esc(run.name)}" aria-selected="${state.selected === run.name}">`
      + cols.map(c => `<td class="${classOf(c)}"`
          + (c.clip ? ` title="${esc(run[c.key])}"` : "")
          + `>${c.cell(run)}</td>`).join("") + "</tr>";
  }).join("");
  document.getElementById("rows").innerHTML = html;
  const byName = new Map(state.runs.map(run => [run.name, run]));
  for (const svg of document.querySelectorAll("#rows svg[data-spark-run]")) {
    const run = byName.get(svg.dataset.sparkRun);
    if (run) MultivacRsiUI.spark(svg, run.steps, 90, 18);
  }
}

function drawSummary(data) {
  const live = state.runs.filter(r => r.state === "running").length;
  const free = state.runs.reduce((t, r) => t + (r.reclaim_bytes || 0), 0);
  const parts = [`<b>${state.runs.length}</b> runs`];
  if (live) parts.push(`<b>${live}</b> running`);
  if (state.picked.size) parts.push(`<b>${state.picked.size}</b> picked`);
  if (state.sizes && free) parts.push(`<b>${bytes(free)}</b> reclaimable`);
  if (data.sizes.progress) parts.push(esc(data.sizes.progress));
  document.getElementById("summary").innerHTML = parts.join(" &middot; ");
  document.getElementById("foot").textContent =
    `runs ${data.roots.runs} · store ${data.roots.store}`
    + ` · a run whose evidence changed in the last ${Math.round(data.quiet_s / 60)} min is not released`;
}

// --- charts -----------------------------------------------------------------

// Height means better, whichever way the metric points, and the axis keeps the
// problem's own numbers: a minimised metric is drawn flipped, not rescaled.
function plot(lines, { metric, direction, width = 560, height = 210 }) {
  const L = 52, R = 12, T = 10, B = 26;
  const drawn = lines.filter(line => line.points && line.points.length);
  if (!drawn.length) return `<p class="note">no scored submission yet</p>`;
  const xs = drawn.flatMap(line => line.points.map(p => p.tokens || 0));
  const ys = drawn.flatMap(line => line.points.flatMap(p => [p.best, p.score]))
    .filter(v => v != null);
  const x1 = Math.max(...xs, 1);
  let y0 = Math.min(...ys), y1 = Math.max(...ys);
  if (y0 === y1) { y0 -= 1; y1 += 1; }
  const pad = (y1 - y0) * 0.08;
  y0 -= pad; y1 += pad;
  const minimize = direction === "minimize";
  const X = v => L + (width - L - R) * (v / x1);
  const Y = v => T + (height - T - B) * (minimize ? (v - y0) / (y1 - y0) : 1 - (v - y0) / (y1 - y0));
  const grid = [];
  // Ticks a reader can tell apart: on a narrow range two ticks rounded to the
  // same few digits would claim the line is flat where it is not.
  const ticks = [0, 1, 2, 3, 4].map(i => y0 + (y1 - y0) * i / 4);
  const tickText = MultivacRsiUI.labels(ticks, 2);
  ticks.forEach((v, i) => {
    const y = Y(v);
    grid.push(`<line class="gridline" x1="${L}" y1="${y.toFixed(1)}" x2="${width - R}" y2="${y.toFixed(1)}"/>`
      + `<text class="tick" x="${L - 4}" y="${(y + 3).toFixed(1)}" text-anchor="end">${esc(tickText[i])}</text>`);
  });
  const paths = drawn.map((line, i) => {
    let d = "";
    line.points.forEach((p, n) => {
      const px = X(p.tokens || 0), py = Y(p.best);
      d += n === 0 ? `M${px.toFixed(1)},${py.toFixed(1)}` : `H${px.toFixed(1)}`;
      d += `V${py.toFixed(1)}`;
    });
    const colour = line.colour || "var(--accent)";
    // The reference is a hollow ring in the line's own colour, not a colour of
    // its own: a hue kept for it is a hue the third run has already been given,
    // and two things in one colour is the one thing a legend cannot fix.
    const dots = line.points.map(p => {
      const ref = p.kind === "reference";
      return `<circle cx="${X(p.tokens || 0).toFixed(1)}"`
      + ` cy="${Y(p.score != null ? p.score : p.best).toFixed(1)}"`
      + ` r="${ref ? 4.5 : 3}" fill="${ref ? "var(--bg)" : colour}"`
      + (ref ? ` stroke="${colour}" stroke-width="2"` : "")
      + `><title>${esc((line.name ? line.name + " — " : "") + (ref ? "reference " : "")
          + (p.label || "") + " " + fmt(p.score != null ? p.score : p.best)
          + (p.pool_rank != null && p.pool_size != null ? " · #" + p.pool_rank + "/" + p.pool_size : "")
          + (p.score_at_submit != null ? " (at-submit " + fmt(p.score_at_submit) + ")" : ""))}</title></circle>`;
    }).join("");
    const dash = line.dashed ? ` stroke-dasharray="6 4"` : "";
    return `<path d="${d}" fill="none" stroke="${colour}" stroke-width="1.5"${dash}/>${dots}`;
  }).join("");
  return `<svg viewBox="0 0 ${width} ${height}" role="img"
      aria-label="best ${esc(metric || "score")} against stack tokens">
    ${grid.join("")}
    <line class="axis" x1="${L}" y1="${height - B}" x2="${width - R}" y2="${height - B}"/>
    <line class="axis" x1="${L}" y1="${T}" x2="${L}" y2="${height - B}"/>
    ${paths}
    <text class="tick" x="${L}" y="${height - 8}">0</text>
    <text class="tick" x="${width - R}" y="${height - 8}" text-anchor="end">${esc(big(x1))} tokens</text>
  </svg>`;
}

function curve(chart) {
  if (!chart || chart.status !== "ok") {
    return `<p class="note">${esc(chart && chart.reason || "no scored submission yet")}</p>`;
  }
  // A reference alone is a baseline with nothing measured against it yet: said, not drawn as a curve.
  const scored = (chart.points || []).filter(p => p.best != null);
  if (scored.length && scored.every(p => p.kind === "reference")) {
    const ref = scored[scored.length - 1];
    return `<p class="note" id="reference-only">reference ${esc(fmt(ref.score != null ? ref.score : ref.best))}
      at ${esc(big(ref.stack_tokens || 0))} tokens · no scored attempt yet, so no best</p>`;
  }
  const line = { name: "", colour: "var(--accent)",
    points: scored.map(p => ({
      tokens: p.stack_tokens, best: p.best, score: p.score, kind: p.kind,
      label: p.label || p.attempt_id, pool_rank: p.pool_rank, pool_size: p.pool_size,
      score_at_submit: p.score_at_submit })) };
  const svg = plot([line], { metric: chart.metric, direction: chart.direction });
  const waiting = (chart.pending || []).length;
  const decisions = (chart.layers || []).length;
  return svg + `<p class="note">best ${esc(chart.metric || "score")} so far
   (${esc(chart.direction)}) against what the whole stack had spent when each attempt was
   submitted. The hollow ring is the reference.`
   + (chart.pool_rescored && chart.pool_size != null ? ` Same-pool rescored (pool ${esc(chart.pool_size)}).` : "")
   + (waiting ? ` ${waiting} submission(s) still in evaluation.` : "")
   + (decisions ? ` ${decisions} upper-layer decision(s).` : "") + `</p>`;
}

// --- where the run is in its loop -------------------------------------------

// The six positions and the steps taken, laid out. What a position or a step
// is made of is run_facts.cycle's decision, so that this panel and the
// terminal console's screen read one run the same way; nothing here names a
// field of either.
function loopPanel(loop) {
  if (!loop || !loop.configured) {
    return `<p class="note">${esc((loop && loop.reason)
      || "this run's trajectory records no loop")}</p>`;
  }
  const head = [
    typeof loop.rounds_declared === "number"
      ? loop.rounds_declared + " rounds declared"
      : "rounds " + String(loop.rounds_declared),
    loop.rounds_run == null ? loop.laps_seen + " started" : loop.rounds_run + " run",
    "depth " + loop.depth,
    loop.finished ? "finished" : "still looping",
    loop.stopped ? "stopped " + loop.stopped : "",
  ].filter(Boolean).join(" · ");
  // "now at" would be a claim about a run that stopped two days ago.
  return `<p class="note">${esc(head)}${loop.at
      ? ` · <b>▶ ${loop.finished ? "ended at" : "now at"}
          ${esc(loop.at)}</b> — step ${loop.at_step}
          of ${loop.of} in round ${loop.at_round}`
      : ` · no step recorded yet`}</p>
    ${loop.unreached.length ? `<p class="note">declared but not yet run:
      ${loop.unreached.map(esc).join(", ")}</p>` : ""}
    ${loop.replacements.map(r => `<p class="note">round ${r.round}: a layer replaced the
      structure (${esc(r.version || "no version")})</p>`).join("")}
    <table><thead><tr>
      <th class="num">#</th><th>position</th><th>what it is</th>
      <th class="clip">operations</th><th>by</th>
      <th class="num">steps</th><th class="num">laps</th>
    </tr></thead><tbody>${loop.positions.map(p => `<tr${p.current ? ` class="at"` : ""}>
      <td class="num">${p.order}</td>
      <td>${p.current ? "▶ " : (p.steps ? "● " : "○ ")}${esc(p.position)}</td>
      <td class="wrap${p.steps ? "" : " dim"}">${esc(p.says)}${p.reason
        ? `<br><span class="dim">${esc(p.reason)}</span>` : ""}</td>
      <td class="clip" title="${esc(p.operations.join(", "))}">
        ${esc(p.operations.join(", ")) || "-"}</td>
      <td>${esc(p.performers.join(", ")) || "-"}</td>
      <td class="num">${p.steps}</td>
      <td class="num">${p.laps}</td></tr>`).join("")}</tbody></table>
    ${loop.accounted ? "" : `<p class="note">This run recorded no reason for a position it
      left empty: the reasons were added to the loop's opening record after it was launched,
      so an empty position above means no operation of the algorithm's sat there, and not
      that the declaration said why.</p>`}
    <h3>every atomic operation</h3>
    <ol class="traj">${loop.steps.length ? loop.steps.map(s => `
      <li class="${s.framework ? "wait" : "said"}">
        <span class="when">${esc(s.when)}</span>
        <span class="what">${esc(s.operation)}</span>
        <span class="field">r${s.round} ${esc(s.position)}</span>
        ${s.nested ? `<span class="field">nested ${s.nested} deep</span>` : ""}
        ${s.about.map(([name, text]) => `
          <span class="field"><b>${esc(name)}</b> ${esc(text)}</span>`).join("")}
      </li>`).join("") : '<li class="dim">no step recorded yet</li>'}</ol>`;
}

// --- how the loop and the stack changed -------------------------------------

// run_facts.structure's sections, laid out. A section with nothing in it says
// so in one line rather than drawing an empty table.
function structurePanel(st) {
  if (!st) return `<p class="note">no structure records</p>`;
  const none = what => `<p class="note">${esc(what)}</p>`;
  const flagged = (st.flagged || []).length
    ? `<p class="note error">flagged: ${st.flagged.map(f => esc(f.name || f.definition || "?")).join(", ")}
       — an op definition named an evaluator-side path, or a script lease ran outside cpu &le; 4,
       gpu 0, no mounts</p>` : "";
  const edits = (st.stack_edits || []).length ? `<table><thead><tr><th class="num">round</th><th>edit</th>
      <th>layer</th><th>child</th><th>version</th><th>by</th><th class="num">height</th></tr></thead><tbody>
      ${st.stack_edits.map(e => `<tr><td class="num">${e.round}</td><td>${esc(e.op)}</td><td>${esc(e.label)}</td>
        <td>${esc(e.child_id || "")}</td><td>${esc(e.version || "")}</td><td>${esc(e.author || "")}</td>
        <td class="num">${e.height == null ? "-" : e.height}</td></tr>`).join("")}</tbody></table>`
    : none("no stack edits: the stack kept the height it was launched with");
  const topology = (st.topology || []).length ? `<ol class="traj">${st.topology.map(t => `
      <li class="said"><span class="when">r${t.round}</span><span class="what">height ${t.height}</span>
      <span class="field">${esc((t.layers || []).map(x => typeof x === "string" ? x : JSON.stringify(x)).join(" › "))}</span></li>`).join("")}</ol>` : "";
  const drivers = (st.drivers || []).length ? `<ol class="traj">${st.drivers.map(d => `
      <li class="said"><span class="when">${esc(d.when)}</span><span class="what">${esc(d.event)}</span>
      <span class="field">${esc(d.run)}</span>${d.round == null ? "" : `<span class="field">r${d.round}</span>`}
      ${d.from || d.to ? `<span class="field">${esc(d.from || "?")} → ${esc(d.to || "?")}</span>` : ""}
      ${d.holder ? `<span class="field">holder ${esc(d.holder)}</span>` : ""}
      ${d.adopter ? `<span class="field">${esc(d.owner || "?")} lends to ${esc(d.adopter)}</span>` : ""}
      ${d.reason ? `<span class="field">${esc(d.reason)}</span>` : ""}</li>`).join("")}</ol>`
    : none("no driver lease changed hands");
  const timeline = (st.layers || []).length ? st.layers.map(layer => `
      <p class="note"><b>${esc(layer.run)}</b></p><ol class="traj">${layer.versions.map(v => `
      <li class="said"><details><summary><span class="what">${esc(v.version)}</span>
        <span class="field">${esc(v.kind)}</span><span class="field">by ${esc(v.author || "?")}</span>
        <span class="field">r${v.round == null ? "-" : v.round}</span>
        <span class="field">${v.diff.length} change${v.diff.length === 1 ? "" : "s"}</span></summary>
        ${v.note ? `<p class="note">${esc(v.note)}</p>` : ""}
        ${v.diff.length ? `<ul>${v.diff.map(c => `<li>${esc(c.position)}: ${esc(c.change)} ${esc(c.operation)}
          ${c.plugin ? `<span class="dim">${esc(c.plugin)}</span>` : ""}${c.from
            ? `<span class="dim">${esc(c.from)} → ${esc(c.to)}</span>` : ""}</li>`).join("")}</ul>`
          : `<p class="note">${v.parent ? "same operations as " + esc(v.parent) : "as declared"}</p>`}
      </details></li>`).join("")}</ol>`).join("") : none("no structure versions recorded");
  const ops = (st.operations || []).length ? `<table><thead><tr><th>run</th><th class="num">round</th>
      <th>position</th><th>operation</th><th class="clip">plugin / definition</th><th>version</th>
      <th>options</th></tr></thead><tbody>${st.operations.map(o => `<tr><td>${esc(o.run)}</td>
      <td class="num">${o.round == null ? "-" : o.round}</td><td>${esc(o.position)}</td><td>${esc(o.operation)}</td>
      <td class="clip" title="${esc(o.definition || o.plugin)}">${esc(o.definition || o.plugin)}</td>
      <td>${esc(o.structure_version)}</td><td>${esc(o.options_digest || "-")}</td></tr>`).join("")}</tbody></table>`
    : none("no planned operation has run");
  const defs = (st.definitions || []).length ? `<ol class="traj">${st.definitions.map(d => `
      <li class="${(d.flags || []).length ? "error" : "said"}"><span class="when">r${d.round == null ? "-" : d.round}</span>
      <span class="what">${esc(d.name)}</span><span class="field">${esc(d.kind)}</span>
      <span class="field">by ${esc(d.author)}</span><span class="field">${esc(d.run)}</span>
      <span class="field">${d.flags == null ? "not reviewed" : d.flags.length
        ? "flagged: " + d.flags.map(f => esc(f.names)).join(", ") : "review clean"}</span></li>`).join("")}</ol>`
    : none("no op was defined as data");
  const scripts = (st.script_leases || []).length ? `<ol class="traj">${st.script_leases.map(l => `
      <li class="${l.ok ? "said" : "error"}"><span class="what">${esc(l.lease_id || "-")}</span>
      <span class="field">cpu ${l.cpu} · gpu ${l.gpu} · network ${esc(l.network || "?")}
        · mounts ${(l.mounts || []).length}</span><span class="field">${l.phases} phase${l.phases === 1 ? "" : "s"}</span>
      <span class="field">${esc(l.ok ? "ok" : (l.error || "failed"))}</span></li>`).join("")}</ol>` : "";
  const refused = (st.refused || []).length ? `<ol class="traj">${st.refused.map(r => `
      <li class="error"><span class="when">${esc(r.when)}</span><span class="what">${esc(r.code)}</span>
      <span class="field">r${r.round == null ? "-" : r.round} by ${esc(r.author)}</span>
      <span class="field">${esc(r.error)}</span></li>`).join("")}</ol>` : none("no patch was refused");
  return `${flagged}
    <h4>stack edits</h4>${edits}${topology}
    <h4>who drives whom</h4>${drivers}
    <h4>version timeline</h4>${timeline}
    <h4>operations per lap</h4>${ops}
    <h4>op definitions</h4>${defs}${scripts}
    <h4>refused patches</h4>${refused}`;
}

// Every receipt beside the scale its number is on. A score without its split,
// its instance count and its kind is not reportable, so the three travel with
// the metric and the page never shows one without the others.
function measuredPanel(rows, reuse) {
  if (!rows || !rows.length) {
    return `<p class="note">this run has produced no receipt</p>`;
  }
  const said = reuse && reuse.line
    ? `<p class="note ${reuse.same_as_practice || (reuse.shared || []).length ? "error" : "dim"}">${esc(reuse.line)}</p>`
    : "";
  return said + `<ol class="traj">${rows.map(r => `
    <li class="said">
      <span class="when">${esc(r.final ? "final" : (r.probe ? "probe" : "attempt"))}</span>
      <span class="what">${esc(r.label)}</span>
      ${Object.keys(r.metrics).map(name => `
        <span class="field"><b>${esc(name)}</b> ${esc(String(r.metrics[name]))}</span>`).join("")}
      <span class="field ${r.scale.length ? "" : "error"}">${r.scale.length
        ? "measured on " + r.scale.map(pair => esc(pair[0]) + " " + esc(pair[1])).join(", ")
        : "on no recorded scale, so this number is not reportable"}</span>
      ${r.outcome_line ? `<span class="field ${r.outcomes && r.outcomes.status === "classified"
        && r.outcomes.counts.scored < r.outcomes.items ? "error" : ""}">${esc(r.outcome_line)}</span>` : ""}
    </li>`).join("")}</ol>`;
}

// --- the run panel ----------------------------------------------------------

function drawDetail(data) {
  const aside = document.getElementById("detail");
  if (!data) { aside.hidden = true; document.getElementById("main").classList.remove("open"); return; }
  aside.hidden = false;
  document.getElementById("main").classList.add("open");
  const f = data.facts, c = data.counts, b = data.budget, ctl = data.controller || {};
  const attempts = ((data.chart && data.chart.points) || []).filter(p => p.kind !== "reference");
  aside.innerHTML = `
    <h2>${esc(f.name)}</h2>
    <p class="note"><span class="pill ${f.state}">${f.state}</span>
      ${esc(f.task)} · ${esc(f.driver)} · ${f.layers} layer${f.layers === 1 ? "" : "s"}
      ${f.pinned ? "· pinned" : ""}${f.released ? "· released" : ""}
      ${lineageBadgesHTML(f.fork_lineage, f.resume_count)}</p>
    ${f.placement ? `<p class="note warn" id="placement">${esc(f.placement)}</p>` : ""}
    <p class="note" id="verdict"><b>verdict</b> ${f.verdict && f.verdict.line
      ? `<span class="${f.verdict.ok ? "ok" : f.verdict.ok === false ? "error" : ""}">${esc(f.verdict.line)}</span>`
      : '<span class="dim">no result yet</span>'}</p>
    <p class="note" id="best">${f.best != null
      ? `best ${esc(f.metric || "score")} ${esc(fmt(f.best))} (${esc(f.direction)})
         over ${f.attempts} scored attempt${f.attempts === 1 ? "" : "s"}${f.delta != null
           ? `, ${esc(signed(f.delta))} on the first` : ""}${f.pool_rescored && f.pool_size != null
           ? ` · pool ${esc(f.pool_size)}` : ""}`
      : `${f.attempts || 0} scored attempt${f.attempts === 1 ? "" : "s"}${f.attempts && !f.direction
           ? "; the task declares no direction, so no best is named" : ""}`}
      · times in ${esc(data.zone || state.zone)}</p>
    <h3>curve</h3>
    ${curve(data.chart)}
    <h3>where it is in the loop</h3>
    ${loopPanel(data.cycle)}
    <h3>how its loop and stack changed</h3>
    ${structurePanel(data.structure)}
    <h3>what it measured</h3>
    ${measuredPanel(data.receipts, data.split_reuse)}
    <h3>what it charged</h3>
    <dl>
      <dt>wall</dt><dd>${b.wall_s ? (b.wall_s / 3600).toFixed(1) + " h" : "-"}</dd>
      <dt>gpu</dt><dd>${b.gpu_s ? (b.gpu_s / 3600).toFixed(1) + " h" : "-"}</dd>
      <dt>tokens</dt><dd>${big(Math.round(b.tokens || 0))}</dd>
      <dt>requests</dt><dd>${big(c.llm_request || c.llm || 0)}</dd>
      <dt>leases</dt><dd>${big(c.lease || 0)}</dd>
      <dt>turn errors</dt><dd>${big(c.turn_error || 0)}</dd>
      <dt>upstream failures</dt><dd>${big(c.driver_upstream_failure || 0)}</dd>
      <dt>refusals</dt><dd>${big(c.refusal || 0)}</dd>
      ${f.stop ? `<dt>stopped</dt><dd>${esc(f.stop)}</dd>` : ""}
      ${state.sizes ? `<dt>size</dt><dd>${esc(f.total_human)} (${esc(f.reclaim_human)} reclaimable)</dd>` : ""}
      <dt>controller</dt><dd>${ctl.recorded
        ? (ctl.alive ? `alive, pid ${ctl.pid}` : `gone (pid ${ctl.pid})`) : "not recorded"}</dd>
      <dt>launched from</dt><dd>${data.launch_inputs
        ? esc(data.launch_inputs.example)
          + ((data.launch_inputs.patches || []).length
             ? " + " + esc((data.launch_inputs.patches || []).join(", ")) : "")
        : '<span class="dim">not recorded; this run predates launch inputs</span>'}</dd>
    </dl>
    <h3>attempts</h3>
    <ol class="attempts">${attempts.length ? attempts.map(p => `<li>
      <span class="${p.improved ? "up" : "dim"}">${esc(fmt(p.score))}</span>
      <span class="dim">#${p.index}${p.pool_rank != null && p.pool_size != null
        ? ` · #${esc(p.pool_rank)}/${esc(p.pool_size)}` : ""}${p.score_at_submit != null
        ? ` · at-submit ${esc(fmt(p.score_at_submit))}` : ""}</span>
      <span class="label">${esc(p.label || p.attempt_id)}</span></li>`).join("")
      : '<li class="dim">none scored yet</li>'}</ol>
    <h3>run</h3>
    <div class="row" id="actions">
      <button data-act="conversation">conversation</button>
      ${data.can_release ? `<button data-act="pin">${f.pinned ? "unpin" : "pin"}</button>` : ""}
      <button data-act="compare">${state.picked.has(f.name) ? "unpick" : "pick for compare"}</button>
      ${data.can_launch ? `<button data-act="clone">clone</button>` : ""}
      ${data.can_launch && ctl.alive ? `<button class="danger" data-act="stop">stop</button>` : ""}
      ${data.can_release ? `<select id="level">
        <option value="compact">compact</option>
        <option value="payload">payload</option>
        <option value="delete">delete</option>
      </select>
      <button data-act="plan">what would it free</button>`
      : '<span class="dim">read-only: pinning and reclaim are off</span>'}
    </div>
    <div id="plan"></div>
    ${data.nodes.length ? `<h3>recorded nodes</h3>
    <ul class="nodes">${data.nodes.map(n => `<li>
      ${data.can_release ? `<button class="link" data-node="${esc(n.node_id)}"
        aria-pressed="${String(!!n.pinned)}">${esc(n.node_id)}</button>`
      : `<span class="name">${esc(n.node_id)}</span>`}
      <span class="dim">${esc(n.kind || "")}${n.bytes ? " \u00b7 " + esc(bytes(n.bytes)) : ""}
        ${n.pinned ? "\u00b7 kept" : ""}</span></li>`).join("")}</ul>
    ${data.can_release ? `<div class="row">
      <input id="node-reason" size="26" placeholder="why keep it (optional)"
        autocomplete="off"></div>` : ""}
    <p class="note">A node is a point a new run can be started from \u2014 the launcher
      offers these \u2014 and pinning one keeps it when the run is released.
      ${data.can_release ? `Clicking a node pins it, or unpins one already kept.
      Pinning a node does not pin the run.` : `This console is read-only, so it lists
      them and cannot pin one.`}</p>` : ""}
    <h3>leases it held</h3>
    ${data.leases.length ? `<ol class="traj">${data.leases.map(row => `
      <li class="said"><span class="when">${esc(row.when)}</span>
        <span class="what">${esc(row.ref)}</span>
        <span class="field">${esc(row.note)}</span>
        <span class="field"><b>wall</b> ${(row.wall_s / 3600).toFixed(2)} h</span>
        <span class="field"><b>gpu</b> ${(row.gpu_s / 3600).toFixed(2)} h</span>
        ${row.about.map(([name, text]) => `
          <span class="field"><b>${esc(name)}</b> ${esc(text)}</span>`).join("")}
      </li>`).join("")}</ol>`
      : '<p class="note">the ledger records no lease for this run</p>'}
    <h3>every charge</h3>
    <ol class="traj">${data.spend.length ? data.spend.map(row => `
      <li class="${row.charged ? "said" : "wait"}">
        <span class="when">${esc(row.when)}</span>
        <span class="what">${esc(row.kind)}</span>
        <span class="field">${esc(row.ref)}</span>
        ${row.note ? `<span class="field">${esc(row.note)}</span>` : ""}
        ${row.tokens ? `<span class="field"><b>tokens</b> ${big(row.tokens)}</span>` : ""}
        ${row.gpu_s ? `<span class="field"><b>gpu</b> ${(row.gpu_s / 3600).toFixed(2)} h</span>` : ""}
        ${row.charged ? "" : '<span class="field">not charged</span>'}
        ${row.about.map(([name, text]) => `
          <span class="field"><b>${esc(name)}</b> ${esc(text)}</span>`).join("")}
      </li>`).join("") : '<li class="dim">nothing yet</li>'}</ol>
    <h3>what happened</h3>
    <ol class="traj">${data.trajectory.length ? data.trajectory.map(entry => `
      <li class="${entry.quiet ? "wait" : "said"}">
        <span class="when">${esc(entry.quiet ? "\u22ef" : (entry.when || isoWhen(entry.ts)))}</span>
        <span class="what">${esc(entry.quiet ? "waiting" : (entry.event || ""))}</span>
        ${entry.highlights.map(([name, text]) => `
          <span class="field"><b>${esc(name)}</b> ${esc(text)}</span>`).join("")}
      </li>`).join("") : '<li class="dim">nothing yet</li>'}</ol>
    <h3>the journal itself</h3>
    <div id="journal"></div>`;
  aside.querySelectorAll("#actions button").forEach(button =>
    button.addEventListener("click", () => act(button.dataset.act, f.name)));
  aside.querySelectorAll("button[data-node]").forEach(button =>
    button.addEventListener("click", () => pinNode(f.name, button.dataset.node,
      button.getAttribute("aria-pressed") === "true")));
  // "What happened" above is a reading of the trajectory: the waiting is
  // collapsed and each row is reduced to the fields the host knows how to name.
  // The journal is the rows themselves. It is opened on request rather than
  // drawn with the panel, because the panel is redrawn every few seconds and a
  // reader scrolling through four hundred rows should not be interrupted by it.
  if (state.journal.name !== f.name) {
    state.journal = { name: f.name, start: -1, only: "", child: "", open: false };
  }
  if (state.journal.open) {
    drawJournal(f.name);
  } else {
    const box = document.getElementById("journal");
    box.innerHTML = `<div class="row">
      <button id="journal-open">every row, as it was written</button></div>`;
    document.getElementById("journal-open").addEventListener("click", () => {
      state.journal.open = true;
      drawJournal(f.name);
    });
  }
}

// --- the raw trajectory -----------------------------------------------------

// The envelope every row carries. Shown once, at the head of the row, rather
// than again among its own fields.
const ENVELOPE = ["ts", "event", "schema", "ok"];

function shown(value) {
  if (value === null || value === undefined) return String(value);
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

function rawRow(item) {
  const row = item.row;
  const failed = row.ok === false;
  const fields = Object.entries(row).filter(([key]) => !ENVELOPE.includes(key));
  return `<li class="${failed ? "failed" : ""}">
    <span class="n">#${item.n}</span>
    <span class="when">${esc(isoWhen(row.ts))}</span>
    <span class="what">${esc(String(row.event || "?"))}</span>
    ${failed ? '<span class="pill">failed</span>' : ""}
    ${fields.length ? `<dl class="fields">${fields.map(([key, value]) =>
      `<dt>${esc(key)}</dt><dd>${esc(shown(value))}</dd>`).join("")}</dl>`
      : '<span class="dim">no fields of its own</span>'}</li>`;
}

async function drawJournal(name, change) {
  const box = document.getElementById("journal");
  if (!box) return;
  const at = state.journal;
  if (change) Object.assign(at, change);
  box.innerHTML = `<p class="dim">reading the journal\u2026</p>`;
  let data;
  try {
    data = await api(`api/journal/${encodeURIComponent(name)}?start=${at.start}`
      + `&limit=${JOURNAL_WINDOW}&event=${encodeURIComponent(at.only)}`
      + `&child=${encodeURIComponent(at.child || "")}`);
  } catch (error) {
    box.innerHTML = `<p class="error">${esc(error.message)}</p>`;
    return;
  }
  if (state.journal !== at || state.selected !== name) return;
  const top = Math.max(...data.census.map(c => c.count), 1);
  const span = data.rows.length
    ? `#${data.rows[0].n}\u2013#${data.rows[data.rows.length - 1].n}` : "none";
  const last = data.start + data.rows.length >= data.matched;
  // A layered run waits in its own journal and works in a child's: on this
  // site one parent's 679 rows were 628 layer.await while the child's 256
  // carried the leases and the evaluations. So the children are offered here,
  // beside the rows, rather than left to whoever knows the directory layout.
  const kids = (state.detail && state.detail.children) || [];
  const descent = kids.length ? `<div class="row descent">
      <button data-child="" aria-pressed="${String(!at.child)}">this run</button>
      ${kids.map(k => `<button data-child="${esc(k.id)}"
        aria-pressed="${String(at.child === k.id)}"
        title="${esc(k.id)}">${esc(k.name)} \u00b7 ${big(k.rows)} rows${
          k.depth > 1 ? ` \u00b7 ${k.depth} deep` : ""}</button>`).join("")}
    </div>` : "";
  box.innerHTML = descent + `
    <p class="note">${big(data.total)} rows recorded${data.event
      ? `, ${big(data.matched)} of them <b>${esc(data.event)}</b>` : ""};
      showing ${esc(span)}.</p>
    <ul class="census">${data.census.map(c => `<li>
      <button class="link" data-only="${esc(c.event)}"
        aria-pressed="${String(c.event === data.event)}">${esc(c.event)}</button>
      <span class="bar"><i style="width:${(100 * c.count / top).toFixed(1)}%"></i></span>
      <span class="count">${big(c.count)}</span></li>`).join("")}</ul>
    <div class="row">
      <button data-page="first"${data.start <= 0 ? " disabled" : ""}>oldest</button>
      <button data-page="back"${data.start <= 0 ? " disabled" : ""}>earlier</button>
      <button data-page="on"${last ? " disabled" : ""}>later</button>
      <button data-page="last">newest</button>
      ${data.event ? '<button data-only="">every event</button>' : ""}
    </div>
    <ol class="raw">${data.rows.length ? data.rows.map(rawRow).join("")
      : '<li class="dim">nothing recorded</li>'}</ol>`;
  for (const button of box.querySelectorAll("button[data-child]")) {
    button.addEventListener("click", () =>
      drawJournal(name, { child: button.dataset.child, start: -1, only: "" }));
  }
  for (const button of box.querySelectorAll("button[data-only]")) {
    button.addEventListener("click", () =>
      drawJournal(name, { only: button.dataset.only, start: 0 }));
  }
  for (const button of box.querySelectorAll("button[data-page]")) {
    button.addEventListener("click", () => drawJournal(name, {
      start: { first: 0, back: Math.max(0, data.start - JOURNAL_WINDOW),
               on: data.start + JOURNAL_WINDOW, last: -1 }[button.dataset.page],
    }));
  }
}

async function pinNode(name, node, kept) {
  const plan = document.getElementById("plan");
  const field = document.getElementById("node-reason");
  try {
    const result = await api("api/pin",
      { run: name, node, reason: kept ? "" : (field ? field.value : "") });
    plan.innerHTML = `<p class="ok">${esc(node)} is ${result.pinned ? "kept" : "no longer kept"}
      \u2014 releasing this run ${result.pinned ? "will leave it" : "may take it"}.</p>`;
    await openRun(name);
  } catch (error) {
    plan.innerHTML = `<p class="error">${esc(error.message)}</p>`;
  }
}

async function act(what, name) {
  const plan = document.getElementById("plan");
  // A plan or a stop can take a while to answer, and a redraw in the meantime
  // replaced #plan: the answer was then written into a node no longer on the
  // page. holding() keeps the panel while one is in flight.
  state.acting += 1;
  try {
    if (what === "conversation") { openConversation(name); return; }
    if (what === "pin") { await api("api/pin", { run: name }); await openRun(name); return; }
    if (what === "compare") { pick(name, !state.picked.has(name)); await openRun(name); return; }
    if (what === "stop") {
      plan.innerHTML = `<p class="note">stopping sends one SIGTERM; the controller unwinds
        through cleanup and a second signal would be fatal. Type the run's name to confirm.</p>
        <div class="row"><input id="confirm" size="24" placeholder="${esc(name)}" autocomplete="off">
        <button class="danger" data-act="stop-apply">stop it</button></div>`;
      plan.querySelector("button").addEventListener("click", () => act("stop-apply", name));
      return;
    }
    if (what === "stop-apply") {
      const confirm = document.getElementById("confirm").value;
      if (confirm !== name) { plan.innerHTML = `<p class="error">that is not the run's name</p>`; return; }
      const result = await api("api/stop", { run: name, confirm });
      plan.innerHTML = `<p class="ok">${esc(result.signalled ? "signalled" : result.note)}</p>`;
      await load();
      return;
    }
    if (what === "clone") {
      const suggestion = name.replace(/[a-z]?$/, "") + "-again";
      plan.innerHTML = `<p class="note">launches the same example and fragments again under a new
        run id. It checks the plugins first and starts nothing until you confirm.</p>
        <div class="row"><input id="confirm" size="28" value="${esc(suggestion)}" autocomplete="off">
        <button data-act="clone-check">check</button></div>`;
      plan.querySelector("button").addEventListener("click", () => act("clone-check", name));
      return;
    }
    if (what === "clone-check" || what === "clone-apply") {
      const newId = document.getElementById("confirm").value;
      const checking = what === "clone-check";
      const result = await api("api/clone", { run: name, new_run_id: newId, check_only: checking });
      if (checking) {
        plan.innerHTML = `<p class="${result.check_ok ? "ok" : "error"}">check
          ${result.check_ok ? "passed" : "failed"} for ${esc(newId)} from ${esc(result.example)}.</p>`
          + (result.check_ok ? `<div class="row"><button class="danger" data-act="clone-apply">launch it</button></div>` : "");
        const button = plan.querySelector("button");
        if (button) button.addEventListener("click", () => act("clone-apply", name));
      } else {
        plan.innerHTML = `<p class="ok">launched ${esc(newId)}${result.pid ? `, pid ${result.pid}` : ""}</p>`;
        await load();
      }
      return;
    }
    const level = document.getElementById("level").value;
    if (what === "plan") {
      const result = await api("api/release", { run: name, level, apply: false });
      const p = result.plan;
      const summary = level === "delete"
        ? `removes the whole run directory, ${bytes(p.bytes || 0)}`
        : `relink ${p.relinked.files} files (${bytes(p.relinked.bytes)}),`
          + ` drop ${p.dropped.files} (${bytes(p.dropped.bytes)})`;
      plan.innerHTML = `<p class="note">${esc(level)}: ${esc(summary)}.
        Type the run's name to confirm.</p>
        <div class="row"><input id="confirm" size="24" placeholder="${esc(name)}" autocomplete="off">
        <button class="danger" data-act="apply">apply ${esc(level)}</button></div>`;
      plan.querySelector("button").addEventListener("click", () => act("apply", name));
      return;
    }
    if (what === "apply") {
      const confirm = document.getElementById("confirm").value;
      const result = await api("api/release", { run: name, level, apply: true, confirm });
      plan.innerHTML = `<p class="ok">${esc(level)} applied: freed up to
        ${esc(result.freed_human)}.${level === "delete" ? ""
        : " Collect the store to return dropped payloads."}</p>`;
      await load();
      if (level === "delete") { state.selected = null; drawDetail(null); }
      else await openRun(name);
    }
  } catch (error) {
    plan.innerHTML = `<p class="error">${esc(error.message)}</p>`;
  } finally {
    state.acting -= 1;
  }
}

async function openRun(name) {
  state.selected = name;
  const aside = document.getElementById("detail");
  if (aside) {
    aside.hidden = false;
    document.getElementById("main").classList.add("open");
    aside.innerHTML = `<h2>${esc(name)}</h2><p class="note">reading run…</p>`;
  }
  drawRows();
  try {
    const detail = await api("api/run/" + encodeURIComponent(name));
    if (state.selected !== name) return;
    state.detail = detail;
  } catch (error) {
    if (state.selected !== name) return;
    state.detail = null;
    state.selected = null;
  }
  drawDetail(state.detail);
  drawRows();
}

// --- tasks: what a task's runs add up to ------------------------------------

function drawTasks() {
  const view = document.getElementById("view-tasks");
  if (!state.tasks) { view.innerHTML = `<p class="note">reading every run's curve…</p>`; return; }
  if (!state.tasks.length) { view.innerHTML = `<p class="note">no run has a scored curve yet</p>`; return; }
  view.innerHTML = `<p class="note">Every run of a task, grouped by how tall its stack was.
    <b>reached</b> is the best a candidate got to, which is not where the best-so-far line ends:
    that line starts at the reference, so a group where nothing beat its starting model would
    otherwise report the starting model's score as its result. <b>gained</b> is the furthest any
    one run moved from its own reference, in the metric's own units, positive meaning better.
    A group of one is not a control.</p>`
    + state.tasks.map(task => {
      const best = Math.max(...task.by_layers.map(r => Math.abs(r.gained_best || 0)), 1e-12);
      return `<div class="card">
      <h2>${esc(task.task)}</h2>
      <p class="note">${esc(String(task.metric))} · ${esc(String(task.direction))}
        · ${task.runs} run${task.runs === 1 ? "" : "s"}
        ${task.has_control
          ? `· <span class="dim">compared at ${esc(task.shared_drivers.join(", "))}</span>`
          : `· <span class="dim">${task.by_layers.length < 2
              ? "only one stack height, so nothing to compare against"
              : "the stack heights share no driver, so this compares models as much as height"}</span>`}</p>
      <table><thead><tr>
        <th class="num">layers</th><th class="num">runs</th><th class="num">reference</th>
        <th class="num">reached</th><th class="num">gained</th><th class="num">improved</th>
        <th>how far</th><th class="clip">drivers</th>
      </tr></thead><tbody>${task.by_layers.map(r => `<tr>
        <td class="num">${r.layers}</td>
        <td class="num">${r.runs}</td>
        <td class="num">${r.references.map(v => esc(fmt(v))).join(", ") || "-"}
          ${r.mixed_reference ? '<span class="dim" title="the runs did not start from the same model">*</span>' : ""}</td>
        <td class="num">${esc(fmt(r.best_candidate))}</td>
        <td class="num ${r.gained_best > 0 ? "up" : "dim"}">${r.gained_best == null ? "-" : esc(signed(r.gained_best))}</td>
        <td class="num">${r.improved_runs}/${r.runs}</td>
        <td><div class="bar"><i style="width:${(100 * Math.abs(r.gained_best || 0) / best).toFixed(1)}%"></i></div></td>
        <td class="clip" title="${esc(r.drivers.join(", "))}">${esc(r.drivers.join(", "))}</td>
      </tr>`).join("")}</tbody></table></div>`;
    }).join("");
}

// --- compare: several runs on one axis --------------------------------------

function pick(name, on) {
  if (on) {
    if (state.picked.size >= SERIES) return;
    state.picked.add(name);
  } else {
    state.picked.delete(name);
  }
  state.comparison = null;
  drawRows();
  const data = { sizes: { progress: "" }, roots: { runs: "", store: "" }, quiet_s: 3600 };
  const summary = document.getElementById("summary");
  if (summary) drawSummary(state.lastListing || data);
}

async function drawCompare() {
  const view = document.getElementById("view-compare");
  const names = [...state.picked];
  if (!names.length) {
    view.innerHTML = `<p class="note">Pick runs with the checkbox in the list, up to ${SERIES}.
      Their best-so-far curves go on one axis against what each stack spent.</p>`;
    return;
  }
  if (!state.comparison) {
    view.innerHTML = `<p class="note">reading ${names.length} curves…</p>`;
    try {
      state.comparison = await api("api/compare", { runs: names });
    } catch (error) {
      view.innerHTML = `<p class="error">${esc(error.message)}</p>`;
      return;
    }
  }
  const data = state.comparison;
  const scored = data.series.filter(s => s.status === "ok");
  // Six hues, then the first two again dashed: the seventh and eighth runs
  // differ from the first and second by the line, not by a ninth colour.
  const lines = scored.map((s, i) => ({ ...s, name: s.run, colour: `var(--s${i % SERIES})`, dashed: i >= 6 }));
  const legend = lines.map((s, i) =>
    `<span><span class="swatch${s.dashed ? " dashed" : ""}" style="--c:var(--s${i % SERIES})"></span>
     ${esc(s.run)} <span class="dim">L${s.layers}</span></span>`).join("")
    + `<span class="dim">a hollow ring is where that run started</span>`;
  view.innerHTML = `
    ${data.reasons.length ? `<p class="note"><b>These are not like for like.</b>
      ${data.reasons.map(esc).join("; ")}. The curves still share an axis, but the comparison
      between them is not one measurement against another.</p>` : ""}
    ${plot(lines, { metric: data.metric, direction: data.direction, width: 900, height: 300 })}
    <div class="legend">${legend}</div>
    <h3>side by side</h3>
    <table><thead><tr>
      <th class="clip">run</th><th class="num">L</th><th class="clip">driver</th>
      <th class="clip">task</th><th class="num">reference</th><th class="num">reached</th>
      <th class="num">gained</th><th class="num">attempts</th><th class="num">improved</th>
      <th class="num">tokens</th>
    </tr></thead><tbody>${data.series.map(s => s.status !== "ok"
      ? `<tr><td class="clip">${esc(s.run)}</td><td colspan="9" class="dim">${esc(s.reason || s.status)}</td></tr>`
      : `<tr>
        <td class="clip" title="${esc(s.run)}">${esc(s.run)}</td>
        <td class="num">${s.layers}</td>
        <td class="clip" title="${esc(s.driver)}">${esc(s.driver)}</td>
        <td class="clip" title="${esc(s.task)}">${esc(s.task)}</td>
        <td class="num">${esc(fmt(s.reference))}</td>
        <td class="num">${esc(fmt(s.best_candidate))}</td>
        <td class="num ${s.gained > 0 ? "up" : "dim"}">${s.gained == null ? "-" : esc(signed(s.gained))}</td>
        <td class="num">${s.attempts}</td>
        <td class="num">${s.improved}</td>
        <td class="num">${big(s.tokens)}</td></tr>`).join("")}</tbody></table>
    <h3>how the measured items came out</h3>
    <table><thead><tr>
      <th class="clip">run</th><th class="clip">held-out receipts</th><th class="clip">every receipt</th>
    </tr></thead><tbody>${data.series.map(s => {
      const o = s.outcomes || {};
      const ink = key => {
        const t = o[key] || {};
        return t.status === "classified" && (t.counts || {}).scored < t.items ? "error" : "dim";
      };
      return `<tr><td class="clip" title="${esc(s.run)}">${esc(s.run)}</td>
        <td class="${ink("final")}">${esc(o.final_line || "no receipt")}</td>
        <td class="${ink("all")}">${esc(o.all_line || "no receipt")}</td></tr>`;
    }).join("")}</tbody></table>
    <div class="row"><button id="clear-picked">clear</button></div>`;
  const clear = document.getElementById("clear-picked");
  if (clear) clear.addEventListener("click", () => {
    state.picked.clear(); state.comparison = null; drawRows(); drawCompare();
  });
}

// --- launching --------------------------------------------------------------

async function drawLauncher(open) {
  const box = document.getElementById("launcher");
  if (!open) { box.innerHTML = ""; return; }
  if (!state.canLaunch) {
    box.innerHTML = `<p class="note">This console was opened without launch rights.
      Start it with <code>--web-allow-launch</code> to start and stop runs from here.</p>`;
    return;
  }
  if (!state.options) state.options = await api("api/launch/options");
  const { examples, fragments, nodes } = state.options;
  const recorded = Object.entries(nodes || {}).flatMap(
    ([run, ids]) => ids.map(id => run + ":" + id));
  box.innerHTML = `<fieldset><legend>new run</legend>
    <div class="row">
      <select id="example">${examples.map(n => `<option>${esc(n)}</option>`).join("")}</select>
      <input id="run-id" size="30" placeholder="run id" autocomplete="off">
      <button id="launch-check">check</button>
      <button id="launch-cancel">cancel</button>
    </div>
    <div class="row">
      <label class="dim">continue a finished generation
        <select id="parent-run"><option value="">nothing</option>${state.runs.map(r =>
          `<option>${esc(r.name)}</option>`).join("")}</select></label>
      <label class="dim">start from a recorded node
        <select id="from-node"><option value="">the beginning</option>${recorded.map(n =>
          `<option>${esc(n)}</option>`).join("")}</select></label>
    </div>
    <div class="chips">${fragments.map(n =>
      `<label><input type="checkbox" value="${esc(n)}">${esc(n)}</label>`).join("")}</div>
    <div id="launch-result"></div></fieldset>`;
  document.getElementById("launch-cancel").addEventListener("click", () => drawLauncher(false));
  document.getElementById("launch-check").addEventListener("click", () => doLaunch(true));
}

function launchArgs() {
  return {
    example: document.getElementById("example").value,
    run_id: document.getElementById("run-id").value.trim(),
    patches: [...document.querySelectorAll(".chips input:checked")].map(i => i.value),
    parent_run: document.getElementById("parent-run").value,
    from_node: document.getElementById("from-node").value,
  };
}

async function doLaunch(checkOnly) {
  const out = document.getElementById("launch-result");
  const args = launchArgs();
  out.innerHTML = `<p class="note">${checkOnly ? "checking" : "launching"} ${esc(args.run_id)}…
    this takes a moment: it snapshots the committed tree first.</p>`;
  try {
    const result = await api("api/launch", { ...args, check_only: checkOnly });
    if (checkOnly) {
      out.innerHTML = `<p class="${result.check_ok ? "ok" : "error"}">check
        ${result.check_ok ? "passed" : "failed"}; nothing has started.</p>`
        + (result.check_ok
          ? `<div class="row"><button class="danger" id="launch-go">launch ${esc(args.run_id)}</button></div>`
          : `<p class="note">${result.failure_stage
              ? esc(result.failure_stage) + (result.missing ? ": the site profile has no "
                + esc(result.missing) : "") : esc((result.check_tail || []).join(" / ")
                || "the check printed nothing")}</p>`);
      const go = document.getElementById("launch-go");
      if (go) go.addEventListener("click", () => doLaunch(false));
    } else {
      out.innerHTML = `<p class="ok">launched ${esc(args.run_id)}${result.pid ? `, pid ${result.pid}` : ""}
        \u2014 it is listed once its controller has made the run directory.</p>`;
      // Done with the form: a run id left typed in it would hold the refresh
      // (see holding()), and the list would never show the run just started.
      const typed = document.getElementById("run-id");
      if (typed) { typed.value = ""; typed.blur(); }
      await load();
    }
  } catch (error) {
    out.innerHTML = `<p class="error">${esc(error.message)}</p>`;
  }
}

// --- storage -----------------------------------------------------------------

async function drawStorage() {
  const view = document.getElementById("view-storage");
  if (!state.storage) view.innerHTML = `<p class="dim">reading the volume\u2026</p>`;
  let data;
  try { data = state.storage = await api("api/storage"); }
  catch (error) { view.innerHTML = `<p class="error">${esc(error.message)}</p>`; return; }
  if (state.view !== "storage") return;
  const v = data.volume;
  const floor = data.defaults.min_free_bytes;
  // Below the floor is not a number but an event: a launch is refused and a
  // running Agent's submissions are refused with it.
  const low = !v.unreadable && floor != null && v.free_bytes < floor;
  const used = v.total_bytes ? 100 * v.used_bytes / v.total_bytes : 0;
  view.innerHTML = `
    <div class="card">
      <h2>the volume these runs are on</h2>
      ${v.unreadable
        ? `<p class="error">the volume would not answer (${esc(v.unreadable)}), so there is
             no free-space figure to act on.</p>`
        : `<div class="bar" style="height:12px"><i style="width:${used.toFixed(1)}%"></i></div>
           <dl>
             <dt>free</dt><dd class="${low ? "down" : "up"}">${esc(v.free_human)}${low
               ? ` \u2014 under the ${esc(data.defaults_human.min_free_bytes)} floor a run is
                   given by default, so a launch is refused and so are a running
                   Agent's submissions` : ""}</dd>
             <dt>used</dt><dd>${esc(v.used_human)} of ${esc(v.total_human)}</dd>
           </dl>`}
      <dl>
        <dt>runs</dt><dd>${big(data.runs.count)} here \u2014 ${big(data.runs.live)} running,
          ${big(data.runs.pinned)} pinned, ${big(data.runs.released)} already released</dd>
        <dt>store</dt><dd>${big(data.store.objects)} objects,
          ${big(data.store.staging)} staging, ${big(data.store.trash)} in trash</dd>
      </dl>
      <p class="note">What each run holds, and what releasing it would free, is the
        <b>measure volume</b> button in the header: that one reads every file under the runs
        root and takes minutes. Nothing on this card does.</p>
    </div>
    <div class="card">
      <h2>collect the store</h2>
      <p class="note">An object leaves only when no run links it and its payload has been
        complete for a day. Collecting moves it to trash; trash older than a day is then
        deleted. Nothing a run still links is touched, and a collect is refused outright
        while a run controller is alive.</p>
      ${data.can_release
        ? `<div class="row"><button id="collect-plan">what would collecting free</button></div>
           <div id="collect-out"></div>`
        : `<p class="dim">this console was opened read-only, so it cannot collect; start it
             with <code>--web-allow-release</code></p>`}
    </div>
    ${data.can_release ? `<div class="card">
      <h2>put one back</h2>
      <p class="note">The undo for a collect, and the only storage operation here that
        removes nothing: it moves one object out of trash and back into the store. It needs
        the object's digest, which the collect plan above lists. Once trash expires there
        is nothing to put back.</p>
      <div class="row">
        <input id="restore-id" class="digest" placeholder="64 hex digits" autocomplete="off"
          spellcheck="false">
        <button id="restore-go">restore</button>
      </div>
      <div id="restore-out"></div>
    </div>` : ""}`;
  const plan = document.getElementById("collect-plan");
  if (plan) plan.addEventListener("click", () => collect(false));
  const put = document.getElementById("restore-go");
  if (put) put.addEventListener("click", () => restore());
}

async function restore() {
  const out = document.getElementById("restore-out");
  const digest = document.getElementById("restore-id").value.trim();
  out.innerHTML = `<p class="dim">restoring\u2026</p>`;
  try {
    const result = await api("api/restore", { sha256: digest });
    out.innerHTML = `<p class="ok">${esc(result.sha256)} is back in the store.</p>`;
    state.storage = null;
    await drawStorage();
  } catch (error) {
    out.innerHTML = `<p class="error">${esc(error.message)}</p>`;
  }
}

async function collect(apply) {
  const out = document.getElementById("collect-out");
  out.innerHTML = `<p class="dim">${apply ? "collecting" : "planning"}\u2026</p>`;
  try {
    const result = await api("api/collect", { apply });
    const p = result.plan;
    if (apply) {
      out.innerHTML = `<p class="ok">collected ${p.to_trash.length} objects
        (${esc(bytes(p.to_trash_bytes))}) to trash, moved ${p.staging.length} staging entries
        and deleted ${p.deleted.length} expired trash entries.</p>`;
      state.storage = null;
      await drawStorage();
      return;
    }
    if (!p.to_trash.length && !p.staging.length && !p.deleted.length) {
      out.innerHTML = `<p class="note">nothing to collect: every payload is still linked by
        a run, and no trash entry has expired.</p>`;
      return;
    }
    out.innerHTML = `<p class="note">${p.to_trash.length} objects
      (<b>${esc(bytes(p.to_trash_bytes))}</b>) would move to trash, ${p.staging.length} staging
      entries with them, and ${p.deleted.length} trash entries would be deleted for good.</p>
      ${p.to_trash.length ? `<ul class="nodes">${p.to_trash.slice(0, 12).map(o => `<li>
        <code>${esc(o.object)}</code> <span class="dim">${esc(bytes(o.bytes))}</span></li>`)
        .join("")}${p.to_trash.length > 12
          ? `<li class="dim">and ${p.to_trash.length - 12} more</li>` : ""}</ul>
        <p class="note">Those are the digests a restore takes.</p>` : ""}
      <div class="row"><button class="danger" id="collect-go">collect</button></div>`;
    document.getElementById("collect-go").addEventListener("click", () => collect(true));
  } catch (error) {
    out.innerHTML = `<p class="error">${esc(error.message)}</p>`;
  }
}

function membersOf(heading) {
  const out = [];
  for (const row of visible()) {
    if (row.run && (groupOf(row.run) || "?") === heading) out.push(row.run.name);
  }
  return out;
}

function drawBulk(heading) {
  const box = document.getElementById("bulk");
  if (heading === null) { state.bulk = null; box.innerHTML = ""; return; }
  const runs = membersOf(heading);
  state.bulk = { heading, runs };
  box.innerHTML = `<fieldset><legend>reclaim a group</legend>
    <div class="row">
      <b>${esc(heading)}</b> <span class="dim">${runs.length} runs, as listed now</span>
      <select id="bulk-level">${state.storage
        ? state.storage.levels.map(l => `<option>${esc(l)}</option>`).join("")
        : `<option>compact</option><option>payload</option><option>delete</option>`}</select>
      <button id="bulk-plan">what would it free</button>
      <button id="bulk-cancel">cancel</button>
    </div>
    <div id="bulk-out"></div></fieldset>`;
  document.getElementById("bulk-cancel").addEventListener("click", () => drawBulk(null));
  document.getElementById("bulk-plan").addEventListener("click", () => releaseGroup(false));
}

async function releaseGroup(apply) {
  const out = document.getElementById("bulk-out");
  const { heading, runs } = state.bulk;
  const level = document.getElementById("bulk-level").value;
  const body = { name: heading, runs, level, apply };
  if (apply) body.confirm = document.getElementById("bulk-confirm").value;
  out.innerHTML = `<p class="dim">${apply ? "reclaiming" : "planning"}\u2026</p>`;
  try {
    const result = await api("api/release-group", body);
    const refused = result.refused.map(r =>
      `<li><b>${esc(r.run)}</b> <span class="dim">${esc(r.error)}</span></li>`).join("");
    if (apply) {
      out.innerHTML = `<p class="ok">${esc(level)} applied to ${result.released.length} runs
        of ${esc(heading)}; freed up to ${esc(result.freed_human)}.</p>`
        + (refused ? `<p class="note">refused:</p><ul>${refused}</ul>` : "");
      state.storage = null;
      await load();
      return;
    }
    out.innerHTML = `<p class="note"><b>${esc(level)}</b> on ${result.released.length} of
      ${runs.length} runs would free up to <b>${esc(result.freed_human)}</b>.${level === "delete"
        ? " At this level the run directories themselves go." : ""}</p>`
      + (refused ? `<p class="note">${result.refused.length} refused:</p><ul>${refused}</ul>` : "")
      + `<div class="row">
          <input id="bulk-confirm" size="26" placeholder="${esc(heading)}" autocomplete="off">
          <button class="danger" id="bulk-go">type the group's name, then ${esc(level)}</button>
         </div>`;
    document.getElementById("bulk-go").addEventListener("click", () => releaseGroup(true));
  } catch (error) {
    out.innerHTML = `<p class="error">${esc(error.message)}</p>`;
  }
}

// --- overview: what is running, above the list --------------------------------

// Every word on a card is the host's: /api/overview reads the run's facts and
// its already-redacted activity rows, and says how the place on the ring is
// known. The page only lays it out.
function cardHTML(card, i) {
  const t = card.tokens || {};
  const share = t.limit && t.spent != null ? Math.min(1, t.spent / t.limit) : null;
  const arrow = card.direction === "minimize" ? " ↓" : card.direction === "maximize" ? " ↑" : "";
  const where = card.ring
    ? `${esc(card.ring.block || card.ring.position)} · ${card.ring.how_known === "inferred" ? "inferred"
        : card.ring.how_known === "defined" ? "by definition" : "recorded"}`
    : "no place known";
  return `<div class="runcard" data-open="${esc(card.run)}" tabindex="0">
    <svg class="mini" data-mini="${i}" role="img" aria-label="${where}"></svg>
    <div><span class="name" title="${esc(card.run)}">${esc(card.run)}</span>
      ${lineageBadgesHTML(card.fork_lineage, card.resume_count)}
      <div class="dim">${esc(card.task)} · ${esc(card.driver)} · L${card.layers}</div></div>
    <div>${!card.summarised ? READING : card.best == null ? '<span class="dim">no score yet</span>'
      : `best <b>${esc(fmt(card.best))}</b>${arrow} <span class="dim">${card.attempts || 0} scored${
          card.pool_rescored && card.pool_size != null ? ` · pool ${esc(card.pool_size)}` : ""}</span>`}
      <span class="dim">· ${where}</span></div>
    <div><svg class="spark" data-spark="${i}"></svg>
      <span class="dim">${t.spent == null ? "tokens -" : esc(MultivacRsiUI.tokens(t.spent))
        + (t.limit ? " of " + esc(MultivacRsiUI.tokens(t.limit)) : "") + " tokens"}</span>
      ${share == null ? "" : `<div class="tok"><i style="width:${(100 * share).toFixed(1)}%"></i></div>`}</div>
    ${card.placement ? `<div class="warn">${esc(card.placement)}</div>` : ""}
    <div class="said">${card.last ? `<span class="dim">${esc(isoWhen(card.last.at))}</span> ${esc(card.last.text)}`
      : '<span class="dim">nothing read yet</span>'}</div>
  </div>`;
}

function drawOverview() {
  const box = document.getElementById("overview");
  const data = state.overview;
  // Not read yet, or never read: say which. An empty box reads as "nothing is running".
  if (!data) {
    box.innerHTML = state.overviewError
      ? `<p class="warn">overview not read: ${esc(state.overviewError)}</p>` : "";
    return;
  }
  const c = data.counts, v = data.volume || {};
  const tasks = new Map();
  for (const run of state.runs) tasks.set(run.task, (tasks.get(run.task) || 0) + 1);
  box.innerHTML = `<div class="strip">
      <span><b>${c.running}</b> running</span>
      <span><b>${c.waiting}</b> waiting on an answer</span>
      <span><b>${c.runs}</b> runs</span>
      <span><b>${c.tasks}</b> tasks</span>
      <span>${v.unreadable ? `volume unreadable (${esc(v.unreadable)})`
        : `<b>${esc(v.free_human)}</b> free of ${esc(v.total_human)}`}</span>
      ${state.overviewError ? `<span class="warn" data-stale="1">not updated: ${esc(state.overviewError)}`
        + ` \u2014 showing the last answer</span>` : ""}</div>`
    + (data.running.length ? `<div class="cards">${data.running.map(cardHTML).join("")}</div>`
       : `<p class="note">nothing is running</p>`)
    + `<div class="tasks-row">${[...tasks].sort((a, b) => String(a[0]) < String(b[0]) ? -1 : 1)
        .map(([task, n]) => `<button data-task="${esc(task)}" aria-pressed="${state.filter === task}">`
          + `${esc(task)} <span class="dim">${n}</span></button>`).join("")}</div>`;
  for (const svg of box.querySelectorAll("svg[data-mini]")) {
    const card = data.running[Number(svg.dataset.mini)];
    MultivacRsiUI.miniRing(svg, card.ring, card.ring && card.ring.lap != null ? card.ring.lap : card.lap);
  }
  for (const svg of box.querySelectorAll("svg[data-spark]")) {
    MultivacRsiUI.spark(svg, data.running[Number(svg.dataset.spark)].steps, 120, 22);
  }
}

// One overview read at a time: load() comes round every 4 s and an answer may take longer, so reads used
// to pile up behind each other. A read that fails keeps the last answer on the page and says it is stale;
// it used to empty the box, which read as "nothing is running" when the page only could not read.
async function loadOverview() {
  if (state.overviewBusy) return;
  state.overviewBusy = true;
  try {
    state.overview = await api("api/overview");
    state.overviewError = "";
  } catch (error) {
    state.overviewError = (error && error.message) || String(error);
  } finally {
    state.overviewBusy = false;
  }
  drawOverview();
}

// --- one run: the ring, the step chart and the conversation ------------------

// The conversation is /api/activity applied answer after answer (the
// Conversation component), so a call that ends changes its row where it
// stands. The ring's place is the loop's recorded one when the run has a
// configured loop, else the block of the latest tool call a rule placed,
// drawn dashed and called inferred.
const conv = { name: "", child: null, gen: 0, ui: null, detail: null, filter: null, busy: false,
               note: "", picked: null, asked: 0, mode: "semantic", newestFirst: true,
               semantic: null, semanticBusy: false, semanticLastPoll: 0, semanticLimit: 50,
               openEpisodes: new Set() };

function convPlace() {
  const loop = conv.detail && conv.detail.cycle;
  if (loop && loop.configured && loop.at) {
    const at = (loop.positions || []).find(item => item.position === loop.at);
    return at && at.block ? { block: at.block, how_known: "recorded", position: loop.at } : null;
  }
  const fromUi = conv.ui ? conv.ui.lastPlace() : null;
  if (fromUi) return fromUi;
  const eps = (conv.semantic && conv.semantic.episodes) || [];
  for (let i = eps.length - 1; i >= 0; i -= 1) {
    const ep = eps[i];
    if (ep && (ep.phase === "observe" || ep.phase === "change" || ep.phase === "experiment")) {
      const how = ep.how_known === "inferred" || ep.how_known === "defined" ? ep.how_known : "recorded";
      return { block: ep.phase, how_known: how };
    }
  }
  return null;
}

function drawConversationSide() {
  const data = conv.detail;
  if (!data) return;
  const f = data.facts, loop = data.cycle || {};
  const rounds = data.rounds || [];
  const lap = loop.at_round != null ? loop.at_round : rounds.length || null;
  const place = convPlace();
  MultivacRsiUI.ring(document.getElementById("conv-ring"), {
    ring: place, lap, filter: conv.filter,
    laps: rounds.map((item, n) => ({ n: item.round || n + 1, scored: item.score != null })),
    onBlock: block => setConversationFilter(conv.filter === block ? null : block) });
  const spent = data.budget && data.budget.tokens, limit = data.token_limit;
  document.getElementById("conv-stats").innerHTML = `
    <dt>task</dt><dd>${esc(f.task)}</dd>
    <dt>driver</dt><dd>${esc(f.driver)} · ${f.layers} layer${f.layers === 1 ? "" : "s"}</dd>
    <dt>state</dt><dd><span class="pill ${f.state}">${f.state}</span>${f.placement
      ? ` <span class="warn">${esc(f.placement)}</span>` : ""}${lineageBadgesHTML(f.fork_lineage, f.resume_count)
      ? " " + lineageBadgesHTML(f.fork_lineage, f.resume_count) : ""}</dd>
    <dt>best</dt><dd>${f.best == null ? "-" : `${esc(fmt(f.best))} ${esc(f.metric || "")} (${esc(f.direction)})`}
      · ${f.attempts || 0} scored</dd>
    <dt>tokens</dt><dd>${spent == null ? "-" : esc(big(spent))}${limit ? " of " + esc(big(limit)) : ""}</dd>
    <dt>place</dt><dd>${!place ? "no place known" : esc(place.block) + (place.how_known === "inferred"
      ? " · inferred from the kind of tool call" : place.how_known === "defined" ? " · platform operation · by definition"
      : " · recorded by the platform")}</dd>`;
  MultivacRsiUI.stepChart(document.getElementById("conv-chart"), data.chart, {
    budget: limit, selected: conv.picked,
    onPoint: point => { conv.picked = point.index; drawConversationSide(); } });
  const picked = ((data.chart && data.chart.points) || []).find(item => item.index === conv.picked);
  document.getElementById("conv-point").textContent = picked
    ? `#${picked.index} · ${MultivacRsiUI.labels([picked.score], 4)[0]}`
      + (picked.pool_rank != null && picked.pool_size != null ? ` (#${picked.pool_rank}/${picked.pool_size})` : "")
      + (picked.score_at_submit != null
        ? ` · at-submit ${MultivacRsiUI.labels([picked.score_at_submit], 4)[0]}` : "")
      + ` · ${picked.label || ""}` : "";
  document.getElementById("conv-laps").innerHTML = rounds.length
    ? rounds.map((item, n) => `<li>lap ${esc(item.round || n + 1)}${item.score != null
        ? " · " + esc(fmt(item.score)) : ""}</li>`).join("")
    : `<li class="dim">no lap recorded</li>`;
}

function setConversationFilter(block) {
  conv.filter = block || null;
  if (conv.ui) conv.ui.setFilter(conv.filter);
  const sel = document.getElementById("conv-stage");
  if (sel) sel.value = conv.filter || "";
  drawSemanticStream();
  drawConversationSide();
}

function setConversationMode(mode) {
  conv.mode = mode === "raw" ? "raw" : "semantic";
  const rawBtn = document.getElementById("conv-raw-toggle");
  if (rawBtn) rawBtn.setAttribute("aria-pressed", String(conv.mode === "raw"));
  const semWrap = document.getElementById("conv-semantic-wrap");
  const rawWrap = document.getElementById("conv-raw-wrap");
  if (semWrap) semWrap.hidden = conv.mode !== "semantic";
  if (rawWrap) rawWrap.hidden = conv.mode !== "raw";
  if (conv.mode === "semantic" && !conv.semantic) pollSemantic(false);
  if (conv.mode === "raw" && conv.gen === 0) pollConversation();
}

function fmtDur(s) {
  if (s == null || !isFinite(s)) return "";
  if (s < 60) return `${Math.round(s)}s`;
  if (s < 3600) return `${Math.round(s / 60)} min`;
  return `${(s / 3600).toFixed(1)} hr`;
}

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
function fmtDateHeading(ts) {
  if (!ts || String(ts).length < 10) return "Recent";
  const m = parseInt(String(ts).slice(5, 7), 10);
  const d = parseInt(String(ts).slice(8, 10), 10);
  return (m >= 1 && m <= 12 && !isNaN(d)) ? `${MONTHS[m - 1]} ${d}` : String(ts).slice(0, 10);
}
function fmtClock(ts) {
  return ts && String(ts).length >= 19 ? String(ts).slice(11, 19) : "—";
}
function phaseLabel(p) {
  return p ? p.charAt(0).toUpperCase() + p.slice(1) : "Observe";
}

function phaseIconSvg(ep) {
  const phase = ep.phase || "observe";
  if (ep.status === "failed") {
    return { cls: "failed", svg: `<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6"><circle cx="10" cy="10" r="7.5"/><path d="M7.5 7.5l5 5M12.5 7.5l-5 5" stroke-linecap="round"/></svg>` };
  }
  if (ep.status === "improved" || (phase === "experiment" && ep.status === "ok" && ep.failed_count === 0)) {
    return { cls: "ok", svg: `<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6"><circle cx="10" cy="10" r="7.5"/><path d="M6.8 10.2l2.1 2.1 4.4-4.6" stroke-linecap="round" stroke-linejoin="round"/></svg>` };
  }
  if (ep.status === "running") {
    return { cls: "running", svg: `<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6"><circle cx="10" cy="10" r="7.5"/><circle cx="10" cy="10" r="2.6" fill="currentColor"/></svg>` };
  }
  if (phase === "observe") {
    return { cls: "observe", svg: `<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M2.2 10s2.9-4.8 7.8-4.8S17.8 10 17.8 10s-2.9 4.8-7.8 4.8S2.2 10 2.2 10z"/><circle cx="10" cy="10" r="2.2"/></svg>` };
  }
  if (phase === "change") {
    return { cls: "change", svg: `<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M13.6 3.8l2.6 2.6-8.6 8.6-3.4.8.8-3.4 8.6-8.6z" stroke-linejoin="round"/></svg>` };
  }
  if (phase === "layer") {
    return { cls: "layer", svg: `<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M10 3.5l7 3.8-7 3.8-7-3.8 7-3.8z" stroke-linejoin="round"/><path d="M3 10.5l7 3.8 7-3.8M3 13.7l7 3.8 7-3.8" stroke-linecap="round" stroke-linejoin="round"/></svg>` };
  }
  return { cls: "experiment", svg: `<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="10" cy="10" r="7.5"/><path d="M8.5 7.2l5 2.8-5 2.8V7.2z" stroke-linejoin="round"/></svg>` };
}

function buildDetailRows(ep) {
  const rows = [];
  const steps = ep.raw_steps || [];
  // Pair semantic highlights with grouped command/target refs where available
  const hl = ep.highlights || [];
  const refs = [];
  const grouped = new Map();
  for (const s of steps) {
    const op = s.name || s.kind || "step";
    let key = op;
    if (s.kind === "gate") key = `gate/${op}`;
    else if (s.target) {
      const m = String(s.target).match(/([A-Za-z0-9_.-]+\.(?:py|sh|json|yaml|yml|md|toml))/);
      key = m ? m[1] : String(s.target).slice(0, 32);
    }
    grouped.set(key, (grouped.get(key) || 0) + 1);
  }
  for (const [k, count] of grouped.entries()) {
    refs.push(count > 1 ? `${k} · ${count} calls` : k);
  }
  if (hl.length) {
    hl.forEach((h, i) => rows.push({ desc: h, ref: refs[i] || "" }));
  } else if (refs.length) {
    for (const [k, count] of grouped.entries()) {
      rows.push({ desc: count > 1 ? `Executed ${count} operations` : `Executed operation`, ref: k });
      if (rows.length >= 4) break;
    }
  }
  return rows;
}

function drawSemanticStream() {
  const countEl = document.getElementById("act-count");
  const body = document.getElementById("conv-semantic");
  const foot = document.getElementById("act-foot");
  const orderBtn = document.getElementById("sem-order");
  if (!body || !foot) return;
  if (orderBtn) orderBtn.textContent = conv.newestFirst ? "⇅ Newest first" : "⇅ Oldest first";

  const data = conv.semantic;
  if (!data || data.pending) {
    if (countEl) countEl.textContent = "loading…";
    body.innerHTML = `<p class="note" style="padding:18px 0">Loading cached activity episodes…</p>`;
    foot.innerHTML = `<span>Reading run archive…</span><span class="act-foot-model"></span>`;
    return;
  }
  if (data.error) {
    if (countEl) countEl.textContent = "";
    body.innerHTML = `<p class="error" style="padding:14px 0">${esc(data.error)}</p>`;
    foot.innerHTML = "";
    return;
  }

  const llm = data.llm || {};
  const allEps = data.episodes || [];
  const totalEps = data.total_episodes != null ? data.total_episodes : allEps.length;
  const shown = allEps.filter(ep => !conv.filter || ep.phase === conv.filter);
  const ordered = conv.newestFirst ? shown.slice().reverse() : shown.slice();

  if (countEl) countEl.textContent = `${totalEps} episode${totalEps === 1 ? "" : "s"}`;

  if (!ordered.length) {
    body.innerHTML = `<p class="note" style="padding:18px 0">No episodes match this stage.</p>`;
  } else {
    // Group episodes by calendar day (Dec 15, Dec 14, ...)
    const groups = [];
    for (const ep of ordered) {
      const day = fmtDateHeading(ep.started_at);
      if (!groups.length || groups[groups.length - 1].day !== day) {
        groups.push({ day, items: [] });
      }
      groups[groups.length - 1].items.push(ep);
    }

    const chevSvg = `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M6 3.5l4.5 4.5L6 12.5"/></svg>`;
    const totalMeta = `${big(data.total_raw_rows || 0)} events`
      + (data.folded_polls ? ` · ${big(data.folded_polls)} polls folded` : "");

    body.innerHTML = groups.map((group, gIdx) => {
      const dayEvents = group.items.reduce((acc, e) => acc + (e.event_count || 0) + (e.folded_polls || 0), 0);
      const dayPolls = group.items.reduce((acc, e) => acc + (e.folded_polls || 0), 0);
      const rightMeta = gIdx === 0 && !conv.filter && !data.truncated
        ? totalMeta
        : `${big(dayEvents)} events${dayPolls ? ` · ${big(dayPolls)} polls folded` : ""}`;

      const rowsHtml = group.items.map((ep, idx) => {
        const isLast = idx === group.items.length - 1;
        const isOpen = conv.openEpisodes.has(ep.episode_id);
        const icon = phaseIconSvg(ep);
        const subParts = [
          phaseLabel(ep.phase),
          `${ep.event_count || 0} step${ep.event_count === 1 ? "" : "s"}`,
          ep.folded_polls ? `${ep.folded_polls} polls folded` : (ep.failed_count != null ? `${ep.failed_count} failed` : ""),
        ].filter(Boolean).join(" · ");

        let rightLabel = "";
        if (ep.score) {
          const sc = ep.score;
          rightLabel = `<span class="${sc.improved ? "act-status-ok" : ""}">#${esc(sc.index)} · ${esc(fmt(sc.score))}${sc.improved ? " ↑" : ""}</span>`;
        } else if (ep.status === "running") {
          rightLabel = `<span class="act-status-live">Running</span>`;
        } else if (ep.status === "failed") {
          rightLabel = `<span class="act-status-bad">Failed</span>`;
        } else if (ep.duration_s && ep.duration_s >= 60) {
          rightLabel = `<span>${esc(fmtDur(ep.duration_s))}</span>`;
        } else if (ep.phase === "experiment" && ep.failed_count === 0) {
          rightLabel = `<span class="act-status-ok">Succeeded</span>`;
        } else if (ep.duration_s != null && ep.duration_s > 0) {
          rightLabel = `<span>${esc(fmtDur(ep.duration_s))}</span>`;
        }

        let detailHtml = "";
        if (isOpen) {
          const detailRows = buildDetailRows(ep);
          const steps = ep.raw_steps || [];
          const summaryHtml = ep.summary
            ? `<div class="act-detail-summary">${esc(ep.summary)}</div>` : "";
          const subRowsHtml = detailRows.length
            ? `<ul class="act-subrows">${detailRows.map(r =>
                `<li><span class="sr-desc">${esc(r.desc)}</span>${r.ref ? `<span class="sr-ref">${esc(r.ref)}</span>` : ""}</li>`
              ).join("")}</ul>` : "";
          const rawHtml = steps.length
            ? `<details class="act-raw-toggle"><summary>Show ${steps.length} raw step${steps.length === 1 ? "" : "s"}</summary>`
              + `<ul class="sem-raw-list">${steps.map(s =>
                `<li><span class="r-time">${esc(s.ts ? String(s.ts).slice(11, 19) : "")}</span>`
                + `<span class="r-op">${esc(s.name || s.kind || "step")}</span>`
                + (s.status === "failed" ? `<span class="r-bad">[failed] </span>` : "")
                + `${esc(s.target || s.snippet || "")}</li>`
              ).join("")}</ul></details>` : "";
          detailHtml = `<div class="act-detail">${summaryHtml}${subRowsHtml}${rawHtml}</div>`;
        }

        return `<article class="act-item${isLast ? " last-in-group" : ""}" data-ep="${esc(ep.episode_id)}" data-open="${isOpen}">
          <div class="act-time">
            <span class="act-clock">${esc(fmtClock(ep.started_at))}</span>
            <span class="act-idx">#${esc(ep.index)}</span>
          </div>
          <div class="act-axis">
            <span class="act-icon ${esc(icon.cls)}">${icon.svg}</span>
            <span class="act-spine"></span>
          </div>
          <div class="act-content">
            <button class="act-trigger" data-toggle-ep="${esc(ep.episode_id)}" aria-expanded="${isOpen}">
              <div class="act-main">
                <h4 class="act-title">${esc(ep.title || "Episode")}</h4>
                <div class="act-sub">${esc(subParts)}</div>
              </div>
              <div class="act-right">${rightLabel}<span class="act-chev">${chevSvg}</span></div>
            </button>
            ${detailHtml}
          </div>
        </article>`;
      }).join("");

      return `<div class="act-date-row">
        <span class="act-date-label">${esc(group.day)}</span>
        <span class="act-date-line"></span>
        <span class="act-date-meta">${esc(rightMeta)}</span>
      </div>${rowsHtml}`;
    }).join("");
  }

  // Footer range + model name (exact reference layout)
  const indices = ordered.map(e => e.index).filter(n => n != null);
  const rangeText = indices.length
    ? `Episodes ${Math.min(...indices)}\u2013${Math.max(...indices)}` + (data.truncated ? ` of ${totalEps}` : "")
    : `0 episodes`;
  const moreBtnHtml = data.truncated
    ? ` · <button class="subtle" id="sem-more">Show all ${esc(totalEps)}</button>` : "";
  const modelRight = [
    llm.pending ? `indexing ${llm.pending}…` : "",
    llm.model || "",
  ].filter(Boolean).join(" · ");
  foot.innerHTML = `<span>${esc(rangeText)}${moreBtnHtml}</span><span class="act-foot-model">${esc(modelRight)}</span>`;

  const moreBtn = document.getElementById("sem-more");
  if (moreBtn) moreBtn.addEventListener("click", () => { conv.semanticLimit = 0; pollSemantic(false); });
}

async function pollSemantic(forceRefresh) {
  if (state.view !== "run" || !conv.name || conv.child === null || conv.semanticBusy || document.hidden) return;
  conv.semanticBusy = true;
  const asked = conv.asked;
  try {
    const qs = [];
    if (conv.child) qs.push("child=" + encodeURIComponent(conv.child));
    if (conv.semanticLimit != null) qs.push("limit=" + encodeURIComponent(conv.semanticLimit));
    if (forceRefresh) qs.push("refresh=1");
    const data = await api(`api/semantic/${encodeURIComponent(conv.name)}` + (qs.length ? "?" + qs.join("&") : ""));
    if (asked !== conv.asked) return;
    conv.semantic = data;
    conv.semanticLastPoll = Date.now();
    drawSemanticStream();
    drawConversationSide();
    if (data && data.pending) {
      setTimeout(() => { if (asked === conv.asked) pollSemantic(false); }, 700);
    }
  } catch (error) {
    if (asked === conv.asked) {
      conv.semantic = { error: error.message };
      drawSemanticStream();
    }
  } finally {
    if (asked === conv.asked) conv.semanticBusy = false;
  }
}

function drawChildChoice() {
  const select = document.getElementById("conv-child");
  const children = (conv.detail && conv.detail.children) || [];
  select.innerHTML = `<option value="">this run</option>` + children.map(child =>
    `<option value="${esc(child.id)}">${esc(child.id)}</option>`).join("");
  select.value = conv.child || "";
  select.parentElement.hidden = !children.length;
}

function startReading(child) {
  conv.child = child;
  conv.gen = 0;
  conv.busy = false;
  conv.semantic = null;
  conv.semanticBusy = false;
  conv.semanticLastPoll = 0;
  conv.semanticLimit = 50;
  conv.openEpisodes = new Set();
  conv.asked += 1;
  const stream = document.getElementById("conv-stream");
  stream.innerHTML = "";
  conv.ui = new MultivacRsiUI.Conversation(stream);
  conv.ui.setFilter(conv.filter);
  drawSemanticStream();
  // Lazy raw DOM: only fetch /api/activity when in Raw log mode so opening a run stays instant!
  if (conv.mode === "raw") pollConversation();
  else pollSemantic(false);
}

async function refreshConversationDetail() {
  const name = conv.name;
  try {
    const data = await api("api/run/" + encodeURIComponent(name));
    if (conv.name !== name) return;
    conv.detail = data;
    if (conv.child === null) {
      // A layered run does its work in a child, so the deepest one is read first.
      const deepest = (data.children || []).reduce((a, b) => !a || b.depth > a.depth ? b : a, null);
      drawChildChoice();
      startReading(deepest ? deepest.id : "");
      drawChildChoice();
    }
    drawConversationSide();
  } catch (error) {
    document.getElementById("conv-note").innerHTML = `<span class="error">${esc(error.message)}</span>`;
  }
}

async function pollConversation() {
  if (state.view !== "run" || !conv.name || conv.child === null || conv.busy || document.hidden) return;
  conv.busy = true;
  const asked = conv.asked;
  try {
    const answer = await api(`api/activity/${encodeURIComponent(conv.name)}?since=${conv.gen}`
      + (conv.child ? `&child=${encodeURIComponent(conv.child)}` : ""));
    if (asked !== conv.asked) return;
    conv.ui.apply(answer);
    conv.gen = conv.ui.gen;
    const kinds = (answer.summary && answer.summary.kinds) || {};
    const rows = Object.values(kinds).reduce((a, b) => a + b, 0);
    // A session whose live view stopped (activity.live_stopped_text): its rows wait for the archive.
    const stopped = [...new Set(((answer.summary && answer.summary.traces) || [])
      .map(trace => trace && trace.live_stopped).filter(Boolean))].sort();
    // A turn that did not finish, in the host's words (activity.turns_text): "1 turn cut at the session time limit".
    const ended = ((answer.summary && answer.summary.session_ends) || [])
      .map(entry => entry && entry.said).filter(Boolean);
    document.getElementById("conv-note").innerHTML = answer.error
      ? `<span class="error">${esc(answer.error)}</span>`
      : answer.pending ? "reading this run…"
      : `${rows} rows · read ${esc(isoWhen(answer.read_at))}. A dashed edge is a place inferred from the
         kind of tool call; a solid one was recorded by the platform.`
        + (stopped.length ? ` <span class="warn">live stream stopped (${esc(stopped.join(", "))})</span>` : "")
        + (ended.length ? ` <span class="warn" data-turns="1">${esc(ended.join("; "))}</span>` : "");
    drawConversationSide();
    if (conv.mode === "semantic") {
      const pending = conv.semantic && (conv.semantic.pending || (conv.semantic.llm && conv.semantic.llm.pending > 0));
      const age = Date.now() - (conv.semanticLastPoll || 0);
      if (!conv.semantic || (pending && age > 3500) || age > 12000) pollSemantic(false);
    }
  } catch (error) {
    if (asked === conv.asked) {
      document.getElementById("conv-note").innerHTML = `<span class="error">${esc(error.message)}</span>`;
    }
  } finally {
    if (asked === conv.asked) conv.busy = false;
  }
}

function openConversation(name) {
  if (conv.ui) conv.ui.stop();
  Object.assign(conv, { name, child: null, gen: 0, ui: null, detail: null, filter: null, picked: null,
                        mode: "semantic", semantic: null, semanticBusy: false, semanticLastPoll: 0,
                        semanticLimit: 50, openEpisodes: new Set() });
  conv.asked += 1;
  showView("run");
  const view = document.getElementById("view-run");
  view.innerHTML = `<div class="conv-topbar"><button class="link" id="conv-back">← all runs</button>
      <span class="name" id="conv-name"></span><span class="grow"></span>
      <label class="dim" hidden>layer <select id="conv-child"></select></label>
      <button id="conv-replay">replay</button></div>
    <div class="conv">
      <div class="conv-side">
        <svg id="conv-ring" role="img" aria-label="where the run is in its loop"></svg>
        <dl id="conv-stats"></dl>
        <h3>score against tokens</h3>
        <div class="chart-plate">
          <svg id="conv-chart" role="img" aria-label="score against tokens"></svg>
        </div>
        <p class="note" id="conv-point"></p>
        <h3>laps</h3>
        <ol class="laps" id="conv-laps"></ol>
      </div>
      <div class="act-panel">
        <div class="act-head">
          <div class="act-head-left">
            <h2>Activity</h2>
            <span class="act-count" id="act-count"></span>
          </div>
          <div class="act-head-right">
            <select class="act-select" id="conv-stage" aria-label="Filter by stage">
              <option value="">All stages</option>
              <option value="observe">Observe</option>
              <option value="change">Change</option>
              <option value="experiment">Experiment</option>
              <option value="layer">Layer</option>
            </select>
            <button class="act-btn" id="sem-order">⇅ Newest first</button>
            <button class="act-btn" id="conv-raw-toggle" aria-pressed="false">Raw log</button>
          </div>
        </div>
        <div id="conv-semantic-wrap">
          <div class="act-body" id="conv-semantic"></div>
          <div class="act-foot" id="act-foot"></div>
        </div>
        <div id="conv-raw-wrap" hidden style="padding:12px 20px">
          <p class="note" id="conv-note">reading this run…</p>
          <div class="stream" id="conv-stream"></div>
        </div>
      </div>
    </div>`;
  document.getElementById("conv-name").textContent = name;
  document.getElementById("conv-back").addEventListener("click", () => { if (conv.ui) conv.ui.stop(); showView("runs"); });
  document.getElementById("conv-stage").addEventListener("change", event => setConversationFilter(event.target.value));
  document.getElementById("sem-order").addEventListener("click", () => {
    conv.newestFirst = !conv.newestFirst;
    drawSemanticStream();
  });
  document.getElementById("conv-raw-toggle").addEventListener("click", () => {
    setConversationMode(conv.mode === "raw" ? "semantic" : "raw");
  });
  document.getElementById("conv-semantic").addEventListener("click", event => {
    const btn = event.target.closest("button[data-toggle-ep]");
    if (!btn) return;
    const id = btn.dataset.toggleEp;
    if (conv.openEpisodes.has(id)) conv.openEpisodes.delete(id);
    else conv.openEpisodes.add(id);
    drawSemanticStream();
  });
  document.getElementById("conv-child").addEventListener("change", event => startReading(event.target.value));
  document.getElementById("conv-replay").addEventListener("click", () => {
    if (!conv.ui) return;
    setConversationMode("raw");
    conv.ui.replay((row, place) => {
      if (!conv.detail) return;
      MultivacRsiUI.ring(document.getElementById("conv-ring"), {
        ring: place.block ? { block: place.block, how_known: place.how_known === "inferred" || place.how_known === "defined"
                                                         ? place.how_known : "recorded" }
          : null, lap: (row.where || {}).round, filter: conv.filter });
    }, 250);
  });
  refreshConversationDetail();
}

// --- views ------------------------------------------------------------------

function drawDesk() {
  // A run that has stopped to ask something is the most urgent thing on this
  // host, so it is drawn above the listing rather than inside one run's panel:
  // whoever answers is looking at the host, which is why /api/desk collects
  // every open request across the runs.
  const box = document.getElementById("desk");
  const rows = state.desk.open;
  if (!rows.length) { box.innerHTML = ""; return; }
  const answerable = state.desk.canAnswer;
  box.innerHTML = `<fieldset><legend>waiting on an answer`
    + ` (${rows.length})</legend>`
    + (answerable ? "" : `<p class="dim">read-only: this console was opened without`
       + ` desk rights, so an answer has to come from the terminal console or`
       + ` <code>python -m multivac_rsi.human_step report</code></p>`)
    + rows.map((row, index) => {
        const label = [row.run, row.step].filter(Boolean).map(esc).join(" &middot; ");
        const asked = esc(row.request == null ? "" : (typeof row.request === "string"
          ? row.request : JSON.stringify(row.request)));
        const form = answerable
          ? `<input id="desk-value-${index}" placeholder="the value"${
               state.desk.busy ? " disabled" : ""}>`
            + `<input id="desk-note-${index}" placeholder="note (optional)"${
               state.desk.busy ? " disabled" : ""}>`
            + `<button data-desk-answer="${index}"${state.desk.busy ? " disabled" : ""}>answer</button>`
            + `<button data-desk-decline="${index}"${state.desk.busy ? " disabled" : ""}>decline</button>`
          : "";
        return `<div class="desk-row"><div><strong>${label}</strong>`
          + `<div class="dim">${asked}</div></div><div>${form}</div></div>`;
      }).join("")
    + (state.desk.busy ? `<p class="dim">${esc(state.desk.busy)}</p>` : "")
    + `</fieldset>`;
}

async function answerDesk(index, declined) {
  const row = state.desk.open[index];
  if (!row) return;
  const value = declined ? null : document.getElementById("desk-value-" + index).value;
  const note = document.getElementById("desk-note-" + index).value;
  if (!declined && !String(value).trim()) {
    state.desk.busy = "an answer needs a value; use decline to refuse the request";
    drawDesk();
    return;
  }
  state.desk.busy = declined ? "declining..." : "answering...";
  drawDesk();
  try {
    await api("api/desk", { run: row.run, step: row.step, value: value,
                            declined: declined, note: note, by: "web console" });
    state.desk.busy = "";
    await loadDesk();
  } catch (error) {
    state.desk.busy = error.message;
    drawDesk();
  }
}

async function loadDesk() {
  try {
    const data = await api("api/desk");
    state.desk.open = data.open || [];
    state.desk.canAnswer = !!data.can_answer;
  } catch (error) {
    state.desk.open = [];
  }
  drawDesk();
}

function showView(name) {
  state.view = name;
  for (const button of document.querySelectorAll("nav button")) {
    button.setAttribute("aria-current", String(button.dataset.view === name));
  }
  document.getElementById("view-runs").hidden = name !== "runs";
  document.getElementById("view-tasks").hidden = name !== "tasks";
  document.getElementById("view-compare").hidden = name !== "compare";
  document.getElementById("view-storage").hidden = name !== "storage";
  document.getElementById("view-run").hidden = name !== "run";
  if (name === "run") drawDetail(null);
  if (name === "tasks") {
    drawTasks();
    if (!state.tasks) loadTasks();
  }
  if (name === "compare") drawCompare();
  if (name === "storage") drawStorage();
}

// The roll-up is read by a worker; until it has one, the answer says so and
// the page asks again rather than waiting on a request that reads every run.
async function loadTasks() {
  try {
    const data = await api("api/tasks");
    if (!data.ready) {
      if (data.error) throw new Error(data.error);
      if (state.view === "tasks") setTimeout(loadTasks, 1500);
      return;
    }
    state.tasks = data.tasks;
    drawTasks();
  } catch (error) {
    document.getElementById("view-tasks").innerHTML = `<p class="error">${esc(error.message)}</p>`;
  }
}

function measureHeader() {
  const header = document.querySelector("header");
  document.documentElement.style.setProperty("--head", header.offsetHeight + "px");
}

async function load() {
  if (state.busy) return;
  state.busy = true;
  // Beside the listing, not after it: coming back to the tab waited for the whole listing first.
  loadOverview();
  try {
    const data = await api("api/runs");
    state.lastListing = data;
    state.zone = data.zone || state.zone;
    state.runs = data.runs;
    state.sizes = data.sizes.on;
    state.canLaunch = !!data.can_launch;
    state.canRelease = !!data.can_release;
    document.getElementById("sizes").setAttribute("aria-pressed", String(state.sizes));
    drawHead();
    drawRows();
    drawSummary(data);
    loadDesk();
    // The task buttons under the cards count the listing's runs.
    drawOverview();
  } catch (error) {
    document.getElementById("summary").innerHTML = `<span class="error">${esc(error.message)}</span>`;
  } finally {
    state.busy = false;
  }
}

document.getElementById("rows").addEventListener("click", event => {
  const group = event.target.closest("button[data-group]");
  if (group) {
    drawBulk(group.dataset.group);
    event.stopPropagation();
    return;
  }
  const box = event.target.closest("input[data-pick]");
  if (box) {
    pick(box.dataset.pick, box.checked);
    event.stopPropagation();
    return;
  }
  const row = event.target.closest("tr[data-run]");
  if (!row) return;
  if (state.selected === row.dataset.run) {
    state.selected = null;
    drawDetail(null);
    drawRows();
  } else {
    openRun(row.dataset.run);
  }
});
document.getElementById("overview").addEventListener("click", event => {
  const task = event.target.closest("button[data-task]");
  if (task) {
    state.filter = state.filter === task.dataset.task ? "" : task.dataset.task;
    document.getElementById("filter").value = state.filter;
    drawRows();
    drawOverview();
    return;
  }
  const card = event.target.closest("[data-open]");
  if (card) openConversation(card.dataset.open);
});
document.getElementById("overview").addEventListener("keydown", event => {
  const card = event.target.closest("[data-open]");
  if (card && event.key === "Enter") openConversation(card.dataset.open);
});
document.getElementById("desk").addEventListener("click", event => {
  const answer = event.target.closest("button[data-desk-answer]");
  if (answer) { answerDesk(Number(answer.dataset.deskAnswer), false); return; }
  const decline = event.target.closest("button[data-desk-decline]");
  if (decline) { answerDesk(Number(decline.dataset.deskDecline), true); }
});
document.getElementById("head").addEventListener("click", event => {
  const key = event.target.dataset.key;
  if (!key || key === "pick") return;
  state.desc = state.sort === key ? !state.desc : true;
  state.sort = key;
  drawHead();
  drawRows();
});
document.getElementById("filter").addEventListener("input", event => {
  state.filter = event.target.value;
  drawRows();
});
document.getElementById("group").addEventListener("change", event => {
  state.group = event.target.value;
  drawRows();
});
document.getElementById("reload").addEventListener("click", () => {
  state.tasks = null; state.comparison = null;
  load();
  if (state.view !== "runs") showView(state.view);
});
document.getElementById("new-run").addEventListener("click", () => {
  showView("runs");
  drawLauncher(true);
});
document.getElementById("sizes").addEventListener("click", async () => {
  await api("api/sizes", { on: !state.sizes });
  await load();
});
for (const button of document.querySelectorAll("nav button")) {
  button.addEventListener("click", () => showView(button.dataset.view));
}
document.addEventListener("keydown", event => {
  if (event.target.tagName === "INPUT" || event.target.tagName === "SELECT") return;
  if (event.key === "Escape") { state.selected = null; drawDetail(null); drawRows(); }
  if (event.key === "/") { event.preventDefault(); document.getElementById("filter").focus(); }
  if (event.key === "r") load();
  if (event.key === "1") showView("runs");
  if (event.key === "2") showView("tasks");
  if (event.key === "3") showView("compare");
  if (event.key === "4") showView("storage");
});

document.getElementById("logo").appendChild(MultivacRsiUI.logo(22));
measureHeader();
addEventListener("resize", measureHeader);
load();
// Something the reader is in the middle of. The refresh redraws the list and
// the run panel, and a redraw took a typed stop confirmation away about 3.6 s
// after it opened: an open confirmation, a focused field, or a field with text
// in it holds the refresh until it is finished or cancelled.
function holding() {
  if (state.acting > 0) return true;
  if (document.querySelector("#plan input, #plan textarea")) return true;
  const active = document.activeElement;
  if (active && active.matches && active.matches("input, textarea, select")
      && active.closest("#detail, #launcher, #desk")) return true;
  for (const field of document.querySelectorAll(
      "#detail input[type=text], #detail input:not([type]), #detail textarea,"
      + " #launcher input:not([type=checkbox]), #launcher textarea, #desk input, #desk textarea")) {
    if (field.value) return true;
  }
  return false;
}

setInterval(() => {
  if (document.hidden || state.view !== "runs" || holding()) return;
  load();
  if (state.selected) openRun(state.selected);
}, 4000);
// A hidden tab is not refreshed; coming back to it refreshes at once (under the same holds) rather than
// showing, for up to one interval, the page as it was when it was left.
document.addEventListener("visibilitychange", () => {
  if (document.hidden || state.view !== "runs" || holding()) return;
  load();
  if (state.selected) openRun(state.selected);
});
setInterval(() => {
  if (state.view !== "run" || !conv.name || document.hidden) return;
  if (conv.mode === "raw") { pollConversation(); return; }
  const pending = conv.semantic && (conv.semantic.pending || (conv.semantic.llm && conv.semantic.llm.pending > 0));
  const age = Date.now() - (conv.semanticLastPoll || 0);
  if (!conv.semantic || (pending && age > 3500) || age > 12000) pollSemantic(false);
}, 3000);
setInterval(() => {
  if (!document.hidden && state.view === "run" && conv.name) refreshConversationDetail();
}, 15000);
</script>
</body>
</html>
"""

# The ring, the conversation and the step chart (monitoring/static/ring_components.js), written into the
# page: the page's policy runs only scripts that are in it, and the same file is what another page -- the
# project homepage, a saved replay -- loads on its own.
RING_COMPONENTS = (Path(__file__).parent / "monitoring" / "static" / "ring_components.js").read_text(encoding="utf-8")
PAGE = PAGE.replace("/*@RING_COMPONENTS@*/", RING_COMPONENTS, 1)

__all__ = ["Catalog", "Service", "describe", "journal", "serve", "storage_report"]
