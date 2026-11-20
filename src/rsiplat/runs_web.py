"""The run console as a page, for when a terminal is not where you are.

The same facts, the same chart and the same storage guards as ``python -m
rsiplat.runs``: this answers them over HTTP and draws them in a browser instead
of in curses.  Both read through :mod:`rsiplat.run_facts`, so a run has one
description and not two, and releasing one goes through :mod:`rsiplat.storage`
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

import hmac
import ipaddress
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

from rsiplat import storage
from rsiplat.run_compare import compare, rollup
from rsiplat.run_facts import (ZONE, AttemptSummaries, budget, chart, clock, counts, cycle,
                               human, leases, list_facts, live_runs, highlights, narrative,
                               read_facts, receipts, spend, split_reuse, stream_lines, structure)

#: A run directory name, as the only thing a request may name.  Anything else
#: cannot reach the filesystem: no request builds a path from request text.
RUN_NAME = re.compile(r"[A-Za-z0-9._-]{1,128}")
#: A store object's identity. ``storage.restore`` globs the trash with whatever
#: it is handed, so the digest is checked here against the store's own rule --
#: the one ``artifacts.ObjectStore.lookup`` enforces, 64 lowercase hex digits --
#: before any of it reaches the filesystem.
OBJECT_ID = re.compile(r"[0-9a-f]{64}")
#: How stale a listing may be before a request pays for a fresh one.
MIN_REFRESH_S = 1.5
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


def describe(facts, live: set) -> dict:
    """One run as the page lists it: descriptive fields only, no payload read.

    ``best``, ``first`` and ``delta`` are the step chart's (see
    ``run_facts.attempt_summary``), so the list and the detail page count the
    same attempts and name the same best; ``delta`` is the gain in the declared
    direction, so a positive one is an improvement for a minimised metric too.
    Until the chart has been read they are absent rather than guessed.
    """
    summary = facts.attempts or {}
    best = summary.get("best")
    first = summary.get("first")
    return {
        "name": facts.name,
        "task": facts.task,
        "harness": facts.harness,
        "model": facts.model,
        "driver": f"{facts.harness} / {facts.model}",
        "layers": facts.layers,
        "state": "running" if facts.path.resolve() in live else facts.state,
        "stop": facts.stop,
        "started": facts.started,
        "ended": facts.ended,
        "hours": facts.hours,
        "idle_s": facts.idle_s,
        "scores": list(facts.scores),
        "rounds": len(facts.rounds),
        "attempts": summary.get("attempts"),
        "summarised": facts.attempts is not None,
        "direction": summary.get("direction"),
        "metric": summary.get("metric"),
        "best": best,
        "first": first,
        "delta": summary.get("gain"),
        "verdict": dict(facts.verdict),
        "children": facts.children,
        "activations": len(facts.activations),
        "pinned": facts.pinned,
        "released": facts.released,
        "total_bytes": facts.total_bytes,
        "reclaim_bytes": facts.reclaim_bytes,
        "total_human": human(facts.total_bytes),
        "reclaim_human": human(facts.reclaim_bytes),
    }



def storage_report(runs_root: Path, store: Path) -> dict:
    """What the volume holds, read without walking it.

    Deliberately not :func:`rsiplat.storage.status`, which attributes every byte
    to a run and therefore reads every file under the runs root -- minutes on a
    site's volume, and that is what "measure volume" is for. The one number an
    operator reclaims against is the volume's free space, and it must not be
    behind a walk: everything here is one ``statvfs`` and three directory
    listings.

    ``defaults`` is :data:`rsiplat.storage.STORAGE_DEFAULTS`, the limits a run's
    :class:`~rsiplat.storage.StorageGuard` is given unless its own configuration
    overrides them. It is reported because free space below that floor is not a
    number but an event: a launch is refused and a running Agent's submissions
    are refused with it, and an operator reading this page is the person who
    then frees space.
    """
    runs_root, store = Path(runs_root), Path(store)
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
    from rsiplat.run_nodes import list_nodes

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
    and each row reduced to the fields :func:`rsiplat.run_facts.highlights`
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


class Catalog:
    """The listing the page reads, refreshed on demand and shared by its requests.

    Its own snapshot rather than a terminal console's, so the page serves
    whether or not one is open, and so an HTTP thread never reads half of what
    the drawing thread is changing.
    """

    #: Set by the service that owns this catalog; the page shows what it may do.
    can_launch = False
    #: Likewise for reclaiming: the listing draws group headings, and whether a
    #: heading may be reclaimed as one is a fact the listing has to carry.
    can_release = False

    def __init__(self, runs_root: Path, store: Path, *, quiet_s: float = 3600.0,
                 cache: Path | None = None, sizes: bool = False):
        from rsiplat.runs import SizeScan, load_sizes

        self._scan_class = SizeScan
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
        self.remembered = load_sizes(cache) if (cache and sizes) else {}
        self.show_sizes = False
        self._site = None
        if sizes:
            self.measure(True)
        else:
            self.refresh(force=True)

    def refresh(self, *, force: bool = False) -> None:
        with self.lock:
            if not force and time.time() - self.at < MIN_REFRESH_S:
                return
            self.facts = list_facts(self.runs_root)
            self.live = live_runs()
            self.at = time.time()
            for item in self.facts:
                item.total_bytes = (self.remembered.get("total") or {}).get(item.name)
                item.reclaim_bytes = (self.remembered.get("reclaim") or {}).get(item.name)
            if self.scan is not None:
                self.scan.apply_to(self.facts)
            self.summaries.apply_to(self.facts)

    def measure(self, on: bool) -> None:
        """Start or stop the volume scan, which is the only thing here that reads the disk."""
        with self.lock:
            self.show_sizes = bool(on)
            if not on:
                if self.scan is not None and not self.scan.finished:
                    self.scan.stopped.set()
                self.scan = None
                self.remembered = {}
                self.refresh(force=True)
                return
            self.remembered = self._load_sizes(self.cache) if self.cache else {}
            if self.scan is None or self.scan.finished:
                self.scan = self._scan_class(self.runs_root, self.store, cache=self.cache)
                self.scan.start()
            self.refresh(force=True)

    def site(self):
        """The site profile a launch acts on, loaded once and kept.

        A console that cannot find one still lists and reclaims runs; it just
        cannot start them, which is what it then says.
        """
        if self._site is None:
            from rsiplat.run_control import site_profile
            self._site = site_profile()
        return self._site

    def listing(self) -> dict:
        self.refresh()
        with self.lock:
            # What the summary worker has finished since the last refresh.
            self.summaries.apply_to(self.facts)
            return {
                "runs": [describe(item, self.live) for item in self.facts],
                "zone": ZONE,
                "roots": {"runs": str(self.runs_root), "store": str(self.store)},
                "sizes": {"on": self.show_sizes,
                          "progress": self.scan.progress() if self.scan else "",
                          "store": self.scan.summary() if self.scan else {}},
                "quiet_s": self.quiet_s,
                "can_launch": self.can_launch,
                "can_release": self.can_release,
            }

    def find(self, name: str):
        """The run a request named, or ``None``; the name never builds a path by itself."""
        self.refresh()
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
        self.server = Quiet((host, port), _handler(self))
        self.host, self.port = self.server.server_address[:2]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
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


def _handler(service: Service):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "rsiplat-runs"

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
                self.catalog.refresh()
                with self.catalog.lock:
                    found = list(self.catalog.facts)
                self._json(200, {
                    **storage_report(self.catalog.runs_root, self.catalog.store),
                    "runs": {"count": len(found),
                             "live": sum(1 for item in found
                                         if item.path.resolve() in self.catalog.live),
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
                self.catalog.refresh()
                with self.catalog.lock:
                    found = list(self.catalog.facts)
                self._json(200, {"open": _desk_rows(found),
                                 "can_answer": service.allow_desk})
                return
            if route == "/api/tasks":
                self.catalog.refresh()
                self._json(200, {"tasks": rollup(self.catalog.facts)})
                return
            if route == "/api/launch/options":
                if not service.allow_launch:
                    self._json(403, {"error": "this console was opened without launch rights"})
                    return
                from rsiplat.run_control import examples, fragments
                # A recorded node is what makes "start from where that run got
                # to" possible, and only the run directory knows which of its
                # nodes were sealed. The page cannot offer --from-node unless it
                # is told, which is why the browser could not start a run the
                # launch script has always been able to start.
                self.catalog.refresh()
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
                    from rsiplat.child_runs import child_run_path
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
            if route.startswith("/api/run/"):
                name = unquote(route[len("/api/run/"):])
                facts = self.catalog.find(name) if RUN_NAME.fullmatch(name) else None
                if facts is None:
                    self._json(404, {"error": "no such run"})
                    return
                control = {"recorded": False, "alive": False}
                inputs = None
                try:
                    _site_path, site = self.catalog.site()
                    from rsiplat.run_control import controller, launch_inputs
                    control, inputs = controller(site, name), launch_inputs(site, name)
                except Exception:  # noqa: BLE001 - a console without a site still lists runs
                    pass
                # The detail draws the chart anyway, so its summary is read
                # here rather than waited for: the header and the list then
                # agree from the first time the panel opens.
                from rsiplat.run_facts import attempt_summary
                facts.attempts = attempt_summary(facts.path)
                self._json(200, {
                    "zone": ZONE,
                    "facts": describe(facts, self.catalog.live),
                    # A layered run's work is in its children, and the ids here
                    # are what /api/journal/<run>?child=<id> takes.
                    "children": _child_rows(facts.path),
                    "counts": counts(facts.path), "budget": budget(facts.path),
                    "chart": chart(facts.path),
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
                })
                return
            self._json(404, {"error": "not found"})

        def _post(self) -> None:
            route = self._route()
            if route is None:
                self._json(404, {"error": "not found"})
                return
            # A form on another site cannot set a header, so this is what keeps
            # a page elsewhere from posting here with the browser's credentials.
            if self.headers.get("X-Rsiplat-Console") != "1":
                self._json(403, {"error": "this endpoint only answers the console's own requests"})
                return
            payload = self._body()
            if route == "/api/sizes":
                self.catalog.measure(bool(payload.get("on")))
                self._json(200, {"ok": True, "on": self.catalog.show_sizes})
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
                    from rsiplat.run_nodes import NODES_DIR, PIN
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
            if route in ("/api/launch", "/api/stop", "/api/clone") and not service.allow_launch:
                self._json(403, {"error": "this console was opened without launch rights;"
                                          " start it with --web-allow-launch to run them from here"})
                return
            if route in ("/api/launch", "/api/stop", "/api/clone"):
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
            """Start, stop or repeat a run, through rsiplat.run_control.

            Every one of these is two requests: the page asks what would happen
            and only then asks for it. A launch checks its plugins without
            starting a controller; a stop wants the run's own name typed back.
            """
            from rsiplat.run_control import ControlError, clone, launch, stop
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

            ``python -m rsiplat.human_step report`` was the only way to answer
            a run that had stopped to ask something, so a loop with an outside
            position could be watched from here and not replied to. The two
            sides of the desk are not the same permission: reading it is the
            run's own record and goes with the listing, while answering it
            changes what the run does next, so it waits for ``--web-allow-desk``.
            """
            from rsiplat import human_step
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
            :data:`rsiplat.storage.CONSOLE_RECLAIM`, which refuses
            ``keep="nothing"`` and ``strays`` here and ``now`` everywhere, and
            the confirmation is the runs root's full path typed -- a run's name
            would be the wrong promise for an action about all of them.

            The plan comes back from the same :func:`rsiplat.storage.reclaim`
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
            ``rsiplat.runs.GROUPS`` -- so the request names its members and the
            server never has a second opinion about what a group contains. What
            may be released stays the server's business: every member goes
            through :func:`rsiplat.storage.release` on its own, and a refusal is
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
    from rsiplat.child_runs import child_run_id, child_runs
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


def _desk_rows(found) -> list:
    """Every open outside request across these runs.

    A desk belongs to one run, but whoever answers one is looking at the host
    and not at a run, so the console collects them.
    """
    from rsiplat import human_step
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
<title>rsiplat runs</title>
<style>
:root {
  color-scheme: light dark;
  --bg: #fbfbfa; --panel: #ffffff; --line: #e4e2dd; --ink: #1c1b19;
  --soft: #6a6861; --faint: #9b9892; --accent: #2f6f4f; --warn: #9a5b12;
  --bad: #9a2f2f; --live: #1f6feb; --grid: #efeeea;
  /* The sticky header's height, measured rather than guessed: a hardcoded
     offset under-shoots when the header wraps and leaves rows showing
     through it. */
  --head: 53px;
  /* Series colours for a comparison, in fixed order and never cycled: an
     eighth run would get a hue someone has already read as another run, so
     the page refuses a ninth instead. */
  --s0: #2f6f4f; --s1: #1f6feb; --s2: #9a5b12; --s3: #7a3fa0;
  --s4: #0d7d7d; --s5: #9a2f2f; --s6: #4a6b1f; --s7: #a04070;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #14151a; --panel: #1b1d23; --line: #2b2e36; --ink: #e8e6e1;
    --soft: #a2a09a; --faint: #6f6d68; --accent: #6cc295; --warn: #e0a24a;
    --bad: #e07a7a; --live: #6ea8fe; --grid: #23262d;
    --s0: #6cc295; --s1: #6ea8fe; --s2: #e0a24a; --s3: #c08ee0;
    --s4: #5ec8c8; --s5: #e07a7a; --s6: #a8c86a; --s7: #e08ab4;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0; background: var(--bg); color: var(--ink);
  font: 13px/1.5 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
header {
  display: flex; flex-wrap: wrap; gap: 10px 18px; align-items: baseline;
  padding: 12px 16px; border-bottom: 1px solid var(--line); background: var(--panel);
  position: sticky; top: 0; z-index: 3;
}
h1 { font-size: 14px; margin: 0; letter-spacing: .08em; text-transform: uppercase; }
nav { display: flex; gap: 4px; }
nav button { border-color: transparent; color: var(--soft); }
nav button[aria-current="true"] { color: var(--ink); border-color: var(--line); background: var(--bg); }
.meta { color: var(--soft); }
.meta b { color: var(--ink); font-weight: 600; }
.grow { flex: 1 1 auto; }
input, select, button {
  font: inherit; color: inherit; background: var(--bg);
  border: 1px solid var(--line); border-radius: 4px; padding: 3px 7px;
}
button { cursor: pointer; }
button:hover { border-color: var(--soft); }
button[aria-pressed="true"] { background: var(--accent); border-color: var(--accent); color: var(--bg); }
button.danger { color: var(--bad); border-color: var(--bad); }
button:disabled { opacity: .45; cursor: default; }
main { display: grid; grid-template-columns: minmax(0, 1fr); }
@media (min-width: 1100px) {
  main.open { grid-template-columns: minmax(0, 1fr) minmax(0, 560px); }
  /* Its own scroll, so the panel never slides under the sticky header and the
     list stays where it was while a run is open. */
  aside { position: sticky; top: var(--head); align-self: start;
          max-height: calc(100vh - var(--head)); overflow: auto; }
}
/* The cells do not wrap, so a long name would push the table past its column
   and its sticky header would paint over the panel beside it. `clip` keeps the
   table inside without making this a scroll container, which would take the
   sticky header's positioning with it. */
section { min-width: 0; padding: 0 16px 48px; overflow-x: clip; }
table { width: 100%; border-collapse: collapse; }
th, td { text-align: left; padding: 4px 8px 4px 0; white-space: nowrap; }
th {
  position: sticky; top: var(--head); background: var(--bg); color: var(--soft);
  font-weight: 500; cursor: pointer; border-bottom: 1px solid var(--line); z-index: 2;
}
th.num, td.num { text-align: right; }
th.clip, td.clip { max-width: 26ch; overflow: hidden; text-overflow: ellipsis; }
th.pick, td.pick { width: 2ch; cursor: default; }
/* Clipping hides a column rather than shrinking it, so a narrow screen drops
   the ones it can do without instead of silently cutting off the scores. */
@media (max-width: 900px) {
  th.low, td.low { display: none; }
  th.clip, td.clip { max-width: 18ch; }
}
tbody tr { border-bottom: 1px solid var(--grid); cursor: pointer; }
tbody tr:hover { background: var(--grid); }
tbody tr[aria-selected="true"] { background: var(--grid); outline: 1px solid var(--accent); }
tr.group td { color: var(--soft); padding-top: 14px; cursor: default; }
tr.group:hover { background: none; }
/* The position the loop is in. The row also carries a glyph and its own words,
   so this colour repeats a distinction rather than being the only one. */
tr.at td { color: var(--accent); }
td.wrap { white-space: normal; min-width: 22ch; }
.pill {
  display: inline-block; min-width: 68px; text-align: center; padding: 0 6px;
  border-radius: 999px; border: 1px solid var(--line); color: var(--soft); font-size: 11px;
}
.pill.running { border-color: var(--live); color: var(--live); }
.pill.active { border-color: var(--accent); color: var(--accent); }
.pill.released { border-color: var(--faint); color: var(--faint); }
/* How a run ended, in the verdict's own words. A run that recorded no ending
   is drawn as a question, not as a completion. */
.pill.ok { border-color: var(--accent); color: var(--accent); }
.pill.failed { border-color: var(--bad); color: var(--bad); }
.pill.stopped, .pill.unknown { border-color: var(--warn); color: var(--warn); }
.pill.unrecorded { border-style: dashed; border-color: var(--warn); color: var(--warn); }
.name { color: var(--ink); }
.desk-row { display: flex; justify-content: space-between; gap: 1rem;
  align-items: flex-start; padding: .3rem 0; }
.dim { color: var(--faint); }
.up { color: var(--accent); }
.down { color: var(--bad); }
aside {
  border-left: 1px solid var(--line); background: var(--panel); padding: 0 16px 48px;
  min-width: 0;
}
aside h2 { font-size: 13px; margin: 14px 0 2px; }
aside h3, section h3 { font-size: 11px; letter-spacing: .08em; text-transform: uppercase;
           color: var(--soft); margin: 18px 0 6px; font-weight: 500; }
dl { display: grid; grid-template-columns: max-content 1fr; gap: 1px 12px; margin: 6px 0; }
dt { color: var(--soft); }
dd { margin: 0; overflow-wrap: anywhere; }
svg { width: 100%; height: auto; display: block; }
.axis { stroke: var(--line); }
.gridline { stroke: var(--grid); }
.tick { fill: var(--faint); font-size: 9px; }
.best { fill: none; stroke: var(--accent); stroke-width: 1.5; }
.pt { fill: var(--soft); }
.pt.improved { fill: var(--accent); }
.pt.reference { fill: var(--warn); }
.pending { stroke: var(--faint); stroke-dasharray: 2 2; }
.layer { stroke: var(--live); stroke-dasharray: 3 3; }
ol.attempts { list-style: none; margin: 0; padding: 0; }
ol.attempts li { padding: 4px 0; border-bottom: 1px solid var(--grid); }
ol.attempts .label { color: var(--soft); white-space: normal; }
ol.traj {
  margin: 0; padding: 0; list-style: none; max-height: 420px; overflow: auto;
  font-size: 11px;
}
ol.traj li { padding: 3px 0 4px; border-bottom: 1px solid var(--grid); white-space: normal; }
ol.traj li.wait { color: var(--faint); border-bottom-style: dashed; }
ol.traj .when { color: var(--faint); margin-right: 6px; }
ol.traj .what { color: var(--accent); margin-right: 8px; }
ol.traj li.wait .what { color: var(--faint); }
ol.traj .field { color: var(--soft); margin-right: 10px; }
ol.traj .field b { color: var(--faint); font-weight: normal; }
.note { color: var(--soft); white-space: normal; margin: 6px 0; }
.error { color: var(--bad); white-space: normal; }
.ok { color: var(--accent); white-space: normal; }
.row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin: 8px 0; }
footer { color: var(--faint); padding: 0 16px 24px; white-space: normal; }
.card { border: 1px solid var(--line); border-radius: 6px; padding: 10px 14px; margin: 12px 0;
        background: var(--panel); }
.card h2 { font-size: 13px; margin: 0 0 2px; }
.bar { height: 8px; border-radius: 2px; background: var(--grid); position: relative; min-width: 60px; }
.bar > i { position: absolute; inset: 0 auto 0 0; border-radius: 2px; background: var(--accent); }
.swatch { display: inline-block; width: 9px; height: 9px; border-radius: 2px; vertical-align: baseline; }
.legend { display: flex; flex-wrap: wrap; gap: 4px 14px; margin: 6px 0; color: var(--soft); }
fieldset { border: 1px solid var(--line); border-radius: 6px; margin: 10px 0; padding: 8px 12px; }
legend { color: var(--soft); padding: 0 4px; }
.chips { display: flex; flex-wrap: wrap; gap: 4px; max-height: 108px; overflow: auto; }
.chips label { border: 1px solid var(--line); border-radius: 999px; padding: 1px 8px; cursor: pointer; }
.chips input { margin-right: 4px; }
/* The raw journal. One row per line, its own fields under it, numbered by its
   place in the file so a reader can say which row they mean. */
ol.raw { list-style: none; margin: 0; padding: 0; max-height: 540px; overflow: auto;
         font-size: 11px; }
ol.raw li { padding: 5px 0 6px; border-bottom: 1px solid var(--grid); white-space: normal; }
ol.raw li.failed { border-left: 2px solid var(--bad); padding-left: 7px; }
ol.raw .n { color: var(--faint); margin-right: 6px; font-variant-numeric: tabular-nums; }
ol.raw .when { color: var(--faint); margin-right: 6px; }
ol.raw .what { color: var(--accent); margin-right: 8px; }
ol.raw li.failed .what { color: var(--bad); }
dl.fields { grid-template-columns: max-content minmax(0, 1fr); margin: 3px 0 0; gap: 0 12px; }
dl.fields dt { color: var(--faint); }
dl.fields dd { color: var(--soft); overflow-wrap: anywhere; }
/* What the journal is made of. On a layered run this one list is the most
   informative thing on the page: 619 of 712 rows were the same wait. */
.descent button[aria-pressed="true"] { font-weight: 600; }
ul.census { list-style: none; margin: 4px 0 10px; padding: 0; font-size: 11px; }
ul.census li { display: grid; grid-template-columns: minmax(0, 18ch) 1fr 6ch; gap: 10px;
               align-items: center; padding: 1px 0; }
ul.census .count { color: var(--faint); text-align: right; font-variant-numeric: tabular-nums; }
ul.nodes { list-style: none; margin: 4px 0 6px; padding: 0; font-size: 11px; }
ul.nodes li { padding: 2px 0; border-bottom: 1px solid var(--grid); white-space: normal; }
ul.nodes button.link { margin-right: 8px; }
ul.nodes button.link[aria-pressed="true"]::before { content: "\u25c6 "; }
input.digest { font-family: inherit; min-width: 0; flex: 1 1 32ch; }
button.link { background: none; border: none; padding: 0; font: inherit; cursor: pointer;
              color: var(--accent); text-align: left; overflow: hidden;
              text-overflow: ellipsis; white-space: nowrap; }
button.link[aria-pressed="true"] { color: var(--ink); text-decoration: underline; }
</style>
</head>
<body>
<header>
  <h1>rsiplat runs</h1>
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
  <aside id="detail" hidden></aside>
</main>
<script>
"use strict";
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
      + (r.pinned ? ' <span class="dim" title="pinned">pin</span>' : "") },
  { key: "task", label: "task", clip: true, cell: r => esc(r.task) },
  { key: "driver", label: "driver", clip: true, cell: r => esc(r.driver) },
  { key: "layers", label: "L", num: true, low: true, cell: r => r.layers },
  { key: "started", label: "started", zoned: true, low: true, cell: r => stamp(r.started) },
  { key: "hours", label: "h", num: true, low: true,
    cell: r => r.hours == null ? "-" : r.hours.toFixed(1) },
  { key: "attempts", label: "scored", num: true,
    cell: r => !r.summarised ? READING : (r.attempts || "") },
  { key: "best", label: "best", num: true, cell: r => !r.summarised ? READING
      : r.best == null ? ""
      : `<span title="${esc((r.metric || "score") + ", " + (r.direction || ""))}">${fmt(r.best)}`
        + `${r.direction === "minimize" ? " \u2193" : r.direction === "maximize" ? " \u2191" : ""}</span>` },
  { key: "delta", label: "Δ", num: true, cell: r => !r.summarised ? READING
      : r.delta == null ? ""
      : `<span class="${r.delta > 0 ? "up" : r.delta < 0 ? "down" : "dim"}">${signed(r.delta)}</span>` },
  { key: "total_bytes", label: "size", num: true, sizes: true, cell: r => r.total_human },
  { key: "reclaim_bytes", label: "free", num: true, sizes: true, cell: r => r.reclaim_human },
];
const state = { zone: "UTC", acting: 0, runs: [], sort: "started", desc: true, group: "none", filter: "",
                selected: null, sizes: false, detail: null, busy: false, view: "runs",
                picked: new Set(), tasks: null, comparison: null, canLaunch: false,
                canRelease: false, options: null, storage: null, bulk: null,
                journal: { name: "", start: -1, only: "", child: "", open: false },
                desk: { open: [], canAnswer: false, busy: "" } };
const JOURNAL_WINDOW = 60;

const esc = s => String(s == null ? "" : s).replace(/[&<>"']/g,
  c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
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

async function api(path, body) {
  const options = body ? { method: "POST", body: JSON.stringify(body),
    headers: { "Content-Type": "application/json", "X-Rsiplat-Console": "1" } } : {};
  const response = await fetch(BASE + path, options);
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
  for (let i = 0; i <= 4; i += 1) {
    const v = y0 + (y1 - y0) * i / 4, y = Y(v);
    grid.push(`<line class="gridline" x1="${L}" y1="${y.toFixed(1)}" x2="${width - R}" y2="${y.toFixed(1)}"/>`
      + `<text class="tick" x="${L - 4}" y="${(y + 3).toFixed(1)}" text-anchor="end">${esc(fmt(v))}</text>`);
  }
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
          + (p.label || "") + " " + fmt(p.score != null ? p.score : p.best))}</title></circle>`;
    }).join("");
    return `<path d="${d}" fill="none" stroke="${colour}" stroke-width="1.5"/>${dots}`;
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
  const line = { name: "", colour: "var(--accent)",
    points: (chart.points || []).filter(p => p.best != null).map(p => ({
      tokens: p.stack_tokens, best: p.best, score: p.score, kind: p.kind,
      label: p.label || p.attempt_id })) };
  const svg = plot([line], { metric: chart.metric, direction: chart.direction });
  const waiting = (chart.pending || []).length;
  const decisions = (chart.layers || []).length;
  return svg + `<p class="note">best ${esc(chart.metric || "score")} so far
   (${esc(chart.direction)}) against what the whole stack had spent when each attempt was
   submitted. The hollow ring is the reference.`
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
      ${f.pinned ? "· pinned" : ""}${f.released ? "· released" : ""}</p>
    <p class="note" id="verdict"><b>verdict</b> ${f.verdict && f.verdict.line
      ? `<span class="${f.verdict.ok ? "ok" : f.verdict.ok === false ? "error" : ""}">${esc(f.verdict.line)}</span>`
      : '<span class="dim">no result yet</span>'}</p>
    <p class="note" id="best">${f.best != null
      ? `best ${esc(f.metric || "score")} ${esc(fmt(f.best))} (${esc(f.direction)})
         over ${f.attempts} scored attempt${f.attempts === 1 ? "" : "s"}${f.delta != null
           ? `, ${esc(signed(f.delta))} on the first` : ""}`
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
      <span class="dim">#${p.index}</span>
      <span class="label">${esc(p.label || p.attempt_id)}</span></li>`).join("")
      : '<li class="dim">none scored yet</li>'}</ol>
    <h3>run</h3>
    <div class="row" id="actions">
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
  try {
    state.detail = await api("api/run/" + encodeURIComponent(name));
  } catch (error) {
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
  const lines = scored.map((s, i) => ({ ...s, name: s.run, colour: `var(--s${i % SERIES})` }));
  const legend = lines.map((s, i) =>
    `<span><span class="swatch" style="background:var(--s${i % SERIES})"></span>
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
       + ` <code>python -m rsiplat.human_step report</code></p>`)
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
  if (name === "tasks") {
    drawTasks();
    if (!state.tasks) api("api/tasks").then(data => { state.tasks = data.tasks; drawTasks(); })
      .catch(error => { document.getElementById("view-tasks").innerHTML =
        `<p class="error">${esc(error.message)}</p>`; });
  }
  if (name === "compare") drawCompare();
  if (name === "storage") drawStorage();
}

function measureHeader() {
  const header = document.querySelector("header");
  document.documentElement.style.setProperty("--head", header.offsetHeight + "px");
}

async function load() {
  if (state.busy) return;
  state.busy = true;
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
</script>
</body>
</html>
"""

__all__ = ["Catalog", "Service", "describe", "journal", "serve", "storage_report"]
