"""The run console as a page, for when a terminal is not where you are.

The same facts, the same chart and the same storage guards as ``python -m
rsiplat.runs``: this answers them over HTTP and draws them in a browser instead
of in curses.  Both read through :mod:`rsiplat.run_facts`, so a run has one
description and not two, and releasing one goes through :mod:`rsiplat.storage`
here exactly as it does there -- plan first, then the run's own name typed back.

The server binds to the loopback address and puts a secret in the path, because
a listing names a site's tasks, models and endpoints, and releasing a run
deletes evidence.  Reaching it from another machine is an SSH tunnel, which the
console prints for you; nothing here opens a port to a network.  Destructive
actions stay refused unless the run that started the server was told to allow
them, so a page left open in a browser cannot delete a site's evidence.
"""

from __future__ import annotations

import hmac
import json
import re
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from rsiplat import storage
from rsiplat.run_facts import (budget, chart, counts, human, list_facts, live_runs,
                               read_facts, tail_lines)

#: A run directory name, as the only thing a request may name.  Anything else
#: cannot reach the filesystem: no request builds a path from request text.
RUN_NAME = re.compile(r"[A-Za-z0-9._-]{1,128}")
#: How stale a listing may be before a request pays for a fresh one.
MIN_REFRESH_S = 1.5


def describe(facts, live: set) -> dict:
    """One run as the page lists it: descriptive fields only, no payload read."""
    best = max(facts.scores) if facts.scores else None
    first = facts.scores[0] if facts.scores else None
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
        "best": best,
        "first": first,
        "delta": None if best is None or first is None else best - first,
        "children": facts.children,
        "activations": len(facts.activations),
        "pinned": facts.pinned,
        "released": facts.released,
        "total_bytes": facts.total_bytes,
        "reclaim_bytes": facts.reclaim_bytes,
        "total_human": human(facts.total_bytes),
        "reclaim_human": human(facts.reclaim_bytes),
    }


class Catalog:
    """The listing the page reads, refreshed on demand and shared by its requests.

    Its own snapshot rather than a terminal console's, so the page serves
    whether or not one is open, and so an HTTP thread never reads half of what
    the drawing thread is changing.
    """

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
        self.remembered = load_sizes(cache) if (cache and sizes) else {}
        self.show_sizes = False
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

    def listing(self) -> dict:
        self.refresh()
        with self.lock:
            return {
                "runs": [describe(item, self.live) for item in self.facts],
                "roots": {"runs": str(self.runs_root), "store": str(self.store)},
                "sizes": {"on": self.show_sizes,
                          "progress": self.scan.progress() if self.scan else "",
                          "store": self.scan.summary() if self.scan else {}},
                "quiet_s": self.quiet_s,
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
                 allow_release: bool = False):
        self.catalog = catalog
        self.token = secrets.token_urlsafe(24)
        self.allow_release = bool(allow_release)
        self.server = Quiet((host, port), _handler(self))
        self.host, self.port = self.server.server_address[:2]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/{self.token}/"

    def tunnel(self, user_host: str = "") -> str:
        """The command that reaches this console from another machine.

        The destination stays a placeholder unless the caller knows it: a
        control host's own hostname is not the name the ssh config reaches it
        by, and printing it gives a command that does not work.
        """
        return f"ssh -N -L {self.port}:127.0.0.1:{self.port} {user_host or '<this host>'}"

    def authorized(self, token: str) -> bool:
        return hmac.compare_digest(token, self.token)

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
            parts = urlparse(self.path).path.split("/", 2)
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
            if route.startswith("/api/run/"):
                name = unquote(route[len("/api/run/"):])
                facts = self.catalog.find(name) if RUN_NAME.fullmatch(name) else None
                if facts is None:
                    self._json(404, {"error": "no such run"})
                    return
                self._json(200, {
                    "facts": describe(facts, self.catalog.live),
                    "counts": counts(facts.path), "budget": budget(facts.path),
                    "chart": chart(facts.path),
                    "rounds": [dict(item) for item in facts.rounds],
                    "activations": [dict(item) for item in facts.activations],
                    "tail": tail_lines(facts.path / "monitor_trajectory.jsonl", 60),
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
            if route == "/api/pin":
                facts = self._named_run(payload)
                if facts is None:
                    self._json(404, {"error": "no such run"})
                    return
                try:
                    storage.pin(facts.path, remove=facts.pinned)
                except (storage.StorageError, OSError) as error:
                    self._json(409, {"error": str(error)})
                    return
                facts.pinned = not facts.pinned
                self._json(200, {"ok": True, "pinned": facts.pinned})
                return
            if route in ("/api/release", "/api/collect") and not service.allow_release:
                self._json(403, {"error": "this console was opened read-only;"
                                          " start it with --web-allow-release to reclaim from here"})
                return
            if route == "/api/release":
                self._release(payload)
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

    return Handler


def serve(runs_root: Path, store: Path, *, quiet_s: float = 3600.0, cache: Path | None = None,
          sizes: bool = False, host: str = "127.0.0.1", port: int = 0,
          allow_release: bool = False) -> Service:
    """Open the web console on a loopback port and return the running service."""
    catalog = Catalog(runs_root, store, quiet_s=quiet_s, cache=cache, sizes=sizes)
    return Service(catalog, host=host, port=port, allow_release=allow_release)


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
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #14151a; --panel: #1b1d23; --line: #2b2e36; --ink: #e8e6e1;
    --soft: #a2a09a; --faint: #6f6d68; --accent: #6cc295; --warn: #e0a24a;
    --bad: #e07a7a; --live: #6ea8fe; --grid: #23262d;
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
.pill {
  display: inline-block; min-width: 68px; text-align: center; padding: 0 6px;
  border-radius: 999px; border: 1px solid var(--line); color: var(--soft); font-size: 11px;
}
.pill.running { border-color: var(--live); color: var(--live); }
.pill.active { border-color: var(--accent); color: var(--accent); }
.pill.released, .pill.stopped { border-color: var(--faint); color: var(--faint); }
.name { color: var(--ink); }
.dim { color: var(--faint); }
.up { color: var(--accent); }
.down { color: var(--bad); }
aside {
  border-left: 1px solid var(--line); background: var(--panel); padding: 0 16px 48px;
  min-width: 0;
}
aside h2 { font-size: 13px; margin: 14px 0 2px; }
aside h3 { font-size: 11px; letter-spacing: .08em; text-transform: uppercase;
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
pre.tail {
  margin: 0; max-height: 240px; overflow: auto; white-space: pre-wrap;
  color: var(--soft); font-size: 11px;
}
.note { color: var(--soft); white-space: normal; margin: 6px 0; }
.error { color: var(--bad); white-space: normal; }
.row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin: 8px 0; }
footer { color: var(--faint); padding: 0 16px 24px; white-space: normal; }
</style>
</head>
<body>
<header>
  <h1>rsiplat runs</h1>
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
  <button id="reload">reload</button>
</header>
<main id="main">
  <section>
    <table>
      <thead><tr id="head"></tr></thead>
      <tbody id="rows"></tbody>
    </table>
    <footer id="foot"></footer>
  </section>
  <aside id="detail" hidden></aside>
</main>
<script>
"use strict";
const BASE = location.pathname.replace(/\/?$/, "/");
const COLUMNS = [
  { key: "state", label: "state", cell: r => `<span class="pill ${r.state}">${r.state}</span>` },
  { key: "name", label: "run", clip: true, cell: r => `<span class="name">${esc(r.name)}</span>`
      + (r.pinned ? ' <span class="dim" title="pinned">pin</span>' : "") },
  { key: "task", label: "task", clip: true, cell: r => esc(r.task) },
  { key: "driver", label: "driver", clip: true, cell: r => esc(r.driver) },
  { key: "layers", label: "L", num: true, low: true, cell: r => r.layers },
  { key: "started", label: "started", low: true, cell: r => stamp(r.started) },
  { key: "hours", label: "h", num: true, low: true,
    cell: r => r.hours == null ? "-" : r.hours.toFixed(1) },
  { key: "rounds", label: "scored", num: true, cell: r => r.rounds || "" },
  { key: "best", label: "best", num: true, cell: r => r.best == null ? "" : fmt(r.best) },
  { key: "delta", label: "Δ", num: true, cell: r => r.delta == null ? ""
      : `<span class="${r.delta > 0 ? "up" : r.delta < 0 ? "down" : "dim"}">${signed(r.delta)}</span>` },
  { key: "total_bytes", label: "size", num: true, sizes: true, cell: r => r.total_human },
  { key: "reclaim_bytes", label: "free", num: true, sizes: true, cell: r => r.reclaim_human },
];
const state = { runs: [], sort: "started", desc: true, group: "none", filter: "",
                selected: null, sizes: false, detail: null, busy: false };

const esc = s => String(s == null ? "" : s).replace(/[&<>"']/g,
  c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = n => Math.abs(n) >= 1000 || Number.isInteger(n) ? String(n) : n.toFixed(4).replace(/0+$/, "");
const signed = n => (n > 0 ? "+" : "") + fmt(n);
const stamp = t => t ? new Date(t * 1000).toISOString().slice(5, 16).replace("T", " ") : "-";
const big = n => n == null ? "-" : n.toLocaleString();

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

function columns() {
  return COLUMNS.filter(column => !column.sizes || state.sizes);
}

function measureHeader() {
  const header = document.querySelector("header");
  document.documentElement.style.setProperty("--head", header.offsetHeight + "px");
}

function drawHead() {
  document.getElementById("head").innerHTML = columns().map(column =>
    `<th class="${[column.num ? "num" : column.clip ? "clip" : "",
                    column.low ? "low" : ""].join(" ").trim()}" data-key="${column.key}">`
    + esc(column.label)
    + (state.sort === column.key ? (state.desc ? " ▾" : " ▴") : "") + "</th>").join("");
}

function drawRows() {
  const cols = columns();
  const html = visible().map(row => {
    if (row.heading !== undefined) {
      const best = row.members.map(m => m.best).filter(v => v != null);
      const free = row.members.reduce((t, m) => t + (m.reclaim_bytes || 0), 0);
      return `<tr class="group"><td colspan="${cols.length}">${esc(row.heading)}`
        + ` <span class="dim">${row.members.length} runs`
        + (best.length ? `, best ${fmt(Math.max(...best))}` : "")
        + (state.sizes && free ? `, ${esc(bytes(free))} reclaimable` : "")
        + `</span></td></tr>`;
    }
    const run = row.run;
    const picked = state.selected === run.name;
    return `<tr data-run="${esc(run.name)}" aria-selected="${picked}">`
      + cols.map(c => `<td class="${[c.num ? "num" : c.clip ? "clip" : "",
                                     c.low ? "low" : ""].join(" ").trim()}"`
          + (c.clip ? ` title="${esc(run[c.key])}"` : "")
          + `>${c.cell(run)}</td>`).join("") + "</tr>";
  }).join("");
  document.getElementById("rows").innerHTML = html;
}

function bytes(n) {
  const units = ["B", "K", "M", "G", "T"];
  let i = 0, v = n;
  while (v >= 1024 && i < units.length - 1) { v /= 1024; i += 1; }
  return (v >= 100 || i === 0 ? v.toFixed(0) : v.toFixed(1)) + units[i];
}

function drawSummary(data) {
  const live = state.runs.filter(r => r.state === "running").length;
  const free = state.runs.reduce((t, r) => t + (r.reclaim_bytes || 0), 0);
  const parts = [`<b>${state.runs.length}</b> runs`];
  if (live) parts.push(`<b>${live}</b> running`);
  if (state.sizes && free) parts.push(`<b>${bytes(free)}</b> reclaimable`);
  if (data.sizes.progress) parts.push(esc(data.sizes.progress));
  document.getElementById("summary").innerHTML = parts.join(" &middot; ");
  document.getElementById("foot").textContent =
    `runs ${data.roots.runs} · store ${data.roots.store}`
    + ` · a run whose evidence changed in the last ${Math.round(data.quiet_s / 60)} min is not released`;
}

// The research curve: best-so-far against what the whole stack has spent.
function curve(chart) {
  if (!chart || chart.status !== "ok") {
    return `<p class="note">${esc(chart && chart.reason || "no scored submission yet")}</p>`;
  }
  const W = 520, H = 190, L = 44, R = 12, T = 10, B = 24;
  const points = chart.points.filter(p => p.best != null);
  if (!points.length) return `<p class="note">no scored submission yet</p>`;
  const minimize = chart.direction === "minimize";
  const xs = points.map(p => p.stack_tokens || 0).concat(chart.pending.map(p => p.stack_tokens || 0));
  const ys = points.map(p => p.best).concat(points.map(p => p.score).filter(v => v != null));
  const x0 = 0, x1 = Math.max(...xs, 1);
  let y0 = Math.min(...ys), y1 = Math.max(...ys);
  if (y0 === y1) { y0 -= 1; y1 += 1; }
  const pad = (y1 - y0) * 0.08;
  y0 -= pad; y1 += pad;
  const X = v => L + (W - L - R) * ((v - x0) / (x1 - x0 || 1));
  const Y = v => T + (H - T - B) * (minimize ? (v - y0) / (y1 - y0) : 1 - (v - y0) / (y1 - y0));
  let d = "";
  points.forEach((p, i) => {
    const px = X(p.stack_tokens || 0), py = Y(p.best);
    d += i === 0 ? `M${px.toFixed(1)},${py.toFixed(1)}` : `H${px.toFixed(1)}`;
    d += `V${py.toFixed(1)}`;
  });
  const lines = [];
  for (let i = 0; i <= 4; i += 1) {
    const v = y0 + (y1 - y0) * i / 4, y = Y(v);
    lines.push(`<line class="gridline" x1="${L}" y1="${y.toFixed(1)}" x2="${W - R}" y2="${y.toFixed(1)}"/>`
      + `<text class="tick" x="${L - 4}" y="${(y + 3).toFixed(1)}" text-anchor="end">${esc(fmt(v))}</text>`);
  }
  const dots = points.map(p =>
    `<circle class="pt ${p.kind === "reference" ? "reference" : p.improved ? "improved" : ""}"`
    + ` cx="${X(p.stack_tokens || 0).toFixed(1)}" cy="${Y(p.score).toFixed(1)}" r="${p.kind === "reference" ? 4 : 3}">`
    + `<title>${esc((p.label || p.attempt_id) + " — " + fmt(p.score))}</title></circle>`).join("");
  const waiting = chart.pending.map(p =>
    `<line class="pending" x1="${X(p.stack_tokens || 0).toFixed(1)}" y1="${T}"`
    + ` x2="${X(p.stack_tokens || 0).toFixed(1)}" y2="${H - B}">`
    + `<title>${esc(p.attempt_id + " — " + (p.state || "in evaluation"))}</title></line>`).join("");
  const decisions = (chart.layers || []).map(a =>
    `<line class="layer" x1="${X(a.stack_tokens || 0).toFixed(1)}" y1="${T}"`
    + ` x2="${X(a.stack_tokens || 0).toFixed(1)}" y2="${H - B}">`
    + `<title>${esc(`L${a.layer} ${a.decision} — ${a.note || ""}`)}</title></line>`).join("");
  return `<svg viewBox="0 0 ${W} ${H}" role="img"
      aria-label="best ${esc(chart.metric || "score")} against stack tokens">
    ${lines.join("")}
    <line class="axis" x1="${L}" y1="${H - B}" x2="${W - R}" y2="${H - B}"/>
    <line class="axis" x1="${L}" y1="${T}" x2="${L}" y2="${H - B}"/>
    ${decisions}${waiting}
    <path class="best" d="${d}"/>${dots}
    <text class="tick" x="${L}" y="${H - 8}">0</text>
    <text class="tick" x="${W - R}" y="${H - 8}" text-anchor="end">${esc(big(x1))} tokens</text>
  </svg>
  <p class="note">best ${esc(chart.metric || "score")} so far (${esc(chart.direction)})
   against what the whole stack had spent when each attempt was submitted.
   Orange is the reference, green an improvement, blue dashes an upper layer's decision,
   grey dashes a submission still in evaluation.</p>`;
}

function drawDetail(data) {
  const aside = document.getElementById("detail");
  if (!data) { aside.hidden = true; document.getElementById("main").classList.remove("open"); return; }
  aside.hidden = false;
  document.getElementById("main").classList.add("open");
  const f = data.facts, c = data.counts, b = data.budget;
  const attempts = ((data.chart && data.chart.points) || []).filter(p => p.kind !== "reference");
  aside.innerHTML = `
    <h2>${esc(f.name)}</h2>
    <p class="note"><span class="pill ${f.state}">${f.state}</span>
      ${esc(f.task)} · ${esc(f.driver)} · ${f.layers} layer${f.layers === 1 ? "" : "s"}
      ${f.pinned ? "· pinned" : ""}${f.released ? "· released" : ""}</p>
    <h3>curve</h3>
    ${curve(data.chart)}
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
    </dl>
    <h3>attempts</h3>
    <ol class="attempts">${attempts.length ? attempts.map(p => `<li>
      <span class="${p.improved ? "up" : "dim"}">${esc(fmt(p.score))}</span>
      <span class="dim">#${p.index}</span>
      <span class="label">${esc(p.label || p.attempt_id)}</span></li>`).join("")
      : '<li class="dim">none scored yet</li>'}</ol>
    <h3>reclaim</h3>
    <div class="row" id="actions">
      <button data-act="pin">${f.pinned ? "unpin" : "pin"}</button>
      ${data.can_release ? `<select id="level">
        <option value="compact">compact</option>
        <option value="payload">payload</option>
        <option value="delete">delete</option>
      </select>
      <button data-act="plan">what would it free</button>`
      : '<span class="dim">read-only console</span>'}
    </div>
    <div id="plan"></div>
    <h3>last trajectory entries</h3>
    <pre class="tail">${esc(data.tail.map(row =>
      `${row.ts || ""} ${row.event || row.kind || ""} ${row.attempt_id || ""}`
      + (row.aggregate != null ? ` = ${row.aggregate}` : "")).join("\n")) || "nothing yet"}</pre>`;
  aside.querySelectorAll("#actions button").forEach(button =>
    button.addEventListener("click", () => act(button.dataset.act, f.name)));
}

async function act(what, name) {
  const plan = document.getElementById("plan");
  try {
    if (what === "pin") {
      await api("api/pin", { run: name });
      await openRun(name);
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
      const result = await api("api/release",
        { run: name, level, apply: true, confirm });
      plan.innerHTML = `<p class="note">${esc(level)} applied: freed up to
        ${esc(result.freed_human)}.${level === "delete" ? ""
        : " Collect the store to return dropped payloads."}</p>`;
      await load();
      if (level === "delete") { state.selected = null; drawDetail(null); }
      else await openRun(name);
    }
  } catch (error) {
    plan.innerHTML = `<p class="error">${esc(error.message)}</p>`;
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

async function load() {
  if (state.busy) return;
  state.busy = true;
  try {
    const data = await api("api/runs");
    state.runs = data.runs;
    state.sizes = data.sizes.on;
    document.getElementById("sizes").setAttribute("aria-pressed", String(state.sizes));
    drawHead();
    drawRows();
    drawSummary(data);
  } catch (error) {
    document.getElementById("summary").innerHTML = `<span class="error">${esc(error.message)}</span>`;
  } finally {
    state.busy = false;
  }
}

document.getElementById("rows").addEventListener("click", event => {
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
document.getElementById("head").addEventListener("click", event => {
  const key = event.target.dataset.key;
  if (!key) return;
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
document.getElementById("reload").addEventListener("click", load);
document.getElementById("sizes").addEventListener("click", async () => {
  await api("api/sizes", { on: !state.sizes });
  await load();
});
document.addEventListener("keydown", event => {
  if (event.target.tagName === "INPUT" || event.target.tagName === "SELECT") return;
  if (event.key === "Escape") { state.selected = null; drawDetail(null); drawRows(); }
  if (event.key === "/") { event.preventDefault(); document.getElementById("filter").focus(); }
  if (event.key === "r") load();
});

measureHeader();
addEventListener("resize", measureHeader);
load();
setInterval(() => {
  if (document.hidden) return;
  load();
  if (state.selected) openRun(state.selected);
}, 4000);
</script>
</body>
</html>
"""

__all__ = ["Catalog", "Service", "describe", "serve"]
