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
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from rsiplat import storage
from rsiplat.run_compare import compare, rollup
from rsiplat.run_facts import (budget, chart, counts, cycle, human, leases, list_facts,
                               live_runs, highlights, narrative, read_facts, receipts, spend)

#: A run directory name, as the only thing a request may name.  Anything else
#: cannot reach the filesystem: no request builds a path from request text.
RUN_NAME = re.compile(r"[A-Za-z0-9._-]{1,128}")
#: How stale a listing may be before a request pays for a fresh one.
MIN_REFRESH_S = 1.5
#: How many trajectory entries a run's detail carries. Waiting collapses,
#: so this counts things that happened rather than rows that were written.
TRAJECTORY_ENTRIES = 200
#: How many ledger entries a run's detail carries, newest last.
LEDGER_ENTRIES = 200
#: A stable port lets an ordinary SSH LocalForward work across console sessions.
DEFAULT_PORT = 8765


def ssh_session() -> bool:
    """Whether this process was started in a standard SSH session."""
    return any(os.environ.get(key) for key in ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY"))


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

    #: Set by the service that owns this catalog; the page shows what it may do.
    can_launch = False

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
            return {
                "runs": [describe(item, self.live) for item in self.facts],
                "roots": {"runs": str(self.runs_root), "store": str(self.store)},
                "sizes": {"on": self.show_sizes,
                          "progress": self.scan.progress() if self.scan else "",
                          "store": self.scan.summary() if self.scan else {}},
                "quiet_s": self.quiet_s,
                "can_launch": self.can_launch,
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
                 path_secret: bool = True):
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
        catalog.can_launch = self.allow_launch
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
        and the page's own secret.
        """
        if not base or "{port}" not in base:
            return ""
        prefix = base.format(port=self.port)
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
            if route == "/api/tasks":
                self.catalog.refresh()
                self._json(200, {"tasks": rollup(self.catalog.facts)})
                return
            if route == "/api/launch/options":
                if not service.allow_launch:
                    self._json(403, {"error": "this console was opened without launch rights"})
                    return
                from rsiplat.run_control import examples, fragments
                self._json(200, {"examples": examples(), "fragments": fragments()})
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
                self._json(200, {
                    "facts": describe(facts, self.catalog.live),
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
                    "rounds": [dict(item) for item in facts.rounds],
                    "activations": [dict(item) for item in facts.activations],
                    # The narrative, not the tail: of one layered run's 712
                    # rows 619 were layer.await, and a 60-row tail of it held
                    # 55 of those and neither row carrying a layer decision.
                    # highlights() runs here so the page does not hold a second
                    # opinion about what a row is about.
                    "trajectory": [{
                        "ts": entry.get("ts"), "event": entry.get("event"),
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
                    # What was measured, on what, at what scale. A score is
                    # carried beside its split, its instance count and its kind
                    # because none of the three is optional for reporting it.
                    "receipts": receipts(facts.path),
                    # The totals said what a run charged; these say what for.
                    # A lease is only in the ledger: control/compute_leases is
                    # empty once a run ends, and what a running run holds is in
                    # its host's gateway, not in any file.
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
                    result = launch(site_path, site, str(payload.get("example") or ""),
                                    str(payload.get("run_id") or ""),
                                    patches=tuple(str(p) for p in (payload.get("patches") or [])),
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
                    result = stop(site, name)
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


def serve(runs_root: Path, store: Path, *, quiet_s: float = 3600.0, cache: Path | None = None,
          sizes: bool = False, host: str = "127.0.0.1", port: int = 0,
          allow_release: bool = False, allow_launch: bool = False,
          path_secret: bool = True) -> Service:
    """Open the web console on a loopback port and return the running service."""
    catalog = Catalog(runs_root, store, quiet_s=quiet_s, cache=cache, sizes=sizes)
    return Service(catalog, host=host, port=port, allow_release=allow_release,
                   allow_launch=allow_launch, path_secret=path_secret)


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
</style>
</head>
<body>
<header>
  <h1>rsiplat runs</h1>
  <nav>
    <button data-view="runs" aria-current="true">runs</button>
    <button data-view="tasks">tasks</button>
    <button data-view="compare">compare</button>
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
    <div id="launcher"></div>
    <table>
      <thead><tr id="head"></tr></thead>
      <tbody id="rows"></tbody>
    </table>
    <footer id="foot"></footer>
  </section>
  <section id="view-tasks" hidden></section>
  <section id="view-compare" hidden></section>
  <aside id="detail" hidden></aside>
</main>
<script>
"use strict";
const BASE = location.pathname.replace(/\/?$/, "/");
const SERIES = 8;
const COLUMNS = [
  { key: "pick", label: "", pick: true,
    cell: r => `<input type="checkbox" data-pick="${esc(r.name)}"${state.picked.has(r.name) ? " checked" : ""}>` },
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
                selected: null, sizes: false, detail: null, busy: false, view: "runs",
                picked: new Set(), tasks: null, comparison: null, canLaunch: false,
                options: null };

const esc = s => String(s == null ? "" : s).replace(/[&<>"']/g,
  c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = n => n == null ? "-" : Math.abs(n) >= 1000 || Number.isInteger(n)
  ? String(n) : Number(n.toPrecision(4)).toString();
const signed = n => (n > 0 ? "+" : "") + fmt(n);
const stamp = t => t ? new Date(t * 1000).toISOString().slice(5, 16).replace("T", " ") : "-";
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
    `<th class="${classOf(column)}" data-key="${column.key}">` + esc(column.label)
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

// Every receipt beside the scale its number is on. A score without its split,
// its instance count and its kind is not reportable, so the three travel with
// the metric and the page never shows one without the others.
function measuredPanel(rows) {
  if (!rows || !rows.length) {
    return `<p class="note">this run has produced no receipt</p>`;
  }
  return `<ol class="traj">${rows.map(r => `
    <li class="said">
      <span class="when">${esc(r.final ? "final" : (r.probe ? "probe" : "attempt"))}</span>
      <span class="what">${esc(r.label)}</span>
      ${Object.keys(r.metrics).map(name => `
        <span class="field"><b>${esc(name)}</b> ${esc(String(r.metrics[name]))}</span>`).join("")}
      <span class="field ${r.scale.length ? "" : "error"}">${r.scale.length
        ? "measured on " + r.scale.map(pair => esc(pair[0]) + " " + esc(pair[1])).join(", ")
        : "on no recorded scale, so this number is not reportable"}</span>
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
    <h3>curve</h3>
    ${curve(data.chart)}
    <h3>where it is in the loop</h3>
    ${loopPanel(data.cycle)}
    <h3>what it measured</h3>
    ${measuredPanel(data.receipts)}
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
      <button data-act="pin">${f.pinned ? "unpin" : "pin"}</button>
      <button data-act="compare">${state.picked.has(f.name) ? "unpick" : "pick for compare"}</button>
      ${data.can_launch ? `<button data-act="clone">clone</button>` : ""}
      ${data.can_launch && ctl.alive ? `<button class="danger" data-act="stop">stop</button>` : ""}
      ${data.can_release ? `<select id="level">
        <option value="compact">compact</option>
        <option value="payload">payload</option>
        <option value="delete">delete</option>
      </select>
      <button data-act="plan">what would it free</button>`
      : '<span class="dim">reclaim is read-only</span>'}
    </div>
    <div id="plan"></div>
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
        <span class="when">${esc(entry.quiet ? "\u22ef" : (entry.ts || "").slice(11, 19))}</span>
        <span class="what">${esc(entry.quiet ? "waiting" : (entry.event || ""))}</span>
        ${entry.highlights.map(([name, text]) => `
          <span class="field"><b>${esc(name)}</b> ${esc(text)}</span>`).join("")}
      </li>`).join("") : '<li class="dim">nothing yet</li>'}</ol>`;
  aside.querySelectorAll("#actions button").forEach(button =>
    button.addEventListener("click", () => act(button.dataset.act, f.name)));
}

async function act(what, name) {
  const plan = document.getElementById("plan");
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
  const { examples, fragments } = state.options;
  box.innerHTML = `<fieldset><legend>new run</legend>
    <div class="row">
      <select id="example">${examples.map(n => `<option>${esc(n)}</option>`).join("")}</select>
      <input id="run-id" size="30" placeholder="run id" autocomplete="off">
      <button id="launch-check">check</button>
      <button id="launch-cancel">cancel</button>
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
          : `<p class="note">the check log is beside the launch record.</p>`);
      const go = document.getElementById("launch-go");
      if (go) go.addEventListener("click", () => doLaunch(false));
    } else {
      out.innerHTML = `<p class="ok">launched ${esc(args.run_id)}${result.pid ? `, pid ${result.pid}` : ""}</p>`;
      await load();
    }
  } catch (error) {
    out.innerHTML = `<p class="error">${esc(error.message)}</p>`;
  }
}

// --- views ------------------------------------------------------------------

function showView(name) {
  state.view = name;
  for (const button of document.querySelectorAll("nav button")) {
    button.setAttribute("aria-current", String(button.dataset.view === name));
  }
  document.getElementById("view-runs").hidden = name !== "runs";
  document.getElementById("view-tasks").hidden = name !== "tasks";
  document.getElementById("view-compare").hidden = name !== "compare";
  if (name === "tasks") {
    drawTasks();
    if (!state.tasks) api("api/tasks").then(data => { state.tasks = data.tasks; drawTasks(); })
      .catch(error => { document.getElementById("view-tasks").innerHTML =
        `<p class="error">${esc(error.message)}</p>`; });
  }
  if (name === "compare") drawCompare();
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
    state.runs = data.runs;
    state.sizes = data.sizes.on;
    state.canLaunch = !!data.can_launch;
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
});

measureHeader();
addEventListener("resize", measureHeader);
load();
setInterval(() => {
  if (document.hidden || state.view !== "runs") return;
  load();
  if (state.selected) openRun(state.selected);
}, 4000);
</script>
</body>
</html>
"""

__all__ = ["Catalog", "Service", "describe", "serve"]
