"""The runs console: list a site's runs in a terminal, watch one, reclaim its space.

This is the interactive front end of ``rsiplat.storage``, and is not the Monitor
console (``rsiplat.monitoring.server``), which serves one run's curves over HTTP.

One screen lists every run with what drove it, what it scored and what it holds;
Enter watches one the way ``top`` watches processes; ``d`` releases one the way
``ncdu`` deletes a directory -- except that releasing goes through
``rsiplat.storage``, which refuses a pinned run, a run whose controller is alive,
and a run whose evidence changed within the quiet period, and which knows that a
frozen payload shared with other runs comes back only once nothing links it.

Sizes arrive while you read: measuring a full volume takes minutes, so the list
appears at once and each run's bytes land as they are counted. ``size`` is what
the run holds; ``reclaim`` is what releasing it would actually free, and it stays
a dash until the whole volume has been attributed -- those two numbers differ by
however much the run shares with its neighbours.

Nothing is removed without a confirmation typed here, and deleting a run asks for
its name in full.

usage: python -m rsiplat.runs            # both roots from the site profile
       python -m rsiplat.runs --runs-root RUNS --store STORE
"""

from __future__ import annotations

import argparse
import curses
import hashlib
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

from rsiplat import storage
from rsiplat.run_facts import (RunFacts, ago, budget, clock, counts, human, list_facts, live_runs,
                               read_facts, tail_lines)

REFRESH_MS = 1000
#: Sort orders the list cycles through.
ORDERS = ("activity", "size", "name", "scores")
#: Where a finished scan leaves its numbers for the next console.
CACHE_HOME = Path(os.environ.get("XDG_CACHE_HOME") or "~/.cache").expanduser() / "rsiplat"


def site_roots(site: Path | None = None) -> tuple:
    """This site's runs root and object store, as its own profile records them.

    A site profile is local to its deployment and is not committed, so the
    committed template is skipped: it carries placeholder values on purpose.
    """
    profiles = [site] if site else [path for path in sorted((Path(__file__).parents[2]
                                                             / "examples" / "sites").glob("*.json"))
                                    if path.name != "example.json"]
    for profile in profiles:
        try:
            values = json.loads(Path(profile).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        runs_root = values.get("runs_root")
        rsi_root = (values.get("values") or {}).get("rsi_root")
        if runs_root and rsi_root:
            # The store is where every run config puts it: {site:rsi_root}/artifact_objects.
            return Path(runs_root), Path(rsi_root) / "artifact_objects"
    return None, None


def cache_path(runs_root: Path, store: Path) -> Path:
    """One cache file per (runs root, store) pair."""
    key = hashlib.sha256(f"{Path(runs_root).resolve()}\0{Path(store).resolve()}".encode()).hexdigest()
    return CACHE_HOME / f"sizes-{key[:16]}.json"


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

    def __init__(self, runs_root: Path, store: Path, *, cache: Path | None = None):
        super().__init__(daemon=True)
        self.runs_root, self.store = Path(runs_root), Path(store)
        self.cache = cache
        self.lock = threading.Lock()
        self.total: dict[str, int] = {}
        self.reclaim: dict[str, int] = {}
        self.store_summary: dict = {}
        self.done = 0
        self.planned = 0
        self.indexed = False
        self.error = ""
        self.finished = False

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
        except OSError as error:
            with self.lock:
                self.error = str(error)
        finally:
            with self.lock:
                self.finished = True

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


def put(window, y: int, x: int, text: str, attr: int = 0) -> None:
    """Write clipped to the window; the bottom-right cell would otherwise raise."""
    height, width = window.getmaxyx()
    if not 0 <= y < height or x >= width:
        return
    try:
        window.addnstr(y, x, text, max(0, width - x - 1), attr)
    except curses.error:
        pass


def score_text(facts: RunFacts) -> str:
    if not facts.scores:
        return "0"
    if len(facts.scores) == 1:
        return f"1 @{facts.scores[0]:.4g}"
    return f"{len(facts.scores)} {min(facts.scores):.4g}…{max(facts.scores):.4g}"


class Console:
    """The screen, its selection, and the actions reachable from it."""

    def __init__(self, runs_root: Path, store: Path, *, quiet_s: float, cache: Path | None = None):
        self.runs_root, self.store = Path(runs_root), Path(store)
        self.quiet_s = quiet_s
        self.cache = cache
        self.remembered = load_sizes(cache) if cache else {}
        self.facts: list[RunFacts] = []
        self.live: set = set()
        self.order = "activity"
        self.filter = ""
        self.cursor = 0
        self.offset = 0
        self.message = ""
        self.scan: SizeScan | None = None
        self.reload()

    # Data ------------------------------------------------------------------

    def reload(self) -> None:
        self.facts = list_facts(self.runs_root)
        self.live = live_runs()
        # Start from what the last scan measured, so the columns are not empty
        # for the tens of minutes a fresh pass over a full volume takes.
        for item in self.facts:
            item.total_bytes = (self.remembered.get("total") or {}).get(item.name)
            item.reclaim_bytes = (self.remembered.get("reclaim") or {}).get(item.name)
        if self.scan is None or self.scan.finished:
            self.scan = SizeScan(self.runs_root, self.store, cache=self.cache)
            self.scan.start()
        self.resort()

    def resort(self) -> None:
        if self.scan:
            self.scan.apply_to(self.facts)
        keys = {
            "activity": lambda item: -(item.last_activity or 0.0),
            "size": lambda item: -(item.total_bytes if item.total_bytes is not None else -1),
            "name": lambda item: item.name,
            "scores": lambda item: (-len(item.scores), item.name),
        }
        self.facts.sort(key=keys[self.order])

    @property
    def shown(self) -> list[RunFacts]:
        if not self.filter:
            return self.facts
        needle = self.filter.lower()
        return [item for item in self.facts
                if needle in item.name.lower() or needle in item.task.lower()
                or needle in item.model.lower()]

    @property
    def selected(self) -> RunFacts | None:
        rows = self.shown
        return rows[self.cursor] if 0 <= self.cursor < len(rows) else None

    def is_live(self, facts: RunFacts) -> bool:
        return facts.path.resolve() in self.live

    # Drawing ---------------------------------------------------------------

    def draw_list(self, window) -> None:
        window.erase()
        height, width = window.getmaxyx()
        rows = self.shown
        usage = shutil.disk_usage(self.store)
        store = (self.scan.summary() if self.scan else {}) or (self.remembered.get("store") or {})
        head = (f"{len(self.facts)} runs · volume {human(usage.total)} used {human(usage.used)} "
                f"free {human(usage.free)}")
        if store.get("bytes"):
            head += f" · store {human(store['bytes'])}"
            if "unlinked_bytes" in store:
                head += f" (unlinked {human(store['unlinked_bytes'])})"
        progress = self.scan.progress() if self.scan else ""
        measured_at = self.remembered.get("measured_at")
        if progress and measured_at:
            head += f" · sizes {ago(time.time() - measured_at)} old · {progress}"
        elif progress:
            head += " · " + progress
        put(window, 0, 0, head.ljust(width - 1), curses.A_REVERSE)
        columns = (f"{'run':<34}{'task':<22}{'driver':<26}{'L':>2} {'state':<9}"
                   f"{'started':<13}{'h':>5} {'scored':<16}{'size':>7}{'reclaim':>9}")
        put(window, 1, 0, columns, curses.A_BOLD)

        body = max(1, height - 4)
        self.cursor = max(0, min(self.cursor, max(0, len(rows) - 1)))
        self.offset = max(min(self.offset, self.cursor), self.cursor - body + 1, 0)
        for line, item in enumerate(rows[self.offset:self.offset + body]):
            state = "running" if self.is_live(item) else item.state
            marks = ("P" if item.pinned else "") + ("R" if item.released else "")
            hours = f"{item.hours:.1f}" if item.hours is not None else "-"
            text = (f"{item.name[:33]:<34}{item.task[:21]:<22}"
                    f"{(item.harness + '/' + item.model)[:25]:<26}{item.layers:>2} "
                    f"{(state + marks)[:8]:<9}{clock(item.started):<13}{hours:>5} "
                    f"{score_text(item)[:15]:<16}{human(item.total_bytes):>7}"
                    f"{human(item.reclaim_bytes):>9}")
            attr = curses.A_REVERSE if self.offset + line == self.cursor else 0
            if self.is_live(item):
                attr |= curses.A_BOLD
            put(window, line + 2, 0, text, attr)

        footer = self.message or ("enter watch · d release · p pin · g collect store · s sort:"
                                  + self.order + " · / filter · r reload · q quit")
        put(window, height - 1, 0, footer[:width - 1].ljust(width - 1), curses.A_REVERSE)
        window.noutrefresh()

    def draw_run(self, window, facts: RunFacts) -> None:
        window.erase()
        height, width = window.getmaxyx()
        live = self.is_live(facts)
        tally = counts(facts.path)
        charged = budget(facts.path)
        put(window, 0, 0, f"{facts.name}".ljust(width - 1), curses.A_REVERSE)
        line = 2
        for text in (
            f"task     {facts.task}",
            f"driver   {facts.harness} / {facts.model}   layers {facts.layers}"
            + (f"   children {facts.children}" if facts.children else ""),
            f"state    {'running' if live else facts.state}"
            + (f" ({facts.stop})" if facts.stop else "")
            + f"   idle {ago(facts.idle_s)}"
            + ("   pinned" if facts.pinned else "") + ("   released" if facts.released else ""),
            f"window   {clock(facts.started)} → {clock(facts.ended)}"
            + (f"   {facts.hours:.1f}h" if facts.hours is not None else ""),
            f"charged  wall {charged['wall_s'] / 3600:.1f}h   gpu {charged['gpu_s'] / 3600:.1f}h"
            f"   tokens {charged['tokens']:,.0f}",
            f"calls    {tally['llm_request']} requests   {tally['llm']} answers"
            f"   {tally['turn_error']} turn_error   {tally['driver_upstream_failure']} upstream_failure"
            f"   {tally['refusal']} refusals",
            f"holds    {human(facts.total_bytes)}   reclaim on release {human(facts.reclaim_bytes)}",
        ):
            put(window, line, 2, text)
            line += 1

        line += 1
        put(window, line, 2, "rounds", curses.A_BOLD)
        line += 1
        for item in facts.rounds[-8:]:
            score = item.get("score")
            put(window, line, 4, f"{item.get('round', '?'):>3}  {item.get('at', '') or '':<22}"
                                 f"{score if score is None else format(score, '.6g'):<12}"
                                 f"{str(item.get('changed_surface') or '')[:width - 46]}")
            line += 1
        if not facts.rounds:
            put(window, line, 4, "none")
            line += 1

        if facts.activations:
            line += 1
            put(window, line, 2, "layer activations", curses.A_BOLD)
            line += 1
            for item in facts.activations[-5:]:
                decision = item.get("decision") or {}
                put(window, line, 4, f"{str(item.get('id') or ''):<6}{str(item.get('kind') or ''):<7}"
                                     f"{str(decision.get('kind') or ''):<8}"
                                     f"{str(decision.get('note') or '')[:width - 32]}")
                line += 1

        line += 1
        put(window, line, 2, "recent", curses.A_BOLD)
        line += 1
        room = height - line - 2
        if room > 0:
            for row in tail_lines(facts.path / "ledger.jsonl", limit=room):
                put(window, line, 4, f"{clock(row.get('ts'), '%H:%M:%S'):<10}"
                                     f"{str(row.get('kind') or ''):<14}{str(row.get('note') or '')[:width - 32]}")
                line += 1
                if line >= height - 2:
                    break

        footer = self.message or "d release · p pin · r reload · q back"
        put(window, height - 1, 0, footer[:width - 1].ljust(width - 1), curses.A_REVERSE)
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
            window.nodelay(True)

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

    def pin(self, facts: RunFacts) -> None:
        try:
            storage.pin(facts.path, remove=facts.pinned)
        except (storage.StorageError, OSError) as error:
            self.message = f"refused: {error}"
            return
        self.message = ("unpinned " if facts.pinned else "pinned ") + facts.name
        facts.pinned = not facts.pinned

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
        curses.curs_set(0)
        window.nodelay(True)
        window.timeout(REFRESH_MS)
        watching: RunFacts | None = None
        while True:
            if watching is not None:
                self.draw_run(window, watching)
            else:
                self.resort()
                self.draw_list(window)
            curses.doupdate()
            key = window.getch()
            if key == -1:
                if watching is not None:
                    refreshed = read_facts(watching.path) if watching.path.is_dir() else None
                    if refreshed is None:
                        watching = None
                    else:
                        refreshed.total_bytes, refreshed.reclaim_bytes = (watching.total_bytes,
                                                                         watching.reclaim_bytes)
                        watching = refreshed
                        self.live = live_runs()
                continue
            self.message = ""
            if key in (ord("q"), 27):
                if watching is not None:
                    watching = None
                    continue
                return
            if key == curses.KEY_RESIZE:
                continue
            if watching is not None:
                if key == ord("d"):
                    self.release(window, watching)
                    if not watching.path.is_dir():
                        watching = None
                elif key == ord("p"):
                    self.pin(watching)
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
                watching = self.selected
            elif key == ord("s"):
                self.order = ORDERS[(ORDERS.index(self.order) + 1) % len(ORDERS)]
            elif key == ord("/"):
                self.filter = self.ask(window, "filter:")
                self.cursor = 0
            elif key == ord("r"):
                self.reload()
            elif key == ord("g"):
                self.collect(window)
            elif key == ord("p") and self.selected:
                self.pin(self.selected)
            elif key == ord("d") and self.selected:
                self.release(window, self.selected)
            self.cursor = max(0, min(self.cursor, max(0, len(self.shown) - 1)))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-root", help="default: the site profile's runs_root")
    parser.add_argument("--store", help="default: the site profile's rsi_root/artifact_objects")
    parser.add_argument("--site", help="a site profile to read the roots from")
    parser.add_argument("--quiet-s", type=float, default=3600.0,
                        help="a run whose evidence changed this recently is not released")
    parser.add_argument("--list", action="store_true",
                        help="print the table once and exit, instead of opening the console")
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
    if args.list:
        live = live_runs()
        print(f"{'run':<36}{'task':<24}{'driver':<28}{'L':>2} {'state':<10}{'started':<13}"
              f"{'h':>6} scored")
        for item in list_facts(runs_root):
            hours = f"{item.hours:.1f}" if item.hours is not None else "-"
            state = "running" if item.path.resolve() in live else item.state
            print(f"{item.name[:35]:<36}{item.task[:23]:<24}"
                  f"{(item.harness + '/' + item.model)[:27]:<28}{item.layers:>2} "
                  f"{state:<10}{clock(item.started):<13}{hours:>6} {score_text(item)}")
        return 0
    console = Console(runs_root, store, quiet_s=args.quiet_s, cache=cache_path(runs_root, store))
    curses.wrapper(console.loop)
    return 0


if __name__ == "__main__":
    sys.exit(main())
