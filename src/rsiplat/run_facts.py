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

import json
import time
from dataclasses import dataclass
from pathlib import Path

#: Journals whose mtime says a run is still doing something.
ACTIVITY = ("ledger.jsonl", "monitor_trajectory.jsonl", "gate_audit.jsonl")
#: How much of a journal's end the recent-events pane reads.
TAIL_BYTES = 256 * 1024
#: Events that carry an attempt's own score.
RESULT_EVENTS = ("eval.last_result", "last_result", "eval.attempt_completed")
#: Metric names an attempt's score may arrive under, in order of preference.
SCORE_KEYS = ("accuracy", "score", "mean_gap", "relative_gap")

_cache: dict = {}


def _load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def stream_lines(path: Path):
    """Every decodable JSON object of a journal, in order."""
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


def _cached(path: Path, label: str, compute):
    """Recompute a whole-journal pass only when that journal changed."""
    try:
        info = path.stat()
        key = (str(path), label, info.st_size, info.st_mtime)
    except OSError:
        return compute()
    if key not in _cache:
        if len(_cache) > 256:
            _cache.clear()
        _cache[key] = compute()
    return _cache[key]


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
        """What this run is, in one word, before any process check."""
        if self.released:
            return "released"
        if self.stop:
            return "stopped"
        if self.idle_s and self.idle_s < 900:
            return "active"
        return "finished"


def _span(run: Path) -> tuple:
    """First and last timestamp in the budget ledger."""
    def compute():
        first = last = None
        for row in stream_lines(run / "ledger.jsonl"):
            ts = _number(row.get("ts"))
            if ts is not None:
                first = first if first is not None else ts
                last = ts
        return first, last
    return _cached(run / "ledger.jsonl", "span", compute)


def _plain_scores(run: Path) -> tuple:
    """Attempt scores for a run with no layer above it, de-duplicated by attempt."""
    def compute():
        by_attempt: dict = {}
        for row in stream_lines(run / "monitor_trajectory.jsonl"):
            if row.get("event") not in RESULT_EVENTS:
                continue
            metrics = row.get("metrics") if isinstance(row.get("metrics"), dict) else {}
            value = _number(row.get("aggregate"))
            for key in SCORE_KEYS:
                if value is None:
                    value = _number(metrics.get(key))
            if value is not None:
                by_attempt[str(row.get("attempt_id"))] = value
        return tuple(by_attempt.values())
    return _cached(run / "monitor_trajectory.jsonl", "scores", compute)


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
    facts.stop = str(monitor.get("stop") or "")
    final = monitor.get("task_finalization") or {}
    facts.activations = tuple(item for item in (final.get("activations") or ()) if isinstance(item, dict))

    children = run / "children"
    facts.children = sum(1 for _ in children.iterdir()) if children.is_dir() else 0
    facts.pinned = (run / "control" / "storage_pin.json").is_file()
    facts.released = (run / "control" / "storage_release.json").is_file()
    facts.started, facts.ended = _span(run)
    times = [(run / name).stat().st_mtime for name in ACTIVITY if (run / name).exists()]
    facts.last_activity = max(times, default=0.0)
    return facts


def list_facts(runs_root: Path) -> list:
    """Every run directly under the runs root, newest activity first."""
    runs = sorted(path for path in Path(runs_root).iterdir() if path.is_dir())
    facts = [read_facts(run) for run in runs]
    facts.sort(key=lambda item: -(item.last_activity or 0.0))
    return facts


def counts(run: Path) -> dict:
    """Driver health and lease traffic over the run's whole journals."""
    def compute():
        tally = {"llm_request": 0, "llm": 0, "lease": 0, "turn_error": 0,
                 "driver_upstream_failure": 0, "refusal": 0}
        for row in stream_lines(run / "ledger.jsonl"):
            kind = str(row.get("kind") or "")
            if kind in tally:
                tally[kind] += 1
        for row in stream_lines(run / "monitor_trajectory.jsonl"):
            event = str(row.get("event") or "")
            if event in tally:
                tally[event] += 1
            elif "refus" in event:
                tally["refusal"] += 1
        return tally
    return _cached(run / "monitor_trajectory.jsonl", "counts", compute)


def budget(run: Path) -> dict:
    """What the run charged: wall from the furthest entry, gpu and tokens summed."""
    def compute():
        wall = gpu = tokens = 0.0
        for row in stream_lines(run / "ledger.jsonl"):
            wall = max(wall, _number(row.get("wall_s")) or 0.0)
            gpu += _number(row.get("gpu_s")) or 0.0
            tokens += _number(row.get("tokens")) or 0.0
        return {"wall_s": wall, "gpu_s": gpu, "tokens": tokens}
    return _cached(run / "ledger.jsonl", "budget", compute)


#: What a ledger entry's own ``data`` is worth saying, in reading order.
#:
#: A lease entry carries how long it waited and what it used, and those are the
#: only record of a lease a finished run keeps: ``control/compute_leases`` is an
#: empty directory once the run is over, and the live holdings live in the
#: running host's gateway rather than in any file.
SPENT = ("state", "role", "model", "reason", "error", "status",
         "queued_s", "provisioning_s", "usage", "exit_code", "run_id", "task_id")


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
        data = row.get("data") if isinstance(row.get("data"), dict) else {}
        about = []
        for name in SPENT:
            if name not in data:
                continue
            text = _render(data[name])
            if text:
                about.append((name, text[:FIELD_CHARS] + "\u2026"
                              if len(text) > FIELD_CHARS else text))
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


#: Where a run keeps its receipts. Two bounded subtrees rather than a walk of
#: the whole run, which also holds the Agent's workspace.
RECEIPT_ROOTS = ("final_evaluation", "heval")
#: What a receipt's metadata says about the scale of the number it carries.
SCALE = ("split", "instances", "score")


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
        for path in sorted(root.rglob("receipt.json")):
            payload = _load(path)
            if not isinstance(payload, dict):
                continue
            meta = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
            metrics = payload.get("metrics") if isinstance(payload.get("metrics"), dict) else {}
            where = path.parent.relative_to(run)
            out.append({
                "where": str(where),
                # The directory a receipt sits in is what it was for: a label
                # under final_evaluation, an attempt id under heval.
                "label": where.name,
                "final": base == "final_evaluation",
                "probe": "probe_evaluation" in where.parts,
                "adapter": str(payload.get("adapter") or ""),
                "evaluator": str(payload.get("evaluator_fingerprint") or ""),
                "metrics": {name: value for name, value in metrics.items()},
                "scale": [(name, _render(meta[name])) for name in SCALE if name in meta],
            })
    return out


def leases(run: Path) -> list:
    """Every lease this run is recorded as having held, oldest first.

    Read from the ledger because that is where a lease is written down. A
    finished run's ``control/compute_leases`` is empty, and what a *running*
    run holds right now is in its host's gateway, reachable only over the
    child-control channel, so no reader of files can answer that.
    """
    return [entry for entry in spend(run, limit=0) if entry["kind"] == "lease"]


def chart(run: Path) -> dict:
    """The Monitor's step chart for this run: attempts, effort, best-so-far, rationales.

    Reading it costs a pass over the submission audit, the trajectory and every
    ledger of the stack, so it is recomputed only when the run's own journals
    change. A run with no scored submission answers with its status, not an error.
    """
    def compute():
        from rsiplat.monitoring.curves import step_chart
        try:
            return step_chart(run)
        except (OSError, ValueError, KeyError, TypeError) as error:
            return {"status": "unavailable", "reason": f"{type(error).__name__}: {error}"}
    return _cached(run / "gate_audit.jsonl", "chart", compute)


def live_runs() -> set:
    """Run directories a controller process is working on right now.

    One /proc scan answers for the whole list, which is why the console asks for
    the set rather than for one run at a time.
    """
    from rsiplat.storage import selected_run_dirs
    try:
        return selected_run_dirs()
    except OSError:
        return set()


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
    """A stamp as local time, whether it arrived as seconds or as ISO text.

    The ledger writes seconds and the trajectory writes ``2026-11-06T03:07:44Z``,
    and one reader shows both, so the conversion belongs here rather than in
    each console.
    """
    stamp = _stamp(ts) if isinstance(ts, str) else ts
    return time.strftime(fmt, time.localtime(stamp)) if stamp else "-"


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


__all__ = ["ACTIVITY", "ENVELOPE", "FIELD_CHARS", "NOTABLE", "RECEIPT_ROOTS", "RunFacts",
           "SCALE", "SPENT", "ago", "budget", "chart", "clock", "counts", "highlights", "human",
           "leases", "list_facts", "live_runs", "narrative", "quiet_row", "read_facts",
           "receipts", "spend", "stream_lines", "tail_lines"]
