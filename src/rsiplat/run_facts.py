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
    return time.strftime(fmt, time.localtime(ts)) if ts else "-"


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


__all__ = ["ACTIVITY", "RunFacts", "ago", "budget", "chart", "clock", "counts", "human",
           "list_facts", "live_runs", "read_facts", "stream_lines", "tail_lines"]
