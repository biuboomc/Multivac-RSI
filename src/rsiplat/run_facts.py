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

from rsiplat.eval_levels import OFFICIAL_RECEIPT_ROOTS
from rsiplat.loop_structure import CYCLE_ORDER, FRAMEWORK_OWNED_POSITION, Position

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
#:
#: ``scheduler_queue_s`` and ``boot_s`` are here because they are what says
#: *which* deadline ended a lease, and the pair above them does not.
#: ``queued_s``/``provisioning_s`` are the aggregate: a job the cluster never
#: placed reports a queue of almost nothing and the whole wait as provisioning,
#: so the aggregate alone reads as a machine that failed to boot. The split
#: says the truth -- 5s in the scheduler's queue against 3600s "coming up" --
#: and without it an operator cannot tell a slow boot from a job that was never
#: scheduled at all.
SPENT = ("state", "role", "model", "reason", "error", "status",
         "queued_s", "provisioning_s", "scheduler_queue_s", "boot_s",
         "usage", "exit_code", "run_id", "task_id")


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


#: Where a run keeps its receipts: the roots :mod:`rsiplat.eval_levels` declares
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
            })
    return out


#: The kinds under which a lease's outcome is written down.
#:
#: A lease that was held and released is ``lease``; one that never became ready
#: is ``infra_failure``. Both name the lease in ``ref``, and a reader that knew
#: only the first reported that a run which never got a machine had held no
#: lease at all -- which is the one case an operator most needs to see.
LEASE_KINDS = ("lease", "infra_failure")


def leases(run: Path) -> list:
    """Every lease outcome this run recorded, oldest first.

    Read from the ledger because that is where a lease is written down. A
    finished run's ``control/compute_leases`` is empty, and what a *running*
    run holds right now is in its host's gateway, reachable only over the
    child-control channel, so no reader of files can answer that.

    Both a held lease and a failed one are reported. ``queued_s`` against
    ``provisioning_s`` in a failed row says which deadline ended it: a job the
    cluster never gave a machine to reads as nearly no queue time and an hour
    of "coming up", because the gateway counts an unscheduled job as
    provisioning rather than as queueing.
    """
    return [entry for entry in spend(run, limit=0)
            if entry["kind"] in LEASE_KINDS and entry["ref"].startswith("lease-")]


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

    def compute():
        started = finished = None
        replacements: list = []
        patches: list = []
        steps: list = []
        for row in stream_lines(run / "monitor_trajectory.jsonl"):
            event = str(row.get("event") or "")
            if event == "loop_started":
                started = started if started is not None else row
            elif event == "loop_finished":
                finished = row
            elif event == "loop_structure_patched":
                patches.append({
                    "round": _number(row.get("round")),
                    "version": str(row.get("version") or ""),
                    "parent": str(row.get("parent") or ""),
                    "author": str(row.get("author") or ""),
                    "when": clock(row.get("ts"), "%m-%d %H:%M:%S"),
                    "ops": [str(op) for op in (row.get("ops") or ())]})
            elif event == "loop_structure_replaced":
                replacements.append({
                    "round": _number(row.get("round")),
                    "version": str(row.get("version") or ""),
                    "depth": _number(row.get("depth")),
                    "when": clock(row.get("ts"), "%m-%d %H:%M:%S"),
                    "operations": [str(name) for name in (row.get("operations") or ())]})
            elif event in STEP_EVENTS:
                place = _place(row.get("step"))
                if place is None:
                    continue
                lap, position, index, nested = place
                framework = event == "loop_framework_evaluation"
                steps.append({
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

    return _cached(run / "monitor_trajectory.jsonl", "cycle", compute)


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


__all__ = ["ACTIVITY", "CYCLE_LENGTH", "ENVELOPE", "FIELD_CHARS", "FRAMEWORK_STEP", "NOTABLE",
           "EVALUATOR_RECEIPT", "HELD_OUT_ROOTS", "MEASURED", "RECEIPT_ROOTS", "RunFacts",
           "SCALE", "SPENT", "STEPPED", "STEP_EVENTS", "VACANCIES",
           "ago", "budget", "chart", "clock", "counts", "cycle", "highlights", "human",
           "leases", "LEASE_KINDS", "list_facts", "live_runs", "narrative", "quiet_row", "read_facts",
           "receipts", "spend", "stream_lines", "tail_lines"]
