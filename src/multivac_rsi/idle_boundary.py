"""When a session has stopped making progress: the idle boundary.

tasr26-layer3-formal-20261128b's base Agent submitted its tenth attempt at
21:43:32Z and then took at least 1432 turns over 9.7 h, every one reading
``eval status``, finding that no operator had asked to finish, and writing
itself the same next prompt. The two layers above it waited the whole time in
``layer.await``: a boundary opened only when an attempt finished, so an Agent
that stopped submitting silenced the stack it was the bottom of.

:class:`IdleTracker` reads the progress the base run already reports after
every turn and says when the session has become *idle* under the policy's
:class:`~multivac_rsi.iteration_stop.IdleBound`:

* **progress** is an accepted submit, an evaluation finishing (scored or not),
  or one of the Agent's own training or inference jobs finishing. Each restarts
  the turn and time count and clears the reports already made.
* a **hand-down** installed from above restarts the count but clears nothing:
  a layer that answers every report with another tweak still ends a run whose
  Agent never submits again.
* while an evaluation or an Agent job is **running** nothing is idle -- a 2.3 h
  pKa attempt is work, and the Agent polling it is waiting on it.
* before the **first accepted submit** nothing is idle either: exploring takes
  as long as it takes, and the session's own clock bounds it.

A refused submit (the same-payload gate, a budget) is none of these. It is
counted, because "the Agent tried to resubmit attempt 3" is exactly what the
layer above should read, but it does not reset anything.

``turns`` counted turns *and* ``seconds`` of wall time give an idle report, and
the count starts again; after ``boundaries`` reports with no progress the next
one is ``plateau`` instead, which ends the session. The state is written to
``control/idle_state.json`` on every turn, so a revived run carries its count
on rather than starting the bound over; the window itself restarts at the
revive, so the time the run was down does not count as idle. The file is the
only record of the count: when it is missing, a revived run starts the count,
reports included, from zero (at most ``boundaries`` more windows).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from multivac_rsi.iteration_stop import IdleBound
from multivac_rsi import legacy_identifiers

STATE_FILE = ("control", "idle_state.json")
SCHEMA = "multivac_rsi.idle_state.v1"


def _count(mapping: Any, key: str) -> int:
    value = mapping.get(key) if isinstance(mapping, Mapping) else None
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


#: The statuses of an evaluation still going (``EvalBroker.attempt_status``).
UNDER_WAY = ("pending", "queued", "running", "starting")


def _under_way(evaluations: list) -> int:
    """How many of ``eval.status``'s evaluations are still going.

    Not the length of the list: the broker keeps a finished evaluation in it
    (``EvalBroker._pending_evaluations``, ``finalized``), so on main ecd7b99a a
    session that had submitted once was "running" for the rest of its life and
    never idle (tasr26idlesmoke-20261129m ended with ``running: 12`` while
    ``submissions.running`` was 0).
    """
    return sum(1 for item in evaluations if isinstance(item, Mapping)
               and (item.get("terminal") is False or str(item.get("status") or "").lower() in UNDER_WAY))


def progress_marks(status: Mapping[str, Any], jobs: Mapping[str, Any] | None = None) -> dict[str, int]:
    """The counts the tracker compares, read from an ``eval.status`` reply.

    ``jobs`` is the Agent's own job activity (``{"active", "finished"}``); the
    reply's own ``agent_jobs`` is used when it is not given.
    """
    submissions = status.get("submissions") if isinstance(status.get("submissions"), Mapping) else {}
    jobs = jobs if jobs is not None else (status.get("agent_jobs") or {})
    pending = status.get("evaluations") if isinstance(status.get("evaluations"), list) else []
    submitted, refused = _count(submissions, "submitted"), _count(submissions, "refused")
    return {"accepted": max(0, submitted - refused),
            "refused": refused,
            "finished": _count(submissions, "completed") + _count(submissions, "failed")
                        or _count(status, "completed_attempts"),
            "running": max(_count(submissions, "running"), _under_way(pending)),
            "jobs_active": _count(jobs, "active"),
            "jobs_finished": _count(jobs, "finished")}


class IdleTracker:
    """One base run's idle count, fed once per Agent turn (:meth:`observe`)."""

    def __init__(self, bound: IdleBound, path: Path | None = None, *,
                 clock: Callable[[], float] | None = None):
        # Read at each call, not bound here, so the wall clock is the one in force.
        self.bound, self.path, self.clock = bound, path, clock or (lambda: time.time())
        self.marks: dict[str, int] | None = None
        self.marker: Any = None
        self.last_progress_ts: float | None = None
        self.last_progress_kind: str | None = None
        self.idle_turns = 0
        #: Idle reports made since the last progress: what ``boundaries`` bounds.
        self.reports = 0
        self.restored = False
        if path is not None and path.is_file():
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                saved = None
            if isinstance(saved, dict) and legacy_identifiers.current(saved.get("schema")) == SCHEMA:
                self.marks = saved.get("marks")
                self.marker = saved.get("marker")
                self.last_progress_ts = saved.get("last_progress_ts")
                self.last_progress_kind = saved.get("last_progress_kind")
                self.idle_turns = int(saved.get("idle_turns") or 0)
                self.reports = int(saved.get("reports") or 0)
                self.restored = True
                # The time the run was down is not idle time: the window starts
                # again at the revive, and the reports already made stand.
                self.last_progress_ts, self.idle_turns = self.clock(), 0

    def state(self) -> dict[str, Any]:
        return {"schema": SCHEMA, "bound": self.bound.to_dict(), "marks": self.marks, "marker": self.marker,
                "last_progress_ts": self.last_progress_ts, "last_progress_kind": self.last_progress_kind,
                "idle_turns": self.idle_turns, "reports": self.reports}

    def _save(self) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(json.dumps(self.state(), indent=2), encoding="utf-8")
            temporary.replace(self.path)
        except OSError:
            # The count is still kept in memory; losing the file costs a revive
            # its place in the bound, never this run's turn.
            pass

    def facts(self, now: float) -> dict[str, Any]:
        """What an idle report says, for the layer above and the journal."""
        since = self.last_progress_ts if self.last_progress_ts is not None else now
        marks = self.marks or {}
        return {"idle_turns": self.idle_turns, "idle_seconds": round(now - since),
                "since_ts": since, "last_progress_kind": self.last_progress_kind,
                "reports": self.reports, "reports_allowed": self.bound.boundaries,
                "accepted_submits": marks.get("accepted", 0), "refused_submits": marks.get("refused", 0),
                "bound": self.bound.to_dict()}

    def observe(self, status: Mapping[str, Any], *, jobs: Mapping[str, Any] | None = None,
                marker: Any = None) -> dict[str, Any]:
        """One turn ended. ``{"verdict": "none" | "idle" | "plateau", ...}``.

        ``marker`` identifies what was last handed down to this run (its
        harness and loop versions); a change is a hand-down.
        """
        now = self.clock()
        marks = progress_marks(status, jobs)
        try:
            return self._observe(now, marks, marker)
        finally:
            self._save()

    def hand_down(self, marker: Any) -> bool:
        """The layer above released this run; ``marker`` is what it now runs.

        A changed marker is a hand-down, and the count restarts at the release
        rather than at the end of the next turn. True when it was one.
        """
        if marker == self.marker:
            return False
        self.marker = marker
        if self.marks is not None:
            self.last_progress_ts, self.last_progress_kind = self.clock(), "hand_down"
            self.idle_turns = 0
        self._save()
        return self.marks is not None

    def _observe(self, now: float, marks: dict[str, int], marker: Any) -> dict[str, Any]:
        previous, self.marks = self.marks, marks
        handed_down = previous is not None and marker != self.marker
        self.marker = marker
        if previous is None:
            self.last_progress_ts, self.last_progress_kind = now, "session_start"
            return {"verdict": "none"}
        kind = ("submit" if marks["accepted"] > previous.get("accepted", 0) else
                "evaluation_finished" if marks["finished"] > previous.get("finished", 0) else
                "agent_job_finished" if marks["jobs_finished"] > previous.get("jobs_finished", 0) else None)
        if kind is not None:
            self.last_progress_ts, self.last_progress_kind = now, kind
            self.idle_turns, self.reports = 0, 0
            return {"verdict": "none"}
        if handed_down:
            # Restarts the count; the reports already made stand.
            self.last_progress_ts, self.last_progress_kind = now, "hand_down"
            self.idle_turns = 0
            return {"verdict": "none"}
        if marks["accepted"] == 0 or marks["running"] or marks["jobs_active"]:
            # Before the first accepted submit, or while something runs: not idle.
            self.last_progress_ts = now
            self.idle_turns = 0
            return {"verdict": "none"}
        self.idle_turns += 1
        since = self.last_progress_ts if self.last_progress_ts is not None else now
        if self.idle_turns < self.bound.turns or now - since < self.bound.seconds:
            return {"verdict": "none"}
        if self.reports >= self.bound.boundaries:
            return {"verdict": "plateau", "facts": self.facts(now)}
        self.reports += 1
        facts = self.facts(now)
        # The next report needs a whole new window of turns and time.
        self.idle_turns, self.last_progress_ts = 0, now
        return {"verdict": "idle", "facts": facts}


__all__ = ["IdleTracker", "STATE_FILE", "progress_marks"]
