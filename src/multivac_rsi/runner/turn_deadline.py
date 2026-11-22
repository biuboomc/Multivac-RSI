"""A turn ends by the session deadline, so the runner can still report.

The Agent transport sets ``RSI_SESSION_DEADLINE_AT`` a grace period before the
Host's exec limit, and the loops stop there -- but only between turns. In
mrr-epfl6-20261111b (dsh) a single turn was still running at the exec limit:
the ssh exec was killed after 3570 s (rc 124), the runner's ``finally`` never
ran, and the run had no report, no trace and no checkpoint. A turn's timeout
was RSI_TURN_TIMEOUT_S (3600), longer than the whole session, and the DSH SDK
turn had no wall bound at all.

So each turn is bounded by the time left before the deadline: a CLI engine's
subprocess limit is capped (:func:`capped_limit`), and a turn that runs in
this process, like the DSH SDK's, is interrupted there
(:func:`raise_at_deadline`). The grace period after the deadline is the
margin the runner keeps to export its evidence and report.
"""
from __future__ import annotations

import json
import math
import os
import signal
import threading
import time
from contextlib import contextmanager

DEADLINE_ENV = "RSI_SESSION_DEADLINE_AT"

#: ``error_kind`` of a turn that the session deadline ended.
ERROR_KIND = "session_deadline"


class TurnDeadline(Exception):
    """A turn was still running at the session (or budget) deadline."""


#: The Host's runtime configuration, whose ``run_deadline_at`` is the session's
#: budget deadline: the run's wall deadline less ``final_reserve_s``.
RUNTIME_ENV = "RSI_AGENT_RUNTIME_CONFIG"


def _finite(value) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def budget_deadline_at(environ=None) -> float | None:
    """The run budget's deadline for this session (``run_deadline_at``), if the Host gave one."""
    raw = (environ if environ is not None else os.environ).get(RUNTIME_ENV)
    if not raw:
        return None
    try:
        runtime = json.loads(raw)
    except ValueError:
        return None
    return _finite(runtime.get("run_deadline_at")) if isinstance(runtime, dict) else None


def seconds_left(environ=None, clock=time.time) -> float | None:
    """Seconds until the earlier of the session deadline and the budget deadline; None without either.

    The budget deadline counts here too, not only between turns: in
    inb-e4-epfl6-20261112b one turn ran 37 min past ``run_deadline_at`` (the
    run's wall less its final reserve), into the time kept for the final
    evaluation, which was then refused for an exhausted evaluator budget.
    """
    environ = environ if environ is not None else os.environ
    found = [value for value in (_finite((environ.get(DEADLINE_ENV) or "").strip() or None),
                                 budget_deadline_at(environ)) if value is not None]
    if not found:
        return None
    return max(0.0, min(found) - clock())


def capped_limit(limit: int | None, environ=None, clock=time.time) -> int | None:
    """``limit`` (None: unbounded) capped to the whole seconds left, at least one."""
    left = seconds_left(environ, clock)
    if left is None:
        return limit
    cap = max(1, math.ceil(left))
    return cap if limit is None or limit <= 0 else min(int(limit), cap)


@contextmanager
def raise_at_deadline(environ=None, clock=time.time, repeat_s: float = 5.0):
    """Raise :class:`TurnDeadline` in this thread when the session deadline passes.

    It is raised again every ``repeat_s`` seconds until the block ends, so code
    that swallows one exception cannot keep the turn running. Only the main
    thread can take the signal; elsewhere, and without a deadline, this does
    nothing.
    """
    left = seconds_left(environ, clock)
    if (left is None or not hasattr(signal, "setitimer")
            or threading.current_thread() is not threading.main_thread()):
        yield
        return

    def fire(signum, frame):
        raise TurnDeadline("turn was still running at the session deadline")

    previous = signal.signal(signal.SIGALRM, fire)
    signal.setitimer(signal.ITIMER_REAL, max(left, 0.001), repeat_s)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
