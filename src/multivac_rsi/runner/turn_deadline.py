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

#: Seconds after the session deadline at which a turn's processes are stopped.
STOP_ENV = "RSI_TURN_DEADLINE_STOP_S"
DEFAULT_STOP_S = 60.0
#: Seconds between SIGTERM and SIGKILL.
KILL_WAIT_S = 10.0

DEADLINE_ENV = "RSI_SESSION_DEADLINE_AT"

#: ``error_kind`` of a turn that the session deadline ended.
ERROR_KIND = "session_deadline"


class TurnDeadline(BaseException):
    """A turn was still running at the session (or budget) deadline.

    A BaseException, so an ``except Exception`` in the engine or in a callback
    it runs (``dsh_live_events`` counts callback errors that way) cannot turn
    the deadline into a retry. Its one handler is the DSH turn in
    ``runner.engines``, which names it.
    """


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


#: Max subprocess timeout (s) whose millisecond conversion stays <= INT32_MAX (2_147_483_647 ms) for Linux poll(2).
MAX_SUBPROCESS_TIMEOUT_S = 2_147_483


def safe_subprocess_timeout(limit: int | float | None) -> int | float | None:
    """Clamp subprocess timeouts below Linux ``poll(2)``'s ``INT32_MAX`` ms ceiling."""
    if limit is None:
        return None
    return min(limit, MAX_SUBPROCESS_TIMEOUT_S)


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


def stop_after_s(environ=None) -> float:
    """``RSI_TURN_DEADLINE_STOP_S`` (default 60): how long past the deadline a turn's processes live."""
    value = _finite((environ if environ is not None else os.environ).get(STOP_ENV))
    return DEFAULT_STOP_S if value is None or value < 0 else value


class ProcessStop:
    """Stop every process this one started once the deadline is ``stop_after_s`` behind.

    The alarm ends a turn only when the main thread gets back to Python and
    nothing on the way swallows it; an engine that waits on a process with a
    catch-all handler, or blocks in C, outlives it. So a thread stops the
    turn's processes instead: every descendant of the runner -- the engine's
    runtime started in an earlier turn included -- gets SIGTERM, and those
    still alive ``KILL_WAIT_S`` later get SIGKILL. The engine's wait then
    returns and the turn ends ``session_deadline`` (``fired``). A process that
    left the tree (setsid and re-parented) is not reached here; past the
    deadline the Gate answers its calls ``session_over``.
    """

    def __init__(self, environ=None, *, clock=time.time, interval_s: float = 1.0, root: int | None = None):
        self._environ = environ
        self._clock = clock
        self._interval = interval_s
        self._root = os.getpid() if root is None else root
        self._done = threading.Event()
        self._thread = None
        self.fired = False
        self.stopped: tuple[int, ...] = ()

    def __enter__(self):
        left = seconds_left(self._environ, self._clock)
        if left is not None:
            self._stop_at = self._clock() + left + stop_after_s(self._environ)
            self._thread = threading.Thread(target=self._watch, name="turn-deadline-stop", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        self._done.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        return False

    def _watch(self):
        while not self._done.wait(max(0.0, min(self._interval, self._stop_at - self._clock()))):
            if self._clock() >= self._stop_at:
                self._stop()
                return

    def _stop(self):
        from multivac_rsi.runner.turn_watch import descendants
        targets = sorted(descendants(self._root))
        if not targets:
            return
        self.fired = True
        self.stopped = tuple(targets)
        self._signal(targets, signal.SIGTERM)
        until = time.monotonic() + KILL_WAIT_S
        while time.monotonic() < until and not self._done.is_set():
            alive = [pid for pid in targets if _alive(pid)]
            if not alive:
                return
            time.sleep(0.1)
        self._signal([pid for pid in targets if _alive(pid)], signal.SIGKILL)

    @staticmethod
    def _signal(pids, signum):
        for pid in pids:
            try:
                os.kill(pid, signum)
            except OSError:
                pass


def _alive(pid: int) -> bool:
    """``pid`` exists and is not a zombie."""
    try:
        with open(f"/proc/{pid}/stat", encoding="ascii", errors="replace") as handle:
            return handle.read().rsplit(")", 1)[-1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


class FinishGraceWatch:
    """Interrupt an in-flight turn once a dynamic finish_request grace deadline passes.

    Unlike ``RSI_SESSION_DEADLINE_AT`` (known at turn start), an operator or
    upper-layer ``control/finish_request.json`` can arrive *during* a long
    single turn. Without an in-turn watch, ``own_loop`` only sees
    ``finish_requested`` after ``run_turn`` returns, letting a multi-hour
    tool loop keep burning tokens long past ``grace_s``.

    The watch waits ``poll_s`` before its first ``progress()`` read so fast
    turns (and unit tests with finite mock iterators) never incur extra reads.
    Once ``clock() >= finish_deadline_at``, it stops descendant processes
    (SIGTERM -> ``kill_wait_s`` -> SIGKILL) and, when no descendants exist on
    the main thread, raises :class:`TurnDeadline` via ``SIGALRM`` so
    in-process engines also unwind.
    """

    def __init__(
        self,
        progress,
        *,
        finish_at: float | None = None,
        clock=time.time,
        poll_s: float = 15.0,
        kill_wait_s: float = KILL_WAIT_S,
        root: int | None = None,
        stopper=None,
    ):
        self._progress = progress
        self.deadline_at: float | None = _finite(finish_at)
        self._clock = clock
        self._poll_s = float(poll_s)
        self._kill_wait_s = float(kill_wait_s)
        self._root = os.getpid() if root is None else root
        self._stopper = stopper
        self._done = threading.Event()
        self._sig_lock = threading.Lock()
        self._thread = None
        self._prev_sigalrm = None
        self._installed_sigalrm = False
        self.fired = False
        self.stopped: tuple[int, ...] = ()

    def __enter__(self):
        if self._progress is None or self._poll_s <= 0:
            return self
        if (
            self._stopper is None
            and hasattr(signal, "SIGALRM")
            and threading.current_thread() is threading.main_thread()
        ):
            def _on_alarm(signum, frame):
                if self.fired and not self._done.is_set():
                    raise TurnDeadline("turn interrupted at operator finish grace deadline")
                if callable(self._prev_sigalrm):
                    self._prev_sigalrm(signum, frame)
            with self._sig_lock:
                self._prev_sigalrm = signal.signal(signal.SIGALRM, _on_alarm)
                self._installed_sigalrm = True
        self._thread = threading.Thread(target=self._watch, name="finish-grace-watch", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._done.set()
        try:
            if self._thread is not None:
                self._thread.join(timeout=2)
        finally:
            with self._sig_lock:
                if self._installed_sigalrm:
                    try:
                        signal.signal(signal.SIGALRM, self._prev_sigalrm)
                    except Exception:
                        pass
                    self._installed_sigalrm = False
        return False

    def _poll_deadline(self) -> None:
        try:
            state = self._progress()
        except Exception:
            return
        if not isinstance(state, dict):
            return
        raw = state.get("finish_deadline_at")
        val = _finite(raw) if not isinstance(raw, bool) else None
        if val is not None:
            self.deadline_at = val if self.deadline_at is None else min(self.deadline_at, val)

    def _watch(self) -> None:
        while not self._done.is_set():
            now = self._clock()
            if self.deadline_at is not None:
                remaining = self.deadline_at - now
                if remaining <= 0:
                    self._trigger()
                    return
                wait_s = min(self._poll_s, remaining)
            else:
                wait_s = self._poll_s
            if self._done.wait(max(0.0, wait_s)):
                return
            self._poll_deadline()
            if self.deadline_at is not None and self._clock() >= self.deadline_at:
                self._trigger()
                return

    def _trigger(self) -> None:
        self.fired = True
        if self._stopper is not None:
            try:
                self._stopper()
            except Exception:
                pass
            return
        from multivac_rsi.runner.turn_watch import descendants
        targets = sorted(descendants(self._root))
        if targets:
            self.stopped = tuple(targets)
            ProcessStop._signal(targets, signal.SIGTERM)
            until = time.monotonic() + self._kill_wait_s
            while time.monotonic() < until and not self._done.is_set():
                if not any(_alive(pid) for pid in targets):
                    break
                time.sleep(0.1)
            if not self._done.is_set():
                ProcessStop._signal([pid for pid in targets if _alive(pid)], signal.SIGKILL)
        with self._sig_lock:
            if self._installed_sigalrm and not self._done.is_set():
                try:
                    os.kill(os.getpid(), signal.SIGALRM)
                except OSError:
                    pass
