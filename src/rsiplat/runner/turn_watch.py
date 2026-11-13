"""A turn that stops making progress ends; it does not hold its lease in silence.

v02acc-g2-pi-epfl6-20261112a (pi, val_epfl6_single_pi): the Agent's last model
request settled at 16:29:17Z, no request was left open at the driver and no
Gate call came after 16:26:11Z -- and then nothing happened for ten hours
until an operator stopped the controller. The runner was still inside one pi
turn. That turn's only bound was ``RSI_TURN_TIMEOUT_S``, which the transport
sets to ``agent.timeout_s`` (1983600 s, 23 days), the session wrote heartbeats
only between turns, and the run had no inactivity bound, so nothing anywhere
was counting the silence.

So a turn is watched while it runs. Its progress is what its processes -- every
descendant of this runner, the engine and the tools it started -- visibly do:
bytes they read or write (a model response arriving, a tool's output, the
engine's own terminal output) or a real share of CPU. A turn that shows none
of it for ``RSI_TURN_INACTIVITY_S`` seconds has its processes stopped and ends
as an error of kind ``turn_inactive``, which the session loop reports as its
stop, so the run ends with a report instead of a killed transport.

A turn that does make progress puts a heartbeat line on the session's channel
(see :mod:`rsiplat.runner.session_liveness`), which is what lets the transport
apply its own, longer inactivity bound to a session whose turns run for hours.

Without ``/proc`` (not Linux) nothing can be observed and the watch does
nothing; the transport's bound and the wall still apply.
"""
from __future__ import annotations

import dataclasses
import os
import signal
import threading
import time
from typing import Callable, Mapping

ENV = "RSI_TURN_INACTIVITY_S"

#: ``error_kind`` of a turn the watch ended.
ERROR_KIND = "turn_inactive"

#: Share of one CPU over a sampling window that counts as working. An idle
#: engine waiting on a terminal read wakes for timers now and then; a tool
#: that computes uses most of a core.
CPU_SHARE = 0.05


def turn_inactivity_s(environ: Mapping[str, str] | None = None) -> int | None:
    """The configured turn bound in whole seconds; None when there is none."""
    raw = ((environ if environ is not None else os.environ).get(ENV) or "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value > 0 else None


def turn_bound_for(session_inactivity_s: int) -> int:
    """The runner's turn bound under a transport bound of ``session_inactivity_s``.

    Shorter, so that a silent turn is ended by the runner -- which still writes
    its report -- before the transport gives up on the whole session.
    """
    quiet = int(session_inactivity_s)
    return max(1, quiet - min(300, quiet // 4))


def _stat(pid: int) -> tuple[int, int] | None:
    """(parent pid, CPU ticks) of ``pid``."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as stream:
            data = stream.read()
    except OSError:
        return None
    fields = data[data.rfind(b")") + 2:].split()
    try:
        return int(fields[1]), int(fields[11]) + int(fields[12])
    except (IndexError, ValueError):
        return None


def _io(pid: int) -> int:
    """Bytes ``pid`` has read and written, through any file or socket."""
    total = 0
    try:
        with open(f"/proc/{pid}/io", "rb") as stream:
            for line in stream:
                if line.startswith((b"rchar:", b"wchar:")):
                    total += int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return 0
    return total


def descendants(root: int) -> dict[int, int]:
    """Every live descendant of ``root`` with its CPU ticks."""
    try:
        names = os.listdir("/proc")
    except OSError:
        return {}
    children: dict[int, list[int]] = {}
    ticks: dict[int, int] = {}
    for name in names:
        if not name.isdigit():
            continue
        stat = _stat(int(name))
        if stat is None:
            continue
        children.setdefault(stat[0], []).append(int(name))
        ticks[int(name)] = stat[1]
    found: dict[int, int] = {}
    pending = list(children.get(root, ()))
    while pending:
        pid = pending.pop()
        if pid in found:
            continue
        found[pid] = ticks.get(pid, 0)
        pending.extend(children.get(pid, ()))
    return found


def sample(root: int) -> dict[int, tuple[int, int]]:
    """{pid: (io bytes, CPU ticks)} for every descendant of ``root``."""
    return {pid: (_io(pid), cpu) for pid, cpu in descendants(root).items()}


def progressed(before: Mapping[int, tuple[int, int]], after: Mapping[int, tuple[int, int]],
               window_s: float, ticks_per_s: float) -> bool:
    """Whether the processes did anything between two samples."""
    if set(after) - set(before):
        return True  # something new was started
    cpu = 0
    for pid, (io, ticks) in after.items():
        io_before, ticks_before = before[pid]
        if io > io_before:
            return True
        cpu += max(0, ticks - ticks_before)
    return cpu >= CPU_SHARE * window_s * ticks_per_s


class TurnWatch:
    """Watch the runner's descendants for one turn; stop them when silent."""

    def __init__(self, bound_s: float, *, root: int | None = None,
                 beat: Callable[[], object] | None = None,
                 interval_s: float | None = None,
                 sampler: Callable[[int], Mapping[int, tuple[int, int]]] = sample,
                 clock: Callable[[], float] = time.monotonic,
                 kill: Callable[[int], None] | None = None):
        self.bound_s = float(bound_s)
        self.root = os.getpid() if root is None else root
        self.beat = beat
        self.interval_s = interval_s if interval_s is not None else min(5.0, max(0.2, self.bound_s / 10))
        self.sampler = sampler
        self.clock = clock
        self.kill = kill or (lambda pid: os.kill(pid, signal.SIGKILL))
        self.fired = False
        self.silent_s = 0.0
        self._baseline: frozenset = frozenset()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        try:
            self._ticks = float(os.sysconf("SC_CLK_TCK"))
        except (AttributeError, ValueError, OSError):
            self._ticks = 100.0

    def __enter__(self) -> "TurnWatch":
        # Processes that were already running before the turn (a Gate relay,
        # say) are the runner's, not the turn's: never counted, never stopped.
        try:
            self._baseline = frozenset(self.sampler(self.root))
        except Exception:
            self._baseline = frozenset()
        self._thread = threading.Thread(target=self._run, name="rsiplat-turn-watch", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(10)

    def _run(self) -> None:
        last = self.clock()
        before = None
        at = last
        while not self._stop.wait(self.interval_s):
            now = self.clock()
            try:
                after = {pid: value for pid, value in self.sampler(self.root).items()
                         if pid not in self._baseline}
            except Exception:
                after = {}
            if not after:
                # Nothing to observe: the turn is working in this process, or
                # between commands. No observation is not a verdict.
                last, before, at = now, None, now
                continue
            if before is None or progressed(before, after, max(now - at, 1e-6), self._ticks):
                last = now
                if self.beat is not None:
                    try:
                        self.beat()
                    except Exception:
                        pass
            before, at = after, now
            if now - last >= self.bound_s:
                self.fired = True
                self.silent_s = now - last
                for pid in after:
                    try:
                        self.kill(pid)
                    except (OSError, ProcessLookupError):
                        pass
                return


class WatchedHarness:
    """A harness whose every turn runs under a :class:`TurnWatch`."""

    def __init__(self, harness, bound_s: int, *, beat: Callable[[int], object] | None = None,
                 watch_factory: Callable[..., TurnWatch] = TurnWatch):
        self._harness = harness
        self._bound_s = int(bound_s)
        self._beat = beat
        self._watch_factory = watch_factory
        self._turns = 0

    def __getattr__(self, name):
        return getattr(self._harness, name)

    def run_turn(self, prompt: str, *, session_id: str | None = None):
        self._turns += 1
        turns = self._turns
        beat = (lambda: self._beat(turns)) if self._beat is not None else None
        watch = self._watch_factory(self._bound_s, beat=beat)
        error = None
        with watch:
            try:
                result = self._harness.run_turn(prompt, session_id=session_id)
            except Exception as raised:  # noqa: BLE001
                if not watch.fired:
                    raise
                result, error = None, raised
        if not watch.fired:
            return result
        from rsiplat.runner.harness import HarnessTurnResult
        said = getattr(result, "error", None) or (str(error) if error is not None else None)
        message = (f"turn made no progress for {int(watch.silent_s)} s (bound {self._bound_s} s): "
                   f"no output, I/O or CPU in any of its processes, so they were stopped")
        if said:
            message += "; the engine then reported: " + str(said)[:2000]
        if isinstance(result, HarnessTurnResult):
            return dataclasses.replace(result, status="error", error=message, error_kind=ERROR_KIND)
        return HarnessTurnResult(messages=(), status="error", error=message, error_kind=ERROR_KIND)


def watched(harness, environ: Mapping[str, str] | None = None, *, beat=None):
    """``harness`` under the configured turn bound, or unchanged without one."""
    bound = turn_inactivity_s(environ)
    if bound is None:
        return harness
    return WatchedHarness(harness, bound, beat=beat)
