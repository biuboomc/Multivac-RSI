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

**Waiting on the platform is progress.** v02cua-osworld-smoke-20261115e (dsh):
the Agent submitted a candidate at 08:02:42Z and started ``multivac-rsi eval wait``
as a background job, then polled ``eval attempt-status`` every ten minutes
while the evaluation ran for 94 minutes. The wait process blocked on its Gate
socket -- no bytes, no CPU -- and was the only process the watch could see:
dsh runs in the runner process itself, so its model calls are invisible here,
and each status poll started and ended between two samples. At 08:57:45Z,
3300 s after the wait started, the watch stopped it; the turn carried on and
ended with ``turn_inactive`` at 09:37Z. So before the watch fires it asks the
Gate (``gate.activity``, :meth:`multivac_rsi.agent_gate.AgentGateServer.activity`):
an Agent call the Gate is still serving, or an evaluation of this session
still queued or running, suspends the clock; a call that started or ended
``last_call_age_s`` ago moves the last progress there. Only a turn with no
process progress, no Gate call within the bound and nothing in flight is
stopped. A Gate that cannot answer is no evidence of progress.

A turn that does make progress puts a heartbeat line on the session's channel
(see :mod:`multivac_rsi.runner.session_liveness`), which is what lets the transport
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


#: How long the watch waits for the Gate's answer before taking none.
GATE_PROBE_TIMEOUT_S = 30.0


#: Statuses that end an evaluation, for a reply that does not say ``terminal``.
_ENDED = frozenset({"completed", "failed", "cancelled", "rejected"})


def _in_flight(entry: object) -> bool:
    """Whether one ``eval.status`` evaluation is still going.

    The broker says so itself (``terminal``); a reply without it is read by
    status, where a rejected receipt is over too -- it was counted in flight
    for the rest of the session before.
    """
    if not isinstance(entry, Mapping):
        return False
    if "terminal" in entry:
        return entry.get("terminal") is False
    return str(entry.get("status") or "").lower() not in _ENDED


def gate_activity_probe(environ: Mapping[str, str] | None = None) -> Callable[[], Mapping] | None:
    """Read the Agent's activity from its Gate; None when the turn has no Gate.

    The endpoint is read at each call, so a worker relay installed after the
    watch was built is the one asked. A Gate that predates ``gate.activity``
    is asked ``eval.status`` instead, which still tells an evaluation in flight.
    """
    from multivac_rsi.agent_gate import ACTIVITY_OP, PROBE_FIELD
    from multivac_rsi.runner.gate_wait import RunnerGate, gate_configured
    if not gate_configured(environ):
        return None
    # One bounded attempt each, never refused for the deadline: the watch runs
    # on its own thread, and the turn's end is the turn deadline's to decide.
    gate = RunnerGate(environ=environ)

    def probe() -> Mapping:
        response = gate.call({"op": ACTIVITY_OP}, wait_s=GATE_PROBE_TIMEOUT_S, past_deadline="once")
        if response.get("ok") and isinstance(response.get("result"), Mapping):
            return response["result"]
        # Marked as the runner's probe: the gate neither holds it nor counts it
        # as the Agent's call, and never hands it a message meant for the Agent.
        response = gate.call({"op": "eval.status", "timeout_s": GATE_PROBE_TIMEOUT_S, PROBE_FIELD: True},
                             wait_s=GATE_PROBE_TIMEOUT_S, past_deadline="once")
        result = response.get("result") if response.get("ok") else None
        evaluations = result.get("evaluations") if isinstance(result, Mapping) else None
        running = [entry for entry in evaluations or () if _in_flight(entry)]
        return {"evaluations_in_flight": len(running)}

    return probe


def platform_progress_at(activity: object, now: float) -> float | None:
    """When the Gate last saw the turn progress, on the watch's clock; None for no evidence."""
    if not isinstance(activity, Mapping):
        return None

    def count(key: str) -> int:
        value = activity.get(key)
        return value if isinstance(value, int) and not isinstance(value, bool) else 0

    if count("calls_open") > 0 or count("evaluations_in_flight") > 0:
        return now
    age = activity.get("last_call_age_s")
    if isinstance(age, (int, float)) and not isinstance(age, bool) and age >= 0:
        return now - float(age)
    return None


class TurnWatch:
    """Watch the runner's descendants for one turn; stop them when silent."""

    def __init__(self, bound_s: float, *, root: int | None = None,
                 beat: Callable[[], object] | None = None,
                 interval_s: float | None = None,
                 sampler: Callable[[int], Mapping[int, tuple[int, int]]] = sample,
                 clock: Callable[[], float] = time.monotonic,
                 kill: Callable[[int], None] | None = None,
                 platform: Callable[[], object] | None = None):
        self.bound_s = float(bound_s)
        self.platform = platform
        #: The Gate's last answer before the watch fired (None: not asked or no answer).
        self.platform_said: object = None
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
        self._thread = threading.Thread(target=self._run, name="multivac-rsi-turn-watch", daemon=True)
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
                self._beat()
            before, at = after, now
            if now - last >= self.bound_s:
                seen = self._platform_progress_at(now)
                if seen is not None and seen > last and now - seen < self.bound_s:
                    last = seen
                    self._beat()
                    continue
                self.fired = True
                self.silent_s = now - last
                for pid in after:
                    try:
                        self.kill(pid)
                    except (OSError, ProcessLookupError):
                        pass
                return

    def _beat(self) -> None:
        if self.beat is not None:
            try:
                self.beat()
            except Exception:
                pass

    def _platform_progress_at(self, now: float) -> float | None:
        """Ask the Gate before firing; its evidence of progress, or None."""
        if self.platform is None:
            return None
        try:
            self.platform_said = self.platform()
        except Exception as error:  # noqa: BLE001 - an unreachable Gate is no evidence
            self.platform_said = {"error": type(error).__name__}
            return None
        return platform_progress_at(self.platform_said, now)


class WatchedHarness:
    """A harness whose every turn runs under a :class:`TurnWatch`."""

    def __init__(self, harness, bound_s: int, *, beat: Callable[[int], object] | None = None,
                 watch_factory: Callable[..., TurnWatch] = TurnWatch,
                 platform: Callable[[], object] | None = None):
        self._harness = harness
        self._bound_s = int(bound_s)
        self._beat = beat
        self._watch_factory = watch_factory
        self._platform = platform
        self._turns = 0

    def __getattr__(self, name):
        return getattr(self._harness, name)

    def run_turn(self, prompt: str, *, session_id: str | None = None):
        self._turns += 1
        turns = self._turns
        beat = (lambda: self._beat(turns)) if self._beat is not None else None
        watch = (self._watch_factory(self._bound_s, beat=beat, platform=self._platform)
                 if self._platform is not None else self._watch_factory(self._bound_s, beat=beat))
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
        from multivac_rsi.runner.harness import HarnessTurnResult
        said = getattr(result, "error", None) or (str(error) if error is not None else None)
        message = (f"turn made no progress for {int(watch.silent_s)} s (bound {self._bound_s} s): "
                   f"no output, I/O or CPU in any of its processes")
        if self._platform is not None:
            message += (", and no Agent call open or within the bound and no evaluation in flight "
                        f"on the Gate (it said: {_said(getattr(watch, 'platform_said', None))})")
        message += ", so they were stopped"
        if said:
            message += "; the engine then reported: " + str(said)[:2000]
        if isinstance(result, HarnessTurnResult):
            return dataclasses.replace(result, status="error", error=message, error_kind=ERROR_KIND)
        return HarnessTurnResult(messages=(), status="error", error=message, error_kind=ERROR_KIND)


def _said(activity: object) -> str:
    if not isinstance(activity, Mapping):
        return "nothing"
    keys = ("calls_open", "last_call_age_s", "evaluations_in_flight", "error")
    return ", ".join(f"{key}={activity[key]!r}" for key in keys if key in activity) or "nothing"


def watched(harness, environ: Mapping[str, str] | None = None, *, beat=None, platform=None):
    """``harness`` under the configured turn bound, or unchanged without one.

    ``platform`` is what the watch asks before firing; by default the turn's
    Gate when ``RSI_AGENT_GATE`` is set (:func:`gate_activity_probe`).
    """
    bound = turn_inactivity_s(environ)
    if bound is None:
        return harness
    if platform is None:
        platform = gate_activity_probe(environ)
    return WatchedHarness(harness, bound, beat=beat, platform=platform)
