"""Best-effort observation writer. Never dispatches work or changes budgets."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import threading
import time
import uuid

_TURN_TIMEOUT = re.compile(r"timed out after ([0-9]+(?:\.[0-9]+)?) seconds")

#: How a run ended when the Agent stopped its own session (``stop: agent``)
#: and left no selection. Each is the run's ``stop`` and the finalization's
#: ``ending``; before they had names the run read ``task_finalization_failed``,
#: the stop of a final protocol that broke. Exactly one applies, decided once by
#: the task setup's finalization, which alone holds the facts (which trigger
#: ended the run, what the gate claimed and completed); a reader takes the
#: recorded name and never infers one (:func:`recorded_ending`).
#:
#: ``agent_stopped_without_candidate``: it submitted nothing at all
#: (aisle-pka-harness-20261119a gen0: three turns, 13 M tokens, the Agent
#: solved a task instance itself and wrote ``stop``).
AGENT_STOPPED_WITHOUT_CANDIDATE = "agent_stopped_without_candidate"
#: ``agent_stopped_no_attempt_completed``: it submitted, and none completed.
#: Not by itself "the evaluation chain broke": the finalization's
#: ``submissions`` counts say how many were refused before evaluation (the
#: Monitor, anti-cheat, the gate's policy -- the Agent's own doing), failed in
#: evaluation, or were still running, and its reason says the same.
AGENT_STOPPED_NO_ATTEMPT_COMPLETED = "agent_stopped_no_attempt_completed"
#: ``agent_stopped_without_selecting``: attempts completed and none was selected.
AGENT_STOPPED_WITHOUT_SELECTING = "agent_stopped_without_selecting"
#: Each ending as the console says it.
AGENT_STOP_ENDINGS = {
    AGENT_STOPPED_WITHOUT_CANDIDATE: "the agent stopped its own session without submitting a candidate",
    AGENT_STOPPED_NO_ATTEMPT_COMPLETED: ("the agent stopped its own session after submitting candidates of "
                                         "which none completed an evaluation"),
    AGENT_STOPPED_WITHOUT_SELECTING: ("the agent stopped its own session without selecting any of its "
                                      "completed attempts"),
}


def recorded_ending(record) -> str | None:
    """The Agent-stop ending a run record (``monitor_result.json``) names, or None.

    Its ``stop``, else its finalization's ``ending``. Nothing is inferred from
    the session's counts: a run recorded before these names existed keeps the
    stop it recorded, since only finalization knew whether a deadline or a
    refused submission was what ended it.
    """
    if not isinstance(record, dict):
        return None
    stop = record.get("stop")
    if isinstance(stop, str) and stop in AGENT_STOP_ENDINGS:
        return stop
    finalization = record.get("task_finalization") if isinstance(record.get("task_finalization"), dict) else {}
    ending = finalization.get("ending")
    return ending if isinstance(ending, str) and ending in AGENT_STOP_ENDINGS else None


def agent_session_record(report):
    """A value-free record of how the Agent session ended, or None.

    The raw ``turn_error`` is never copied: it can carry a provider message or
    a command line. What is kept is the session's own stops and counts and,
    when its last turn was killed by a timeout, the seconds that turn was
    given -- v02cpu-flashrsi-20261114b's codex turn "timed out after 15108
    seconds" at the session's wall clock, and that existed only as text.
    """
    if not isinstance(report, dict):
        return None
    record = {key: report[key] for key in ("agent_stop", "session_stop", "turns", "completed_attempts")
              if report.get(key) is not None}
    if not record:
        return None
    if "agent_stop" not in record and report.get("stop") is not None:
        # The run did not replace the session's stop, so it is the session's.
        record["agent_stop"] = report["stop"]
    error = report.get("turn_error")
    if isinstance(error, str) and error:
        found = _TURN_TIMEOUT.search(error)
        record["turn_error"] = "timeout" if found else "error"
        if found:
            record["turn_timeout_s"] = float(found.group(1))
    return record


def structure_replacement_count(report) -> int | None:
    """How often the run's loop structure was replaced, where the report says.

    A layered run counts it in ``task_finalization`` (from the lower run's
    events); a configured loop lists its replacements under ``loop``.
    """
    finalization = report.get("task_finalization")
    if isinstance(finalization, dict) and type(finalization.get("structure_replacements")) is int:
        return finalization["structure_replacements"]
    rows = (report.get("loop") or {}).get("structure_replacements") if isinstance(report.get("loop"), dict) else None
    return len(rows) if isinstance(rows, list) else None


class RuntimeObserver:
    def __init__(self, host, *, interval_s=5, limits=None):
        if interval_s <= 0:
            raise ValueError("monitor interval must be positive")
        self.host, self.interval = host, interval_s
        #: This run's ownership limits, so the lock this observer takes is
        #: bounded by what the run configured rather than by a constant.
        from multivac_rsi.run_takeover import DEFAULT_LIMITS
        self.limits = DEFAULT_LIMITS if limits is None else limits
        #: When to try writing again, after ownership could not be decided. It
        #: keeps one wedged lock holder from costing this writer a journal row
        #: every few seconds for the length of a run.
        self._undecided_until = 0.0
        #: This run's directory, from which the ownership record is read. Kept
        #: here rather than reached through ``host`` so that writing never
        #: depends on more of the Host than observing already does.
        self.run_dir = Path(host.run_dir)
        self.path = self.run_dir / "control/monitor_runtime.json"
        self.episode = uuid.uuid4().hex
        self.phase = "running"
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="rsi-monitor", daemon=True)
        self.write_error = None
        self._disowned = False

    def _replace_if_ours(self, temporary, path) -> bool:
        """Put ``temporary`` in place of ``path``, unless the directory is somebody else's.

        Under the ownership lock (``run_takeover.write_unless_taken_over``),
        not after a check: both of this observer's files are replaced whole,
        and between reading "the record is still mine" and the ``os.replace``
        a successor can claim the directory.

        An observer that is refused here disowns itself, so the tick stops
        whether or not anything told it to. That is the one mechanism that
        does not depend on a callback having been registered in time.

        **A lock it could not take is not permission to write.** This used to
        replace the file anyway, on the grounds that observation is best-effort
        -- which is the one thing it must not do here: an
        ``OwnershipLockTimeout`` is precisely the case where a successor may
        already own this directory, so writing then is writing into somebody
        else's run without having checked. The write is skipped instead, and
        the observer keeps going, because a busy lock is not evidence that this
        run lost anything.
        """
        from multivac_rsi.run_takeover import write_unless_taken_over
        try:
            written = write_unless_taken_over(self.run_dir, lambda: os.replace(temporary, path),
                                              what="control/" + path.name, limits=self.limits)
        except Exception as error:  # noqa: BLE001 - see the docstring
            self._undecided_write(type(error).__name__)
            self._discard(temporary)
            return False
        if not written:
            self.disown()
            self._discard(temporary)
        return written

    def _discard(self, temporary) -> None:
        try:
            temporary.unlink()
        except OSError:
            pass

    def _undecided_write(self, kind: str) -> None:
        """Note that ownership could not be decided, and wait before asking again.

        Each attempt that cannot take the lock costs a row in the ownership
        journal (``run_owner_lock_timeout``, written where the lock is taken),
        and this writer ticks every few seconds: unthrottled, one wedged holder
        would fill that journal for the length of the run. One lock bound of
        quiet between attempts is what keeps it down, and it is the only thing
        that does: the cost is one row per attempt, with the attempts a bound
        apart. This used to say the kind was kept so that "the same outage is
        not announced twice", and nothing ever read the kind -- so the second
        row was never suppressed, and could not be from here, because the row
        is written where the lock is taken rather than here.
        """
        self.write_error = kind
        self._undecided_until = time.monotonic() + self.limits.lock_timeout_s

    def disown(self) -> None:
        """Stop writing: this run directory belongs to another controller now.

        Both of this observer's files are replaced whole --
        ``control/monitor_runtime.json`` on every tick, ``monitor_result.json``
        on :meth:`close` -- so a controller that has lost the directory and
        goes on writing them lands on a successor's run. Called from the
        controller's heartbeat the moment ownership is lost
        (``run_config._directory_taken_over``), and again on the way out in
        case the loss was announced before this observer existed.

        Nothing is written after this. The thread is stopped here and
        :meth:`close` only joins it.
        """
        self._disowned = True
        self._stop.set()

    def _write(self, **fields):
        if self._disowned or time.monotonic() < self._undecided_until:
            return
        body = {"schema_version": "multivac_rsi.monitor.runtime.v1", "pid": os.getpid(),
                "episode": self.episode, "observed_at": datetime.now(timezone.utc).isoformat(),
                "phase": self.phase, **fields}
        try:
            body["resources"] = self.host.monitor_resources()
        except Exception as error:
            body["resources"] = []
            body["observation_error"] = type(error).__name__
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_name(self.path.name + "." + self.episode + ".tmp")
            with temporary.open("w", encoding="utf-8") as stream:
                os.chmod(temporary, 0o600)
                json.dump(body, stream, ensure_ascii=False, allow_nan=False)
            self._replace_if_ours(temporary, self.path)
        except OSError as error:
            self.write_error = type(error).__name__

    def start(self):
        self._write()
        self._thread.start()
        return self

    def _loop(self):
        while not self._stop.wait(self.interval):
            self._write()

    def close(self, *, report=None, failed=False, failure_stage=None):
        self._stop.set()
        self._thread.join(timeout=max(1, self.interval + 1))
        if self._disowned:
            # The run's own result is not written into somebody else's directory.
            return
        self.phase = "finished"
        report = report or {}
        self._write(ok=report.get("ok") is True and not failed, stop=report.get("stop"))
        # No raw provider errors, environment or private evaluator output.
        result = {"schema_version": "multivac_rsi.monitor.result.v1", "ok": report.get("ok") is True and not failed,
                  "stop": report.get("stop"), "task_finalization": report.get("task_finalization")}
        replaced = structure_replacement_count(report)
        if replaced is not None:
            result["structure_replacements"] = replaced
        # Why it stopped, where the report says: the agent's own stop behind a
        # failed finalization, and who asked for an operator's stop.
        # And what ended it when evaluator infrastructure did: the evaluation,
        # lease, job and node (value-free; the backend's text stays in the
        # evaluator Host's ledger).
        # And, for any other abort, the stage and the error's type (never its text).
        # And, when a lease was never placed, which lease and role, how long it
        # waited against which bound, the scheduler's last reason and whether
        # its release was confirmed (stop: placement_timeout).
        for name in ("agent_stop", "stop_request", "infrastructure_failure", "abort", "placement_timeout"):
            if report.get(name):
                result[name] = report[name]
        try:
            # Charged tokens by request purpose (agent, harness_evaluation...)
            # and how many requests were settled from a stream their client left.
            accounting = self.host.budget.token_accounting()
        except Exception:  # noqa: BLE001 - observation never fails a run
            accounting = None
        if accounting is not None:
            result["token_accounting"] = accounting
        if failure_stage is not None:
            # Which stage of the worker session raised (agent_cpu.SESSION_FAILURE_STOPS).
            result["failure_stage"] = failure_stage
        session = agent_session_record(report)
        if session is not None:
            # How the Agent session ended, which the run's own stop may have
            # replaced (task_finalization_failed, session_handover). Before
            # this it survived only as text in the controller's stdout.
            result["agent_session"] = session
        try:
            path = self.path.with_name("monitor_result.json")
            # Staged under this observer's own name, like the tick's file. A
            # fixed ``monitor_result.tmp`` is one file for two controllers
            # finishing at once: the one whose replace is refused deletes the
            # other's staged copy on its way out (``_discard``), and the other's
            # ``os.replace`` then fails on a file that is no longer there.
            temporary = path.with_name(path.name + "." + self.episode + ".tmp")
            with temporary.open("w", encoding="utf-8") as stream:
                os.chmod(temporary, 0o600)
                json.dump(result, stream, ensure_ascii=False, default=str)
            # The run's outcome, and the file ``inbound`` and ``run_result``
            # read as the run's outcome. Under the lock like the tick's.
            self._replace_if_ours(temporary, path)
        except OSError as error:
            self.write_error = type(error).__name__
