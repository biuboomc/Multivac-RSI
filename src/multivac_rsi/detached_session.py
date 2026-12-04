"""Run an Agent session as a detached execution and poll it, reattaching after cuts.

Before this, the session was one blocking ``compute.exec``: the ssh connection
that started the runner was the only thing that could carry its report back, so
a gateway that closed it ("Connection to ... closed by remote host", rc 255,
after 9-10 h in runs/ac001-val-ai4ai-double-20261107a and 20261107d) lost a
session whose runner was still working. The cut experiments
v02a5-detach-20261111a/b/c showed the runner survives the cut and keeps using
the Gate and the model proxy, which are their own TCP connections.

So the session is started with ``begin_execution`` and watched with short
``observe_execution`` calls. An observation that cannot reach the unit is not a
verdict: it is retried with backoff for as long as the session could still be
running, and the next successful observation simply reattaches. ``transport_lost``
is recorded only when the unit says the runner ended without an exit status, or
when the unit stayed unreachable past the session's whole wall plus a grace.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from multivac_rsi.compute.detached_exec import INACTIVITY_ENV
from multivac_rsi.compute.lease import ExecResult, LeaseRejected

#: Controller environment switch; "0" keeps the blocking exec path.
DETACHED_ENV = "MULTIVAC_RSI_DETACHED_SESSIONS"
#: Seconds between observations while the unit answers.
POLL_ENV = "MULTIVAC_RSI_DETACHED_POLL_S"
DEFAULT_POLL_S = 20.0
#: How long after the session's wall an unreachable unit is still polled.
DEFAULT_UNREACHABLE_GRACE_S = 900.0
MAX_BACKOFF_S = 120.0
RECORD_NAME = "detached_session.json"
#: An outage this long is put where an operator reads it. The platform does
#: not conclude from a unit it cannot read (an empty scheduler listing is not
#: a deletion), so past this bound someone has to look; the poll goes on.
UNREADABLE_SURFACE_S = 1800.0
#: Optional controller override for zombie RUNNING detection ("0" disables, else >= 600 s).
ZOMBIE_TIMEOUT_ENV = "MULTIVAC_RSI_DETACHED_ZOMBIE_S"
ZOMBIE_MIN_FAILURES = 10
ZOMBIE_MIN_TIMEOUT_S = 600.0
LAYER_IDLE_UNRESPONSIVE_S = 1800.0
LAYER_ACTIVE_UNRESPONSIVE_S = 3600.0
ACTIVATION_PROBE_FAILURES = 3
ACTIVATION_PULL_FAIL_MIN_SILENCE_S = 60.0
ACTIVATION_FAST_UNRESPONSIVE_S = 180.0


def parse_zombie_timeout_env() -> tuple[bool, float | None]:
    """Return ``(overridden, timeout_s)`` from :data:`ZOMBIE_TIMEOUT_ENV`."""
    raw = os.environ.get(ZOMBIE_TIMEOUT_ENV, "").strip()
    if not raw:
        return (False, None)
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{ZOMBIE_TIMEOUT_ENV} must be 0 or >= {ZOMBIE_MIN_TIMEOUT_S:g}") from None
    if not math.isfinite(value):
        raise ValueError(f"{ZOMBIE_TIMEOUT_ENV} must be 0 or >= {ZOMBIE_MIN_TIMEOUT_S:g}")
    if value == 0.0:
        return (True, None)
    if value < ZOMBIE_MIN_TIMEOUT_S:
        raise ValueError(f"{ZOMBIE_TIMEOUT_ENV} must be 0 or >= {ZOMBIE_MIN_TIMEOUT_S:g}")
    return (True, float(value))


class UnitUnresponsiveError(LeaseRejected):
    """Detached execution stayed in scheduler running state with zero worker liveness."""

    def __init__(self, message: str, *, evidence: dict[str, Any]) -> None:
        super().__init__(message, "unresponsive")
        self.evidence = dict(evidence)


def detached_supported(compute: Any) -> bool:
    """True when this compute can start and observe a tracked execution."""
    if os.environ.get(DETACHED_ENV, "").strip() == "0":
        return False
    if not all(callable(getattr(compute, name, None)) for name in
               ("require_tracked_execution", "begin_execution", "observe_execution", "cancel_execution")):
        return False
    try:
        compute.require_tracked_execution()
    except Exception:
        return False
    return True


def session_request_id(session_id: str | None) -> str:
    stem = re.sub(r"[^A-Za-z0-9_.-]", "-", str(session_id or "session"))[:80].strip(".-") or "session"
    return f"session-{stem}-{uuid.uuid4().hex[:12]}"


#: E.2: how many terminal backend readings, each at least
#: ``TERMINAL_PEEK_SPACING_S`` after the last one counted, end the poll of a
#: session whose observations keep failing. One reading is not enough: a
#: status call can flicker, and ``state()`` -- which would act on it -- makes
#: a lease's first terminal reading final.
TERMINAL_PEEKS = 3
TERMINAL_PEEK_SPACING_S = 60.0
_TERMINAL_BACKEND_STATES = frozenset({"exited", "gone", "preempted"})


def _peek(compute: Any, lease: Any) -> str | None:
    """The backend's reading of the unit, or None when there is none to have."""
    peek = getattr(compute, "peek_backend", None)
    if peek is None:
        return None
    try:
        seen = peek(lease)
    except Exception:  # noqa: BLE001 - a reading that failed is no reading
        return None
    if seen is None:
        return None
    return str(getattr(seen, "value", seen))


def _poll_seconds() -> float:
    raw = os.environ.get(POLL_ENV, "").strip()
    try:
        value = float(raw) if raw else DEFAULT_POLL_S
    except ValueError:
        raise ValueError(f"{POLL_ENV} must be a number of seconds") from None
    return min(600.0, max(1.0, value))


def _backoff(failures: int, poll_s: float) -> float:
    return min(MAX_BACKOFF_S, poll_s * (2 ** min(failures - 1, 6)))


def _lost(reason: str, record: dict) -> str:
    """A host-authored report line: the session's runner is gone without a report."""
    return json.dumps({"ok": False, "stop": "transport_lost", "detached": True, "reason": reason,
                       "request_id": record["request_id"]})


def run_detached_session(compute: Any, lease: Any, argv: list[str], *, timeout_s: int,
                         env: dict[str, str] | None, inactivity_timeout_s: int = 0,
                         session_id: str | None = None, evidence_dir: Path | None = None,
                         poll_s: float | None = None,
                         unreachable_grace_s: float = DEFAULT_UNREACHABLE_GRACE_S,
                         sleep: Callable[[float], None] = time.sleep,
                         clock: Callable[[], float] = time.monotonic,
                         active: dict | None = None,
                         unresponsive_timeout_s: float | Callable[[], float | None] | None = None,
                         is_worker_live: Callable[[float], bool] | None = None,
                         fast_fail_probe: Callable[[int, float, str | None], dict[str, Any] | None] | None = None) -> ExecResult:
    """Start ``argv`` detached on ``lease`` and return its result as ``exec`` would.

    ``active``, when given, carries ``request_id`` out to the caller while the
    execution is running and loses it once the execution is terminal. A
    controller stop interrupts this function with the execution still running,
    and the lease takes only one: ``agent_cpu`` reads the id from here to end
    it before it exports the session's trace.
    """
    poll = _poll_seconds() if poll_s is None else float(poll_s)
    request_id = session_request_id(session_id)
    request_env = dict(env or {})
    if int(inactivity_timeout_s or 0) > 0:
        request_env[INACTIVITY_ENV] = str(int(inactivity_timeout_s))
    started = clock()
    give_up_at = started + int(timeout_s) + float(unreachable_grace_s)
    record: dict = {"schema_version": "multivac_rsi.detached_session.v1", "request_id": request_id,
                    "timeout_s": int(timeout_s), "poll_s": poll, "begin_attempts": 0,
                    "observations": 0, "observation_failures": 0, "outages": [], "state": None}

    def save() -> None:
        if evidence_dir is None:
            return
        try:
            Path(evidence_dir).mkdir(parents=True, exist_ok=True)
            path = Path(evidence_dir) / RECORD_NAME
            temporary = path.with_suffix(".partial")
            temporary.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(temporary, path)
        except OSError:
            pass

    # Begin is idempotent per request id: an acknowledgement lost on the way
    # back is resolved by asking again, which only looks the command up.
    while True:
        record["begin_attempts"] += 1
        try:
            compute.begin_execution(lease, request_id, list(argv), int(timeout_s), request_env)
            break
        except LeaseRejected:
            raise
        except Exception as error:
            record["begin_error"] = type(error).__name__
            save()
            if record["begin_attempts"] >= 6 or clock() >= give_up_at:
                raise
            sleep(_backoff(record["begin_attempts"], poll))
    if active is not None:
        # From here the lease has a tracked execution; a stop has to end it.
        active["request_id"] = request_id
    save()

    failures = 0
    outage_from: float | None = None
    unresponsive_from: float | None = None
    running_failures = 0
    unreachable_from: float | None = None
    unreachable_failures = 0
    terminal_peeks: list[float] = []
    while True:
        sleep(poll if failures == 0 else _backoff(failures, poll))
        try:
            seen = compute.observe_execution(lease, request_id)
        except LeaseRejected:
            raise
        except Exception as error:
            failures += 1
            record["observation_failures"] += 1
            if outage_from is None:
                outage_from = clock()
                record["outages"].append({"from_s": round(outage_from - started, 3), "to_s": None,
                                          "failures": 0, "error": type(error).__name__})
            record["outages"][-1]["failures"] = failures
            if clock() - outage_from >= UNREADABLE_SURFACE_S and "unit_unreadable" not in record:
                record["unit_unreadable"] = {"since_s": round(outage_from - started, 3),
                                             "failures": failures, "error": type(error).__name__}
                record["state"] = "unit_unreadable"
                print(f"multivac_rsi: unit_unreadable: session {request_id} could not be observed "
                      f"for {clock() - outage_from:.0f} s ({failures} failed observations, last "
                      f"{type(error).__name__}); not concluded, still polling until the session's "
                      "wall -- an operator should look at the unit", file=sys.stderr, flush=True)
            # E.2: ask the scheduler too. A unit that ended (formal b: the
            # placeholder ran out 24 h into a 44-day session) never answers
            # again, and the wall is far away.
            seen_state = _peek(compute, lease)
            if seen_state in _TERMINAL_BACKEND_STATES:
                if not terminal_peeks or clock() - terminal_peeks[-1] >= TERMINAL_PEEK_SPACING_S:
                    terminal_peeks.append(clock())
                    record["terminal_peeks"] = [{"at_s": round(at - started, 3), "state": seen_state}
                                                for at in terminal_peeks]
            elif seen_state is not None:
                terminal_peeks.clear()
                record.pop("terminal_peeks", None)
            if len(terminal_peeks) >= TERMINAL_PEEKS:
                record["state"] = "unit_ended"
                if active is not None:
                    active.pop("request_id", None)
                save()
                raise LeaseRejected(
                    f"execution lease is terminal: {TERMINAL_PEEKS} terminal backend readings "
                    f"({seen_state}) at least {TERMINAL_PEEK_SPACING_S:g} s apart while the session "
                    "could not be observed", "state")
            poll_now = clock()
            if seen_state == "running":
                running_failures += 1
                if unresponsive_from is None:
                    unresponsive_from = poll_now
            else:
                unresponsive_from = None
                running_failures = 0
            if seen_state in ("running", None):
                unreachable_failures += 1
                if unreachable_from is None:
                    unreachable_from = poll_now
            else:
                unreachable_from = None
                unreachable_failures = 0
            if unreachable_from is not None and is_worker_live is not None:
                from multivac_rsi.controller_stop import stop_requested
                if not stop_requested():
                    limit = unresponsive_timeout_s() if callable(unresponsive_timeout_s) else unresponsive_timeout_s
                    has_limit = limit is not None and float(limit) > 0
                    if has_limit or fast_fail_probe is not None:
                        unreachable_silence_s = max(0.0, poll_now - unreachable_from)
                        running_silence_s = (
                            max(0.0, poll_now - unresponsive_from) if unresponsive_from is not None else 0.0
                        )
                        try:
                            live = bool(is_worker_live(
                                running_silence_s if unresponsive_from is not None else unreachable_silence_s
                            ))
                        except Exception:  # noqa: BLE001 - fail-safe: probe failure never triggers kill
                            live = True
                        if live:
                            now_live = clock()
                            unresponsive_from = now_live if unresponsive_from is not None else None
                            running_failures = 0
                            unreachable_from = now_live
                            unreachable_failures = 0
                        else:
                            probe_evidence = None
                            if fast_fail_probe is not None:
                                try:
                                    raw_probe = fast_fail_probe(unreachable_failures, unreachable_silence_s, seen_state)
                                    if isinstance(raw_probe, dict) and raw_probe:
                                        probe_evidence = raw_probe
                                except Exception:  # noqa: BLE001 - fail-safe: probe error never triggers kill
                                    probe_evidence = None
                            slow_tripped = (
                                has_limit
                                and unresponsive_from is not None
                                and running_silence_s >= float(limit)
                                and running_failures >= ZOMBIE_MIN_FAILURES
                            )
                            if probe_evidence is not None or slow_tripped:
                                try:
                                    compute.cancel_execution(lease, request_id)
                                except Exception:
                                    pass
                                since_base = unreachable_from if probe_evidence is not None else unresponsive_from
                                out_s = unreachable_silence_s if probe_evidence is not None else running_silence_s
                                fail_count = unreachable_failures if probe_evidence is not None else running_failures
                                evidence = {
                                    "since_s": round(since_base - started, 3),
                                    "outage_s": round(out_s, 3),
                                    "failures": fail_count,
                                    "total_failures": failures,
                                    "peek_state": seen_state,
                                    "error": type(error).__name__,
                                    **(probe_evidence or {}),
                                }
                                record["state"] = "unit_unresponsive"
                                record["unit_unresponsive"] = evidence
                                if active is not None:
                                    active.pop("request_id", None)
                                save()
                                raise UnitUnresponsiveError(
                                    f"execution unit unresponsive for {out_s:.0f} s "
                                    f"({fail_count} consecutive failed observations while scheduler reported {seen_state})",
                                    evidence=evidence,
                                )
            save()
            if clock() >= give_up_at:
                record["state"] = "unreachable"
                try:
                    compute.cancel_execution(lease, request_id)
                except Exception:
                    pass
                if active is not None:
                    active.pop("request_id", None)
                save()
                reason = "the unit stayed unreachable past the session's wall"
                return ExecResult(255, _lost(reason, record) + "\n", reason, clock() - started, False)
            continue
        record["observations"] += 1
        if outage_from is not None:
            # Reattached: the same command answered again.
            record["outages"][-1]["to_s"] = round(clock() - started, 3)
            outage_from = None
            unreadable = record.pop("unit_unreadable", None)
            if unreadable is not None:
                record.setdefault("unreadable_cleared", []).append(
                    {**unreadable, "to_s": round(clock() - started, 3)})
        failures = 0
        unresponsive_from = None
        running_failures = 0
        unreachable_from = None
        unreachable_failures = 0
        # A unit that answered is alive: readings from an earlier outage say
        # nothing about the next one (E.2 counts consecutive readings only).
        terminal_peeks.clear()
        record.pop("terminal_peeks", None)
        record["state"] = seen.state
        if seen.state == "completed":
            if active is not None:
                active.pop("request_id", None)
            save()
            return seen.result
        if seen.state in ("failed", "cancelled"):
            if active is not None:
                active.pop("request_id", None)
            save()
            reason = ("the runner ended without an exit status" if seen.state == "failed"
                      else "the session's execution was cancelled")
            return ExecResult(255, _lost(reason, record) + "\n", reason, clock() - started, False)
        if record["observations"] % 15 == 1:
            save()
