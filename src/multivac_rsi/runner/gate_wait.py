"""The runner's waits on its Gate end at the session deadline.

tasr26idlesmoke-20261129n2-pass2 (dsh, on c80a2dc9): the Agent's last turn
ended at 23:02:16Z, and the runner then read progress
(``owned_progress_from_gate``). That read is an ``eval.status``, so the gate
held it as the Agent's call -- up to 90 s while nothing changed -- and the
client's 60 s socket timeout ended it first. ``RSI_GATE_STATUS_RETRIES=20``
then retried it with a backoff of up to a minute: 21 attempts, about 2130 s.
The session deadline passed at about 23:24 inside that loop, and nothing in it
looked at a clock; the loop's own deadline check runs only after the read
returns. The session ended at 23:38:22 on ``progress_error``, past its
deadline, with no turn running (turns_at_deadline 0). The hand-down and
continue runs of the same smoke ended the same way.

So every gate call the runner makes for itself goes through one helper,
:class:`RunnerGate`, and the helper owns the clock:

* each attempt's socket timeout is the shorter of its own wait and the time
  left before the session (or budget) deadline;
* a request names that wait as ``timeout_s``, so a gate that holds a read
  holds it for less than the client waits;
* before each attempt and each backoff it asks the clock, and at the deadline
  it raises :class:`SessionDeadline` instead of trying again;
* a gate answer with code ``session_over`` is the same deadline, said by the
  gate (one clock: the Host gives the gate the value it put in
  ``RSI_SESSION_DEADLINE_AT``).

A call that is not a wait -- a progress read, a ``describe``, the turn watch's
probe -- says ``past_deadline="once"``: made after the deadline (the report's
own count and selection, read once the session is over) it is one attempt of
at most :data:`AFTER_SESSION_WAIT_S`, never refused for the deadline it
reports on. A wait (``layer.turn_end``/``layer.resume``, the layer session's
``layer.await``) keeps the default, ``"raise"``.

``tests/test_runner_gate_wait.py`` holds a source guard: nothing under
``multivac_rsi/runner`` calls the gate except through here, the harness turn in
``loop_exec`` excepted by name (its calls are the turn's own actions, bounded
by the turn deadline).
"""
from __future__ import annotations

import math
import os
import sys
import time
from typing import Any, Callable, Mapping

from multivac_rsi.runner.turn_deadline import seconds_left

#: The longest single wait for a read made after the session has ended.
AFTER_SESSION_WAIT_S = 30.0

#: The gate's error code for a call made after the session's deadline.
SESSION_OVER = "session_over"


class SessionDeadline(BaseException):
    """The session's deadline passed while the runner waited on its Gate.

    A BaseException, like ``TurnDeadline``: a handler written for gate errors
    (``except Exception``) must not turn the end of the session into a retry.
    The session loops catch it and end with ``stop: session_time``.
    """


def _session_over(response: object) -> bool:
    if not isinstance(response, Mapping) or response.get("ok") is not False:
        return False
    error = response.get("error")
    return isinstance(error, Mapping) and error.get("code") == SESSION_OVER


def gate_configured(environ: Mapping[str, str] | None = None) -> bool:
    """Whether this process was given a Gate at all."""
    from multivac_rsi.agent_gate import AGENT_GATE_ENV
    return bool(((os.environ if environ is None else environ).get(AGENT_GATE_ENV) or "").strip())


class RunnerGate:
    """The runner's own calls on its Gate, bounded by the session deadline."""

    def __init__(self, endpoint: str | None = None, *, environ: Mapping[str, str] | None = None,
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] | None = None,
                 connect: Callable[..., dict] | None = None):
        self._endpoint = endpoint
        self._environ = environ
        self._clock = clock
        self._sleep = sleep
        self._connect = connect

    @property
    def endpoint(self) -> str:
        if self._endpoint is not None:
            return self._endpoint
        from multivac_rsi.agent_gate import gate_endpoint_from_env
        from multivac_rsi.gate_relay import runner_endpoint_for
        agent = gate_endpoint_from_env() if self._environ is None else gate_endpoint_from_env(self._environ)
        # Through the worker relay's runner socket where there is one: the
        # relay stamps these calls the runner's, so the Gate neither holds
        # them nor counts them as the Agent's (gate_relay, Q8 A).
        return runner_endpoint_for(agent) or agent

    def left(self) -> float | None:
        return seconds_left(self._environ, self._clock)

    def _raw(self, request: Mapping[str, Any], timeout_s: float) -> dict:
        if self._connect is not None:
            return self._connect(self.endpoint, dict(request), timeout_s=timeout_s)
        from multivac_rsi.agent_gate import call_gate
        return call_gate(self.endpoint, dict(request), timeout_s=timeout_s)

    def call(self, request: Mapping[str, Any], *, wait_s: float = 60.0, retries: int | None = 0,
             backoff_s: float = 5.0, backoff_cap_s: float = 60.0, past_deadline: str = "raise",
             label: str | None = None) -> dict:
        """One request, retried on a lost connection; ``retries=None`` retries until the deadline.

        Raises :class:`SessionDeadline` at the deadline, and the last connection
        error when the retries run out. A reply -- even one that refuses -- is
        returned as it came, except ``session_over``, which is the deadline.
        With ``past_deadline="once"`` a call made after the deadline is one
        bounded attempt instead (see the module text).
        """
        from multivac_rsi.agent_gate import GateNoReply
        if past_deadline not in ("raise", "once"):
            raise ValueError("past_deadline is 'raise' or 'once'")
        start_left = self.left()
        after_session = past_deadline == "once" and start_left is not None and start_left <= 0
        if after_session:
            wait_s, retries = min(float(wait_s), AFTER_SESSION_WAIT_S), 0
        attempt = 0
        while True:
            left = None if after_session else self.left()
            if left is not None and left <= 0:
                raise SessionDeadline(f"session deadline passed before {label or request.get('op')}")
            timeout = float(wait_s) if left is None else max(1.0, min(float(wait_s), left))
            payload = dict(request)
            if payload.get("op") == "eval.status":
                # A held read is held for less than this client waits.
                payload.setdefault("timeout_s", timeout)
            try:
                response = self._raw(payload, timeout)
            except (GateNoReply, OSError, RuntimeError) as error:
                if retries is not None and attempt >= retries:
                    raise
                attempt += 1
                pause = min(float(backoff_cap_s), float(backoff_s) * attempt)
                left = None if after_session else self.left()
                if left is not None:
                    if left <= 0:
                        raise SessionDeadline(f"session deadline passed retrying {label or request.get('op')}") from error
                    pause = min(pause, left)
                print(f"[multivac-rsi] {label or request.get('op')} retry {attempt}"
                      f"{'' if retries is None else '/' + str(retries)} after {type(error).__name__}: {error}",
                      file=sys.stderr, flush=True)
                if pause > 0 and math.isfinite(pause):
                    (self._sleep or time.sleep)(pause)
                continue
            if not after_session and _session_over(response):
                raise SessionDeadline(f"the gate says the session is over ({label or request.get('op')})")
            return response
