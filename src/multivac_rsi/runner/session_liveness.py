"""A long-idle session has to put bytes on its own channel to keep it.

ac001-val-ai4ai-double-20261107a: the L1 layer session ran its 80 turns in the
first nine minutes and then waited for its child for 7h26m. It was not idle --
it polled the Gate every 45 seconds -- but those calls go over the Gate
transport, so the session's own ssh channel carried no data at all, and at
02:31:58 the remote host closed it. The client was already sending
ServerAliveInterval=30 keepalives (ssh_channel.py sets them); those are
transport-level requests, and whatever closed the connection was counting
channel data. Returncode 255 then made the session's report missing, and
agent_process.session_report gates ok on returncode == 0, so the stack was
failed although its child had finished its work.

So the session writes a heartbeat line on its own stdout whenever it is at
rest. That is the same channel the report travels on, which is the point: data
on the channel is what keeps it.

**Where the line is and is not visible.** On the default path
``SshSessionChannel.run`` uses ``subprocess.run(capture_output=True)``, so the
Host sees nothing until the command exits -- the heartbeats keep the channel
warm and then arrive all at once with the report. They become observable only
on the other path: when ``inactivity_timeout_s`` is set,
``_attempt_watched`` reads the pipes as they fill and, in its own words, treats
the arrival time of the last byte as a progress clock.

That is the second thing this is for. An inactivity deadline was unusable for a
layer session before, because a session waiting hours for its child produces no
bytes and any deadline would have killed a healthy run; with a heartbeat a
waiting session ticks and only a wedged one goes quiet. The deadline's own
number is a policy choice and still defaults to 0 (off) -- see Known Issue 2 --
but the signal it needs now exists.
"""
from __future__ import annotations

import json
import sys
import time
from typing import Callable

SCHEMA = "multivac_rsi.session_heartbeat.v1"


def heartbeat_writer(*, session_id: str, interval_s: int = 60, stream=None,
                     clock: Callable[[], float] = time.monotonic,
                     now: Callable[[], float] = time.time):
    """A callable that writes at most one heartbeat line per ``interval_s``.

    The line carries no ``ok`` and no ``stop``, which is what keeps it from
    being read as a session report: ``session_report`` takes only objects that
    have both. Adding either key here would make a heartbeat the session's
    answer.

    ``interval_s`` of 0 turns heartbeats off. The callable never raises -- a
    session must not fail because its own liveness line could not be written --
    and answers whether it wrote one.
    """
    written = [0.0]

    def beat(turns: int = 0) -> bool:
        if interval_s <= 0:
            return False
        at = clock()
        if written[0] and at - written[0] < interval_s:
            return False
        written[0] = at
        try:
            out = sys.stdout if stream is None else stream
            out.write(json.dumps({"schema_version": SCHEMA, "session_id": session_id,
                                  "turns": int(turns), "at": now()}) + "\n")
            out.flush()
        except Exception:
            return False
        return True

    return beat


def at_rest(*hooks):
    """One at-rest callable out of several, or None when there are none.

    Each hook swallows its own failures, and this keeps that true for the group:
    one hook that raises anyway must not stop the next from running, because
    they do unrelated jobs -- one keeps the channel, another collects evidence.
    """
    live = [hook for hook in hooks if hook is not None]
    if not live:
        return None

    def call(turns: int = 0) -> None:
        for hook in live:
            try:
                hook(turns)
            except Exception:
                continue

    return call
