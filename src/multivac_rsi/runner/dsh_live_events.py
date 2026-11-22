"""DSH's ``.rsi/harness_trajectory.jsonl`` written as the turn goes, ending byte for byte as it always did.

The glue used to append a turn's lines only once the SDK's ``run`` returned: a ``run_turn`` header, then one
``sdk_event`` line per entry of ``result.events``, each with the driver key replaced. Nothing of a turn in
progress was on disk, so nothing of it could be shown. Now :class:`TurnEvents` writes the header when the
turn starts and each event when the SDK hands it over, through ``Session.run(on_notification=...)``.

That callback sees exactly the sequence ``result.events`` is made of: the SDK's ``collect()`` calls it and
then appends ``payload["event"]`` when the notification is a ``session.event`` of this session whose event
is a mapping, and it only calls ``collect()`` from the inbox receipt on (``deepseek_harness/api.py``,
``Session.run``). :meth:`TurnEvents.on_notification` keeps the same condition.

The file is evidence, so the old bytes are the contract, not the callback. When the turn returns,
:meth:`TurnEvents.finish` compares what was written since the turn started with what the old writer would
have written (``[header] + result.events``). Equal: nothing to do. Different -- a line the callback missed
or wrote twice, or a write that failed -- the file is cut back to where the turn started and the expected
bytes written. A turn that does not return (its deadline, or an error) is cut back to where it started,
since the old writer wrote nothing for it. Every rewrite, every turn cut back so, and every exception the
callback swallowed is counted (:attr:`TurnEvents.counts`: ``turns_rewritten``, ``turns_abandoned``,
``turns_at_deadline``, ``callback_errors``, zeros included), and the session report carries the counts as
``harness_events_rewrites``. A session whose turns all ran into their deadline reads as such, not as a
session with nothing to report.

``turns_abandoned`` counts every turn that did not return, whatever stopped it; ``turns_at_deadline`` counts
those of them the session's time limit stopped, so it is never more than ``turns_abandoned``. A dsh session
is usually one turn, so a session cut at ``agent.timeout_s`` reads ``turns_abandoned: 1`` and
``turns_at_deadline: 1`` -- the 1 is the time limit, not a rewrite given up. A report written before
``turns_at_deadline`` existed does not carry the key: that is "not counted", never 0.

A reader following the file while a turn runs (:mod:`multivac_rsi.runner.live_stream`) sees it shrink when a
rewrite cuts it back, and starts the file again from its beginning.
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any, Mapping

SESSION_EVENT = "session.event"


def event_line(session_id: str | None, event: Any, api_key: str | None) -> str:
    """One ``sdk_event`` line, as the glue has always written it."""
    row = json.dumps({"event": "sdk_event", "session_id": session_id, "data": event}, ensure_ascii=False)
    if api_key:
        row = row.replace(api_key, "[REDACTED]")
    return row + "\n"


def takes_notifications(run) -> bool:
    """Whether an SDK's ``run`` accepts ``on_notification`` (the test doubles of older SDKs do not)."""
    try:
        parameters = inspect.signature(run).parameters
    except (TypeError, ValueError):
        return False
    return "on_notification" in parameters or any(p.kind is inspect.Parameter.VAR_KEYWORD
                                                   for p in parameters.values())


def new_counts() -> dict[str, int]:
    return {"turns_rewritten": 0, "turns_abandoned": 0, "turns_at_deadline": 0, "callback_errors": 0}


class TurnEvents:
    """One turn's lines of ``path``: the header now, each event as it comes, the old bytes at the end."""

    def __init__(self, path: Path, *, header: str, session_id: str | None, api_key: str | None,
                 counts: dict[str, int], live: bool = True):
        self.path, self.header, self.session_id, self.api_key = Path(path), header, session_id, api_key
        self.counts = counts
        #: False for an SDK that takes no callback: then the turn's end writes its events, as it always did,
        #: and that is no rewrite.
        self.live = live
        self.path.parent.mkdir(exist_ok=True)
        # The old writer created the file only for a turn that returned; one that did not leaves none.
        self._created = not self.path.exists()
        self._stream = self.path.open("ab")
        self.start = self._stream.tell()
        self._sdk_session: str | None = session_id
        self._write(header)

    def _write(self, text: str) -> None:
        self._stream.write(text.encode("utf-8"))
        self._stream.flush()

    def on_notification(self, notification) -> None:
        """The SDK's callback. It never raises: an exception here would end the SDK's event loop."""
        try:
            if getattr(notification, "method", None) != SESSION_EVENT:
                return
            payload = getattr(notification, "payload", None)
            if not isinstance(payload, Mapping):
                return
            owner = payload.get("sessionId")
            if self._sdk_session is None:
                # The SDK names the session itself when the glue gives no id; it is the one notified about.
                self._sdk_session = owner
            if owner != self._sdk_session:
                return
            event = payload.get("event")
            if isinstance(event, dict):
                self._write(event_line(self.session_id, event, self.api_key))
        except Exception:  # noqa: BLE001 - counted; the turn's end restores the bytes
            self.counts["callback_errors"] += 1

    def expected(self, events) -> bytes:
        return (self.header + "".join(event_line(self.session_id, event, self.api_key)
                                      for event in events)).encode("utf-8")

    def _close(self) -> None:
        try:
            self._stream.close()
        except OSError:
            pass

    def finish(self, events) -> bool:
        """The turn returned ``events``: leave the file as the old writer would have. True when rewritten."""
        self._close()
        expected = self.expected(events)
        with self.path.open("r+b") as stream:
            stream.seek(self.start)
            if stream.read(len(expected) + 1) == expected:
                return False
            stream.truncate(self.start)
            stream.seek(self.start)
            stream.write(expected)
        if self.live:
            self.counts["turns_rewritten"] += 1
        return self.live

    def abandon(self, *, at_deadline: bool = False) -> None:
        """The turn did not return: the old writer wrote nothing for it, so neither does this.

        ``at_deadline``: the session's time limit stopped it (``runner.turn_deadline``), counted apart as well.
        """
        self.counts["turns_abandoned"] = self.counts.get("turns_abandoned", 0) + 1
        if at_deadline:
            self.counts["turns_at_deadline"] = self.counts.get("turns_at_deadline", 0) + 1
        self._close()
        if self._created:
            self.path.unlink(missing_ok=True)
            return
        with self.path.open("r+b") as stream:
            stream.truncate(self.start)


__all__ = ["TurnEvents", "event_line", "new_counts", "takes_notifications"]
