"""Evidence written beside a run on a best-effort basis: a failure is counted and said, never dropped.

Three places write evidence that must never fail the run for a write of its
own -- the periodic native-trace pulls (``agent_cpu._TraceStreaming``,
``trace_retention``'s pulls), the gate's audit line and its trajectory-journal
event (``agent_gate``) -- and each used to drop its failures without a trace
(audit 二.24). They all go through :func:`note`, one rule for all of them:

* a JSON record beside the evidence keeps, per key, the outcome counts, the
  number of failures, the first and the latest failure (type, time, redacted
  text) and the failures by type, and when it recovered;
* the controller's stderr gets one JSON line on the first failure, on every
  :data:`SAY_EVERY`-th, whenever the failure's type changes, and once when a
  failing key succeeds again -- never one line per failed pull.

Nothing here raises: a record that cannot be written (the volume that failed
the evidence is often the record's too) still leaves the stderr line and the
in-process counts (:func:`failures`).
"""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

#: A failing key is said again every this-many failures.
SAY_EVERY = 50

_LOCK = threading.Lock()
#: (record, key) -> {"failed": n, "type": last failure's type, "failing": bool}, for this process.
_STATE: dict[tuple[str, str], dict] = {}


def failures(record: Path | str | None, key: str) -> int:
    """How many failures this process noted for ``key`` in ``record``."""
    with _LOCK:
        return int(_STATE.get((str(record), key), {}).get("failed", 0))


def note(record: Path | str | None, key: str, outcome: str, error: BaseException | None = None, *,
         count: bool = True, mode: int | None = None) -> None:
    """Note one attempt of ``key``: ``outcome``, and ``error`` when it failed. Never raises.

    ``count`` adds the outcome to the record (a periodic pull counts every
    attempt); without it only failures and a recovery touch the record, so a
    write that succeeds thousands of times costs nothing here.
    """
    try:
        state_key = (str(record), key)
        with _LOCK:
            state = _STATE.setdefault(state_key, {"failed": 0, "type": None, "failing": False})
            said = None
            if error is not None:
                kind = type(error).__name__
                state["failed"] += 1
                if (state["failed"] == 1 or not state["failing"] or state["type"] != kind
                        or state["failed"] % SAY_EVERY == 0):
                    said = {"evidence_write": key, "event": "failed", "outcome": outcome, "error_type": kind,
                            "failed": state["failed"]}
                state["type"], state["failing"] = kind, True
            elif state["failing"]:
                state["failing"] = False
                said = {"evidence_write": key, "event": "recovered", "outcome": outcome, "failed": state["failed"]}
            elif not count:
                return
            if said is not None:
                if record is not None:
                    said["record"] = str(record)
                print(json.dumps(said, sort_keys=True), file=sys.stderr, flush=True)
            if record is not None:
                _write(Path(record), key, outcome, error, count, said, mode)
    except Exception:  # noqa: BLE001 - noting a failure must never fail what failed
        return


def _write(record: Path, key: str, outcome: str, error, count: bool, said, mode) -> None:
    from multivac_rsi.loop_patch import atomic_write
    from multivac_rsi.provider_errors import redact_provider_text
    try:
        body = json.loads(record.read_text(encoding="utf-8"))
        if not isinstance(body, dict):
            body = {}
    except (OSError, ValueError):
        body = {}
    entry = body.setdefault(key, {})
    if (count or error is not None) and outcome != "failed":  # "failed" is the failure count itself
        entry[outcome] = int(entry.get(outcome, 0)) + 1
    now = time.time()
    if error is not None:
        failure = {"outcome": outcome, "error_type": type(error).__name__, "at": now,
                   "message": redact_provider_text(error)[-300:]}
        entry["failed"] = int(entry.get("failed", 0)) + 1
        entry["consecutive_failures"] = int(entry.get("consecutive_failures", 0)) + 1
        entry.setdefault("first_failure", failure)
        entry["last_failure"] = failure
        types = entry.setdefault("error_types", {})
        types[failure["error_type"]] = int(types.get(failure["error_type"], 0)) + 1
    elif said is not None:
        entry["recovered_at"] = now
        entry.pop("consecutive_failures", None)
    elif count and "consecutive_failures" in entry:
        entry.pop("consecutive_failures", None)
    record.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(record, json.dumps(body, sort_keys=True) + "\n", mode=mode)
