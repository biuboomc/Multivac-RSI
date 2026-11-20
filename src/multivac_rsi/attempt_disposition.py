"""What a resume decided about each evaluation attempt, written where it survives.

Layer 1 of the resume work decides, per attempt, whether its result can be
believed or has to be written off (:mod:`multivac_rsi.run_resumability`). That
decision has to outlive the process that made it, for two reasons:

* the Broker refuses to restore a session with an evaluation directory it cannot
  account for ("evaluation directory has no saved attempt identity",
  ``eval_broker._restore_state``), and a controller killed between
  ``backend.evaluate`` creating that directory and the next state write leaves
  exactly such a directory. Without a durable "this one was written off", the
  run a resume is meant to rescue is the run the Broker keeps refusing.
* writing off an attempt is a 30-attempt run spending one of its attempts on
  nothing. Who decided that, when, and on what grounds is audit material, so it
  is appended and never rewritten.

It is a file of its own rather than a field in ``broker_state.json`` because the
decision is made *before* the Broker opens -- it cannot live in a snapshot the
Broker itself owns and replaces -- and because an append-only journal keeps the
whole history of such decisions, which a snapshot does not.

An attempt id is never reused. A claim under ``heval/attempt_claims/<id>/`` is an
exclusive ``mkdir`` that nothing in the platform removes, so a re-scored attempt
is submitted under a new derived id, and ``retry_attempt_id`` here is what ties
the two together. The quota needs no special case: an attempt that never reached
``_complete_record`` never entered ``_history``, which is what
``completed_attempts`` counts, so its retry takes the one slot it never took.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Iterable, Mapping
from multivac_rsi import legacy_identifiers

SCHEMA = "multivac_rsi.attempt_disposition.v1"
#: Relative to the Broker's own root -- the directory holding ``broker_state.json``.
JOURNAL = "attempt_disposition.jsonl"

#: Scored and final; never re-run.
SCORED = "scored"
#: Not in the Broker's history, but its receipt still verifies against itself.
TRUSTED_RECEIPT = "trusted_receipt"
#: Still running, and this evaluation backend can take a running job back.
RESUMABLE_RUNNING = "resumable_running"
#: Nothing trustworthy and nothing resumable: re-score the same candidate once.
ORPHANED = "orphaned"
#: The id was claimed and nothing came of it. Nothing to re-score.
BURNED = "burned"
#: The attempt was refused at submission -- by the Monitor or the gate, before
#: ``backend.evaluate`` -- and the refusal is on record in the trajectory
#: journal. It is over, and nobody has to decide anything about it.
#:
#: A refusal *at finalization* is not this: the Broker does not persist
#: ``finalized`` / ``rejected`` / ``error``, so it reattaches such a candidate
#: and finalizes it again, deterministically reaching the same refusal. Saying
#: it is settled would say the Broker will not touch it, and the Broker will;
#: it stays :data:`TRUSTED_RECEIPT` with the refusal in its reason.
SETTLED = "settled"

DISPOSITIONS = (SCORED, TRUSTED_RECEIPT, RESUMABLE_RUNNING, ORPHANED, BURNED, SETTLED)
#: The dispositions that say "this attempt's own evaluation directory is explained
#: away": the Broker may restore a session that still has one.
WRITTEN_OFF = (ORPHANED, BURNED)

_ATTEMPT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


def journal_path(broker_root: str | Path) -> Path:
    return Path(broker_root) / JOURNAL


def _decider() -> dict[str, object]:
    """Who is making this call, in the same terms the ownership record uses."""
    import socket

    from multivac_rsi.run_takeover import boot_id
    return {"pid": os.getpid(), "host": socket.gethostname(), "boot_id": boot_id()}


def record(broker_root: str | Path, rows: Iterable[Mapping[str, object]], *,
           resume_seq: int, decided_by: Mapping[str, object] | None = None) -> list[dict]:
    """Append one row per decision. Returns what was written.

    ``resume_seq`` numbers the resume that made these decisions, so a run taken
    over more than once can be read back in order.

    A row is refused outright if its attempt id or disposition is not one this
    module knows: a journal the Broker reads must not be able to name an
    arbitrary directory as explained away.
    """
    at_wall = time.time()
    decided = dict(decided_by) if decided_by is not None else _decider()
    written: list[dict] = []
    for row in rows:
        attempt_id = str(row["attempt_id"])
        disposition = str(row["disposition"])
        if not _ATTEMPT_ID.fullmatch(attempt_id):
            raise ValueError("attempt id is not a valid identifier")
        if disposition not in DISPOSITIONS:
            raise ValueError("unknown attempt disposition")
        entry = {"schema": SCHEMA, "at_wall": at_wall, "resume_seq": int(resume_seq),
                 "attempt_id": attempt_id, "disposition": disposition,
                 "reason": str(row.get("reason") or ""),
                 "evaluation_dir": row.get("evaluation_dir"),
                 "candidate_sha256": row.get("candidate_sha256"),
                 "retry_attempt_id": row.get("retry_attempt_id"),
                 "decided_by": decided}
        written.append(entry)
    path = journal_path(broker_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as stream:
        # A controller killed mid-write leaves a torn last line. Close it off
        # before adding to it, the way the trajectory text sidecar does, rather
        # than letting one torn row swallow the next one.
        stream.seek(0, os.SEEK_END)
        if stream.tell():
            stream.seek(stream.tell() - 1)
            if stream.read(1) != "\n":
                stream.write("\n")
        for entry in written:
            stream.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return written


def entries(broker_root: str | Path) -> list[dict]:
    """Every readable row, oldest first. A torn or foreign row is skipped, not fatal."""
    path = journal_path(broker_root)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        return []
    rows = []
    for line in lines:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue  # a torn tail, or a row a later version wrote
        if (isinstance(row, dict) and legacy_identifiers.current(row.get("schema")) == SCHEMA
                and isinstance(row.get("attempt_id"), str)
                and row.get("disposition") in DISPOSITIONS):
            rows.append(row)
    return rows


def latest(broker_root: str | Path) -> dict[str, dict]:
    """The last decision made about each attempt."""
    newest: dict[str, dict] = {}
    for row in entries(broker_root):
        newest[row["attempt_id"]] = row
    return newest


def written_off(broker_root: str | Path) -> set[str]:
    """Attempt ids whose latest decision says their evaluation was abandoned."""
    return {aid for aid, row in latest(broker_root).items() if row["disposition"] in WRITTEN_OFF}
