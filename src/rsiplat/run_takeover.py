"""Who owns a run directory, and what to do with what a predecessor held.

A formal run is 39-93 hours of wall clock and 30 evaluation attempts. If the
controller process or the control machine goes away, two things have to be true
before anything continues: it must be decidable whether the predecessor is
really gone, and whatever compute it was holding must be released before a
successor leases any more. Neither was decidable before this module:

* liveness was inferred from ``/proc/<pid>/cmdline`` containing the run
  directory (:mod:`rsiplat.run_resume`), which is not even true of a controller
  started with a relative configuration path, and which a reused pid defeats;
* nothing on disk said which leases were held (see
  :mod:`rsiplat.compute.held_leases`).

What is decided here, and what is deliberately not:

* **Same machine, fresh heartbeat** -- owned. A second controller is refused.
* **Same machine, expired heartbeat** -- not owned; a successor may take over,
  and the handover is appended to ``control/resume_history.jsonl``.
* **Another machine, expired heartbeat** -- *still refused*. An expired
  heartbeat from a host this process cannot see proves nothing: the machine may
  be dead, or the network to it may be. There is no automatic cross-machine
  arbitration; an operator says so with ``force=True`` and that human decision
  is recorded like any other.

Releasing is not resuming: :func:`reclaim_open_leases` destroys what it finds
and the successor leases afresh. The opposite -- re-attaching a live lease --
has a Protocol, a journal and conformance tests in this tree
(``retained_resources`` / ``attach_resource``) and **no backend that implements
them**; see docs/COMPUTE_RETENTION.md.
"""
from __future__ import annotations

import json
import os
import socket
import time
from pathlib import Path

from rsiplat.compute.held_leases import HeldLeases, held_dir

#: How often a live controller beats its heartbeat.
HEARTBEAT_INTERVAL_S = 30.0
#: A heartbeat older than this many intervals is not a live controller.
HEARTBEAT_EXPIRY_INTERVALS = 3
#: Ownership record, relative to the run directory.
OWNER_FILE = "control/owner.json"
#: Append-only record of every claim and every handover.
HISTORY_FILE = "control/resume_history.jsonl"
SCHEMA = "rsiplat.run_owner.v1"


def now_wall() -> float:
    """The wall clock, as one function so a test can move it."""
    return time.time()


def expiry_s() -> float:
    return HEARTBEAT_INTERVAL_S * HEARTBEAT_EXPIRY_INTERVALS


def boot_id() -> str | None:
    """This boot of this kernel, so a reused pid from a previous boot is not mistaken for a live one."""
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def _owner_path(run_dir) -> Path:
    return Path(run_dir) / OWNER_FILE


def owner_record(run_dir) -> dict | None:
    """The ownership record on disk, or None when nobody has claimed this run."""
    try:
        body = json.loads(_owner_path(run_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return body if isinstance(body, dict) and body.get("pid") else None


def process_start_ticks(pid=None) -> str | None:
    """When this pid started, in kernel ticks, or None where that cannot be read.

    Field 22 of ``/proc/<pid>/stat`` after the command name, the same identity
    ``rsiplat.driver_services.process_identity`` fingerprints a deployment by.
    Together with the boot id it is what distinguishes a live controller from a
    reused pid; the command line is not, because a controller's argv names its
    configuration file and need not contain the run directory at all.
    """
    try:
        fields = (Path("/proc") / str(int(os.getpid() if pid is None else pid)) / "stat").read_text(
            encoding="utf-8").rsplit(")", 1)[1].split()
    except (OSError, IndexError, TypeError, ValueError):
        return None
    if fields[0] in {"Z", "X", "x"}:
        return None  # it has exited; the ticks of a dead process prove nothing
    return fields[19]


def _process_gone(record) -> bool | None:
    """True when that process is provably gone, False when it is provably this one, else None."""
    recorded = record.get("pid_start_ticks")
    if recorded is None:
        return None  # claimed where /proc could not be read; the heartbeat is all there is
    ticks = process_start_ticks(record.get("pid"))
    if ticks is None:
        return True  # no such live process on this boot
    return ticks != recorded


def owner_verdict(run_dir, *, force: bool = False) -> dict:
    """Whether this run is owned, and why -- names, ages and a reason, never a value."""
    record = owner_record(run_dir)
    if record is None:
        return {"owned": False, "reason": "no_owner", "previous": None}
    age = max(0.0, now_wall() - float(record.get("heartbeat_at_wall") or 0.0))
    here = record.get("host") == socket.gethostname() and record.get("boot_id") == boot_id()
    verdict = {"owned": True, "reason": "heartbeat_fresh", "previous": record,
               "heartbeat_age_s": round(age, 3), "same_machine": here, "forced": False}
    if age <= expiry_s():
        if here and _process_gone(record) is True:
            # Its heartbeat is fresh but the process that wrote it is provably
            # gone: a controller killed between two beats, on this machine,
            # where that is a fact rather than a guess.
            return {**verdict, "owned": False, "reason": "process_gone"}
        return verdict
    if here:
        return {**verdict, "owned": False, "reason": "heartbeat_expired"}
    if force:
        return {**verdict, "owned": False, "reason": "forced_takeover", "forced": True}
    # Another machine's expired heartbeat proves nothing on its own.
    return {**verdict, "reason": "other_machine_needs_force"}


def _append_history(run_dir, entry: dict) -> None:
    path = Path(run_dir) / HISTORY_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        json.dump({"at_wall": now_wall(), **entry}, stream, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def claim_ownership(run_dir, *, force: bool = False) -> dict:
    """Take ownership of this run directory, or refuse because somebody else owns it.

    Returns the record written. Every claim, and the verdict it was made on, is
    appended to ``control/resume_history.jsonl`` -- including an operator's
    ``force``, which is the one decision this module cannot make itself.
    """
    verdict = owner_verdict(run_dir, force=force)
    if verdict["owned"]:
        raise ValueError("another controller owns this run directory (%s); its heartbeat is %s s old"
                         % (verdict["reason"], verdict.get("heartbeat_age_s")))
    record = {"schema_version": SCHEMA, "pid": os.getpid(), "host": socket.gethostname(),
              "boot_id": boot_id(), "pid_start_ticks": process_start_ticks(),
              "started_at_wall": now_wall(), "heartbeat_at_wall": now_wall(),
              "heartbeat_interval_s": HEARTBEAT_INTERVAL_S}
    path = _owner_path(run_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(record, stream, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    _append_history(run_dir, {"event": "run_owner_claimed", "previous": verdict.get("previous"),
                              "verdict": {key: verdict[key] for key in ("reason", "same_machine", "forced")
                                          if key in verdict},
                              "claimed": record})
    return record


def beat(run_dir) -> bool:
    """Say this controller is still here. False when it no longer owns the run."""
    record = owner_record(run_dir)
    if record is None or record.get("pid") != os.getpid() or record.get("boot_id") != boot_id():
        return False
    record = {**record, "heartbeat_at_wall": now_wall()}
    path = _owner_path(run_dir)
    temporary = path.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(record, stream, sort_keys=True)
        stream.write("\n")
    temporary.replace(path)
    return True


def reclaim_open_leases(run_dir, backend) -> list[str]:
    """Destroy every lease this run still holds, and forget it. Returns the lease ids.

    Idempotent: a second call over the same directory finds nothing, which is
    what makes a repeated takeover safe. A record whose backend handle is
    missing is dropped without a call -- there is nothing to destroy, and
    leaving it would make every later takeover report work it did not do.
    """
    held = HeldLeases(held_dir(run_dir))
    reclaimed, failed = [], []
    for entry in held.entries():
        lease_id, handle = str(entry["lease_id"]), entry.get("handle")
        if handle:
            try:
                backend.destroy(handle)
            except Exception as error:  # a backend that cannot be reached must not hide the rest
                failed.append({"lease_id": lease_id, "error_type": type(error).__name__})
                continue
        held.drop(lease_id)
        reclaimed.append(lease_id)
    if reclaimed or failed:
        _append_history(run_dir, {"event": "leases_reclaimed", "reclaimed": reclaimed, "failed": failed})
    return reclaimed


__all__ = ["HEARTBEAT_EXPIRY_INTERVALS", "HEARTBEAT_INTERVAL_S", "HISTORY_FILE", "OWNER_FILE", "SCHEMA",
           "beat", "boot_id", "claim_ownership", "expiry_s", "now_wall", "owner_record", "owner_verdict",
           "process_start_ticks", "reclaim_open_leases"]
