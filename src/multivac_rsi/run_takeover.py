"""Who owns a run directory, and what to do with what a predecessor held.

A formal run is 39-93 hours of wall clock and 30 evaluation attempts. If the
controller process or the control machine goes away, two things have to be true
before anything continues: it must be decidable whether the predecessor is
really gone, and whatever compute it was holding must be accounted for before a
successor leases any more.

The verdict is conservative in one direction: **a live controller is never
declared dead.** What it can read is less than it looks, because the controller
runs in a container -- the hostname is fixed by the deployment, ``machine-id``
is baked into the image, and ``boot_id`` belongs to the node's kernel, so every
pod of a deployment on one node agrees on all three. The one thing that does
separate them is the pid namespace.

* **Released** -- a controller that finished says so, and the directory is free
  again. Without that, a resume in the same process was refused by the record
  its own predecessor left.
* **A pid this process can read** (same ``boot_id`` *and* same
  ``pid_namespace``) -- then it is asked about directly: still running means
  owned whatever the heartbeat says (a heartbeat can be stale because the
  controller is busy; a running process is not an opinion), and provably gone
  means not owned.
* **Anything else** -- the heartbeat alone decides, because nothing else here
  identifies the writer. Fresh means a live controller and is refused. Expired
  (three intervals) with the same hostname is a dead controller or a rebooted
  host, and may be taken over without an operator's word -- that is how a
  reboot is recovered from, rather than by inferring one from an id. Expired
  with a *different* hostname is refused: that host may be dead, or the network
  to it may be, and there is no automatic cross-host arbitration. An operator
  says so with ``force=True``, and that human decision is recorded like any
  other.

Claiming, beating and releasing all happen under one ``flock`` on
``control/owner.lock``, so two controllers starting at the same moment cannot
both read "nobody owns this".

The heartbeat is a thread of its own (:class:`Heartbeat`), started the moment a
directory is claimed and stopped only when it is released. It cannot be the
Host's maintenance thread: that one starts after the Host is built and stops
first of all when it closes, which left the whole of startup and the whole of
teardown unbeaten -- long enough for another container on the same host to take
a live run over without a force.

Releasing is not resuming: :func:`reclaim_open_leases` accounts for what it
finds; it only reports a lease as released when the backend confirms the unit
is gone **and** declares that it can tear down a unit it did not provision
itself. No backend declares that yet, so today it reports rather than claims --
see docs/CONTROLLER_TAKEOVER.md. The opposite (re-attaching a live lease) has a
Protocol, a journal and conformance tests in this tree
(``retained_resources`` / ``attach_resource``) and no implementation; it is
unsupported, per docs/RESEARCH_OPERATION_RECOVERY.md.
"""
from __future__ import annotations

import contextlib
import json
import os
import socket
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from multivac_rsi.compute.held_leases import HeldLeases, held_dir
from multivac_rsi import legacy_identifiers

#: How often a live controller beats its heartbeat. Default only: every number
#: in this module comes from :class:`OwnershipLimits`, which a run configures.
HEARTBEAT_INTERVAL_S = 30.0
#: A heartbeat older than this many intervals is not a live controller -- but
#: only where nothing better than the heartbeat can be observed.
HEARTBEAT_EXPIRY_INTERVALS = 3
#: How long an ownership operation waits for ``control/owner.lock`` before it
#: gives up. One heartbeat interval: a healthy hold is a stat, a read and an
#: atomic write -- milliseconds -- and waiting longer than the expiry window
#: would mean waiting past the point where somebody may take this run over.
LOCK_TIMEOUT_S = 30.0
#: How often the wait retries. The lock is taken non-blockingly and polled,
#: because ``flock(LOCK_EX)`` without ``LOCK_NB`` has no way out at all.
LOCK_POLL_S = 0.05
#: Ownership record, relative to the run directory.
OWNER_FILE = "control/owner.json"
#: The lock every change of ownership is made under.
LOCK_FILE = "control/owner.lock"
#: Append-only record of every claim, handover and release.
HISTORY_FILE = "control/resume_history.jsonl"
SCHEMA = "multivac_rsi.run_owner.v1"
#: The only names ownership writes into ``control/``. A startup check asks for
#: this because the claim is made *before* anything else is written, so "this
#: run directory is still untouched" has to mean "untouched but for the claim".
OWNERSHIP_NAMES = frozenset({Path(OWNER_FILE).name, Path(LOCK_FILE).name, Path(HISTORY_FILE).name})
#: A backend declares this (on its ``Capabilities``) when it can destroy a unit
#: from a held-lease record alone, in a process that never provisioned it.
RECLAIM_CAPABILITY = "reclaims_foreign_units"


@dataclass(frozen=True)
class OwnershipLimits:
    """Every number the ownership layer uses, so a run can set them.

    None of these may be a constant in the code: an interval that suits a
    30-attempt run on a shared filesystem is not the one that suits a smoke
    test, and a bound nobody can change is a bound somebody will work around.
    ``heartbeat_interval_s`` is written into the record, so a reader judges a
    run by the interval that run was beating at (:func:`expiry_s`), not by its
    own default.
    """

    heartbeat_interval_s: float = HEARTBEAT_INTERVAL_S
    expiry_intervals: int = HEARTBEAT_EXPIRY_INTERVALS
    lock_timeout_s: float = LOCK_TIMEOUT_S
    lock_poll_s: float = LOCK_POLL_S

    def __post_init__(self):
        import math
        import threading
        for name in ("heartbeat_interval_s", "expiry_intervals", "lock_timeout_s", "lock_poll_s"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not value > 0 or not math.isfinite(value):
                raise ValueError("ownership %s must be a positive finite number" % name)
            # A number nobody can wait for is not a long wait, it is a broken
            # one: ``Event.wait`` raises OverflowError past this, which killed
            # the heartbeat thread silently -- no beats, no lost detection, no
            # self-check, and a record that looks held for ever. ``inf`` is the
            # same thing with a friendlier spelling.
            if name != "expiry_intervals" and value > threading.TIMEOUT_MAX:
                raise ValueError("ownership %s cannot exceed threading.TIMEOUT_MAX (%r)"
                                 % (name, threading.TIMEOUT_MAX))
        if self.expiry_intervals < 2:
            # One interval means a single late beat expires the run, and a beat
            # is a write to a shared filesystem from a process that is also
            # driving an Agent session. Two is the minimum at which the
            # expiry means "several beats in a row did not land".
            raise ValueError("ownership expiry_intervals must be at least 2")
        if self.lock_poll_s > self.lock_timeout_s:
            raise ValueError("ownership lock_poll_s cannot exceed lock_timeout_s")
        if self.lock_timeout_s >= self.heartbeat_interval_s * self.expiry_intervals:
            # Waiting for the lock longer than the window after which this run
            # becomes takeable means waiting past the point where somebody else
            # may own the directory -- the wait would outlive the claim it is
            # waiting to act on. A run that wants a short interval has to say
            # what its lock bound is as well.
            raise ValueError("ownership lock_timeout_s (%r) must be shorter than "
                             "heartbeat_interval_s x expiry_intervals (%r)"
                             % (self.lock_timeout_s,
                                self.heartbeat_interval_s * self.expiry_intervals))


#: What a run that says nothing about ownership gets.
DEFAULT_LIMITS = OwnershipLimits()


def parse_ownership(raw) -> dict:
    """Validate a run configuration's ``ownership`` section into limit keyword arguments."""
    if not isinstance(raw, Mapping):
        raise ValueError("ownership must be an object")
    allowed = {"heartbeat_interval_s", "expiry_intervals", "lock_timeout_s", "lock_poll_s"}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError("unknown ownership settings: %s" % ", ".join(unknown))
    OwnershipLimits(**dict(raw))  # refuse here, not at the first beat
    return dict(raw)


class OwnershipRefused(ValueError):
    """This controller may not have this run directory -- and has written nothing to it.

    Its own type, because the one thing every caller has to know is that
    nothing happened: a controller refused here has not bound an authority, not
    rewritten ``task_spec.json``, not appended to a ledger, and must not write
    its refusal either. ``multivac_rsi.run_config.main`` catches it before the
    handler that would otherwise ``os.replace`` ``control/result.json`` of the
    live run it was refused from.
    """


class OwnershipLockTimeout(OwnershipRefused):
    """``control/owner.lock`` was held by somebody else for longer than the bound.

    An :class:`OwnershipRefused`, because it means the same thing to every
    caller: nothing happened. The difference is that the question was not
    answered rather than answered no -- so the message names what was waited
    for, and :func:`_note_lock_timeout` leaves it in the run's own files
    instead of only in a log nobody keeps.

    The holder is almost always a controller wedged somewhere else entirely (a
    thread joined without a timeout, a mount that stopped answering). This
    exception is how that stops being this process's problem too.
    """


def lock_holders(run_dir) -> dict:
    """Who holds ``control/owner.lock`` and who is queued behind it, per ``/proc/locks``.

    The kernel lists the holder and every blocked waiter for the same inode:
    the line without ``->`` is the holder, the ``->`` lines are waiting. So a
    process that gave up waiting can say who it was waiting for, which is the
    one fact that makes a lock timeout diagnosable instead of mysterious.

    Matched on the lock file's inode (the device is printed in hex and is not
    worth parsing). pids and an inode: nothing here can carry a value. It is
    evidence for a person, so an unreadable ``/proc/locks`` is simply less
    evidence, never an error.
    """
    found: dict[str, object] = {"holder": None, "waiting": [], "inode": None}
    try:
        inode = (Path(run_dir) / LOCK_FILE).stat().st_ino
    except OSError:
        return found
    found["inode"] = inode
    try:
        lines = Path("/proc/locks").read_text(encoding="utf-8").splitlines()
    except OSError:
        return found
    for line in lines:
        parts = line.split()
        where = next((index for index, part in enumerate(parts)
                      if part.count(":") == 2 and part.rsplit(":", 1)[-1] == str(inode)), None)
        if where is None or where == 0:
            continue
        try:
            pid = int(parts[where - 1])
        except ValueError:
            continue
        if "->" in parts:
            found["waiting"].append(pid)
        else:
            found["holder"] = pid
    if found["holder"] is not None:
        # What the kernel says that process is doing: ``locks_lock_inode_wait``
        # means the holder is itself blocked on a lock, which is how a wedge
        # spreads from one run directory to the next controller that touches it.
        found["holder_condition"] = process_condition(found["holder"])
    return found


#: Written beside a run when an ownership operation gave up waiting for the lock.
LOCK_TIMEOUT_FILE = "control/ownership_lock_timeout.json"


def _note_lock_timeout(run_dir, *, operation, waited_s, bound_s, blocked) -> None:
    """Leave the timeout in the run's own files, not only in a log.

    Created exclusively, so it cannot replace anything -- including an earlier
    timeout, which is the interesting one. The journal line is appended, and an
    append needs no lock, which matters here precisely because the lock is what
    could not be had.
    """
    evidence = {"schema_version": "multivac_rsi.ownership_lock_timeout.v1", "operation": operation,
                "waited_s": round(float(waited_s), 3), "bound_s": float(bound_s),
                "by_pid": os.getpid(), "at_wall": now_wall(), "blocked_by": blocked}
    try:
        with (Path(run_dir) / LOCK_TIMEOUT_FILE).open("x", encoding="utf-8") as stream:
            json.dump(evidence, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    except OSError:
        pass
    try:
        _append_history(run_dir, {"event": "run_owner_lock_timeout", **evidence})
    except OSError:
        pass


def now_wall() -> float:
    """The wall clock, as one function so a test can move it."""
    return time.time()


def expiry_s(record=None) -> float:
    """How old a heartbeat may be before it stops being evidence of a live controller.

    Taken from the record's own ``heartbeat_interval_s`` when it has one. The
    writer's interval is the only one that describes the writer, and every
    record has carried that field since the first version -- it was simply
    never read, so a run configured with any other interval was judged by the
    reader's default.
    """
    def declared(name, fallback):
        value = record.get(name) if isinstance(record, Mapping) else None
        return float(value) if type(value) in (int, float) and value > 0 else float(fallback)

    return declared("heartbeat_interval_s", HEARTBEAT_INTERVAL_S) * declared(
        "heartbeat_expiry_intervals", HEARTBEAT_EXPIRY_INTERVALS)


def boot_id() -> str | None:
    """This boot of this kernel, so a pid from a previous boot is not mistaken for a live one.

    It is a per-boot random UUID, so two records that agree on it are the same
    boot of the same machine -- which is the only way this module ever concludes
    that a recorded pid is worth asking about.
    """
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def machine_id() -> str | None:
    """Recorded for a reader, and deliberately **not** used to decide anything.

    It looked like the answer to "is this the same machine", and it is not. On
    this platform the controller runs in a cri-containerd container and
    ``/etc/machine-id`` is baked into the image: every container started from
    that image carries the same one, so it cannot tell this controller from a
    neighbouring pod's. It stays in the record because an operator reading two
    records side by side is glad of it.
    """
    for path in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
        try:
            value = Path(path).read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if value:
            return value
    return None


def process_start_ticks(pid=None) -> str | None:
    """When this pid started, in kernel ticks, or None where that cannot be read.

    Field 22 of ``/proc/<pid>/stat`` after the command name, the same identity
    ``multivac_rsi.driver_services.process_identity`` fingerprints a deployment by.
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


def pid_namespace() -> str | None:
    """This process's pid namespace, as ``pid:[<inode>]``.

    This is what makes a recorded pid readable or meaningless, and nothing else
    available here does. ``/proc/<pid>/stat`` is read through the mount this
    process sees: a controller in a neighbouring pod on the same node shares
    this kernel's ``boot_id`` and the image's ``machine-id``, but its pid is not
    in this namespace, so reading its ``/proc`` entry answers about a different
    process or about nothing at all -- and "nothing at all" read as "that
    controller is gone", which took over a live run without anyone's word.
    """
    try:
        return os.readlink("/proc/self/ns/pid")
    except OSError:
        return None


def process_condition(pid=None) -> dict:
    """What the kernel says this process is doing. Evidence, never a verdict.

    ``state`` is the single character from ``/proc/<pid>/stat`` (``R`` running,
    ``S`` interruptible sleep, ``D`` uninterruptible I/O, ``T`` stopped) and
    ``wchan`` is the kernel symbol the **thread group leader** is sleeping on:
    ``locks_lock_inode_wait`` for a process blocked on a file lock, which is
    the kernel saying in one word what a wedged ownership operation is stuck
    on.

    It is one sample of one thread and it cannot decide anything. A healthy
    controller driving an Agent session sits in ``poll``/``wait4``/
    ``futex_wait``, and a main thread wedged in ``Thread.join`` is in
    ``futex_wait`` too. This is here so that an operator deciding a takeover
    has the kernel's words for what the recorded process is doing -- not so
    that this module can guess. Neither field can carry a value: a state
    character and a kernel symbol name, never the command line.
    """
    where = Path("/proc") / str(int(os.getpid() if pid is None else pid))
    condition: dict[str, object] = {"state": None, "wchan": None}
    try:
        condition["state"] = where.joinpath("stat").read_text(
            encoding="utf-8").rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError, TypeError, ValueError):
        pass
    try:
        symbol = where.joinpath("wchan").read_text(encoding="utf-8").strip()
        condition["wchan"] = symbol or None
    except (OSError, TypeError, ValueError):
        pass
    return condition


def _pid_comparable(record) -> bool:
    """Whether the recorded pid is a pid this process can ask about.

    Only inside one kernel boot *and* one pid namespace. Neither alone is
    enough: ``boot_id`` belongs to the node's kernel and is shared by every pod
    on it.
    """
    here_boot, here_namespace = boot_id(), pid_namespace()
    return bool(here_boot) and bool(here_namespace) and (
        record.get("boot_id") == here_boot and record.get("pid_namespace") == here_namespace)


def _same_host(record) -> bool:
    """The same logical host by name, which is all that survives a reboot.

    It is not an identity -- the hostname is fixed by the deployment and every
    pod from the same image carries it -- and it decides exactly one thing:
    whether an *expired* heartbeat may be taken over without an operator's
    word. Expiry is what says the old controller is gone; the hostname only
    says the takeover is happening where the run was.
    """
    return record.get("host") == socket.gethostname()


def _is_this_process(record) -> bool | None:
    """True when this very process holds the record, False when somebody else does.

    ``None`` means it cannot be told: this process's own boot id or pid
    namespace could not be read, so the recorded pid proves nothing. The caller
    has to keep that apart from False -- a controller that has lost the
    directory must stop touching its leases, while a controller that merely
    could not read one file must try again.
    """
    if record is None or record.get("released_at_wall"):
        return False
    return _written_by_this_process(record)


def _written_by_this_process(record) -> bool | None:
    """Whether this very process wrote the record -- released or not.

    :func:`_is_this_process` answers "do I hold this directory", and a released
    record is held by nobody, so it answers False. The heartbeat needs the other
    question as well: a record this process released is this controller
    finishing, while a record somebody else released is still a directory this
    controller lost.
    """
    here_boot, here_namespace = boot_id(), pid_namespace()
    if here_boot is None or here_namespace is None:
        return None
    if record.get("boot_id") != here_boot or record.get("pid_namespace") != here_namespace:
        return False
    return record.get("pid") == os.getpid()


def _process_gone(record) -> bool | None:
    """True when that process is provably gone, False when it is provably this one, else None."""
    recorded = record.get("pid_start_ticks")
    if recorded is None:
        return None  # claimed where /proc could not be read; the heartbeat is all there is
    ticks = process_start_ticks(record.get("pid"))
    if ticks is None:
        return True  # no such live process on this boot
    return ticks != recorded


def _owner_path(run_dir) -> Path:
    return Path(run_dir) / OWNER_FILE


def owner_record(run_dir) -> dict | None:
    """The ownership record on disk, or None when nobody has claimed this run."""
    try:
        body = json.loads(_owner_path(run_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return body if isinstance(body, dict) and body.get("pid") else None


def _owner_document(run_dir) -> dict:
    """The ownership record, raising rather than guessing.

    :func:`owner_record` answers ``None`` both for "nobody has claimed this" and
    for "that file could not be read this once", and :func:`beat` cannot afford
    to lose the difference: the first means this controller has lost the
    directory, the second means it should try again on the next tick.
    """
    body = json.loads(_owner_path(run_dir).read_text(encoding="utf-8"))
    if not isinstance(body, dict) or not body.get("pid"):
        raise ValueError("ownership record carries no claim")
    return body


@contextlib.contextmanager
def _owner_lock(run_dir, *, limits=None, operation="ownership"):
    """Serialise every change of ownership, so a check and its write are one step.

    Taken with a bound. ``flock(LOCK_EX)`` on its own has no way out: a holder
    wedged anywhere -- and the holder is a controller, which can wedge in a
    thread join or a dead mount -- blocks every later ownership operation for
    ever, in the C layer where a signal handler never runs. That turned one
    stuck controller into a run directory nobody could claim and a teardown
    that could not give it back. So the lock is polled non-blockingly to a
    deadline, and giving up is an :class:`OwnershipLockTimeout` that names who
    was in the way.
    """
    try:
        import fcntl
    except ImportError:  # not Linux; the race stays, and there is nothing better here
        yield
        return
    limits = DEFAULT_LIMITS if limits is None else limits
    path = Path(run_dir) / LOCK_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        started = time.monotonic()
        while True:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                waited = time.monotonic() - started
                if waited >= limits.lock_timeout_s:
                    blocked = lock_holders(run_dir)
                    _note_lock_timeout(run_dir, operation=operation, waited_s=waited,
                                       bound_s=limits.lock_timeout_s, blocked=blocked)
                    raise OwnershipLockTimeout(
                        "waited %.1fs of %.1fs for this run's ownership lock (%s); it is held by "
                        "pid %s, which is doing %r -- nothing was read and nothing was written"
                        % (waited, limits.lock_timeout_s, operation, blocked.get("holder"),
                           (blocked.get("holder_condition") or {}).get("wchan")))
                time.sleep(limits.lock_poll_s)
        yield
    finally:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)


def owner_verdict(run_dir, *, force: bool = False) -> dict:
    """Whether this run is owned, and why -- names, ages and a reason, never a value."""
    record = owner_record(run_dir)
    if record is None:
        return {"owned": False, "reason": "no_owner", "previous": None, "forced": False}
    age = max(0.0, now_wall() - float(record.get("heartbeat_at_wall") or 0.0))
    comparable, same_host = _pid_comparable(record), _same_host(record)
    expiry = expiry_s(record)
    base = {"previous": record, "heartbeat_age_s": round(age, 3), "heartbeat_expiry_s": expiry,
            "pid_comparable": comparable, "same_host": same_host, "forced": False}
    if record.get("released_at_wall"):
        return {**base, "owned": False, "reason": "released"}
    if comparable:
        gone = _process_gone(record)
        if gone is False:
            if age <= expiry:
                # Running and saying so. A busy controller is not a dead one,
                # and nothing may take a beating controller's directory.
                return {**base, "owned": True, "reason": "process_alive"}
            # The pid is there and nothing has beaten for three intervals.
            #
            # The existence of a pid proves that pid was not reused. It proves
            # nothing about progress, and the only evidence of progress is
            # something the process *writes* -- which is what the heartbeat is
            # for. From out here these two are the same picture:
            #   * a controller doing something slow whose heartbeat has broken,
            #   * a controller wedged for ever: a lock taken with no bound, a
            #     thread joined with no timeout, a mount that stopped answering.
            # So this is not decided here. It is refused by default and takeable
            # with an operator's ``force`` -- the force path this verdict did not
            # have. Before this, ``process_alive`` was returned whatever the
            # heartbeat said, so a controller wedged in its own teardown made its
            # run directory unclaimable by anybody, for ever, with that run's
            # receipts and evidence inside it. The kernel's words for what that
            # process is doing go into the verdict so that whoever decides the
            # force has grounds; they are evidence and not a verdict, because a
            # healthy controller and a wedged one can share a ``wchan``.
            unbeaten = {**base, "process_condition": process_condition(record.get("pid"))}
            if force:
                return {**unbeaten, "owned": False, "reason": "forced_takeover", "forced": True}
            return {**unbeaten, "owned": True, "reason": "process_alive_but_unbeaten"}
        if gone is True:
            return {**base, "owned": False, "reason": "process_gone"}
        # No process identity in the record: the heartbeat is all there is.
    # Everything else is decided by the heartbeat alone, because nothing else
    # here can be trusted to identify the writer: another pod on this node
    # shares the kernel's boot id and the image's machine id, and a rebooted
    # host comes back with the same hostname. A fresh heartbeat is therefore a
    # live controller until proven otherwise.
    if age <= expiry:
        return {**base, "owned": True, "reason": "heartbeat_fresh"}
    if same_host:
        # Nothing has beaten for three intervals and this is where the run was:
        # that is what a reboot or a killed controller looks like from here.
        return {**base, "owned": False, "reason": "heartbeat_expired"}
    if force:
        return {**base, "owned": False, "reason": "forced_takeover", "forced": True}
    return {**base, "owned": True, "reason": "other_host_needs_force"}


def only_ownership_records(control_dir) -> bool:
    """True when this ``control`` directory holds nothing but a run-ownership claim."""
    directory = Path(control_dir)
    if not directory.is_dir():
        return False
    return all(entry.name in OWNERSHIP_NAMES for entry in directory.iterdir())


def _append_history(run_dir, entry: dict) -> None:
    path = Path(run_dir) / HISTORY_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        json.dump({"at_wall": now_wall(), **entry}, stream, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _write_owner(run_dir, record: dict) -> None:
    path = _owner_path(run_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("%s.%d.tmp" % (path.name, os.getpid()))
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(record, stream, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def claim_ownership(run_dir, *, force: bool = False, limits=None) -> dict:
    """Take ownership of this run directory, or refuse because somebody else owns it.

    Returns the record written. Every claim, and the verdict it was made on, is
    appended to ``control/resume_history.jsonl`` -- including an operator's
    ``force``, which is the one decision this module cannot make itself.
    """
    # Before anything is written: a run launched before the rename is read, never continued.
    legacy_identifiers.refuse_run_from_before_rename(run_dir, "start, resume or take over a controller on that run")
    here_boot, here_namespace = boot_id(), pid_namespace()
    if here_boot is None or here_namespace is None:
        # Recording None for either would make every later read of this record
        # say "that is not my process", and the heartbeat would stop on its own
        # claim. A controller that cannot name itself does not take a run.
        raise OwnershipRefused("cannot read this process's own boot id and pid namespace; "
                               "refusing to claim a run directory it could not prove it holds")
    limits = DEFAULT_LIMITS if limits is None else limits
    with _owner_lock(run_dir, limits=limits, operation="claim"):
        if _owner_path(run_dir).exists():
            try:
                _owner_document(run_dir)
            except (OSError, ValueError) as error:
                # "No record" and "a record this process could not read" are not
                # the same answer. Only the first means nobody holds the
                # directory; reading the second as that is how a live run gets
                # claimed out from under its controller.
                raise OwnershipRefused("this run directory has an ownership record that cannot be "
                                       "read (%s); refusing to claim it" % type(error).__name__) from error
        verdict = owner_verdict(run_dir, force=force)
        if verdict["owned"]:
            raise OwnershipRefused("another controller owns this run directory (%s); "
                                   "its heartbeat is %s s old"
                                   % (verdict["reason"], verdict.get("heartbeat_age_s")))
        record = {"schema_version": SCHEMA, "pid": os.getpid(), "host": socket.gethostname(),
                  "boot_id": here_boot, "pid_namespace": here_namespace,
                  "machine_id": machine_id(), "pid_start_ticks": process_start_ticks(),
                  "started_at_wall": now_wall(), "heartbeat_at_wall": now_wall(),
                  # Both, so a reader judges this run by the policy it is
                  # beating at rather than by the reader's own default.
                  "heartbeat_interval_s": limits.heartbeat_interval_s,
                  "heartbeat_expiry_intervals": limits.expiry_intervals}
        _write_owner(run_dir, record)
        _append_history(run_dir, {"event": "run_owner_claimed", "previous": verdict.get("previous"),
                                  "verdict": {key: verdict[key] for key
                                              in ("reason", "same_host", "pid_comparable", "forced")
                                              if key in verdict},
                                  "claimed": record})
        return record


def another_owner(run_dir) -> bool:
    """True only when the record on disk was provably written by a different process.

    Deliberately one-sided. No record, a record this process wrote, a record
    nobody can read: all False, because none of them is evidence that this
    directory has been taken away. Only "somebody else's claim is on disk" is.

    This is what a controller asks when its own beats have stopped landing.
    Staleness on its own says nothing about who owns the directory -- the
    filesystem being unwell for two minutes is not a takeover, and a run that
    stopped itself on the clock alone would be a 93-hour run killed by a GPFS
    wobble. So the stale beat is the prompt to look, and the look decides.
    """
    record = owner_record(run_dir)
    if record is None:
        return False
    return _written_by_this_process(record) is False


def owns(run_dir) -> bool:
    """True when the record on disk is this very process -- and provably so."""
    return _is_this_process(owner_record(run_dir)) is True


def beat(run_dir, *, limits=None) -> bool:
    """Say this controller is still here. False when it no longer owns the run.

    False is a fact the caller has to act on: another controller has taken the
    directory over, so this one must stop touching its leases -- or this
    controller has already released the directory itself, which
    :func:`beat_state` tells apart and the heartbeat thread acts on
    differently.

    Anything that cannot be read **raises** instead -- this process's own boot
    id or pid namespace, or the record itself. One failed read used to come back
    as "not mine", which stopped the heartbeat for good and recorded a takeover
    that had not happened; a caller that cannot tell has to try again on the
    next tick.
    """
    return beat_state(run_dir, limits=limits) == "alive"


def beat_state(run_dir, *, limits=None) -> str:
    """One beat, and which of the three things it found.

    ``"alive"``
        the record is this process's and has been re-stamped.
    ``"released"``
        the record is this process's and **this process** released it. Beating
        it would re-stamp a freed directory as held, and worse, the thread
        would read the release as a takeover: :meth:`Heartbeat.stop` only joins
        for five seconds, so a beat can still be in flight when
        :func:`release_ownership` returns.
    ``"lost"``
        the record is somebody else's, **or a person released this directory
        on this controller's behalf** (:func:`disown_run` left ``disowned_by``
        in it). Both say the same thing to a beating controller: it does not
        hold this directory any more.
    """
    with _owner_lock(run_dir, limits=limits, operation="beat"):
        record = _owner_document(run_dir)
        mine = _written_by_this_process(record)
        if mine is None:
            raise OSError("cannot read this process's own identity; ownership is undecidable")
        if not mine:
            # Somebody else's record, released or not: either way this
            # controller no longer has the directory.
            return "lost"
        if record.get("disowned_by") is not None:
            # Released, but not by this controller, and that is the whole
            # scenario ``disown_run`` exists for: the controller it releases is
            # by definition one that was not answering -- storage stalled past
            # the expiry window -- so when it answers again, this is where it
            # finds out. Counted as "released" (the record is mine and marked
            # released) the thread ended without a word, :attr:`Heartbeat.lost`
            # stayed clear and ``Host.on_ownership_lost`` was never called:
            # maintenance and the Agent session kept working in a directory a
            # successor could already have claimed, until the next stage
            # boundary, which in a 93 hour run is hours away.
            return "lost"
        if record.get("released_at_wall") is not None:
            return "released"
        _write_owner(run_dir, {**record, "heartbeat_at_wall": now_wall()})
        return "alive"


def write_unless_taken_over(run_dir, write, *, what: str, limits=None) -> bool:
    """Perform ``write`` under the ownership lock unless the directory is somebody else's.

    The looser half of :func:`write_if_owned`, for a writer that runs for the
    whole length of a run rather than once on the way out. It refuses only the
    case that is certain -- a record on disk that another process wrote -- and
    writes into a directory nobody has claimed, because not every writer runs
    under a claim (a Host built straight from a task package, a child run's
    directory) and observation falling silent on those would be a worse fault
    than the one this prevents.

    Under the lock for the same reason as ``write_if_owned``: a check followed
    by a write is two steps. ``RuntimeObserver`` replaces both of its files
    whole, and the gap between "the record is still mine" and ``os.replace``
    is all a successor needs to claim the directory.

    A record nobody can read decides nothing -- it does not prove the
    directory is anyone else's -- so the write goes ahead and the reader is
    left to find out from its next beat.
    """
    with _owner_lock(run_dir, limits=limits, operation="write " + what):
        try:
            record = _owner_document(run_dir)
            taken = record is not None and _written_by_this_process(record) is False
        except (OSError, ValueError):
            taken = False
        if not taken:
            write()
            return True
    try:
        _append_history(run_dir, {"event": "run_write_declined", "what": what,
                                  "by_pid": os.getpid()})
    except OSError:
        pass
    return False


def write_if_owned(run_dir, write, *, what: str, limits=None) -> bool:
    """Perform ``write`` under the ownership lock, and only while this run is still ours.

    Returns whether it was performed. The lock is the point: a check and the
    write it guards have to be one step, or the window between them is exactly
    long enough for a successor to claim the directory.

    This exists for the writes a controller performs on its way out, after a
    long session in which its heartbeat may have expired and somebody may have
    taken the run over -- ``control/result.json`` above all, which
    ``multivac_rsi.run_result.write_result`` puts in place with an ``os.replace``
    and would therefore replace a live successor's summary with a dead
    predecessor's.

    A declined write is appended to the ownership journal rather than dropped:
    the journal is append-only and is where a successor and an auditor look, so
    one line there is the only record that somebody else tried to write here.
    """
    with _owner_lock(run_dir, limits=limits, operation="write " + what):
        if owns(run_dir):
            write()
            return True
    try:
        _append_history(run_dir, {"event": "run_write_declined", "what": what,
                                  "by_pid": os.getpid()})
    except OSError:
        pass
    return False


def release_ownership(run_dir, *, limits=None) -> bool:
    """Give the directory up, because this controller is finished with it.

    The record is kept and marked, not deleted: a successor needs to know that
    the last controller ended on purpose, and an auditor needs to know who it
    was. Without this, continuing a run in the same process was refused by the
    record the previous attempt had left behind.

    An :class:`OwnershipLockTimeout` here is the worst case this layer has, and
    it is deliberately not worked around. Writing the release without the lock
    would overwrite a successor's claim with a predecessor's "released", which
    is worse than a directory nobody can claim. So the timeout is recorded
    (:func:`_note_lock_timeout`) and the way back is an operator's
    ``force`` -- which :func:`owner_verdict` now has a path for, because the
    heartbeat of a controller stuck here has stopped.
    """
    with _owner_lock(run_dir, limits=limits, operation="release"):
        if not owns(run_dir):
            return False
        record = {**owner_record(run_dir), "released_at_wall": now_wall()}
        _write_owner(run_dir, record)
        _append_history(run_dir, {"event": "run_owner_released", "released": record})
        return True


def disown_run(run_dir, *, by: str, because: str, limits=None) -> dict:
    """Mark this run directory as nobody's, on a person's word, and record whose.

    Not a takeover: nothing is launched and no claim is made. This is the way
    back from the one state the automatic rules cannot resolve -- a controller
    whose main thread is wedged somewhere it will not return from, holding a
    directory whose receipts somebody needs. ``claim_ownership(force=True)``
    gets the directory *and starts a run in it*; there is no reason to start
    anything in order to rescue evidence, so this is the entry point that does
    only the releasing.

    A **beating** controller is never released this way. If its heartbeat is
    fresh, or its own pid is alive and beating, the run is working and the
    thing to do is stop it (``run_control.stop``) -- the invariant that a live
    controller is never taken away holds for people too, not only for code.

    Who and why go into the record itself (``disowned_by``,
    ``disowned_because``), not only into the journal: the next reader of that
    directory has to be able to tell a controller that finished from one a
    person released, and only the record travels with the run.
    """
    if not isinstance(by, str) or not by.strip():
        raise ValueError("a forced release has to name who is doing it")
    if not isinstance(because, str) or not because.strip():
        raise ValueError("a forced release has to say why; it is a human decision on record")
    with _owner_lock(run_dir, limits=limits, operation="disown"):
        record = _owner_document(run_dir)
        if record.get("released_at_wall") is not None:
            return record  # already nobody's; saying so twice records nothing new
        verdict = owner_verdict(run_dir)
        if verdict["reason"] in ("process_alive", "heartbeat_fresh"):
            raise OwnershipRefused(
                "this run is beating (%s, heartbeat %ss old); a working controller is not "
                "released by hand -- stop the run instead"
                % (verdict["reason"], verdict.get("heartbeat_age_s")))
        released = {**record, "released_at_wall": now_wall(), "disowned_by": by.strip(),
                    "disowned_because": because.strip(),
                    "disowned_verdict": verdict["reason"]}
        _write_owner(run_dir, released)
        _append_history(run_dir, {"event": "run_owner_disowned", "by": by.strip(),
                                  "because": because.strip(), "released": released,
                                  "verdict": {key: verdict[key] for key
                                              in ("reason", "heartbeat_age_s", "same_host",
                                                  "pid_comparable", "process_condition")
                                              if key in verdict}})
        return released


class OwnershipLost(RuntimeError):
    """This controller no longer owns the run directory it is working in.

    Raised at a stage boundary, not from the heartbeat thread: the point is to
    stop the main path before it builds a Host, leases a GPU or starts an Agent
    session in a directory that now belongs to somebody else.
    """


class Heartbeat:
    """Says a controller is alive, for exactly as long as it holds the directory.

    Started immediately after :func:`claim_ownership` and stopped immediately
    before :func:`release_ownership`, so there is no window in which the
    directory is held but unbeaten. There used to be two, and both are long:
    preparing the package, copying weights for a resume, verifying images and
    building the Host all happen before the Host's maintenance thread exists,
    and ``Host.close`` stops that thread before draining anything. A heartbeat
    that only covered the middle let another container on the same host take
    the run over -- without a force, because an expired heartbeat on the same
    hostname is exactly what a dead controller looks like.

    Sweeping stays in the Host's maintenance thread. The two must not share
    one: a sweep that skips a busy lease is still a sweep that can block on a
    backend, and nothing it does may be able to starve the beat.

    A beat that fails is retried on the next tick: the kind of failure goes
    into :attr:`failures`, and one note into the ownership journal per kind
    *per outage*, with a note naming that outage's kinds when beats start
    working again. Per kind for the whole run was not the same thing: the
    second outage of the same kind wrote a ``run_heartbeat_recovered`` with no
    failure before it, so the journal recorded a recovery from nothing. A beat that finds
    the record is somebody else's sets :attr:`lost`, announces it once and
    stops; a beat that finds this controller's own released record stops
    without announcing anything, because that is this controller finishing.

    Ownership lost before the controller has anything to tell is not dropped:
    :meth:`notify` calls the callback at once when :attr:`lost` is already set,
    and the controller also asks :attr:`lost` at each stage boundary. The
    attribute on its own was not enough -- the thread that found the directory
    gone had already ended, so a callback registered afterwards was registered
    on nothing and the controller went on to build a Host, lease a GPU and
    start an Agent in a directory that was not its own.
    """

    def __init__(self, run_dir, *, interval_s: float | None = None, limits=None):
        import threading
        self.run_dir = Path(run_dir)
        self.limits = DEFAULT_LIMITS if limits is None else limits
        self.interval_s = float(self.limits.heartbeat_interval_s if interval_s is None else interval_s)
        if self.interval_s <= 0:
            raise ValueError("heartbeat interval must be positive")
        #: When a beat last landed, on the monotonic clock. The claim counts as
        #: one: ``claim_ownership`` wrote the stamp this is measured against.
        self._beat_at = time.monotonic()
        self.lost = threading.Event()
        #: Every kind of beat failure this run has seen, in the order first seen.
        self.failures: list[str] = []
        #: The kinds already noted in the outage going on now; cleared on recovery.
        self._outage: list[str] = []
        #: Called once, from whichever thread first holds both facts, if
        #: ownership is lost. Set it through :meth:`notify`, which also covers
        #: the case where it was lost before there was anything to tell.
        self.on_lost = None
        self._announced = False
        self._notify_lock = threading.RLock()
        self._failing = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._tick, name="multivac-rsi-heartbeat", daemon=True)

    def start(self) -> "Heartbeat":
        self._thread.start()
        return self

    def first_beat(self) -> None:
        """Beat once, now, and let the failure out: proof that beating works.

        Starting a thread proves a thread started. Whether a beat can *land* is
        the question, and it was never asked -- so a heartbeat that could never
        write (an unreadable identity, a read-only filesystem, a lock held by
        somebody wedged) was invisible to the controller: :attr:`failures` is
        in memory and nothing in the platform read it, while the stamp stayed
        at the claim and aged out. A successor on this host then took the run
        over without a force, while it was alive and working.
        """
        state = beat_state(self.run_dir, limits=self.limits)
        if state != "alive":
            raise OwnershipRefused("this run directory is %s before its first beat, so there is "
                                   "nothing here to beat for" % state)
        self._beat_at = time.monotonic()

    @property
    def unbeaten_s(self) -> float:
        """How long since a beat landed, or since the claim if none has yet."""
        return max(0.0, time.monotonic() - self._beat_at)

    @property
    def unbeaten_past_takeover(self) -> bool:
        """Whether this run has gone unbeaten long enough for a successor to take it.

        The successor's own rule, asked about ourselves: once nothing has
        beaten for the expiry window, a controller on this host may claim this
        directory **without a force**, because an expired heartbeat on the same
        hostname is exactly what a dead controller looks like. Carrying on past
        that point is the hazard this whole layer exists to prevent -- two
        controllers holding one run's cards -- and it is not hypothetical: beats
        fail for as long as the filesystem is unwell, and nothing in the process
        would otherwise notice. The main path asks this at every stage
        boundary, beside :attr:`lost`.
        """
        return self.unbeaten_s > self.limits.heartbeat_interval_s * self.limits.expiry_intervals

    def notify(self, on_lost) -> bool:
        """Register what to call if ownership is lost; call it now if it already is.

        Returns whether it was called. A controller has nothing to tell until
        it has a Host, and the window before that is exactly the one this
        thread was added to cover -- so by the time the callback arrives the
        thread may already have found the directory gone and ended.
        """
        with self._notify_lock:
            self.on_lost = on_lost
        return self._announce()

    def _announce(self) -> bool:
        """Call ``on_lost`` exactly once, from whichever thread first has both facts."""
        with self._notify_lock:
            if self._announced or self.on_lost is None or not self.lost.is_set():
                return False
            self._announced = True
            callback = self.on_lost
        try:
            callback()
        except Exception:  # noqa: BLE001 - saying so must not be what stops the run
            pass
        return True

    def _note(self, event: str, **data) -> None:
        """One line in the ownership journal. In memory it dies with the process."""
        try:
            _append_history(self.run_dir, {"event": event, **data})
        except Exception:  # noqa: BLE001 - a note is never worth the thread
            pass

    def stop(self) -> None:
        """Stop beating. Safe on a heartbeat that never started.

        ``join`` on an unstarted thread raises ``RuntimeError``, and this is
        called from the teardown that also has to give the directory back --
        where one raise costs the release, and an unreleased record blocks the
        next controller with a process that is already gone.
        """
        self._stop.set()
        if self._thread.ident is not None:
            self._thread.join(timeout=5)

    def _tick(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                state = beat_state(self.run_dir, limits=self.limits)
            except Exception as error:  # noqa: BLE001 - one unreadable file is not a lost run
                kind = type(error).__name__
                self._failing = True
                if kind not in self.failures:
                    self.failures.append(kind)
                if kind not in self._outage:
                    self._outage.append(kind)
                    self._note("run_heartbeat_failed", error_type=kind)
                continue
            if state == "alive":
                self._beat_at = time.monotonic()
                if self._failing:
                    self._failing = False
                    self._note("run_heartbeat_recovered", after=list(self._outage))
                    self._outage.clear()
                continue
            if state == "released" or self._stop.is_set():
                # This controller is the one finishing. Saying it was taken over
                # would put a takeover that never happened in the journal.
                return
            self.lost.set()
            self._announce()
            return


def start_heartbeat(run_dir, *, interval_s: float | None = None, limits=None) -> Heartbeat:
    """Start beating for a directory this process has just claimed.

    One beat is taken here, synchronously, before the thread starts: see
    :meth:`Heartbeat.first_beat` for why starting the thread was not enough. A
    first beat that cannot be made raises, and both call sites give the claim
    back -- claimed but unbeaten is the one state nobody can resolve.
    """
    heartbeat = Heartbeat(run_dir, interval_s=interval_s, limits=limits)
    heartbeat.first_beat()
    return heartbeat.start()


def _can_reclaim(backend) -> bool:
    """Whether this backend can destroy a unit a previous process provisioned."""
    try:
        return bool(getattr(backend.capabilities(), RECLAIM_CAPABILITY, False))
    except Exception:
        return False


def reclaim_open_leases(run_dir, backend) -> list[str]:
    """Account for every lease this run still holds. Returns the ids confirmed released.

    A record is dropped only when the backend confirms the unit is gone. Three
    things keep a record instead, and each is reported rather than hidden:

    * the backend cannot tear down a unit it did not provision (``destroy``
      looks the handle up in that process's own table and answers ``gone`` for
      anything it has never seen, which would make a successor announce a
      release that never happened) -- unless it can ``adopt_recorded_unit``
      (e.g. a remote scheduler), which takes the record's unit name and namespace as written; a
      record without a namespace is then reported, not stopped;
    * there is no handle yet, because the predecessor died while submitting;
    * ``destroy`` failed, or did not confirm the unit stopped.

    Idempotent for the records it drops: a second call over the same directory
    finds nothing to drop, which is what makes a repeated takeover safe.
    """
    return reclaim_open_leases_detailed(run_dir, backend)["reclaimed"]


def reclaim_open_leases_detailed(run_dir, backend, *, run_id: str | None = None) -> dict:
    """:func:`reclaim_open_leases`, saying what became of every record.

    Returns ``{"reclaimed": [lease ids], "needs_inspection": [{"lease_id",
    "reason", ...}]}``. With ``run_id``, a record that names another run is
    never touched: it is reported as ``belongs_to_another_run``.
    """
    held = HeldLeases(held_dir(run_dir))
    entries = held.entries()
    if not entries:
        return {"reclaimed": [], "needs_inspection": []}
    reclaimed, inspect = [], []
    reclaims = _can_reclaim(backend)
    for entry in entries:
        lease_id, handle = str(entry["lease_id"]), entry.get("handle")
        if run_id is not None and entry.get("run_id") != run_id:
            inspect.append({"lease_id": lease_id, "reason": "belongs_to_another_run",
                            "run_id": entry.get("run_id")})
            continue
        if not handle:
            inspect.append({"lease_id": lease_id, "reason": entry.get("state") or "no_handle"})
            continue
        if not reclaims:
            # A backend that can take on a recorded unit by name is
            # handed this record's own handle and namespace, verbatim.
            adopt = getattr(backend, "adopt_recorded_unit", None)
            if not callable(adopt):
                inspect.append({"lease_id": lease_id, "reason": "backend_cannot_reclaim_foreign_units",
                                "backend": entry.get("backend"), "handle": handle})
                continue
            if not isinstance(entry.get("namespace"), str):
                inspect.append({"lease_id": lease_id, "reason": "missing_namespace_cannot_stop_automatically",
                                "backend": entry.get("backend"), "handle": handle})
                continue
            try:
                handle = adopt(str(handle), entry["namespace"], lease_id)
            except Exception as error:
                inspect.append({"lease_id": lease_id, "reason": "adopt_refused",
                                "error_type": type(error).__name__, "handle": handle})
                continue
        try:
            report = backend.destroy(handle)
        except Exception as error:
            inspect.append({"lease_id": lease_id, "reason": "destroy_failed",
                            "error_type": type(error).__name__})
            continue
        final = getattr(getattr(report, "final_state", None), "value", None)
        if final is not None and final != "gone":
            inspect.append({"lease_id": lease_id, "reason": "release_unconfirmed", "final_state": final})
            continue
        held.drop(lease_id)
        reclaimed.append(lease_id)
    _append_history(run_dir, {"event": "leases_reclaimed", "reclaimed": reclaimed,
                              "needs_inspection": inspect})
    return {"reclaimed": reclaimed, "needs_inspection": inspect}


__all__ = ["HEARTBEAT_EXPIRY_INTERVALS", "HEARTBEAT_INTERVAL_S", "HISTORY_FILE", "LOCK_FILE", "OWNER_FILE",
           "OWNERSHIP_NAMES", "RECLAIM_CAPABILITY", "SCHEMA", "Heartbeat", "OwnershipLost",
           "OwnershipRefused", "start_heartbeat", "beat", "beat_state", "boot_id",
           "write_if_owned", "write_unless_taken_over", "process_condition",
           "OwnershipLimits", "OwnershipLockTimeout",
           "DEFAULT_LIMITS", "LOCK_TIMEOUT_FILE", "LOCK_TIMEOUT_S", "LOCK_POLL_S",
           "lock_holders", "parse_ownership", "another_owner", "disown_run",
           "claim_ownership", "expiry_s", "machine_id", "now_wall", "only_ownership_records",
           "owner_record", "owner_verdict", "owns", "pid_namespace", "process_start_ticks",
           "reclaim_open_leases", "reclaim_open_leases_detailed", "release_ownership"]
