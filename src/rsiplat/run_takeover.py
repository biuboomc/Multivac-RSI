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
from pathlib import Path

from rsiplat.compute.held_leases import HeldLeases, held_dir

#: How often a live controller beats its heartbeat.
HEARTBEAT_INTERVAL_S = 30.0
#: A heartbeat older than this many intervals is not a live controller -- but
#: only where nothing better than the heartbeat can be observed.
HEARTBEAT_EXPIRY_INTERVALS = 3
#: Ownership record, relative to the run directory.
OWNER_FILE = "control/owner.json"
#: The lock every change of ownership is made under.
LOCK_FILE = "control/owner.lock"
#: Append-only record of every claim, handover and release.
HISTORY_FILE = "control/resume_history.jsonl"
SCHEMA = "rsiplat.run_owner.v1"
#: The only names ownership writes into ``control/``. A startup check asks for
#: this because the claim is made *before* anything else is written, so "this
#: run directory is still untouched" has to mean "untouched but for the claim".
OWNERSHIP_NAMES = frozenset({Path(OWNER_FILE).name, Path(LOCK_FILE).name, Path(HISTORY_FILE).name})
#: A backend declares this (on its ``Capabilities``) when it can destroy a unit
#: from a held-lease record alone, in a process that never provisioned it.
RECLAIM_CAPABILITY = "reclaims_foreign_units"


class OwnershipRefused(ValueError):
    """This controller may not have this run directory -- and has written nothing to it.

    Its own type, because the one thing every caller has to know is that
    nothing happened: a controller refused here has not bound an authority, not
    rewritten ``task_spec.json``, not appended to a ledger, and must not write
    its refusal either. ``rsiplat.run_config.main`` catches it before the
    handler that would otherwise ``os.replace`` ``control/result.json`` of the
    live run it was refused from.
    """


def now_wall() -> float:
    """The wall clock, as one function so a test can move it."""
    return time.time()


def expiry_s() -> float:
    return HEARTBEAT_INTERVAL_S * HEARTBEAT_EXPIRY_INTERVALS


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
def _owner_lock(run_dir):
    """Serialise every change of ownership, so a check and its write are one step."""
    try:
        import fcntl
    except ImportError:  # not Linux; the race stays, and there is nothing better here
        yield
        return
    path = Path(run_dir) / LOCK_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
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
    base = {"previous": record, "heartbeat_age_s": round(age, 3),
            "pid_comparable": comparable, "same_host": same_host, "forced": False}
    if record.get("released_at_wall"):
        return {**base, "owned": False, "reason": "released"}
    if comparable:
        gone = _process_gone(record)
        if gone is False:
            # Running, whatever the heartbeat says. A busy controller is not a dead one.
            return {**base, "owned": True, "reason": "process_alive"}
        if gone is True:
            return {**base, "owned": False, "reason": "process_gone"}
        # No process identity in the record: the heartbeat is all there is.
    # Everything else is decided by the heartbeat alone, because nothing else
    # here can be trusted to identify the writer: another pod on this node
    # shares the kernel's boot id and the image's machine id, and a rebooted
    # host comes back with the same hostname. A fresh heartbeat is therefore a
    # live controller until proven otherwise.
    if age <= expiry_s():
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


def claim_ownership(run_dir, *, force: bool = False) -> dict:
    """Take ownership of this run directory, or refuse because somebody else owns it.

    Returns the record written. Every claim, and the verdict it was made on, is
    appended to ``control/resume_history.jsonl`` -- including an operator's
    ``force``, which is the one decision this module cannot make itself.
    """
    here_boot, here_namespace = boot_id(), pid_namespace()
    if here_boot is None or here_namespace is None:
        # Recording None for either would make every later read of this record
        # say "that is not my process", and the heartbeat would stop on its own
        # claim. A controller that cannot name itself does not take a run.
        raise OwnershipRefused("cannot read this process's own boot id and pid namespace; "
                               "refusing to claim a run directory it could not prove it holds")
    with _owner_lock(run_dir):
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
                  "heartbeat_interval_s": HEARTBEAT_INTERVAL_S}
        _write_owner(run_dir, record)
        _append_history(run_dir, {"event": "run_owner_claimed", "previous": verdict.get("previous"),
                                  "verdict": {key: verdict[key] for key
                                              in ("reason", "same_host", "pid_comparable", "forced")
                                              if key in verdict},
                                  "claimed": record})
        return record


def owns(run_dir) -> bool:
    """True when the record on disk is this very process -- and provably so."""
    return _is_this_process(owner_record(run_dir)) is True


def beat(run_dir) -> bool:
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
    return beat_state(run_dir) == "alive"


def beat_state(run_dir) -> str:
    """One beat, and which of the three things it found.

    ``"alive"``
        the record is this process's and has been re-stamped.
    ``"released"``
        the record is this process's and already marked released. Beating it
        would re-stamp a freed directory as held, and worse, the thread would
        read the release as a takeover: :meth:`Heartbeat.stop` only joins for
        five seconds, so a beat can still be in flight when
        :func:`release_ownership` returns.
    ``"lost"``
        the record is somebody else's.
    """
    with _owner_lock(run_dir):
        record = _owner_document(run_dir)
        mine = _written_by_this_process(record)
        if mine is None:
            raise OSError("cannot read this process's own identity; ownership is undecidable")
        if not mine:
            # Somebody else's record, released or not: either way this
            # controller no longer has the directory.
            return "lost"
        if record.get("released_at_wall") is not None:
            return "released"
        _write_owner(run_dir, {**record, "heartbeat_at_wall": now_wall()})
        return "alive"


def write_if_owned(run_dir, write, *, what: str) -> bool:
    """Perform ``write`` under the ownership lock, and only while this run is still ours.

    Returns whether it was performed. The lock is the point: a check and the
    write it guards have to be one step, or the window between them is exactly
    long enough for a successor to claim the directory.

    This exists for the writes a controller performs on its way out, after a
    long session in which its heartbeat may have expired and somebody may have
    taken the run over -- ``control/result.json`` above all, which
    ``rsiplat.run_result.write_result`` puts in place with an ``os.replace``
    and would therefore replace a live successor's summary with a dead
    predecessor's.

    A declined write is appended to the ownership journal rather than dropped:
    the journal is append-only and is where a successor and an auditor look, so
    one line there is the only record that somebody else tried to write here.
    """
    with _owner_lock(run_dir):
        if owns(run_dir):
            write()
            return True
    try:
        _append_history(run_dir, {"event": "run_write_declined", "what": what,
                                  "by_pid": os.getpid()})
    except OSError:
        pass
    return False


def release_ownership(run_dir) -> bool:
    """Give the directory up, because this controller is finished with it.

    The record is kept and marked, not deleted: a successor needs to know that
    the last controller ended on purpose, and an auditor needs to know who it
    was. Without this, continuing a run in the same process was refused by the
    record the previous attempt had left behind.
    """
    with _owner_lock(run_dir):
        if not owns(run_dir):
            return False
        record = {**owner_record(run_dir), "released_at_wall": now_wall()}
        _write_owner(run_dir, record)
        _append_history(run_dir, {"event": "run_owner_released", "released": record})
        return True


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

    def __init__(self, run_dir, *, interval_s: float | None = None):
        import threading
        self.run_dir = Path(run_dir)
        self.interval_s = float(HEARTBEAT_INTERVAL_S if interval_s is None else interval_s)
        if self.interval_s <= 0:
            raise ValueError("heartbeat interval must be positive")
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
        self._thread = threading.Thread(target=self._tick, name="rsiplat-heartbeat", daemon=True)

    def start(self) -> "Heartbeat":
        self._thread.start()
        return self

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
                state = beat_state(self.run_dir)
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


def start_heartbeat(run_dir, *, interval_s: float | None = None) -> Heartbeat:
    """Start beating for a directory this process has just claimed."""
    return Heartbeat(run_dir, interval_s=interval_s).start()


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

    * the backend cannot tear down a unit it did not provision (no production
      backend can today: ``destroy`` looks the handle up in that process's own
      table and answers ``gone`` for anything it has never seen, which would
      make a successor announce a release that never happened);
    * there is no handle yet, because the predecessor died while submitting;
    * ``destroy`` failed, or did not confirm the unit stopped.

    Idempotent for the records it drops: a second call over the same directory
    finds nothing to drop, which is what makes a repeated takeover safe.
    """
    held = HeldLeases(held_dir(run_dir))
    entries = held.entries()
    if not entries:
        return []
    reclaimed, inspect = [], []
    reclaims = _can_reclaim(backend)
    for entry in entries:
        lease_id, handle = str(entry["lease_id"]), entry.get("handle")
        if not handle:
            inspect.append({"lease_id": lease_id, "reason": entry.get("state") or "no_handle"})
            continue
        if not reclaims:
            inspect.append({"lease_id": lease_id, "reason": "backend_cannot_reclaim_foreign_units",
                            "backend": entry.get("backend"), "handle": handle})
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
    return reclaimed


__all__ = ["HEARTBEAT_EXPIRY_INTERVALS", "HEARTBEAT_INTERVAL_S", "HISTORY_FILE", "LOCK_FILE", "OWNER_FILE",
           "OWNERSHIP_NAMES", "RECLAIM_CAPABILITY", "SCHEMA", "Heartbeat", "OwnershipLost",
           "OwnershipRefused", "start_heartbeat", "beat", "beat_state", "boot_id",
           "write_if_owned",
           "claim_ownership", "expiry_s", "machine_id", "now_wall", "only_ownership_records",
           "owner_record", "owner_verdict", "owns", "pid_namespace", "process_start_ticks",
           "reclaim_open_leases", "release_ownership"]
