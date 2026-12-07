"""Storage limits for runs, and reclaiming what finished runs retain.

A run keeps what it produces under its run directory. Large frozen payloads
(models, checkpoints) are stored once in the shared artifact object store
(``multivac_rsi.artifacts.ObjectStore``) and hard-linked into each run, so their
space comes back only when no run links them any more.

Limits (``storage`` in a run config, or the site profile's defaults):
``min_free_bytes`` (default 300 GiB) refuses research submissions
(``train.submit``, ``infer.submit``) while the volume has less free space,
``warn_free_bytes`` (default 500 GiB) journals a warning, and
``max_run_bytes`` (default none) refuses them while the run's own data is
larger. A run node is not recorded below the floor either.

Reclaiming (``python -m multivac_rsi.storage``; nothing is removed without
``--apply``):

``reclaim``  every run under one root, then the store, in one command:
             ``--keep trajectories`` drops all payloads (the selected candidate
             included), ``--keep selected`` keeps that one, ``--keep nothing``
             deletes the runs. ``--strays`` also removes directories under the
             root that are not runs, and ``--now`` collects without the grace
             periods, so nothing waits in ``trash/`` and nothing can be
             restored. A refused run is named and the rest go on.
``status``   free space, the store, and per run what releasing it would free.
``release``  a finished run at one level:
             ``compact``  replace run files that duplicate a store payload with
                          links to it; nothing is lost;
             ``payload``  also drop the run's links to store payloads, except
                          its selected candidate; ``gc`` can then free them;
             ``delete``   the whole run directory.
             A pinned run, a run whose controller is alive or whose evidence
             changed within the quiet period is refused. The run records
             ``control/storage_release.json`` and can no longer be resumed.
``gc``       move store objects that no run links to ``trash/`` once they are
             older than the grace period, and delete trash older than its own
             grace period; ``--restore SHA`` brings an object back from trash.
``pin``/``unpin``  protect a run, or one of its nodes, from release and pruning.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import threading
import time
from multivac_rsi import legacy_identifiers

GIB = 1 << 30
STORAGE_DEFAULTS = {"min_free_bytes": 300 * GIB, "warn_free_bytes": 500 * GIB, "max_run_bytes": None}
RELEASE_SCHEMA = "multivac_rsi.storage_release.v1"
PIN_FILE = "control/storage_pin.json"
RELEASE_FILE = "control/storage_release.json"
LEVELS = ("compact", "payload", "delete")
#: Files below this size are evidence, never worth relinking or dropping.
MIN_PAYLOAD_BYTES = 1 << 20
DAY = 86400
#: The one Agent operation that adds a weight set, and so the one that has to
#: make room for it (``BudgetSpec.max_concurrent_weight_sets``).
WEIGHT_PRODUCING_OP = "train.submit"
#: Files whose changes mean a run is still active.
ACTIVITY = ("ledger.jsonl", "monitor_trajectory.jsonl", "gate_audit.jsonl", "heval/broker_state.json")


class StorageError(ValueError):
    """A reclaim request that is refused before anything is removed."""


def parse_storage(raw) -> dict:
    if not isinstance(raw, dict):
        raise ValueError("storage must be an object")
    unknown = set(raw) - set(STORAGE_DEFAULTS)
    if unknown:
        raise ValueError("storage has unknown fields: " + ", ".join(sorted(unknown)))
    limits = {**STORAGE_DEFAULTS, **raw}
    for name, value in limits.items():
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError("storage." + name + " must be a nonnegative integer or null")
    if None not in (limits["min_free_bytes"], limits["warn_free_bytes"]) and limits["warn_free_bytes"] < limits["min_free_bytes"]:
        raise ValueError("storage.warn_free_bytes must not be below min_free_bytes")
    return limits


def free_bytes(path) -> int:
    path = Path(path)
    while not path.exists() and path.parent != path:
        path = path.parent
    return shutil.disk_usage(path).free


def _files(root: Path):
    for directory, _dirs, names in os.walk(root):
        for name in names:
            path = Path(directory) / name
            try:
                info = path.lstat()
            except OSError:
                continue
            if stat.S_ISREG(info.st_mode):
                yield path, info


def run_bytes(run_dir) -> int:
    """Bytes of distinct files under a run directory, including linked store payloads."""
    seen, total = set(), 0
    for _path, info in _files(Path(run_dir)):
        if (info.st_dev, info.st_ino) not in seen:
            seen.add((info.st_dev, info.st_ino))
            total += info.st_size
    return total


#: Where a run records what its weight budget removed, relative to the run
#: directory. Read on a failure path, never on a hot one.
EVICTION_RECORD = "control/weight_evictions.jsonl"

#: The one reason that says a path is another run's to give up.
CHILD_RUN_REASON = "the path belongs to a child run, which gives up its own products"


def _artifacts(record) -> list:
    """The artifact ids an evicted set's paths ran through."""
    return sorted({part for path in record["paths"] for part in Path(path).parts
                   if part.startswith("art-")})


def evicted_artifacts(run_dir) -> dict:
    """Artifact id -> what the weight budget recorded when it removed it.

    Empty when the run has given nothing up, which is the common case; this is
    read only when something asks for bytes that are not there.
    """
    found: dict = {}
    path = Path(run_dir) / EVICTION_RECORD
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return found
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        for artifact in row.get("artifacts") or ():
            if isinstance(artifact, str):
                found[artifact] = row
    return found


def released_weight_paths(run_dir) -> frozenset:
    """Run-relative paths the weight retention budget removed, from its record.

    The companion of :func:`evicted_artifacts` for a consumer that knows a path
    rather than an artifact id. The Broker's retained candidates are frozen
    directories under ``heval/frozen_candidates``, and a weight set made only of
    those carries no artifact id at all, so an id index cannot answer for them.
    """
    found: set = set()
    path = Path(run_dir) / EVICTION_RECORD
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return frozenset()
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        for one in row.get("paths") or ():
            if isinstance(one, str):
                found.add(one)
    return frozenset(found)


class StorageGuard:
    """Refuses research submissions while a run's storage limits are reached."""

    def __init__(self, run_dir, limits, journal=None, *, recount_s=300.0,
                 weight_sets=None, object_store=None):
        self.run_dir, self.limits, self.journal = Path(run_dir), dict(limits), journal
        self.recount_s = recount_s
        self._size = None
        self._warned_at = None
        self._lock = threading.Lock()
        #: How many weight sets may sit on this run's disk at once. ``None``
        #: leaves the count unbounded, which is what every run did before this
        #: dimension existed.
        self.weight_set_limit = None if weight_sets is None else int(weight_sets)
        #: The shared object store, so eviction can refuse to touch it: its
        #: payloads are reclaimed by ``gc``, which counts links across runs.
        self.object_store = Path(object_store) if object_store else None

    def _run_bytes(self):
        now = time.monotonic()
        if self._size is None or now - self._size[0] >= self.recount_s:
            self._size = (now, run_bytes(self.run_dir))
        return self._size[1]

    def _note(self, event, **fields):
        if self.journal is not None:
            self.journal.append(event, **fields)

    def check(self, op):
        from multivac_rsi.task_actions import TaskActionError
        with self._lock:
            free = free_bytes(self.run_dir)
            floor = self.limits.get("min_free_bytes")
            if floor is not None and free < floor:
                self._note("storage_limit_reached", op=op, limit="min_free_bytes", free_bytes=free)
                raise TaskActionError("storage limit reached: the volume's free space is below this run's floor; "
                                      "research submissions are refused until an operator frees space")
            cap = self.limits.get("max_run_bytes")
            if cap is not None and self._run_bytes() > cap:
                self._note("storage_limit_reached", op=op, limit="max_run_bytes", run_bytes=self._size[1])
                raise TaskActionError("storage limit reached: this run's data exceeds its configured cap; "
                                      "research submissions are refused")
            warn = self.limits.get("warn_free_bytes")
            if warn is not None and free < warn and (self._warned_at is None or time.monotonic() - self._warned_at > 3600):
                self._warned_at = time.monotonic()
                self._note("storage_low", op=op, free_bytes=free)
            if op == WEIGHT_PRODUCING_OP:
                self._hold_weight_budget(op)

    def _hold_weight_budget(self, op) -> None:
        """Make room for one more weight set, or refuse and name what holds them.

        Nothing is journalled while a run stays under its ceiling: a row per
        submission would say only that the budget was not reached, and the rows
        that do appear -- an eviction, a refusal -- are the ones the count can
        be replayed from.
        """
        from multivac_rsi.task_actions import TaskActionError
        from multivac_rsi import weight_sets as weight_sets_module
        limit = self.weight_set_limit
        if limit is None:
            return
        census = weight_sets_module.census(self.run_dir)
        # The submission about to run adds one, so the run has to be at limit-1
        # before it starts rather than at the limit.
        room = limit - 1
        if census.count <= room:
            # Under the ceiling: nothing to give up, and nothing to say. The
            # pre-check below journals a row for every set it cannot give up,
            # and running it here added one row per submission that recorded
            # only that the budget was not reached -- unbounded, and against
            # the rule that the rows which appear are the ones the count can be
            # replayed from.
            return
        # Refuse before removing anything that cannot be enough. Measured
        # before this: a run at 4 sets with one evictable and a ceiling of 3
        # deleted that one and was refused anyway -- an irreversible delete for
        # nothing. The sets a child run holds are counted and are not this
        # run's to remove, so they are named rather than tried.
        givable = []
        for one in census.evictable:
            reason = next((self._refuse_eviction(p) for p in one.paths
                           if self._refuse_eviction(p) is not None), None)
            if reason is None:
                givable.append(one)
            else:
                # Journalled here rather than at the removal, because the
                # removal is not attempted: the reason a set could not be given
                # up is the evidence an operator needs either way.
                self._note("weight_eviction_refused", op=op, limit=limit, reason=reason,
                           path=str(one.paths[0]), weight_set=one.record(self.run_dir))
        if census.count - len(givable) > room:
            self._refuse_weight_budget(op, limit, census, held_back=len(census.evictable) - len(givable))
        for one in census.evictable:
            if census.count <= room:
                break
            if self._evict(one, op=op, limit=limit, before=census.count):
                census = weight_sets_module.census(self.run_dir, records=census.records)
        if census.count <= room:
            return
        self._refuse_weight_budget(op, limit, census)

    def _refuse_weight_budget(self, op, limit, census, *, held_back: int = 0) -> None:
        """Say no, and name every set that is holding a slot."""
        from multivac_rsi.task_actions import TaskActionError
        holders = census.holders()
        children = sum(1 for one in census.sets
                       if any(self._refuse_eviction(p) == CHILD_RUN_REASON for p in one.paths))
        self._note("weight_budget_refused", op=op, limit=limit, weight_sets=census.count,
                   kept=holders, child_run_sets=children, held_back=held_back)
        held = "; ".join("%s (%s)" % (one["paths"][0], ", ".join(one["protected"]) or "a child run")
                         for one in holders[:4])
        extra = ""
        if children:
            extra = ("; %d of them belong to child runs, which give up their own products"
                     % children)
        from multivac_rsi.weight_sets import WEIGHT_WORKING_SET
        # The number to declare, in the refusal itself: a run whose ceiling is
        # below the working set cannot train at all, and the operator reading
        # this at hour three should not have to derive that.
        advice = ""
        if limit < WEIGHT_WORKING_SET:
            advice = ("; a run that trains needs %d at once -- the base it adopted, the current "
                      "best candidate and the newest one -- so this configuration declares "
                      "max_concurrent_weight_sets %d" % (WEIGHT_WORKING_SET, WEIGHT_WORKING_SET))
        raise TaskActionError(
            "weight retention budget reached: this run keeps %d weight sets on disk and its "
            "budget allows %d at once, and none of the rest may be given up%s%s%s; research "
            "submissions are refused"
            % (census.count, limit, ": " + held if held else "", extra, advice))

    def _refuse_eviction(self, path) -> str | None:
        """Why this path may not be removed, or ``None`` when it may be.

        The run directory itself is refused: this function is the boundary, and
        a boundary that answers "yes" for the root would let a cleanup path
        remove the whole run. Nothing reaches it today -- a product path is at
        least two levels deeper -- which is exactly why it has to be written
        here rather than relied on elsewhere.

        A child run's directory is refused too. The census counts a child's
        products, because that is where a layered run's weights live and a
        parent that did not count them would report a number no disk agrees
        with. Deleting them is a different question, and the answer is no: a
        child run is another run, with its own records, its own budget, its own
        result page and its own guard. Measured before this clause: a parent's
        ``train.submit`` removed a child's scored candidate and journalled the
        eviction in the *parent's* ledger, so replaying the child's own ledger
        could not account for its own disk. The parent now refuses at the gate
        instead, naming how many sets its children hold, and each run gives up
        only what it produced.

        There is no separate object-store clause: the store is required to live
        outside any single run directory (``run_config`` refuses a
        configuration that puts it inside one), so containment above is what
        protects it, and a second clause would only look like the protection
        while never being the one that fired.
        """
        root = self.run_dir.resolve()
        path = Path(path)
        try:
            resolved = path.resolve()
        except OSError:
            return "the path cannot be resolved"
        if resolved == root or root not in resolved.parents:
            return "the path resolves outside this run directory"
        if path == root or root not in path.parents:
            return "the path is not under this run directory"
        from multivac_rsi.child_runs import CHILDREN_DIR
        if path.relative_to(root).parts[0] == CHILDREN_DIR:
            return CHILD_RUN_REASON
        # Every component of the path as given, because a link between the run
        # directory and the product would let a removal reach bytes this run
        # does not own -- and the resolved path above cannot show it.
        current = root
        for part in path.relative_to(root).parts:
            current = current / part
            try:
                if current.is_symlink():
                    return "a path component is a symbolic link"
            except OSError:
                return "a path component cannot be read"
        return None

    def _evict(self, one, *, op, limit, before) -> bool:
        """Remove one weight set. A refusal or a failure is journalled, not raised."""
        from multivac_rsi.artifacts import remove_tree
        record = one.record(self.run_dir)
        for path in one.paths:
            reason = self._refuse_eviction(path)
            if reason is not None:
                self._note("weight_eviction_refused", op=op, limit=limit, reason=reason,
                           path=str(path), weight_set=record)
                return False
        freed = record["frees_bytes"]
        started = time.monotonic()
        for path in one.paths:
            try:
                remove_tree(path)
            except Exception as error:  # noqa: BLE001
                # A run does not fail because it could not give up a product;
                # if the ceiling still cannot be met, the refusal above says
                # so. Not ``OSError`` alone: the cleanup path's own escape
                # guard raises ValueError, and that reached the Agent as a bare
                # ValueError from train.submit with nothing in the journal.
                self._note("weight_eviction_failed", op=op, limit=limit, path=str(path),
                           error=type(error).__name__, weight_set=record,
                           took_s=round(time.monotonic() - started, 3))
                return False
        # The removal happens while this guard's lock is held and every
        # *.submit goes through that lock, so how long it took is part of the
        # record rather than something to reconstruct from timestamps.
        took = round(time.monotonic() - started, 3)
        self._note("weight_set_evicted", op=op, limit=limit, weight_sets_before=before,
                   weight_sets_after=before - 1, freed_bytes=freed, weight_set=record,
                   took_s=took)
        self._record_eviction(record, freed=freed, took_s=took)
        return True

    def _record_eviction(self, record, *, freed: int, took_s: float) -> None:
        """Append what the budget removed to the run's own record of it.

        The journal already carries the row; this file is what the *failure*
        path reads. A run that is later asked for a candidate whose bytes the
        budget gave up has to say so by name rather than raise a bare
        FileNotFoundError, and it cannot scan a trajectory journal to find out
        (``multivac_rsi.training_action.candidate_for_job``).
        """
        path = self.run_dir / EVICTION_RECORD
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"schema_version": "multivac_rsi.weight_eviction.v1",
                                         "paths": record["paths"], "artifacts": _artifacts(record),
                                         "frees_bytes": freed, "took_s": took_s},
                                        sort_keys=True) + "\n")
        except OSError:
            # Recording is not the eviction: a run that cannot write this file
            # has still given the bytes up, and the journal row is already out.
            pass


# Inspection ----------------------------------------------------------------

def _payload_files(entry: Path) -> list:
    payload = entry / "payload"
    if payload.is_file() and not payload.is_symlink():
        return [(payload, payload.lstat())]
    return list(_files(payload)) if payload.is_dir() else []


def _store_files(store: Path) -> dict:
    """(device, inode) -> (object sha256, size, path) for every store payload file."""
    index = {}
    if (store / "objects").is_dir():
        for entry in (store / "objects").iterdir():
            for path, info in _payload_files(entry):
                index[(info.st_dev, info.st_ino)] = (entry.name, info.st_size, path)
    return index


def store_index(store) -> dict:
    """(device, inode) -> (object sha256, size, path) for every store payload file."""
    return _store_files(Path(store))


def run_usage(run_dir, index) -> dict:
    """What one run holds: its own bytes, and which store objects it links.

    Its own bytes are the files nothing else links. The store payloads it links
    are returned as keys, because whether they come back when the run is
    released depends on the other runs, which only ``attribute`` sees.
    """
    own = total = files = 0
    linked = set()
    for _path, info in _files(Path(run_dir)):
        files += 1
        total += info.st_size
        key = (info.st_dev, info.st_ino)
        if key in index:
            linked.add(key)
        elif info.st_nlink == 1:
            own += info.st_size
    return {"files": files, "run_unique_bytes": own, "total_bytes": total, "linked": linked}


def attribute(usage, index) -> dict:
    """Split the store between runs: bytes one run alone links, and bytes several share."""
    holders: dict = {}
    for name, item in usage.items():
        for key in item["linked"]:
            holders.setdefault(key, set()).add(name)
    exclusive = dict.fromkeys(usage, 0)
    shared = 0
    for key, names in holders.items():
        if len(names) == 1:
            exclusive[next(iter(names))] += index[key][1]
        else:
            shared += index[key][1]
    return {"exclusive": exclusive, "shared_bytes": shared, "linked": set(holders)}


def _object_size(entry: Path) -> int:
    """What dropping this object returns: the files nothing else links."""
    return sum(info.st_size for _path, info in _payload_files(entry) if info.st_nlink == 1)


def _unlinked(entry: Path) -> bool:
    """True when no run links a payload file that dropping this object would free.

    Only the files at or above :data:`MIN_PAYLOAD_BYTES` decide, because those
    are the only ones a release ever drops: the small files beside a model (its
    config, its tokenizer settings) keep their links for as long as the run
    exists. Asking that every file be unlinked let a 3 KB ``config.json`` hold
    an 8 GiB checkpoint whose own link count was already 1, and the store kept
    hundreds of gigabytes that both release levels had finished with.
    """
    files = [info for _path, info in _payload_files(entry)]
    deciding = [info for info in files if info.st_size >= MIN_PAYLOAD_BYTES] or files
    return all(info.st_nlink == 1 for info in deciding)


def share_refusals(store) -> int:
    """How many snapshots stayed private: the line count of the store's record.

    An operator reading this report asks why a weights run costs two copies of
    its base. "26,877 objects, not one of them a model" answers that only
    together with this number, which is why it sits in the same dict
    (:meth:`multivac_rsi.artifacts.ObjectStore.record_refusal`).
    """
    from multivac_rsi.artifacts import SHARE_REFUSAL_RECORD
    try:
        with (Path(store) / SHARE_REFUSAL_RECORD).open(encoding="utf-8") as stream:
            return sum(1 for line in stream if line.strip())
    except OSError:
        return 0


def status(runs_root, store) -> dict:
    runs_root, store = Path(runs_root), Path(store)
    index = _store_files(store)
    measured = {run.name: run_usage(run, index)
                for run in sorted(path for path in runs_root.iterdir() if path.is_dir())}
    split = attribute(measured, index)
    exclusive, shared, linked = split["exclusive"], split["shared_bytes"], split["linked"]
    unique = {name: item["run_unique_bytes"] for name, item in measured.items()}
    files = {name: item["files"] for name, item in measured.items()}
    usage = shutil.disk_usage(store)
    from multivac_rsi.run_nodes import list_nodes
    report = {"volume": {"total_bytes": usage.total, "used_bytes": usage.used, "free_bytes": usage.free},
              "store": {"objects": len(list((store / "objects").iterdir())) if (store / "objects").is_dir() else 0,
                        "bytes": sum(size for _sha, size, _path in index.values()),
                        "unlinked_bytes": sum(size for key, (_sha, size, _path) in index.items() if key not in linked),
                        "linked_by_several_runs_bytes": shared,
                        "trash_entries": len(list((store / "trash").iterdir())) if (store / "trash").is_dir() else 0,
                        "share_refusals": share_refusals(store)},
              "runs": []}
    for name in unique:
        run = runs_root / name
        from multivac_rsi import weight_sets as weight_sets_module
        weights = weight_sets_module.census(run)
        report["runs"].append({"run": name, "files": files[name], "run_unique_bytes": unique[name],
                               "store_exclusive_bytes": exclusive[name],
                               "reclaim_if_released_bytes": unique[name] + exclusive[name],
                               # Against BudgetSpec.max_concurrent_weight_sets:
                               # a count, beside the bytes the rest of this row
                               # reports, because the ceiling is a count.
                               "weight_sets": weights.count,
                               "weight_set_bytes": sum(one.bytes for one in weights.sets),
                               "pinned": (run / PIN_FILE).is_file(),
                               "released": (run / RELEASE_FILE).is_file(),
                               "nodes": [item["node_id"] for item in list_nodes(run)]})
    report["runs"].sort(key=lambda item: -item["reclaim_if_released_bytes"])
    return report


# Release -------------------------------------------------------------------

def _extract_cli_run_dirs(argv: list, cwd: Path) -> set:
    """Extract target run dirs passed via ``--into`` or ``--resume-run`` CLI flags."""
    found = set()
    decoded = [os.fsdecode(arg) for arg in argv if arg]
    for idx, tok in enumerate(decoded):
        target = None
        if tok in ("--into", "--resume-run") and idx + 1 < len(decoded):
            target = decoded[idx + 1]
        elif tok.startswith("--into="):
            target = tok.split("=", 1)[1]
        elif tok.startswith("--resume-run="):
            target = tok.split("=", 1)[1]
        if target:
            try:
                found.add((cwd / target).resolve())
            except OSError:
                continue
    return found


def selected_run_dirs() -> set:
    """Run directories that a living controller process selects.

    Reads only process command lines and working directories under ``/proc``.
    One scan answers for every run, so listing many runs does not repeat it.
    """
    selected = set()
    proc = Path("/proc")
    if not proc.is_dir():
        return selected
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            argv = (entry / "cmdline").read_bytes().split(b"\0")
            if not any(legacy_identifiers.is_controller_command(arg) for arg in argv):
                continue
            cwd = Path(os.readlink(entry / "cwd"))
        except OSError:
            continue
        selected.update(_extract_cli_run_dirs(argv, cwd))
        for arg in argv:
            if not arg.endswith(b".json"):
                continue
            try:
                config = json.loads((cwd / os.fsdecode(arg)).read_text(encoding="utf-8"))
                selected.add(Path(str(config.get("run_dir"))).resolve())
            except (OSError, ValueError, AttributeError):
                continue
    return selected


def controller_active(run_dir) -> bool:
    """A controller process whose launch config or live ownership selects this run directory is alive."""
    resolved = Path(run_dir).resolve()
    if resolved in selected_run_dirs():
        return True
    try:
        from multivac_rsi.run_takeover import owner_verdict
        verdict = owner_verdict(resolved)
        return bool(verdict.get("owned") and verdict.get("reason") in ("process_alive", "heartbeat_fresh"))
    except OSError:
        return False


def _last_activity(run_dir: Path) -> float:
    times = [(run_dir / name).stat().st_mtime for name in ACTIVITY if (run_dir / name).exists()]
    return max(times, default=0.0)


def _sha256(path: Path, cache: dict) -> str:
    info = path.lstat()
    key = (info.st_dev, info.st_ino)
    if key not in cache:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 << 20), b""):
                digest.update(block)
        cache[key] = digest.hexdigest()
    return cache[key]


def _broker_states(run_dir: Path):
    """This run's candidate record, and that of every child run under it.

    A layered run selects inside the child that produced the candidate, so the
    record naming it sits several levels down and the top-level one is empty.
    Reading only the top kept nothing of what such a run had chosen.
    """
    state = run_dir / "heval/broker_state.json"
    if state.is_file():
        yield state
    for child in sorted((run_dir / "children").glob("*/run")):
        yield from _broker_states(child)


def _protected(run_dir: Path) -> list[Path]:
    """What a released run still answers for: selected payloads and promotions.

    A self-iteration generation artifact is kept because a later generation is
    driven by it: dropping it would break a chain that is still running or
    still resumable, and in the adapter form it is the one small thing the run
    produced, beside a base model the run never copied at all.
    """
    keep = [path for path in (run_dir / "self_iteration/generation").glob("*") if path.is_dir()]
    for state in _broker_states(run_dir):
        try:
            raw = json.loads(state.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        selected = raw.get("selected_attempt_id")
        if not selected:
            # Nothing was chosen, so nothing is the chosen one: an absent
            # attempt_id must not match a reference whose own is absent.
            continue
        for reference in (raw.get("references") or {}).values():
            if reference.get("attempt_id") == selected and reference.get("path"):
                keep.append(Path(reference["path"]))
        for record in raw.get("history") or ():
            frozen = (record.get("candidate_ref") or {}).get("frozen_path")
            if record.get("attempt_id") == selected and frozen:
                keep.append(Path(frozen))
    return keep


def _inside(path: Path, protected) -> bool:
    """Whether this file belongs to a candidate the run still answers for."""
    return any(path.resolve().is_relative_to(keep) for keep in protected)


def _writable_parent(path: Path):
    parent = path.parent
    mode = stat.S_IMODE(parent.stat().st_mode)
    if not mode & stat.S_IWUSR:
        parent.chmod(mode | stat.S_IWUSR)
    return parent, mode


def _guard(run_dir: Path, runs_root: Path, *, quiet_s: float, active) -> None:
    if not run_dir.is_dir() or run_dir.resolve().parent != runs_root.resolve():
        raise StorageError("release needs a run directory directly under the runs root")
    if not (run_dir / "control").is_dir():
        raise StorageError("not a run directory (no control/)")
    if (run_dir / PIN_FILE).is_file():
        raise StorageError("run is pinned")
    if active(run_dir):
        raise StorageError("a controller for this run is alive")
    if time.time() - _last_activity(run_dir) < quiet_s:
        raise StorageError("run evidence changed within the quiet period")


def _force_writable(root: Path) -> None:
    """Make a tree removable, as far as this process may.

    A run that worked in a sandbox holds directories created under another uid,
    where chmod fails with EPERM. Stopping there failed the removal before it
    had begun and left a batch half done, so whatever cannot be changed is left
    to ``rmtree``, which then names the one path that really blocks it.
    """
    for directory, _dirs, _names in os.walk(root):
        try:
            os.chmod(directory, stat.S_IMODE(os.stat(directory).st_mode) | stat.S_IRWXU)
        except OSError:
            continue


def release(run_dir, level, *, runs_root, store=None, apply=False, quiet_s=3600.0, active=None,
            keep_selected=True, index=None, hashes=None) -> dict:
    """Plan (and with ``apply`` perform) releasing a finished run's storage.

    ``keep_selected`` false drops the selected candidate too, for a caller that
    wants the evidence and none of the payloads. ``index`` and ``hashes`` let a
    caller releasing many runs pay for the store index and for each digest once
    instead of once per run.
    """
    run_dir, runs_root = Path(run_dir), Path(runs_root)
    if level not in LEVELS:
        raise StorageError("level must be one of " + ", ".join(LEVELS))
    _guard(run_dir, runs_root, quiet_s=quiet_s, active=active or controller_active)
    if level == "delete":
        plan = {"run": run_dir.name, "level": level, "apply": apply, "bytes": run_bytes(run_dir)}
        if apply:
            _force_writable(run_dir)
            shutil.rmtree(run_dir)
        return plan
    if store is None:
        raise StorageError(level + " needs the artifact object store")
    index = _store_files(Path(store)) if index is None else index
    by_size = {}
    for key, (sha, size, path) in index.items():
        if size >= MIN_PAYLOAD_BYTES:
            by_size.setdefault(size, []).append((sha, path))
    protected = [path.resolve() for path in _protected(run_dir)] if keep_selected else []
    hashes, relink, drop = {} if hashes is None else hashes, [], []
    for path, info in _files(run_dir):
        if info.st_size < MIN_PAYLOAD_BYTES or path.is_relative_to(run_dir / "control"):
            continue
        key = (info.st_dev, info.st_ino)
        if key in index:
            if level == "payload" and not _inside(path, protected):
                drop.append((path, info.st_size, index[key][0]))
            continue
        if info.st_nlink != 1:
            continue
        for sha, candidate in by_size.get(info.st_size, ()):
            if _sha256(path, hashes) != _sha256(candidate, hashes):
                continue
            # The store already holds these bytes. Dropping the copy outright
            # frees them now; linking it to the store first would only make a
            # second pass necessary to drop what this one had just linked.
            if level == "payload" and not _inside(path, protected):
                drop.append((path, info.st_size, sha))
            else:
                relink.append((path, info.st_size, sha, candidate))
            break
    plan = {"run": run_dir.name, "level": level, "apply": apply,
            "relinked": {"files": len(relink), "bytes": sum(item[1] for item in relink)},
            "dropped": {"files": len(drop), "bytes": sum(item[1] for item in drop)},
            "kept_selected": [str(path) for path in protected]}
    if not apply:
        return plan
    record = {"schema_version": RELEASE_SCHEMA, "level": level, "released_at": time.time(),
              "relinked": [], "dropped": []}
    for path, size, sha, candidate in relink:
        parent, mode = _writable_parent(path)
        temporary = path.with_name(path.name + ".relink-" + os.urandom(6).hex())
        os.link(candidate, temporary)
        os.replace(temporary, path)
        parent.chmod(mode)
        record["relinked"].append({"path": str(path.relative_to(run_dir)), "bytes": size, "object": sha})
    for path, size, sha in drop:
        parent, mode = _writable_parent(path)
        path.unlink()
        parent.chmod(mode)
        record["dropped"].append({"path": str(path.relative_to(run_dir)), "bytes": size, "object": sha})
    previous = run_dir / RELEASE_FILE
    history = json.loads(previous.read_text(encoding="utf-8")).get("releases", []) if previous.is_file() else []
    previous.write_text(json.dumps({"schema_version": RELEASE_SCHEMA, "releases": [*history, record]}, indent=2) + "\n",
                        encoding="utf-8")
    return plan


#: What a reclaim keeps, and the release level each one needs.
KEEPS = {"trajectories": "payload", "selected": "payload", "nothing": "delete"}


def reclaim_outline(runs_root, *, quiet_s=3600.0, active=None) -> list:
    """Which runs a reclaim would release and which it would refuse, without sizing any.

    :func:`reclaim` walks every file of every run and digests same-sized
    payloads to say exactly what it frees: on this site's volume that was 17
    minutes with nothing on the screen. The refusals -- pinned, still running,
    changed within the quiet period, not a run at all -- need none of that, so
    a console can show this list at once and put the exact plan behind a
    second question. ``active`` defaults to one ``/proc`` scan for every run.
    """
    runs_root = Path(runs_root)
    if active is None:
        alive = selected_run_dirs()
        active = lambda run_dir: Path(run_dir).resolve() in alive  # noqa: E731
    found = []
    for run in sorted(path for path in runs_root.iterdir() if path.is_dir()):
        if not (run / "control").is_dir():
            found.append({"run": run.name, "stray": True, "refused": ""})
            continue
        try:
            _guard(run, runs_root, quiet_s=quiet_s, active=active)
        except (StorageError, OSError) as error:
            found.append({"run": run.name, "stray": False, "refused": str(error)})
            continue
        found.append({"run": run.name, "stray": False, "refused": ""})
    return found


def reclaim(runs_root, store, *, keep="trajectories", apply=False, quiet_s=3600.0,
            strays=False, now=False, active=None, controllers_alive=None,
            progress=None) -> dict:
    """Reclaim every run under one root and then collect the store, in one call.

    One store index and one digest cache serve every run, because the files a
    run holds are mostly the same files the next one holds. A run that is
    refused -- pinned, still running, or written to within the quiet period --
    is named in ``refused`` and the rest go on; so is a directory that cannot
    be removed without more rights than this process has.

    ``strays`` removes directories under the root that are not runs at all (no
    ``control/``): leftovers of a smoke test, which the release levels decline
    to touch because they are not runs.

    A live controller refuses the whole call **before** a single run is
    released. :func:`gc` refuses one too, but it used to be reached only after
    every quiet run had already been released, so an apply on a host with one
    live run did all that work and then raised -- partially done, and the
    summary that would have said which runs it had released was never
    returned. Refusing first is the same rule the configuration check states
    for itself: what cannot possibly finish must fail before anything is
    spent.

    ``progress(done, total, name)`` is called before each run and once more
    before the store is collected, so a console can say where a pass that
    takes minutes has got to.
    """
    if keep not in KEEPS:
        raise StorageError("keep must be one of " + ", ".join(KEEPS))
    runs_root, store = Path(runs_root), Path(store)
    alive = False
    if apply:
        alive = (controllers_alive if controllers_alive is not None
                 else _any_controller_alive())
        if alive:
            raise StorageError(
                "run controllers are alive; nothing was released. Older "
                "platform versions link payloads without the store lock, so "
                "the store cannot be collected while a run holds it")
    level = KEEPS[keep]
    index, hashes = _store_files(store), {}
    free_before = shutil.disk_usage(store).free
    done, refused, stray = [], [], []
    every = sorted(path for path in runs_root.iterdir() if path.is_dir())
    for place, run in enumerate(every):
        if progress is not None:
            progress(place, len(every), run.name)
        if not (run / "control").is_dir():
            stray.append({"path": run.name, "bytes": run_bytes(run)})
            if strays and apply:
                _force_writable(run)
                try:
                    shutil.rmtree(run)
                except OSError as error:
                    refused.append({"run": run.name, "error": str(error)})
            continue
        try:
            plan = release(run, level, runs_root=runs_root, store=store, apply=apply,
                           quiet_s=quiet_s, active=active, keep_selected=keep == "selected",
                           index=index, hashes=hashes)
        except (StorageError, OSError) as error:
            refused.append({"run": run.name, "error": str(error)})
            continue
        done.append(plan)
    grace = 0.0 if now else DAY
    if progress is not None:
        progress(len(every), len(every), "collecting the store")
    collected = gc(store, apply=apply, grace_s=grace, trash_grace_s=grace,
                   controllers_alive=alive)
    return {"keep": keep, "level": level, "apply": apply,
            "runs": done, "refused": refused, "strays": stray,
            "dropped_bytes": sum(plan.get("dropped", {}).get("bytes", 0) for plan in done),
            "relinked_bytes": sum(plan.get("relinked", {}).get("bytes", 0) for plan in done),
            "deleted_bytes": sum(plan.get("bytes", 0) for plan in done),
            "stray_bytes": sum(item["bytes"] for item in stray),
            "collected_bytes": collected["to_trash_bytes"],
            "collected_objects": len(collected["to_trash"]),
            "free_bytes": shutil.disk_usage(store).free, "free_bytes_before": free_before}


# Store collection ------------------------------------------------------------

#: What each console may ask of :func:`reclaim`.
#:
#: Every other storage action here is addressed to one run, and its
#: confirmation is that run's own name. Bulk reclaim is not: it walks a whole
#: root, so the same slip is every run at once, and the two consoles are not
#: reached by the same people -- a terminal on the host is already a shell,
#: while the page is reached by whoever was given its address.
#:
#: So the page may only reclaim payloads, keeping the trajectories or the
#: selected candidate; ``keep="nothing"`` deletes the runs themselves and
#: ``strays`` removes directories the release levels decline to touch because
#: they are not runs, and neither is an operation a reader of a web page
#: should be one click from. ``now`` is refused from both: it collects without
#: the grace periods, so nothing waits in trash and **nothing can be restored
#: afterwards** -- the one reclaim that has no undo belongs to someone who
#: typed it at a shell on purpose.
CONSOLE_RECLAIM = {
    "page": {"keep": ("trajectories", "selected"), "strays": False, "now": False},
    "terminal": {"keep": tuple(KEEPS), "strays": True, "now": False},
}


def reclaim_freed_bytes(plan) -> int:
    """What a :func:`reclaim` plan says it frees, counted once.

    The plan reports its parts separately -- payloads dropped, payloads
    relinked into the store, runs deleted outright, strays removed, store
    objects collected -- and a console that adds up the wrong subset tells a
    reader the wrong number. ``free_bytes - free_bytes_before`` is zero on a
    dry run, so it cannot be the one a plan is shown with.
    """
    return sum(int(plan.get(name) or 0) for name in
               ("dropped_bytes", "relinked_bytes", "deleted_bytes",
                "stray_bytes", "collected_bytes"))


def console_reclaim_refusal(surface, *, runs_root, keep="trajectories", strays=False,
                            now=False, apply=False, confirm=None):
    """Why this console may not ask :func:`reclaim` for this; ``None`` if it may.

    Returned rather than raised, so each console says it in its own voice.
    The confirmation is the **runs root's full path**, typed: a run's name
    would be the wrong promise for an action that is not about one run, and a
    short word would be one a reader can type without reading.
    """
    allowed = CONSOLE_RECLAIM.get(surface)
    if allowed is None:
        raise StorageError("unknown console surface: " + repr(surface))
    if keep not in KEEPS:
        return "keep must be one of " + ", ".join(KEEPS)
    if keep not in allowed["keep"]:
        return ("this console may not reclaim with keep=%s; it is offered where %s"
                % (keep, "the operator has a shell on the host"))
    if strays and not allowed["strays"]:
        return ("this console may not remove strays; directories that are not runs are"
                " removed where the operator has a shell on the host")
    if now and not allowed["now"]:
        return ("no console collects with now: it skips the grace periods, so nothing"
                " waits in trash and nothing can be restored afterwards")
    if apply and str(confirm or "") != str(runs_root):
        return "type the runs root's full path to confirm: " + str(runs_root)
    return None


def gc(store, *, apply=False, grace_s=DAY, trash_grace_s=DAY, now=None, controllers_alive=None) -> dict:
    """Move unlinked store objects to trash and delete expired trash.

    An object moves only when its payload has been complete for ``grace_s``
    and no run links any of its files; staging left by an interrupted publish
    moves after the same grace period.
    """
    from contextlib import nullcontext
    from multivac_rsi.artifacts import ObjectStore
    store = Path(store)
    now = time.time() if now is None else now
    if apply and controllers_alive:
        raise StorageError("run controllers are alive; older platform versions link payloads without the store lock")
    trash = store / "trash"
    plan = {"apply": apply, "to_trash": [], "staging": [], "deleted": []}
    # A dry run only reads: no lock file, no directories.
    with ObjectStore(store).lock(exclusive=True) if apply else nullcontext():
        for entry in sorted((store / "objects").iterdir()):
            complete = entry / "complete"
            if entry.is_symlink() or not complete.is_file() or now - complete.stat().st_mtime < grace_s:
                continue
            if _unlinked(entry):
                plan["to_trash"].append({"object": entry.name, "bytes": _object_size(entry)})
                if apply:
                    trash.mkdir(exist_ok=True)
                    os.rename(entry, trash / (entry.name + "@" + str(int(now))))
        for entry in sorted((store / "staging").iterdir()) if (store / "staging").is_dir() else ():
            if now - entry.lstat().st_mtime >= grace_s:
                plan["staging"].append(entry.name)
                if apply:
                    trash.mkdir(exist_ok=True)
                    os.rename(entry, trash / ("staging-" + entry.name + "@" + str(int(now))))
        if trash.is_dir():
            for entry in sorted(trash.iterdir()):
                moved = int(entry.name.rpartition("@")[2]) if entry.name.rpartition("@")[2].isdigit() else 0
                if now - moved >= trash_grace_s:
                    plan["deleted"].append(entry.name)
                    if apply:
                        for directory, _dirs, _names in os.walk(entry):
                            os.chmod(directory, stat.S_IMODE(os.stat(directory).st_mode) | stat.S_IRWXU)
                        if entry.is_dir():
                            shutil.rmtree(entry)
                        else:
                            entry.unlink()
    plan["to_trash_bytes"] = sum(item["bytes"] for item in plan["to_trash"])
    return plan


def restore(store, sha256) -> Path:
    from multivac_rsi.artifacts import ObjectStore
    store = Path(store)
    with ObjectStore(store).lock(exclusive=True):
        found = sorted((store / "trash").glob(sha256 + "@*")) if (store / "trash").is_dir() else []
        if not found:
            raise StorageError("object is not in trash")
        target = store / "objects" / sha256
        if target.exists():
            raise StorageError("object already exists in the store")
        os.rename(found[-1], target)
    return target


def pin(run_dir, *, node=None, reason="", remove=False) -> Path:
    run_dir = Path(run_dir)
    if node is None:
        marker = run_dir / PIN_FILE
    else:
        from multivac_rsi.run_nodes import NODES_DIR, PIN
        marker = run_dir / NODES_DIR / node / PIN
        if not marker.parent.is_dir():
            raise StorageError("run node is not recorded: " + node)
    if remove:
        if marker.exists():
            marker.unlink()
    else:
        marker.write_text(json.dumps({"pinned_at": time.time(), "reason": reason}) + "\n", encoding="utf-8")
    return marker


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Inspect and reclaim run storage (dry run unless --apply)")
    commands = parser.add_subparsers(dest="command", required=True)
    show = commands.add_parser("status")
    show.add_argument("--runs-root", type=Path, required=True)
    show.add_argument("--store", type=Path, required=True)
    free = commands.add_parser("release")
    free.add_argument("run", type=Path)
    free.add_argument("--level", choices=LEVELS, required=True)
    free.add_argument("--store", type=Path)
    free.add_argument("--quiet-s", type=float, default=3600.0)
    free.add_argument("--apply", action="store_true")
    whole = commands.add_parser("reclaim")
    whole.add_argument("--runs-root", type=Path, required=True)
    whole.add_argument("--store", type=Path, required=True)
    whole.add_argument("--keep", choices=tuple(KEEPS), default="trajectories",
                       help="trajectories: drop every payload, the selected candidate included;"
                            " selected: keep that one; nothing: delete the runs")
    whole.add_argument("--strays", action="store_true",
                       help="also remove directories under the root that are not runs")
    whole.add_argument("--now", action="store_true",
                       help="collect without the grace periods: nothing waits in trash,"
                            " and nothing can be restored afterwards")
    whole.add_argument("--quiet-s", type=float, default=3600.0)
    whole.add_argument("--apply", action="store_true")
    collect = commands.add_parser("gc")
    collect.add_argument("--store", type=Path, required=True)
    collect.add_argument("--grace-h", type=float, default=24.0)
    collect.add_argument("--trash-grace-h", type=float, default=24.0)
    collect.add_argument("--restore", metavar="SHA256")
    collect.add_argument("--apply", action="store_true")
    for name in ("pin", "unpin"):
        marker = commands.add_parser(name)
        marker.add_argument("run", type=Path)
        marker.add_argument("--node")
        if name == "pin":
            marker.add_argument("--reason", default="")
    args = parser.parse_args(argv)
    try:
        if args.command == "status":
            result = status(args.runs_root, args.store)
        elif args.command == "release":
            result = release(args.run, args.level, runs_root=args.run.parent, store=args.store,
                             apply=args.apply, quiet_s=args.quiet_s)
        elif args.command == "reclaim":
            result = reclaim(args.runs_root, args.store, keep=args.keep, apply=args.apply,
                             quiet_s=args.quiet_s, strays=args.strays, now=args.now)
        elif args.command == "gc":
            if args.restore:
                result = {"restored": str(restore(args.store, args.restore))}
            else:
                alive = _any_controller_alive() if args.apply else False
                result = gc(args.store, apply=args.apply, grace_s=args.grace_h * 3600,
                            trash_grace_s=args.trash_grace_h * 3600, controllers_alive=alive)
        else:
            result = {"marker": str(pin(args.run, node=args.node, reason=getattr(args, "reason", ""),
                                        remove=args.command == "unpin"))}
    except StorageError as error:
        print(json.dumps({"ok": False, "error": str(error)}))
        return 2
    print(json.dumps({"ok": True, **result}, indent=2))
    return 0


def _any_controller_alive() -> bool:
    proc = Path("/proc")
    for entry in proc.iterdir() if proc.is_dir() else ():
        try:
            if entry.name.isdigit() and legacy_identifiers.is_controller_command(
                    (entry / "cmdline").read_bytes(), console_script=False):
                return True
        except OSError:
            continue
    return False


if __name__ == "__main__":
    sys.exit(main())
