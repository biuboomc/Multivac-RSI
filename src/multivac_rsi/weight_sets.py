"""Weight products a run has on disk: how many, which may go, and what goes with them.

A run that trains keeps every weight product it ever wrote. Measured on
``accept05-osworld-1125h``: two 51.77 GiB copies of one 27B base, 103.54 GiB,
plus an adapter in three places that is one inode. Nothing pruned them -- the
storage limits only *refuse* new submissions, and the reclaiming commands are
run by hand after a run ends. So "how many weight sets may exist at once"
becomes a budget dimension, ``BudgetSpec.max_concurrent_weight_sets``.

**What one set is.** One directory that directly holds weight files, counted
after deduplicating by inode: the same inodes reached through three paths
(``artifacts/art-*/output``, ``heval/candidate_artifacts/art-*/output``,
``heval/frozen_candidates/<attempt>/output``) are **one** set, while two
directories with equal names and sizes but different inodes are **two** --
because that is what the disk holds. Counting by digest would call those two
base copies one and leave 51.77 GiB unaccounted.

**Where they are looked for.** The three product directories above, under the
run and under each child run, each with a bounded depth -- not a walk of the
run tree. A live run's tree has scratch directories that come and go, and an
iterator over it raises; admission must not. The reporting path (a run's own
``weights_on_disk``, and ``storage status``) may walk more widely once the run
has ended.

**Who may be evicted.** Only a set the run's own records claim, that is not
protected, and that is not a base-model snapshot. The protections are read from
records, never from file times:

``selected`` / ``best``
    ``heval/broker_state.json``: ``selected_attempt_id`` / ``target_attempt_id``,
    and the highest of ``scores`` (ties: the earliest attempt).
``reference``
    a reference arm the broker names, or a ``frozen_candidates/reference-*``
    directory: the final evaluation reads those bytes.
``unsettled_evaluation``
    an evaluation the broker opened whose result is not in ``scores`` yet. On
    2026-11-25 ``accept06-osworld-1125a`` sat in exactly this state for 2 h 46 m.
``loaded_by_lease``
    the generation a service is serving (``control/self_iteration/lineage.json``
    names its adapter's digest; the broker maps that digest to an attempt)
    while any deployment lease is open (``control/compute_leases/open``).
``unfinished_training``
    an input or output of a training job whose ``control/training/<job>/state.json``
    is neither ``completed`` nor ``failed``. Its bytes are being read or written
    right now.
``training_candidate``
    the output of the run's **newest** training job, while no evaluation has
    settled on it: the frontier it is about to evaluate, which
    ``train.evaluate`` resolves by path. Once an evaluation has scored it, or
    once a later job has superseded it, it keeps no protection of its own -- it is claimed,
    and therefore evictable unless the Broker's records still hold it (best,
    selected, a reference arm, an evaluation with no score yet). Protecting
    every candidate ever produced made the ceiling a wall: measured on a
    per-round fixture, the evictable set was empty from the first round and a
    run got ``ceiling - 1`` training rounds before its submissions were refused
    for good. A run that asks for a candidate whose bytes were given up is told
    so by name (``TrainingAction.candidate_for_job``), from the run's own
    record of what the budget removed.
``unclaimed``
    no record names it. It still counts -- that is how the duplicate base shows
    up as pressure instead of silently filling the volume -- but the platform
    will not delete what it cannot prove is unreferenced.
``base_snapshot``
    never evicted at all. One copy per digest is the object store's job
    (``multivac_rsi.artifacts``), not the eviction path's.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import fnmatch
import json
import os
from pathlib import Path
import stat

#: Files that make a directory a weight product. Only used to find products and
#: to count them; what may be *deleted* is decided by the records above.
WEIGHT_FILES = ("*.safetensors", "adapter_model.bin", "adapter_model.safetensors",
                "pytorch_model.bin", "pytorch_model-*.bin", "*.gguf")

#: Where a run writes weight products, relative to a run directory. Bounded on
#: purpose: see the module docstring on walking a live run tree.
PRODUCT_DIRS = ("artifacts", "heval/candidate_artifacts", "heval/frozen_candidates")

#: How deep below a product directory a weight directory can sit
#: (``artifacts/art-abc123/output/adapter_model.safetensors`` is 2).
PRODUCT_DEPTH = 3

ADAPTER = "adapter"
MERGED = "merged_model"
BASE = "base_snapshot"
UNCLEAR = "unclear"

#: What a run that trains holds at a submission: the base it adopted, the
#: current best candidate and the newest one. Measured (the per-round table in
#: the fix-o review): at three, thirty rounds of thirty are admitted with
#: scores rising and with scores falling, with a steady state of exactly these
#: three; at two, a run is refused at round two in both directions, because the
#: two it holds are both protected. A ceiling below this is a wall rather than
#: a bound, so a ceiling cannot be divided below it either
#: (multivac_rsi.child_runs._bounded_weight_sets).
#:
#: The reference arm does not make it four. Fifteen of the nineteen example
#: configurations that train declare a reference, and the platform freezes it
#: into
#: ``heval/frozen_candidates/reference-pristine_model/`` -- a product directory
#: this census scans. Its bytes are the training base's bytes, so with an
#: object store configured both snapshots are hard links to one payload: one
#: inode, one set. Measured: with the store, a run holding both counts **one**
#: set and thirty rounds of thirty are admitted at three; without it, two sets
#: and the second submission is refused. A base model only ever reached the
#: store after a read-only tree could be adopted into it (the first commit of
#: this branch), which is why every weights run on disk before that holds two
#: copies of its own base.
#:
#: Counted rather than assumed: of those fifteen, ten take the reference
#: ``from: workspace:self/base``, four from ``source:model`` and one from
#: ``workspace:self/base`` with an ``as:`` name. The object store is addressed
#: by content, so the path a reference is read from does not change the sha and
#: all three forms share the training base's payload. What *would* change it is
#: pruning: the reference side snapshots with ``CANDIDATE_SNAPSHOT_EXCLUDES``
#: (``__pycache__``, ``*.pyc``, ``*.pyo``) and the training side with nothing,
#: and ``artifacts.add_path`` prunes before it hashes. The two digests are
#: therefore equal only while the base tree carries none of those, which today
#: holds because a configured base tree is read-only -- measured on the real
#: 27B tree: ``entries=32 mode=0o555 pruned=0``. Nothing requires or checks
#: that; a writable base tree that has had ``trust_remote_code`` import from it
#: once is two payloads, two inodes and two sets, and the refusal would say the
#: budget is full rather than that these two are the same model. An ``as:``
#: reference is copied to ``control/references/<id>/<as>`` as well, which is
#: not a product directory -- shared with the frozen copy it is the same inode
#: and already counted, and unshared it is a weight set this census cannot
#: see.
WEIGHT_WORKING_SET = 3

#: Protections that forbid eviction. ``base_snapshot`` and ``unclaimed`` are
#: structural; the rest are read from the run's own records.
#:
#: Two restore paths rest on this list rather than on proof of their own, and
#: relaxing a protection here is what would break them:
#: ``operation_evidence.collection_snapshot`` resolves a running job's
#: collected output with no ``given_up`` proof, which is sound while
#: ``unclaimed`` and ``unfinished_training`` hold; and
#: ``eval_broker._load`` verifies every retained ``candidate_evaluations``
#: digest, which is sound while ``unsettled_evaluation`` holds.
PROTECTIONS = ("selected", "best", "reference", "unsettled_evaluation",
               "loaded_by_lease", "training_candidate", "unfinished_training",
               "training_input", "unclaimed", "base_snapshot")

#: A training job that reached one of these is done reading its inputs and
#: writing its output (``training_action.py:155`` names the same two).
TRAINING_TERMINAL = ("completed", "failed")


def _is_weight_file(name: str) -> bool:
    return any(fnmatch.fnmatch(name, pattern) for pattern in WEIGHT_FILES)


def run_roots(run_dir) -> list[Path]:
    """This run and every child run under it, deepest last."""
    run_dir = Path(run_dir)
    roots = [run_dir]
    children = run_dir / "children"
    if children.is_dir():
        try:
            entries = sorted(children.iterdir())
        except OSError:
            entries = []
        for entry in entries:
            inner = entry / "run"
            if inner.is_dir():
                roots.extend(run_roots(inner))
    return roots


def weight_dirs(run_dir, *, deeper=None) -> list[Path]:
    """Directories holding weight files, in the product directories only.

    ``deeper`` is called once for every directory the depth bound stopped at
    while it still had subdirectories. The bound is deliberate -- walking a
    live run tree raises on scratch directories that vanish -- but a bound that
    says nothing is a bound that hides exactly the case this budget exists for:
    a 51.77 GiB tree in a shape nobody counted.
    """
    found: list[Path] = []
    for root in run_roots(run_dir):
        for relative in PRODUCT_DIRS:
            base = root / relative
            if not base.is_dir():
                continue
            _collect(base, PRODUCT_DEPTH, found, deeper)
    return sorted(set(found))


def _collect(directory: Path, depth: int, found: list[Path], deeper=None) -> None:
    try:
        entries = sorted(directory.iterdir())
    except OSError:
        return
    here = False
    stopped = False
    for entry in entries:
        try:
            info = entry.lstat()
        except OSError:
            continue
        if stat.S_ISREG(info.st_mode) and _is_weight_file(entry.name):
            here = True
        elif stat.S_ISDIR(info.st_mode):
            if depth > 0:
                _collect(entry, depth - 1, found, deeper)
            else:
                stopped = True
    if stopped and deeper is not None:
        deeper()
    if here:
        found.append(directory)


def _tree_files(directory: Path):
    """Every regular file under ``directory``: (inode key, size, nlink, 1).

    What eviction removes is the directory, so what it frees is this, not the
    weight files alone.
    """
    stack = [Path(directory)]
    while stack:
        current = stack.pop()
        try:
            entries = sorted(current.iterdir())
        except OSError:
            continue
        for entry in entries:
            try:
                info = entry.lstat()
            except OSError:
                continue
            if stat.S_ISDIR(info.st_mode):
                stack.append(entry)
            elif stat.S_ISREG(info.st_mode):
                yield (info.st_dev, info.st_ino), info.st_size, info.st_nlink, 1


def _weight_files(directory: Path):
    try:
        entries = sorted(directory.iterdir())
    except OSError:
        return
    for entry in entries:
        try:
            info = entry.lstat()
        except OSError:
            continue
        if stat.S_ISREG(info.st_mode) and _is_weight_file(entry.name):
            yield entry, info


def _kind(directory: Path) -> str:
    names = set()
    try:
        names = {entry.name for entry in directory.iterdir()}
    except OSError:
        pass
    if "adapter_config.json" in names or "adapter_model.safetensors" in names:
        return ADAPTER
    if directory.name.startswith("models--"):
        return BASE
    if any(fnmatch.fnmatch(name, "model-*-of-*.safetensors") for name in names):
        return MERGED
    return UNCLEAR


@dataclass(frozen=True)
class WeightSet:
    """One set of weight bytes, however many directories reach it."""

    inodes: frozenset
    paths: tuple
    kind: str
    #: Everything the directories hold, not only the weight files: eviction
    #: removes the whole directory, and a real training output carries
    #: ``optimizer.pt`` and friends, which measured several times the adapter's
    #: own size. A number a person reads to decide whether to delete has to be
    #: the number deleting changes.
    bytes: int
    #: Only the files that made this a weight product, for the census to say
    #: what it identified the set by.
    weight_bytes: int
    links_outside: bool
    attempts: tuple = ()
    claimed_by: tuple = ()
    protected: tuple = ()
    #: What ``bytes`` of this set a delete would actually give back: a file the
    #: object store or another run also links to frees nothing.
    frees_bytes: int = 0

    @property
    def path(self) -> Path:
        return self.paths[0]

    def record(self, run_dir) -> dict:
        run_dir = Path(run_dir)
        return {"paths": [_relative(p, run_dir) for p in self.paths], "kind": self.kind,
                "bytes": self.bytes, "weight_bytes": self.weight_bytes,
                "frees_bytes": self.frees_bytes,
                "attempts": list(self.attempts), "claimed_by": list(self.claimed_by),
                "protected": list(self.protected)}


def _relative(path: Path, run_dir: Path) -> str:
    try:
        return str(Path(path).relative_to(run_dir))
    except ValueError:
        return str(path)


@dataclass
class Census:
    """Every weight set a run has on disk, and what the records say about them."""

    run_dir: Path
    sets: list = field(default_factory=list)
    records: dict = field(default_factory=dict)
    #: Directories the depth bound stopped at while they still had
    #: subdirectories: weight bytes this census cannot see.
    stopped_at_depth: int = 0

    @property
    def count(self) -> int:
        return len(self.sets)

    @property
    def evictable(self) -> list:
        """Claimed, unprotected sets, in the order they should be given up."""
        return sorted((s for s in self.sets if not s.protected), key=_eviction_key)

    def holders(self) -> list:
        return [s.record(self.run_dir) for s in self.sets if s.protected]

    def summary(self) -> dict:
        records = [one.record(self.run_dir) for one in self.sets]
        return {"weight_sets": self.count,
                "stopped_at_depth": self.stopped_at_depth,
                "bytes": sum(one["bytes"] for one in records),
                # What deleting every one of them would actually give back: a
                # set the object store also holds frees nothing, and saying so
                # is the difference between a cleanup list and a wrong number.
                "frees_bytes": sum(one["frees_bytes"] for one in records),
                "sets": records}


def _eviction_key(one: WeightSet):
    # Oldest attempt first, then the largest bytes: give up what the run is
    # least likely to look at again, and free the most while doing it.
    return (one.attempts[0] if one.attempts else "", -one.bytes)


def _parent_service_roots(run_dir: Path) -> list[Path]:
    """Parent / holder run directories that may hold a shared Driver for ``run_dir``."""
    found: list[Path] = []
    seen = {run_dir}
    served = _load(run_dir / "control/served_driver.json")
    holder_dir = ((served.get("holder") or {}).get("run_dir")
                  if isinstance(served, dict) else None)
    if isinstance(holder_dir, str) and holder_dir:
        holder = Path(holder_dir)
        if holder.is_dir() and holder not in seen:
            found.append(holder)
            seen.add(holder)
    cursor = run_dir
    while cursor.name == "run" and cursor.parent.parent.name == "children":
        parent = cursor.parent.parent.parent
        if parent in seen:
            break
        seen.add(parent)
        if parent.is_dir():
            found.append(parent)
        cursor = parent
    return found


def read_records(run_dir) -> dict:
    """What the run's own records say about its weight products.

    Returns empty sets rather than raising: a run that has not reached its
    first evaluation has no broker state, and a census must still count.
    """
    run_dir = Path(run_dir)
    records = {"selected": set(), "best": set(), "references": set(), "unsettled": set(),
               "failed_evaluations": set(), "non_retryable_failed_evaluations": set(),
               "scored": set(), "served_digests": set(), "deploy_leases_open": False,
               "attempt_digests": {}, "artifact_digests": {}, "artifact_attempts": {},
               "training_inputs": set(), "training_outputs": set(),
               "abandoned_outputs": set(),
               "unfinished_training": set(), "latest_training_outputs": set()}
    for root in run_roots(run_dir):
        _read_broker(root, records)
        _read_lineage(root, records)
        _read_driver_service(root, records)
        _read_leases(root, records)
        _read_training(root, records)
        _read_handoffs(root, records)
    for parent in _parent_service_roots(run_dir):
        _read_driver_service(parent, records)
        _read_leases(parent, records)
    return records


def _load(path: Path):
    try:
        with path.open("rb") as stream:
            return json.loads(stream.read(1 << 22))
    except (OSError, ValueError):
        return None


def _read_broker(root: Path, records: dict) -> None:
    state = _load(root / "heval/broker_state.json")
    if not isinstance(state, dict):
        return
    for key in ("selected_attempt_id", "target_attempt_id", "designated_attempt_id"):
        value = state.get(key)
        if isinstance(value, str) and value:
            records["selected"].add(value)
    # The copy the Broker adopted for an attempt carries an object-store id of
    # its own and the attempt appears nowhere in its path, so without this the
    # Broker's own candidate copy would read as unclaimed whenever it is a real
    # copy rather than a link to the training output.
    history = state.get("history")
    if isinstance(history, list):
        for item in history:
            if not isinstance(item, dict):
                continue
            attempt = item.get("attempt_id")
            artifact_obj = ((item.get("candidate_ref") or {}).get("artifact")
                            if isinstance(item.get("candidate_ref"), dict) else None)
            artifact = artifact_obj.get("id") if isinstance(artifact_obj, dict) else None
            artifact_sha = artifact_obj.get("sha256") if isinstance(artifact_obj, dict) else None
            if isinstance(attempt, str) and attempt and isinstance(artifact, str) and artifact:
                records["artifact_attempts"].setdefault(artifact, set()).add(attempt)
            if isinstance(attempt, str) and attempt and isinstance(artifact_sha, str) and artifact_sha:
                records["attempt_digests"].setdefault(artifact_sha, set()).add(attempt)
            if isinstance(artifact, str) and artifact and isinstance(artifact_sha, str) and artifact_sha:
                records["artifact_digests"].setdefault(artifact_sha, set()).add(artifact)
    scores = state.get("scores")
    if isinstance(scores, dict):
        # A scored attempt is claimed by the records even when nothing protects
        # it -- that is what makes it evictable rather than unclaimed.
        records["scored"].update(k for k in scores if isinstance(k, str))
    if isinstance(scores, dict) and scores:
        numeric = {k: v for k, v in scores.items() if isinstance(v, (int, float))}
        if numeric:
            top = max(numeric.values())
            # Ties: the earliest attempt keeps the protection, so a later equal
            # score cannot make the incumbent evictable.
            records["best"].add(sorted(k for k, v in numeric.items() if v == top)[0])
    for key in ("references", "reference_evaluations"):
        entries = state.get(key)
        if isinstance(entries, dict):
            for name, item in entries.items():
                attempt = (item or {}).get("attempt_id") if isinstance(item, dict) else None
                records["references"].add(attempt or name)
                if isinstance(item, dict) and isinstance(item.get("candidate_sha256"), str):
                    records["attempt_digests"].setdefault(item["candidate_sha256"], set()).add(
                        attempt or name)
    settled = set(state.get("scores") or {})
    raw_outcomes = state.get("submission_outcomes")
    outcomes = raw_outcomes if isinstance(raw_outcomes, dict) else {}
    for attempt, outcome in outcomes.items():
        if isinstance(attempt, str) and outcome in {"failed", "refused", "cancelled"}:
            records["failed_evaluations"].add(attempt)
            records["non_retryable_failed_evaluations"].add(attempt)
    for key in ("reference_evaluations", "candidate_evaluations"):
        entries = state.get(key)
        if isinstance(entries, dict):
            for attempt, item in entries.items():
                if isinstance(item, dict):
                    sha = item.get("candidate_sha256")
                    if not isinstance(sha, str) and isinstance(item.get("record"), dict):
                        sha = item["record"].get("candidate_sha256")
                    if isinstance(sha, str) and sha:
                        records["attempt_digests"].setdefault(sha, set()).add(attempt)
                if attempt not in settled:
                    if key == "candidate_evaluations":
                        terminally_failed, non_retryable = _evaluation_failure_info(root, item, attempt, outcomes)
                        if terminally_failed:
                            records["failed_evaluations"].add(attempt)
                            if non_retryable:
                                records["non_retryable_failed_evaluations"].add(attempt)
                            continue
                    records["unsettled"].add(attempt)


def _read_backend_state(root: Path, item) -> dict | None:
    if not isinstance(item, dict):
        return None
    handle = item.get("handle")
    run_dir = handle.get("run_dir") if isinstance(handle, dict) else None
    if not isinstance(run_dir, str) or not run_dir:
        return None
    heval_raw = Path(root) / "heval"
    candidate_dir = Path(run_dir)
    try:
        if heval_raw.is_symlink() or candidate_dir.is_symlink() or getattr(candidate_dir, "is_junction", lambda: False)():
            return None
        heval_root = heval_raw.resolve()
        resolved_dir = candidate_dir.resolve()
    except OSError:
        return None
    if resolved_dir != heval_root and heval_root not in resolved_dir.parents:
        return None
    for base in (heval_raw, heval_root):
        try:
            rel = candidate_dir.relative_to(base)
        except ValueError:
            continue
        cur = base
        for part in rel.parts:
            cur = cur / part
            try:
                if cur.is_symlink() or getattr(cur, "is_junction", lambda: False)():
                    return None
            except OSError:
                return None
        break
    state_file = resolved_dir / "backend_state.json"
    try:
        if state_file.is_symlink() or getattr(state_file, "is_junction", lambda: False)():
            return None
    except OSError:
        return None
    loaded = _load(state_file)
    return loaded if isinstance(loaded, dict) else None


def _evaluation_failure_info(root: Path, item, attempt: str, outcomes: dict) -> tuple[bool, bool]:
    """Return ``(terminally_failed, non_retryable)`` for a candidate evaluation entry."""
    if outcomes.get(attempt) in {"failed", "refused", "cancelled"}:
        return True, True
    backend_state = _read_backend_state(root, item)
    if not isinstance(backend_state, dict):
        return False, False
    st = backend_state.get("state")
    if st not in {"failed", "rejected", "cancelled"}:
        return False, False
    failure = backend_state.get("failure")
    failure_dict = failure if isinstance(failure, dict) else {}
    non_retryable = (failure_dict.get("retryable") is False) or (st in {"rejected", "cancelled"})
    infra_ended = (failure_dict.get("kind") == "infrastructure") and (backend_state.get("ended_at") is not None)
    return (non_retryable or infra_ended), non_retryable


def _evaluation_terminally_failed(root: Path, item, attempt: str, outcomes: dict) -> bool:
    """Whether an evaluation attempt failed terminally and should no longer hold ``unsettled_evaluation``."""
    return _evaluation_failure_info(root, item, attempt, outcomes)[0]


def _read_lineage(root: Path, records: dict) -> None:
    lineage = _load(root / "control/self_iteration/lineage.json")
    if not isinstance(lineage, dict):
        return
    weights = ((lineage.get("generation") or {}).get("weights") or {})
    for key in ("adapter", "parent_adapter_sha256"):
        value = weights.get(key)
        if isinstance(value, str) and value:
            records["served_digests"].add(value)
        elif isinstance(value, dict) and isinstance(value.get("sha256"), str):
            records["served_digests"].add(value["sha256"])


def _receipt_serving_index(name: str) -> int | None:
    if name == "reviewed_receipt.json":
        return 1
    if name.startswith("reviewed_receipt-") and name.endswith(".json"):
        suffix = name[len("reviewed_receipt-"):-len(".json")]
        if suffix.isdigit():
            return int(suffix)
    return None


def _read_driver_service(root: Path, records: dict) -> None:
    directory = root / "control/driver_service"
    if not directory.is_dir():
        return
    try:
        entries = list(directory.iterdir())
    except OSError:
        entries = []
    receipts: list[tuple[int, Path]] = []
    for entry in entries:
        idx = _receipt_serving_index(entry.name)
        if idx is not None:
            receipts.append((idx, entry))
    if receipts:
        _, latest_path = max(receipts, key=lambda pair: pair[0])
        latest = _load(latest_path)
        if isinstance(latest, dict):
            serving = latest.get("adapter_serving")
            sha = serving.get("adapter_sha256") if isinstance(serving, dict) else None
            if isinstance(sha, str) and sha:
                records["served_digests"].add(sha)
    pin = _load(directory / "reload_pin.json")
    if isinstance(pin, dict):
        for key in ("previous_adapter_sha256", "incoming_adapter_sha256"):
            sha = pin.get(key)
            if isinstance(sha, str) and sha:
                records["served_digests"].add(sha)


def _read_leases(root: Path, records: dict) -> None:
    directory = root / "control/compute_leases/open"
    if not directory.is_dir():
        return
    try:
        entries = sorted(directory.glob("*.json"))
    except OSError:
        return
    for entry in entries:
        held = _load(entry)
        if isinstance(held, dict) and held.get("role") == "deploy":
            records["deploy_leases_open"] = True


def _manifest_input_ids(manifest) -> set:
    """The artifact ids a training manifest names as inputs."""
    ids = set()
    body = manifest.get("manifest") if isinstance(manifest, dict) else None
    inputs = (body or {}).get("inputs") if isinstance(body, dict) else None
    if isinstance(inputs, dict):
        for item in inputs.values():
            if isinstance(item, dict) and isinstance(item.get("id"), str):
                ids.add(item["id"])
    return ids


def _read_training(root: Path, records: dict) -> None:
    """Training jobs claim the artifacts they read and the ones they wrote.

    Without this a run's own ``artifacts/`` products are claimed by nothing --
    the Broker only knows the candidates it was handed, under ids of its own --
    so a training input or output would count against the ceiling and never be
    evictable, which turns the budget into a wall rather than a bound.

    Inputs and outputs are kept apart because they are protected differently:
    an output is this run's own lineage, while an input is a snapshot the job
    consumed -- including the adopted base copy that accept05-osworld-1125h
    left behind at 51.77 GiB, which is exactly what a weights run needs to be
    able to give up.

    Of the outputs, only the **newest** job's is the frontier, so only that one
    is protected for being a candidate at all. Jobs are ordered by the time the
    platform recorded for the candidate (``candidate.created_at``), falling
    back to the state file's own mtime, because job names do not sort:
    ``round-10`` precedes ``round-2`` in every lexical order.
    """
    directory = root / "control/training"
    jobs = []
    if directory.is_dir():
        try:
            jobs = sorted(directory.iterdir())
        except OSError:
            jobs = []
    newest: tuple = (float("-inf"), set())
    for job in jobs:
        state = _load(job / "state.json")
        if not isinstance(state, dict):
            continue
        inputs = _manifest_input_ids(_load(job / "manifest.json"))
        outputs = set()
        candidate = state.get("candidate")
        when = None
        if isinstance(candidate, dict):
            for item in candidate.get("artifacts") or ():
                if isinstance(item, dict) and isinstance(item.get("id"), str):
                    outputs.add(item["id"])
                    if isinstance(item.get("sha256"), str) and item["sha256"]:
                        records["artifact_digests"].setdefault(item["sha256"], set()).add(item["id"])
            if isinstance(candidate.get("created_at"), (int, float)):
                when = float(candidate["created_at"])
        if when is None:
            try:
                when = (job / "state.json").stat().st_mtime
            except OSError:
                when = 0.0
        abandoned_path = job / "abandoned.json"
        abandoned_rec = (
            None
            if (job.is_symlink() or abandoned_path.is_symlink()
                or getattr(abandoned_path, "is_junction", lambda: False)())
            else _load(abandoned_path)
        )
        abandoned = ((isinstance(abandoned_rec, dict) and abandoned_rec.get("abandoned") is True)
                     or (state.get("abandoned") is True))
        if abandoned:
            records["abandoned_outputs"].update(outputs)
        records["training_inputs"].update(inputs)
        records["training_outputs"].update(outputs)
        if state.get("state") not in TRAINING_TERMINAL:
            records["unfinished_training"].update(inputs | outputs)
        if not abandoned and outputs and when >= newest[0]:
            newest = (when, set(outputs))
    records["latest_training_outputs"].update(newest[1])


def _read_handoffs(root: Path, records: dict) -> None:
    """Which attempt each handed-off artifact was submitted as.

    ``control/training_handoffs/<attempt>/manifest.json`` is a plain file whose
    ``manifest.inputs.candidate.id`` is the artifact that attempt evaluates. It
    is the only link from a training product to a Broker attempt -- the attempt
    appears nowhere in the artifact's path -- and without it a superseded
    candidate whose evaluation has no score yet would read as unprotected while
    the Broker was still working on it.
    """
    directory = root / "control/training_handoffs"
    entries = []
    if directory.is_dir():
        try:
            entries = sorted(directory.iterdir())
        except OSError:
            entries = []
    for entry in entries:
        if entry.name == "broker_binding.json":
            continue
        for artifact in _manifest_input_ids(_load(entry / "manifest.json")):
            records["artifact_attempts"].setdefault(artifact, set()).add(entry.name)



def _artifact_ids(paths) -> tuple:
    """The artifact directories a set's paths run through (``art-<12 hex>``)."""
    return tuple(sorted({part for path in paths for part in Path(path).parts
                         if part.startswith("art-")}))


def _attempt_of(path: Path, run_dir: Path) -> str | None:
    """The attempt id a frozen-candidate path names, when it names one."""
    parts = Path(path).parts
    if "frozen_candidates" in parts:
        index = parts.index("frozen_candidates")
        if index + 1 < len(parts):
            return parts[index + 1]
    return None


def census(run_dir, *, records=None) -> Census:
    """Every weight set under ``run_dir``, deduplicated by inode."""
    run_dir = Path(run_dir)
    records = read_records(run_dir) if records is None else records
    by_inode: dict = {}
    groups: list = []
    stops = [0]
    def deeper():
        stops[0] += 1
    for directory in weight_dirs(run_dir, deeper=deeper):
        files = list(_weight_files(directory))
        if not files:
            continue
        inodes = frozenset((info.st_dev, info.st_ino) for _entry, info in files)
        group = None
        for candidate in groups:
            if candidate["inodes"] & inodes:
                group = candidate
                break
        if group is None:
            group = {"inodes": set(), "paths": [], "files": []}
            groups.append(group)
        group["inodes"] |= inodes
        group["paths"].append(directory)
        group["files"].extend(files)
    sets = []
    for group in groups:
        paths = tuple(group["paths"])
        sizes = {}
        links = {}
        for _entry, info in group["files"]:
            sizes[(info.st_dev, info.st_ino)] = info.st_size
            links[(info.st_dev, info.st_ino)] = info.st_nlink
        seen_here = {}
        for entry, info in group["files"]:
            seen_here[(info.st_dev, info.st_ino)] = seen_here.get((info.st_dev, info.st_ino), 0) + 1
        # A weight file with more links than the ones this set holds is also
        # reachable from somewhere else -- the object store, or another run --
        # so removing this set's directories frees none of its bytes.
        links_outside = any(links[key] > seen_here[key] for key in links)
        attempts = tuple(sorted({a for a in (_attempt_of(p, run_dir) for p in paths) if a}))
        # Everything the directories hold, each inode once however many of this
        # set's paths reach it, and only counted as freed when nothing outside
        # this set links to it.
        held: dict = {}
        for path in paths:
            for key, size, nlink, here in _tree_files(path):
                kept = held.setdefault(key, [size, nlink, 0])
                kept[2] += here
        total = sum(value[0] for value in held.values())
        frees = sum(value[0] for value in held.values() if value[1] <= value[2])
        sets.append(WeightSet(inodes=frozenset(group["inodes"]), paths=paths,
                              kind=_kind(paths[0]), bytes=total,
                              weight_bytes=sum(sizes.values()), frees_bytes=frees,
                              links_outside=links_outside, attempts=attempts))
    sets = [_classify(one, records) for one in sets]
    return Census(run_dir=run_dir, sets=sets, records=records,
                  stopped_at_depth=stops[0])


def _classify(one: WeightSet, records: dict) -> WeightSet:
    claimed: list = []
    protected: list = []
    artifacts = _artifact_ids(one.paths)
    adopted = {attempt for artifact in artifacts
               for attempt in records.get("artifact_attempts", {}).get(artifact, ())}
    if adopted:
        claimed.append("broker.candidate")
    attempts = set(one.attempts) | adopted
    # Whether an evaluation has settled on these bytes. Until one has, this is
    # the frontier and nothing may take it; once one has, the Broker's own
    # records decide -- best, selected, a reference arm, an evaluation still
    # without a score -- and a candidate none of them holds is a generation the
    # run has moved past.
    training_arts = [artifact for artifact in artifacts if artifact in records.get("training_outputs", ())]
    abandoned = bool(training_arts) and all(artifact in records.get("abandoned_outputs", ()) for artifact in training_arts)
    settled = any(attempt in records.get("scored", ()) for attempt in attempts)
    has_unsettled = any(attempt in records.get("unsettled", ()) for attempt in attempts)
    failed_count = sum(1 for attempt in attempts if attempt in records.get("failed_evaluations", ()))
    has_non_retryable_failure = any(
        attempt in records.get("non_retryable_failed_evaluations", ()) for attempt in attempts
    )
    eval_deadlocked = (not has_unsettled) and (has_non_retryable_failure or failed_count >= 2)
    for attempt in sorted(attempts):
        if attempt in records.get("scored", ()):
            claimed.append("broker.scored")
        if attempt in records.get("selected", ()):
            claimed.append("broker.selected")
            protected.append("selected")
        if attempt in records.get("best", ()):
            claimed.append("broker.best")
            protected.append("best")
        # A reference arm, by the broker's own record or by the name the
        # platform freezes it under (``frozen_candidates/reference-*``): the
        # final evaluation reads those bytes.
        if attempt in records.get("references", ()) or attempt.startswith("reference-"):
            claimed.append("broker.reference")
            protected.append("reference")
        if attempt in records.get("unsettled", ()):
            claimed.append("broker.evaluation")
            protected.append("unsettled_evaluation")
        if attempt in records.get("failed_evaluations", ()):
            claimed.append("broker.evaluation")
        if any(attempt in named for digest, named in records.get("attempt_digests", {}).items()
               if digest in records.get("served_digests", ())):
            claimed.append("lineage.served")
            if records.get("deploy_leases_open"):
                protected.append("loaded_by_lease")
    if any(artifact in named for digest, named in records.get("artifact_digests", {}).items()
           if digest in records.get("served_digests", ()) for artifact in artifacts):
        claimed.append("lineage.served")
        if records.get("deploy_leases_open"):
            protected.append("loaded_by_lease")
    for artifact in artifacts:
        inputs = records.get("training_inputs", ())
        outputs = records.get("training_outputs", ())
        if artifact in inputs or artifact in outputs:
            claimed.append("training.manifest")
        if artifact in records.get("unfinished_training", ()):
            protected.append("unfinished_training")
        elif (artifact in records.get("latest_training_outputs", ())
              and not settled
              and not abandoned
              and not eval_deadlocked):
            protected.append("training_candidate")
        # The base this run trains from, whatever its directory is called.
        # ``base_snapshot`` only recognises a Hugging Face cache name
        # (``models--Vendor--Name``); a run whose model_source is a plain
        # directory of one ``model.safetensors`` adopts it under that
        # directory's own name, and such a set was claimed as a training input
        # and protected by nothing -- so the budget could give up the model
        # every retained job trains from, and every resume resolves. Only a set
        # this run never produced: a chained generation is an input too, and
        # protecting those would make every candidate somebody's input and the
        # ceiling a wall again.
        if artifact in inputs and artifact not in outputs:
            protected.append("training_input")
    if one.kind == BASE:
        protected.append("base_snapshot")
    if not claimed:
        claimed.append("none")
        protected.append("unclaimed")
    order = {name: index for index, name in enumerate(PROTECTIONS)}
    return WeightSet(inodes=one.inodes, paths=one.paths, kind=one.kind, bytes=one.bytes,
                     weight_bytes=one.weight_bytes, frees_bytes=one.frees_bytes,
                     links_outside=one.links_outside, attempts=one.attempts,
                     claimed_by=tuple(dict.fromkeys(claimed)),
                     protected=tuple(sorted(dict.fromkeys(protected), key=lambda n: order.get(n, 99))))
