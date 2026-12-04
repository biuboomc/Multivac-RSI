"""Which trajectories an Agent may read, and the check that nothing else is there.

A practice-split trajectory is training data: obtaining it is the whole point of
exporting anything. A held-out-split trajectory is the answer sheet for the
measurement the run is finally judged by -- the target's own prompts, the
screenshots and stitched rollout video (``trajectory.mp4``) of those exact
tasks, and the replies that scored -- so it must
never sit where an Agent can read it. An Agent that reads it can train directly
on the held-out set and the final number stops meaning anything.

So the export has two steps that are deliberately not one. Every round writes
its trajectory into the Host's own run directory, which no Agent can read.
Publishing a copy where an Agent can read it happens only for the split a run
scores its attempts on, and :func:`assert_sealed` is what makes that difference
checkable afterwards rather than merely intended.

The seal is checked by task directory name, which is what
:func:`runner.task_record_dirname` produces, because that name is derived from
the task's own id: a held-out task's trajectory cannot be published under a
different name without also failing the export's own validation.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Iterable, Mapping, Sequence

from .runner import TRAJECTORY_MEMBER, task_record_dirname, validate_trajectory_export

#: The directory a task's trajectory lives in, under its task directory.
TRAJECTORY_DIRNAME = "trajectory"

#: A walk larger than this is refused rather than certified: a seal that gave up
#: half way and said nothing was found would be worse than no seal.
MAX_SEAL_WALK_ENTRIES = 500_000

#: What a published round directory records about itself, beside the tasks.
ROUND_FACTS_MEMBER = "round.json"

#: Mode of a published file and directory. The Agent reads these from its own
#: process, which is not this one and need not be this uid; a staging directory
#: created at 0700 would arrive unreadable.
PUBLISHED_FILE_MODE = 0o644
PUBLISHED_DIR_MODE = 0o755


class TrajectorySealError(Exception):
    """A held-out trajectory is, or would be, readable by an Agent."""


def publishable(split: str, *, gate: str) -> bool:
    """Only the split a run scores its attempts on may reach an Agent."""
    return str(split) == str(gate)


def assert_publishable(split: str, *, gate: str) -> None:
    if not publishable(split, gate=gate):
        raise TrajectorySealError(
            "the trajectory of split %r is the held-out measurement's own answer sheet "
            "and is never published to an Agent; only %r is" % (str(split), str(gate)))


def assert_outside_agent_tree(destination: str | Path, agent_root: str | Path | None) -> None:
    """A round's own export must land in the Host's tree, whatever the split.

    Called for every split, including the gate one: publishing is a separate
    step with its own copy, so the export itself never writes into the Agent's
    workspace.
    """
    if agent_root is None:
        return
    target, root = Path(destination).resolve(), Path(agent_root).resolve()
    if target == root or target.is_relative_to(root):
        raise TrajectorySealError(
            "an OSWorld trajectory is exported into the run directory, never into the "
            "Agent's workspace at %s" % root)


def assert_under_agent_tree(destination: str | Path, agent_root: str | Path | None) -> None:
    """A published copy belongs under the Agent's workspace and nowhere else."""
    if agent_root is None:
        return
    root, target = Path(agent_root).resolve(), Path(destination).resolve()
    if not (target == root or target.is_relative_to(root)):
        raise TrajectorySealError(
            "a published OSWorld trajectory belongs under the Agent's workspace at %s" % root)


def _write_member(entry: Path, target: Path) -> None:
    """Write one member into a file that did not exist a moment ago.

    ``O_EXCL`` and ``O_NOFOLLOW`` together: the destination is inside a staging
    directory this call has just created, so a name that is already there is
    not a file to overwrite but something that arrived by another route, and
    writing through it would write wherever it points. The Agent can create
    files in its own workspace, which is where these land.
    """
    descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                         PUBLISHED_FILE_MODE)
    try:
        with open(descriptor, "wb", closefd=False) as handle, entry.open("rb") as origin:
            shutil.copyfileobj(origin, handle)
    finally:
        os.close(descriptor)
    os.chmod(target, PUBLISHED_FILE_MODE)


def publish(source: str | Path, destination: str | Path, *, split: str, gate: str,
            agent_root: str | Path | None = None) -> dict[str, object]:
    """Copy one task's trajectory to where an Agent may read it, all at once.

    Refuses any split but the gate one, copies only the files the unit's writer
    produces, follows no symlink in either direction, and validates what
    arrived *before* it is visible at the published path: the copy is staged in
    a sibling directory and moved into place with one ``os.replace``, so an
    Agent reading the path either does not find it or finds a complete,
    validated trajectory. There is no half-written state to read, and a
    destination that already exists is refused rather than merged -- two rounds
    writing one directory would leave a trajectory that is partly each.
    """
    assert_publishable(split, gate=gate)
    origin, target = Path(source), Path(destination)
    assert_under_agent_tree(target, agent_root)
    if not origin.is_dir():
        raise TrajectorySealError("there is no trajectory at %s to publish" % origin)
    if target.is_symlink() or target.exists():
        raise TrajectorySealError(
            "a published OSWorld trajectory is written once and %s is already there" % target)
    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="." + target.name + ".", dir=parent))
    try:
        copied = 0
        for entry in sorted(origin.iterdir()):
            if entry.is_symlink() or not entry.is_file() or not TRAJECTORY_MEMBER.match(entry.name):
                raise TrajectorySealError("refusing to publish %s" % entry.name)
            _write_member(entry, staging / entry.name)
            copied += 1
        facts = validate_trajectory_export(staging)
        os.chmod(staging, PUBLISHED_DIR_MODE)
        os.replace(staging, target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {**facts, "published_files": copied, "split": str(split)}


def publish_round_facts(round_root: str | Path, facts: Mapping[str, object], *,
                        agent_root: str | Path | None = None) -> Path:
    """Say which round and which candidate the trajectories in this directory came from.

    Without it the directory is a pile of task trajectories with no round
    attached, and an Agent reading them cannot tell this attempt's data from
    the last attempt's -- which is the one distinction that matters when the
    data is being used to train the next candidate.
    """
    root = Path(round_root)
    assert_under_agent_tree(root, agent_root)
    root.mkdir(parents=True, exist_ok=True)
    os.chmod(root, PUBLISHED_DIR_MODE)
    target = root / ROUND_FACTS_MEMBER
    if target.is_symlink():
        raise TrajectorySealError("refusing to write round facts through a symlink at %s" % target)
    body = json.dumps(dict(facts), ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    staging = target.with_name("." + ROUND_FACTS_MEMBER + ".new")
    staging.unlink(missing_ok=True)
    descriptor = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                         PUBLISHED_FILE_MODE)
    try:
        with open(descriptor, "w", encoding="utf-8", closefd=False) as handle:
            handle.write(body)
    finally:
        os.close(descriptor)
    os.chmod(staging, PUBLISHED_FILE_MODE)
    os.replace(staging, target)
    return target


def held_out_task_dirnames(task_sets, *, gate: str) -> set[str]:
    """Every task directory name belonging to a split that is not the gate."""
    names: set[str] = set()
    for split in getattr(task_sets, "splits", ()) or ():
        if publishable(split, gate=gate):
            continue
        for task in task_sets.of(split):
            names.add(task_record_dirname(task))
    return names


def held_out_fingerprints(task_sets, *, gate: str) -> list[dict]:
    """The held-out tasks in the shape the training guard records them.

    ``multivac_rsi.heldout_guard`` compares every training snapshot a weights
    run submits against this record, and reports "not performed" -- not
    "clean" -- for a run where no evaluation wrote one.

    What a task set holds of a task is its directory name and the digest of
    the upstream task file, so that is what this registers: a held-out task id
    copied into training data is caught, and so is a verbatim copy of the task
    file. A task *reworded* in the Agent's own words is not caught; no
    instruction text is read here, so none can be fingerprinted. That is the
    limit of the check, not a statement about the data.
    """
    instances = []
    for split in getattr(task_sets, "splits", ()) or ():
        if publishable(split, gate=gate):
            continue
        for task in task_sets.of(split):
            name = task_record_dirname(task)
            # The guard's instance ids are at most 128 characters; a directory
            # name is built from a 96-character category and task id.
            instances.append({"id": name[:128], "split": split, "strings": [name],
                              "files": [{"sha256": task.sha256}]})
    return instances


def assert_sealed(agent_root: str | Path | None, task_sets, *, gate: str) -> dict[str, object]:
    """Refuse if anything under the Agent's workspace belongs to a held-out task.

    This is the check that survives a mistake somewhere else: wherever a
    held-out trajectory came from, if it is readable by an Agent this raises.
    """
    if agent_root is None:
        return {"checked": False, "reason": "this run binds no Agent workspace"}
    root = Path(agent_root)
    if not root.is_dir():
        return {"checked": False, "reason": "the Agent workspace does not exist yet"}
    forbidden = held_out_task_dirnames(task_sets, gate=gate)
    if not forbidden:
        return {"checked": True, "held_out_tasks": 0, "entries": 0}
    seen = 0
    for entry in root.rglob("*"):
        seen += 1
        if seen > MAX_SEAL_WALK_ENTRIES:
            raise TrajectorySealError(
                "the Agent workspace is too large to certify as sealed (%d entries and counting)"
                % seen)
        if entry.name in forbidden and entry.is_dir():
            raise TrajectorySealError(
                "a held-out task's trajectory directory is readable by the Agent: %s" % entry)
        if entry.name == TRAJECTORY_DIRNAME and entry.is_dir() and entry.parent.name in forbidden:
            raise TrajectorySealError(
                "a held-out task's trajectory is readable by the Agent: %s" % entry)
    return {"checked": True, "held_out_tasks": len(forbidden), "entries": seen}


__all__ = ["MAX_SEAL_WALK_ENTRIES", "PUBLISHED_DIR_MODE", "PUBLISHED_FILE_MODE",
           "ROUND_FACTS_MEMBER", "TRAJECTORY_DIRNAME", "TrajectorySealError",
           "assert_outside_agent_tree", "assert_publishable", "assert_sealed",
           "assert_under_agent_tree", "held_out_fingerprints", "held_out_task_dirnames", "publish",
           "publish_round_facts", "publishable"]
