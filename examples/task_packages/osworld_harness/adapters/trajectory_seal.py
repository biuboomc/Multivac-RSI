"""Which trajectories an Agent may read, and the check that nothing else is there.

A practice-split trajectory is training data: obtaining it is the whole point of
exporting anything. A held-out-split trajectory is the answer sheet for the
measurement the run is finally judged by -- the target's own prompts, the
screenshots of those exact tasks, and the replies that scored -- so it must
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

from pathlib import Path
import shutil
from typing import Iterable, Mapping, Sequence

from .runner import TRAJECTORY_MEMBER, task_record_dirname, validate_trajectory_export

#: The directory a task's trajectory lives in, under its task directory.
TRAJECTORY_DIRNAME = "trajectory"

#: A walk larger than this is refused rather than certified: a seal that gave up
#: half way and said nothing was found would be worse than no seal.
MAX_SEAL_WALK_ENTRIES = 500_000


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


def publish(source: str | Path, destination: str | Path, *, split: str, gate: str,
            agent_root: str | Path | None = None) -> dict[str, object]:
    """Copy one task's trajectory to where an Agent may read it.

    Refuses any split but the gate one, copies only the files the unit's writer
    produces, follows no symlink, and validates what arrived.
    """
    assert_publishable(split, gate=gate)
    origin, target = Path(source), Path(destination)
    if agent_root is not None:
        root = Path(agent_root).resolve()
        if not (target.resolve() == root or target.resolve().is_relative_to(root)):
            raise TrajectorySealError(
                "a published OSWorld trajectory belongs under the Agent's workspace at %s" % root)
    if not origin.is_dir():
        raise TrajectorySealError("there is no trajectory at %s to publish" % origin)
    target.mkdir(parents=True, exist_ok=True)
    copied = 0
    for entry in sorted(origin.iterdir()):
        if entry.is_symlink() or not entry.is_file() or not TRAJECTORY_MEMBER.match(entry.name):
            raise TrajectorySealError("refusing to publish %s" % entry.name)
        shutil.copyfile(entry, target / entry.name)
        copied += 1
    facts = validate_trajectory_export(target)
    return {**facts, "published_files": copied, "split": str(split)}


def held_out_task_dirnames(task_sets, *, gate: str) -> set[str]:
    """Every task directory name belonging to a split that is not the gate."""
    names: set[str] = set()
    for split in getattr(task_sets, "splits", ()) or ():
        if publishable(split, gate=gate):
            continue
        for task in task_sets.of(split):
            names.add(task_record_dirname(task))
    return names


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


__all__ = ["MAX_SEAL_WALK_ENTRIES", "TRAJECTORY_DIRNAME", "TrajectorySealError",
           "assert_outside_agent_tree", "assert_publishable", "assert_sealed",
           "held_out_task_dirnames", "publish", "publishable"]
