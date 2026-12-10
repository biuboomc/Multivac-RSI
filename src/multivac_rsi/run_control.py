"""Starting, stopping and repeating a run, from a console rather than a shell.

A launch here *is* ``scripts/launch_example.py``: this module finds the site,
offers the examples and fragments it can be given, runs it, and reads back what
it recorded.  It deliberately does not rebuild any of what that script does --
the snapshot of the committed tree, the site binding, the storage floor, the
credentials that reach the controller's environment and nothing else -- because
a second launch path is a second set of rules about what a run is.

Stopping is one SIGTERM to the controller the launch recorded.  ``run_config``
installs a handler that unwinds through cleanup once and treats a second signal
as fatal, so a stop that is sent twice is worse than one sent once; nothing here
escalates to SIGKILL.

A stop is immediate and it costs the run its ending: ``run_config`` skips
finalization entirely on one, so nothing is selected and the held-out split is
never measured -- three scored rounds and a best attempt went that way with
epfl6-layered-20261102b.  :func:`finish` is the other half of that pair, for an
operator who wants the research to end *and* the result: it leaves a request
beside the run (and beside every nested child run), sends no signal, and the
run closes itself -- no new submits, the evaluation in flight still counted, the
Agent's own selection if it makes one, the gate's best handed over if it does
not, and the fixed final protocol run either way.

Repeating a run needs to know what produced it, which until now nothing
recorded: the launch wrote the bound configuration and the controller's pid, and
the example name and fragments it was given went to stdout and were gone.  A
launch now also writes ``launch_inputs.json`` beside them.  Runs made before
that have no inputs to repeat, and this module says so rather than guessing.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from multivac_rsi import legacy_identifiers

#: A run id, which is also a directory name under the runs root and the
#: records root. Nothing here builds a path out of anything looser.
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
#: An example or fragment name, which is a file stem under the snapshot.
CONFIG_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")

REPO = Path(__file__).resolve().parents[2]


class ControlError(RuntimeError):
    """A launch or a stop that was refused, with the reason a person needs."""


def site_profile(path: Path | None = None, repo: Path | None = None) -> tuple[Path, dict]:
    """The site this console acts on, and its profile.

    The same discovery the listing uses, and the same one profile per machine
    (``multivac_rsi.site_profile.find_profiles``) rather than one per checkout, so a
    console in any checkout on this host acts on the same values. An explicit
    path still wins, which is how a run launched against a profile of its own --
    a frozen snapshot replaying one, say -- keeps working.

    ``repo`` is the checkout whose leftover ``examples/sites`` is consulted last,
    defaulting to this one, and it is an argument for the same reason
    ``examples`` and ``fragments`` take one. Fixed to ``REPO`` it could not be
    pointed anywhere, so "there is no profile to be found" was inexpressible: it
    silently became "this checkout happens to carry no leftover copy", which is
    a fact about the machine rather than about the code. Two tests asserted the
    first and got the second, and passed in one worktree while failing in
    another worktree of the same commit.
    """
    from multivac_rsi.site_profile import find_profiles, load_site, where_to_put_one

    if path:
        candidates = [Path(path)]
    else:
        candidates, _state, _searched = find_profiles(REPO if repo is None else repo)
    for candidate in candidates:
        try:
            return Path(candidate), load_site(candidate)
        except (OSError, ValueError):
            continue
    raise ControlError("no usable site profile; pass one with --site, or "
                       + where_to_put_one())


def examples(repo: Path | None = None) -> list[str]:
    """Every run config a launch can be given, by name."""
    root = (repo or REPO) / "examples" / "run_configs"
    return sorted(path.stem for path in root.glob("*.json"))


def fragments(repo: Path | None = None) -> list[str]:
    """Every merge patch a launch can be given, by name."""
    root = (repo or REPO) / "examples" / "config_fragments"
    return sorted(path.stem for path in root.glob("*.json"))


def record_dir(site: dict, run_id: str) -> Path:
    if not RUN_ID.fullmatch(run_id):
        raise ControlError(f"not a run id: {run_id!r}")
    return Path(site["records_root"]) / run_id


def launch_inputs(site: dict, run_id: str) -> dict | None:
    """What a run was launched from, when the launch recorded it."""
    path = record_dir(site, run_id) / "launch_inputs.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def controller(site: dict, run_id: str) -> dict:
    """The controller the launch recorded, and whether it is still there."""
    path = record_dir(site, run_id) / "controller.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"recorded": False, "alive": False}
    pid = data.get("pid")
    alive = False
    if isinstance(pid, int) and pid > 0:
        try:
            os.kill(pid, 0)
            alive = True
        except ProcessLookupError:
            alive = False
        except PermissionError:
            # Someone else's process now holds that number; not ours to signal.
            alive = False
    return {"recorded": True, "pid": pid, "alive": alive,
            "started": data.get("started"), "commit": data.get("commit")}


def plan_launch(site: dict, example: str | None, run_id: str, *, patches=(), parent_run: str | None = None,
                from_node: str | None = None, repo: Path | None = None,
                config_path: Path | None = None) -> dict:
    """What a launch would do, with everything it can refuse checked first.

    ``config_path`` is a caller's run config in place of an example name
    (``launch_example.py --config``); it must be a JSON object, and is then
    bound and checked by the launch exactly as an example is.
    """
    if config_path is not None:
        if example is not None:
            raise ControlError("give an example name or a config file, not both")
        try:
            loaded = json.loads(Path(config_path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ControlError(f"caller config is not readable JSON: {type(error).__name__}") from error
        if not isinstance(loaded, dict):
            raise ControlError("caller config is not a JSON object")
    elif example is None or not CONFIG_NAME.fullmatch(example) or example not in examples(repo):
        raise ControlError(f"unknown run config: {example!r}")
    for name in patches:
        if not CONFIG_NAME.fullmatch(name) or name not in fragments(repo):
            raise ControlError(f"unknown config fragment: {name!r}")
    if not RUN_ID.fullmatch(run_id):
        raise ControlError("a run id is letters, digits, dot, dash or underscore")
    run_dir = Path(site["runs_root"]) / run_id
    if run_dir.exists():
        raise ControlError(f"a run of that name already exists: {run_id}")
    if record_dir(site, run_id).exists():
        raise ControlError(f"a launch record of that name already exists: {run_id}")
    free = None
    floor = None
    if "storage" in site:
        from multivac_rsi.storage import free_bytes, parse_storage
        limits = parse_storage(site["storage"])
        free, floor = free_bytes(site["runs_root"]), limits.get("min_free_bytes")
        if floor is not None and free < floor:
            raise ControlError(f"runs volume is below the site's free-space floor "
                               f"({free} < {floor}); reclaim first or override "
                               "storage.min_free_bytes / storage.warn_free_bytes in site.json")
    return {"example": example, "config_path": str(config_path) if config_path else None,
            "run_id": run_id, "patches": list(patches),
            "parent_run": parent_run, "from_node": from_node,
            "run_dir": str(run_dir), "free_bytes": free, "floor_bytes": floor}


#: After a launch's timeout kills its process group, how long its pipes are waited for.
LAUNCH_KILL_WAIT_S = 10.0


def launch(site_path: Path, site: dict, example: str | None, run_id: str, *, patches=(),
           parent_run: str | None = None, from_node: str | None = None,
           check_only: bool = False, repo: Path | None = None, timeout_s: float = 900.0,
           config_path: Path | None = None) -> dict:
    """Run the launch script, and return what it reported.

    ``check_only`` writes the bound configuration and checks its plugins without
    starting a controller, which is how a console offers a launch before it
    commits to one. ``config_path`` launches a caller's config instead of an
    example (``example`` is then None).
    """
    plan = plan_launch(site, example, run_id, patches=patches, parent_run=parent_run,
                       from_node=from_node, repo=repo, config_path=config_path)
    script = (repo or REPO) / "scripts" / "launch_example.py"
    argv = [sys.executable, str(script), "--site", str(site_path)]
    if config_path is not None:
        argv += ["--config", str(Path(config_path).resolve()), run_id]
    else:
        argv += [example, run_id]
    for name in patches:
        argv += ["--patch", name]
    if parent_run:
        argv += ["--parent-run", parent_run]
    if from_node:
        argv += ["--from-node", from_node]
    if check_only:
        argv.append("--check-only")
    # Its own process group, so a timeout ends what the script started too,
    # and a bounded wait after the kill (subprocess.run waits without one).
    # The controller it starts runs in a session of its own and is not reached.
    try:
        proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                cwd=str(repo or REPO), stdin=subprocess.DEVNULL, start_new_session=True)
    except OSError as error:
        raise ControlError(f"launch did not start: {error}") from error
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired as error:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
        try:
            proc.communicate(timeout=LAUNCH_KILL_WAIT_S)
            left = ""
        except subprocess.TimeoutExpired:
            left = f"; its processes did not exit within {LAUNCH_KILL_WAIT_S:.0f} s of the kill"
        raise ControlError(f"launch did not complete: {error}{left}") from error
    done = subprocess.CompletedProcess(argv, proc.returncode, stdout, stderr)
    summary: dict = {}
    for line in reversed((done.stdout or "").splitlines()):
        try:
            summary = json.loads(line)
            break
        except ValueError:
            continue
    if done.returncode != 0 and not summary:
        # The script's own refusals are the useful message; its traceback is not.
        tail = (done.stderr or done.stdout or "").strip().splitlines()[-3:]
        raise ControlError("launch refused: " + " / ".join(tail) if tail else "launch refused")
    return {**plan, **summary, "check_only": check_only, "ok": done.returncode == 0}


def operator() -> str:
    """Who is stopping a run, as this host names the account."""
    try:
        import pwd
        return pwd.getpwuid(os.getuid()).pw_name
    except (ImportError, KeyError, OSError):
        return os.environ.get("USER") or os.environ.get("LOGNAME") or "unknown"


def record_stop(site: dict, run_id: str, *, via: str, by: str | None = None,
                pid=None) -> Path | None:
    """Leave ``control/stop_request.json`` in the run directory before signalling.

    A SIGTERM carries no sender, and an operator's stop was recorded as
    ``stop: null`` with a ``ControllerStop`` failure: the run then listed as
    active in both consoles and nothing said who stopped it. The controller
    reads this file while it unwinds and records ``stop: operator_stop`` with
    who and when, and the consoles read it even for a controller too old to.
    """
    from multivac_rsi.run_facts import OPERATOR_STOP, STOP_REQUEST
    root = site.get("runs_root")
    if not root or not RUN_ID.fullmatch(run_id):
        return None
    run_dir = Path(root) / run_id
    if not (run_dir / "control").is_dir():
        return None
    path = run_dir / STOP_REQUEST
    body = {"schema_version": "multivac_rsi.stop_request.v1", "reason": OPERATOR_STOP,
            "by": by or operator(), "via": via, "at": time.time(),
            "signal": "SIGTERM", "controller_pid": pid}
    try:
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    except OSError:
        return None
    return path


#: How long the Agent has to select once research is closed, before
#: finalization hands over the gate's best scored attempt for it. An hour: a
#: turn in flight has to end, the Agent has to read that research is closed and
#: call ``eval.request_final``, and the shipped solver harnesses take minutes
#: per turn. It does not include the final protocol itself, which the Host runs
#: after the session ends (TASR26: eight evaluator leases, about a quarter of an
#: hour).
FINISH_GRACE_S = 3600


def record_finish(site: dict, run_id: str, *, via: str, by: str | None = None,
                  grace_s: float = FINISH_GRACE_S) -> list[Path]:
    """Leave ``control/finish_request.json`` in the run and in every child run.

    Every level gets the same request, because the level that has to act on it
    is not the one an operator names: the research, the gate and the attempts
    belong to the base run at the bottom of a stack, and the layers above it
    select nothing. The file system is the channel ``stop_request.json``
    already uses, so this reaches a level whose controller is wedged, and needs
    no RPC down the stack.

    A child run that is started *after* the request does not see it. For a
    stack every level exists within a minute of the launch and a finish comes
    hours or days later, so this is a bound rather than a case; the returned
    list is how an operator sees whether it reached one level or three.

    Only one of the copies is read today: a layer run has no gate and no
    attempts, so the base run's broker is the one consumer. Writing one per
    level is not a claim that three will act on it -- it is so that the request
    does not depend on which level is still answering.
    """
    from multivac_rsi.child_runs import child_runs
    from multivac_rsi.run_facts import FINISH_REQUEST, OPERATOR_FINISH
    root = site.get("runs_root")
    if not root or not RUN_ID.fullmatch(run_id):
        raise ControlError(f"{run_id} is not a run id this site records")
    run_dir = Path(root) / run_id
    if not (run_dir / "control").is_dir():
        raise ControlError(f"{run_id} has no control directory, so it has no research to close")
    if not isinstance(grace_s, (int, float)) or isinstance(grace_s, bool) or grace_s <= 0:
        raise ControlError("the grace a finish gives the Agent must be a positive number of seconds")
    body = {"schema_version": "multivac_rsi.finish_request.v1", "reason": OPERATOR_FINISH,
            "by": by or operator(), "via": via, "at": time.time(), "grace_s": float(grace_s)}
    written: list[Path] = []
    for directory in [run_dir, *child_runs(run_dir)]:
        path = Path(directory) / FINISH_REQUEST
        if not path.parent.is_dir():
            continue
        try:
            temporary = path.with_name(path.name + ".tmp")
            temporary.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
            temporary.replace(path)
        except OSError:
            continue
        written.append(path)
    if not written:
        raise ControlError(f"could not leave a finish request for {run_id}")
    return written


def finish(site: dict, run_id: str, *, via: str = "command line", by: str | None = None,
           grace_s: float = FINISH_GRACE_S) -> dict:
    """Ask the run to end its research and report: no signal, no lost ending.

    What the run does with the request is the run's
    (``multivac_rsi.eval_broker``: no new submits, ``request_final`` allowed,
    the attempt floor stood down) and what finalization does with a session
    that still selected nothing is the run's ``handover_triggers``. This only
    leaves the request and says where.
    """
    state = controller(site, run_id)
    if site.get("runs_root") and RUN_ID.fullmatch(run_id):
        try:
            legacy_identifiers.refuse_run_from_before_rename(Path(site["runs_root"]) / run_id,
                                                             "close the research of that run")
        except legacy_identifiers.RunPredatesRename as error:
            raise ControlError(str(error)) from None
    written = record_finish(site, run_id, via=via, by=by, grace_s=grace_s)
    return {**state, "signalled": False, "finish_requests": [str(path) for path in written],
            "grace_s": float(grace_s),
            "note": ("research closes at the next gate call; the Agent selects, or the gate's best "
                     "scored attempt is handed over after the grace, and the final protocol runs either way. "
                     "Do not follow this with a stop: a stop skips finalization, which throws away the "
                     "selection and the held-out measurement this request exists to get. To undo it, delete "
                     "the files listed in finish_requests -- a resume reads the request again.")}


def abandoned_finish(site: dict, run_id: str) -> list[str]:
    """The finish requests a stop of this run would throw away, if there are any.

    A stop and a finish are the two ways to end a run from outside and they do
    not know about each other: a stop signals the controller, which skips
    finalization, and a finish asks the research to close so that the selection
    and the held-out measurement still happen. An operator who sends a finish,
    sees nothing move for ten minutes and then sends a stop is back at the gap
    the finish exists to close -- so the stop says what it is giving up, at the
    moment it gives it up. Read-only, and it never raises: a stop must not fail
    because a warning could not be assembled.
    """
    from multivac_rsi.run_facts import FINISH_REQUEST
    root = site.get("runs_root")
    if not root or not RUN_ID.fullmatch(run_id):
        return []
    run_dir = Path(root) / run_id
    try:
        from multivac_rsi.child_runs import child_runs
        levels = [run_dir, *child_runs(run_dir)]
    except Exception:  # noqa: BLE001 - a warning, never the reason a stop fails
        levels = [run_dir]
    found = []
    for directory in levels:
        try:
            if (Path(directory) / FINISH_REQUEST).is_file():
                found.append(str(Path(directory) / FINISH_REQUEST))
        except OSError:
            continue
    return found


#: What a stop adds to its note when it is about to discard a finish.
FINISH_ABANDONED_NOTE = (
    "this run was asked to finish and that request is still open: a stop skips finalization, so "
    "the selected attempt and the held-out measurement the finish was waiting for will not be "
    "produced. Wait for the grace to pass instead, if the result is what you want."
)


def stop(site: dict, run_id: str, *, wait_s: float = 0.0, via: str = "command line",
         by: str | None = None) -> dict:
    """Ask the controller to stop: one SIGTERM, never a second and never a kill.

    ``via`` and ``by`` are recorded with the request (see :func:`record_stop`).

    If a finish request is open, the return value names it and says what this
    stop discards (:func:`abandoned_finish`). It is a warning and not a refusal:
    a wedged run has to be stoppable, and only the operator knows which of the
    two they meant.
    """
    state = controller(site, run_id)
    if not state["recorded"]:
        raise ControlError(f"no controller was recorded for {run_id}")
    abandoned = abandoned_finish(site, run_id)
    warning = {"abandoned_finish_requests": abandoned} if abandoned else {}
    if not state["alive"]:
        note = "the controller is already gone"
        if abandoned:
            note += "; " + FINISH_ABANDONED_NOTE
        return {**state, **warning, "signalled": False, "note": note}
    # A controller started before the rename does not read the request this would
    # leave for it, so the stop would go unrecorded. Refuse, and say what does work.
    if site.get("runs_root") and RUN_ID.fullmatch(run_id):
        try:
            legacy_identifiers.refuse_run_from_before_rename(Path(site["runs_root"]) / run_id, "stop that run")
        except legacy_identifiers.RunPredatesRename as error:
            raise ControlError(str(error)) from None
    recorded = record_stop(site, run_id, via=via, by=by, pid=state.get("pid"))
    try:
        os.kill(int(state["pid"]), signal.SIGTERM)
    except (OSError, ValueError) as error:
        raise ControlError(f"could not signal the controller: {error}") from error
    deadline = time.time() + max(0.0, wait_s)
    while time.time() < deadline:
        if not controller(site, run_id)["alive"]:
            break
        time.sleep(0.5)
    note = "the controller unwinds through cleanup; a second signal would be fatal"
    if abandoned:
        note += "; " + FINISH_ABANDONED_NOTE
    return {**controller(site, run_id), **warning, "signalled": True,
            "stop_request": str(recorded) if recorded else None, "note": note}


def _run_directory(site: dict, run_id: str) -> Path:
    root = site.get("runs_root")
    if not root or not RUN_ID.fullmatch(run_id):
        raise ControlError(f"{run_id} is not a run id this site records")
    run_dir = Path(root) / run_id
    if not (run_dir / "control").is_dir():
        raise ControlError(f"{run_id} has no control directory, so it has no ownership record")
    return run_dir


def ownership(site: dict, run_id: str) -> dict:
    """What this run's ownership record says, and the kernel's words for its controller.

    Read-only, and it exists because of what the verdict cannot decide by
    itself: a live pid with an expired heartbeat is either a controller doing
    something slow or one wedged for good, and only a person can tell. So this
    prints the verdict, the heartbeat's age, the state and ``wchan`` of the
    recorded process, and -- if an ownership operation is queued -- who holds
    ``control/owner.lock`` and who is waiting behind it.

    From the command line: ``python -m multivac_rsi.inbound ownership <run_id>``.
    """
    from multivac_rsi.run_takeover import lock_holders, owner_record, owner_verdict
    run_dir = _run_directory(site, run_id)
    verdict = owner_verdict(run_dir)
    return {"run_id": run_id, "run_dir": str(run_dir), "record": owner_record(run_dir),
            "verdict": verdict, "lock": lock_holders(run_dir),
            "disownable": verdict["reason"] not in ("process_alive", "heartbeat_fresh")}


def disown(site: dict, run_id: str, *, because: str, by: str | None = None) -> dict:
    """Release a run directory on a person's word, without starting anything in it.

    For the state nothing else can resolve: a controller wedged in its own
    teardown still holds the directory, and that directory holds the run's
    receipts. The other way out, ``run_takeover.claim_ownership(force=True)``,
    takes the directory *by launching a run in it*, which is not what rescuing
    evidence needs -- and it has no command line at all: ``--force-takeover``
    is still on the not-done list in ``docs/CONTROLLER_TAKEOVER.md``, so a
    forced takeover today is a Python call. This one has a command line:
    ``python -m multivac_rsi.inbound disown <run_id> --because "..."``.

    Refuses a beating controller (see ``run_takeover.disown_run``); who and why
    are recorded in the ownership record and in the journal.
    """
    from multivac_rsi.run_takeover import disown_run
    run_dir = _run_directory(site, run_id)
    released = disown_run(run_dir, by=by or operator(), because=because)
    return {"run_id": run_id, "run_dir": str(run_dir), "released": released}


def clone(site_path: Path, site: dict, run_id: str, new_run_id: str, *,
          check_only: bool = False, repo: Path | None = None) -> dict:
    """Launch again from what an earlier run was launched with."""
    inputs = launch_inputs(site, run_id)
    if inputs is None:
        raise ControlError(f"{run_id} has no recorded launch inputs, so there is nothing to repeat; "
                           "launch from an example instead")
    if inputs.get("config"):
        # A caller's config is in no snapshot; the launch kept its text.
        name = Path(str(inputs["config"])).name
        return launch(site_path, site, None, new_run_id, config_path=record_dir(site, run_id) / name,
                      patches=tuple(inputs.get("patches") or ()),
                      parent_run=inputs.get("parent_run"), from_node=inputs.get("from_node"),
                      check_only=check_only, repo=repo)
    return launch(site_path, site, str(inputs.get("example") or ""), new_run_id,
                  patches=tuple(inputs.get("patches") or ()),
                  parent_run=inputs.get("parent_run"), from_node=inputs.get("from_node"),
                  check_only=check_only, repo=repo)


__all__ = ["ControlError", "FINISH_ABANDONED_NOTE", "FINISH_GRACE_S", "abandoned_finish",
           "clone", "controller", "disown", "examples", "finish", "fragments", "launch",
           "launch_inputs", "operator", "ownership", "plan_launch", "record_finish",
           "record_stop", "site_profile", "stop"]
