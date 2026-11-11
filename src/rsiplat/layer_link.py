"""The device layer of a layer stack: the link between a run and the one above it.

A stack has exactly one Agent per layer. L0 is the base task run (for example
GPQA): its Agent works in rounds, and a round is one evaluation of a candidate
it submitted. That evaluation is the only one in the stack. Each layer above
(L1, L2, ...) is a run whose Agent improves the harness (``AGENTS.md`` and
``skills/*.md``) of the layer directly below it.

**The layering algorithm is not here.** It is one registered algorithm object,
``rsiplat.loop_operations.layer``, selected in ``rsiplat.loop_operations`` like
any other loop operation, and it declares a layer stack as what
``rsiplat.loop_structure`` already says a layer is: one ``newloop`` operation
whose nested cycle is the layer below. What stays in this module is the part
that is not an algorithm and could not move with it:

* :class:`LayerLink` and :class:`BaseLayerAction` -- the **wire protocol**
  between a run and the run above it. A boundary is held and released across
  two operating-system processes, over the child-control socket
  (``rsiplat.child_runs``: ``layer_release``, ``layer_apply_harness``), because
  a layer stack is one run per layer. The recursion in the declaration is
  therefore recursion *across processes*, and this is where it crosses.
* :class:`AgentProfile` -- installing harness files into the workspace the
  Agent's engine actually reads, found through ``rsi_mount.json``. Which files
  an engine reads is a property of the bound lease, not of the algorithm.
* :class:`LayerAction` -- the ``rsiplat layer ...`` operation table of the
  Agent Gate (``rsiplat.agent_gate``). Every decision in it is delegated to the
  algorithm object's coordinator; what it keeps of its own are the read-only
  views of lower runs and the ssh grants, which are child-run and **lease**
  concerns and are recorded in the host's ledger.

Every harness a layer gives its lower layer is a version (``v000`` is the
initial one), so a layer can revert. With ``propagate_up`` a change that a
layer Lk makes to the layer harness of L(k-1) also becomes the harness of Lk
and of every layer above it: all layers from L1 up run the same kind of
harness. The base task harness of L0 is never propagated.
"""
from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath
import threading
import time
from typing import Any, Callable, Mapping

from rsiplat.child_runs import ChildRunError, scrub

LAYER_SCHEMA = "rsiplat.layer.v1"
#: Operations that start the base task's next round; refused while a finished
#: round waits for the layers above.
ROUND_START_OPS = frozenset({"eval.submit_attempt", "train.submit", "train.evaluate"})
#: What a run walks in its rounds, as the layer above it sees it. A layer
#: cannot read this off its own declaration -- ``layer.declare`` gives the base
#: cycle ``all_free`` whether an Agent session or the platform's loop runner
#: walks those rounds -- and it decides which decision the layer is offered at
#: an activation, so the run that knows is the one that says it
#: (:meth:`LayerLink.declare_cycle`).
CYCLE_KINDS = ("agent_session", "configured_loop")
#: How much of a new ``AGENTS.md`` travels in a boundary notice.
NOTICE_HARNESS_CHARS = 16000
_POLL_CAP_S = 50.0


class LayerError(ChildRunError):
    """A safe public error for layer operations."""

    def __init__(self, message: str, code: str = "layer"):
        super().__init__(message, code)


def _now() -> float:
    return time.time()


# ----------------------------------------------------------- harness files
def harness_files(path) -> list[str]:
    from rsiplat.self_iteration import validate_harness
    return validate_harness(path)


class AgentProfile:
    """The harness files this run's Agent reads (its harness profile).

    Only the files of the installed layer harness are replaced; the engine's own
    state and the platform's seeded skills beside them are left alone.
    """

    def __init__(self, host, engine: str, initial: Path | None):
        self.host, self.engine = host, engine
        self.files = harness_files(initial) if initial is not None else []
        self.version: str | None = None
        self._lock = threading.Lock()

    def root(self) -> Path:
        mount = self.host.run_dir / "rsi_mount.json"
        if not mount.is_file():
            raise LayerError("the Agent workspace is not bound yet", "not_ready")
        return Path(json.loads(mount.read_text(encoding="utf-8"))["agent_root"])

    def install(self, source: Path, version: str) -> list[str]:
        from rsiplat.self_iteration import install_harness
        files = harness_files(source)
        with self._lock:
            profile = self.root() / "harness" / self.engine / "profile"
            for stale in set(self.files) - set(files):
                target = profile / stale
                if target.is_file() and not target.is_symlink():
                    target.unlink()
            install_harness(source, self.root(), self.engine)
            self.files, self.version = files, version
        return files


# ------------------------------------------------------------ base scores
def round_scores(run_dir: Path) -> list[dict]:
    """The base task's completed rounds: each evaluated submission and its score.

    Read here rather than with the algorithm because this is what
    :meth:`LayerLink.status` puts on the wire: the rounds a run reports to the
    run above it are part of the link's payload, and the algorithm consumes
    them as ``lower_rounds``.
    """
    trajectory = Path(run_dir) / "monitor_trajectory.jsonl"
    rows: list[dict] = []
    if not trajectory.is_file():
        return rows
    for line in trajectory.read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("event") == "submit" and event.get("ok"):
            score = event.get("aggregate")
            rows.append({"round": len(rows) + 1, "attempt_id": event.get("attempt_id"), "at": event.get("ts"),
                         "score": score if isinstance(score, (int, float)) and not isinstance(score, bool) else None,
                         "changed_surface": event.get("changed_surface"),
                         "rationale": scrub(str(event.get("rationale") or ""))[:600]})
    return rows


# ------------------------------------------------------------ lower side
class LayerLink:
    """A layer run's end of the link to the layer above it.

    The run holds at a round boundary until the layer above releases it; while
    it holds, the layer above may install a new harness for this run's Agent.
    ``status()`` is what the layer above polls.
    """

    def __init__(self, host, profile: AgentProfile, *, index: int | None = None,
                 cycle: str = "agent_session"):
        self.host, self.profile = host, profile
        self.index = index
        self.declare_cycle(cycle)
        self.boundary: dict | None = None
        self.released_round = 0
        self.rounds_source: Callable[[], list] = lambda: round_scores(host.run_dir)
        self.propagations: list[dict] = []
        self.finished: dict | None = None
        self._pending_harness: dict | None = None
        self._pending_loop: dict | None = None
        self._cond = threading.Condition()

    def declare_cycle(self, cycle: str) -> None:
        """Say what this run walks in its rounds (:data:`CYCLE_KINDS`).

        The default is ``agent_session``, which is what every lower run was
        before a layer was put over a configured loop;
        ``rsiplat.loop_host.run_configured_loop`` says otherwise as it starts
        walking the declared structure, which is the one place that knows
        without being told.
        """
        if cycle not in CYCLE_KINDS:
            raise ValueError("a run's cycle is one of " + ", ".join(CYCLE_KINDS))
        self.cycle = cycle

    # -- status for the layer above
    def status(self) -> dict:
        with self._cond:
            return {"schema_version": LAYER_SCHEMA, "index": self.index, "cycle": self.cycle,
                    "boundary": dict(self.boundary) if self.boundary else None,
                    "released_round": self.released_round, "rounds": self.rounds_source(),
                    "propagations": list(self.propagations), "harness_version": self.profile.version,
                    "finished": self.finished}

    # -- this run
    def open_boundary(self, round_: int) -> dict:
        with self._cond:
            if self.boundary is None or self.boundary["round"] < round_:
                self.boundary = {"round": round_, "state": "held", "opened_at": _now()}
                self.host.trajectory_journal().append("layer_boundary_held", round=round_)
            return dict(self.boundary)

    def wait_release(self, round_: int, timeout_s: float) -> dict | None:
        """The release of ``round_``, or None while it is still held."""
        deadline = time.monotonic() + max(0.0, timeout_s)
        with self._cond:
            while self.released_round < round_:
                left = deadline - time.monotonic()
                if left <= 0:
                    return None
                self._cond.wait(left)
            return dict(self.boundary or {})

    # -- the layer above
    def release(self, round_: int, notice: str | None) -> dict:
        with self._cond:
            if self.boundary is None or self.boundary["round"] != round_ or self.boundary["state"] != "held":
                raise LayerError("no held boundary for that round", "invalid")
            harness, loop = self._pending_harness, self._pending_loop
            self._pending_harness = self._pending_loop = None
            self.boundary = {**self.boundary, "state": "released", "released_at": _now(),
                             "notice": scrub(str(notice or ""))[:20000], "harness": harness,
                             "loop": loop}
            self.released_round = round_
            self._cond.notify_all()
        self.host.trajectory_journal().append("layer_boundary_released", round=round_,
                                              harness_version=(harness or {}).get("version"),
                                              loop_version=(loop or {}).get("version"))
        return {"released": round_}

    def apply_harness(self, path: str, version: str, note: str) -> dict:
        source = Path(path)
        if not source.is_absolute() or not source.is_dir():
            raise LayerError("a harness version is a directory the layer above recorded", "invalid")
        with self._cond:
            if self.boundary is None or self.boundary["state"] != "held":
                raise LayerError("a harness is installed only while this layer holds at a boundary", "policy")
        try:
            files = self.profile.install(source, version)
        except ValueError as error:
            raise LayerError("harness rejected: " + str(error), "invalid") from None
        record = {"version": version, "note": scrub(str(note))[:4000], "files": files,
                  "agents_md": (source / "AGENTS.md").read_text(encoding="utf-8")[:NOTICE_HARNESS_CHARS]}
        with self._cond:
            self._pending_harness = record
        self.host.trajectory_journal().append("layer_harness_installed", version=version, files=files,
                                              source="layer_above")
        return {"installed": version, "files": files}

    def apply_loop(self, raw: Mapping, version: str, note: str) -> dict:
        """The loop the layer above gives this run for the round after this one.

        Checked exactly as a run configuration's own loop is checked at launch
        -- ``parse_declared_loop`` then ``require_total`` -- because the
        standard for a loop handed down at a boundary is the standard for a
        loop declared at launch, neither looser nor stricter. That already
        refuses the things that would matter here: a structure that leaves any
        of the six positions unspoken, one that declares the framework's own
        evaluation position the Agent's, and one that says nothing happens
        where the billed evaluation happens.

        Installed only while this layer holds at a boundary -- the same rule
        and the same words as :meth:`apply_harness`, for a sharper reason: a
        loop replaced under a running lap would leave that lap's accounting
        describing a structure that no longer exists.
        """
        from rsiplat.loop_structure import parse_declared_loop, require_total
        with self._cond:
            if self.boundary is None or self.boundary["state"] != "held":
                raise LayerError(
                    "a loop is installed only while this layer holds at a boundary", "policy")
        try:
            structure = require_total(parse_declared_loop(dict(raw or {})),
                                      where="the loop from the layer above")
        except (ValueError, TypeError) as error:
            raise LayerError("loop rejected: " + str(error), "invalid") from None
        record = {"version": str(version), "note": scrub(str(note))[:4000],
                  "loop": structure.to_dict()}
        with self._cond:
            self._pending_loop = record
        self.host.trajectory_journal().append("layer_loop_installed", version=str(version),
                                              depth=structure.depth, source="layer_above")
        return {"installed": str(version), "depth": structure.depth}

    def finish(self, result: Mapping) -> None:
        with self._cond:
            self.finished = dict(result)
            self._cond.notify_all()


class BaseLayerAction:
    """Gate operations of the base task run (L0) in a stack.

    The runner reports each turn end; after a newly completed round it holds
    until the layer above releases the round. A new round cannot start while a
    completed round waits for that review.
    """

    OPERATIONS = ("describe", "status", "turn_end", "resume")

    def __init__(self, link: LayerLink, host):
        self.link, self.host = link, host

    def _completed(self) -> tuple[int, bool]:
        """Finished evaluations, and whether the stop policy admits no further one."""
        broker = self.host.evaluation_session()
        if broker is None:
            return 0, False
        status = broker.iteration_status()
        completed = int(status.get("completed_attempts") or 0)
        stop = status.get("iteration_stop") or {}
        maximum = stop.get("max_attempts") if stop.get("mode") in {"attempts", "score"} else None
        target = bool(status.get("target_attempt_id")) and completed >= int(stop.get("min_attempts") or 1)
        return completed, target or (maximum is not None and completed >= maximum)

    def check_round_start(self, op: str) -> None:
        if op not in ROUND_START_OPS:
            return
        completed, _ = self._completed()
        if completed > self.link.released_round:
            raise LayerError("the layers above review each finished round before the next one starts; end this "
                             "turn now (write .rsi/agent_next.json with your next step) and continue after the "
                             "review", "layer_review")

    def describe(self):
        return {"role": "base", "operations": list(self.OPERATIONS), "index": 0}

    def close(self):
        pass

    def open_ssh_tunnel(self, payload):
        raise LayerError("the base task has no lower layer", "not_configured")

    def call(self, op: str, payload: Mapping) -> Any:
        if op == "describe":
            return self.describe()
        if op == "status":
            return self.link.status()
        if op == "turn_end":
            completed, last = self._completed()
            if completed > self.link.released_round and not last:
                return {"hold": True, "round": self.link.open_boundary(completed)["round"]}
            boundary = self.link.boundary
            if boundary and boundary["state"] == "held":
                return {"hold": True, "round": boundary["round"]}
            return {"hold": False}
        if op == "resume":
            round_ = int(payload.get("round") or 0)
            released = self.link.wait_release(round_, min(float(payload.get("timeout") or 30), _POLL_CAP_S))
            if released is None:
                return {"released": False, "round": round_}
            return {"released": True, "round": round_, "notice": base_notice(released)}
        raise LayerError("unknown layer operation", "invalid")


def base_notice(released: Mapping) -> str:
    """The platform notice the base Agent receives when its round is released."""
    harness = released.get("harness")
    parts = []
    if harness:
        parts.append(f"[platform notice] The layer above reviewed your round {released.get('round')} and updated "
                     f"your harness to {harness['version']}. Its note: {harness['note']}\n"
                     "The updated AGENTS.md replaces your earlier instructions from now on:\n\n"
                     + harness["agents_md"])
        skills = [name for name in harness.get("files", ()) if name.startswith("skills/")]
        if skills:
            parts.append("Updated skills: " + ", ".join(skills) + " (read them before relying on them).")
    if released.get("notice"):
        parts.append(str(released["notice"]))
    return "\n\n".join(parts)


#: Issued by the runner process, which needs no shell -- so they say nothing
#: about whether the layer's own tooling works. Everything else does.
RUNNER_OPERATIONS = frozenset({"describe", "await", "turn_end"})


class LayerAction:
    """Gate operations of an upper layer: the Agent's ``rsiplat layer ...`` and its runner.

    An adapter and nothing more: every decision -- commit, pass, revert, the
    activation hand-over and the turn counting -- is the algorithm object's, and
    is delegated to the coordinator it bound. What this class implements itself
    is the read-only views of the runs below and the ssh grants into them, which
    are child-run and lease concerns.
    """

    OPERATIONS = ("describe", "status", "history", "trajectory", "trace", "files", "read", "commit",
                  "commit_loop", "pass",
                  "revert", "ssh_grant", "ssh_revoke", "await", "turn_end")

    def __init__(self, coordinator):
        self.coordinator = coordinator

    def check_round_start(self, op: str) -> None:
        return None

    def describe(self):
        c = self.coordinator
        return {"role": "layer", "index": c.index, "lower": f"L{c.index - 1}", "operations": list(self.OPERATIONS),
                "lower_cycle": c.lower_cycle, "lower_ssh": c.lower_ssh, "propagate_up": c.propagate_up,
                "max_turns_per_activation": c.max_turns}

    def close(self):
        self.coordinator.close()

    def call(self, op: str, payload: Mapping) -> Any:
        c = self.coordinator
        if op == "describe":
            return self.describe()
        if op not in self.OPERATIONS:
            raise LayerError("unknown layer operation", "invalid")
        if op not in RUNNER_OPERATIONS:
            # One funnel for every ``layer.*`` call, so the count cannot drift
            # from the operations that exist: see
            # LayerCoordinator.note_agent_operation.
            c.note_agent_operation(op)
        if op == "await":
            return c.await_activation(float(payload.get("timeout") or 30))
        if op == "turn_end":
            return c.turn_end(answered=bool(payload.get("answered", True)),
                              error_kind=payload.get("error_kind"),
                              error=payload.get("error"))
        if op == "history":
            return c.history()
        if op == "status":
            return self._status()
        if op == "commit":
            return c.commit(str(payload.get("message") or ""))
        if op == "commit_loop":
            return c.commit_loop(str(payload.get("message") or ""), payload.get("loop") or {})
        if op == "pass":
            return c.pass_(str(payload.get("message") or ""))
        if op == "revert":
            return c.revert(str(payload.get("version") or ""), str(payload.get("message") or ""))
        if op in {"ssh_grant", "ssh_revoke"}:
            return self._ssh(op, payload)
        return getattr(self, "_" + op)(dict(payload))

    def _status(self):
        c = self.coordinator
        child = c.service.get(c.lower_id)
        view = {"index": c.index, "lower": c.service.public(child), "handled_round": c.handled_round,
                "lower_version": (c.versions.current() or {}).get("version"), "finished": c.finished}
        act = c.open_activation()
        view["open_activation"] = {k: v for k, v in act.items() if k != "brief"} if act else None
        if child.state == "running":
            try:
                view["live"] = c.service.control(child.id).call("status")
            except ChildRunError as error:
                view["live"] = {"unavailable": error.code}
        return view

    # -- views of lower layers (read-only)
    def _run_dir(self, payload) -> tuple[Path, Any]:
        c = self.coordinator
        child = c.service.get(c.lower_id)
        depth = payload.get("layer")
        target = c.index - 1 if depth in (None, "") else int(depth)
        if not 0 <= target < c.index:
            raise LayerError(f"layers below you are L0..L{c.index - 1}", "invalid")
        run = child.run_dir
        for _ in range(c.index - 1 - target):
            lower = [path for path in sorted((run / "children").glob("*/run")) if path.is_dir()]
            if len(lower) != 1:
                raise LayerError("that layer has not started yet", "not_ready")
            run = lower[0]
        return run, child if target == c.index - 1 else None

    def _trajectory(self, payload):
        run, _ = self._run_dir(payload)
        after, limit = int(payload.get("after", 0)), min(int(payload.get("limit", 100)), 500)
        path = run / "monitor_trajectory.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
        events = []
        for line in lines[after:after + limit]:
            try:
                events.append(json.loads(scrub(line)))
            except json.JSONDecodeError:
                continue
        return {"events": events, "next": after + len(lines[after:after + limit]), "total": len(lines)}

    def _trace(self, payload):
        import base64
        from rsiplat.child_runs import project_trace_line, retained_trace, _READ_LIMIT
        c = self.coordinator
        run, child = self._run_dir(payload)
        offset = int(payload.get("offset", 0))
        limit = min(int(payload.get("limit", _READ_LIMIT)), 1 << 20)
        if child is not None and child.state == "running":
            observed = c.service.control(child.id).call("trace", offset=offset, limit=limit)
            data, size, source = base64.b64decode(observed["data"]), observed["size"], "live"
        else:
            whole = retained_trace(run)
            if whole is None:
                return {"source": "none", "events": [], "next_offset": offset, "size": -1,
                        "hint": "a live trace is served for your direct lower layer only"}
            data, size, source = whole[offset:offset + limit], len(whole), "retained"
        cut = data[:data.rfind(b"\n") + 1]
        complete = scrub(cut.decode("utf-8", "replace"))
        result = {"source": source, "size": size, "next_offset": offset + len(cut)}
        if payload.get("raw"):
            result["text"] = complete
        else:
            max_chars = min(int(payload.get("max_chars", 2000)), 20000)
            result["events"] = [event for line in complete.splitlines()
                                if (event := project_trace_line(line, max_chars)) is not None]
        return result

    def _path(self, payload) -> Path:
        run, _ = self._run_dir(payload)
        mount = run / "rsi_mount.json"
        if not mount.is_file():
            raise LayerError("that layer's workspace is not bound yet", "not_ready")
        root = Path(json.loads(mount.read_text(encoding="utf-8"))["agent_root"]).resolve()
        relative = str(payload.get("path") or ".")
        if PurePosixPath(relative).is_absolute() or ".." in PurePosixPath(relative).parts:
            raise LayerError("paths are relative to that layer's workspace", "invalid")
        cursor = root
        for part in PurePosixPath(relative).parts:
            cursor = cursor / part
            if cursor.is_symlink():
                raise LayerError("path crosses a link", "policy")
        if not cursor.resolve().is_relative_to(root):
            raise LayerError("path leaves that workspace", "policy")
        return cursor

    def _files(self, payload):
        path = self._path(payload)
        if not path.is_dir():
            raise LayerError("not a directory in that workspace", "invalid")
        entries = []
        try:
            items = sorted(path.iterdir())[:1000]
        except PermissionError:
            raise LayerError("directory is not readable", "policy") from None
        for item in items:
            try:
                info = item.lstat()
            except OSError:
                continue
            entries.append({"name": item.name, "size": info.st_size,
                            "type": "link" if item.is_symlink() else "dir" if item.is_dir() else "file"})
        return {"path": str(payload.get("path") or "."), "entries": entries}

    def _read(self, payload):
        from rsiplat.child_runs import _READ_LIMIT
        path = self._path(payload)
        if path.is_symlink() or not path.is_file():
            raise LayerError("not a file in that workspace", "invalid")
        offset, limit = int(payload.get("offset", 0)), min(int(payload.get("limit", 65536)), _READ_LIMIT)
        try:
            with path.open("rb") as stream:
                stream.seek(offset)
                data = stream.read(limit)
        except PermissionError:
            raise LayerError("file is not readable", "policy") from None
        return {"path": payload.get("path"), "offset": offset, "size": path.stat().st_size,
                "text": scrub(data.decode("utf-8", "replace"))}

    # -- ssh into the direct lower layer's units
    def _lower_control(self):
        c = self.coordinator
        if not c.lower_ssh:
            raise LayerError("this stack does not open the lower layer to ssh", "policy")
        return c.service.control(c.lower_id)

    def _ssh(self, op, payload):
        from rsiplat.child_runs import _note_kind
        c = self.coordinator
        if op == "ssh_grant":
            grant = self._lower_control().call("ssh_grant", lease=str(payload.get("lease") or ""),
                                               public_key=str(payload.get("public_key") or ""))
            c.host.ledger.record(_note_kind(), ref="layer:" + str(c.lower_id), charged=False, note="layer_ssh_grant",
                                 data={"lease": payload.get("lease"), "grant_id": grant.get("grant_id"),
                                       "key_sha256": grant.get("key_sha256")})
            return grant
        self._lower_control().call("ssh_revoke", lease=str(payload.get("lease") or ""),
                                   grant_id=str(payload.get("grant_id") or ""))
        c.host.ledger.record(_note_kind(), ref="layer:" + str(c.lower_id), charged=False, note="layer_ssh_revoke",
                             data={"lease": payload.get("lease"), "grant_id": payload.get("grant_id")})
        return {"revoked": True}

    def open_ssh_tunnel(self, payload):
        return self._lower_control().tunnel(str(payload.get("lease") or ""), str(payload.get("grant_id") or ""))


__all__ = [
    "AgentProfile",
    "BaseLayerAction",
    "LAYER_SCHEMA",
    "LayerAction",
    "LayerError",
    "LayerLink",
    "NOTICE_HARNESS_CHARS",
    "ROUND_START_OPS",
    "base_notice",
    "harness_files",
    "round_scores",
]
