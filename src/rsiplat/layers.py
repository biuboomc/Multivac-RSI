"""Layered RSI: a stack of Agents on one trajectory of the base task.

A stack has exactly one Agent per layer. L0 is the base task run (for example
GPQA): its Agent works in rounds, and a round is one evaluation of a candidate
it submitted. That evaluation is the only one in the stack. Each layer above
(L1, L2, ...) is a run whose Agent improves the harness (``AGENTS.md`` and
``skills/*.md``) of the layer directly below it.

Each layer run starts its lower layer as its one child run
(``rsiplat.child_runs``). When L0 finishes a round, its runner holds L0 at the
end of the turn and the boundary travels up the stack. The layers then act top
down: each active layer reviews what happened since its last change and edits
the harness of its lower layer, or passes, and releases it. L0 continues with
whatever L1 decided; a layer that is not active at a boundary passes at once.
When and how often each layer is active is configured per layer
(``activation``: the built-in ``schedule`` and ``stalled`` policies or a
registered plugin).

Every harness a layer gives its lower layer is a version (``v000`` is the
initial one), so a layer can revert. With ``propagate_up`` a change that a
layer Lk makes to the layer harness of L(k-1) also becomes the harness of Lk
and of every layer above it: all layers from L1 up run the same kind of
harness. The base task harness of L0 is never propagated.
"""
from __future__ import annotations

import difflib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import threading
import time
from typing import Any, Callable, Mapping

from rsiplat.improvement_object import (Decision, DecisionOutcome, ImprovementObjectError,
                                        VersionLedger)

from rsiplat.child_runs import ChildRunError, scrub

LAYER_SCHEMA = "rsiplat.layer.v1"
ACTIVATION_GROUP = "rsiplat.layer_activations"
#: Operations that start the base task's next round; refused while a finished
#: round waits for the layers above.
ROUND_START_OPS = frozenset({"eval.submit_attempt", "train.submit", "train.evaluate"})
_NOTICE_HARNESS_CHARS = 16000
_POLL_CAP_S = 50.0


class LayerError(ChildRunError):
    """A safe public error for layer operations."""

    def __init__(self, message: str, code: str = "layer"):
        super().__init__(message, code)


def _now() -> float:
    return time.time()


def _atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Unique per writer: the coordinator thread and the Agent's decisions both write history.
    temporary = path.with_suffix(f"{path.suffix}.{os.getpid()}-{threading.get_ident()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


# ------------------------------------------------------------ activation
class ScheduleActivation:
    """Active at round ``first_round`` and every ``every`` rounds after it."""

    def __init__(self, *, first_round: int = 1, every: int = 1, max_activations: int | None = None):
        for name, value in (("first_round", first_round), ("every", every)):
            if type(value) is not int or value < 1:
                raise ValueError("schedule " + name + " must be a positive integer")
        if max_activations is not None and (type(max_activations) is not int or max_activations < 1):
            raise ValueError("schedule max_activations must be a positive integer or null")
        self.first_round, self.every, self.max_activations = first_round, every, max_activations

    def active(self, view: Mapping[str, Any]) -> bool:
        round_ = int(view["round"])
        if round_ < self.first_round or (round_ - self.first_round) % self.every:
            return False
        return self.max_activations is None or len(view.get("activations", ())) < self.max_activations


class StalledActivation:
    """Active when the best base score has not improved for ``patience`` rounds.

    ``min_gap`` rounds must pass since this layer's last activation, so its last
    change is seen for at least that long before it acts again.
    """

    def __init__(self, *, patience: int = 2, first_round: int = 1, min_gap: int = 1):
        for name, value in (("patience", patience), ("first_round", first_round), ("min_gap", min_gap)):
            if type(value) is not int or value < 1:
                raise ValueError("stalled " + name + " must be a positive integer")
        self.patience, self.first_round, self.min_gap = patience, first_round, min_gap

    def active(self, view: Mapping[str, Any]) -> bool:
        round_ = int(view["round"])
        last = view.get("last_activation_round")
        if round_ < self.first_round or (last is not None and round_ - last < self.min_gap):
            return False
        scores = [row.get("score") for row in view.get("rounds", ())]
        scores = [float(value) for value in scores if isinstance(value, (int, float)) and not isinstance(value, bool)]
        if len(scores) <= self.patience:
            return False
        return max(scores[-self.patience:]) <= max(scores[:-self.patience])


BUILTIN_ACTIVATIONS = {"schedule": ScheduleActivation, "stalled": StalledActivation}


def load_activation(spec: Mapping | None):
    """``{"plugin": name, "options": {...}}``: a built-in policy or a registered one."""
    spec = dict(spec or {"plugin": "schedule"})
    if set(spec) - {"plugin", "options"} or not isinstance(spec.get("plugin"), str):
        raise ValueError("activation selects a plugin and its options")
    options = dict(spec.get("options") or {})
    factory = BUILTIN_ACTIVATIONS.get(spec["plugin"])
    if factory is None:
        from rsiplat.plugin_reference import resolve
        entry, = resolve(ACTIVATION_GROUP, (spec["plugin"],),
                         missing="layer activation plugin is not registered")
        factory = entry.load()
    policy = factory(**options)
    if not callable(getattr(policy, "active", None)):
        raise TypeError("a layer activation policy provides active(view)")
    return policy


# ----------------------------------------------------------- harness files
def harness_files(path) -> list[str]:
    from rsiplat.self_iteration import validate_harness
    return validate_harness(path)


def _read_harness(path: Path) -> dict[str, str]:
    return {name: (Path(path) / name).read_text(encoding="utf-8") for name in harness_files(path)}


def harness_diff(old: Path | None, new: Path, *, limit: int = 20000) -> str:
    before = _read_harness(old) if old is not None else {}
    after = _read_harness(new)
    lines: list[str] = []
    for name in sorted(set(before) | set(after)):
        lines += difflib.unified_diff(before.get(name, "").splitlines(), after.get(name, "").splitlines(),
                                      "a/" + name, "b/" + name, lineterm="")
    text = "\n".join(lines)
    return text if len(text) <= limit else text[:limit] + f"\n... [{len(text) - limit} more chars]"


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


class HarnessVersions:
    """Append-only versions of the harness this layer gives its lower layer."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.log = self.root / "versions.jsonl"
        self._lock = threading.Lock()

    def records(self) -> list[dict]:
        if not self.log.is_file():
            return []
        return [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines() if line.strip()]

    def path(self, version: str) -> Path:
        if not isinstance(version, str) or not version.startswith("v") or not version[1:].isdigit():
            raise LayerError("a version is named like v003", "invalid")
        path = self.root / version
        if not path.is_dir():
            raise LayerError("unknown harness version: " + version, "invalid")
        return path

    def current(self) -> dict | None:
        records = self.records()
        return records[-1] if records else None

    def add(self, source: Path, *, round_: int, kind: str, note: str, author: str, reverts: str | None = None,
            apply: Callable[[Path, str], Any] | None = None) -> dict:
        """Record a version; ``apply(path, version)`` must succeed before it is logged."""
        from rsiplat.artifacts import path_identity
        harness_files(source)
        with self._lock:
            records = self.records()
            version = f"v{len(records):03d}"
            target = self.root / version
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                # A version whose application failed earlier keeps its files aside.
                target.rename(target.with_name(f"{version}.unapplied-{int(_now())}"))
            shutil.copytree(source, target, ignore=shutil.ignore_patterns(".*"))
            files = harness_files(target)
            if apply is not None:
                apply(target, version)
            record = {"schema_version": LAYER_SCHEMA, "version": version, "round": round_, "kind": kind,
                      "note": scrub(str(note))[:4000], "author": author, "files": files,
                      "sha256": path_identity(target)["sha256"], "parent": records[-1]["version"] if records else None,
                      "at": _now()}
            if reverts is not None:
                record["reverts"] = reverts
            with self.log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record


# ------------------------------------------------------------ base scores
def round_scores(run_dir: Path) -> list[dict]:
    """The base task's completed rounds: each evaluated submission and its score."""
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

    def __init__(self, host, profile: AgentProfile, *, index: int | None = None):
        self.host, self.profile = host, profile
        self.index = index
        self.boundary: dict | None = None
        self.released_round = 0
        self.rounds_source: Callable[[], list] = lambda: round_scores(host.run_dir)
        self.propagations: list[dict] = []
        self.finished: dict | None = None
        self._pending_harness: dict | None = None
        self._cond = threading.Condition()

    # -- status for the layer above
    def status(self) -> dict:
        with self._cond:
            return {"schema_version": LAYER_SCHEMA, "index": self.index,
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
            harness = self._pending_harness
            self._pending_harness = None
            self.boundary = {**self.boundary, "state": "released", "released_at": _now(),
                             "notice": scrub(str(notice or ""))[:20000], "harness": harness}
            self.released_round = round_
            self._cond.notify_all()
        self.host.trajectory_journal().append("layer_boundary_released", round=round_,
                                              harness_version=(harness or {}).get("version"))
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
                  "agents_md": (source / "AGENTS.md").read_text(encoding="utf-8")[:_NOTICE_HARNESS_CHARS]}
        with self._cond:
            self._pending_harness = record
        self.host.trajectory_journal().append("layer_harness_installed", version=version, files=files,
                                              source="layer_above")
        return {"installed": version, "files": files}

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


# ------------------------------------------------------------- upper side
class LayerCoordinator:
    """Host side of one upper layer Lk: its lower layer, boundaries and activations.

    It starts the lower layer run once, follows its boundaries, waits for the
    layer above (when there is one) to release each boundary first, opens an
    activation of this layer's Agent when the activation policy says so, applies
    the outcome to the lower layer and releases it.
    """

    def __init__(self, host, *, index: int, service, lower_harness: Path, lower_is_layer: bool, workspace: Path,
                 profile: AgentProfile, link: LayerLink | None, policy, propagate_up: bool = True,
                 lower_ssh: bool = True, max_turns: int = 40, activation_timeout_s: float = 21600.0,
                 final_review: bool = True, poll_s: float = 10.0):
        self.host, self.index, self.service = host, index, service
        self.lower_harness, self.lower_is_layer = Path(lower_harness), lower_is_layer
        self.workspace, self.profile, self.link, self.policy = Path(workspace), profile, link, policy
        self.propagate_up, self.lower_ssh = propagate_up, lower_ssh
        self.max_turns, self.activation_timeout_s = max_turns, activation_timeout_s
        self.final_review, self.poll_s = final_review, poll_s
        self.root = host.run_dir / "control/layer"
        self.versions = HarnessVersions(self.root / "versions")
        # A decision is a first-class improvement object, so it is recorded in
        # the version ledger and not in a side file of its own. One read of
        # ``objects/decisions.jsonl`` answers whether a decision was actually
        # made; ``activations.jsonl`` could not, because a stall and a
        # deliberate pass were identical in it.
        self.ledger = VersionLedger(self.root / "objects")
        self.activations: list[dict] = []
        self.current: dict | None = None
        self.rounds: list[dict] = []
        self.handled_round = 0
        self.lower_id: str | None = None
        self.lower_result: dict | None = None
        self.finished = False
        self.own_updates: list[dict] = []
        self._seen_propagations: set[str] = set()
        self._delivered: set[str] = set()
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        if link is not None:
            link.index = index
            link.rounds_source = lambda: list(self.rounds)

    # ---- lifecycle
    def start(self) -> "LayerCoordinator":
        initial = self.versions.add(self.lower_harness, round_=0, kind="initial", note="initial harness of L"
                                    + str(self.index - 1), author="config")
        self._mirror(initial)
        self.lower_id = self.service.start(purpose="layer", harness=self.versions.path(initial["version"]))
        self.host.trajectory_journal().append("layer_started", index=self.index, lower=self.lower_id,
                                              lower_version=initial["version"])
        self._write_history()
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"layer-L{self.index}")
        self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        self.service.close()

    def _run(self) -> None:
        while not self._stop.wait(self.poll_s):
            try:
                child = self.service.get(self.lower_id)
                if child.state != "running":
                    self._lower_finished(child.record())
                    return
                try:
                    status = self.service.control(self.lower_id).call("status").get("layer") or {}
                except ChildRunError:
                    continue
                self._observe(status)
                boundary = status.get("boundary") or {}
                if boundary.get("state") == "held" and int(boundary.get("round") or 0) > self.handled_round:
                    self._boundary(int(boundary["round"]))
            except Exception as error:  # noqa: BLE001 - keep following the lower layer
                self.host.trajectory_journal().append("layer_coordinator_error", index=self.index,
                                                      error_type=type(error).__name__)

    def _observe(self, status: Mapping) -> None:
        rounds = status.get("rounds")
        if isinstance(rounds, list):
            self.rounds = rounds
        if not (self.propagate_up and self.lower_is_layer):
            return
        for item in status.get("propagations") or ():
            key = f"{item.get('origin')}:{item.get('version')}"
            if key in self._seen_propagations:
                continue
            self._seen_propagations.add(key)
            path = Path(item["path"])
            # The lower layer already runs this harness: it is the lower harness this layer edits and reverts next.
            record = self.versions.add(path, round_=self.handled_round, kind="propagated",
                                       note=item.get("note", ""), author=f"L{item.get('origin')}")
            self._mirror(record)
            self._propagate(path, item["version"], item.get("note", ""), origin=item.get("origin"))

    def _propagate(self, path: Path, version: str, note: str, *, origin) -> None:
        """A layer harness change from below also becomes this layer's harness and moves up."""
        files = self.profile.install(path, f"{origin}:{version}")
        self.own_updates.append({"source": f"propagated from L{origin}'s change to L{int(origin) - 1}",
                                 "version": f"L{origin}:{version}", "note": scrub(str(note))[:4000], "files": files,
                                 "agents_md": (path / "AGENTS.md").read_text(encoding="utf-8")[:_NOTICE_HARNESS_CHARS]})
        self.host.trajectory_journal().append("layer_harness_installed", version=version, origin=origin,
                                              files=files, source="propagation")
        if self.link is not None:
            self.link.propagations.append({"origin": origin, "version": version, "path": str(path),
                                           "note": scrub(str(note))[:4000]})

    # ---- boundaries
    def _boundary(self, round_: int) -> None:
        if self.link is not None:
            self.link.open_boundary(round_)
            while True:
                released = self.link.wait_release(round_, 30.0)
                if released is not None:
                    break
                if self._stop.is_set() or self.service.get(self.lower_id).state != "running":
                    return
            if released.get("harness"):
                harness = released["harness"]
                self.own_updates.append({"source": f"L{self.index + 1} (the layer above you)", **harness})
            if released.get("notice"):
                self.own_updates.append({"source": f"L{self.index + 1} notice", "note": released["notice"]})
        from rsiplat.loop_structure import Position, Step, widen_boundary_view
        # The round boundary *is* the experiment-to-observe connection, so the
        # view handed over here carries the step that names it. Widening is
        # additive: schedule and stalled read round / rounds /
        # last_activation_round and are untouched.
        view = widen_boundary_view(
            {"layer": self.index, "round": round_, "rounds": list(self.rounds),
             "activations": [a["round"] for a in self.activations if a["kind"] == "round"],
             "last_activation_round": next((a["round"] for a in reversed(self.activations)
                                            if a["kind"] == "round"), None)},
            cost=self._cost(),
            last_verdict=next((a.get("decision") for a in reversed(self.activations)
                               if a.get("decision") is not None), None),
            step=Step(round=round_, position=Position.EXPERIMENT_TO_OBSERVE,
                      path=f"L{self.index}").id)
        try:
            active = bool(self.policy.active(view))
        except Exception as error:  # noqa: BLE001 - a broken policy must not stall the stack
            self.host.trajectory_journal().append("layer_activation_policy_error", index=self.index,
                                                  error_type=type(error).__name__)
            active = False
        if active:
            self._activate(round_, "round")
        else:
            self.host.trajectory_journal().append("layer_inactive", index=self.index, round=round_)
        self.service.control(self.lower_id).call("layer_release", round=round_, notice=None)
        self.handled_round = round_
        self._write_history()

    def _cost(self) -> dict:
        """What the run has left. Absent rather than fatal when unreadable: a
        boundary must not stall because accounting hiccuped."""
        try:
            left = self.host.budget.remaining()
        except Exception:  # noqa: BLE001 - the boundary outranks the cost reading
            return {}
        out = {}
        for name in ("wall_s", "gpu_s", "llm_tokens", "leases"):
            value = getattr(left, name, None)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                out[name] = value
        return out

    def _activate(self, round_: int, kind: str) -> dict:
        number = len(self.activations) + 1
        work = PurePosixPath("layer") / f"a{number:03d}" / "lower_harness"
        current = self.versions.current()
        if kind == "round":
            target = self.workspace / work
            target.parent.mkdir(parents=True, exist_ok=True)
            target.parent.chmod(0o777)
            shutil.copytree(self.versions.path(current["version"]), target)
            for path in [target, *target.rglob("*")]:
                path.chmod(0o777 if path.is_dir() else 0o666)
        act = {"id": f"a{number:03d}", "round": round_, "kind": kind, "state": "open", "opened_at": _now(),
               "turns": 0, "answered_turns": 0, "decision": None, "lower_version": current["version"],
               "workdir": str(work) if kind == "round" else None}
        updates, self.own_updates = self.own_updates, []
        act["brief"] = self._brief(act, updates)
        act["harness_updates"] = [update.get("version") for update in updates if update.get("version")]
        with self._cond:  # reentrant: history is on disk before the Agent can see the activation
            self.current = act
            self._write_history()
            self._cond.notify_all()
        self.host.trajectory_journal().append("layer_activation_opened", index=self.index, activation=act["id"],
                                              round=round_, kind=kind)
        deadline = time.monotonic() + self.activation_timeout_s
        with self._cond:
            while act["state"] == "open" and not self._stop.is_set():
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                self._cond.wait(min(left, 30.0))
        if act["state"] == "open":
            self._close(act, self._no_decision(act, "activation timed out without a decision"))
        return act

    @staticmethod
    def _no_decision(act: Mapping[str, Any], note: str) -> dict:
        """The record for an activation the Host closed because nothing was decided.

        In ``epfl6-layered-20261102b`` the layer worker image had no ``claude``
        binary, so every one of its 40 turns per activation returned
        "claude-code engine is not installed"; all three activations closed as
        ``{"kind": "pass", "note": "no decision within 40 turns", "auto":
        true}``, which is byte for byte what a layer that had read the round
        and deliberately declined would write. The run looked like three
        rounds of layering, contained none, and was reported as the mechanism
        working.

        So this is not a ``pass``. It carries
        :class:`~rsiplat.improvement_object.DecisionOutcome.NO_DECISION`, the
        reason there was none and the turn counts behind it, and ``_close``
        records it in the ledger as the absence of a decision -- which nothing
        carrying grounds can be mistaken for.
        """
        return {"kind": "no_decision", "outcome": DecisionOutcome.NO_DECISION.value,
                "note": note, "auto": True,
                "turns": act.get("turns", 0), "answered_turns": act.get("answered_turns", 0)}

    def _decision_record(self, act: Mapping[str, Any], decision: Mapping[str, Any]) -> Decision:
        """The typed record of what this activation did or did not decide.

        A commit or a revert selected a version; a ``pass`` read the round and
        declined; anything the Host closed itself decided nothing. The grounds
        are the note the Agent wrote, and :class:`Decision` cannot be built
        without them, so a stall cannot borrow the shape of a pass.
        """
        kind = str(decision.get("kind") or "")
        considered = tuple(record["version"] for record in self.versions.records())
        selected = decision.get("version")
        if kind == "no_decision":
            outcome, selected, grounds = DecisionOutcome.NO_DECISION, None, ""
        elif kind == "pass":
            outcome, selected, grounds = DecisionOutcome.DECLINED, None, str(decision.get("note") or "")
        else:
            outcome, grounds = DecisionOutcome.SELECTED, str(decision.get("note") or "")
            if selected is not None and str(selected) not in considered:
                considered = considered + (str(selected),)
        return Decision(
            decision_id=f"L{self.index}:{act['id']}", object_id=f"L{self.index}:lower_harness",
            step=f"L{self.index} activation {act['id']} after round {act.get('round')}",
            outcome=outcome, considered=considered, selected=selected, grounds=grounds,
            reason=str(decision.get("note") or "") if outcome is DecisionOutcome.NO_DECISION else "",
            from_versions=(str(act["lower_version"]),) if act.get("lower_version") else (),
            author=f"L{self.index}", at=time.time(),
            detail={"kind": kind, "activation_kind": act.get("kind"),
                    "turns": act.get("turns"), "answered_turns": act.get("answered_turns"),
                    "auto": bool(decision.get("auto", False))})

    def _close(self, act: dict, decision: dict) -> None:
        with self._cond:
            if act["state"] != "open":
                return
            if not decision.get("auto"):
                # The Agent decided inside a turn that has not ended yet, so
                # layer.turn_end never ran for it and never credited it. It
                # plainly answered -- it issued this very gate call -- and
                # leaving it uncredited made a real decision read
                # answered_turns 0, which is the signal for an activation
                # nobody spoke in. Seen live: epfl6-layered-20261102c L1 a001
                # closed turns 1, answered_turns 0 on a grounded pass.
                act["turns"] += 1
                act["answered_turns"] += 1
            try:
                record = self._decision_record(act, decision)
                self.ledger.record_decision(record)
                decision = {**decision, "decision_id": record.decision_id,
                            "outcome": record.outcome.value}
            except (ImprovementObjectError, OSError) as error:
                # A failed ledger write must not wedge the stack, and must not
                # read as a recorded decision either.
                decision = {**decision, "decision_record_error": type(error).__name__}
            act.update(state="closed", decision=decision, closed_at=_now())
            self.activations.append({key: value for key, value in act.items() if key != "brief"})
            self.current = None
            self._cond.notify_all()
        with (self.root / "activations.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(self.activations[-1], ensure_ascii=False) + "\n")
        self.host.trajectory_journal().append("layer_activation_closed", index=self.index, activation=act["id"],
                                              round=act["round"], decision=decision["kind"],
                                              version=decision.get("version"), auto=decision.get("auto", False),
                                              turns=act["turns"], answered_turns=act["answered_turns"],
                                              outcome=decision.get("outcome"),
                                              decision_id=decision.get("decision_id"))
        self._write_history()

    def _lower_finished(self, record: Mapping) -> None:
        self.lower_result = {key: record.get(key) for key in ("state", "returncode", "result", "usage")}
        self.host.trajectory_journal().append("layer_lower_finished", index=self.index, state=record.get("state"),
                                              ok=(record.get("result") or {}).get("ok"))
        status_path = Path(record["run_dir"])
        if not self.lower_is_layer:
            self.rounds = round_scores(status_path)
        # The base run may stop after a round without holding at its boundary: review up to its last round.
        last_round = max(self.handled_round, len(self.rounds))
        # A review needs at least one round to look back on.
        if self.final_review and last_round and not self._stop.is_set():
            self._activate(last_round, "final")
        with self._cond:
            self.finished = True
            self._cond.notify_all()
        self._write_history()

    # ---- the Agent's view
    def _brief(self, act: Mapping, updates: list[dict]) -> str:
        lower = "the base task Agent (L0)" if not self.lower_is_layer else \
            f"L{self.index - 1}, the layer Agent that improves the harness of L{self.index - 2}"
        lines = [f"[layer L{self.index}] " + (
            f"Round {act['round']} of the base task finished and the stack holds before the next round. "
            f"This is your activation {act['id']}." if act["kind"] == "round" else
            "The base task run has finished. This is your final review; no harness change can follow.")]
        lines.append(f"The layer below you is {lower}.")
        lines.append("Base task rounds so far (round, attempt, score as the base Agent saw it):")
        for row in self.rounds:
            lines.append(f"  round {row.get('round')}: {row.get('attempt_id')} score={row.get('score')}")
        if not self.rounds:
            lines.append("  (none recorded)")
        mine = [a for a in self.activations if a.get("decision")]
        if mine:
            lines.append("Your earlier activations:")
            for a in mine[-12:]:
                d = a["decision"]
                lines.append(f"  {a['id']} after round {a['round']}: {d['kind']}"
                             + (f" -> {d['version']}" if d.get("version") else "") + f" ({d.get('note', '')[:300]})")
        current = self.versions.current()
        lines.append(f"L{self.index - 1} currently runs harness {current['version']}; all versions and notes are in "
                     "layer/versions/ and layer/history.json of your workspace.")
        for update in updates:
            if update.get("agents_md"):
                lines.append(f"Your own harness changed ({update['source']}, {update.get('version')}): "
                             f"{update.get('note', '')}\nIts AGENTS.md now reads:\n\n{update['agents_md']}")
            elif update.get("note"):
                lines.append(f"Note from {update['source']}: {update['note']}")
        if act["kind"] == "round":
            lines.append(f"Edit {act['workdir']}/ (AGENTS.md and skills/*.md; it holds {current['version']}) and "
                         "end this activation with `rsiplat layer commit -m \"<what you changed and why>\"`, which "
                         f"applies it to L{self.index - 1} before its next round, or `rsiplat layer pass -m \"<why>\"`."
                         " `rsiplat layer revert vNNN -m \"<why>\"` restores an earlier version.")
        else:
            lines.append("Review the whole run, write layer/RETROSPECTIVE.md in your workspace, then end with "
                         "`rsiplat layer pass -m \"<summary>\"`.")
        lines.append("Observe with `rsiplat layer status|history|trajectory|trace|files|read`"
                     + (" and `rsiplat layer ssh <lease> -- <cmd>`." if self.lower_ssh else "."))
        return "\n".join(lines)

    def _mirror(self, record: Mapping) -> None:
        target = self.workspace / "layer/versions" / record["version"]
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(self.versions.path(record["version"]), target)
        with (self.workspace / "layer/versions/versions.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    def history(self) -> dict:
        with self._cond:
            current = self.current
        return {"schema_version": LAYER_SCHEMA, "index": self.index, "rounds": list(self.rounds),
                "activations": list(self.activations),
                "open_activation": {k: v for k, v in current.items() if k != "brief"} if current else None,
                "versions": self.versions.records(), "handled_round": self.handled_round,
                "finished": self.finished, "lower": self.lower_result}

    def _write_history(self) -> None:
        value = self.history()
        _atomic_json(self.root / "history.json", value)
        try:
            _atomic_json(self.workspace / "layer/history.json", value)
        except OSError:
            pass

    # ---- decisions
    def _open(self, kind: str | None = None) -> dict:
        with self._cond:
            act = self.current
        if act is None or act["state"] != "open":
            raise LayerError("no activation is open; you act only when the stack activates you", "policy")
        if kind is not None and act["kind"] != kind:
            raise LayerError("the base task has finished; this final review cannot change a harness", "policy")
        return act

    def commit(self, note: str, *, source: Path | None = None, kind: str = "commit", reverts: str | None = None) -> dict:
        act = self._open("round")
        if not isinstance(note, str) or not note.strip():
            raise LayerError("commit needs -m with what you changed and why", "invalid")
        source = source or (self.workspace / act["workdir"])
        note = scrub(note)[:4000]

        def apply(path, version):
            self.service.control(self.lower_id).call("layer_apply_harness", path=str(path), version=version, note=note)
        try:
            record = self.versions.add(source, round_=act["round"], kind=kind, note=note,
                                       author=f"L{self.index}", reverts=reverts, apply=apply)
        except (ValueError, OSError) as error:
            raise LayerError("harness rejected: " + scrub(str(error))[:400], "invalid") from None
        path = self.versions.path(record["version"])
        self._mirror(record)
        if self.propagate_up and self.lower_is_layer:
            self._propagate(path, record["version"], record["note"], origin=self.index)
        self._close(act, {"kind": kind, "version": record["version"], "note": record["note"]})
        return {"committed": record["version"], "files": record["files"],
                "diff": harness_diff(self.versions.path(record["parent"]) if record["parent"] else None, path)}

    def revert(self, version: str, note: str) -> dict:
        self._open("round")
        return self.commit(note, source=self.versions.path(version), kind="revert", reverts=version)

    def pass_(self, note: str) -> dict:
        """Decline this activation, having looked. The grounds are not optional.

        Declining is a decision, so it carries grounds like any other --
        :class:`~rsiplat.improvement_object.Decision` refuses one without
        them. ``commit`` has always required its note; ``pass`` did not, which
        left the one decision a layer can make most often as the one with no
        required grounds, and made a pass with nothing to say shaped exactly
        like an activation nobody answered in.
        """
        act = self._open()
        grounds = scrub(str(note or ""))[:4000]
        if not grounds.strip():
            raise LayerError("pass needs -m with why you are not changing anything", "invalid")
        self._close(act, {"kind": "pass", "note": grounds})
        return {"passed": act["id"]}

    # ---- runner
    def await_activation(self, timeout_s: float) -> dict:
        deadline = time.monotonic() + max(0.0, min(timeout_s, _POLL_CAP_S))
        with self._cond:
            while True:
                act = self.current
                if act is not None and act["state"] == "open":
                    # A runner that lost its place in an open activation gets a reminder, not the brief again.
                    prompt = act["brief"] if act["id"] not in self._delivered else (
                        f"[platform notice] Your activation {act['id']} (after round {act['round']}) is still "
                        "open. End it with `rsiplat layer commit -m ...` or `rsiplat layer pass -m ...`.")
                    self._delivered.add(act["id"])
                    return {"state": "activation", "activation": act["id"], "round": act["round"],
                            "kind": act["kind"], "prompt": prompt}
                if self.finished and act is None:
                    return {"state": "finished", "lower": self.lower_result}
                left = deadline - time.monotonic()
                if left <= 0:
                    return {"state": "waiting"}
                self._cond.wait(left)

    def turn_end(self, answered: bool = True) -> dict:
        """End one turn of the open activation; answered is whether it produced a reply.

        A turn that errored before the model ever spoke is counted but not
        credited, so an activation that ran out of turns can say whether the
        layer thought and did not decide, or never got a turn at all. The
        counts land in the ledger as the ``detail`` of its decision record.
        """
        with self._cond:
            act = self.current
        if act is None or act["state"] != "open":
            return {"activation_open": False}
        act["turns"] += 1
        if answered:
            act["answered_turns"] += 1
        if act["turns"] >= self.max_turns:
            self._close(act, self._no_decision(act, f"no decision within {self.max_turns} turns"))
            return {"activation_open": False}
        return {"activation_open": True, "turns": act["turns"]}


class LayerAction:
    """Gate operations of an upper layer: the Agent's ``rsiplat layer ...`` and its runner."""

    OPERATIONS = ("describe", "status", "history", "trajectory", "trace", "files", "read", "commit", "pass",
                  "revert", "ssh_grant", "ssh_revoke", "await", "turn_end")

    def __init__(self, coordinator: LayerCoordinator):
        self.coordinator = coordinator

    def check_round_start(self, op: str) -> None:
        return None

    def describe(self):
        c = self.coordinator
        return {"role": "layer", "index": c.index, "lower": f"L{c.index - 1}", "operations": list(self.OPERATIONS),
                "lower_ssh": c.lower_ssh, "propagate_up": c.propagate_up, "max_turns_per_activation": c.max_turns}

    def close(self):
        self.coordinator.close()

    def call(self, op: str, payload: Mapping) -> Any:
        c = self.coordinator
        if op == "describe":
            return self.describe()
        if op not in self.OPERATIONS:
            raise LayerError("unknown layer operation", "invalid")
        if op == "await":
            return c.await_activation(float(payload.get("timeout") or 30))
        if op == "turn_end":
            return c.turn_end(answered=bool(payload.get("answered", True)))
        if op == "history":
            return c.history()
        if op == "status":
            return self._status()
        if op == "commit":
            return c.commit(str(payload.get("message") or ""))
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
        with c._cond:  # noqa: SLF001
            act = c.current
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
