"""Child runs: a layer run starts and observes the run of the layer below it.

In a layer stack (``rsiplat.layer_link``) every upper layer run has exactly one
child: the run of the layer below, a complete configured run with its own
controller process, Host, budget and Monitor files in
``<parent run_dir>/children/<child_id>/run``. The child's control socket serves
the parent its status (including the layer boundary), its Agent's live event
log, the boundary release and harness installation, and ssh to the child's
units when the stack allows it.

The parent charges the finished child's ledger usage to its own budget. A child
controller stops when its parent controller is gone; the parent stops its child
when it stops.
"""
from __future__ import annotations

import ast
import base64
from dataclasses import dataclass, field
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
from typing import Any, Mapping
import uuid

CHILD_SCHEMA = "rsiplat.child_run.v1"
CHILDREN_DIR = "children"
PURPOSES = ("layer",)
TRACE_FILE = ".rsi/harness_trajectory.jsonl"
#: Child unit roles a parent may ssh into; evaluator units are never reachable.
SSH_ROLES = frozenset({"agent", "worker", "train", "infer"})
_ID = re.compile(r"[a-z][a-z0-9-]{2,40}")
_SECRET = re.compile(r"(sk-[A-Za-z0-9_-]{8,}|Bearer\s+[A-Za-z0-9._~+/=-]{8,})")
_READ_LIMIT = 262144


#: How far a run's children are followed. A layered run nests one level per
#: layer, and the depth is bounded so a symlink loop or a run written under
#: its own child cannot walk forever.
MAX_CHILD_DEPTH = 8


def child_runs(run_dir, *, max_depth: int = MAX_CHILD_DEPTH) -> list:
    """Every nested child run under ``run_dir``, outermost first.

    A layered run does its work in a child: on this site 67 of 176 runs have
    one, and the child holds the trajectory -- 629 rows against a parent whose
    own journal is mostly ``layer.await``. So a console that lists only the
    top level shows a reader the waiting and not the work.

    Symlinked children are skipped rather than followed: a run directory is a
    site's evidence and a link out of it is not part of this run.
    """
    found: list = []

    def walk(path, depth: int) -> None:
        children = Path(path) / CHILDREN_DIR
        if depth >= max_depth or not children.is_dir() or children.is_symlink():
            return
        for child in sorted(children.glob("*/run")):
            if child.is_symlink() or child.parent.is_symlink() or not child.is_dir():
                continue
            found.append(child)
            walk(child, depth + 1)

    walk(Path(run_dir), 0)
    return found


def child_run_id(run_dir, child) -> str:
    """How a console addresses one child of ``run_dir``: its path below it."""
    return Path(child).relative_to(Path(run_dir)).as_posix()


def child_run_path(run_dir, child_id: str):
    """The child ``child_id`` names, or ``None`` if it names anything else.

    The id comes from a request, so it never builds a path by itself: it is
    matched against the children actually found under the run.
    """
    run_dir = Path(run_dir)
    for child in child_runs(run_dir):
        if child_run_id(run_dir, child) == child_id:
            return child
    return None


class ChildRunError(RuntimeError):
    """A safe public error; messages never carry child output or credentials."""

    def __init__(self, message: str, code: str = "child_run"):
        super().__init__(message)
        self.code = code


def scrub(text: str) -> str:
    return _SECRET.sub("[REDACTED]", text)


# ------------------------------------------------------------------ overlays
def merge_overlay(base, overlay):
    """JSON Merge Patch (RFC 7396): objects merge key by key, ``null`` removes a key,
    any other overlay value replaces the base value."""
    if not isinstance(overlay, Mapping):
        return json.loads(json.dumps(overlay))
    merged = {key: json.loads(json.dumps(value)) for key, value in base.items()} if isinstance(base, Mapping) else {}
    for key, value in overlay.items():
        if value is None:
            merged.pop(key, None)
        else:
            merged[key] = merge_overlay(merged.get(key), value)
    return merged


def overlay_list(value, label: str = "overlay") -> list[dict]:
    """Merge patches applied in order: one object, or a list of objects.

    Patches do not compose (a ``null`` inside one only removes a key from the
    config it is applied to), so a list keeps each patch whole. A lower layer's
    ``patch`` given as a list is likewise replaced whole by a parent's patch.
    """
    items = [value] if isinstance(value, Mapping) else value
    if not isinstance(items, (list, tuple)) or not all(isinstance(item, Mapping) for item in items):
        raise ValueError(label + " must be an object or a list of objects")
    return [json.loads(json.dumps(item)) for item in items]


def apply_overlays(raw: Mapping, overlays) -> dict:
    for item in overlay_list(overlays):
        raw = merge_overlay(raw, item)
    return raw


def parse_child_control(raw: Mapping) -> dict:
    """The ``child_control`` section a parent writes into a child's overlay."""
    if not isinstance(raw, Mapping):
        raise ValueError("child_control must be an object")
    allowed = {"child_id", "purpose", "socket", "parent_pid", "ssh"}
    if set(raw) - allowed or {"child_id", "purpose", "socket", "parent_pid"} - set(raw):
        raise ValueError("child_control needs child_id, purpose, socket and parent_pid")
    if not isinstance(raw["child_id"], str) or not _ID.fullmatch(raw["child_id"]):
        raise ValueError("child_control.child_id is not a child id")
    if raw["purpose"] not in PURPOSES:
        raise ValueError("child_control.purpose must be layer")
    path = raw["socket"]
    if not isinstance(path, str) or not Path(path).is_absolute() or len(path) > 100:
        raise ValueError("child_control.socket must be a short absolute path")
    if type(raw["parent_pid"]) is not int or raw["parent_pid"] < 2:
        raise ValueError("child_control.parent_pid must be a process id")
    ssh = raw.get("ssh", False)
    if type(ssh) is not bool:
        raise ValueError("child_control.ssh must be a boolean")
    return {**dict(raw), "ssh": ssh}


# ------------------------------------------------------------ socket framing
def _send(conn: socket.socket, obj: Mapping) -> None:
    conn.sendall((json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))


def _recv_line(conn: socket.socket, limit: int = 1 << 20) -> dict:
    data = bytearray()
    while not data.endswith(b"\n"):
        chunk = conn.recv(1)
        if not chunk:
            break
        data += chunk
        if len(data) > limit:
            raise ChildRunError("control message too large", "invalid")
    try:
        value = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ChildRunError("invalid control message", "invalid") from None
    if not isinstance(value, dict):
        raise ChildRunError("invalid control message", "invalid")
    return value


def _pump(left: socket.socket, right, on_bytes=None) -> None:
    """Relay bytes both ways until either side closes; ``right`` may be an SshTunnel."""
    def upstream():
        try:
            while True:
                data = left.recv(65536)
                if isinstance(right, socket.socket):
                    if data:
                        right.sendall(data)
                    else:
                        right.shutdown(socket.SHUT_WR)
                else:
                    right.send(data)
                if not data:
                    return
        except (OSError, ValueError):
            pass
    thread = threading.Thread(target=upstream, daemon=True, name="child-ssh-up")
    thread.start()
    try:
        while True:
            data = right.recv(65536)
            if not data:
                break
            left.sendall(data)
            if on_bytes is not None:
                on_bytes(len(data))
    except (OSError, ValueError):
        pass
    finally:
        for end in (left, right):
            try:
                end.close()
            except (OSError, ValueError):
                pass
        thread.join(5)


# ------------------------------------------------------------- child side
class ChildControlServer:
    """The child's end of its parent link: observation, boundaries, stop on parent loss, optional ssh.

    Listens on the Unix socket the parent chose (in a 0700 directory). Ops:
    ``status`` (with this run's layer boundary), ``trace`` (the Agent's live
    event log), ``layer_release``, ``layer_apply_harness`` and
    ``layer_apply_loop`` (the parent's decision at a boundary), and with
    ``ssh`` the ``ssh_grant``/``ssh_revoke``/``ssh_tunnel`` ops on this run's
    own units.
    """

    def __init__(self, host, control: Mapping, *, workdir: str, poll_s: float = 15.0):
        self.host, self.control = host, parse_child_control(control)
        self.workdir = workdir
        self.poll_s = poll_s
        self._sock: socket.socket | None = None
        self._stop = threading.Event()

    def start(self) -> "ChildControlServer":
        path = Path(self.control["socket"])
        folder = path.parent
        info = folder.stat()
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("child control socket directory must be private to this user")
        if path.exists():
            raise ValueError("child control socket already exists")
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.bind(str(path))
        os.chmod(path, 0o600)
        self._sock.listen(16)
        self.host.gateway.parent_ssh = self.control["ssh"]
        threading.Thread(target=self._accept, daemon=True, name="child-control").start()
        threading.Thread(target=self._watch_parent, daemon=True, name="child-parent-watch").start()
        self.host.trajectory_journal().append("child_control_started", child_id=self.control["child_id"],
                                              purpose=self.control["purpose"], ssh=self.control["ssh"])
        return self

    def close(self) -> None:
        self._stop.set()
        self.host.gateway.parent_ssh = False
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None
                try:
                    os.unlink(self.control["socket"])
                except OSError:
                    pass

    def _watch_parent(self) -> None:
        while not self._stop.wait(self.poll_s):
            if os.getppid() != self.control["parent_pid"]:
                try:
                    self.host.trajectory_journal().append("child_parent_lost", child_id=self.control["child_id"])
                finally:
                    os.kill(os.getpid(), signal.SIGTERM)
                return

    def _accept(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except (OSError, AttributeError):
                return
            threading.Thread(target=self._serve, args=(conn,), daemon=True, name="child-control-conn").start()

    def _agent_lease(self) -> str:
        ready = self.host.run_dir / "control/agent_lease_ready.json"
        if not ready.is_file():
            raise ChildRunError("the child Agent unit is not ready yet", "not_ready")
        return json.loads(ready.read_text(encoding="utf-8"))["lease_id"]

    def _unit(self, lease: str):
        from rsiplat.compute.lease import LeaseId
        rows = {row["lease_id"]: row for row in self.host.gateway.monitor_snapshot()}
        if lease not in rows:
            raise ChildRunError("unknown child unit", "policy")
        if rows[lease]["role"] not in SSH_ROLES:
            raise ChildRunError("evaluator units are not reachable", "policy")
        return LeaseId(lease)

    def _serve(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(60)
            request = _recv_line(conn)
            op = request.get("op")
            if op == "ssh_tunnel":
                self._tunnel(conn, request)
                return
            _send(conn, {"ok": True, "result": self._handle(op, request)})
        except ChildRunError as error:
            _send(conn, {"ok": False, "error": {"code": error.code, "message": str(error)}})
        except Exception as error:  # noqa: BLE001 - only the type leaves the child
            _send(conn, {"ok": False, "error": {"code": "child_run", "message": type(error).__name__}})
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _handle(self, op, request):
        from rsiplat.compute.lease import Requester
        gateway = self.host.gateway
        if op == "status":
            ready = self.host.run_dir / "control/agent_lease_ready.json"
            agent = json.loads(ready.read_text(encoding="utf-8"))["lease_id"] if ready.is_file() else None
            link = getattr(self.host, "layer_link", None)
            return {"child_id": self.control["child_id"], "purpose": self.control["purpose"],
                    "ssh": self.control["ssh"], "agent_lease": agent,
                    "units": [{key: row[key] for key in ("lease_id", "role", "state")}
                              for row in gateway.monitor_snapshot()],
                    "layer": link.status() if link is not None else None}
        if op in {"layer_release", "layer_apply_harness", "layer_apply_loop"}:
            link = getattr(self.host, "layer_link", None)
            if link is None:
                raise ChildRunError("this run is not a layer of a stack", "not_configured")
            if op == "layer_release":
                notice = request.get("notice")
                return link.release(int(request.get("round") or 0), notice if isinstance(notice, str) else None)
            if op == "layer_apply_loop":
                # The loop travels as the declaration itself, not as a path: a
                # structure is what a configuration writes, and the only thing
                # the parent could hand over as a directory is a copy of it.
                return link.apply_loop(request.get("loop") or {}, str(request.get("version") or ""),
                                       str(request.get("note") or ""))
            return link.apply_harness(str(request.get("path") or ""), str(request.get("version") or ""),
                                      str(request.get("note") or ""))
        if op == "trace":
            offset, limit = int(request.get("offset", 0)), int(request.get("limit", _READ_LIMIT))
            observed = gateway.observe_unit_file(self._agent_lease(), str(PurePosixPath(self.workdir) / TRACE_FILE),
                                                 offset, min(limit, 1 << 20))
            # Bytes, so the parent resumes at exact offsets; it redacts what it shows.
            return {"size": observed["size"], "data": base64.b64encode(observed["data"]).decode("ascii")}
        if op in {"ssh_grant", "ssh_revoke"}:
            if not self.control["ssh"]:
                raise ChildRunError("this child does not accept parent ssh", "policy")
            lease = self._unit(str(request.get("lease") or ""))
            if op == "ssh_grant":
                return gateway.ssh_grant(lease, str(request.get("public_key") or ""), Requester.HOST, parent=True)
            record = gateway.ssh_revoke(lease, str(request.get("grant_id") or ""), Requester.HOST)
            return {"revoked": True, "record": scrub(record[-65536:])}
        raise ChildRunError("unknown child control op", "invalid")

    def _tunnel(self, conn: socket.socket, request) -> None:
        from rsiplat.compute.lease import Requester
        if not self.control["ssh"]:
            raise ChildRunError("this child does not accept parent ssh", "policy")
        lease = self._unit(str(request.get("lease") or ""))
        tunnel = self.host.gateway.open_ssh_tunnel(lease, str(request.get("grant_id") or ""), Requester.HOST)
        _send(conn, {"ok": True, "result": {"mode": "ssh_tunnel"}})
        conn.settimeout(None)
        _pump(conn, tunnel)


class ChildControlClient:
    def __init__(self, path: str | Path, timeout_s: float = 120.0):
        self.path, self.timeout_s = str(path), timeout_s

    def _connect(self) -> socket.socket:
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        conn.settimeout(self.timeout_s)
        try:
            conn.connect(self.path)
        except OSError:
            conn.close()
            raise ChildRunError("child control socket is not available", "not_ready") from None
        return conn

    def call(self, op: str, **fields) -> dict:
        conn = self._connect()
        try:
            _send(conn, {"op": op, **fields})
            reply = _recv_line(conn)
        finally:
            conn.close()
        if not reply.get("ok"):
            error = reply.get("error") or {}
            raise ChildRunError(str(error.get("message") or "child control failed"), str(error.get("code") or "child_run"))
        return reply["result"]

    def tunnel(self, lease: str, grant_id: str) -> socket.socket:
        conn = self._connect()
        _send(conn, {"op": "ssh_tunnel", "lease": lease, "grant_id": grant_id})
        reply = _recv_line(conn)
        if not reply.get("ok"):
            conn.close()
            error = reply.get("error") or {}
            raise ChildRunError(str(error.get("message") or "child tunnel refused"), str(error.get("code") or "child_run"))
        conn.settimeout(None)
        return conn


# ------------------------------------------------------------ parent side
@dataclass(frozen=True)
class ChildLimits:
    max_children: int = 1              # a layer run has one lower layer
    max_concurrent: int = 1
    ssh: bool = True                   # the child's units accept the parent Agent's ssh
    timeout_s: float = 172800.0        # wall limit of one child controller
    stop_grace_s: float = 900.0        # SIGTERM to SIGKILL when stopping a child
    finalize_grace_s: float = 1800.0   # wait for a child already past its Agent session
    # Wall time kept back from a child for the parent's own finalization. A
    # child's wall_s is at most the parent's remaining wall minus this (never
    # more than a quarter of what remains), so a deadline set on the top run
    # -- an outside caller's, say -- bounds every layer under it.
    deadline_reserve_s: float = 1800.0  # rsiplat.spec.FINALIZATION_RESERVE_S

    @classmethod
    def from_mapping(cls, raw: Mapping | None) -> "ChildLimits":
        raw = dict(raw or {})
        unknown = set(raw) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError("unknown child limits: " + ", ".join(sorted(unknown)))
        limits = cls(**raw)
        for name in ("max_children", "max_concurrent"):
            value = getattr(limits, name)
            if type(value) is not int or value < 1:
                raise ValueError("child limit " + name + " must be a positive integer")
        if type(limits.ssh) is not bool:
            raise ValueError("child limit ssh must be a boolean")
        for name in ("timeout_s", "stop_grace_s", "finalize_grace_s", "deadline_reserve_s"):
            value = getattr(limits, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                raise ValueError("child limit " + name + " must be positive")
        return limits


@dataclass
class _Child:
    id: str
    purpose: str
    root: Path
    harness_sha256: str
    socket: str
    started_at: float
    process: subprocess.Popen | None = None
    state: str = "starting"
    returncode: int | None = None
    ended_at: float | None = None
    result: dict = field(default_factory=dict)
    usage: dict = field(default_factory=dict)
    stop_requested: bool = False
    done: threading.Event = field(default_factory=threading.Event)

    @property
    def run_dir(self) -> Path:
        return self.root / "run"

    def record(self) -> dict:
        return {"schema_version": CHILD_SCHEMA, "child_id": self.id, "purpose": self.purpose,
                "state": self.state, "harness_sha256": self.harness_sha256,
                "started_at": self.started_at, "ended_at": self.ended_at, "returncode": self.returncode,
                "pid": self.process.pid if self.process is not None else None,
                "result": self.result, "usage": self.usage, "run_dir": str(self.run_dir)}


def _child_usage(run_dir: Path) -> dict:
    """Charged GPU seconds and tokens in a child's own ledgers (generations included)."""
    gpu_s, tokens = 0.0, 0
    ledgers = [run_dir / "ledger.jsonl", *sorted((run_dir / "generations").glob("gen*/ledger.jsonl"))]
    for ledger in ledgers:
        if not ledger.is_file():
            continue
        for line in ledger.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("charged") and entry.get("kind") in {"lease", "llm", "child_run"}:
                gpu_s += float(entry.get("gpu_s") or 0.0)
                tokens += int(entry.get("tokens") or 0)
    return {"gpu_s": gpu_s, "tokens": tokens}


def child_result(run_dir: Path) -> dict:
    """The child's Monitor result: ``ok``, ``stop`` and ``task_finalization``."""
    path = Path(run_dir) / "control/monitor_result.json"
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    if not isinstance(value, dict):
        return {}
    return {key: value.get(key) for key in ("ok", "stop", "task_finalization", "structure_replacements")
            if key in value or key != "structure_replacements"}


class ChildRunService:
    """Start, watch, stop and account for this run's children.

    ``source`` is the child run config: a path, or an object the launcher bound
    for the site (absolute paths). ``patch`` is the parent config author's fixed
    merge patch, or list of them (for example a shorter stop policy); ``budget`` is carved from this
    run for each child and written into the child's budget overrides.
    """

    def __init__(self, host, *, source, patch=None, budget=None, limits: ChildLimits | None = None,
                 python: str | None = None, poll_s: float = 5.0):
        from rsiplat.run_config import RunConfig
        self.host = host
        self.limits = limits or ChildLimits()
        self.python = python or sys.executable
        self.patches = overlay_list(patch or [], "child patch")
        self.budget = dict(budget or {})
        if isinstance(source, Mapping):
            self.source_raw, self.source_path = json.loads(json.dumps(source)), None
        else:
            self.source_path = Path(source).resolve()
            self.source_raw = json.loads(self.source_path.read_text(encoding="utf-8"))
        if any(key in item for item in self.patches for key in ("run_dir", "child_control")):
            raise ValueError("a child patch cannot set run_dir or child_control")
        self._RunConfig = RunConfig
        self._children: dict[str, _Child] = {}
        self._lock = threading.RLock()
        self._closed = False
        self._poll_s = poll_s
        self._reaper = threading.Thread(target=self._reap, daemon=True, name="child-reaper")
        self._reaper.start()

    # ---- admission
    def _admit(self, purpose: str) -> None:
        children = list(self._children.values())
        if self._closed:
            raise ChildRunError("the run is stopping; no new children", "stopping")
        if len(children) >= self.limits.max_children:
            raise ChildRunError("child run limit reached", "budget")
        if sum(child.state in {"starting", "running"} for child in children) >= self.limits.max_concurrent:
            raise ChildRunError("concurrent child limit reached; wait for a child to finish", "busy")
        remaining = self.host.budget.remaining()
        running = [c for c in children if c.state in {"starting", "running"}]
        need_gpu = float(self.budget.get("gpu_s") or 0.0)
        if remaining.gpu_s - need_gpu * (len(running) + 1) < 0:
            raise ChildRunError("the run's GPU budget cannot carve another child budget", "budget")
        need_tokens = self.budget.get("llm_tokens")
        if remaining.llm_tokens is not None and need_tokens is not None and \
                remaining.llm_tokens - need_tokens * (len(running) + 1) < 0:
            raise ChildRunError("the run's token budget cannot carve another child budget", "budget")
        if remaining.wall_s <= 0:
            raise ChildRunError("the run's wall budget is exhausted", "budget")

    # ---- the parent's deadline reaches the child
    def _own_wall_s(self) -> float | None:
        """The wall budget the child would have without this run's deadline."""
        if "wall_s" in self.budget:
            return float(self.budget["wall_s"])
        raw = apply_overlays(self.source_raw, self.patches)
        options = ((raw.get("task_setup") or {}).get("options") or {}) if isinstance(raw, Mapping) else {}
        override = ((options.get("overrides") or {}).get("budget") or {}).get("wall_s")
        if isinstance(override, (int, float)) and not isinstance(override, bool):
            return float(override)
        package = raw.get("package") if isinstance(raw, Mapping) else None
        if not isinstance(package, str):
            return None
        root = Path(package)
        if not root.is_absolute():
            if self.source_path is None:
                return None
            root = self.source_path.parent / root
        try:
            value = json.loads((root / "task_spec.json").read_text(encoding="utf-8"))["budget"]["wall_s"]
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None

    def _bounded_budget(self) -> dict:
        """This child's budget overrides, with wall_s bounded by the parent's remaining wall.

        ``wall_s = min(own, remaining - reserve)``: written only when the bound
        is the tighter one, so a child that already fits is configured as before.
        """
        budget = dict(self.budget)
        raw = apply_overlays(self.source_raw, self.patches)
        if not ((raw.get("task_setup") or {}).get("plugin") if isinstance(raw, Mapping) else None):
            # Budget overrides live in the task setup; a config without one has
            # nowhere to carry the bound (only bare test configs are like this).
            return budget
        left = float(self.host.budget.remaining().wall_s)
        from rsiplat.spec import finalization_reserve_s
        reserve = finalization_reserve_s(left, self.limits.deadline_reserve_s)
        bound = int(left - reserve)
        if bound <= 0:
            raise ChildRunError("the run's wall budget leaves no time for a child before its own "
                                "finalization", "budget")
        own = self._own_wall_s()
        if own is None or bound < own:
            budget["wall_s"] = bound
        return budget

    # ---- lifecycle
    def start(self, *, purpose: str, harness: Path, name: str | None = None) -> str:
        from rsiplat.artifacts import path_identity
        from rsiplat.self_iteration import validate_harness
        if purpose not in PURPOSES:
            raise ChildRunError("unknown child purpose", "invalid")
        validate_harness(harness)
        with self._lock:
            self._admit(purpose)
            index = len(self._children) + 1
            child_id = f"{name or purpose[0] + format(index, '03d')}-{uuid.uuid4().hex[:6]}"
            if not _ID.fullmatch(child_id):
                raise ChildRunError("invalid child name", "invalid")
            root = self.host.run_dir / CHILDREN_DIR / child_id
            root.mkdir(parents=True)
            frozen = root / "harness"
            shutil.copytree(harness, frozen)
            validate_harness(frozen)
            folder = _socket_folder()
            control = {"child_id": child_id, "purpose": purpose, "socket": str(folder / "control.sock"),
                       "parent_pid": os.getpid(), "ssh": self.limits.ssh}
            platform = {"run_dir": str(root / "run"), "child_control": control,
                        "agent": {"harness_profile": str(frozen), "session_id": "child-" + child_id}}
            budget = self._bounded_budget()
            if budget:
                platform["task_setup"] = {"options": {"overrides": {"budget": budget}}}
            # The config author's patches, then this platform binding.
            overlay = [*self.patches, platform]
            source = self.source_path
            if source is None:
                source = root / "source.json"
                source.write_text(json.dumps(self.source_raw, indent=2) + "\n", encoding="utf-8")
            (root / "overlay.json").write_text(json.dumps(overlay, indent=2) + "\n", encoding="utf-8")
            try:
                self._RunConfig.load(source, overlay=overlay).check()
            except (ValueError, KeyError, TypeError, OSError) as error:
                shutil.rmtree(folder, ignore_errors=True)
                raise ChildRunError("child configuration rejected: " + scrub(str(error))[:500], "invalid") from None
            child = _Child(child_id, purpose, root, path_identity(frozen)["sha256"], control["socket"], time.time())
            env = {key: value for key, value in os.environ.items()
                   if not key.startswith("RSI_AGENT_GATE") and key != "RSIPLAT_SSH_DIR"}
            with (root / "controller.out").open("w") as out, (root / "controller.log").open("w") as err:
                child.process = subprocess.Popen(
                    [self.python, "-m", "rsiplat.run_config", str(source), "--overlay", str(root / "overlay.json")],
                    cwd=root, env=env, stdout=out, stderr=err, stdin=subprocess.DEVNULL, start_new_session=True)
            child.state = "running"
            self._children[child_id] = child
            self._write(child)
        self.host.trajectory_journal().append("child_run_started", child_id=child_id, purpose=purpose,
                                              harness_sha256=child.harness_sha256, pid=child.process.pid,
                                              wall_s=budget.get("wall_s"))
        self.host.ledger.record(_note_kind(), ref="child:" + child_id, charged=False, note="child_run_started",
                                data={"purpose": purpose, "harness_sha256": child.harness_sha256})
        return child_id

    def _write(self, child: _Child) -> None:
        path = child.root / "child.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(child.record(), indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, path)

    def _reap(self) -> None:
        while True:
            time.sleep(self._poll_s)
            with self._lock:
                running = [c for c in self._children.values() if c.state == "running"]
            for child in running:
                code = child.process.poll()
                if code is None and time.time() - child.started_at > self.limits.timeout_s:
                    self.stop(child.id, reason="timeout")
                elif code is not None:
                    self._finish(child, code)
            if self._closed and not running:
                return

    def _finish(self, child: _Child, code: int) -> None:
        with self._lock:
            if child.state != "running":
                return
            child.returncode, child.ended_at = code, time.time()
            child.result = child_result(child.run_dir)
            child.usage = _child_usage(child.run_dir)
            child.state = "stopped" if child.stop_requested else "completed" if code == 0 else "failed"
            self._write(child)
        shutil.rmtree(Path(child.socket).parent, ignore_errors=True)
        try:
            self.host.budget.charge_child("child:" + child.id, gpu_s=child.usage["gpu_s"], tokens=child.usage["tokens"],
                                          wall_s=child.ended_at - child.started_at,
                                          data={"purpose": child.purpose, "returncode": code, "state": child.state})
        finally:
            self.host.trajectory_journal().append("child_run_finished", child_id=child.id, purpose=child.purpose,
                state=child.state, returncode=code, ok=child.result.get("ok"), stop=child.result.get("stop"),
                gpu_s=child.usage["gpu_s"], tokens=child.usage["tokens"])
            child.done.set()

    def wait(self, child_id: str, timeout_s: float | None = None) -> dict:
        child = self.get(child_id)
        if not child.done.wait(timeout_s):
            raise TimeoutError("child run is still running")
        return child.record()

    def stop(self, child_id: str, *, reason: str = "parent") -> None:
        child = self.get(child_id)
        with self._lock:
            if child.state != "running" or child.stop_requested:
                return
            child.stop_requested = True
        self.host.trajectory_journal().append("child_run_stop_requested", child_id=child_id, reason=reason)
        try:
            os.killpg(child.process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return

        def escalate():
            if not child.done.wait(self.limits.stop_grace_s):
                try:
                    os.killpg(child.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        threading.Thread(target=escalate, daemon=True, name="child-stop").start()

    def _past_its_agent_session(self, child: _Child) -> bool:
        """True when only the child's own finalization is left to run.

        ``agent_process/`` is created before the subprocess starts, so its
        presence proves nothing; ``report.json`` inside it is written when the
        session ends. A child there is scoring what it has already produced.
        """
        return (child.run_dir / "agent_process" / "report.json").is_file()

    def close(self) -> None:
        """Stop every running child and wait for them to release their units.

        A child past its Agent session is in its own finalization -- for a task
        run, the held-out evaluation of the candidate it selected. Signalling it
        there discards work already charged for, so such a child is waited for
        first and only what is still working is stopped.
        """
        with self._lock:
            self._closed = True
            running = [c for c in self._children.values() if c.state == "running"]
        finalizing = [c for c in running if self._past_its_agent_session(c)]
        if finalizing:
            deadline = time.time() + self.limits.finalize_grace_s
            for child in finalizing:
                self.host.trajectory_journal().append("child_run_finalization_awaited",
                    child_id=child.id, purpose=child.purpose,
                    grace_s=self.limits.finalize_grace_s)
            for child in finalizing:
                child.done.wait(max(0.0, deadline - time.time()))
            with self._lock:
                running = [c for c in self._children.values() if c.state == "running"]
        for child in running:
            self.stop(child.id, reason="parent_closing")
        deadline = time.time() + self.limits.stop_grace_s + 60
        for child in running:
            if not child.done.wait(max(1.0, deadline - time.time())):
                code = child.process.poll()
                self._finish(child, code if code is not None else -9)

    # ---- views
    def get(self, child_id: str) -> _Child:
        with self._lock:
            child = self._children.get(str(child_id))
        if child is None:
            raise ChildRunError("unknown child of this run", "policy")
        return child

    def list(self) -> list[dict]:
        with self._lock:
            children = list(self._children.values())
        return [self.public(child) for child in children]

    def public(self, child: _Child) -> dict:
        """What the parent Agent sees of its child run."""
        return {"child_id": child.id, "purpose": child.purpose, "state": child.state,
                "harness_sha256": child.harness_sha256, "started_at": child.started_at, "ended_at": child.ended_at,
                "ok": child.result.get("ok"), "stop": child.result.get("stop"), "ssh": self.limits.ssh}

    def control(self, child_id: str) -> ChildControlClient:
        child = self.get(child_id)
        if child.state != "running":
            raise ChildRunError("child run is not running", "not_running")
        return ChildControlClient(child.socket)


_SOCKET_DIR_ENV = "RSIPLAT_SOCKET_DIR"


def _socket_folder() -> Path:
    """A private directory for a child's control socket, short enough for AF_UNIX.

    The rule is :mod:`rsiplat.unix_socket`, which is where it lives now so the
    Host's other sockets are held to the same one; this keeps the name and the
    error type the callers here already expect.
    """
    from rsiplat.unix_socket import private_folder
    return private_folder("rsic-", "control.sock", error=ChildRunError)


def _note_kind():
    from rsiplat.budget import LedgerKind
    return LedgerKind.NOTE


# --------------------------------------------------------- trace projection
def _literal(value):
    if isinstance(value, str):
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            return None
    return value


def _clip(text, limit):
    text = scrub(str(text))
    return text if len(text) <= limit else text[:limit] + f"... [{len(text) - limit} more chars]"


def project_trace_line(line: str, max_chars: int = 2000) -> dict | None:
    """One harness event as a compact record; bookkeeping events are dropped."""
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        return None
    data = _literal(row.get("data")) if row.get("event") == "sdk_event" else None
    if not isinstance(data, dict):
        return {"event": row.get("event")} if row.get("event") in {"run_turn"} else None
    kind, body = data.get("type"), data.get("data") or {}
    out = {"seq": data.get("seq"), "type": kind}
    if kind == "assistant/message":
        parts = (body.get("message") or {}).get("content") or []
        out["reasoning"] = _clip("".join(p.get("text", "") for p in parts if p.get("type") == "reasoning"), max_chars)
        out["text"] = _clip("".join(p.get("text", "") for p in parts if p.get("type") == "text").strip(), max_chars)
        out["tool_calls"] = [{"name": p.get("name"), "arguments": _clip(p.get("arguments", ""), max_chars)}
                             for p in parts if p.get("type") == "tool-call"]
    elif kind == "tool/result":
        parts = (body.get("message") or {}).get("content") or []
        texts = [c.get("text", "") for p in parts for c in (p.get("content") or []) if isinstance(c, dict)]
        out["text"] = _clip("\n".join(texts), max_chars)
    elif kind in {"user/message", "compaction/summary"}:
        parts = body.get("content") or body.get("summary") or []
        out["text"] = _clip("".join(p.get("text", "") for p in parts if isinstance(p, dict)), max_chars)
    elif kind == "turn/end":
        out["reason"] = body.get("reason")
    else:
        return None
    return out


def retained_trace(run_dir: Path) -> bytes | None:
    """The harness event log a finished child retained as native trace evidence."""
    archive = Path(run_dir) / "agent_process/native_trace/session_evidence.tar.gz"
    if not archive.is_file():
        return None
    with tarfile.open(archive, "r:gz") as bundle:
        try:
            member = bundle.getmember("harness_events.jsonl")
        except KeyError:
            return None
        if not member.isfile():
            return None
        return bundle.extractfile(member).read()
