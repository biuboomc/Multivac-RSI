"""Child runs: a configured run that launches and observes runs of the layer below.

A parent run improves what a child run configuration leaves open to it: the
child Agent's harness (``agent.harness_profile``) and the fields the child
config lists in ``parent_mutable``. Each child is a complete configured run with
its own controller process, Host, budget and Monitor files in
``<parent run_dir>/children/<child_id>/run``.

* Scoring children are started by the parent's Host to score a submitted
  candidate. The parent Agent may read their Monitor trajectory, Agent trace and
  workspace, but cannot connect to their units.
* Exploration children are started by the parent Agent (``rsiplat child start``).
  Their units also accept the parent Agent's own ssh key, granted and relayed
  through the child's control socket.

The parent charges each finished child's ledger usage to its own budget and
admits a child only while its declared budget fits. A child controller stops when
its parent controller is gone; the parent stops its children when it stops.
"""
from __future__ import annotations

import ast
import base64
from dataclasses import dataclass, field
import hashlib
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
import tempfile
import threading
import time
from typing import Any, Mapping
import uuid

CHILD_SCHEMA = "rsiplat.child_run.v1"
CHILDREN_DIR = "children"
PURPOSES = ("scoring", "exploration")
TRACE_FILE = ".rsi/harness_trajectory.jsonl"
#: Fields a parent never sets, whatever a child config declares.
PROTECTED_POINTERS = (
    "/schema_version", "/package", "/run_dir", "/compute", "/plugins", "/driver_service", "/training",
    "/inference", "/framework_images", "/artifact_object_store", "/self_iteration", "/parent_mutable",
    "/child_control", "/task_setup/plugin", "/task_setup/options/evaluation", "/task_setup/options/overrides",
    "/task_setup/options/final", "/task_setup/options/references", "/task_setup/options/sources",
    "/agent/driver", "/agent/driver_transport", "/agent/worker", "/agent/harness_profile", "/agent/transport",
    "/agent/evidence", "/agent/timeout_s", "/agent/session_id",
)
#: Child unit roles a parent may ssh into; evaluator units are never reachable.
SSH_ROLES = frozenset({"agent", "worker", "train", "infer"})
_ID = re.compile(r"[a-z][a-z0-9-]{2,40}")
_SECRET = re.compile(r"(sk-[A-Za-z0-9_-]{8,}|Bearer\s+[A-Za-z0-9._~+/=-]{8,})")
_MAX_SETTING_BYTES = 16384
_READ_LIMIT = 262144


class ChildRunError(RuntimeError):
    """A safe public error; messages never carry child output or credentials."""

    def __init__(self, message: str, code: str = "child_run"):
        super().__init__(message)
        self.code = code


def scrub(text: str) -> str:
    return _SECRET.sub("[REDACTED]", text)


# ------------------------------------------------------------------ overlays
def pointer_parts(pointer: str) -> list[str]:
    """RFC 6901 object keys; list indexes and empty keys are not settable."""
    if not isinstance(pointer, str) or not pointer.startswith("/") or pointer == "/":
        raise ValueError("a child setting is a JSON pointer such as /agent/env/NAME")
    parts = [part.replace("~1", "/").replace("~0", "~") for part in pointer[1:].split("/")]
    if any(not part or part.isdigit() for part in parts):
        raise ValueError("child setting pointers name object keys only")
    return parts


def _covers(outer: str, inner: str) -> bool:
    return inner == outer or inner.startswith(outer.rstrip("/") + "/")


def validate_mutable(entries) -> tuple[str, ...]:
    """A child config's ``parent_mutable`` list, rejecting protected fields."""
    if not isinstance(entries, (list, tuple)):
        raise ValueError("parent_mutable must be a list of JSON pointers")
    out = []
    for entry in entries:
        pointer_parts(entry)
        if any(_covers(entry, protected) or _covers(protected, entry) for protected in PROTECTED_POINTERS):
            raise ValueError("parent_mutable cannot open evaluation, budget, compute or identity fields: " + entry)
        out.append(entry)
    if len(set(out)) != len(out):
        raise ValueError("parent_mutable entries must be unique")
    return tuple(out)


def settings_overlay(settings: Mapping[str, Any] | None, mutable) -> dict:
    """Nested overlay for ``{pointer: value}`` settings the child config opened."""
    overlay: dict = {}
    for pointer, value in dict(settings or {}).items():
        parts = pointer_parts(pointer)
        if not any(_covers(entry, pointer) for entry in mutable):
            raise ChildRunError("child setting is not open to the parent: " + pointer, "policy")
        if any(_covers(protected, pointer) for protected in PROTECTED_POINTERS):
            raise ChildRunError("child setting is protected: " + pointer, "policy")
        try:
            encoded = json.dumps(value, allow_nan=False)
        except (TypeError, ValueError):
            raise ChildRunError("child setting values must be JSON", "invalid") from None
        if len(encoded) > _MAX_SETTING_BYTES:
            raise ChildRunError("child setting value is too large", "invalid")
        cursor = overlay
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
            if not isinstance(cursor, dict):
                raise ChildRunError("child settings conflict: " + pointer, "invalid")
        cursor[parts[-1]] = json.loads(encoded)
    return overlay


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
        raise ValueError("child_control.purpose must be scoring or exploration")
    path = raw["socket"]
    if not isinstance(path, str) or not Path(path).is_absolute() or len(path) > 100:
        raise ValueError("child_control.socket must be a short absolute path")
    if type(raw["parent_pid"]) is not int or raw["parent_pid"] < 2:
        raise ValueError("child_control.parent_pid must be a process id")
    ssh = raw.get("ssh", False)
    if type(ssh) is not bool or (ssh and raw["purpose"] != "exploration"):
        raise ValueError("only exploration children accept parent ssh")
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
    """The child's end of its parent link: observation, stop on parent loss, optional ssh.

    Listens on the Unix socket the parent chose (in a 0700 directory). Ops:
    ``status``, ``trace`` (the Agent's live event log), and with ``ssh`` the
    ``ssh_grant``/``ssh_revoke``/``ssh_tunnel`` ops on this run's own units.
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
            return {"child_id": self.control["child_id"], "purpose": self.control["purpose"],
                    "ssh": self.control["ssh"], "agent_lease": agent,
                    "units": [{key: row[key] for key in ("lease_id", "role", "state")}
                              for row in gateway.monitor_snapshot()]}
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
    max_children: int = 8              # all children of this run, scoring and exploration
    max_concurrent: int = 2
    max_exploration: int = 0           # children the parent Agent may start itself
    exploration_ssh: bool = True       # exploration units accept the parent Agent's ssh
    timeout_s: float = 172800.0        # wall limit of one child controller
    stop_grace_s: float = 900.0        # SIGTERM to SIGKILL when stopping a child

    @classmethod
    def from_mapping(cls, raw: Mapping | None) -> "ChildLimits":
        raw = dict(raw or {})
        unknown = set(raw) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError("unknown child limits: " + ", ".join(sorted(unknown)))
        limits = cls(**raw)
        for name in ("max_children", "max_concurrent", "max_exploration"):
            value = getattr(limits, name)
            if type(value) is not int or value < 0 or (name != "max_exploration" and value < 1):
                raise ValueError("child limit " + name + " must be a positive integer")
        if type(limits.exploration_ssh) is not bool:
            raise ValueError("child limit exploration_ssh must be a boolean")
        for name in ("timeout_s", "stop_grace_s"):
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
    settings: dict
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
                "state": self.state, "harness_sha256": self.harness_sha256, "settings": self.settings,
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
    return {key: value.get(key) for key in ("ok", "stop", "task_finalization")} if isinstance(value, dict) else {}


def selected_attempt_value(run_dir: Path) -> float | None:
    """The primary metric the child's Broker recorded for its selected attempt."""
    selected = (child_result(run_dir).get("task_finalization") or {}).get("selected_attempt_id")
    trajectory = Path(run_dir) / "monitor_trajectory.jsonl"
    if not selected or not trajectory.is_file():
        return None
    value = None
    for line in trajectory.read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("event") == "submit" and event.get("attempt_id") == selected and event.get("ok"):
            aggregate = event.get("aggregate")
            if isinstance(aggregate, (int, float)) and not isinstance(aggregate, bool):
                value = float(aggregate)
    return value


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
        self.mutable = validate_mutable(self.source_raw.get("parent_mutable", []))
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
        if purpose == "exploration" and sum(c.purpose == "exploration" for c in children) >= self.limits.max_exploration:
            raise ChildRunError("exploration child limit reached", "budget")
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

    # ---- lifecycle
    def start(self, *, purpose: str, harness: Path, settings: Mapping | None = None) -> str:
        from rsiplat.artifacts import path_identity
        from rsiplat.self_iteration import validate_harness
        if purpose not in PURPOSES:
            raise ChildRunError("unknown child purpose", "invalid")
        settings = dict(settings or {})
        opened = settings_overlay(settings, self.mutable)
        validate_harness(harness)
        with self._lock:
            self._admit(purpose)
            index = len(self._children) + 1
            child_id = f"{purpose[0]}{index:03d}-{uuid.uuid4().hex[:6]}"
            root = self.host.run_dir / CHILDREN_DIR / child_id
            root.mkdir(parents=True)
            frozen = root / "harness"
            shutil.copytree(harness, frozen)
            validate_harness(frozen)
            folder = _socket_folder()
            control = {"child_id": child_id, "purpose": purpose, "socket": str(folder / "control.sock"),
                       "parent_pid": os.getpid(),
                       "ssh": purpose == "exploration" and self.limits.exploration_ssh}
            platform = {"run_dir": str(root / "run"), "child_control": control,
                        "agent": {"harness_profile": str(frozen), "session_id": "child-" + child_id}}
            if self.budget:
                platform["task_setup"] = {"options": {"overrides": {"budget": self.budget}}}
            # The author's patches, then the parent Agent's settings, then this platform binding.
            overlay = [*self.patches, opened, platform]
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
            child = _Child(child_id, purpose, root, path_identity(frozen)["sha256"], settings,
                           control["socket"], time.time())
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
                                              harness_sha256=child.harness_sha256, settings=sorted(settings),
                                              pid=child.process.pid)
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

    def close(self) -> None:
        """Stop every running child and wait for them to release their units."""
        with self._lock:
            self._closed = True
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
        """What the parent Agent sees of a child: no scores of exploration children."""
        view = {"child_id": child.id, "purpose": child.purpose, "state": child.state,
                "harness_sha256": child.harness_sha256, "settings": child.settings,
                "started_at": child.started_at, "ended_at": child.ended_at,
                "ok": child.result.get("ok"), "stop": child.result.get("stop"),
                "ssh": child.purpose == "exploration" and self.limits.exploration_ssh}
        return view

    def control(self, child_id: str) -> ChildControlClient:
        child = self.get(child_id)
        if child.state != "running":
            raise ChildRunError("child run is not running", "not_running")
        return ChildControlClient(child.socket)


def _socket_folder() -> Path:
    """A private directory for a child's control socket, short enough for AF_UNIX."""
    folder = Path(tempfile.mkdtemp(prefix="rsic-"))
    if len(str(folder / "control.sock")) > 100:
        folder.rmdir()
        folder = Path(tempfile.mkdtemp(prefix="rsic-", dir="/tmp"))
    folder.chmod(0o700)
    return folder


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


class ChildAction:
    """Parent Agent operations on its own children (``rsiplat child ...``).

    Views read a child's Agent-visible material only: its Monitor trajectory,
    its Agent's harness event log, and files in its Agent workspace. Evaluator
    state (``heval``, references, private task files) is never served.
    """

    OPERATIONS = ("list", "status", "trajectory", "trace", "files", "read", "start", "stop",
                  "ssh_grant", "ssh_revoke")

    def __init__(self, service: ChildRunService, workspace: Path):
        self.service, self.workspace = service, Path(workspace).resolve()

    def describe(self):
        limits = self.service.limits
        return {"operations": list(self.OPERATIONS), "max_children": limits.max_children,
                "max_concurrent": limits.max_concurrent, "max_exploration": limits.max_exploration,
                "exploration_ssh": limits.exploration_ssh, "parent_mutable": list(self.service.mutable)}

    def close(self):
        self.service.close()

    def call(self, op: str, payload: Mapping) -> Any:
        if op == "describe":
            return self.describe()
        if op not in self.OPERATIONS:
            raise ChildRunError("unknown child operation", "invalid")
        return getattr(self, "_" + op)(dict(payload))

    # -- views
    def _list(self, payload):
        return {"children": self.service.list()}

    def _status(self, payload):
        child = self.service.get(payload.get("child"))
        view = self.service.public(child)
        if child.state == "running":
            try:
                view["live"] = self.service.control(child.id).call("status")
            except ChildRunError as error:
                view["live"] = {"unavailable": error.code}
        return view

    def _trajectory_file(self, child) -> Path:
        run = child.run_dir
        generations = sorted((run / "generations").glob("gen*"), key=lambda p: int(p.name[3:] or 0))
        return (generations[-1] if generations and not (run / "monitor_trajectory.jsonl").is_file()
                else run) / "monitor_trajectory.jsonl"

    def _trajectory(self, payload):
        child = self.service.get(payload.get("child"))
        after, limit = int(payload.get("after", 0)), min(int(payload.get("limit", 100)), 500)
        path = self._trajectory_file(child)
        lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
        events = []
        for line in lines[after:after + limit]:
            try:
                events.append(json.loads(scrub(line)))
            except json.JSONDecodeError:
                continue
        return {"child": child.id, "events": events, "next": after + len(lines[after:after + limit]),
                "total": len(lines)}

    def _trace(self, payload):
        child = self.service.get(payload.get("child"))
        offset = int(payload.get("offset", 0))
        limit = min(int(payload.get("limit", _READ_LIMIT)), 1 << 20)
        raw = bool(payload.get("raw", False))
        if child.state == "running":
            observed = self.service.control(child.id).call("trace", offset=offset, limit=limit)
            data, size, source = base64.b64decode(observed["data"]), observed["size"], "live"
        else:
            whole = retained_trace(child.run_dir)
            if whole is None:
                return {"child": child.id, "source": "none", "events": [], "next_offset": offset, "size": -1}
            data, size, source = whole[offset:offset + limit], len(whole), "retained"
        # Only whole lines; the next call resumes at the first incomplete one.
        cut = data[:data.rfind(b"\n") + 1]
        complete = scrub(cut.decode("utf-8", "replace"))
        result = {"child": child.id, "source": source, "size": size, "next_offset": offset + len(cut)}
        if raw:
            result["text"] = complete
        else:
            max_chars = min(int(payload.get("max_chars", 2000)), 20000)
            result["events"] = [event for line in complete.splitlines()
                                if (event := project_trace_line(line, max_chars)) is not None]
        return result

    def _workspace(self, child) -> Path:
        mount = child.run_dir / "rsi_mount.json"
        if not mount.is_file():
            raise ChildRunError("the child workspace is not bound yet", "not_ready")
        return Path(json.loads(mount.read_text(encoding="utf-8"))["agent_root"]).resolve()

    def _child_path(self, child, relative) -> Path:
        root = self._workspace(child)
        relative = str(relative or ".")
        if PurePosixPath(relative).is_absolute() or ".." in PurePosixPath(relative).parts:
            raise ChildRunError("child paths are relative to its workspace", "invalid")
        path = root / relative
        cursor = root
        for part in PurePosixPath(relative).parts:
            cursor = cursor / part
            if cursor.is_symlink():
                raise ChildRunError("child path crosses a link", "policy")
        if not path.resolve().is_relative_to(root):
            raise ChildRunError("child path leaves its workspace", "policy")
        return path

    def _files(self, payload):
        child = self.service.get(payload.get("child"))
        path = self._child_path(child, payload.get("path"))
        if not path.is_dir():
            raise ChildRunError("not a directory in the child workspace", "invalid")
        entries = []
        try:
            items = sorted(path.iterdir())[:1000]
        except PermissionError:
            raise ChildRunError("directory is not readable", "policy") from None
        for item in items:
            try:
                info = item.lstat()
            except OSError:
                continue
            entries.append({"name": item.name, "type": "link" if item.is_symlink() else "dir" if item.is_dir() else "file",
                            "size": info.st_size})
        return {"child": child.id, "path": str(payload.get("path") or "."), "entries": entries}

    def _read(self, payload):
        child = self.service.get(payload.get("child"))
        path = self._child_path(child, payload.get("path"))
        if path.is_symlink() or not path.is_file():
            raise ChildRunError("not a file in the child workspace", "invalid")
        offset, limit = int(payload.get("offset", 0)), min(int(payload.get("limit", 65536)), _READ_LIMIT)
        try:
            with path.open("rb") as stream:
                stream.seek(offset)
                data = stream.read(limit)
        except PermissionError:
            raise ChildRunError("file is not readable", "policy") from None
        return {"child": child.id, "path": payload.get("path"), "offset": offset, "size": path.stat().st_size,
                "text": scrub(data.decode("utf-8", "replace"))}

    # -- exploration
    def _start(self, payload):
        relative = payload.get("harness")
        if not isinstance(relative, str) or PurePosixPath(relative).is_absolute() or ".." in PurePosixPath(relative).parts:
            raise ChildRunError("start needs a harness directory relative to your workspace", "invalid")
        harness = (self.workspace / relative).resolve()
        if not harness.is_relative_to(self.workspace):
            raise ChildRunError("harness path leaves your workspace", "policy")
        try:
            child_id = self.service.start(purpose="exploration", harness=harness, settings=payload.get("settings"))
        except ValueError as error:
            raise ChildRunError("harness rejected: " + str(error), "invalid") from None
        return self.service.public(self.service.get(child_id))

    def _exploration(self, payload):
        child = self.service.get(payload.get("child"))
        if child.purpose != "exploration":
            raise ChildRunError("scoring children are observed only", "policy")
        return child

    def _stop(self, payload):
        child = self._exploration(payload)
        self.service.stop(child.id, reason="parent_agent")
        return self.service.public(child)

    def _ssh_grant(self, payload):
        child = self._exploration(payload)
        grant = self.service.control(child.id).call("ssh_grant", lease=str(payload.get("lease") or ""),
                                                    public_key=str(payload.get("public_key") or ""))
        self.service.host.ledger.record(_note_kind(), ref="child:" + child.id, charged=False, note="child_ssh_grant",
                                        data={"lease": payload.get("lease"), "grant_id": grant.get("grant_id"),
                                              "key_sha256": grant.get("key_sha256")})
        return grant

    def _ssh_revoke(self, payload):
        child = self._exploration(payload)
        result = self.service.control(child.id).call("ssh_revoke", lease=str(payload.get("lease") or ""),
                                                     grant_id=str(payload.get("grant_id") or ""))
        self.service.host.ledger.record(_note_kind(), ref="child:" + child.id, charged=False, note="child_ssh_revoke",
            data={"lease": payload.get("lease"), "grant_id": payload.get("grant_id"),
                  "record_sha256": hashlib.sha256(result.get("record", "").encode()).hexdigest()})
        return {"revoked": True}

    def open_ssh_tunnel(self, payload) -> socket.socket:
        child = self._exploration(payload)
        return self.service.control(child.id).tunnel(str(payload.get("lease") or ""), str(payload.get("grant_id") or ""))
