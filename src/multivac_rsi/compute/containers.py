"""Nested containers as device capabilities: ``compute.container.*``.

A task evaluator sometimes needs its own short-lived containers -- a fresh
target per task, a second clean verifier -- and sometimes a VM inside them.
Those are not leases: they live for one evaluation step inside a unit the
platform already holds. So they are capabilities of a compute *device* whose
units carry a container daemon (``Capabilities.devices`` contains
``container``), served on one lease through the gateway, recorded like every
other device call (docs/SCP_LAB_COMPUTE_PROFILE.md, section 10).

Three pieces, none specific to a benchmark:

* :func:`container_capabilities` -- the capability descriptors a backend adds
  to its device (``compute.container.run/exec/copy_in/copy_out/stop/remove``);
* :class:`NestedContainerOps` -- serves them with the container CLI *inside*
  the unit, given three primitives the backend already has (run a trusted
  command, upload a Host path, download a unit path).  The exec/cp/rm argv come
  from :mod:`multivac_rsi.compute.backends.docker`;
* :class:`LeaseContainers` -- the Host-side handle an evaluator uses: it calls
  the capabilities through ``ComputeClient.call_device_capability``, redacts
  output by the real secret values, and removes what it started on every exit.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import ipaddress
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import threading
from typing import TYPE_CHECKING, Callable, Iterable, Iterator, Mapping, Sequence
import uuid

from multivac_rsi.compute.lease import ExecResult

if TYPE_CHECKING:
    from multivac_rsi.compute.egress import EgressProxy

CONTAINER_DEVICE = "container"
#: Default timeout (seconds) for compute.container.run (allows cold image pulls).
DEFAULT_START_TIMEOUT_S = 900.0
_NAME = {"type": "string", "pattern": r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$"}
_UNIT_PATH = {"type": "string", "pattern": r"^/[^\x00\r\n:,]*$", "minLength": 2}
_TRUSTED_HOST_PATH = {"type": "string", "minLength": 1, "x-scp-caller": "trusted"}
_EXEC = {"type": "object", "additionalProperties": False,
         "properties": {"exit_code": {"type": "integer"}, "stdout": {"type": "string"},
                        "stderr": {"type": "string"}, "duration_s": {"type": "number", "minimum": 0},
                        "timed_out": {"type": "boolean"}},
         "required": ["exit_code", "stdout", "stderr", "duration_s", "timed_out"]}
#: ``host`` shares the unit's network; ``default`` is the daemon's own default.
#: ``container:<name>`` joins the network namespace of another nested container
#: on the same unit (its loopback included), so two containers can talk over
#: ``localhost`` without publishing a port on the unit.
NETWORKS = ("none", "host", "default")
JOINED_NETWORK_PREFIX = "container:"
#: Device name -> node handed to a nested container that asks for it.
DEVICE_NODES = {"kvm": "/dev/kvm"}
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}\Z")
_NETWORK = {"type": "string",
            "pattern": r"^(none|host|default|container:[A-Za-z0-9][A-Za-z0-9_.-]{0,127})$"}
#: Plain configuration for the container's process: never a credential. A
#: secret reaches a nested container through ``exec``'s stdin or ``copy_in``.
_RUN_ENV = {"type": "object", "additionalProperties": {"type": "string"}, "x-scp-sensitive": True}
#: Hardening options. Each one only narrows what the container may do, except
#: ``entrypoint``/``user``/``add_hosts``, which choose what runs and how names
#: resolve; none adds a capability, a device or a network.
_HOSTNAME = re.compile(r"[A-Za-z0-9]([A-Za-z0-9-]{0,62})(\.[A-Za-z0-9]([A-Za-z0-9-]{0,62}))*\Z")
_USER = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,31}(:[A-Za-z0-9_][A-Za-z0-9_.-]{0,31})?\Z")
_CAPABILITY = re.compile(r"(ALL|[A-Z][A-Z_]{1,39})\Z")
_TMPFS_MODE = re.compile(r"0?[0-7]{3,4}\Z")
#: ``ulimit`` names a nested container may set; each is a soft:hard pair.
ULIMITS = ("core", "cpu", "fsize", "memlock", "nofile", "nproc", "stack")
_LIMIT = {"type": "integer", "minimum": 0}
_TMPFS = {"type": "object", "additionalProperties": False,
          "properties": {"path": _UNIT_PATH, "size_mb": {"type": "integer", "minimum": 1},
                         "exec": {"type": "boolean"}, "mode": {"type": "string", "pattern": "^" + _TMPFS_MODE.pattern}},
          "required": ["path", "size_mb"]}
_HARDENING = {
    # "" resets the image's own ENTRYPOINT, so ``command`` runs as given.
    "entrypoint": {"anyOf": [{"type": "string", "pattern": r"^[^\x00\r\n]*$", "maxLength": 512}, {"type": "null"}]},
    "add_hosts": {"type": "array", "maxItems": 32,
                  "items": {"type": "object", "additionalProperties": False,
                            "properties": {"host": {"type": "string", "pattern": "^" + _HOSTNAME.pattern},
                                           "ip": {"type": "string", "minLength": 2, "maxLength": 45}},
                            "required": ["host", "ip"]}},
    "read_only_rootfs": {"type": "boolean"},
    "tmpfs": {"type": "array", "maxItems": 16, "items": _TMPFS},
    "ulimits": {"type": "object", "additionalProperties": False,
                "properties": {name: {"type": "object", "additionalProperties": False,
                                      "properties": {"soft": _LIMIT, "hard": _LIMIT}, "required": ["soft", "hard"]}
                               for name in ULIMITS}},
    "cap_drop": {"type": "array", "maxItems": 64, "items": {"type": "string", "pattern": "^" + _CAPABILITY.pattern}},
    "no_new_privileges": {"type": "boolean"},
    "user": {"anyOf": [{"type": "string", "pattern": "^" + _USER.pattern}, {"type": "null"}]},
}


@dataclass(frozen=True)
class Tmpfs:
    """A size-capped in-memory mount; ``exec`` allows running files from it (off by default)."""
    path: str
    size_mb: int
    exec: bool = False
    mode: str | None = None

    def as_argument(self) -> dict:
        body = {"path": self.path, "size_mb": int(self.size_mb), "exec": bool(self.exec)}
        if self.mode is not None:
            body["mode"] = self.mode
        return body


def valid_network(value: object) -> bool:
    """``none``/``host``/``default``, or ``container:<name>`` of a sibling container."""
    if value in NETWORKS:
        return True
    return (isinstance(value, str) and value.startswith(JOINED_NETWORK_PREFIX)
            and bool(_IDENTIFIER.fullmatch(value[len(JOINED_NETWORK_PREFIX):])))


def hardening_argv(arguments: Mapping) -> list[str]:
    """``docker run`` flags for the hardening options of ``compute.container.run``.

    Checked here as well as by the schema, since a backend may be called
    without the gateway in front of it.
    """
    argv: list[str] = []
    entrypoint = arguments.get("entrypoint")
    if entrypoint is not None:
        if not isinstance(entrypoint, str) or any(char in entrypoint for char in "\x00\r\n"):
            raise ValueError("a nested container entrypoint is one line of text")
        argv.append("--entrypoint=" + entrypoint)
    hosts = list(arguments.get("add_hosts") or ())
    if hosts and str(arguments.get("network", "")).startswith(JOINED_NETWORK_PREFIX):
        # The daemon refuses this, and it would be meaningless: a joined container
        # reads the hosts file of the container that owns the namespace.
        raise ValueError("add_hosts belongs on the container that owns the network namespace, not on one that "
                         "joins it")
    for entry in hosts:
        host, ip = str(entry.get("host", "")), str(entry.get("ip", ""))
        if not _HOSTNAME.fullmatch(host):
            raise ValueError("a nested container host name is invalid: " + host[:64])
        try:
            address = ipaddress.ip_address(ip)
        except ValueError:
            raise ValueError("a nested container host address is not an IP address: " + ip[:64]) from None
        argv += ["--add-host", host + ":" + (f"[{address}]" if address.version == 6 else str(address))]
    if arguments.get("read_only_rootfs"):
        argv.append("--read-only")
    for item in arguments.get("tmpfs") or ():
        path, size = str(item.get("path", "")), item.get("size_mb")
        if not path.startswith("/") or len(path) < 2 or any(char in path for char in ":,\x00\r\n"):
            raise ValueError("a nested container tmpfs path must be absolute without ':' or ','")
        if type(size) is not int or size < 1:
            raise ValueError("a nested container tmpfs needs a whole size in MiB")
        options = ["rw", "nosuid", "nodev", "exec" if item.get("exec") else "noexec", f"size={size}m"]
        mode = item.get("mode")
        if mode is not None:
            if not _TMPFS_MODE.fullmatch(str(mode)):
                raise ValueError("a nested container tmpfs mode is octal, such as 0700")
            options.append("mode=" + str(mode))
        argv += ["--tmpfs", path + ":" + ",".join(options)]
    for name, limit in sorted((arguments.get("ulimits") or {}).items()):
        soft, hard = (limit or {}).get("soft"), (limit or {}).get("hard")
        if name not in ULIMITS:
            raise ValueError("a nested container ulimit is one of " + ", ".join(ULIMITS))
        if type(soft) is not int or type(hard) is not int or not 0 <= soft <= hard:
            raise ValueError("a nested container ulimit needs whole soft <= hard limits: " + name)
        argv += ["--ulimit", f"{name}={soft}:{hard}"]
    for capability in arguments.get("cap_drop") or ():
        if not _CAPABILITY.fullmatch(str(capability)):
            raise ValueError("a capability to drop is ALL or an upper-case name: " + str(capability)[:40])
        argv += ["--cap-drop", str(capability)]
    if arguments.get("no_new_privileges"):
        argv += ["--security-opt", "no-new-privileges"]
    user = arguments.get("user")
    if user is not None:
        if not _USER.fullmatch(str(user)):
            raise ValueError("a nested container user is a name or id, optionally with :group")
        argv += ["--user", str(user)]
    return argv


def _positive_timeout(value: object, *, name: str = "timeout_s") -> float:
    """Return a positive finite timeout in seconds, rejecting booleans and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite number")
    timeout = float(value)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return timeout


def _inputs(properties: Mapping, required: Sequence[str]) -> dict:
    return {"type": "object", "additionalProperties": False, "properties": dict(properties),
            "required": list(required)}


def container_capabilities() -> list[dict]:
    """Descriptors for ``backend.device_capabilities()``; every one acts on one lease."""
    from multivac_rsi.compute.scp_profile import declared_capability
    name = {"name": _NAME}
    return [
        declared_capability(
            "compute.container.run", "Start a detached nested container inside the unit.", "L4",
            _inputs({**name, "image": {"type": "string", "pattern": r"^\S+$"},
                     "cpus": {"type": "number", "exclusiveMinimum": 0},
                     "mem_gb": {"type": "integer", "minimum": 1},
                     "pids_limit": {"anyOf": [{"type": "integer", "minimum": 1}, {"type": "null"}]},
                     "network": _NETWORK,
                     "mounts": {"type": "array", "items": _inputs({"src": _UNIT_PATH, "dst": _UNIT_PATH,
                                                                   "read_only": {"type": "boolean"}},
                                                                  ("src", "dst"))},
                     "env": _RUN_ENV,
                     "devices": {"type": "array", "items": {"type": "string", "enum": sorted(DEVICE_NODES)}},
                     "command": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                     "timeout_s": {"type": "number", "exclusiveMinimum": 0},
                     **_HARDENING},
                    ("name", "image", "cpus", "mem_gb", "network")),
            _EXEC, criteria="The container CLI accepted the container; a nonzero exit code is a refusal."),
        declared_capability(
            "compute.container.exec", "Run a command in a nested container; input_text is its stdin.", "L4",
            _inputs({**name, "argv": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                     "cwd": {"anyOf": [_UNIT_PATH, {"type": "null"}]}, "detach": {"type": "boolean"},
                     "input_text": {"anyOf": [{"type": "string"}, {"type": "null"}], "x-scp-sensitive": True},
                     "timeout_s": {"type": "number", "exclusiveMinimum": 0}},
                    ("name", "argv", "timeout_s")),
            _EXEC, criteria="The command finished or timed out; a nonzero exit code is a result."),
        declared_capability(
            "compute.container.copy_in", "Copy a Host path into a nested container.", "L3",
            _inputs({**name, "src": _TRUSTED_HOST_PATH, "dst": _UNIT_PATH, "contents": {"type": "boolean"},
                     "timeout_s": {"type": "number", "exclusiveMinimum": 0}}, ("name", "src", "dst")),
            _EXEC),
        declared_capability(
            "compute.container.copy_out", "Copy a nested container path to a Host path.", "L3",
            _inputs({**name, "src": _UNIT_PATH, "dst": _TRUSTED_HOST_PATH, "contents": {"type": "boolean"},
                     "timeout_s": {"type": "number", "exclusiveMinimum": 0}}, ("name", "src", "dst")),
            _EXEC),
        declared_capability(
            "compute.container.stop", "Stop a nested container, keeping its filesystem.", "L3",
            _inputs({**name, "grace_s": {"type": "integer", "minimum": 0}}, ("name",)), _EXEC),
        declared_capability(
            "compute.container.remove", "Remove a nested container and its filesystem.", "L3",
            _inputs(name, ("name",)), _EXEC),
    ]


def _result(exit_code: int, stdout: str = "", stderr: str = "", duration_s: float = 0.0,
            timed_out: bool = False) -> dict:
    return {"exit_code": int(exit_code), "stdout": stdout, "stderr": stderr, "duration_s": float(duration_s),
            "timed_out": bool(timed_out)}


def _from_exec(result: ExecResult) -> dict:
    return _result(result.exit_code, result.stdout, result.stderr, result.duration_s, result.timed_out)


class NestedContainerOps:
    """Serve ``compute.container.*`` with the container CLI inside one unit.

    ``run(handle, argv, timeout_s, stdin_text)`` must run a *trusted* command
    in the unit (the CLI talks to a privileged daemon), ``put(handle, host,
    unit)`` places a Host path at a unit path, and ``fetch(handle, unit,
    host_dir)`` places a unit path at ``host_dir/<basename>`` -- the same
    semantics as ``ComputeBackend.copy_in/copy_out``. ``staging_root`` has no
    default: it must be a unit directory research code cannot enter.
    """

    def __init__(self, run: Callable[..., ExecResult], put: Callable[..., None], fetch: Callable[..., None], *,
                 docker_bin: Sequence[str] = ("docker",), staging_root: str,
                 ensure_daemon: Callable[[str], None] | None = None):
        self._unit_run, self._unit_put, self._unit_fetch = run, put, fetch
        self.docker_bin = [str(part) for part in docker_bin]
        self.staging_root = staging_root
        self._ensure_daemon = ensure_daemon

    def call(self, capability_id: str, arguments: Mapping) -> dict:
        handle = str(arguments["handle"])
        if self._ensure_daemon is not None:
            self._ensure_daemon(handle)
        method = {"compute.container.run": self._start, "compute.container.exec": self._exec,
                  "compute.container.copy_in": self._copy_in, "compute.container.copy_out": self._copy_out,
                  "compute.container.stop": self._stop, "compute.container.remove": self._remove}.get(capability_id)
        if method is None:
            raise ValueError("unknown container capability " + capability_id)
        return method(handle, arguments)

    # -- argv (docker.py builders for exec/cp/rm) ----------------------------
    def run_argv(self, arguments: Mapping) -> list[str]:
        argv = [*self.docker_bin, "run", "-d", "--name", arguments["name"], "--cpus", str(arguments["cpus"]),
                "--memory", str(int(arguments["mem_gb"])) + "g"]
        if arguments.get("pids_limit") is not None:
            argv += ["--pids-limit", str(int(arguments["pids_limit"]))]
        network = arguments["network"]
        if not valid_network(network):
            raise ValueError("a nested container network is none, host, default or container:<name>")
        if network != "default":
            argv += ["--network", network]
        for mount in arguments.get("mounts", ()):
            for path in (mount["src"], mount["dst"]):
                # The CLI splits a volume at ':' (and a mount at ','), so a path holding
                # either would be read as a different mount than the one named.
                if not path.startswith("/") or any(char in path for char in ":,\x00\r\n"):
                    raise ValueError("a nested container mount path must be absolute without ':' or ','")
            argv += ["--volume", mount["src"] + ":" + mount["dst"] + (":ro" if mount.get("read_only") else ":rw")]
        environment = arguments.get("env") or {}
        for name in sorted(environment):
            value = environment[name]
            if not _ENV_NAME.fullmatch(str(name)) or not isinstance(value, str) or "\x00" in value:
                raise ValueError("a nested container environment entry is invalid: " + str(name)[:64])
            argv += ["--env", name + "=" + value]
        for device in arguments.get("devices", ()):
            argv += ["--device", DEVICE_NODES[device]]
        argv += hardening_argv(arguments)
        command = arguments.get("command")
        if not command:
            raise ValueError("a nested container needs a command; the device supplies a finite one when the caller "
                             "gives none")
        return [*argv, arguments["image"], *command]

    def exec_argv(self, arguments: Mapping) -> list[str]:
        from multivac_rsi.compute.backends.docker import build_exec_argv
        argv = build_exec_argv(docker_bin=self.docker_bin, container_id=arguments["name"],
                               argv=list(arguments["argv"]), env={}, workdir=arguments.get("cwd"))
        flags = (["-i"] if arguments.get("input_text") is not None else []) + (["-d"] if arguments.get("detach") else [])
        position = len(self.docker_bin) + 1
        return argv[:position] + flags + argv[position:]

    # -- operations -----------------------------------------------------------
    def _execute(self, handle: str, argv: list[str], timeout_s: float, stdin_text: str | None = None) -> dict:
        return _from_exec(self._unit_run(handle, argv, timeout_s, stdin_text))

    def _start(self, handle: str, arguments: Mapping) -> dict:
        timeout_s = _positive_timeout(arguments.get("timeout_s", DEFAULT_START_TIMEOUT_S))
        return self._execute(handle, self.run_argv(arguments), timeout_s)

    def _exec(self, handle: str, arguments: Mapping) -> dict:
        return self._execute(handle, self.exec_argv(arguments), float(arguments["timeout_s"]),
                             arguments.get("input_text"))

    def _staging(self) -> str:
        return self.staging_root + "/" + uuid.uuid4().hex

    def _copy_in(self, handle: str, arguments: Mapping) -> dict:
        from multivac_rsi.compute.backends.docker import build_cp_in_argv
        staging = self._staging()
        payload = staging + "/payload"
        try:
            made = self._unit_run(handle, ["mkdir", "-p", staging], 60, None)
            if made.exit_code != 0:
                return _from_exec(made)
            self._unit_put(handle, str(arguments["src"]), payload)
            source = payload + ("/." if arguments.get("contents") else "")
            return self._execute(handle, build_cp_in_argv(docker_bin=self.docker_bin, container_id=arguments["name"],
                                                          src=source, dst=arguments["dst"]),
                                 float(arguments.get("timeout_s", 300)))
        finally:
            self._unit_run(handle, ["rm", "-rf", "--", staging], 60, None)

    def _copy_out(self, handle: str, arguments: Mapping) -> dict:
        from multivac_rsi.compute.backends.docker import build_cp_out_argv
        staging = self._staging()
        payload = staging + "/payload"
        destination = Path(str(arguments["dst"]))
        try:
            made = self._unit_run(handle, ["mkdir", "-p", staging], 60, None)
            if made.exit_code != 0:
                return _from_exec(made)
            source = arguments["src"].rstrip("/") + ("/." if arguments.get("contents") else "")
            copied = self._execute(handle, build_cp_out_argv(docker_bin=self.docker_bin,
                                                             container_id=arguments["name"], src=source,
                                                             dst=payload), float(arguments.get("timeout_s", 300)))
            if copied["exit_code"] != 0:
                return copied
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".rsi-nested-", dir=destination.parent) as temporary:
                self._unit_fetch(handle, payload, temporary)
                fetched = Path(temporary) / "payload"
                if arguments.get("contents"):
                    destination.mkdir(parents=True, exist_ok=True)
                    for item in fetched.iterdir():
                        shutil.move(str(item), str(destination / item.name))
                else:
                    if destination.is_dir() and not destination.is_symlink():
                        shutil.rmtree(destination)
                    shutil.move(str(fetched), str(destination))
            return copied
        finally:
            self._unit_run(handle, ["rm", "-rf", "--", staging], 60, None)

    def _stop(self, handle: str, arguments: Mapping) -> dict:
        grace = int(arguments.get("grace_s", 2))
        return self._execute(handle, [*self.docker_bin, "stop", "-t", str(grace), arguments["name"]], grace + 30)

    def _remove(self, handle: str, arguments: Mapping) -> dict:
        # ``-v`` also removes the container's anonymous volumes (an image's own
        # ``VOLUME`` directories); named volumes and bind mounts are untouched.
        return self._execute(handle, [*self.docker_bin, "rm", "-f", "-v", arguments["name"]], 60)


# Host side --------------------------------------------------------------------


class ContainerCommandError(RuntimeError):
    """A nested container command failed; its text is already redacted."""


@dataclass(frozen=True)
class ContainerResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False


def redact(value: str, secrets: Iterable[str]) -> str:
    """Replace each real secret value (not a prefix) with ``[REDACTED]``."""
    text = value
    for secret in sorted({item for item in secrets if isinstance(item, str) and len(item) >= 4},
                         key=len, reverse=True):
        text = text.replace(secret, "[REDACTED]")
    return text


def _tail(value: str, limit: int = 8_000) -> str:
    return value[-limit:] if len(value) > limit else value


class LeaseContainers:
    """An evaluator's nested containers on one lease of a ``container`` device.

    ``call(capability_id, **arguments)`` is normally
    ``functools.partial(compute.call_device_capability, lease)``; a test
    passes a fake. Output is redacted by the caller's real secret values
    before it is returned or raised, and :meth:`lease` / :meth:`close` remove
    every container this object started.
    """

    def __init__(self, call: Callable[..., Mapping], *, label: str = "container"):
        self._call = call
        self.label = label
        self._started: set[str] = set()
        self._lock = threading.Lock()

    @classmethod
    def on_lease(cls, compute, lease, *, label: str = "container") -> "LeaseContainers":
        from multivac_rsi.compute.devices import DeviceRequirementError
        missing = sorted({capability["capability_id"] for capability in container_capabilities()}
                         - set(compute.device_capabilities()))
        if missing:
            raise DeviceRequirementError("this compute device does not declare " + ", ".join(missing))
        return cls(lambda capability_id, **arguments: compute.call_device_capability(lease, capability_id, **arguments),
                   label=label)

    def _invoke(self, operation: str, arguments: Mapping, *, secrets: Iterable[str], check: bool) -> ContainerResult:
        body = self._call("compute.container." + operation, **dict(arguments))
        secrets = tuple(secrets)
        result = ContainerResult(int(body.get("exit_code", 1)), redact(str(body.get("stdout", "")), secrets),
                                 redact(str(body.get("stderr", "")), secrets), bool(body.get("timed_out", False)))
        if result.timed_out:
            timed_result = ContainerResult(-1, result.stdout, result.stderr, True)
            if check:
                detail = _tail(result.stderr or result.stdout)
                raise ContainerCommandError(f"{self.label} container {operation} timed out"
                                            + (f": {detail}" if detail else ""))
            return timed_result
        if check and result.returncode != 0:
            detail = _tail(result.stderr or result.stdout)
            raise ContainerCommandError(self.label + " container " + operation + " failed (exit "
                                        + str(result.returncode) + ")" + (": " + detail if detail else ""))
        return result

    def start(self, name: str, image: str, *, cpus: float, mem_gb: int, pids_limit: int | None = None,
              network: str = "default", mounts: Sequence[tuple[str, str]] = (),
              read_only_mounts: Sequence[tuple[str, str]] = (), env: Mapping[str, str] | None = None,
              devices: Sequence[str] = (), command: Sequence[str] | None = None,
              secrets: Iterable[str] = (), egress: "EgressProxy | None" = None,
              egress_bypass: Iterable[str] = (), entrypoint: str | None = None,
              add_hosts: Mapping[str, str] | None = None, read_only_rootfs: bool = False,
              tmpfs: Sequence[Tmpfs] = (), ulimits: Mapping[str, tuple[int, int] | int] | None = None,
              cap_drop: Sequence[str] = (), no_new_privileges: bool = False, user: str | None = None,
              timeout_s: float = DEFAULT_START_TIMEOUT_S) -> str:
        """Start a detached nested container.

        Hardening, all off by default: ``entrypoint`` replaces the image's own
        (``""`` resets it, so ``command`` runs as given); ``add_hosts`` maps a
        name to an address in the container's hosts file -- on the container
        that owns a network namespace, where a joined sibling sees it too;
        ``read_only_rootfs`` with size-capped ``tmpfs`` mounts (no ``exec``
        unless asked) bounds what a process can write; ``ulimits`` maps a name
        to ``(soft, hard)`` or one value for both; ``cap_drop``,
        ``no_new_privileges`` and ``user`` narrow what it may do.

        Without ``command`` the device keeps it alive with a finite sleep no
        longer than its unit's own placeholder (multivac_rsi.compute.placeholder):
        a nested container cannot outlive the unit it runs in.
        ``read_only_mounts`` are unit paths the container may read but not
        change; ``env`` is plain configuration, never a credential; ``network``
        may be ``container:<name>`` to share a sibling's network namespace.
        ``egress`` (:class:`multivac_rsi.compute.egress.EgressProxy`, off when
        ``None``) sends this container's outbound traffic through a declared
        proxy; ``egress_bypass`` names hosts or URLs it must reach directly,
        such as a model relay. A container joined to another's network shares
        its routes, not its environment, so each process that needs the proxy
        is given it.
        """
        if not _IDENTIFIER.fullmatch(name):
            raise ValueError("container name is unsafe")
        if not valid_network(network):
            raise ValueError("container network is none, host, default or container:<name>")
        timeout = _positive_timeout(timeout_s)
        arguments = {"name": name, "image": image, "cpus": cpus, "mem_gb": int(mem_gb),
                     "pids_limit": pids_limit, "network": network,
                     "mounts": ([{"src": src, "dst": dst} for src, dst in mounts]
                                + [{"src": src, "dst": dst, "read_only": True} for src, dst in read_only_mounts]),
                     "devices": list(devices), "timeout_s": timeout}
        from multivac_rsi.compute.egress import merge_environment
        env = merge_environment(env, egress, bypass=egress_bypass)
        if env:
            arguments["env"] = {str(key): str(value) for key, value in env.items()}
        if command is not None:
            arguments["command"] = list(command)
        if entrypoint is not None:
            arguments["entrypoint"] = entrypoint
        if add_hosts:
            arguments["add_hosts"] = [{"host": str(host), "ip": str(ip)} for host, ip in add_hosts.items()]
        if read_only_rootfs:
            arguments["read_only_rootfs"] = True
        if tmpfs:
            arguments["tmpfs"] = [item.as_argument() for item in tmpfs]
        if ulimits:
            arguments["ulimits"] = {str(name): ({"soft": int(limit[0]), "hard": int(limit[1])}
                                                if isinstance(limit, (tuple, list))
                                                else {"soft": int(limit), "hard": int(limit)})
                                    for name, limit in ulimits.items()}
        if cap_drop:
            arguments["cap_drop"] = [str(item) for item in cap_drop]
        if no_new_privileges:
            arguments["no_new_privileges"] = True
        if user is not None:
            arguments["user"] = user
        hardening_argv(arguments)  # refuse a bad option before anything is started
        with self._lock:
            self._started.add(name)
        self._invoke("run", arguments, secrets=secrets, check=True)
        return name

    def exec(self, name: str, argv: Sequence[str], *, cwd: str | None = None, detach: bool = False,
             input_text: str | None = None, timeout_s: float | None = None, secrets: Iterable[str] = (),
             check: bool = True) -> ContainerResult:
        return self._invoke("exec", {"name": name, "argv": list(argv), "cwd": cwd, "detach": detach,
                                     "input_text": input_text, "timeout_s": timeout_s or 3600},
                            secrets=secrets, check=check)

    def copy_in(self, name: str, source: str | Path, destination: str, *, contents: bool = False,
                secrets: Iterable[str] = (), timeout_s: float = 300, check: bool = True) -> ContainerResult:
        return self._invoke("copy_in", {"name": name, "src": str(source), "dst": destination, "contents": contents,
                                        "timeout_s": timeout_s}, secrets=secrets, check=check)

    def copy_out(self, name: str, source: str, destination: str | Path, *, contents: bool = False,
                 secrets: Iterable[str] = (), timeout_s: float = 300, check: bool = True) -> ContainerResult:
        return self._invoke("copy_out", {"name": name, "src": source, "dst": str(destination), "contents": contents,
                                         "timeout_s": timeout_s}, secrets=secrets, check=check)

    def stop(self, name: str, *, grace_s: int = 2, secrets: Iterable[str] = ()) -> ContainerResult:
        return self._invoke("stop", {"name": name, "grace_s": grace_s}, secrets=secrets, check=False)

    def remove(self, name: str, *, secrets: Iterable[str] = ()) -> ContainerResult:
        try:
            return self._invoke("remove", {"name": name}, secrets=secrets, check=False)
        finally:
            with self._lock:
                self._started.discard(name)

    @contextmanager
    def lease(self, name: str, image: str, *, secrets: Iterable[str] = (), **options) -> Iterator[str]:
        """Start ``name`` and remove it on every exit, a failed start included."""
        secrets = tuple(secrets)
        try:
            yield self.start(name, image, secrets=secrets, **options)
        finally:
            self.remove(name, secrets=secrets)

    def close(self) -> None:
        with self._lock:
            names = sorted(self._started)
        for name in names:
            self.remove(name)

    @property
    def started(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._started)


__all__ = ["CONTAINER_DEVICE", "DEFAULT_START_TIMEOUT_S", "DEVICE_NODES", "JOINED_NETWORK_PREFIX", "NETWORKS", "ULIMITS",
           "ContainerCommandError", "ContainerResult", "LeaseContainers", "NestedContainerOps", "Tmpfs",
           "container_capabilities", "hardening_argv", "redact", "valid_network"]
