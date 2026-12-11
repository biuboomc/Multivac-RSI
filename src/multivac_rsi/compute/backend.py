"""Compatibility-layer interface: what a scheduler / container adapter must implement.

This is the **only** module a new hardware or environment-scheduling adapter
needs to satisfy. Nothing above it (gateway, client, services, loop) knows
whether the lease is a Docker sibling container, a batch scheduler job,
a container pod, a Harbor/E2B/Modal sandbox, or a
training-API call with no container at all.

Contract summary
----------------
* ``capabilities()`` is declarative and honest. The gateway compares the
  resolved policy against it and **rejects** requests the backend cannot
  honour (e.g. policy needs ``NetworkMode.NONE`` but backend only offers
  ``OPEN``). It never silently degrades.
* ``provision`` receives a ``ResolvedLease`` (spec + policy already merged by
  the gateway). The adapter must apply *all* policy fields it declares
  support for; it must not invent extra mounts / network / env.
* Execution/provision failures may raise ``BackendError`` (infra). A failed
  status observation is not evidence of task failure: preserve the handle and
  raise an observation error rather than return a cached successful state.
* ``usage()`` returns ``None`` for anything not measured; never 0.
* Interactive sessions are optional (``Capabilities.sessions``). If offered,
  ``open_channel`` returns a ``SessionChannel``; the gateway wraps it in
  ``multivac_rsi.compute.session.Session`` which logs each command and enforces
  the command policy. Credentials for the channel (ssh keys, tokens) never
  leave the adapter.

Adapters ship in ``multivac_rsi.compute.backends``; ``LocalProcessBackend`` is the
reference implementation and is what the test suite and toy example use.
A conformance suite for third-party adapters lives in
``tests/conformance/``.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Iterator, Mapping, NewType, Protocol, runtime_checkable

from multivac_rsi.compute.lease import ExecResult, LeaseId, LeaseSpec, Requester, Usage


Handle = NewType("Handle", str)
"""Opaque backend-specific identifier (container id, job id, pod name, ...)."""


class BackendError(RuntimeError):
    """Infrastructure failure. Not attributable to the agent; not billed."""


class BackendObservationError(BackendError):
    """A status query could not observe the existing resource.

    This is retryable on the same handle; it does not justify destroying or
    replacing that resource. Terminal states require a successful observation.
    """


class NetworkMode(str, enum.Enum):
    NONE = "none"            # no egress at all
    WHITELIST = "whitelist"  # egress only to declared hosts via proxy
    OPEN = "open"            # unrestricted (dev only; must be declared in Task Spec)

    def at_least_as_strict_as(self, required: "NetworkMode") -> bool:
        return _STRICTNESS[self] >= _STRICTNESS[required]


_STRICTNESS = {NetworkMode.OPEN: 0, NetworkMode.WHITELIST: 1, NetworkMode.NONE: 2}


class BackendState(str, enum.Enum):
    PENDING = "pending"      # accepted by scheduler, not yet running (queue)
    STARTING = "starting"    # image pull / container create
    RUNNING = "running"
    EXITED = "exited"
    GONE = "gone"            # destroyed or unknown to backend
    PREEMPTED = "preempted"  # scheduler took the resource back -> infra failure


@dataclass(frozen=True)
class Mount:
    src: str          # host-side artifact ref or path; interpretation is adapter-specific
    dst: str
    read_only: bool = True


def validate_filesystem_scope(read_only_root: bool, writable_paths: tuple[str, ...], mounts: tuple[Mount, ...]) -> None:
    """Validate an enforceable directory scope, not a shell-command filter."""
    if not isinstance(read_only_root, bool):
        raise ValueError("read_only_root must be boolean")
    if writable_paths and not read_only_root:
        raise ValueError("writable_paths requires read_only_root")
    if not isinstance(writable_paths, (tuple, list)) or any(not isinstance(path, str) for path in writable_paths):
        raise ValueError("writable_paths must be a list of directory paths")
    if len(set(writable_paths)) != len(writable_paths):
        raise ValueError("writable_paths must contain unique directory paths")
    for value in writable_paths:
        if not isinstance(value, str):
            raise ValueError("writable_paths entries must be paths")
        path = PurePosixPath(value)
        if not path.is_absolute() or value.startswith("//") or value != path.as_posix() or ".." in path.parts:
            raise ValueError("writable_paths requires canonical absolute POSIX paths")
        if value == "/" or any(value == prefix or value.startswith(prefix + "/") for prefix in ("/proc", "/sys", "/dev")):
            raise ValueError("writable_paths cannot expose root or kernel directories")
        if any(character in value for character in (":", ",", "\\", "\x00", "\n", "\r")):
            raise ValueError("writable_paths contains invalid path characters")
    if read_only_root:
        for mount in mounts:
            destination = PurePosixPath(mount.dst)
            if not destination.is_absolute() or mount.dst.startswith("//") or ".." in destination.parts or mount.dst != destination.as_posix():
                raise ValueError("scoped mount requires a canonical absolute POSIX destination")
            if not mount.read_only and not any(
                PurePosixPath(mount.dst) == PurePosixPath(root) or PurePosixPath(root) in PurePosixPath(mount.dst).parents
                for root in writable_paths
            ):
                raise ValueError("read-write mount is outside writable_paths")


@dataclass(frozen=True)
class Policy:
    """Everything an agent is *not* allowed to choose. Produced by the gateway."""

    network: NetworkMode
    egress_whitelist: tuple[str, ...] = ()
    mounts: tuple[Mount, ...] = ()
    env: Mapping[str, str] = field(default_factory=dict)     # injected secrets / endpoints
    allow_session: bool = False
    command_denylist: tuple[str, ...] = ()                    # regexes, enforced by Session
    gpu_pool: str | None = None                               # e.g. "heval" pool must differ from agent pool
    idle_gpu_release_s: int | None = None                     # WORKER role: auto-release when GPU idle
    read_only_root: bool = False
    writable_paths: tuple[str, ...] = ()
    direct_ssh: bool = False                                  # agent may ssh into the unit with its own key
    devices: tuple[str, ...] = ()                             # named devices the unit must offer (Capabilities.devices)

    def __post_init__(self) -> None:
        validate_filesystem_scope(self.read_only_root, self.writable_paths, self.mounts)
        object.__setattr__(self, "writable_paths", tuple(self.writable_paths))
        from multivac_rsi.compute.devices import validate_devices
        object.__setattr__(self, "devices", validate_devices(self.devices))


@dataclass(frozen=True)
class ResolvedLease:
    id: LeaseId
    spec: LeaseSpec
    policy: Policy
    requester: Requester
    task_id: str
    run_id: str


def _validated_poll_bound(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite positive float, got {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return numeric


@dataclass(frozen=True)
class Capabilities:
    """Declared by an adapter. Checked by the gateway before provisioning."""

    name: str
    max_gpu_per_lease: int = 0
    gpu_types: frozenset[str] = frozenset()
    network_modes: frozenset[NetworkMode] = frozenset({NetworkMode.OPEN})
    read_only_mounts: bool = False
    read_write_mounts: bool = False
    env_injection: bool = True
    #: ``exec``'s environment reaches the unit without passing through a
    #: command line or a daemon's own log. An SSH transport exports it
    #: over the channel's stdin; a docker backend writes ``-e NAME=value``
    #: into the argv it runs, where any process listing shows it. A caller
    #: delivering a secret through ``env`` must refuse a backend that does
    #: not declare this, rather than assume the transport it happens to
    #: have been written against.
    env_out_of_band: bool = False
    sessions: bool = False
    exclusive: bool = True           # can guarantee no co-tenancy on the GPU
    measures_gpu_time: bool = False
    measures_gpu_idle: bool = False
    may_queue: bool = False          # provision() may return with state PENDING
    may_preempt: bool = False
    supports_pools: bool = False
    notes: str = ""
    scoped_filesystem: bool = False  # readonly root plus explicitly writable directories
    protected_runtime: bool = False  # Host-only immutable program installation
    offline_loopback: bool = False   # local TCP IPC inside an offline namespace
    retained_workspace_restore: bool = False  # recreate a runtime on an existing workspace; not live reattachment
    tracked_executions: bool = False  # stable command identities and authoritative lookup/observation
    retained_resources: bool = False  # attach/fence an existing resource with original resolved policy
    #: ``destroy`` works on a unit this process never provisioned, from a
    #: held-lease record alone (``multivac_rsi.run_takeover.reclaim_open_leases``).
    #: A backend whose ``destroy`` only looks its own in-process table up must
    #: leave this False: answering "gone" for a handle it has never seen would
    #: make a successor controller announce a release that never happened.
    reclaims_foreign_units: bool = False
    direct_ssh: bool = False  # agent-held per-lease keys; bytes relayed to the unit's sshd (DirectSshBackend)
    local_image_ids: bool = False  # backend accepts local content-addressed Image IDs (sha256:<64hex>) without a registry prefix
    #: ``exec`` honours ``inactivity_timeout_s``: it observes progress above the
    #: transport, as bytes arriving from the command, and gives up on a unit
    #: that answers keepalives while producing nothing. A backend that cannot
    #: observe that must declare False and refuse a non-zero bound rather than
    #: ignore it, because ignoring it would report a bound that is not applied.
    exec_inactivity_bound: bool = False
    #: Named devices every unit of this backend offers, from
    #: :data:`multivac_rsi.compute.devices.KNOWN_DEVICES` (e.g. ``kvm`` for nested
    #: virtualization, ``container`` for a container daemon inside the unit).
    #: A lease whose role requires a device the backend does not declare is
    #: refused, never started in the hope that the device appears.
    devices: frozenset[str] = frozenset()
    #: Units are kept alive by a bounded placeholder (``multivac_rsi.compute.placeholder``)
    #: and run nothing else of their own, so a unit that exits by itself while
    #: its lease is held has reached the end of its lifetime: the gateway
    #: records the lease as expired (TIMEOUT), not as an infrastructure failure.
    bounded_placeholder: bool = False
    status_poll_min_s: float = 0.05
    status_poll_max_s: float = 0.05

    def __post_init__(self) -> None:
        min_s = _validated_poll_bound("status_poll_min_s", self.status_poll_min_s)
        max_s = _validated_poll_bound("status_poll_max_s", self.status_poll_max_s)
        if max_s < min_s:
            raise ValueError(
                f"status_poll_max_s ({max_s}) must be >= status_poll_min_s ({min_s})"
            )
        object.__setattr__(self, "status_poll_min_s", min_s)
        object.__setattr__(self, "status_poll_max_s", max_s)

    def unsupported(self, resolved: ResolvedLease) -> list[str]:
        """Return human-readable reasons this backend cannot honour the lease."""
        why: list[str] = []
        spec, pol = resolved.spec, resolved.policy
        if pol.read_only_root and not self.scoped_filesystem:
            why.append("needs scoped filesystem (read-only root and writable_paths)")
        if spec.gpu > self.max_gpu_per_lease:
            why.append(f"needs {spec.gpu} GPU, backend max {self.max_gpu_per_lease}")
        if pol.network not in self.network_modes:
            why.append(f"needs network={pol.network.value}, backend offers {sorted(m.value for m in self.network_modes)}")
        if any(m.read_only for m in pol.mounts) and not self.read_only_mounts:
            why.append("needs read-only mounts")
        if any(not m.read_only for m in pol.mounts) and not self.read_write_mounts:
            why.append("needs read-write mounts")
        if pol.env and not self.env_injection:
            why.append("needs env injection")
        if pol.allow_session and not self.sessions:
            why.append("needs interactive sessions")
        if pol.direct_ssh and not self.direct_ssh:
            why.append("needs direct ssh")
        if spec.exclusive and not self.exclusive:
            why.append("needs exclusive GPU, backend cannot guarantee")
        if pol.gpu_pool and not self.supports_pools:
            why.append(f"needs gpu pool '{pol.gpu_pool}'")
        missing = sorted(set(pol.devices) - set(self.devices))
        if missing:
            why.append(f"needs device {', '.join(missing)}, backend offers {sorted(self.devices) or 'none'}")
        return why


@dataclass(frozen=True)
class DestroyReport:
    handle: Handle
    usage: Usage
    final_state: BackendState


class TransferCancelled(BackendError):
    """A copy stopped because cancellation was requested; partial output was removed."""


class TransferControl:
    """Progress and cancellation for one copy. Offered only to backends whose
    ``supports("transfer_control")`` is true; they pass it as ``control=``."""

    def __init__(self, cancelled=lambda: False, progress=lambda done, total: None):
        self._cancelled = cancelled
        self._progress = progress

    def check(self) -> None:
        if self._cancelled():
            raise TransferCancelled("transfer cancelled")

    def progress(self, bytes_done: int, bytes_total: int | None) -> None:
        self._progress(bytes_done, bytes_total)


@runtime_checkable
class SessionChannel(Protocol):
    """Raw interactive channel. Wrapped by ``Session``; never given to the agent."""

    def run(self, argv: list[str], timeout_s: int) -> ExecResult: ...
    def close(self) -> None: ...


@runtime_checkable
class ByteTunnel(Protocol):
    """Raw byte stream to a port inside a unit. Held by the Host; only bytes reach the agent."""

    def send(self, data: bytes) -> None: ...
    def recv(self, size: int) -> bytes: ...  # b"" at end of stream
    def close(self) -> None: ...


class ProcessTunnel:
    """``ByteTunnel`` over a child process's stdin/stdout (e.g. ``ssh host -- relay``)."""

    def __init__(self, argv: list[str], env: Mapping[str, str] | None = None):
        import subprocess

        self._proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.DEVNULL, env=None if env is None else dict(env),
                                      bufsize=0, start_new_session=True)

    def send(self, data: bytes) -> None:
        if not data:
            self._proc.stdin.close()
            return
        self._proc.stdin.write(data)

    def recv(self, size: int) -> bytes:
        return self._proc.stdout.read1(size) if hasattr(self._proc.stdout, "read1") else \
            self._proc.stdout.read(size)

    def close(self) -> None:
        for stream in (self._proc.stdin, self._proc.stdout):
            try:
                stream.close()
            except OSError:
                pass
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(5)
            except Exception:  # noqa: BLE001
                self._proc.kill()


@runtime_checkable
class DirectSshBackend(Protocol):
    """Optional: ``Capabilities.direct_ssh``. The agent authenticates to the unit's sshd with
    its own per-lease key; the Host installs only the public key and relays bytes, so the
    adapter's own credentials never leave the Host."""

    def ssh_grant(self, h: Handle, grant_id: str, public_key: str) -> Mapping[str, str]:
        """Install the key for the unit's sshd; return ``{"user": <login user>}``."""
        ...
    def ssh_revoke(self, h: Handle, grant_id: str) -> str:
        """Remove the key; return the unit-side session record (may be empty)."""
        ...
    def open_ssh_tunnel(self, h: Handle) -> ByteTunnel: ...


@runtime_checkable
class ComputeBackend(Protocol):
    def capabilities(self) -> Capabilities: ...

    def provision(self, req: ResolvedLease) -> Handle:
        """Create the compute unit. May return before it is RUNNING (see ``status``)."""
        ...

    def status(self, h: Handle) -> BackendState: ...

    def exec(self, h: Handle, argv: list[str], env: Mapping[str, str], timeout_s: int,
             *, inactivity_timeout_s: int = 0) -> ExecResult:
        """Run one command. ``timeout_s`` is the wall.

        ``inactivity_timeout_s`` is a second, independent deadline: seconds the
        command may produce no output before the backend stops waiting. 0 means
        only the wall applies, which is every caller that does not ask. It is a
        per-execution argument and not a lease or backend setting on purpose --
        a training step may legitimately be silent for an hour on the same unit
        where an agent session must not be.

        A backend that does not declare ``exec_inactivity_bound`` must raise
        ``BackendError`` for a non-zero value.
        """
        ...

    def copy_in(self, h: Handle, src: str, dst: str) -> None:
        """``src`` is a host path; ``dst`` is a path inside the unit. Backends that
        support ``transfer_control`` also accept ``control: TransferControl``."""
        ...

    def copy_out(self, h: Handle, src: str, dst: str) -> None:
        """``src`` is a path inside the unit; ``dst`` a host *directory* that receives
        ``basename(src)``. Raise ``FileNotFoundError`` if ``src`` does not exist (that is
        the agent's fault) and ``BackendError`` only for infrastructure problems.
        ``control`` as for ``copy_in``."""
        ...

    def logs(self, h: Handle, since: float | None = None) -> Iterator[str]: ...

    def usage(self, h: Handle) -> Usage: ...

    def destroy(self, h: Handle) -> DestroyReport: ...

    def open_channel(self, h: Handle) -> SessionChannel:
        """Only required when ``capabilities().sessions`` is True."""
        ...
