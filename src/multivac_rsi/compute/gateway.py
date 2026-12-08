"""PolicyGateway: the host-side half of the execution boundary.

Sits between ``ComputeClient`` (agent) and a ``ComputeBackend`` (adapter).

    agent  --LeaseSpec-->  PolicyGateway  --ResolvedLease-->  ComputeBackend
                              |  role table (Task Spec)
                              |  Capabilities check (reject, don't degrade)
                              |  SecretStore (keys never seen by agent)
                              |  Budget / Ledger
                              |  lease state machine + timeouts + idle release

Everything the agent is *not* allowed to choose is decided here.
"""

from __future__ import annotations

import os
import shutil
import stat
import tempfile
import threading
import time
from itertools import chain
from dataclasses import asdict, dataclass, field
import json
import hashlib
import re
import math
import random
import uuid
import weakref
from contextlib import contextmanager
from multivac_rsi.compute.service_scope import CURRENT_SERVICE_ACCESS,ServiceOwner,ServiceAccess,ServiceComputeClient,configured_service_roles,configured_service_only_roles
from pathlib import Path, PurePosixPath
from typing import Iterator, Mapping

from multivac_rsi.artifacts import ArtifactStore, remove_tree
from multivac_rsi.budget import Budget, LedgerKind
from multivac_rsi.candidate import ArtifactRef
from multivac_rsi.compute.backend import (
    BackendError,
    BackendObservationError,
    BackendState,
    ComputeBackend,
    Handle,
    Policy,
    ResolvedLease,
)
from multivac_rsi.compute.lease import (
    ExecResult,
    LeaseId,
    MachineEntry,
    LeaseReceipt,
    LeaseNotReady,
    LeaseRecord,
    PlacementTimeout,
    ReadyDeadlinePassed,
    LeaseRejected,
    LeaseSpec,
    LeaseState,
    Requester,
    Role,
    Usage,
    new_lease_id,
)
from multivac_rsi.compute.session import CommandDenied, Session
from multivac_rsi.compute.device_runtime import ComputeDeviceRuntime, RuntimeBackend
from multivac_rsi.generation import GenerationRegistry
from multivac_rsi.spec import PLATFORM_MAX_CONCURRENT_GPUS, RolePolicySpec, TaskSpec
from multivac_rsi.compute.execution import ExecutionRequest,TrackedExecutions
from multivac_rsi.compute.retention import checkpoint_lease,retained_record,resolved_fingerprint,ResourceAttachment


def _cleanup_temp_tree(tmp: Path) -> None:
    """Remove a temporary directory or file safely without following symlinks."""
    if not tmp.exists() and not tmp.is_symlink():
        return
    if tmp.is_symlink():
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return
    if tmp.is_file():
        try:
            os.chmod(tmp, stat.S_IMODE(tmp.lstat().st_mode) | 0o600)
        except OSError:
            pass
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return
    try:
        remove_tree(tmp)
        return
    except Exception:
        pass
    try:
        os.chmod(tmp, stat.S_IMODE(tmp.lstat().st_mode) | 0o700)
    except OSError:
        pass
    for root, dirs, files in os.walk(tmp, topdown=True, followlinks=False):
        root_path = Path(root)
        keep_dirs = []
        for d in dirs:
            dp = root_path / d
            try:
                st = dp.lstat()
                if stat.S_ISLNK(st.st_mode):
                    continue
                if stat.S_ISDIR(st.st_mode):
                    os.chmod(dp, stat.S_IMODE(st.st_mode) | 0o700)
                    keep_dirs.append(d)
            except OSError:
                pass
        dirs[:] = keep_dirs
        for f in files:
            fp = root_path / f
            try:
                st = fp.lstat()
                if not stat.S_ISLNK(st.st_mode):
                    os.chmod(fp, stat.S_IMODE(st.st_mode) | 0o600)
            except OSError:
                pass
    shutil.rmtree(tmp, ignore_errors=True)


def lease_lookup_ids(lid: str) -> tuple[str, ...]:
    """Ids to try when the model drops the ``lease-`` prefix."""
    text = str(lid).strip()
    if text.startswith("lease-"):
        return (text,)
    return (text, f"lease-{text}")


#: How long a session observation waits for a busy lease before it counts as no reading.
OBSERVE_LOCK_WAIT_S = 30.0

_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _validated_env_names(raw) -> tuple[str, ...]:
    """Validate and normalize an iterable of environment variable identifiers."""
    if raw is None or isinstance(raw, (str, bytes, Mapping)):
        raise TypeError("credential_env_names must return an iterable of env variable names")
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not _ENV_NAME_RE.fullmatch(item):
            raise ValueError(f"invalid credential env name: {item!r}")
        out.append(item)
    return tuple(dict.fromkeys(out))

class SecretStore:
    """Maps secret names (from the role table) to values. Host-only."""

    def __init__(self, values: Mapping[str, str] | None = None):
        self._v = dict(values or {})

    def resolve(self, names: tuple[str, ...]) -> dict[str, str]:
        missing = [n for n in names if n not in self._v]
        if missing:
            raise BackendError(f"host misconfiguration: secrets not provisioned: {missing}")
        return {n: self._v[n] for n in names}


_MAX_SSH_GRANTS = 4
_MAX_SSH_TUNNELS = 16
_SSH_RECORD_LIMIT = 1 << 20
_SSH_KEY_TYPES = frozenset({"ssh-ed25519", "ecdsa-sha2-nistp256", "ecdsa-sha2-nistp384", "ecdsa-sha2-nistp521",
                            "ssh-rsa"})


def ssh_public_key(text: str) -> str:
    """Canonical ``<type> <base64>`` OpenSSH public key; options and comments are dropped."""
    import base64
    import struct

    if not isinstance(text, str) or "\n" in text.strip() or len(text) > 16384:
        raise ValueError("public key must be one OpenSSH public key line")
    parts = text.split()
    if len(parts) < 2 or parts[0] not in _SSH_KEY_TYPES:
        raise ValueError(f"public key type must be one of {sorted(_SSH_KEY_TYPES)}")
    try:
        blob = base64.b64decode(parts[1], validate=True)
        (size,) = struct.unpack(">I", blob[:4])
        declared = blob[4:4 + size].decode("ascii")
    except Exception as error:  # noqa: BLE001
        raise ValueError("public key is not valid OpenSSH base64") from error
    if declared != parts[0] or len(blob) < 4 + size + 4:
        raise ValueError("public key type does not match its encoding")
    return f"{parts[0]} {parts[1]}"


class SshTunnel:
    """Gateway-tracked ``ByteTunnel``: counts bytes, feeds idle accounting, ledgers the close."""

    def __init__(self, gateway: "PolicyGateway", live: "_Live", grant_id: str, tunnel):
        self._gateway, self._live, self.grant_id, self._tunnel = gateway, live, grant_id, tunnel
        self.bytes_in = self.bytes_out = 0
        self._opened = time.monotonic()
        self._closed = False
        self._lock = threading.Lock()

    def send(self, data: bytes) -> None:
        self._tunnel.send(data)
        self.bytes_in += len(data)
        self._live.ssh_activity = time.monotonic()

    def recv(self, size: int) -> bytes:
        data = self._tunnel.recv(size)
        self.bytes_out += len(data)
        self._live.ssh_activity = time.monotonic()
        return data

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        try:
            self._tunnel.close()
        finally:
            if self in self._live.ssh_tunnels:
                self._live.ssh_tunnels.remove(self)
            self._gateway.budget.ledger.record(
                LedgerKind.SESSION_CMD, ref=str(self._live.rec.id), charged=False, note="ssh_connection",
                data={"ssh": "connection", "grant_id": self.grant_id, "bytes_in": self.bytes_in,
                      "bytes_out": self.bytes_out, "duration_s": round(time.monotonic() - self._opened, 3)})


#: Seconds a lease may stay PROVISIONING before it is failed as never-ready.
#:
#: Measured on this cluster 2026-11-02. Healthy provisioning took 52.3, 67.2 and
#: 67.6 s (epfl6-single-20261102a) and 198.1 s (adapter-smoke-20261102); the
#: three dead control arms took 50072 s. Healthy and wedged are separated by
#: more than two orders of magnitude, so the exact threshold matters far less
#: than having one: 1800 s sits ~9x above the slowest healthy observation and
#: ~28x below the hang. It is also the value the run configurations already use
#: for the backend-side readiness wait, so the stack states one number for how
#: long a lease may take to become usable.
#:
#: This is still a policy number, and a wider one than the sentence it used to
#: carry. That sentence said the measured runs "queued for ~0 s, so queueing is
#: accounted separately and did not contribute", which reads as though the
#: scheduler's queue were measured elsewhere. It is not.  ``queued_s`` spans
#: QUEUED to PROVISIONING, and those two transitions are adjacent statements
#: either side of one lock release (see ``lease``), so it measures this
#: gateway's own admission and is ~0 by construction -- 2.4e-06 s in every
#: lease of ac001-val-ai4ai-double-20261107c. The cluster's queue falls inside
#: ``provisioning_s``, because PROVISIONING ends only when the backend reports
#: RUNNING.
#:
#: So this number bounds *waiting for a GPU at all*, queue included, and a busy
#: pool and a broken submission reach it identically. That is what cost
#: ac001-val-ai4ai-double-20261107c its held-out number: provisioning_s 1802.5,
#: held_s 0.0, infra_failure true, and nothing recorded about which it was. The
#: same run provisioned successfully in 109.5, 110.5, 458.5 and 1308.9 s, a
#: spread that is itself mostly queue.
#:
#: The distinction exists one layer down and is thrown away here:
#: ``BackendState.PENDING`` is documented as the scheduler's queue and
#: ``STARTING`` as image pull and container create, and remote scheduler backends map
#: both. Splitting them -- bounding the boot and letting the queue run against
#: the run's own wall -- is the fix; this constant is what stands in until then.
DEFAULT_PROVISIONING_TIMEOUT_S = 3600.0

#: Seconds a lease may wait for the scheduler to place it -- BackendState.PENDING
#: -- before the gateway stops it, confirms its release, and the run ends with
#: ``stop: placement_timeout`` (:data:`PLACEMENT_TIMEOUT_STOP`). A queued lease
#: holds no device, so what this bounds is wall time and a run that is going
#: nowhere, not hardware.
#:
#: It used to be a day. On 2026-11-16 an AIME26 run's Agent lease was refused
#: by the quota for 60390 s (16.8 h: scheduler_queue_s 60390, boot_s 0) while
#: the controller polled, under that bound, until an operator stopped it; the
#: three dead control arms of 2026-11-02 (provisioning_s 50072) were the same
#: shape. Healthy placement here takes 52 to 1309 s, so half an hour ends those
#: runs early without cutting a busy-but-moving queue. A run that expects to
#: queue longer says so per unit and per role (``placement.placement_timeout_s``,
#: ``multivac_rsi.placement``); ``0`` disables it.
DEFAULT_PLACEMENT_TIMEOUT_S = 1800.0
#: GPU roles wait longer by default: their scorers used to wait 7200 s, and a
#: busy GPU queue ending an evaluation after hours of Agent work costs more
#: than two hours of waiting on a dead lease.
GPU_ROLE_PLACEMENT_TIMEOUT_S = 7200.0
GPU_ROLES = frozenset({"train", "infer", "worker", "heval"})
#: The older name of the same bound (``overrides.queue_timeout_s``).
DEFAULT_QUEUE_TIMEOUT_S = DEFAULT_PLACEMENT_TIMEOUT_S
#: The run's stop when a lease it waited on was never placed.
PLACEMENT_TIMEOUT_STOP = "placement_timeout"
#: Characters of the scheduler's own last word on a lease kept in the record.
_SCHEDULER_REASON_CHARS = 500

#: Fresh leases ``request_ready`` asks for after one that failed before READY,
#: unless the task says otherwise (``TaskSpec.extra["lease_ready_retries"]``,
#: from ``overrides.lease_ready_retries``). A lease that never became READY ran
#: nothing and is not billed, so asking again is safe; it is small because each
#: retry still spends one of the scope's ``lease_count``. The case it is for is
#: v02cpu-flashrsi-20261114c: two evaluator submissions the scheduler's
#: admission webhook timed out on ended a one-hour run.
DEFAULT_LEASE_READY_RETRIES = 2

#: How a lease outlives one failed backend call (an exec, put or get that raised
#: ``BackendError``): the unit's status is asked again, at once and then after
#: a doubling back-off, up to ``transient_retry_attempts`` queries within
#: ``transient_retry_total_s`` (task ``extra``; 0 attempts is the old
#: behaviour: fail at once). Only the query is retried. A download is sent
#: again -- it changes nothing on the unit and lands in a fresh directory each
#: time -- but an exec or an upload is never sent twice: the gateway cannot
#: tell whether the first one reached the unit, so it reports the error and
#: keeps the lease. The lease is failed and destroyed only when the unit is
#: seen gone or the queries run out. Before this one scheduler query that timed
#: out, or one ssh copy cut mid-way, destroyed the lease and everything on it.
DEFAULT_TRANSIENT_RETRY_ATTEMPTS = 5
DEFAULT_TRANSIENT_RETRY_TOTAL_S = 600.0
_TRANSIENT_RETRY_FIRST_DELAY_S = 5.0
_UNIT_GONE = (BackendState.EXITED, BackendState.GONE, BackendState.PREEMPTED)

#: Backend text kept in a lease-failure note; the rest is the scheduler's log.
_FAILURE_REASON_CHARS = 2000


# Env keys an agent may never set on exec(); policy always wins.
RESERVED_ENV_PREFIXES = ("MULTIVAC_RSI_", "LD_PRELOAD", "PYTHONSTARTUP", "SSH_", "AWS_", "HF_TOKEN", "OPENAI_", "ANTHROPIC_")


@dataclass
class _Live:
    rec: LeaseRecord
    resolved: ResolvedLease
    handle: Handle | None = None
    session: Session | None = None
    ready_deadline: float | None = None
    #: PROVISIONING as the backend reported it, phase by phase. ready_deadline
    #: cannot cover that stretch -- the transition that arms it is the one that
    #: never happens -- and one number for the whole of it cannot say whether a
    #: lease waited for a free machine or failed to boot one.
    phase_seconds: dict = field(default_factory=dict)
    phase: str | None = None
    phase_at: float | None = None
    accounted: bool = False
    final_receipt: LeaseReceipt | None = None
    execution_tracker: object | None = None
    execution_requests: dict = field(default_factory=dict)
    retention_sha256: str | None = None
    untracked_active: bool = False
    retention_failed: bool = False
    retained_state_sha256: str | None = None
    service_owner: ServiceOwner | None = None
    ssh_grants: dict = field(default_factory=dict)      # grant_id -> public key sha256
    ssh_tunnels: list = field(default_factory=list)
    ssh_activity: float | None = None
    #: Why the lease failed, in the backend's own words (Host-private), and
    #: where the scheduler had placed it, when it had (``backend.node_of``).
    failure_reason: str | None = None
    node: str | None = None
    #: What the backend's release reported as the unit's final state
    #: (``gone`` is a confirmed release), or ``unconfirmed`` when it raised.
    release_state: str | None = None
    #: Set when the lease was stopped for never being placed: the lease, role,
    #: how long it waited, the bound, the scheduler's last reason and whether
    #: the release was confirmed (``PlacementTimeout.placement_timeout``).
    placement_timeout: dict | None = None
    lock: threading.RLock = field(default_factory=threading.RLock)
    ssh_lock: threading.Lock = field(default_factory=threading.Lock)
    #: The requests a bound Driver service has in flight on this lease, by the
    #: token its guard registered, and whether a teardown is waiting for them.
    #: ``DriverServiceGuard.request`` holds ``lock`` to admit a request and to
    #: retire it, never for the upstream call itself, so what a release waits
    #: for is this registry (``PolicyGateway._drain_driver_service``) rather
    #: than the lock -- which is what it used to wait for, by accident.
    service_inflight: dict = field(default_factory=dict)
    service_draining: bool = False
    created_monotonic: float | None = None
    service_slots: object = field(init=False, default=None, repr=False)

    def __post_init__(self):
        self.service_slots = threading.Condition(self.lock)
        if self.created_monotonic is None:
            self.created_monotonic = time.monotonic()


_LIVE_GATEWAYS: "weakref.WeakSet[PolicyGateway]" = weakref.WeakSet()


def abort_active_leases(reason: str) -> int:
    """Kill every live lease in this process, including evaluator Hosts.

    Used when an operator stops the controller: blocked executions fail
    promptly instead of being drained, and each kill is still receipted.
    """
    killed = 0
    for gateway in list(_LIVE_GATEWAYS):
        for lid in gateway.active_leases():
            try:
                killed += gateway.abort(lid, reason)
            except Exception:
                pass
    return killed


#: Roles a closed gateway still admits and does not kill once the Agent session
#: has ended. The Agent's own unit, and the leases of an evaluation: a
#: TASR26 solver-checker evaluation takes a new lease per shard and a checker
#: after its solver, so closing them failed every evaluation in flight at the
#: deadline (Q8 smoke 2026-11-30: one refused, two killed while waiting, and no
#: run handed over). ``evaluation_drain_timeout_s`` bounds the wait for them.
_OPEN_AFTER_THE_SESSION = frozenset({Role.AGENT, Role.HEVAL, Role.JUDGE})


def close_research_leases(reason: str | None) -> int:
    """Close (or with ``None`` reopen) every gateway in this process to research compute.

    Used once the Agent session has ended: compute it asked for that has not
    started can no longer inform it, so it is killed instead of waited for.
    """
    return sum(gateway.close_research(reason) for gateway in list(_LIVE_GATEWAYS))


#: Why the fixed final protocol is running, or None. Process-wide, like
#: :func:`close_research_leases`: the run's evaluator hosts are gateways of
#: their own, and the final protocol measures through them.
_FINAL_PROTOCOL: dict = {"reason": None}

#: Ledger note on a lease the final protocol was given past the run wall.
FINAL_PROTOCOL_PAST_WALL = "admitted past the run wall for the fixed final protocol"


def final_protocol_open() -> bool:
    """Whether the fixed final protocol is running in this process."""
    return _FINAL_PROTOCOL["reason"] is not None


@contextmanager
def final_protocol(reason: str = "fixed final protocol"):
    """While the block runs, Host-requested leases are not refused for an exhausted wall.

    inb-e4-epfl6-20261112c: the Agent session ended on time, ``final_reserve_s``
    before the wall, but the selected candidate's held-out measurement was
    still running at the wall, and its next lease was refused "budget
    exhausted" -- by the very wall the reserve was kept to protect. A
    measurement that has started is let finish instead: lease counts and every
    other check still apply, the Agent's compute is still refused, each lease
    so admitted carries the ledger note :data:`FINAL_PROTOCOL_PAST_WALL`, and
    the wall holds again once the block ends.
    """
    previous = _FINAL_PROTOCOL["reason"]
    _FINAL_PROTOCOL["reason"] = reason
    try:
        yield
    finally:
        _FINAL_PROTOCOL["reason"] = previous


class PolicyGateway:
    def __init__(
        self,
        task: TaskSpec,
        backend: ComputeBackend,
        budget: Budget,
        artifacts: ArtifactStore,
        secrets: SecretStore | None = None,
        scratch_dir: str | Path | None = None,
        path_sandbox_roots: list[str | Path] | None = None,
        generations: GenerationRegistry | None = None,
        protected_host_paths: list[str | Path] | None = None,
        accounting_group=None,
        retention_journal=None,
        device_journal: str | Path | None = None,
        provisioning_timeout_s: float | None = None,
        queue_timeout_s: float | None = None,
        held_leases=None,
    ):
        self.task = task
        from multivac_rsi.compute.role_images import configured_role_images
        self.role_images = configured_role_images(task)
        # The backend is served as one SCP-Lab compute device (docs/SCP_LAB_COMPUTE_PROFILE.md);
        # every backend call below becomes an execution record of that device.
        if isinstance(backend, RuntimeBackend):
            self.device = backend.runtime
        else:
            self.device = ComputeDeviceRuntime(f"compute:{task.run_id}", backend, journal=device_journal)
            backend = RuntimeBackend(self.device)
        self.backend = backend
        self.budget = budget
        self.artifacts = artifacts
        self.secrets = secrets or SecretStore()
        self.generations = generations or GenerationRegistry()
        self.rsi_id: str | None = None
        #: Where the leases this gateway holds are recorded for a successor
        #: controller (:mod:`multivac_rsi.compute.held_leases`). None keeps the old
        #: behaviour: nothing on disk names a held lease.
        self.held_leases = held_leases
        self._held_record_failed = False
        self._caps = backend.capabilities()
        # A role that needs a device this backend's units do not offer can never
        # be served; refuse the run here, before any lease, model call or
        # container exists, rather than when a task first fails inside one.
        from multivac_rsi.compute.devices import require_devices
        for role, role_policy in task.roles.items():
            if role_policy.devices:
                require_devices(role_policy.devices, getattr(self._caps, "devices", frozenset()),
                                where=f"compute backend {self._caps.name!r} (role {role.value})")
        self.retention_journal=retention_journal
        # How long a lease may spend coming up, and how long it may spend in the
        # scheduler's queue, before it is called unusable. The caller wins;
        # otherwise the task package states it; otherwise the default. 0
        # disables either deadline, matching the inactivity deadline's
        # convention in compute/ssh_channel.py.
        def seconds(name, given, default):
            configured = given if given is not None else task.extra.get(name, default)
            try:
                return max(0.0, float(configured))
            except (TypeError, ValueError) as error:
                raise ValueError(name + " must be a number of seconds") from error

        self._provisioning_timeout_s = seconds("provisioning_timeout_s", provisioning_timeout_s,
                                               DEFAULT_PROVISIONING_TIMEOUT_S)
        self._queue_timeout_s = seconds("queue_timeout_s", queue_timeout_s, DEFAULT_QUEUE_TIMEOUT_S)
        # How long a lease may wait to be placed, per role: unit (the compute
        # specification's own placement_timeout_s, the run's placement section
        # already merged into it) > run (overrides.placement_timeout_s, else
        # the caller's or the package's queue_timeout_s) > site > default.
        from multivac_rsi.placement import parse_placement_timeout
        def unit_level(name):
            raw = getattr(backend, name, None)
            if isinstance(raw, Mapping) or (isinstance(raw, (int, float)) and not isinstance(raw, bool)):
                return parse_placement_timeout(raw, "compute " + name)
            return {}
        run_level = {}
        if queue_timeout_s is None and task.extra.get("placement_timeout_s") is not None:
            run_level = parse_placement_timeout(task.extra["placement_timeout_s"], "placement_timeout_s")
        elif queue_timeout_s is not None or "queue_timeout_s" in task.extra:
            run_level = {"default": self._queue_timeout_s}
        self._placement_levels = (unit_level("placement_timeout_s"), run_level,
                                  unit_level("site_placement_timeout_s"))
        retries = task.extra.get("lease_ready_retries", DEFAULT_LEASE_READY_RETRIES)
        if type(retries) is not int or retries < 0:
            raise ValueError("lease_ready_retries must be a nonnegative integer")
        self.lease_ready_retries = retries
        attempts = task.extra.get("transient_retry_attempts", DEFAULT_TRANSIENT_RETRY_ATTEMPTS)
        if type(attempts) is not int or attempts < 0:
            raise ValueError("transient_retry_attempts must be a nonnegative integer")
        self._transient_retry_attempts = attempts
        self._transient_retry_total_s = seconds("transient_retry_total_s", None, DEFAULT_TRANSIENT_RETRY_TOTAL_S)
        self._transient_retry_first_delay_s = _TRANSIENT_RETRY_FIRST_DELAY_S
        self._live: dict[LeaseId, _Live] = {}
        self._research_closed: str | None = None
        _LIVE_GATEWAYS.add(self)
        self._service_roles=configured_service_roles(task)
        self._service_only_roles=configured_service_only_roles(task,self._service_roles)
        self._service_accesses={}
        from multivac_rsi.compute.accounting import ComputeAccountingGroup
        self.accounting_group = accounting_group or ComputeAccountingGroup(budget)
        self._lock = self.accounting_group.lock
        self.accounting_group.add(self)
        self._scratch = Path(scratch_dir) if scratch_dir else Path(tempfile.mkdtemp(prefix="multivac-rsi-gw-"))
        self._scratch.mkdir(parents=True, exist_ok=True)
        self._extra_policy_env: dict[str, str] = {}
        # Host paths agents may put-from / get-out-to (workspace, artifacts, unit staging, …).
        self._path_sandbox_roots: list[Path] = []
        self._protected_host_paths = tuple(Path(p).resolve() for p in protected_host_paths or ())
        for r in path_sandbox_roots or ():
            self.add_path_sandbox_root(r)
        # Always allow artifact store + gateway scratch.
        self.add_path_sandbox_root(self.artifacts.root)
        self.add_path_sandbox_root(self._scratch)

    # ------------------------------------------------------------------ policy
    def _valid_service_access(self,access):
        return isinstance(access,ServiceAccess) and self._service_accesses.get(access.owner.scope_id) is access

    def _mint_service_access(self,owner):
        if (owner.service not in self._service_roles or tuple(owner.roles)!=tuple(role.value for role in self._service_roles[owner.service])):
            raise LeaseRejected('service owner no longer matches configured roles','authz')
        access=ServiceAccess(owner);self._service_accesses[owner.scope_id]=access;return access

    def service_compute(self,name,requester=Requester.HOST):
        if requester is not Requester.HOST:raise LeaseRejected('service access factory is Host-only','authz')
        with self._lock:
            roles=self._service_roles.get(name)
            if roles is None:raise ValueError('service scope is not configured')
            owner=ServiceOwner(uuid.uuid4().hex,name,tuple(role.value for role in roles))
            return ServiceComputeClient(self,self._mint_service_access(owner))

    def agent_request_routes(self):
        return {role.value:{'direct':role not in self._service_only_roles,
            'services':sorted(name for name,roles in self._service_roles.items() if role in roles)}
            for role in sorted(self.task.agent_requestable,key=lambda role:role.value)}

    def delegate_service_access(self,parent,kind,identifier,manifest_sha256,authority_sha256):
        with self._lock:
            if not self._valid_service_access(parent):raise LeaseRejected('service delegation is not authorized','authz')
            owner=ServiceOwner(uuid.uuid4().hex,parent.owner.service,parent.owner.roles,kind,identifier,manifest_sha256,authority_sha256)
            return self._mint_service_access(owner)

    @contextmanager
    def service_access_context(self,access):
        if not self._valid_service_access(access):raise LeaseRejected('service access is not registered','authz')
        token=CURRENT_SERVICE_ACCESS.set(access)
        try:yield
        finally:CURRENT_SERVICE_ACCESS.reset(token)

    def rebind_service_compute(self,lid,requester=Requester.HOST):
        if requester is not Requester.HOST:raise LeaseRejected('service access rebind is Host-only','authz')
        live=self._live_of(lid)
        with self._lock:
            if live.service_owner is None:raise ValueError('lease is not service-owned')
            return ServiceComputeClient(self,self._mint_service_access(live.service_owner))

    def _policy_for(self, role: Role) -> RolePolicySpec:
        return self.task.roles[role]

    def _resolve(self, lid: LeaseId, spec: LeaseSpec, requester: Requester) -> ResolvedLease:
        rp = self._policy_for(spec.role)
        env = self.secrets.resolve(rp.secret_names)
        env["MULTIVAC_RSI_LEASE_ID"] = str(lid)
        env["MULTIVAC_RSI_ROLE"] = spec.role.value
        # Host-injected non-secret endpoints (e.g. RSI_AGENT_GATE socket path).
        env.update(self._extra_policy_env)
        policy = Policy(
            network=rp.network,
            egress_whitelist=tuple(rp.egress_whitelist),
            mounts=tuple(rp.ro_mounts) + tuple(rp.rw_mounts),
            env=env,
            allow_session=rp.allow_session,
            command_denylist=tuple(rp.command_denylist),
            gpu_pool=rp.gpu_pool,
            idle_gpu_release_s=rp.idle_gpu_release_s,
            read_only_root=rp.read_only_root,
            writable_paths=tuple(rp.writable_paths),
            direct_ssh=rp.direct_ssh,
            devices=tuple(rp.devices),
        )
        return ResolvedLease(id=lid, spec=spec, policy=policy, requester=requester,
                             task_id=self.task.task_id, run_id=self.task.run_id)

    def _reject(self, rec: LeaseRecord, reason: str, code: str, *, retryable: bool = False) -> None:
        rec.reject_reason = reason
        rec.transition(LeaseState.REJECTED)
        self.budget.note_rejected(str(rec.id), reason, code)
        raise LeaseRejected(reason, code, retryable=retryable)

    # --------------------------------------------------------- resource limits
    def _occupying_gpu_states(self) -> frozenset:
        """Lease states that count toward concurrent GPU occupancy.

        Includes READY/RUNNING (Dean) plus QUEUED/PROVISIONING so in-flight
        reservations cannot oversubscribe before READY.
        """
        from multivac_rsi.compute.lease import LeaseState

        return frozenset(
            {
                LeaseState.QUEUED,
                LeaseState.PROVISIONING,
                LeaseState.READY,
                LeaseState.RUNNING,
                LeaseState.COLLECTING,
            }
        )

    def active_lease_ids(self) -> list[str]:
        """Leases this gateway holds that have not reached a terminal state."""
        return [str(live.rec.id) for live in list(self._live.values()) if not live.rec.state.terminal]

    def _active_gpu_sum(self, *, only: tuple = (), skip: tuple = ()) -> int:
        """GPUs held by live leases, optionally restricted by lease role.

        ``only`` counts just those roles; ``skip`` leaves them out. With
        neither, every live lease counts — the behaviour every caller that
        does not separate evaluation from work relies on.
        """
        occupy = self._occupying_gpu_states()
        total = 0
        for live in self._live.values():
            if live.rec.state not in occupy:
                continue
            role = live.rec.spec.role
            if only and role not in only:
                continue
            if role in skip:
                continue
            total += max(0, int(live.rec.spec.gpu))
        return total

    def _is_deploy_handover_overlap(self, spec: LeaseSpec) -> bool:
        """True when asking for one more deploy GPU during same-RSI handover.

        Used when ``max_concurrent_gpus < 2``: allows an effective ceiling of
        2 while a previous DEPLOY still occupies one GPU and the next DEPLOY
        requests one GPU. Overlap is keyed by ``rsi_id`` (spec or gateway),
        not merely "already have a DEPLOY". With concurrent=4 this exception
        is usually a no-op (``max(conc, 2) == conc``).
        """
        if spec.role is not Role.DEPLOY:
            return False
        if max(0, int(spec.gpu)) != 1:
            return False
        want = (getattr(spec, "rsi_id", None) or self.rsi_id or "").strip()
        if not want:
            return False  # no rsi_id → no overlap exception; must stay under ceiling
        occupy = self._occupying_gpu_states()
        deploy_held = 0
        other_held = 0
        for live in self._live.values():
            if live.rec.state not in occupy:
                continue
            g = max(0, int(live.rec.spec.gpu))
            if g <= 0:
                continue
            if live.rec.spec.role is Role.DEPLOY:
                have = (getattr(live.rec.spec, "rsi_id", None) or self.rsi_id or "").strip()
                if have != want:
                    return False  # different RSI → not this handover exception
                deploy_held += g
            else:
                other_held += g
        if other_held > 0:
            return False
        return deploy_held == 1

    def _is_heval_score_overlap(self, spec: LeaseSpec) -> bool:
        """True when Host asks for the one HEVAL GPU beside a full ceiling.

        A weights submit scores on a separate 1-GPU HEVAL lease. Two agent
        TRAIN leases already fill ``max_concurrent_gpus=2``, so that request
        was rejected and the run exited with no score. One HEVAL may sit one
        GPU past the configured ceiling. A second HEVAL may not. The platform
        ceiling (``PLATFORM_MAX_CONCURRENT_GPUS``) still holds, and each lease
        is still at most one GPU.
        """
        if spec.role is not Role.HEVAL:
            return False
        if max(0, int(spec.gpu)) != 1:
            return False
        occupy = self._occupying_gpu_states()
        for live in self._live.values():
            if live.rec.state not in occupy:
                continue
            if live.rec.spec.role is not Role.HEVAL:
                continue
            if max(0, int(live.rec.spec.gpu)) > 0:
                return False
        return True

    def _existing_agent_train_id(self) -> str | None:
        """One live agent TRAIN lease that holds a GPU, if any.

        Cap errors name that id so a follow-up can exec it. The host worker
        lease is not a train lease and must not be named here.
        """
        for live in self._live.values():
            if live.rec.state.terminal:
                continue
            if live.rec.spec.role is not Role.TRAIN:
                continue
            if live.resolved.requester is not Requester.AGENT:
                continue
            if max(0, int(live.rec.spec.gpu)) < 1:
                continue
            return str(live.rec.id)
        return None

    def _cap_reason(self, reason: str) -> str:
        existing = self._existing_agent_train_id()
        if not existing:
            return reason
        return f"{reason}; existing_train={existing}"

    def _enforce_resource_limits(self, rec: LeaseRecord, spec: LeaseSpec) -> None:
        """Unified Host ceilings from ``BudgetSpec`` — hard reject, no clamp.

        Default ``max_concurrent_gpus`` is 4 (Dean 2026-09-19). When a run sets
        a lower ceiling (e.g. 1), same-RSI deploy→deploy overlap may briefly
        raise the effective ceiling to ``max(conc, 2)``. Limit stays here —
        not in Kernel / RecursiveSubject / harness main loop.
        """
        budget = self.task.budget
        per = int(getattr(budget, "max_gpu_per_lease", 1))
        conc = int(getattr(budget, "max_concurrent_gpus", 1))
        asked = max(0, int(spec.gpu))
        if asked > per:
            self._reject(
                rec,
                f"max_gpu_per_lease={per} exceeded (asked gpu={asked}); "
                "refuse — no silent clamp",
                "resource_limit",
            )
        cpu_cap = getattr(budget, "max_cpu_per_lease", None)
        if cpu_cap is not None and float(spec.cpu) > float(cpu_cap):
            self._reject(
                rec,
                f"max_cpu_per_lease={cpu_cap:g} exceeded (asked cpu={float(spec.cpu):g}); "
                "refuse — no silent clamp",
                "resource_limit",
            )
        eval_cap = getattr(budget, "max_concurrent_eval_gpus", None)
        if eval_cap is not None and spec.role is Role.HEVAL:
            # Evaluation has its own allowance, so training cannot crowd out
            # the score that measures it. Still a ceiling, not a bypass.
            held = self._active_gpu_sum(only=(Role.HEVAL,))
            ceiling = int(eval_cap)
            limit_name = "max_concurrent_eval_gpus"
            limit_shown = int(eval_cap)
        else:
            # Work leases never count evaluation against themselves once
            # evaluation has an allowance of its own.
            skip = (Role.HEVAL,) if eval_cap is not None else ()
            held = self._active_gpu_sum(skip=skip)
            ceiling = conc
            limit_name = "max_concurrent_gpus"
            limit_shown = conc
            if self._is_deploy_handover_overlap(spec):
                ceiling = max(conc, 2)
            elif eval_cap is None and self._is_heval_score_overlap(spec):
                # One host HEVAL GPU past the run ceiling, never past the
                # platform's (``PLATFORM_MAX_CONCURRENT_GPUS``). Only
                # needed while evaluation shares the work allowance.
                ceiling = min(PLATFORM_MAX_CONCURRENT_GPUS, conc + 1)
        if held + asked > ceiling:
            self._reject(
                rec,
                self._cap_reason(
                    f"{limit_name}={limit_shown} exceeded "
                    f"(held={held} + asked={asked}); refuse — no silent clamp"
                ),
                "resource_limit",
                retryable=held>0 and asked<=ceiling,
            )

    # ---------------------------------------------------------------- request
    def request(self, spec: LeaseSpec, requester: Requester = Requester.AGENT, *, admission_observer=None) -> LeaseId:
        lid = new_lease_id()
        rec = LeaseRecord(id=lid, spec=spec, requester=requester)
        with self._lock:
            access=CURRENT_SERVICE_ACCESS.get()
            if access is not None and (not self._valid_service_access(access) or spec.role.value not in access.owner.roles):
                self._reject(rec,'service cannot request this role','authz')
            # 1. role gating
            if self._research_closed is not None and spec.role not in _OPEN_AFTER_THE_SESSION:
                self._reject(rec, self._research_closed, "policy")
            if requester == Requester.AGENT and spec.role is Role.DEPLOY:
                self._reject(rec, "agent may not request role deploy", "policy")
            if requester == Requester.AGENT and spec.role not in self.task.agent_requestable:
                self._reject(rec, f"agent may not request role {spec.role.value}", "policy")
            if requester == Requester.AGENT and spec.role in self._service_only_roles and access is None:
                self._reject(rec,f"role {spec.role.value} requires an authorized service request",'authz')
            rp = self._policy_for(spec.role)
            if spec.gpu > rp.max_gpu:
                self._reject(rec, f"role {spec.role.value} allows at most {rp.max_gpu} GPU, asked {spec.gpu}", "policy")
            # 1b. Host/Gateway resource ceilings (BudgetSpec) — reject, never clamp.
            self._enforce_resource_limits(rec, spec)
            self.accounting_group.admit(self, rec, spec)
            # 2. budget / quota
            rem = self.budget.remaining()
            past_wall = rem.wall_s <= 0
            if rem.leases <= 0 or (past_wall and not (requester is Requester.HOST and final_protocol_open())):
                self._reject(rec, "budget exhausted", "budget")
            active = sum(1 for l in self._live.values() if not l.rec.state.terminal)
            if active >= self.task.budget.max_concurrent_leases:
                self._reject(
                    rec,
                    self._cap_reason(
                        f"max concurrent leases ({self.task.budget.max_concurrent_leases}) reached"
                    ),
                    "quota",
                    retryable=True,
                )
            # 3. resolve + capability check
            try:
                resolved = self._resolve(lid, spec, requester)
            except BackendError as e:
                rec.transition(LeaseState.QUEUED)
                rec.transition(LeaseState.FAILED)
                self.budget.ledger.record(LedgerKind.INFRA_FAILURE, ref=str(lid), charged=False, note=str(e))
                raise
            why = self._caps.unsupported(resolved)
            if rp.gpu_types and self._caps.gpu_types and not (set(rp.gpu_types) & self._caps.gpu_types):
                why.append(f"task pins gpu types {rp.gpu_types}, backend has {sorted(self._caps.gpu_types)}")
            if why:
                self._reject(rec, "compute backend cannot honour lease: " + "; ".join(why), "capability")
            if admission_observer is not None:
                self._operation_compute_note(admission_observer,{'lease_id':str(lid),'role':spec.role.value,
                    'spec':asdict(spec),'requester':requester.value,'resolved_sha256':resolved_fingerprint(resolved)},'lease_request')
            if past_wall:
                self.budget.ledger.record(LedgerKind.NOTE, ref=str(lid), charged=False,
                    note=FINAL_PROTOCOL_PAST_WALL,
                    data={"protocol": _FINAL_PROTOCOL["reason"], "wall_s_left": rem.wall_s,
                          "role": spec.role.value})
            owner=access.owner if access is not None else None
            if owner is not None:
                self.budget.ledger.record(LedgerKind.NOTE,ref=str(lid),charged=False,note='service resource ownership',
                    data={'service_owner':owner.to_dict(),'resolved_sha256':resolved_fingerprint(resolved)})
            live = _Live(rec=rec, resolved=resolved,service_owner=owner)
            self._live[lid] = live
            rec.transition(LeaseState.QUEUED)
        # 4. provision (outside the global lock)
        with live.lock:
            rec.transition(LeaseState.PROVISIONING)
            # Until the first observation the scheduler has it, so the stretch
            # opens as queue; _observe_phase corrects it on the first status.
            live.phase, live.phase_at = BackendState.PENDING.value, time.monotonic()
            if self._caps.retained_resources and self.retention_journal is not None:
                self._append_retained(live,'admission',{
                    'backend':self._caps.name,'task_id':self.task.task_id,'run_id':self.task.run_id,
                    'spec':asdict(spec),'requester':requester.value,'resolved_sha256':resolved_fingerprint(resolved)})
            # Provisioning can take minutes. A controller that dies inside that
            # window leaves a submitted job and, without this, no record of it.
            self._record_held(live, state="submitting")
            try:
                live.handle = self.backend.provision(resolved)
                self._persist_retained(live)
                # The handle exists now, so from here on a successor can
                # release this lease even if this process never returns.
                self._record_held(live)
                try:
                    self._advance_from_backend(live)
                except BackendObservationError:
                    # The backend accepted the resource and returned a handle.
                    # Return that same lease ID even if its first query failed.
                    pass
            except BackendObservationError:
                # Provision confirmation is uncertain. Retain the original
                # request evidence; no replacement or invented terminal state.
                pass
            except BackendError as e:
                self._fail(live, str(e))
        return lid

    def _advance_from_backend(self, live: _Live) -> BackendState:
        """Map backend status onto the lease state machine (idempotent)."""
        assert live.handle is not None
        try:
            st = self.backend.status(live.handle)
        except BackendError as error:
            self.budget.ledger.record(LedgerKind.NOTE, ref=str(live.rec.id), charged=False,
                note="backend status observation unavailable; lease retained",
                data={"operation":"status", "observation_error_type":type(error).__name__, "lease_retained":True})
            raise BackendObservationError("lease status observation unavailable; query the same lease again") from error
        rec = live.rec
        if rec.state == LeaseState.PROVISIONING:
            self._observe_phase(live, st)
        if rec.state == LeaseState.PROVISIONING and st == BackendState.RUNNING:
            rec.transition(LeaseState.READY)
            live.ready_deadline = rec.state_history[-1][1] + rec.spec.timeout_s
            live.phase, live.phase_at = None, None
            self._persist_retained(live)
            self._record_held(live)
        elif st in (BackendState.PREEMPTED, BackendState.GONE) and not rec.state.terminal:
            self._fail(live, f"backend reports {st.value}")
        elif st == BackendState.EXITED and rec.state == LeaseState.PROVISIONING:
            # A unit that exited before it was ever usable will not become
            # usable. Without this branch the lease stayed PROVISIONING with
            # its open phase ``exited``, which neither the queue bound
            # (PENDING) nor the boot bound (STARTING) reads, so nothing failed
            # it: acc11o-1126a's heval lease-3f6ead4b12b5 went pending ->
            # starting -> exited and waited out its caller's 7200 s, and the
            # run ended at 8 of its 30 attempts. Failed here, it is an
            # infra_failure that ``request_ready`` replaces away from the node.
            self._fail(live, "backend reports exited before the lease was ready")
        elif (st == BackendState.EXITED and rec.state in (LeaseState.READY, LeaseState.RUNNING)
              and getattr(self._caps, "bounded_placeholder", False)):
            self._expire_placeholder(live)
        return st

    def _expire_placeholder(self, live: _Live) -> None:
        """The unit's bounded placeholder ran out: the lease expired.

        Such a unit runs nothing of its own (multivac_rsi.compute.placeholder), so
        exiting while held means its lifetime ended. That is the same outcome
        as the gateway's own deadline -- TIMEOUT, held time billed, nothing
        restarted -- and not an infrastructure failure to retry.
        """
        rec = live.rec
        self._close_interactive(live)
        usage = None
        try:
            if live.handle:
                usage = self._destroy(live).usage
        except BackendError:
            pass
        rec.transition(LeaseState.TIMEOUT)
        self._receipt(live, infra_failure=False, usage=usage)
        self.budget.ledger.record(LedgerKind.NOTE, ref=str(rec.id), charged=False,
            note="unit exited on its own: its bounded placeholder ended, lease expired",
            data={"operation": "placeholder_expired", "final_state": LeaseState.TIMEOUT.value})

    def _destroy(self, live: _Live):
        """Destroy the unit and say so in the ledger when the scheduler did not confirm it.

        A report whose final state is not GONE means the backend could not
        see the unit stop. The lease still ends here -- the run is done with
        it -- but the unit may be holding its cards, so leave the operator a
        record that names it rather than letting the lease read as cleanly
        released.
        """
        try:
            report = self.backend.destroy(live.handle)
        except BackendError:
            # The unit may still be there; the held record must say so rather
            # than being dropped as if this run had let go of it.
            live.release_state = "unconfirmed"
            raise
        try:
            final = BackendState(getattr(report, "final_state", BackendState.GONE))
        except ValueError:
            final = None
        # Whatever the caller does next, the held record must be able to say
        # whether anyone confirmed this unit stopped.
        live.release_state = final.value if final is not None else "unconfirmed"
        if final is not None and final is not BackendState.GONE:
            self.budget.ledger.record(
                LedgerKind.NOTE, ref=str(live.rec.id), charged=False,
                note=(f"release unconfirmed: the scheduler still shows {live.handle} as "
                      f"{final.value}; it may be holding its resources -- stop it by hand"),
                data={"operation": "release_unconfirmed", "handle": str(live.handle),
                      "final_state": final.value, "role": live.rec.spec.role.value})
        return report

    def placement_timeout_s(self, role: Role | str, *, gpu: float = 0) -> float:
        """Seconds a lease of ``role`` may wait to be placed (unit > run > site > default).

        ``gpu`` is the cards the lease asks for. :data:`GPU_ROLES` names four
        roles, and ``deploy`` -- the served model both layers of a layered run
        talk to -- is not one of them, so the service that an OSWorld run
        cannot start without was bounded by the half hour meant for a lease
        that holds no device. The reason the GPU bound is longer is about the
        queue a card waits in, not about the role's name, so a lease that holds
        a card gets it.
        """
        from multivac_rsi.placement import placement_timeout_for
        role = Role(role).value
        wants_card = role in GPU_ROLES or (gpu or 0) > 0
        default = GPU_ROLE_PLACEMENT_TIMEOUT_S if wants_card else DEFAULT_PLACEMENT_TIMEOUT_S
        return placement_timeout_for(self._placement_levels, role, default)

    def lease_readiness_timeout_s(self, lid: LeaseId, requester: Requester = Requester.HOST) -> float:
        """Configured readiness window (placement + provisioning) for ``lid``, or 0.0 when disabled."""
        live = self._live_of(lid)
        self._authorize(live, requester, op="wait")
        placement = self.placement_timeout_s(live.rec.spec.role, gpu=live.rec.spec.gpu)
        if placement <= 0:
            return 0.0
        return float(placement + self._provisioning_timeout_s)

    def _scheduler_reason(self, live: _Live) -> str | None:
        """The scheduler's own last word on why the unit is not placed, when the backend has one.

        Optional (``scheduler_reason``; scheduler devices read cluster events).
        Never raises: it only labels the record.
        """
        reason_of = getattr(self.backend, "scheduler_reason", None) if live.handle else None
        if not callable(reason_of):
            return None
        try:
            reason = reason_of(live.handle)
        except Exception:  # noqa: BLE001 - a label, never a failure of its own
            return None
        if not isinstance(reason, str) or not reason.strip():
            return None
        return reason.strip()[:_SCHEDULER_REASON_CHARS]

    def _expire_placement(self, live: _Live, message: str, *, waited_s: float, bound_s: float) -> None:
        """Stop a lease the scheduler never placed, confirm its release, and record why.

        The scheduler's reason is read before the unit is stopped, because a
        stopped job's events no longer say why it was waiting. The lease ends
        FAILED (nothing ran on it, nothing is billed), but unlike a lease that
        failed it is not replaced (``request_ready``): a fresh submission would
        wait in the same queue. ``wait`` raises :class:`PlacementTimeout`, and
        the run ends with ``stop: placement_timeout`` (``multivac_rsi.run_config``).
        """
        rec = live.rec
        reason = self._scheduler_reason(live)
        handle = str(live.handle) if live.handle else None
        self._fail(live, message)
        detail = {"lease_id": str(rec.id), "role": rec.spec.role.value, "label": rec.spec.label,
                  "gpu": rec.spec.gpu, "handle": handle, "waited_s": round(float(waited_s), 3),
                  "bound_s": float(bound_s), "scheduler_reason": reason,
                  "release_final_state": live.release_state,
                  "release_confirmed": live.release_state in (BackendState.GONE.value, "no_unit")}
        live.placement_timeout = detail
        self.budget.ledger.record(LedgerKind.NOTE, ref=str(rec.id), charged=False,
                                  note="placement timeout", data={"operation": "placement_timeout", **detail})

    def _fail(self, live: _Live, reason: str) -> None:
        rec = live.rec
        if rec.state.terminal:
            return
        if rec.state in (LeaseState.READY, LeaseState.RUNNING):
            rec.transition(LeaseState.COLLECTING)
        try:
            if live.handle:
                report = self._destroy(live)
                usage = report.usage
                final = getattr(report, "final_state", None)
                live.release_state = str(getattr(final, "value", final) or BackendState.GONE.value)
            else:
                usage, live.release_state = None, "no_unit"
        except BackendError:
            usage, live.release_state = None, "unconfirmed"
        live.failure_reason = reason
        node = self._placement(live)
        rec.transition(LeaseState.FAILED)
        self._receipt(live, infra_failure=True, usage=usage)
        # The zero-cost diagnostic keeps its exact shape -- uncharged, no data --
        # because that shape is what ``Budget._is_infra_diagnostic`` and run
        # nodes recognise; a data field would make it count as a second lease.
        # Who failed, where and why goes on the note beside it, so a reader can
        # map the lease to the scheduler's job and node without the backend log.
        self.budget.ledger.record(LedgerKind.INFRA_FAILURE, ref=str(rec.id), charged=False, note=reason)
        self.budget.ledger.record(LedgerKind.NOTE, ref=str(rec.id), charged=False,
            note="lease failure", data={
                "operation": "lease_failed", "lease_id": str(rec.id), "role": rec.spec.role.value,
                "label": rec.spec.label, "handle": str(live.handle) if live.handle else None,
                "node": node, "became_ready": any(state in (LeaseState.READY, LeaseState.RUNNING)
                                                  for state, _at in rec.state_history),
                "backend_reason": str(reason)[:_FAILURE_REASON_CHARS]})

    def _placement(self, live: _Live) -> str | None:
        """The node the scheduler placed this lease's unit on, when the backend says.

        Optional (``node_of``); a backend that cannot tell, or a unit the
        scheduler never placed, gives None. Never raises: it only labels.
        """
        if live.node is None and live.handle is not None:
            node_of = getattr(self.backend, "node_of", None)
            if callable(node_of):
                try:
                    found = node_of(live.handle)
                except Exception:  # noqa: BLE001 - a label, never a failure of its own
                    found = None
                live.node = str(found) if found else None
        return live.node

    def _live_of(self, lid: LeaseId) -> _Live:
        for candidate in lease_lookup_ids(str(lid)):
            live = self._live.get(LeaseId(candidate))
            if live is not None:
                return live
        raise KeyError(f"unknown or rejected lease {lid}")

    def add_path_sandbox_root(self, root: str | Path) -> None:
        """Allow agent put/get host paths under ``root`` (resolved)."""
        p = Path(root).resolve()
        p.mkdir(parents=True, exist_ok=True)
        if p not in self._path_sandbox_roots:
            self._path_sandbox_roots.append(p)

    def _authorize(self, live: _Live, requester: Requester, *, op: str) -> None:
        """Enforce lease ownership for subsequent ops.

        Agent gate / ``ComputeClient(Requester.AGENT)`` may only touch leases
        whose ``requester`` was AGENT at request time. Host HEVAL/JUDGE leases
        are unreachable even if the opaque id leaks. Host clients are ungated.
        """
        if requester is Requester.HOST:
            return
        access=CURRENT_SERVICE_ACCESS.get()
        if live.service_owner is not None:
            if not self._valid_service_access(access) or access.owner!=live.service_owner:
                raise LeaseRejected(f'{op} requires the owning service access','authz')
        elif access is not None:
            raise LeaseRejected(f'{op} cannot use an unowned service resource','authz')
        if live.rec.requester is not Requester.AGENT:
            raise LeaseRejected(
                f"agent may not {op} lease {live.rec.id} "
                f"(owner={live.rec.requester.value}, role={live.rec.spec.role.value})",
                "authz",
            )
        # Belt: sealed roles are never operable via the agent path.
        # DEPLOY is platform-owned (HOST requester); model cannot release it.
        if live.rec.spec.role in (Role.HEVAL, Role.JUDGE, Role.AGENT, Role.DEPLOY):
            raise LeaseRejected(
                f"agent may not {op} sealed role lease {live.rec.id} "
                f"(role={live.rec.spec.role.value})",
                "authz",
            )

    def _ensure_sandboxed_host_path(
        self, path: str | Path, requester: Requester, *, op: str
    ) -> Path:
        """Resolve ``path``; agent callers must stay under sandbox roots."""
        p = Path(path).expanduser().resolve()
        if requester is Requester.HOST:
            return p
        # Denials override allow roots, including a directory copy containing
        # private descendants. Adding a broad root must not expose control data.
        def reject_protected(candidate: Path) -> None:
            for protected in self._protected_host_paths:
                if candidate == protected or protected in candidate.parents or candidate in protected.parents:
                    raise LeaseRejected(f"{op} cannot access Host control paths", "authz")

        reject_protected(p)
        roots = list(self._path_sandbox_roots)
        # Unit staging dirs (local/mock backends expose ``.root``).
        broot = getattr(self.backend, "root", None)
        if broot is not None:
            roots.append(Path(broot).resolve())
        for root in roots:
            try:
                p.relative_to(root)
                if p.is_dir():
                    for item in p.rglob("*"):
                        if item.is_symlink() or getattr(item, "is_junction", lambda: False)():
                            target = item.resolve()
                            reject_protected(target)
                            if not any(target == allowed or allowed in target.parents for allowed in roots):
                                raise LeaseRejected(f"{op} directory contains a link outside sandbox", "authz")
                return p
            except ValueError:
                continue
        raise LeaseRejected(
            f"{op} host path outside sandbox: {p} (allowed under {', '.join(str(r) for r in roots) or '∅'})",
            "authz",
        )

    def _require_ready(self, live: _Live) -> Handle:
        self._enforce_timeout(live)
        if live.retention_failed:raise BackendObservationError('compute recovery publication failed; execution remains blocked')
        if live.rec.state not in (LeaseState.READY, LeaseState.RUNNING):
            raise RuntimeError(f"lease {live.rec.id} is {live.rec.state.value}, not READY")
        assert live.handle is not None
        return live.handle

    # ------------------------------------------------------------------- wait
    def _adaptive_poll_delay_s(
        self,
        live: _Live,
        *,
        now: float,
        deadline: float,
        observed: BackendState | None,
        explicit_poll_s: float | None,
    ) -> float:
        """Compute the next wait() sleep clamped to deadlines and timeout bounds."""
        remaining = max(0.0, deadline - now)
        cap_s = remaining
        with live.lock:
            created_monotonic = live.created_monotonic if live.created_monotonic is not None else now
            rec = live.rec
            if rec.state == LeaseState.PROVISIONING:
                if live.phase == BackendState.PENDING.value:
                    bound = self.placement_timeout_s(rec.spec.role, gpu=rec.spec.gpu)
                    if bound > 0:
                        spent = float(live.phase_seconds.get(BackendState.PENDING.value, 0.0))
                        if live.phase_at is not None:
                            spent += now - live.phase_at
                        cap_s = min(cap_s, max(0.0, bound - spent) + 1e-6)
                elif live.phase == BackendState.STARTING.value:
                    bound = self._provisioning_timeout_s
                    if bound > 0:
                        spent = float(live.phase_seconds.get(BackendState.STARTING.value, 0.0))
                        if live.phase_at is not None:
                            spent += now - live.phase_at
                        cap_s = min(cap_s, max(0.0, bound - spent) + 1e-6)
            if live.ready_deadline is not None and not rec.state.terminal:
                until_ready = float(live.ready_deadline) - now
                if until_ready > 0.0 or not live.service_inflight:
                    cap_s = min(cap_s, max(0.0, until_ready) + 1e-6)

        if explicit_poll_s is not None:
            return min(max(0.0, float(explicit_poll_s)), cap_s)

        caps = self.backend.capabilities()
        raw_min = getattr(caps, "status_poll_min_s", 0.05)
        raw_max = getattr(caps, "status_poll_max_s", raw_min)
        try:
            min_s = float(raw_min)
        except (TypeError, ValueError):
            min_s = 0.05
        if not (math.isfinite(min_s) and min_s > 0.0):
            min_s = 0.05
        try:
            max_s = float(raw_max)
        except (TypeError, ValueError):
            max_s = min_s
        if not (math.isfinite(max_s) and max_s >= min_s):
            max_s = min_s

        if max_s <= min_s:
            delay = min_s
        else:
            elapsed_s = max(0.0, now - created_monotonic)
            if observed == BackendState.STARTING:
                base = min(max(min_s, 2.0), max_s) if elapsed_s < 30.0 else min(max(min_s, 5.0), max_s)
                delay = base * (0.9 + 0.2 * random.random())
                delay = min(max(delay, min_s), max_s, max(min_s, 5.0))
            else:
                if elapsed_s < 30.0:
                    base = min_s
                elif elapsed_s < 180.0:
                    base = min(max(min_s, 5.0), max_s)
                elif elapsed_s < 600.0:
                    base = min(max(min_s, 15.0), max_s)
                else:
                    base = max_s
                delay = base * (0.9 + 0.2 * random.random())
                delay = min(max(delay, min_s), max_s)
        return min(delay, cap_s)

    def wait(
        self,
        lid: LeaseId,
        until: str = "READY",
        timeout_s: float = 3600,
        poll_s: float | None = None,
        requester: Requester = Requester.HOST,
    ) -> LeaseState:
        """Block until ``until`` or raise.

        Success returns ``READY``/``RUNNING`` (for ``until="READY"``) or the
        post-exit state (for ``until="DONE"``).

        Terminal failure before the target (``FAILED`` / ``REJECTED`` /
        ``TIMEOUT`` / ``KILLED`` / ``RELEASED``) raises ``RuntimeError`` —
        callers must not treat a silent return as success. Poll timeout also
        raises (does not return the last non-ready state).
        """
        live = self._live_of(lid)
        self._authorize(live, requester, op="wait")
        deadline = time.monotonic() + timeout_s
        last_observation_error = None
        while True:
            with live.lock:
                self._enforce_timeout(live)
                observed = None
                last_observation_error = None
                if not live.rec.state.terminal and live.handle is not None:
                    try:
                        observed = self._advance_from_backend(live)
                    except BackendObservationError as error:
                        last_observation_error = error
                self._enforce_timeout(live)
                st = live.rec.state
                if last_observation_error is None and until == "READY" and st in (LeaseState.READY, LeaseState.RUNNING):
                    return st
                if until == "DONE" and live.handle is not None and observed == BackendState.EXITED:
                    if st in (LeaseState.READY, LeaseState.RUNNING) or st == LeaseState.TIMEOUT:
                        # TIMEOUT here is the placeholder expiring: the unit is done.
                        return st
                if st.terminal and live.placement_timeout is not None:
                    detail = dict(live.placement_timeout)
                    raise PlacementTimeout(
                        f"lease {lid} reached terminal state {st.value} before {until}: it was not "
                        f"placed within {detail['bound_s']:g}s (role={detail['role']}) and was stopped",
                        lease_id=str(live.rec.id), state=st.value, reason=live.failure_reason,
                        handle=str(live.handle) if live.handle else None, node=None, detail=detail)
                if st.terminal and until != "READY":
                    raise RuntimeError(
                        f"lease {lid} reached terminal state {st.value} before {until}"
                    )
                if st.terminal:
                    raise LeaseNotReady(
                        f"lease {lid} reached terminal state {st.value} before {until}",
                        lease_id=str(live.rec.id), state=st.value, reason=live.failure_reason,
                        handle=str(live.handle) if live.handle else None,
                        node=self._placement(live))
            now = time.monotonic()
            if now >= deadline:
                st = live.rec.state
                if last_observation_error is not None:
                    raise BackendObservationError("wait deadline reached without observing lease status; same lease retained") from last_observation_error
                raise TimeoutError(
                    f"lease {lid} wait until={until} timed out after {timeout_s:g}s "
                    f"(state={st.value})"
                )
            sleep_s = self._adaptive_poll_delay_s(
                live,
                now=now,
                deadline=deadline,
                observed=observed,
                explicit_poll_s=poll_s,
            )
            if sleep_s > 0:
                time.sleep(sleep_s)

    #: Seconds between a lease that failed before READY and the fresh one asked
    #: for in its place, times the retry's number. A scheduler blip (the
    #: admission webhook timing out) clears in seconds; this is not a queue.
    lease_retry_backoff_s = 10.0

    def request_ready(self, spec: LeaseSpec, requester: Requester = Requester.HOST, *,
                      timeout_s: float = 3600, retries: int | None = None) -> LeaseId:
        """Request a lease and wait until it is READY, replacing one that fails first.

        A lease that FAILED before READY ran nothing and is not billed (it is
        an ``infra_failure``), so it is released and a fresh lease is
        requested in its place, up to ``retries`` times (the task's
        ``lease_ready_retries``, default :data:`DEFAULT_LEASE_READY_RETRIES`).
        When the failed lease had been placed on a node and the backend can
        steer away from one (``avoid_node``), the next submission avoids it.

        Only that failure is retried. A refusal (``LeaseRejected``), a wait
        that timed out while the lease was still coming up, or an observation
        error is raised at once, and the lease is released. When every attempt
        failed the last :class:`LeaseNotReady` is raised, carrying
        ``attempts`` and ``failed_leases``.
        """
        attempts = (self.lease_ready_retries if retries is None else int(retries)) + 1
        failed: list[str] = []
        for attempt in range(1, attempts + 1):
            lid = self.request(spec, requester)
            try:
                try:
                    self.wait(lid, "READY", timeout_s, requester=requester)
                except TimeoutError as timed_out:
                    # This is the *final* deadline -- only ``request_ready``
                    # knows that; ``wait`` is also polled in slices by callers
                    # that wait on (``readiness.wait_compute_ready``), so its
                    # own TimeoutError stays what it is.
                    raise self._ready_deadline_passed(lid, timeout_s) from timed_out
                return lid
            except LeaseNotReady as error:
                failed.append(error.lease_id)
                self._release_quietly(lid, requester)
                replaceable = (error.state == LeaseState.FAILED.value
                               or (isinstance(error, ReadyDeadlinePassed) and error.placed))
                if isinstance(error, PlacementTimeout) or not replaceable:
                    # A placement timeout is not replaced either: a fresh
                    # submission would wait in the same queue -- nor is a lease
                    # whose deadline came while it was still queued, for the
                    # same reason.
                    # KILLED, TIMEOUT, REJECTED: somebody ended it on purpose
                    # (a controller stop, research closing, its own deadline);
                    # a replacement would undo that rather than recover.
                    error.attempts, error.failed_leases = attempt, list(failed)
                    raise
                avoided = self._avoid_node(error.node)
                if attempt >= attempts:
                    error.attempts, error.failed_leases = attempt, list(failed)
                    raise
                self.budget.ledger.record(LedgerKind.NOTE, ref=error.lease_id, charged=False,
                    note="lease failed before READY; requesting a fresh lease", data={
                        "operation": "lease_ready_retry", "failed_lease": error.lease_id,
                        "cause": ("ready_deadline" if isinstance(error, ReadyDeadlinePassed)
                                  else "failed"),
                        "attempt": attempt, "attempts": attempts, "role": spec.role.value,
                        "label": spec.label, "handle": error.handle, "node": error.node,
                        "avoiding_node": avoided})
                time.sleep(self.lease_retry_backoff_s * attempt)
            except BaseException:
                self._release_quietly(lid, requester)
                raise
        raise AssertionError("unreachable")  # pragma: no cover

    def _ready_deadline_passed(self, lid: LeaseId, timeout_s: float) -> ReadyDeadlinePassed:
        """The lease's identity and phase at the moment its caller stopped waiting."""
        live = self._live_of(lid)
        with live.lock:
            state, phase = live.rec.state.value, live.phase
            node = self._placement(live)
            handle = str(live.handle) if live.handle else None
            reason = live.failure_reason
        placed = phase is not None and phase != BackendState.PENDING.value
        return ReadyDeadlinePassed(
            f"lease {lid} was not READY within its caller's {timeout_s:g}s "
            f"(state={state}, backend phase={phase})",
            lease_id=str(lid), state=state, reason=reason, handle=handle, node=node,
            deadline_s=timeout_s, phase=phase, placed=placed)

    def _release_quietly(self, lid: LeaseId, requester: Requester) -> None:
        try:
            self.release(lid, requester)
        except Exception:  # noqa: BLE001 - the original failure is the one to report
            pass

    def _avoid_node(self, node: str | None) -> bool:
        """Ask the backend to place later units elsewhere; whether it agreed."""
        avoid = getattr(self.backend, "avoid_node", None) if node else None
        if not callable(avoid):
            return False
        try:
            return bool(avoid(node))
        except Exception:  # noqa: BLE001 - steering is best effort, never a failure
            return False

    def _observe_phase(self, live: _Live, st: BackendState) -> None:
        """Credit the time since the last observation to the phase it was in.

        One PROVISIONING state covers the scheduler's queue and the pod coming
        up, and only the backend can tell them apart: BackendState.PENDING is
        documented as the queue and STARTING as image pull and container
        create. Keeping them apart is what lets a failure say which it was.
        ac001-val-ai4ai-double-20261107c reported provisioning_s 1802.5 and
        nothing else, so a run that may only have been waiting for a busy pool
        is indistinguishable from one whose image would never boot.

        A backend that reports neither -- some backends map an unrecognised state to
        PENDING -- is credited as queue, which is the generous side.
        """
        now = time.monotonic()
        if live.phase is not None and live.phase_at is not None:
            live.phase_seconds[live.phase] = (live.phase_seconds.get(live.phase, 0.0)
                                              + (now - live.phase_at))
        live.phase, live.phase_at = st.value, now

    def _phase_spent(self, live: _Live, phase: str) -> float:
        """Seconds the lease has spent in one phase, open span included."""
        spent = float(live.phase_seconds.get(phase, 0.0))
        if live.phase == phase and live.phase_at is not None:
            spent += time.monotonic() - live.phase_at
        return spent

    def _enforce_timeout(self, live: _Live) -> None:
        rec = live.rec
        if rec.state == LeaseState.PROVISIONING:
            # A lease that never became usable delivered nothing, so this is an
            # infrastructure failure and not a TIMEOUT: TIMEOUT bills held time,
            # and nothing was ever held. Power cannot detect this either -- a CPU
            # lease has no device to read, and a GPU was never attached.
            #
            # Queue and boot are bounded apart because they fail for different
            # reasons and the message has to say which: a full pool is not a
            # broken image, and one of them is worth waiting out.
            queue_s = self._phase_spent(live, BackendState.PENDING.value)
            boot_s = self._phase_spent(live, BackendState.STARTING.value)
            for placing, spent, bound, what in (
                    (True, queue_s, self.placement_timeout_s(rec.spec.role, gpu=rec.spec.gpu),
                     "waiting for a machine"),
                    (False, boot_s, self._provisioning_timeout_s, "coming up")):
                if bound > 0 and spent > bound:
                    live.phase, live.phase_at = None, None
                    message = (f"role={rec.spec.role.value} never became ready: {spent:.0f}s "
                               f"{what} is past the {bound:g}s bound "
                               f"(queue {queue_s:.0f}s, coming up {boot_s:.0f}s)")
                    if placing:
                        self._expire_placement(live, message, waited_s=queue_s, bound_s=bound)
                    else:
                        self._fail(live, message)
                    return
        if live.ready_deadline is not None and not rec.state.terminal and time.monotonic() > live.ready_deadline:
            if live.service_inflight:
                # The wall ran out while a bound Driver service is mid-request.
                # Refuse the next one and come back on the next sweep: a request
                # cut here settles as uncertain and takes the ending with it,
                # and the lifecycle lock deferred exactly this -- a sweep could
                # not take the lock while a request held it. The overrun is
                # bounded by the requests already admitted, as it was then.
                live.service_draining = True
                # Tell the queue, but do not block for the lock to do it: nine
                # of this function's ten call sites hold the lease's lifecycle
                # lock and `_require_ready` does not, and `notify_all` on a
                # condition whose lock the caller does not hold is a
                # RuntimeError -- which would reach `ssh_grant` and
                # `open_ssh_tunnel` (through `_ssh_state`, which yields without
                # the lock) as an error neither path handles, with the flag
                # above already set. Blocking here is what this whole branch
                # stands in for ("a sweep could not take the lock while a
                # request held it"), so a lock someone else holds means the
                # queue learns at the next retirement, as it did before this
                # notify existed. The lock is an RLock, so the nine callers
                # that hold it re-enter and still wake their waiters.
                if live.lock.acquire(blocking=False):
                    try:
                        live.service_slots.notify_all()
                    finally:
                        live.lock.release()
                return
            self._close_interactive(live)
            usage = None
            try:
                if live.handle:
                    usage = self._destroy(live).usage
            except BackendError:
                pass
            rec.transition(LeaseState.TIMEOUT)  # READY/RUNNING -> TIMEOUT; held time is billed
            self._receipt(live, infra_failure=False, usage=usage)

    # ------------------------------------------------------------------- exec
    def _exec_timeout_s(self, live: "_Live", timeout_s: int) -> int:
        """Cap exec wall by lease ready_deadline without inventing a 1s run (H3).

        Old ``max(1, int(remaining))`` crushed nearly-exhausted (or float<1)
        walls to a useless 1s SSH/exec — matches outer ``ssh timed out after 1s``
        (distinct from Codex ``timed out after 1 seconds`` / H1). Healthy
        agent_cpu leases with ``timeout_s=3600`` keep a long exec budget after
        a ~40s READY wait. If remaining wall is under 1s, fail clearly.
        """
        try:
            want = int(timeout_s)
        except (TypeError, ValueError) as e:
            raise ValueError(f"exec timeout_s must be int-like, got {timeout_s!r}") from e
        if want < 1:
            raise ValueError(
                f"exec timeout_s must be >= 1 (got {want}); "
                "refusing to crush into a 1s SSH/exec wall"
            )
        if live.ready_deadline is None:
            return want
        remaining = float(live.ready_deadline) - time.monotonic()
        if remaining < 1.0:
            raise RuntimeError(
                f"lease {live.rec.id} wall exhausted before exec "
                f"(remaining={remaining:.3f}s < 1s); refuse 1s crush — "
                "extend LeaseSpec.timeout_s or exec sooner after READY"
            )
        rem_s = int(remaining)  # floor; remaining>=1 so rem_s>=1
        if rem_s < 1:
            rem_s = 1
        return min(want, rem_s)

    def _outlive_backend_error(self, live: "_Live", op: str, error: BackendError, resend=None,
                               resend_if=None):
        """Whether ``live`` survived ``error`` from one backend call; see ``DEFAULT_TRANSIENT_RETRY_ATTEMPTS``.

        Returns ``resend()``'s value when it was sent again and succeeded.
        With ``resend_if``, the call is sent again only while the current error
        satisfies it (``_not_dispatched`` for exec and upload).
        Raises ``error`` (the last one) with the lease kept when the unit was
        seen alive and the call is not one to send again, or when it was seen
        alive at the last query and every resend failed; fails the lease and
        raises when the unit was seen gone or no query answered in time.
        """
        deadline = time.monotonic() + self._transient_retry_total_s
        if live.ready_deadline is not None:
            deadline = min(deadline, live.ready_deadline)
        delay, queries, seen = self._transient_retry_first_delay_s, 0, None
        while queries < self._transient_retry_attempts:
            if queries:
                wait = min(delay, deadline - time.monotonic())
                if wait <= 0:
                    break
                time.sleep(wait)
                delay *= 2
            queries += 1
            try:
                seen = self.backend.status(live.handle)
            except BackendError as unobserved:
                seen = "unobserved: " + str(unobserved)[:200]
                continue
            if seen in _UNIT_GONE:
                break
            if resend is None or (resend_if is not None and not resend_if(error)):
                self._note_transient(live, op, error, queries, "kept: the call was not sent again")
                raise error
            try:
                value = resend()
            except BackendError as again:
                error = again
                continue
            self._note_transient(live, op, error, queries, "recovered: sent again")
            return value
        if resend is not None and isinstance(seen, BackendState) and seen not in _UNIT_GONE:
            self._note_transient(live, op, error, queries, "kept: sent again, every attempt failed")
            raise error
        reason = str(error)
        if queries:
            state = getattr(seen, "value", seen)
            reason += f" (after {queries} status queries; last: {state})"
        self._fail(live, reason)
        raise error

    @staticmethod
    def _not_dispatched(error: BaseException) -> bool:
        """True only when the backend marked ``error`` as raised before the call left the Host."""
        return getattr(error, "dispatched", None) is False

    def _note_transient(self, live, op, error, queries, outcome):
        self.budget.ledger.record(LedgerKind.NOTE, ref=str(live.rec.id), charged=False,
                                  note="lease outlived a backend error",
                                  data={"op": op, "error": str(error)[:_FAILURE_REASON_CHARS],
                                        "status_queries": queries, "outcome": outcome})

    def exec(
        self,
        lid: LeaseId,
        argv: list[str],
        timeout_s: int,
        env: Mapping[str, str] | None = None,
        requester: Requester = Requester.HOST,
        inactivity_timeout_s: int = 0,
    ) -> ExecResult:
        live = self._live_of(lid)
        self._authorize(live, requester, op="exec")
        with live.lock:
            if live.execution_tracker is not None:
                for identifier in live.execution_requests:
                    if not live.execution_tracker.observe(identifier).terminal:
                        raise LeaseRejected('lease has an active tracked execution; observe it instead','state')
            h = self._require_ready(live)
            merged = self._merge_env(live.resolved.policy.env, env or {})
            if live.rec.state == LeaseState.READY:
                live.rec.transition(LeaseState.RUNNING)
            effective = self._exec_timeout_s(live, timeout_s)
            quiet = max(0, int(inactivity_timeout_s or 0))
            if quiet and not self.backend.capabilities().exec_inactivity_bound:
                # Refused here rather than dropped: a caller that asked for a
                # progress deadline and silently did not get one would wait the
                # whole wall on a unit that stopped working, which is the
                # failure this argument exists to end.
                raise LeaseRejected(
                    f"backend {self.backend.capabilities().name} does not declare "
                    f"exec_inactivity_bound, so it cannot apply an inactivity deadline",
                    "capability")
            live.untracked_active=True
            self._persist_retained(live)
            try:
                res = (self.backend.exec(h, argv, merged, effective, inactivity_timeout_s=quiet)
                       if quiet else self.backend.exec(h, argv, merged, effective))
            except BackendError as e:
                def again():
                    wall = self._exec_timeout_s(live, timeout_s)
                    return (self.backend.exec(h, argv, merged, wall, inactivity_timeout_s=quiet)
                            if quiet else self.backend.exec(h, argv, merged, wall))
                try:
                    res = self._outlive_backend_error(live, "exec", e, resend=again,
                                                      resend_if=self._not_dispatched)
                finally:
                    if not live.rec.state.terminal:
                        if live.rec.state == LeaseState.RUNNING:
                            live.rec.transition(LeaseState.READY)
                        live.untracked_active = False
                        self._persist_retained(live)
            if live.rec.state == LeaseState.RUNNING:
                live.rec.transition(LeaseState.READY)
            live.untracked_active=False
            self._persist_retained(live)
            return res

    @staticmethod
    def _tracked_execution_running(live) -> bool:
        """True when a tracked execution on ``live`` has not been observed terminal."""
        tracker = live.execution_tracker
        if tracker is None:
            return False
        return any(not (entry.get('observation') is not None and entry['observation'].terminal)
                   for entry in tracker._requests.values())

    def require_tracked_execution(self):
        if self._caps.tracked_executions is not True or any(not callable(getattr(self.backend,name,None))
                for name in ('begin_execution','lookup_execution','observe_execution','cancel_execution')):
            raise LeaseRejected('configured service requires tracked execution support','capability')

    def execution_poll_delay(self,lid,requested,requester=Requester.HOST):
        if type(requested) not in (int,float) or not math.isfinite(requested) or requested<=0:
            raise ValueError('execution poll delay must be finite and positive')
        live=self._live_of(lid);self._authorize(live,requester,op='exec')
        with live.lock:
            self._enforce_timeout(live)
            if live.rec.state.terminal:raise LeaseRejected('execution lease is terminal','state')
            if live.ready_deadline is None:raise LeaseRejected('execution lease is not ready','state')
            return max(0,min(requested,live.ready_deadline-time.monotonic()))

    def _operation_compute_note(self,observer,payload,phase):
        from multivac_rsi.operation_compute import ComputeEvidenceLink
        link=observer(payload)
        if (not isinstance(link,ComputeEvidenceLink) or link.lease_id!=payload['lease_id']
            or link.phase!=phase or link.request_id!=payload.get('request_id')):
            raise ValueError('operation compute observer returned a different identity')
        self.budget.ledger.record(LedgerKind.NOTE,ref=payload['lease_id'],charged=False,
            note='operation compute binding',data={'operation_compute':link.to_dict()})

    def begin_execution(self,lid,request_id,argv,timeout_s,env=None,requester=Requester.HOST,*,execution_observer=None):
        live=self._live_of(lid);self._authorize(live,requester,op='exec')
        if not self._caps.tracked_executions:raise LeaseRejected('backend does not support tracked execution identities','capability')
        with live.lock:
            resource=self._require_ready(live)
            merged=self._merge_env(live.resolved.policy.env,env or {})
            requested=ExecutionRequest(request_id,tuple(argv),merged,timeout_s)
            if live.execution_tracker is None:live.execution_tracker=TrackedExecutions(self.backend,resource)
            original=live.execution_requests.get(request_id)
            if original is not None:
                if original['semantic_sha256']!=requested.sha256:raise LeaseRejected('execution identity binds different inputs','policy')
                if original['request'] is None:live.execution_tracker.observe(request_id)
                else:live.execution_tracker.begin(original['request'])
            else:
                for identifier in live.execution_requests:
                    if not live.execution_tracker.observe(identifier).terminal:
                        raise LeaseRejected('lease already has an active tracked execution','state')
                effective=self._exec_timeout_s(live,timeout_s)
                execution=ExecutionRequest(request_id,tuple(argv),merged,effective)
                live.execution_requests[request_id]={'semantic_sha256':requested.sha256,'request':execution}
                if execution_observer is not None:
                    try:self._operation_compute_note(execution_observer,{'lease_id':str(lid),'request_id':request_id,
                        'semantic_sha256':requested.sha256,'request_sha256':execution.sha256},'execution_request')
                    except Exception:
                        live.retention_failed=True
                        raise
                self.budget.ledger.record(LedgerKind.NOTE,ref=str(lid),charged=False,note='tracked execution requested',
                    data={'request_id':request_id,'request_sha256':execution.sha256,'semantic_sha256':requested.sha256})
                if live.rec.state==LeaseState.READY:live.rec.transition(LeaseState.RUNNING)
                live.execution_tracker.prepare(execution)
                self._persist_retained(live)
                live.execution_tracker.begin(execution)
            self._persist_retained(live)
            return {'lease_id':str(lid),'request_id':request_id,'binding_sha256':requested.sha256}

    def observe_execution(self,lid,request_id,requester=Requester.HOST):
        live=self._live_of(lid);self._authorize(live,requester,op='exec')
        # Bounded, not blocking: whatever else holds this lease (a snapshot pull,
        # a transfer, an exec) must not hold the session's observation -- and
        # with it the session's own wall and its dead-unit peeks -- behind it.
        # E3's L0 (2026-11-30) waited here behind a copy_out of a deleted unit.
        # A busy lease is an observation that could not be made, and the
        # detached session treats it as one.
        if not live.lock.acquire(timeout=OBSERVE_LOCK_WAIT_S):
            raise BackendObservationError('lease operation is busy; the session is observed again on the next pass')
        try:
            self._enforce_timeout(live)
            if live.rec.state.terminal:raise LeaseRejected('execution lease is terminal','state')
            if live.execution_tracker is None or request_id not in live.execution_requests:
                raise LeaseRejected('execution identity is not registered on this lease','state')
            observation=live.execution_tracker.observe(request_id)
            if observation.terminal and live.rec.state==LeaseState.RUNNING:live.rec.transition(LeaseState.READY)
            self._persist_retained(live)
            return observation
        finally:
            live.lock.release()

    def cancel_execution(self,lid,request_id,requester=Requester.HOST):
        live=self._live_of(lid);self._authorize(live,requester,op='exec')
        with live.lock:
            self._enforce_timeout(live)
            if live.rec.state.terminal:raise LeaseRejected('execution lease is terminal','state')
            if live.execution_tracker is None or request_id not in live.execution_requests:
                raise LeaseRejected('execution identity is not registered on this lease','state')
            observation=live.execution_tracker.cancel(request_id)
            if observation.terminal and live.rec.state==LeaseState.RUNNING:live.rec.transition(LeaseState.READY)
            self._persist_retained(live)
            return observation

    def _unit_namespace(self, live) -> str | None:
        """The backend's namespace for this lease's unit, when it has such a thing."""
        lookup = getattr(self.backend, "unit_namespace", None)
        if live.handle is None or not callable(lookup):
            return None
        try:
            value = lookup(live.handle)
        except Exception:  # noqa: BLE001 - a record without it is reported, never guessed
            return None
        return value if isinstance(value, str) else None

    def _record_held(self, live, *, state: str | None = None) -> None:
        """Write what a successor needs to find this lease, if anything is reading.

        Written before the backend is asked to provision (there is no handle
        yet, and a submission that outlives this process still has to be
        findable), again once there is a handle, and again at READY.

        A failure here must not end a run that is otherwise fine, but it must
        not be silent either: the ledger says once that the holdings of this
        run are no longer being recorded.

        A backend with ``unit_namespace`` also gets the namespace the
        unit runs in recorded, which is what lets
        :func:`multivac_rsi.run_takeover.reclaim_open_leases_detailed` stop that
        job by its recorded name from another process. A record without it
        (written before 2026-11-23) is reported, not stopped.
        """
        if self.held_leases is None:
            return
        from multivac_rsi.compute.retention import resolved_fingerprint
        rec = live.rec
        try:
            self.held_leases.record({
                "lease_id": str(rec.id), "state": state or rec.state.value, "role": rec.spec.role.value,
                "gpu": int(rec.spec.gpu), "cpu": float(rec.spec.cpu), "mem_gb": int(rec.spec.mem_gb or 0),
                "timeout_s": int(rec.spec.timeout_s), "requester": getattr(
                    getattr(live.resolved, "requester", None), "value", None),
                "backend": self._caps.name,
                "handle": None if live.handle is None else str(live.handle),
                "namespace": self._unit_namespace(live),
                "label": rec.spec.label or None, "image": rec.spec.image,
                "rsi_id": rec.spec.rsi_id,
                "resolved_sha256": resolved_fingerprint(live.resolved),
                "task_id": self.task.task_id, "run_id": self.task.run_id,
                "recorded_at_wall": time.time()})
        except Exception as error:
            if not self._held_record_failed:
                self._held_record_failed = True
                self.budget.ledger.record(LedgerKind.NOTE, ref=str(rec.id), charged=False,
                    note="held lease records unavailable; a successor cannot release this run's leases",
                    data={"error_type": type(error).__name__})

    #: Release outcomes that mean the backend confirmed the unit is gone.
    CONFIRMED_RELEASE = (BackendState.GONE.value, "no_unit")

    def _drop_held(self, live) -> None:
        """Forget a settled lease -- unless nobody confirmed its unit stopped.

        An unconfirmed release is the one case where the record still matters:
        the lease is over for this run, but the unit may be holding its cards,
        and this record is the only thing that names it for whoever stops it.
        So it is kept and marked rather than deleted.
        """
        if self.held_leases is None:
            return
        rec = live.rec
        try:
            if live.handle is not None and live.release_state not in self.CONFIRMED_RELEASE:
                self._record_held(live, state="unconfirmed_release")
                return
            self.held_leases.drop(str(rec.id))
        except Exception:
            pass

    def _persist_retained(self,live):
        if (not self._caps.retained_resources or self.retention_journal is None
            or live.rec.state.terminal or live.handle is None):return
        # Manual snapshot attachment without original admission evidence is
        # not silently upgraded to durable recovery.
        if str(live.rec.id) not in self.retention_journal.identifiers():return
        stage='untracked' if live.untracked_active or live.session is not None else 'bound'
        identity={'stage':stage,'handle':str(live.handle),'history':[(state.value,entered) for state,entered in live.rec.state_history],
                  'ready_deadline':live.ready_deadline,
                  'executions':self.execution_checkpoint(live.rec.id) if live.execution_tracker is not None else None}
        sha=hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        if live.retained_state_sha256==sha:return
        self._append_retained(live,stage,self.retained_lease_checkpoint(live.rec.id))
        live.retained_state_sha256=sha

    def _append_retained(self,live,stage,payload):
        try:return self.retention_journal.append(str(live.rec.id),stage,payload)
        except Exception:
            live.retention_failed=True
            raise

    def retained_lease_ids(self,requester=Requester.HOST):
        if requester is not Requester.HOST:raise LeaseRejected('retained resource inventory is Host-only','authz')
        return () if self.retention_journal is None else self.retention_journal.identifiers()

    def restore_persisted_lease(self,lid,requester=Requester.HOST):
        if requester is not Requester.HOST:raise LeaseRejected('persisted resource reattachment is Host-only','authz')
        if self.retention_journal is None:raise ValueError('compute retention journal is not configured')
        evidence=self.retention_journal.load(str(lid))
        if evidence['stage']!='bound':raise BackendObservationError('original provision or untracked command remains unresolved; do not redispatch')
        return self.restore_retained_lease(evidence['payload'],requester=requester)

    def execution_checkpoint(self,lid,requester=Requester.HOST):
        if requester is not Requester.HOST:raise LeaseRejected('execution checkpoint is Host-only','authz')
        live=self._live_of(lid)
        with live.lock:
            if live.execution_tracker is None:raise LeaseRejected('lease has no tracked executions','state')
            return {'tracker':live.execution_tracker.checkpoint(),
                    'semantic_bindings':{identifier:entry['semantic_sha256'] for identifier,entry in live.execution_requests.items()}}

    def retained_lease_checkpoint(self,lid,requester=Requester.HOST):
        if requester is not Requester.HOST:raise LeaseRejected('lease retention checkpoint is Host-only','authz')
        live=self._live_of(lid)
        with live.lock:
            body=checkpoint_lease(live,self._caps.name,monotonic_now=time.monotonic(),wall_now=time.time())
            return {'lease':body,'executions':self.execution_checkpoint(lid) if live.execution_tracker is not None else None}

    def restore_retained_lease(self,snapshot,requester=Requester.HOST):
        if requester is not Requester.HOST:raise LeaseRejected('resource reattachment is Host-only','authz')
        if self._caps.retained_resources is not True or not callable(getattr(self.backend,'attach_resource',None)):
            raise LeaseRejected('backend cannot attach retained resources','capability')
        if not isinstance(snapshot,dict) or set(snapshot)!={'lease','executions'}:raise ValueError('retained resource checkpoint fields differ')
        body=snapshot['lease']
        record,deadline=retained_record(body,backend_name=self._caps.name,task_id=self.task.task_id,run_id=self.task.run_id,
            monotonic_now=time.monotonic(),wall_now=time.time())
        digest=hashlib.sha256(json.dumps(snapshot,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        with self._lock:
            if any(entry.ref==str(record.id) and entry.kind in {LedgerKind.LEASE,LedgerKind.INFRA_FAILURE,LedgerKind.REJECTED}
                   for entry in self.budget.ledger):
                raise ValueError('retained lease already has terminal ledger evidence')
            existing=self._live.get(record.id)
            if existing is not None:
                if existing.retention_sha256!=digest:raise ValueError('retained lease identity already binds another checkpoint')
                return record.id
            if record.requester is Requester.AGENT and record.spec.role not in self.task.agent_requestable:
                raise LeaseRejected('original Agent lease role is no longer authorized','policy')
            if (record.requester is Requester.AGENT and record.spec.role in self._service_only_roles
                and body['service_owner'] is None):
                raise LeaseRejected('retained resource requires original service ownership','authz')
            resolved=self._resolve(record.id,record.spec,record.requester)
            if resolved_fingerprint(resolved)!=body['resolved_sha256']:raise ValueError('retained resource permissions or inputs differ')
            owner=ServiceOwner(**body['service_owner']) if body['service_owner'] is not None else None
            anchors=[entry for entry in self.budget.ledger if entry.kind is LedgerKind.NOTE and entry.ref==str(record.id)
                     and 'service_owner' in entry.data]
            if owner is None:
                if anchors:raise ValueError('retained resource lost service ownership')
            elif (record.requester is not Requester.AGENT or record.spec.role.value not in owner.roles
                  or owner.service not in self._service_roles
                  or owner.roles!=tuple(role.value for role in self._service_roles[owner.service])
                  or len(anchors)!=1 or anchors[0].charged
                  or anchors[0].data!={'service_owner':owner.to_dict(),'resolved_sha256':body['resolved_sha256']}):
                raise ValueError('retained service ownership differs from original admission')
            why=self._caps.unsupported(resolved)
            if why:raise LeaseRejected('retained resource capability differs: '+'; '.join(why),'capability')
            self._enforce_resource_limits(record,record.spec);self.accounting_group.admit(self,record,record.spec)
            if sum(not item.rec.state.terminal for item in self._live.values())>=self.task.budget.max_concurrent_leases:
                raise LeaseRejected('retained resource exceeds current lease concurrency','quota')
            tracker=None;requests={}
            if snapshot['executions'] is not None:
                executions=snapshot['executions']
                if not isinstance(executions,dict) or set(executions)!={'tracker','semantic_bindings'}:raise ValueError('retained execution checkpoint differs')
                tracker=TrackedExecutions.restore(self.backend,body['handle'],executions['tracker'])
                bindings=executions['semantic_bindings']
                if (not isinstance(bindings,dict) or set(bindings)!=tracker.request_ids()
                    or any(not isinstance(sha,str) or not re.fullmatch('[a-f0-9]{64}',sha) for sha in bindings.values())):
                    raise ValueError('retained execution semantic identities differ')
                requests={identifier:{'semantic_sha256':sha,'request':None} for identifier,sha in executions['semantic_bindings'].items()}
            attached=self.backend.attach_resource(body['handle'],body['resolved_sha256'])
            if not isinstance(attached,ResourceAttachment) or attached.handle!=body['handle'] or attached.resolved_sha256!=body['resolved_sha256']:
                raise BackendObservationError('backend could not corroborate original resource identity')
            live=_Live(record,resolved,handle=Handle(attached.handle),ready_deadline=deadline,
                execution_tracker=tracker,execution_requests=requests,retention_sha256=digest,service_owner=owner)
            self._live[record.id]=live
            self.budget.ledger.record(LedgerKind.NOTE,ref=str(record.id),charged=False,note='original resource reattached',
                data={'checkpoint_sha256':digest,'resolved_sha256':body['resolved_sha256']})
        with live.lock:self._enforce_timeout(live)
        return record.id

    @staticmethod
    def _merge_env(policy_env: Mapping[str, str], agent_env: Mapping[str, str]) -> dict[str, str]:
        """Merge agent exec env under policy. ``OPENAI_*`` etc. reserved-dropped.

        Non-secret nails (``RSI_TURN_TIMEOUT_S``, ``RSI_CODEX_COMPUTE_HINT``,
        ``RSI_LLM_API_KEY``, …) are NOT reserved and survive into backend.exec.
        Prefer also promoting TIMEOUT/HINT via ``set_extra_policy_env`` so they
        land in policy.env at lease resolve (same path as GATE).
        """
        out: dict[str, str] = {}
        for k, v in agent_env.items():
            if k in policy_env or k.startswith(RESERVED_ENV_PREFIXES):
                continue  # silently dropped; policy wins
            out[k] = str(v)
        out.update(policy_env)
        return out

    # ------------------------------------------------------------- put / get
    def device_capabilities(self) -> frozenset[str]:
        """Capabilities the backend added beyond the compute profile (e.g. ``compute.container.run``)."""
        return self.device.declared_capability_ids()

    def credential_env_names(self) -> tuple[str, ...]:
        """Return deployment-specific credential env var names declared by the backend."""
        hook = getattr(self.backend, "credential_env_names", None)
        if hook is None:
            return ()
        if not callable(hook):
            raise TypeError("backend credential_env_names must be callable")
        return _validated_env_names(hook())

    def backend_env_out_of_band(self) -> bool:
        """Whether ``exec``'s environment reaches the unit outside its command line.

        Read by a caller that delivers a secret through ``env`` and must
        refuse a backend whose transport would publish it (``-e NAME=value``
        in an argv, say). Declared by the backend; see
        :attr:`multivac_rsi.compute.backend.Capabilities.env_out_of_band`.
        """
        return bool(self._caps.env_out_of_band)

    def call_device_capability(self, lid: LeaseId, capability_id: str, arguments: Mapping | None = None,
                               requester: Requester = Requester.HOST) -> dict:
        """Call a backend-declared capability on one ready Host-owned lease.

        Host-only: these act inside a unit (for example on a nested container)
        and are not part of what an Agent may do with a lease. The handle is
        the lease's own; a caller cannot name another unit. The call is an
        execution record of the device like every other backend call.
        """
        if requester is not Requester.HOST:
            raise LeaseRejected('device capabilities are Host-only', 'authz')
        if capability_id not in self.device_capabilities():
            raise LeaseRejected(f'backend {self._caps.name!r} does not declare {capability_id}', 'capability')
        arguments = dict(arguments or {})
        if 'handle' in arguments:
            raise LeaseRejected('the gateway supplies the lease handle', 'authz')
        live = self._live_of(lid)
        if live.rec.requester is not Requester.HOST:
            raise LeaseRejected('device capabilities require a Host-owned lease', 'authz')
        with live.lock:
            handle = self._require_ready(live)
            if live.rec.state == LeaseState.READY:
                live.rec.transition(LeaseState.RUNNING)
            live.untracked_active = True
            self._persist_retained(live)
            try:
                return self.backend.call_device_capability(capability_id, {**arguments, 'handle': handle})
            finally:
                if live.rec.state == LeaseState.RUNNING:
                    live.rec.transition(LeaseState.READY)
                live.untracked_active = False
                self._persist_retained(live)

    def install_platform_runtime(self, lid: LeaseId, archive: str, digest: str, destination: str,
                                 requester: Requester = Requester.HOST) -> ExecResult | None:
        if requester is not Requester.HOST:
            raise LeaseRejected('platform runtime installation is Host-only','authz')
        live = self._live_of(lid)
        if live.rec.requester is not Requester.HOST or live.rec.state not in (LeaseState.READY, LeaseState.RUNNING):
            raise LeaseRejected('runtime installation requires a live Host-owned lease','authz')
        if not self.backend.capabilities().protected_runtime:
            return None
        installer = getattr(self.backend,'install_platform_runtime',None)
        if not callable(installer):return None
        with live.lock:
            handle = self._require_ready(live)
            result = installer(handle,archive,digest,destination)
        self.budget.ledger.record(LedgerKind.NOTE,ref=str(lid),charged=False,
                                 note='Host platform runtime installation',data={'source_sha256':digest,'exit_code':result.exit_code})
        return result

    def put(
        self,
        lid: LeaseId,
        src: ArtifactRef | str | Path,
        dst: str,
        requester: Requester = Requester.HOST,
    ) -> None:
        live = self._live_of(lid)
        self._authorize(live, requester, op="put")
        policy = live.resolved.policy
        if requester is Requester.AGENT and policy.read_only_root:
            destination = PurePosixPath(dst)
            valid = destination.is_absolute() and dst == destination.as_posix() and ".." not in destination.parts
            allowed = valid and any(
                destination == PurePosixPath(root) or PurePosixPath(root) in destination.parents
                for root in policy.writable_paths
            )
            readonly = any(
                mount.read_only and (
                    destination == PurePosixPath(mount.dst) or PurePosixPath(mount.dst) in destination.parents
                ) for mount in policy.mounts
            )
            if not allowed or readonly:
                raise LeaseRejected("put destination is outside writable filesystem scope", "authz")
        with live.lock:
            h = self._require_ready(live)
            if isinstance(src, ArtifactRef):
                host_path = self.artifacts.resolve(src)
            else:
                host_path = self._ensure_sandboxed_host_path(src, requester, op="put")
            try:
                self.backend.copy_in(h, str(host_path), dst)
            except BackendError as e:
                self._outlive_backend_error(live, "put", e,
                                            resend=lambda: self.backend.copy_in(h, str(host_path), dst),
                                            resend_if=self._not_dispatched)

    def _copy_out_staged_item(
        self, live: _Live, lid: LeaseId, h: Handle, src: str, tmp: Path, backend
    ) -> Path:
        try:
            backend.copy_out(h, src, str(tmp))
        except BackendError as e:
            # While a tracked (detached) execution runs, the unit's state is
            # what observe_execution reports; one transfer that could not
            # reach it -- an evidence snapshot pulled during a cut -- must not
            # destroy the lease the session is still running on.
            if self._tracked_execution_running(live):
                raise
            def again():
                _cleanup_temp_tree(tmp)
                tmp.mkdir(parents=True, exist_ok=True)
                backend.copy_out(h, src, str(tmp))
            self._outlive_backend_error(live, "get", e, resend=again)
        items = list(tmp.iterdir())
        if len(items) != 1:
            raise FileNotFoundError(f"{src} not found in lease {lid}")
        # copy_out may preserve unit-authored links; never dereference them
        # on Host where a relative target could resolve into control data.
        for item in chain((items[0],), items[0].rglob("*")):
            if item.is_symlink() or getattr(item, "is_junction", lambda: False)():
                raise LeaseRejected("downloaded artifacts must not contain filesystem links", "authz")
        return items[0]

    def get(self, lid: LeaseId, src: str, requester: Requester = Requester.HOST, *,
            share: bool = True, seal: bool = False) -> ArtifactRef:
        live = self._live_of(lid)
        self._authorize(live, requester, op="get")
        with live.lock:
            h = self._require_ready(live)
            tmp = Path(tempfile.mkdtemp(dir=self._scratch))
            try:
                item = self._copy_out_staged_item(live, lid, h, src, tmp, self.backend)
                return self.artifacts.add_path(item, share=share, seal=seal, move=True)
            finally:
                _cleanup_temp_tree(tmp)

    def copy_out_ephemeral(
        self,
        lid: LeaseId,
        src: str,
        dest_dir: str | Path,
        requester: Requester = Requester.HOST,
        *,
        record_device: bool = False,
    ) -> Path:
        """Pull ``src`` into ``dest_dir`` without minting an ArtifactStore entry."""
        live = self._live_of(lid)
        self._authorize(live, requester, op="get")
        target_dir = Path(dest_dir)
        if target_dir.is_symlink() or getattr(target_dir, "is_junction", lambda: False)():
            raise LeaseRejected("ephemeral destination must not be a symlink", "authz")
        backend = (
            self.backend.backend
            if (not record_device and isinstance(self.backend, RuntimeBackend))
            else self.backend
        )
        with live.lock:
            h = self._require_ready(live)
            tmp = Path(tempfile.mkdtemp(dir=self._scratch))
            try:
                item = self._copy_out_staged_item(live, lid, h, src, tmp, backend)
                if target_dir.is_symlink() or getattr(target_dir, "is_junction", lambda: False)():
                    raise LeaseRejected("ephemeral destination must not be a symlink", "authz")
                target_dir.mkdir(parents=True, exist_ok=True)
                moved = target_dir / item.name
                if moved.exists() or moved.is_symlink():
                    _cleanup_temp_tree(moved)
                shutil.move(str(item), str(moved))
                return moved
            finally:
                _cleanup_temp_tree(tmp)

    def logs(
        self, lid: LeaseId, since: float | None = None, requester: Requester = Requester.HOST
    ) -> Iterator[str]:
        live = self._live_of(lid)
        self._authorize(live, requester, op="logs")
        if live.handle is None:
            return iter(())
        if requester == Requester.AGENT:
            worker_logs = getattr(self.backend, "agent_logs", None)
            if callable(worker_logs):
                return worker_logs(live.handle, since)
        return self.backend.logs(live.handle, since)

    # ---------------------------------------------------------------- session
    def _service_session_guard(self,live):
        if live.service_owner is None:return None
        access=CURRENT_SERVICE_ACCESS.get()
        def guard():
            if not self._valid_service_access(access) or access.owner!=live.service_owner:
                raise LeaseRejected('session requires current owning service access','authz')
            with live.lock:self._require_ready(live)
        return guard

    def open_session(
        self,
        lid: LeaseId,
        default_timeout_s: int = 3600,
        requester: Requester = Requester.HOST,
    ) -> Session:
        live = self._live_of(lid)
        self._authorize(live, requester, op="open_session")
        with live.lock:
            h = self._require_ready(live)
            if not live.resolved.policy.allow_session:
                raise LeaseRejected(f"role {live.rec.spec.role.value} does not allow interactive sessions", "policy")
            if live.session and not live.session.closed:
                if live.service_owner is None or live.session.authorized_by(CURRENT_SERVICE_ACCESS.get()):return live.session
                live.session.close()
            live.untracked_active=True
            self._persist_retained(live)
            ch = self.backend.open_channel(h)
            if live.rec.state == LeaseState.READY:
                live.rec.transition(LeaseState.RUNNING)
            live.session = Session(lid, ch, live.resolved.policy.command_denylist, self._on_session_cmd, default_timeout_s,
                                   before_command=self._service_session_guard(live),authority_key=CURRENT_SERVICE_ACCESS.get())
            return live.session


    def machine_entry(
        self, lid: LeaseId, requester: Requester = Requester.HOST
    ) -> MachineEntry:
        """Return public machine-entry metadata for a READY/RUNNING lease.

        Never includes SSH private keys, tokens, or other secrets. Backends may
        supply host/port/user/protocol via ``machine_entry``; otherwise a
        gate-local ``protocol=local`` entry is synthesized.
        """
        live = self._live_of(lid)
        self._authorize(live, requester, op="machine_entry")
        with live.lock:
            h = self._require_ready(live)
            raw: dict[str, object] = {}
            fn = getattr(self.backend, "machine_entry", None)
            if callable(fn):
                got = fn(h, lease_id=str(lid))
                if got:
                    raw = dict(got)
            host = str(raw.get("host") or "127.0.0.1")
            port = int(raw.get("port") or 0)
            user = str(raw.get("user") or "job")
            protocol = str(raw.get("protocol") or "local")
            if protocol not in ("ssh", "local"):
                protocol = "local"
            return MachineEntry(
                host=host, port=port, user=user, protocol=protocol, lease_id=str(lid)
            )

    def prepare_workspace_restore(self,workspace: Path,role: Role,*,requester: Requester = Requester.HOST) -> None:
        if requester is not Requester.HOST:
            raise LeaseRejected('agent cannot choose retained Host workspaces','authz')
        role=Role(role)
        if role not in {Role.AGENT,Role.WORKER}:
            raise LeaseRejected('workspace restoration is for configured runtime roles','policy')
        method=getattr(self.backend,'prepare_workspace_restore',None)
        if not self._caps.retained_workspace_restore or not callable(method):
            raise LeaseRejected('backend cannot restore retained workspace','capability')
        workspace=Path(workspace)
        if workspace.is_symlink() or not workspace.is_dir() or workspace.resolve().parent!=self._scratch.resolve().parent:
            raise LeaseRejected('retained workspace must be a direct run child','policy')
        resolved=workspace.resolve()
        if any(resolved==path or path in resolved.parents for path in self._protected_host_paths):
            raise LeaseRejected('retained workspace overlaps protected Host state','authz')
        self._confirm_terminal_runtime_releases()
        with self._lock:
            if any(live.rec.spec.role in {Role.AGENT,Role.WORKER} and not self._runtime_lease_is_over(live)
                   for live in self._live.values()):
                raise LeaseRejected('a runtime lease is already owned by this controller','policy')
            method(resolved,role)

    def _confirm_terminal_runtime_releases(self) -> None:
        """Re-attempt teardown confirmation for already-terminal runtime leases.

        A runtime lease that ended in a non-RELEASED terminal state (e.g.
        FAILED after a lost worker) whose first ``_destroy`` timed out before
        the scheduler confirmed the unit stopped leaves ``release_state``
        unconfirmed even when the unit finishes stopping moments later.
        Re-trying ``_destroy`` outside ``self._lock`` lets the backend confirm
        teardown and drop the held record before ``restore_retained_workspace``
        applies the fail-closed single-owner guard. Non-terminal leases are
        never touched here.
        """
        with self._lock:
            candidates = [
                live for live in self._live.values()
                if live.rec.spec.role in {Role.AGENT, Role.WORKER}
                and live.rec.state.terminal
                and live.rec.state is not LeaseState.RELEASED
                and not self._runtime_lease_is_over(live)
                and live.handle is not None
            ]
        for live in candidates:
            with live.lock:
                if (not live.rec.state.terminal
                        or live.rec.state is LeaseState.RELEASED
                        or self._runtime_lease_is_over(live)
                        or live.handle is None):
                    continue
                try:
                    self._destroy(live)
                except BackendError:
                    continue
                if self._runtime_lease_is_over(live):
                    self._drop_held(live)

    def _runtime_lease_is_over(self, live: _Live) -> bool:
        """Whether this runtime lease can no longer reach its unit.

        What the restore check is actually about: nothing may still be able to
        write into the workspace a replacement is about to be bound to.
        RELEASED is the ordinary way for that to be true. A lease that ended in
        another terminal state has had its unit destroyed as well -- ``_fail``
        and ``release`` both destroy it -- but only a release the scheduler
        confirmed proves the unit is gone, and `release` leaves a lease that
        failed in FAILED rather than RELEASED, so "not RELEASED" refused exactly
        the case a replacement is for: the unit went away and the gateway failed
        the lease (:func:`multivac_rsi.agent_cpu._mark_worker_lost`).

        What this does **not** guarantee, so that the next reader does not rely
        on it: a lease that reached RELEASED is taken as over whatever its
        release reported. ``release`` records a non-GONE final state in
        ``release_state`` and still moves the lease to RELEASED -- writing its
        own ``release_unconfirmed`` note as it does -- so a unit the scheduler
        still shows as running passes here. That predates this method (the
        predicate it replaced, "not RELEASED", passed the same case) and
        tightening it would change what a resumed run may bind, so it is listed
        as its own change rather than altered in passing. In the terminal states
        a replacement actually arrives in, an unconfirmed release is refused.
        """
        if live.rec.state is LeaseState.RELEASED:
            return True
        return bool(live.rec.state.terminal) and str(live.release_state or "") in self.CONFIRMED_RELEASE

    def host_mount_path(self, lid: LeaseId, requester: Requester = Requester.HOST) -> Path:
        """Expose an exact lease child mount only to trusted Host adapters."""
        if requester is not Requester.HOST:
            raise LeaseRejected("agent cannot inspect Host lease mounts", "authz")
        live = self._live_of(lid)
        self._authorize(live, requester, op="host_mount_path")
        with live.lock:
            handle = self._require_ready(live)
            getter = getattr(self.backend, "host_mount_path", None)
            if not callable(getter):
                raise BackendError("compute backend has no Host shared mount capability")
            return Path(getter(handle))

    def agent_mount_path(self, lid: LeaseId, requester: Requester = Requester.HOST) -> str:
        """Resolve an Agent-visible submission root without revealing Host paths.

        This optional backend extension pairs with host_mount_path. Neither
        scheduler state nor a guessed container convention defines the mapping.
        """
        if requester is not Requester.HOST:
            raise LeaseRejected("agent cannot inspect Host workspace bindings", "authz")
        live = self._live_of(lid)
        self._authorize(live, requester, op="agent_mount_path")
        with live.lock:
            handle = self._require_ready(live)
            getter = getattr(self.backend, "agent_mount_path", None)
            if not callable(getter):
                raise BackendError("compute backend has no Agent shared mount mapping")
            path = getter(handle)
            from pathlib import PurePosixPath
            if (not isinstance(path, str) or not path or path == "/" or path.startswith("//")
                or not PurePosixPath(path).is_absolute()
                or path != PurePosixPath(path).as_posix()
                or ".." in PurePosixPath(path).parts
                or any(char in path for char in ("\\", "\x00", "\n", "\r"))):
                raise BackendError("backend Agent shared mount mapping is invalid")
            return path

    def connect_exec(
        self,
        lid: LeaseId,
        argv: list[str],
        timeout_s: int = 60,
        requester: Requester = Requester.HOST,
    ) -> ExecResult:
        """Run one command via the Host-held session/proxy (no keys to the agent).

        Uses the Session wrapper (command denylist + ledger) when the backend
        advertises ``sessions``; otherwise falls back to ``exec``. Unlike
        ``open_session``, this one-shot path does not require ``allow_session`` —
        the Host mediates the channel. Interactive attach uses ``connect_interactive_session`` (Session/denylist), never Host ``bash -i``.
        """
        if not argv:
            raise ValueError("connect_exec requires non-empty argv")
        live = self._live_of(lid)
        self._authorize(live, requester, op="connect")
        session: Session | None = None
        with live.lock:
            h = self._require_ready(live)
            caps = self.backend.capabilities()
            if caps.sessions:
                live.untracked_active=True
                self._persist_retained(live)
                if live.session is not None and live.service_owner is not None and not live.session.authorized_by(CURRENT_SERVICE_ACCESS.get()):
                    live.session.close()
                if live.session is None or live.session.closed:
                    ch = self.backend.open_channel(h)
                    live.session = Session(
                        lid,
                        ch,
                        live.resolved.policy.command_denylist,
                        self._on_session_cmd,
                        timeout_s,
                        before_command=self._service_session_guard(live),
                        authority_key=CURRENT_SERVICE_ACCESS.get(),
                    )
                if live.rec.state == LeaseState.READY:
                    live.rec.transition(LeaseState.RUNNING)
                session = live.session
        if session is not None:
            return session.run(argv, timeout_s)
        return self.exec(lid, argv, timeout_s, requester=requester)

    def connect_interactive_session(
        self,
        lid: LeaseId,
        default_timeout_s: int = 3600,
        requester: Requester = Requester.HOST,
    ) -> tuple[Session, MachineEntry]:
        """Open a mediated interactive Session inside lease isolation.

        Uses ``backend.open_channel`` wrapped by ``Session`` (command denylist +
        ledger). Keys/tokens stay in the adapter; nothing is written to the
        agent workspace. **Never** spawns Host ``bash -i`` (that would escape
        unit isolation and bypass the denylist).

        Requires ``allow_session`` on the role. One-shot ``connect_exec`` remains
        available without ``allow_session`` as a shortcut.
        """
        session = self.open_session(lid, default_timeout_s, requester=requester)
        entry = self.machine_entry(lid, requester=requester)
        return session, entry

    # ------------------------------------------------------------ direct ssh
    #: A child run's control socket sets this for its parent run's Agent:
    #: Host-mediated grants on any of this run's leases, whatever the role policy.
    parent_ssh = False

    @contextmanager
    def _ssh_state(self, live: _Live):
        """Hold the lease for an ssh change; yield whether its lock was taken.

        A lease running a long Host exec (an Agent session) holds its lock for
        the whole session. ssh state then changes under the ssh lock alone: the
        lease is already RUNNING and recorded, and the exec never touches ssh state.
        """
        if live.lock.acquire(blocking=False):
            try:
                with live.ssh_lock:
                    yield True
            finally:
                live.lock.release()
            return
        if live.rec.state is not LeaseState.RUNNING:
            with live.lock, live.ssh_lock:
                yield True
            return
        with live.ssh_lock:
            yield False

    def ssh_grant(self, lid: LeaseId, public_key: str, requester: Requester = Requester.HOST, *,
                  parent: bool = False) -> dict:
        """Authorize the agent's own public key for the unit's sshd (``Policy.direct_ssh``).

        The private key stays with the agent; the adapter's credentials stay with the
        Host. Connections reach the unit only through ``open_ssh_tunnel``, so a key is
        usable only while this gateway holds its grant. ``parent`` is a grant for the
        parent run's Agent, allowed only when this run's control socket enables it.
        """
        key = ssh_public_key(public_key)
        live = self._live_of(lid)
        self._authorize(live, requester, op="ssh")
        if parent and (requester is not Requester.HOST or not self.parent_ssh):
            raise LeaseRejected("parent ssh is not enabled for this run", "policy")
        with self._ssh_state(live) as locked:
            h = self._require_ready(live)
            if not parent and not live.resolved.policy.direct_ssh:
                raise LeaseRejected(f"role {live.rec.spec.role.value} does not allow direct ssh", "policy")
            if not self._caps.direct_ssh or not callable(getattr(self.backend, "ssh_grant", None)):
                raise LeaseRejected("compute backend cannot offer direct ssh", "capability")
            if len(live.ssh_grants) >= _MAX_SSH_GRANTS:
                raise LeaseRejected(f"at most {_MAX_SSH_GRANTS} ssh keys per lease; revoke one first", "policy")
            grant_id = "ssh-" + uuid.uuid4().hex[:16]
            if locked:
                live.untracked_active = True
                self._persist_retained(live)
            entry = dict(self.backend.ssh_grant(h, grant_id, key) or {})
            digest = hashlib.sha256(key.encode()).hexdigest()
            live.ssh_grants[grant_id] = digest
            live.ssh_activity = time.monotonic()
            if locked and live.rec.state == LeaseState.READY:
                live.rec.transition(LeaseState.RUNNING)
            self.budget.ledger.record(LedgerKind.SESSION_CMD, ref=str(lid), charged=False, note="ssh_grant",
                                      data={"ssh": "grant", "grant_id": grant_id, "key_sha256": digest,
                                            **({"for": "parent"} if parent else {})})
            return {"grant_id": grant_id, "key_sha256": digest, "user": str(entry.get("user") or "")}

    def ssh_revoke(self, lid: LeaseId, grant_id: str, requester: Requester = Requester.HOST) -> str:
        """Remove a grant; returns the unit-side record of its commands."""
        live = self._live_of(lid)
        self._authorize(live, requester, op="ssh")
        with self._ssh_state(live):
            if grant_id not in live.ssh_grants:
                raise LeaseRejected(f"unknown ssh grant {grant_id!r}", "policy")
            return self._revoke_ssh(live, grant_id)

    def open_ssh_tunnel(self, lid: LeaseId, grant_id: str, requester: Requester = Requester.HOST) -> "SshTunnel":
        """Byte tunnel to the unit's sshd for a granted key; closed when the lease ends."""
        live = self._live_of(lid)
        self._authorize(live, requester, op="ssh")
        with self._ssh_state(live):
            h = self._require_ready(live)
            if grant_id not in live.ssh_grants:
                raise LeaseRejected(f"unknown ssh grant {grant_id!r}", "policy")
            if len(live.ssh_tunnels) >= _MAX_SSH_TUNNELS:
                raise LeaseRejected(f"at most {_MAX_SSH_TUNNELS} open ssh connections per lease", "policy")
            tunnel = SshTunnel(self, live, grant_id, self.backend.open_ssh_tunnel(h))
            live.ssh_tunnels.append(tunnel)
            live.ssh_activity = time.monotonic()
            return tunnel

    def _revoke_ssh(self, live: _Live, grant_id: str) -> str:
        for tunnel in [t for t in live.ssh_tunnels if t.grant_id == grant_id]:
            tunnel.close()
        record = ""
        try:
            record = self.backend.ssh_revoke(live.handle, grant_id) or ""
        finally:
            live.ssh_grants.pop(grant_id, None)
            self.budget.ledger.record(
                LedgerKind.SESSION_CMD, ref=str(live.rec.id), charged=False, note="ssh_revoke",
                data={"ssh": "revoke", "grant_id": grant_id, "record_sha256": hashlib.sha256(record.encode()).hexdigest(),
                      "record": record[-_SSH_RECORD_LIMIT:], "record_truncated": len(record) > _SSH_RECORD_LIMIT})
        return record

    def observe_unit_file(self, lid: LeaseId, path: str, offset: int, limit: int,
                          requester: Requester = Requester.HOST) -> dict:
        """Host-only read of part of a file on a live unit, without the lease lock.

        For observing a unit busy with a long exec (an Agent session writing its
        event log). Returns ``{"size": <bytes or -1>, "data": <bytes>}``.
        """
        if requester is not Requester.HOST:
            raise LeaseRejected("unit file observation is Host-only", "authz")
        if type(offset) is not int or type(limit) is not int or offset < 0 or not 0 < limit <= 8 << 20:
            raise ValueError("observation needs offset >= 0 and 0 < limit <= 8 MiB")
        if not isinstance(path, str) or not PurePosixPath(path).is_absolute() or ".." in PurePosixPath(path).parts:
            raise ValueError("observation path must be an absolute unit path")
        live = self._live_of(lid)
        if live.rec.state not in (LeaseState.READY, LeaseState.RUNNING) or live.handle is None:
            raise RuntimeError(f"lease {live.rec.id} is {live.rec.state.value}, not live")
        script = ('f="$1"; if [ -f "$f" ]; then wc -c < "$f"; tail -c +"$2" -- "$f" | head -c "$3" | base64 | tr -d "\\n"; '
                  'else echo -1; fi')
        result = self.backend.exec(live.handle, ["sh", "-c", script, "observe", path, str(offset + 1), str(limit)], {}, 120)
        if result.exit_code != 0:
            raise RuntimeError("unit file observation failed")
        import base64
        head, _, body = result.stdout.partition("\n")
        return {"size": int(head.strip() or -1), "data": base64.b64decode(body.strip() or b"")}

    def _close_interactive(self, live: _Live) -> None:
        """Close the mediated session and every direct ssh grant before the unit goes away."""
        if live.session:
            live.session.close()
        for grant_id in list(live.ssh_grants):
            try:
                self._revoke_ssh(live, grant_id)
            except Exception:  # noqa: BLE001 - the unit is destroyed next; its keys go with it
                pass
        for tunnel in list(live.ssh_tunnels):
            tunnel.close()

    def _on_session_cmd(self, lid: LeaseId, cmdline: str, res: ExecResult | None, denied: str | None) -> None:
        self.budget.ledger.record(
            LedgerKind.SESSION_CMD, ref=str(lid), charged=False, note=denied or "",
            data={"cmd": cmdline, "exit": None if res is None else res.exit_code,
                  "duration_s": None if res is None else res.duration_s, "denied": denied is not None},
        )

    # ---------------------------------------------------------- handover stop
    def handover_stop(
        self,
        previous_lid: LeaseId,
        *,
        next_generation: str,
        initiator: str | None = None,
        requester: Requester = Requester.HOST,
    ) -> LeaseReceipt:
        """Platform-checked stop of the previous-generation deploy lease.

        Allowed only when ``initiator`` is the next generation or ``platform``,
        and the platform has marked ``next_generation`` served *and* the harness
        is already attached to that generation. Performs adapter ``destroy``
        (stopping the unit by default).
        """
        who = initiator if initiator is not None else (
            "platform" if requester is Requester.HOST else None
        )
        ok, reason = self.generations.can_handover_stop(
            next_generation=next_generation, initiator=who
        )
        if not ok:
            raise LeaseRejected(reason, "policy")
        live = self._live_of(previous_lid)
        if live.rec.spec.role is not Role.DEPLOY:
            raise LeaseRejected(
                f"handover_stop requires a deploy lease (got {live.rec.spec.role.value})",
                "policy",
            )
        next_rec = self.generations.get(next_generation)
        if next_rec is not None and next_rec.deploy_lease_id == previous_lid:
            raise LeaseRejected(
                "previous generation cannot stop the next generation deploy lease",
                "policy",
            )
        # Platform performs the stop as HOST (adapter destroy → backend stop).
        return self.release(previous_lid, requester=Requester.HOST)

    # ----------------------------------------------- bound Driver services
    def _drain_driver_service(self, live: "_Live") -> None:
        """Stop admitting requests, then wait for the ones in flight.

        What a release used to wait for was the lifecycle lock, which the
        service guard held for the whole upstream call -- that is the contract
        ``test_release_waits_for_stream_to_finish_accounting`` pins, and a
        request cut here settles as uncertain instead of settling on measured
        usage. The wait is as unbounded as the lock's was, deliberately: a
        release exists to collect an ending, and there is nothing it gains by
        refusing to wait for one.
        """
        with live.lock:
            live.service_draining = True
            live.service_slots.notify_all()
            while live.service_inflight:
                live.service_slots.wait()

    def _interrupt_driver_service(self, live: "_Live") -> int:
        """Stop admitting, and say how many in-flight requests this cuts.

        A safety kill does not wait -- that is what makes it a kill -- so the
        count is recorded instead, and a reader can tell a clean stop from one
        that took requests with it.

        The waiters are told, which is the whole point of stopping: without the
        notify a queued request learns the service is gone only when some
        in-flight request retires, and after a kill the one in flight may be an
        hours-long stream whose socket has yet to notice.
        """
        with live.lock:
            live.service_draining = True
            live.service_slots.notify_all()
            return len(live.service_inflight)

    # ---------------------------------------------------------------- release
    def release(self, lid: LeaseId, requester: Requester = Requester.HOST) -> LeaseReceipt:
        live = self._live_of(lid)
        self._authorize(live, requester, op="release")
        if not live.rec.state.terminal:
            self._drain_driver_service(live)
        with live.lock:
            rec = live.rec
            if rec.state.terminal:
                return self._receipt(live, infra_failure=rec.state == LeaseState.FAILED, usage=None, record=False)
            self._close_interactive(live)
            if rec.state == LeaseState.PROVISIONING:
                # never became READY: nothing is billed
                try:
                    if live.handle:
                        self._destroy(live)
                except BackendError:
                    pass
                rec.transition(LeaseState.KILLED)
                return self._receipt(live, infra_failure=False, usage=None)
            if rec.state == LeaseState.QUEUED:
                rec.transition(LeaseState.KILLED)
                return self._receipt(live, infra_failure=False, usage=None)
            rec.transition(LeaseState.COLLECTING)
            usage = None
            infra = False
            try:
                usage = self._destroy(live).usage if live.handle else None
            except BackendError:
                infra = True
            rec.transition(LeaseState.FAILED if infra else LeaseState.RELEASED)
            return self._receipt(live, infra_failure=infra, usage=usage)

    def kill(self, lid: LeaseId, reason: str) -> LeaseReceipt:
        """Supervisor / safety kill. Held time IS billed (the agent held the GPU)."""
        live = self._live_of(lid)
        interrupted = self._interrupt_driver_service(live)
        with live.lock:
            rec = live.rec
            if rec.state.terminal:
                return self._receipt(live, infra_failure=False, usage=None, record=False)
            self._close_interactive(live)
            usage = None
            try:
                if live.handle:
                    usage = self._destroy(live).usage
            except BackendError:
                pass
            rec.transition(LeaseState.KILLED)
            self.budget.ledger.record(LedgerKind.NOTE, ref=str(lid), charged=False, note=f"killed: {reason}")
            if interrupted:
                self.budget.ledger.record(LedgerKind.NOTE, ref=str(lid), charged=False,
                                          note=f"driver_service_requests_interrupted: {interrupted}")
            return self._receipt(live, infra_failure=False, usage=usage)

    def close_research(self, reason: str | None) -> int:
        """Refuse new research leases and kill those the scheduler has not started.

        Research is every role but :data:`_OPEN_AFTER_THE_SESSION`: an
        evaluation's own leases measure what the Agent already submitted, and
        the drain waits for them (bounded) instead.
        ``None`` reopens the gateway. Leases already running are left alone.
        Returns how many waiting leases were killed.
        """
        with self._lock:
            self._research_closed = reason
            if reason is None:
                return 0
            waiting = [lid for lid, live in self._live.items() if live.rec.spec.role not in _OPEN_AFTER_THE_SESSION
                       and live.rec.state in (LeaseState.REQUESTED, LeaseState.QUEUED, LeaseState.PROVISIONING)]
        killed = 0
        for lid in waiting:
            try:
                killed += self.abort(lid, reason)
            except Exception:
                pass
        return killed

    def abort(self, lid: LeaseId, reason: str, *, grace_s: float = 5.0, unwind_s: float = 120.0) -> bool:
        """Operator stop: kill even while an untracked exec holds the lease.

        ``exec`` keeps the lease lock for the whole remote command, which can
        last hours. Destroying the backend unit without the lock ends that
        command; the exec then unwinds and the kill is receipted as usual.
        """
        live = self._live_of(lid)
        if not live.lock.acquire(timeout=grace_s):
            self.budget.ledger.record(LedgerKind.NOTE, ref=str(lid), charged=False,
                                      note=f"interrupting exec: {reason}")
            try:
                if live.handle:
                    self._destroy(live)
            except BackendError:
                pass
            if not live.lock.acquire(timeout=unwind_s):
                return False
        try:
            self.kill(lid, reason)
        finally:
            live.lock.release()
        return True

    def monitor_snapshot(self):
        """Cached control-state observations only; never contact the scheduler.

        A lease running a long ``exec`` (the agent session) holds its lock for
        hours, so a busy lease is reported from its record without the lock:
        the spec is immutable and the state is the last one recorded.
        """
        rows = []
        for live in self._live.copy().values():
            busy = not live.lock.acquire(blocking=False)
            try:
                rec = live.rec
                rows.append({'lease_id': str(rec.id), 'role': rec.spec.role.value,
                    'state': rec.state.value, 'requested_gpu': rec.spec.gpu,
                    'cpu': rec.spec.cpu, 'mem_gb': rec.spec.mem_gb,
                    'gpu_utilization': None, 'gpu_memory_gb': None,
                    'source': 'busy_control_record' if busy else 'cached_control_record'})
            finally:
                if not busy:
                    live.lock.release()
        return rows

    def _receipt(self, live: _Live, *, infra_failure: bool, usage: Usage | None, record: bool = True) -> LeaseReceipt:
        if live.final_receipt is not None:return live.final_receipt
        rec = live.rec
        q, p, held = rec.durations()
        r = LeaseReceipt(
            lease=rec.id, role=rec.spec.role, final_state=rec.state, queued_s=q, provisioning_s=p, held_s=held,
            gpu_count=rec.spec.gpu, usage=usage or Usage(), infra_failure=infra_failure,
        )
        if record:
            with self.accounting_group.lock:
                self.budget.charge_lease(r)
                live.accounted = True
                live.final_receipt = r
            # Settled: this run no longer holds it, so a successor must not try
            # -- unless the backend never confirmed the unit stopped.
            self._drop_held(live)
            # As a note, not on the receipt: a settlement entry is pinned to
            # exactly {queued_s, provisioning_s, usage} by operation_evidence
            # and operation_record, and a receipt field the ledger cannot carry
            # returns as 0 from a resume. This says which half of provisioning_s
            # was the scheduler's queue and which was the pod coming up, which
            # provisioning_s alone cannot.
            self.budget.ledger.record(LedgerKind.NOTE, ref=str(rec.id), charged=False,
                note="lease provisioning phases", data={
                    "scheduler_queue_s": round(self._phase_spent(live, BackendState.PENDING.value), 3),
                    "boot_s": round(self._phase_spent(live, BackendState.STARTING.value), 3),
                    "provisioning_s": round(p, 3)})
        return r

    # -------------------------------------------------------------- sweeping
    def sweep(self, *, timeouts_only: bool = False) -> list[LeaseId]:
        """Enforce wall-clock timeouts and WORKER idle auto-release. Call periodically.

        **A busy lease is skipped, not waited for.** ``exec`` holds a lease's
        lock for the whole of a remote command, and an Agent session is one
        such command lasting hours: a sweep that blocked on that lock stopped
        enforcing anything at all for every other lease, and starved whatever
        else shared its thread. Skipping is what ``state`` and
        ``monitor_snapshot`` already do, and a lease that is running a command
        is not a lease anyone needs swept.

        ``timeouts_only`` leaves idle GPU release alone. It exists because
        ``idle_gpu_release_s`` had never once been enforced -- ``sweep`` had no
        production caller -- and "idle" is currently measured as the gap
        between ``Session.run`` calls, which says nothing about a
        ``connect_exec`` or a tracked execution in flight. Turning that into a
        periodic kill would end a 20-minute training command in the middle. The
        periodic caller therefore asks for timeouts only until idle is measured
        from something that knows a command is running.
        """
        closed: list[LeaseId] = []
        for lid, live in list(self._live.items()):
            if not live.lock.acquire(blocking=False):
                continue  # a command is running in it; it is not idle and not stuck
            try:
                if live.rec.state.terminal:
                    continue
                self._enforce_timeout(live)
                if live.rec.state.terminal:
                    closed.append(lid)
                    continue
                if timeouts_only:
                    continue
                idle_limit = live.resolved.policy.idle_gpu_release_s
                if idle_limit and live.rec.spec.gpu > 0 and live.rec.state in (LeaseState.READY, LeaseState.RUNNING):
                    idle = None
                    if self._caps.measures_gpu_idle and live.handle:
                        idle = self.backend.usage(live.handle).gpu_idle_s
                    if idle is None:
                        quiet = [live.session.idle_s()] if live.session is not None else []
                        if live.ssh_activity is not None:
                            quiet.append(time.monotonic() - live.ssh_activity)
                        idle = min(quiet) if quiet else None
                    if idle is not None and idle > idle_limit:
                        self.kill(lid, f"GPU idle for {idle:.0f}s > {idle_limit}s")
                        closed.append(lid)
            finally:
                live.lock.release()
        return closed

    # ----------------------------------------------------- host-injected env
    def set_extra_policy_env(self, **kwargs: str) -> None:
        """Merge non-secret host endpoints into every future lease policy env.

        Used for ``RSI_AGENT_GATE`` (Unix socket path). Values must not be secrets.
        """
        for k, v in kwargs.items():
            if not k or v is None:
                continue
            self._extra_policy_env[str(k)] = str(v)

    def clear_extra_policy_env(self, *keys: str) -> None:
        if not keys:
            self._extra_policy_env.clear()
            return
        for k in keys:
            self._extra_policy_env.pop(k, None)

    # -------------------------------------------------------------- inspect
    def state(self, lid: LeaseId, requester: Requester = Requester.HOST) -> LeaseState:
        """Observe the original resource, without replacing it on query failure."""
        live = self._live_of(lid)
        self._authorize(live, requester, op="state")
        # An active foreground exec may hold this lock for hours. A status
        # request must not silently wait behind it or report an old snapshot.
        if not live.lock.acquire(blocking=False):
            raise BackendObservationError("lease operation is busy; retry status on the same lease")
        try:
            self._enforce_timeout(live)
            observation_error = None
            if not live.rec.state.terminal and live.handle is not None:
                try:
                    self._advance_from_backend(live)
                except BackendObservationError as error:
                    observation_error = error
                self._enforce_timeout(live)
            if observation_error is not None and not live.rec.state.terminal:
                raise observation_error
            return live.rec.state
        finally:
            live.lock.release()

    def peek_backend(self, lid: LeaseId, requester: Requester = Requester.HOST) -> "BackendState | None":
        """Ask the backend what it sees for this lease, and decide nothing (E.2).

        Unlike :meth:`state`, a reading here moves no record: no transition, no
        ledger row, and no destroy (``_advance_from_backend`` makes a lease's
        first terminal reading final, and on a bounded placeholder it also
        destroys the unit). A caller that wants several readings before it
        concludes a unit has ended counts them here, then asks :meth:`state`
        once. It never waits on the lease lock -- an exec may hold it for
        hours -- and a busy lock, a lease without a unit or a failed status
        call are all ``None``: no reading at all.
        """
        live = self._live_of(lid)
        self._authorize(live, requester, op="state")
        if live.rec.state.terminal or live.handle is None:
            return None
        if not live.lock.acquire(blocking=False):
            return None
        try:
            return self.backend.status(live.handle)
        except BackendError:
            return None
        finally:
            live.lock.release()

    def active_leases(self) -> list[LeaseId]:
        return [lid for lid, l in self._live.items() if not l.rec.state.terminal]

    def shutdown(self) -> None:
        for lid in self.active_leases():
            try:
                self.kill(lid, "gateway shutdown")
            except Exception:
                pass
        shutil.rmtree(self._scratch, ignore_errors=True)
