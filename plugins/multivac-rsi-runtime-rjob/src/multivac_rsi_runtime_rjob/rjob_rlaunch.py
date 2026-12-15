"""Real PJLab rjob/rlaunch ComputeBackend (control-plane adapter).

Demo outer-side implementation of the pluggable compute-adapter contract.
Runs ``rjob`` on a PJLab control plane (prefer ``control-host``) and opens
worker sessions via ``SshSessionChannel`` with an **adapter-held** SSH
identity. Keys never enter agent workspaces, gate payloads, or artifacts.

Deployment values have no platform default. ``charged_group``, ``image``,
``ssh_gateway``, ``ssh_namespace``, ``ssh_cluster_user`` and ``rsi_host_root``
are required options, and the GPFS location of ``rsi_host_root`` comes from
``rsi_gpfs_prefix`` or the ``gpfs_host_base``/``gpfs_uri_base`` pair.
``scripts/launch_example.py`` fills them from the site profile's ``rjob_*``
fields; a missing value raises ``ValueError`` at construction.

``namespace`` is the Kubernetes namespace jobs are created in. It defaults
to empty, meaning "say nothing and let the CLI use the workspace's own
namespace", so existing deployments are unchanged. Only ``rjob submit``
has a ``--namespace`` flag; ``get``/``logs``/``stop``/``delete`` read
``KUBEBRAIN_NAMESPACE`` instead (``brainpp/rjob/client.py``), so the
option has to reach both the submit argv and every observation call's
environment. A backend that submitted into one namespace and observed in
another would create a job it cannot see, and the lease would wait out its
timeout against a pod that is really running.

Authorized smoke red-lines (Dean, 2026-09-18 GPU=1 phase)
----------------------------------------------------------
* ``--charged-group`` from the site profile
* ``gpu<=1`` per lease (``max_gpu_per_lease`` defaults to **1**; Gateway concurrent default **4**)
* **zero mounts** — capabilities declare mounts=false; policy mounts refused
* default image from the site profile
* ``--enable-sshd`` + gate-mediated connect
* release calls ``destroy``. Default cluster verb is ``rjob stop <name>``
  (workload stops, job record remains). ``delete_job_on_destroy`` defaults
  off; ``keep_job_on_destroy=False`` does **not** mean ``rjob delete``.
  Hold (skip stop) still needs group approval.
* First lease of an RSI may create the platform RSI directory
  (``_create_platform_rsi_dir``). Subsequent ``Role.DEPLOY``, ``Role.TRAIN``,
  and ``Role.INFER`` leases remount that same directory at
  ``/workspace/mount_space`` and must not mkdir a new child (so Host-copied
  ``self/<generation>/`` weights are visible to GPU SFT / Host score).
  ``Role.WORKER`` still creates a new child. Agents cannot pass a mount path.

GPU ceilings, mount refusal, and stop-vs-delete live on this adapter (and
Host ``BudgetSpec`` / role policy). The kernel / harness loop only sees
lease and release.

Honest capabilities: no fake GPU meters, no mount claims, no silent fallback
to mock/local.
"""

from __future__ import annotations

import os
import copy
import json
import math
import re
import shlex
import threading
import time
import tempfile
import tarfile
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Iterator, Mapping, Sequence

from multivac_rsi.compute.backend import (
    BackendError,
    BackendObservationError,
    BackendState,
    Capabilities,
    DestroyReport,
    Handle,
    Mount,
    NetworkMode,
    ProcessTunnel,
    ResolvedLease,
    SessionChannel,
    TransferControl,
)


from multivac_rsi.compute.lease import ExecResult, Role, Usage, LeaseRejected
from multivac_rsi.compute.placeholder import PlaceholderBound
from multivac_rsi.compute.ssh_channel import SshSessionChannel, SshTarget, ConfinedSshChannel
from multivac_rsi.compute import detached_exec, process_boundary, runtime_install
from multivac_rsi.compute.execution import ExecutionHandle, ExecutionObservation, ExecutionRequest
from multivac_rsi.compute.ssh_channel import _transport_environment
from multivac_rsi.compute.direct_ssh import (
    DIRECT_SSH_RELAY,
    direct_ssh_authorized_line,
    direct_ssh_install_script,
    direct_ssh_revoke_script,
)
from multivac_rsi.compute.transport import CommandTransport, LocalTransport

_BOUNDARY_PROBE_TIMEOUT_S = 90

# Transient cluster control-plane rejections during ``rjob submit`` (for example,
# kubebrain admission webhook timing out while querying quota-manager-webserver).
# Retried only when ``rjob submit`` exited non-zero without creating a job.
_SUBMIT_RETRY_BACKOFF_S = (5.0, 15.0, 30.0)
_TRANSIENT_SUBMIT_ERROR_RE = re.compile(
    r"context deadline exceeded"
    r"|quota-manager-webserver"
    r"|i/o timeout"
    r"|TLS handshake timeout"
    r"|connection refused"
    r"|connection reset by peer"
    r"|the server is currently unable to handle the request"
    r"|TooManyRequests"
    r"|\b50[234]\b"
    r"|unexpected EOF",
    re.IGNORECASE,
)


def _is_transient_submit_error(text: str) -> bool:
    if not text or _CREATED_NAME_RE.search(text):
        return False
    return bool(_TRANSIENT_SUBMIT_ERROR_RE.search(text))


def _probe_failure_detail(result: ExecResult) -> str:
    """Return bounded transport/exit diagnostics without leaking remote probe stderr."""
    if not result.timed_out and not result.exit_code:
        return ""
    err = (result.stderr or "").strip()
    tail = err[-240:] if len(err) > 240 else err
    if result.timed_out:
        return f" (timed out: {tail})" if tail else " (timed out)"
    if result.exit_code == 255:
        return f" (exit 255: {tail})" if tail else " (exit 255)"
    return f" (exit {result.exit_code})"


_NO_SERVICE_ACCOUNT_SUBMIT = """
OFFLINE_LOOPBACK = False
BOOTSTRAP_CAPABILITIES = []
from brainpp.rjob.struct import Job
from brainpp.rjob.__main__ import main
original = Job.to_k8s_template
def private_worker_template(self, *args, **kwargs):
    document = original(self, *args, **kwargs)
    tasks = document['spec']['taskSpecs']
    if not tasks:
        raise RuntimeError('rjob submission has no task templates')
    for task in tasks.values():
        pod = task['template']['spec']
        pod['automountServiceAccountToken'] = False
        if OFFLINE_LOOPBACK or BOOTSTRAP_CAPABILITIES:
            # Trusted namespace bootstrap needs NET_ADMIN to bring up lo.
            # The process boundary clears capabilities before research exec.
            for container in pod['containers']:
                security = container.setdefault('securityContext', {})
                capabilities = security.setdefault('capabilities', {})
                added = capabilities.setdefault('add', [])
                requested = list(BOOTSTRAP_CAPABILITIES)
                if OFFLINE_LOOPBACK and 'NET_ADMIN' not in requested:
                    requested.append('NET_ADMIN')
                for value in requested:
                    if value not in added:
                        added.append(value)
    return document
Job.to_k8s_template = private_worker_template
main()
"""

_CREDENTIAL_BOUNDARY_PROBE = """
import os,pathlib,sys
paths = ['/var/run/secrets/kubernetes.io/serviceaccount/token', '/.auth', '/root/.auth',
         '/root/.kube/config', '/root/.ssh/id_rsa', '/root/.ssh/id_ed25519']
names = ['BRAINPP_ACCESS_KEY_ID', 'BRAINPP_SECRET_ACCESS_KEY', 'RJOB_TOKEN', 'RJOB_API_KEY',
         'KUBECONFIG', 'KUBE_TOKEN', 'SSH_AUTH_SOCK']
found = [path for path in paths if pathlib.Path(path).exists()]
found += [name for name in names if os.environ.get(name)]
if found:
    print('Management credential paths/names found: ' + ', '.join(found))
    sys.exit(23)
"""

_PRIVATE_ENV_NAMES = ['BRAINPP_ACCESS_KEY_ID','BRAINPP_SECRET_ACCESS_KEY','RJOB_TOKEN','RJOB_API_KEY','KUBECONFIG','KUBE_TOKEN','SSH_AUTH_SOCK']
_DEFAULT_PROCESS_BOUNDARY = {
    'deny_read_roots':['/.auth','/root/.auth','/root/.ssh','/root/.kube','/var/run/secrets'],
    'writable_roots':['/workspace','/job','/tmp','/dev/shm'],
    'prepare_roots':['/workspace','/job'], 'home':'/workspace/.rsi-home',
    'scrub_environment':_PRIVATE_ENV_NAMES,
    'writable_devices':['/dev/null','/dev/zero','/dev/random','/dev/urandom',
        '/dev/nvidiactl','/dev/nvidia-uvm','/dev/nvidia-uvm-tools',
        *['/dev/nvidia'+str(i) for i in range(16)]]}

_CONFINED_CREDENTIAL_PROBE = """
import os,sys
names=['BRAINPP_ACCESS_KEY_ID','BRAINPP_SECRET_ACCESS_KEY','RJOB_TOKEN','RJOB_API_KEY','KUBECONFIG','KUBE_TOKEN','SSH_AUTH_SOCK']
if any(os.environ.get(name) for name in names):sys.exit(23)
paths=['/.auth/accesskey_id','/.auth/accesskey_secret','/root/.auth/accesskey_secret',
       '/var/run/secrets/kubernetes.io/serviceaccount/token','/root/.kube/config',
       '/root/.ssh/id_rsa','/root/.ssh/id_ed25519']
paths += ['/proc/1/root'+p for p in paths[:2]]
paths += ['/proc/self/root'+p for p in paths[:2]]
for path in paths:
    try:
        descriptor=os.open(path,os.O_RDONLY)
        os.close(descriptor)
        sys.exit(23)  # Never read credential bytes, even on failure.
    except (PermissionError,FileNotFoundError):pass
"""

_PACK_FILE = """
import pathlib,sys,tarfile
path=pathlib.Path(sys.argv[1])
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as archive:
    archive.add(path,arcname=path.name,recursive=True)
"""

_RECEIVE_FILE = """
import os,pathlib,shutil,sys,tarfile,tempfile
destination=pathlib.Path(sys.argv[1])
if destination.is_symlink():
    raise PermissionError('unsafe artifact symlink')
with tarfile.open(fileobj=sys.stdin.buffer,mode='r|') as archive:
    for member in archive:
        parts=pathlib.PurePosixPath(member.name).parts
        if not (member.isfile() or member.isdir()) or not parts or parts[0]!='payload' or '..' in parts:
            raise PermissionError('unsafe artifact member')
        cur=destination
        for part in parts[1:]:
            cur=cur/part
            if cur.is_symlink():
                raise PermissionError('unsafe artifact symlink')
        path=cur
        if member.isdir():
            path.mkdir(parents=True,exist_ok=True)
        else:
            path.parent.mkdir(parents=True,exist_ok=True)
            source=archive.extractfile(member)
            fd,tmp_name=tempfile.mkstemp(dir=str(path.parent),prefix='.rsi-part-')
            fd_owned=True
            try:
                with os.fdopen(fd,'wb') as output:
                    fd_owned=False
                    shutil.copyfileobj(source,output)
                os.chmod(tmp_name,member.mode & 0o777)
                os.replace(tmp_name,path)
            except BaseException:
                if fd_owned:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
"""

RSI_MOUNT_DST = "/workspace/mount_space"
RSI_FUSE_ARG = ("--custom-resources", "brainpp.cn/fuse=1")
_FORBIDDEN_RSI_NAMES = frozenset({"", ".", "..", "test_mount"})
#: rjob's submit flag for tags a job's node must not carry (one comma-separated value).
_NEGATIVE_TAGS = "--negative-tags"

_REPLICA_RE = re.compile(
    r"replica\s+(?P<name>[A-Za-z0-9._-]+)\s*:\s*(?P<state>[A-Za-z]+)"
    # ``rjob get`` names the node a placed replica runs on after its state:
    # "replica <name>: STOPPED, gpu-...-1869.host.<domain>". A replica the
    # scheduler has not placed has no node, so the group is optional.
    #
    # The separator is spaces and tabs, never a newline: ``\s`` would let the
    # group reach past the end of the replica's line and read the first token
    # of the next one as the node. Both callers concatenate stderr after
    # stdout, and rjob writes to stderr on this host, so a line after the
    # replica line is ordinary. Since the queue is now told from the boot by
    # whether a node is named, a node read out of a timestamp would put an
    # unplaced replica back on the boot bound.
    r"(?:[ \t]*,[ \t]*(?P<node>[A-Za-z0-9][A-Za-z0-9._-]*))?",
    re.IGNORECASE,
)
_JOB_STATE_RE = re.compile(
    r"rjob\s+(?P<name>[A-Za-z0-9._-]+)(?:\s*\([^)]*\))?\s*:\s*(?P<state>[A-Za-z]+)",
    re.IGNORECASE,
)
_CREATED_NAME_RE = re.compile(
    r"created\s+rjob_name:\s*(?P<name>[A-Za-z0-9._-]+)",
    re.IGNORECASE,
)
_META_NAME_RE = re.compile(
    r"use\s+(?P<name>[A-Za-z0-9._-]+)\s+as\s+metadata\s+name",
    re.IGNORECASE,
)


def _default_identity() -> Path | None:
    for key in ("MULTIVAC_RSI_RJOB_SSH_IDENTITY", "RSI_RJOB_SSH_IDENTITY"):
        raw = os.environ.get(key)
        if raw:
            p = Path(raw).expanduser()
            if p.is_file():
                return p
    home = Path.home()
    for name in ("id_ed25519", "id_rsa", "id_ed25519_h_to_p"):
        p = home / ".ssh" / name
        if p.is_file():
            return p
    return None


def _required_option(name: str, value: object, source: str | None = None) -> str:
    """Deployment values come from backend options or the site profile only."""
    if isinstance(value, Path):
        value = str(value)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"rjob backend requires option {name!r} "
            f"({source or f'site profile field rjob_{name}'}); there is no platform default"
        )
    return value.strip()


def _gpfs_uri(name: str, value: str) -> str:
    prefix = value.rstrip("/")
    if (not prefix.startswith("gpfs://") or ":" in prefix[7:] or "//" in prefix[7:]
            or ".." in prefix.split("/") or any(char in prefix for char in ("\\", "\x00", "\n", "\r"))):
        raise ValueError(f"{name} must be a canonical GPFS path")
    return prefix


#: How long a caller waits for a job that already ran to read RUNNING again.
RAN_WAIT_S = 60.0


class SchedulerUnavailableBeforeDispatch(BackendError):
    """The scheduler could not be asked about the job, so no command was sent.

    Raised only where the call stops before anything reaches the unit: the
    ``rjob get`` that precedes every exec and upload. ``dispatched = False`` is
    what the gateway reads (an attribute, never the message) before it sends
    the call again; every other error here stays unmarked.
    """

    dispatched = False


@dataclass
class _Job:
    job_name: str
    lease_id: str
    created: float
    image: str
    gpu: int
    platform_rsi_name: str = ""
    replica: str | None = None
    node: str | None = None  # where the scheduler placed the replica, once it has
    ssh_user: str | None = None
    ssh_host: str = ""
    state: BackendState = BackendState.PENDING
    #: Seen RUNNING on a placed replica at least once. A job that ran is never
    #: back in the queue (``--auto-restart=false``), so after this an empty
    #: ``rjob get`` is not "pending" and no caller waits for it to boot again.
    ran: bool = False
    log_lines: list[tuple[float, str]] = field(default_factory=list)
    lock: threading.RLock = field(default_factory=threading.RLock)
    destroyed: bool = False
    credential_boundary_checked: bool = False
    boundary_python: str | None = None
    relay_python: str | None = None
    platform_runtime_installed: bool = False
    network: NetworkMode = NetworkMode.OPEN
    offline_loopback: bool = False
    # The namespace this job was submitted into. Every later call about this
    # job (get/logs/stop/delete) must resolve the same one, or it reads a
    # namespace where the job does not exist.
    namespace: str = ""
    placeholder_s: int = 0  # how long this job's finite placeholder keeps it alive
    last_status_monotonic: float = 0.0


@dataclass
class _InflightRefresh:
    done: threading.Event = field(default_factory=threading.Event)
    state: BackendState | None = None
    error: BaseException | None = None


def _validated_positive_seconds(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return numeric


#: Raw job/replica states after which the workload holds no cluster resources.
#: ``STOPPING`` is deliberately absent: the pod (and its cards) are still there.
_RELEASED_STATES = frozenset({
    "STOPPED", "SUCCEEDED", "SUCCEED", "SUCCESS", "FAILED", "ERROR",
    "DELETED", "PREEMPTED",
})


class RjobRlaunchBackend:
    """Real rjob adapter behind the unified lease / entry / connect surface."""

    def __init__(
        self,
        *,
        transport: CommandTransport | None = None,
        rjob_bin: str = "rjob",
        control_python: str = "/usr/bin/python3",
        worker_python: str | None = None,
        worker_python_by_image: Mapping[str, str] | None = None,
        automount_service_account_token: bool = False,
        enforce_network_policy: bool = False,
        offline_loopback: bool = False,
        worker_bootstrap_capabilities: Sequence[str] = (),
        process_boundary_policy: Mapping[str, object] | None = None,
        proc_runtime_writes: bool = False,
        pseudo_terminal_devices: bool = False,
        charged_group: str | None = None,
        namespace: str = "",
        gpu_charged_group: str = "",
        gpu_namespace: str | None = None,
        gpu_private_machine: str | None = None,
        gpu_ssh_namespace: str | None = None,
        image: str | None = None,
        max_gpu_per_lease: int = 1,
        enable_sshd: bool = True,
        private_machine: str = "group",
        preemptible: str = "no",
        auto_restart: str = "false",
        default_cpu: float = 4.0,
        default_memory_mb: int = 8192,
        ssh_gateway: str | None = None,
        ssh_namespace: str | None = None,
        ssh_cluster_user: str | None = None,
        ssh_container_user: str = "root",
        identity_file: str | Path | None = None,
        job_prefix: str = "rsi",
        poll_interval_s: float = 2.0,
        poll_max_interval_s: float = 30.0,
        ready_timeout_s: float = 300.0,
        keep_job_on_destroy: bool = False,
        delete_job_on_destroy: bool = False,
        extra_submit_args: Sequence[str] = (),
        rsi_host_root: str | Path | None = None,
        rsi_gpfs_prefix: str | None = None,
        gpfs_host_base: str | Path | None = None,
        gpfs_uri_base: str | None = None,
        workspace_mode: int = 0o755,
        transfer_temp_root: str | Path | None = None,
        direct_ssh_port: int | None = None,
        placeholder_max_s: int | None = None,
        release_confirm_timeout_s: float = 180.0,
        avoid_node_tag: str | None = None,
        placement_zero_card_only: Mapping[str, object] | None = None,
        placement_carded_fallback: Mapping[str, object] | None = None,
    ) -> None:
        self._transport = transport or LocalTransport()
        # How long a job's placeholder may keep it alive (multivac_rsi.compute.placeholder).
        self._placeholder = PlaceholderBound.from_options(placeholder_max_s)
        self._rjob = rjob_bin
        if not isinstance(automount_service_account_token, bool):
            raise ValueError("automount_service_account_token must be boolean")
        self._control_python = control_python
        if worker_python is not None:
            if (not isinstance(worker_python, str) or not worker_python
                    or worker_python == '/' or worker_python.startswith('//')
                    or not PurePosixPath(worker_python).is_absolute()
                    or worker_python != PurePosixPath(worker_python).as_posix()
                    or ".." in PurePosixPath(worker_python).parts
                    or any(char in worker_python for char in ("\\", "\x00", "\n", "\r"))):
                raise ValueError("worker_python must be a canonical absolute POSIX path")
        self._worker_python = worker_python
        if worker_python_by_image is not None and not isinstance(worker_python_by_image, Mapping):
            raise ValueError('worker_python_by_image must be a mapping of pinned images to paths')
        self._worker_python_by_image = dict(worker_python_by_image or {})
        for image_key, path in self._worker_python_by_image.items():
            if not isinstance(image_key, str) or not re.fullmatch(r'[^@\s]+/[^@\s]+@sha256:[0-9a-f]{64}', image_key):
                raise ValueError('worker_python_by_image requires digest-pinned image keys')
            if (not isinstance(path, str) or not path or path == '/' or path.startswith('//')
                    or not PurePosixPath(path).is_absolute() or path != PurePosixPath(path).as_posix()
                    or '..' in PurePosixPath(path).parts or any(char in path for char in ('\\', '\x00', '\n', '\r'))):
                raise ValueError('worker_python_by_image paths must be canonical absolute POSIX paths')
        if not isinstance(enforce_network_policy, bool):
            raise ValueError('enforce_network_policy must be boolean')
        if enforce_network_policy and automount_service_account_token:
            raise ValueError('enforce_network_policy requires controlled execution without service account tokens')
        self._enforce_network_policy = enforce_network_policy
        if not isinstance(offline_loopback, bool):
            raise ValueError('offline_loopback must be boolean')
        if offline_loopback and not enforce_network_policy:
            raise ValueError('offline_loopback requires enforced network policy')
        self._offline_loopback = offline_loopback
        self._automount_service_account_token = automount_service_account_token
        if (not isinstance(worker_bootstrap_capabilities, (tuple, list))
                or any(not isinstance(value, str) or value not in {'SYS_ADMIN', 'NET_ADMIN'}
                    for value in worker_bootstrap_capabilities)
                or len(set(worker_bootstrap_capabilities)) != len(worker_bootstrap_capabilities)):
            raise ValueError('worker bootstrap capabilities must be unique SYS_ADMIN/NET_ADMIN entries')
        if worker_bootstrap_capabilities and automount_service_account_token:
            raise ValueError('worker bootstrap capabilities require no service account token')
        self._worker_bootstrap_capabilities = tuple(worker_bootstrap_capabilities)
        if process_boundary_policy is not None and 'network' in process_boundary_policy:
            raise ValueError('network is resolved from role policy; use enforce_network_policy')
        self._process_boundary_policy = copy.deepcopy(dict(process_boundary_policy or _DEFAULT_PROCESS_BOUNDARY))
        if not isinstance(proc_runtime_writes, bool):
            raise ValueError("proc_runtime_writes must be boolean")
        if proc_runtime_writes:
            self._process_boundary_policy['proc_runtime_writes'] = True
        if not isinstance(pseudo_terminal_devices, bool):
            raise ValueError('pseudo_terminal_devices must be boolean')
        if pseudo_terminal_devices:
            # A Harness that drives its CLI through a terminal opens
            # /dev/ptmx read-write.  The read grant every public path
            # already carries is not enough, and the denial surfaces as
            # pty.openpty's fallback message 'out of pty devices', which
            # names neither the device nor the boundary.  Granting the two
            # devices is the whole permission: no new writable root, and
            # the kernel -- not research code -- creates the slave node.
            devices = list(self._process_boundary_policy.get('writable_devices', []))
            for device in ('/dev/ptmx', '/dev/pts'):
                if device not in devices:
                    devices.append(device)
            self._process_boundary_policy['writable_devices'] = devices
        if worker_python is not None and any(PurePosixPath(worker_python).is_relative_to(PurePosixPath(root))
                for root in self._process_boundary_policy['writable_roots']):
            raise ValueError("worker_python must be outside research writable roots")
        if any(PurePosixPath(path).is_relative_to(PurePosixPath(root))
               for path in self._worker_python_by_image.values()
               for root in self._process_boundary_policy['writable_roots']):
            raise ValueError('worker_python_by_image must be outside research writable roots')
        self._process_boundary_source = Path(process_boundary.__file__).read_text(encoding='utf-8')
        self._charged_group = _required_option("charged_group", charged_group)
        # Empty means "emit no flag and set no variable", the same escape
        # private_machine has. A namespace with whitespace in it would be
        # silently mangled on the way to the CLI, so refuse it here.
        self._namespace = str(namespace or "").strip()
        if self._namespace != str(namespace or ""):
            raise ValueError("namespace must not be padded with whitespace")
        if any(ch.isspace() for ch in self._namespace):
            raise ValueError("namespace must not contain whitespace")
        self._default_image = _required_option("image", image)
        self._max_gpu = max(0, int(max_gpu_per_lease))
        self._enable_sshd = bool(enable_sshd)
        self._private_machine = private_machine
        # The carded side of a split quota, if this deployment has one -- and
        # most do not need one; see _quota_target. The namespace and
        # private-machine fall back to the 0-card ones when the profile names
        # only the group: one cluster, two quota groups.
        self._gpu_charged_group = str(gpu_charged_group or "").strip()
        if self._gpu_charged_group != str(gpu_charged_group or ""):
            raise ValueError("gpu_charged_group must not be padded with whitespace")
        if any(ch.isspace() for ch in self._gpu_charged_group):
            raise ValueError("gpu_charged_group must not contain whitespace")
        self._gpu_namespace = (self._namespace if gpu_namespace is None
                               else str(gpu_namespace).strip())
        self._gpu_private_machine = (private_machine if gpu_private_machine is None
                                     else gpu_private_machine)
        self._preemptible = preemptible
        # A job whose finite placeholder ended exits 0 and must leave the
        # scheduler; a restart would hold its resources for another lifetime.
        if str(auto_restart).strip().lower() != "false":
            raise ValueError("auto_restart must be false: a lease's job exits when its placeholder "
                             "ends and must not be restarted")
        self._auto_restart = "false"
        self._default_cpu = float(default_cpu)
        self._default_memory_mb = int(default_memory_mb)
        self._ssh_gateway = _required_option("ssh_gateway", ssh_gateway)
        self._ssh_namespace = _required_option("ssh_namespace", ssh_namespace)
        # A pod's ssh principal carries the namespace it runs in. Where a
        # split quota puts the carded lease in a different namespace, the
        # principal has to follow it or the channel cannot open -- which is
        # what ended ac001-val-inferlibs-20261105b, a run I had moved onto a
        # split it did not need. Defaulting to the 0-card namespace keeps
        # every existing deployment byte-identical, and a deployment billing
        # both sides to one group never reaches the other branch.
        self._gpu_ssh_namespace = (self._ssh_namespace if gpu_ssh_namespace is None
                                   else str(gpu_ssh_namespace).strip())
        # 0-card fields this unit took from its run's placement (multivac_rsi.placement),
        # with the values taken: a carded lease that would fall back to one of
        # them takes the unit's value without the run's placement instead, and
        # is refused when that value is unknown -- never moved into the run's pool.
        from multivac_rsi_runtime_rjob.deployment import CARDED
        taken = placement_zero_card_only or {}
        fallback = placement_carded_fallback or {}
        for name, mapping in (("placement_zero_card_only", taken), ("placement_carded_fallback", fallback)):
            if not isinstance(mapping, Mapping) or not set(mapping) <= set(CARDED):
                raise ValueError(name + " must map fields of " + ", ".join(CARDED) + " to values")
        current = {"charged_group": self._charged_group, "namespace": self._namespace,
                   "private_machine": private_machine, "ssh_namespace": self._ssh_namespace}
        inherited = {key for key, value in taken.items() if current[key] == value}
        refused: set[str] = set()

        def carded(key: str, value):
            if key not in inherited:
                return value
            if fallback.get(key) is None:
                refused.add(key)
                return value
            return fallback[key]

        self._carded_unsplit: tuple[str, str, object] | None = None
        if inherited:
            if self._gpu_charged_group:
                if gpu_namespace is None:
                    self._gpu_namespace = str(carded("namespace", self._namespace))
                if gpu_private_machine is None:
                    self._gpu_private_machine = carded("private_machine", private_machine)
            else:
                self._carded_unsplit = (str(carded("charged_group", self._charged_group)),
                                        str(carded("namespace", self._namespace)),
                                        carded("private_machine", private_machine))
            if gpu_ssh_namespace is None:
                self._gpu_ssh_namespace = str(carded("ssh_namespace", self._ssh_namespace))
        self._zero_card_only = tuple(sorted(refused))
        self._ssh_cluster_user = _required_option("ssh_cluster_user", ssh_cluster_user)
        self._ssh_container_user = ssh_container_user
        if direct_ssh_port is not None and (type(direct_ssh_port) is not int or not 0 < direct_ssh_port < 65536):
            raise ValueError("direct_ssh_port must be a TCP port")
        self._direct_ssh_port = direct_ssh_port
        ident = Path(identity_file).expanduser() if identity_file else _default_identity()
        self._identity_file = ident
        self._job_prefix = job_prefix
        self._poll_interval_s = max(0.5, _validated_positive_seconds("poll_interval_s", poll_interval_s))
        self._poll_max_interval_s = max(
            self._poll_interval_s,
            _validated_positive_seconds("poll_max_interval_s", poll_max_interval_s),
        )
        self._ready_timeout_s = max(30.0, float(ready_timeout_s))
        if keep_job_on_destroy and delete_job_on_destroy:
            raise ValueError(
                "delete_job_on_destroy and keep_job_on_destroy are mutually "
                "exclusive (hold vs explicit purge)"
            )
        # False does not mean delete. Default release is rjob stop.
        self._keep_job_on_destroy = bool(keep_job_on_destroy)
        self._delete_job_on_destroy = bool(delete_job_on_destroy)
        # How long destroy waits for the scheduler to show the job stopped.
        # Past it the release is reported unconfirmed, never gone.
        self._release_confirm_timeout_s = max(0.0, float(release_confirm_timeout_s))
        self._extra_submit_args = tuple(extra_submit_args)
        # The scheduler tag that names one node, with a ``{node}`` placeholder
        # -- e.g. ``"node/{node}"`` -- for keeping later submissions off a node
        # a lease failed on. Deployment configuration, because the tag form is
        # the cluster's; with none declared ``avoid_node`` declines and no
        # submission changes.
        if avoid_node_tag is not None and (not isinstance(avoid_node_tag, str)
                                           or "{node}" not in avoid_node_tag or "," in avoid_node_tag):
            raise ValueError("avoid_node_tag must be one tag containing the {node} placeholder")
        self._avoid_node_tag = avoid_node_tag
        self._avoided_nodes: list[str] = []
        # Platform-owned RSI directory. The agent never supplies this path.
        self._rsi_host_root = Path(_required_option(
            "rsi_host_root", rsi_host_root, "run config compute options, e.g. {run_dir}")).resolve()
        if rsi_gpfs_prefix is not None:
            self._rsi_gpfs_prefix = _gpfs_uri("rsi_gpfs_prefix", str(rsi_gpfs_prefix))
        elif gpfs_host_base is None or gpfs_uri_base is None:
            raise ValueError(
                "rjob backend requires rsi_gpfs_prefix, or gpfs_host_base and gpfs_uri_base "
                "(site profile fields rjob_gpfs_host_base/rjob_gpfs_uri_base) to mount "
                "rsi_host_root; there is no platform default")
        else:
            uri_base = _gpfs_uri("gpfs_uri_base", str(gpfs_uri_base))
            try:
                relative = self._rsi_host_root.relative_to(Path(gpfs_host_base).resolve())
            except ValueError:
                raise ValueError(
                    f"rsi_host_root {str(self._rsi_host_root)!r} is outside gpfs_host_base "
                    f"{str(gpfs_host_base)!r}; set rsi_gpfs_prefix explicitly") from None
            relative_path = relative.as_posix()
            self._rsi_gpfs_prefix = uri_base if relative_path == "." else uri_base + "/" + relative_path
        if isinstance(workspace_mode, bool) or not isinstance(workspace_mode, int) or not 0 <= workspace_mode <= 0o777:
            raise ValueError("workspace_mode must be an integer permission mode between 0 and 0o777")
        self._workspace_mode = workspace_mode
        self._transfer_temp_root = Path(transfer_temp_root).resolve() if transfer_temp_root else None
        if self._transfer_temp_root is not None:
            self._transfer_temp_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Shared RSI directory name for this adapter instance. First lease may
        # create it; Role.DEPLOY / TRAIN / INFER remount it and must not mkdir
        # a new child. WORKER still creates a new child.
        self._platform_rsi_name: str | None = None
        self._remount_roles = frozenset({Role.DEPLOY, Role.TRAIN, Role.INFER})
        self._workspace_restore_binding = None
        self._jobs: dict[str, _Job] = {}
        self._inflight_refresh: dict[str, _InflightRefresh] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ caps
    def supports(self, feature: str) -> bool:
        if feature == "offline_loopback":
            return self._offline_loopback
        if feature == "transfer_control":  # the confined tar stream; scp (service-account mode) has none
            return not self._automount_service_account_token
        return feature in {
            "capabilities",
            "declare",
            "lifecycle",
            "provision",
            "exec",
            "copy",
            "destroy",
            "sessions",
        }

    def capabilities(self) -> Capabilities:
        return Capabilities(
            name="rjob-rlaunch",
            env_out_of_band=True,
            max_gpu_per_lease=self._max_gpu,
            gpu_types=(
                frozenset({"A100-80G", "H800", "H200"}) if self._max_gpu > 0 else frozenset()
            ),
            network_modes=frozenset({NetworkMode.OPEN, NetworkMode.NONE}) if self._enforce_network_policy else frozenset({NetworkMode.OPEN}),
            read_only_mounts=False,
            read_write_mounts=False,
            retained_workspace_restore=True,
            env_injection=True,
            sessions=self._enable_sshd,
            direct_ssh=self._enable_sshd and self._direct_ssh_port is not None,
            exec_inactivity_bound=self._enable_sshd,
            # Detached sessions: see the "tracked executions" section below.
            tracked_executions=self._enable_sshd,
            exclusive=True,
            measures_gpu_time=False,
            measures_gpu_idle=False,
            may_queue=True,
            may_preempt=True,
            supports_pools=True,
            protected_runtime=not self._automount_service_account_token and not any(
                root in {'/', '/opt'} or root.startswith('/opt/multivac-rsi-runtime')
                for root in self._process_boundary_policy['writable_roots']),
            offline_loopback=self._offline_loopback,
            bounded_placeholder=True,
            status_poll_min_s=self._poll_interval_s,
            status_poll_max_s=self._poll_max_interval_s,
            notes=(
                "real PJLab rjob; zero mounts; SSH keys adapter-held; "
                "gpu metrics not sampled; finite placeholder sleep"
            ),
        )

    # ---------------------------------------------------------------- helpers
    def _rjob_env(self, namespace: str | None = None) -> dict[str, str] | None:
        """Namespace environment for *every* rjob call, not just submit.

        ``rjob list``/``get``/``events``/``logs``/``delete``/``stop`` have no
        namespace flag at all. They resolve it from ``KUBEBRAIN_NAMESPACE``
        (``brainpp/rjob/client.py``), so a job created elsewhere is simply
        invisible to them and ``rjob delete`` answers "non-existent".
        Observation has to carry the same namespace the submit used, which
        for a carded lease of a split deployment is ``gpu_namespace``, not
        ``namespace``: pass the job's own ``namespace``.
        """
        chosen = self._namespace if namespace is None else namespace
        if not chosen:
            return None
        return {"KUBEBRAIN_NAMESPACE": chosen}

    def _run_rjob(self, args: list[str], *, timeout_s: float, offline_loopback: bool = False,
                  namespace: str | None = None) -> tuple[str, str]:
        is_submit = bool(args and args[0] == "submit")
        argv = [self._rjob, *args]
        if is_submit and not self._automount_service_account_token:
            # The installed CLI has no flag for this Pod field. Use its own
            # SDK and parser, changing the generated task templates before
            # creation. Auth stays on the control plane. Never fall back to
            # a credential-bearing worker if the SDK/schema is unsupported.
            program = _NO_SERVICE_ACCOUNT_SUBMIT.replace('OFFLINE_LOOPBACK = False', 'OFFLINE_LOOPBACK = True', 1) if offline_loopback else _NO_SERVICE_ACCOUNT_SUBMIT
            program = program.replace('BOOTSTRAP_CAPABILITIES = []',
                'BOOTSTRAP_CAPABILITIES = '+json.dumps(list(self._worker_bootstrap_capabilities)), 1)
            argv = [self._control_python, "-c", program, *args]
        env = self._rjob_env(namespace)
        delays = _SUBMIT_RETRY_BACKOFF_S if is_submit else ()
        for attempt in range(len(delays) + 1):
            res = self._transport.run(argv, timeout_s=timeout_s, env=env)
            if res.timed_out:
                raise BackendError(f"rjob timed out: {' '.join(args[:4])}...")
            if res.exit_code == 0:
                return res.stdout, res.stderr
            combined = (res.stdout or "") + "\n" + (res.stderr or "")
            if attempt < len(delays) and _is_transient_submit_error(combined):
                time.sleep(delays[attempt])
                continue
            raise BackendError(
                f"rjob {' '.join(args[:3])} failed rc={res.exit_code}: "
                f"{(res.stderr or res.stdout)[-800:]}"
            )
        raise BackendError(f"rjob {' '.join(args[:3])} failed")

    def _log(self, job: _Job, line: str) -> None:
        with job.lock:
            job.log_lines.append((time.time(), line))

    def _rsi_dir_name_ok(self, name: str) -> bool:
        if name in _FORBIDDEN_RSI_NAMES or "/" in name or "\\" in name:
            return False
        if ".." in name or name.startswith("."):
            return False
        return True

    def _create_platform_rsi_dir(self) -> str:
        """Create one new child under the platform root. Never uses an agent path."""
        root = self._rsi_host_root
        if not root.is_dir():
            raise BackendError(
                f"RSI host root is not a directory: {root}. "
                "The platform creates only a new child, not the parent."
            )
        for _ in range(5):
            stamp = time.strftime("%Y%m%d-%H%M%S")
            name = f"rsi-{stamp}-{uuid.uuid4().hex[:8]}"
            if not self._rsi_dir_name_ok(name):
                continue
            path = root / name
            if path.parent != root:
                raise BackendError("refusing an RSI directory that is not a direct child")
            try:
                path.mkdir(mode=self._workspace_mode, exist_ok=False)
            except FileExistsError:
                continue
            # Apply explicitly: the Host umask must not remove permissions
            # required by a differently mapped container uid on shared storage.
            # Only fresh adapter-owned directories are changed; never chmod
            # a pre-existing mount or any user-supplied tree.
            path.chmod(self._workspace_mode)
            return name
        raise BackendError("could not create a new RSI directory")

    def _platform_rsi_mount(self, name: str) -> Mount:
        if not self._rsi_dir_name_ok(name):
            raise BackendError(
                f"refusing RSI directory name {name!r}; "
                "not test_mount, not the parent, not an agent path"
            )
        return Mount(
            src=f"{self._rsi_gpfs_prefix}/{name}",
            dst=RSI_MOUNT_DST,
            read_only=False,
        )

    def ensure_platform_rsi_dir(self, name: str | None = None) -> str:
        """Create or bind the platform RSI directory without submitting a lease.

        Host copies ``self/<generation>/`` here *before* Role.TRAIN so the
        worker remount sees the full checkpoint. ``name`` must be a direct
        child of the platform root (same rules as ``_create_platform_rsi_dir``).
        """
        if name is not None:
            raw = str(name).strip()
            if not self._rsi_dir_name_ok(raw):
                raise BackendError(f"refusing RSI directory name {name!r}")
            path = self._rsi_host_root / raw
            if path.parent != self._rsi_host_root:
                raise BackendError("refusing an RSI directory that is not a direct child")
            try:
                path.mkdir(mode=self._workspace_mode, exist_ok=False)
            except FileExistsError:
                if path.is_symlink() or not path.is_dir():
                    raise BackendError("RSI directory must be an ordinary directory")
            else:
                path.chmod(self._workspace_mode)
            self._platform_rsi_name = raw
            return raw
        if self._platform_rsi_name:
            path = self._rsi_host_root / self._platform_rsi_name
            if not path.is_dir():
                raise BackendError(f"RSI directory missing: {path}")
            return self._platform_rsi_name
        name = self._create_platform_rsi_dir()
        self._platform_rsi_name = name
        return name

    def prepare_workspace_restore(self,workspace: Path,role: Role) -> None:
        """Bind one recreated runtime to an existing directory without chmod/copy.

        This does not reattach a stopped scheduler job. Its caller must verify
        predecessor termination and frozen run/session identities first.
        """
        workspace=Path(workspace)
        role=Role(role)
        if role not in {Role.AGENT,Role.WORKER} or workspace.is_symlink() or not workspace.is_dir():
            raise BackendError('invalid retained runtime workspace')
        workspace=workspace.resolve()
        if workspace.parent!=self._rsi_host_root or not self._rsi_dir_name_ok(workspace.name):
            raise BackendError('retained workspace is outside backend run root')
        with self._lock:
            if self._workspace_restore_binding is not None:
                raise BackendError('a workspace restoration is already prepared')
            self._workspace_restore_binding=(role,workspace.name)

    def _resolve_platform_rsi_dir(self, role: Role) -> str:
        """Return the RSI directory name to mount.

        * ``Role.DEPLOY`` / ``TRAIN`` / ``INFER`` with an existing platform dir
          → remount (no mkdir).
        * Otherwise (first lease, or ``Role.WORKER``) → create a new child.
        """
        if self._workspace_restore_binding is not None and role==self._workspace_restore_binding[0]:
            name=self._workspace_restore_binding[1]
            path=self._rsi_host_root/name
            if path.is_symlink() or not path.is_dir():raise BackendError('retained workspace disappeared')
            self._workspace_restore_binding=None
            self._platform_rsi_name=name
            return name
        if role in self._remount_roles and self._platform_rsi_name:
            name = self._platform_rsi_name
            path = self._rsi_host_root / name
            if not path.is_dir():
                raise BackendError(
                    f"RSI directory missing for {role.value} remount: {path}. "
                    "Remount must use the existing directory, not mkdir a new child."
                )
            return name
        name = self._create_platform_rsi_dir()
        self._platform_rsi_name = name
        return name

    def _same_platform_mount(self, mount: Mount, name: str) -> bool:
        expected = self._platform_rsi_mount(name)
        return (
            mount.src == expected.src
            and mount.dst == expected.dst
            and mount.read_only is False
        )

    def _reject_mounts(
        self,
        mounts: tuple[Mount, ...] | Sequence[Mount],
        *,
        platform_name: str | None = None,
    ) -> None:
        """Reject every mount except the one platform RSI directory for this call.

        Agent policy mounts are never the platform mount. Passing
        ``platform_name`` allows only that exact child (created or remounted).
        """
        leftover: list[Mount] = []
        for mount in mounts:
            if platform_name and self._same_platform_mount(mount, platform_name):
                continue
            leftover.append(mount)
        if leftover:
            raise BackendError(
                "RjobRlaunchBackend refuses mounts other than the one platform "
                "RSI directory; "
                f"got {len(leftover)} other mount(s). Agent cannot set a GPFS path."
            )

    def _job(self, h: Handle) -> _Job:
        key = str(h)
        with self._lock:
            job = self._jobs.get(key)
        if job is None or job.destroyed:
            raise BackendError(f"rjob handle {h} does not exist")
        return job

    def _parse_get(self, text: str) -> tuple[str | None, str | None, str | None]:
        job_state, replica, replica_state, _node = self._parse_get_placed(text)
        return job_state, replica, replica_state

    def _parse_get_placed(self, text: str) -> tuple[str | None, str | None, str | None, str | None]:
        """``_parse_get`` and the node the replica is on (None until placed)."""
        job_state = None
        m = _JOB_STATE_RE.search(text)
        if m:
            job_state = m.group("state").upper()
        replica = replica_state = node = None
        for rm in _REPLICA_RE.finditer(text):
            replica = rm.group("name")
            replica_state = rm.group("state").upper()
            node = rm.group("node")
            break
        return job_state, replica, replica_state, node

    def node_of(self, h: Handle) -> str | None:
        """The node the scheduler placed this job's replica on, as last observed.

        No scheduler call: it is what the last ``rjob get`` said, so a job that
        was never created (a refused submission) or never placed has none.
        """
        with self._lock:
            job = self._jobs.get(str(h))
        return None if job is None else job.node

    #: One ``rjob events`` line: "MM-DD HH:MM:SS: <message> (<count>)".
    _EVENT_LINE = re.compile(r"^\d\d-\d\d \d\d:\d\d:\d\d: (?P<message>.*?)(?: \((?P<count>\d*)\))?$")

    def scheduler_reason(self, h: Handle) -> str | None:
        """The scheduler's last event on this job -- why it is not placed, when it says.

        Read from ``rjob events <job>`` in the job's own namespace (the CLI
        prints "MM-DD HH:MM:SS: <message> (<count>)" per event, oldest first).
        The gateway reads it before it stops a lease that waited past its
        placement timeout, so the record names the quota refusal or the
        unschedulable selector rather than only "pending". None when the job
        was never created or the scheduler says nothing.
        """
        with self._lock:
            job = self._jobs.get(str(h))
        if job is None:
            return None
        out, _err = self._run_rjob(["events", job.job_name], timeout_s=60, namespace=job.namespace)
        for line in reversed([line.strip() for line in (out or "").splitlines() if line.strip()]):
            match = self._EVENT_LINE.match(line)
            if match is None:
                continue
            message = match.group("message").strip()
            count = match.group("count")
            if message:
                return message + (f" (x{count})" if count and count != "1" else "")
        return None

    def avoid_node(self, node: str) -> bool:
        """Keep later submissions of this backend off ``node``; whether it can.

        Declines (False) when the deployment declared no ``avoid_node_tag``.
        """
        node = str(node or "").strip()
        if not self._avoid_node_tag or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,252}", node):
            return False
        with self._lock:
            if node not in self._avoided_nodes:
                self._avoided_nodes.append(node)
        return True

    def _with_avoided_nodes(self, extra: Sequence[str]) -> list[str]:
        """``extra`` with every avoided node's tag added to the one negative-tags flag.

        rjob takes its negative tags as one comma-separated value, so a node a
        deployment already excludes (``extra_submit_args``) and a node a lease
        failed on go in the same flag: a second flag could replace the first.
        """
        args = [str(argument) for argument in extra]
        with self._lock:
            tags = [self._avoid_node_tag.replace("{node}", node) for node in self._avoided_nodes]
        if not tags:
            return args
        for index, argument in enumerate(args):
            if argument.startswith(_NEGATIVE_TAGS + "="):
                present = [tag for tag in argument.split("=", 1)[1].split(",") if tag]
                args[index] = _NEGATIVE_TAGS + "=" + ",".join(
                    [*present, *(tag for tag in tags if tag not in present)])
                return args
        return [*args, _NEGATIVE_TAGS + "=" + ",".join(tags)]

    def _map_state(self, job_state: str | None, replica_state: str | None,
                   node: str | None = None) -> BackendState:
        """The backend state one ``rjob get`` means, the replica's node included.

        ``rjob`` reports a replica the scheduler has not placed as STARTING
        while the job's own phase is Inqueue, and STARTING is documented as
        image pull and container create -- the phase the gateway bounds with
        the provisioning timeout. So without the node, a full pool reads as a
        slow boot: lease-d842065cf8a2 (2026-11-25) waited 59m51s Inqueue, was
        placed, ran 17 s of STARTING, and was deleted by the 3600 s boot bound,
        recorded as ``scheduler_queue_s 4.4 / boot_s 3601.3``.

        A replica is only coming up once it has a machine, so the pre-run
        states are credited to the queue until a node is named. ``node`` is
        optional because a caller that reads the three-value ``_parse_get``
        has none, and the generous side -- the queue -- is what the gateway
        already credits an unrecognised state (``_observe_phase``).
        """
        rs = (replica_state or job_state or "").upper()
        if rs in ("RUNNING",):
            return BackendState.RUNNING
        if rs in ("SUCCEEDED", "SUCCEED", "SUCCESS", "FAILED", "ERROR"):
            return BackendState.EXITED
        if rs in ("PENDING", "QUEUING", "QUEUED", "ACCEPTED", "CREATED"):
            return BackendState.PENDING
        if rs in ("STARTING", "CREATING", "PULLING", "SCHEDULING", "UNKNOWN", "UNKNOWNSTATE"):
            return BackendState.STARTING if node else BackendState.PENDING
        if rs in ("STOPPED", "STOPPING", "DELETED"):
            return BackendState.GONE
        if rs == "PREEMPTED":
            return BackendState.PREEMPTED
        return BackendState.PENDING

    def _ssh_user_for(self, replica: str, gpu: int = 0) -> str:
        """The pod's ssh principal, in the namespace this lease runs in."""
        namespace = self._gpu_ssh_namespace if gpu > 0 else self._ssh_namespace
        return (
            f"{replica}.{self._ssh_cluster_user}+"
            f"{self._ssh_container_user}.{namespace}.pod"
        )

    def _refresh(self, job: _Job) -> BackendState:
        with self._lock:
            inflight = self._inflight_refresh.get(job.job_name)
            if inflight is None:
                inflight = _InflightRefresh()
                self._inflight_refresh[job.job_name] = inflight
                leader = True
            else:
                leader = False
        if not leader:
            inflight.done.wait()
            if inflight.error is not None:
                raise inflight.error
            assert inflight.state is not None
            return inflight.state
        try:
            st = self._do_refresh(job)
            inflight.state = st
            return st
        except BaseException as exc:
            inflight.error = exc
            raise
        finally:
            with self._lock:
                if self._inflight_refresh.get(job.job_name) is inflight:
                    self._inflight_refresh.pop(job.job_name, None)
            inflight.done.set()

    def _do_refresh(self, job: _Job) -> BackendState:
        out, err = self._run_rjob(["get", job.job_name], timeout_s=60, namespace=job.namespace)
        text = (out or "") + "\n" + (err or "")
        job_state, replica, replica_state, node = self._parse_get_placed(text)
        if job_state is None and replica is None and job.ran:
            st = self._unlisted_after_running(job)
        else:
            st = self._map_state(job_state, replica_state, node)
        with job.lock:
            if replica:
                job.replica = replica
                job.ssh_user = self._ssh_user_for(replica, job.gpu)
            if node:
                job.node = node
            if st == BackendState.RUNNING and replica:
                job.ran = True
            job.state = st
            job.last_status_monotonic = time.monotonic()
            self._log(job, f"[rjob get] job={job_state} replica={replica}:{replica_state}")
        return st

    def _unlisted_after_running(self, job: _Job) -> BackendState:
        """What an empty ``rjob get`` means for a job that ran: GONE on evidence, else no reading.

        Measured 2026-11-30 (q8s-e3-20261130a): ``rjob get`` exits 0 and prints
        nothing for a job that was deleted -- and exactly the same for a live
        job asked about without its namespace, and for a name that never
        existed. Read as PENDING it kept E3's L0 waiting on a deleted unit for
        ``ready_timeout_s`` under the lease lock; read as GONE it would let one
        wrong-namespace read end a live session. So emptiness alone concludes
        nothing. The deletion is read where the scheduler records it: ``rjob
        events`` in the job's own namespace carries "Deleted pod: <job>-<id>".
        Without that row this raises -- a status call that could not measure,
        which ``peek_backend`` counts as no reading at all.
        """
        if not job.namespace:
            self._log(job, "[rjob get] lists nothing; no namespace recorded to read its events in")
            raise BackendObservationError(
                f"rjob get lists nothing for {job.job_name}, which ran; no namespace to confirm a deletion in")
        out, _err = self._run_rjob(["events", job.job_name], timeout_s=60, namespace=job.namespace)
        deleted = f"Deleted pod: {job.job_name}-"
        for line in (out or "").splitlines():
            match = self._EVENT_LINE.match(line.strip())
            if match is not None and match.group("message").strip().startswith(deleted):
                self._log(job, f"[rjob get] lists nothing; events: {match.group('message').strip()[:200]}")
                return BackendState.GONE
        self._log(job, "[rjob get] lists nothing and its events record no deletion: not a reading")
        raise BackendObservationError(
            f"rjob get lists nothing for {job.job_name}, which ran, and its events in namespace "
            f"{job.namespace} record no deletion; not a reading")

    def _wait_running(self, job: _Job, timeout_s: float | None = None) -> None:
        limit = timeout_s if timeout_s is not None else self._ready_timeout_s
        if job.ran:
            # ``ready_timeout_s`` is the bound on a first boot. A job that ran is
            # either running or ended; its callers (copy_out, exec, channels,
            # tracked executions) hold the lease lock, and E3's L0 waited here
            # 172800 s on a deleted unit while every observation queued behind it.
            limit = min(limit, RAN_WAIT_S)
        deadline = time.monotonic() + limit
        while time.monotonic() < deadline:
            try:
                st = self._refresh(job)
            except BackendError as error:
                raise SchedulerUnavailableBeforeDispatch(str(error)) from error
            if st == BackendState.RUNNING and job.replica and job.ssh_user:
                self._check_credential_boundary(job)
                return
            if st in (BackendState.EXITED, BackendState.GONE, BackendState.PREEMPTED):
                raise BackendError(
                    f"rjob {job.job_name} left queue into {st.value} before READY"
                )
            sleep_s = self._wait_running_delay_s(job, st, now=time.monotonic(), deadline=deadline)
            if sleep_s > 0.0:
                time.sleep(sleep_s)
        raise BackendError(f"rjob {job.job_name} not Running within {limit}s")

    def _wait_running_delay_s(self, job: _Job, st: BackendState, *, now: float, deadline: float) -> float:
        remaining = max(0.0, deadline - now)
        if remaining <= 0.0:
            return 0.0
        min_s = self._poll_interval_s
        max_s = self._poll_max_interval_s
        if st == BackendState.STARTING:
            base = min(max(min_s, 2.0), max_s)
        elif st == BackendState.RUNNING:
            base = min_s
        else:
            elapsed = max(0.0, now - job.created)
            if elapsed < 30.0:
                base = min_s
            elif elapsed < 180.0:
                base = min(max(min_s, 5.0), max_s)
            elif elapsed < 600.0:
                base = min(max(min_s, 15.0), max_s)
            else:
                base = max_s
        return min(base, remaining)

    def _check_credential_boundary(self, job: _Job) -> None:
        if self._automount_service_account_token:
            return  # Explicit legacy/dev configuration; no isolation claim.
        with job.lock:
            if job.credential_boundary_checked:
                return
            channel = self._channel_for(job)
            try:
                result = channel.run(["python3", "-c", _CONFINED_CREDENTIAL_PROBE], 60)
            finally:
                channel.close()
            if result.exit_code != 0:
                self._log(job, "[credential boundary] " + (result.stdout or result.stderr or "probe failed"))
                raise BackendError("worker management credential boundary check failed; refusing execution")
            job.credential_boundary_checked = True
            self._log(job, "[credential boundary] known management credential reads denied/absent")

    def _host_channel(self, job: _Job) -> SshSessionChannel:
        """The adapter's own SSH channel, without the research process boundary (Host use only)."""
        if not self._enable_sshd:
            raise BackendError("sessions disabled (enable_sshd=False)")
        if not job.ssh_user or not job.replica:
            self._wait_running(job)
        if not job.ssh_user:
            raise BackendError(f"rjob {job.job_name} has no SSH user yet")
        if self._identity_file is None or not Path(self._identity_file).is_file():
            raise BackendError("adapter SSH identity missing on control plane (set MULTIVAC_RSI_RJOB_SSH_IDENTITY)")
        return SshSessionChannel(SshTarget(host=job.ssh_host, user=job.ssh_user, port=22,
                                           identity_file=Path(self._identity_file),
                                           strict_host_key_checking=False))

    # ----------------------------------------------------------- direct ssh
    def _direct_ssh_ready(self, grant_id: str) -> None:
        if self._direct_ssh_port is None:
            raise BackendError("direct ssh is not configured (site profile rjob_direct_ssh_port)")
        if not re.fullmatch(r"ssh-[a-f0-9]{16}", grant_id):
            raise BackendError("invalid ssh grant id")

    def ssh_grant(self, h: Handle, grant_id: str, public_key: str) -> dict[str, str]:
        """Authorize the agent key with a recording forced command (``direct_ssh_record``)."""
        self._direct_ssh_ready(grant_id)
        job = self._job(h)
        line = direct_ssh_authorized_line(grant_id, public_key)
        script = direct_ssh_install_script(line)
        res = self._host_channel(job).run(["sh", "-c", script], 60)
        self._log(job, f"[ssh grant] {grant_id} rc={res.exit_code}")
        if res.exit_code != 0:
            raise BackendError(f"cannot install ssh key in {job.job_name}: rc={res.exit_code}")
        return {"user": self._ssh_container_user}

    def ssh_revoke(self, h: Handle, grant_id: str) -> str:
        self._direct_ssh_ready(grant_id)
        job = self._job(h)
        res = self._host_channel(job).run(["sh", "-c", direct_ssh_revoke_script(grant_id)], 60)
        self._log(job, f"[ssh revoke] {grant_id} rc={res.exit_code}")
        if res.exit_code != 0:
            raise BackendError(f"cannot remove ssh key from {job.job_name}: rc={res.exit_code}")
        return res.stdout

    def open_ssh_tunnel(self, h: Handle) -> ProcessTunnel:
        if self._direct_ssh_port is None:
            raise BackendError("direct ssh is not configured (site profile rjob_direct_ssh_port)")
        job = self._job(h)
        channel = self._host_channel(job)
        python = self._relay_python(job, channel)
        # One quoted command string: the unit's shell runs it with ``-c``.
        remote = " ".join(shlex.quote(arg) for arg in (python, "-c", DIRECT_SSH_RELAY, str(self._direct_ssh_port)))
        return ProcessTunnel(channel._ssh_base() + [remote], env=_transport_environment())

    def _relay_python(self, job: _Job, channel) -> str:
        """The configured interpreter for the image, else the unit's login-shell ``python3``."""
        python = self._worker_python_by_image.get(getattr(job, "image", self._default_image), self._worker_python)
        if python is None and job.relay_python is None:
            # Non-login ssh commands get a minimal PATH; images install python elsewhere.
            located = channel.run(["sh", "-lc", "command -v python3"], 30)
            found = located.stdout.strip().splitlines()[-1] if located.stdout.strip() else ""
            if located.exit_code or not found.startswith("/"):
                raise BackendError("cannot find python3 on the unit for the ssh relay; configure worker_python")
            job.relay_python = found
        return python or job.relay_python

    def _channel_for(self, job: _Job) -> SshSessionChannel | ConfinedSshChannel:
        if not self._enable_sshd:
            raise BackendError("sessions disabled (enable_sshd=False)")
        if not job.ssh_user or not job.replica:
            self._wait_running(job)
        if not job.ssh_user:
            raise BackendError(f"rjob {job.job_name} has no SSH user yet")
        if self._identity_file is None or not Path(self._identity_file).is_file():
            raise BackendError(
                "adapter SSH identity missing on control plane "
                "(set MULTIVAC_RSI_RJOB_SSH_IDENTITY); keys must not enter agent workspace"
            )
        channel = SshSessionChannel(
            SshTarget(
                host=job.ssh_host,
                user=job.ssh_user,
                port=22,
                identity_file=Path(self._identity_file),
                strict_host_key_checking=False,
            )
        )
        if self._automount_service_account_token:
            return channel
        if job.boundary_python is None:
            try:
                python = self._worker_python_by_image.get(getattr(job, 'image', self._default_image), self._worker_python)
                if python is None:
                    located = channel.run(['bash', '-lc', 'command -v python3'], _BOUNDARY_PROBE_TIMEOUT_S)
                    python = located.stdout.strip().splitlines()[-1] if located.stdout.strip() else ''
                    if located.exit_code or not python.startswith('/'):
                        raise BackendError(
                            'cannot resolve trusted worker interpreter; configure worker_python for this image'
                            + _probe_failure_detail(located)
                        )
                if any(PurePosixPath(python).is_relative_to(PurePosixPath(root)) for root in self._process_boundary_policy['writable_roots']):
                    raise BackendError('boundary interpreter must be outside research writable roots')
                # Resolve symlinks before executing Python: a protected-looking
                # path must not launch an executable inside the research tree.
                resolved = channel.run(['readlink', '-f', '--', python], _BOUNDARY_PROBE_TIMEOUT_S)
                physical = resolved.stdout.strip().splitlines()[-1] if resolved.stdout.strip() else ''
                if (resolved.exit_code or not physical.startswith('/') or physical.startswith('//')
                        or physical != PurePosixPath(physical).as_posix() or '..' in PurePosixPath(physical).parts):
                    raise BackendError(
                        'cannot resolve physical worker interpreter' + _probe_failure_detail(resolved)
                    )
                if any(PurePosixPath(physical).is_relative_to(PurePosixPath(root)) for root in self._process_boundary_policy['writable_roots']):
                    raise BackendError('boundary interpreter resolves inside research writable roots')
                python = physical
                probe = channel.run([python, '-I', '-S', '-c',
                    "import os,sys; print('RSI_WORKER_PYTHON='+os.path.realpath(sys.executable))"], _BOUNDARY_PROBE_TIMEOUT_S)
                matches = [line.removeprefix('RSI_WORKER_PYTHON=') for line in probe.stdout.splitlines()
                           if line.startswith('RSI_WORKER_PYTHON=')]
                if probe.exit_code or matches != [python]:
                    raise BackendError(
                        'trusted worker interpreter validation failed' + _probe_failure_detail(probe)
                    )
                job.boundary_python = python
            except BaseException:
                channel.close()
                raise
        policy = copy.deepcopy(self._process_boundary_policy)
        policy['path'] = str(PurePosixPath(job.boundary_python).parent) + ':/usr/local/bin:/usr/bin:/bin'
        policy['network'] = getattr(job, 'network', NetworkMode.OPEN).value if self._enforce_network_policy else NetworkMode.OPEN.value
        policy['offline_loopback'] = getattr(job, 'offline_loopback', False)
        return ConfinedSshChannel(channel,job.boundary_python,policy,self._process_boundary_source)

    def run_trusted(self, h: Handle, argv: Sequence[str], timeout_s: float, *,
                    stdin_text: str | None = None) -> ExecResult:
        """A Host-trusted command in the unit, outside the research process boundary.

        For a backend built on this adapter that drives unit infrastructure
        itself (``rjob-container`` runs its container daemon this way), with
        the same unwrapping ``install_platform_runtime`` does. Never reachable
        from a requester: it is not a profile capability, and its output is not
        recorded, so ``stdin_text`` may carry a Host-held credential.
        """
        job = self._job(h)
        self._wait_running(job)
        channel = self._channel_for(job)
        raw = channel.inner if isinstance(channel, ConfinedSshChannel) else channel
        try:
            return raw.run(list(argv), max(1, int(timeout_s)), stdin_text=stdin_text)
        finally:
            channel.close()

    def run_trusted_io(self, h: Handle, argv: Sequence[str], timeout_s: float, *,
                       input_path: Path | None = None, output_path: Path | None = None) -> ExecResult:
        """``run_trusted`` with a binary stream: ``input_path`` feeds stdin, stdout lands in ``output_path``.

        For moving bytes into or out of unit directories the research boundary
        may not enter (``rjob-container`` stages copies inside its fenced
        daemon root this way).
        """
        job = self._job(h)
        self._wait_running(job)
        channel = self._channel_for(job)
        raw = channel.inner if isinstance(channel, ConfinedSshChannel) else channel
        try:
            return raw.run_io(list(argv), max(1, int(timeout_s)), input_path=input_path, output_path=output_path)
        finally:
            channel.close()

    # -------------------------------------------------------------- lifecycle
    def install_platform_runtime(self, h: Handle, archive: str, digest: str, destination: str) -> ExecResult:
        job = self._job(h)
        if not re.fullmatch('[0-9a-f]{64}',digest) or destination != '/opt/multivac-rsi-runtime-'+digest[:16] or archive != '/tmp/multivac-rsi-runtime-'+digest[:16]+'.tar.gz':
            raise BackendError('runtime installer accepts only a checksummed platform snapshot')
        if not self.capabilities().protected_runtime:
            raise BackendError('protected runtime installation requires a protected filesystem boundary')
        self._wait_running(job)
        with job.lock:
            if job.platform_runtime_installed:
                raise BackendError('platform runtime was already installed for this lease')
            channel = self._channel_for(job)
            raw = channel.inner if isinstance(channel,ConfinedSshChannel) else channel
            code = Path(runtime_install.__file__).read_text(encoding='utf-8')
            try:
                result = raw.run([job.boundary_python or 'python3','-I','-S','-c',code,archive,digest,destination,
                    json.dumps(self._process_boundary_policy['writable_roots']),
                    json.dumps(self._process_boundary_policy['deny_read_roots'])],120)
                if result.exit_code == 0:job.platform_runtime_installed=True
            finally:
                channel.close()
            return result

    def _quota_target(self, gpu: int) -> tuple[str, str, object]:
        """The quota group, namespace and private-machine for one lease.

        This exists for a deployment that *requires* its carded and 0-card
        jobs to bill different quota groups. A run's first lease is the agent
        worker and is always 0-card -- ``agent_cpu_lease_spec`` accepts no gpu
        field at all -- while a training or inference lease carries a card. So
        where the group that takes the carded job refuses a 0-card one, one
        group cannot serve a whole run and both sides have to be named.

        **It is not true that carded leases never worked.** I wrote that here
        and it was wrong: 15 runs on record obtained training and inference
        compute leases -- ``rsibench-aime26-20261021e`` alone requested 15
        training and 25 inference leases -- all of them under a single quota
        group that served the 0-card worker and the carded leases together.
        Where one group is permitted for both, no split is needed and
        declaring none is the right configuration.

        The split belongs to the deployment, so the profile names both sides
        and nothing here is hard-coded. With no gpu group declared this
        returns exactly what it always returned.

        A carded lease never falls back to a 0-card value the run's placement
        gave this unit (``placement_zero_card_only``): it takes the unit's
        value without that placement (``placement_carded_fallback``), and is
        refused when there is none -- moving a GPU lease into a pool named for
        0-card work is never silent.
        """
        if gpu > 0 and self._zero_card_only:
            from multivac_rsi_runtime_rjob.deployment import CARDED
            raise BackendError(
                f"a {gpu}-card lease would fall back to the run placement's 0-card "
                + ", ".join(self._zero_card_only) + " and no value without it is known; name the carded side ("
                + ", ".join("placement." + CARDED[key] for key in self._zero_card_only)
                + ") or bind the site profile; refuse (no silent pool move)")
        if gpu > 0 and self._gpu_charged_group:
            return (self._gpu_charged_group, self._gpu_namespace,
                    self._gpu_private_machine)
        if gpu > 0 and self._carded_unsplit is not None:
            return self._carded_unsplit
        return self._charged_group, self._namespace, self._private_machine

    def provision(self, req: ResolvedLease) -> Handle:
        self._reject_mounts(tuple(req.policy.mounts))
        if req.spec.gpu > self._max_gpu:
            raise BackendError(
                f"requested gpu={req.spec.gpu} exceeds adapter "
                f"max_gpu_per_lease={self._max_gpu} (refuse; no silent clamp)"
            )
        if not self._enable_sshd and req.policy.allow_session:
            raise BackendError("lease requires session but enable_sshd=False")
        unsupported = self.capabilities().unsupported(req)
        if unsupported:
            raise BackendError("rjob cannot honour policy: " + "; ".join(unsupported))

        image = (req.spec.image or "").strip() or self._default_image
        from multivac_rsi.agent_cpu import is_local_docker_image_id
        if is_local_docker_image_id(image):
            raise BackendError(
                f"rjob backend requires a registry-qualified digest (<registry>/<repo>@sha256:<digest>), "
                f"not a local Docker Image ID ({image!r})"
            )
        if image.startswith("local:") or image.startswith("mock:"):
            raise BackendError(
                f"real rjob refuses non-registry image {image!r}; "
                f"pass a registry image (default {self._default_image})"
            )

        stamp = time.strftime("%Y%m%d-%H%M%S")
        suffix = uuid.uuid4().hex[:6]
        job_name = f"{self._job_prefix}-{stamp}-{suffix}"
        job_name = re.sub(r"[^a-z0-9-]", "-", job_name.lower()).strip("-")[:63]

        cpu = int(max(1, round(float(req.spec.cpu or self._default_cpu))))
        mem = int(max(1024, int(req.spec.mem_gb or 8) * 1024))
        if req.spec.mem_gb is None:
            mem = max(mem, self._default_memory_mb)

        # Which quota group this lease bills to. A deployment may split them by
        # card count; one that does not declares no gpu group and every lease
        # bills where it always did.
        group, namespace, private_machine = self._quota_target(int(req.spec.gpu))

        args: list[str] = [
            "submit",
            f"--name={job_name}",
            f"--gpu={int(req.spec.gpu)}",
            f"--cpu={cpu}",
            f"--memory={mem}",
            f"--charged-group={group}",
            f"--image={image}",
            f"--preemptible={self._preemptible}",
            f"--auto-restart={self._auto_restart}",
        ]
        if namespace:
            args.append(f"--namespace={namespace}")
        if private_machine:
            args.append(f"--private-machine={private_machine}")
        if self._enable_sshd:
            args.append("--enable-sshd")
        if req.policy.gpu_pool:
            pool = str(req.policy.gpu_pool)
            if pool not in (group, "default", ""):
                if pool.replace("-", "_") != group.replace("-", "_"):
                    raise BackendError(
                        f"gpu_pool={pool!r} != charged_group={group!r} for a "
                        f"{int(req.spec.gpu)}-card lease; refuse (no silent "
                        "pool remap)"
                    )
        args.extend(self._with_avoided_nodes(self._extra_submit_args))
        # Platform RSI directory. Not from the lease command, not from the agent.
        # DEPLOY / TRAIN / INFER remount the existing RSI dir; WORKER still
        # creates a new child.
        with self._lock:
            previous_platform_name = self._platform_rsi_name
            platform_name = self._resolve_platform_rsi_dir(req.spec.role)
            if req.spec.role in (Role.HEVAL, Role.ENV):
                # A sealed evaluator has its own child mount, and so does an
                # ``env`` sandbox (a script operation's lease). Neither may
                # become the target of a later research TRAIN/INFER remount.
                self._platform_rsi_name = previous_platform_name
        platform_mount = self._platform_rsi_mount(platform_name)
        self._reject_mounts((platform_mount,), platform_name=platform_name)
        args.append(f"--mount={platform_mount.src}:{platform_mount.dst}")
        args.extend(RSI_FUSE_ARG)
        # The job's main process is a finite sleep: when it ends the job exits
        # 0 and leaves the scheduler (no auto-restart). See multivac_rsi.compute.placeholder.
        placeholder_s = self._placeholder.seconds(req.spec.timeout_s)
        args.extend(["--", "bash", "-lc",
                     self._placeholder.shell(req.spec.timeout_s, marker="RSI_RJOB_WORKER_OK")])

        h = Handle(job_name)
        job = _Job(
            job_name=job_name,
            lease_id=str(req.id),
            created=time.monotonic(),
            image=image,
            gpu=int(req.spec.gpu),
            platform_rsi_name=platform_name,
            ssh_host=self._ssh_gateway,
            network=req.policy.network,
            offline_loopback=self._offline_loopback and req.policy.network is NetworkMode.NONE,
            namespace=namespace,
            placeholder_s=placeholder_s,
        )
        with self._lock:
            self._jobs[str(h)] = job

        try:
            out, err = (self._run_rjob(args, timeout_s=120, offline_loopback=True, namespace=namespace)
                        if job.offline_loopback else self._run_rjob(args, timeout_s=120, namespace=namespace))
            text = (out or "") + "\n" + (err or "")
            actual = None
            m = _CREATED_NAME_RE.search(text) or _META_NAME_RE.search(text)
            if m:
                actual = m.group("name")
            if actual and actual != job_name:
                # rjob appends a numeric suffix; switch handle to metadata name
                with self._lock:
                    self._jobs.pop(str(h), None)
                    job.job_name = actual
                    self._jobs[actual] = job
                h = Handle(actual)
                job_name = actual
            self._log(job, f"[rjob submit] name={job_name} image={image} gpu={req.spec.gpu} "
                           f"placeholder_s={placeholder_s} lease_timeout_s={req.spec.timeout_s}")
            self._log(job, f"[rjob submit out] {text[:400]}")
            # Do not block until Running. ready_timeout is up to 3600s and holds
            # the lease lock, but `multivac-rsi lease request` aborts the RPC at 120s,
            # so the model gets an empty id and never runs lease exec.
            # One get: fail fast if the replica already died. STARTING/PENDING
            # returns the handle; lease wait and exec poll for Running.
            try:
                st = self._refresh(job)
            except BackendError:
                st = job.state
            if st in (BackendState.EXITED, BackendState.GONE, BackendState.PREEMPTED):
                raise BackendError(
                    f"rjob {job.job_name} left queue into {st.value} before READY"
                )
        except Exception:
            try:
                # Failed provision is not a silent delete. Same adapter switch
                # as destroy: stop unless delete_job_on_destroy; skip if hold.
                if not self._keep_job_on_destroy:
                    self._transport.run(
                        self._cluster_teardown_argv(job.job_name), timeout_s=60,
                        env=self._rjob_env(job.namespace),
                    )
            except Exception:
                pass
            with job.lock:
                job.destroyed = True
                job.state = BackendState.GONE
            raise
        return h

    def host_mount_path(self, h: Handle) -> Path:
        """Return this lease's exact Host-side child mount for trusted IPC."""
        job = self._job(h)
        name = job.platform_rsi_name
        if not self._rsi_dir_name_ok(name):
            raise BackendError("lease has no valid platform mount")
        path = self._rsi_host_root / name
        if path.is_symlink() or not path.is_dir() or path.parent != self._rsi_host_root:
            raise BackendError("lease platform mount is missing or unsafe")
        return path

    def agent_mount_path(self, h: Handle) -> str:
        """Public container side of this exact lease's shared workspace."""
        self.host_mount_path(h)  # Validate the handle and its retained mount.
        return RSI_MOUNT_DST

    def status(self, h: Handle) -> BackendState:
        key = str(h)
        with self._lock:
            job = self._jobs.get(key)
        if job is None or job.destroyed:
            return BackendState.GONE
        try:
            return self._refresh(job)
        except BackendError as error:
            raise BackendObservationError("scheduler status query unavailable; existing handle retained") from error

    def exec(
        self, h: Handle, argv: list[str], env: Mapping[str, str], timeout_s: int,
        *, inactivity_timeout_s: int = 0
    ) -> ExecResult:
        # Before the handle is resolved: a deadline this backend cannot honour is
        # refused whatever the handle is, so the refusal cannot be masked by an
        # unrelated lookup failure.
        if int(inactivity_timeout_s or 0) and not self._enable_sshd:
            raise BackendError("an inactivity bound needs the session channel (enable_sshd=False)")
        job = self._job(h)
        self._wait_running(job)
        ch = self._channel_for(job)
        quiet = max(0, int(inactivity_timeout_s or 0))
        if quiet:
            # On the channel this execution obtained, not on the factory: the
            # deadline belongs to the one command whose bytes are being read,
            # and a channel is built per execution here. That channel is
            # confined unless the service-account token is mounted, and a
            # ConfinedSshChannel has no target of its own -- it delegates the
            # bytes to the ssh channel that owns one, so unwrap it exactly as
            # install_platform_runtime does.
            owner = ch.inner if isinstance(ch, ConfinedSshChannel) else ch
            owner.target = replace(owner.target, inactivity_timeout_s=quiet)
        try:
            if env:
                export = " ".join(
                    f"{shlex.quote(str(k))}={shlex.quote(str(v))}" for k, v in env.items()
                )
                # Send exported values through SSH stdin: putting them in the
                # remote command exposes API keys in the local ssh process argv.
                script = "export " + export + "\nexec " + " ".join(shlex.quote(a) for a in argv) + "\n"
                return ch.run(["bash", "-l", "-s"], timeout_s, stdin_text=script)
            return ch.run(list(argv), timeout_s)
        finally:
            ch.close()

    def copy_in(self, h: Handle, src: str, dst: str, control: TransferControl | None = None) -> None:
        """With ``control``, a cancelled upload may leave a partial destination, as a failed one does."""
        job = self._job(h)
        self._wait_running(job)
        if not self._automount_service_account_token:
            return self._confined_copy_in(job,Path(src),dst,control)
        if not Path(src).exists():
            raise BackendError(f"copy_in: source missing on control plane: {src}")
        if self._identity_file is None:
            raise BackendError("copy_in: adapter identity missing")
        parent = str(Path(dst).parent)
        if parent and parent not in {".", "/"}:
            ch = self._channel_for(job)
            try:
                mk = ch.run(["mkdir", "-p", parent], timeout_s=30)
            finally:
                ch.close()
            if mk.exit_code != 0:
                raise BackendError(
                    f"copy_in mkdir {parent} failed: {mk.stderr or mk.stdout}"
                )
        remote = f"{job.ssh_user}@{job.ssh_host}:{dst}"
        argv = [
            "scp",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-i",
            str(self._identity_file),
            *(["-r"] if Path(src).is_dir() else []),
            src,
            remote,
        ]
        res = self._transport.run(argv, timeout_s=300)
        if not res.ok:
            raise BackendError(f"copy_in scp failed: {res.stderr or res.stdout}")
        self._log(job, f"[scp in] {src} -> {dst}")

    def copy_out(self, h: Handle, src: str, dst: str, control: TransferControl | None = None) -> None:
        """A cancelled download leaves nothing: extraction happens after the stream completes."""
        job = self._job(h)
        self._wait_running(job)
        if not self._automount_service_account_token:
            return self._confined_copy_out(job,src,Path(dst),control)
        if self._identity_file is None:
            raise BackendError("copy_out: adapter identity missing")
        Path(dst).mkdir(parents=True, exist_ok=True)
        target = str(Path(dst) / Path(src).name)
        remote = f"{job.ssh_user}@{job.ssh_host}:{src}"
        argv = [
            "scp",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-i",
            str(self._identity_file),
            remote,
            target,
        ]
        res = self._transport.run(argv, timeout_s=300)
        if not res.ok:
            msg = (res.stderr or res.stdout or "").lower()
            if "no such file" in msg or "not found" in msg:
                raise FileNotFoundError(f"copy_out: {src} not found in unit")
            raise BackendError(f"copy_out scp failed: {res.stderr or res.stdout}")
        self._log(job, f"[scp out] {src} -> {target}")

    @staticmethod
    def _stream_path(value: str) -> PurePosixPath:
        path = PurePosixPath(value)
        if not path.is_absolute() or '..' in path.parts or path == PurePosixPath('/'):
            raise LeaseRejected('artifact path must be an absolute non-root path','authz')
        return path

    @staticmethod
    def _stream_result(result: ExecResult) -> None:
        if result.timed_out:
            raise BackendError('artifact stream timed out')
        if result.exit_code != 0:
            if 'permission' in result.stderr.lower() or 'unsafe artifact' in result.stderr.lower():
                raise LeaseRejected('artifact transfer refused by filesystem boundary','authz')
            if 'no such file' in result.stderr.lower():
                raise FileNotFoundError('artifact source is missing')
            # ssh reports its own failures as 255 rather than passing through a
            # remote status, so the code says whether the transport or the unit
            # failed and the tail says why. Without them this is undiagnosable.
            raise BackendError('artifact stream failed with exit '
                               + str(result.exit_code) + ': '
                               + (result.stderr or result.stdout or '')[-800:])

    def _confined_copy_in(self, job: _Job, source: Path, destination: str, control=None) -> None:
        self._stream_path(destination)
        if source.is_symlink() or not source.exists():
            raise LeaseRejected('artifact upload source must be a regular object','authz')
        with tempfile.TemporaryDirectory(prefix='rsi-upload-', dir=self._transfer_temp_root) as temporary:
            packet = Path(temporary)/'payload.tar'
            def regular(member):
                if not (member.isfile() or member.isdir()):
                    raise LeaseRejected('artifact upload cannot contain links or special files','authz')
                return member
            with tarfile.open(packet,'w') as archive:
                archive.add(source,arcname='payload',recursive=True,filter=regular)
            channel = self._channel_for(job)
            try:
                result = channel.run_io(['python3','-c',_RECEIVE_FILE,destination],7200,input_path=packet,
                                        **({} if control is None else {'control':control}))
            finally:
                channel.close()
            self._stream_result(result)
        self._log(job,'[confined upload] '+destination)

    def _confined_copy_out(self, job: _Job, source: str, destination: Path, control=None) -> None:
        path = self._stream_path(source)
        destination.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='rsi-download-', dir=self._transfer_temp_root) as temporary:
            packet = Path(temporary)/'payload.tar'
            channel = self._channel_for(job)
            try:
                result = channel.run_io(['python3','-c',_PACK_FILE,source],7200,output_path=packet,
                                        **({} if control is None else {'control':control}))
            finally:
                channel.close()
            self._stream_result(result)
            with tarfile.open(packet,'r') as archive:
                for member in archive:
                    parts = PurePosixPath(member.name).parts
                    if not (member.isfile() or member.isdir()) or not parts or parts[0] != path.name or '..' in parts or PurePosixPath(member.name).is_absolute():
                        raise LeaseRejected('artifact download cannot contain unsafe members','authz')
                archive.extractall(destination)
        self._log(job,'[confined download] '+source)

    def logs(self, h: Handle, since: float | None = None) -> Iterator[str]:
        key = str(h)
        with self._lock:
            job = self._jobs.get(key)
        if job is None:
            return iter(())
        lines: list[str] = []
        with job.lock:
            lines.extend(line for ts, line in job.log_lines if since is None or ts >= since)
        try:
            out, _ = self._run_rjob(["logs", "job", job.job_name, "--tail", "100"], timeout_s=60,
                                     namespace=job.namespace)
            lines.extend((out or "").splitlines())
        except BackendError:
            pass
        return iter(lines)

    def unit_namespace(self, h: Handle) -> str | None:
        """The namespace ``h`` was submitted into ("" = the CLI's own), for the held-lease record."""
        with self._lock:
            job = self._jobs.get(str(h))
        return None if job is None else job.namespace

    def adopt_recorded_unit(self, job_name: str, namespace: str, lease_id: str) -> Handle:
        """Take on a job a previous process submitted, so ``destroy`` can stop it.

        Only the job name and namespace a held-lease record of this run carries
        are used, exactly as written: nothing is listed, nothing is matched by
        prefix or pattern, and ``destroy`` then stops that one name and counts
        it released only when ``rjob get`` in that namespace shows it stopped.
        A name this adapter could not have made, or an adapter configured to
        keep jobs on destroy (whose ``destroy`` stops nothing), is refused.
        """
        name, namespace = str(job_name), str(namespace)
        if (not name.startswith(self._job_prefix + "-") or any(ch.isspace() for ch in name + namespace)
                or name.startswith("-")):
            raise BackendError("refusing to adopt a job name or namespace this adapter would not have made")
        if self._keep_job_on_destroy:
            raise BackendError("keep_job_on_destroy is set: destroy would stop nothing")
        with self._lock:
            self._jobs.setdefault(name, _Job(job_name=name, lease_id=str(lease_id), created=time.monotonic(),
                                             image="", gpu=0, namespace=namespace))
        return Handle(name)

    def usage(self, h: Handle) -> Usage:
        key = str(h)
        with self._lock:
            job = self._jobs.get(key)
        if job is None:
            return Usage()
        return Usage(wall_s=time.monotonic() - job.created, gpu_s=None, gpu_idle_s=None)

    def agent_logs(self, h: Handle, since: float | None = None) -> Iterator[str]:
        """Worker output only; submit commands and adapter diagnostics are private."""
        job = self._job(h)
        output, _ = self._run_rjob(["logs", "job", job.job_name, "--tail", "100"], timeout_s=60,
                                     namespace=job.namespace)
        return iter((output or "").splitlines())


    def _cluster_teardown_argv(self, job_name: str) -> list[str]:
        """Argv for release. Default ``rjob stop <name>``; delete is opt-in.

        Flags verified with ``rjob stop -h`` / ``rjob delete -h`` on control-host
        (2026-09-18, help only — no new job submitted): both take a positional
        job name list. ``stop`` also has optional ``--force``; it is not used
        here. Do not invent other flags.
        """
        verb = "delete" if self._delete_job_on_destroy else "stop"
        return [self._rjob, verb, job_name]

    def _released_observation(self, job: _Job) -> tuple[bool, BackendState | None, str]:
        """One ``rjob get`` in the job's namespace: has the workload let go?

        Returns ``(released, state, why)``. Only a listing that names *this*
        job in a state that holds nothing counts as released. An empty
        listing is what ``rjob get`` prints, with exit 0, for a job it cannot
        see -- including one in another namespace -- so it is never read as
        released, except after ``delete`` of a job that was visible before.
        """
        try:
            out, err = self._run_rjob(["get", job.job_name], timeout_s=60, namespace=job.namespace)
        except BackendError as error:
            return False, None, f"get failed: {error}"
        text = (out or "") + "\n" + (err or "")
        m = _JOB_STATE_RE.search(text)
        named = m is not None and m.group("name") == job.job_name
        job_state, _replica, replica_state, node = (
            self._parse_get_placed(text) if named else (None, None, None, None))
        if not named:
            if job.ran and job.namespace:
                try:
                    ev_out, _ev_err = self._run_rjob(
                        ["events", job.job_name], timeout_s=60, namespace=job.namespace
                    )
                except BackendError:
                    ev_out = ""
                deleted = f"Deleted pod: {job.job_name}-"
                for line in (ev_out or "").splitlines():
                    ev_m = self._EVENT_LINE.match(line.strip())
                    if ev_m is not None and ev_m.group("message").strip().startswith(deleted):
                        return True, BackendState.GONE, "unlisted: events confirm pod deletion"
            return False, None, "the scheduler lists no such job"
        state = self._map_state(job_state, replica_state, node)
        held = [s for s in (job_state, replica_state) if s and s not in _RELEASED_STATES]
        if job_state in _RELEASED_STATES and not held:
            return True, state, f"job={job_state} replica={replica_state}"
        return False, state, f"job={job_state} replica={replica_state}"

    def destroy(self, h: Handle) -> DestroyReport:
        """Stop (or delete) the job and report GONE only once the scheduler agrees.

        ``rjob stop``/``delete`` exit 0 even when they did nothing: the CLI
        logs ``non-existent rjob to stop`` and returns success for a job it
        cannot see, and swallows API errors the same way. So the exit code
        is not evidence. The release is confirmed by ``rjob get`` in the
        job's namespace showing it stopped; until then the report carries the
        last state the scheduler showed (``RUNNING`` when it showed nothing),
        which the device records as an unconfirmed release. The job is not
        marked destroyed then, so a later ``destroy`` tries again.
        """
        key = str(h)
        with self._lock:
            job = self._jobs.get(key)
        if job is None:
            return DestroyReport(handle=h, usage=Usage(), final_state=BackendState.GONE)
        usage = self.usage(h)
        if job.destroyed:
            return DestroyReport(handle=h, usage=usage, final_state=BackendState.GONE)
        if self._keep_job_on_destroy:
            # Hold: the job is deliberately left running and the handle retired.
            with job.lock:
                job.destroyed = True
                job.state = BackendState.GONE
            return DestroyReport(handle=h, usage=usage, final_state=BackendState.GONE)
        before, _, before_why = self._released_observation(job)
        if before:
            # Already let go (e.g. its bounded placeholder ended): nothing to stop.
            self._log(job, f"[rjob release confirmed] before teardown: {before_why}")
            with job.lock:
                job.destroyed = True
                job.state = BackendState.GONE
            return DestroyReport(handle=h, usage=usage, final_state=BackendState.GONE)
        visible_before = before_why.startswith("job=")
        argv = self._cluster_teardown_argv(job.job_name)
        res = self._transport.run(argv, timeout_s=120, env=self._rjob_env(job.namespace))
        self._log(job, f"[rjob {argv[1]}] ns={job.namespace or '-'} rc={res.exit_code} "
                       f"timed_out={res.timed_out} out={((res.stdout or '') + (res.stderr or ''))[-300:]}")
        deadline = time.monotonic() + self._release_confirm_timeout_s
        last_state: BackendState | None = None
        while True:
            released, state, why = self._released_observation(job)
            if not released and argv[1] == "delete" and visible_before and why == "the scheduler lists no such job":
                released, why = True, "deleted: no longer listed"
            if released:
                self._log(job, f"[rjob release confirmed] {why}")
                with job.lock:
                    job.destroyed = True
                    job.state = BackendState.GONE
                return DestroyReport(handle=h, usage=usage, final_state=BackendState.GONE)
            if state is not None:
                last_state = state
            if time.monotonic() >= deadline:
                break
            time.sleep(self._poll_interval_s)
        final = last_state if last_state not in (None, BackendState.GONE, BackendState.EXITED) \
            else BackendState.RUNNING
        self._log(job, f"[rjob release unconfirmed] {why}; reporting {final.value}")
        with job.lock:
            job.state = final
        return DestroyReport(handle=h, usage=usage, final_state=final)

    def open_channel(self, h: Handle) -> SessionChannel:
        job = self._job(h)
        self._wait_running(job)
        return self._channel_for(job)

    # ------------------------------------------------- tracked executions
    # Detached commands (multivac_rsi.compute.detached_exec). Kept to this one
    # section and to the helpers above it, unchanged: a command starts over one
    # short ssh call and every later look at it is another short call, so a cut
    # connection costs one observation instead of the command's report.
    _detached_state_root = detached_exec.DEFAULT_STATE_ROOT

    def _detached_channel(self, job: _Job) -> tuple[SshSessionChannel, list[str], str]:
        """(unconfined channel, boundary prefix for the command, trusted interpreter)."""
        if not self._enable_sshd:
            raise BackendError("detached executions need the session channel (enable_sshd=False)")
        root = PurePosixPath(self._detached_state_root)
        if any(root == PurePosixPath(w) or root.is_relative_to(PurePosixPath(w)) or PurePosixPath(w).is_relative_to(root)
               for w in self._process_boundary_policy['writable_roots']):
            raise BackendError("detached execution state must be outside research-writable roots")
        channel = self._channel_for(job)
        if isinstance(channel, ConfinedSshChannel):
            # The supervisor runs outside the boundary; the command inside it.
            return channel.inner, channel._argv([]), channel.python
        return channel, [], self._relay_python(job, channel)

    def _detached_call(self, h: Handle, op: str, arguments: Mapping, *, stdin_text: str | None = None,
                       timeout_s: int = 90) -> dict:
        job = self._job(h)
        channel, _, python = self._detached_channel(job)
        try:
            result = channel.run(detached_exec.supervisor_argv(python, op, {"root": self._detached_state_root,
                                                                             **arguments}),
                                 timeout_s, stdin_text=stdin_text)
        except (OSError, RuntimeError) as error:
            raise BackendObservationError(f"detached {op} could not reach the unit: {type(error).__name__}") from None
        finally:
            channel.close()
        self._log(job, f"[detached {op}] {arguments.get('id')} rc={result.exit_code}")
        return detached_exec.parse_body(result, op)

    def begin_execution(self, resource, request: ExecutionRequest) -> ExecutionHandle:
        job = self._job(Handle(resource))
        self._wait_running(job)
        env, quiet = detached_exec.split_inactivity(request.env)
        channel, prefix, _ = self._detached_channel(job)
        channel.close()
        if env:
            command, script = prefix + ["bash", "-l", "-s"], detached_exec.command_script(env, request.argv)
        else:
            command, script = prefix + list(request.argv), None
        body = self._detached_call(Handle(resource), "begin", detached_exec.begin_arguments(
            self._detached_state_root, request, command, inactivity_s=quiet, stdin=script is not None),
            stdin_text=script)
        handle = detached_exec.handle_from(body, request.request_id, request.sha256)
        if handle is None:
            raise BackendObservationError("detached begin left no state on the unit")
        return handle

    def lookup_execution(self, resource, request_id: str) -> ExecutionHandle | None:
        body = self._detached_call(Handle(resource), "observe", {"id": request_id})
        return detached_exec.handle_from(body, request_id)

    def observe_execution(self, resource, handle: ExecutionHandle) -> ExecutionObservation:
        body = self._detached_call(Handle(resource), "observe", {"id": handle.id})
        return detached_exec.observation_from(body, handle)

    def cancel_execution(self, resource, handle: ExecutionHandle) -> ExecutionObservation:
        body = self._detached_call(Handle(resource), "cancel", {"id": handle.id})
        return detached_exec.observation_from(body, handle)

    def credential_env_names(self) -> tuple[str, ...]:
        """Return deployment-specific credential env var names scrubbed from worker units."""
        return tuple(_PRIVATE_ENV_NAMES)

    def machine_entry(self, h: Handle, lease_id: str = "") -> dict[str, object]:
        """Public entry metadata — never includes private keys."""
        job = self._job(h)
        self._wait_running(job)
        return {
            "host": job.ssh_host,
            "port": 22,
            "user": job.ssh_user or "root",
            "protocol": "ssh",
            "lease_id": lease_id or job.lease_id,
            "job_name": job.job_name,
            "replica": job.replica,
        }


__all__ = [
    "RjobRlaunchBackend",
]
