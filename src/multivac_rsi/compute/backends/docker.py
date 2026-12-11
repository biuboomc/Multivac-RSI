"""DockerSiblingBackend: host-side sibling containers via the Docker CLI.

Host-vs-agent boundary (read this before changing isolation flags)
-----------------------------------------------------------------
* This adapter runs on the **host** (or the orchestrator process that already
  holds Docker privileges). It drives *sibling* containers with ``docker`` /
  ``sudo -n docker``. The agent process **never** sees the Docker socket and
  **never** receives a privileged capability to create containers itself.
* Do **not** mount ``/var/run/docker.sock`` into the agent work container. The
  agent-runner entrypoint refuses to start if that socket is present.
* Do **not** use ``--privileged`` or ``--network=host``. Cap-drop and
  no-new-privileges are the default. Egress for WHITELIST/OPEN uses the
  ordinary bridge network; the agent-runner image already bakes a proxy toward
  the host mihomo instance, so host-network is unnecessary.
* HEVAL mounts, registry credentials, and host secrets stay on this side of
  the PolicyGateway. Only ``policy.env`` (already filtered) and filesystem
  copies via ``copy_in`` / ``copy_out`` cross into the unit.

Thin by design: GPU stats / idle sampling are not implemented yet
(``usage().gpu_*`` stays ``None``; ``Capabilities.measures_gpu_*`` is False).
GPU count > 0 still passes ``--gpus`` when requested so a GPU node can run
leases, but metering remains honest about what we do not measure.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import tarfile
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Iterator, Mapping, Sequence

from multivac_rsi.compute.backend import (
    BackendError,
    BackendState,
    Capabilities,
    DestroyReport,
    Handle,
    Mount,
    NetworkMode,
    ResolvedLease,
    SessionChannel,
)
from multivac_rsi.compute.devices import detect_host_devices
from multivac_rsi.compute.lease import ExecResult, Usage
from multivac_rsi.compute.placeholder import PlaceholderBound


DEFAULT_RUNNER_IMAGE = "multivac-rsi-agent-runner:full"
"""Fallback image when neither LeaseSpec.image nor RSI_RUNNER_IMAGE is useful."""

_ENV_RUNNER_IMAGE = "RSI_RUNNER_IMAGE"
DEFAULT_WORKSPACE_MOUNT = "/workspace/mount_space"
"""Agent-visible destination for an optional Host-owned submission workspace."""


def default_runner_image() -> str:
    """Host-side default for sibling agent-runner containers."""
    return os.environ.get(_ENV_RUNNER_IMAGE, DEFAULT_RUNNER_IMAGE)


def detect_docker_argv(engine: str = "docker") -> list[str]:
    """Return the argv prefix that can talk to the local container daemon.

    Tries ``<engine>`` then ``sudo -n <engine>`` (passwordless); ``engine``
    defaults to ``docker``. Raises ``BackendError`` if neither works — callers
    that only need argv construction in unit tests can inject ``docker_bin``
    instead.
    """
    candidates = ([engine], ["sudo", "-n", engine])
    # ``--format {{.Server.Version}}`` makes ``docker version`` fail when only
    # the client is present; other CLIs are probed with their plain form.
    probe = ["version", "--format", "{{.Server.Version}}"] if engine == "docker" else ["version"]
    errors: list[str] = []
    for prefix in candidates:
        try:
            proc = subprocess.run(
                [*prefix, *probe],
                capture_output=True,
                text=True,
                timeout=15,
            )
        except FileNotFoundError as e:
            errors.append(f"{prefix[0]}: {e}")
            continue
        except subprocess.TimeoutExpired:
            errors.append(f"{' '.join(prefix)}: timed out")
            continue
        if proc.returncode == 0:
            return list(prefix)
        err = (proc.stderr or proc.stdout or "").strip()
        errors.append(f"{' '.join(prefix)}: exit {proc.returncode} {err[:200]}")
    raise BackendError(
        f"{engine} CLI not available on host (tried {engine} and sudo -n {engine}): "
        + "; ".join(errors)
    )


def docker_available() -> bool:
    """True when a usable Docker CLI+daemon is reachable from this process."""
    try:
        detect_docker_argv()
        return True
    except BackendError:
        return False


# ---------------------------------------------------------------------------
# Argv builders (pure; unit-tested without a daemon)
# ---------------------------------------------------------------------------

def build_run_argv(
    *,
    docker_bin: Sequence[str],
    name: str,
    image: str,
    mem_gb: int,
    cpu: float,
    network: NetworkMode,
    env: Mapping[str, str],
    mounts: Sequence[Mount] = (),
    gpu: int = 0,
    workdir: str = "/workspace",
    read_only_root: bool = False,
    writable_paths: Sequence[str] = (),
    devices: Sequence[str] = (),
    sleep_s: int,
) -> list[str]:
    """Construct ``docker run -d ...`` argv for a long-lived work unit.

    Entrypoint is overridden to ``sleep <sleep_s>`` so the agent-runner image
    stays alive for subsequent ``docker exec`` calls (its default entrypoint
    would otherwise run a one-shot harness turn and exit). The sleep is
    finite (``multivac_rsi.compute.placeholder``): when it ends the container
    exits 0, and no restart policy is set, so it stays exited.
    """
    if type(sleep_s) is not int or sleep_s < 1:
        raise BackendError(f"placeholder sleep must be a positive whole number of seconds, got {sleep_s!r}")
    if network == NetworkMode.WHITELIST:
        raise BackendError("docker backend cannot enforce whitelist egress; refusing unfiltered bridge")
    from multivac_rsi.compute.backend import validate_filesystem_scope
    validate_filesystem_scope(read_only_root, tuple(writable_paths), tuple(mounts))
    if read_only_root and any(not _is_host_path_mount(mount.src) for mount in mounts):
        raise BackendError("scoped docker filesystem requires resolved mounts; unresolved URI mount")
    argv: list[str] = [
        *docker_bin,
        "run",
        "-d",
        "--name",
        name,
        "--entrypoint",
        "sleep",
        "--workdir",
        workdir,
        "--memory",
        f"{int(mem_gb)}g",
        "--cpus",
        str(cpu),
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        # Explicitly refuse privileged / host-network — documented invariants.
        # (We never pass --privileged or --network=host.)
    ]
    if network == NetworkMode.NONE:
        argv.extend(["--network", "none"])
    else:
        argv.extend(["--add-host", "host.docker.internal:host-gateway"])
    if read_only_root:
        argv.append("--read-only")
        for path in writable_paths:
            if not any(not mount.read_only and mount.dst == path for mount in mounts):
                argv.extend(["--tmpfs", f"{path}:rw,nosuid,nodev"])

    for device in devices:
        # Named devices only (multivac_rsi.compute.devices); never a raw host path.
        if device != "kvm":
            raise BackendError(f"docker backend cannot pass device {device!r} to a sibling container")
        argv.extend(["--device", "/dev/kvm"])

    if gpu > 0:
        # Best-effort; daemon without the nvidia runtime will fail at provision.
        argv.extend(["--gpus", str(gpu)])

    for key, val in env.items():
        argv.extend(["-e", f"{key}={val}"])

    for m in mounts:
        if not _is_host_path_mount(m.src):
            # URI-like policy mounts (archive://, vault://, workspace://) are
            # resolved by higher layers or skipped here — never invent host binds.
            continue
        mode = "ro" if m.read_only else "rw"
        argv.extend(["-v", f"{m.src}:{m.dst}:{mode}"])

    argv.extend([image, str(sleep_s)])
    return argv


def build_exec_argv(
    *,
    docker_bin: Sequence[str],
    container_id: str,
    argv: Sequence[str],
    env: Mapping[str, str],
    workdir: str | None = "/workspace",
) -> list[str]:
    out: list[str] = [*docker_bin, "exec"]
    if workdir:
        out.extend(["-w", workdir])
    for key, val in env.items():
        out.extend(["-e", f"{key}={val}"])
    out.append(container_id)
    out.extend(argv)
    return out


def build_cp_in_argv(
    *, docker_bin: Sequence[str], container_id: str, src: str, dst: str
) -> list[str]:
    return [*docker_bin, "cp", src, f"{container_id}:{dst}"]


def build_cp_in_stream_argv(
    *, docker_bin: Sequence[str], container_id: str, dst_parent: str
) -> list[str]:
    return [*docker_bin, "cp", "-", f"{container_id}:{dst_parent}"]


def _write_normalized_tar(
    src_path: Path,
    *,
    arcname: str,
    uid: int,
    gid: int,
    stream,
) -> None:
    """Pack ``src_path`` into ``stream`` with container-consistent ownership.

    Raw ``docker cp <host_path> <cid>:<dst>`` preserves the host user's UID/GID
    inside the container. Under ``--cap-drop ALL`` (no ``CAP_DAC_OVERRIDE``),
    container processes running as a different UID (including UID 0 when the
    host user is non-root) get ``EACCES`` when modifying or deleting copied
    directories. Normalizing tar ownership to the container's runtime UID/GID
    preserves ``--cap-drop ALL`` across all host/container UID combinations.
    """
    def _normalize(info: tarfile.TarInfo) -> tarfile.TarInfo:
        info.uid = uid
        info.gid = gid
        info.uname = ""
        info.gname = ""
        if info.isdir():
            info.mode = (info.mode & 0o7777) | 0o700
        elif info.isfile():
            info.mode = (info.mode & 0o7777) | 0o600
        return info

    with tarfile.open(fileobj=stream, mode="w") as archive:
        archive.add(str(src_path), arcname=arcname, recursive=True, filter=_normalize)
    stream.flush()
    stream.seek(0)


def build_cp_out_argv(
    *, docker_bin: Sequence[str], container_id: str, src: str, dst: str
) -> list[str]:
    return [*docker_bin, "cp", f"{container_id}:{src}", dst]


def build_rm_argv(*, docker_bin: Sequence[str], container_id: str) -> list[str]:
    return [*docker_bin, "rm", "-f", container_id]


def build_inspect_status_argv(*, docker_bin: Sequence[str], container_id: str) -> list[str]:
    return [
        *docker_bin,
        "inspect",
        "-f",
        "{{.State.Status}}",
        container_id,
    ]


def map_docker_status(raw: str) -> BackendState:
    """Map ``docker inspect`` State.Status onto BackendState."""
    s = (raw or "").strip().lower()
    if s in ("created", "restarting"):
        return BackendState.STARTING
    if s == "running":
        return BackendState.RUNNING
    if s in ("exited", "paused", "dead"):
        return BackendState.EXITED
    if s in ("removing", ""):
        return BackendState.GONE
    # Unknown status: treat as gone so the gateway can fail closed.
    return BackendState.GONE


def _is_host_path_mount(src: str) -> bool:
    if not src or "://" in src:
        return False
    return src.startswith("/") or Path(src).exists()


def _validate_workspace_mount(value: str) -> str:
    """Validate the fixed in-container path for a Host-owned workspace bind."""
    if not isinstance(value, str) or not value:
        raise ValueError("workspace_mount must be a nonempty absolute POSIX path")
    path = PurePosixPath(value)
    if (
        not path.is_absolute()
        or value == "/"
        or value.startswith("//")
        or value != path.as_posix()
        or ".." in path.parts
        or any(char in value for char in ("\\", "\x00", "\n", "\r", ":", ","))
    ):
        raise ValueError("workspace_mount must be a canonical non-root absolute POSIX path")
    return value


def _mount_destinations_overlap(left: str, right: str) -> bool:
    """Whether two canonical container mount destinations overlap."""
    a, b = PurePosixPath(left), PurePosixPath(right)
    return a == b or a in b.parents or b in a.parents


def resolve_lease_image(spec_image: str, default: str | None = None) -> str:
    """Pick the container image for a lease.

    ``LeaseSpec.image`` wins when non-empty; otherwise ``RSI_RUNNER_IMAGE`` /
    ``DEFAULT_RUNNER_IMAGE``.
    """
    if spec_image and spec_image.strip():
        return spec_image.strip()
    return default or default_runner_image()


@dataclass
class _Unit:
    container_id: str
    name: str
    image: str
    created: float
    state: BackendState = BackendState.STARTING
    policy_env: dict[str, str] = field(default_factory=dict)
    workspace: Path | None = None
    logs: list[tuple[float, str]] = field(default_factory=list)
    runtime_uid_gid: tuple[int, int] | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


class DockerSiblingBackend:
    name = "docker"
    """Minimal Docker-backed ``ComputeBackend`` for host-driven sibling units.

    Wire it into Host the same way as LocalProcessBackend::

        from multivac_rsi.compute.backends.docker import DockerSiblingBackend
        host = Host.create(task, DockerSiblingBackend(), run_dir)
        # WorkContainerSpec.image should be multivac-rsi-agent-runner:full
        # (or set RSI_RUNNER_IMAGE); then initialize_agent / InnerLoop as usual.
    """

    def __init__(
        self,
        *,
        docker_bin: Sequence[str] | None = None,
        default_image: str | None = None,
        gpu_types: frozenset[str] = frozenset({"A100-80G"}),
        max_gpu: int = 8,
        workdir: str = "/workspace",
        workspace_root: str | Path | None = None,
        workspace_mount: str = DEFAULT_WORKSPACE_MOUNT,
        detect: bool = True,
        placeholder_max_s: int | None = None,
    ):
        """
        Parameters
        ----------
        docker_bin:
            Explicit argv prefix (e.g. ``["docker"]`` or ``["sudo", "-n", "docker"]``).
            When None and ``detect`` is True, probed once at first use.
        default_image:
            Used when LeaseSpec.image is empty. Defaults to ``RSI_RUNNER_IMAGE``
            or ``multivac-rsi-agent-runner:full``.
        workspace_root:
            Optional Host directory under which the backend creates one direct,
            retained child per worker lease.  That child is bound read-write at
            ``workspace_mount`` and is exposed through ``host_mount_path`` /
            ``agent_mount_path`` for configured task setups.  Set it to the
            run directory when the Host must seed and later freeze an Agent
            submission workspace.
        workspace_mount:
            Fixed absolute destination of the optional Host-owned workspace in
            a worker container.  It is not chosen by the Agent.
        detect:
            If False and docker_bin is None, provision/exec will fail until
            docker_bin is set — useful for pure argv unit tests that never call
            the daemon.
        """
        self._docker_bin: list[str] | None = list(docker_bin) if docker_bin is not None else None
        self._detect = detect
        self._default_image = default_image or default_runner_image()
        self._gpu_types = gpu_types
        self._max_gpu = max_gpu
        self._workdir = workdir
        if workspace_root is not None:
            root = Path(workspace_root)
            if not root.is_absolute():
                raise ValueError("workspace_root must be an absolute Host path")
            self._workspace_root: Path | None = root
            self._workspace_mount = _validate_workspace_mount(workspace_mount)
        else:
            self._workspace_root = None
            self._workspace_mount = _validate_workspace_mount(workspace_mount)
        self._units: dict[Handle, _Unit] = {}
        self._lock = threading.Lock()
        self._placeholder = PlaceholderBound.from_options(placeholder_max_s)

    def supports(self, feature: str) -> bool:
        """Honest probe: real sibling implementation (daemon may still fail at provision)."""
        if feature in (
            "capabilities",
            "declare",
            "lifecycle",
            "provision",
            "exec",
            "copy",
            "destroy",
            "sessions",
        ):
            return True
        return False

    # ---- Capabilities ----------------------------------------------------
    def capabilities(self) -> Capabilities:
        return Capabilities(
            name="docker-sibling",
            max_gpu_per_lease=self._max_gpu,
            gpu_types=self._gpu_types,
            network_modes=frozenset({NetworkMode.NONE, NetworkMode.OPEN}),
            read_only_mounts=True,
            read_write_mounts=True,
            env_injection=True,
            sessions=True,
            exclusive=True,
            # Honest: we do not sample nvidia-smi / docker stats for GPU yet.
            measures_gpu_time=False,
            measures_gpu_idle=False,
            may_queue=False,
            may_preempt=False,
            supports_pools=True,
            scoped_filesystem=True,
            bounded_placeholder=True,
            local_image_ids=True,
            notes=(
                "host-side sibling containers via docker CLI; never mounts "
                "docker.sock into the agent; no --privileged / host-network; "
                "usage.gpu_* not measured (None)"
            ),
            # A sibling container receives /dev/kvm (``--device``) only when its
            # role requires it, and only if this Host has it to give.
            devices=detect_host_devices(),
        )

    def resolve_image(self, image: str) -> str:
        """Resolve a local Docker tag to its immutable RepoDigest or sha256:<64hex> Image ID."""
        from multivac_rsi.agent_cpu import _UNBOUND_SITE_VALUE, is_digest_pinned_image, is_local_image_id
        img = (image or "").strip()
        if not img or is_digest_pinned_image(img, allow_local_id=True) or _UNBOUND_SITE_VALUE.search(img):
            return img
        docker_bin = self._bin()
        cmd = [*docker_bin, "image", "inspect", "--format", "{{json .RepoDigests}}|{{.Id}}", img]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=15)
        except OSError as exc:
            raise ValueError(
                f"cannot resolve local image {img!r} via {' '.join(docker_bin)}: {exc}; "
                "pass a digest-pinned image (<repo>@sha256:<digest> or sha256:<64hex>)"
            ) from exc
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise ValueError(
                f"local image {img!r} was not found by `{' '.join(docker_bin)} image inspect`"
                + (f" ({detail})" if detail else "")
                + "; build/pull the image locally or pin <repo>@sha256:<digest>"
            )
        out = (proc.stdout or "").strip()
        repo_raw, _, image_id = out.partition("|")
        image_id = image_id.strip()
        try:
            repo_digests = json.loads(repo_raw) if repo_raw else []
        except json.JSONDecodeError:
            repo_digests = []
        if isinstance(repo_digests, list):
            for entry in repo_digests:
                if isinstance(entry, str) and "@sha256:" in entry:
                    return entry.strip()
        if is_local_image_id(image_id):
            return image_id
        raise ValueError(
            f"local image {img!r} resolved to neither a RepoDigest nor a sha256:<64hex> Image ID (got {out!r})"
        )

    # ---- docker CLI helpers ----------------------------------------------
    def _bin(self) -> list[str]:
        if self._docker_bin is not None:
            return self._docker_bin
        if not self._detect:
            raise BackendError("docker_bin not configured (detect=False)")
        self._docker_bin = detect_docker_argv()
        return self._docker_bin

    def _run_cli(
        self,
        argv: list[str],
        *,
        timeout_s: float | None = 60,
        check: bool = False,
        text: bool = True,
        stdin=None,
    ) -> subprocess.CompletedProcess[str]:
        run_kwargs = dict(
            capture_output=True,
            text=text,
            encoding="utf-8" if text else None,
            errors="replace" if text else None,
            timeout=timeout_s,
        )
        if stdin is not None:
            run_kwargs["stdin"] = stdin
        try:
            proc = subprocess.run(argv, **run_kwargs)
        except FileNotFoundError as e:
            raise BackendError(f"docker CLI missing: {e}") from e
        except subprocess.TimeoutExpired as e:
            raise BackendError(f"docker CLI timed out: {' '.join(argv[:6])}...") from e
        if check and proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise BackendError(f"docker failed ({proc.returncode}): {err[:500]}")
        return proc

    def _unit(self, h: Handle) -> _Unit:
        u = self._units.get(h)
        if u is None or u.state == BackendState.GONE:
            raise BackendError(f"unit {h} does not exist")
        return u

    def _append_log(self, u: _Unit, line: str) -> None:
        with u.lock:
            u.logs.append((time.time(), line))

    def _allocate_workspace(self, short: str) -> Path | None:
        """Create the Host side of an optional per-lease workspace mapping.

        The directory deliberately survives ``destroy``: task setup and
        evaluation retain Host-owned evidence under the run directory after
        the worker has gone away.  The caller owns whole-run cleanup.
        """
        if self._workspace_root is None:
            return None
        root = self._workspace_root
        try:
            root.mkdir(mode=0o777, parents=True, exist_ok=True)
            if root.is_symlink() or not root.is_dir():
                raise BackendError("workspace_root must be a real directory")
            root = root.resolve(strict=True)
            workspace = root / f"worker-{short}"
            workspace.mkdir(mode=0o777)
            # The Podman VM may map its container user differently from this
            # macOS Host user.  Make the explicitly configured shared surface
            # writable; all other Host state remains unmounted.
            workspace.chmod(0o777)
        except FileExistsError as error:
            raise BackendError("workspace allocation collided with an existing lease") from error
        except OSError as error:
            raise BackendError(f"cannot create worker workspace: {error}") from error
        return workspace

    def _workspace_mounts(self, req: ResolvedLease, workspace: Path | None) -> tuple[Mount, ...]:
        mounts = tuple(req.policy.mounts)
        if workspace is None:
            return mounts
        if any(_mount_destinations_overlap(mount.dst, self._workspace_mount) for mount in mounts):
            raise BackendError("policy mount overlaps the configured submission workspace mount")
        if req.policy.read_only_root and not any(
            PurePosixPath(self._workspace_mount) == PurePosixPath(root)
            or PurePosixPath(root) in PurePosixPath(self._workspace_mount).parents
            for root in req.policy.writable_paths
        ):
            raise BackendError(
                "configured submission workspace must be inside policy writable_paths "
                "when read_only_root is enabled"
            )
        return (*mounts, Mount(str(workspace), self._workspace_mount, False))

    # ---- ComputeBackend --------------------------------------------------
    def provision(self, req: ResolvedLease) -> Handle:
        image = resolve_lease_image(req.spec.image, self._default_image)
        short = uuid.uuid4().hex[:10]
        name = f"multivac-rsi-{short}"
        handle = Handle(f"docker-{short}")
        workspace = self._allocate_workspace(short)
        argv = build_run_argv(
            docker_bin=self._bin(),
            name=name,
            image=image,
            mem_gb=req.spec.mem_gb,
            cpu=req.spec.cpu,
            network=req.policy.network,
            env=req.policy.env,
            mounts=self._workspace_mounts(req, workspace),
            gpu=req.spec.gpu,
            workdir=self._workdir,
            read_only_root=req.policy.read_only_root,
            writable_paths=req.policy.writable_paths,
            devices=req.policy.devices,
            sleep_s=self._placeholder.seconds(req.spec.timeout_s),
        )
        proc = self._run_cli(argv, timeout_s=120)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise BackendError(f"docker run failed: {err[:500]}")
        cid = (proc.stdout or "").strip().splitlines()[-1].strip()
        if not cid:
            raise BackendError("docker run returned empty container id")
        unit = _Unit(
            container_id=cid,
            name=name,
            image=image,
            created=time.monotonic(),
            state=BackendState.RUNNING,
            policy_env=dict(req.policy.env),
            workspace=workspace,
        )
        self._append_log(unit, f"$ {shlex.join(argv)}")
        self._append_log(unit, f"provisioned {cid[:12]} image={image}")
        with self._lock:
            self._units[handle] = unit
        return handle

    def status(self, h: Handle) -> BackendState:
        u = self._units.get(h)
        if u is None:
            return BackendState.GONE
        if u.state == BackendState.GONE:
            return BackendState.GONE
        argv = build_inspect_status_argv(docker_bin=self._bin(), container_id=u.container_id)
        proc = self._run_cli(argv, timeout_s=30)
        if proc.returncode != 0:
            u.state = BackendState.GONE
            return BackendState.GONE
        mapped = map_docker_status(proc.stdout or "")
        u.state = mapped
        return mapped

    def exec(
        self, h: Handle, argv: list[str], env: Mapping[str, str], timeout_s: int,
        *, inactivity_timeout_s: int = 0
    ) -> ExecResult:
        if int(inactivity_timeout_s or 0):
            raise BackendError(
                "this backend does not observe command progress, so it cannot apply "
                "inactivity_timeout_s; it declares exec_inactivity_bound=False")
        u = self._unit(h)
        if u.state not in (BackendState.RUNNING, BackendState.STARTING):
            # Refresh once in case we are stale.
            if self.status(h) != BackendState.RUNNING:
                raise BackendError(f"unit {h} not running ({u.state.value})")
        full = build_exec_argv(
            docker_bin=self._bin(),
            container_id=u.container_id,
            argv=argv,
            env=env,
            workdir=self._workdir,
        )
        t0 = time.monotonic()
        timed_out = False
        try:
            proc = subprocess.run(
                full,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
            )
            code, out, err = proc.returncode, proc.stdout or "", proc.stderr or ""
        except subprocess.TimeoutExpired as e:
            timed_out = True
            code = -9
            out = (
                (e.stdout or b"").decode("utf-8", "replace")
                if isinstance(e.stdout, bytes)
                else (e.stdout or "")
            )
            err = (
                (e.stderr or b"").decode("utf-8", "replace")
                if isinstance(e.stderr, bytes)
                else (e.stderr or "")
            )
            # Best-effort: docker exec has no portable kill; leave container up.
        except FileNotFoundError as e:
            raise BackendError(f"docker CLI missing: {e}") from e
        except OSError as e:
            raise BackendError(f"docker exec failed: {e}") from e
        dt = time.monotonic() - t0
        self._append_log(u, f"$ {shlex.join(full)}")
        for line in out.splitlines():
            self._append_log(u, line)
        for line in err.splitlines():
            self._append_log(u, "[stderr] " + line)
        return ExecResult(
            exit_code=code, stdout=out, stderr=err, duration_s=dt, timed_out=timed_out
        )

    def _runtime_uid_gid(self, u: _Unit) -> tuple[int, int]:
        if u.runtime_uid_gid is not None:
            return u.runtime_uid_gid
        argv = build_exec_argv(
            docker_bin=self._bin(),
            container_id=u.container_id,
            argv=["sh", "-c", "id -u; id -g"],
            env={},
            workdir=None,
        )
        try:
            proc = self._run_cli(argv, timeout_s=15, check=False)
        except BackendError:
            u.runtime_uid_gid = (0, 0)
            return u.runtime_uid_gid
        lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        if proc.returncode == 0 and len(lines) >= 2 and lines[0].isdigit() and lines[1].isdigit():
            u.runtime_uid_gid = (int(lines[0]), int(lines[1]))
        else:
            u.runtime_uid_gid = (0, 0)
        return u.runtime_uid_gid

    def copy_in(self, h: Handle, src: str, dst: str) -> None:
        u = self._unit(h)
        src_path = Path(src)
        if not src_path.exists():
            raise BackendError(f"copy_in: {src} missing")
        dst_posix = PurePosixPath(dst.replace("\\", "/"))
        parent = dst_posix.parent.as_posix()
        arcname = dst_posix.name
        # Ensure parent directory exists inside the container (docker cp requires it).
        if parent and parent not in (".", "/"):
            mkdir_argv = build_exec_argv(
                docker_bin=self._bin(),
                container_id=u.container_id,
                argv=["mkdir", "-p", parent],
                env={},
                workdir=None,
            )
            self._run_cli(mkdir_argv, timeout_s=30, check=True)
        if not arcname:
            argv = build_cp_in_argv(
                docker_bin=self._bin(), container_id=u.container_id, src=src, dst=dst
            )
            self._run_cli(argv, timeout_s=120, check=True)
        else:
            uid, gid = self._runtime_uid_gid(u)
            target_parent = parent if parent and parent != "." else "/"
            argv = build_cp_in_stream_argv(
                docker_bin=self._bin(), container_id=u.container_id, dst_parent=target_parent
            )
            with tempfile.TemporaryFile() as tar_stream:
                _write_normalized_tar(
                    src_path, arcname=arcname, uid=uid, gid=gid, stream=tar_stream
                )
                self._run_cli(argv, timeout_s=120, check=True, stdin=tar_stream)
        self._append_log(u, f"copy_in {src} -> {dst}")

    def copy_out(self, h: Handle, src: str, dst: str) -> None:
        u = self._unit(h)
        dst_path = Path(dst)
        dst_path.mkdir(parents=True, exist_ok=True)
        argv = build_cp_out_argv(
            docker_bin=self._bin(),
            container_id=u.container_id,
            src=src,
            dst=str(dst_path),
        )
        proc = self._run_cli(argv, timeout_s=120)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            # Agent-missing-path is FileNotFoundError; infra issues are BackendError.
            low = err.lower()
            if "no such" in low or "could not find" in low or "not found" in low:
                raise FileNotFoundError(f"copy_out: {src} not found in unit")
            raise BackendError(f"docker cp out failed: {err[:500]}")
        self._append_log(u, f"copy_out {src} -> {dst}")

    def logs(self, h: Handle, since: float | None = None) -> Iterator[str]:
        u = self._units.get(h)
        if u is None:
            return iter(())
        # Prefer cached exec/provision lines; optionally merge docker logs.
        with u.lock:
            cached = [line for ts, line in u.logs if since is None or ts >= since]
        try:
            cli = [*self._bin(), "logs"]
            if since is not None:
                # Docker accepts RFC3339 timestamps for --since.
                ts = datetime.fromtimestamp(since, tz=timezone.utc).strftime(
                    "%Y-%m-%dT%H:%M:%S.%fZ"
                )
                cli.extend(["--since", ts])
            cli.append(u.container_id)
            proc = self._run_cli(cli, timeout_s=30)
            if proc.returncode == 0 and proc.stdout:
                docker_lines = proc.stdout.splitlines()
                # De-dup roughly: append docker lines not already in cached.
                seen = set(cached)
                extra = [ln for ln in docker_lines if ln not in seen]
                return iter(cached + extra)
        except BackendError:
            pass
        return iter(cached)

    def usage(self, h: Handle) -> Usage:
        u = self._units.get(h)
        if u is None:
            return Usage()
        # wall only; GPU time is not metered by this backend (see capabilities notes).
        return Usage(
            wall_s=time.monotonic() - u.created,
            gpu_s=None,
            gpu_idle_s=None,
            peak_mem_gb=None,
            peak_gpu_mem_gb=None,
        )

    def destroy(self, h: Handle) -> DestroyReport:
        u = self._units.get(h)
        if u is None:
            return DestroyReport(handle=h, usage=Usage(), final_state=BackendState.GONE)
        usage = self.usage(h)
        argv = build_rm_argv(docker_bin=self._bin(), container_id=u.container_id)
        try:
            self._run_cli(argv, timeout_s=60)
        except BackendError:
            pass
        u.state = BackendState.GONE
        return DestroyReport(handle=h, usage=usage, final_state=BackendState.GONE)

    def host_mount_path(self, h: Handle) -> Path:
        """Return the retained Host workspace bound for this worker lease."""
        workspace = self._unit(h).workspace
        if workspace is None:
            raise BackendError("docker backend has no shared workspace; configure workspace_root")
        return workspace

    def agent_mount_path(self, h: Handle) -> str:
        """Return the fixed in-worker view of :meth:`host_mount_path`."""
        self.host_mount_path(h)
        return self._workspace_mount

    def open_channel(self, h: Handle) -> SessionChannel:
        u = self._unit(h)
        backend = self

        class _Chan:
            def run(self, argv: list[str], timeout_s: int) -> ExecResult:
                return backend.exec(h, list(argv), u.policy_env, timeout_s)

            def close(self) -> None:
                pass

        return _Chan()


__all__ = [
    "DEFAULT_WORKSPACE_MOUNT",
    "DEFAULT_RUNNER_IMAGE",
    "DockerSiblingBackend",
    "build_cp_in_argv",
    "build_cp_in_stream_argv",
    "build_cp_out_argv",
    "build_exec_argv",
    "build_inspect_status_argv",
    "build_rm_argv",
    "build_run_argv",
    "default_runner_image",
    "detect_docker_argv",
    "docker_available",
    "map_docker_status",
    "resolve_lease_image",
]
