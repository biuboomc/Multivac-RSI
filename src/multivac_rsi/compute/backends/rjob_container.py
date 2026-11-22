"""``rjob-container``: an rjob device whose units run nested containers and VMs.

A worked example of plugging a new device into the platform
(docs/SCP_LAB_COMPUTE_PROFILE.md, section 10 "接入一台新设备"). It is a
separate device from ``rjob`` -- its own registry name, ``model_id`` and
descriptor -- although it reuses the rjob scheduler adapter by import:

* **units** are privileged rjob workers (``--privileged true``), so ``/dev/kvm``
  and a Docker daemon are usable inside them.  Which pool, image and quota
  group provide that is deployment knowledge: every value comes from the site
  profile and nothing here has a default for it;
* **capabilities** are the standard ``compute.*`` set of the rjob adapter plus
  the devices the deployment declares (``kvm``, ``container``) and, when
  ``container`` is declared, ``compute.container.run/exec/copy_in/copy_out/
  stop/remove`` (:mod:`multivac_rsi.compute.containers`);
* the container CLI runs as a trusted Host command in the unit, outside the
  research filesystem boundary that confines ordinary ``compute.exec`` --
  the nested container is the boundary for what runs inside it.

Nothing registers it inside multivac_rsi: a run config loads it the way a
third-party device is loaded, with ``"plugins": {"compute": ["rjob-container =
multivac_rsi.compute.backends.rjob_container:RjobContainerBackend"]}``, and then
names ``"rjob-container"`` as its ``compute.backend`` or, for an evaluator's
own device, in the same ``{"backend": ..., "options": ...}`` specification.

A privileged unit has a writable ``/proc/sys``; the research process boundary
refuses ``proc_runtime_writes`` there, so this device requires it off.

**Host data directories.** ``host_data_dirs`` names Host directories under the
site's GPFS base (``gpfs_host_base``/``gpfs_uri_base``) that every unit mounts
at the same path -- large read-mostly inputs such as a VM disk image that a
nested container then receives read-only (``compute.container.run`` mounts
with ``read_only``). The scheduler mount itself is not read-only; file
permissions and the nested container's read-only mount are what protect it.

**The daemon is fenced off from research code.** Research commands run as uid 0
with every capability dropped (``process_boundary``), so file permissions bind
them. Every endpoint of the nested daemon -- its API socket, its exec root
(containerd's socket and runc state), its data root, the registry credential
and the staging area every ``copy_in``/``copy_out`` passes through -- lives
under one ``daemon_root`` owned by a distinct uid with mode
0700. Trusted Host commands (root with capabilities) and the daemon itself
reach it; research code cannot even look up a name inside it. Landlock alone
would not do this: it does not govern unix-socket connects.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path, PurePosixPath
import re
import tarfile
import tempfile
import threading
import time
from typing import Mapping, Sequence

from multivac_rsi.compute.backend import BackendError, Capabilities, Handle
from multivac_rsi.compute.backends.rjob_rlaunch import RjobRlaunchBackend
from multivac_rsi.compute.containers import CONTAINER_DEVICE, NestedContainerOps, container_capabilities
from multivac_rsi.compute.devices import validate_devices
from multivac_rsi.compute.lease import ExecResult

MODEL_ID = "rjob-container"
#: Owner of ``daemon_root``: any uid other than 0 works (research runs as uid 0
#: without capabilities); ``nobody`` exists in every image.
GUARD_UID = 65534

#: Staging a payload in or out of a unit is idempotent -- the same tar is
#: extracted or read again -- so a transport that dies mid-stream is worth
#: retrying. Only the transport is: ssh exits 255 when it could not carry the
#: command at all, and ``tar`` never does. A unit that answers with a real
#: failure (no space, a missing path) is reported on the first attempt.
STAGING_ATTEMPTS = 3
#: Seconds before each retry, so a node that is briefly refusing connections
#: is given time without holding a lease for long.
STAGING_BACKOFF_S = (2.0, 6.0)
_SSH_TRANSPORT_EXIT = 255
_TRANSPORT_STDERR = re.compile(
    r"kex_exchange_identification|ssh: handshake failed|Connection reset by peer"
    r"|[Cc]onnection closed by remote host|[Cc]onnection timed out|i/o timeout"
    r"|Connection refused|No route to host|Broken pipe")


#: Lines the archiver itself wrote. ``tar: ...: Broken pipe`` and
#: ``gzip: stdout: Connection reset by peer`` are the unit's own tool saying
#: its peer went away, which is also what a full disk or a vanished file looks
#: like at that end of the pipe -- not evidence that the transport failed. When
#: the transport is what died, ssh's own 255 or one of its own diagnostics says
#: so in the same stream, and that is what decides the retry.
_UNIT_STDERR = re.compile(r"^\s*(?:tar|bsdtar|gzip|gtar):")


def _transport_failure(result) -> bool:
    """Whether a staging result failed in the transport rather than in the unit."""
    if result.exit_code == _SSH_TRANSPORT_EXIT:
        return True
    return any(_TRANSPORT_STDERR.search(line) for line in (result.stderr or "").splitlines()
               if not _UNIT_STDERR.match(line))


#: Started only when ``docker version`` cannot reach a daemon, with the site's
#: ``dockerd_args`` (a nested unit usually needs ``--storage-driver=vfs``:
#: overlay on the unit's own overlay root fails at ``docker run``). Nested pods
#: often lack netfilter or bridge permissions, so the configured fallback
#: arguments (e.g. ``--iptables=false --bridge=none``) are added on a second
#: try.  Its log stays in the unit.
_ENSURE_DAEMON = r'''
set -u
root="$1"; guard="$2"; base="$3"; shift 3
docker_bin="docker --config $root/client -H unix://$root/docker.sock"
mkdir -p "$root/client" "$root/exec" "$root/data" "$root/staging"
chown "$guard:$guard" "$root" && chmod 0700 "$root" || exit 1
if $docker_bin version >/dev/null 2>&1; then exit 0; fi
start() {
  nohup dockerd --host="unix://$root/docker.sock" --exec-root="$root/exec" --data-root="$root/data" \
    --pidfile="$root/dockerd.pid" $base "$@" >"$root/dockerd.log" 2>&1 </dev/null &
  for _ in $(seq 1 60); do
    if $docker_bin version >/dev/null 2>&1; then exit 0; fi
    if ! kill -0 $! 2>/dev/null; then return 1; fi
    sleep 1
  done
  kill $! 2>/dev/null; return 1
}
start || true
if [ "$#" -gt 0 ]; then start "$@" || true; fi
tail -c 2000 "$root/dockerd.log" >&2
exit 1
'''


def _data_mounts(directories: Sequence[str], host_base, uri_base) -> list[str]:
    """``--mount`` arguments placing each Host directory at the same path in the unit."""
    if isinstance(directories, str):
        raise ValueError("host_data_dirs must be a list of directories")
    if not directories:
        return []
    if not host_base or not uri_base:
        raise ValueError("host_data_dirs needs the site's gpfs_host_base and gpfs_uri_base")
    from multivac_rsi.compute.backends.rjob_rlaunch import _gpfs_uri
    uri = _gpfs_uri("gpfs_uri_base", str(uri_base))
    base = Path(str(host_base)).resolve()
    mounts = []
    for directory in directories:
        text = str(directory)
        plain = PurePosixPath(text)
        if (not isinstance(directory, str) or not re.fullmatch(r"/[A-Za-z0-9._/-]+", text) or ".." in plain.parts
                or text != plain.as_posix()):
            raise ValueError("host_data_dirs entries must be plain absolute directories")
        resolved = Path(text).resolve()
        if not resolved.is_dir():
            raise ValueError("host_data_dirs entry is not a Host directory: " + text)
        try:
            relative = resolved.relative_to(base).as_posix()
        except ValueError:
            raise ValueError("host_data_dirs entry lies outside gpfs_host_base: " + text) from None
        if relative == ".":
            raise ValueError("host_data_dirs entry must be a directory below gpfs_host_base, not the base")
        mounts.append("--mount=" + uri + "/" + relative + ":" + text)
    return mounts


class RjobContainerBackend(RjobRlaunchBackend):
    """Privileged rjob units with declared devices and nested-container capabilities."""

    def __init__(self, *, devices: Sequence[str], privileged: bool, daemon_root: str = "/var/lib/rsi-docker",
                 dockerd_args: Sequence[str] = (), dockerd_fallback_args: Sequence[str] = (),
                 registry_credential_file: str | None = None,
                 host_data_dirs: Sequence[str] = (),
                 **rjob_options) -> None:
        if type(privileged) is not bool:
            raise ValueError("rjob-container privileged must be declared true or false by the site")
        self._devices = frozenset(validate_devices(devices))
        if "kvm" in self._devices and not privileged:
            raise ValueError("rjob-container can declare kvm only for privileged units")
        extra = [str(argument) for argument in rjob_options.pop("extra_submit_args", ())]
        if any(argument.startswith("--privileged") for argument in extra):
            raise ValueError("rjob-container sets --privileged from its privileged option")
        if any(argument.startswith("--mount") for argument in extra):
            raise ValueError("rjob-container mounts Host directories from its host_data_dirs option")
        extra += _data_mounts(host_data_dirs, rjob_options.get("gpfs_host_base"), rjob_options.get("gpfs_uri_base"))
        if privileged:
            extra += ["--privileged", "true"]
            if rjob_options.get("proc_runtime_writes"):
                raise ValueError("a privileged unit has a writable /proc/sys; set proc_runtime_writes false")
        if (not isinstance(daemon_root, str) or not re.fullmatch(r"/[A-Za-z0-9._/-]+", daemon_root)
                or ".." in PurePosixPath(daemon_root).parts or PurePosixPath(daemon_root) == PurePosixPath("/")):
            raise ValueError("daemon_root must be a plain absolute directory")
        for name, flags in (("dockerd_args", dockerd_args), ("dockerd_fallback_args", dockerd_fallback_args)):
            if isinstance(flags, str) or any(not isinstance(part, str) or not part.startswith("--")
                                             or any(c.isspace() for c in part) for part in flags):
                raise ValueError(name + " must be a list of --flags")
        if registry_credential_file is not None:
            # A docker config.json the Host already holds (by path, from the site profile). It
            # is copied into the unit for the nested daemon's pulls and never logged.
            if not Path(registry_credential_file).is_file():
                raise ValueError("registry_credential_file must name a readable file on the Host")
        super().__init__(extra_submit_args=extra, **rjob_options)
        root = PurePosixPath(daemon_root)
        if any(root == PurePosixPath(writable) or root.is_relative_to(writable) or PurePosixPath(writable).is_relative_to(root)
               for writable in self._process_boundary_policy["writable_roots"]):
            raise ValueError("daemon_root must lie outside every research-writable root")
        self._daemon_root = daemon_root
        self._host_data_dirs = tuple(str(path) for path in host_data_dirs)
        for directory in self._host_data_dirs:
            data = PurePosixPath(directory)
            if any(data == PurePosixPath(writable) or data.is_relative_to(writable)
                   or PurePosixPath(writable).is_relative_to(data)
                   for writable in self._process_boundary_policy["writable_roots"]):
                raise ValueError("host_data_dirs must lie outside every research-writable root")
        self._registry_credential_file = registry_credential_file
        self._privileged = privileged
        self._dockerd_args = tuple(dockerd_args)
        self._dockerd_fallback = tuple(dockerd_fallback_args)
        self._daemon_ready: set[str] = set()
        self._daemon_lock = threading.Lock()
        # Staging lives inside the fence and is filled by trusted streams: a copy
        # to a container (graders included) is never visible to, or swappable
        # by, research code between staging and ``docker cp``.
        self._containers = NestedContainerOps(self._trusted_run, self._trusted_put, self._trusted_fetch,
                                              docker_bin=("docker", "--config", daemon_root + "/client",
                                                          "-H", "unix://" + daemon_root + "/docker.sock"),
                                              staging_root=daemon_root + "/staging",
                                              ensure_daemon=self._ensure_daemon)

    # -------------------------------------------------------------- declaration
    def capabilities(self) -> Capabilities:
        inner = super().capabilities()
        return replace(inner, name=MODEL_ID, devices=self._devices,
                       notes=inner.notes + "; privileged=" + str(self._privileged).lower()
                       + "; devices=" + (",".join(sorted(self._devices)) or "none")
                       + ("; host data dirs mounted at their Host paths" if self._host_data_dirs else "")
                       + "; nested containers via the unit's own daemon")

    def device_capabilities(self) -> list[dict]:
        return container_capabilities() if CONTAINER_DEVICE in self._devices else []

    def call_device_capability(self, capability_id: str, arguments: Mapping) -> dict:
        if CONTAINER_DEVICE not in self._devices:
            raise BackendError("this rjob-container device declares no container daemon")
        devices = set(arguments.get("devices", ()))
        if not devices <= self._devices:
            raise BackendError("a nested container cannot receive a device the unit does not offer")
        if capability_id == "compute.container.run" and not arguments.get("command"):
            # A nested container cannot outlive its unit, so its idle default is
            # a sleep no longer than the unit's own finite placeholder.
            seconds = self._job(Handle(str(arguments["handle"]))).placeholder_s
            if seconds < 1:
                raise BackendError("the unit has no finite placeholder to bound a nested container by")
            arguments = {**arguments, "command": ["sleep", str(seconds)]}
        return self._containers.call(capability_id, arguments)

    # --------------------------------------------------------------- unit side
    def _trusted_run(self, handle: str, argv: list[str], timeout_s: float, stdin_text: str | None) -> ExecResult:
        """The container daemon is privileged infrastructure the Host drives, not research code."""
        return self.run_trusted(Handle(handle), argv, timeout_s, stdin_text=stdin_text)

    def _trusted_put(self, handle: str, source: str, destination: str) -> None:
        """Place a Host path at a unit path, as ``copy_in`` does, through a trusted tar stream.

        A transport that dies mid-stream is retried (:data:`STAGING_ATTEMPTS`):
        extracting the same archive again leaves the same tree.
        """
        target = PurePosixPath(destination)
        with tempfile.TemporaryDirectory(prefix="rsi-container-put-") as temporary:
            archive = Path(temporary) / "payload.tar"
            with tarfile.open(archive, "w") as stream:
                stream.add(source, arcname=target.name)
            for attempt in range(STAGING_ATTEMPTS):
                result = self.run_trusted_io(Handle(handle), ["tar", "-x", "--no-same-owner", "-C",
                                                              str(target.parent), "-f", "-"], 600,
                                             input_path=archive)
                if result.exit_code == 0 or not _transport_failure(result):
                    break
                if attempt + 1 < STAGING_ATTEMPTS:
                    time.sleep(STAGING_BACKOFF_S[min(attempt, len(STAGING_BACKOFF_S) - 1)])
        if result.exit_code != 0:
            raise BackendError("staging into the unit failed after " + str(attempt + 1) + " attempt"
                               + ("" if attempt == 0 else "s") + ": " + result.stderr[-800:])

    def _trusted_fetch(self, handle: str, source: str, destination_dir: str) -> None:
        """Place a unit path at ``destination_dir/<basename>``, as ``copy_out`` does; files and directories only."""
        origin = PurePosixPath(source)
        destination = Path(destination_dir)
        with tempfile.TemporaryDirectory(prefix="rsi-container-fetch-") as temporary:
            archive = Path(temporary) / "payload.tar"
            for attempt in range(STAGING_ATTEMPTS):
                result = self.run_trusted_io(Handle(handle),
                                             ["tar", "-c", "-C", str(origin.parent), "-f", "-", origin.name],
                                             600, output_path=archive)
                if result.exit_code == 0 or not _transport_failure(result):
                    break
                if attempt + 1 < STAGING_ATTEMPTS:
                    time.sleep(STAGING_BACKOFF_S[min(attempt, len(STAGING_BACKOFF_S) - 1)])
            if result.exit_code != 0:
                raise BackendError("staging out of the unit failed after " + str(attempt + 1) + " attempt"
                                   + ("" if attempt == 0 else "s") + ": " + result.stderr[-800:])
            with tarfile.open(archive, "r") as stream:
                members = stream.getmembers()
                for member in members:
                    parts = PurePosixPath(member.name).parts
                    if (not (member.isfile() or member.isdir()) or not parts or parts[0] != origin.name
                            or ".." in parts or PurePosixPath(member.name).is_absolute()):
                        raise BackendError("unsafe member in a container copy: " + member.name[:200])
                for member in members:
                    path = destination.joinpath(*PurePosixPath(member.name).parts)
                    if member.isdir():
                        path.mkdir(parents=True, exist_ok=True)
                    else:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        with stream.extractfile(member) as data, open(path, "wb") as output:
                            while chunk := data.read(1 << 20):
                                output.write(chunk)
                        path.chmod(0o755 if member.mode & 0o111 else 0o644)

    def _ensure_daemon(self, handle: str) -> None:
        with self._daemon_lock:
            if handle in self._daemon_ready:
                return
        result = self._trusted_run(handle, ["bash", "-c", _ENSURE_DAEMON, "rsi-ensure-dockerd", self._daemon_root,
                                            str(GUARD_UID), " ".join(self._dockerd_args), *self._dockerd_fallback],
                                   120, None)
        if result.exit_code != 0:
            raise BackendError("container daemon is not available in the unit: "
                               + (result.stderr or result.stdout)[-1500:])
        if self._registry_credential_file is not None:
            installed = self._trusted_run(
                handle, ["bash", "-c", 'umask 077; cat > "$1/config.json"', "rsi-registry-credential",
                         self._daemon_root + "/client"], 60,
                Path(self._registry_credential_file).read_text(encoding="utf-8"))
            if installed.exit_code != 0:
                raise BackendError("the registry credential could not be installed in the unit")
        with self._daemon_lock:
            self._daemon_ready.add(handle)

    def destroy(self, h: Handle):
        with self._daemon_lock:
            self._daemon_ready.discard(str(h))
        return super().destroy(h)


__all__ = ["MODEL_ID", "RjobContainerBackend"]
