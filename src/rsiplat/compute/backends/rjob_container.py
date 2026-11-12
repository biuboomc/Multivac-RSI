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
  stop/remove`` (:mod:`rsiplat.compute.containers`);
* the container CLI runs as a trusted Host command in the unit, outside the
  research filesystem boundary that confines ordinary ``compute.exec`` --
  the nested container is the boundary for what runs inside it.

Nothing registers it inside rsiplat: a run config loads it the way a
third-party device is loaded, with ``"plugins": {"compute": ["rjob-container =
rsiplat.compute.backends.rjob_container:RjobContainerBackend"]}``, and then
names ``"rjob-container"`` as its ``compute.backend`` or, for an evaluator's
own device, in the same ``{"backend": ..., "options": ...}`` specification.

A privileged unit has a writable ``/proc/sys``; the research process boundary
refuses ``proc_runtime_writes`` there, so this device requires it off.
"""
from __future__ import annotations

from dataclasses import replace
import shlex
import threading
from typing import Mapping, Sequence

from rsiplat.compute.backend import BackendError, Capabilities, Handle
from rsiplat.compute.backends.rjob_rlaunch import RjobRlaunchBackend
from rsiplat.compute.containers import CONTAINER_DEVICE, NestedContainerOps, container_capabilities
from rsiplat.compute.devices import validate_devices
from rsiplat.compute.lease import ExecResult
from rsiplat.compute.ssh_channel import ConfinedSshChannel

MODEL_ID = "rjob-container"

#: Started only when ``docker version`` cannot reach a daemon, with the site's
#: ``dockerd_args`` (a nested unit usually needs ``--storage-driver=vfs``:
#: overlay on the unit's own overlay root fails at ``docker run``). Nested pods
#: often lack netfilter or bridge permissions, so the configured fallback
#: arguments (e.g. ``--iptables=false --bridge=none``) are added on a second
#: try.  Its log stays in the unit.
_ENSURE_DAEMON = r'''
set -u
docker_bin="$1"; base="$2"; shift 2
if $docker_bin version >/dev/null 2>&1; then exit 0; fi
start() {
  nohup dockerd --host=unix:///var/run/docker.sock $base "$@" >/tmp/rsi-dockerd.log 2>&1 </dev/null &
  for _ in $(seq 1 60); do
    if $docker_bin version >/dev/null 2>&1; then exit 0; fi
    if ! kill -0 $! 2>/dev/null; then return 1; fi
    sleep 1
  done
  kill $! 2>/dev/null; return 1
}
start || true
if [ "$#" -gt 0 ]; then start "$@" || true; fi
tail -c 2000 /tmp/rsi-dockerd.log >&2
exit 1
'''


class RjobContainerBackend(RjobRlaunchBackend):
    """Privileged rjob units with declared devices and nested-container capabilities."""

    def __init__(self, *, devices: Sequence[str], privileged: bool, container_cli: Sequence[str] = ("docker",),
                 dockerd_args: Sequence[str] = (), dockerd_fallback_args: Sequence[str] = (),
                 container_staging_root: str = "/tmp/rsi-nested",
                 **rjob_options) -> None:
        if type(privileged) is not bool:
            raise ValueError("rjob-container privileged must be declared true or false by the site")
        self._devices = frozenset(validate_devices(devices))
        if "kvm" in self._devices and not privileged:
            raise ValueError("rjob-container can declare kvm only for privileged units")
        extra = [str(argument) for argument in rjob_options.pop("extra_submit_args", ())]
        if any(argument.startswith("--privileged") for argument in extra):
            raise ValueError("rjob-container sets --privileged from its privileged option")
        if privileged:
            extra += ["--privileged", "true"]
            if rjob_options.get("proc_runtime_writes"):
                raise ValueError("a privileged unit has a writable /proc/sys; set proc_runtime_writes false")
        if isinstance(container_cli, str) or not container_cli or any(
                not isinstance(part, str) or not part or any(c.isspace() for c in part) for part in container_cli):
            raise ValueError("container_cli must be a nonempty argv prefix")
        for name, flags in (("dockerd_args", dockerd_args), ("dockerd_fallback_args", dockerd_fallback_args)):
            if isinstance(flags, str) or any(not isinstance(part, str) or not part.startswith("--")
                                             or any(c.isspace() for c in part) for part in flags):
                raise ValueError(name + " must be a list of --flags")
        super().__init__(extra_submit_args=extra, **rjob_options)
        self._privileged = privileged
        self._dockerd_args = tuple(dockerd_args)
        self._dockerd_fallback = tuple(dockerd_fallback_args)
        self._daemon_ready: set[str] = set()
        self._daemon_lock = threading.Lock()
        self._containers = NestedContainerOps(self._trusted_run, self.copy_in, self.copy_out,
                                              docker_bin=container_cli, staging_root=container_staging_root,
                                              ensure_daemon=self._ensure_daemon)

    # -------------------------------------------------------------- declaration
    def capabilities(self) -> Capabilities:
        inner = super().capabilities()
        return replace(inner, name=MODEL_ID, devices=self._devices,
                       notes=inner.notes + "; privileged=" + str(self._privileged).lower()
                       + "; devices=" + (",".join(sorted(self._devices)) or "none")
                       + "; nested containers via the unit's own daemon")

    def device_capabilities(self) -> list[dict]:
        return container_capabilities() if CONTAINER_DEVICE in self._devices else []

    def call_device_capability(self, capability_id: str, arguments: Mapping) -> dict:
        if CONTAINER_DEVICE not in self._devices:
            raise BackendError("this rjob-container device declares no container daemon")
        devices = set(arguments.get("devices", ()))
        if not devices <= self._devices:
            raise BackendError("a nested container cannot receive a device the unit does not offer")
        return self._containers.call(capability_id, arguments)

    # --------------------------------------------------------------- unit side
    def _trusted_run(self, handle: str, argv: list[str], timeout_s: float, stdin_text: str | None) -> ExecResult:
        """A Host-trusted command in the unit, outside the research boundary.

        The same unwrapping ``install_platform_runtime`` does: the container
        daemon is privileged infrastructure the Host drives, not research code.
        """
        job = self._job(Handle(handle))
        self._wait_running(job)
        channel = self._channel_for(job)
        raw = channel.inner if isinstance(channel, ConfinedSshChannel) else channel
        try:
            return raw.run(list(argv), max(1, int(timeout_s)), stdin_text=stdin_text)
        finally:
            channel.close()

    def _ensure_daemon(self, handle: str) -> None:
        with self._daemon_lock:
            if handle in self._daemon_ready:
                return
        result = self._trusted_run(handle, ["bash", "-c", _ENSURE_DAEMON, "rsi-ensure-dockerd",
                                            shlex.join(self._containers.docker_bin), " ".join(self._dockerd_args),
                                            *self._dockerd_fallback],
                                   120, None)
        if result.exit_code != 0:
            raise BackendError("container daemon is not available in the unit: "
                               + (result.stderr or result.stdout)[-1500:])
        with self._daemon_lock:
            self._daemon_ready.add(handle)

    def destroy(self, h: Handle):
        with self._daemon_lock:
            self._daemon_ready.discard(str(h))
        return super().destroy(h)


__all__ = ["MODEL_ID", "RjobContainerBackend"]
