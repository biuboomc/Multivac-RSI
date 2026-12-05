"""``rjob-gpu-render``: an rjob GPU device whose units render headless OpenGL through EGL.

A second worked example of plugging a device into the platform, after
``rjob-container`` (docs/SCP_LAB_COMPUTE_PROFILE.md, section 10): its own
registry name, ``model_id`` and descriptor, reusing the rjob scheduler adapter
by import and leaving it unchanged.

* **units** are ordinary carded rjob workers. Simulators that render camera
  frames off-screen (MuJoCo, robosuite) need the driver's *graphics*
  capability inside the pod -- the default container runtime exposes only
  ``compute,utility``, and then ``libEGL`` finds no device -- so this device
  submits every unit with the render environment
  (``NVIDIA_DRIVER_CAPABILITIES`` including ``graphics``, ``MUJOCO_GL=egl``,
  ``PYOPENGL_PLATFORM=egl``). Pool, image and quota group are the site's.
* **capabilities** are the rjob adapter's standard ``compute.*`` set plus the
  declared device ``egl``; a role that requires ``egl`` is refused at
  preflight by any backend that does not declare it (the generic device
  mechanism, :mod:`multivac_rsi.compute.devices`).
* **declared is not measured**: ``compute.gpu.egl_probe`` opens an EGL display
  on a GPU device of the running unit (standard library only, through
  ``ctypes``) and reports the vendor, so a caller confirms rendering works on
  the node it actually got before spending an evaluation on it.
* **power and utilisation are sampled** once per ``power_sample_s`` for every
  carded lease, from the unit's own ``nvidia-smi``, from the moment it runs
  until it is released (``compute.gpu.samples`` returns them; each sample is
  also written to the adapter log and, when ``power_log_dir`` is set, to
  ``<power_log_dir>/<job>.jsonl``). A probe that cannot answer is recorded as
  such, never skipped.
* **host data dirs**: like ``rjob-container``, ``host_data_dirs`` mounts Host
  directories under the site's GPFS base at the same path in every unit --
  simulator source, scene assets and a frozen policy, which are far too large
  to copy into each lease.

Nothing registers it inside multivac_rsi: a run config loads it with
``"plugins": {"compute": ["rjob-gpu-render =
multivac_rsi.compute.backends.rjob_gpu_render:RjobGpuRenderBackend"]}`` and names
``"rjob-gpu-render"`` as a ``compute.backend``.
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path, PurePosixPath
import re
import threading
import time
from typing import Mapping, Sequence

from multivac_rsi.compute.backend import BackendError, BackendState, Capabilities, Handle
from multivac_rsi_runtime_rjob.rjob_container import _data_mounts
from multivac_rsi_runtime_rjob.rjob_rlaunch import RjobRlaunchBackend
from multivac_rsi.compute.devices import validate_devices

MODEL_ID = "rjob-gpu-render"
EGL_DEVICE = "egl"
#: What every unit of this device is started with. ``graphics`` is the part
#: the default runtime leaves out; the other two select EGL in MuJoCo/PyOpenGL.
RENDER_ENV: Mapping[str, str] = {
    "NVIDIA_DRIVER_CAPABILITIES": "compute,utility,graphics",
    "MUJOCO_GL": "egl",
    "PYOPENGL_PLATFORM": "egl",
}
#: docs/GPU_POWER_MEASUREMENT.md: the binary that exists on the non-login PATH.
POWER_QUERY = ("/usr/bin/nvidia-smi", "--query-gpu=index,power.draw,utilization.gpu,memory.used",
               "--format=csv,noheader,nounits")
_ENV_FLAGS = ("-e", "--env", "--set-env")

#: Opens an EGL display on each enumerated device until one initialises.
#: Standard library only: it runs with whatever python3 the unit's image has.
EGL_PROBE = r'''
import ctypes, json, sys
def done(ok, **facts):
    print(json.dumps(dict(ok=ok, **facts), sort_keys=True)); sys.exit(0 if ok else 3)
try:
    egl = ctypes.CDLL("libEGL.so.1")
except OSError as error:
    done(False, why="libEGL.so.1 is not loadable: " + str(error)[:200])
egl.eglGetProcAddress.restype = ctypes.c_void_p
egl.eglGetProcAddress.argtypes = [ctypes.c_char_p]
def proc(name, restype, *argtypes):
    address = egl.eglGetProcAddress(name.encode())
    return ctypes.CFUNCTYPE(restype, *argtypes)(address) if address else None
query = proc("eglQueryDevicesEXT", ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
             ctypes.POINTER(ctypes.c_int))
display_of = proc("eglGetPlatformDisplayEXT", ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p,
                  ctypes.POINTER(ctypes.c_int))
if not query or not display_of:
    done(False, why="EGL device enumeration (EGL_EXT_device_enumeration/platform_device) is missing")
devices = (ctypes.c_void_p * 16)()
count = ctypes.c_int(0)
if not query(16, devices, ctypes.byref(count)) or count.value < 1:
    done(False, why="EGL enumerates no device", devices=0)
egl.eglInitialize.restype = ctypes.c_uint
egl.eglInitialize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
egl.eglQueryString.restype = ctypes.c_char_p
egl.eglQueryString.argtypes = [ctypes.c_void_p, ctypes.c_int]
egl.eglTerminate.argtypes = [ctypes.c_void_p]
seen = []
for index in range(count.value):
    display = display_of(0x313F, devices[index], None)  # EGL_PLATFORM_DEVICE_EXT
    major, minor = ctypes.c_int(0), ctypes.c_int(0)
    if display and egl.eglInitialize(display, ctypes.byref(major), ctypes.byref(minor)):
        vendor = (egl.eglQueryString(display, 0x3053) or b"").decode(errors="replace")  # EGL_VENDOR
        egl.eglTerminate(display)
        seen.append(vendor)
        if VENDOR.lower() in vendor.lower():
            done(True, devices=count.value, device_index=index, vendor=vendor,
                 version="%d.%d" % (major.value, minor.value))
done(False, why="no EGL device of vendor %r initialised" % VENDOR, devices=count.value, vendors=seen)
'''


def with_render_env(argv: Sequence[str]) -> list[str]:
    """``argv`` run under the render environment (``env K=V ... argv``)."""
    return ["env", *(f"{name}={value}" for name, value in RENDER_ENV.items()), *argv]


def _probe_program(vendor: str) -> str:
    return "VENDOR = " + json.dumps(vendor) + "\n" + EGL_PROBE


def parse_power_sample(text: str) -> list[dict]:
    """``nvidia-smi`` CSV rows as ``{gpu, power_w, utilization_pct, memory_mib}`` (``None`` where unreadable)."""
    rows = []
    for line in text.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 4 or not parts[0].isdigit():
            continue

        def number(value: str):
            try:
                return float(value)
            except ValueError:
                return None
        rows.append({"gpu": int(parts[0]), "power_w": number(parts[1]),
                     "utilization_pct": number(parts[2]), "memory_mib": number(parts[3])})
    return rows


class RjobGpuRenderBackend(RjobRlaunchBackend):
    """Carded rjob units started for EGL rendering, with a measured probe and per-minute power samples."""

    def __init__(self, *, devices: Sequence[str] = (EGL_DEVICE,), egl_vendor: str = "NVIDIA",
                 power_sample_s: float = 60.0, power_log_dir: str | None = None,
                 egl_probe_timeout_s: float = 120.0, host_data_dirs: Sequence[str] = (),
                 **rjob_options) -> None:
        self._devices = frozenset(validate_devices(devices))
        if self._devices != {EGL_DEVICE}:
            raise ValueError("rjob-gpu-render declares exactly the egl device; "
                             "kvm and container belong to rjob-container")
        if int(rjob_options.get("max_gpu_per_lease", 1)) < 1:
            raise ValueError("rjob-gpu-render renders on a GPU; max_gpu_per_lease must be at least 1")
        if not isinstance(egl_vendor, str) or not re.fullmatch(r"[A-Za-z0-9 ._-]{1,64}", egl_vendor):
            raise ValueError("egl_vendor must be a plain vendor name")
        if not isinstance(power_sample_s, (int, float)) or not 5 <= float(power_sample_s) <= 600:
            raise ValueError("power_sample_s must be between 5 and 600 seconds")
        extra = [str(argument) for argument in rjob_options.pop("extra_submit_args", ())]
        if any(argument in _ENV_FLAGS or argument.split("=", 1)[0] in _ENV_FLAGS for argument in extra):
            raise ValueError("rjob-gpu-render sets the unit environment itself; "
                             "extra_submit_args must not carry -e/--env/--set-env")
        if any(argument.startswith("--mount") for argument in extra):
            raise ValueError("rjob-gpu-render mounts Host directories from its host_data_dirs option")
        # Large read-mostly inputs (simulator source, scene assets, a frozen
        # policy) at their Host paths, exactly as rjob-container mounts them.
        extra += _data_mounts(host_data_dirs, rjob_options.get("gpfs_host_base"), rjob_options.get("gpfs_uri_base"))
        extra += ["--set-env", *(f"{name}={value}" for name, value in RENDER_ENV.items())]
        if power_log_dir is not None:
            log_dir = Path(str(power_log_dir))
            if not log_dir.is_absolute():
                raise ValueError("power_log_dir must be an absolute Host directory")
            log_dir.mkdir(parents=True, exist_ok=True)
        super().__init__(extra_submit_args=extra, **rjob_options)
        self._host_data_dirs = tuple(str(path) for path in host_data_dirs)
        for directory in self._host_data_dirs:
            data = PurePosixPath(directory)
            if any(data == PurePosixPath(writable) or data.is_relative_to(writable)
                   or PurePosixPath(writable).is_relative_to(data)
                   for writable in self._process_boundary_policy["writable_roots"]):
                raise ValueError("host_data_dirs must lie outside every research-writable root")
        self._egl_vendor = egl_vendor
        self._egl_probe_timeout_s = float(egl_probe_timeout_s)
        self._power_sample_s = float(power_sample_s)
        self._power_log_dir = None if power_log_dir is None else Path(str(power_log_dir))
        self._samples: dict[str, list[dict]] = {}
        self._samplers: dict[str, threading.Event] = {}
        self._samples_lock = threading.Lock()

    # -------------------------------------------------------------- declaration
    def capabilities(self) -> Capabilities:
        inner = super().capabilities()
        return replace(inner, name=MODEL_ID, devices=self._devices,
                       notes=inner.notes.replace("gpu metrics not sampled",
                                                 f"gpu power/utilisation sampled every {self._power_sample_s:g}s")
                       + "; devices=egl (render environment set at submit; compute.gpu.egl_probe measures it)"
                       + ("; host data dirs mounted at their Host paths" if self._host_data_dirs else ""))

    def device_capabilities(self) -> list[dict]:
        from multivac_rsi.compute.containers import _EXEC, _inputs
        from multivac_rsi.compute.scp_profile import declared_capability
        return [
            declared_capability(
                "compute.gpu.egl_probe", "Open an EGL display on a GPU device of the running unit.", "L3",
                _inputs({}, ()), _EXEC, occupies_device=False,
                criteria="exit_code 0 and stdout JSON ok=true name the vendor whose display initialised."),
            declared_capability(
                "compute.gpu.samples", "Power and utilisation samples taken in the unit so far.", "L3",
                _inputs({}, ()), _EXEC, occupies_device=False,
                criteria="stdout is a JSON list of samples, oldest first."),
        ]

    def call_device_capability(self, capability_id: str, arguments: Mapping) -> dict:
        handle = Handle(str(arguments["handle"]))
        if capability_id == "compute.gpu.egl_probe":
            return self.probe_egl(handle)
        if capability_id == "compute.gpu.samples":
            return {"exit_code": 0, "stdout": json.dumps(self.gpu_samples(handle), sort_keys=True),
                    "stderr": "", "duration_s": 0.0, "timed_out": False}
        raise BackendError(f"rjob-gpu-render does not declare {capability_id}")

    # --------------------------------------------------------------- unit side
    # The pod's own environment (``--set-env``, and the image's ENV) reaches the
    # unit's main process, not the commands the adapter runs over ssh: sshd
    # starts each session with a fresh environment. Measured on the first
    # lease (2026-11-15): the driver's EGL library was injected, but MUJOCO_GL
    # was unset in an ssh command. So every command this device runs carries
    # the render environment itself.
    def exec(self, h: Handle, argv: list[str], env: Mapping[str, str], timeout_s: int, **options):
        return super().exec(h, argv, {**dict(env or {}), **RENDER_ENV}, timeout_s, **options)

    def run_trusted(self, h: Handle, argv: Sequence[str], timeout_s: float, **options):
        return super().run_trusted(h, with_render_env(argv), timeout_s, **options)

    def run_trusted_io(self, h: Handle, argv: Sequence[str], timeout_s: float, **options):
        return super().run_trusted_io(h, with_render_env(argv), timeout_s, **options)

    def probe_egl(self, h: Handle) -> dict:
        started = time.monotonic()
        result = self.run_trusted(h, ["python3", "-I", "-c", _probe_program(self._egl_vendor)],
                                  self._egl_probe_timeout_s)
        self._log(self._job(h), "[egl probe] rc=%s %s" % (result.exit_code, (result.stdout or result.stderr)[-400:]))
        return {"exit_code": int(result.exit_code), "stdout": result.stdout[-4000:],
                "stderr": result.stderr[-4000:], "duration_s": time.monotonic() - started,
                "timed_out": bool(getattr(result, "timed_out", False))}

    def gpu_samples(self, h: Handle) -> list[dict]:
        with self._samples_lock:
            return list(self._samples.get(str(h), ()))

    def _record_sample(self, key: str, sample: dict) -> None:
        with self._samples_lock:
            self._samples.setdefault(key, []).append(sample)
        if self._power_log_dir is not None:
            with open(self._power_log_dir / (re.sub(r"[^A-Za-z0-9._-]", "_", key) + ".jsonl"), "a",
                      encoding="utf-8") as stream:
                stream.write(json.dumps(sample, sort_keys=True) + "\n")

    def _sample_until_released(self, h: Handle, stop: threading.Event) -> None:
        key = str(h)
        try:
            job = self._job(h)
        except Exception:  # noqa: BLE001 -- a handle that is already gone has nothing to sample
            return
        deadline = time.monotonic() + max(60.0, float(job.placeholder_s or 0) + 600.0)
        while not stop.is_set() and time.monotonic() < deadline:
            with self._lock:
                tracked = self._jobs.get(key)
            if tracked is not None and hasattr(tracked, "lock"):
                with tracked.lock:
                    if tracked.destroyed:
                        break
                    ran = tracked.ran
                    cached_state = tracked.state
                    last_poll = tracked.last_status_monotonic
                if cached_state in (BackendState.EXITED, BackendState.GONE, BackendState.PREEMPTED):
                    break
                if not ran:
                    fresh_window = max(self._power_sample_s, self._poll_max_interval_s)
                    if last_poll > 0.0 and (time.monotonic() - last_poll) < fresh_window:
                        stop.wait(min(self._power_sample_s, 15.0))
                        continue
            elif hasattr(job, "lock"):
                break
            try:
                state = self.status(h)
            except Exception:  # noqa: BLE001 -- the scheduler did not answer; try again next period
                state = None
            if state in (BackendState.EXITED, BackendState.GONE, BackendState.PREEMPTED):
                break
            if state is not BackendState.RUNNING:
                # Queued or starting: nothing holds a card yet, so there is nothing to sample.
                stop.wait(min(self._power_sample_s, 15.0))
                continue
            try:
                result = self.run_trusted(h, list(POWER_QUERY), 60)
                rows = parse_power_sample(result.stdout) if result.exit_code == 0 else []
                sample = {"t": time.time(), "ok": bool(rows), "gpus": rows}
                if not rows:
                    sample["why"] = ("nvidia-smi rc=%s: " % result.exit_code) + (result.stderr or "")[-200:]
            except Exception as error:  # noqa: BLE001 -- an unanswered probe is recorded, not skipped
                if stop.is_set():
                    break
                sample = {"t": time.time(), "ok": False, "gpus": [], "why": str(error)[-200:]}
            self._record_sample(key, sample)
            self._log(job, "[gpu sample] " + json.dumps(sample, sort_keys=True))
            stop.wait(self._power_sample_s)

    def provision(self, req):
        h = super().provision(req)
        if int(req.spec.gpu) > 0:
            stop = threading.Event()
            with self._samples_lock:
                self._samplers[str(h)] = stop
            threading.Thread(target=self._sample_until_released, args=(h, stop),
                             name="rsi-gpu-sampler-" + str(h)[-24:], daemon=True).start()
        return h

    def destroy(self, h: Handle):
        with self._samples_lock:
            stop = self._samplers.pop(str(h), None)
        if stop is not None:
            stop.set()
        return super().destroy(h)


__all__ = ["EGL_DEVICE", "EGL_PROBE", "MODEL_ID", "POWER_QUERY", "RENDER_ENV", "RjobGpuRenderBackend",
           "parse_power_sample", "with_render_env"]
