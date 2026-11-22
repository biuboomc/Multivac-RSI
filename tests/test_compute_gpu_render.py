"""The ``rjob-gpu-render`` device: declared through a plugin reference, matched at preflight, measured in the unit."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from conftest import make_task
from multivac_rsi.compute import scp_profile
from multivac_rsi.compute.backend import BackendError, BackendState, Handle
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.backends.rjob_gpu_render import (EGL_PROBE, RENDER_ENV, RjobGpuRenderBackend,
                                                     parse_power_sample)
from multivac_rsi.compute.devices import DeviceRequirementError, validate_devices
from multivac_rsi.compute.lease import ExecResult, Role
from multivac_rsi.compute.resolver import ComputeBackendResolver
from multivac_rsi.host import Host
from multivac_rsi.plugin_reference import resolve

from rjob_site import rjob_site
from test_rjob_rlaunch import FakeTransport, _req

REFERENCE = "rjob-gpu-render = multivac_rsi.compute.backends.rjob_gpu_render:RjobGpuRenderBackend"


@pytest.fixture
def identity(tmp_path: Path) -> Path:
    path = tmp_path / "id_ed25519"
    path.write_text("fake-key\n", encoding="utf-8")
    return path


def _device(identity, tmp_path, **options):
    entry, = resolve("multivac_rsi.backends", (REFERENCE,))
    transport = FakeTransport()
    backend = ComputeBackendResolver({entry.name: entry.load()}).create({"backend": "rjob-gpu-render", "options": {
        **rjob_site(transport=transport, identity_file=identity, ready_timeout_s=5, poll_interval_s=0.05,
                    rsi_host_root=tmp_path / "rsi"), **options}})
    return backend, transport


def test_egl_is_a_known_device_name():
    assert validate_devices(["egl", "kvm"]) == ("egl", "kvm")


def test_the_device_is_plugged_in_through_a_plugin_reference(identity, tmp_path):
    backend, transport = _device(identity, tmp_path, power_log_dir=str(tmp_path / "power"))
    caps = backend.capabilities()
    assert caps.name == "rjob-gpu-render" and caps.devices == frozenset({"egl"})
    assert "gpu metrics not sampled" not in caps.notes
    descriptor = scp_profile.describe("d", backend)
    assert descriptor["model_id"] == "rjob-gpu-render" and descriptor["compute"]["devices"] == ["egl"]
    assert {"compute.gpu.egl_probe", "compute.gpu.samples", "compute.exec"} <= {
        c["capability_id"] for c in descriptor["capabilities"]}
    (tmp_path / "rsi").mkdir()
    backend._channel_for = lambda _job: SimpleNamespace(run=lambda *a, **k: ExecResult(0, "", "", 0),
                                                        close=lambda: None)
    handle = backend.provision(_req(gpu=1))
    submitted = next(call for call in transport.calls if call[1] == "submit")
    flag = submitted.index("--set-env")
    assert submitted[flag + 1:flag + 1 + len(RENDER_ENV)] == [f"{k}={v}" for k, v in RENDER_ENV.items()]
    assert "graphics" in RENDER_ENV["NVIDIA_DRIVER_CAPABILITIES"]
    assert submitted.index("--set-env") < submitted.index("--")
    backend.destroy(handle)


def test_the_device_refuses_unsafe_declarations(identity, tmp_path):
    with pytest.raises(ValueError, match="exactly the egl device"):
        _device(identity, tmp_path, devices=["egl", "kvm"])
    with pytest.raises(ValueError, match="max_gpu_per_lease"):
        _device(identity, tmp_path, max_gpu_per_lease=0)
    with pytest.raises(ValueError, match="must not carry"):
        _device(identity, tmp_path, extra_submit_args=["--set-env", "MUJOCO_GL=osmesa"])
    with pytest.raises(ValueError, match="must not carry"):
        _device(identity, tmp_path, extra_submit_args=["-e=X=1"])
    with pytest.raises(ValueError, match="power_sample_s"):
        _device(identity, tmp_path, power_sample_s=1)
    with pytest.raises(ValueError, match="absolute"):
        _device(identity, tmp_path, power_log_dir="relative/dir")


def test_preflight_refuses_a_role_needing_egl_on_a_backend_without_it(tmp_path, monkeypatch):
    monkeypatch.setattr("multivac_rsi.compute.backends.local.detect_host_devices", lambda: frozenset())
    task = make_task(strict=False, train_gpu=0)
    roles = dict(task.roles)
    roles[Role.WORKER] = replace(roles[Role.WORKER], devices=("egl",))
    with pytest.raises(DeviceRequirementError, match="role worker.*device egl"):
        Host.create(replace(task, roles=roles), LocalProcessBackend(tmp_path / "units"), tmp_path / "run")


def test_power_samples_parse_nvidia_smi_rows():
    assert parse_power_sample("0, 124.50, 0, 4\n1, [N/A], 37, 8315\nnoise\n") == [
        {"gpu": 0, "power_w": 124.5, "utilization_pct": 0.0, "memory_mib": 4.0},
        {"gpu": 1, "power_w": None, "utilization_pct": 37.0, "memory_mib": 8315.0}]


def test_the_sampler_records_every_period_including_unanswered_probes(identity, tmp_path):
    backend, _ = _device(identity, tmp_path, power_log_dir=str(tmp_path / "power"), power_sample_s=5)
    answers = iter([ExecResult(0, "0, 130.2, 21, 8625\n", "", 0), ExecResult(9, "", "boom", 0)])
    calls = []

    def run_trusted(h, argv, timeout_s, **_):
        calls.append(argv)
        try:
            return next(answers)
        except StopIteration:
            stop.set()
            return ExecResult(0, "0, 125.0, 0, 4\n", "", 0)

    backend.run_trusted = run_trusted
    backend.status = lambda h: BackendState.RUNNING
    backend._job = lambda h: SimpleNamespace(placeholder_s=60, job_name="job")
    backend._log = lambda job, line: None
    import threading
    stop = threading.Event()
    backend._power_sample_s = 0.0  # the test does not wait out a period
    backend._sample_until_released(Handle("job-1"), stop)
    samples = backend.gpu_samples(Handle("job-1"))
    assert [s["ok"] for s in samples[:2]] == [True, False]
    assert samples[0]["gpus"][0]["power_w"] == 130.2 and "boom" in samples[1]["why"]
    assert all(argv[0] == "/usr/bin/nvidia-smi" for argv in calls)
    written = (tmp_path / "power" / "job-1.jsonl").read_text().splitlines()
    assert len(written) == len(samples)


def test_the_sampler_waits_while_the_unit_is_queued(identity, tmp_path):
    backend, _ = _device(identity, tmp_path)
    import threading
    stop = threading.Event()
    states = iter([BackendState.PENDING, BackendState.GONE])
    backend.status = lambda h: next(states)
    backend._job = lambda h: SimpleNamespace(placeholder_s=60, job_name="job")
    backend.run_trusted = lambda *a, **k: pytest.fail("a queued unit is not sampled")
    backend._power_sample_s = 0.0
    backend._sample_until_released(Handle("job-2"), stop)
    assert backend.gpu_samples(Handle("job-2")) == []


def test_egl_probe_is_standard_library_and_reports_a_missing_library(tmp_path):
    """Runs the probe here: without an NVIDIA EGL device it must fail closed with a JSON reason."""
    program = 'VENDOR = "NoSuchVendor"\n' + EGL_PROBE
    done = subprocess.run([sys.executable, "-I", "-c", program], capture_output=True, text=True, timeout=60)
    facts = json.loads(done.stdout)
    assert done.returncode == 3 and facts["ok"] is False and facts["why"]


def test_device_capabilities_dispatch_and_refuse_others(identity, tmp_path):
    backend, _ = _device(identity, tmp_path)
    backend.run_trusted = lambda h, argv, timeout_s, **_: ExecResult(0, '{"ok": true, "vendor": "NVIDIA"}', "", 0)
    backend._job = lambda h: SimpleNamespace(job_name="job")
    backend._log = lambda job, line: None
    probe = backend.call_device_capability("compute.gpu.egl_probe", {"handle": "job-3"})
    assert probe["exit_code"] == 0 and json.loads(probe["stdout"])["vendor"] == "NVIDIA"
    assert json.loads(backend.call_device_capability("compute.gpu.samples", {"handle": "job-3"})["stdout"]) == []
    with pytest.raises(BackendError, match="does not declare"):
        backend.call_device_capability("compute.container.run", {"handle": "job-3"})


def test_host_data_dirs_are_mounted_at_their_host_paths(identity, tmp_path):
    base = tmp_path / "gpfs-home"
    data = base / "source/sources/robocasa365"
    data.mkdir(parents=True)
    (base / "runs").mkdir()
    gpfs = {"rsi_gpfs_prefix": None, "gpfs_host_base": str(base), "gpfs_uri_base": "gpfs://fs1/home",
            "rsi_host_root": base / "runs"}
    backend, transport = _device(identity, tmp_path, host_data_dirs=[str(data)], **gpfs)
    backend._channel_for = lambda _job: SimpleNamespace(run=lambda *a, **k: ExecResult(0, "", "", 0),
                                                        close=lambda: None)
    handle = backend.provision(_req(gpu=1))
    submitted = next(call for call in transport.calls if call[1] == "submit")
    assert "--mount=gpfs://fs1/home/source/sources/robocasa365:" + str(data) in submitted
    assert "host data dirs" in backend.capabilities().notes
    backend.destroy(handle)
    with pytest.raises(ValueError, match="host_data_dirs option"):
        _device(identity, tmp_path, extra_submit_args=["--mount=gpfs://x/y:/z"])
    with pytest.raises(ValueError, match="outside gpfs_host_base"):
        _device(identity, tmp_path, host_data_dirs=[str(tmp_path)], **gpfs)


def test_every_command_carries_the_render_environment(identity, tmp_path, monkeypatch):
    """ssh sessions do not inherit the pod environment, so the device adds it to each command."""
    from multivac_rsi.compute.backends import rjob_rlaunch
    from multivac_rsi.compute.backends.rjob_gpu_render import with_render_env
    backend, _ = _device(identity, tmp_path)
    seen = {}
    monkeypatch.setattr(rjob_rlaunch.RjobRlaunchBackend, "run_trusted",
                        lambda self, h, argv, timeout_s, **k: seen.setdefault("trusted", argv) and ExecResult(0, "", "", 0))
    monkeypatch.setattr(rjob_rlaunch.RjobRlaunchBackend, "exec",
                        lambda self, h, argv, env, timeout_s, **k: seen.setdefault("env", env) and ExecResult(0, "", "", 0))
    backend.run_trusted(Handle("h"), ["python3", "-c", "pass"], 10)
    assert seen["trusted"] == with_render_env(["python3", "-c", "pass"])
    assert seen["trusted"][:2] == ["env", "NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics"]
    backend.exec(Handle("h"), ["true"], {"MUJOCO_GL": "osmesa", "X": "1"}, 10)
    assert seen["env"] == {"X": "1", **RENDER_ENV}
