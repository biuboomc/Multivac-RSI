"""A device a task needs is declared, matched, and refused before anything runs.

OSWorld used to find out it had no KVM at runtime (``osworld_kvm_required``),
after the run, its proxy and its first VM attempt already existed. A device is
now a compute capability: backends declare it, roles require it, and the
gateway refuses a mismatch when it is built.
"""
from dataclasses import replace

import pytest

from conftest import make_task
from multivac_rsi.compute.backend import Capabilities, NetworkMode, Policy, ResolvedLease
from multivac_rsi.compute.backends.docker import build_run_argv
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.devices import (DeviceRequirementError, detect_host_devices, require_devices,
                                     validate_devices)
from multivac_rsi.compute.lease import LeaseSpec, Requester, Role
from multivac_rsi.host import Host
from multivac_rsi.plugin_reference import resolve
from multivac_rsi.spec import RolePolicySpec, TaskSpec


def test_device_names_are_a_closed_vocabulary():
    assert validate_devices(["kvm", "container"]) == ("container", "kvm")
    with pytest.raises(ValueError, match="unknown device gpu-passthrough"):
        validate_devices(["gpu-passthrough"])
    with pytest.raises(ValueError, match="not one string"):
        validate_devices("kvm")
    with pytest.raises(ValueError, match="unknown device"):
        RolePolicySpec(devices=("kmv",))


def test_a_lease_needing_a_device_its_backend_lacks_is_unsupported():
    lease = ResolvedLease("lease-000000000001", LeaseSpec(Role.WORKER, "img", 60),
                          Policy(network=NetworkMode.OPEN, devices=("kvm",)), Requester.HOST, "t", "r")
    plain = Capabilities(name="plain")
    assert plain.unsupported(lease) == ["needs device kvm, backend offers none"]
    assert Capabilities(name="kvm", devices=frozenset({"kvm"})).unsupported(lease) == []


def test_role_devices_round_trip_and_leave_old_specs_unchanged():
    task = make_task(strict=False)
    before = task.to_dict()
    assert all("devices" not in role for role in before["roles"].values())
    roles = dict(task.roles)
    roles[Role.WORKER] = replace(roles[Role.WORKER], devices=("kvm",))
    with_kvm = replace(task, roles=roles)
    assert with_kvm.to_dict()["roles"]["worker"]["devices"] == ["kvm"]
    assert TaskSpec.from_dict(with_kvm.to_dict()).roles[Role.WORKER].devices == ("kvm",)


def test_the_gateway_refuses_a_role_whose_device_the_backend_does_not_offer(tmp_path, monkeypatch):
    monkeypatch.setattr("multivac_rsi.compute.backends.local.detect_host_devices", lambda: frozenset())
    task = make_task(strict=False, train_gpu=0)
    roles = dict(task.roles)
    roles[Role.WORKER] = replace(roles[Role.WORKER], devices=("kvm",))
    with pytest.raises(DeviceRequirementError, match="local-process.*role worker.*device kvm"):
        Host.create(replace(task, roles=roles), LocalProcessBackend(tmp_path / "units"), tmp_path / "run")


def test_the_gateway_admits_the_role_when_the_backend_declares_the_device(tmp_path, monkeypatch):
    monkeypatch.setattr("multivac_rsi.compute.backends.local.detect_host_devices", lambda: frozenset({"kvm"}))
    task = make_task(strict=False, train_gpu=0)
    roles = dict(task.roles)
    roles[Role.WORKER] = replace(roles[Role.WORKER], devices=("kvm",))
    host = Host.create(replace(task, roles=roles), LocalProcessBackend(tmp_path / "units"), tmp_path / "run")
    try:
        assert host.gateway._caps.devices == frozenset({"kvm"})
    finally:
        host.close()


def test_host_detection_requires_a_usable_character_device(tmp_path):
    assert detect_host_devices(kvm_path=str(tmp_path / "missing")) == frozenset()
    regular = tmp_path / "kvm"
    regular.write_text("")
    assert detect_host_devices(kvm_path=str(regular)) == frozenset()


def test_require_devices_names_what_is_missing_and_where():
    require_devices((), (), where="anywhere")
    with pytest.raises(DeviceRequirementError, match="control host does not offer device kvm"):
        require_devices(("kvm",), (), where="control host")


def test_docker_passes_kvm_only_as_a_named_device():
    argv = build_run_argv(sleep_s=60, docker_bin=["docker"], name="n", image="i", mem_gb=1, cpu=1.0,
                          network=NetworkMode.OPEN, env={}, devices=("kvm",))
    assert argv[argv.index("--device") + 1] == "/dev/kvm"
    assert "--device" not in build_run_argv(sleep_s=60, docker_bin=["docker"], name="n", image="i", mem_gb=1, cpu=1.0,
                                            network=NetworkMode.OPEN, env={})


def _osworld():
    entry, = resolve("multivac_rsi.task_evaluations", ("osworld=package:adapters:OsWorldHarnessEvaluation",),
                     package_root=__import__("pathlib").Path(__file__).resolve().parents[1]
                     / "examples/task_packages/osworld_harness")
    return entry.load()


def _driver():
    return {"kind": "openai_compatible", "base_url": "http://gateway.test:3888/v1", "model": "m",
            "api_key_env": "RSI_TEST_KEY", "timeout_s": 60, "api_protocol": "chat_completions",
            "output_limit_parameter": "max_tokens"}


def _transport():
    # A cap that admits what the evaluated model is asked for (OSWorld's default
    # model_max_tokens, 4096). The old 64 was a configuration in which every
    # model request is refused before it leaves, which the plugin now refuses
    # at construction (check_step_allowance) -- before the device check this
    # file is about.
    return {"kind": "budgeted_proxy", "bounds_plugin": "declared-api-limits", "options": {"max_output_tokens": 4096},
            "listen_host": "0.0.0.0", "advertise_host": "127.0.0.1", "port": 0}


def test_osworld_requires_kvm_of_its_container_device_not_of_the_control_host(monkeypatch, tmp_path):
    """The control host's own /dev/kvm no longer matters: the VM runs in a unit of the evaluator's device."""
    from multivac_rsi.compute.resolver import ComputeBackendResolver

    monkeypatch.setattr("multivac_rsi.compute.devices.kvm_available", lambda path="/dev/kvm": False)
    factory = _osworld()

    def device(devices):
        class Device:
            def __init__(self, **options):
                pass

            def capabilities(self):
                return Capabilities(name="unit-device", devices=frozenset(devices))
        return ComputeBackendResolver({"unit-device": Device})

    options = {"vm_image": "vm@sha256:" + "1" * 64, "env_image": "env@sha256:" + "2" * 64,
               "path_to_vm": str(tmp_path / "Ubuntu.qcow2"),
               "container_compute": {"backend": "unit-device", "options": {}},
               "container_unit": {"image": "unit@sha256:" + "3" * 64}}
    plugin = factory(source="osworld", split="domains_n3_v1", driver=_driver(),
                     driver_transport=_transport(), **options)
    plugin.configure_compute(device(("container",)))
    with pytest.raises(DeviceRequirementError, match="unit-device.*does not offer device kvm"):
        plugin.prepare(object())
    plugin.configure_compute(device(("container", "kvm")))
    with pytest.raises(AttributeError):
        plugin.prepare(object())  # past the device check: the context is what is missing now
