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


class _DeviceEntry:
    def __init__(self, name: str, value):
        self.name = name
        self.value = value

    def load(self):
        return self.value


def test_device_spec_validation_admits_namespaced_and_rejects_unsafe():
    from multivac_rsi.compute.devices import DeviceSpec

    for valid_name in ("lab:spectrometer", "robot:franka-arm", "accel.npu", "site/gpu_0"):
        spec = DeviceSpec(name=valid_name, description="valid device")
        assert spec.name == valid_name
        assert spec.category == "generic"

    for bad_name in ("", "   ", "KVM", "Lab:Spec", "kvm;rm -rf /", "a..b", "/dev/kvm", "a" * 65):
        with pytest.raises(ValueError):
            DeviceSpec(name=bad_name, description="bad")

    for bad_desc in ("", "   "):
        with pytest.raises(ValueError):
            DeviceSpec(name="lab:spec", description=bad_desc)

    for bad_cat in ("", "   "):
        with pytest.raises(ValueError):
            DeviceSpec(name="lab:spec", description="ok", category=bad_cat)

    for bad_node in (
        "/etc/passwd",
        "/dev/",
        "/dev/../etc/passwd",
        "dev/kvm",
        "/dev/kvm 1",
        "/dev/kvm\n",
        "/dev/kvm\t",
        "/dev/kvm\x00",
    ):
        with pytest.raises(ValueError):
            DeviceSpec(name="lab:spec", description="ok", host_device_node=bad_node)

    ok_node = DeviceSpec(name="lab:usb", description="usb sensor", host_device_node="/dev/ttyUSB0")
    assert ok_node.host_device_node == "/dev/ttyUSB0"

    with pytest.raises(TypeError):
        DeviceSpec(name="lab:spec", description="ok", detector="not_callable")


def test_register_and_unregister_device_spec_and_builtin_protection():
    from multivac_rsi.compute.devices import (
        BUILTIN_DEVICE_SPECS,
        KNOWN_DEVICES,
        DeviceSpec,
        get_device_spec,
        known_device_specs,
        register_device_spec,
        unregister_device_spec,
    )

    assert set(BUILTIN_DEVICE_SPECS) == {"kvm", "container", "egl"}
    with pytest.raises(TypeError):
        register_device_spec("not-a-spec")
    with pytest.raises(ValueError):
        register_device_spec(DeviceSpec(name="kvm", description="override"), replace=True)
    with pytest.raises(ValueError):
        unregister_device_spec("kvm")
    with pytest.raises(KeyError):
        unregister_device_spec("lab:missing")

    spec = DeviceSpec(name="lab:spectrometer", description="UV-Vis spectrometer", category="instrument")
    register_device_spec(spec)
    try:
        assert get_device_spec("lab:spectrometer") == spec
        assert "lab:spectrometer" in known_device_specs()
        assert KNOWN_DEVICES["lab:spectrometer"] == "UV-Vis spectrometer"
        assert validate_devices(["lab:spectrometer", "kvm"]) == ("kvm", "lab:spectrometer")

        with pytest.raises(ValueError):
            register_device_spec(spec)
        updated = DeviceSpec(name="lab:spectrometer", description="Updated spectrometer", category="instrument")
        register_device_spec(updated, replace=True)
        assert KNOWN_DEVICES["lab:spectrometer"] == "Updated spectrometer"
    finally:
        unregister_device_spec("lab:spectrometer")

    assert "lab:spectrometer" not in KNOWN_DEVICES
    with pytest.raises(KeyError):
        get_device_spec("lab:spectrometer")


def test_known_devices_is_live_readonly_mapping_view():
    from collections.abc import Mapping

    from multivac_rsi.compute.devices import KNOWN_DEVICES, DeviceSpec, register_device_spec, unregister_device_spec

    assert isinstance(KNOWN_DEVICES, Mapping)
    assert not isinstance(KNOWN_DEVICES, dict)
    base_len = len(KNOWN_DEVICES)
    with pytest.raises(TypeError):
        KNOWN_DEVICES["lab:new"] = "nope"

    spec = DeviceSpec(name="accel.npu", description="NPU accelerator", category="accelerator")
    register_device_spec(spec)
    try:
        assert len(KNOWN_DEVICES) == base_len + 1
        assert "accel.npu" in KNOWN_DEVICES
        assert "accel.npu" in list(KNOWN_DEVICES)
        assert "accel.npu" in repr(KNOWN_DEVICES)
        assert KNOWN_DEVICES == {**{k: KNOWN_DEVICES[k] for k in ("kvm", "container", "egl")}, "accel.npu": "NPU accelerator"}
    finally:
        unregister_device_spec("accel.npu")
    assert len(KNOWN_DEVICES) == base_len


def test_device_entry_point_discovery_and_fail_closed_validation(monkeypatch):
    from multivac_rsi.compute.devices import (
        ENTRY_POINT_GROUP,
        KNOWN_DEVICES,
        DeviceSpec,
        get_device_spec,
        known_device_specs,
        register_device_spec,
        unregister_device_spec,
    )

    assert ENTRY_POINT_GROUP == "multivac_rsi.devices"
    robot_spec = DeviceSpec(name="robot:franka-arm", description="Franka Emika Panda arm", category="robotics")
    lab_spec = DeviceSpec(name="lab:spectrometer", description="Remote spectrometer", category="instrument")

    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {
            "multivac_rsi.devices": [
                _DeviceEntry("robot:franka-arm", robot_spec),
                _DeviceEntry("lab:spectrometer", lambda: lab_spec),
            ]
        },
    )
    specs = known_device_specs()
    assert specs["robot:franka-arm"] == robot_spec
    assert get_device_spec("lab:spectrometer") == lab_spec
    assert KNOWN_DEVICES["robot:franka-arm"] == "Franka Emika Panda arm"

    # Empty name fails closed.
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {"multivac_rsi.devices": [_DeviceEntry("  ", robot_spec)]},
    )
    with pytest.raises(ValueError):
        known_device_specs()

    # Builtin shadow fails closed.
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {"multivac_rsi.devices": [_DeviceEntry("kvm", DeviceSpec(name="kvm", description="fake"))]},
    )
    with pytest.raises(ValueError):
        known_device_specs()

    # Duplicate EP name fails closed.
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {"multivac_rsi.devices": [_DeviceEntry("robot:franka-arm", robot_spec), _DeviceEntry("robot:franka-arm", robot_spec)]},
    )
    with pytest.raises(ValueError):
        known_device_specs()

    # Name mismatch fails closed.
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {"multivac_rsi.devices": [_DeviceEntry("robot:other", robot_spec)]},
    )
    with pytest.raises(ValueError):
        known_device_specs()

    # Bad type from EP or factory fails closed.
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {"multivac_rsi.devices": [_DeviceEntry("robot:franka-arm", "wrong")]},
    )
    with pytest.raises(TypeError):
        known_device_specs()
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {"multivac_rsi.devices": [_DeviceEntry("robot:franka-arm", lambda: "wrong")]},
    )
    with pytest.raises(TypeError):
        known_device_specs()

    # Collision with programmatic registration fails closed.
    register_device_spec(robot_spec)
    try:
        monkeypatch.setattr(
            "multivac_rsi.plugin_reference.metadata.entry_points",
            lambda: {"multivac_rsi.devices": [_DeviceEntry("robot:franka-arm", robot_spec)]},
        )
        with pytest.raises(ValueError):
            known_device_specs()
    finally:
        unregister_device_spec("robot:franka-arm")


def test_end_to_end_gateway_admission_and_refusal_for_extensible_devices(tmp_path, monkeypatch):
    from multivac_rsi.compute.devices import DeviceSpec

    lab_spec = DeviceSpec(name="lab:spectrometer", description="Remote spectrometer", category="instrument")
    robot_spec = DeviceSpec(name="robot:franka-arm", description="Franka arm", category="robotics")
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {
            "multivac_rsi.devices": [
                _DeviceEntry("lab:spectrometer", lab_spec),
                _DeviceEntry("robot:franka-arm", robot_spec),
            ]
        },
    )

    spec_policy = RolePolicySpec(devices=("lab:spectrometer",))
    assert spec_policy.devices == ("lab:spectrometer",)
    lease = ResolvedLease(
        "lease-000000000002",
        LeaseSpec(Role.WORKER, "img", 60),
        Policy(network=NetworkMode.OPEN, devices=("robot:franka-arm",)),
        Requester.HOST,
        "t",
        "r",
    )
    assert Capabilities(name="plain").unsupported(lease) == ["needs device robot:franka-arm, backend offers none"]
    assert Capabilities(name="arm-host", devices=frozenset({"robot:franka-arm"})).unsupported(lease) == []

    # LocalProcessBackend never claims remote physical devices -> Host.create refuses.
    task = make_task(strict=False, train_gpu=0)
    roles = dict(task.roles)
    roles[Role.WORKER] = replace(roles[Role.WORKER], devices=("lab:spectrometer",))
    with pytest.raises(DeviceRequirementError, match="local-process.*role worker.*device lab:spectrometer"):
        Host.create(replace(task, roles=roles), LocalProcessBackend(tmp_path / "units"), tmp_path / "run-refuse")

    # A backend declaring lab:spectrometer is admitted by the gateway.
    class LabBackend(LocalProcessBackend):
        def capabilities(self):
            return replace(super().capabilities(), name="lab-backend", devices=frozenset({"lab:spectrometer"}))

    host = Host.create(replace(task, roles=roles), LabBackend(tmp_path / "lab-units"), tmp_path / "run-admit")
    try:
        assert host.gateway._caps.devices == frozenset({"lab:spectrometer"})
    finally:
        host.close()


def test_detect_host_devices_fail_closed_for_remote_and_honors_custom_detector(tmp_path, monkeypatch):
    from multivac_rsi.compute.devices import DeviceSpec

    regular = tmp_path / "fake_dev"
    regular.write_text("")
    remote_spec = DeviceSpec(name="lab:spectrometer", description="Remote spectrometer")
    node_spec = DeviceSpec(name="lab:missing-node", description="Missing node", host_device_node="/dev/does_not_exist_xyz")
    detected_true = DeviceSpec(name="accel.npu", description="NPU", detector=lambda: True)
    detected_false = DeviceSpec(name="robot:franka-arm", description="Arm", detector=lambda: False)

    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {
            "multivac_rsi.devices": [
                _DeviceEntry("lab:spectrometer", remote_spec),
                _DeviceEntry("lab:missing-node", node_spec),
                _DeviceEntry("accel.npu", detected_true),
                _DeviceEntry("robot:franka-arm", detected_false),
            ]
        },
    )
    monkeypatch.setattr("multivac_rsi.compute.devices.kvm_available", lambda path="/dev/kvm": False)
    found = detect_host_devices(kvm_path=str(regular))
    assert found == frozenset({"accel.npu"})
    assert "lab:spectrometer" not in found
    assert "lab:missing-node" not in found
    assert "robot:franka-arm" not in found


def test_detect_host_devices_raising_detector_fails_closed_for_local_backend(tmp_path, monkeypatch):
    from multivac_rsi.compute.devices import DeviceSpec

    def boom():
        raise RuntimeError("hardware probe crashed")

    broken = DeviceSpec(name="accel.broken", description="Broken probe", detector=boom)
    working = DeviceSpec(name="accel.ok", description="Working probe", detector=lambda: True)
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {
            "multivac_rsi.devices": [
                _DeviceEntry("accel.broken", broken),
                _DeviceEntry("accel.ok", working),
            ]
        },
    )
    monkeypatch.setattr("multivac_rsi.compute.devices.kvm_available", lambda path="/dev/kvm": False)

    found = detect_host_devices(kvm_path=str(tmp_path / "missing"))
    assert found == frozenset({"accel.ok"})

    caps = LocalProcessBackend(tmp_path / "units").capabilities()
    assert "accel.broken" not in caps.devices
    assert "accel.ok" in caps.devices


def test_detect_host_devices_requires_both_node_and_detector_when_both_are_set(tmp_path, monkeypatch):
    from multivac_rsi.compute.devices import DeviceSpec

    node_ok = False
    detector_ok = True
    detector_raises = False

    def probe():
        if detector_raises:
            raise OSError("probe error")
        return detector_ok

    dual = DeviceSpec(
        name="accel.dual",
        description="Dual device",
        host_device_node="/dev/dual0",
        detector=probe,
    )
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {"multivac_rsi.devices": [_DeviceEntry("accel.dual", dual)]},
    )
    monkeypatch.setattr("multivac_rsi.compute.devices.kvm_available", lambda path="/dev/kvm": False)
    monkeypatch.setattr(
        "multivac_rsi.compute.devices._host_device_node_available",
        lambda path: node_ok and path == "/dev/dual0",
    )

    # Node missing, detector True -> False
    assert "accel.dual" not in detect_host_devices(kvm_path=str(tmp_path / "missing"))

    # Node True, detector False -> False
    node_ok = True
    detector_ok = False
    assert "accel.dual" not in detect_host_devices(kvm_path=str(tmp_path / "missing"))

    # Node True, detector raises -> False
    detector_raises = True
    assert "accel.dual" not in detect_host_devices(kvm_path=str(tmp_path / "missing"))

    # Both node and detector True -> True
    detector_raises = False
    detector_ok = True
    assert "accel.dual" in detect_host_devices(kvm_path=str(tmp_path / "missing"))


def test_host_device_node_available_checks_chr_blk_and_rw_access(tmp_path, monkeypatch):
    import os
    import stat

    from multivac_rsi.compute.devices import _host_device_node_available

    regular = tmp_path / "regular"
    regular.write_text("")
    assert _host_device_node_available(str(regular)) is False
    assert _host_device_node_available(str(tmp_path / "missing")) is False
    assert _host_device_node_available("/dev/kvm\x00bad") is False

    class _Stat:
        def __init__(self, st_mode: int):
            self.st_mode = st_mode

    monkeypatch.setattr(os, "stat", lambda p: _Stat(stat.S_IFCHR | 0o600))
    monkeypatch.setattr(os, "access", lambda p, m: True)
    assert _host_device_node_available("/dev/fakechr") is True

    monkeypatch.setattr(os, "stat", lambda p: _Stat(stat.S_IFBLK | 0o600))
    assert _host_device_node_available("/dev/fakeblk") is True

    monkeypatch.setattr(os, "access", lambda p, m: False)
    assert _host_device_node_available("/dev/fakeblk") is False


def test_require_devices_works_for_registered_and_entry_point_devices(monkeypatch):
    from multivac_rsi.compute.devices import DeviceSpec, register_device_spec, unregister_device_spec

    reg_spec = DeviceSpec(name="robot:franka-arm", description="Franka arm", category="robotics")
    ep_spec = DeviceSpec(name="lab:spectrometer", description="Remote spectrometer", category="instrument")
    register_device_spec(reg_spec)
    try:
        monkeypatch.setattr(
            "multivac_rsi.plugin_reference.metadata.entry_points",
            lambda: {"multivac_rsi.devices": [_DeviceEntry("lab:spectrometer", ep_spec)]},
        )
        require_devices(("robot:franka-arm", "lab:spectrometer"), ("lab:spectrometer", "robot:franka-arm"), where="unit")
        with pytest.raises(DeviceRequirementError, match="lab host does not offer device lab:spectrometer.*Remote spectrometer"):
            require_devices(("lab:spectrometer",), ("robot:franka-arm",), where="lab host")
        with pytest.raises(DeviceRequirementError, match="arm host does not offer device robot:franka-arm.*Franka arm"):
            require_devices(("robot:franka-arm",), (), where="arm host")
    finally:
        unregister_device_spec("robot:franka-arm")


def test_known_devices_dict_and_items_avoid_quadratic_ep_loads(monkeypatch):
    from multivac_rsi.compute.devices import KNOWN_DEVICES, DeviceSpec

    loads: list[str] = []

    class _TrackingEntry:
        def __init__(self, name: str):
            self.name = name

        def load(self):
            loads.append(self.name)
            return DeviceSpec(name=self.name, description=f"desc {self.name}")

    ep_names = ["dev:a", "dev:b", "dev:c", "dev:d"]
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {"multivac_rsi.devices": [_TrackingEntry(name) for name in ep_names]},
    )

    # .items() / .values() / .keys() load each EP exactly once.
    items = dict(KNOWN_DEVICES.items())
    assert all(items[name] == f"desc {name}" for name in ep_names)
    assert loads == ep_names

    loads.clear()
    _ = list(KNOWN_DEVICES.values())
    assert loads == ep_names

    # dict(KNOWN_DEVICES) calls keys() (1x per EP) + __getitem__ (1x per EP key) -> O(N), not O(N^2).
    loads.clear()
    as_dict = dict(KNOWN_DEVICES)
    assert as_dict == items
    assert len(loads) == 2 * len(ep_names)
