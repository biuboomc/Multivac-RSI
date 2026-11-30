"""Red-first tests for Batch P2.1 (compute -> runtime + devices canonical public surface)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import MappingProxyType

import pytest

from test_run_config import setup_config

ROOT = Path(__file__).resolve().parents[1]


class _Entry:
    def __init__(self, name: str, value):
        self.name = name
        self.value = value

    def load(self):
        return self.value


def _write_devices_package_task(root: Path, device_name: str = "lab:pkg-accel", *, with_module: bool = True):
    pkg = root / "package"
    if with_module:
        (pkg / "devices.py").write_text(
            "from multivac_rsi.devices import DeviceSpec\n"
            f"SPEC = DeviceSpec(name={device_name!r}, description='Package-local accelerator', category='accelerator')\n",
            encoding="utf-8",
        )
    task_path = pkg / "task.json"
    task_data = json.loads(task_path.read_text(encoding="utf-8"))
    task_data["roles"]["worker"]["devices"] = [device_name]
    task_path.write_text(json.dumps(task_data), encoding="utf-8")
    return pkg


def test_dual_runtime_entry_point_discovery_and_aliases(tmp_path, monkeypatch):
    from multivac_rsi.compute import backends
    from multivac_rsi.compute.backends.local import LocalProcessBackend

    assert backends.CANONICAL_ENTRY_POINT_GROUP == "multivac_rsi.runtimes"
    assert backends.ENTRY_POINT_GROUP == "multivac_rsi.backends"
    assert backends.ENTRY_POINT_GROUPS == ("multivac_rsi.runtimes", "multivac_rsi.backends")
    assert backends.available_runtimes is backends.available
    assert backends.builtin_runtimes is backends.builtin_backends
    assert backends.get_runtime is backends.get_backend
    assert backends.register_runtime is backends.register

    def factory_a(*, root):
        return LocalProcessBackend(root)

    def factory_b(*, root):
        return LocalProcessBackend(root)

    # Discovers both canonical multivac_rsi.runtimes and legacy multivac_rsi.backends,
    # deduplicating identical (name, value) across groups.
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {
            "multivac_rsi.runtimes": [
                _Entry("canon-rt", factory_a),
                _Entry("shared-rt", factory_a),
            ],
            "multivac_rsi.backends": [
                _Entry("legacy-rt", factory_b),
                _Entry("shared-rt", factory_a),
            ],
        },
    )
    avail = backends.available_runtimes()
    assert {"canon-rt", "legacy-rt", "shared-rt"} <= set(avail)
    assert isinstance(backends.get_runtime("canon-rt", root=tmp_path / "c"), LocalProcessBackend)
    assert isinstance(backends.get_runtime("legacy-rt", root=tmp_path / "l"), LocalProcessBackend)
    assert isinstance(backends.get_runtime("shared-rt", root=tmp_path / "s"), LocalProcessBackend)

    # Conflicting (name, value) across runtimes vs backends fails closed.
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {
            "multivac_rsi.runtimes": [_Entry("clash-rt", factory_a)],
            "multivac_rsi.backends": [_Entry("clash-rt", factory_b)],
        },
    )
    with pytest.raises(ValueError, match="clash-rt"):
        backends.available_runtimes()

    # Empty name, builtin shadow, or duplicate within multivac_rsi.runtimes fails closed.
    for bad_entries in (
        [_Entry(" ", factory_a)],
        [_Entry("local", factory_a)],
        [_Entry("dup-rt", factory_a), _Entry("dup-rt", factory_a)],
    ):
        monkeypatch.setattr(
            "multivac_rsi.plugin_reference.metadata.entry_points",
            lambda entries=bad_entries: {"multivac_rsi.runtimes": entries},
        )
        with pytest.raises(ValueError):
            backends.available_runtimes()


def test_dual_deployment_hooks_discovery_and_dedup(monkeypatch):
    from multivac_rsi.compute import deployment_hooks as hooks_mod

    assert hooks_mod.CANONICAL_ENTRY_POINT_GROUP == "multivac_rsi.runtime_deployments"
    assert hooks_mod.ENTRY_POINT_GROUP == "multivac_rsi.backend_deployments"
    assert hooks_mod.ENTRY_POINT_GROUPS == (
        "multivac_rsi.runtime_deployments",
        "multivac_rsi.backend_deployments",
    )

    class _HookA:
        name = "hook-a"
        backend_names = ("rt-a",)
        medium_aliases = MappingProxyType({"ma": "rt-a-v1"})

    class _HookB:
        name = "hook-b"
        backend_names = ("rt-b",)
        medium_aliases = MappingProxyType({"mb": "rt-b-v1"})

    hook_a = _HookA()
    hook_b = _HookB()

    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {
            "multivac_rsi.runtime_deployments": [_Entry("a", hook_a)],
            "multivac_rsi.backend_deployments": [_Entry("a", hook_a), _Entry("b", hook_b)],
        },
    )
    found = hooks_mod.deployment_hooks()
    assert len(found) == 2
    assert hooks_mod.deployment_hook_for("rt-a") is hook_a
    assert hooks_mod.deployment_hook_for("rt-b") is hook_b

    # Conflicting ep_value across canonical vs legacy fails closed.
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {
            "multivac_rsi.runtime_deployments": [_Entry("a", hook_a)],
            "multivac_rsi.backend_deployments": [_Entry("a", hook_b)],
        },
    )
    with pytest.raises(ValueError):
        hooks_mod.deployment_hooks()


def test_scoped_device_specs_lifecycle_and_guardrails():
    from multivac_rsi.compute.devices import (
        KNOWN_DEVICES,
        _REGISTERED_SPECS,
        DeviceSpec,
        get_device_spec,
        known_device_specs,
        register_device_spec,
        scoped_device_specs,
        unregister_device_spec,
        validate_devices,
    )

    spec1 = DeviceSpec(name="lab:one", description="Scoped device 1", category="instrument")
    spec2 = DeviceSpec(name="lab:two", description="Scoped device 2", category="instrument")
    spec1_conflict = DeviceSpec(name="lab:one", description="Different description", category="instrument")
    shadow_kvm = DeviceSpec(name="kvm", description="Shadow", category="virtualization")

    assert "lab:one" not in KNOWN_DEVICES
    with scoped_device_specs([spec1]):
        assert "lab:one" in KNOWN_DEVICES
        assert get_device_spec("lab:one") == spec1
        assert "lab:one" in known_device_specs()
        assert validate_devices(["lab:one"]) == ("lab:one",)
        assert "lab:one" not in _REGISTERED_SPECS

        with scoped_device_specs([spec2]):
            assert "lab:one" in KNOWN_DEVICES
            assert "lab:two" in KNOWN_DEVICES
        assert "lab:two" not in KNOWN_DEVICES
        assert "lab:one" in KNOWN_DEVICES

        # Identical outer spec merges cleanly; conflicting outer spec refuses.
        with scoped_device_specs([spec1]):
            assert get_device_spec("lab:one") == spec1
        with pytest.raises(ValueError):
            with scoped_device_specs([spec1_conflict]):
                pass

    assert "lab:one" not in KNOWN_DEVICES
    assert "lab:one" not in _REGISTERED_SPECS

    # Resets cleanly even on exception.
    with pytest.raises(RuntimeError):
        with scoped_device_specs([spec1]):
            assert "lab:one" in KNOWN_DEVICES
            raise RuntimeError("boom")
    assert "lab:one" not in KNOWN_DEVICES

    # Refuses builtin shadow and duplicates within specs.
    with pytest.raises(ValueError):
        with scoped_device_specs([shadow_kvm]):
            pass
    with pytest.raises(ValueError):
        with scoped_device_specs([spec1, spec1]):
            pass

    # Refuses colliding with global _REGISTERED_SPECS inside lookup.
    register_device_spec(spec1_conflict)
    try:
        with scoped_device_specs([spec1]):
            with pytest.raises(ValueError):
                known_device_specs()
    finally:
        unregister_device_spec("lab:one")


def test_plugins_devices_end_to_end_check_and_run_from_config(tmp_path, monkeypatch):
    from multivac_rsi.compute.backend import Capabilities
    from multivac_rsi.compute.backends.local import LocalProcessBackend
    from multivac_rsi.compute.devices import KNOWN_DEVICES, _REGISTERED_SPECS, DeviceRequirementError
    from multivac_rsi.run_config import RunConfig, run_from_config

    path, raw = setup_config(tmp_path)
    _write_devices_package_task(tmp_path, "lab:pkg-accel")

    # Without plugins.devices, check() rejects unknown device in task_spec.
    raw["runtime"] = raw.pop("compute")
    raw["plugins"] = {"runtime": [], "adapters": []}
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="lab:pkg-accel"):
        RunConfig.load(path).check()

    # With plugins.devices pointing to package:devices.py:SPEC, check() passes cleanly.
    raw["plugins"]["devices"] = ["lab:pkg-accel = package:devices.py:SPEC"]
    path.write_text(json.dumps(raw), encoding="utf-8")
    cfg = RunConfig.load(path)
    assert cfg.device_plugins == ("lab:pkg-accel = package:devices.py:SPEC",)
    cfg.check()
    assert "lab:pkg-accel" not in KNOWN_DEVICES
    assert "lab:pkg-accel" not in _REGISTERED_SPECS

    # run_from_config() refuses when backend does not offer lab:pkg-accel (PolicyGateway).
    monkeypatch.setattr("multivac_rsi.run_config.run_agent_process", lambda host, spec: {"ok": True, "stop": "agent"})
    with pytest.raises(DeviceRequirementError, match="lab:pkg-accel"):
        run_from_config(cfg)
    assert "lab:pkg-accel" not in KNOWN_DEVICES

    # run_from_config() succeeds end-to-end when backend offers lab:pkg-accel.
    class AccelBackend(LocalProcessBackend):
        def capabilities(self):
            from dataclasses import replace
            return replace(super().capabilities(), name="accel-local", devices=frozenset({"lab:pkg-accel"}))

    raw["plugins"]["runtime"] = ["accel-local = multivac_rsi.compute.backends.local:LocalProcessBackend"]
    # Use a fresh run_dir and monkeypatch a runtime factory offering lab:pkg-accel.
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {"multivac_rsi.runtimes": [_Entry("accel-rt", lambda **kw: AccelBackend(**kw))]},
    )
    raw["run_dir"] = str(tmp_path / "run-ok")
    raw["runtime"] = {"backend": "accel-rt", "options": {"root": "{run_dir}/units"}}
    raw["plugins"]["runtime"] = ["accel-rt"]
    path.write_text(json.dumps(raw), encoding="utf-8")
    cfg_ok = RunConfig.load(path)
    report = run_from_config(cfg_ok)
    assert report["ok"] is True
    assert "lab:pkg-accel" not in KNOWN_DEVICES
    assert "lab:pkg-accel" not in _REGISTERED_SPECS


def test_canonical_config_normalization_roundtrip_and_dual_key_refusals(tmp_path):
    from multivac_rsi.agent_profiles import _FORBIDDEN_DEPLOYMENT_KEYS, expand_agent_profile
    from multivac_rsi.child_runs import merge_overlay
    from multivac_rsi.lease_reclaim import _run_backend
    from multivac_rsi.run_config import RunConfig
    from multivac_rsi.run_nodes import config_identity
    from multivac_rsi.task_evaluations.layer import lower_run_preview

    path, raw = setup_config(tmp_path)
    raw["runtime"] = raw.pop("compute")
    raw["plugins"] = {"runtime": [], "adapters": []}
    raw["agent"]["transport"] = "runtime_worker"
    raw["agent"]["worker"] = {
        "image": "example.invalid/agent@sha256:" + "a" * 64,
        "gate": {"listen": "tcp://127.0.0.1:0", "advertise_host": "10.0.0.2"},
    }
    path.write_text(json.dumps(raw), encoding="utf-8")

    cfg = RunConfig.load(path)
    assert cfg.transport == "compute_worker"
    dumped = cfg.to_dict()
    assert "runtime" in dumped and "compute" not in dumped
    assert "runtime" in dumped["plugins"] and "compute" not in dumped["plugins"]
    assert dumped["agent"]["transport"] == "runtime_worker"
    assert config_identity(dumped) == config_identity(RunConfig.load(path).to_dict())

    # Legacy round-trip stays unchanged.
    (tmp_path / "legacy_sub").mkdir()
    legacy_path, legacy_raw = setup_config(tmp_path / "legacy_sub")
    legacy_path.write_text(json.dumps(legacy_raw), encoding="utf-8")
    legacy_dumped = RunConfig.load(legacy_path).to_dict()
    assert "compute" in legacy_dumped and "runtime" not in legacy_dumped
    assert "compute" in legacy_dumped["plugins"] and "devices" not in legacy_dumped["plugins"]
    assert legacy_dumped["agent"]["transport"] == "local_process"

    # Dual keys in single config or plugins fail closed.
    dual_top = {**raw, "compute": raw["runtime"]}
    dual_path = tmp_path / "dual_top.json"
    dual_path.write_text(json.dumps(dual_top), encoding="utf-8")
    with pytest.raises(ValueError, match="runtime.*compute|compute.*runtime"):
        RunConfig.load(dual_path)

    dual_plugins = {**raw, "plugins": {"runtime": [], "compute": [], "adapters": []}}
    dual_plugins_path = tmp_path / "dual_plugins.json"
    dual_plugins_path.write_text(json.dumps(dual_plugins), encoding="utf-8")
    with pytest.raises(ValueError, match="runtime.*compute|compute.*runtime"):
        RunConfig.load(dual_plugins_path)

    # Overlay introducing runtime onto compute base (or vice versa) fails closed.
    with pytest.raises(ValueError):
        RunConfig.load(legacy_path, overlay={"runtime": {"backend": "local", "options": {"root": "{run_dir}/u"}}})
    with pytest.raises(ValueError):
        RunConfig.load(path, overlay={"compute": {"backend": "local", "options": {"root": "{run_dir}/u"}}})
    with pytest.raises(ValueError):
        merge_overlay({"compute": {"backend": "local"}}, {"runtime": {"backend": "docker"}})
    with pytest.raises(ValueError):
        merge_overlay({"plugins": {"compute": []}}, {"plugins": {"runtime": []}})
    with pytest.raises(ValueError):
        lower_run_preview(legacy_raw, {"runtime": {"backend": "local"}})

    # agent_profiles accepts runtime_worker and forbids runtime/compute keys.
    assert "runtime" in _FORBIDDEN_DEPLOYMENT_KEYS and "compute" in _FORBIDDEN_DEPLOYMENT_KEYS
    expanded = expand_agent_profile({"profile": "dsh", "transport": "runtime_worker"})
    assert expanded["transport"] == "runtime_worker"
    assert "worker" in expanded

    # lease_reclaim._run_backend accepts runtime or compute and rejects both.
    run_rt = tmp_path / "reclaim_rt"
    (run_rt / "control").mkdir(parents=True)
    (run_rt / "control" / "run_config.json").write_text(
        json.dumps({"runtime": {"backend": "local", "options": {"root": str(tmp_path / "u")}}}),
        encoding="utf-8",
    )
    assert _run_backend(run_rt).capabilities().name == "local-process"

    run_both = tmp_path / "reclaim_both"
    (run_both / "control").mkdir(parents=True)
    (run_both / "control" / "run_config.json").write_text(
        json.dumps({"runtime": {"backend": "local"}, "compute": {"backend": "local"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        _run_backend(run_both)


def test_launch_example_patched_caps_handles_runtime_and_refuses_dual():
    spec = importlib.util.spec_from_file_location("launch_example_p2", ROOT / "scripts/launch_example.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rows = mod._patched_caps({
        "task_setup": {
            "options": {
                "evaluation": {
                    "options": {
                        "base_patch": [{"runtime": {"options": {"placeholder_max_s": 1200}}}],
                    }
                }
            }
        }
    })
    assert len(rows) == 1
    assert rows[0]["placeholder_max_s"] == 1200

    with pytest.raises(ValueError):
        mod._patched_caps({
            "task_setup": {
                "options": {
                    "evaluation": {
                        "options": {
                            "base_patch": [{
                                "runtime": {"options": {"placeholder_max_s": 1200}},
                                "compute": {"options": {"placeholder_max_s": 1200}},
                            }],
                        }
                    }
                }
            }
        })


def test_canonical_public_facades():
    from multivac_rsi import devices as devices_facade
    from multivac_rsi import runtime as runtime_facade
    from multivac_rsi.compute import (
        Capabilities,
        ComputeBackend,
        ComputeClient,
        Policy,
        PolicyGateway,
        ResolvedLease,
    )
    from multivac_rsi.compute.backend import DirectSshBackend, NetworkMode
    from multivac_rsi.compute.backends import (
        DockerSiblingBackend,
        LocalProcessBackend,
        available_runtimes,
        builtin_runtimes,
        get_runtime,
        register_runtime,
    )
    from multivac_rsi.compute.deployment_hooks import (
        BackendDeploymentHook,
        deployment_hook_for,
        deployment_hooks,
    )
    from multivac_rsi.compute.devices import (
        BUILTIN_DEVICE_SPECS,
        KNOWN_DEVICES,
        DeviceRequirementError,
        DeviceSpec,
        detect_host_devices,
        get_device_spec,
        known_device_specs,
        kvm_available,
        register_device_spec,
        require_devices,
        scoped_device_specs,
        unregister_device_spec,
        validate_devices,
    )
    from multivac_rsi.compute.lease import ExecResult, LeaseId, LeaseSpec, LeaseState, Requester, Role
    from multivac_rsi.compute.resolver import ComputeBackendResolver

    assert runtime_facade.RuntimeBackend is ComputeBackend
    assert runtime_facade.DirectSshBackend is DirectSshBackend
    assert runtime_facade.Capabilities is Capabilities
    assert runtime_facade.Policy is Policy
    assert runtime_facade.ResolvedLease is ResolvedLease
    assert runtime_facade.NetworkMode is NetworkMode
    assert runtime_facade.LeaseSpec is LeaseSpec
    assert runtime_facade.LeaseId is LeaseId
    assert runtime_facade.LeaseState is LeaseState
    assert runtime_facade.Requester is Requester
    assert runtime_facade.Role is Role
    assert runtime_facade.ExecResult is ExecResult
    assert runtime_facade.RuntimeClient is ComputeClient
    assert runtime_facade.RuntimeGateway is PolicyGateway
    assert runtime_facade.RuntimeBackendResolver is ComputeBackendResolver
    assert runtime_facade.LocalProcessBackend is LocalProcessBackend
    assert runtime_facade.DockerSiblingBackend is DockerSiblingBackend
    assert runtime_facade.ENTRY_POINT_GROUP == "multivac_rsi.runtimes"
    assert runtime_facade.LEGACY_ENTRY_POINT_GROUP == "multivac_rsi.backends"
    assert runtime_facade.DEPLOYMENT_ENTRY_POINT_GROUP == "multivac_rsi.runtime_deployments"
    assert runtime_facade.LEGACY_DEPLOYMENT_ENTRY_POINT_GROUP == "multivac_rsi.backend_deployments"
    assert runtime_facade.available_runtimes is available_runtimes
    assert runtime_facade.builtin_runtimes is builtin_runtimes
    assert runtime_facade.get_runtime is get_runtime
    assert runtime_facade.register_runtime is register_runtime
    assert runtime_facade.BackendDeploymentHook is BackendDeploymentHook
    assert runtime_facade.deployment_hooks is deployment_hooks
    assert runtime_facade.deployment_hook_for is deployment_hook_for

    assert devices_facade.ENTRY_POINT_GROUP == "multivac_rsi.devices"
    assert devices_facade.DeviceSpec is DeviceSpec
    assert devices_facade.BUILTIN_DEVICE_SPECS is BUILTIN_DEVICE_SPECS
    assert devices_facade.KNOWN_DEVICES is KNOWN_DEVICES
    assert devices_facade.DeviceRequirementError is DeviceRequirementError
    assert devices_facade.register_device_spec is register_device_spec
    assert devices_facade.unregister_device_spec is unregister_device_spec
    assert devices_facade.scoped_device_specs is scoped_device_specs
    assert devices_facade.known_device_specs is known_device_specs
    assert devices_facade.get_device_spec is get_device_spec
    assert devices_facade.validate_devices is validate_devices
    assert devices_facade.require_devices is require_devices
    assert devices_facade.detect_host_devices is detect_host_devices
    assert devices_facade.kvm_available is kvm_available


def test_plugins_runtime_bare_names_resolve_across_both_groups(tmp_path, monkeypatch):
    from multivac_rsi.compute.backends.local import LocalProcessBackend
    from multivac_rsi.run_config import RunConfig, _resolve_runtime_entries

    def f1(*, root):
        return LocalProcessBackend(root)

    def f2(*, root):
        return LocalProcessBackend(root)

    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {
            "multivac_rsi.runtimes": [_Entry("canon-ep", f1), _Entry("both-same", f1)],
            "multivac_rsi.backends": [_Entry("legacy-ep", f2), _Entry("both-same", f1)],
        },
    )
    entries = _resolve_runtime_entries(("canon-ep", "legacy-ep", "both-same"))
    assert [e.name for e in entries] == ["canon-ep", "legacy-ep", "both-same"]

    path, raw = setup_config(tmp_path)
    raw.pop("compute", None)
    raw["runtime"] = {"backend": "canon-ep", "options": {"root": "{run_dir}/u"}}
    raw["plugins"] = {"runtime": ["canon-ep", "legacy-ep"], "adapters": []}
    path.write_text(json.dumps(raw), encoding="utf-8")
    RunConfig.load(path).check()

    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {
            "multivac_rsi.runtimes": [_Entry("clash-ep", f1)],
            "multivac_rsi.backends": [_Entry("clash-ep", f2)],
        },
    )
    with pytest.raises(ValueError, match="clash-ep"):
        _resolve_runtime_entries(("clash-ep",))


def test_check_layer_lower_runs_accepts_runtime_and_runtime_worker(tmp_path):
    from multivac_rsi.run_config import _check_layer_lower_runs

    lower_path = tmp_path / "lower.json"
    _, lower_raw = setup_config(tmp_path)
    lower_raw["runtime"] = lower_raw.pop("compute")
    lower_raw["plugins"] = {"runtime": [], "adapters": []}
    lower_raw["agent"]["transport"] = "runtime_worker"
    lower_raw["agent"]["worker"] = {
        "image": "example.invalid/agent@sha256:" + "a" * 64,
        "gate": {"listen": "tcp://127.0.0.1:0", "advertise_host": "10.0.0.2"},
    }
    lower_path.write_text(json.dumps(lower_raw), encoding="utf-8")

    # Passes cleanly with runtime + runtime_worker on local backend.
    _check_layer_lower_runs({
        "evaluation": {
            "plugin": "layer",
            "options": {"base_config": str(lower_path), "base_patch": []},
        }
    })

    # Fails closed when base_patch introduces compute onto a runtime base_config.
    with pytest.raises(ValueError):
        _check_layer_lower_runs({
            "evaluation": {
                "plugin": "layer",
                "options": {
                    "base_config": str(lower_path),
                    "base_patch": [{"compute": {"backend": "local", "options": {}}}],
                },
            }
        })
