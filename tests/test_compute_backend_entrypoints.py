"""Tests for multivac_rsi.backends entry-point auto-discovery and builtin separation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from multivac_rsi.compute.backend import Capabilities
from multivac_rsi.compute.backends import (
    _REGISTRY,
    ENTRY_POINT_GROUP,
    available,
    builtin_backends,
    get_backend,
    register,
)
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.resolver import ComputeBackendResolver
from multivac_rsi.run_config import RunConfig, run_from_config
from multivac_rsi.task_setup import DefaultTaskSetup
from test_run_config import setup_config


class _Entry:
    def __init__(self, name: str, value, *, loads: list[str] | None = None, error: BaseException | None = None):
        self.name = name
        self.value = value
        self._loads = loads
        self._error = error

    def load(self):
        if self._loads is not None:
            self._loads.append(self.name)
        if self._error is not None:
            raise self._error
        return self.value


def test_builtin_backends_are_immutable_and_exact():
    assert ENTRY_POINT_GROUP == "multivac_rsi.backends"
    builtins = builtin_backends()
    assert isinstance(builtins, frozenset)
    assert builtins == frozenset({"local", "docker", "rjob", "mock-rjob", "mock-sandbox"})


def test_entry_point_discovery_is_dynamic_and_metadata_only(tmp_path, monkeypatch):
    loads: list[str] = []

    def factory(*, root):
        return LocalProcessBackend(root)

    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {"multivac_rsi.backends": [_Entry("ep-one", factory, loads=loads)]},
    )
    assert "ep-one" in available()
    assert loads == []

    # Monkeypatching entry_points again must be observed live with no stale cache.
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {
            "multivac_rsi.backends": [
                _Entry("ep-two", factory, loads=loads),
                _Entry("unused-ep", lambda: pytest.fail("unused EP must not be loaded"), loads=loads),
            ]
        },
    )
    names = available()
    assert "ep-one" not in names
    assert "ep-two" in names
    assert "unused-ep" in names
    assert loads == []

    # Getting a built-in backend does not load unrelated EPs.
    local_backend = get_backend("local", root=tmp_path / "local")
    assert isinstance(local_backend, LocalProcessBackend)
    assert loads == []

    # Getting the EP backend loads only that EP and forwards kwargs.
    ep_backend = get_backend("ep-two", root=tmp_path / "ep-two")
    assert isinstance(ep_backend, LocalProcessBackend)
    assert ep_backend.root == tmp_path / "ep-two"
    assert loads == ["ep-two"]


def test_resolver_and_run_config_use_discovered_ep_without_plugins_compute(tmp_path, monkeypatch):
    path, raw = setup_config(tmp_path)
    # Deliberately omit plugins.compute!
    raw.pop("plugins", None)
    raw["compute"] = {"backend": "user-cluster", "options": {"root": "{run_dir}/driver-units"}}
    raw["task_setup"] = {
        "plugin": "user-task",
        "options": {"evaluator_compute": {"backend": "user-cluster", "options": {"root": "{run_dir}/eval-units"}}},
    }
    path.write_text(json.dumps(raw))

    roots: list[str] = []
    loads: list[str] = []

    def factory(*, root):
        roots.append(root)
        return LocalProcessBackend(root)

    class Setup(DefaultTaskSetup):
        def __init__(self, *, evaluator_compute):
            self.spec = evaluator_compute

        def configure_compute(self, resolver):
            self.resolver = resolver

        def prepare_package(self, package):
            self.eval_backend = self.resolver.create(self.spec)
            return package

    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {
            "multivac_rsi.backends": [
                _Entry("user-cluster", factory, loads=loads),
                _Entry("unused-cluster", lambda: pytest.fail("unused EP loaded"), loads=loads),
            ],
            "multivac_rsi.task_setups": [_Entry("user-task", Setup, loads=loads)],
        },
    )

    config = RunConfig.load(path)
    config.check()
    assert roots == []
    assert loads == []

    # Direct resolver without factories also works for discovered EPs.
    direct = ComputeBackendResolver().create({"backend": "user-cluster", "options": {"root": str(tmp_path / "direct")}})
    assert isinstance(direct, LocalProcessBackend)
    assert loads == ["user-cluster"]
    roots.clear()
    loads.clear()

    monkeypatch.setattr("multivac_rsi.run_config.run_agent_process", lambda host, spec: {"ok": True, "stop": "agent"})
    assert run_from_config(config)["ok"]
    assert roots == [str(tmp_path / "run") + "/driver-units", str(tmp_path / "run") + "/eval-units"]
    assert loads == ["user-task", "user-cluster", "user-cluster"]
    assert "user-cluster" not in _REGISTRY


def test_explicit_plugins_compute_backwards_compat_and_builtin_shadow_refusal(tmp_path, monkeypatch):
    path, raw = setup_config(tmp_path)
    raw["plugins"] = {"compute": ["user-cluster"]}
    raw["compute"] = {"backend": "user-cluster", "options": {"root": "{run_dir}/units"}}
    path.write_text(json.dumps(raw))

    def factory(*, root):
        return LocalProcessBackend(root)

    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {"multivac_rsi.backends": [_Entry("user-cluster", factory)]},
    )
    config = RunConfig.load(path)
    config.check()
    monkeypatch.setattr("multivac_rsi.run_config.run_agent_process", lambda host, spec: {"ok": True, "stop": "agent"})
    assert run_from_config(config)["ok"]

    # Explicit plugins.compute still cannot shadow a true built-in.
    bad_path = tmp_path / "bad.json"
    bad_raw = json.loads(path.read_text())
    bad_raw["plugins"] = {"compute": ["local"]}
    bad_path.write_text(json.dumps(bad_raw))
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {"multivac_rsi.backends": [_Entry("local", factory)]},
    )
    with pytest.raises(ValueError, match="shadow"):
        RunConfig.load(bad_path).check()


def test_register_does_not_pollute_builtin_backends(tmp_path):
    def factory(*, root):
        return LocalProcessBackend(root)

    register("temp-custom-backend", factory)
    try:
        assert "temp-custom-backend" in available()
        assert "temp-custom-backend" not in builtin_backends()
        resolver = ComputeBackendResolver({"temp-custom-backend": factory})
        backend = resolver.create({"backend": "temp-custom-backend", "options": {"root": str(tmp_path / "u")}})
        assert isinstance(backend, LocalProcessBackend)
    finally:
        _REGISTRY.pop("temp-custom-backend", None)


@pytest.mark.parametrize("bad_name", ["", "   "])
def test_entry_point_rejects_empty_or_whitespace_name(monkeypatch, bad_name):
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {"multivac_rsi.backends": [_Entry(bad_name, lambda **kw: None)]},
    )
    with pytest.raises(ValueError):
        available()


@pytest.mark.parametrize("builtin_name", ["local", "docker", "rjob", "mock-rjob", "mock-sandbox"])
def test_entry_point_cannot_shadow_builtin(monkeypatch, builtin_name):
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {"multivac_rsi.backends": [_Entry(builtin_name, lambda **kw: None)]},
    )
    with pytest.raises(ValueError):
        available()


def test_entry_point_rejects_duplicate_names(monkeypatch):
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {
            "multivac_rsi.backends": [
                _Entry("dup-cluster", lambda **kw: None),
                _Entry("dup-cluster", lambda **kw: None),
            ]
        },
    )
    with pytest.raises(ValueError):
        available()


def test_entry_point_rejects_non_callable_factory_fail_closed(monkeypatch):
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {"multivac_rsi.backends": [_Entry("not-callable", "not_a_callable")]},
    )
    # Metadata discovery succeeds without loading.
    assert "not-callable" in available()
    with pytest.raises(TypeError):
        get_backend("not-callable")


def test_unknown_backend_raises_key_error(monkeypatch):
    monkeypatch.setattr("multivac_rsi.plugin_reference.metadata.entry_points", lambda: {})
    with pytest.raises(KeyError, match="no-such-backend"):
        get_backend("no-such-backend")


def test_example_user_process_factory_via_entry_point(tmp_path, monkeypatch):
    plugin_root = Path(__file__).resolve().parents[1] / "examples/plugins/user_process"
    monkeypatch.syspath_prepend(str(plugin_root))
    from importlib import import_module

    user_process = import_module("user_process")
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {"multivac_rsi.backends": [_Entry("user-process", user_process.backend_factory)]},
    )
    assert "user-process" in available()
    backend = get_backend("user-process", root=str(tmp_path / "units"), python=sys.executable)
    caps = backend.capabilities()
    assert isinstance(caps, Capabilities)
    assert caps.name == "user-process"


def test_unrelated_broken_entry_point_does_not_block_available_or_builtin(tmp_path, monkeypatch):
    loads: list[str] = []

    def factory(*, root):
        return LocalProcessBackend(root)

    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {
            "multivac_rsi.backends": [
                _Entry("broken", None, loads=loads, error=ImportError("missing optional dep")),
                _Entry("healthy", factory, loads=loads),
            ]
        },
    )
    names = available()
    assert "broken" in names
    assert "healthy" in names
    assert loads == []

    assert isinstance(get_backend("local", root=tmp_path / "local"), LocalProcessBackend)
    assert loads == []

    assert isinstance(get_backend("healthy", root=tmp_path / "healthy"), LocalProcessBackend)
    assert loads == ["healthy"]

    with pytest.raises(ImportError, match="missing optional dep"):
        get_backend("broken")
    assert loads == ["healthy", "broken"]


def test_programmatic_register_takes_precedence_over_entry_point(tmp_path, monkeypatch):
    loads: list[str] = []

    class RegisteredBackend(LocalProcessBackend):
        pass

    def reg_factory(*, root):
        return RegisteredBackend(root)

    def ep_factory(*, root):
        return LocalProcessBackend(root)

    register("custom-ep", reg_factory)
    try:
        monkeypatch.setattr(
            "multivac_rsi.plugin_reference.metadata.entry_points",
            lambda: {"multivac_rsi.backends": [_Entry("custom-ep", ep_factory, loads=loads)]},
        )
        names = available()
        assert names.count("custom-ep") == 1
        backend = get_backend("custom-ep", root=tmp_path / "u")
        assert isinstance(backend, RegisteredBackend)
        assert loads == []
    finally:
        _REGISTRY.pop("custom-ep", None)


def test_image_assembly_recognizes_autodiscovered_docker_endpoint_ep(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from multivac_rsi.image_assembly import _local_backends, check_image_endpoints
    from multivac_rsi.launch_readiness import LaunchRefusal

    loads: list[str] = []

    class DockerEndpointBackend:
        runs_images_on_docker_endpoint = True

        def __init__(self, **options):
            self.options = options

    class RemoteBackend:
        runs_images_on_docker_endpoint = False

        def __init__(self, **options):
            self.options = options

    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {
            "multivac_rsi.backends": [
                _Entry("ep-docker", DockerEndpointBackend, loads=loads),
                _Entry("ep-remote", RemoteBackend, loads=loads),
                _Entry("unused-ep", None, loads=loads, error=AssertionError("unrelated EP must not be loaded")),
            ]
        },
    )

    training = {
        "adapter_config": {
            "adapter": "trl",
            "python": "/usr/bin/python3",
            "lease": {
                "image": {
                    "assemble": {
                        "base_image": "registry.example/base@sha256:" + "a" * 64,
                        "python": "/usr/bin/python3",
                        "version_package": "demo",
                        "packages": {"demo": "latest"},
                        "pypi_source": {"index_url": "http://index.example/simple/"},
                    }
                },
                "gpu": 0,
                "cpu": 2,
                "mem_gb": 8,
            },
        },
        "alternative_adapters": [],
    }

    def make_cfg(backend: str, *, compute_plugins: tuple[str, ...] = ()):
        run_dir = tmp_path / f"run-{backend}"
        run_dir.mkdir(exist_ok=True)
        return SimpleNamespace(
            run_dir=run_dir,
            source_path=tmp_path / "run.json",
            training=training,
            inference={},
            framework_images={},
            backend=backend,
            backend_options={},
            compute_plugins=compute_plugins,
            package=tmp_path,
        )

    # Built-in docker backend never loads entry points.
    assert _local_backends(make_cfg("docker"), None) == {"docker"}
    assert loads == []

    # Auto-discovered EP with runs_images_on_docker_endpoint=True is recognized when plugins.compute is omitted,
    # and only that single entry point is loaded.
    cfg_ep_docker = make_cfg("ep-docker")
    assert _local_backends(cfg_ep_docker, None) == {"docker", "ep-docker"}
    assert loads == ["ep-docker"]
    report = check_image_endpoints(cfg_ep_docker, environ={})
    assert report["backend"] == "ep-docker"
    assert report["unpushed_images"] == ["train/trl"]
    assert loads == ["ep-docker", "ep-docker"]

    # Auto-discovered EP with runs_images_on_docker_endpoint=False is still refused.
    loads.clear()
    cfg_ep_remote = make_cfg("ep-remote")
    assert _local_backends(cfg_ep_remote, None) == {"docker"}
    assert loads == ["ep-remote"]
    with pytest.raises(LaunchRefusal, match="ep-remote.*does not run containers on a Docker daemon"):
        check_image_endpoints(cfg_ep_remote, environ={})
