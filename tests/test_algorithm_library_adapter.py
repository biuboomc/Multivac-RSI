from __future__ import annotations

import json
import sys
from importlib import metadata
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from multivac_rsi.adapters import (
    ADAPTER_METHODS,
    AdapterRegistry,
    AlgorithmLibraryAdapter,
    AlgorithmLibraryCapabilities,
    CompiledAlgorithmLoop,
)
from multivac_rsi.algorithm_library import (
    ALGORITHM_LIBRARY_GROUP,
    AlgorithmLibraryError,
    DeclarativeAlgorithmLibrary,
    OperationOptionSchema,
    UpstreamLibraryBridge,
    available_algorithm_libraries,
    get_algorithm_library,
)
from multivac_rsi.loop_patch import LoopPatchError, PluginAllowlist, check_committed
from multivac_rsi.loop_runner import LoopRunner, resolve_operations
from multivac_rsi.loop_structure import LoopStructure, Performer, Position, parse_declared_loop
from multivac_rsi.run_config import RunConfig, run_from_config
from test_loop_host import AGENT_REPORT, launch_config, total


def test_adapters_module_reexports_and_registers_algorithm_library_contract():
    assert "algorithm_library" in ADAPTER_METHODS
    assert ADAPTER_METHODS["algorithm_library"] == ("capabilities", "list_algorithms", "compile_loop")
    rsihub = get_algorithm_library("rsihub")
    assert isinstance(rsihub, AlgorithmLibraryAdapter)
    assert AdapterRegistry().validate("algorithm_library", rsihub) is rsihub


def test_operation_option_schema_filter_options():
    schema = OperationOptionSchema(
        accepted_keys=frozenset({"file", "metric"}),
        required_keys=frozenset({"metric"}),
        defaults={"metric": "score"},
        allow_unknown=False,
    )
    assert schema.filter_options({"file": "run.sh", "metric": "acc", "unknown": 1}) == {
        "file": "run.sh",
        "metric": "acc",
    }
    assert schema.filter_options(None) == {}


@pytest.mark.parametrize(
    "lib_id,expected_algos",
    [
        ("rsihub", ("hill_climb",)),
        ("flashrsi", ("opro",)),
        ("gepa", ("gepa", "pareto_reflect")),
    ],
)
def test_builtin_reference_adapters_capabilities_and_compilation(lib_id, expected_algos):
    adapter = get_algorithm_library(lib_id)
    caps = adapter.capabilities()
    assert isinstance(caps, AlgorithmLibraryCapabilities)
    assert caps.library_id == lib_id
    assert caps.mode == "declarative_operations"
    assert caps.upstream_package is None
    assert caps.upstream_available is False
    assert caps.supported_algorithms == expected_algos
    assert adapter.list_algorithms() == expected_algos
    assert caps.operation_schemas

    for algo in expected_algos:
        compiled = adapter.compile_loop(
            algo,
            options={"file": "run.sh", "part_role": "solver", "metric": "m", "objective": "minimize",
                     "instance_objective": "minimize"},
        )
        assert isinstance(compiled, CompiledAlgorithmLoop)
        assert compiled.library_id == lib_id
        assert compiled.algorithm == algo
        assert isinstance(compiled.structure, LoopStructure)
        assert compiled.structure.is_total
        assert compiled.structure.unproduced_inputs() == ()


def test_declarative_library_supports_stage_mapping_and_position_overrides():
    adapter = get_algorithm_library("rsihub")
    compiled = adapter.compile_loop(
        "hill_climb",
        options={"file": "run.sh"},
        position_overrides={
            "observe->change": {"performer": "agent"},
            "change": {"performer": "agent"},
            "change->experiment": {"nobody": "agent handles validation"},
            "experiment->observe": [{"name": "record", "plugin": "rsihub.record",
                                     "inputs": ["gate"], "outputs": ["verdict"]}],
        },
    )
    assert Position.OBSERVE_TO_CHANGE in compiled.structure.agent_positions
    assert Position.CHANGE in compiled.structure.agent_positions
    assert compiled.structure.is_total
    assert compiled.structure.unproduced_inputs() == ()


def test_upstream_library_bridge_fail_closed_and_dynamic_discovery(monkeypatch):
    with pytest.raises(AlgorithmLibraryError, match="missing_pkg_xyz"):
        UpstreamLibraryBridge(
            library_id="missing_bridge",
            upstream_package="missing_pkg_xyz",
            require_upstream=True,
        )

    optional = UpstreamLibraryBridge(
        library_id="optional_bridge",
        upstream_package="missing_pkg_xyz",
        require_upstream=False,
    )
    caps = optional.capabilities()
    assert caps.mode == "upstream_bridge"
    assert caps.upstream_package == "missing_pkg_xyz"
    assert caps.upstream_available is False
    assert caps.upstream_version is None
    with pytest.raises(AlgorithmLibraryError, match="missing_pkg_xyz"):
        optional.compile_loop("anything")

    fake_mod = ModuleType("fake_upstream_algo_pkg")

    def upstream_propose(call):
        workspace = call["workspace"]
        (workspace / "up.txt").write_text("from-upstream", encoding="utf-8")
        return {"candidate": "up.txt"}

    fake_mod.ALGORITHMS = {
        "fast_search": {
            "positions": {
                "observe": {"nobody": "stateless"},
                "observe->change": {"nobody": "none"},
                "change": [{"name": "propose", "plugin": "fake_upstream.propose", "outputs": ["candidate"]}],
                "change->experiment": {"nobody": "none"},
                "experiment": {"framework": "platform gates"},
                "experiment->observe": {"nobody": "none"},
            },
            "operations": {"fake_upstream.propose": upstream_propose},
        }
    }
    monkeypatch.setitem(sys.modules, "fake_upstream_algo_pkg", fake_mod)
    monkeypatch.setattr(metadata, "version", lambda name: "1.2.3" if name == "fake_upstream_algo_pkg" else "0.0.0")

    bridge = UpstreamLibraryBridge(
        library_id="fake_upstream",
        upstream_package="fake_upstream_algo_pkg",
        require_upstream=True,
    )
    caps = bridge.capabilities()
    assert caps.upstream_available is True
    assert caps.upstream_version == "1.2.3"
    assert bridge.list_algorithms() == ("fast_search",)
    compiled = bridge.compile_loop("fast_search")
    assert "fake_upstream.propose" in compiled.operations
    assert callable(compiled.operations["fake_upstream.propose"])


def test_entry_point_discovery_is_dynamic_and_fails_closed(monkeypatch):
    class FakeEP:
        def __init__(self, name, value, obj):
            self.name = name
            self.value = value
            self.group = ALGORITHM_LIBRARY_GROUP
            self._obj = obj

        def load(self):
            return self._obj

    custom = DeclarativeAlgorithmLibrary(
        library_id="dyn_lib",
        algorithms={
            "simple": {
                "positions": {
                    "observe": {"nobody": "n"},
                    "observe->change": {"nobody": "n"},
                    "change": [{"name": "noop", "plugin": "prompt", "outputs": ["candidate"],
                                "options": {"definition": "d@sha256:0"}}],
                    "change->experiment": {"nobody": "n"},
                    "experiment": {"framework": "f"},
                    "experiment->observe": {"nobody": "n"},
                }
            }
        },
    )

    eps: list[object] = []
    monkeypatch.setattr("multivac_rsi.plugin_reference.installed", lambda group: list(eps) if group == ALGORITHM_LIBRARY_GROUP else [])

    assert "dyn_lib" not in available_algorithm_libraries()
    eps.append(FakeEP("dyn_lib", "pkg:dyn", custom))
    # Guardrail #4: must reflect newly added EP immediately without stale cache.
    assert "dyn_lib" in available_algorithm_libraries()
    assert get_algorithm_library("dyn_lib") is custom

    # Fail-closed on duplicate EP names
    eps.append(FakeEP("dyn_lib", "pkg:dyn2", custom))
    with pytest.raises(AlgorithmLibraryError, match="duplicate"):
        available_algorithm_libraries()

    # Fail-closed on empty name
    eps[:] = [FakeEP("", "pkg:empty", custom)]
    with pytest.raises(AlgorithmLibraryError, match="empty"):
        available_algorithm_libraries()

    # Fail-closed on built-in shadow (when a built-in library exists in BUILTIN_ALGORITHM_LIBRARIES)
    monkeypatch.setattr(
        "multivac_rsi.algorithm_library.BUILTIN_ALGORITHM_LIBRARIES",
        {"fake_builtin": lambda: custom},
    )
    eps[:] = [FakeEP("fake_builtin", "pkg:shadow", custom)]
    with pytest.raises(AlgorithmLibraryError, match="shadow"):
        available_algorithm_libraries()
    monkeypatch.undo()
    monkeypatch.setattr("multivac_rsi.plugin_reference.installed", lambda group: list(eps) if group == ALGORITHM_LIBRARY_GROUP else [])

    # Fail-closed on non-conforming adapter object
    eps[:] = [FakeEP("bad_lib", "pkg:bad", object())]
    with pytest.raises(AlgorithmLibraryError):
        get_algorithm_library("bad_lib")

    # Fail-closed on empty selection name
    with pytest.raises(AlgorithmLibraryError):
        get_algorithm_library("")


def test_run_config_resolves_library_shorthand_and_run_scoped_plugin_and_allowlist(tmp_path, monkeypatch):
    # Shorthand "flashrsi:opro" with plugins.algorithm_libraries + bridged callable + PluginAllowlist guardrail #1
    lib_code = """
from multivac_rsi.algorithm_library import DeclarativeAlgorithmLibrary

def bridged_mutate(call):
    (call["workspace"] / "bridged.txt").write_text("bridged-ok", encoding="utf-8")
    return {"candidate": "bridged.txt"}

def make_lib():
    return DeclarativeAlgorithmLibrary(
        library_id="custom_pkg_lib",
        operations={"custom_pkg.mutate": bridged_mutate},
        algorithms={
            "custom_algo": {
                "positions": {
                    "observe": {"nobody": "none"},
                    "observe->change": {"nobody": "none"},
                    "change": [{"name": "mutate", "plugin": "custom_pkg.mutate", "outputs": ["candidate"]}],
                    "change->experiment": {"nobody": "none"},
                    "experiment": {"framework": "gate"},
                    "experiment->observe": {"nobody": "none"},
                }
            }
        },
    )
"""
    config = launch_config(tmp_path, monkeypatch, {
        "plugins": {"algorithm_libraries": ["custom_pkg_lib = package:algo_lib.py:make_lib"]},
        "loop": {
            "schema_version": "multivac_rsi.loop_structure.v1",
            "library": "custom_pkg_lib:custom_algo",
        },
    })
    (tmp_path / "package" / "algo_lib.py").write_text(lib_code, encoding="utf-8")

    report = run_from_config(config)
    assert {k: report.get(k) for k in AGENT_REPORT} == AGENT_REPORT
    assert report["loop"]["resolved_operations"] == ["custom_pkg.mutate"]

    # Guardrail #1: bridged op from launch library is allowed in commit_loop/check_committed,
    # whereas an unallowlisted bridged op or runtime module import is refused.
    structure = config.loop_structure()
    bridged_ops = config.compiled_library_operations()
    allowed = PluginAllowlist.for_launch(structure, bridged=bridged_ops)
    check_committed(structure, package_root=config.package, allowed=allowed)

    bad_unallowlisted_bridge = parse_declared_loop({
        "positions": total({"change": [{"name": "m", "plugin": "other_pkg.mutate", "outputs": ["candidate"]}]})
    })
    with pytest.raises(LoopPatchError) as exc_info:
        check_committed(bad_unallowlisted_bridge, package_root=config.package, allowed=allowed)
    assert exc_info.value.code == "not_allowed"

    bad_module_import = parse_declared_loop({
        "positions": total({"change": [{"name": "m", "plugin": "evil = os:system", "outputs": ["candidate"]}]})
    })
    with pytest.raises(LoopPatchError) as exc_info2:
        check_committed(bad_module_import, package_root=config.package, allowed=allowed)
    assert exc_info2.value.code == "not_allowed"


def test_bridged_operations_refuse_builtin_shadows_equals_and_non_callables():
    from multivac_rsi.loop_runner import LoopRunError

    def ok_op(call):
        return {}

    structure = parse_declared_loop({
        "positions": total({"change": [{"name": "m", "plugin": "custom.op", "outputs": ["candidate"]}]}),
    })

    # CompiledAlgorithmLoop.__post_init__
    for bad_ops, match in [
        ({"prompt": ok_op}, "shadow"),
        ({"rsihub.mutate": ok_op}, "shadow"),
        ({"bad=name": ok_op}, "="),
        ({"": ok_op}, "non-empty"),
        ({"custom.op": "not_callable"}, "callable"),
    ]:
        with pytest.raises(AlgorithmLibraryError, match=match):
            CompiledAlgorithmLoop(
                library_id="bad_lib",
                algorithm="algo",
                structure=structure,
                operations=bad_ops,
            )

    # DeclarativeAlgorithmLibrary.__init__ (library-level operations & template operations)
    algo_def = {
        "positions": total({"change": [{"name": "m", "plugin": "custom.op", "outputs": ["candidate"]}]}),
    }
    for bad_ops, match in [
        ({"prompt": ok_op}, "shadow"),
        ({"bad=name": ok_op}, "="),
        ({"custom.op": 123}, "callable"),
    ]:
        with pytest.raises(AlgorithmLibraryError, match=match):
            DeclarativeAlgorithmLibrary(
                library_id="bad_decl",
                operations=bad_ops,
                algorithms={"a": algo_def},
            )
        with pytest.raises(AlgorithmLibraryError, match=match):
            DeclarativeAlgorithmLibrary(
                library_id="bad_decl_tpl",
                algorithms={"a": {**algo_def, "operations": bad_ops}},
            )

    # resolve_operations
    for bad_extra in ({"prompt": ok_op}, {"bad=name": ok_op}, {"": ok_op}):
        with pytest.raises(LoopRunError):
            resolve_operations(structure, extra_operations=bad_extra)

    # PluginAllowlist.__init__
    for bad_bridged in ({"prompt": ok_op}, {"bad=name": ok_op}, {"": ok_op}, ["prompt"], ["bad=name"]):
        with pytest.raises(ValueError):
            PluginAllowlist(bridged=bad_bridged)


def test_upstream_bridge_compile_loop_hook_validation(monkeypatch):
    def ok_op(call):
        return {}

    valid_structure = parse_declared_loop({
        "positions": total({"change": [{"name": "m", "plugin": "up.op", "outputs": ["candidate"]}]}),
    })
    non_total_structure = LoopStructure(
        operations={
            Position.CHANGE: parse_declared_loop({
                "positions": total({"change": [{"name": "m", "plugin": "up.op", "outputs": ["candidate"]}]}),
            }).at(Position.CHANGE)
        }
    )

    fake_mod = ModuleType("fake_compile_hook_pkg")
    fake_mod.ALGORITHMS = {
        "fallback_algo": {
            "positions": total({"change": [{"name": "m", "plugin": "up.op", "outputs": ["candidate"]}]}),
            "operations": {"up.op": ok_op},
        }
    }
    monkeypatch.setitem(sys.modules, "fake_compile_hook_pkg", fake_mod)
    bridge = UpstreamLibraryBridge(library_id="hook_lib", upstream_package="fake_compile_hook_pkg")

    # 1. Success path via module.compile_loop
    fake_mod.compile_loop = lambda algo, *, options, position_overrides: CompiledAlgorithmLoop(
        library_id="hook_lib",
        algorithm=algo,
        structure=valid_structure,
        operations={"up.op": ok_op},
    )
    compiled = bridge.compile_loop("custom_algo")
    assert compiled.library_id == "hook_lib"
    assert compiled.algorithm == "custom_algo"
    assert compiled.operations["up.op"] is ok_op

    # 2. Bad return type must NOT fall through silently to ALGORITHMS
    fake_mod.compile_loop = lambda algo, *, options, position_overrides: {"not": "compiled"}
    with pytest.raises(AlgorithmLibraryError, match="CompiledAlgorithmLoop"):
        bridge.compile_loop("fallback_algo")

    # 3. Wrong library_id refusal
    fake_mod.compile_loop = lambda algo, *, options, position_overrides: CompiledAlgorithmLoop(
        library_id="other_lib",
        algorithm=algo,
        structure=valid_structure,
        operations={"up.op": ok_op},
    )
    with pytest.raises(AlgorithmLibraryError, match="library_id"):
        bridge.compile_loop("fallback_algo")

    # 4. Non-total structure refusal
    fake_mod.compile_loop = lambda algo, *, options, position_overrides: CompiledAlgorithmLoop(
        library_id="hook_lib",
        algorithm=algo,
        structure=non_total_structure,
        operations={"up.op": ok_op},
    )
    with pytest.raises(AlgorithmLibraryError, match="does not declare"):
        bridge.compile_loop("fallback_algo")


def test_validate_adapter_rejects_non_callable_protocol_attributes(monkeypatch):
    from multivac_rsi.algorithm_library import _validate_adapter

    for attr in ("capabilities", "list_algorithms", "compile_loop"):
        attrs = {
            "library_id": "bad_attr_lib",
            "capabilities": lambda: AlgorithmLibraryCapabilities(library_id="bad_attr_lib", mode="declarative_operations"),
            "list_algorithms": lambda: ("a",),
            "compile_loop": lambda algo, **kw: None,
        }
        attrs[attr] = "not_a_callable"
        bad_obj = SimpleNamespace(**attrs)
        assert isinstance(bad_obj, AlgorithmLibraryAdapter)
        with pytest.raises(AlgorithmLibraryError, match=attr):
            _validate_adapter(bad_obj, expected_name="bad_attr_lib")


def test_schema_defaults_preserved_on_position_overrides():
    adapter = DeclarativeAlgorithmLibrary(
        library_id="schema_defaults_lib",
        operation_schemas={
            "custom.op": OperationOptionSchema(
                accepted_keys=frozenset({"alpha", "beta"}),
                defaults={"alpha": 10, "beta": 20},
                allow_unknown=False,
            )
        },
        algorithms={
            "base": {
                "positions": total({"change": [{"name": "c", "plugin": "custom.op", "outputs": ["candidate"]}]})
            }
        },
    )
    compiled = adapter.compile_loop(
        "base",
        options={"beta": 99, "ignored_unknown": "x"},
        position_overrides={
            "change": [{"name": "override_c", "plugin": "custom.op", "outputs": ["candidate"]}]
        },
    )
    op = compiled.structure.at(Position.CHANGE)[0]
    assert op.options == {"alpha": 10, "beta": 99}


def test_gepa_accept_child_options_overridable_via_compile_loop():
    gepa = get_algorithm_library("gepa")
    base_opts = {
        "file": "run.sh",
        "metric": "score",
        "objective": "maximize",
        "instance_objective": "maximize",
    }

    default_gepa = gepa.compile_loop("gepa", options=base_opts)
    accept_default = default_gepa.structure.at(Position.CHANGE_TO_EXPERIMENT)[0]
    assert accept_default.options["probe_child"] is True
    assert accept_default.options["refuse_dominated"] is False

    default_pareto = gepa.compile_loop("pareto_reflect", options=base_opts)
    accept_pareto = default_pareto.structure.at(Position.CHANGE_TO_EXPERIMENT)[0]
    assert accept_pareto.options["probe_child"] is True
    assert accept_pareto.options["refuse_dominated"] is True

    overridden = gepa.compile_loop(
        "gepa",
        options={**base_opts, "probe_child": False, "refuse_dominated": True},
    )
    accept_overridden = overridden.structure.at(Position.CHANGE_TO_EXPERIMENT)[0]
    assert accept_overridden.options["probe_child"] is False
    assert accept_overridden.options["refuse_dominated"] is True
    # Other GEPA ops must NOT receive accept_child-only options
    select_op = overridden.structure.at(Position.OBSERVE)[0]
    assert "probe_child" not in select_op.options
    assert "refuse_dominated" not in select_op.options
