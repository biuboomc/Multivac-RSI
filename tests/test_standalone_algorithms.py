"""Unit tests for first-class standalone algorithms (`multivac_rsi.algorithms`) and GEPA."""
from __future__ import annotations

import json
from importlib import metadata as _meta
from types import SimpleNamespace

import pytest

from multivac_rsi import library_catalog
from multivac_rsi.adapters import (
    ADAPTER_METHODS,
    AdapterRegistry,
    CompiledAlgorithmLoop,
    StandaloneAlgorithmAdapter,
    StandaloneAlgorithmCapabilities,
)
from multivac_rsi.algorithm_library import (
    ALGORITHM_GROUP,
    ALGORITHM_LIBRARY_GROUP,
    AlgorithmLibraryError,
    DeclarativeStandaloneAlgorithm,
    OperationOptionSchema,
    _validate_algorithm_adapter,
    all_known_operation_schemas,
    available_algorithm_libraries,
    available_algorithms,
    get_algorithm,
    get_algorithm_library,
)
from multivac_rsi.loop_patch import LoopPatchError, PluginAllowlist, check_committed
from multivac_rsi.loop_structure import LoopStructure, Performer, Position, parse_declared_loop
from multivac_rsi.run_config import RunConfig, run_from_config
from test_loop_host import AGENT_REPORT, launch_config, setup_config, total

_REAL_EPS = _meta.entry_points()
_ALGO_EPS = {
    group: list(_REAL_EPS.select(group=group))
    for group in (
        ALGORITHM_LIBRARY_GROUP,
        ALGORITHM_GROUP,
        "multivac_rsi.loop_operations",
    )
}


def _preserve_algo_entry_points(monkeypatch):
    monkeypatch.setattr("multivac_rsi.plugin_reference.metadata.entry_points", lambda: _ALGO_EPS)


def test_gepa_registered_in_standalone_algorithms_not_algorithm_libraries():
    algos = available_algorithms()
    libs = available_algorithm_libraries()

    assert "gepa" in algos
    assert "gepa" not in libs
    assert "rsihub" in libs and "rsihub" not in algos
    assert "flashrsi" in libs and "flashrsi" not in algos

    with pytest.raises(AlgorithmLibraryError, match=r"standalone algorithm.*multivac_rsi\.algorithms"):
        get_algorithm_library("gepa")

    with pytest.raises(AlgorithmLibraryError, match=r"algorithm library.*multivac_rsi\.algorithm_libraries"):
        get_algorithm("rsihub")


def test_adapters_module_reexports_and_registers_standalone_algorithm_contract():
    assert "algorithm" in ADAPTER_METHODS
    assert ADAPTER_METHODS["algorithm"] == ("capabilities", "compile_loop")
    gepa = get_algorithm("gepa")
    assert isinstance(gepa, StandaloneAlgorithmAdapter)
    assert AdapterRegistry().validate("algorithm", gepa) is gepa


def test_get_algorithm_gepa_compiles_valid_loop_structure_with_five_operators():
    gepa = get_algorithm("gepa")
    assert gepa.algorithm_id == "gepa"

    caps = gepa.capabilities()
    assert isinstance(caps, StandaloneAlgorithmCapabilities)
    assert caps.algorithm_id == "gepa"
    assert caps.mode == "declarative_operations"
    assert caps.upstream_package is None
    assert caps.upstream_available is False
    expected_ops = {
        "gepa.pareto_select",
        "gepa.rollout",
        "gepa.reflect_mutate",
        "gepa.accept_child",
        "gepa.pool_update",
    }
    assert set(caps.operation_schemas) == expected_ops
    assert expected_ops <= set(all_known_operation_schemas())

    base_opts = {
        "file": "run.sh",
        "metric": "mean_lut_ratio",
        "objective": "minimize",
        "instance_objective": "minimize",
    }
    compiled = gepa.compile_loop(options=base_opts)
    assert isinstance(compiled, CompiledAlgorithmLoop)
    assert compiled.library_id is None
    assert compiled.algorithm == "gepa"
    assert compiled.provenance["algorithm_id"] == "gepa"
    assert isinstance(compiled.structure, LoopStructure)
    assert compiled.structure.is_total
    assert compiled.structure.unproduced_inputs() == ()

    plugins = [
        op.plugin
        for pos in compiled.structure.operations.values()
        for op in pos
        if op.performer is Performer.PLUGIN
    ]
    assert plugins == [
        "gepa.pareto_select",
        "gepa.rollout",
        "gepa.reflect_mutate",
        "gepa.accept_child",
        "gepa.pool_update",
    ]

    accept_op = compiled.structure.at(Position.CHANGE_TO_EXPERIMENT)[0]
    assert accept_op.options["probe_child"] is True
    assert accept_op.options["refuse_dominated"] is False

    overridden = gepa.compile_loop(
        options={**base_opts, "probe_child": False, "refuse_dominated": True},
    )
    accept_overridden = overridden.structure.at(Position.CHANGE_TO_EXPERIMENT)[0]
    assert accept_overridden.options["probe_child"] is False
    assert accept_overridden.options["refuse_dominated"] is True
    select_op = overridden.structure.at(Position.OBSERVE)[0]
    assert "probe_child" not in select_op.options
    assert "refuse_dominated" not in select_op.options


def test_declarative_standalone_algorithm_stages_overrides_and_validation():
    def custom_op(call):
        return {"candidate": "out.txt"}

    algo = DeclarativeStandaloneAlgorithm(
        algorithm_id="staged_solo",
        stage_mapping={"propose": Position.CHANGE},
        stages={
            "propose": [{"name": "step", "plugin": "solo.propose", "outputs": ["candidate"]}],
        },
        positions={
            "observe": {"nobody": "no observation needed"},
            "observe->change": {"nobody": "direct"},
            "change->experiment": {"nobody": "direct"},
            "experiment": {"framework": "gate"},
            "experiment->observe": {"nobody": "done"},
        },
        operation_schemas={
            "solo.propose": OperationOptionSchema(
                accepted_keys=frozenset({"alpha", "beta"}),
                defaults={"alpha": 1},
                allow_unknown=False,
            ),
        },
        default_options={"beta": 2},
        operations={"solo.propose": custom_op},
    )

    compiled = algo.compile_loop(options={"beta": 9, "ignored": "x"})
    assert compiled.library_id is None
    assert compiled.algorithm == "staged_solo"
    assert compiled.structure.is_total
    assert compiled.structure.at(Position.CHANGE)[0].options == {"alpha": 1, "beta": 9}
    assert compiled.operations["solo.propose"] is custom_op

    # Position overrides (e.g. mixed mode)
    mixed = algo.compile_loop(position_overrides={"change": {"performer": "agent"}})
    assert mixed.structure.is_total
    assert Position.CHANGE in mixed.structure.agent_positions

    # Invalid construction refusals
    with pytest.raises(AlgorithmLibraryError, match="algorithm_id"):
        DeclarativeStandaloneAlgorithm(algorithm_id="", positions=total({}))
    with pytest.raises(AlgorithmLibraryError, match="positions or stages"):
        DeclarativeStandaloneAlgorithm(algorithm_id="empty_solo")
    with pytest.raises(AlgorithmLibraryError, match="shadow"):
        DeclarativeStandaloneAlgorithm(
            algorithm_id="shadow_solo",
            positions=total({"change": [{"name": "c", "plugin": "prompt", "outputs": ["candidate"]}]}),
            operations={"prompt": custom_op},
        )


def test_standalone_algorithm_dynamic_discovery_and_validation_refusals(monkeypatch):
    custom = DeclarativeStandaloneAlgorithm(
        algorithm_id="dyn_algo",
        positions=total({"change": [{"name": "c", "plugin": "prompt", "outputs": ["candidate"],
                                     "options": {"definition": "d@sha256:0"}}]}),
    )
    ep = SimpleNamespace(name="dyn_algo", load=lambda: custom)
    entries: list[SimpleNamespace] = []
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.installed",
        lambda group: list(entries) if group == ALGORITHM_GROUP else [],
    )

    assert "dyn_algo" not in available_algorithms()
    entries.append(ep)
    assert "dyn_algo" in available_algorithms()
    assert get_algorithm("dyn_algo") is custom

    # Duplicate entry point refusal
    entries.append(ep)
    with pytest.raises(AlgorithmLibraryError, match="duplicate entry point"):
        available_algorithms()

    # Empty name refusal
    entries[:] = [SimpleNamespace(name=" ", load=lambda: custom)]
    with pytest.raises(AlgorithmLibraryError, match="empty name"):
        available_algorithms()

    # Shadow built-in refusal
    monkeypatch.setattr(
        "multivac_rsi.algorithm_library.BUILTIN_ALGORITHMS",
        {"dyn_algo": lambda: custom},
    )
    entries[:] = [ep]
    with pytest.raises(AlgorithmLibraryError, match="cannot shadow"):
        available_algorithms()

    # Mismatched algorithm_id refusal
    monkeypatch.setattr("multivac_rsi.algorithm_library.BUILTIN_ALGORITHMS", {})
    entries[:] = [SimpleNamespace(name="wrong_name", load=lambda: custom)]
    with pytest.raises(AlgorithmLibraryError, match="algorithm_id"):
        get_algorithm("wrong_name")

    # Empty selection refusal
    with pytest.raises(AlgorithmLibraryError, match="non-empty"):
        get_algorithm("")

    # Non-callable protocol methods refusal
    for attr in ("capabilities", "compile_loop"):
        attrs = {
            "algorithm_id": "bad_attr_algo",
            "capabilities": lambda: StandaloneAlgorithmCapabilities(
                algorithm_id="bad_attr_algo", mode="declarative_operations"
            ),
            "compile_loop": lambda **kw: None,
        }
        attrs[attr] = "not_a_callable"
        bad_obj = SimpleNamespace(**attrs)
        with pytest.raises(AlgorithmLibraryError, match=attr):
            _validate_algorithm_adapter(bad_obj, expected_name="bad_attr_algo")


def test_run_config_loads_and_validates_standalone_gepa_algorithm(tmp_path, monkeypatch):
    path, raw = setup_config(tmp_path)
    raw.update({
        "task_setup": {
            "plugin": "configured",
            "options": {
                "evaluation": {
                    "plugin": "command",
                    "options": {"metric": {"id": "mean_lut_ratio", "objective": "minimize"}},
                },
                "workspace": {"seed": [{"from": "package:baseline", "to": "solver"}]},
                "improvement_objects": {"solver-obj": "workspace:"},
            },
        },
        "loop": {
            "schema_version": "multivac_rsi.loop_structure.v1",
            "algorithm": "gepa",
            "algorithm_options": {"refuse_dominated": True},
            "defaults": {"file": "run.sh"},
            "rounds": 2,
        },
    })
    path.write_text(json.dumps(raw), encoding="utf-8")
    _preserve_algo_entry_points(monkeypatch)
    (tmp_path / "package" / "baseline").mkdir(parents=True)
    (tmp_path / "package" / "baseline" / "run.sh").write_text("echo ok\n", encoding="utf-8")

    config = RunConfig.load(path)
    assert config.loop["algorithm"] == "gepa"
    assert "library" not in config.loop
    assert config.to_dict()["loop"]["algorithm"] == "gepa"
    assert config.to_dict()["loop"]["algorithm_options"] == {"refuse_dominated": True}

    structure = config.loop_structure()
    assert structure.is_total
    ops = {op.name: op for pos in structure.operations.values() for op in pos}
    assert set(ops) == {"pareto_select", "rollout", "reflect_mutate", "accept_child", "pool_update"}
    # Task defaults inherited via GEPA operation schemas, plus algorithm_options applied to accept_child
    assert ops["pareto_select"].options == {
        "file": "run.sh",
        "metric": "mean_lut_ratio",
        "objective": "minimize",
        "instance_objective": "minimize",
    }
    assert ops["accept_child"].options == {
        "file": "run.sh",
        "metric": "mean_lut_ratio",
        "objective": "minimize",
        "instance_objective": "minimize",
        "probe_child": True,
        "refuse_dominated": True,
    }


def test_run_config_rejects_unknown_standalone_algorithm_and_legacy_gepa_library(tmp_path, monkeypatch):
    for sub in ("unknown", "legacy", "stages", "opts"):
        (tmp_path / sub).mkdir()
    # Unknown standalone algorithm fails closed
    path_unknown, raw_unknown = setup_config(tmp_path / "unknown")
    raw_unknown["loop"] = {
        "schema_version": "multivac_rsi.loop_structure.v1",
        "algorithm": "nonexistent_algo_xyz",
    }
    path_unknown.write_text(json.dumps(raw_unknown), encoding="utf-8")
    _preserve_algo_entry_points(monkeypatch)
    cfg_unknown = RunConfig.load(path_unknown)
    with pytest.raises(AlgorithmLibraryError, match="unknown standalone algorithm"):
        cfg_unknown.loop_structure()
    with pytest.raises(AlgorithmLibraryError, match="unknown standalone algorithm"):
        cfg_unknown.check()

    # Legacy loop={"library": "gepa", "algorithm": "gepa"} fails closed with migration guidance
    path_legacy, raw_legacy = setup_config(tmp_path / "legacy")
    raw_legacy["loop"] = {
        "schema_version": "multivac_rsi.loop_structure.v1",
        "library": "gepa",
        "algorithm": "gepa",
    }
    path_legacy.write_text(json.dumps(raw_legacy), encoding="utf-8")
    cfg_legacy = RunConfig.load(path_legacy)
    with pytest.raises(AlgorithmLibraryError, match=r"standalone algorithm.*multivac_rsi\.algorithms"):
        cfg_legacy.loop_structure()

    # loop.stages cannot be combined with loop.algorithm
    path_stages, raw_stages = setup_config(tmp_path / "stages")
    raw_stages["loop"] = {
        "schema_version": "multivac_rsi.loop_structure.v1",
        "algorithm": "gepa",
        "stages": {"change": []},
    }
    path_stages.write_text(json.dumps(raw_stages), encoding="utf-8")
    with pytest.raises(ValueError, match="loop.stages cannot be combined with loop.algorithm"):
        RunConfig.load(path_stages)

    # loop.algorithm_options requires loop.library or loop.algorithm
    path_opts, raw_opts = setup_config(tmp_path / "opts")
    raw_opts["loop"] = {
        "schema_version": "multivac_rsi.loop_structure.v1",
        "algorithm_options": {"x": 1},
        "positions": total({"change": [{"name": "p", "plugin": "prompt", "outputs": ["candidate"],
                                        "options": {"definition": "d@sha256:0"}}]}),
    }
    path_opts.write_text(json.dumps(raw_opts), encoding="utf-8")
    with pytest.raises(ValueError, match="loop.algorithm_options requires loop.library or loop.algorithm"):
        RunConfig.load(path_opts)


def test_run_config_run_scoped_plugins_algorithms_and_bridged_allowlist(tmp_path, monkeypatch):
    algo_code = """
from multivac_rsi.algorithm_library import DeclarativeStandaloneAlgorithm

def bridged_step(call):
    (call["workspace"] / "solo_bridged.txt").write_text("solo-ok", encoding="utf-8")
    return {"candidate": "solo_bridged.txt"}

def make_algo():
    return DeclarativeStandaloneAlgorithm(
        algorithm_id="custom_solo_algo",
        operations={"custom_solo.step": bridged_step},
        positions={
            "observe": {"nobody": "none"},
            "observe->change": {"nobody": "none"},
            "change": [{"name": "step", "plugin": "custom_solo.step", "outputs": ["candidate"]}],
            "change->experiment": {"nobody": "none"},
            "experiment": {"framework": "gate"},
            "experiment->observe": {"nobody": "none"},
        },
    )
"""
    config = launch_config(tmp_path, monkeypatch, {
        "plugins": {"algorithms": ["custom_solo_algo = package:solo_algo.py:make_algo"]},
        "loop": {
            "schema_version": "multivac_rsi.loop_structure.v1",
            "algorithm": "custom_solo_algo",
        },
    })
    (tmp_path / "package" / "solo_algo.py").write_text(algo_code, encoding="utf-8")

    assert config.algorithm_plugins == ("custom_solo_algo = package:solo_algo.py:make_algo",)
    assert config.to_dict()["plugins"]["algorithms"] == ["custom_solo_algo = package:solo_algo.py:make_algo"]

    report = run_from_config(config)
    assert {k: report.get(k) for k in AGENT_REPORT} == AGENT_REPORT
    assert report["loop"]["resolved_operations"] == ["custom_solo.step"]

    structure = config.loop_structure()
    bridged_ops = config.compiled_library_operations()
    assert "custom_solo.step" in bridged_ops
    allowed = PluginAllowlist.for_launch(structure, bridged=bridged_ops)
    check_committed(structure, package_root=config.package, allowed=allowed)

    bad_unallowlisted = parse_declared_loop({
        "positions": total({"change": [{"name": "m", "plugin": "other_solo.step", "outputs": ["candidate"]}]})
    })
    with pytest.raises(LoopPatchError) as exc_info:
        check_committed(bad_unallowlisted, package_root=config.package, allowed=allowed)
    assert exc_info.value.code == "not_allowed"


def test_library_catalog_discovers_gepa_via_standalone_algorithms_group():
    entry = library_catalog.entry("gepa")
    assert entry.role == "algorithm"
    assert entry.status == "implemented"
    assert entry.entrypoint == "registered:multivac_rsi.algorithms:gepa"
    loaded = library_catalog.resolve_entrypoint(entry)
    assert callable(loaded)
    assert loaded().algorithm_id == "gepa"
