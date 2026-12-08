from __future__ import annotations

import json
from pathlib import Path

import pytest

from multivac_rsi.algorithm_library import (
    AlgorithmLibraryError,
    KNOWN_OPERATION_SCHEMAS,
    OperationOptionSchema,
    all_known_operation_schemas,
    derive_task_loop_defaults,
    get_algorithm,
    get_algorithm_library,
)
from multivac_rsi.improvement_object import ObjectDeclaration, ObjectKind, ObjectPart, PartRole
from multivac_rsi.loop_host import options_refusal
from multivac_rsi.run_config import RunConfig
from test_loop_host import AGENT_REPORT, launch_config, setup_config, total


def _solver_decl():
    return ObjectDeclaration(
        object_id="solver-obj",
        kind=ObjectKind.HARNESS,
        declared_by="task",
        parts=(ObjectPart(name="solver", role=PartRole.SOLVER, location="solver", mutable=True),),
    )


def test_derive_task_loop_defaults_extracts_metric_objectives_and_unambiguous_file(tmp_path):
    root = tmp_path / "obj"
    (root / "solver").mkdir(parents=True)
    (root / "solver" / "run.sh").write_text("echo ok\n", encoding="utf-8")

    task_setup = {
        "plugin": "configured",
        "options": {
            "evaluation": {
                "plugin": "solver-checker",
                "options": {
                    "metric": {"id": "mean_lut_ratio", "objective": "minimize"},
                },
            },
            "improvement_objects": {"solver-obj": "workspace:"},
        },
    }
    derived = derive_task_loop_defaults(
        task_setup,
        objects=(_solver_decl(),),
        object_roots={"solver-obj": root},
    )
    assert derived == {
        "metric": "mean_lut_ratio",
        "objective": "minimize",
        "instance_objective": "minimize",
        "part_role": "solver",
        "file": "run.sh",
    }

    # Ambiguous directory with two files must NOT inject file
    (root / "solver" / "design.py").write_text("x = 1\n", encoding="utf-8")
    derived_multi = derive_task_loop_defaults(
        task_setup,
        objects=(_solver_decl(),),
        object_roots={"solver-obj": root},
    )
    assert "file" not in derived_multi
    assert derived_multi["part_role"] == "solver"
    assert derived_multi["metric"] == "mean_lut_ratio"


def test_known_operation_schemas_cover_all_builtin_ops():
    core_expected = {"prompt", "prompt_edit", "atomic", "script", "panel.deliberate"}
    assert set(KNOWN_OPERATION_SCHEMAS) == core_expected
    expected = core_expected | {
        "rsihub.select", "rsihub.analyze", "rsihub.rollout", "rsihub.mutate",
        "rsihub.novelty", "rsihub.validate", "rsihub.reflect", "rsihub.gate", "rsihub.record",
        "flashrsi.evolve",
        "gepa.pareto_select", "gepa.rollout", "gepa.reflect_mutate", "gepa.accept_child", "gepa.pool_update",
    }
    all_schemas = all_known_operation_schemas()
    assert expected <= set(all_schemas)
    for schema in all_schemas.values():
        assert isinstance(schema, OperationOptionSchema)



from importlib import metadata as _meta

_REAL_EPS = _meta.entry_points()
_ALGO_EPS = {
    group: list(_REAL_EPS.select(group=group))
    for group in ("multivac_rsi.algorithm_libraries", "multivac_rsi.algorithms", "multivac_rsi.loop_operations")
}


def _preserve_algo_entry_points(monkeypatch):
    monkeypatch.setattr("multivac_rsi.plugin_reference.metadata.entry_points", lambda: _ALGO_EPS)


def test_strict_schema_safety_and_precedence_with_library(tmp_path, monkeypatch):
    # Write a 1-file baseline seed in the task package and configure evaluation.options.metric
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
            "library": "rsihub",
            "algorithm": "hill_climb",
            "defaults": {"file": "custom.sh", "probe_before_gate": True, "metric": "override_metric"},
            "positions": {
                "change": [
                    {
                        "name": "mutate",
                        "plugin": "rsihub.mutate",
                        "inputs": ["parent", "analysis", "evidence"],
                        "outputs": ["candidate", "mutation"],
                        "options": {"file": "per_op.sh"},
                    }
                ],
            },
        },
    })
    path.write_text(json.dumps(raw), encoding="utf-8")
    _preserve_algo_entry_points(monkeypatch)
    config = RunConfig.load(path)
    (tmp_path / "package" / "baseline").mkdir(parents=True)
    (tmp_path / "package" / "baseline" / "run.sh").write_text("echo ok\n", encoding="utf-8")

    structure = config.loop_structure()
    ops = {op.name: op for pos in structure.operations.values() for op in pos}

    # rsihub.select has strict empty schema: NEVER gets file/metric/objective/probe_before_gate
    assert ops["select"].options == {}
    # rsihub.analyze accepts file only: gets loop.defaults.file ("custom.sh"), not metric/probe_before_gate
    assert ops["analyze"].options == {"file": "custom.sh"}
    # rsihub.validate accepts file, probe_before_gate, metric, objective:
    # per-op none -> loop.defaults > task-derived defaults (objective=minimize from task, metric=override_metric from loop.defaults)
    assert ops["validate"].options == {
        "file": "custom.sh",
        "probe_before_gate": True,
        "metric": "override_metric",
        "objective": "minimize",
    }
    # per-op options > loop.defaults
    assert ops["mutate"].options == {"file": "per_op.sh"}


def test_third_party_op_never_receives_task_derived_defaults_but_gets_explicit_defaults(tmp_path, monkeypatch):
    config = launch_config(tmp_path, monkeypatch, {
        "task_setup": {
            "plugin": "configured",
            "options": {
                "evaluation": {
                    "plugin": "command",
                    "options": {"metric": {"id": "acc", "objective": "maximize"}},
                },
            },
        },
        "loop": {
            "schema_version": "multivac_rsi.loop_structure.v1",
            "inherit_task_defaults": True,
            "defaults": {"custom_param": 42},
            "positions": {
                "change": [
                    {"name": "third", "plugin": "third = package:ops.py:mutate", "outputs": ["candidate"]}
                ],
            },
        },
    })
    structure = config.loop_structure()
    op = structure.at("change")[0]
    assert op.options == {"custom_param": 42}
    assert "metric" not in op.options
    assert "objective" not in op.options


def test_raw_positions_omit_inherit_task_defaults_preserves_existing_refusal(tmp_path, monkeypatch):
    # Omitting inherit_task_defaults and defaults on raw positions must NOT auto-inject defaults
    config = launch_config(tmp_path, monkeypatch, {
        "task_setup": {
            "plugin": "configured",
            "options": {
                "evaluation": {
                    "plugin": "command",
                    "options": {"metric": {"id": "acc", "objective": "maximize"}},
                },
            },
        },
        "loop": {
            "schema_version": "multivac_rsi.loop_structure.v1",
            "positions": {
                "change": [
                    {"name": "evolve", "plugin": "flashrsi.evolve", "outputs": ["candidate"]}
                ],
            },
        },
    })
    assert config.loop_structure().at("change")[0].options == {}


def test_materialized_options_are_checked_by_options_refusal(tmp_path, monkeypatch):
    root = tmp_path / "obj"
    (root / "solver").mkdir(parents=True)
    (root / "solver" / "design.py").write_text("x = 1\n", encoding="utf-8")
    (root / "solver" / "run.sh").write_text("true\n", encoding="utf-8")
    config = launch_config(tmp_path, monkeypatch, {
        "loop": {
            "schema_version": "multivac_rsi.loop_structure.v1",
            "library": "flashrsi",
            "algorithm": "opro",
            "defaults": {"file": "design.py", "part_role": "solver", "metric": "m", "objective": "minimize"},
        },
    })
    _preserve_algo_entry_points(monkeypatch)
    structure = config.loop_structure()
    assert options_refusal(structure, {"declaration": _solver_decl(), "object_roots": {"solver-obj": root}, "levels": {}}) is None


def test_loop_driver_inherits_agent_driver_when_omitted(tmp_path, monkeypatch):
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    config = launch_config(dir_a, monkeypatch, {
        "loop": {
            "schema_version": "multivac_rsi.loop_structure.v1",
            "library": "rsihub:hill_climb",
        },
    })
    _preserve_algo_entry_points(monkeypatch)
    assert config.loop_driver() == dict(config.agent["driver"])

    explicit_driver = {
        "kind": "openai_compatible",
        "base_url": "http://127.0.0.1:9999/v1",
        "model": "explicit-model",
        "api_key_env": "RSI_DRIVER_KEY",
    }
    config2 = launch_config(dir_b, monkeypatch, {
        "loop": {
            "schema_version": "multivac_rsi.loop_structure.v1",
            "library": "rsihub:hill_climb",
            "driver": explicit_driver,
        },
    })
    assert config2.loop_driver() == explicit_driver
def test_empty_entry_points_raises_algorithm_library_error_for_external_libraries(monkeypatch):
    monkeypatch.setattr("multivac_rsi.plugin_reference.metadata.entry_points", lambda: {})
    for lib_id in ("rsihub", "flashrsi"):
        with pytest.raises(AlgorithmLibraryError, match="unknown algorithm library"):
            get_algorithm_library(lib_id)
    with pytest.raises(AlgorithmLibraryError, match="unknown standalone algorithm"):
        get_algorithm("gepa")
