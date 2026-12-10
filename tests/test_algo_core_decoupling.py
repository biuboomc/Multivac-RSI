"""Batch 80c Guardrail: core algo-agnostic AST invariants, [part_file] extras, and plugin discovery parity."""
from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi import library_catalog, plugin_reference, plugin_trees, snapshot_metadata
from multivac_rsi.algorithm_library import (
    BUILTIN_ALGORITHMS,
    BUILTIN_ALGORITHM_LIBRARIES,
    KNOWN_OPERATION_SCHEMAS,
    all_known_operation_schemas,
    available_algorithm_libraries,
    available_algorithms,
    get_algorithm,
    get_algorithm_library,
)
from multivac_rsi.loop_operations import (
    PART_FILE_OPERATIONS,
    REGISTERED_OPERATIONS,
    part_file_operations,
    registered_operation,
    registered_operations,
)
from multivac_rsi.loop_patch import PluginAllowlist
from multivac_rsi.loop_runner import LoopRunError, resolve_operations
from multivac_rsi.loop_structure import Position, parse_declared_loop

ROOT = Path(__file__).resolve().parents[1]
CORE_ROOT = ROOT / "src" / "multivac_rsi"
LOOP_OPS_DIR = CORE_ROOT / "loop_operations"

FORBIDDEN_IMPORT_RE = re.compile(
    r"(flashrsi|rsihub|gepa|multivac_rsi_algo_)",
    re.IGNORECASE,
)
FORBIDDEN_IDENT_RE = re.compile(
    r"(flashrsi|rsihub|gepa|multivac_rsi_algo_)",
    re.IGNORECASE,
)

EXPECTED_PART_FILE_ALGO_OPS = frozenset({
    "flashrsi.evolve",
    "rsihub.analyze",
    "rsihub.rollout",
    "rsihub.mutate",
    "rsihub.novelty",
    "rsihub.validate",
    "gepa.rollout",
    "gepa.reflect_mutate",
    "gepa.accept_child",
})

EXPECTED_NON_PART_FILE_ALGO_OPS = frozenset({
    "rsihub.select",
    "rsihub.reflect",
    "rsihub.gate",
    "rsihub.record",
    "gepa.pareto_select",
    "gepa.pool_update",
})

EXPECTED_ALL_ALGO_OPS = EXPECTED_PART_FILE_ALGO_OPS | EXPECTED_NON_PART_FILE_ALGO_OPS


def _scan_core_ast_violations() -> list[str]:
    violations: list[str] = []
    for path in sorted(CORE_ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if FORBIDDEN_IMPORT_RE.search(alias.name) or (
                        alias.asname and FORBIDDEN_IMPORT_RE.search(alias.asname)
                    ):
                        violations.append(f"{rel}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if FORBIDDEN_IMPORT_RE.search(mod):
                    violations.append(f"{rel}:{node.lineno} from {mod} import ...")
                for alias in node.names:
                    if FORBIDDEN_IMPORT_RE.search(alias.name) or (
                        alias.asname and FORBIDDEN_IMPORT_RE.search(alias.asname)
                    ):
                        violations.append(f"{rel}:{node.lineno} from {mod} import {alias.name}")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if FORBIDDEN_IDENT_RE.search(node.name):
                    violations.append(f"{rel}:{node.lineno} {type(node).__name__} {node.name}")
            elif isinstance(node, ast.arg):
                if FORBIDDEN_IDENT_RE.search(node.arg):
                    violations.append(f"{rel}:{node.lineno} arg {node.arg}")
            elif isinstance(node, ast.keyword) and node.arg:
                if FORBIDDEN_IDENT_RE.search(node.arg):
                    violations.append(f"{rel}:{node.lineno} kwarg {node.arg}")
            elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                if FORBIDDEN_IDENT_RE.search(node.id):
                    violations.append(f"{rel}:{node.lineno} name {node.id}")
            elif isinstance(node, ast.Attribute):
                if FORBIDDEN_IDENT_RE.search(node.attr):
                    violations.append(f"{rel}:{node.lineno} attr .{node.attr}")
    return violations


def test_core_ast_has_zero_algo_imports_or_identifiers():
    """src/multivac_rsi/ AST must contain zero flashrsi/rsihub/gepa/plugin imports or symbols."""
    assert _scan_core_ast_violations() == []


def test_core_loop_operations_directory_has_only_core_primitives():
    """Zero flashrsi.py / rsihub.py / gepa.py shims under core loop_operations."""
    files = {p.name for p in LOOP_OPS_DIR.glob("*.py")}
    assert files == {
        "__init__.py",
        "declared.py",
        "layer.py",
        "panel.py",
        "parallel.py",
        "part_edit.py",
        "relay.py",
        "stack.py",
    }


def test_core_registries_contain_only_core_primitives():
    """BUILTIN_ALGORITHM_LIBRARIES is empty and core tables carry no external algo entries."""
    assert dict(BUILTIN_ALGORITHM_LIBRARIES) == {}
    assert dict(BUILTIN_ALGORITHMS) == {}
    assert set(REGISTERED_OPERATIONS) == {
        "layer",
        "layer.await_above",
        "layer.observe_lower",
        "layer.activation",
        "layer.agent_activation",
        "layer.validate_decision",
        "layer.record",
        "layer.propagate_up",
        "layer.accept",
        "prompt",
        "prompt_edit",
        "atomic",
        "script",
        "panel.deliberate",
        "parallel.wave",
        "parallel.pool",
    }
    assert PART_FILE_OPERATIONS == frozenset({"panel.deliberate", "prompt_edit", "script"})
    assert set(KNOWN_OPERATION_SCHEMAS) == {
        "prompt",
        "prompt_edit",
        "atomic",
        "script",
        "panel.deliberate",
    }


def test_algo_plugins_discovery_extras_and_snapshot_parity(tmp_path):
    """plugin_trees + snapshot_metadata expose all 3 algo plugins with [part_file] extras in tree & fresh snapshot."""
    plugin_trees.activate()
    expected_dists = {
        "multivac-rsi-algo-flashrsi": "multivac_rsi_algo_flashrsi",
        "multivac-rsi-algo-rsihub": "multivac_rsi_algo_rsihub",
        "multivac-rsi-algo-gepa": "multivac_rsi_algo_gepa",
    }
    trees = plugin_trees.plugin_trees(ROOT)
    for dist_name in expected_dists:
        plugin_dir = ROOT / "plugins" / dist_name
        assert plugin_dir in trees
        assert str(plugin_dir / "src") in sys.path

    generated = snapshot_metadata.generated_files(ROOT)
    for dist_name, pkg_name in expected_dists.items():
        ep_rel = f"plugins/{dist_name}/src/{pkg_name}.egg-info/entry_points.txt"
        assert ep_rel in generated
        ep_text = generated[ep_rel].decode("utf-8")
        assert "[multivac_rsi.loop_operations]" in ep_text
        if dist_name == "multivac-rsi-algo-gepa":
            assert "[multivac_rsi.algorithms]" in ep_text
            assert "[multivac_rsi.algorithm_libraries]" not in ep_text
        else:
            assert "[multivac_rsi.algorithm_libraries]" in ep_text

    # Working-tree verification
    installed_ops = {ep.name: ep for ep in plugin_reference.installed("multivac_rsi.loop_operations")}
    assert EXPECTED_ALL_ALGO_OPS <= set(installed_ops)
    for op_name in EXPECTED_PART_FILE_ALGO_OPS:
        assert "part_file" in installed_ops[op_name].extras
        assert callable(installed_ops[op_name].load())
    for op_name in EXPECTED_NON_PART_FILE_ALGO_OPS:
        assert list(installed_ops[op_name].extras) == []
        assert callable(installed_ops[op_name].load())

    assert part_file_operations() == PART_FILE_OPERATIONS | EXPECTED_PART_FILE_ALGO_OPS
    assert set(registered_operations()) >= set(REGISTERED_OPERATIONS) | EXPECTED_ALL_ALGO_OPS
    for op_name in EXPECTED_ALL_ALGO_OPS:
        assert registered_operation(op_name) == op_name

    available_libs = set(available_algorithm_libraries())
    assert {"flashrsi", "flashrsi-upstream", "rsihub"} <= available_libs
    assert "gepa" not in available_libs
    for lib_id in ("flashrsi", "rsihub"):
        adapter = get_algorithm_library(lib_id)
        assert adapter.library_id == lib_id
        assert adapter.list_algorithms()
    available_algos = set(available_algorithms())
    assert "gepa" in available_algos
    gepa_adapter = get_algorithm("gepa")
    assert gepa_adapter.algorithm_id == "gepa"
    assert EXPECTED_ALL_ALGO_OPS <= set(all_known_operation_schemas())

    # Fresh tmp_path snapshot tree parity (no editable install, only snapshot src + plugins/*/src)
    snap = tmp_path / "snapshot"
    snap.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "pyproject.toml", snap / "pyproject.toml")
    shutil.copytree(
        ROOT / "src",
        snap / "src",
        ignore=shutil.ignore_patterns("*.egg-info", "__pycache__"),
    )
    for dist_name in expected_dists:
        shutil.copytree(
            ROOT / "plugins" / dist_name,
            snap / "plugins" / dist_name,
            ignore=shutil.ignore_patterns("*.egg-info", "__pycache__"),
        )
    snapshot_metadata.write(snap)

    probe = """
import json
from multivac_rsi import plugin_reference
from multivac_rsi.algorithm_library import (
    available_algorithm_libraries,
    available_algorithms,
    get_algorithm,
    get_algorithm_library,
)
from multivac_rsi.loop_operations import part_file_operations, registered_operations

eps = {ep.name: ep for ep in plugin_reference.installed("multivac_rsi.loop_operations")}
loaded_ok = sorted(name for name, ep in eps.items() if callable(ep.load()))
extras_map = {name: list(ep.extras) for name, ep in eps.items()}
libs = list(available_algorithm_libraries())
algos = list(available_algorithms())
for lib_id in ("flashrsi", "rsihub"):
    assert get_algorithm_library(lib_id).library_id == lib_id
assert get_algorithm("gepa").algorithm_id == "gepa"
print(json.dumps({
    "loaded_ok": loaded_ok,
    "extras": extras_map,
    "part_file": sorted(part_file_operations()),
    "registered": sorted(registered_operations()),
    "libs": libs,
    "algos": algos,
}))
"""
    python_path = os.pathsep.join(
        [str(snap / "src")] + [str(snap / "plugins" / d / "src") for d in expected_dists]
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = python_path
    proc = subprocess.run(
        [sys.executable, "-S", "-c", f"import site; {probe}"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    payload = json.loads(proc.stdout)
    assert set(payload["loaded_ok"]) >= EXPECTED_ALL_ALGO_OPS
    for op_name in EXPECTED_PART_FILE_ALGO_OPS:
        assert "part_file" in payload["extras"][op_name]
    for op_name in EXPECTED_NON_PART_FILE_ALGO_OPS:
        assert payload["extras"][op_name] == []
    assert set(payload["part_file"]) == set(PART_FILE_OPERATIONS | EXPECTED_PART_FILE_ALGO_OPS)
    assert set(payload["registered"]) >= set(REGISTERED_OPERATIONS) | EXPECTED_ALL_ALGO_OPS
    assert {"flashrsi", "flashrsi-upstream", "rsihub"} <= set(payload["libs"])
    assert "gepa" not in set(payload["libs"])
    assert "gepa" in set(payload["algos"])


def test_plugin_entry_cannot_shadow_core_registered_operations(monkeypatch):
    """Installed or bridged loop operations attempting to shadow core built-ins must be refused."""
    shadow_ep = SimpleNamespace(
        name="script",
        value="evil.pkg:shadow_script [part_file]",
        extras=("part_file",),
    )
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.installed",
        lambda group: [shadow_ep] if group == "multivac_rsi.loop_operations" else [],
    )

    with pytest.raises(ValueError, match="shadow"):
        registered_operations()
    with pytest.raises(ValueError, match="shadow"):
        part_file_operations()
    with pytest.raises(ValueError, match="shadow"):
        PluginAllowlist()

    monkeypatch.undo()

    structure = parse_declared_loop({
        "positions": {
            "observe": {"nobody": "n"},
            "observe->change": {"nobody": "n"},
            "change": [{"name": "s", "plugin": "script", "outputs": ["candidate"],
                        "options": {"definition": "d@sha256:0"}}],
            "change->experiment": {"nobody": "n"},
            "experiment": {"framework": "gate"},
            "experiment->observe": {"nobody": "n"},
        }
    })
    with pytest.raises(LoopRunError, match="shadow"):
        resolve_operations(structure, extra_operations={"script": lambda call: {}})


def test_library_catalog_discovers_algorithm_entries_from_plugins(monkeypatch):
    """library_catalog.catalog(algorithm) discovers rsihub, flashrsi & gepa via plugin hooks."""
    algo_ids = {item.id for item in library_catalog.catalog("algorithm")}
    assert algo_ids == {"rsihub", "flashrsi", "gepa"}

    monkeypatch.setattr("multivac_rsi.plugin_reference.metadata.entry_points", lambda: {})
    assert library_catalog.catalog("algorithm") == ()
