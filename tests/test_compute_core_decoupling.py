"""P1-B Guardrail #1 & #3: core scheduler-agnostic AST invariants and plugin discovery parity."""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

from multivac_rsi import plugin_trees, snapshot_metadata
from multivac_rsi.compute.backends import available, builtin_backends, get_backend
from multivac_rsi.compute.deployment_hooks import deployment_hook_for
from multivac_rsi.plan_compile import ExecutionMedium

ROOT = Path(__file__).resolve().parents[1]
CORE_ROOT = ROOT / "src" / "multivac_rsi"
BACKENDS_DIR = CORE_ROOT / "compute" / "backends"

FORBIDDEN_IMPORT_RE = re.compile(
    r"(rjob|mock_pjlab|multivac_rsi_runtime_rjob|brainpp|slurm|k8s|kubernetes)",
    re.IGNORECASE,
)
FORBIDDEN_IDENT_RE = re.compile(
    r"(rjob|pjlab|brainpp|rlaunch|slurm|k8s|kubernetes)",
    re.IGNORECASE,
)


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
            elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                if FORBIDDEN_IDENT_RE.search(node.id):
                    violations.append(f"{rel}:{node.lineno} name {node.id}")
            elif isinstance(node, ast.Attribute):
                if FORBIDDEN_IDENT_RE.search(node.attr):
                    violations.append(f"{rel}:{node.lineno} attr .{node.attr}")
    return violations


def test_core_ast_has_zero_scheduler_imports_or_identifiers():
    """Guardrail #1: src/multivac_rsi/ AST must contain zero scheduler imports or symbols."""
    assert _scan_core_ast_violations() == []


def test_core_backends_directory_has_no_scheduler_shims():
    """Guardrail #1: zero forwarding rjob_*.py or mock_pjlab.py shims under core backends."""
    files = {p.name for p in BACKENDS_DIR.glob("*.py")}
    assert files == {"__init__.py", "docker.py", "local.py"}
    assert not any(
        re.search(r"(rjob|pjlab|slurm|k8s|kubernetes)", name, re.IGNORECASE)
        for name in files
    )


def test_builtin_backends_are_only_local_and_docker():
    """Guardrail #1: only local and docker are built into core."""
    assert builtin_backends() == frozenset({"local", "docker"})


def test_execution_medium_contains_only_core_families():
    """Guardrail #1: ExecutionMedium enum holds only LOCAL, DOCKER, HUMAN, HOST."""
    assert {m.name for m in ExecutionMedium} == {"LOCAL", "DOCKER", "HUMAN", "HOST"}


def test_runtime_rjob_plugin_discovery_and_snapshot_parity(tmp_path):
    """Guardrail #3: plugin_trees + snapshot_metadata auto-expose runtime-rjob EPs."""
    plugin_trees.activate()
    plugin_dir = ROOT / "plugins" / "multivac-rsi-runtime-rjob"
    assert plugin_dir in plugin_trees.plugin_trees(ROOT)
    assert str(plugin_dir / "src") in sys.path

    generated = snapshot_metadata.generated_files(ROOT)
    ep_rel = "plugins/multivac-rsi-runtime-rjob/src/multivac_rsi_runtime_rjob.egg-info/entry_points.txt"
    assert ep_rel in generated
    ep_text = generated[ep_rel].decode("utf-8")
    assert "[multivac_rsi.runtimes]" in ep_text
    assert "[multivac_rsi.runtime_deployments]" in ep_text
    for expected_ep in ("rjob", "rjob-container", "rjob-gpu-render", "mock-rjob", "mock-sandbox"):
        assert f"{expected_ep} =" in ep_text

    discovered = available()
    for name in ("local", "docker", "rjob", "rjob-container", "rjob-gpu-render", "mock-rjob", "mock-sandbox"):
        assert name in discovered

    mock_rjob = get_backend("mock-rjob", root=tmp_path / "mock-rjob")
    mock_sandbox = get_backend("mock-sandbox", root=tmp_path / "mock-sandbox")
    assert mock_rjob.capabilities().name == "mock-rjob"
    assert mock_sandbox.capabilities().name == "mock-sandbox"

    hook = deployment_hook_for("rjob")
    assert hook is not None and hook.name == "rjob"
