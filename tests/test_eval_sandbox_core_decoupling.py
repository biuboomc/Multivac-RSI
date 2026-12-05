"""Batch 81b-1 guardrails: Harbor, Brainbox, BrowserGym & MiniCPM5 decoupling from core."""
from __future__ import annotations

import ast
import importlib
import re
import types
from pathlib import Path

import pytest

from multivac_rsi import (
    environment_runtime,
    eval_config,
    library_catalog,
    plugin_reference,
    plugin_trees,
    snapshot_metadata,
)

ROOT = Path(__file__).resolve().parents[1]
CORE_ROOT = ROOT / "src" / "multivac_rsi"

FORBIDDEN_IMPORT_RE = re.compile(
    r"(harbor|brainbox|browsergym|minicpm5"
    r"|multivac_rsi\.(harbor_runtime|harbor_environments|sandboxes|environments)"
    r"|multivac_rsi\.runtime_adapters\.minicpm5_"
    r"|multivac_rsi_evals_(harbor|frameworks|harness_support))",
    re.IGNORECASE,
)
FORBIDDEN_TOKEN_RE = re.compile(r"(harbor|brainbox|browsergym|minicpm5)", re.IGNORECASE)

# Temporary 81a-owned file (if still present on branch) + existing doc/comment-only prose files.
PROSE_AND_TEMP_ALLOWLIST = frozenset(
    {
        "src/multivac_rsi/compute/backend.py",
        "src/multivac_rsi/compute/placeholder.py",
        "src/multivac_rsi/driver_services/vllm.py",
        "src/multivac_rsi/eval_contract.py",
        "src/multivac_rsi/heval.py",
        "src/multivac_rsi/launch_readiness.py",
        "src/multivac_rsi/library_catalog.py",
        "src/multivac_rsi/plugin_reference.py",
        "src/multivac_rsi/redaction.py",
        "src/multivac_rsi/run_compare.py",
        "src/multivac_rsi/run_result.py",
    }
)


def _scan_core_ast_imports() -> list[str]:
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
                if FORBIDDEN_TOKEN_RE.search(node.name):
                    violations.append(f"{rel}:{node.lineno} {type(node).__name__} {node.name}")
            elif isinstance(node, ast.arg):
                if FORBIDDEN_TOKEN_RE.search(node.arg):
                    violations.append(f"{rel}:{node.lineno} arg {node.arg}")
            elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                if FORBIDDEN_TOKEN_RE.search(node.id):
                    violations.append(f"{rel}:{node.lineno} name {node.id}")
            elif isinstance(node, ast.Attribute):
                if FORBIDDEN_TOKEN_RE.search(node.attr):
                    violations.append(f"{rel}:{node.lineno} attr .{node.attr}")
    return violations


def _scan_core_tokens() -> list[str]:
    violations: list[str] = []
    for path in sorted(CORE_ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        if rel in PROSE_AND_TEMP_ALLOWLIST:
            continue
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            match = FORBIDDEN_TOKEN_RE.search(line)
            if match:
                violations.append(f"{rel}:{lineno} token {match.group(0)!r}")
    return violations


def test_core_ast_has_zero_eval_sandbox_imports_or_identifiers():
    assert _scan_core_ast_imports() == []


def test_core_tokens_outside_prose_allowlist_are_zero():
    assert _scan_core_tokens() == []
    for clean_rel in (
        "src/multivac_rsi/environment_runtime.py",
        "src/multivac_rsi/eval_config.py",
    ):
        text = (ROOT / clean_rel).read_text(encoding="utf-8")
        assert not FORBIDDEN_TOKEN_RE.search(text), clean_rel
    for path in sorted((CORE_ROOT / "runtime_adapters").rglob("*.py")):
        assert not FORBIDDEN_TOKEN_RE.search(path.read_text(encoding="utf-8")), path


def test_core_directories_removed_and_generic_helpers_preserved():
    for removed in ("harbor_runtime", "harbor_environments", "sandboxes", "environments"):
        assert not (CORE_ROOT / removed).exists(), f"core still has {removed}/"
    runtime_adapter_files = {p.name for p in (CORE_ROOT / "runtime_adapters").glob("*.py")}
    assert runtime_adapter_files == {"__init__.py", "merge_lora_adapter.py", "triton_atomic.py"}
    task_setup_files = {p.name for p in (CORE_ROOT / "task_setups").glob("*.py")}
    assert {"configured.py", "submission_workspace.py", "workspace_evaluation.py"} <= task_setup_files


def test_zero_forwarding_shims_raise_module_not_found():
    for module_name in (
        "multivac_rsi.harbor_runtime",
        "multivac_rsi.harbor_environments",
        "multivac_rsi.sandboxes",
        "multivac_rsi.environments",
        "multivac_rsi.runtime_adapters.minicpm5_tools",
        "multivac_rsi.runtime_adapters.minicpm5_tool_parser",
    ):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(module_name)


def test_environment_registry_dynamic_discovery_and_fail_closed(monkeypatch):
    plugin_trees.activate()
    empty = environment_runtime.default_environment_registry(discover=False)
    assert empty.names("environment") == ()

    discovered = environment_runtime.default_environment_registry(discover=True)
    assert "browsergym" in discovered.names("environment")

    orig_installed = plugin_reference.installed

    def with_eps(fake_eps):
        def _installed(group):
            if group == environment_runtime.ENVIRONMENT_ENTRY_POINT_GROUP:
                return list(fake_eps)
            return orig_installed(group)

        return _installed

    empty_ep = types.SimpleNamespace(name="  ", value="third_party:empty", load=lambda: lambda target: target)
    monkeypatch.setattr(plugin_reference, "installed", with_eps([empty_ep]))
    with pytest.raises(ValueError):
        environment_runtime.default_environment_registry()

    dup1 = types.SimpleNamespace(name="dup_env", value="third_party:a", load=lambda: lambda target: target)
    dup2 = types.SimpleNamespace(name="dup_env", value="third_party:b", load=lambda: lambda target: target)
    monkeypatch.setattr(plugin_reference, "installed", with_eps([dup1, dup2]))
    with pytest.raises(ValueError):
        environment_runtime.default_environment_registry()

    bad_ep = types.SimpleNamespace(name="bad_env", value="third_party:bad", load=lambda: 12345)
    monkeypatch.setattr(plugin_reference, "installed", with_eps([bad_ep]))
    with pytest.raises((TypeError, ValueError)):
        environment_runtime.default_environment_registry()


def test_catalog_and_eval_config_discover_browsergym_dynamically(monkeypatch):
    plugin_trees.activate()
    item = library_catalog.entry("browsergym")
    assert item.entrypoint == "registered:multivac_rsi.environments:browsergym"
    assert library_catalog.resolve_entrypoint(item) is not None
    assert any(desc.id == "browsergym" for desc in eval_config.adapter_catalog())

    orig_installed = plugin_reference.installed

    def without_envs(group):
        if group == environment_runtime.ENVIRONMENT_ENTRY_POINT_GROUP:
            return []
        return orig_installed(group)

    monkeypatch.setattr(plugin_reference, "installed", without_envs)
    assert "browsergym" not in {entry.id for entry in library_catalog.CATALOG}
    assert "browsergym" not in {desc.id for desc in eval_config.adapter_catalog()}


def test_minicpm5_tool_parser_ep_and_snapshot_metadata():
    plugin_trees.activate()
    generated = snapshot_metadata.generated_files(ROOT)
    ep_rel = (
        "plugins/multivac-rsi-evals-harness-support/src/"
        "multivac_rsi_evals_harness_support.egg-info/entry_points.txt"
    )
    assert ep_rel in generated
    assert "[multivac_rsi.tool_parsers]" in generated[ep_rel].decode("utf-8")

    matches = [ep for ep in plugin_reference.installed("multivac_rsi.tool_parsers") if ep.name == "minicpm5"]
    assert len(matches) == 1
    relpath = matches[0].load()()
    assert relpath == "multivac_rsi_evals_harness_support/tool_parsers/minicpm5_tool_parser.py"
    parser_file = ROOT / "plugins" / "multivac-rsi-evals-harness-support" / "src" / relpath
    assert parser_file.is_file()


def test_harbor_weights_stage_runtime_stages_core_and_plugin_modules(tmp_path):
    plugin_trees.activate()
    from multivac_rsi_evals_harbor import harbor_weights

    staged = harbor_weights.stage_runtime(tmp_path / "rt")
    assert (staged / "multivac_rsi" / "__init__.py").read_text(encoding="utf-8") == ""
    assert (staged / "multivac_rsi" / "compute" / "__init__.py").read_text(encoding="utf-8") == ""
    assert (staged / "multivac_rsi" / "compute" / "placeholder.py").is_file()
    assert (staged / "multivac_rsi_evals_harbor" / "__init__.py").read_text(encoding="utf-8") == ""
    for rel in (
        "harbor_runtime/__init__.py",
        "harbor_runtime/job_runner.py",
        "harbor_runtime/token_sampling_proxy.py",
        "harbor_environments/__init__.py",
        "harbor_environments/brainbox.py",
        "sandboxes/__init__.py",
        "sandboxes/brainbox.py",
    ):
        assert (staged / "multivac_rsi_evals_harbor" / rel).is_file(), rel
    manifest = harbor_weights.runtime_manifest()
    assert set(manifest) == set(harbor_weights.RUNTIME_SOURCES)
