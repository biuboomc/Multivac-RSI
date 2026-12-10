"""Batch 81a guardrails: offline & online inference decoupling, zero shims, and dynamic EPs."""
from __future__ import annotations

import ast
import importlib
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi import inference_runtime, library_catalog, plugin_reference, serve
from multivac_rsi.host import Host

ROOT = Path(__file__).resolve().parents[1]
CORE_ROOT = ROOT / "src" / "multivac_rsi"
DRIVER_SERVICES_DIR = CORE_ROOT / "driver_services"

FORBIDDEN_IMPORT_MODULES = {
    "vllm",
    "sglang",
    "lmdeploy",
    "mlx_lm",
    "tgi",
    "multivac_rsi.inferencers",
    "multivac_rsi.driver_services.vllm",
    "multivac_rsi.driver_services.sglang",
    "multivac_rsi.driver_services.vllm_bounds",
    "multivac_rsi.driver_services.vllm_bound_probe",
    "multivac_rsi.driver_services.sglang_bound_probe",
    "multivac_rsi_inferencers_builtin",
    "multivac_rsi_serving_builtin",
}

#: Temporary 81b-1-owned file still in core during Wave 4 phase 2.
AST_IMPORT_ALLOWLIST = frozenset({
    "src/multivac_rsi/runtime_adapters/minicpm5_tool_parser.py",
})

FORBIDDEN_TOKEN_RE = re.compile(r"\b(vllm|sglang|lmdeploy|mlx_lm|tgi)\b", re.IGNORECASE)

#: Narrow approved allowlist for core token occurrences:
#: - immutable historical wire/receipt literals (legacy_identifiers.py, reviewed_bounds.py:RECEIPT_SCHEMAS)
#: - temporary 81b-1-owned files (minicpm5_tool_parser.py, environments/browsergym.py)
#: - non-adapter documentation prose (library_catalog.py, framework_images.py)
TOKEN_FILE_ALLOWLIST = frozenset({
    "src/multivac_rsi/legacy_identifiers.py",
    "src/multivac_rsi/runtime_adapters/minicpm5_tool_parser.py",
    "src/multivac_rsi/environments/browsergym.py",
    "src/multivac_rsi/library_catalog.py",
    "src/multivac_rsi/framework_images.py",
})


def _is_forbidden_module(name: str) -> bool:
    for prefix in FORBIDDEN_IMPORT_MODULES:
        if name == prefix or name.startswith(prefix + "."):
            return True
    return False


def scan_core_ast_imports() -> list[str]:
    violations: list[str] = []
    for path in sorted(CORE_ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        if rel in AST_IMPORT_ALLOWLIST:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if _is_forbidden_module(alias.name):
                        violations.append(f"{rel}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if _is_forbidden_module(mod):
                    violations.append(f"{rel}:{node.lineno} from {mod} import ...")
                elif mod == "multivac_rsi":
                    for alias in node.names:
                        if alias.name == "inferencers":
                            violations.append(f"{rel}:{node.lineno} from multivac_rsi import inferencers")
                elif mod == "multivac_rsi.driver_services":
                    for alias in node.names:
                        if alias.name in {"vllm", "sglang", "vllm_bounds", "vllm_bound_probe", "sglang_bound_probe"}:
                            violations.append(f"{rel}:{node.lineno} from multivac_rsi.driver_services import {alias.name}")
    return violations


def scan_core_tokens() -> list[str]:
    violations: list[str] = []
    for path in sorted(CORE_ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        if rel in TOKEN_FILE_ALLOWLIST:
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if rel == "src/multivac_rsi/driver_services/reviewed_bounds.py" and "RECEIPT_SCHEMAS =" in line:
                continue
            match = FORBIDDEN_TOKEN_RE.search(line)
            if match:
                violations.append(f"{rel}:{lineno} token {match.group(0)!r}")
    return violations


def test_core_has_zero_forbidden_inference_or_serving_imports():
    assert scan_core_ast_imports() == []


def test_core_has_zero_forbidden_inference_or_serving_tokens():
    assert scan_core_tokens() == []


def test_zero_shims_in_core_modules_and_host():
    assert not (CORE_ROOT / "inferencers").exists()
    assert {p.name for p in DRIVER_SERVICES_DIR.glob("*.py")} == {
        "__init__.py",
        "contract.py",
        "process_identity.py",
        "reviewed_bounds.py",
    }

    for mod in (
        "multivac_rsi.inferencers",
        "multivac_rsi.inferencers.vllm",
        "multivac_rsi.driver_services.vllm",
        "multivac_rsi.driver_services.sglang",
        "multivac_rsi.driver_services.vllm_bounds",
        "multivac_rsi.driver_services.vllm_bound_probe",
        "multivac_rsi.driver_services.sglang_bound_probe",
    ):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(mod)

    for removed in ("build_vllm_serve_argv", "DEFAULT_VLLM_PORT", "DEFAULT_VLLM_BIND_HOST", "DEFAULT_VLLM_MODULE"):
        assert not hasattr(serve, removed), removed

    assert not hasattr(Host, "launch_vllm_serve")
    stub_host = SimpleNamespace(host_compute=lambda: None)
    with pytest.raises(ValueError, match="argv is required"):
        Host.launch_model_service(stub_host, "L1", weight_dir="/job/model", argv=None)


def test_inference_ep_discovery_and_fail_closed_duplicates(monkeypatch):
    empty_registry = inference_runtime.default_inference_registry(discover=False)
    assert empty_registry.names("inference") == ()

    registry = inference_runtime.default_inference_registry(discover=True)
    assert registry.names("inference") == ("llama_cpp", "lmdeploy", "mlx_lm", "sglang", "tensorrt_llm", "tgi", "vllm_batch")

    dup_eps = [
        SimpleNamespace(name="vllm_batch", value="a:reg", load=lambda: (lambda cfg: None)),
        SimpleNamespace(name="vllm_batch", value="b:reg", load=lambda: (lambda cfg: None)),
    ]
    monkeypatch.setattr(plugin_reference, "installed", lambda group: dup_eps if group == "multivac_rsi.inferencers" else [])
    with pytest.raises(ValueError, match="duplicate multivac_rsi.inferencers entry point"):
        inference_runtime.default_inference_registry(discover=True)

    blank_eps = [SimpleNamespace(name="   ", value="a:reg", load=lambda: (lambda cfg: None))]
    monkeypatch.setattr(plugin_reference, "installed", lambda group: blank_eps if group == "multivac_rsi.inferencers" else [])
    with pytest.raises(ValueError, match="non-empty string"):
        inference_runtime.default_inference_registry(discover=True)


def test_serving_eps_and_catalog_entries_resolve():
    services = {ep.name: ep for ep in plugin_reference.installed("multivac_rsi.driver_services")}
    assert {"managed-sglang", "managed-vllm"} <= set(services)
    assert services["managed-vllm"].load().__name__ == "ManagedVllmService"
    assert services["managed-sglang"].load().__name__ == "ManagedSglangService"

    bounds = {ep.name: ep for ep in plugin_reference.installed("multivac_rsi.driver_bounds")}
    assert {"declared-api-limits", "vllm-reviewed-context"} <= set(bounds)
    assert callable(bounds["vllm-reviewed-context"].load())

    for entry_id in ("lmdeploy", "mlx_lm", "sglang", "tgi", "vllm_batch"):
        item = library_catalog.entry(entry_id)
        assert library_catalog.resolve_entrypoint(item) is not None


def test_vllm_tool_parser_ep_override_and_runtime_packages(monkeypatch, tmp_path):
    from multivac_rsi.agent_driver import AgentDriverSpec
    from multivac_rsi_serving_builtin.vllm import ManagedVllmService

    image = "registry.example/vllm@sha256:" + "a" * 64
    driver = AgentDriverSpec(kind="local_serve", base_url="http://pending/v1", model="gen0")

    # Core-relative fallback (minicpm5) and built-in (qwen3_coder) -> runtime_packages() == ()
    monkeypatch.setattr(plugin_reference, "installed", lambda group: [])
    core_svc = ManagedVllmService(
        image=image, model_source=tmp_path, runtime_source_root=tmp_path,
        context=4096, output_allowance=256, ttl_s=60, tool_parser="minicpm5",
    )
    assert core_svc.runtime_packages() == ()
    builtin_svc = ManagedVllmService(
        image=image, model_source=tmp_path, runtime_source_root=tmp_path,
        context=4096, output_allowance=256, ttl_s=60, tool_parser="qwen3_coder",
    )
    assert builtin_svc.runtime_packages() == ()

    # Plugin EP override -> stages top-level package & resolves against PYTHONPATH
    ep_rel = SimpleNamespace(
        name="minicpm5",
        value="plugin:minicpm5",
        load=lambda: "multivac_rsi_evals_harness_support/tool_parsers/minicpm5_tool_parser.py",
    )
    monkeypatch.setattr(
        plugin_reference,
        "installed",
        lambda group: [ep_rel] if group == "multivac_rsi.tool_parsers" else [],
    )
    plugin_svc = ManagedVllmService(
        image=image, model_source=tmp_path, runtime_source_root=tmp_path,
        context=4096, output_allowance=256, ttl_s=60, tool_parser="minicpm5",
    )
    assert plugin_svc.runtime_packages() == ("multivac_rsi_evals_harness_support",)
    argv = plugin_svc.server_argv(
        driver=driver, weights="/job/model", adapter=None, environment={},
        runtime={"PYTHONPATH": "/job/runtime:/other"},
    )
    idx = argv.index("--tool-parser-plugin")
    assert argv[idx + 1] == "/job/runtime/multivac_rsi_evals_harness_support/tool_parsers/minicpm5_tool_parser.py"

    # Absolute path EP override -> passed as-is and runtime_packages() == ()
    ep_abs = SimpleNamespace(
        name="custom_abs",
        value="plugin:custom_abs",
        load=lambda: (lambda: "/opt/parsers/custom.py"),
    )
    monkeypatch.setattr(
        plugin_reference,
        "installed",
        lambda group: [ep_abs] if group == "multivac_rsi.tool_parsers" else [],
    )
    abs_svc = ManagedVllmService(
        image=image, model_source=tmp_path, runtime_source_root=tmp_path,
        context=4096, output_allowance=256, ttl_s=60, tool_parser="custom_abs",
    )
    assert abs_svc.runtime_packages() == ()
    argv_abs = abs_svc.server_argv(
        driver=driver, weights="/job/model", adapter=None, environment={},
        runtime={"PYTHONPATH": "/job/runtime"},
    )
    assert argv_abs[argv_abs.index("--tool-parser-plugin") + 1] == "/opt/parsers/custom.py"

    # Duplicate tool_parsers EP fails closed
    dup = [
        SimpleNamespace(name="dup_tp", value="a:tp", load=lambda: "/opt/a.py"),
        SimpleNamespace(name="dup_tp", value="b:tp", load=lambda: "/opt/b.py"),
    ]
    monkeypatch.setattr(
        plugin_reference,
        "installed",
        lambda group: dup if group == "multivac_rsi.tool_parsers" else [],
    )
    with pytest.raises(ValueError, match="duplicate multivac_rsi.tool_parsers entry point"):
        ManagedVllmService(
            image=image, model_source=tmp_path, runtime_source_root=tmp_path,
            context=4096, output_allowance=256, ttl_s=60, tool_parser="dup_tp",
        )
