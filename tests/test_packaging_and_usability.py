"""Tests for multi-arch oss-pi Dockerfile target, generic site_leak_check aliases, and storage floor hints."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import pytest

REPO = Path(__file__).resolve().parents[1]


def _load_script(rel: str, name: str):
    path = REPO / rel
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_agent_runner_dockerfile_provides_multiarch_oss_pi_target():
    text = (REPO / "docker/agent-runner/Dockerfile").read_text(encoding="utf-8")
    assert "FROM base AS oss-pi" in text
    assert "FROM base AS full" in text
    oss_pi = text.split("FROM base AS oss-pi", 1)[1].split("FROM base AS full", 1)[0]
    assert "TARGETARCH" in oss_pi
    assert "linux-x64" in oss_pi
    assert "linux-arm64" in oss_pi
    assert "@earendil-works/pi-coding-agent@" in oss_pi
    assert "/opt/harness/bin/pi --version" in oss_pi
    assert "ENV RSI_HARNESS=pi" in oss_pi


def test_site_leak_check_ignores_standard_container_gateway_aliases():
    mod = _load_script("scripts/site_leak_check.py", "site_leak_check_testmod")
    found = mod.identifying({
        "control_host": "host.docker.internal",
        "alt_podman": "host.containers.internal",
        "alt_lima": "host.lima.internal",
        "llm_gateway": "https://private-gateway.corp.example/v1",
    })
    assert "host.docker.internal" not in found
    assert "host.containers.internal" not in found
    assert "host.lima.internal" not in found
    assert "https://private-gateway.corp.example/v1" in found


def test_launch_example_storage_check_hints_site_json_override(tmp_path, monkeypatch):
    mod = _load_script("scripts/launch_example.py", "launch_example_testmod")
    monkeypatch.setattr("multivac_rsi.storage.free_bytes", lambda _p: 10 << 30)
    with pytest.raises(SystemExit) as exc:
        mod.storage_check({
            "runs_root": str(tmp_path),
            "storage": {"min_free_bytes": 300 << 30, "warn_free_bytes": 500 << 30},
        })
    msg = str(exc.value)
    assert "storage.min_free_bytes" in msg
    assert "site.json" in msg
