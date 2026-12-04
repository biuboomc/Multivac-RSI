"""Regression tests for Batch 80a: INT32_MAX poll timeout clamp, dead-file cleanup, port 8766, and runs script."""
from __future__ import annotations

import importlib
import subprocess
import sys
import time
from pathlib import Path

import pytest

from multivac_rsi import runs, runs_web
from multivac_rsi.monitoring import server as monitor_server
from multivac_rsi.plugin_reference import resolve
from multivac_rsi.runner.cli_glue import CliHarnessGlue
from multivac_rsi.runner.loop_exec import CheckSpec, run_check
from multivac_rsi.runner.turn_deadline import (
    MAX_SUBPROCESS_TIMEOUT_S,
    capped_limit,
    safe_subprocess_timeout,
)
from multivac_rsi.task_setups.workspace_evaluation import WorkspaceEvaluationTaskSetup

ROOT = Path(__file__).resolve().parents[1]


def test_safe_subprocess_timeout_clamps_below_int32_max_ms():
    assert MAX_SUBPROCESS_TIMEOUT_S == 2_147_483
    assert MAX_SUBPROCESS_TIMEOUT_S * 1000 <= 2_147_483_647
    assert safe_subprocess_timeout(None) is None
    assert safe_subprocess_timeout(60) == 60
    assert safe_subprocess_timeout(3_816_395) == 2_147_483
    assert safe_subprocess_timeout(3_816_395.5) == 2_147_483

    proc = subprocess.run(
        [sys.executable, "-c", "print('ok')"],
        timeout=safe_subprocess_timeout(3_816_395),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert proc.stdout.strip() == "ok"


def test_cli_harness_glue_invoke_with_44_day_session_deadline(tmp_path, monkeypatch):
    deadline = time.time() + 3_816_395
    monkeypatch.setenv("RSI_SESSION_DEADLINE_AT", repr(deadline))
    monkeypatch.setenv("RSI_TURN_TIMEOUT_S", "0")
    monkeypatch.setenv("RSI_HARNESS_PTY", "0")

    # capped_limit itself preserves the exact true session deadline unchanged.
    exact = capped_limit(None)
    assert exact is not None and exact > MAX_SUBPROCESS_TIMEOUT_S

    glue = CliHarnessGlue()
    glue._workdir = tmp_path
    monkeypatch.setattr(glue, "_engine_env", lambda: {})
    proc = glue.invoke([sys.executable, "-c", "print('ok')"], use_pty=False)
    assert proc.returncode == 0
    assert proc.stdout.strip() == "ok"


def test_loop_exec_run_check_with_large_timeout(tmp_path):
    res = run_check(
        CheckSpec(name="large-timeout", argv=(sys.executable, "-c", "print('ok')"), timeout_s=3_816_395.0),
        tmp_path,
    )
    assert res.ok is True
    assert res.exit_code == 0
    assert res.stdout.strip() == "ok"


def test_monitor_and_runs_web_ports_do_not_collide_and_runs_script_declared():
    assert monitor_server.DEFAULT_PORT == 8766
    assert runs_web.DEFAULT_PORT == 8765
    assert monitor_server.DEFAULT_PORT != runs_web.DEFAULT_PORT

    project_text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    scripts_block = project_text.split("[project.scripts]", 1)[1].split("\n[", 1)[0]
    scripts = {}
    for raw in scripts_block.splitlines():
        line = raw.strip()
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            scripts[k.strip()] = v.strip().strip('"\'')
    assert scripts.get("multivac-rsi-runs") == "multivac_rsi.runs:main"
    assert callable(runs.main)


def test_workspace_evaluation_preserved_and_dead_compute_modules_absent():
    (entry,) = resolve("multivac_rsi.task_setups", ["workspace-evaluation"])
    assert entry.load() is WorkspaceEvaluationTaskSetup

    for mod_name in (
        "multivac_rsi.compute.worker_identity",
        "multivac_rsi.compute.worker_identity_bootstrap",
        "multivac_rsi.compute.worker_control_ssh",
        "multivac_rsi.compute.worker_control_proxy",
    ):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(mod_name)
