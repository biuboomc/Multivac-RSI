"""ConnectCliExecutor + RSI_EXECUTE_MODE (primary path; mock/local only)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from rsiplat.agent_gate import AGENT_GATE_ENV
from rsiplat.compute.backends.local import LocalProcessBackend
from rsiplat.host import Host
from rsiplat.loop import InnerLoop
from rsiplat.runner.loop_exec import (
    EXECUTE_MODE_ENV,
    ConnectCliExecutor,
    HarnessExecutor,
    KernelCycleImprover,
    build_executor,
    resolve_execute_mode,
)

from conftest import make_task


def test_resolve_execute_mode(monkeypatch):
    monkeypatch.delenv(EXECUTE_MODE_ENV, raising=False)
    assert resolve_execute_mode() == "connect-cli"
    monkeypatch.setenv(EXECUTE_MODE_ENV, "connect-cli")
    assert resolve_execute_mode() == "connect-cli"
    assert resolve_execute_mode("connect") == "connect-cli"
    assert resolve_execute_mode("cli") == "connect-cli"
    with pytest.raises(ValueError, match="removed|connect-cli only"):
        resolve_execute_mode("legacy-prompt")
    monkeypatch.setenv(EXECUTE_MODE_ENV, "legacy-prompt")
    with pytest.raises(ValueError, match="removed|connect-cli only"):
        resolve_execute_mode()


def test_build_executor_always_connect_cli(monkeypatch):
    monkeypatch.delenv(EXECUTE_MODE_ENV, raising=False)
    assert isinstance(build_executor("stub"), ConnectCliExecutor)
    assert isinstance(build_executor(None), ConnectCliExecutor)
    monkeypatch.setenv(EXECUTE_MODE_ENV, "connect-cli")
    assert isinstance(build_executor("stub"), ConnectCliExecutor)
    monkeypatch.setenv(EXECUTE_MODE_ENV, "legacy-prompt")
    with pytest.raises(ValueError, match="removed|connect-cli only"):
        build_executor("stub")


def test_connect_cli_executor_one_cycle(tmp_path, monkeypatch):
    task = make_task(strict=False, train_gpu=0)
    backend = LocalProcessBackend(tmp_path / "units")
    host = Host.create(task, backend, tmp_path / "run")
    sock = host.start_agent_gate()
    monkeypatch.setenv(AGENT_GATE_ENV, str(sock))
    host.bootstrap_workplace()
    ws = host.agent_context().workspace

    improver = KernelCycleImprover(
        executor=ConnectCliExecutor(image="local:test-connect", role="env"),
        checks=(),
    )
    rep = InnerLoop(host, improver, max_steps=1).run()
    assert rep.steps == 1
    assert improver.last is not None
    assert improver.last.execution.status == "ok"
    assert (ws / ".rsi" / "connect_marker.txt").read_text(encoding="utf-8").startswith(
        "connect-cli-ok"
    )
    last = json.loads((ws / ".rsi" / "last_connect.json").read_text(encoding="utf-8"))
    assert last["execute_mode"] == "connect-cli"
    assert last["heval_requested"] is False
    assert "begin" not in json.dumps(last.get("entry") or {}).lower()
    cycles = (ws / ".rsi" / "cycles.jsonl").read_text(encoding="utf-8")
    assert any(ln.strip() for ln in cycles.splitlines())
    assert improver.last.improvement is not None
    assert improver.last.improvement.prompt
    improver.stop()
    host.close()


def test_default_improver_is_connect_cli_without_env(tmp_path, monkeypatch):
    """No RSI_EXECUTE_MODE → connect-cli; never HarnessExecutor / --prompt."""
    monkeypatch.delenv(EXECUTE_MODE_ENV, raising=False)
    monkeypatch.setenv("RSI_CONNECT_IMAGE", "local:default-mode")
    task = make_task(strict=False, train_gpu=0)
    host = Host.create(task, LocalProcessBackend(tmp_path / "u"), tmp_path / "r")
    sock = host.start_agent_gate()
    monkeypatch.setenv(AGENT_GATE_ENV, str(sock))
    host.bootstrap_workplace()
    improver = KernelCycleImprover(checks=())
    assert isinstance(improver.executor, ConnectCliExecutor)
    assert not isinstance(improver.executor, HarnessExecutor)
    assert not hasattr(improver.executor, "_run_turn_in_work")
    rep = InnerLoop(host, improver, max_steps=1).run()
    assert rep.steps == 1
    assert improver.last.execution.status == "ok"
    last = json.loads(
        (host.agent_context().workspace / ".rsi" / "last_connect.json").read_text(encoding="utf-8")
    )
    assert last["execute_mode"] == "connect-cli"
    improver.stop()
    host.close()


def test_kernel_uses_connect_via_env(tmp_path, monkeypatch):
    monkeypatch.setenv(EXECUTE_MODE_ENV, "connect-cli")
    monkeypatch.setenv("RSI_CONNECT_IMAGE", "local:env-mode")
    task = make_task(strict=False, train_gpu=0)
    host = Host.create(task, LocalProcessBackend(tmp_path / "u"), tmp_path / "r")
    sock = host.start_agent_gate()
    monkeypatch.setenv(AGENT_GATE_ENV, str(sock))
    host.bootstrap_workplace()
    improver = KernelCycleImprover(checks=())
    assert isinstance(improver.executor, ConnectCliExecutor)
    rep = InnerLoop(host, improver, max_steps=1).run()
    assert rep.steps == 1
    assert improver.last.execution.status == "ok"
    improver.stop()
    host.close()


def test_default_improver_cannot_reach_runner_prompt(monkeypatch):
    """build_executor / default KernelCycleImprover never return HarnessExecutor."""
    monkeypatch.delenv(EXECUTE_MODE_ENV, raising=False)
    ex = build_executor("stub")
    assert isinstance(ex, ConnectCliExecutor)
    improver = KernelCycleImprover("stub", checks=())
    assert isinstance(improver.executor, ConnectCliExecutor)
    # HarnessExecutor._run_turn_in_work is the --prompt stuffer; must not be on default path
    assert type(improver.executor).__name__ == "ConnectCliExecutor"
    assert not isinstance(improver.executor, HarnessExecutor)
