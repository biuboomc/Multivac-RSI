"""ConnectCliExecutor scaffold + RSI_EXECUTE_MODE (Option A: harness default)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from multivac_rsi.agent_gate import AGENT_GATE_ENV
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.host import Host
from multivac_rsi.runner.loop_exec import EXECUTE_MODE_ENV, ConnectCliExecutor, HarnessExecutor, build_executor, resolve_execute_mode

from conftest import make_task


def test_resolve_execute_mode(monkeypatch):
    monkeypatch.delenv(EXECUTE_MODE_ENV, raising=False)
    assert resolve_execute_mode() == "harness"
    monkeypatch.setenv(EXECUTE_MODE_ENV, "harness")
    assert resolve_execute_mode() == "harness"
    assert resolve_execute_mode("session") == "harness"
    monkeypatch.setenv(EXECUTE_MODE_ENV, "connect-cli")
    assert resolve_execute_mode() == "connect-cli"
    assert resolve_execute_mode("connect") == "connect-cli"
    assert resolve_execute_mode("cli") == "connect-cli"
    with pytest.raises(ValueError, match="removed|harness session"):
        resolve_execute_mode("legacy-prompt")
    monkeypatch.setenv(EXECUTE_MODE_ENV, "legacy-prompt")
    with pytest.raises(ValueError, match="removed|harness session"):
        resolve_execute_mode()


def test_build_executor_default_harness(monkeypatch):
    monkeypatch.delenv(EXECUTE_MODE_ENV, raising=False)
    assert isinstance(build_executor("double"), HarnessExecutor)
    monkeypatch.delenv("RSI_HARNESS", raising=False)
    with pytest.raises(ValueError, match="harness adapter id is required"):
        build_executor(None)
    monkeypatch.setenv(EXECUTE_MODE_ENV, "connect-cli")
    assert isinstance(build_executor("double"), ConnectCliExecutor)
    monkeypatch.setenv(EXECUTE_MODE_ENV, "legacy-prompt")
    with pytest.raises(ValueError, match="removed|harness session"):
        build_executor("double")
