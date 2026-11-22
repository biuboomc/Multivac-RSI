"""Authenticated TCP agent gate. Unix socket behavior stays; a bare TCP port is refused."""

from __future__ import annotations

import json

import pytest

from multivac_rsi.agent_gate import (
    AGENT_GATE_ENV,
    call_gate,
    gate_endpoint_from_env,
)
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.host import Host

from conftest import make_task


def test_unset_gate_env_message(monkeypatch):
    monkeypatch.delenv(AGENT_GATE_ENV, raising=False)
    with pytest.raises(RuntimeError, match="RSI_AGENT_GATE is not set"):
        gate_endpoint_from_env()


def test_tcp_gate_rejects_missing_token_and_accepts_match(tmp_path, monkeypatch):
    monkeypatch.delenv("RSI_AGENT_GATE_TOKEN", raising=False)
    task = make_task(strict=False, train_gpu=0)
    host = Host.create(task, LocalProcessBackend(tmp_path / "units"), tmp_path / "run")
    try:
        host.start_agent_gate()
        gate = host._agent_gate
        with pytest.raises(RuntimeError, match="without a token"):
            gate.listen_tcp("tcp://127.0.0.1:0", "")
        _host, port = gate.listen_tcp("tcp://127.0.0.1:0", "sekrit-token")
        endpoint = gate.tcp_endpoint
        assert endpoint == f"tcp://{_host}:{port}"
        with pytest.raises(RuntimeError, match="RSI_AGENT_GATE_TOKEN is not set"):
            call_gate(endpoint, {"op": "ping"})
        rejected = call_gate(endpoint, {"op": "ping"}, token="wrong-token")
        assert rejected["ok"] is False
        blob = json.dumps(rejected)
        assert "sekrit-token" not in blob
        assert "wrong-token" not in blob
        ok = call_gate(endpoint, {"op": "ping"}, token="sekrit-token")
        assert ok["ok"] is True and ok["result"]["pong"] is True
        # Unix path still works without a token.
        unix = call_gate(host.agent_gate_path, {"op": "ping"})
        assert unix["ok"] is True
    finally:
        host.close()
