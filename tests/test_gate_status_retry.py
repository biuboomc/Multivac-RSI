"""The worker's read of evaluation progress survives a dropped gate connection."""

import pytest

import multivac_rsi.agent_gate as agent_gate
from multivac_rsi.agent_gate import GateNoReply
from multivac_rsi.runner.main import owned_progress_from_gate


def _gate(monkeypatch, replies):
    calls = []

    def call_gate(endpoint, request, **kwargs):
        calls.append(request["op"])
        reply = replies[min(len(calls), len(replies)) - 1]
        if isinstance(reply, BaseException):
            raise reply
        return reply

    monkeypatch.setattr(agent_gate, "call_gate", call_gate)
    monkeypatch.setattr(agent_gate, "gate_endpoint_from_env", lambda: "tcp://gate:1")
    monkeypatch.setattr("multivac_rsi.runner.main.time.sleep", lambda s: None)
    return calls


def test_dropped_connections_are_retried_within_the_bound(monkeypatch):
    monkeypatch.setenv("RSI_GATE_STATUS_RETRIES", "3")
    calls = _gate(monkeypatch, [GateNoReply("empty response from agent gate"), ConnectionResetError(104, "reset"),
                                {"ok": True, "result": {"completed_attempts": 2}}])
    assert owned_progress_from_gate() == {"completed_attempts": 2}
    assert calls == ["eval.status"] * 3


def test_retries_end_with_the_last_error(monkeypatch):
    monkeypatch.setenv("RSI_GATE_STATUS_RETRIES", "2")
    calls = _gate(monkeypatch, [GateNoReply("empty response from agent gate")])
    with pytest.raises(GateNoReply):
        owned_progress_from_gate()
    assert len(calls) == 3


def test_default_is_a_strict_single_read(monkeypatch):
    monkeypatch.delenv("RSI_GATE_STATUS_RETRIES", raising=False)
    calls = _gate(monkeypatch, [TimeoutError("timed out")])
    with pytest.raises(TimeoutError):
        owned_progress_from_gate()
    assert len(calls) == 1


def test_a_refused_read_is_not_retried(monkeypatch):
    monkeypatch.setenv("RSI_GATE_STATUS_RETRIES", "5")
    calls = _gate(monkeypatch, [{"ok": False, "error": {"type": "PermissionError"}}])
    with pytest.raises(RuntimeError, match="authoritative evaluation progress"):
        owned_progress_from_gate()
    assert len(calls) == 1
