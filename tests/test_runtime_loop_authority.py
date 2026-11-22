"""Configured loop choices come from authority, never edited workspace hints."""
import json
from types import SimpleNamespace

import pytest

from multivac_rsi.agent_driver import AgentDriverSpec
from multivac_rsi.agent_process import AgentProcessSpec, bind_agent_runtime_authority, configured_agent_env
from multivac_rsi.runner.main import select_loop_mode


def test_workspace_hints_cannot_select_host_loop_in_configured_runtime():
    inventory = {"run_intent": {"ownership": "host_orchestrated"}}
    assert select_loop_mode(inventory, configured_ownership="agent_owned") == "agent_owned"
    with pytest.raises(ValueError, match="agent_owned"):
        select_loop_mode(inventory, configured_ownership="host_orchestrated")


def test_frozen_stop_is_injected_without_mutating_authority_or_driver_source():
    stop = {"mode": "attempts", "min_attempts": 2, "max_attempts": 3}
    intent = {"ownership": "agent_owned", "stop": stop}
    host = SimpleNamespace(authority=SimpleNamespace(to_dict=lambda: {"run_intent": intent}),
        budget=SimpleNamespace(started_at_wall=1000,deadline_at_wall=1600))
    spec = AgentProcessSpec(harness="dsh", driver=AgentDriverSpec(kind="local_serve", base_url="http://local/v1", model="driver", api_key_env=""))
    env = configured_agent_env(spec)
    bind_agent_runtime_authority(host, env)
    runtime = json.loads(env["RSI_AGENT_RUNTIME_CONFIG"])
    assert runtime["loop_ownership"] == "agent_owned" and runtime["iteration_stop"] == stop
    assert runtime['run_deadline_at']==1600 and runtime['iteration_deadline_at'] is None
    runtime["iteration_stop"]["max_attempts"] = 100
    assert stop["max_attempts"] == 3


def test_non_agent_owned_authority_fails_before_transport():
    host = SimpleNamespace(authority=SimpleNamespace(to_dict=lambda: {"run_intent": {"ownership": "host_orchestrated"}}))
    with pytest.raises(ValueError, match="agent_owned"):
        bind_agent_runtime_authority(host, {"RSI_AGENT_RUNTIME_CONFIG": "{}"})


def test_wall_deadline_comes_from_persisted_budget_origin_not_launch_time():
    stop={'mode':'wall_time','wall_s':60,'min_attempts':1}
    host=SimpleNamespace(authority=SimpleNamespace(to_dict=lambda:{'run_intent':{'ownership':'agent_owned','stop':stop}}),
        budget=SimpleNamespace(started_at_wall=1000,deadline_at_wall=1600))
    first={'RSI_AGENT_RUNTIME_CONFIG':'{}'};second={'RSI_AGENT_RUNTIME_CONFIG':'{}'}
    bind_agent_runtime_authority(host,first);bind_agent_runtime_authority(host,second)
    assert json.loads(first['RSI_AGENT_RUNTIME_CONFIG'])['iteration_deadline_at']==1060
    assert json.loads(second['RSI_AGENT_RUNTIME_CONFIG'])['iteration_deadline_at']==1060


def test_authoritative_runtime_cannot_bootstrap_without_persisted_budget():
    host=SimpleNamespace(authority=SimpleNamespace(to_dict=lambda:{'run_intent':{'ownership':'agent_owned',
        'stop':{'mode':'agent_decides'}}}))
    with pytest.raises(ValueError,match='persisted run timing'):
        bind_agent_runtime_authority(host,{'RSI_AGENT_RUNTIME_CONFIG':'{}'})


def test_runner_uses_frozen_stop_and_never_enters_legacy_host_loop(tmp_path, monkeypatch, capsys):
    from multivac_rsi.runner.harness import HarnessCapabilities
    from multivac_rsi.runner.main import _run_harness
    (tmp_path / ".rsi").mkdir()
    (tmp_path / ".rsi/inventory.json").write_text(json.dumps({"run_intent": {"ownership": "host_orchestrated"},
        "iteration_stop": {"mode": "attempts", "max_attempts": 100, "min_attempts": 1}}))
    monkeypatch.setenv("RSI_AGENT_RUNTIME_CONFIG", json.dumps({"loop_ownership": "agent_owned",
        "iteration_stop": {"mode": "attempts", "max_attempts": 3, "min_attempts": 2},
        'run_deadline_at':1600,'iteration_deadline_at':None}))
    monkeypatch.delenv("RSI_AGENT_BASE_URL", raising=False)
    monkeypatch.delenv("RSI_AGENT_GATE", raising=False)
    fake = SimpleNamespace(capabilities=lambda: HarnessCapabilities("controlled", True),
        start=lambda **kwargs: None, stop=lambda: None)
    monkeypatch.setattr("multivac_rsi.runner.main.load_harness", lambda name: fake)
    calls = []
    def owned(harness, **kwargs):
        calls.append(kwargs["stop"].to_dict())
        assert kwargs['budget_deadline_at']==1600 and kwargs['deadline_at'] is None
        return {"stop": "attempts", "turns": 1, "completed_attempts": 3}
    monkeypatch.setattr("multivac_rsi.runner.own_loop.run_owned_session", owned)
    monkeypatch.setattr("multivac_rsi.runner.main.owned_progress_from_gate",
                        lambda: {"completed_attempts": 3, "selected_attempt_id": "agent-chosen"})
    args = SimpleNamespace(harness="controlled", session_id="one", prompt="task")
    assert _run_harness(args, tmp_path) == 0
    assert len(calls) == 1 and calls[0]["max_attempts"] == 3 and calls[0]["min_attempts"] == 2
