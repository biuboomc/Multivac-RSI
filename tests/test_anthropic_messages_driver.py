"""Anthropic Messages as a metered driver protocol, and the Claude Code harness on it."""
import json
import subprocess
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from test_driver_stream_budget import frame, gateway

from multivac_rsi.agent_driver import AgentDriverSpec, OpenAICompatibleDriver
from multivac_rsi.declared_driver_bounds import create
from multivac_rsi.driver_proxy import DriverStreamProxy
from multivac_rsi.driver_requests import DriverUsageUnavailable, openai_usage_tokens
from multivac_rsi.runner.engines import ENGINE_CLASSES, ClaudeCodeHarness

USAGE = {"input_tokens": 20, "cache_creation_input_tokens": 7, "cache_read_input_tokens": 3, "output_tokens": 1}


def messages_stream(stop=True):
    wire = (b"event: message_start\n" + frame({"type": "message_start", "message": {"id": "msg1", "usage": USAGE}})
            + frame({"type": "ping"})
            + frame({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "中文"}})
            + frame({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 9}}))
    return wire + frame({"type": "message_stop"}) if stop else wire


def spec(**changes):
    values = dict(kind="openai_compatible", base_url="http://provider/v1", model="glm-5.3-flash",
                  api_key_env="RSI_DRIVER_KEY", api_protocol="messages", output_limit_parameter="max_tokens")
    values.update(changes)
    return AgentDriverSpec(**values)


def test_messages_usage_adds_cache_counters_and_rejects_bad_ones():
    assert openai_usage_tokens({"usage": USAGE}, protocol="messages") == 31
    with pytest.raises(DriverUsageUnavailable):
        openai_usage_tokens({"usage": {"input_tokens": 1, "output_tokens": -1}}, protocol="messages")
    with pytest.raises(ValueError):
        spec(output_limit_parameter="max_completion_tokens")
    assert spec().operation == "/messages"


@pytest.mark.parametrize("size", [1, 3, 64, 4096])
def test_stream_settles_cumulative_output_once_at_every_chunk_boundary(tmp_path, size):
    gate, budget, _ = gateway(tmp_path)
    wire = messages_stream()
    output = list(gate.execute_stream(operation="/messages", payload=b"in", token_bound=60, protocol="messages",
                                      send=lambda: [wire[i:i + size] for i in range(0, len(wire), size)]))
    assert b"".join(output) == wire and budget.remaining().llm_tokens == 100 - 39


def test_stream_without_message_stop_is_uncertain(tmp_path):
    gate, budget, _ = gateway(tmp_path)
    with pytest.raises(DriverUsageUnavailable):
        list(gate.execute_stream(operation="/messages", payload=b"in", token_bound=60, protocol="messages",
                                 send=lambda: [messages_stream(stop=False)]))
    assert budget.remaining().llm_tokens == 40


def claude_request(**changes):
    body = {"model": "glm-5.3-flash", "stream": True, "max_tokens": 32000, "metadata": {"user_id": "u"},
            "system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}],
            "tools": [{"name": "Bash", "description": "d", "input_schema": {"type": "object"}}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "u"}]},
                         {"role": "assistant", "content": [{"type": "thinking", "thinking": "t", "signature": "x"},
                                                           {"type": "tool_use", "id": "1", "name": "Bash", "input": {}}]},
                         {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "1", "content": "ok"}]}]}
    body.update(changes)
    return json.dumps(body).encode()


def test_messages_bound_covers_client_tools_and_refuses_server_tools_and_images():
    bound = create(driver=spec(), max_output_tokens=65536)
    assert bound.capabilities()["protocols"] == ["messages"]
    payload = claude_request()
    assert bound.bound_request("/messages", payload) == len(payload) + 1024 + 3 * 32 + 32000
    effort = claude_request(output_config={"effort": "high"})
    assert bound.bound_request("/messages", effort) == len(effort) + 1024 + 3 * 32 + 32000
    for bad in (claude_request(max_tokens=70000), claude_request(tools=[{"type": "web_search_20250305", "name": "w"}]),
                claude_request(messages=[{"role": "user", "content": [{"type": "image", "source": {}}]}]),
                claude_request(context_management={}), claude_request(model="other"),
                claude_request(output_config={"effort": "high", "format": {}})):
        with pytest.raises(ValueError):
            bound.bound_request("/messages", bad)


def test_proxy_meters_streamed_and_unstreamed_messages(tmp_path, monkeypatch):
    _, budget, _ = gateway(tmp_path, 400)
    driver = OpenAICompatibleDriver(spec(kind="local_serve", api_key_env=""), budget=budget,
                                    request_token_bound=lambda path, raw: 60)
    sent = []
    monkeypatch.setattr(driver, "_send_stream_request", lambda path, raw: (sent.append(path), iter([messages_stream()]))[1])
    monkeypatch.setattr(driver, "_send_request", lambda path, raw: (sent.append(path), {"type": "message", "usage": USAGE,
        "content": [{"type": "text", "text": "OK"}]})[1])
    with DriverStreamProxy(driver) as proxy:
        def post(body):
            return urlopen(Request(proxy.base_url + "/messages?beta=true", data=json.dumps(body).encode(),
                                   headers={"Authorization": "Bearer " + proxy.api_key, "Content-Type": "application/json"}),
                           timeout=5).read()
        assert post({"model": "glm-5.3-flash", "stream": True, "max_tokens": 8, "messages": []}) == messages_stream()
        assert json.loads(post({"model": "glm-5.3-flash", "max_tokens": 8, "messages": []}))["content"][0]["text"] == "OK"
        with pytest.raises(HTTPError) as error:
            urlopen(Request(proxy.base_url + "/chat/completions", data=b"{}",
                            headers={"Authorization": "Bearer " + proxy.api_key}), timeout=5)
        assert error.value.code == 404
    assert sent == ["/messages", "/messages"] and budget.remaining().llm_tokens == 400 - 39 - 31


def test_messages_driver_sends_anthropic_authentication():
    headers = OpenAICompatibleDriver(spec(), api_key="k")._auth_headers()
    assert headers == {"Authorization": "Bearer k", "x-api-key": "k", "anthropic-version": "2023-06-01"}
    assert OpenAICompatibleDriver(spec(api_protocol="chat_completions"), api_key="k")._auth_headers() == {
        "Authorization": "Bearer k"}


def test_claude_code_pins_every_model_alias_and_resumes_its_session(tmp_path, monkeypatch):
    assert ENGINE_CLASSES["claude-code"] is ClaudeCodeHarness
    monkeypatch.setenv("RSI_DRIVER_KEY", "scoped")
    monkeypatch.setenv("RSI_ACCEPTED_PROPRIETARY_HARNESSES", "claude-code")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "must-not-leak")
    harness = ClaudeCodeHarness()
    monkeypatch.setattr(harness, "resolve_binary", lambda: "/opt/harness/bin/claude")
    harness.start(workdir=tmp_path, config={"agent_driver": spec(base_url="http://proxy:9/v1").to_dict()})
    calls = []
    def invoke(argv, **kwargs):
        calls.append((list(argv), harness._engine_env(), kwargs.get("stdin_text")))
        return subprocess.CompletedProcess(argv, 0, json.dumps({"result": "done", "is_error": False}) + "\n", "")
    monkeypatch.setattr(harness, "invoke", invoke)
    first = harness.run_turn("hello", session_id="agent")
    argv, env, stdin_text = calls[0]
    assert first.status == "ok" and first.messages[-1].content == "done"
    assert argv[argv.index("--session-id") + 1] == harness._session_uuid("agent")
    # The prompt reaches the CLI on stdin, so no process in the sandbox shows it.
    assert stdin_text == "hello" and "hello" not in argv
    assert env["ANTHROPIC_BASE_URL"] == "http://proxy:9" and env["ANTHROPIC_AUTH_TOKEN"] == "scoped"
    assert "ANTHROPIC_API_KEY" not in env
    assert {env[k] for k in ("ANTHROPIC_MODEL", "ANTHROPIC_SMALL_FAST_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL",
                             "ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL",
                             "CLAUDE_CODE_SUBAGENT_MODEL")} == {"glm-5.3-flash"}
    transcript = tmp_path / ".home/.claude/projects/-work" / (harness._session_uuid("agent") + ".jsonl")
    transcript.parent.mkdir(parents=True)
    transcript.write_text("{}\n")
    harness.run_turn("again", session_id="agent")
    assert "--resume" in calls[1][0] and [s.label for s in harness.trace_sources("agent")] == ["native/session.jsonl"]


def test_claude_code_settings_come_from_configuration(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_DRIVER_KEY", "scoped")
    monkeypatch.setenv("RSI_ACCEPTED_PROPRIETARY_HARNESSES", "claude-code")
    monkeypatch.setenv("RSI_HARNESS_SETTINGS", json.dumps({"skipWebFetchPreflight": True,
                                                               "permissions": {"deny": ["WebSearch"]}}))
    ClaudeCodeHarness().start(workdir=tmp_path / "a", config={"agent_driver": spec().to_dict()})
    settings = json.loads((tmp_path / "a/.home/.claude/settings.json").read_text())
    assert settings == {"skipWebFetchPreflight": True, "permissions": {"deny": ["WebSearch"]}}
    monkeypatch.delenv("RSI_HARNESS_SETTINGS")
    ClaudeCodeHarness().start(workdir=tmp_path / "b", config={"agent_driver": spec().to_dict()})
    assert not (tmp_path / "b/.home/.claude/settings.json").exists()
    monkeypatch.setenv("RSI_HARNESS_SETTINGS", "[]")
    with pytest.raises(ValueError, match="JSON object"):
        ClaudeCodeHarness().start(workdir=tmp_path / "c", config={"agent_driver": spec().to_dict()})


def test_claude_code_refuses_a_non_messages_driver(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_DRIVER_KEY", "scoped")
    monkeypatch.setenv("RSI_ACCEPTED_PROPRIETARY_HARNESSES", "claude-code")
    harness = ClaudeCodeHarness()
    monkeypatch.setattr(harness, "resolve_binary", lambda: "/opt/harness/bin/claude")
    harness.start(workdir=tmp_path, config={"agent_driver": spec(api_protocol="chat_completions").to_dict()})
    result = harness.run_turn("hello", session_id="agent")
    assert result.status == "error" and "api_protocol=messages" in result.error


def test_claude_code_declares_its_licence_trace_export_and_proxy_routing(tmp_path, monkeypatch):
    from multivac_rsi.runner.engines import ClaudeCodeHarness, routes_driver_proxy
    caps = ClaudeCodeHarness().capabilities()
    assert caps.native_trace_export and not caps.open_source
    monkeypatch.setenv("RSI_ACCEPTED_PROPRIETARY_HARNESSES", "codex")
    with pytest.raises(ValueError, match="not open source"):
        ClaudeCodeHarness().start(workdir=tmp_path, config={})
    assert routes_driver_proxy("claude-code") and routes_driver_proxy("dsh") and routes_driver_proxy("codex")
    # ``opencode`` stood here as a routed=False example until 2026-11-05, when it
    # and ``pi`` became routed: a leased worker cannot reach the configured
    # gateway directly, so an unrouted engine could not reach a model at all.
    # A name the registry does not have is the case this line is really about.
    assert routes_driver_proxy("opencode") and routes_driver_proxy("pi")
    assert not routes_driver_proxy("unknown")


def test_claude_code_turn_ending_on_a_scoped_proxy_failure_is_retryable(tmp_path, monkeypatch):
    from multivac_rsi.runner.driver_errors import proxy_error_kind_from_text
    scope = "ab" * 16
    monkeypatch.setenv("RSI_DRIVER_KEY", "scoped")
    monkeypatch.setenv("RSI_ACCEPTED_PROPRIETARY_HARNESSES", "claude-code")
    monkeypatch.setenv("RSI_DRIVER_PROXY_SCOPE_ID", scope)
    harness = ClaudeCodeHarness()
    monkeypatch.setattr(harness, "resolve_binary", lambda: "/opt/harness/bin/claude")
    harness.start(workdir=tmp_path, config={"agent_driver": spec(base_url="http://proxy:9/v1").to_dict()})
    def invoke(argv, **kwargs):
        body = {"result": f"API Error: 502 driver_upstream_failed scope={scope}", "is_error": True}
        return subprocess.CompletedProcess(argv, 0, json.dumps(body) + "\n", "")
    monkeypatch.setattr(harness, "invoke", invoke)
    result = harness.run_turn("hello", session_id="agent")
    assert result.status == "error" and result.error_kind == "driver_upstream_failed"
    assert proxy_error_kind_from_text(f"driver_upstream_failed scope={'cd' * 16}", scope) is None
    assert proxy_error_kind_from_text("driver_upstream_failed", scope) is None
    assert proxy_error_kind_from_text(f"budget_exhausted scope={scope} driver_upstream_failed scope={scope}", scope) is None
