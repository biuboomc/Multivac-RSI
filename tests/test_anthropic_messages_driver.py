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


def test_the_proxy_drops_only_a_thinking_block_whose_signature_is_empty(tmp_path, monkeypatch):
    """A block this gateway made, and then refuses, is removed before it is sent.

    Measured on run ``tasr26smk04-20261123a``: the fifth reply carried a
    ``thinking`` block with one character of text, an empty ``signature`` and
    ``thinking_tokens`` 0 in the same receipt. Claude Code stores it as part of
    the assistant turn and resends it, and the gateway then refuses the request
    it produced -- 400 ``invalid_request_format``, 58 times in a row over an
    hour, because the history only grows. The same history with that block
    dropped is answered 200, so the request-side edit is the whole fix.

    Narrow on purpose: an empty signature only, the turn must keep another
    block, and a request with nothing to drop is forwarded byte for byte.
    """
    _, budget, _ = gateway(tmp_path, 4000)
    driver = OpenAICompatibleDriver(spec(kind="local_serve", api_key_env=""), budget=budget,
                                    request_token_bound=lambda path, raw: 60)
    sent = []
    monkeypatch.setattr(driver, "_send_stream_request",
                        lambda path, raw: (sent.append(raw), iter([messages_stream()]))[1])
    monkeypatch.setattr(driver, "_send_request",
                        lambda path, raw: (sent.append(raw), {"type": "message", "usage": USAGE,
                                                              "content": [{"type": "text", "text": "OK"}]})[1])
    events = []
    unsigned = json.loads(claude_request())
    unsigned["messages"][1]["content"][0]["signature"] = ""
    with DriverStreamProxy(driver, on_request_edit=lambda **fields: events.append(fields)) as proxy:
        def post(body):
            return urlopen(Request(proxy.base_url + "/messages?beta=true", data=body,
                                   headers={"Authorization": "Bearer " + proxy.api_key,
                                            "Content-Type": "application/json"}), timeout=5).read()
        post(json.dumps(unsigned).encode())
        post(json.dumps({**unsigned, "stream": False}).encode())
        signed = claude_request()
        post(signed)

    forwarded = [json.loads(raw) for raw in sent]
    # The empty-signature block is gone on both the streamed and the plain path.
    for request in forwarded[:2]:
        assert [block["type"] for block in request["messages"][1]["content"]] == ["tool_use"]
    # Nothing else moved: the request equals the original minus exactly that block.
    expected = json.loads(json.dumps(unsigned))
    expected["messages"][1]["content"] = expected["messages"][1]["content"][1:]
    assert forwarded[0] == expected
    assert forwarded[1] == {**expected, "stream": False}
    # A signed block is not our business, so those bytes are never rewritten.
    assert sent[2] == signed
    assert [(e["roles"], e["found_blocks"], e["dropped_blocks"], e["kept_blocks"],
             e["thinking_chars_total"], e["first_message_index"], e["last_message_index"])
            for e in events] == [(["assistant"], 1, 1, 0, 1, 1, 1)] * 2


def test_an_unsigned_thinking_block_alone_in_its_turn_is_left_for_the_provider(tmp_path, monkeypatch):
    """Dropping it would send an empty content list, which is a different refusal.

    So the narrow rule declines, and still journals the block it found: a
    refusal nobody can count is how #4 cost an hour.
    """
    _, budget, _ = gateway(tmp_path, 4000)
    driver = OpenAICompatibleDriver(spec(kind="local_serve", api_key_env=""), budget=budget,
                                    request_token_bound=lambda path, raw: 60)
    sent = []
    monkeypatch.setattr(driver, "_send_stream_request",
                        lambda path, raw: (sent.append(raw), iter([messages_stream()]))[1])
    events = []
    body = json.loads(claude_request())
    body["messages"][1]["content"] = [{"type": "thinking", "thinking": "t", "signature": ""}]
    raw = json.dumps(body).encode()
    with DriverStreamProxy(driver, on_request_edit=lambda **fields: events.append(fields)) as proxy:
        urlopen(Request(proxy.base_url + "/messages", data=raw,
                        headers={"Authorization": "Bearer " + proxy.api_key,
                                 "Content-Type": "application/json"}), timeout=5).read()
    assert sent == [raw]
    assert [(e["found_blocks"], e["dropped_blocks"], e["kept_blocks"], e["reasons"])
            for e in events] == [(1, 0, 1, ["turn_would_be_empty"])]


def test_a_payload_json_cannot_round_trip_is_left_to_the_platform_guard(tmp_path, monkeypatch):
    """``NaN`` parses and will not re-serialize, so the edit stands down.

    ``json.loads`` accepts ``NaN`` and ``Infinity``; a strict ``json.dumps``
    refuses them, so the edit used to raise
    ``Out of range float values are not JSON compliant`` and surface as
    ``driver_request_or_usage_invalid``. Measured while reviewing fix-k: such a
    request was never forwardable anyway -- ``agent_driver.py`` refuses
    non-finite driver request JSON on purpose -- so the edit was not turning a
    good request into a refusal; it was answering for a guard that already
    exists and naming the wrong cause. Now the edit hands back the original
    bytes, the dedicated guard is what refuses, and the blocks found are
    journaled as *not* dropped: a row claiming ``dropped`` while the block is
    still on the wire would be worse than no row, since being countable is the
    whole point of these rows.
    """
    from multivac_rsi.driver_proxy import _unsigned_thinking_edit
    body = json.loads(claude_request())
    body["messages"][1]["content"][0]["signature"] = ""
    body["temperature"] = float("nan")
    raw = json.dumps(body).encode()
    assert b"NaN" in raw

    class OnlyASpec:
        spec = spec()
    out, records = _unsigned_thinking_edit(OnlyASpec(), raw)
    assert out is raw  # the same object, not an equal copy
    assert [(r["found_blocks"], r["dropped_blocks"], r["kept_blocks"], r["reasons"])
            for r in records] == [(1, 0, 1, ["payload_not_serializable"])]

    _, budget, _ = gateway(tmp_path, 4000)
    driver = OpenAICompatibleDriver(spec(kind="local_serve", api_key_env=""), budget=budget,
                                    request_token_bound=lambda path, rawbytes: 60)
    monkeypatch.setattr(driver, "_send_stream_request",
                        lambda path, rawbytes: iter([messages_stream()]))
    failures = []
    with DriverStreamProxy(driver, on_failure=lambda **fields: failures.append(fields)) as proxy:
        with pytest.raises(HTTPError) as error:
            urlopen(Request(proxy.base_url + "/messages", data=raw,
                            headers={"Authorization": "Bearer " + proxy.api_key,
                                     "Content-Type": "application/json"}), timeout=5)
        assert error.value.code == 400
    assert [f["reason"] for f in failures] == ["nonfinite driver request JSON value"]


def test_only_an_assistant_turn_is_edited(tmp_path, monkeypatch):
    """A thinking block belongs to an assistant turn, so only those are read.

    The provider refuses one in a user turn anyway, and leaving it alone keeps
    the code no wider than what it says it does.
    """
    _, budget, _ = gateway(tmp_path, 4000)
    driver = OpenAICompatibleDriver(spec(kind="local_serve", api_key_env=""), budget=budget,
                                    request_token_bound=lambda path, raw: 60)
    sent = []
    monkeypatch.setattr(driver, "_send_stream_request",
                        lambda path, raw: (sent.append(raw), iter([messages_stream()]))[1])
    events = []
    body = json.loads(claude_request())
    body["messages"][0]["content"] = [{"type": "thinking", "thinking": "t", "signature": ""},
                                      {"type": "text", "text": "u"}]
    body["messages"][1]["content"][0]["signature"] = "x"
    raw = json.dumps(body).encode()
    with DriverStreamProxy(driver, on_request_edit=lambda **fields: events.append(fields)) as proxy:
        urlopen(Request(proxy.base_url + "/messages", data=raw,
                        headers={"Authorization": "Bearer " + proxy.api_key,
                                 "Content-Type": "application/json"}), timeout=5).read()
    assert sent == [raw] and events == []


def test_one_request_journals_one_event_however_many_blocks_it_drops(tmp_path, monkeypatch):
    """One event per request, not one per block: the count grows, the rows do not.

    The gateway returns such a block on nearly every reply, and a harness
    resends every one it has accumulated, so the blocks in a single request
    grow with the conversation rather than staying at one. Measured 2026-11-24
    on ``tasr26smk04-20261124a``: 343 blocks over about 29 settled calls, the
    per-request count climbing 1, 2, 3, ... 19. A row per block therefore makes
    the journal grow with the square of the conversation -- a formal run of 30
    attempts would write hundreds of thousands of rows and slow every reader of
    the journal, the console and a watcher included -- while saying nothing a
    sum does not. So one request contributes one row carrying the totals.
    """
    _, budget, _ = gateway(tmp_path, 4000)
    driver = OpenAICompatibleDriver(spec(kind="local_serve", api_key_env=""), budget=budget,
                                    request_token_bound=lambda path, raw: 60)
    sent = []
    monkeypatch.setattr(driver, "_send_stream_request",
                        lambda path, raw: (sent.append(raw), iter([messages_stream()]))[1])
    events = []
    body = json.loads(claude_request())
    # Two unsigned blocks in one turn and a third in a later turn, so the row
    # has to sum across turns and not just within one; each turn keeps a block
    # of its own, so neither is the "would be emptied" case.
    body["messages"][1]["content"] = [{"type": "thinking", "thinking": "a", "signature": ""},
                                      {"type": "thinking", "thinking": "bb", "signature": ""},
                                      body["messages"][1]["content"][1]]
    body["messages"].append({"role": "assistant",
                             "content": [{"type": "thinking", "thinking": "ccc", "signature": ""},
                                         {"type": "text", "text": "done"}]})
    raw = json.dumps(body).encode()
    with DriverStreamProxy(driver, on_request_edit=lambda **fields: events.append(fields)) as proxy:
        urlopen(Request(proxy.base_url + "/messages", data=raw,
                        headers={"Authorization": "Bearer " + proxy.api_key,
                                 "Content-Type": "application/json"}), timeout=5).read()

    # Exactly one row for the request, and it counts instead of repeating.
    assert len(events) == 1
    assert events[0]["dropped_blocks"] == 3
    assert events[0]["found_blocks"] == 3
    assert events[0]["kept_blocks"] == 0
    assert events[0]["thinking_chars_total"] == 1 + 2 + 3
    assert events[0]["roles"] == ["assistant"]
    assert (events[0]["first_message_index"], events[0]["last_message_index"]) == (1, 3)
    # And all three blocks really left the request.
    forwarded = json.loads(sent[0])
    assert [block["type"] for block in forwarded["messages"][1]["content"]] == ["tool_use"]
    assert [block["type"] for block in forwarded["messages"][3]["content"]] == ["text"]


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
