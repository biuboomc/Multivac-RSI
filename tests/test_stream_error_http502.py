"""Tests for provider SSE error events mapping to HTTP 502 driver_upstream_failed."""
from __future__ import annotations

import base64
import json
import os
import subprocess
import time
from email.message import Message
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

import pytest

from multivac_rsi.agent_driver import (
    AgentDriverSpec,
    OpenAICompatibleDriver,
    upstream_error_facts,
)
from multivac_rsi.budget import Budget, BudgetSpec, Ledger, LedgerKind
from multivac_rsi.driver_file_bridge import SharedFileDriverBridge
from multivac_rsi.driver_proxy import DriverStreamProxy
from multivac_rsi.driver_requests import (
    DriverUpstreamStreamError,
    DriverUsageUnavailable,
)
from multivac_rsi.driver_streams import OpenAIStreamUsage
from multivac_rsi.iteration_stop import IterationStop
from multivac_rsi.runner.driver_errors import proxy_error_kind, proxy_error_kind_from_text
from multivac_rsi.runner.engines import ClaudeCodeHarness, CodexHarness
from multivac_rsi.runner.own_loop import run_owned_session


SECRET = "secret-should-not-leak"


class _ChunkedSSEResponse:
    """Minimal HTTPResponse-like stream yielding scripted byte chunks."""

    def __init__(self, chunks: list[bytes], content_type: str = "text/event-stream"):
        self._chunks = iter(chunks)
        self.headers = Message()
        self.headers["Content-Type"] = content_type

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self, _size: int = -1) -> bytes:
        return next(self._chunks, b"")


def _sse(data: dict, *, event: str | None = None) -> bytes:
    prefix = f"event: {event}\n".encode() if event is not None else b""
    return prefix + b"data: " + json.dumps(data).encode("utf-8") + b"\n\n"


def _protocol_error_chunk(protocol: str) -> bytes:
    if protocol == "messages":
        return _sse(
            {
                "type": "error",
                "error": {
                    "type": "overloaded_error",
                    "code": "egress_busy",
                    "message": SECRET,
                },
            },
            event="error",
        )
    if protocol == "responses":
        return _sse(
            {
                "type": "error",
                "code": "server_error",
                "message": SECRET,
            },
            event="error",
        )
    if protocol == "chat_completions":
        return _sse(
            {
                "error": {
                    "type": "server_error",
                    "code": "overloaded",
                    "message": SECRET,
                },
            }
        )
    raise AssertionError(protocol)


def _protocol_first_chunk(protocol: str) -> bytes:
    if protocol == "messages":
        return _sse(
            {
                "type": "message_start",
                "message": {
                    "id": "msg_1",
                    "usage": {"input_tokens": 10, "output_tokens": 0},
                },
            },
            event="message_start",
        )
    if protocol == "responses":
        return _sse(
            {"type": "response.created", "response": {"id": "resp_1"}},
            event="response.created",
        )
    if protocol == "chat_completions":
        return _sse(
            {
                "id": "chatcmpl_1",
                "choices": [{"index": 0, "delta": {"content": "hi"}}],
            }
        )
    raise AssertionError(protocol)


def _protocol_valid_stream(protocol: str) -> list[bytes]:
    if protocol == "messages":
        return [
            _protocol_first_chunk("messages"),
            _sse(
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn"},
                    "usage": {"output_tokens": 5},
                },
                event="message_delta",
            ),
            _sse({"type": "message_stop"}, event="message_stop"),
        ]
    if protocol == "responses":
        return [
            _protocol_first_chunk("responses"),
            _sse(
                {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_1",
                        "status": "completed",
                        "usage": {"input_tokens": 10, "output_tokens": 5},
                    },
                },
                event="response.completed",
            ),
        ]
    if protocol == "chat_completions":
        return [
            _protocol_first_chunk("chat_completions"),
            _sse(
                {
                    "id": "chatcmpl_1",
                    "choices": [],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                }
            ),
            b"data: [DONE]\n\n",
        ]
    raise AssertionError(protocol)


def _driver_spec(protocol: str) -> AgentDriverSpec:
    limit_param = "max_output_tokens" if protocol == "responses" else "max_tokens"
    return AgentDriverSpec(
        kind="local_serve",
        model="scripted",
        base_url="http://127.0.0.1:9/v1",
        api_protocol=protocol,
        output_limit_parameter=limit_param,
    )


def _request_payload(protocol: str) -> bytes:
    if protocol == "messages":
        body = {
            "model": "scripted",
            "stream": True,
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "hi"}],
        }
    elif protocol == "responses":
        body = {
            "model": "scripted",
            "stream": True,
            "input": "hi",
        }
    else:
        body = {
            "model": "scripted",
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        }
    return json.dumps(body).encode("utf-8")


@pytest.mark.parametrize(
    "protocol,expected_code,expected_type",
    [
        ("messages", "egress_busy", "overloaded_error"),
        ("responses", "server_error", None),
        ("chat_completions", "overloaded", "server_error"),
    ],
)
def test_stream_usage_raises_upstream_stream_error_for_all_protocols(
    protocol: str, expected_code: str, expected_type: str | None
):
    parser = OpenAIStreamUsage(protocol)
    with pytest.raises(DriverUpstreamStreamError) as exc_info:
        parser.feed(_protocol_error_chunk(protocol))
    exc = exc_info.value
    assert isinstance(exc, DriverUpstreamStreamError)
    assert not isinstance(exc, DriverUsageUnavailable)
    assert exc.provider_error_code == expected_code
    assert exc.provider_error_type == expected_type
    assert SECRET not in str(exc)
    facts = upstream_error_facts(exc)
    expected_facts = {"provider_error_code": expected_code}
    if expected_type is not None:
        expected_facts["provider_error_type"] = expected_type
    assert facts == expected_facts
    assert SECRET not in json.dumps(facts)
    with pytest.raises(DriverUsageUnavailable):
        parser.finish()


def test_stream_error_fields_are_sanitized_and_azure_or_malformed_unchanged():
    parser = OpenAIStreamUsage("messages")
    bad_payload = _sse(
        {
            "type": "error",
            "error": {
                "type": "bad type with spaces",
                "code": "x" * 65,
                "message": SECRET,
            },
        },
        event="error",
    )
    with pytest.raises(DriverUpstreamStreamError) as exc_info:
        parser.feed(bad_payload)
    assert exc_info.value.provider_error_code is None
    assert exc_info.value.provider_error_type is None
    assert SECRET not in str(exc_info.value)
    assert upstream_error_facts(exc_info.value) == {}

    # Direct construction with unsafe fields is still sanitized by upstream_error_facts.
    unsanitized = DriverUpstreamStreamError(
        "fixed",
        provider_error_code="has space",
        provider_error_type="y" * 65,
    )
    assert upstream_error_facts(unsanitized) == {}

    # Int code is accepted as short plain token; bools are dropped.
    parser_int = OpenAIStreamUsage("responses")
    with pytest.raises(DriverUpstreamStreamError) as int_exc:
        parser_int.feed(_sse({"type": "error", "code": 503, "error": {"type": True}}, event="error"))
    assert int_exc.value.provider_error_code == "503"
    assert int_exc.value.provider_error_type is None
    assert upstream_error_facts(int_exc.value) == {"provider_error_code": "503"}

    # Azure content-filter preamble remains valid in chat_completions.
    chat = OpenAIStreamUsage("chat_completions")
    chat.feed(_sse({"id": "", "choices": [], "usage": None, "prompt_filter_results": []}))
    chat.feed(_sse({"id": "c1", "choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}}))
    chat.feed(b"data: [DONE]\n\n")
    assert chat.finish()["usage"] == {"prompt_tokens": 3, "completion_tokens": 2}

    # Genuinely malformed / missing usage still raises DriverUsageUnavailable (never DriverUpstreamStreamError).
    bad_msg = OpenAIStreamUsage("messages")
    with pytest.raises(DriverUsageUnavailable) as err_msg:
        bad_msg.feed(_sse({"type": "message_start", "message": {"id": "m1"}}, event="message_start"))
    assert not isinstance(err_msg.value, DriverUpstreamStreamError)

    bad_chat = OpenAIStreamUsage("chat_completions")
    with pytest.raises(DriverUsageUnavailable) as err_json:
        bad_chat.feed(b"data: {not-json\n\n")
    assert not isinstance(err_json.value, DriverUpstreamStreamError)

    bad_resp = OpenAIStreamUsage("responses")
    with pytest.raises(DriverUsageUnavailable) as err_done:
        bad_resp.feed(_sse({"type": "response.completed", "response": {"id": "r1", "status": "completed"}}))
    assert not isinstance(err_done.value, DriverUpstreamStreamError)


@pytest.mark.parametrize(
    "protocol,expected_facts",
    [
        ("messages", {"provider_error_code": "egress_busy", "provider_error_type": "overloaded_error"}),
        ("responses", {"provider_error_code": "server_error"}),
        ("chat_completions", {"provider_error_code": "overloaded", "provider_error_type": "server_error"}),
    ],
)
def test_driver_proxy_pre_start_stream_error_returns_502_and_marks_uncertain(
    tmp_path, protocol: str, expected_facts: dict[str, str]
):
    budget = Budget(BudgetSpec(wall_s=600, llm_tokens=None), Ledger(tmp_path / "ledger.jsonl"))
    responses = iter(
        [
            _ChunkedSSEResponse([_protocol_error_chunk(protocol)]),
            _ChunkedSSEResponse(_protocol_valid_stream(protocol)),
        ]
    )
    driver = OpenAICompatibleDriver(
        _driver_spec(protocol),
        api_key="upstream-test-key",
        budget=budget,
        request_token_bound=lambda _path, _raw: 40,
        opener=lambda _req, timeout: next(responses),
    )
    failures: list[dict] = []
    with DriverStreamProxy(driver, on_failure=lambda **fields: failures.append(fields)) as proxy:
        url = proxy.base_url + driver.spec.operation
        headers = {
            "Authorization": "Bearer " + proxy.api_key,
            "Content-Type": "application/json",
        }
        with pytest.raises(HTTPError) as failed:
            urlopen(Request(url, data=_request_payload(protocol), headers=headers))
        assert failed.value.code == 502
        body = json.load(failed.value)
        assert body["error"]["type"] == "platform_driver_error"
        assert body["error"]["code"] == "driver_upstream_failed"
        assert body["error"]["scope_id"] == proxy.scope_id
        assert body["error"]["message"] == f"driver_upstream_failed scope={proxy.scope_id}"
        assert SECRET not in json.dumps(body)

        # Retry succeeds in an uncapped run and is not quarantined.
        with urlopen(Request(url, data=_request_payload(protocol), headers=headers)) as ok:
            assert ok.status == 200
            _ = ok.read()

    assert failures == [
        {
            "error_type": "DriverUpstreamStreamError",
            "http_status": None,
            "response_started": False,
            **expected_facts,
        }
    ]
    assert SECRET not in json.dumps(failures)
    uncertain = [e for e in budget.ledger.of_kind(LedgerKind.LLM_REQUEST) if e.data.get("state") == "uncertain"]
    settled = budget.ledger.of_kind(LedgerKind.LLM)
    assert len(uncertain) == 1 and len(settled) == 1
    assert budget.token_request(uncertain[0].data["request_id"]).state == "uncertain"
    assert budget.token_request(settled[0].data["request_id"]).state == "settled"


@pytest.mark.parametrize(
    "protocol,expected_facts",
    [
        ("messages", {"provider_error_code": "egress_busy", "provider_error_type": "overloaded_error"}),
        ("responses", {"provider_error_code": "server_error"}),
        ("chat_completions", {"provider_error_code": "overloaded", "provider_error_type": "server_error"}),
    ],
)
def test_driver_proxy_post_start_stream_error_closes_cleanly_and_marks_uncertain(
    tmp_path, protocol: str, expected_facts: dict[str, str]
):
    budget = Budget(BudgetSpec(wall_s=600, llm_tokens=None), Ledger(tmp_path / "ledger.jsonl"))
    first_chunk = _protocol_first_chunk(protocol)
    driver = OpenAICompatibleDriver(
        _driver_spec(protocol),
        api_key="upstream-test-key",
        budget=budget,
        request_token_bound=lambda _path, _raw: 40,
        opener=lambda _req, timeout: _ChunkedSSEResponse(
            [first_chunk, _protocol_error_chunk(protocol)]
        ),
    )
    failures: list[dict] = []
    with DriverStreamProxy(driver, on_failure=lambda **fields: failures.append(fields)) as proxy:
        url = proxy.base_url + driver.spec.operation
        req = Request(
            url,
            data=_request_payload(protocol),
            headers={
                "Authorization": "Bearer " + proxy.api_key,
                "Content-Type": "application/json",
            },
        )
        # Response headers (200) already started; proxy must close chunked stream cleanly without a second status line.
        with urlopen(req) as resp:
            assert resp.status == 200
            received = resp.read()
        assert received == first_chunk

    assert failures == [
        {
            "error_type": "DriverUpstreamStreamError",
            "http_status": None,
            "response_started": True,
            **expected_facts,
        }
    ]
    assert SECRET not in json.dumps(failures)
    uncertain = [e for e in budget.ledger.of_kind(LedgerKind.LLM_REQUEST) if e.data.get("state") == "uncertain"]
    assert len(uncertain) == 1
    assert budget.token_request(uncertain[0].data["request_id"]).state == "uncertain"
    assert budget.ledger.of_kind(LedgerKind.LLM) == []


def test_driver_proxy_malformed_sse_before_start_still_returns_400(tmp_path):
    budget = Budget(BudgetSpec(wall_s=600, llm_tokens=None), Ledger(tmp_path / "ledger.jsonl"))
    driver = OpenAICompatibleDriver(
        _driver_spec("messages"),
        api_key="upstream-test-key",
        budget=budget,
        request_token_bound=lambda _path, _raw: 40,
        opener=lambda _req, timeout: _ChunkedSSEResponse([b"data: {not-json\n\n"]),
    )
    failures: list[dict] = []
    with DriverStreamProxy(driver, on_failure=lambda **fields: failures.append(fields)) as proxy:
        req = Request(
            proxy.base_url + "/messages",
            data=_request_payload("messages"),
            headers={
                "Authorization": "Bearer " + proxy.api_key,
                "Content-Type": "application/json",
            },
        )
        with pytest.raises(HTTPError) as failed:
            urlopen(req)
        assert failed.value.code == 400
        body = json.load(failed.value)
        assert body["error"]["code"] == "driver_request_or_usage_invalid"
    assert len(failures) == 1
    assert failures[0]["code"] == "driver_request_or_usage_invalid"
    assert failures[0]["response_started"] is False


def test_shared_file_bridge_pre_start_stream_error_returns_502_and_marks_uncertain(tmp_path):
    budget = Budget(BudgetSpec(wall_s=600, llm_tokens=None), Ledger(tmp_path / "ledger.jsonl"))
    responses = iter(
        [
            _ChunkedSSEResponse([_protocol_error_chunk("messages")]),
            _ChunkedSSEResponse([b"data: {not-json\n\n"]),
        ]
    )
    driver = OpenAICompatibleDriver(
        _driver_spec("messages"),
        api_key="upstream-test-key",
        budget=budget,
        request_token_bound=lambda _path, _raw: 40,
        opener=lambda _req, timeout: next(responses),
    )
    failures: list[dict] = []
    rejections: list[dict] = []
    parent = tmp_path / "shared"
    parent.mkdir()
    bridge = SharedFileDriverBridge(
        driver,
        api_key="scoped",
        scope_id="scope-1",
        root_parent=parent,
        poll_s=0.005,
        on_failure=lambda **fields: failures.append(fields),
        on_rejection=lambda **fields: rejections.append(fields),
    )

    def send_and_wait(payload: bytes) -> dict:
        req_id = uuid4().hex
        envelope = {
            "authorization": "Bearer scoped",
            "path": "/v1/messages",
            "body_b64": base64.b64encode(payload).decode("ascii"),
        }
        tmp_file = bridge.requests / (req_id + ".partial")
        tmp_file.write_text(json.dumps(envelope), encoding="utf-8")
        os.replace(tmp_file, bridge.requests / (req_id + ".json"))
        resp_path = bridge.responses / (req_id + ".json")
        deadline = time.monotonic() + 60.0
        while not resp_path.exists():
            if time.monotonic() > deadline:
                raise TimeoutError("bridge did not write response")
            time.sleep(0.01)
        return json.loads(resp_path.read_text(encoding="utf-8"))

    with bridge:
        reply_502 = send_and_wait(_request_payload("messages"))
        reply_400 = send_and_wait(_request_payload("messages"))

    assert reply_502["status"] == 502 and reply_502["code"] == "driver_upstream_failed"
    assert failures == [
        {
            "error_type": "DriverUpstreamStreamError",
            "http_status": None,
            "response_started": False,
            "provider_error_code": "egress_busy",
            "provider_error_type": "overloaded_error",
        }
    ]
    assert SECRET not in json.dumps(failures)
    assert reply_400["status"] == 400 and reply_400["code"] == "driver_request_or_usage_invalid"
    assert len(rejections) == 1

    uncertain = [e for e in budget.ledger.of_kind(LedgerKind.LLM_REQUEST) if e.data.get("state") == "uncertain"]
    assert len(uncertain) == 2
    assert budget.token_request(uncertain[0].data["request_id"]).state == "uncertain"
    assert budget.token_request(uncertain[1].data["request_id"]).state == "uncertain"


def test_harness_error_classification_and_owned_session_retry_from_proxy_502(tmp_path, monkeypatch):
    budget = Budget(BudgetSpec(wall_s=600, llm_tokens=None), Ledger(tmp_path / "ledger.jsonl"))
    driver = OpenAICompatibleDriver(
        _driver_spec("messages"),
        api_key="upstream-test-key",
        budget=budget,
        request_token_bound=lambda _path, _raw: 40,
        opener=lambda _req, timeout: _ChunkedSSEResponse([_protocol_error_chunk("messages")]),
    )
    with DriverStreamProxy(driver) as proxy:
        req = Request(
            proxy.base_url + "/messages",
            data=_request_payload("messages"),
            headers={
                "Authorization": "Bearer " + proxy.api_key,
                "Content-Type": "application/json",
            },
        )
        with pytest.raises(HTTPError) as failed:
            urlopen(req)
        assert failed.value.code == 502
        proxy_body = json.load(failed.value)
        scope = proxy.scope_id

    # Direct classification helpers match both text-based (ClaudeCode/Codex) and JSON (DSH/Pi) envelopes.
    assert proxy_error_kind_from_text(f"API Error: 502 {proxy_body['error']['message']}", scope) == "driver_upstream_failed"
    assert proxy_error_kind({"code": "pi_ai_error", "message": json.dumps(proxy_body)}, scope) == "driver_upstream_failed"

    # ClaudeCodeHarness + CodexHarness classify proxy 502 error message and run_owned_session retries it.
    monkeypatch.setenv("RSI_DRIVER_KEY", "scoped")
    monkeypatch.setenv("RSI_ACCEPTED_PROPRIETARY_HARNESSES", "claude-code,codex")
    monkeypatch.setenv("RSI_DRIVER_PROXY_SCOPE_ID", scope)

    claude_dir = tmp_path / "claude"
    claude = ClaudeCodeHarness()
    monkeypatch.setattr(claude, "resolve_binary", lambda: "/opt/harness/bin/claude")
    claude.start(workdir=claude_dir, config={"agent_driver": _driver_spec("messages").to_dict() | {"base_url": "http://proxy:9/v1"}})

    claude_calls = []

    def claude_invoke(argv, **kwargs):
        claude_calls.append(argv)
        if len(claude_calls) <= 2:
            out = {"result": f"API Error: 502 {proxy_body['error']['message']}", "is_error": True}
            return subprocess.CompletedProcess(argv, 0, json.dumps(out) + "\n", "")
        (claude_dir / ".rsi").mkdir(exist_ok=True)
        (claude_dir / ".rsi" / "agent_next.json").write_text('{"stop": true}', encoding="utf-8")
        out = {"result": "recovered", "is_error": False}
        return subprocess.CompletedProcess(argv, 0, json.dumps(out) + "\n", "")

    monkeypatch.setattr(claude, "invoke", claude_invoke)
    waits: list[float] = []
    report = run_owned_session(
        claude,
        prompt="objective",
        workdir=claude_dir,
        session_id="agent",
        stop=IterationStop.from_mapping({"mode": "attempts", "min_attempts": 1, "max_attempts": 3}),
        progress_reader=lambda: {"completed_attempts": 0},
        driver_retries=2,
        sleep=waits.append,
    )
    assert report["stop"] == "agent" and report["turns"] == 3 and len(waits) == 2

    codex_dir = tmp_path / "codex"
    codex = CodexHarness()
    monkeypatch.setattr(codex, "resolve_binary", lambda: "/opt/harness/bin/codex")
    codex.start(workdir=codex_dir, config={"agent_driver": _driver_spec("responses").to_dict() | {"base_url": "http://proxy:9/v1"}})
    monkeypatch.setattr(
        codex,
        "invoke",
        lambda argv, **kwargs: subprocess.CompletedProcess(
            argv, 1, "", f"unexpected status 502: {proxy_body['error']['message']}"
        ),
    )
    codex_turn = codex.run_turn("hello", session_id="agent")
    assert codex_turn.status == "error" and codex_turn.error_kind == "driver_upstream_failed"


def test_responses_premature_done_maps_to_upstream_stream_error_502(tmp_path):
    parser = OpenAIStreamUsage("responses")
    with pytest.raises(DriverUpstreamStreamError) as exc_info:
        parser.feed(b"data: [DONE]\n\n")
    assert not isinstance(exc_info.value, DriverUsageUnavailable)
    assert exc_info.value.provider_error_code == "stream_incomplete"
    assert exc_info.value.provider_error_type == "upstream_stream_error"

    budget = Budget(BudgetSpec(wall_s=600, llm_tokens=None), Ledger(tmp_path / "ledger.jsonl"))
    driver = OpenAICompatibleDriver(
        _driver_spec("responses"),
        api_key="upstream-test-key",
        budget=budget,
        request_token_bound=lambda _path, _raw: 40,
        opener=lambda _req, timeout: _ChunkedSSEResponse([b"data: [DONE]\n\n"]),
    )
    failures: list[dict] = []
    with DriverStreamProxy(driver, on_failure=lambda **fields: failures.append(fields)) as proxy:
        req = Request(
            proxy.base_url + "/responses",
            data=_request_payload("responses"),
            headers={
                "Authorization": "Bearer " + proxy.api_key,
                "Content-Type": "application/json",
            },
        )
        with pytest.raises(HTTPError) as failed:
            urlopen(req)
        assert failed.value.code == 502
        body = json.load(failed.value)
        assert body["error"]["code"] == "driver_upstream_failed"
    assert len(failures) == 1
    assert failures[0]["error_type"] == "DriverUpstreamStreamError"
    assert failures[0]["provider_error_code"] == "stream_incomplete"
    assert failures[0]["response_started"] is False


def test_empty_sse_stream_maps_to_upstream_stream_error_502(tmp_path):
    budget = Budget(BudgetSpec(wall_s=600, llm_tokens=None), Ledger(tmp_path / "ledger.jsonl"))
    driver = OpenAICompatibleDriver(
        _driver_spec("responses"),
        api_key="upstream-test-key",
        budget=budget,
        request_token_bound=lambda _path, _raw: 40,
        opener=lambda _req, timeout: _ChunkedSSEResponse([]),
    )
    failures: list[dict] = []
    with DriverStreamProxy(driver, on_failure=lambda **fields: failures.append(fields)) as proxy:
        req = Request(
            proxy.base_url + "/responses",
            data=_request_payload("responses"),
            headers={
                "Authorization": "Bearer " + proxy.api_key,
                "Content-Type": "application/json",
            },
        )
        with pytest.raises(HTTPError) as failed:
            urlopen(req)
        assert failed.value.code == 502
        body = json.load(failed.value)
        assert body["error"]["code"] == "driver_upstream_failed"
    assert len(failures) == 1
    assert failures[0]["error_type"] == "DriverUpstreamStreamError"
    assert failures[0]["provider_error_code"] == "empty_stream"
