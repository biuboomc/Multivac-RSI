"""Remote API request bounds from request bytes and a declared output cap."""
import json

import pytest

from rsiplat.agent_driver import AgentDriverSpec
from rsiplat.declared_driver_bounds import create


def driver(**kwargs):
    return AgentDriverSpec(kind="openai_compatible", base_url="http://provider/v1", model="glm-5.3-flash",
                           api_key_env="RSI_DRIVER_KEY", **kwargs)


def request(**changes):
    body = {"model": "glm-5.3-flash", "stream": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
            "tools": [{"type": "function", "function": {"name": "shell"}}], "max_tokens": 65536}
    body.update(changes)
    return json.dumps(body).encode()


def test_bound_is_request_bytes_plus_template_allowance_plus_requested_output():
    bound = create(driver=driver(), max_output_tokens=65536)
    caps = bound.capabilities()
    assert caps["version"] == "rsiplat.driver_bound.v1" and caps["enforced_total_tokens"] is True
    assert caps["protocols"] == ["chat_completions"]
    payload = request(max_tokens=4096)
    assert bound.bound_request("/chat/completions", payload) == len(payload) + 1024 + 2 * 32 + 4096


def test_bound_accepts_a_bounded_inline_png_and_counts_its_exact_request_bytes():
    bound = create(driver=driver(), max_output_tokens=65536)
    screenshot = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVQIHWP4z8DwHwAFgAI/ScLkYQAAAABJRU5ErkJggg=="
    payload = request(messages=[
        {"role": "system", "content": "s"},
        {"role": "user", "content": [
            {"type": "text", "text": "visual task"},
            {"type": "image_url", "image_url": {"url": screenshot, "detail": "high"}},
        ]},
    ], max_tokens=128)
    assert bound.bound_request("/chat/completions", payload) == len(payload) + 1024 + 2 * 32 + 128


@pytest.mark.parametrize("changes", [{"max_tokens": 65537}, {"max_tokens": 0}, {"n": 2}, {"store": True},
    {"model": "other"}, {"logit_bias": {}}, {"tools": [{"type": "web_search"}]},
    {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]},
    {"messages": []}])
def test_requests_outside_the_declared_bound_are_refused(changes):
    with pytest.raises(ValueError):
        create(driver=driver(), max_output_tokens=65536).bound_request("/chat/completions", request(**changes))


def test_output_allowance_must_be_explicit_and_in_the_configured_dialect():
    bound = create(driver=driver(), max_output_tokens=65536)
    body = json.loads(request())
    del body["max_tokens"]
    with pytest.raises(ValueError):
        bound.bound_request("/chat/completions", json.dumps(body).encode())
    with pytest.raises(ValueError):
        bound.bound_request("/chat/completions", request(max_completion_tokens=10))
    with pytest.raises(ValueError):
        bound.bound_request("/responses", request())


def test_duplicate_fields_and_unsupported_drivers_are_refused():
    with pytest.raises(ValueError):
        create(driver=driver(), max_output_tokens=65536).bound_request(
            "/chat/completions", b'{"model":"glm-5.3-flash","model":"glm-5.3-flash"}')
    for invalid in (0, -1, True, "65536"):
        with pytest.raises(ValueError):
            create(driver=driver(), max_output_tokens=invalid)


def responses_request(**changes):
    # What Codex sends: tools as an input item, encrypted reasoning carried back, no output field.
    body = {"model": "glm-5.3-flash", "stream": True, "store": False, "include": ["reasoning.encrypted_content"],
            "reasoning": {"effort": "low"}, "tool_choice": "auto", "parallel_tool_calls": False,
            "prompt_cache_key": "k", "text": {"verbosity": "low"}, "client_metadata": {"turn_id": "t"},
            "input": [{"type": "additional_tools", "role": "developer", "tools": [
                          {"type": "namespace", "name": "functions", "tools": [
                              {"type": "function", "name": "exec_command"}, {"type": "custom", "name": "apply_patch"}]}]},
                      {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "u"}]},
                      {"type": "function_call", "name": "exec_command", "arguments": "{}", "call_id": "c"},
                      {"type": "function_call_output", "call_id": "c", "output": "ok"},
                      {"type": "reasoning", "summary": [], "encrypted_content": "e"}]}
    body.update(changes)
    return json.dumps(body).encode()


def test_a_responses_request_without_an_allowance_is_sent_with_the_declared_cap():
    bound = create(driver=driver(api_protocol="responses", output_limit_parameter="max_output_tokens"),
                   max_output_tokens=65536)
    assert bound.capabilities()["protocols"] == ["responses"]
    with pytest.raises(ValueError):
        bound.bound_request("/responses", responses_request())
    prepared = bound.prepare_request("/responses", responses_request())
    assert json.loads(prepared)["max_output_tokens"] == 65536
    assert bound.bound_request("/responses", prepared) == len(prepared) + 1024 + 5 * 32 + 65536
    explicit = responses_request(max_output_tokens=100)
    assert bound.prepare_request("/responses", explicit) == explicit
    assert bound.bound_request("/responses", explicit) == len(explicit) + 1024 + 5 * 32 + 100


@pytest.mark.parametrize("changes", [{"max_output_tokens": 65537}, {"store": True}, {"previous_response_id": "r"},
    {"model": "other"}, {"service_tier": "priority"}, {"tools": [{"type": "web_search"}]}, {"input": []},
    {"input": [{"type": "message", "role": "user", "content": [{"type": "input_image", "image_url": "x"}]}]},
    {"input": [{"type": "additional_tools", "tools": [{"type": "namespace", "name": "n",
                                                       "tools": [{"type": "web_search"}]}]}]},
    {"input": [{"type": "web_search_call"}]}])
def test_responses_outside_the_declared_bound_are_refused(changes):
    bound = create(driver=driver(api_protocol="responses", output_limit_parameter="max_output_tokens"),
                   max_output_tokens=65536)
    with pytest.raises(ValueError):
        bound.bound_request("/responses", bound.prepare_request("/responses", responses_request(**changes)))
