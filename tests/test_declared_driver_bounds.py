"""Remote API request bounds from request bytes and a declared output cap."""
import json

import pytest

from multivac_rsi.agent_driver import AgentDriverSpec
from multivac_rsi.declared_driver_bounds import create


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
    assert caps["version"] == "multivac_rsi.driver_bound.v1" and caps["enforced_total_tokens"] is True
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


# ------------------------------------------------------------------ client compatibility (opt-in)
def _judge(**changes):
    body = {"model": "glm-5.3-flash", "messages": [{"role": "user", "content": "grade this"}], "temperature": 0}
    body.update(changes)
    return json.dumps(body).encode()


def _sent(bound, payload):
    prepared = bound.prepare_request("/chat/completions", payload)
    return prepared, bound.bound_request("/chat/completions", prepared)


@pytest.mark.parametrize("payload", [_judge(), _judge(max_tokens=128), _judge(max_completion_tokens=128, response_format={"type": "json_object"})])
def test_without_the_options_a_judge_shape_is_refused_and_sent_unchanged(payload):
    bound = create(driver=driver(output_limit_parameter="max_completion_tokens"), max_output_tokens=8192)
    assert bound.prepare_request("/chat/completions", payload) == payload
    assert "fill_output_tokens" not in bound.capabilities() and "admit_response_format" not in bound.capabilities()
    with pytest.raises(ValueError):
        bound.bound_request("/chat/completions", payload)


def test_a_missing_allowance_is_filled_and_the_filled_allowance_is_what_is_counted():
    bound = create(driver=driver(output_limit_parameter="max_completion_tokens"), max_output_tokens=8192,
                   fill_output_tokens=1024)
    prepared, total = _sent(bound, _judge())
    assert json.loads(prepared)["max_completion_tokens"] == 1024
    assert total == len(prepared) + 1024 + 32 + 1024
    assert bound.capabilities()["fill_output_tokens"] == 1024


def test_the_other_output_spelling_is_renamed_with_its_value_and_still_capped():
    bound = create(driver=driver(output_limit_parameter="max_completion_tokens"), max_output_tokens=8192,
                   accept_output_alias=True)
    prepared, total = _sent(bound, _judge(max_tokens=128))
    body = json.loads(prepared)
    assert "max_tokens" not in body and body["max_completion_tokens"] == 128
    assert total == len(prepared) + 1024 + 32 + 128
    with pytest.raises(ValueError, match="cap"):
        _sent(bound, _judge(max_tokens=8193))
    # Both spellings at once stay ambiguous and are refused, never merged.
    both = _judge(max_tokens=128, max_completion_tokens=64)
    assert bound.prepare_request("/chat/completions", both) == both
    with pytest.raises(ValueError):
        bound.bound_request("/chat/completions", both)


def test_response_format_is_admitted_only_when_declared_and_only_known_types():
    plain = create(driver=driver(), max_output_tokens=8192)
    judge = create(driver=driver(), max_output_tokens=8192, admit_response_format=True)
    payload = _judge(max_tokens=300, response_format={"type": "json_object"})
    with pytest.raises(ValueError, match="outside"):
        plain.bound_request("/chat/completions", payload)
    assert judge.bound_request("/chat/completions", payload) == len(payload) + 1024 + 32 + 300
    with pytest.raises(ValueError, match="response_format"):
        judge.bound_request("/chat/completions", _judge(max_tokens=300, response_format={"type": "grammar"}))
    # Admitting response_format widens nothing else.
    with pytest.raises(ValueError):
        judge.bound_request("/chat/completions", _judge(max_tokens=300, logit_bias={}))


@pytest.mark.parametrize("options", [{"fill_output_tokens": 0}, {"fill_output_tokens": 8193}, {"fill_output_tokens": True},
                                     {"accept_output_alias": "yes"}, {"admit_response_format": 1}])
def test_malformed_compatibility_options_are_refused(options):
    with pytest.raises(ValueError):
        create(driver=driver(), max_output_tokens=8192, **options)


def test_compatibility_options_are_chat_completions_only():
    with pytest.raises(ValueError, match="chat completions only"):
        create(driver=driver(api_protocol="responses", output_limit_parameter="max_output_tokens"),
               max_output_tokens=8192, fill_output_tokens=512)


#: The items Codex 0.145 exchanges for a model whose bundled metadata supports
#: tool search (captured offline against a localhost stub, 2026-11-16): the
#: tool it offers, the model's call, and the definitions Codex found itself.
CLIENT_TOOL_SEARCH = {"type": "tool_search", "execution": "client", "description": "Searches deferred tools.",
                      "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}}
TOOL_SEARCH_CALL = {"type": "tool_search_call", "call_id": "s", "status": "completed", "execution": "client",
                    "arguments": {"query": "spawn agent", "limit": 2}}
TOOL_SEARCH_OUTPUT = {"type": "tool_search_output", "call_id": "s", "status": "completed", "execution": "client",
                      "tools": [{"type": "namespace", "name": "multi_agent_v1", "description": "d",
                                 "tools": [{"type": "function", "name": "spawn_agent", "parameters": {}}]}]}


def responses_bound():
    return create(driver=driver(api_protocol="responses", output_limit_parameter="max_output_tokens"),
                  max_output_tokens=65536)


def test_a_client_executed_tool_search_is_request_bytes_like_a_function_call():
    """codex + gpt-5.4-mini-azure was refused as "server-side tools": Codex offers
    tool_search for that slug, but runs the search itself, locally."""
    bound = responses_bound()
    body = json.loads(responses_request(max_output_tokens=100))
    body["tools"] = [{"type": "function", "name": "exec_command"}, CLIENT_TOOL_SEARCH]
    body["input"] += [TOOL_SEARCH_CALL, TOOL_SEARCH_OUTPUT]
    payload = json.dumps(body).encode()
    assert bound.bound_request("/responses", payload) == len(payload) + 1024 + 7 * 32 + 100


@pytest.mark.parametrize("change", [
    ("tools", {"type": "tool_search"}),                                    # hosted: the provider searches
    ("tools", {**CLIENT_TOOL_SEARCH, "execution": "server"}),
    ("input", {**TOOL_SEARCH_CALL, "execution": "server"}),
    ("input", {k: v for k, v in TOOL_SEARCH_OUTPUT.items() if k != "execution"}),
    ("input", {**TOOL_SEARCH_OUTPUT, "tools": [{"type": "web_search"}]}),  # a search cannot load a hosted tool
    ("input", {**TOOL_SEARCH_OUTPUT, "tools": "x"}),
])
def test_a_tool_search_the_provider_would_run_is_still_refused(change):
    field, value = change
    body = json.loads(responses_request(max_output_tokens=100))
    body.setdefault(field, []).append(value)
    with pytest.raises(ValueError, match="server-side tools are not covered"):
        responses_bound().bound_request("/responses", json.dumps(body).encode())


# ------------------------------------------------------------------ output floor and image refusal reasons
def test_a_lower_explicit_allowance_is_raised_to_the_floor_and_the_floor_is_counted():
    bound = create(driver=driver(output_limit_parameter="max_completion_tokens"), max_output_tokens=8192,
                   accept_output_alias=True, min_output_tokens=2048)
    prepared, total = _sent(bound, _judge(max_tokens=128))
    assert json.loads(prepared)["max_completion_tokens"] == 2048
    assert total == len(prepared) + 1024 + 32 + 2048
    # At or above the floor the allowance is the client's own, unchanged.
    at_floor = _judge(max_completion_tokens=4096)
    assert bound.prepare_request("/chat/completions", at_floor) == at_floor
    assert bound.capabilities()["min_output_tokens"] == 2048


def test_the_floor_applies_after_a_fill_and_never_rescues_a_refused_shape():
    bound = create(driver=driver(output_limit_parameter="max_completion_tokens"), max_output_tokens=8192,
                   fill_output_tokens=512, min_output_tokens=1024)
    prepared, _ = _sent(bound, _judge())
    assert json.loads(prepared)["max_completion_tokens"] == 1024
    # Without the alias option the other spelling is still refused, floor or not.
    other = _judge(max_tokens=128)
    assert bound.prepare_request("/chat/completions", other) == other
    with pytest.raises(ValueError, match="explicit unique output allowance"):
        bound.bound_request("/chat/completions", other)


def test_without_the_floor_a_small_allowance_is_sent_unchanged():
    bound = create(driver=driver(output_limit_parameter="max_completion_tokens"), max_output_tokens=8192)
    payload = _judge(max_completion_tokens=128)
    assert bound.prepare_request("/chat/completions", payload) == payload
    assert "min_output_tokens" not in bound.capabilities()


@pytest.mark.parametrize("floor", [0, 8193, True, "2048"])
def test_a_malformed_floor_is_refused(floor):
    with pytest.raises(ValueError, match="min_output_tokens"):
        create(driver=driver(), max_output_tokens=8192, min_output_tokens=floor)


def test_the_floor_is_chat_completions_only():
    with pytest.raises(ValueError, match="chat completions only"):
        create(driver=driver(api_protocol="responses", output_limit_parameter="max_output_tokens"),
               max_output_tokens=8192, min_output_tokens=512)


_PNG = ("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVQIHWP4z8DwHwAFgAI/ScLkYQAAAABJRU5ErkJggg==")


@pytest.mark.parametrize("url, check", [
    ("data:image/gif;base64,R0lGODlhAQABAAAAACw=", "media type image/gif is not"),
    ("data:image/jpeg;base64," + _PNG, "signature does not match"),
    ("data:image/png;base64,QUFBQUFBQUE=", "signature is not a png, jpeg or webp"),
    ("data:image/png;base64,iVBORw0KGgo", "encoding"),
])
def test_an_image_refusal_names_the_failed_check_and_never_the_content(url, check):
    bound = create(driver=driver(), max_output_tokens=65536)
    payload = request(stream=False, messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}}]}])
    with pytest.raises(ValueError) as refused:
        bound.bound_request("/chat/completions", payload)
    message = str(refused.value)
    assert message.startswith("only text or bounded inline image input is covered: image ") and check in message
    assert url.split(",", 1)[1][:8] not in message


def test_an_oversized_image_is_refused_by_size(monkeypatch):
    import multivac_rsi.declared_driver_bounds as module

    monkeypatch.setattr(module, "_MAX_INLINE_IMAGE_BYTES", 10)
    bound = create(driver=driver(), max_output_tokens=65536)
    payload = request(stream=False, messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + _PNG}}]}])
    with pytest.raises(ValueError, match="image size exceeds the inline image limit"):
        bound.bound_request("/chat/completions", payload)


def test_a_remote_image_url_keeps_the_general_refusal():
    bound = create(driver=driver(), max_output_tokens=65536)
    payload = request(stream=False, messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "https://example.org/a.png"}}]}])
    with pytest.raises(ValueError, match=r"^only text or bounded inline image input is covered$"):
        bound.bound_request("/chat/completions", payload)



def _webp_data_url(size=(64, 40)):
    """A real WebP, encoded the way DSH's read_image re-encodes a PNG it reads."""
    import base64
    import io
    from PIL import Image
    buffer = io.BytesIO()
    Image.new("RGB", size, (200, 30, 30)).save(buffer, format="WEBP", quality=80)
    return "data:image/webp;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def test_a_webp_image_is_admitted_and_charged_like_any_inline_image():
    """pkasmoke07-20261129b: DSH's read_image sent every spectrum PNG as image/webp
    (69 of 69 attachments in the 16 evaluated sessions), and this bound refused all
    16 requests, so no unit of any candidate evaluation was measured. The served
    model takes WebP; the managed Driver's reviewed bound always admitted it."""
    bound = create(driver=driver(image_input=True), max_output_tokens=65536, image_tokens_per_image=1500)
    url = _webp_data_url()
    payload = request(messages=[{"role": "user", "content": [
        {"type": "text", "text": "read the spectrum"},
        {"type": "image_url", "image_url": {"url": url}}]}], max_tokens=128)
    encoded = len(url.split(",", 1)[1])
    assert bound.bound_request("/chat/completions", payload) == len(payload) - encoded + 1500 + 1024 + 32 + 128


def test_a_webp_that_is_not_a_webp_is_refused_by_its_signature():
    bound = create(driver=driver(image_input=True), max_output_tokens=65536, image_tokens_per_image=1500)
    payload = request(messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/webp;base64," + _PNG}}]}])
    with pytest.raises(ValueError, match="signature does not match its declared media type"):
        bound.bound_request("/chat/completions", payload)


@pytest.mark.parametrize("media_type, shown", [
    ("image/gif", "image/gif"), ("image/svg+xml", "image/svg+xml"), ("image/bmp", "image/bmp")])
def test_a_refused_media_type_is_named_in_the_refusal(media_type, shown):
    """The 16 refusals of that run said "not png or jpeg" and nothing else, so the
    run's own records could not say what had been sent."""
    bound = create(driver=driver(), max_output_tokens=65536)
    payload = request(stream=False, messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:%s;base64,QUFBQQ==" % media_type}}]}])
    with pytest.raises(ValueError) as refused:
        bound.bound_request("/chat/completions", payload)
    assert ("media type %s is not png, jpeg or webp" % shown) in str(refused.value)


def test_a_messages_block_names_its_media_type_only_when_it_is_one():
    from multivac_rsi.declared_driver_bounds import _inline_image
    with pytest.raises(ValueError, match="media type image/tiff is not"):
        _inline_image("image/tiff", "QUFBQQ==", [])
    with pytest.raises(ValueError) as refused:
        _inline_image("not a type; " + "x" * 200, "QUFBQQ==", [])
    assert "media type unrecognized is not" in str(refused.value) and "xxxx" not in str(refused.value)


def test_an_animated_webp_is_refused_because_its_charge_covers_one_frame():
    import base64
    import io
    from PIL import Image
    frames = [Image.new("RGB", (32, 32), colour) for colour in ((255, 0, 0), (0, 0, 255))]
    buffer = io.BytesIO()
    frames[0].save(buffer, format="WEBP", save_all=True, append_images=frames[1:], duration=100, loop=0)
    url = "data:image/webp;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    bound = create(driver=driver(image_input=True), max_output_tokens=65536, image_tokens_per_image=1500)
    payload = request(messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}])
    with pytest.raises(ValueError, match="signature is an animated webp"):
        bound.bound_request("/chat/completions", payload)
