"""Image input end to end: driver declaration, per-image bound cost, adapter switches.

The declared driver bound admits bounded inline PNG/JPEG/WebP images on all three
protocols and charges each one a declared per-image token ceiling instead of
its encoded bytes, once per request that carries it. A driver declares that
its model takes images; adapters with an image tool switch it on from that
declaration and nothing else.
"""
import base64
import json
import struct
import zlib

import pytest

from multivac_rsi.agent_driver import AgentDriverSpec, driver_env
from multivac_rsi.declared_driver_bounds import create


def png(width=4, height=3):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = b"".join(b"\x00" + b"\x00\x00\x00" * width for _ in range(height))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


JPEG = bytes.fromhex("ffd8ffe000104a46494600010100000100010000ffc0000b080002000301011100ffd9")
ENCODED = base64.b64encode(png()).decode()
DATA_URL = "data:image/png;base64," + ENCODED


def driver(protocol="chat_completions", **kwargs):
    parameter = {"responses": "max_output_tokens"}.get(protocol, "max_tokens")
    return AgentDriverSpec(kind="openai_compatible", base_url="http://provider/v1", model="vision-model",
                           api_key_env="RSI_DRIVER_KEY", api_protocol=protocol,
                           output_limit_parameter=parameter, **kwargs)


def bound(protocol="chat_completions", tokens=5120, **kwargs):
    return create(driver=driver(protocol, **kwargs), max_output_tokens=4096, image_tokens_per_image=tokens)


def chat(*parts, history=0):
    content = [{"type": "text", "text": "what is printed?"}, *parts]
    messages = [{"role": "user", "content": content}] * (history + 1)
    return json.dumps({"model": "vision-model", "messages": messages, "max_tokens": 64}).encode()


def chat_image(url=DATA_URL):
    return {"type": "image_url", "image_url": {"url": url}}


def messages(content, system=None):
    body = {"model": "vision-model", "max_tokens": 64, "messages": [{"role": "user", "content": content}]}
    if system is not None:
        body["system"] = system
    return json.dumps(body).encode()


def anthropic_image(data=ENCODED, media_type="image/png", **extra):
    return {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}, **extra}


def responses(items):
    return json.dumps({"model": "vision-model", "max_output_tokens": 64, "input": items}).encode()


# -- the per-image cost replaces the image's bytes ----------------------------

def test_chat_image_is_charged_the_declared_ceiling_not_its_bytes():
    payload = chat(chat_image())
    assert bound().bound_request("/chat/completions", payload) == (
        len(payload) - len(ENCODED) + 5120 + 1024 + 1 * 32 + 64)


def test_without_a_declared_ceiling_chat_keeps_the_byte_charge():
    payload = chat(chat_image())
    legacy = create(driver=driver(), max_output_tokens=4096)
    assert legacy.bound_request("/chat/completions", payload) == len(payload) + 1024 + 32 + 64
    assert "image_tokens_per_image" not in legacy.capabilities()
    assert bound().capabilities()["image_tokens_per_image"] == 5120


def test_an_image_still_in_the_history_is_charged_on_every_request_that_resends_it():
    once, thrice = chat(chat_image()), chat(chat_image(), history=2)
    b = bound()
    assert b.bound_request("/chat/completions", thrice) == (
        len(thrice) - 3 * len(ENCODED) + 3 * 5120 + 1024 + 3 * 32 + 64)
    assert b.bound_request("/chat/completions", thrice) > b.bound_request("/chat/completions", once)


def test_a_large_image_costs_less_than_its_bytes_but_never_less_than_the_ceiling():
    big = base64.b64encode(png(600, 400)).decode()
    payload = chat(chat_image("data:image/png;base64," + big))
    charged = bound(tokens=7).bound_request("/chat/completions", payload)
    assert charged == len(payload) - len(big) + 7 + 1024 + 32 + 64


def test_messages_images_are_admitted_in_content_and_tool_results_and_charged():
    content = [anthropic_image(cache_control={"type": "ephemeral"}),
               {"type": "tool_result", "tool_use_id": "t", "content": [anthropic_image()]},
               {"type": "text", "text": "which buffer?"}]
    payload = messages(content)
    assert bound("messages").bound_request("/messages", payload) == (
        len(payload) - 2 * len(ENCODED) + 2 * 5120 + 1024 + 32 + 64)


def test_messages_jpeg_is_admitted_with_its_own_media_type():
    data = base64.b64encode(JPEG).decode()
    payload = messages([anthropic_image(data, "image/jpeg")])
    assert bound("messages").bound_request("/messages", payload) == len(payload) - len(data) + 5120 + 1024 + 32 + 64


def test_responses_images_are_admitted_in_messages_and_tool_outputs_and_charged():
    items = [{"type": "message", "role": "user",
              "content": [{"type": "input_text", "text": "read it"},
                          {"type": "input_image", "image_url": DATA_URL, "detail": "high"}]},
             {"type": "function_call", "name": "view_image", "arguments": "{}", "call_id": "c"},
             {"type": "function_call_output", "call_id": "c",
              "output": [{"type": "input_image", "image_url": DATA_URL}]}]
    payload = responses(items)
    assert bound("responses").bound_request("/responses", payload) == (
        len(payload) - 2 * len(ENCODED) + 2 * 5120 + 1024 + 3 * 32 + 64)


# -- what stays refused ------------------------------------------------------

@pytest.mark.parametrize("block", [
    {"type": "image", "source": {"type": "url", "url": "https://example.invalid/a.png"}},
    {"type": "image", "source": {"type": "file", "file_id": "f"}},
    anthropic_image(media_type="image/jpeg"),                      # signature says PNG
    anthropic_image(media_type="image/gif"),
    anthropic_image(data=base64.b64encode(b"not an image").decode()),
    anthropic_image(data="!!!!"),
    anthropic_image(extra_field=1),
])
def test_messages_images_outside_the_bound_are_refused(block):
    with pytest.raises(ValueError):
        bound("messages").bound_request("/messages", messages([block]))


def test_messages_image_in_the_system_prompt_is_refused():
    with pytest.raises(ValueError):
        bound("messages").bound_request("/messages", messages("hi", system=[anthropic_image()]))


@pytest.mark.parametrize("part", [
    {"type": "input_image", "file_id": "file-1"},
    {"type": "input_image", "image_url": "https://example.invalid/a.png"},
    {"type": "input_image", "image_url": DATA_URL, "detail": "ultra"},
    {"type": "input_file", "file_data": "x"},
])
def test_responses_images_outside_the_bound_are_refused(part):
    with pytest.raises(ValueError):
        bound("responses").bound_request("/responses", responses(
            [{"type": "message", "role": "user", "content": [part]}]))


def test_without_a_declared_ceiling_messages_and_responses_images_are_refused():
    for protocol, operation, payload in (
            ("messages", "/messages", messages([anthropic_image()])),
            ("responses", "/responses", responses([{"type": "message", "role": "user", "content": [
                {"type": "input_image", "image_url": DATA_URL}]}]))):
        legacy = create(driver=driver(protocol), max_output_tokens=4096)
        with pytest.raises(ValueError, match="image_tokens_per_image"):
            legacy.bound_request(operation, payload)


def test_an_image_over_the_transport_ceiling_is_refused(monkeypatch):
    import multivac_rsi.declared_driver_bounds as module
    monkeypatch.setattr(module, "_MAX_INLINE_IMAGE_BYTES", len(png()) - 1)
    with pytest.raises(ValueError):
        bound().bound_request("/chat/completions", chat(chat_image()))


@pytest.mark.parametrize("value", [0, -1, True, "5120", 1.5, (1 << 20) + 1])
def test_the_declared_ceiling_must_be_a_positive_integer(value):
    with pytest.raises(ValueError):
        create(driver=driver(), max_output_tokens=4096, image_tokens_per_image=value)


# -- the driver declares image input -----------------------------------------

def test_a_vision_driver_needs_a_declared_image_cost_on_its_bound():
    with pytest.raises(ValueError, match="image_tokens_per_image"):
        create(driver=driver("messages", image_input=True), max_output_tokens=4096)
    assert bound("messages", image_input=True).bound_request("/messages", messages([anthropic_image()]))


def test_image_input_is_part_of_the_driver_identity_only_when_declared():
    assert "image_input" not in driver().to_dict()
    assert "RSI_AGENT_IMAGE_INPUT" not in driver_env(driver())
    declared = driver(image_input=True)
    assert declared.to_dict()["image_input"] is True
    assert driver_env(declared)["RSI_AGENT_IMAGE_INPUT"] == "1"
    assert AgentDriverSpec.from_env({**driver_env(declared), "RSI_AGENT_BASE_URL": "http://p/v1"}).image_input
    with pytest.raises(ValueError):
        driver(image_input="yes")


# -- adapters switch their image tool on from the declaration ----------------

GATEWAY = {"OPENAI_BASE_URL": "http://127.0.0.1:9/v1", "OPENAI_MODEL": "vision-model",
           "OPENAI_API_KEY": "placeholder-not-a-credential"}


def body(document):
    raw = document.body if hasattr(document, "body") else document
    return json.loads(json.dumps(raw, default=str))


@pytest.mark.parametrize("declared", [False, True])
def test_pi_declares_image_input_only_for_a_vision_driver(monkeypatch, declared):
    from multivac_rsi.runner.engines import PiHarness
    for name, value in GATEWAY.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("RSI_AGENT_IMAGE_INPUT", "1" if declared else "0")
    model = body(PiHarness().gateway_document())["providers"]["openai"]["models"][0]
    assert model["input"] == (["text", "image"] if declared else ["text"])


@pytest.mark.parametrize("declared", [False, True])
def test_opencode_declares_image_modalities_only_for_a_vision_driver(monkeypatch, declared):
    from multivac_rsi.runner.engines import OpenCodeHarness
    for name, value in GATEWAY.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("RSI_AGENT_OUTPUT_LIMIT_PARAMETER", "max_tokens")
    if declared:
        monkeypatch.setenv("RSI_AGENT_IMAGE_INPUT", "1")
    else:
        monkeypatch.delenv("RSI_AGENT_IMAGE_INPUT", raising=False)
    models = body(OpenCodeHarness().gateway_document())["provider"]["newapi"]["models"]
    entry = models["vision-model"]
    if declared:
        assert entry["modalities"] == {"input": ["text", "image"], "output": ["text"]}
    else:
        assert "modalities" not in entry


@pytest.mark.parametrize("declared", [False, True])
def test_codex_keeps_view_image_disabled_unless_the_driver_takes_images(monkeypatch, declared):
    from multivac_rsi.runner.engines import _CODEX_DISABLED_FEATURES, CodexHarness
    monkeypatch.setenv("RSI_AGENT_IMAGE_INPUT", "1" if declared else "0")
    features = CodexHarness()._disabled_features()
    assert ("view_image" in features) is (not declared)
    assert set(_CODEX_DISABLED_FEATURES) - {"view_image"} <= set(features)


def test_every_shipped_engine_has_an_image_tool_switched_on_by_the_declaration(monkeypatch):
    """Each engine was run end to end on 2026-11-15 (docs/IMAGE_INPUT.md); none is text-only now."""
    from multivac_rsi.harness_engine import BUILTIN_ENGINES, harness_engine_classes
    tools = {"claude-code": "Read", "codex": "view_image", "dsh": "read_image", "opencode": "read", "pi": "read"}
    assert set(BUILTIN_ENGINES) == set(tools), "a new engine needs its image tool recorded here"
    classes = harness_engine_classes()
    for declared in ("1", "0"):
        monkeypatch.setenv("RSI_AGENT_IMAGE_INPUT", declared)
        for name, tool in tools.items():
            assert classes[name].image_file_tool == tool
            assert classes[name]().image_input_enabled() is (declared == "1")


def _dsh_patch(tmp_path, **kwargs):
    from multivac_rsi.runner.engines import _dsh_compatible_provider_patch
    path = _dsh_compatible_provider_patch(tmp_path, base_url="http://127.0.0.1:9/v1", model="vision-model",
                                          max_tokens=4096, timeout_s=60, output_limit_parameter="max_tokens",
                                          **kwargs)
    config = json.loads(path.read_text())[0]["config"]["providers"]["multivac-rsi-compatible"]
    return config["models"][0]


def test_dsh_declares_image_input_on_its_provider_model_only_when_asked(tmp_path):
    # DSH's read_image refuses "model ... does not declare image input" otherwise.
    assert _dsh_patch(tmp_path / "a", image_input=True)["input"] == ["text", "image"]
    assert "input" not in _dsh_patch(tmp_path / "b")


def test_pi_image_settings_turn_auto_resize_off_and_keep_the_rest(monkeypatch, tmp_path):
    # The vendored Pi has no Photon, so resizing omits every image; see _write_image_settings.
    from multivac_rsi.runner.engines import PiHarness
    monkeypatch.setenv("HOME", str(tmp_path))
    harness = PiHarness()
    settings = harness._agent_dir() / "settings.json"
    settings.parent.mkdir(parents=True)
    settings.write_text(json.dumps({"theme": "dark", "images": {"blockImages": False}}))
    harness._write_image_settings()
    assert json.loads(settings.read_text()) == {"theme": "dark",
                                                "images": {"blockImages": False, "autoResize": False}}
    settings.write_text("not json")
    harness._write_image_settings()
    assert json.loads(settings.read_text()) == {"images": {"autoResize": False}}
