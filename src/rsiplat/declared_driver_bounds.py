"""Request bounds for a remote text API from an operator-declared output cap.

Entry point ``declared-api-limits`` in ``rsiplat.driver_bounds``. The bound does
not trust any claimed context window. Prompt tokens are bounded by the exact
request bytes: a byte-level tokenizer emits at most one token per byte, and a
fixed per-request plus per-message allowance covers chat-template tokens.
Completion tokens are bounded by the request's own output field, which must be
present and must not exceed the declared ``max_output_tokens``. Chat requests
may additionally carry a bounded inline PNG/JPEG screenshot: its exact encoded
bytes are already included in the conservative request-byte input bound. Other
features that multiply or add generation outside the request text (``n``,
server-side tools, remote URLs, stored state) are refused rather than
estimated.

A Responses client may omit the output field (Codex does); ``prepare_request``
then adds the declared cap, so the provider enforces the allowance counted here.
"""
from __future__ import annotations

import base64
import binascii
import json
import re

#: Fields an OpenAI-compatible chat-completions client may send. Anything else
#: is refused, so a new feature is reviewed before it is metered.
_CHAT_FIELDS = frozenset({
    "model", "messages", "tools", "tool_choice", "parallel_tool_calls", "stream", "stream_options",
    "max_tokens", "max_completion_tokens", "temperature", "top_p", "seed", "stop",
    "frequency_penalty", "presence_penalty", "user", "store", "reasoning_effort", "n",
})
_MESSAGE_FIELDS = frozenset({"role", "content", "name", "tool_call_id", "tool_calls", "function_call",
                             "reasoning_content", "reasoning"})
#: Anthropic Messages request fields and content blocks covered by the bound.
#: Thinking is generated inside ``max_tokens``; server tools, images and
#: documents are refused like their chat counterparts.
_ANTHROPIC_FIELDS = frozenset({
    "model", "messages", "system", "tools", "tool_choice", "max_tokens", "temperature", "top_p", "top_k",
    "stop_sequences", "stream", "metadata", "thinking", "output_config",
})
_ANTHROPIC_MESSAGE_FIELDS = frozenset({"role", "content"})
_ANTHROPIC_BLOCKS = frozenset({"text", "tool_use", "tool_result", "thinking", "redacted_thinking"})
#: OpenAI Responses request fields, input items and content parts covered by
#: the bound. Reasoning is generated inside ``max_output_tokens``; hosted
#: tools, images, files and stored conversation state are refused.
_RESPONSES_FIELDS = frozenset({
    "model", "input", "instructions", "tools", "tool_choice", "parallel_tool_calls", "stream", "stream_options",
    "max_output_tokens", "temperature", "top_p", "reasoning", "text", "include", "store", "prompt_cache_key",
    "client_metadata", "metadata", "user",
})
_RESPONSES_ITEMS = frozenset({"message", "function_call", "function_call_output", "custom_tool_call",
                              "custom_tool_call_output", "reasoning", "additional_tools"})
_RESPONSES_PARTS = frozenset({"input_text", "output_text", "refusal", "summary_text", "reasoning_text"})
_INLINE_IMAGE_URL = re.compile(r"data:image/(?:png|jpeg);base64,([A-Za-z0-9+/]+={0,2})\Z")
# Base64 expands bytes by roughly 4/3. Keep one image sufficiently below the
# proxy's 16 MiB request-frame limit for its JSON envelope and visual prompt.
# The encoded request bytes remain the conservative input-token bound, so this
# is a transport/safety bound rather than a token estimate.
_MAX_INLINE_IMAGE_BYTES = 10 << 20


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate request field")
        value[key] = item
    return value


def _inline_image_part(part):
    """Accept only a bounded, self-contained screenshot input.

    A remote URL would make the provider fetch an unreviewed resource and is
    not covered by the request-byte bound. OSWorld supplies PNG screenshots,
    but JPEG is permitted for compatible visual evaluators with the same
    closed-world contract.
    """
    if set(part) != {"type", "image_url"} or part.get("type") != "image_url":
        return False
    image = part.get("image_url")
    if not isinstance(image, dict) or set(image) - {"url", "detail"}:
        return False
    detail = image.get("detail")
    if detail is not None and detail not in {"auto", "low", "high"}:
        return False
    url = image.get("url")
    if not isinstance(url, str):
        return False
    match = _INLINE_IMAGE_URL.fullmatch(url)
    if match is None:
        return False
    encoded = match.group(1)
    if len(encoded) % 4:
        return False
    try:
        decoded = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        return False
    return 0 < len(decoded) <= _MAX_INLINE_IMAGE_BYTES


def _chat_content(content):
    if content is None or isinstance(content, str):
        return True
    if not isinstance(content, list):
        return False
    for part in content:
        if not isinstance(part, dict):
            return False
        if part.get("type") == "text":
            if set(part) != {"type", "text"} or not isinstance(part.get("text"), str):
                return False
            continue
        if not _inline_image_part(part):
            return False
    return True


class DeclaredApiBound:
    def __init__(self, driver, *, max_output_tokens, template_tokens=1024, message_tokens=32):
        for name, value in (("max_output_tokens", max_output_tokens), ("template_tokens", template_tokens),
                            ("message_tokens", message_tokens)):
            if type(value) is not int or value < (1 if name == "max_output_tokens" else 0):
                raise ValueError(f"declared driver bound {name} must be a non-negative integer")
        if driver.api_protocol not in {"chat_completions", "messages", "responses"}:
            raise ValueError("declared API bound covers chat completions, messages and responses only")
        if driver.output_limit_parameter not in {"max_tokens", "max_completion_tokens", "max_output_tokens"}:
            raise ValueError("unsupported output limit dialect")
        self.driver = driver
        self.max_output_tokens = max_output_tokens
        self.template_tokens, self.message_tokens = template_tokens, message_tokens

    def capabilities(self):
        return {"version": "rsiplat.driver_bound.v1", "enforced_total_tokens": True,
                "protocols": [self.driver.api_protocol], "evidence_kind": "request-bytes-and-declared-output-cap",
                "max_output_tokens": self.max_output_tokens}

    def bound_request(self, operation, payload):
        if self.driver.api_protocol == "messages":
            return self._bound_messages(operation, payload)
        if self.driver.api_protocol == "responses":
            return self._bound_responses(operation, payload)
        if operation != "/chat/completions":
            raise ValueError("unsupported operation for declared API bound")
        request = json.loads(payload, object_pairs_hook=_unique_object)
        if not isinstance(request, dict) or request.get("model") != self.driver.model:
            raise ValueError("request model differs from the configured driver")
        if set(request) - _CHAT_FIELDS:
            raise ValueError("request feature is outside the declared API bound")
        if request.get("n", 1) != 1 or request.get("store", False) is not False:
            raise ValueError("multiple choices and stored state are not covered")
        messages = request.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("a chat message sequence is required")
        for message in messages:
            if not isinstance(message, dict) or set(message) - _MESSAGE_FIELDS:
                raise ValueError("unsupported chat message feature")
            if not _chat_content(message.get("content")):
                raise ValueError("only text or bounded inline image input is covered")
        tools = request.get("tools", [])
        if not isinstance(tools, list) or any(not isinstance(t, dict) or t.get("type") != "function" for t in tools):
            raise ValueError("server-side tools are not covered")
        parameter = self.driver.output_limit_parameter
        if ({"max_tokens", "max_completion_tokens"} & set(request)) != {parameter}:
            raise ValueError("an explicit unique output allowance is required")
        output = request[parameter]
        if type(output) is not int or not 1 <= output <= self.max_output_tokens:
            raise ValueError("output allowance exceeds the declared cap")
        return len(payload) + self.template_tokens + self.message_tokens * len(messages) + output


    def _bound_messages(self, operation, payload):
        if operation != "/messages":
            raise ValueError("unsupported operation for declared API bound")
        request = json.loads(payload, object_pairs_hook=_unique_object)
        if not isinstance(request, dict) or request.get("model") != self.driver.model:
            raise ValueError("request model differs from the configured driver")
        if set(request) - _ANTHROPIC_FIELDS:
            raise ValueError("request feature is outside the declared API bound")
        messages = request.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("a message sequence is required")
        def blocks(content):
            if isinstance(content, str):
                return True
            return isinstance(content, list) and all(
                isinstance(block, dict) and block.get("type") in _ANTHROPIC_BLOCKS
                and (block.get("type") != "tool_result" or blocks(block.get("content", "")))
                for block in content)
        for message in messages:
            if not isinstance(message, dict) or set(message) - _ANTHROPIC_MESSAGE_FIELDS or not blocks(message.get("content")):
                raise ValueError("unsupported message feature or non-text input")
        if "system" in request and not blocks(request["system"]):
            raise ValueError("unsupported system content")
        tools = request.get("tools", [])
        if not isinstance(tools, list) or any(not isinstance(t, dict) or t.get("type", "custom") != "custom" for t in tools):
            raise ValueError("server-side tools are not covered")
        output = request.get("max_tokens")
        if type(output) is not int or not 1 <= output <= self.max_output_tokens:
            raise ValueError("output allowance exceeds the declared cap")
        thinking = request.get("thinking")
        if thinking is not None and (not isinstance(thinking, dict) or thinking.get("type") not in {"enabled", "disabled", "adaptive"}):
            raise ValueError("unsupported thinking configuration")
        # Effort steers how much of max_tokens is used; it never raises the cap.
        output_config = request.get("output_config")
        if output_config is not None and (not isinstance(output_config, dict) or set(output_config) != {"effort"}
                                          or output_config["effort"] not in {"low", "medium", "high", "xhigh", "max"}):
            raise ValueError("unsupported output configuration")
        return len(payload) + self.template_tokens + self.message_tokens * len(messages) + output

    def prepare_request(self, operation, payload):
        """The request as sent upstream: a Responses request without an output allowance gets the declared cap."""
        if self.driver.api_protocol != "responses":
            return payload
        request = json.loads(payload, object_pairs_hook=_unique_object)
        if not isinstance(request, dict) or "max_output_tokens" in request:
            return payload
        request["max_output_tokens"] = self.max_output_tokens
        return json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    def _bound_responses(self, operation, payload):
        if operation != "/responses":
            raise ValueError("unsupported operation for declared API bound")
        request = json.loads(payload, object_pairs_hook=_unique_object)
        if not isinstance(request, dict) or request.get("model") != self.driver.model:
            raise ValueError("request model differs from the configured driver")
        if set(request) - _RESPONSES_FIELDS:
            raise ValueError("request feature is outside the declared API bound")
        if request.get("store", False) is not False:
            raise ValueError("stored state is not covered")
        items = request.get("input")
        if isinstance(items, str):
            items = [{"type": "message", "role": "user", "content": items}]
        if not isinstance(items, list) or not items:
            raise ValueError("an input item sequence is required")
        def tools(value):
            # Codex groups its function tools in namespaces; hosted tools are refused.
            return isinstance(value, list) and all(
                isinstance(tool, dict) and (tool.get("type") in {"function", "custom"}
                                            or tool.get("type") == "namespace" and tools(tool.get("tools", [])))
                for tool in value)
        def text(content):
            return content is None or isinstance(content, str) or isinstance(content, list) and all(
                isinstance(part, dict) and part.get("type") in _RESPONSES_PARTS for part in content)
        for item in items:
            kind = item.get("type", "message") if isinstance(item, dict) else None
            if kind not in _RESPONSES_ITEMS:
                raise ValueError("unsupported input item or non-text input")
            if kind == "additional_tools" and not tools(item.get("tools")):
                raise ValueError("server-side tools are not covered")
            if kind in {"message", "function_call_output", "custom_tool_call_output"} and not text(
                    item.get("content", item.get("output"))):
                raise ValueError("only text input is covered")
        if not tools(request.get("tools", [])):
            raise ValueError("server-side tools are not covered")
        output = request.get("max_output_tokens")
        if type(output) is not int or not 1 <= output <= self.max_output_tokens:
            raise ValueError("output allowance exceeds the declared cap")
        return len(payload) + self.template_tokens + self.message_tokens * len(items) + output


def create(*, driver, max_output_tokens, template_tokens=1024, message_tokens=32):
    return DeclaredApiBound(driver, max_output_tokens=max_output_tokens,
                            template_tokens=template_tokens, message_tokens=message_tokens)
