"""Request bounds for a remote text API from an operator-declared output cap.

Entry point ``declared-api-limits`` in ``rsiplat.driver_bounds``. The bound does
not trust any claimed context window. Prompt tokens are bounded by the exact
request bytes: a byte-level tokenizer emits at most one token per byte, and a
fixed per-request plus per-message allowance covers chat-template tokens.
Completion tokens are bounded by the request's own output field, which must be
present and must not exceed the declared ``max_output_tokens``. Features that
multiply or add generation outside the request text (``n``, server-side tools,
non-text input, stored state) are refused rather than estimated.
"""
from __future__ import annotations

import json

#: Fields an OpenAI-compatible chat-completions client may send. Anything else
#: is refused, so a new feature is reviewed before it is metered.
_CHAT_FIELDS = frozenset({
    "model", "messages", "tools", "tool_choice", "parallel_tool_calls", "stream", "stream_options",
    "max_tokens", "max_completion_tokens", "temperature", "top_p", "seed", "stop",
    "frequency_penalty", "presence_penalty", "user", "store", "reasoning_effort", "n",
})
_MESSAGE_FIELDS = frozenset({"role", "content", "name", "tool_call_id", "tool_calls", "function_call",
                             "reasoning_content", "reasoning"})


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate request field")
        value[key] = item
    return value


def _text_content(content):
    if content is None or isinstance(content, str):
        return True
    return isinstance(content, list) and all(
        isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str)
        for part in content)


class DeclaredApiBound:
    def __init__(self, driver, *, max_output_tokens, template_tokens=1024, message_tokens=32):
        for name, value in (("max_output_tokens", max_output_tokens), ("template_tokens", template_tokens),
                            ("message_tokens", message_tokens)):
            if type(value) is not int or value < (1 if name == "max_output_tokens" else 0):
                raise ValueError(f"declared driver bound {name} must be a non-negative integer")
        if driver.api_protocol != "chat_completions":
            raise ValueError("declared API bound covers chat completions only")
        if driver.output_limit_parameter not in {"max_tokens", "max_completion_tokens"}:
            raise ValueError("unsupported output limit dialect")
        self.driver = driver
        self.max_output_tokens = max_output_tokens
        self.template_tokens, self.message_tokens = template_tokens, message_tokens

    def capabilities(self):
        return {"version": "rsiplat.driver_bound.v1", "enforced_total_tokens": True,
                "protocols": ["chat_completions"], "evidence_kind": "request-bytes-and-declared-output-cap",
                "max_output_tokens": self.max_output_tokens}

    def bound_request(self, operation, payload):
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
            if not _text_content(message.get("content")):
                raise ValueError("only text input is covered")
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


def create(*, driver, max_output_tokens, template_tokens=1024, message_tokens=32):
    return DeclaredApiBound(driver, max_output_tokens=max_output_tokens,
                            template_tokens=template_tokens, message_tokens=message_tokens)
