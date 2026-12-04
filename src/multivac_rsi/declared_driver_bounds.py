"""Request bounds for a remote text API from an operator-declared output cap.

Entry point ``declared-api-limits`` in ``multivac_rsi.driver_bounds``. The bound does
not trust any claimed context window. Prompt tokens are bounded by the exact
request bytes: a byte-level tokenizer emits at most one token per byte, and a
fixed per-request plus per-message allowance covers chat-template tokens.
Completion tokens are bounded by the request's own output field, which must be
present and must not exceed the declared ``max_output_tokens``. Other features
that multiply or add generation outside the request text (``n``, server-side
tools, remote URLs, provider file ids, stored state) are refused rather than
estimated.

Images. Every protocol may carry bounded inline PNG/JPEG/WebP images (<= 10 MiB
decoded each, signature must match the declared type): chat ``image_url``
parts, Messages ``image`` blocks with a base64 source (also inside a
``tool_result``), Responses ``input_image`` parts with a data URL (also in a
``function_call_output``). An image is not text, so its bytes say nothing
useful about its token cost; the operator declares ``image_tokens_per_image``,
a hard per-image ceiling taken from the provider's documented formula at the
model's maximum input resolution (see ``docs/IMAGE_INPUT.md``). Providers
downscale anything larger than that resolution, so no image, however large,
costs more than the ceiling. Each image's encoded characters are removed from
the byte count and the ceiling is charged instead, once per image per
request: an image still in the history is resent and charged again. Without
a declared ceiling, chat images keep the old charge (their encoded bytes, a
loose but valid upper bound) and Messages/Responses images are refused.

A Responses client may omit the output field (Codex does); ``prepare_request``
then adds the declared cap, so the provider enforces the allowance counted here.

Client compatibility (chat completions, opt-in per transport, all off by
default). A fixed client the operator does not control -- a benchmark's own
grader calling a judge model, say -- may send a shape that is still exactly
meterable but not in the driver's declared form. ``prepare_request`` can put
it into that form before the bound counts it; the bound itself never widens:

* ``fill_output_tokens``: a request with no output field is sent with this
  allowance (at most ``max_output_tokens``), so the provider enforces it.
* ``accept_output_alias``: a request whose only output field is the other
  OpenAI spelling (``max_tokens`` / ``max_completion_tokens``) has it renamed
  to the driver's declared parameter, value unchanged.
* ``admit_response_format``: ``response_format`` of type ``text``,
  ``json_object`` or ``json_schema`` is admitted. It constrains the form of
  the output, which is still generated inside the explicit allowance.
* ``admit_thinking``: ``thinking`` of type ``disabled``, ``adaptive`` or
  ``enabled`` (with optional integer ``budget_tokens`` inside the request's
  explicit output allowance) is admitted.
* ``min_output_tokens``: an explicit allowance below this floor is raised to
  it (never above ``max_output_tokens``). A fixed client written for a
  non-reasoning model -- a grader asking for 128 tokens of JSON, say -- gets
  an empty answer from a reasoning model that spends the allowance thinking.
  The raised value is what is sent and what is counted.

A transport that serves an Agent's own engine keeps them off; a separate
transport for such a client turns on only what it needs.

Client-executed tool search. Codex sends ``{"type": "tool_search", "execution":
"client"}`` for a model whose bundled metadata says ``supports_search_tool``
(it matches a configured slug to that metadata by prefix, so a deployment
alias ``<model>-<suffix>`` gets ``<model>``'s). The model asks with a
``tool_search_call``; Codex searches its own deferred tool list (BM25, locally)
and sends the matching definitions back as a ``tool_search_output`` input item
of the next request. Nothing runs at the provider and nothing is fetched: the
call and the definitions are request bytes like any function call and output,
so they are admitted and counted as such. A ``tool_search`` without
``execution: "client"`` is the provider-hosted search and is refused with the
other server-side tools, and the tools a search returns must themselves be
client tools.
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
#: ``response_format`` types admitted under ``admit_response_format``.
_RESPONSE_FORMATS = frozenset({"text", "json_object", "json_schema"})
#: ``thinking.type`` values admitted under ``admit_thinking``.
_THINKING_TYPES = frozenset({"disabled", "enabled", "adaptive"})
_CHAT_OUTPUT_FIELDS = ("max_tokens", "max_completion_tokens")
_MESSAGE_FIELDS = frozenset({"role", "content", "name", "tool_call_id", "tool_calls", "function_call",
                             "reasoning_content", "reasoning"})
#: Anthropic Messages request fields and content blocks covered by the bound.
#: Thinking is generated inside ``max_tokens``; server tools and documents are
#: refused like their chat counterparts. ``image`` blocks with an inline base64
#: source are admitted separately (see ``_messages_image_block``).
_ANTHROPIC_FIELDS = frozenset({
    "model", "messages", "system", "tools", "tool_choice", "max_tokens", "temperature", "top_p", "top_k",
    "stop_sequences", "stream", "metadata", "thinking", "output_config",
})
_ANTHROPIC_MESSAGE_FIELDS = frozenset({"role", "content"})
_ANTHROPIC_BLOCKS = frozenset({"text", "tool_use", "tool_result", "thinking", "redacted_thinking"})
#: OpenAI Responses request fields, input items and content parts covered by
#: the bound. Reasoning is generated inside ``max_output_tokens``; hosted
#: tools, files and stored conversation state are refused. ``input_image``
#: parts with an inline data URL are admitted separately.
_RESPONSES_FIELDS = frozenset({
    "model", "input", "instructions", "tools", "tool_choice", "parallel_tool_calls", "stream", "stream_options",
    "max_output_tokens", "temperature", "top_p", "reasoning", "text", "include", "store", "prompt_cache_key",
    "client_metadata", "metadata", "user",
})
_RESPONSES_ITEMS = frozenset({"message", "function_call", "function_call_output", "custom_tool_call",
                              "custom_tool_call_output", "reasoning", "additional_tools",
                              "tool_search_call", "tool_search_output"})
#: The only tool search the bound covers: the client runs it over tools it
#: already holds, so it adds request bytes and no provider-side work.
_CLIENT_EXECUTION = "client"
_RESPONSES_PARTS = frozenset({"input_text", "output_text", "refusal", "summary_text", "reasoning_text"})
_INLINE_IMAGE_URL = re.compile(r"data:(image/(?:png|jpeg|webp));base64,([A-Za-z0-9+/]+={0,2})\Z")
#: WebP since 2026-11-30: DSH's ``read_image`` sends every image it reads as
#: WebP (pkasmoke07-20261129b: 69 of 69 attachments), and every served model
#: this bound fronts takes it -- the managed Driver's reviewed bound always did.
_IMAGE_MEDIA_TYPES = frozenset({"image/png", "image/jpeg", "image/webp"})
#: What a refusal may say a request claimed: a media type's own shape, never
#: anything longer or of another shape (that would be request content).
_MEDIA_TYPE_SHAPE = re.compile(r"image/[A-Za-z0-9.+-]{1,40}\Z")
# Base64 expands bytes by roughly 4/3. Keep one image sufficiently below the
# proxy's 16 MiB request-frame limit for its JSON envelope and visual prompt.
# This is a transport/safety bound, the same for every protocol.
_MAX_INLINE_IMAGE_BYTES = 10 << 20
#: The decoded-size limit for one inline image, for a client that wants to
#: check an image before it sends one (a screenshot-driven loop checks each frame).
MAX_INLINE_IMAGE_BYTES = _MAX_INLINE_IMAGE_BYTES
#: Every image refusal starts with this, then names the check that failed --
#: never any of the image's content.
IMAGE_REFUSAL = "only text or bounded inline image input is covered"
#: A declared per-image ceiling above this is a configuration error, not a
#: provider formula: no documented provider charges more for one image.
_MAX_IMAGE_TOKENS = 1 << 20


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate request field")
        value[key] = item
    return value


def _image_refused(check):
    """The refusal for one inline image: which check failed, no content."""
    return ValueError(IMAGE_REFUSAL + ": image " + check)


def _media_type_refused(claimed):
    """A media type outside the admitted set, named when it has a media type's shape.

    The run that first met one recorded only "not png or jpeg", 16 times, and
    its records could not say what had been sent.
    """
    shown = claimed if isinstance(claimed, str) and _MEDIA_TYPE_SHAPE.match(claimed) else "unrecognized"
    return _image_refused("media type %s is not png, jpeg or webp" % shown)


def _animated_webp(decoded):
    """An extended-format WebP (``VP8X``) whose header sets the animation flag."""
    return decoded[12:16] == b"VP8X" and len(decoded) > 20 and bool(decoded[20] & 0x02)


def _inline_image(media_type, encoded, found):
    """Check one self-contained PNG/JPEG/WebP and record its encoded length.

    A remote URL or a provider file id would make the provider fetch an
    unreviewed resource the bound never saw, so only inline base64 is
    admitted, and its own signature must agree with the declared media type.
    A refusal names the failed check (media type, encoding, size, signature).
    """
    from multivac_rsi.observation import ObservationError, sniff_image_bytes

    if media_type not in _IMAGE_MEDIA_TYPES:
        raise _media_type_refused(media_type)
    if not isinstance(encoded, str) or not encoded or len(encoded) % 4:
        raise _image_refused("encoding is not padded base64")
    try:
        decoded = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        raise _image_refused("encoding is not padded base64") from None
    if not decoded:
        raise _image_refused("size is zero")
    if len(decoded) > _MAX_INLINE_IMAGE_BYTES:
        raise _image_refused("size exceeds the inline image limit")
    try:
        sniffed = sniff_image_bytes(decoded)["media_type"]
    except ObservationError:
        raise _image_refused("signature is not a png, jpeg or webp signature") from None
    if sniffed != media_type:
        raise _image_refused("signature does not match its declared media type")
    if sniffed == "image/webp" and _animated_webp(decoded):
        # The per-image ceiling is one frame's; an animation is many.
        raise _image_refused("signature is an animated webp")
    found.append(len(encoded))
    return True


#: A data URL with an image media type; the strict pattern below then decides.
_DATA_IMAGE_URL = re.compile(r"data:(image/[A-Za-z0-9.+-]+);base64,")


def _data_url_image(url, found):
    if not isinstance(url, str):
        return False
    match = _INLINE_IMAGE_URL.fullmatch(url)
    if match is None:
        claimed = _DATA_IMAGE_URL.match(url)
        if claimed is not None and claimed.group(1) not in _IMAGE_MEDIA_TYPES:
            raise _media_type_refused(claimed.group(1))
        if claimed is not None:
            raise _image_refused("encoding is not padded base64")
        return False
    return _inline_image(match.group(1), match.group(2), found)


def _inline_image_part(part, found):
    """Chat completions ``image_url`` part with an inline data URL."""
    if set(part) != {"type", "image_url"} or part.get("type") != "image_url":
        return False
    image = part.get("image_url")
    if not isinstance(image, dict) or set(image) - {"url", "detail"}:
        return False
    detail = image.get("detail")
    if detail is not None and detail not in {"auto", "low", "high"}:
        return False
    return _data_url_image(image.get("url"), found)


def _messages_image_block(block, found):
    """Messages ``image`` block with a base64 source (``cache_control`` allowed)."""
    if set(block) - {"type", "source", "cache_control"}:
        return False
    source = block.get("source")
    if not isinstance(source, dict) or set(source) != {"type", "media_type", "data"} or source.get("type") != "base64":
        return False
    return _inline_image(source.get("media_type"), source.get("data"), found)


def _responses_image_part(part, found):
    """Responses ``input_image`` part with an inline data URL (no ``file_id``)."""
    if set(part) - {"type", "image_url", "detail"}:
        return False
    detail = part.get("detail")
    if detail is not None and detail not in {"auto", "low", "high", "original"}:
        return False
    return _data_url_image(part.get("image_url"), found)


def _chat_content(content, found):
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
        if not _inline_image_part(part, found):
            return False
    return True


class DeclaredApiBound:
    def __init__(self, driver, *, max_output_tokens, template_tokens=1024, message_tokens=32,
                 image_tokens_per_image=None, fill_output_tokens=None, accept_output_alias=False,
                 admit_response_format=False, admit_thinking=False, min_output_tokens=None):
        for name, value in (("max_output_tokens", max_output_tokens), ("template_tokens", template_tokens),
                            ("message_tokens", message_tokens)):
            if type(value) is not int or value < (1 if name == "max_output_tokens" else 0):
                raise ValueError(f"declared driver bound {name} must be a non-negative integer")
        if driver.api_protocol not in {"chat_completions", "messages", "responses"}:
            raise ValueError("declared API bound covers chat completions, messages and responses only")
        if driver.output_limit_parameter not in {"max_tokens", "max_completion_tokens", "max_output_tokens"}:
            raise ValueError("unsupported output limit dialect")
        if image_tokens_per_image is not None and (
                type(image_tokens_per_image) is not int or not 1 <= image_tokens_per_image <= _MAX_IMAGE_TOKENS):
            raise ValueError("declared driver bound image_tokens_per_image must be a positive integer")
        if getattr(driver, "image_input", False) and image_tokens_per_image is None:
            # Without a declared per-image cost a chat image is charged its
            # encoded bytes (~1.3 tokens per image byte, on every resend) and a
            # Messages/Responses image is refused, so a vision driver would
            # either exhaust its budget on a few images or fail its first one.
            raise ValueError("a driver that declares image_input needs the bound's image_tokens_per_image")
        if fill_output_tokens is not None and (type(fill_output_tokens) is not int
                                               or not 1 <= fill_output_tokens <= max_output_tokens):
            raise ValueError("declared driver bound fill_output_tokens must be an integer within max_output_tokens")
        if min_output_tokens is not None and (type(min_output_tokens) is not int
                                              or not 1 <= min_output_tokens <= max_output_tokens):
            raise ValueError("declared driver bound min_output_tokens must be an integer within max_output_tokens")
        if (type(accept_output_alias) is not bool or type(admit_response_format) is not bool
                or type(admit_thinking) is not bool):
            raise ValueError("declared driver bound accept_output_alias, admit_response_format and admit_thinking are booleans")
        compat = (fill_output_tokens is not None or accept_output_alias or admit_response_format
                  or admit_thinking or min_output_tokens is not None)
        if compat and (driver.api_protocol != "chat_completions"
                       or driver.output_limit_parameter not in _CHAT_OUTPUT_FIELDS):
            raise ValueError("client compatibility options cover chat completions only")
        self.fill_output_tokens = fill_output_tokens
        self.min_output_tokens = min_output_tokens
        self.accept_output_alias, self.admit_response_format = accept_output_alias, admit_response_format
        self.admit_thinking = admit_thinking
        self.driver = driver
        self.max_output_tokens = max_output_tokens
        self.template_tokens, self.message_tokens = template_tokens, message_tokens
        self.image_tokens_per_image = image_tokens_per_image

    def _total(self, payload, units, output, found):
        """Request bytes, template and per-unit allowances, output, and images.

        With a declared per-image cost, each image's encoded characters are
        taken out of the byte count and the declared cost is charged instead,
        once per image *per request*: an image still in the history is resent
        and charged again. Without one, chat images stay in the byte count
        (always an upper bound, but ~1.3 tokens per image byte) and images on
        the other protocols are refused.
        """
        base = self.template_tokens + self.message_tokens * units + output
        if not found:
            return len(payload) + base
        if self.image_tokens_per_image is None:
            if self.driver.api_protocol != "chat_completions":
                raise ValueError("image input needs a declared image_tokens_per_image on this bound")
            return len(payload) + base
        return len(payload) - sum(found) + len(found) * self.image_tokens_per_image + base

    def capabilities(self):
        return {"version": "multivac_rsi.driver_bound.v1", "enforced_total_tokens": True,
                "protocols": [self.driver.api_protocol], "evidence_kind": "request-bytes-and-declared-output-cap",
                "max_output_tokens": self.max_output_tokens,
                **({"image_tokens_per_image": self.image_tokens_per_image}
                   if self.image_tokens_per_image is not None else {}),
                **({"fill_output_tokens": self.fill_output_tokens} if self.fill_output_tokens is not None else {}),
                **({"accept_output_alias": True} if self.accept_output_alias else {}),
                **({"admit_response_format": True} if self.admit_response_format else {}),
                **({"admit_thinking": True} if self.admit_thinking else {}),
                **({"min_output_tokens": self.min_output_tokens} if self.min_output_tokens is not None else {})}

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
        admitted = (
            _CHAT_FIELDS
            | ({"response_format"} if self.admit_response_format else frozenset())
            | ({"thinking"} if self.admit_thinking else frozenset())
        )
        if set(request) - admitted:
            raise ValueError("request feature is outside the declared API bound")
        if "response_format" in request:
            form = request["response_format"]
            if not isinstance(form, dict) or form.get("type") not in _RESPONSE_FORMATS:
                raise ValueError("unsupported response_format")
        if request.get("n", 1) != 1 or request.get("store", False) is not False:
            raise ValueError("multiple choices and stored state are not covered")
        messages = request.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("a chat message sequence is required")
        found = []
        for message in messages:
            if not isinstance(message, dict) or set(message) - _MESSAGE_FIELDS:
                raise ValueError("unsupported chat message feature")
            if not _chat_content(message.get("content"), found):
                raise ValueError(IMAGE_REFUSAL)
        tools = request.get("tools", [])
        if not isinstance(tools, list) or any(not isinstance(t, dict) or t.get("type") != "function" for t in tools):
            raise ValueError("server-side tools are not covered")
        parameter = self.driver.output_limit_parameter
        if ({"max_tokens", "max_completion_tokens"} & set(request)) != {parameter}:
            raise ValueError("an explicit unique output allowance is required")
        output = request[parameter]
        if type(output) is not int or not 1 <= output <= self.max_output_tokens:
            raise ValueError("output allowance exceeds the declared cap")
        if "thinking" in request:
            thinking = request["thinking"]
            if not isinstance(thinking, dict) or set(thinking) - {"type", "budget_tokens"}:
                raise ValueError("unsupported thinking configuration")
            thinking_type = thinking.get("type")
            if thinking_type not in _THINKING_TYPES:
                raise ValueError("unsupported thinking configuration")
            if "budget_tokens" in thinking and thinking["budget_tokens"] is not None:
                if thinking_type != "enabled":
                    raise ValueError("unsupported thinking configuration")
                budget = thinking["budget_tokens"]
                if type(budget) is not int or not 1 <= budget <= output:
                    raise ValueError("unsupported thinking configuration")
        return self._total(payload, len(messages), output, found)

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
        found = []
        def blocks(content, images=True):
            # An image is admitted in a message and inside a tool result
            # (Claude Code's Read returns one there), never in the system prompt.
            if isinstance(content, str):
                return True
            return isinstance(content, list) and all(
                isinstance(block, dict) and (
                    images and block.get("type") == "image" and _messages_image_block(block, found)
                    or block.get("type") in _ANTHROPIC_BLOCKS
                    and (block.get("type") != "tool_result" or blocks(block.get("content", ""), images)))
                for block in content)
        for message in messages:
            if not isinstance(message, dict) or set(message) - _ANTHROPIC_MESSAGE_FIELDS or not blocks(message.get("content")):
                raise ValueError("unsupported message feature or input")
        if "system" in request and not blocks(request["system"], images=False):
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
        return self._total(payload, len(messages), output, found)

    def prepare_request(self, operation, payload):
        """The request as sent upstream: a Responses request without an output allowance gets the declared cap.

        A chat request is changed only under the client compatibility options;
        a request that already has the declared parameter is sent unchanged.
        """
        if self.driver.api_protocol == "chat_completions":
            return self._prepare_chat(payload)
        if self.driver.api_protocol != "responses":
            return payload
        request = json.loads(payload, object_pairs_hook=_unique_object)
        if not isinstance(request, dict) or "max_output_tokens" in request:
            return payload
        request["max_output_tokens"] = self.max_output_tokens
        return json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    def _prepare_chat(self, payload):
        if self.fill_output_tokens is None and not self.accept_output_alias and self.min_output_tokens is None:
            return payload
        request = json.loads(payload, object_pairs_hook=_unique_object)
        if not isinstance(request, dict):
            return payload
        declared = self.driver.output_limit_parameter
        present = [name for name in _CHAT_OUTPUT_FIELDS if name in request]
        changed = False
        if not present and self.fill_output_tokens is not None:
            request[declared] = self.fill_output_tokens
            changed = True
        elif present and declared not in present and len(present) == 1 and self.accept_output_alias:
            request[declared] = request.pop(present[0])
            changed = True
        elif present != [declared]:
            return payload  # the bound refuses it as before
        value = request[declared]
        if (self.min_output_tokens is not None and type(value) is int and 1 <= value < self.min_output_tokens):
            request[declared] = self.min_output_tokens
            changed = True
        if not changed:
            return payload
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
            # Codex groups its function tools in namespaces; hosted tools are refused,
            # and so is a tool search the provider would run (see the module docstring).
            return isinstance(value, list) and all(
                isinstance(tool, dict) and (tool.get("type") in {"function", "custom"}
                                            or tool.get("type") == "namespace" and tools(tool.get("tools", []))
                                            or tool.get("type") == "tool_search"
                                            and tool.get("execution") == _CLIENT_EXECUTION)
                for tool in value)
        found = []
        def text(content):
            return content is None or isinstance(content, str) or isinstance(content, list) and all(
                isinstance(part, dict) and (part.get("type") in _RESPONSES_PARTS
                                            or part.get("type") == "input_image" and _responses_image_part(part, found))
                for part in content)
        for item in items:
            kind = item.get("type", "message") if isinstance(item, dict) else None
            if kind not in _RESPONSES_ITEMS:
                raise ValueError("unsupported input item or non-text input")
            if kind == "additional_tools" and not tools(item.get("tools")):
                raise ValueError("server-side tools are not covered")
            if kind in {"tool_search_call", "tool_search_output"} and (
                    item.get("execution") != _CLIENT_EXECUTION
                    or kind == "tool_search_output" and not tools(item.get("tools"))):
                raise ValueError("server-side tools are not covered")
            if kind in {"message", "function_call_output", "custom_tool_call_output"} and not text(
                    item.get("content", item.get("output"))):
                raise ValueError("only text or bounded inline image input is covered")
        if not tools(request.get("tools", [])):
            raise ValueError("server-side tools are not covered")
        output = request.get("max_output_tokens")
        if type(output) is not int or not 1 <= output <= self.max_output_tokens:
            raise ValueError("output allowance exceeds the declared cap")
        return self._total(payload, len(items), output, found)


def input_modalities(driver, options=None):
    """What this bound admits for ``driver``, for the launch preflight: images need a declared per-image cost."""
    declared = (options or {}).get("image_tokens_per_image")
    return ("text", "image") if getattr(driver, "image_input", False) and declared is not None else ("text",)


def create(*, driver, max_output_tokens, template_tokens=1024, message_tokens=32, image_tokens_per_image=None,
           fill_output_tokens=None, accept_output_alias=False, admit_response_format=False,
           admit_thinking=False, min_output_tokens=None):
    return DeclaredApiBound(driver, max_output_tokens=max_output_tokens,
                            template_tokens=template_tokens, message_tokens=message_tokens,
                            image_tokens_per_image=image_tokens_per_image, fill_output_tokens=fill_output_tokens,
                            accept_output_alias=accept_output_alias, admit_response_format=admit_response_format,
                            admit_thinking=admit_thinking, min_output_tokens=min_output_tokens)


create.input_modalities = input_modalities
