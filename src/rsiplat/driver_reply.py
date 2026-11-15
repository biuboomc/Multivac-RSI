"""What one driver reply was, in counts: the facts an empty answer is read from.

A model that answers nothing reaches the caller as ``""``, and an empty string
says nothing about *why*. The reply itself does: the provider reports how many
tokens went to the prompt, to the completion and -- on a reasoning model -- to
hidden reasoning, and it says why generation stopped. Every ``llm`` ledger row
used to carry ``data: {}`` and a token figure estimated from string lengths,
so on tasr26 (rsihub ``mutate``, deepseek-v4.1-flash, 2026-11-15) the run's own
record could not tell an exhausted output limit from a refusal, a filter or a
parser that dropped the text.

Reproduced from that run's own records, the reply was::

    finish_reason: "length"
    message: {role, reasoning_content: <~100k chars>, content: ""}
    usage: {prompt_tokens: 1063, completion_tokens: 24384,
            completion_tokens_details: {reasoning_tokens: 24384, text_tokens: 0}}

-- the whole output limit (``max_tokens`` 8000 + ``reasoning_allowance`` 16384)
spent on reasoning before the first character of the answer. So these facts are
what a ledger row records and what :func:`empty_reply_cause` reads.

**Counts only, never text.** A reply's text, its reasoning and its prompt never
enter these facts; whether a reasoning field came back is a boolean.
"""

from __future__ import annotations

from typing import Any, Mapping

#: Provider spellings of "stopped because the output limit was reached":
#: OpenAI chat ``length``, Anthropic Messages ``max_tokens``, OpenAI Responses
#: ``incomplete_details.reason`` ``max_output_tokens``.
LENGTH_REASONS = frozenset({"length", "max_tokens", "max_output_tokens"})

#: Provider spellings of "a content filter stopped the reply".
FILTER_REASONS = frozenset({"content_filter", "refusal", "safety"})

#: Where a chat-completions message carries hidden reasoning, by provider.
CHAT_REASONING_FIELDS = ("reasoning_content", "reasoning", "thinking")

#: The keys :func:`reply_facts` may produce; a ledger row's ``reply`` carries
#: only these, so a reader can rely on the set.
FACT_KEYS = frozenset({"prompt_tokens", "completion_tokens", "reasoning_tokens",
                       "finish_reason", "content_empty", "reasoning_returned",
                       "output_limit", "reasoning_allowance", "content_shape"})


def _count(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _joined_parts(parts: Any, kinds: tuple[str, ...]) -> str | None:
    """The text parts of a content list joined; "" for a list without any.

    A list with only reasoning or tool blocks is a well-formed reply whose
    answer is empty -- what a reasoning model sends when its limit ran out --
    so it is "" and reaches :func:`empty_reply_cause`, not a transport error.
    """
    if not isinstance(parts, list):
        return None
    return "".join(str(part.get("text") or "") for part in parts
                   if isinstance(part, Mapping) and part.get("type") in kinds)


def reply_text(response: Mapping[str, Any], *, protocol: str) -> str | None:
    """The answer text of one reply, or None when the reply carries no text slot.

    Chat-completions ``content`` is a string on most providers and a list of
    ``{"type": "text", "text": ...}`` parts on some; both are text. Reasoning
    fields are never the answer.
    """
    if protocol == "messages":
        return _joined_parts(response.get("content"), ("text",))
    if protocol == "responses":
        output = response.get("output")
        if not isinstance(output, list):
            return None
        blocks = [block for item in output if isinstance(item, Mapping)
                  and item.get("type") == "message" for block in item.get("content") or ()]
        return _joined_parts(blocks, ("output_text",))
    choices = response.get("choices") or []
    if not choices or not isinstance(choices[0], Mapping):
        return None
    message = choices[0].get("message")
    if not isinstance(message, Mapping):
        return None
    content = message.get("content")
    if isinstance(content, str):
        return content
    return _joined_parts(content, ("text", "output_text"))


def _content_shape(response: Mapping[str, Any], protocol: str) -> str:
    if protocol != "chat_completions":
        return "blocks"
    choices = response.get("choices") or []
    message = choices[0].get("message") if choices and isinstance(choices[0], Mapping) else None
    content = message.get("content") if isinstance(message, Mapping) else None
    if content is None:
        return "absent"
    return "string" if isinstance(content, str) else ("parts" if isinstance(content, list) else "other")


def reply_facts(response: Mapping[str, Any], *, protocol: str) -> dict[str, Any]:
    """Counts and stop reason of one reply; never its text.

    ``reasoning_tokens`` is present only when the provider reported it.
    """
    usage = response.get("usage") if isinstance(response.get("usage"), Mapping) else {}
    text = reply_text(response, protocol=protocol)
    facts: dict[str, Any] = {"content_empty": not (text or "").strip(),
                             "content_shape": _content_shape(response, protocol)}
    if protocol == "messages":
        facts["prompt_tokens"] = _count(usage.get("input_tokens"))
        facts["completion_tokens"] = _count(usage.get("output_tokens"))
        facts["finish_reason"] = response.get("stop_reason")
        facts["reasoning_returned"] = any(
            isinstance(block, Mapping) and block.get("type") in ("thinking", "redacted_thinking")
            for block in response.get("content") or ())
    elif protocol == "responses":
        facts["prompt_tokens"] = _count(usage.get("input_tokens"))
        facts["completion_tokens"] = _count(usage.get("output_tokens"))
        details = usage.get("output_tokens_details")
        if isinstance(details, Mapping) and _count(details.get("reasoning_tokens")) is not None:
            facts["reasoning_tokens"] = details["reasoning_tokens"]
        incomplete = response.get("incomplete_details")
        facts["finish_reason"] = (incomplete.get("reason") if isinstance(incomplete, Mapping)
                                  and incomplete.get("reason") else response.get("status"))
        facts["reasoning_returned"] = any(
            isinstance(item, Mapping) and item.get("type") == "reasoning"
            for item in response.get("output") or ())
    else:
        facts["prompt_tokens"] = _count(usage.get("prompt_tokens"))
        facts["completion_tokens"] = _count(usage.get("completion_tokens"))
        details = usage.get("completion_tokens_details")
        if isinstance(details, Mapping) and _count(details.get("reasoning_tokens")) is not None:
            facts["reasoning_tokens"] = details["reasoning_tokens"]
        choices = response.get("choices") or []
        choice = choices[0] if choices and isinstance(choices[0], Mapping) else {}
        facts["finish_reason"] = choice.get("finish_reason")
        message = choice.get("message") if isinstance(choice.get("message"), Mapping) else {}
        facts["reasoning_returned"] = any(
            isinstance(message.get(name), str) and bool(message.get(name))
            for name in CHAT_REASONING_FIELDS)
    if not isinstance(facts.get("finish_reason"), str):
        facts["finish_reason"] = None
    return facts


def usage_facts(usage: Mapping[str, Any] | None) -> dict[str, Any]:
    """The counts in a bare provider ``usage`` object, for paths that see no reply.

    A streamed receipt and an evaluated policy's provider usage carry counters
    but no message, so content and stop reason are not known there -- and are
    left out rather than guessed.
    """
    if not isinstance(usage, Mapping):
        return {}
    facts: dict[str, Any] = {}
    prompt = _count(usage.get("prompt_tokens", usage.get("input_tokens")))
    completion = _count(usage.get("completion_tokens", usage.get("output_tokens")))
    if prompt is not None:
        facts["prompt_tokens"] = prompt
    if completion is not None:
        facts["completion_tokens"] = completion
    for key in ("completion_tokens_details", "output_tokens_details"):
        details = usage.get(key)
        if isinstance(details, Mapping) and _count(details.get("reasoning_tokens")) is not None:
            facts["reasoning_tokens"] = details["reasoning_tokens"]
    return facts


def checked_facts(facts: Any) -> dict[str, Any]:
    """``facts`` restricted to :data:`FACT_KEYS` and to counts, flags and short names.

    The ledger is durable and shared, so what goes into a row is checked here
    rather than trusted: an int must be a non-negative int, a flag a bool and a
    reason a short string -- anything else is dropped, never coerced.
    """
    if not isinstance(facts, Mapping):
        return {}
    out: dict[str, Any] = {}
    for key, value in facts.items():
        if key not in FACT_KEYS:
            continue
        if key in ("content_empty", "reasoning_returned"):
            if type(value) is bool:
                out[key] = value
        elif key in ("finish_reason", "content_shape"):
            if value is None or (isinstance(value, str) and len(value) <= 64):
                out[key] = value
        elif _count(value) is not None:
            out[key] = value
    return out


def empty_reply_cause(facts: Mapping[str, Any] | None) -> str:
    """Why a reply had no text, named from what the reply reported.

    A reasoning-allowance hint is given only when that is what happened: the
    output limit was reached (``finish_reason`` length) with every completion
    token spent on reasoning. Anything else is named as itself, so a filter
    is not reported as a token limit and a tool call not as a refusal.
    """
    if not facts:
        return ("the driver reported nothing about the reply (no finish reason, no "
                "token counts), so the cause is not known from this run's records")
    finish = facts.get("finish_reason")
    completion = facts.get("completion_tokens")
    reasoning = facts.get("reasoning_tokens")
    limit = facts.get("output_limit")
    allowance = facts.get("reasoning_allowance") or 0
    stated = "finish_reason=%s, completion_tokens=%s%s%s" % (
        finish, completion,
        "" if reasoning is None else ", reasoning_tokens=%s" % reasoning,
        "" if limit is None else ", output limit %s" % limit)
    if finish in LENGTH_REASONS:
        exhausted = (reasoning is not None and completion is not None
                     and completion > 0 and reasoning >= completion)
        if exhausted:
            if allowance:
                return ("the output limit was reached with every completion token spent on "
                        "hidden reasoning (%s); the declared loop.driver.reasoning_allowance "
                        "of %d was not enough for this ask -- raise it" % (stated, allowance))
            return ("the output limit was reached with every completion token spent on "
                    "hidden reasoning (%s), and this driver declares no "
                    "reasoning_allowance -- declare loop.driver.reasoning_allowance" % stated)
        if reasoning is None and facts.get("reasoning_returned"):
            return ("the output limit was reached before any answer text (%s); the "
                    "provider returned reasoning but did not count it, so whether reasoning "
                    "used the limit is not reported -- raise loop.driver.reasoning_allowance "
                    "or the operation's max_tokens" % stated)
        return ("the output limit was reached before any answer text (%s); raise the "
                "operation's max_tokens" % stated)
    if finish in FILTER_REASONS:
        return ("the provider's content filter stopped the reply (%s); this is not a token "
                "limit, and no output setting changes it" % stated)
    if finish in ("tool_calls", "function_call", "tool_use"):
        return ("the model answered with a tool call instead of text (%s)" % stated)
    if finish in ("stop", "end_turn", "completed", "stop_sequence"):
        where = (" -- its reply carried only reasoning, which is never the answer"
                 if facts.get("reasoning_returned") else "")
        return ("the model finished normally and returned no answer text (%s)%s"
                % (stated, where))
    return "the reply stopped with %s and carried no answer text" % stated
