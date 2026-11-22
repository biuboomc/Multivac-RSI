"""Each harness engine's own session trace, read as activity.

A run's console could say that the Agent called a tool and not which one, with
what, or for how long. All of that was recorded -- every engine writes its own
session file, and the runner archives it (:mod:`multivac_rsi.runner.trace_evidence`)
-- but each engine writes it in its own shape, and nothing read any of them.

One function per engine turns that engine's records into the same few facts:
a tool call (name, call id, arguments, when it started and ended, whether it
failed, what it gave back), a model reply (when, which model, how many
tokens), and what the Agent said -- its reply text, and its reasoning where the
engine wrote that down in words (:meth:`Trace.said`). The functions
are plugin-shaped: an engine class names its reader in ``native_activity``
(``module:function``), exactly as it declares ``native_trace_export``, so an
engine registered from outside the platform brings its reader with it and
:mod:`multivac_rsi.activity` never has a table of engines to keep in step.

What a reader is given is ``(records, trace)``: ``records`` yields
``(line_number, record)`` for one member file of the archive, in file order,
and ``trace`` is the :class:`Trace` it reports into. A reader says what it
*found*; pairing calls with results, redaction and the row format are the
platform's and live in :class:`Trace` and :mod:`multivac_rsi.activity`.

Every reader also says what it did not understand. A record whose kind it has
never been written for goes to :meth:`Trace.unrecognized` rather than being
skipped in silence, so a new version of an engine that starts writing its tool
calls differently shows up as a count with a name and not as a quiet timeline.

Token counts are normalised to one meaning, because the engines disagree:
``input`` is input that was *not* read from a cache, ``cached`` is input that
was, ``cache_write`` is input written to one, ``output`` is everything the
model produced including its reasoning, and ``reasoning`` is the part of
``output`` that was reasoning. ``total`` is the engine's own total where it
records one.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone

#: How a tool call ended, as a reader reports it.
OK, FAILED, OPEN, ORPHAN = "ok", "failed", "open", "orphan"
#: What a model call was for.
REPLY, COMPACTION = "reply", "compaction"
#: What the Agent said, as a reader reports it: its reply text, or its
#: reasoning when the engine wrote that down in plain words.
TEXT, THINKING = "text", "thinking"
#: The most of one output or one piece of text a :class:`Trace` keeps. More
#: than any recorded on this site (the longest tool output is under 200 000
#: characters); a longer one keeps this much and its full length.
KEEP = 1_000_000


def seconds_from_ms(value) -> float | None:
    """Epoch seconds from an epoch-milliseconds number, or None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value / 1000.0


def seconds_from_iso(value) -> float | None:
    """Epoch seconds from an ISO-8601 instant (``...Z`` or with an offset), or None."""
    if not isinstance(value, str) or not value:
        return None
    try:
        moment = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith(("Z", "z")) else value)
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.timestamp()


def _count(value) -> int:
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0


def tokens(*, input=0, cached=0, cache_write=0, output=0, reasoning=0, total=None) -> dict:
    """One reply's token counts in the one meaning the module documents."""
    counts = {"input": _count(input), "cached": _count(cached), "cache_write": _count(cache_write),
              "output": _count(output), "reasoning": _count(reasoning)}
    counts["total"] = (_count(total) if total is not None
                       else counts["input"] + counts["cached"] + counts["cache_write"] + counts["output"])
    return counts


def _text(content, limit: int = 4000) -> str:
    """The text of a tool result, whichever of the usual shapes it is in."""
    if isinstance(content, str):
        return content[:limit]
    if isinstance(content, dict):
        return _text(content.get("text") if "text" in content else content.get("content"), limit)
    if isinstance(content, list):
        parts = []
        for item in content:
            text = _text(item, limit)
            if text:
                parts.append(text)
            if sum(len(part) for part in parts) >= limit:
                break
        return "\n".join(parts)[:limit]
    return ""


def full_text(content) -> str:
    """All the text of a tool result or a message part, whichever of the usual shapes it is in."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return full_text(content.get("text") if "text" in content else content.get("content"))
    if isinstance(content, list):
        return "\n".join(part for part in (full_text(item) for item in content) if part)
    return ""


def kept(content) -> tuple[str, int]:
    """``(text, length)``: the text of ``content``, at most :data:`KEEP` of it, and how long it all was."""
    text = full_text(content)
    return text[:KEEP], len(text)


class Trace:
    """What one reader found in one member file.

    ``call`` and ``result`` may arrive in any order and are paired by call id.
    A call with no result stays :data:`OPEN` (the session ended inside it, or
    the file is a mid-run snapshot); a result with no call is an
    :data:`ORPHAN` and is kept, named if the result names its tool, because a
    result nobody asked for is exactly the kind of thing a reader of a trace
    should be shown rather than spared.
    """

    def __init__(self) -> None:
        self._calls: dict[str, dict] = {}
        self._orphans: list[dict] = []
        self._turns: list[dict] = []
        self._said: list[dict] = []
        #: Reasoning the engine recorded with no words in it -- empty, or
        #: encrypted -- which is therefore not shown; counted so that its
        #: absence from a timeline has a number beside it.
        self.thinking_withheld = 0
        #: Record kinds the reader was not written for, with how many of each.
        self.unknown: Counter = Counter()
        #: Call ids seen more than once as a call (the first is kept).
        self.repeated_calls = 0
        #: Records the reader consumed, by what it made of them.
        self.used: Counter = Counter()
        self.model = ""

    # -- what a reader reports -------------------------------------------
    def call(self, call_id, name, arguments, at, line: int) -> None:
        call_id = str(call_id or "")
        self.used["call"] += 1
        if call_id in self._calls and self._calls[call_id].get("line") is not None:
            self.repeated_calls += 1
            return
        held = self._calls.setdefault(call_id, {"call_id": call_id})
        held.update({"name": str(name or held.get("name") or ""), "arguments": arguments,
                     "started": at, "line": line, "model": self.model})

    def result(self, call_id, at, line: int, *, ok: bool = True, error="", exit_code=None,
               name=None, still_running: bool = False, output=None) -> None:
        """A call's result. ``output`` is what the tool gave back, in whatever shape the engine wrote it."""
        call_id = str(call_id or "")
        self.used["result"] += 1
        held = self._calls.get(call_id)
        outcome = {"ended": None if still_running else at, "end_line": line,
                   "status": OPEN if still_running else OK if ok else FAILED,
                   "error": "" if ok else _text(error, 600),
                   "exit_code": exit_code if isinstance(exit_code, int) and not isinstance(exit_code, bool) else None,
                   "output": None if still_running else kept(output)}
        if held is None:
            held = self._calls.setdefault(call_id, {"call_id": call_id, "name": str(name or ""), "line": None})
        if "status" in held and held.get("line") is not None:
            # A second result for one call: the first stands.
            return
        held.update(outcome)
        if name and not held.get("name"):
            held["name"] = str(name)

    def turn(self, *, ended, line: int, model="", counts: dict | None = None, started=None, turn_id="",
             label: str = REPLY) -> None:
        self.used["turn"] += 1
        self._turns.append({"started": started, "ended": ended, "line": line, "model": str(model or self.model or ""),
                            "tokens": counts, "turn_id": str(turn_id or ""), "label": label})

    def said(self, kind: str, content, at, line: int) -> None:
        """Something the Agent wrote that is not a tool call: :data:`TEXT` or :data:`THINKING`.

        Reasoning with no words in it is counted in :attr:`thinking_withheld`
        and not kept; an empty reply text is not anything at all.
        """
        text, length = kept(content)
        if not text.strip():
            if kind == THINKING:
                self.thinking_withheld += 1
            return
        self.used["said"] += 1
        self._said.append({"kind": kind, "output": (text, length), "at": at, "line": line, "model": self.model})

    def unrecognized(self, kind) -> None:
        self.unknown[str(kind)] += 1

    # -- what the platform reads back ------------------------------------
    def tools(self) -> Iterator[dict]:
        """Every tool call, paired, in the order the calls were first seen."""
        for held in self._calls.values():
            row = dict(held)
            if row.get("line") is None:
                row.update({"status": ORPHAN, "line": row.get("end_line"), "started": row.get("ended"),
                            "arguments": None})
            elif "status" not in row:
                row.update({"status": OPEN, "ended": None, "end_line": None, "error": "", "exit_code": None,
                            "output": None})
            yield row

    def turns(self) -> Iterator[dict]:
        yield from self._turns

    def texts(self) -> Iterator[dict]:
        """Everything the Agent said, in the order it was found."""
        yield from self._said

    def unpaired(self) -> dict:
        """How many calls have no result, and how many results have no call."""
        rows = list(self.tools())
        return {OPEN: sum(1 for row in rows if row["status"] == OPEN),
                ORPHAN: sum(1 for row in rows if row["status"] == ORPHAN)}


def _arguments(value):
    """Tool arguments as recorded: a JSON string is decoded, anything else kept."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


# ------------------------------------------------------------------ dsh
#: Record kinds of a dsh session file that are not activity. Read off recorded
#: sessions; a kind not listed here and not read below is reported as unknown.
DSH_QUIET = frozenset({
    "session", "permission/preset", "sandbox/mode", "approval/policy", "turn/start", "turn/end",
    "step/end", "system/message", "user/message", "request/header", "request/context",
    "session/title", "agent/inbox/spliced", "todo/write", "goal/change", "subagent/catalog",
    # A reply that failed and was asked for again: the attempt, why, and the retry.
    "assistant/attempt", "llm/retry", "llm/retry-started",
    # Context compaction, except its summary, which is a model call (read below).
    "compaction/start", "compaction/end", "compaction/prune"})


def dsh(records: Iterable[tuple[int, dict]], trace: Trace) -> None:
    """dsh: ``tool/call`` and ``tool/result`` events, ``assistant/message`` for tokens.

    Times are epoch milliseconds in ``time``. A reply's start is the
    ``step/start`` of its (turn, step); its tokens are ``data.usage``, where
    ``inputTokens`` already excludes ``cacheReadTokens``. ``compaction/summary``
    is a model call too -- dsh summarising its own context -- and carries the
    same ``usage``, so it is a model turn of its own kind and its tokens count.
    """
    compaction_started: dict = {}
    step_started: dict = {}
    for line, record in records:
        kind = record.get("type")
        data = record.get("data") if isinstance(record.get("data"), dict) else {}
        at = seconds_from_ms(record.get("time"))
        if kind == "tool/call":
            trace.call(data.get("callId"), data.get("name"), _arguments(data.get("arguments")), at, line)
        elif kind == "tool/result":
            message = data.get("message") if isinstance(data.get("message"), dict) else {}
            source = message.get("source") if isinstance(message.get("source"), dict) else {}
            content = message.get("content") if isinstance(message.get("content"), list) else []
            failed = any(isinstance(item, dict) and item.get("isError") is True for item in content) or "error" in data
            trace.result(source.get("callId"), at, line, ok=not failed,
                         error=data.get("error") if isinstance(data.get("error"), str) else content, output=content)
        elif kind == "step/start":
            step_started[(data.get("turn"), data.get("step"))] = at
        elif kind == "assistant/message":
            message = data.get("message") if isinstance(data.get("message"), dict) else {}
            source = message.get("source") if isinstance(message.get("source"), dict) else {}
            usage = data.get("usage") if isinstance(data.get("usage"), dict) else None
            trace.model = str(source.get("model") or trace.model)
            for block in message.get("content") if isinstance(message.get("content"), list) else ():
                if isinstance(block, dict) and block.get("type") == "text":
                    trace.said(TEXT, block.get("text"), at, line)
                elif isinstance(block, dict) and block.get("type") == "reasoning":
                    trace.said(THINKING, block.get("text") or block.get("reasoning"), at, line)
            trace.turn(started=step_started.get((data.get("turn"), data.get("step"))), ended=at, line=line,
                       model=source.get("model"), turn_id=message.get("id"),
                       counts=None if usage is None else tokens(
                           input=usage.get("inputTokens"), cached=usage.get("cacheReadTokens"),
                           cache_write=usage.get("cacheWriteTokens"), output=usage.get("outputTokens"),
                           reasoning=usage.get("reasoningTokens"), total=usage.get("totalTokens")))
        elif kind == "compaction/summary":
            usage = data.get("usage") if isinstance(data.get("usage"), dict) else None
            trace.turn(started=compaction_started.get(data.get("compactionId")), ended=at, line=line,
                       model=data.get("model"), turn_id=data.get("compactionId"), label=COMPACTION,
                       counts=None if usage is None else tokens(
                           input=usage.get("inputTokens"), cached=usage.get("cacheReadTokens"),
                           cache_write=usage.get("cacheWriteTokens"), output=usage.get("outputTokens"),
                           reasoning=usage.get("reasoningTokens"), total=usage.get("totalTokens")))
        elif kind in DSH_QUIET or str(kind).startswith("web/"):
            if kind == "compaction/start":
                compaction_started[data.get("compactionId")] = at
            trace.used["quiet"] += 1
        else:
            trace.unrecognized(kind)


# ---------------------------------------------------------------- codex
#: Top-level record kinds of a codex rollout that are not activity.
CODEX_QUIET = frozenset({"session_meta", "event_msg", "world_state", "turn_context", "compacted"})
#: ``response_item`` payload kinds that are not activity (a ``message`` is,
#: when the assistant wrote it; ``reasoning`` is read for its words).
CODEX_QUIET_ITEMS = frozenset({"message"})
_CODEX_EXIT = re.compile(r"^Process exited with code (-?\d+)\s*$", re.MULTILINE)


def codex(records: Iterable[tuple[int, dict]], trace: Trace) -> None:
    """codex: ``response_item`` call / call-output pairs, ``token_usage_record`` for tokens.

    A call is any ``response_item`` whose payload carries a ``call_id`` and
    whose kind ends in ``_call``; its result is the same with ``_call_output``.
    ``function_call`` is the one recorded sessions contain; the rule is
    structural so a tool codex records under another kind of call is still a
    call. The exit code is the ``Process exited with code N`` line codex puts
    at the head of a command's output.

    ``input_tokens`` includes the cached part and ``output_tokens`` includes
    the reasoning part, so the first is reduced by ``cached_input_tokens``.
    A rollout with no ``token_usage_record`` (an older codex) falls back to
    the ``token_count`` events, one reply per change of the running total.
    """
    counted: list = []
    fallback: list = []
    previous_total = None
    for line, record in records:
        kind = record.get("type")
        payload = record.get("payload") if isinstance(record.get("payload"), dict) else {}
        at = seconds_from_iso(record.get("timestamp"))
        item = payload.get("type")
        if kind == "response_item" and payload.get("call_id") and str(item).endswith("_call"):
            arguments = payload.get("arguments", payload.get("input", payload.get("action")))
            trace.call(payload.get("call_id"), payload.get("name") or item, _arguments(arguments), at, line)
        elif kind == "response_item" and payload.get("call_id") and str(item).endswith("_call_output"):
            output = payload.get("output")
            text = output if isinstance(output, str) else full_text(output)
            found = _CODEX_EXIT.search(text[:400]) if text else None
            code = int(found.group(1)) if found else None
            trace.result(payload.get("call_id"), at, line, ok=code in (None, 0), error=text, exit_code=code,
                         output=text)
        elif kind == "response_item" and item == "message" and payload.get("role") == "assistant":
            for block in payload.get("content") if isinstance(payload.get("content"), list) else ():
                if isinstance(block, dict) and block.get("type") == "output_text":
                    trace.said(TEXT, block.get("text"), at, line)
        elif kind == "response_item" and item == "reasoning":
            # The words, where the provider sent them; else the summary, which
            # is mostly empty; ``encrypted_content`` is never read.
            words = [part for part in payload.get("content") or () if isinstance(part, dict)]
            summary = [part for part in payload.get("summary") or () if isinstance(part, dict)]
            trace.said(THINKING, words if full_text(words).strip() else summary, at, line)
        elif kind == "response_item" and item in CODEX_QUIET_ITEMS:
            trace.used["quiet"] += 1
        elif kind == "token_usage_record":
            usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
            counted.append((at, line, payload.get("response_id"), usage))
        elif kind == "turn_context":
            trace.model = str(payload.get("model") or trace.model)
            trace.used["quiet"] += 1
        elif kind == "event_msg" and item == "token_count":
            info = payload.get("info") if isinstance(payload.get("info"), dict) else {}
            running = info.get("total_token_usage") if isinstance(info.get("total_token_usage"), dict) else {}
            if running and running.get("total_tokens") != previous_total:
                previous_total = running.get("total_tokens")
                last = info.get("last_token_usage") if isinstance(info.get("last_token_usage"), dict) else {}
                fallback.append((at, line, "", last))
            trace.used["quiet"] += 1
        elif kind in CODEX_QUIET:
            trace.used["quiet"] += 1
        else:
            trace.unrecognized(kind if kind != "response_item" else "response_item/" + str(item))
    for at, line, turn_id, usage in (counted or fallback):
        cached = _count(usage.get("cached_input_tokens"))
        trace.turn(ended=at, line=line, turn_id=turn_id, counts=tokens(
            input=_count(usage.get("input_tokens")) - cached, cached=cached,
            cache_write=usage.get("cache_write_input_tokens"), output=usage.get("output_tokens"),
            reasoning=usage.get("reasoning_output_tokens"), total=usage.get("total_tokens")))


# ---------------------------------------------------------- claude-code
#: Record kinds of a Claude Code session file that are not activity.
CLAUDE_CODE_QUIET = frozenset({
    "attachment", "api-request", "api-request-blob", "api-request-shape", "atis-latch", "last-prompt",
    "queue-operation", "cost-state", "summary", "system", "file-history-snapshot", "mode"})


def claude_code(records: Iterable[tuple[int, dict]], trace: Trace) -> None:
    """Claude Code: ``tool_use`` blocks of ``assistant`` lines, ``tool_result`` blocks of ``user`` lines.

    One reply is written as several lines -- its thinking, its text and each
    tool call -- that all repeat the reply's ``message.id`` and ``usage``, so
    tokens are counted once per id (the last line's, which is the complete
    one). ``api-request-blob`` lines repeat the same blocks as request bodies
    and are not calls. ``input_tokens`` already excludes both cache counts.
    """
    replies: dict[str, dict] = {}
    for line, record in records:
        kind = record.get("type")
        message = record.get("message") if isinstance(record.get("message"), dict) else {}
        content = message.get("content")
        at = seconds_from_iso(record.get("timestamp"))
        if kind == "assistant":
            trace.model = str(message.get("model") or trace.model)
            for block in content if isinstance(content, list) else ():
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    trace.call(block.get("id"), block.get("name"), block.get("input"), at, line)
                elif isinstance(block, dict) and block.get("type") == "text":
                    trace.said(TEXT, block.get("text"), at, line)
                elif isinstance(block, dict) and block.get("type") in ("thinking", "redacted_thinking"):
                    trace.said(THINKING, block.get("thinking"), at, line)
            usage = message.get("usage") if isinstance(message.get("usage"), dict) else None
            reply = str(message.get("id") or "line-%d" % line)
            if usage is not None:
                held = replies.setdefault(reply, {"ended": at, "line": line})
                held.update({"usage": usage, "model": message.get("model")})
            trace.used["reply_line"] += 1
        elif kind == "user":
            for block in content if isinstance(content, list) else ():
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    trace.result(block.get("tool_use_id"), at, line, ok=block.get("is_error") is not True,
                                 error=block.get("content"), output=block.get("content"))
            trace.used["user_line"] += 1
        elif kind in CLAUDE_CODE_QUIET:
            trace.used["quiet"] += 1
        else:
            trace.unrecognized(kind)
    for reply, held in replies.items():
        usage = held["usage"]
        details = usage.get("output_tokens_details") if isinstance(usage.get("output_tokens_details"), dict) else {}
        trace.turn(ended=held["ended"], line=held["line"], model=held.get("model"), turn_id=reply, counts=tokens(
            input=usage.get("input_tokens"), cached=usage.get("cache_read_input_tokens"),
            cache_write=usage.get("cache_creation_input_tokens"), output=usage.get("output_tokens"),
            reasoning=details.get("thinking_tokens")))


# ------------------------------------------------------------------- pi
#: Record kinds of a Pi session file that are not activity.
PI_QUIET = frozenset({"session", "model_change", "thinking_level_change"})


def pi(records: Iterable[tuple[int, dict]], trace: Trace) -> None:
    """Pi: ``toolCall`` blocks of assistant messages, ``toolResult`` messages.

    A call starts when the reply that asked for it was written (the line's
    ``timestamp``) and ends at its result's. ``message.timestamp`` (epoch
    milliseconds) is when the reply's request was sent, so it is the reply's
    start. ``usage.input`` already excludes ``cacheRead``; ``usage.output``
    includes ``reasoning``.
    """
    for line, record in records:
        kind = record.get("type")
        message = record.get("message") if isinstance(record.get("message"), dict) else {}
        at = seconds_from_iso(record.get("timestamp"))
        role = message.get("role")
        if kind == "message" and role == "assistant":
            trace.model = str(message.get("model") or trace.model)
            for block in message.get("content") if isinstance(message.get("content"), list) else ():
                if isinstance(block, dict) and block.get("type") == "toolCall":
                    trace.call(block.get("id"), block.get("name"), _arguments(block.get("arguments")), at, line)
                elif isinstance(block, dict) and block.get("type") == "text":
                    trace.said(TEXT, block.get("text"), at, line)
                elif isinstance(block, dict) and block.get("type") == "thinking":
                    trace.said(THINKING, block.get("thinking"), at, line)
            usage = message.get("usage") if isinstance(message.get("usage"), dict) else None
            trace.turn(started=seconds_from_ms(message.get("timestamp")), ended=at, line=line,
                       model=message.get("model"), turn_id=message.get("responseId") or record.get("id"),
                       counts=None if usage is None else tokens(
                           input=usage.get("input"), cached=usage.get("cacheRead"), cache_write=usage.get("cacheWrite"),
                           output=usage.get("output"), reasoning=usage.get("reasoning"),
                           total=usage.get("totalTokens")))
        elif kind == "message" and role == "toolResult":
            trace.result(message.get("toolCallId"), at, line, ok=message.get("isError") is not True,
                         error=message.get("content"), name=message.get("toolName"), output=message.get("content"))
        elif kind == "message" and role == "user":
            trace.used["quiet"] += 1
        elif kind == "model_change":
            trace.model = str(record.get("modelId") or trace.model)
            trace.used["quiet"] += 1
        elif kind in PI_QUIET:
            trace.used["quiet"] += 1
        else:
            trace.unrecognized(kind if kind != "message" else "message/" + str(role))


# ------------------------------------------------------------- opencode
#: Part kinds of an OpenCode message that are not activity.
OPENCODE_QUIET_PARTS = frozenset({
    "step-start", "step-finish", "patch", "file", "snapshot", "agent", "retry", "compaction", "subtask"})
#: How OpenCode says a tool call ended, as this module's outcome.
_OPENCODE_STATUS = {"completed": OK, "error": FAILED}


def opencode(records: Iterable[tuple[int, dict]], trace: Trace) -> None:
    """OpenCode: ``tool`` parts of assistant messages, which hold call and result together.

    ``state.time.start`` / ``end`` are epoch milliseconds; a part still
    ``pending`` or ``running`` is an open call. ``info.tokens`` keeps
    reasoning apart from output and cache apart from input, so output and
    reasoning are added to give this module's ``output``.
    """
    for line, record in records:
        kind = record.get("type")
        info = record.get("info") if isinstance(record.get("info"), dict) else {}
        if kind == "session":
            trace.used["quiet"] += 1
            continue
        if kind != "message":
            trace.unrecognized(kind)
            continue
        if info.get("role") != "assistant":
            trace.used["quiet"] += 1
            continue
        trace.model = str(info.get("modelID") or trace.model)
        for part in record.get("parts") if isinstance(record.get("parts"), list) else ():
            if not isinstance(part, dict):
                continue
            if part.get("type") in ("text", "reasoning"):
                when = part.get("time") if isinstance(part.get("time"), dict) else {}
                created = info.get("time") if isinstance(info.get("time"), dict) else {}
                trace.said(TEXT if part["type"] == "text" else THINKING, part.get("text"),
                           seconds_from_ms(when.get("start") or created.get("created")), line)
                continue
            if part.get("type") != "tool":
                if part.get("type") not in OPENCODE_QUIET_PARTS:
                    trace.unrecognized("part/" + str(part.get("type")))
                continue
            state = part.get("state") if isinstance(part.get("state"), dict) else {}
            span = state.get("time") if isinstance(state.get("time"), dict) else {}
            meta = state.get("metadata") if isinstance(state.get("metadata"), dict) else {}
            trace.call(part.get("callID"), part.get("tool"), state.get("input"), seconds_from_ms(span.get("start")), line)
            outcome = _OPENCODE_STATUS.get(state.get("status"))
            trace.result(part.get("callID"), seconds_from_ms(span.get("end")), line, ok=outcome != FAILED,
                         error=state.get("error") or state.get("output"), exit_code=meta.get("exit"),
                         still_running=outcome is None, output=state.get("output"))
        used = info.get("tokens") if isinstance(info.get("tokens"), dict) else None
        cache = used.get("cache") if used and isinstance(used.get("cache"), dict) else {}
        span = info.get("time") if isinstance(info.get("time"), dict) else {}
        trace.turn(started=seconds_from_ms(span.get("created")), ended=seconds_from_ms(span.get("completed")),
                   line=line, model=info.get("modelID"), turn_id=info.get("id"),
                   counts=None if used is None else tokens(
                       input=used.get("input"), cached=cache.get("read"), cache_write=cache.get("write"),
                       output=_count(used.get("output")) + _count(used.get("reasoning")),
                       reasoning=used.get("reasoning"), total=used.get("total")))
