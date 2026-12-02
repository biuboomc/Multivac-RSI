"""Default candidate tool protocol for Sage-Interaction native full-duplex models.

This file is the package's default candidate: the original arm runs it through
the same loader, static gate and side process as a candidate the Agent submits.
Pure Python standard library only.
"""
import json

#: Named in the audit record and in the protocol receipt.
PROTOCOL = "minicpmo-native-text-tool-v1"
START, END = "[[tool_call]]", "[[/tool_call]]"
DELEGATE = "<|delegate|>"
#: Bytes of model output that may accumulate without closing a frame.
LIMIT = 32768
FRONTEND_PROMPT = 'You are a real-time assistant for streaming audio-video understanding. Inputs arrive incrementally as time-aligned units. For each unit, choose exactly one action: <|listen|>, <|speak|>, or <|delegate|>.\n\n1. Use <|listen|> when:\n   - No relevant event has started or the current input is irrelevant;\n   - An event or user utterance is still in progress; or\n   - There is not enough information for a complete answer.\n\n2. Use <|speak|> only when:\n   - The relevant event or utterance has concluded; or\n   - The available context is sufficient to answer fully.\n   Answer completely, naturally, and concisely. Do not give partial answers or speculate. End the turn when complete.\n\n3. Use <|delegate|> when:\n   - The request needs external, current, user-specific, retrieved, or operational information; or\n   - It needs specialist verification, multi-step calculation, experimental planning, or safety-sensitive troubleshooting.\n   Do not delegate routine facts, simple calculations, ordinary explanations, or questions answerable from the observed stream.\n\nDelegate payloads and tool results are structured data and must never be spoken. Results arrive asynchronously: acknowledge briefly if needed, use <|listen|> while pending, and <|speak|> after the matching result arrives. Time-based reminders, countdowns and scheduled routines are backend tasks: emit a delegate query with the requested timing and reminder content; delegate updates, pauses, resumptions and cancellations too. Preserve ordinary dialogue while pending. Speak the reminder only after the matching delegate_result time_up event arrives.'
DELEGATE_CONTRACT = (
    'To invoke a provided tool, emit <|delegate|>{"name":"FUNCTION","arguments":{...}} '
    'silently (never speak delegate payloads aloud; [[tool_call]]{"name":"FUNCTION",'
    '"arguments":{...}}[[/tool_call]] is also accepted). Use the public caller_id from '
    'the actual requester. Tool results arrive asynchronously as delegate_result records. '
    'Do not claim an action succeeded before reading its actual result.'
)


def _summarize_tools(tools):
    if not tools:
        return ""
    lines = ["Available tools:"]
    for schema in tools:
        if not isinstance(schema, dict):
            continue
        fn = schema.get("function") if isinstance(schema.get("function"), dict) else schema
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            continue
        params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
        props = params.get("properties") if isinstance(params.get("properties"), dict) else {}
        args = []
        for pname, pspec in props.items():
            ptype = pspec.get("type", "any") if isinstance(pspec, dict) else "any"
            args.append(f"{pname}: {ptype}")
        sig = f"{name}({', '.join(args)})"
        desc = fn.get("description")
        if isinstance(desc, str) and desc.strip():
            lines.append(f"- {sig}: {desc.strip()}")
        else:
            lines.append(f"- {sig}")
    return "\n".join(lines) if len(lines) > 1 else ""


def instructions(system_prompt, tools):
    """Build the tool contract injected into the model's system context."""
    parts = []
    if system_prompt:
        parts.append(str(system_prompt))
    parts.append(FRONTEND_PROMPT)
    summary = _summarize_tools(tools)
    if summary:
        parts.append(summary)
    parts.append(DELEGATE_CONTRACT)
    return "\n".join(parts)


def _valid_call(call):
    return (
        isinstance(call, dict)
        and set(call) == {"name", "arguments"}
        and isinstance(call["name"], str)
        and bool(call["name"])
        and isinstance(call["arguments"], dict)
    )


def _is_incomplete_json(body, exc):
    if exc.msg.startswith("Unterminated string"):
        return True
    if exc.pos >= len(body):
        return True
    tail = body[exc.pos:]
    if any(lit.startswith(tail) for lit in ("true", "false", "null")):
        return True
    if tail[0] in ".eE+-" and exc.pos > 0 and body[exc.pos - 1].isdigit():
        return len(tail) == 1 or tail[1:].isdigit()
    if tail == "-" and exc.pos > 0:
        return True
    return False


def parse(delta_text, state):
    """Parse streaming <|delegate|>{...} and [[tool_call]]{...}[[/tool_call]] frames."""
    buffer = str((state or {}).get("buffer", "")) + str(delta_text)
    events = []
    decoder = json.JSONDecoder()
    keep = max(len(START), len(DELEGATE)) - 1

    while True:
        pos_start = buffer.find(START)
        pos_del = buffer.find(DELEGATE)
        if pos_start < 0 and pos_del < 0:
            buffer = buffer[-keep:] if keep > 0 else ""
            break

        if pos_start >= 0 and (pos_del < 0 or pos_start < pos_del):
            buffer = buffer[pos_start:]
            end = buffer.find(END)
            if end < 0:
                if len(buffer.encode("utf-8")) > LIMIT:
                    buffer = ""
                    events.append({"type": "tool_protocol_error", "reason": "frame_size"})
                break
            raw, buffer = buffer[len(START):end], buffer[end + len(END):]
            if len(raw.encode("utf-8")) > LIMIT:
                events.append({"type": "tool_protocol_error", "reason": "frame_size"})
                continue
            try:
                call = json.loads(raw)
                if not _valid_call(call):
                    raise ValueError("call shape")
                events.append({"type": "tool_call", "name": call["name"], "arguments": call["arguments"]})
            except (ValueError, TypeError):
                events.append({"type": "tool_protocol_error", "reason": "invalid_json_call"})
            continue

        buffer = buffer[pos_del:]
        after = buffer[len(DELEGATE):]
        body = after.lstrip()
        if not body:
            if len(buffer.encode("utf-8")) > LIMIT:
                buffer = ""
                events.append({"type": "tool_protocol_error", "reason": "frame_size"})
            break
        if body[0] != "{":
            events.append({"type": "tool_protocol_error", "reason": "invalid_json_call"})
            buffer = after
            continue
        try:
            call, end_idx = decoder.raw_decode(body)
        except json.JSONDecodeError as exc:
            if _is_incomplete_json(body, exc):
                if len(buffer.encode("utf-8")) > LIMIT:
                    buffer = ""
                    events.append({"type": "tool_protocol_error", "reason": "frame_size"})
                break
            events.append({"type": "tool_protocol_error", "reason": "invalid_json_call"})
            buffer = after
            continue

        raw_obj = body[:end_idx]
        buffer = body[end_idx:]
        if len(raw_obj.encode("utf-8")) > LIMIT:
            events.append({"type": "tool_protocol_error", "reason": "frame_size"})
            continue
        if _valid_call(call):
            events.append({"type": "tool_call", "name": call["name"], "arguments": call["arguments"]})
        else:
            events.append({"type": "tool_protocol_error", "reason": "invalid_json_call"})

    return events, {"buffer": buffer}


def format_result(call_id, result, is_error):
    """Format an environment tool result as a Sage-Interaction delegate_result record."""
    del call_id
    return {
        "type": "delegate_result",
        "status": "error" if is_error else "ok",
        "result": result,
    }
