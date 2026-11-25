"""The package's own implementation of the candidate tool protocol.

This file is the *default* candidate: the original arm runs it, and it is
loaded through exactly the same loader, static check and side process as a
candidate the Agent submits, so the two arms differ in which file is read and
in nothing else. It is also the worked example of the interface -- an Agent
rewriting it has this file's three functions as the shape to match.

The interface and what it may assume are frozen in
``agent_tool_protocol.md``. In one line: these three functions are a
pure function of the public conversation. They receive the public system
prompt, the tool schemas, the model's own output text and the environment's
real tool results; they never receive a case, a goal, an expected action or a
score, and the process they run in cannot reach the files that hold them.
"""
import json

#: Named in the audit record and in the protocol receipt.
PROTOCOL = "minicpmo-native-text-tool-v1"
START, END = "[[tool_call]]", "[[/tool_call]]"
#: Bytes of model output that may accumulate without closing a frame.
LIMIT = 32768
INSTRUCTIONS = ('To call a provided tool, emit [[tool_call]]{"name":"FUNCTION",'
                '"arguments":{...}}[[/tool_call]] in your text stream. Use the public caller_id '
                'from the actual requester. Tool results arrive as tool_result records. '
                'Do not claim an action succeeded before reading its actual result.')


def instructions(system_prompt, tools):
    """The tool contract text injected ahead of the model's own instructions.

    ``system_prompt`` is the benchmark's public prompt for this episode and
    ``tools`` the list of OpenAI-shaped tool schemas it is allowed to call.
    """
    return system_prompt + "\n" + INSTRUCTIONS


def parse(delta_text, state):
    """Turn a streaming text delta into tool-call events.

    Returns ``(events, state)``. ``state`` is this implementation's own, and
    the fixed side only carries it from one call to the next. An incomplete or
    malformed frame is never a call: it is either held for more text or
    reported as ``tool_protocol_error``, and the fixed side -- not this
    function -- gives each accepted call its identifier.
    """
    buffer = str((state or {}).get("buffer", "")) + str(delta_text)
    events = []
    while True:
        start = buffer.find(START)
        if start < 0:
            buffer = buffer[-(len(START) - 1):]
            break
        buffer = buffer[start:]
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
            if (not isinstance(call, dict) or set(call) != {"name", "arguments"}
                    or not isinstance(call["name"], str) or not call["name"]
                    or not isinstance(call["arguments"], dict)):
                raise ValueError("call shape")
            events.append({"type": "tool_call", "name": call["name"], "arguments": call["arguments"]})
        except (ValueError, TypeError):
            events.append({"type": "tool_protocol_error", "reason": "invalid_json_call"})
    return events, {"buffer": buffer}


def format_result(call_id, result, is_error):
    """How the environment's real tool result is written back to the model.

    Only presentation is this function's: the fixed side owns ``call_id``,
    ``is_error`` and the acknowledgement, and overwrites them on the record
    this returns. The default hands the result back unchanged.
    """
    return {"result": result}
