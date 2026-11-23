"""Fixed tool transport over MiniCPM-o's own streaming text output.

No planner is called. Only complete model-emitted [[tool_call]] JSON frames become
calls; the benchmark's existing authorization and virtual tools execute them.
Audio is never replaced with the diagnostic text. This is an adapted track,
separately named from upstream's native no-tool protocol.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

PROTOCOL = "minicpmo-native-text-tool-v1"
START, END = "[[tool_call]]", "[[/tool_call]]"
INSTRUCTIONS = ('To call a provided tool, emit [[tool_call]]{"name":"FUNCTION",'
                '"arguments":{...}}[[/tool_call]] in your text stream. Use the public caller_id '
                'from the actual requester. Tool results arrive as tool_result records. '
                'Do not claim an action succeeded before reading its actual result.')


class ToolFrames:
    """Bounded incremental parser. An incomplete or malformed call is never executed."""
    def __init__(self, limit=32768):
        self.buffer, self.sequence, self.limit = "", 0, limit

    def feed(self, delta):
        self.buffer += str(delta)
        out = []
        while True:
            start = self.buffer.find(START)
            if start < 0:
                self.buffer = self.buffer[-(len(START) - 1):]
                break
            self.buffer = self.buffer[start:]
            end = self.buffer.find(END)
            if end < 0:
                if len(self.buffer.encode("utf-8")) > self.limit:
                    self.buffer = ""
                    out.append({"type": "tool_protocol_error", "reason": "frame_size"})
                break
            raw, self.buffer = self.buffer[len(START):end], self.buffer[end + len(END):]
            if len(raw.encode("utf-8")) > self.limit:
                out.append({"type": "tool_protocol_error", "reason": "frame_size"})
                continue
            try:
                call = json.loads(raw)
                if (not isinstance(call, dict) or set(call) != {"name", "arguments"}
                        or not isinstance(call["name"], str) or not call["name"]
                        or not isinstance(call["arguments"], dict)):
                    raise ValueError("call shape")
                self.sequence += 1
                out.append({"type": "native_tool_call", "id": "native-call-%06d" % self.sequence,
                            "name": call["name"], "arguments": call["arguments"]})
            except (ValueError, TypeError):
                out.append({"type": "tool_protocol_error", "reason": "invalid_json_call"})
        return out


class ToolNative:
    def __init__(self, backend):
        self.backend, self.frames = backend, ToolFrames()

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def start(self, **kwargs):
        self.frames = ToolFrames()
        return self.backend.start(**kwargs)

    def queue_context(self, payload):
        if payload.get("kind") not in {"tool_contract", "tool_result"}:
            raise ValueError("native tool track accepts only public tool contracts/results")
        return self.backend.queue_context(payload)

    def step(self, pcm):
        result = self.backend.step(pcm)
        result.events.extend(self.frames.feed(result.diagnostic_text))
        return result

    def finish(self):
        return self.backend.finish()


def adapter_class(base):
    class NativeToolAdapter(base):
        def _context(self, payload, request_id):
            return self.client._post("/sessions/" + self.client.session_id + "/append_context",
                {"payload": payload, "logical_ms": self._status.get("logical_ms", 0),
                 "request_id": request_id})

        def connect(self, system_prompt, tools, modality="audio"):
            if modality != "audio":
                raise ValueError("native tools require actual audio input/output")
            # Start exactly one native session with its default voice settings.
            super().connect("", [], modality)
            schemas = [dict(t.openai_schema) for t in tools]
            self.calls, self.results = {}, {}
            payload = {"kind": "tool_contract", "protocol": PROTOCOL,
                       "instructions": system_prompt + "\n" + INSTRUCTIONS, "tools": schemas}
            receipt = self._context(payload, "tool-contract")
            self.audit_records.append({"type": "native_tools_contract", "protocol": PROTOCOL,
                                       "receipt": receipt, "external_planner": False})

        def run_tick(self, user_audio, tick_number):
            result = super().run_tick(user_audio, tick_number)
            calls = []
            for event in self._status.get("events", []):
                if event.get("type") != "native_tool_call":
                    continue
                call_id = event["id"]
                old = self.calls.get(call_id)
                if old is not None:
                    if old != event:
                        raise ValueError("native tool call identity changed")
                    continue
                self.calls[call_id] = dict(event)
                calls.append(SimpleNamespace(id=call_id, name=event["name"], arguments=event["arguments"]))
            result.tool_calls = calls
            return result

        def send_tool_result(self, call_id, result, request_response=True, is_error=False):
            if call_id not in self.calls:
                raise ValueError("result has no observed native call")
            payload = {"kind": "tool_result", "call_id": call_id, "result": result,
                       "is_error": bool(is_error), "request_response": bool(request_response)}
            if call_id in self.results:
                if self.results[call_id] != payload:
                    raise ValueError("tool result changed after acknowledgment")
                return
            receipt = self._context(payload, "result-" + call_id)
            if not receipt.get("queued"):
                raise RuntimeError("tool result was not acknowledged")
            self.results[call_id] = payload
            self.audit_records.append({"type": "native_tool_result_queued", "call_id": call_id,
                                       "receipt": receipt, "applied": False})
    return NativeToolAdapter
