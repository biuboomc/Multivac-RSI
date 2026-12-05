"""Fixed tool transport over MiniCPM-o's own streaming text output.

No planner is called. Only complete model-emitted [[tool_call]] JSON frames become
calls; the benchmark's existing authorization and virtual tools execute them.
Audio is never replaced with the diagnostic text. This is an adapted track,
separately named from upstream's native no-tool protocol.

Since 2026-11-25 the three decisions inside that protocol -- how the model is
told about tools, how its text is read as calls, and how a tool result is
written back -- are the Agent's, and they are the only part that is. They run
in a side process through ``candidate_bridge``; everything in this file is
fixed: the session, the audio ticks, the audit records, the identity of a call,
the requirement that a result be acknowledged, and the rule that an incomplete
frame is never executed. See ``agent_tool_protocol.md``.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

PROTOCOL = "minicpmo-native-text-tool-v1"
#: The event the fixed transport puts the model's own text into. The protocol
#: is read from these on the episode side, in the process that knows which
#: case is running, so a candidate failure is charged to that case. Each one
#: is numbered by the transport: the session status is read once per tick and
#: an event it shows twice must not become two calls, which is the property
#: the previous shape got from deduplicating on a call id the parser chose.
TEXT_DELTA = "native_text_delta"


def _bridge():
    """The fixed side, however this file was loaded.

    Inside an evaluation the overlay writes both files into the upstream tree,
    so the import is a plain one. Read from the package (tests, review) there
    is no such tree, and the file next to this one is the same file.
    """
    try:
        import multivac_candidate_bridge as module
        return module
    except ImportError:
        spec = importlib.util.spec_from_file_location(
            "mu_candidate_bridge", Path(__file__).with_name("candidate_bridge.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


bridge_module = _bridge()
CandidateProtocolError = bridge_module.CandidateProtocolError
bind_case = bridge_module.bind_case


def open_protocol(label):
    """Load the configured tool protocol into its own side process.

    The runner stages exactly one module -- the candidate's
    ``harness/tool_protocol.py`` or the package default -- and names it in the
    environment, so the original arm and a submitted arm arrive here by the
    same path and differ only in which file was staged.
    """
    sandbox_root = Path(os.environ["MULTIVAC_TOOL_PROTOCOL_SANDBOX"])
    denied = bridge_module.denied_roots_from_env(os.environ)
    return bridge_module.load(os.environ["MULTIVAC_TOOL_PROTOCOL_MODULE"],
                              sandbox=sandbox_root / label,
                              sidecar=os.environ["MULTIVAC_TOOL_PROTOCOL_SIDECAR"],
                              denied_roots=denied,
                              deny_listing=os.environ.get(
                                  "MULTIVAC_TOOL_PROTOCOL_DENY_LISTING", "1") == "1",
                              cover_probes=bridge_module.cover_probes_from_env(os.environ),
                              failure_journal=os.environ.get(
                                  "MULTIVAC_CANDIDATE_HARNESS_ERRORS") or None,
                              require_cover=os.environ.get(
                                  "MULTIVAC_TOOL_PROTOCOL_REQUIRE_COVER", "1") == "1")


class ToolNative:
    """Fixed transport. The model's text is forwarded, never interpreted here."""
    def __init__(self, backend):
        self.backend, self.sequence = backend, 0

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def start(self, **kwargs):
        return self.backend.start(**kwargs)

    def queue_context(self, payload):
        if payload.get("kind") not in {"tool_contract", "tool_result"}:
            raise ValueError("native tool track accepts only public tool contracts/results")
        return self.backend.queue_context(payload)

    def step(self, pcm):
        result = self.backend.step(pcm)
        text = getattr(result, "diagnostic_text", None)
        if text:
            self.sequence += 1
            result.events.append({"type": TEXT_DELTA, "seq": self.sequence, "text": str(text)})
        return result

    def finish(self):
        return self.backend.finish()


def adapter_class(base):
    class NativeToolAdapter(base):
        protocol = None
        protocol_state = None
        delta_seen = 0

        def _context(self, payload, request_id):
            return self.client._post("/sessions/" + self.client.session_id + "/append_context",
                {"payload": payload, "logical_ms": self._status.get("logical_ms", 0),
                 "request_id": request_id})

        def _protocol_failed(self, error):
            """A candidate failure costs this case its score; nothing is retried.

            It is written where the scorer reads it rather than only raised,
            because a case that disappears from the denominator would make a
            broken candidate look like a smaller evaluation.
            """
            bridge_module.record_failure(error)
            if self.protocol is not None:
                self.audit_records.append({"type": "candidate_tool_protocol_failed",
                                           "reason": str(error)[:500],
                                           "receipt": self.protocol.receipt()})
            raise

        def connect(self, system_prompt, tools, modality="audio"):
            if modality != "audio":
                raise ValueError("native tools require actual audio input/output")
            # Start exactly one native session with its default voice settings.
            super().connect("", [], modality)
            schemas = [dict(t.openai_schema) for t in tools]
            self.calls, self.results = {}, {}
            protocol = self.protocol
            self.protocol = None
            if protocol is not None:
                protocol.close()
            self.protocol_state, self.delta_seen = None, 0
            try:
                self.protocol = open_protocol(self.client.session_id)
                text = self.protocol.instructions(system_prompt, schemas)
            except CandidateProtocolError as error:
                self._protocol_failed(error)
            payload = {"kind": "tool_contract", "protocol": PROTOCOL,
                       "instructions": text, "tools": schemas}
            receipt = self._context(payload, "tool-contract")
            self.audit_records.append({"type": "native_tools_contract", "protocol": PROTOCOL,
                                       "receipt": receipt, "external_planner": False,
                                       "tool_protocol": self.protocol.receipt()})

        def run_tick(self, user_audio, tick_number):
            result = super().run_tick(user_audio, tick_number)
            events = []
            for event in self._status.get("events", []):
                # Each delta is read exactly once. The status is a snapshot,
                # not a queue: re-reading one would hand the same model output
                # to the protocol twice and execute the call twice.
                if event.get("type") != TEXT_DELTA or event.get("seq", 0) <= self.delta_seen:
                    continue
                try:
                    parsed, self.protocol_state = self.protocol.parse(
                        event.get("text", ""), self.protocol_state)
                except CandidateProtocolError as error:
                    self._protocol_failed(error)
                self.delta_seen = event.get("seq", 0)
                events.extend(parsed)
            calls = []
            for event in events:
                if event["type"] == "tool_protocol_error":
                    # Not executed, and no longer silent: a malformed frame is
                    # the model's failure and belongs in the audit record.
                    self.audit_records.append({"type": "native_tool_protocol_error",
                                               "reason": event["reason"]})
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
            try:
                record = self.protocol.format_result(call_id, result, bool(is_error))
            except CandidateProtocolError as error:
                self._protocol_failed(error)
            # The candidate shapes the presentation; identity, the error flag
            # and the acknowledgement stay the fixed side's.
            payload = {**record, "kind": "tool_result", "call_id": call_id,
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

        def disconnect(self):
            try:
                return super().disconnect()
            finally:
                protocol = self.protocol
                self.protocol = None
                if protocol is not None:
                    protocol.close()
    return NativeToolAdapter
