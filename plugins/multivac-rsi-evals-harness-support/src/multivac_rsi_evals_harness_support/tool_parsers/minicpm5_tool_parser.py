"""vLLM tool parser for MiniCPM5 XML calls, loaded with ``--tool-parser-plugin``.

Select with ``--tool-call-parser minicpm5``. The grammar lives in
``minicpm5_tools``; this module only adapts it to vLLM's OpenAI server types
(vLLM 0.16 module layout). ``<function`` and ``<param`` are special tokens of
the MiniCPM5 tokenizer, so tool requests keep special tokens in decoded text.
"""
from __future__ import annotations

import json
import os
import sys
from collections.abc import Sequence

from vllm.entrypoints.chat_utils import make_tool_call_id
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.engine.protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
)
from vllm.tool_parsers.abstract_tool_parser import ToolParser, ToolParserManager

try:
    from multivac_rsi_evals_harness_support.tool_parsers.minicpm5_tools import (
        StreamScanner,
        split_complete,
        typed_arguments,
    )
except ImportError:
    # vLLM imports a plugin file by path, so its sibling grammar module may not be
    # importable on PYTHONPATH in a standalone serving environment.
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from minicpm5_tools import StreamScanner, split_complete, typed_arguments  # noqa: E402


@ToolParserManager.register_module("minicpm5")
class MiniCPM5ToolParser(ToolParser):
    def __init__(self, tokenizer):
        super().__init__(tokenizer)
        self._scanner = StreamScanner()

    def adjust_request(self, request: ChatCompletionRequest) -> ChatCompletionRequest:
        request = super().adjust_request(request)
        if request.tools and request.tool_choice != "none":
            request.skip_special_tokens = False
        return request

    def _record(self, name: str, arguments: dict) -> str:
        encoded = json.dumps(arguments, ensure_ascii=False)
        self.current_tool_id += 1
        self.prev_tool_call_arr.append({"name": name, "arguments": arguments})
        self.streamed_args_for_tool.append(encoded)
        self.current_tool_name_sent = True
        return encoded

    def extract_tool_calls(self, model_output: str, request: ChatCompletionRequest) -> ExtractedToolCallInformation:
        content, calls = split_complete(model_output)
        if not calls:
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
        tool_calls = [ToolCall(type="function", function=FunctionCall(
            name=call.name, arguments=json.dumps(typed_arguments(call, request.tools), ensure_ascii=False)))
            for call in calls]
        return ExtractedToolCallInformation(tools_called=True, tool_calls=tool_calls,
                                            content=content if content.strip() else None)

    def extract_tool_calls_streaming(self, previous_text: str, current_text: str, delta_text: str,
                                     previous_token_ids: Sequence[int], current_token_ids: Sequence[int],
                                     delta_token_ids: Sequence[int], request: ChatCompletionRequest) -> DeltaMessage | None:
        if self._scanner.cursor > len(current_text):
            self._scanner = StreamScanner()
        content, deltas = [], []
        for kind, value in self._scanner.feed(current_text):
            if kind == "content":
                content.append(value)
                continue
            arguments = typed_arguments(value, request.tools)
            encoded = self._record(value.name, arguments)
            deltas.append(DeltaToolCall(index=self.current_tool_id, type="function", id=make_tool_call_id(),
                function=DeltaFunctionCall(name=value.name, arguments=encoded).model_dump(exclude_none=True)))
        if not content and not deltas:
            return None
        return DeltaMessage(content="".join(content) or None, tool_calls=deltas)
