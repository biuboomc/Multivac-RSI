import importlib
import json
import sys
import types
from dataclasses import dataclass, field

import pytest

from multivac_rsi_evals_harness_support.tool_parsers.minicpm5_tools import (
    Incomplete, Malformed, ParsedCall, StreamScanner, convert_value, parse_call, split_complete, typed_arguments,
)

TOOLS = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {
    "command": {"type": "string"}, "timeout": {"type": "integer"}, "background": {"type": "boolean"},
    "env": {"type": "object"}, "ratio": {"type": "number"}}}}}]


def test_single_call_with_typed_arguments():
    text = 'Run it.<function name="bash"><param name="command">ls -la</param><param name="timeout">30</param>' \
           '<param name="background">false</param><param name="env">{"A": "1"}</param></function>'
    content, calls = split_complete(text)
    assert content == "Run it."
    assert calls == [ParsedCall("bash", {"command": "ls -la", "timeout": "30", "background": "false", "env": '{"A": "1"}'})]
    assert typed_arguments(calls[0], TOOLS) == {"command": "ls -la", "timeout": 30, "background": False, "env": {"A": "1"}}


def test_cdata_values_may_contain_closing_tags_and_newlines():
    body = 'cat > a.xml <<EOF\n<x></param></function>\nEOF'
    text = '<function name="bash"><param name="command"><![CDATA[' + body + ']]></param></function>'
    _, calls = split_complete(text)
    assert calls[0].arguments["command"] == body


def test_undeclared_or_unparseable_values_stay_text():
    assert convert_value("abc", {"type": "integer"}) == "abc"
    assert convert_value("1.5", {"type": "number"}) == 1.5
    assert convert_value("7", {"type": ["null", "integer"]}) == 7
    assert typed_arguments(ParsedCall("other", {"n": "1"}), TOOLS) == {"n": "1"}


def test_multiple_calls_and_separators():
    text = 'a<tool_sep><function name="bash"><param name="command">x</param></function>\n' \
           '<function name="bash"><param name="command">y</param></function>'
    content, calls = split_complete(text)
    assert content == "a\n"
    assert [c.arguments["command"] for c in calls] == ["x", "y"]


@pytest.mark.parametrize("text", ['<function name="bash"><param name="command">x',
                                  '<function name="bash"><param name="command"><![CDATA[x</param>',
                                  '<function name="bash"', '<function name="bash"><par'])
def test_unterminated_calls_are_incomplete(text):
    with pytest.raises(Incomplete):
        parse_call(text, 0)


def test_malformed_markup_is_passed_through_as_content():
    text = '<function>oops</function> after'
    content, calls = split_complete(text)
    assert calls == [] and content == text


def test_duplicate_parameters_are_malformed():
    with pytest.raises(Malformed):
        parse_call('<function name="f"><param name="a">1</param><param name="a">2</param></function>', 0)


def test_streaming_releases_content_early_and_calls_whole():
    text = 'Thinking done. <function name="bash"><param name="command"><![CDATA[echo "<b>"\n]]></param>' \
           '<param name="timeout">5</param></function> tail'
    scanner, events = StreamScanner(), []
    for end in range(1, len(text) + 1):
        events += scanner.feed(text[:end])
    events += scanner.feed(text, final=True)
    content = "".join(v for k, v in events if k == "content")
    calls = [v for k, v in events if k == "call"]
    assert content == "Thinking done.  tail"
    assert calls == [ParsedCall("bash", {"command": 'echo "<b>"\n', "timeout": "5"})]
    # Content before the call is released before the call closes.
    first_call = next(i for i, (k, _) in enumerate(events) if k == "call")
    assert any(k == "content" for k, _ in events[:first_call])


def test_streaming_holds_partial_tag_prefix():
    scanner = StreamScanner()
    assert scanner.feed("hello <func") == [("content", "hello ")]
    assert scanner.feed("hello <funky") == [("content", "<funky")]


def test_final_flush_returns_unterminated_text():
    scanner = StreamScanner()
    scanner.feed('x <function name="bash"><param name="command">ls')
    assert scanner.feed('x <function name="bash"><param name="command">ls', final=True) == [
        ("content", '<function name="bash"><param name="command">ls')]


# vLLM glue, exercised with minimal stand-ins for the vLLM 0.16 types it uses.

@pytest.fixture
def glue(monkeypatch):
    @dataclass
    class DeltaFunctionCall:
        name: str | None = None
        arguments: str | None = None
        def model_dump(self, exclude_none=False):
            return {k: v for k, v in (("name", self.name), ("arguments", self.arguments)) if v is not None or not exclude_none}

    @dataclass
    class DeltaToolCall:
        index: int
        type: str | None = None
        id: str | None = None
        function: dict | None = None

    @dataclass
    class DeltaMessage:
        content: str | None = None
        tool_calls: list = field(default_factory=list)

    @dataclass
    class FunctionCall:
        name: str
        arguments: str

    @dataclass
    class ToolCall:
        type: str
        function: FunctionCall

    @dataclass
    class ExtractedToolCallInformation:
        tools_called: bool
        tool_calls: list
        content: str | None

    class ToolParser:
        def __init__(self, tokenizer):
            self.prev_tool_call_arr, self.current_tool_id = [], -1
            self.current_tool_name_sent, self.streamed_args_for_tool = False, []
        def adjust_request(self, request):
            return request

    class ToolParserManager:
        registered = {}
        @classmethod
        def register_module(cls, name):
            def decorator(obj):
                cls.registered[name] = obj
                return obj
            return decorator

    modules = {
        "vllm": types.ModuleType("vllm"), "vllm.entrypoints": types.ModuleType("vllm.entrypoints"),
        "vllm.entrypoints.chat_utils": types.SimpleNamespace(make_tool_call_id=lambda: "call-1"),
        "vllm.entrypoints.openai": types.ModuleType("vllm.entrypoints.openai"),
        "vllm.entrypoints.openai.chat_completion": types.ModuleType("c"),
        "vllm.entrypoints.openai.chat_completion.protocol": types.SimpleNamespace(ChatCompletionRequest=object),
        "vllm.entrypoints.openai.engine": types.ModuleType("e"),
        "vllm.entrypoints.openai.engine.protocol": types.SimpleNamespace(
            DeltaFunctionCall=DeltaFunctionCall, DeltaMessage=DeltaMessage, DeltaToolCall=DeltaToolCall,
            ExtractedToolCallInformation=ExtractedToolCallInformation, FunctionCall=FunctionCall, ToolCall=ToolCall),
        "vllm.tool_parsers": types.ModuleType("t"),
        "vllm.tool_parsers.abstract_tool_parser": types.SimpleNamespace(ToolParser=ToolParser, ToolParserManager=ToolParserManager),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, "multivac_rsi_evals_harness_support.tool_parsers.minicpm5_tool_parser", raising=False)
    module = importlib.import_module("multivac_rsi_evals_harness_support.tool_parsers.minicpm5_tool_parser")
    assert ToolParserManager.registered["minicpm5"] is module.MiniCPM5ToolParser
    return module.MiniCPM5ToolParser


def test_glue_streaming_matches_vllm_finish_bookkeeping(glue):
    parser = glue(tokenizer=None)
    request = types.SimpleNamespace(tools=TOOLS, tool_choice="auto", skip_special_tokens=True)
    assert parser.adjust_request(request).skip_special_tokens is False
    text = 'ok <function name="bash"><param name="command">ls</param><param name="timeout">3</param></function>'
    deltas = [parser.extract_tool_calls_streaming("", text[:end], "", [], [], [], request) for end in range(1, len(text) + 1)]
    deltas = [d for d in deltas if d is not None]
    assert "".join(d.content or "" for d in deltas) == "ok "
    calls = [c for d in deltas for c in d.tool_calls]
    assert len(calls) == 1 and calls[0].function == {"name": "bash", "arguments": '{"command": "ls", "timeout": 3}'}
    # vLLM's end-of-stream completion sends dumps(prev arguments) minus streamed text.
    expected = json.dumps(parser.prev_tool_call_arr[0]["arguments"], ensure_ascii=False)
    assert expected.replace(parser.streamed_args_for_tool[0], "", 1) == ""


def test_glue_non_streaming(glue):
    parser = glue(tokenizer=None)
    request = types.SimpleNamespace(tools=TOOLS)
    result = parser.extract_tool_calls('<function name="bash"><param name="command">pwd</param></function>', request)
    assert result.tools_called and result.content is None
    assert json.loads(result.tool_calls[0].function.arguments) == {"command": "pwd"}
    plain = parser.extract_tool_calls("no call", request)
    assert not plain.tools_called and plain.content == "no call"
