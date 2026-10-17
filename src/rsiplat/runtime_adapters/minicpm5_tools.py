"""MiniCPM5 XML tool-call grammar, independent of any serving framework.

The model's chat template asks for calls of the form

    <function name="NAME"><param name="P">VALUE</param>...</function>

where a VALUE containing ``<``, ``&`` or a newline is wrapped in
``<![CDATA[...]]>``. Values are text; the declared JSON schema of the
requested tool decides how a value becomes a JSON argument.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Mapping, Sequence

FUNCTION_START = "<function"
FUNCTION_END = "</function>"
PARAM_START = "<param"
PARAM_END = "</param>"
CDATA_START = "<![CDATA["
CDATA_END = "]]>"
# Template-only separator between content and calls; never part of content.
TOOL_SEPARATOR = "<tool_sep>"
_HELD_PREFIXES = (FUNCTION_START, TOOL_SEPARATOR)

_NAME_ATTRIBUTE = re.compile(r'\s+name\s*=\s*"([^"]*)"\s*>')


class Incomplete(Exception):
    """The text ends inside a call; more output is required."""


class Malformed(ValueError):
    """The text cannot be a call in the documented grammar."""


@dataclass(frozen=True)
class ParsedCall:
    name: str
    arguments: dict = field(default_factory=dict)


def _attribute(text: str, position: int) -> tuple[str, int]:
    match = _NAME_ATTRIBUTE.match(text, position)
    if match is None:
        if ">" not in text[position:]:
            raise Incomplete()
        raise Malformed("tag requires one name attribute")
    return match.group(1), match.end()


def _param_value(text: str, position: int) -> tuple[str, int]:
    if text.startswith(CDATA_START, position):
        end = text.find(CDATA_END, position + len(CDATA_START))
        if end < 0:
            raise Incomplete()
        value = text[position + len(CDATA_START):end]
        position = end + len(CDATA_END)
        if not text.startswith(PARAM_END, position):
            if PARAM_END.startswith(text[position:]):
                raise Incomplete()
            raise Malformed("CDATA value must close its parameter")
        return value, position + len(PARAM_END)
    if len(text) - position < len(CDATA_START) and CDATA_START.startswith(text[position:]):
        raise Incomplete()
    end = text.find(PARAM_END, position)
    if end < 0:
        raise Incomplete()
    return text[position:end], end + len(PARAM_END)


def parse_call(text: str, position: int) -> tuple[ParsedCall, int]:
    """Parse one call starting at ``position``; return it and the next index."""
    if not text.startswith(FUNCTION_START, position):
        raise Malformed("call must start with <function")
    name, position = _attribute(text, position + len(FUNCTION_START))
    if not name.strip():
        raise Malformed("function name is empty")
    arguments: dict[str, str] = {}
    while True:
        while position < len(text) and text[position].isspace():
            position += 1
        if position >= len(text):
            raise Incomplete()
        if text.startswith(FUNCTION_END, position):
            return ParsedCall(name, arguments), position + len(FUNCTION_END)
        if text.startswith(PARAM_START, position):
            key, position = _attribute(text, position + len(PARAM_START))
            if key in arguments:
                raise Malformed("duplicate parameter")
            arguments[key], position = _param_value(text, position)
            continue
        remainder = text[position:]
        if any(token.startswith(remainder) for token in (FUNCTION_END, PARAM_START)):
            raise Incomplete()
        raise Malformed("unexpected text inside a call")


def _function_schema(tool: object):
    function = tool.get("function") if isinstance(tool, Mapping) else getattr(tool, "function", None)
    if function is None:
        return None, None
    get = function.get if isinstance(function, Mapping) else (lambda key: getattr(function, key, None))
    return get("name"), get("parameters")


def _properties(tools: Sequence[object] | None, name: str) -> Mapping[str, object]:
    for tool in tools or ():
        function_name, parameters = _function_schema(tool)
        if function_name == name:
            properties = parameters.get("properties") if isinstance(parameters, Mapping) else None
            return properties if isinstance(properties, Mapping) else {}
    return {}


def _declared_types(schema: object) -> list[str]:
    if not isinstance(schema, Mapping):
        return []
    declared = schema.get("type")
    if isinstance(declared, str):
        return [declared]
    if isinstance(declared, list):
        return [item for item in declared if isinstance(item, str)]
    for key in ("anyOf", "oneOf"):
        if isinstance(schema.get(key), list):
            return [kind for option in schema[key] for kind in _declared_types(option)]
    return []


def convert_value(value: str, schema: object):
    """Typed JSON value for a declared parameter; undeclared values stay text."""
    stripped = value.strip()
    for kind in _declared_types(schema):
        try:
            if kind == "string":
                return value
            if kind == "integer":
                return int(stripped)
            if kind == "number":
                return float(stripped) if re.search(r"[.eE]", stripped) else int(stripped)
            if kind == "boolean" and stripped.lower() in {"true", "false"}:
                return stripped.lower() == "true"
            if kind == "null" and stripped.lower() in {"null", "none"}:
                return None
            if kind in {"object", "array"}:
                parsed = json.loads(stripped)
                if isinstance(parsed, dict if kind == "object" else list):
                    return parsed
        except ValueError:
            continue
    return value


def typed_arguments(call: ParsedCall, tools: Sequence[object] | None) -> dict:
    properties = _properties(tools, call.name)
    return {key: convert_value(value, properties.get(key)) for key, value in call.arguments.items()}


def _held_suffix(text: str) -> int:
    """Length of a trailing partial tag that must wait for more output."""
    for length in range(min(max(map(len, _HELD_PREFIXES)) - 1, len(text)), 0, -1):
        if any(prefix.startswith(text[-length:]) for prefix in _HELD_PREFIXES):
            return length
    return 0


class StreamScanner:
    """Turn cumulative model text into content and complete-call events.

    Content is released as soon as it cannot begin a call; a call is released
    whole once its closing tag arrives. Malformed markup is passed through as
    content rather than discarded.
    """

    def __init__(self):
        self.cursor = 0

    def feed(self, text: str, *, final: bool = False) -> list[tuple[str, object]]:
        events: list[tuple[str, object]] = []
        content: list[str] = []

        def flush():
            if content:
                joined = "".join(content).replace(TOOL_SEPARATOR, "")
                if joined:
                    events.append(("content", joined))
                content.clear()

        if self.cursor > len(text):
            raise ValueError("cumulative model text shrank")
        while self.cursor < len(text):
            segment = text[self.cursor:]
            start = segment.find(FUNCTION_START)
            if start < 0:
                keep = 0 if final else _held_suffix(segment)
                content.append(segment[:len(segment) - keep])
                self.cursor += len(segment) - keep
                break
            content.append(segment[:start])
            self.cursor += start
            try:
                call, end = parse_call(text, self.cursor)
            except Incomplete:
                if final:
                    content.append(text[self.cursor:])
                    self.cursor = len(text)
                break
            except Malformed:
                content.append(FUNCTION_START)
                self.cursor += len(FUNCTION_START)
                continue
            flush()
            events.append(("call", call))
            self.cursor = end
        flush()
        return events


def split_complete(text: str) -> tuple[str, list[ParsedCall]]:
    """All content outside calls and every complete call in a finished output."""
    content, calls = [], []
    for kind, value in StreamScanner().feed(text, final=True):
        (calls if kind == "call" else content).append(value)
    return "".join(content), calls
