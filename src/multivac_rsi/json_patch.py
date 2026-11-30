"""Pure-stdlib RFC 6902 JSON Patch and RFC 6901 JSON Pointer helpers."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any


class JsonPatchError(ValueError):
    """Raised when a JSON Pointer, JSON Patch, or override is invalid or fails."""


def unescape_pointer_token(token: str) -> str:
    """Unescape an RFC 6901 JSON Pointer reference token (~1 -> /, ~0 -> ~)."""
    if not isinstance(token, str):
        raise JsonPatchError(f"JSON Pointer token must be str, got {type(token).__name__}")
    if "~" not in token:
        return token
    out: list[str] = []
    i = 0
    n = len(token)
    while i < n:
        ch = token[i]
        if ch == "~":
            if i + 1 >= n:
                raise JsonPatchError(f"invalid trailing '~' in JSON Pointer token: {token!r}")
            nxt = token[i + 1]
            if nxt == "0":
                out.append("~")
            elif nxt == "1":
                out.append("/")
            else:
                raise JsonPatchError(f"invalid escape '~{nxt}' in JSON Pointer token: {token!r}")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Parse an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"JSON Pointer must be str, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"non-empty JSON Pointer must start with '/': {pointer!r}")
    return tuple(unescape_pointer_token(part) for part in pointer[1:].split("/"))


def _array_index(token: str, length: int, *, allow_append: bool) -> int:
    """Validate and convert an RFC 6901 array index token."""
    if token == "-":
        if allow_append:
            return length
        raise JsonPatchError("'-' array index is only valid when adding/appending")
    if not token or not token.isascii() or not token.isdigit():
        raise JsonPatchError(f"invalid array index token: {token!r}")
    if len(token) > 1 and token.startswith("0"):
        raise JsonPatchError(f"leading-zero array index is invalid in RFC 6901: {token!r}")
    idx = int(token)
    upper = length if allow_append else length - 1
    if idx < 0 or idx > upper:
        raise JsonPatchError(f"array index {idx} out of range for length {length}")
    return idx


def _json_equal(a: Any, b: Any) -> bool:
    """Compare two JSON-decoded values per RFC 6902 (distinguishing bool from int)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b


def _resolve_parent(root: Any, tokens: tuple[str, ...]) -> Any:
    """Walk to the parent container of tokens; fail closed if any ancestor is missing."""
    cur = root
    for tok in tokens[:-1]:
        if isinstance(cur, dict):
            if tok not in cur:
                raise JsonPatchError(f"missing object member {tok!r} in pointer path")
            cur = cur[tok]
        elif isinstance(cur, list):
            cur = cur[_array_index(tok, len(cur), allow_append=False)]
        else:
            raise JsonPatchError(f"cannot traverse into non-container type {type(cur).__name__}")
    return cur


def _get_at(root: Any, tokens: tuple[str, ...]) -> Any:
    if not tokens:
        return root
    parent = _resolve_parent(root, tokens)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"missing object member {last!r}")
        return parent[last]
    if isinstance(parent, list):
        return parent[_array_index(last, len(parent), allow_append=False)]
    raise JsonPatchError(f"cannot index into non-container type {type(parent).__name__}")


def _add_at(root: Any, tokens: tuple[str, ...], value: Any) -> Any:
    val = copy.deepcopy(value)
    if not tokens:
        return val
    parent = _resolve_parent(root, tokens)
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = val
        return root
    if isinstance(parent, list):
        idx = _array_index(last, len(parent), allow_append=True)
        parent.insert(idx, val)
        return root
    raise JsonPatchError(f"cannot add into non-container type {type(parent).__name__}")


def _remove_at(root: Any, tokens: tuple[str, ...]) -> tuple[Any, Any]:
    if not tokens:
        raise JsonPatchError("cannot remove document root")
    parent = _resolve_parent(root, tokens)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"cannot remove missing object member {last!r}")
        return root, parent.pop(last)
    if isinstance(parent, list):
        idx = _array_index(last, len(parent), allow_append=False)
        return root, parent.pop(idx)
    raise JsonPatchError(f"cannot remove from non-container type {type(parent).__name__}")


def _replace_at(root: Any, tokens: tuple[str, ...], value: Any) -> Any:
    val = copy.deepcopy(value)
    if not tokens:
        return val
    parent = _resolve_parent(root, tokens)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"cannot replace missing object member {last!r}")
        parent[last] = val
        return root
    if isinstance(parent, list):
        idx = _array_index(last, len(parent), allow_append=False)
        parent[idx] = val
        return root
    raise JsonPatchError(f"cannot replace inside non-container type {type(parent).__name__}")


def _require_str_field(op_obj: Mapping[str, Any], field: str, index: int) -> str:
    if field not in op_obj:
        raise JsonPatchError(f"patch operation #{index} missing required {field!r}")
    value = op_obj[field]
    if not isinstance(value, str):
        raise JsonPatchError(f"patch operation #{index} {field!r} must be str, got {type(value).__name__}")
    return value


def apply_json_patch(doc: Any, ops: Sequence[Mapping[str, Any]]) -> Any:
    """Atomically apply an RFC 6902 JSON Patch sequence to a deep copy of doc."""
    if isinstance(ops, (str, bytes, bytearray, Mapping)) or not isinstance(ops, Sequence):
        raise JsonPatchError("JSON Patch must be a sequence of operation objects")
    result = copy.deepcopy(doc)
    for index, op_obj in enumerate(ops):
        if not isinstance(op_obj, Mapping):
            raise JsonPatchError(f"patch operation #{index} must be an object, got {type(op_obj).__name__}")
        op = _require_str_field(op_obj, "op", index)
        path = _require_str_field(op_obj, "path", index)
        tokens = parse_pointer(path)
        if op == "add":
            if "value" not in op_obj:
                raise JsonPatchError(f"patch operation #{index} ('add') missing required 'value'")
            result = _add_at(result, tokens, op_obj["value"])
        elif op == "remove":
            result, _ = _remove_at(result, tokens)
        elif op == "replace":
            if "value" not in op_obj:
                raise JsonPatchError(f"patch operation #{index} ('replace') missing required 'value'")
            result = _replace_at(result, tokens, op_obj["value"])
        elif op == "move":
            from_path = _require_str_field(op_obj, "from", index)
            from_tokens = parse_pointer(from_path)
            if len(tokens) > len(from_tokens) and tokens[: len(from_tokens)] == from_tokens:
                raise JsonPatchError(
                    f"patch operation #{index} ('move') cannot move {from_path!r} into its own descendant {path!r}"
                )
            if from_tokens == tokens:
                _get_at(result, from_tokens)
            else:
                result, moved = _remove_at(result, from_tokens)
                result = _add_at(result, tokens, moved)
        elif op == "copy":
            from_path = _require_str_field(op_obj, "from", index)
            copied = _get_at(result, parse_pointer(from_path))
            result = _add_at(result, tokens, copied)
        elif op == "test":
            if "value" not in op_obj:
                raise JsonPatchError(f"patch operation #{index} ('test') missing required 'value'")
            actual = _get_at(result, tokens)
            if not _json_equal(actual, op_obj["value"]):
                raise JsonPatchError(f"patch operation #{index} ('test') failed at {path!r}")
        else:
            raise JsonPatchError(f"unknown JSON Patch op {op!r} at operation #{index}")
    return result


def parse_set_override(spec: str, *, raw_string: bool = False) -> tuple[str, Any]:
    """Parse a PATH=VALUE CLI override using an RFC 6901 pointer."""
    if not isinstance(spec, str) or "=" not in spec:
        raise JsonPatchError(f"override must be formatted as PATH=VALUE: {spec!r}")
    path, _, raw_value = spec.partition("=")
    if not path.startswith("/"):
        raise JsonPatchError(f"override pointer path must start with '/': {path!r}")
    parse_pointer(path)
    if raw_string:
        return path, raw_value
    try:
        value = json.loads(raw_value)
    except json.JSONDecodeError as exc:
        raise JsonPatchError(
            f"invalid JSON value for --set {path}=...: {exc.msg} (use --set-str for a raw string)"
        ) from None
    return path, value


def apply_set_overrides(doc: Any, overrides: Sequence[tuple[str, Any]]) -> Any:
    """Atomically apply (pointer_path, value) overrides to a deep copy of doc."""
    if isinstance(overrides, (str, bytes, bytearray, Mapping)) or not isinstance(overrides, Sequence):
        raise JsonPatchError("set overrides must be a sequence of (path, value) pairs")
    result = copy.deepcopy(doc)
    for path, value in overrides:
        tokens = parse_pointer(path)
        if not tokens:
            raise JsonPatchError("cannot override document root ''")
        parent = _resolve_parent(result, tokens)
        last = tokens[-1]
        if isinstance(parent, dict):
            parent[last] = copy.deepcopy(value)
        elif isinstance(parent, list):
            if last == "-":
                parent.append(copy.deepcopy(value))
            else:
                idx = _array_index(last, len(parent), allow_append=False)
                parent[idx] = copy.deepcopy(value)
        else:
            raise JsonPatchError(f"cannot set member on non-container type {type(parent).__name__}")
    return result


def expand_strings(obj: Any, fn: Callable[[str], str]) -> Any:
    """Recursively apply fn to string leaves without mutating obj."""
    if isinstance(obj, str):
        return fn(obj)
    if isinstance(obj, list):
        return [expand_strings(item, fn) for item in obj]
    if isinstance(obj, tuple):
        return tuple(expand_strings(item, fn) for item in obj)
    if isinstance(obj, dict):
        return {k: expand_strings(v, fn) for k, v in obj.items()}
    return obj


__all__ = [
    "JsonPatchError",
    "apply_json_patch",
    "apply_set_overrides",
    "expand_strings",
    "parse_pointer",
    "parse_set_override",
    "unescape_pointer_token",
]
