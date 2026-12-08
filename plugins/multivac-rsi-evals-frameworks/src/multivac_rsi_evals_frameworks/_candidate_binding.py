"""Fail-closed endpoint and prompt-candidate binding for framework evaluation adapters.

Shared by evalscope, lighteval and opencompass so any benchmark a framework
ships can score either a dynamically submitted OpenAI-compatible endpoint
(``candidate_kind == "endpoint"``) or a submitted system-prompt policy file
(``candidate_kind == "code"``) without executing candidate code.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Mapping
from urllib.parse import urlsplit

MAX_CANDIDATE_BYTES = 65536


MAX_MODEL_NAME_LEN = 256


def validate_endpoint_url(value: object, *, error: type[Exception]) -> str:
    """Validate an http(s) endpoint URL with no whitespace, control chars, bad port, or credentials."""
    if not isinstance(value, str) or not value or any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in value):
        raise error("endpoint URL must be an http:// or https:// URL without whitespace or control characters")
    parsed = urlsplit(value)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc or not parsed.hostname:
        raise error("endpoint URL must use http:// or https:// with a non-empty host")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise error("endpoint URL must not contain embedded credentials")
    try:
        _ = parsed.port
    except ValueError as exc:
        raise error("endpoint URL has an invalid port") from exc
    return value


def validate_model_name(value: object, *, error: type[Exception]) -> str:
    """Validate an untrusted endpoint model identifier against CLI flag/path/CSV injection."""
    if not isinstance(value, str) or not value or value != value.strip():
        raise error("endpoint candidate model must be a non-empty string without leading/trailing whitespace")
    if len(value) > MAX_MODEL_NAME_LEN:
        raise error(f"endpoint candidate model exceeds maximum length of {MAX_MODEL_NAME_LEN}")
    if value[0] in ("-", "/", "\\"):
        raise error("endpoint candidate model cannot start with '-', '/', or '\\'")
    if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in value):
        raise error("endpoint candidate model cannot contain whitespace or control characters")
    if ".." in value or "\\" in value or "," in value or "=" in value:
        raise error("endpoint candidate model contains disallowed characters ('..', '\\', ',', or '=')")
    return value


def _read_regular_utf8(path: Path, *, label: str, error: type[Exception]) -> str:
    if path.is_symlink() or not path.is_file():
        raise error(f"{label} must be a regular non-symlink file")
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise error(f"cannot stat {label}: {path.name}") from exc
    if size > MAX_CANDIDATE_BYTES:
        raise error(f"{label} exceeds maximum size of {MAX_CANDIDATE_BYTES} bytes")
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise error(f"cannot read {label}: {path.name}") from exc
    if b"\x00" in raw:
        raise error(f"{label} contains NUL bytes")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise error(f"{label} must be valid UTF-8 text") from exc


def read_endpoint_candidate(candidate: object, *, error: type[Exception]) -> tuple[str, str]:
    """Read and validate ``(model, base_url)`` from an endpoint candidate JSON file."""
    path = Path(candidate) if isinstance(candidate, (str, os.PathLike)) else None
    if path is None or not path.exists():
        raise error("endpoint candidate JSON file is required")
    text = _read_regular_utf8(path, label="endpoint candidate", error=error)
    try:
        body = json.loads(text)
    except json.JSONDecodeError as exc:
        raise error("endpoint candidate must be valid JSON") from exc
    if not isinstance(body, Mapping):
        raise error("endpoint candidate must be a JSON object")
    if "endpoint" in body:
        nested = body["endpoint"]
        if not isinstance(nested, Mapping):
            raise error("endpoint candidate 'endpoint' field must be a JSON object")
        outer_clash = [k for k in ("model", "model_name", "base_url", "api_url", "api_base") if k in body]
        if outer_clash:
            raise error("endpoint candidate sets both 'endpoint' and top-level " + ", ".join(outer_clash))
        source = nested
    else:
        source = body

    model_vals = {
        k: source[k].strip()
        for k in ("model", "model_name")
        if k in source and isinstance(source[k], str) and source[k].strip()
    }
    if not model_vals or any(k in source and (not isinstance(source[k], str) or not source[k].strip())
                             for k in ("model", "model_name")):
        raise error("endpoint candidate must provide a non-empty string 'model'")
    if len(set(model_vals.values())) > 1:
        raise error("endpoint candidate has conflicting model names")
    model = validate_model_name(next(iter(model_vals.values())), error=error)

    url_vals = {
        k: source[k]
        for k in ("base_url", "api_url", "api_base")
        if k in source and isinstance(source[k], str) and source[k].strip()
    }
    if not url_vals or any(k in source and (not isinstance(source[k], str) or not source[k].strip())
                           for k in ("base_url", "api_url", "api_base")):
        raise error("endpoint candidate must provide a non-empty string 'base_url'")
    if len(set(url_vals.values())) > 1:
        raise error("endpoint candidate has conflicting endpoint URLs")
    base_url = validate_endpoint_url(next(iter(url_vals.values())), error=error)
    return model, base_url


def read_prompt_candidate(candidate: object, *, error: type[Exception]) -> str:
    """Read a non-empty system prompt from a frozen code/prompt candidate file or directory."""
    path = Path(candidate) if isinstance(candidate, (str, os.PathLike)) else None
    if path is None or not path.exists():
        raise error("prompt candidate is missing")
    if path.is_symlink():
        raise error("prompt candidate cannot be a symlink")
    if path.is_dir():
        for item in path.rglob("*"):
            if item.is_symlink() or not (item.is_dir() or item.is_file()):
                raise error("prompt candidate directory contains an unsafe file type")
        txt_file = path / "system_prompt.txt"
        json_file = path / "prompt.json"
        found = [p for p in (txt_file, json_file) if p.exists()]
        if len(found) != 1:
            raise error("prompt candidate directory must contain exactly one of system_prompt.txt or prompt.json")
        target = found[0]
    elif path.is_file():
        target = path
    else:
        raise error("prompt candidate must be a regular file or directory")

    text = _read_regular_utf8(target, label="prompt candidate", error=error)
    if target.suffix.lower() == ".json":
        try:
            body = json.loads(text)
        except json.JSONDecodeError as exc:
            raise error("JSON prompt candidate must be valid JSON") from exc
        if not isinstance(body, Mapping):
            raise error("JSON prompt candidate must be an object with 'system_prompt'")
        prompt = body.get("system_prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise error("JSON prompt candidate must provide a non-empty string 'system_prompt'")
        return prompt.strip()
    prompt = text.strip()
    if not prompt:
        raise error("prompt candidate cannot be empty")
    return prompt


__all__ = [
    "MAX_CANDIDATE_BYTES",
    "MAX_MODEL_NAME_LEN",
    "validate_endpoint_url",
    "validate_model_name",
    "read_endpoint_candidate",
    "read_prompt_candidate",
]
