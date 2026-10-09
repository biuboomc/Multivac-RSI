"""Configured per-response generation allowance, including model reasoning.

Provider limits belong to the selected endpoint. Never silently reduce the
requested allowance based on a model name; preserve a provider rejection.
"""

from __future__ import annotations

import os
from typing import Mapping


DEFAULT_MAX_TOKENS = 128_000


def resolve_max_tokens(*, model: str | None = None,
                       env: Mapping[str, str] | None = None) -> int:
    """Resolve RSI_MAX_TOKENS and explicit per-harness overrides.

    ``model`` remains accepted for callers using the original signature, but
    does not change the configured allowance. This is a single-response cap,
    separate from the run's cumulative token budget and input context window.
    """
    src = os.environ if env is None else env
    raw = (src.get("DSH_MAX_TOKENS") or src.get("RSI_PI_MAX_TOKENS")
           or src.get("RSI_MAX_TOKENS") or "").strip()
    try:
        value = int(raw) if raw else DEFAULT_MAX_TOKENS
    except ValueError:
        return DEFAULT_MAX_TOKENS
    return value if value > 0 else DEFAULT_MAX_TOKENS
