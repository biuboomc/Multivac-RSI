"""Configured per-response generation allowance, including model reasoning.

Provider limits belong to the selected endpoint. Never silently reduce the
requested allowance based on a model name; preserve a provider rejection.
"""

from __future__ import annotations

import os
from typing import Mapping


DEFAULT_MAX_TOKENS = 128_000

#: The platform's own name for the allowance, which every engine reads.
PLATFORM_ALLOWANCE_ENV = "RSI_MAX_TOKENS"

#: The allowance name in each engine's own namespace, read only on a run of
#: that engine. Options for each engine live in its own namespace
#: (``DSH_*``, ``RSI_PI_*``, ``RSI_CODEX_*``, ...) and an engine reads only its
#: own -- except here, where ``DSH_MAX_TOKENS`` was read first for every
#: engine. A run that set it for a dsh session and then selected Codex,
#: OpenCode, Pi or claude-code had that engine's allowance changed by a knob
#: belonging to another; the same held for ``RSI_PI_MAX_TOKENS``, which is
#: Pi's. Neither appears in any shipped run config, so this closes the hole
#: rather than changing a configured run.
ENGINE_ALLOWANCE_ENV = {"dsh": "DSH_MAX_TOKENS", "pi": "RSI_PI_MAX_TOKENS"}

#: Where the selected engine's id is read from when a caller does not say.
#: ``runner.main`` takes ``--harness`` with this as its default, and the worker
#: images set it.
HARNESS_ENV = "RSI_HARNESS"


def selected_harness(env: Mapping[str, str], harness: str | None = None) -> str:
    """Which engine's namespace to read: the one named, else the one selected."""
    chosen = harness if harness is not None else env.get(HARNESS_ENV)
    return str(chosen or "").strip().lower()


def resolve_max_tokens(*, model: str | None = None,
                       env: Mapping[str, str] | None = None,
                       harness: str | None = None) -> int:
    """Resolve the allowance: this engine's own name, else ``RSI_MAX_TOKENS``.

    ``model`` remains accepted for callers using the original signature, but
    does not change the configured allowance. This is a single-response cap,
    separate from the run's cumulative token budget and input context window.

    ``harness`` names the engine whose namespace may be read. A caller that
    does not pass it leaves the choice to ``RSI_HARNESS``; with neither, no
    engine namespace is read at all and only ``RSI_MAX_TOKENS`` is, which is
    the reading that cannot carry one engine's knob into another's session.
    """
    src = os.environ if env is None else env
    own = ENGINE_ALLOWANCE_ENV.get(selected_harness(src, harness))
    raw = ((src.get(own) or "") if own else "") or src.get(PLATFORM_ALLOWANCE_ENV) or ""
    try:
        value = int(raw.strip()) if raw.strip() else DEFAULT_MAX_TOKENS
    except ValueError:
        return DEFAULT_MAX_TOKENS
    return value if value > 0 else DEFAULT_MAX_TOKENS
