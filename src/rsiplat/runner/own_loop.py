"""DEPRECATED / non-product: in-container multi-turn own-loop helper.

Product default is free exploration inside a harness session (budget / lease /
HEVAL outer shell); Host does not stage InnerLoop or require ``--own-loop``.
This module remains for ``--own-loop`` CLI tests and explicit callers.

A turn continues only when the harness writes ``.rsi/agent_next.json``
(``{"prompt": "..."}``) or sets ``message.meta["next_prompt"]``. Anything else
stops. ``{"stop": true}`` stops even if a next prompt is also present.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None


def next_prompt_from_turn(result: Any, workdir: Path) -> str | None:
    """Return the agent's next prompt, or None to stop. Does not invent one."""
    path = Path(workdir) / ".rsi" / "agent_next.json"
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raw = None
        try:
            path.unlink()
        except OSError:
            pass
        if not isinstance(raw, dict) or raw.get("stop") is True:
            return None
        return _text(raw.get("prompt"))
    for msg in getattr(result, "messages", ()) or ():
        meta = getattr(msg, "meta", None) or {}
        if not isinstance(meta, dict):
            continue
        if meta.get("stop") is True:
            return None
        nxt = _text(meta.get("next_prompt"))
        if nxt is not None:
            return nxt
    return None


def run_owned_session(
    harness: Any,
    *,
    prompt: str,
    workdir: Path,
    session_id: str = "agent",
    max_turns: int | None = None,
) -> dict[str, Any]:
    """Run turns until the agent stops. ``max_turns`` is a container safety cap."""
    current = prompt
    turn = 0
    while True:
        if max_turns is not None and turn >= max_turns:
            return {"stop": "max_turns", "turns": turn}
        result = harness.run_turn(current, session_id=session_id)
        turn += 1
        if getattr(result, "status", None) != "ok":
            return {
                "stop": "turn_error",
                "turns": turn,
                "error": getattr(result, "error", None),
            }
        nxt = next_prompt_from_turn(result, workdir)
        if nxt is None:
            return {"stop": "agent", "turns": turn}
        current = nxt
