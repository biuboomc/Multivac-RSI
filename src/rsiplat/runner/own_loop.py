"""Agent-authored continuation loop.

The Agent-owned product path sends one initial prompt and then follows only
the Agent's workspace intent. A turn continues when the harness writes
``.rsi/agent_next.json`` (``{"prompt": "..."}``) or sets
``message.meta["next_prompt"]``. Anything else stops. ``{"stop": true}``
stops even if a next prompt is also present. Legacy callers that omit a stop
policy retain the original return shape and safety behavior.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from rsiplat.iteration_stop import IterationStop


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
    stop: IterationStop | None = None,
) -> dict[str, Any]:
    """Run turns until the agent stops.

    With ``stop`` supplied, this is the product Agent-owned path: the Host
    sends the initial prompt once and never fabricates a continuation prompt.
    The Agent writes ``.rsi/agent_next.json`` after each turn; the Host only
    enforces the configured safety policy and reads aggregate progress.

    Without ``stop`` the legacy compatibility behavior and return shape are
    preserved for existing explicit callers.
    """

    def progress() -> dict[str, Any]:
        for candidate in (
            Path(workdir) / "mount_space" / ".rsi" / "iteration_status.json",
            Path(workdir) / ".rsi" / "iteration_status.json",
        ):
            if not candidate.is_file():
                continue
            try:
                value = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(value, dict):
                return value
        return {}

    started = time.monotonic()
    current = prompt
    turn = 0
    safety_cap = max_turns
    if safety_cap is None and stop is not None and stop.mode == "attempts":
        safety_cap = max(30, int(stop.max_attempts or 0) * 10)
    while True:
        if safety_cap is not None and turn >= safety_cap:
            report: dict[str, Any] = {"stop": "max_turns", "turns": turn}
            if stop is not None:
                report["completed_attempts"] = int(progress().get("completed_attempts") or 0)
            return report
        result = harness.run_turn(current, session_id=session_id)
        turn += 1

        if stop is not None:
            state = progress()
            completed = int(state.get("completed_attempts") or 0)
            feedback_read = state.get("feedback_read") is True
            if stop.mode == "attempts" and completed >= int(stop.max_attempts or 0) and feedback_read:
                return {"stop": "attempts", "turns": turn, "completed_attempts": completed}
            if stop.mode == "wall_time" and time.monotonic() - started >= float(stop.wall_s or 0):
                return {"stop": "wall_time", "turns": turn, "completed_attempts": completed}
            if getattr(result, "status", None) != "ok":
                return {
                    "stop": "turn_error",
                    "turns": turn,
                    "completed_attempts": completed,
                    "error": getattr(result, "error", None),
                }

        if getattr(result, "status", None) != "ok":
            return {
                "stop": "turn_error",
                "turns": turn,
                "error": getattr(result, "error", None),
            }
        nxt = next_prompt_from_turn(result, workdir)
        if nxt is None:
            report = {"stop": "agent", "turns": turn}
            if stop is not None:
                report["completed_attempts"] = int(progress().get("completed_attempts") or 0)
            return report
        current = nxt
