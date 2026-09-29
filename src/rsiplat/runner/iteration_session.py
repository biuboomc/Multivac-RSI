"""Worker-resident continuation of a task-configured Agent feedback loop.

This scheduler only asks the same harness session to continue. The Agent
chooses and writes training data, requests GPU leases, trains, and evaluates.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from rsiplat.iteration_stop import IterationStop


def _progress(workdir: Path) -> dict[str, Any]:
    path = workdir / "mount_space" / ".rsi" / "iteration_status.json"
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _agent_chose_stop(workdir: Path) -> bool:
    path = workdir / ".rsi" / "iteration_stop.json"
    if not path.is_file():
        return False
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(value, dict) and value.get("stop") is True


def run_iteration_session(
    harness: Any,
    *,
    prompt: str,
    workdir: Path,
    session_id: str,
    stop: IterationStop,
) -> dict[str, Any]:
    """Continue Codex turns in one worker until the configured policy fires."""
    started = time.monotonic()
    turn = 0
    current = prompt
    max_turns = max(20, (stop.max_attempts or 0) * 5) if stop.mode == "attempts" else None
    while True:
        if max_turns is not None and turn >= max_turns:
            return {"stop": "turn_cap", "turns": turn, "completed_attempts": int(_progress(workdir).get("completed_attempts") or 0)}
        result = harness.run_turn(current, session_id=session_id)
        turn += 1
        progress = _progress(workdir)
        completed = int(progress.get("completed_attempts") or 0)
        if getattr(result, "status", None) != "ok":
            return {
                "stop": "turn_error", "turns": turn, "completed_attempts": completed,
                "error": getattr(result, "error", None),
            }
        if stop.mode == "attempts" and completed >= int(stop.max_attempts or 0):
            return {"stop": "attempts", "turns": turn, "completed_attempts": completed}
        if stop.mode == "wall_time" and time.monotonic() - started >= int(stop.wall_s or 0):
            return {"stop": "wall_time", "turns": turn, "completed_attempts": completed}
        if stop.mode == "agent_decides" and _agent_chose_stop(workdir):
            return {"stop": "agent", "turns": turn, "completed_attempts": completed}
        target = str(stop.max_attempts) if stop.mode == "attempts" else stop.mode
        current = (
            "Continue the SAME GPQA task and Codex session. The Host has recorded "
            f"{completed}/{target} completed weight evaluations with feedback. "
            "The configured stop condition has not been met. If an evaluation "
            "is still running, wait for its result; avoid duplicate submissions. "
            "Read eval.last-result, then create a genuinely revised synthetic "
            "training file from allowed aggregate/invalid-answer feedback, "
            "train the next MiniCPM checkpoint from the preceding checkpoint "
            "through your own AgentGate TRAIN lease, submit its weights, and "
            "read feedback. Do not use hidden evaluation data or Host training. "
            "For agent_decides mode only, write .rsi/iteration_stop.json with "
            "{\"stop\":true} when YOU decide to end."
        )
