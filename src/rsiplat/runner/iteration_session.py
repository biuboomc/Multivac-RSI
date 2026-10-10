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
    for path in (
        workdir / "mount_space" / ".rsi_iteration_status.json",
        workdir / ".rsi_iteration_status.json",
        workdir / "mount_space" / ".rsi" / "iteration_status.json",
        workdir / ".rsi" / "iteration_status.json",
    ):
        if not path.is_file():
            continue
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(value, dict):
            return value
    return {}


def _policy(workdir: Path) -> dict[str, str]:
    for path in (
        workdir / ".rsi" / "iteration_policy.json",
        workdir / "mount_space" / ".rsi" / "iteration_policy.json",
    ):
        if not path.is_file():
            continue
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(value, dict):
            return {str(k): str(v) for k, v in value.items() if isinstance(v, str)}
    return {}


def _render(template: str, *, completed: int, target: str, feedback_read: bool) -> str:
    try:
        return template.format(
            completed=completed,
            target=target,
            feedback_read=str(bool(feedback_read)).lower(),
        )
    except (KeyError, ValueError):
        # A malformed optional policy must not crash the worker loop. Keep the
        # literal text so the task author can see and correct it.
        return template


def _prompt(policy: dict[str, str], key: str, *, completed: int, target: str,
            feedback_read: bool) -> str:
    defaults = {
        "error": (
            "Resume the same Agent session after a turn error. Inspect the current "
            "workspace, existing artifacts, and projected feedback; retry without "
            "duplicating accepted submissions."
        ),
        "feedback_required": (
            "Continue the same RSI task. The latest candidate has not had projected "
            "feedback read. Read feedback through the configured interface before "
            "training or submitting another candidate."
        ),
        "continue": (
            "Continue the same RSI task. Inspect the current workspace and projected "
            "feedback, choose the next action, and submit a new candidate only when "
            "your own plan requires it. The stop policy is not yet satisfied "
            "({completed}/{target})."
        ),
    }
    return _render(policy.get(key, defaults[key]), completed=completed, target=target,
                   feedback_read=feedback_read)


def _agent_chose_stop(workdir: Path) -> bool:
    for path in (workdir / ".rsi" / "iteration_stop.json",
                 workdir / "mount_space" / ".rsi" / "iteration_stop.json"):
        if not path.is_file():
            continue
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(value, dict) and value.get("stop") is True:
            return True
    return False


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
    consecutive_errors = 0
    last_completed = 0
    max_turns = max(30, (stop.max_attempts or 0) * 10) if stop.mode == "attempts" else None
    policy = _policy(workdir)
    while True:
        if max_turns is not None and turn >= max_turns:
            return {"stop": "turn_cap", "turns": turn, "completed_attempts": int(_progress(workdir).get("completed_attempts") or 0)}
        result = harness.run_turn(current, session_id=session_id)
        turn += 1
        progress = _progress(workdir)
        completed = int(progress.get("completed_attempts") or 0)
        if getattr(result,"error_kind",None)=="provider_refusal":
            return {"stop":"provider_refusal","turns":turn,"completed_attempts":completed,
                    "error":getattr(result,"error",None)}
        feedback_read = progress.get("feedback_read") is True
        if completed > last_completed:
            consecutive_errors = 0
        last_completed = completed
        if stop.mode == "attempts" and completed >= int(stop.max_attempts or 0) and feedback_read:
            return {"stop": "attempts", "turns": turn, "completed_attempts": completed}
        if stop.mode == "wall_time" and time.monotonic() - started >= int(stop.wall_s or 0):
            return {"stop": "wall_time", "turns": turn, "completed_attempts": completed}
        if stop.mode == "agent_decides" and _agent_chose_stop(workdir):
            return {"stop": "agent", "turns": turn, "completed_attempts": completed}
        target = str(stop.max_attempts) if stop.mode == "attempts" else stop.mode
        if getattr(result, "status", None) != "ok":
            if getattr(result,"error_kind",None)=="provider_refusal":
                return {"stop":"provider_refusal","turns":turn,"completed_attempts":completed,
                        "error":getattr(result,"error",None)}
            consecutive_errors += 1
            if consecutive_errors >= 3:
                return {
                    "stop": "turn_error", "turns": turn, "completed_attempts": completed,
                    "error": getattr(result, "error", None),
                }
            current = _prompt(policy, "error", completed=completed, target=target,
                              feedback_read=feedback_read)
            continue
        consecutive_errors = 0
        if completed and not feedback_read:
            current = _prompt(policy, "feedback_required", completed=completed,
                              target=target, feedback_read=feedback_read)
        else:
            current = _prompt(policy, "continue", completed=completed, target=target,
                              feedback_read=feedback_read)
