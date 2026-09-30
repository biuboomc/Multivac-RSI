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
    inventory_path = workdir / ".rsi" / "inventory.json"
    try:
        inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        inventory = {}
    if not isinstance(inventory, dict):
        inventory = {}
    kind = str(inventory.get("submission_kind") or "weights")
    label = "weight" if kind == "weights" else "source-patch" if kind == "code" else "candidate"
    require_final = inventory.get("require_final_selection") is True
    revision = str(inventory.get("revision_instructions") or
                   "Revise the task's allowed improvement target using the configured feedback, "
                   "submit the revised candidate through AgentGate, and read its feedback.")
    turn = 0
    current = prompt
    consecutive_errors = 0
    last_completed = 0
    max_turns = max(30, (stop.max_attempts or 0) * 10) if stop.mode == "attempts" else None
    while True:
        if max_turns is not None and turn >= max_turns:
            return {"stop": "turn_cap", "turns": turn, "completed_attempts": int(_progress(workdir).get("completed_attempts") or 0)}
        result = harness.run_turn(current, session_id=session_id)
        turn += 1
        progress = _progress(workdir)
        completed = int(progress.get("completed_attempts") or 0)
        feedback_read = progress.get("feedback_read") is True
        if completed > last_completed:
            consecutive_errors = 0
        last_completed = completed
        if progress.get("selected") is True and completed >= stop.min_attempts and feedback_read:
            return {"stop": "selected", "turns": turn, "completed_attempts": completed}
        if stop.mode == "attempts" and completed >= int(stop.max_attempts or 0) and feedback_read:
            if not require_final:
                return {"stop": "attempts", "turns": turn, "completed_attempts": completed}
            current = "The evaluation budget is exhausted and feedback has been read. Call rsiplat eval request-final to select the completed candidate for Host replay. Do not train or submit another candidate."
            continue
        if stop.mode == "wall_time" and time.monotonic() - started >= int(stop.wall_s or 0):
            return {"stop": "wall_time", "turns": turn, "completed_attempts": completed}
        if stop.mode == "agent_decides" and _agent_chose_stop(workdir):
            return {"stop": "agent", "turns": turn, "completed_attempts": completed}
        target = str(stop.max_attempts) if stop.mode == "attempts" else stop.mode
        if getattr(result, "status", None) != "ok":
            consecutive_errors += 1
            if consecutive_errors >= 3:
                return {
                    "stop": "turn_error", "turns": turn, "completed_attempts": completed,
                    "error": getattr(result, "error", None),
                }
            current = (
                "Resume the SAME RSI task and harness session after a model turn "
                "failure. The Host has recorded "
                f"{completed}/{target} completed {label} evaluations; "
                f"latest feedback read={feedback_read}. Inspect existing artifacts before acting. "
                + ("A checkpoint for the next round may already be trained: submit it without duplicate training. " if kind == "weights" else "A source patch may already be ready: use the existing patch without repeating completed work. ") +
                "If a submission was "
                "already accepted, read its feedback; never duplicate it. "
                "Use only allowed aggregate/invalid-answer feedback and "
                "continue the configured outer loop."
            )
            continue
        consecutive_errors = 0
        if completed and not feedback_read:
            current = (
                "Continue the SAME RSI task and harness session. Your latest "
                f"{label} submission succeeded ({completed}/{target}), but its "
                "feedback has NOT been read. Call eval.last-result through "
                "AgentGate now. Do not submit or train again before reading it. "
                "Use only the returned aggregate and invalid-answer diagnostics."
            )
        else:
            current = (
                "Continue the SAME RSI task and harness session. The Host has recorded "
                f"{completed}/{target} {label} evaluations with feedback read. "
                "The configured stop condition has not been met. " + revision + " "
                "If an evaluation is running, wait; avoid duplicate submissions. "
                "Use only the task-declared compute workflow and permitted evaluation data. "
                "For agent_decides mode only, write .rsi/iteration_stop.json with "
                "{\"stop\":true} when YOU decide to end."
            )
