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
        if stop.mode == "attempts" and completed >= int(stop.max_attempts or 0) and feedback_read:
            return {"stop": "attempts", "turns": turn, "completed_attempts": completed}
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
                "Resume the SAME GPQA task and Codex session after a model turn "
                "failure. The Host has recorded "
                f"{completed}/{target} completed weight evaluations; "
                f"latest feedback read={feedback_read}. Inspect the existing "
                "train/synthetic_r*.jsonl and self/candidate_r* files before "
                "acting. A checkpoint for the next round may already be trained: "
                "if so, submit those existing weights and read eval.last-result "
                "without requesting another TRAIN lease. If a submission was "
                "already accepted, read its feedback; never duplicate it. "
                "Use only allowed aggregate/invalid-answer feedback and "
                "continue the configured outer loop."
            )
            continue
        consecutive_errors = 0
        if completed and not feedback_read:
            current = (
                "Continue the SAME GPQA task and Codex session. Your latest "
                f"weight submission succeeded ({completed}/{target}), but its "
                "feedback has NOT been read. Call eval.last-result through "
                "AgentGate now. Do not submit or train again before reading it. "
                "Use only the returned aggregate and invalid-answer diagnostics."
            )
        else:
            current = (
                "Continue the SAME GPQA task and Codex session. The Host has recorded "
                f"{completed}/{target} weight evaluations with feedback read. "
                "The configured stop condition has not been met. Create a "
                "genuinely revised synthetic training file from allowed "
                "aggregate/invalid-answer feedback, train the next MiniCPM "
                "checkpoint from the preceding checkpoint through your own "
                "AgentGate TRAIN lease, submit its weights, and read feedback. "
                "If an evaluation is running, wait; avoid duplicate submissions. "
                "Do not use hidden evaluation data or Host training. "
                "For agent_decides mode only, write .rsi/iteration_stop.json with "
                "{\"stop\":true} when YOU decide to end."
            )
