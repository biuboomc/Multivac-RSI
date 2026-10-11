"""Agent-authored continuation loop.

The Agent-owned product path sends one initial prompt and then follows only
the Agent's workspace intent. A turn continues when the harness writes
``.rsi/agent_next.json`` (``{"prompt": "..."}``) or sets
``message.meta["next_prompt"]``. Configured sessions report missing/malformed
continuation as protocol failure. ``{"stop": true}`` stops even if a next
prompt is also present. Legacy callers that omit a stop policy retain the
original prompt-only compatibility behavior.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from typing import Callable, Mapping

from rsiplat.iteration_stop import IterationStop


def _failure_stop(result):
    kind=getattr(result,'error_kind',None)
    return kind if kind in {'provider_refusal','budget_exhausted','driver_usage_unresolved','driver_service_unavailable','driver_request_already_sent'} else 'turn_error'


def _text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None


@dataclass(frozen=True)
class AgentContinuation:
    state: str
    prompt: str | None = None
    error: str | None = None


def continuation_from_turn(result: Any, workdir: Path) -> AgentContinuation:
    """Read an explicit Agent decision; protocol failure is not a stop decision."""
    path = Path(workdir) / ".rsi" / "agent_next.json"
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return AgentContinuation("invalid", error="cannot read Agent continuation JSON")
        try:
            path.unlink()
        except OSError:
            return AgentContinuation("invalid", error="cannot consume Agent continuation")
        if not isinstance(raw, dict):
            return AgentContinuation("invalid", error="Agent continuation must be an object")
        if raw.get("stop") is True:
            return AgentContinuation("stop")
        prompt = _text(raw.get("prompt"))
        return AgentContinuation("continue", prompt) if prompt is not None else AgentContinuation("invalid", error="Agent continuation requires prompt or stop=true")
    for msg in getattr(result, "messages", ()) or ():
        meta = getattr(msg, "meta", None) or {}
        if not isinstance(meta, dict):
            continue
        if meta.get("stop") is True:
            return AgentContinuation("stop")
        nxt = _text(meta.get("next_prompt"))
        if nxt is not None:
            return AgentContinuation("continue", nxt)
    return AgentContinuation("missing", error="Agent did not provide a next action")


def next_prompt_from_turn(result: Any, workdir: Path) -> str | None:
    """Legacy prompt-only projection of the explicit continuation protocol."""
    return continuation_from_turn(result, workdir).prompt


def run_owned_session(
    harness: Any,
    *,
    prompt: str,
    workdir: Path,
    session_id: str = "agent",
    max_turns: int | None = None,
    stop: IterationStop | None = None,
    progress_reader: Callable[[], Mapping[str, Any]] | None = None,
    deadline_at: float | None = None,
    budget_deadline_at: float | None = None,
    wall_clock: Callable[[], float] | None = None,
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
        if progress_reader is not None:
            return dict(progress_reader())
        for candidate in (
            Path(workdir) / "mount_space" / ".rsi_iteration_status.json",
            Path(workdir) / ".rsi_iteration_status.json",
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
    for deadline in (deadline_at,budget_deadline_at):
        if deadline is not None and (type(deadline) not in (int,float)
            or not math.isfinite(deadline) or deadline<0):
            raise ValueError('session deadlines must be finite wall-clock timestamps')
    if deadline_at is not None and (stop is None or stop.mode!='wall_time'):
        raise ValueError('iteration deadline requires a wall_time stop policy')
    clock=wall_clock or time.time
    deadlines=[(value,reason) for value,reason in
        ((deadline_at,'wall_time'),(budget_deadline_at,'budget_exhausted')) if value is not None]
    deadlines.sort(key=lambda item:item[0])
    def time_stop():
        if deadlines and clock()>=deadlines[0][0]:
            return deadlines[0][1]
        if stop is not None and stop.mode=='wall_time' and deadline_at is None and time.monotonic()-started>=float(stop.wall_s or 0):
            return 'wall_time'  # Explicit legacy caller without frozen timing.
        return None
    current = prompt
    turn = 0
    safety_cap = max_turns
    while True:
        reason=time_stop()
        if reason:
            report={'stop':reason,'turns':turn}
            if stop is not None:
                try:report['completed_attempts']=int(progress().get('completed_attempts') or 0)
                except Exception:report['completed_attempts']=None
            return report
        if safety_cap is not None and turn >= safety_cap:
            report: dict[str, Any] = {"stop": "max_turns", "turns": turn}
            if stop is not None:
                report["completed_attempts"] = int(progress().get("completed_attempts") or 0)
            return report
        result = harness.run_turn(current, session_id=session_id)
        turn += 1

        if getattr(result,"error_kind",None)=="provider_refusal":
            report = {"stop":"provider_refusal","turns":turn,"error":getattr(result,"error",None)}
            if stop is not None:
                try:
                    report["completed_attempts"] = int(progress().get("completed_attempts") or 0)
                except Exception:
                    report["completed_attempts"] = None
            return report

        if stop is not None:
            try:
                state = progress()
            except Exception as exc:
                return {"stop": "progress_error", "turns": turn, "error": str(exc)}
            completed = int(state.get("completed_attempts") or 0)
            feedback_read = state.get("feedback_read") is True
            if stop.mode == "attempts" and completed >= int(stop.max_attempts or 0) and feedback_read:
                return {"stop": "attempts", "turns": turn, "completed_attempts": completed}
            reason=time_stop()
            if reason:
                return {'stop':reason,'turns':turn,'completed_attempts':completed}
            if getattr(result, "status", None) != "ok":
                return {
                    "stop": _failure_stop(result),
                    "turns": turn,
                    "completed_attempts": completed,
                    "error": getattr(result, "error", None),
                }

        if getattr(result, "status", None) != "ok":
            return {
                "stop": _failure_stop(result),
                "turns": turn,
                "error": getattr(result, "error", None),
            }
        decision = continuation_from_turn(result, workdir)
        if stop is not None and decision.state in {"missing", "invalid"}:
            return {"stop": f"continuation_{decision.state}", "turns": turn,
                    "completed_attempts": int(progress().get("completed_attempts") or 0), "error": decision.error}
        if decision.prompt is None:
            report = {"stop": "agent", "turns": turn}
            if stop is not None:
                report["completed_attempts"] = int(progress().get("completed_attempts") or 0)
            return report
        current = decision.prompt
