"""Agent-authored continuation loop.

The Agent-owned product path sends one initial prompt and then follows only
the Agent's workspace intent. A turn continues when the harness writes
``.rsi/agent_next.json`` (``{"prompt": "..."}``) or sets
``message.meta["next_prompt"]``. Configured sessions report missing/malformed
continuation as protocol failure. ``{"stop": true}`` stops even if a next
prompt is also present. Every session requires an explicit stop policy.
"""

from __future__ import annotations

import functools
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from typing import Callable, Mapping, Sequence

from multivac_rsi.iteration_stop import IterationStop

# Infrastructure status only: it re-delivers no research content and does not
# choose the Agent's next action. It is sent when a provider ended a turn with
# a refusal-coded finish (for example an OpenAI-compatible gateway reporting
# ``content_filter``) so the same native session can continue.
PROVIDER_REFUSAL_NOTICE = (
    "[platform notice] The previous model request ended with a provider refusal "
    "finish ({error}) before your turn completed. No platform state was changed. "
    "Continue from where you left off."
)

PROVIDER_REFUSAL_FRESH_SESSION_NOTICE = (
    "[platform notice] The previous model turn ended with a provider refusal and the "
    "platform rotated to a fresh model session so the run can continue. No platform "
    "state or workspace files were lost. Inspect the current workspace and platform "
    "status via the CLI tools and continue from where you left off."
)

# Infrastructure status only: one upstream model request failed (gateway or
# connection fault) and the platform proxy did not resend it.
DRIVER_RETRY_NOTICE = (
    "[platform notice] One model request in your previous turn failed in the "
    "model provider (a transient infrastructure fault). Work you already did "
    "in that turn stands. Continue from where you left off."
)

# Protocol status only, like the refusal notice: it names the missing
# decision and the file format, never the content of the next step.
CONTINUATION_NOTICE = (
    "[platform notice] Your previous turn ended without a usable continuation "
    "decision ({error}). No platform state was changed. Write "
    ".rsi/agent_next.json with {{\"prompt\": \"<your next step>\"}} to continue, "
    "or {{\"stop\": true}} to finish the session."
)


# Protocol status only: an upper layer activation ends with a decision.
# A ``score`` stop policy ends research at the target or a cap, not at the
# Agent's word; an earlier stop is answered with this notice.
# Protocol status only: the session has made no progress under its idle bound
# (``multivac_rsi.idle_boundary``) and no layer above can be woken for it.
IDLE_NOTICE = (
    "[platform notice] You have submitted nothing for {turns} turns and {seconds} s with nothing of yours "
    "running (idle report {report} of {allowed}). Waiting is not an end state: after {allowed} such reports "
    "with no new submission this session ends as 'plateau' and your best-scored candidate is measured. Submit "
    "an improving candidate, or select your final one."
)
# The same, under an ``escalate`` bound (the default): the run never ends from
# idleness, and with no layer above the platform's message is the answer.
IDLE_CONTINUE_NOTICE = (
    "[platform notice] You have submitted nothing for {seconds} s with nothing of yours running (idle report "
    "{report}). This run does not end because you stopped trying. Make a new attempt now, with a different "
    "approach from the ones you have measured: submit a new candidate before you query status or finish again."
)
SCORE_STOP_NOTICE = (
    "[platform notice] The stop policy in .rsi/inventory.json (iteration_stop, mode score) "
    "keeps research going until {target}{caps}. "
    "That has not happened yet, so the session continues: write .rsi/agent_next.json with "
    "{{\"prompt\": \"<your next step>\"}} and keep improving the candidate."
)

# The operator closed this run's research (``run_control.finish``). The Agent is
# asked for the one thing only it can do -- choose which of its own measured
# attempts is the result -- and told that submitting is over, so it does not
# spend its grace discovering that by being refused.
FINISH_NOTICE = (
    "[platform notice] The operator has closed this run's research: no further candidate will "
    "be accepted, and the evaluation already in flight, if any, still counts. Choose the final "
    "candidate now from your own completed attempts -- read eval.last_result and the attempt "
    "scores, then call eval.request_final with the attempt_id you choose. If you do not choose, "
    "the Host hands over the best scored attempt for you, which reports your work without your "
    "judgement of it."
)

LAYER_DECISION_NOTICE = (
    "[platform notice] Your activation is still open. End it with "
    "`multivac-rsi layer commit -m \"<what you changed and why>\"` or "
    "`multivac-rsi layer pass -m \"<why no change>\"`."
)

LAYER_FRESH_SESSION_RECOVERY_NOTICE = (
    "[platform notice] The previous layer worker session was replaced, so this worker "
    "is resuming in a fresh native conversation. Your `/workspace` files and host-side "
    "layer history remain intact."
)


def layer_fresh_session_recovery_notice(recovery: Mapping[str, Any] | None = None) -> str:
    """Pure infrastructure-status notice when an upper layer resumes in a fresh conversation."""
    info = recovery if isinstance(recovery, Mapping) else {}
    raw_completed = info.get("completed_activations")
    try:
        completed = max(0, int(raw_completed)) if raw_completed is not None else 0
    except (TypeError, ValueError):
        completed = 0
    handled_round = info.get("handled_round")
    if completed > 0:
        round_clause = f" (last handled round: {handled_round})" if handled_round is not None else ""
        return (
            f"{LAYER_FRESH_SESSION_RECOVERY_NOTICE} "
            f"This layer already has {completed} prior completed activation(s){round_clause}. "
            "Do not assume you are starting at round 0 or overwrite prior artifacts without checking first: "
            "inspect `layer/history.json`, `multivac-rsi layer describe`, and `multivac-rsi layer read` "
            "to review prior rounds, versions, and decisions before acting."
        )
    return (
        f"{LAYER_FRESH_SESSION_RECOVERY_NOTICE} "
        "The initial activation was interrupted before completion, and any retained files in "
        "`/workspace` remain on disk. Inspect `/workspace` and `layer/history.json` before acting."
    )


def layer_decision_notice(turns_left) -> str:
    """The still-open notice, saying how many turns are left when the Host knows.

    A layer that is never told its budget cannot spend it: a001 of
    v02acc-ai4ai-double-20261111a answered forty turns and was closed as "no
    decision within 40 turns" without ever having seen the number 40.
    """
    try:
        left = int(turns_left)
    except (TypeError, ValueError):
        return LAYER_DECISION_NOTICE
    if left <= 0:
        return LAYER_DECISION_NOTICE
    return LAYER_DECISION_NOTICE[:-1] + (
        f" You have {left} turn{'s' if left != 1 else ''} left in it; when they run out the platform "
        "closes the activation as no decision.")


def _failure_stop(result):
    kind=getattr(result,'error_kind',None)
    return kind if kind in {'provider_refusal','budget_exhausted','driver_usage_unresolved','driver_service_unavailable',
        'driver_request_already_sent','driver_upstream_failed','turn_inactive',
        # Absent from this set, a missing engine binary ended the single-run
        # loop as the generic 'turn_error' while the layered loop called the
        # same cause 'driver_unavailable'. One cause, two names, neither its own.
        'harness_not_installed'} else 'turn_error'


def _text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None


MAX_TOKENS_FINISH_REASONS = frozenset({"max-tokens", "max_tokens", "length"})
MAX_TOKENS_NUDGE_MIN_REMAINING_S = 60.0
MAX_TOKENS_NUDGE_PROMPT = (
    "Previous response hit max_tokens before emitting a final answer; "
    "emit your concise final answer directly without extended reasoning."
)


def _is_empty_max_tokens_turn(result: Any) -> tuple[bool, str | None]:
    """Engine-agnostic check over generic assistant Message.meta."""
    messages = getattr(result, "messages", ()) or ()
    for msg in messages:
        meta = getattr(msg, "meta", None)
        if isinstance(meta, Mapping) and (
            meta.get("stop") is True or _text(meta.get("next_prompt")) is not None
        ):
            return False, None
    assistant_meta = None
    for msg in reversed(list(messages)):
        if getattr(msg, "role", None) == "assistant":
            meta = getattr(msg, "meta", None)
            if isinstance(meta, Mapping):
                assistant_meta = meta
            break
    if assistant_meta is None:
        return False, None
    finish = str(assistant_meta.get("finish_reason") or "").strip().lower()
    if (
        finish in MAX_TOKENS_FINISH_REASONS
        and assistant_meta.get("empty_final_response") is True
        and not bool(assistant_meta.get("max_tokens_nudges_exhausted"))
    ):
        return True, finish
    return False, None


WAIT_HANDLE_KINDS = frozenset({"eval", "train", "infer", "lease"})
WAKE_ON_MODES = frozenset({"any", "all"})
PENDING_JOB_POLICIES = frozenset({"async", "wait"})
MAX_WAIT_HANDLES = 32
MAX_WAIT_HANDLE_ID_LEN = 256
DEFAULT_WAIT_RESUME_PROMPT = (
    "The awaited background job(s) updated. Inspect the status notice above and continue."
)
_EVAL_TERMINAL_STATES = frozenset({"completed", "failed", "cancelled", "canceled", "error"})
_JOB_TERMINAL_STATES = frozenset({"completed", "failed", "cancelled", "canceled", "unresolved", "abandoned", "error"})
_LEASE_READY_OR_TERMINAL_STATES = frozenset({
    "ready", "running", "collecting", "released", "rejected", "timeout", "failed", "killed",
    "completed", "cancelled", "canceled", "expired", "error",
})
_PERMANENT_PROBE_CODES = frozenset({"policy", "invalid", "not_configured", "not_found"})
_PERMANENT_PROBE_TYPES = frozenset({"TaskActionError", "EvalBrokerError", "LeaseRejected", "KeyError", "ValueError"})


@dataclass(frozen=True)
class AgentContinuation:
    state: str
    prompt: str | None = None
    error: str | None = None
    wait_for: tuple[str, ...] = ()
    wake_on: str = "any"
    wait_timeout_s: float | None = None


def _split_handle(spec: str) -> tuple[str, str]:
    kind, _, identifier = spec.partition(":")
    return kind, identifier


def _parse_wait_spec(raw: Mapping[str, Any]) -> tuple[tuple[str, ...], str, float | None, str | None]:
    """Validate optional zero-token wait fields in ``.rsi/agent_next.json``."""
    raw_handles = raw.get("wait_for")
    if raw_handles is None:
        if "wake_on" in raw or "wait_timeout_s" in raw:
            return (), "any", None, "wake_on and wait_timeout_s require wait_for"
        return (), "any", None, None
    if not isinstance(raw_handles, list) or not raw_handles:
        return (), "any", None, "wait_for must be a non-empty list of '<kind>:<id>' handles"
    if len(raw_handles) > MAX_WAIT_HANDLES:
        return (), "any", None, f"wait_for may list at most {MAX_WAIT_HANDLES} handles"
    handles: list[str] = []
    seen: set[str] = set()
    for item in raw_handles:
        if not isinstance(item, str):
            return (), "any", None, "wait_for entries must be strings of form '<kind>:<id>'"
        spec = item.strip()
        kind, sep, identifier = spec.partition(":")
        if (
            not sep
            or kind not in WAIT_HANDLE_KINDS
            or not identifier
            or len(identifier) > MAX_WAIT_HANDLE_ID_LEN
            or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in identifier)
        ):
            return (), "any", None, (
                f"invalid wait_for handle {item!r}; expected '<kind>:<id>' with kind in "
                "eval, train, infer, lease"
            )
        normalized = f"{kind}:{identifier}"
        if normalized not in seen:
            seen.add(normalized)
            handles.append(normalized)
    raw_wake = raw.get("wake_on", "any")
    if not isinstance(raw_wake, str) or raw_wake.strip().lower() not in WAKE_ON_MODES:
        return (), "any", None, "wake_on must be 'any' or 'all'"
    wake_on = raw_wake.strip().lower()
    raw_timeout = raw.get("wait_timeout_s")
    wait_timeout_s: float | None = None
    if raw_timeout is not None:
        if isinstance(raw_timeout, bool) or not isinstance(raw_timeout, (int, float)):
            return (), "any", None, "wait_timeout_s must be a positive finite number of seconds"
        wait_timeout_s = float(raw_timeout)
        if not math.isfinite(wait_timeout_s) or wait_timeout_s <= 0:
            return (), "any", None, "wait_timeout_s must be a positive finite number of seconds"
    return tuple(handles), wake_on, wait_timeout_s, None


def _handle_ready(kind: str, response: Mapping[str, Any] | None) -> tuple[bool, str, dict[str, Any]]:
    """Return ``(ready, status_label, summary_dict)`` for one Gate status probe."""
    if not isinstance(response, Mapping):
        return False, "probe_unavailable", {}
    if not response.get("ok"):
        err = response.get("error") if isinstance(response.get("error"), Mapping) else {}
        code = str(err.get("code") or "").strip().lower()
        typ = str(err.get("type") or "").strip()
        msg = str(err.get("message") or err.get("error") or typ or code or "error").strip()
        if code in _PERMANENT_PROBE_CODES or typ in _PERMANENT_PROBE_TYPES:
            return True, "error", {"error": msg[:240], **({"code": code} if code else {})}
        return False, "probe_retry", {"error": msg[:120]}
    res = response.get("result")
    if not isinstance(res, Mapping):
        return False, "unknown", {}
    if kind == "eval":
        if res.get("submission_absent") is True:
            return True, "absent", {"submission_absent": True}
        status = str(res.get("status") or "").strip().lower() or "unknown"
        ready = res.get("terminal") is True or status in _EVAL_TERMINAL_STATES
        info: dict[str, Any] = {"status": status}
        if res.get("score") is not None:
            info["score"] = res.get("score")
        if res.get("failure"):
            info["failure"] = res.get("failure")
        return ready, status, info
    if kind in {"train", "infer"}:
        if res.get("abandoned") is True:
            return True, "abandoned", {"state": "abandoned", "abandoned": True}
        state = str(res.get("state") or res.get("status") or "").strip().lower() or "unknown"
        ready = state in _JOB_TERMINAL_STATES
        info = {"state": state}
        if isinstance(res.get("failure"), Mapping) and res["failure"].get("code"):
            info["failure_code"] = str(res["failure"]["code"])
        return ready, state, info
    if kind == "lease":
        state = str(res.get("state") or "").strip().lower() or "unknown"
        ready = state in _LEASE_READY_OR_TERMINAL_STATES
        return ready, state, {"state": state}
    return False, "unknown", {}


def _format_handle_wait_notice(
    *,
    woke: str,
    waited_s: float,
    wake_on: str,
    states: Mapping[str, Mapping[str, Any]],
    mode: str = "explicit",
) -> str:
    """Concise platform status notice injected when a zero-token wait wakes."""
    header = (
        f"[platform notice] Pending background work updated ({woke}, waited {round(waited_s)}s):"
        if mode == "auto_pending"
        else f"[platform notice] Zero-token wait woke ({woke}, waited {round(waited_s)}s, wake_on={wake_on}):"
    )
    lines = [header]
    for handle, info in states.items():
        label = str(info.get("label") or info.get("status") or info.get("state") or "unknown")
        extras: list[str] = []
        if info.get("score") is not None:
            extras.append(f"score={info['score']}")
        if info.get("failure_code"):
            extras.append(f"failure={info['failure_code']}")
        elif info.get("error"):
            extras.append(f"error={info['error']}")
        suffix = f" ({', '.join(extras)})" if extras else ""
        lines.append(f"- {handle}: {label}{suffix}")
    return "\n".join(lines)


def _record_handle_wait(
    workdir: Path,
    session_id: str,
    turn: int,
    *,
    handles: Sequence[str],
    wake_on: str,
    waited_s: float,
    woke: str,
    states: Mapping[str, Any],
    mode: str = "explicit",
) -> None:
    """Append one ``handle_wait`` audit record; failure never alters control flow."""
    try:
        trace = Path(workdir) / ".rsi" / "harness_trajectory.jsonl"
        trace.parent.mkdir(exist_ok=True)
        with trace.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({
                "event": "handle_wait",
                "mode": mode,
                "session_id": session_id,
                "turn": turn,
                "handles": list(handles),
                "wake_on": wake_on,
                "waited_s": round(waited_s),
                "woke": woke,
                "states": {k: (v.get("label") if isinstance(v, Mapping) else str(v)) for k, v in states.items()},
            }) + "\n")
    except OSError:
        pass


def _extract_pending_snapshot(state: Mapping[str, Any]) -> tuple[dict[str, str], int, int, int]:
    """Extract ``(pending_eval_statuses, active_jobs, finished_jobs, completed_attempts)``."""
    pending: dict[str, str] = {}
    raw_evals = state.get("evaluations")
    if isinstance(raw_evals, list):
        for item in raw_evals:
            if not isinstance(item, Mapping):
                continue
            aid = item.get("attempt_id")
            if not isinstance(aid, str) or not aid:
                continue
            status = str(item.get("status") or "").strip().lower() or "unknown"
            is_terminal = item.get("terminal") is True or status in _EVAL_TERMINAL_STATES
            if not is_terminal:
                pending[aid] = status
    jobs = state.get("agent_jobs") if isinstance(state.get("agent_jobs"), Mapping) else {}
    active_jobs = int(jobs.get("active") or 0)
    finished_jobs = int(jobs.get("finished") or 0)
    completed = int(state.get("completed_attempts") or 0)
    return pending, active_jobs, finished_jobs, completed


def _background_completion_notice(
    prev_pending: Mapping[str, str] | None,
    prev_active_jobs: int | None,
    prev_finished_jobs: int | None,
    prev_completed: int | None,
    state: Mapping[str, Any],
    *,
    skip_handles: frozenset[str] = frozenset(),
) -> str | None:
    """Detect async background evaluations/jobs that finished while the Agent developed in parallel."""
    if prev_pending is None or prev_active_jobs is None or prev_finished_jobs is None or prev_completed is None:
        return None
    cur_evals: dict[str, Mapping[str, Any]] = {}
    raw_evals = state.get("evaluations")
    if isinstance(raw_evals, list):
        for item in raw_evals:
            if isinstance(item, Mapping) and isinstance(item.get("attempt_id"), str) and item["attempt_id"]:
                cur_evals[item["attempt_id"]] = item
    completed_evals: list[str] = []
    cur_completed = int(state.get("completed_attempts") or 0)
    for aid in sorted(prev_pending):
        if f"eval:{aid}" in skip_handles:
            continue
        item = cur_evals.get(aid)
        if item is not None:
            status = str(item.get("status") or "").strip().lower() or "unknown"
            if item.get("terminal") is True or status in _EVAL_TERMINAL_STATES:
                score = item.get("score")
                detail = f"{status}, score={score}" if score is not None else status
                completed_evals.append(f"{aid} ({detail})")
        elif cur_completed > prev_completed:
            completed_evals.append(f"{aid} (completed)")
    jobs = state.get("agent_jobs") if isinstance(state.get("agent_jobs"), Mapping) else {}
    cur_finished_jobs = int(jobs.get("finished") or 0)
    jobs_delta = cur_finished_jobs - prev_finished_jobs if prev_active_jobs > 0 and cur_finished_jobs > prev_finished_jobs else 0
    if not completed_evals and jobs_delta <= 0:
        return None
    parts: list[str] = []
    if completed_evals:
        parts.append("evaluations finished: " + ", ".join(completed_evals))
    if jobs_delta > 0:
        parts.append(f"background train/infer jobs finished: +{jobs_delta} (total finished={cur_finished_jobs})")
    return (
        "[platform notice] Background work completed during your turn — "
        + "; ".join(parts)
        + ". Inspect results before deciding your next step."
    )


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
        wait_for, wake_on, wait_timeout_s, wait_error = _parse_wait_spec(raw)
        if wait_error is not None:
            return AgentContinuation("invalid", error=wait_error)
        prompt = _text(raw.get("prompt"))
        if wait_for:
            return AgentContinuation(
                "continue",
                prompt if prompt is not None else DEFAULT_WAIT_RESUME_PROMPT,
                wait_for=wait_for,
                wake_on=wake_on,
                wait_timeout_s=wait_timeout_s,
            )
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


@dataclass(frozen=True)
class EmptyTurnBackoff:
    """How long the session waits after a turn that changed nothing.

    tasr26-layer3-formal-20261128b's base Agent stopped submitting and then took
    at least 1432 turns over 9.7 h, one every ~20 s, each reading the same
    status. A turn whose progress reply is the same as the one before it gets a
    wait before the next prompt: ``first_s``, doubling, at most ``cap_s``. The
    wait reads progress every ``poll_s`` and ends as soon as anything the Agent
    would want to read has happened (:func:`progress_fingerprint`), so a
    finished evaluation is never more than ``poll_s`` late.

    Only a turn shorter than ``short_turn_s`` is waited after: the formal run's
    idle turns took ~20 s, while a turn that writes code or prepares data before
    a first submit takes minutes and changes no status count either.
    """

    first_s: float = 30.0
    cap_s: float = 600.0
    poll_s: float = 15.0
    short_turn_s: float = 120.0


def empty_turn_backoff_for(stop: IterationStop) -> EmptyTurnBackoff | None:
    """The runner's back-off for ``stop``: on for every policy but the Agent's own.

    Under ``agent_decides`` the Agent may simply stop, so a wait would only
    delay an ending it chose not to take; every other policy keeps the session
    open and is where empty turns pile up.
    """
    return None if stop.mode == "agent_decides" else EmptyTurnBackoff()


def progress_fingerprint(state: Mapping[str, Any]) -> tuple:
    """What, in one progress reply, the Agent would want to see change.

    Counts and identities only: an evaluation's own status record is left out
    because it carries fields that move while nothing has happened, and
    ``feedback_read`` because reading a result is the Agent's act, not news.
    ``agent_jobs`` is the gate's count of the Agent's own training and
    inference jobs (``AgentGateHandler._agent_jobs``).
    """
    submissions = state.get("submissions") if isinstance(state.get("submissions"), Mapping) else {}
    jobs = state.get("agent_jobs") if isinstance(state.get("agent_jobs"), Mapping) else {}
    pending = state.get("evaluations") if isinstance(state.get("evaluations"), list) else []
    return (state.get("completed_attempts"),
            tuple(sorted((str(key), submissions[key]) for key in submissions)),
            tuple(sorted(str(item.get("attempt_id")) for item in pending if isinstance(item, Mapping))),
            jobs.get("active"), jobs.get("finished"), bool(state.get("finish_requested")),
            state.get("selected_attempt_id"), state.get("target_attempt_id"))


def _record_wait(workdir: Path, session_id: str, turn: int, planned_s: float, waited_s: float, woke: str,
                 turn_s: float | None = None) -> None:
    """Append one ``empty_turn_wait`` record; failure to record never alters control flow."""
    try:
        trace = Path(workdir) / ".rsi" / "harness_trajectory.jsonl"
        trace.parent.mkdir(exist_ok=True)
        with trace.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"event": "empty_turn_wait", "session_id": session_id, "turn": turn,
                                     "planned_s": round(planned_s), "waited_s": round(waited_s),
                                     "woke": woke, "turn_s": None if turn_s is None else round(turn_s)})
                         + "\n")
    except OSError:
        pass


def _classify_session_latch_refusal(result: Any) -> Any:
    """Classify failed turns carrying permanent session-latch refusal text for any harness."""
    if getattr(result, "status", None) == "ok" or getattr(result, "error_kind", None) is not None:
        return result
    from dataclasses import is_dataclass, replace
    from multivac_rsi.runner.driver_errors import is_session_latch_refusal_text

    msg_texts = tuple(getattr(m, "content", "") for m in (getattr(result, "messages", None) or ()))
    if not is_session_latch_refusal_text(getattr(result, "error", None), *msg_texts):
        return result
    if is_dataclass(result):
        return replace(result, error_kind="provider_refusal")
    try:
        result.error_kind = "provider_refusal"
    except Exception:
        pass
    return result


def _rotate_session_on_refusal(harness: Any, session_id: str | None) -> tuple[bool, int | None]:
    """Rotate to a fresh engine session for any harness supporting refusal rotation or fresh sessions."""
    rotator = getattr(harness, "reset_session_for_refusal", None)
    if callable(rotator):
        epoch = rotator(session_id)
        if epoch is not None:
            return True, epoch
    inner = getattr(harness, "harness", harness)
    prep = getattr(harness, "prepare_fresh_session", None)
    if callable(prep) and callable(getattr(inner, "prepare_fresh_session", None)):
        prep(session_id)
        return True, None
    return False, None


def _retry_on_provider_refusal(
    *,
    harness: Any,
    workdir: Path,
    session_id: str,
    turn: int,
    retry_count: int,
    error: Any,
    fresh_parts: Sequence[str],
) -> str:
    """Rotate the session when supported, record the retry, and return the next prompt."""
    rotated, new_epoch = _rotate_session_on_refusal(harness, session_id)
    extra: dict[str, Any] = {}
    if rotated:
        extra["session_rotated"] = True
        if new_epoch is not None:
            extra["session_epoch"] = new_epoch
    _record_retry(
        workdir,
        "provider_refusal_retry",
        session_id,
        turn,
        retry_count,
        error,
        **extra,
    )
    if rotated:
        return "\n\n".join([*(part for part in fresh_parts if part), PROVIDER_REFUSAL_FRESH_SESSION_NOTICE])
    return PROVIDER_REFUSAL_NOTICE.format(error=error or "unknown")


def _record_retry(workdir: Path, event: str, session_id: str, turn: int, retry: int, error: Any,
                  **extra: Any) -> None:
    """Append an observational record; failure to record never alters control flow."""
    try:
        trace = Path(workdir) / ".rsi" / "harness_trajectory.jsonl"
        trace.parent.mkdir(exist_ok=True)
        payload: dict[str, Any] = {
            "event": event,
            "session_id": session_id,
            "turn": turn,
            "retry": retry,
            "error": str(error)[:500],
        }
        for key, value in extra.items():
            if value is not None:
                payload[key] = value
        with trace.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(payload) + "\n")
    except OSError:
        pass


class _CountedTurns:
    """A harness whose completed turns are counted, for a session that ends between them."""

    def __init__(self, harness):
        self._harness = harness
        self.turns = 0

    def __getattr__(self, name):
        return getattr(self._harness, name)

    def run_turn(self, *args, **kwargs):
        result = self._harness.run_turn(*args, **kwargs)
        self.turns += 1
        return result


def _ends_at_session_deadline(run):
    """A session that reaches its deadline inside a runner wait on the gate ends ``session_time``.

    The waits raise :class:`~multivac_rsi.runner.gate_wait.SessionDeadline`
    (``runner.gate_wait``); it is a BaseException so no ``except Exception``
    in the loop turns it into a retry, and this is where it lands. The report
    says where the session was (``ended_in``); the caller reads the attempt
    count after the session.
    """
    @functools.wraps(run)
    def ended(*args, **kwargs):
        from multivac_rsi.runner.gate_wait import SessionDeadline
        if args:
            counted = _CountedTurns(args[0])
            args = (counted, *args[1:])
        else:
            counted = _CountedTurns(kwargs["harness"])
            kwargs["harness"] = counted
        try:
            return run(*args, **kwargs)
        except SessionDeadline as error:
            return {"stop": "session_time", "turns": counted.turns, "ended_in": "runner_gate_wait",
                    "deadline": str(error)}
    return ended


@_ends_at_session_deadline
def run_owned_session(
    harness: Any,
    *,
    prompt: str,
    workdir: Path,
    session_id: str = "agent",
    max_turns: int | None = None,
    stop: IterationStop,
    progress_reader: Callable[[], Mapping[str, Any]] | None = None,
    deadline_at: float | None = None,
    budget_deadline_at: float | None = None,
    session_deadline_at: float | None = None,
    wall_clock: Callable[[], float] | None = None,
    provider_refusal_retries: int = 0,
    continuation_retries: int = 0,
    max_tokens_nudges: int = 2,
    score_stop_retries: int | None = None,
    driver_retries: int = 0,
    driver_backoff_s: float = 5,
    driver_backoff_cap_s: float = 60,
    sleep: Callable[[float], None] = time.sleep,
    layer_hold: Callable[..., str | Mapping[str, Any] | None] | None = None,
    after_turn: Callable[[int], None] | None = None,
    empty_turn_backoff: EmptyTurnBackoff | None = None,
    finish_poll_s: float | None = 15.0,
    handle_probe: Callable[[str, str], Mapping[str, Any]] | None = None,
    handle_poll_s: float = 15.0,
    pending_job_policy: str = "async",
    max_inflight_jobs: int | None = None,
    memory_core_reader: Callable[[], str] | None = None,
    _finish_stopper=None,
) -> dict[str, Any]:
    """Follow Agent-authored continuation under the configured stop policy.

    ``empty_turn_backoff`` (the runner passes :func:`empty_turn_backoff_for`)
    makes the session wait after a turn whose progress reply did not change; see
    :class:`EmptyTurnBackoff`. ``None`` continues at once, as before.

    ``layer_hold`` (a base task run in a layer stack) is called before each
    continued turn; it returns once the layers above released a finished
    round, with their notice for the next prompt, if any.

    ``provider_refusal_retries`` bounds how many refusal-coded provider finishes
    the session tolerates; each one continues the same session with
    ``PROVIDER_REFUSAL_NOTICE``. ``continuation_retries`` likewise bounds
    turns that end without a valid ``agent_next.json``; each one continues
    with ``CONTINUATION_NOTICE``. ``driver_retries`` bounds turns ended by
    a transient upstream model failure reported by the platform proxy; each
    waits briefly and continues with ``DRIVER_RETRY_NOTICE``. Zero keeps the
    strict stop. Each bound applies to consecutive retries: a turn that ends
    with a valid continuation resets all three, so a long session is not
    stopped by isolated faults that it already recovered from.
    ``score_stop_retries`` (default ``continuation_retries``) bounds the
    consecutive early stops a ``score`` policy answers with ``SCORE_STOP_NOTICE``,
    except under a policy with no target and no cap, where the Agent's asking
    ends nothing: it is answered every time and left to the idle bound.
    It bounds the mirror image of that too: the turns an Agent is asked to
    choose a final candidate after an operator closed the research
    (``FINISH_NOTICE``, from ``finish_requested`` in the progress reply).
    Running out of those, or past the grace in ``finish_deadline_at``, ends the
    session with ``stop: operator_finish`` -- which selects nothing, so
    finalization hands over the gate's best scored attempt for it.

    ``after_turn`` is called with the turn number once each turn has returned,
    for work that belongs beside the session rather than in it -- today the
    snapshot of the native trace the Host pulls as the session goes. It is
    called inside the loop deliberately, because the loop is the only place
    that knows a turn has ended; what it must not do is fail a turn, so the
    caller swallows its own errors and this loop does not guard it.
    """
    if type(max_tokens_nudges) is not int or max_tokens_nudges < 0:
        raise ValueError("max_tokens_nudges must be a non-negative integer")
    if not isinstance(stop, IterationStop):
        raise TypeError('Agent session requires an explicit IterationStop')
    if type(provider_refusal_retries) is not int or provider_refusal_retries < 0:
        raise ValueError('provider refusal retries must be a non-negative integer')
    if type(continuation_retries) is not int or continuation_retries < 0:
        raise ValueError('continuation retries must be a non-negative integer')
    if score_stop_retries is None:
        score_stop_retries = continuation_retries
    if type(score_stop_retries) is not int or score_stop_retries < 0:
        raise ValueError('score stop retries must be a non-negative integer')
    if type(driver_retries) is not int or driver_retries < 0:
        raise ValueError('driver retries must be a non-negative integer')
    if isinstance(handle_poll_s, bool) or not isinstance(handle_poll_s, (int, float)) or not math.isfinite(handle_poll_s) or handle_poll_s <= 0:
        raise ValueError("handle_poll_s must be a positive finite number of seconds")
    if pending_job_policy not in PENDING_JOB_POLICIES:
        raise ValueError("pending_job_policy must be 'async' or 'wait'")
    if max_inflight_jobs is not None and (type(max_inflight_jobs) is not int or max_inflight_jobs < 1):
        raise ValueError("max_inflight_jobs must be a positive integer or None")

    def progress() -> dict[str, Any]:
        if progress_reader is not None:
            return dict(progress_reader())
        for candidate in (
            Path(workdir) / "mount_space" / ".rsi_iteration_status.json",
            Path(workdir) / ".rsi_iteration_status.json",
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
    for deadline in (deadline_at,budget_deadline_at,session_deadline_at):
        if deadline is not None and (type(deadline) not in (int,float)
            or not math.isfinite(deadline) or deadline<0):
            raise ValueError('session deadlines must be finite wall-clock timestamps')
    if deadline_at is not None and stop.wall_s is None:
        raise ValueError('iteration deadline requires a stop policy with wall_s')
    clock=wall_clock or time.time
    deadlines=[(value,reason) for value,reason in
        ((deadline_at,'wall_time'),(budget_deadline_at,'budget_exhausted'),
         (session_deadline_at,'session_time')) if value is not None]
    deadlines.sort(key=lambda item:item[0])
    def time_stop(finish_at=None):
        """Which clock, if any, has ended this session.

        ``finish_at`` is the grace an operator's finish request gives the Agent
        to select (``eval_broker.finish_deadline_at``). It arrives mid-session
        in the progress reply rather than at the start, so it is passed in
        rather than sorted into ``deadlines`` -- and it is asked *after* them,
        so a grace that is still running cannot hide a session wall that has
        already passed.
        """
        if deadlines and clock()>=deadlines[0][0]:
            return deadlines[0][1]
        if finish_at is not None and clock() >= float(finish_at):
            return 'operator_finish'
        if stop.wall_s is not None and deadline_at is None and time.monotonic()-started>=float(stop.wall_s):
            return 'wall_time'
        return None
    def min_remaining_s(finish_at):
        caps = [at - clock() for at, _ in deadlines]
        if finish_at is not None:
            caps.append(float(finish_at) - clock())
        if stop.wall_s is not None and deadline_at is None:
            caps.append(float(stop.wall_s) - (clock() - started))
        return min(caps) if caps else None
    def _with_memory_core(base_prompt: str) -> str:
        if memory_core_reader is None:
            return base_prompt
        try:
            core = str(memory_core_reader() or "").strip()
        except Exception:
            core = ""
        return f"{base_prompt}\n\n{core}" if core else base_prompt

    current = _with_memory_core(prompt)
    turn = 0
    safety_cap = max_turns
    consecutive_refusals = 0
    refusals_retried = 0
    max_total_refusals = provider_refusal_retries * 4 if provider_refusal_retries > 0 else 0
    continuations_retried = 0
    driver_retried = 0
    max_tokens_nudged = 0
    early_stops = 0
    finish_notices = 0
    #: The grace an operator's finish request gives the Agent, once a progress
    #: read has seen one. Kept across turns so the top of the loop asks the
    #: same clocks the end of a turn does.
    finish_at = None
    #: The progress reply a turn is compared with, and the wait the next empty
    #: turn gets (``None``: the first rung). See :class:`EmptyTurnBackoff`.
    baseline = None
    empty_wait = None
    prev_pending_evals: dict[str, str] | None = None
    prev_active_jobs: int | None = None
    prev_finished_jobs: int | None = None
    prev_completed: int | None = None
    #: A score stop with no target and no cap: only the operator, the wall or the
    #: platform ends it, never the Agent's asking (see the stop branch below).
    open_ended = (stop.mode == "score" and stop.threshold is None
                  and stop.max_attempts is None and stop.wall_s is None)
    #: With no layer above to wake, the session counts its own idle turns
    #: (``multivac_rsi.idle_boundary``); in a stack the base run's link does.
    own_idle = None
    bound = stop.idle_bound() if layer_hold is None else None
    if bound is not None:
        from multivac_rsi.idle_boundary import IdleTracker
        own_idle = IdleTracker(bound, Path(workdir) / ".rsi" / "idle_state.json", clock=clock)
    try:
        import inspect
        hold_takes_reason = layer_hold is not None and "stated" in inspect.signature(layer_hold).parameters
    except (TypeError, ValueError):
        hold_takes_reason = False
    while True:
        reason=time_stop(finish_at)
        if reason:
            report={'stop':reason,'turns':turn}
            try:report['completed_attempts']=int(progress().get('completed_attempts') or 0)
            except Exception:report['completed_attempts']=None
            return report
        if safety_cap is not None and turn >= safety_cap:
            report: dict[str, Any] = {"stop": "max_turns", "turns": turn}
            report["completed_attempts"] = int(progress().get("completed_attempts") or 0)
            return report
        from multivac_rsi.runner.turn_deadline import FinishGraceWatch, TurnDeadline
        turn_started = clock()
        finish_watch = (
            FinishGraceWatch(
                progress,
                finish_at=finish_at,
                clock=clock,
                poll_s=finish_poll_s,
                stopper=_finish_stopper,
            )
            if progress_reader is not None and finish_poll_s is not None and finish_poll_s > 0
            else None
        )
        interrupted_by_finish = False
        result = None
        if finish_watch is not None:
            try:
                with finish_watch:
                    result = harness.run_turn(current, session_id=session_id)
            except TurnDeadline:
                if not finish_watch.fired:
                    raise
                interrupted_by_finish = True
            if finish_watch.deadline_at is not None:
                finish_at = (
                    finish_watch.deadline_at
                    if finish_at is None
                    else min(finish_at, finish_watch.deadline_at)
                )
            if finish_watch.fired:
                interrupted_by_finish = True
        else:
            result = harness.run_turn(current, session_id=session_id)
        turn_s = clock() - turn_started
        turn += 1
        if after_turn is not None:
            after_turn(turn)
        if interrupted_by_finish:
            try:
                completed_now = int(progress().get("completed_attempts") or 0)
            except Exception:
                completed_now = None
            return {
                "stop": "operator_finish",
                "turns": turn,
                "completed_attempts": completed_now,
                "turn_error": getattr(result, "error", None) or "turn interrupted at operator finish grace deadline",
            }

        result = _classify_session_latch_refusal(result)
        if getattr(result, "error_kind", None) == "provider_refusal":
            if consecutive_refusals < provider_refusal_retries and refusals_retried < max_total_refusals:
                consecutive_refusals += 1
                refusals_retried += 1
                current = _retry_on_provider_refusal(
                    harness=harness,
                    workdir=workdir,
                    session_id=session_id,
                    turn=turn,
                    retry_count=refusals_retried,
                    error=getattr(result, "error", None),
                    fresh_parts=(_with_memory_core(prompt),),
                )
                continue
            report = {"stop": "provider_refusal", "turns": turn, "error": getattr(result, "error", None)}
            if refusals_retried:
                report["provider_refusal_retries"] = refusals_retried
            try:
                report["completed_attempts"] = int(progress().get("completed_attempts") or 0)
            except Exception:
                report["completed_attempts"] = None
            return report

        if getattr(result,"error_kind",None)=="driver_upstream_failed" and driver_retried < driver_retries:
            driver_retried += 1
            _record_retry(workdir, "driver_retry", session_id, turn, driver_retried, getattr(result, "error", None))
            sleep(min(driver_backoff_cap_s, driver_backoff_s * driver_retried))
            current = DRIVER_RETRY_NOTICE
            continue

        if getattr(result, "status", None) == "ok":
            consecutive_refusals = 0

        try:
            state = progress()
        except Exception as exc:
            return {"stop": "progress_error", "turns": turn, "error": str(exc)}
        completed = int(state.get("completed_attempts") or 0)
        feedback_read = state.get("feedback_read") is True
        # An operator's finish request, as the Host reports it. Read on every
        # turn and never unset: a request does not un-happen, and the grace it
        # carries is this session's last clock.
        finish_requested = bool(state.get("finish_requested")) or finish_at is not None
        if isinstance(state.get("finish_deadline_at"), (int, float)) and not isinstance(
                state.get("finish_deadline_at"), bool):
            finish_at = float(state["finish_deadline_at"])
        # The platform ended research: one reference failed the same way at
        # the broker's cap (``eval_broker.REFERENCE_FAILED_STOP``). Before the
        # turn's own status, because a failing turn is not why this ends.
        stopped = state.get("research_stopped")
        if isinstance(stopped, Mapping) and stopped.get("stop") == "reference_failed_repeatedly":
            return {"stop": "reference_failed_repeatedly", "turns": turn, "completed_attempts": completed,
                    "infrastructure_failure": {"stage": "evaluation", "kind": stopped.get("failure"),
                                               "reference_id": stopped.get("reference_id"),
                                               "failures": stopped.get("failures")}}
        if getattr(result, "status", None) != "ok":
            # A turn the deadline ended (turn_deadline) is the deadline's stop.
            reason = time_stop(finish_at)
            if reason:
                return {"stop": reason, "turns": turn, "completed_attempts": completed,
                        "turn_error": getattr(result, "error", None)}
            return {
                "stop": _failure_stop(result),
                "turns": turn,
                "completed_attempts": completed,
                "error": getattr(result, "error", None),
            }
        reason=time_stop(finish_at)
        if reason:
            return {'stop':reason,'turns':turn,'completed_attempts':completed}
        # The turn that selects a candidate is allowed to finish, and then
        # research is over: the selection is irreversible, the final protocol is
        # the Host's, and the broker refuses everything else. A session that
        # went on taking turns here spent ten hours polling eval.status.
        if state.get("selected_attempt_id"):
            return {"stop": "selected", "turns": turn, "completed_attempts": completed}
        # Research closed by the operator and nothing selected yet: the Agent is
        # asked for its own choice, once per turn, instead of being left to
        # discover that submitting is refused. Asked before the continuation
        # decision is read, because what that decision says to do next no
        # longer matters.
        #
        # The real bound here is the grace in the request (``finish_at``
        # above): wall-clock time is what an operator gave the Agent, and
        # choosing takes a turn or two of reading scores. The count is the
        # second bound, for a session whose turns are instant, and it is
        # ``score_stop_retries`` rather than ``continuation_retries`` because it
        # answers the same question that one does -- how many times in a row the
        # Agent may be told what to do about ending -- and a score-stop run has
        # already had to raise it (the shipped fragments set 100). Exhausting it
        # ends the session, and finalization hands over the gate's best scored
        # attempt under ``operator_finish``.
        if finish_requested and not state.get("selected_attempt_id"):
            if finish_notices < score_stop_retries:
                finish_notices += 1
                _record_retry(workdir, "operator_finish_notice", session_id, turn, finish_notices, None)
                current = FINISH_NOTICE
                continue
            return {"stop": "operator_finish", "turns": turn, "completed_attempts": completed,
                    "finish_notices": finish_notices}
        reviewing = (
            layer_hold is not None
            and not finish_requested
            and not state.get("selected_attempt_id")
            and isinstance(state.get("layer_above"), Mapping)
            and state["layer_above"].get("state") == "reviewing"
        )
        if reviewing:
            decision = continuation_from_turn(result, workdir)
            stated = decision.prompt if decision.state == "continue" and decision.prompt else None
            notice = layer_hold(stated=stated) if hold_takes_reason else layer_hold()
            if isinstance(notice, Mapping) and notice.get("stop"):
                spent = notice.get("idle") if isinstance(notice.get("idle"), Mapping) else {}
                _record_retry(workdir, "idle_plateau", session_id, turn, int(spent.get("reports") or 0), None)
                return {"stop": str(notice["stop"]), "turns": turn, "completed_attempts": completed,
                        "idle": notice.get("idle")}
            reason = time_stop(finish_at)
            if reason:
                return {"stop": reason, "turns": turn, "completed_attempts": completed}
            continuations_retried = driver_retried = 0
            empty_wait = None
            base_next = (
                decision.prompt
                if decision.state == "continue" and decision.prompt
                else CONTINUATION_NOTICE.format(error=decision.error)
                if decision.state in {"missing", "invalid"}
                else "Continue research and submit a new candidate or select your final one."
            )
            if isinstance(notice, Mapping) and notice.get("reset_session"):
                prep = getattr(harness, "prepare_fresh_session", None)
                if callable(prep):
                    prep(session_id)
                _record_retry(workdir, "layer_session_reset", session_id, turn, 1, None)
                notice_text = str(notice.get("notice") or "")
                current = prompt + ("\n\n" + notice_text if notice_text else "")
            elif isinstance(notice, str) and notice:
                current = notice + "\n\n[your own continuation]\n" + base_next
            elif decision.state == "continue" and decision.prompt:
                current = decision.prompt
            else:
                current = (
                    "[platform notice] The layer above finished reviewing your run. "
                    "Read the current evaluation status and continue by writing .rsi/agent_next.json "
                    "with {\"prompt\": \"<your next step>\"}."
                )
            prev_pending_evals, prev_active_jobs, prev_finished_jobs, prev_completed = _extract_pending_snapshot(state)
            continue
        empty_max_tokens, max_tokens_finish = _is_empty_max_tokens_turn(result)
        if (
            empty_max_tokens
            and max_tokens_nudged < max_tokens_nudges
            and not (Path(workdir) / ".rsi" / "agent_next.json").is_file()
        ):
            left = min_remaining_s(finish_at)
            if left is None or left >= MAX_TOKENS_NUDGE_MIN_REMAINING_S:
                max_tokens_nudged += 1
                _record_retry(workdir, "max_tokens_nudge", session_id, turn, max_tokens_nudged, max_tokens_finish)
                current = MAX_TOKENS_NUDGE_PROMPT
                continue
        decision = continuation_from_turn(result, workdir)
        if decision.state in {"missing", "invalid"}:
            if continuations_retried < continuation_retries:
                continuations_retried += 1
                _record_retry(workdir, "continuation_retry", session_id, turn, continuations_retried, decision.error)
                current = CONTINUATION_NOTICE.format(error=decision.error)
                continue
            report = {"stop": f"continuation_{decision.state}", "turns": turn,
                      "completed_attempts": completed, "error": decision.error}
            if continuations_retried:
                report["continuation_retries"] = continuations_retried
            return report
        next_prompt = decision.prompt
        if decision.prompt is None:
            # Under a score stop the Agent may not end research before the target or a cap;
            # score_stop_retries bounds how often in a row it is told so.
            reached = state.get("target_attempt_id") and completed >= stop.min_attempts
            capped = stop.max_attempts is not None and completed >= stop.max_attempts
            if open_ended or (not stop.allow_agent_select and not (capped or (stop.mode == "score" and reached))):
                # No target and no cap (or agent selection disabled): nothing the
                # Agent can reach ends this research, so asking to stop is not
                # counted toward an ending. The turn goes on like any other: its
                # wait, the idle bound and the layers above all see it, and an
                # Agent that keeps asking is an idle one, escalated there (the
                # user's rule: at a plateau someone makes it continue or change
                # approach). Bounded, a base Agent asking 101 times in a row
                # ended its run as selection_missing and the whole stack with it.
                early_stops += 1
                _record_retry(workdir, "score_stop_continue", session_id, turn, early_stops, None)
                if stop.mode == "score":
                    caps = "".join(text for value, text in (
                        (stop.max_attempts, f", or {stop.max_attempts} evaluations complete"),
                        (stop.wall_s, f", or {stop.wall_s} s of research pass")) if value is not None)
                    next_prompt = SCORE_STOP_NOTICE.format(target=stop.target_text(), caps="" if open_ended else caps)
                else:
                    next_prompt = (
                        f"[platform notice] The stop policy in .rsi/inventory.json (iteration_stop, mode {stop.mode}) "
                        "does not allow ending by Agent stop/selection; the session continues: write "
                        ".rsi/agent_next.json with {\"prompt\": \"<your next step>\"} and keep improving the candidate."
                    )
            elif stop.mode == "score" and not (reached or capped) and early_stops < score_stop_retries:
                early_stops += 1
                _record_retry(workdir, "score_stop_continue", session_id, turn, early_stops, None)
                caps = "".join(text for value, text in (
                    (stop.max_attempts, f", or {stop.max_attempts} evaluations complete"),
                    (stop.wall_s, f", or {stop.wall_s} s of research pass")) if value is not None)
                current = SCORE_STOP_NOTICE.format(target=stop.target_text(), caps=caps)
                continue
            elif stop.min_attempts > 0 and completed < stop.min_attempts and not capped and early_stops < score_stop_retries:
                early_stops += 1
                _record_retry(workdir, "min_attempts_stop_continue", session_id, turn, early_stops, None)
                current = (
                    f"[platform notice] The stop policy in .rsi/inventory.json (iteration_stop, mode {stop.mode}) "
                    f"requires at least {stop.min_attempts} completed evaluations before stopping or selecting "
                    f"(currently {completed}/{stop.min_attempts}). Continue researching: write "
                    '.rsi/agent_next.json with {"prompt": "<your next step>"} and keep improving the candidate.'
                )
                continue
            elif completed > 0 and not state.get("selected_attempt_id"):
                return {"stop": "selection_missing", "turns": turn, "completed_attempts": completed}
            else:
                report = {"stop": "agent", "turns": turn}
                report["completed_attempts"] = completed
                return report
        continuations_retried = driver_retried = 0
        if decision.prompt is not None:
            early_stops = 0
        current = next_prompt
        async_notice = _background_completion_notice(
            prev_pending_evals,
            prev_active_jobs,
            prev_finished_jobs,
            prev_completed,
            state,
            skip_handles=frozenset(decision.wait_for),
        )
        parked_wait = False
        if decision.wait_for:
            if handle_probe is None:
                current = (
                    "[platform notice] Zero-token wait was requested for "
                    + ", ".join(decision.wait_for)
                    + ", but no Gate handle probe is configured in this runner; continuing immediately."
                    + "\n\n[your own continuation]\n"
                    + current
                )
            else:
                waited_s = 0.0
                handle_states: dict[str, dict[str, Any]] = {}
                ready_flags: dict[str, bool] = {}

                def _probe_all() -> None:
                    for spec in decision.wait_for:
                        if ready_flags.get(spec):
                            continue
                        kind, ident = _split_handle(spec)
                        resp = handle_probe(kind, ident)
                        is_ready, label, info = _handle_ready(kind, resp)
                        ready_flags[spec] = is_ready
                        handle_states[spec] = {"label": label, **info}

                def _wait_satisfied() -> bool:
                    if decision.wake_on == "all":
                        return all(ready_flags.get(spec, False) for spec in decision.wait_for)
                    return any(ready_flags.get(spec, False) for spec in decision.wait_for)

                _probe_all()
                woke = "handles_ready" if _wait_satisfied() else "elapsed"
                while not _wait_satisfied():
                    if time_stop(finish_at):
                        woke = "deadline"
                        break
                    if decision.wait_timeout_s is not None and waited_s >= decision.wait_timeout_s:
                        woke = "timeout"
                        break
                    step = float(handle_poll_s)
                    if decision.wait_timeout_s is not None:
                        step = min(step, max(0.0, decision.wait_timeout_s - waited_s))
                    left = min_remaining_s(finish_at)
                    if left is not None:
                        if left <= 0:
                            woke = "deadline"
                            break
                        step = min(step, left)
                    if step <= 0:
                        woke = "timeout" if decision.wait_timeout_s is not None else "deadline"
                        break
                    sleep(step)
                    waited_s += step
                    if after_turn is not None:
                        after_turn(turn)
                    if time_stop(finish_at):
                        woke = "deadline"
                        break
                    try:
                        latest = progress()
                    except Exception:
                        latest = None
                    if isinstance(latest, Mapping):
                        state = latest
                        completed = int(state.get("completed_attempts") or 0)
                        if isinstance(state.get("finish_deadline_at"), (int, float)) and not isinstance(
                                state.get("finish_deadline_at"), bool):
                            finish_at = float(state["finish_deadline_at"])
                        if bool(state.get("finish_requested")) or finish_at is not None:
                            finish_requested = True
                            woke = "finish_requested"
                            break
                        stopped_now = state.get("research_stopped")
                        if isinstance(stopped_now, Mapping) and stopped_now.get("stop") == "reference_failed_repeatedly":
                            woke = "research_stopped"
                            break
                        if (
                            layer_hold is not None
                            and isinstance(state.get("layer_above"), Mapping)
                            and state["layer_above"].get("state") == "reviewing"
                        ):
                            woke = "layer_review"
                            break
                    _probe_all()
                    if _wait_satisfied():
                        woke = "handles_ready"
                        break
                # Only genuine non-timeout waits suppress empty-turn backoff / idle accounting.
                # Short wait_timeout_s timeouts with zero progress must never bypass anti-spin guards.
                parked_wait = waited_s > 0.0 and woke != "timeout"
                _record_handle_wait(
                    workdir,
                    session_id,
                    turn,
                    handles=decision.wait_for,
                    wake_on=decision.wake_on,
                    waited_s=waited_s,
                    woke=woke,
                    states=handle_states,
                    mode="explicit",
                )
                if woke == "deadline":
                    reason = time_stop(finish_at)
                    if reason:
                        return {"stop": reason, "turns": turn, "completed_attempts": completed}
                if woke == "research_stopped":
                    stopped_now = state.get("research_stopped")
                    if isinstance(stopped_now, Mapping) and stopped_now.get("stop") == "reference_failed_repeatedly":
                        return {
                            "stop": "reference_failed_repeatedly",
                            "turns": turn,
                            "completed_attempts": completed,
                            "infrastructure_failure": {
                                "stage": "evaluation",
                                "kind": stopped_now.get("failure"),
                                "reference_id": stopped_now.get("reference_id"),
                                "failures": stopped_now.get("failures"),
                            },
                        }
                try:
                    refreshed = progress()
                    if isinstance(refreshed, Mapping):
                        state = refreshed
                        completed = int(state.get("completed_attempts") or 0)
                except Exception:
                    pass
                if state.get("selected_attempt_id"):
                    return {"stop": "selected", "turns": turn, "completed_attempts": completed}
                if woke == "finish_requested" and not state.get("selected_attempt_id"):
                    if finish_notices < score_stop_retries:
                        finish_notices += 1
                        _record_retry(workdir, "operator_finish_notice", session_id, turn, finish_notices, None)
                        prev_pending_evals, prev_active_jobs, prev_finished_jobs, prev_completed = _extract_pending_snapshot(state)
                        current = FINISH_NOTICE
                        continue
                    return {"stop": "operator_finish", "turns": turn, "completed_attempts": completed,
                            "finish_notices": finish_notices}
                wait_notice = _format_handle_wait_notice(
                    woke=woke,
                    waited_s=waited_s,
                    wake_on=decision.wake_on,
                    states=handle_states,
                    mode="explicit",
                )
                notice_block = wait_notice if not async_notice else wait_notice + "\n\n" + async_notice
                current = notice_block + "\n\n[your own continuation]\n" + current
                if parked_wait:
                    empty_wait = None
                    baseline = progress_fingerprint(state)
        elif pending_job_policy == "wait" or max_inflight_jobs is not None:
            pending_now, active_jobs_now, finished_jobs_now, completed_now = _extract_pending_snapshot(state)
            inflight_now = len(pending_now) + active_jobs_now
            inflight_cap = int(max_inflight_jobs) if max_inflight_jobs is not None else 1
            if inflight_now >= inflight_cap and (pending_now or active_jobs_now > 0):
                waited_s = 0.0
                tracked_handles = tuple(
                    [f"eval:{aid}" for aid in sorted(pending_now)]
                    + ([f"jobs:active={active_jobs_now}"] if active_jobs_now > 0 else [])
                )
                woke = "progress"
                while True:
                    if time_stop(finish_at):
                        woke = "deadline"
                        break
                    left = min_remaining_s(finish_at)
                    step = float(handle_poll_s)
                    if left is not None:
                        if left <= 0:
                            woke = "deadline"
                            break
                        step = min(step, left)
                    sleep(step)
                    waited_s += step
                    if after_turn is not None:
                        after_turn(turn)
                    if time_stop(finish_at):
                        woke = "deadline"
                        break
                    try:
                        latest = progress()
                    except Exception:
                        continue
                    if not isinstance(latest, Mapping):
                        continue
                    state = latest
                    completed = int(state.get("completed_attempts") or 0)
                    if isinstance(state.get("finish_deadline_at"), (int, float)) and not isinstance(
                            state.get("finish_deadline_at"), bool):
                        finish_at = float(state["finish_deadline_at"])
                    if bool(state.get("finish_requested")) or finish_at is not None:
                        finish_requested = True
                        woke = "finish_requested"
                        break
                    stopped_now = state.get("research_stopped")
                    if isinstance(stopped_now, Mapping) and stopped_now.get("stop") == "reference_failed_repeatedly":
                        woke = "research_stopped"
                        break
                    if (
                        layer_hold is not None
                        and isinstance(state.get("layer_above"), Mapping)
                        and state["layer_above"].get("state") == "reviewing"
                    ):
                        woke = "layer_review"
                        break
                    cur_pending, cur_active, cur_finished, cur_completed = _extract_pending_snapshot(state)
                    eval_changed = any(aid not in cur_pending for aid in pending_now) or cur_completed > completed_now
                    jobs_changed = active_jobs_now > 0 and (cur_finished > finished_jobs_now or cur_active < active_jobs_now)
                    if eval_changed or jobs_changed:
                        woke = "handles_ready"
                        break
                parked_wait = waited_s > 0.0
                cur_eval_map = {
                    item["attempt_id"]: item
                    for item in (state.get("evaluations") or [])
                    if isinstance(item, Mapping) and isinstance(item.get("attempt_id"), str)
                }
                summary_states: dict[str, dict[str, Any]] = {}
                for aid in sorted(pending_now):
                    item = cur_eval_map.get(aid)
                    if item is not None:
                        summary_states[f"eval:{aid}"] = {
                            "label": str(item.get("status") or "unknown"),
                            **({"score": item["score"]} if item.get("score") is not None else {}),
                        }
                    else:
                        summary_states[f"eval:{aid}"] = {"label": "completed"}
                if active_jobs_now > 0:
                    cur_jobs = state.get("agent_jobs") if isinstance(state.get("agent_jobs"), Mapping) else {}
                    summary_states["agent_jobs"] = {
                        "label": f"active={int(cur_jobs.get('active') or 0)}, finished={int(cur_jobs.get('finished') or 0)}",
                    }
                _record_handle_wait(
                    workdir,
                    session_id,
                    turn,
                    handles=tracked_handles,
                    wake_on="any",
                    waited_s=waited_s,
                    woke=woke,
                    states=summary_states,
                    mode="auto_pending",
                )
                if woke == "deadline":
                    reason = time_stop(finish_at)
                    if reason:
                        return {"stop": reason, "turns": turn, "completed_attempts": completed}
                if woke == "research_stopped":
                    stopped_now = state.get("research_stopped")
                    if isinstance(stopped_now, Mapping) and stopped_now.get("stop") == "reference_failed_repeatedly":
                        return {
                            "stop": "reference_failed_repeatedly",
                            "turns": turn,
                            "completed_attempts": completed,
                            "infrastructure_failure": {
                                "stage": "evaluation",
                                "kind": stopped_now.get("failure"),
                                "reference_id": stopped_now.get("reference_id"),
                                "failures": stopped_now.get("failures"),
                            },
                        }
                if state.get("selected_attempt_id"):
                    return {"stop": "selected", "turns": turn, "completed_attempts": completed}
                if woke == "finish_requested" and not state.get("selected_attempt_id"):
                    if finish_notices < score_stop_retries:
                        finish_notices += 1
                        _record_retry(workdir, "operator_finish_notice", session_id, turn, finish_notices, None)
                        prev_pending_evals, prev_active_jobs, prev_finished_jobs, prev_completed = _extract_pending_snapshot(state)
                        current = FINISH_NOTICE
                        continue
                    return {"stop": "operator_finish", "turns": turn, "completed_attempts": completed,
                            "finish_notices": finish_notices}
                wait_notice = _format_handle_wait_notice(
                    woke=woke,
                    waited_s=waited_s,
                    wake_on="any",
                    states=summary_states,
                    mode="auto_pending",
                )
                notice_block = wait_notice if not async_notice else wait_notice + "\n\n" + async_notice
                current = notice_block + "\n\n[your own continuation]\n" + current
                empty_wait = None
                baseline = progress_fingerprint(state)
        if not parked_wait and async_notice:
            current = async_notice + "\n\n[your own continuation]\n" + current
            empty_wait = None
        if not parked_wait and empty_turn_backoff is not None:
            seen = progress_fingerprint(state)
            if baseline is not None and seen == baseline and turn_s < empty_turn_backoff.short_turn_s:
                empty_wait = (empty_turn_backoff.first_s if empty_wait is None
                              else min(empty_turn_backoff.cap_s, empty_wait * 2))
                waited, woke = 0.0, "elapsed"
                while waited < empty_wait:
                    step = min(empty_turn_backoff.poll_s, empty_wait - waited)
                    sleep(step)
                    waited += step
                    if time_stop(finish_at):
                        woke = "deadline"
                        break
                    try:
                        latest = progress()
                    except Exception:
                        continue
                    if progress_fingerprint(latest) != seen:
                        woke, seen = "progress", progress_fingerprint(latest)
                        break
                _record_wait(workdir, session_id, turn, empty_wait, waited, woke, turn_s)
                if woke == "progress":
                    empty_wait = None
            else:
                empty_wait = None
            baseline = seen
        if not parked_wait and own_idle is not None and not finish_requested:
            verdict = own_idle.observe(state)
            if verdict["verdict"] == "plateau":
                _record_retry(workdir, "idle_plateau", session_id, turn, own_idle.reports, None)
                return {"stop": "plateau", "turns": turn, "completed_attempts": completed,
                        "idle": verdict["facts"]}
            if verdict["verdict"] == "idle":
                facts = verdict["facts"]
                _record_retry(workdir, "idle_report", session_id, turn, facts["reports"], None)
                text = (IDLE_NOTICE.format(turns=facts["idle_turns"], seconds=facts["idle_seconds"],
                                           report=facts["reports"], allowed=facts["reports_allowed"])
                        if own_idle.bound.ends else
                        IDLE_CONTINUE_NOTICE.format(seconds=facts["idle_seconds"], report=facts["reports"]))
                current = text + "\n\n[your own continuation]\n" + current
        prev_pending_evals, prev_active_jobs, prev_finished_jobs, prev_completed = _extract_pending_snapshot(state)
        if layer_hold is not None:
            notice = layer_hold(stated=current) if hold_takes_reason else layer_hold()
            if isinstance(notice, Mapping) and notice.get("stop"):
                # The base run's idle bound is spent: the session ends here and
                # finalization measures the best scored attempt.
                spent = notice.get("idle") if isinstance(notice.get("idle"), Mapping) else {}
                _record_retry(workdir, "idle_plateau", session_id, turn, int(spent.get("reports") or 0), None)
                return {"stop": str(notice["stop"]), "turns": turn, "completed_attempts": completed,
                        "idle": notice.get("idle")}
            if isinstance(notice, Mapping) and notice.get("reset_session"):
                prep = getattr(harness, "prepare_fresh_session", None)
                if callable(prep):
                    prep(session_id)
                _record_retry(workdir, "layer_session_reset", session_id, turn, 1, None)
                empty_wait = None
                notice_text = str(notice.get("notice") or "")
                current = prompt + ("\n\n" + notice_text if notice_text else "")
            elif notice:
                # What the layers above handed down is new; the next empty turn
                # starts the ladder again.
                empty_wait = None
                current = notice + "\n\n[your own continuation]\n" + current


@_ends_at_session_deadline
def run_layer_session(
    harness: Any,
    *,
    prompt: str,
    workdir: Path,
    call: Callable[[Mapping[str, Any]], Mapping[str, Any]],
    session_id: str = "agent",
    session_deadline_at: float | None = None,
    provider_refusal_retries: int = 0,
    driver_retries: int = 0,
    driver_backoff_s: float = 5,
    driver_backoff_cap_s: float = 60,
    driver_stall_activations: int = 0,
    driver_retry_max_wall_s: float | None = None,
    after_turn: Callable[[int], None] | None = None,
    wall_clock: Callable[[], float] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    opening_sent: bool = False,
) -> dict[str, Any]:
    """An upper layer Agent's session: turns happen only inside activations.

    The session waits (without model calls) until the stack activates this
    layer, then runs turns until the activation is closed by the Agent's
    decision or by the Host, and waits again. It ends when the lower layer has
    finished and its final review is done. ``prompt`` (the opening brief) leads
    the first activation; the session stays one native session throughout.

    ``after_turn`` is called with the turn count whenever this session's native
    trace is at rest: after each turn, and on every pass of the wait between
    activations. The wait is the important one. A layer session spends almost
    all of its life there -- in ac001-val-ai4ai-double-20261107a the remote host
    closed L1's channel after 7h26m of it -- and a hook called only after turns
    would lose any turns taken since the last copy, because a rate-limited
    writer may have skipped them and no turn follows to trigger another.

    ``driver_retries`` is spent per activation, so a driver that never answers
    would otherwise be retried afresh at every activation for as long as the
    stack runs. ``driver_stall_activations`` ends the session once that many
    activations in a row produce no turn at all; zero keeps waiting. The run
    then finalizes on its own rather than holding its controllers and leases
    until an operator ends it.
    """
    if type(provider_refusal_retries) is not int or provider_refusal_retries < 0:
        raise ValueError("provider refusal retries must be a non-negative integer")
    if driver_retry_max_wall_s is not None and (
        isinstance(driver_retry_max_wall_s, bool)
        or not isinstance(driver_retry_max_wall_s, (int, float))
        or not math.isfinite(driver_retry_max_wall_s)
        or driver_retry_max_wall_s < 0
    ):
        raise ValueError("driver_retry_max_wall_s must be a non-negative finite number")
    clock = wall_clock or time.time
    turns = activations = stalled = 0
    refusals_retried = 0
    max_total_refusals = provider_refusal_retries * 4 if provider_refusal_retries > 0 else 0
    opening: str | None = None if opening_sent else prompt
    while True:
        if session_deadline_at is not None and clock() >= session_deadline_at:
            return {"stop": "session_time", "turns": turns, "activations": activations}
        if after_turn is not None:
            after_turn(turns)
        response = call({"op": "layer.await", "timeout": 45})
        if not response.get("ok"):
            sleep(10)
            continue
        state = response["result"]
        if state.get("state") == "finished":
            return {"stop": "lower_finished", "turns": turns, "activations": activations,
                    "lower": state.get("lower")}
        if state.get("state") != "activation":
            continue
        activations += 1
        if state.get("reset_session"):
            prep = getattr(harness, "prepare_fresh_session", None)
            if callable(prep):
                prep(session_id)
            _record_retry(workdir, "layer_session_reset", session_id, turns, 1, None)
            current = prompt + "\n\n" + state["prompt"]
        else:
            current = state["prompt"] if opening is None else opening + "\n\n" + state["prompt"]
        opening = None
        consecutive_refusals = 0
        driver_retried = 0
        driver_retry_started: float | None = None
        act_timeout = state.get("activation_timeout_s")
        if driver_retry_max_wall_s is not None:
            cap_wall_s = float(driver_retry_max_wall_s)
        elif (
            isinstance(act_timeout, (int, float))
            and not isinstance(act_timeout, bool)
            and math.isfinite(act_timeout)
            and act_timeout > 0
        ):
            cap_wall_s = min(900.0, 0.25 * float(act_timeout))
        else:
            cap_wall_s = 900.0
        answered = False
        while True:
            result = harness.run_turn(current, session_id=session_id)
            turns += 1
            if after_turn is not None:
                after_turn(turns)
            result = _classify_session_latch_refusal(result)
            this_turn_answered = getattr(result, "status", None) == "ok"
            answered = answered or this_turn_answered
            if this_turn_answered:
                consecutive_refusals = 0
            if (
                getattr(result, "error_kind", None) == "provider_refusal"
                and consecutive_refusals < provider_refusal_retries
                and refusals_retried < max_total_refusals
            ):
                consecutive_refusals += 1
                refusals_retried += 1
                current = _retry_on_provider_refusal(
                    harness=harness,
                    workdir=workdir,
                    session_id=session_id,
                    turn=turns,
                    retry_count=refusals_retried,
                    error=getattr(result, "error", None),
                    fresh_parts=(prompt, state["prompt"]),
                )
                continue
            if getattr(result, "error_kind", None) == "harness_not_installed":
                # The engine is absent from this worker's image. That is true
                # at the first turn and no later turn can change it, so the
                # session ends here instead of spending max_turns on every
                # activation the stack opens. epfl6-layered-20261102b ran 120
                # turns and three activations this way, recorded all three as
                # ordinary passes, and looked like a layered run.
                call({"op": "layer.turn_end", "answered": False,
                      "error_kind": "harness_not_installed",
                      "error": getattr(result, "error", None)})
                # Its own stop, not the driver's. ``driver_unavailable`` is
                # what a gateway that stops answering reports (below, after
                # ``driver_stall_activations``), and the two are fixed in
                # different places: this one by rebuilding or re-picking the
                # worker image, that one at the gateway. Reporting both under
                # one name sent a reader of epfl6-layered-20261102b to the
                # driver, and the cause was the image.
                return {"stop": "harness_not_installed", "turns": turns, "activations": activations,
                        "stalled_activations": stalled + 1, "harness_installed": False,
                        "error": getattr(result, "error", None)}
            if getattr(result, "error_kind", None) == "driver_upstream_failed" and driver_retried < driver_retries:
                if driver_retry_started is None:
                    driver_retry_started = clock()
                wait_s = min(driver_backoff_cap_s, driver_backoff_s * (driver_retried + 1))
                now_retry = clock()
                elapsed_retry = max(0.0, now_retry - driver_retry_started)
                if elapsed_retry + wait_s > cap_wall_s or (
                    session_deadline_at is not None and now_retry + wait_s >= session_deadline_at
                ):
                    err_summary = str(getattr(result, "error", None) or "upstream error")[:200]
                    _record_retry(workdir, "driver_retry_budget_pass", session_id, turns, driver_retried, err_summary)
                    passed = False
                    try:
                        resp = call({
                            "op": "layer.pass",
                            "message": (
                                f"auto-pass: upstream driver retry wall budget exhausted "
                                f"({int(elapsed_retry)}s, {driver_retried} retries): {err_summary}"
                            ),
                        })
                        passed = bool(isinstance(resp, Mapping) and resp.get("ok"))
                    except Exception:
                        passed = False
                    if not passed:
                        try:
                            call({
                                "op": "layer.turn_end",
                                "answered": False,
                                "error_kind": "driver_upstream_failed",
                                "error": getattr(result, "error", None),
                            })
                        except Exception:
                            pass
                    break
                driver_retried += 1
                _record_retry(workdir, "driver_retry", session_id, turns, driver_retried, getattr(result, "error", None))
                sleep(wait_s)
                current = DRIVER_RETRY_NOTICE
                continue
            # A turn that did not answer says why, because the Host has no other
            # way to learn it: see LayerCoordinator._record_turn_failure.
            ending = {"op": "layer.turn_end", "answered": this_turn_answered}
            if not this_turn_answered:
                ending["error_kind"] = getattr(result, "error_kind", None)
                ending["error"] = getattr(result, "error", None)
            ended = call(ending)
            # Between turns of one activation as well as between activations:
            # a turn that ran to the deadline must not be followed by another.
            if session_deadline_at is not None and clock() >= session_deadline_at:
                return {"stop": "session_time", "turns": turns, "activations": activations}
            if getattr(result, "status", None) != "ok" and getattr(result, "error_kind", None) in {
                    "budget_exhausted", "driver_usage_unresolved", "driver_service_unavailable"}:
                return {"stop": _failure_stop(result), "turns": turns, "activations": activations,
                        "error": getattr(result, "error", None)}
            if not ended.get("ok") or not ended["result"].get("activation_open"):
                break
            decision = continuation_from_turn(result, workdir)
            current = (decision.prompt if decision.state == "continue" and decision.prompt
                       else layer_decision_notice(ended["result"].get("turns_left")))
        stalled = 0 if answered else stalled + 1
        if driver_stall_activations and stalled >= driver_stall_activations:
            return {"stop": "driver_unavailable", "turns": turns, "activations": activations,
                    "stalled_activations": stalled, "error": getattr(result, "error", None)}


#: Where the Agent writes what it returns for a loop position (mixed mode).
#: Same path as ``multivac_rsi.loop_session.POSITION_RESULT_REL``; repeated here so
#: the runner does not import controller modules.
POSITION_RESULT_REL = ".rsi/position_result.json"

POSITION_NOTICE = (
    "[platform notice] The loop position you were given is still open. When you are done, "
    "write " + POSITION_RESULT_REL + " as {{\"outputs\": {{...}}}} or {{\"declined\": \"<why>\"}}.{problem}"
)

#: Sent once the configured loop has finished, when the session continues.
LOOP_FINISHED_NOTICE = (
    "[platform notice] The configured loop of this run has finished its laps. From here the "
    "research is yours as the opening brief describes: you may submit at the gate and you "
    "select the final candidate. Follow the configured stop policy."
)


def _position_result(workdir: Path) -> Any:
    """The Agent's returned position, consumed; None when it wrote none."""
    path = Path(workdir) / POSITION_RESULT_REL
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raw = {"unreadable": True}
    try:
        path.unlink()
    except OSError:
        pass
    return raw


@_ends_at_session_deadline
def run_position_session(
    harness: Any,
    *,
    prompt: str,
    workdir: Path,
    call: Callable[[Mapping[str, Any]], Mapping[str, Any]],
    session_id: str = "agent",
    session_deadline_at: float | None = None,
    driver_retries: int = 0,
    driver_backoff_s: float = 5,
    driver_backoff_cap_s: float = 60,
    after_turn: Callable[[int], None] | None = None,
    wall_clock: Callable[[], float] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    opening_sent: bool = False,
) -> dict[str, Any]:
    """Mixed mode: perform the configured loop's Agent positions, then return.

    The same shape as :func:`run_layer_session`: the session waits (no model
    calls) on ``loop.await`` while the loop runs algorithm steps, and when the
    loop hands it a position it runs turns -- the opening brief leads the first
    one -- until the Agent writes :data:`POSITION_RESULT_REL` or the Host
    closes the activation. Every turn is reported with ``loop.turn_end``,
    carrying the result file when there is one. It returns once the loop has
    finished (``stop: "loop_finished"``), so the caller can continue the same
    native session as an ordinary agent-owned one.
    """
    clock = wall_clock or time.time
    turns = activations = 0
    opening: str | None = None if opening_sent else prompt
    while True:
        if session_deadline_at is not None and clock() >= session_deadline_at:
            return {"stop": "session_time", "turns": turns, "activations": activations,
                    "opening_delivered": opening is None}
        response = call({"op": "loop.await", "timeout": 45})
        if not response.get("ok"):
            sleep(10)
            continue
        state = response["result"]
        if state.get("state") == "finished":
            return {"stop": "loop_finished", "turns": turns, "activations": activations,
                    "selected": bool(state.get("selected")), "loop_stopped": state.get("stopped") or "",
                    "loop_error": state.get("error") or "", "opening_delivered": opening is None}
        if state.get("state") != "activation":
            if after_turn is not None:
                after_turn(turns)
            continue
        activations += 1
        activation = state.get("activation")
        if state.get("opening_sent"):
            opening = None
        current = state["prompt"] if opening is None else opening + "\n\n" + state["prompt"]
        opening = None
        _position_result(workdir)  # a stale file from an earlier position is not this one's answer
        driver_retried = 0
        while True:
            result = harness.run_turn(current, session_id=session_id)
            turns += 1
            if after_turn is not None:
                after_turn(turns)
            if getattr(result, "error_kind", None) == "driver_upstream_failed" and driver_retried < driver_retries:
                driver_retried += 1
                _record_retry(workdir, "driver_retry", session_id, turns, driver_retried, getattr(result, "error", None))
                sleep(min(driver_backoff_cap_s, driver_backoff_s * driver_retried))
                current = DRIVER_RETRY_NOTICE
                continue
            answered = getattr(result, "status", None) == "ok"
            ending: dict[str, Any] = {"op": "loop.turn_end", "activation": activation, "answered": answered}
            returned = _position_result(workdir)
            if returned is not None:
                ending["result"] = returned
            if not answered:
                ending["error_kind"] = getattr(result, "error_kind", None)
            ended = call(ending)
            if session_deadline_at is not None and clock() >= session_deadline_at:
                return {"stop": "session_time", "turns": turns, "activations": activations,
                        "opening_delivered": True}
            if not answered and getattr(result, "error_kind", None) in {
                    "budget_exhausted", "driver_usage_unresolved", "driver_service_unavailable",
                    "harness_not_installed"}:
                return {"stop": _failure_stop(result), "turns": turns, "activations": activations,
                        "error": getattr(result, "error", None), "opening_delivered": True}
            decision = continuation_from_turn(result, workdir)  # consumed either way
            if not ended.get("ok") or not ended["result"].get("activation_open"):
                break
            notice = ended["result"].get("notice")
            if decision.state == "continue" and decision.prompt and not notice:
                current = decision.prompt
            else:
                current = POSITION_NOTICE.format(problem=(" Problem: " + str(notice)) if notice else "")
