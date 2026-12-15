"""Semantic episode segmentation and write-time / background Driver summarization.

Turns low-level tool calls and repetitive status polls into concise, scannable
semantic episodes persisted beside a run's logs in ``<run_dir>/monitor_semantic.jsonl``
so opening the monitor UI reads pre-computed summaries immediately rather than
recomputing or queuing on UI request.

Key guarantees:
- Summaries are persisted beside the run's logs (``<run_dir>/monitor_semantic.jsonl``),
  with automatic fallback to ``${XDG_CACHE_HOME:-~/.cache}/multivac-rsi/semantic_summaries/``
  if a run directory is read-only.
- Write-time hook (:class:`SemanticLogIndexer`) attaches to ``TrajectoryJournal`` so new
  runs summarize episodes incrementally as logs are produced.
- Proactive background watcher (:meth:`SemanticService.start_watcher`) indexes active runs
  and their child runs continuously before any browser opens.
- Never bills summarization requests against a run's token budget/ledger (``budget=None``)
  and never leaks credentials or secrets into responses or persisted files.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from multivac_rsi.activity import instant, read_run
from multivac_rsi.activity.feed import Feed
from multivac_rsi.failure_text import redact as redact_text
from multivac_rsi.failure_text import secret_values

SCHEMA = "multivac_rsi.activity.semantic.v1"
SIDECAR_FILENAME = "monitor_semantic.jsonl"
PROMPT_VERSION = "v2"

#: Gate operations that are pure polling / waiting bookkeeping and should be folded.
POLL_GATE_NAMES = frozenset({
    "eval.status",
    "eval.attempt_status",
    "eval.wait",
    "lease.state",
    "lease.wait",
    "train.status",
    "layer.await",
    "layer.status",
    "layer.resume",
})

#: High-signal gate operations that act as natural episode boundaries or milestones.
MILESTONE_GATE_NAMES = frozenset({
    "eval.submit_attempt",
    "eval.checkout",
    "eval.last_result",
    "lease.request",
    "lease.release",
    "layer.update_harness",
    "layer.activate",
    "layer.handover",
})

#: Segment & background indexing tuning knobs.
MAX_EVENTS_PER_EPISODE = 28
GAP_SPLIT_SECONDS = 2400.0
MIN_PHASE_EVENTS_BEFORE_SPLIT = 4
MERGE_MAX_STEPS = 4
LIVE_TAIL_RESUMMARIZE_COOLDOWN_S = 90.0
MAX_INFLIGHT_PER_RUN = 6
DEFAULT_WATCHER_INTERVAL_S = 20.0
LLM_TIMEOUT_S = 45.0
LLM_MAX_TOKENS = 420

_FILE_RE = re.compile(r"([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*\.(?:py|sh|json|yaml|yml|md|txt|toml|cfg|js|css))")
_WHITESPACE_RE = re.compile(r"\s+")

_SYSTEM_PROMPT = (
    "You summarize an AI research agent's execution episode for a clean technical lab notebook. "
    "Transform low-level tool calls and agent notes into a factual, understated summary of WHAT "
    "the agent was trying to accomplish, WHAT it changed or discovered, and the OUTCOME.\n"
    "Rules:\n"
    "- Return ONLY valid JSON with keys: \"title\", \"summary\", \"highlights\", \"phase\".\n"
    "- \"title\": concise 6-14 word factual headline (no raw bash commands or long paths).\n"
    "- \"summary\": 1-2 clear, plain sentences describing intent, key change or finding, and result.\n"
    "- \"highlights\": array of 2-3 short factual bullet phrases (each <= 16 words) naming specific "
    "hypotheses, scripts/components, metrics, or errors.\n"
    "- \"phase\": one of \"observe\", \"change\", \"experiment\", \"layer\".\n"
    "- Never invent metrics or outcomes not supported by the events. Keep prose crisp and direct."
)


@dataclass(frozen=True)
class SummaryDriverConfig:
    """Resolved non-secret description of the driver used to summarize a run."""

    enabled: bool
    base_url: str = ""
    model: str = ""
    api_protocol: str = "chat_completions"
    output_limit_parameter: str = "max_tokens"
    api_key_env: str = ""
    reasoning_allowance: int = 0
    reason: str = ""


def _parse_ts(ts: Any) -> float | None:
    if not ts or not isinstance(ts, str):
        return None
    try:
        text = ts[:-1] + "+00:00" if ts.endswith("Z") else ts
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        return None


def _clip(text: Any, limit: int = 200) -> str:
    if text is None:
        return ""
    s = _WHITESPACE_RE.sub(" ", str(text)).strip()
    if len(s) <= limit:
        return s
    return s[: max(0, limit - 1)].rstrip() + "…"


def _row_place(row: Mapping[str, Any], inferred: Mapping[str, Any] | None) -> tuple[str | None, str]:
    where = row.get("where") if isinstance(row.get("where"), Mapping) else {}
    pos = where.get("position")
    if pos in ("observe", "change", "experiment", "layer"):
        return str(pos), str(where.get("how_known") or "recorded")
    if inferred and inferred.get("block") in ("observe", "change", "experiment"):
        return str(inferred["block"]), "inferred"
    name = str(row.get("name") or "")
    kind = str(row.get("kind") or "")
    if name.startswith("layer."):
        return "layer", "defined"
    if kind == "tool":
        lname = name.lower()
        if lname in ("edit", "write", "multiedit", "notebookedit", "apply_patch"):
            return "change", "inferred"
        if lname in ("read", "grep", "glob", "ls", "view_file", "search"):
            return "observe", "inferred"
        if lname in ("bash", "shell", "exec", "run_command"):
            target = str(row.get("target") or "").lower()
            if any(tok in target for tok in ("train", "eval", "submit", "benchmark", "rollout", "test_")):
                return "experiment", "inferred"
            if any(tok in target for tok in ("diag", "inspect", "check", "cat ", "head ", "tail ", "ls ", "grep ", "find ")):
                return "observe", "inferred"
            return "experiment", "inferred"
    if kind == "gate":
        if name.startswith("eval.submit") or name.startswith("lease.request") or name.startswith("lease.exec"):
            return "experiment", "defined"
        if name.startswith("eval.checkout"):
            return "change", "defined"
        return "observe", "defined"
    if kind == "platform_cmd":
        target = str(row.get("target") or "").lower()
        if any(tok in target for tok in ("diag", "inspect", "check", "print(", "getsource")):
            return "observe", "inferred"
        return "experiment", "inferred"
    return None, "unknown"


def _row_text(row: Mapping[str, Any]) -> str:
    output = row.get("output")
    if isinstance(output, Mapping):
        for key in ("text", "summary", "message", "error"):
            val = output.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    elif isinstance(output, str) and output.strip():
        return output.strip()
    for key in ("summary", "text", "detail", "message"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _is_poll_row(row: Mapping[str, Any]) -> bool:
    kind = str(row.get("kind") or "")
    name = str(row.get("name") or "")
    if kind == "gate" and name in POLL_GATE_NAMES:
        return True
    if kind == "model_turn":
        return True
    if name == "driver_unsigned_thinking_block":
        return True
    if kind == "platform_cmd" and name == "session_cmd" and not row.get("target") and not _row_text(row):
        return True
    return False


def _extract_artifacts(rows: Iterable[Mapping[str, Any]]) -> list[str]:
    seen: list[str] = []
    seen_set: set[str] = set()
    for r in rows:
        for field in (r.get("target"), r.get("detail"), r.get("input")):
            if not field:
                continue
            for match in _FILE_RE.findall(str(field)[:400]):
                base = match.split("/")[-1]
                if base in ("run_gpu.sh", "python.py", "session.jsonl", "gate_audit.jsonl", "ledger.jsonl"):
                    continue
                if base not in seen_set:
                    seen_set.add(base)
                    seen.append(base)
                    if len(seen) >= 6:
                        return seen
    return seen


def _compact_step(row: Mapping[str, Any], place: str | None, how_known: str) -> dict[str, Any]:
    ts = instant(row) or row.get("started_at") or row.get("ts")
    target = _clip(row.get("target") or "", 180)
    snippet = _clip(_row_text(row), 260)
    return {
        "ts": ts,
        "kind": row.get("kind"),
        "name": row.get("name"),
        "target": target,
        "status": row.get("status"),
        "duration_s": row.get("duration_s"),
        "phase": place or "observe",
        "how_known": how_known,
        "snippet": snippet,
    }


def _heuristic_summarize(
    steps: list[dict[str, Any]],
    *,
    phase: str,
    lap: int | None,
    artifacts: list[str],
    folded_polls: int,
    failed_count: int,
    score_event: dict[str, Any] | None,
) -> tuple[str, str, list[str]]:
    """Build an immediate, readable, deterministic semantic summary for one episode."""
    agent_notes = [
        s["snippet"] for s in steps
        if s.get("kind") == "agent_text" and s.get("name") == "text" and s.get("snippet")
    ]
    thinking_notes = [
        s["snippet"] for s in steps
        if s.get("kind") == "agent_text" and s.get("name") == "thinking" and s.get("snippet")
    ]
    edits = [s for s in steps if str(s.get("name") or "").lower() in ("write", "edit", "multiedit", "eval.checkout")]
    reads = [s for s in steps if str(s.get("name") or "").lower() in ("read", "grep", "glob")]
    submits = [s for s in steps if str(s.get("name") or "") == "eval.submit_attempt"]
    leases = [s for s in steps if str(s.get("name") or "").startswith("lease.")]
    execs = [s for s in steps if s.get("kind") in ("tool", "platform_cmd") or str(s.get("name") or "") == "lease.exec"]

    art_label = ", ".join(artifacts[:2]) if artifacts else ""
    if len(artifacts) > 2:
        art_label += f" (+{len(artifacts) - 2})"

    only_lease_ops = bool(steps) and all(str(s.get("name") or "").startswith("lease.") for s in steps)

    if score_event is not None:
        idx = score_event.get("index")
        sc = score_event.get("score")
        imp = score_event.get("improved")
        tag = "new best" if imp else "scored"
        title = f"Evaluated attempt #{idx} ({tag}: {sc})"
    elif submits:
        title = "Submitted candidate attempt for evaluation"
    elif phase == "layer":
        title = "Upper-layer review and harness coordination"
    elif only_lease_ops:
        reqs = sum(1 for s in steps if s.get("name") == "lease.request")
        exec_n = sum(1 for s in steps if s.get("name") == "lease.exec")
        if reqs:
            title = f"Ran remote GPU compute session ({exec_n} execs across {reqs} lease" + ("s)" if reqs != 1 else ")")
        else:
            title = f"Executed remote GPU workload ({exec_n} lease commands)"
    elif edits and execs:
        title = f"Modified {art_label or 'workspace code'} and ran validation"
    elif edits:
        title = f"Updated {art_label or 'workspace files'}"
    elif any("diag" in a.lower() or "inspect" in a.lower() for a in artifacts):
        title = f"Diagnosed model and task behavior via {art_label}"
    elif any("train" in (s.get("target") or "").lower() for s in execs):
        title = "Ran GPU training / fine-tuning workload" + (f" ({art_label})" if art_label else "")
    elif any("test" in a.lower() or "eval" in a.lower() for a in artifacts):
        title = f"Ran targeted evaluation probes ({art_label})"
    elif reads and not execs:
        title = f"Inspected {art_label or 'codebase and logs'}"
    elif leases and not agent_notes:
        title = "Managed remote compute lease lifecycle"
    elif phase == "observe":
        title = "Analyzed run state and diagnostics" + (f" ({art_label})" if art_label else "")
    elif phase == "change":
        title = "Prepared candidate changes" + (f" in {art_label}" if art_label else "")
    else:
        title = "Executed experiment probes" + (f" ({art_label})" if art_label else "")

    parts: list[str] = []
    if agent_notes:
        parts.append(_clip(agent_notes[-1], 240))
    elif thinking_notes:
        parts.append(_clip(thinking_notes[-1], 210))
    elif only_lease_ops:
        lease_ids = []
        for s in steps:
            m = re.search(r"lease-[0-9a-f]+", str(s.get("target") or ""))
            if m and m.group(0) not in lease_ids:
                lease_ids.append(m.group(0))
        lid_note = f" on {', '.join(lease_ids[:2])}" if lease_ids else ""
        parts.append(
            f"Dispatched {len(steps)} remote compute operations{lid_note} "
            f"(detailed command trace appears once the active session snapshots)."
        )
    else:
        action_bits = []
        if edits:
            action_bits.append(f"{len(edits)} file edit" + ("s" if len(edits) != 1 else ""))
        if reads:
            action_bits.append(f"{len(reads)} file read" + ("s" if len(reads) != 1 else ""))
        if execs:
            action_bits.append(f"{len(execs)} command run" + ("s" if len(execs) != 1 else ""))
        if submits:
            action_bits.append(f"{len(submits)} evaluation submission" + ("s" if len(submits) != 1 else ""))
        if action_bits:
            verb = "Performed " + ", ".join(action_bits)
            if art_label:
                verb += f" touching {art_label}"
            parts.append(verb + ".")
        else:
            suffix = f" in lap {lap}." if lap is not None else "."
            parts.append(f"Recorded {len(steps)} {phase} events{suffix}")

    if failed_count:
        parts.append(f"{failed_count} step" + ("s" if failed_count != 1 else "") + " exited with errors.")
    if score_event is not None:
        lbl = _clip(score_event.get("label") or "", 100)
        if lbl:
            parts.append(f"Evaluation note: {lbl}")

    summary = " ".join(parts).strip()

    highlights: list[str] = []
    if score_event is not None:
        sc = score_event.get("score")
        best = score_event.get("best")
        highlights.append(f"Attempt #{score_event.get('index')} scored {sc} (best: {best})")
    if artifacts:
        highlights.append("Touched: " + ", ".join(artifacts[:4]))
    if edits:
        highlights.append(f"{len(edits)} code/config modification" + ("s" if len(edits) != 1 else ""))
    if failed_count:
        highlights.append(f"{failed_count} failed command" + ("s" if failed_count != 1 else ""))
    if not highlights and execs:
        highlights.append(f"{len(execs)} execution step" + ("s" if len(execs) != 1 else ""))

    return _clip(title, 110), _clip(summary, 320), highlights[:3]


def _chart_points_for_run(run_dir: Path) -> list[dict[str, Any]]:
    """Best-effort read of scored attempts (with timestamps if available) from parent/run."""
    try:
        from multivac_rsi.run_facts import chart as read_chart
    except Exception:
        return []
    candidates = [run_dir]
    if run_dir.name == "run" and run_dir.parent.parent.name == "children":
        candidates.append(run_dir.parent.parent.parent)
    for target in candidates:
        try:
            c = read_chart(target)
        except Exception:
            continue
        if isinstance(c, dict) and c.get("status") == "ok" and c.get("points"):
            return [p for p in c["points"] if isinstance(p, dict) and p.get("kind") != "reference"]
    return []


def _rebuild_bucket(
    raw_steps: list[dict[str, Any]],
    raw_rows: list[Mapping[str, Any]],
    *,
    folded_polls: int,
    lap: int | None,
    run_key: str,
) -> dict[str, Any]:
    phase_counts = Counter(s.get("phase") or "observe" for s in raw_steps)
    how_counts = Counter(s.get("how_known") or "unknown" for s in raw_steps)
    dominant_phase = phase_counts.most_common(1)[0][0] if phase_counts else "observe"
    dominant_how = how_counts.most_common(1)[0][0] if how_counts else "unknown"
    ts_values = [_parse_ts(s.get("ts")) for s in raw_steps]
    valid_ts = [t for t in ts_values if t is not None]
    started_at = next((s.get("ts") for s in raw_steps if s.get("ts")), None)
    ended_at = next((s.get("ts") for s in reversed(raw_steps) if s.get("ts")), started_at)
    duration_s = round(max(0.0, valid_ts[-1] - valid_ts[0]), 1) if len(valid_ts) >= 2 else None
    failed_count = sum(1 for s in raw_steps if s.get("status") == "failed")
    artifacts = _extract_artifacts(raw_rows)
    has_submit = any(s.get("kind") == "gate" and s.get("name") == "eval.submit_attempt" for s in raw_steps)

    sig_parts = [
        run_key,
        str(lap),
        dominant_phase,
        str(started_at or ""),
        str(ended_at or ""),
        str(len(raw_steps)),
    ]
    for s in raw_steps:
        t_snip = str(s.get("target") or "")[:80]
        s_snip = str(s.get("snippet") or "")[:80]
        sig_parts.append(f"{s.get('kind')}|{s.get('name')}|{s.get('status')}|{t_snip}|{s_snip}")
    ep_id = hashlib.sha256("\n".join(sig_parts).encode("utf-8", errors="replace")).hexdigest()[:16]

    return {
        "episode_id": ep_id,
        "lap": lap,
        "phase": dominant_phase,
        "how_known": dominant_how,
        "started_at": started_at,
        "ended_at": ended_at,
        "duration_s": duration_s,
        "event_count": len(raw_steps),
        "folded_polls": folded_polls,
        "failed_count": failed_count,
        "artifacts": artifacts,
        "raw_steps": raw_steps,
        "_raw_rows": raw_rows,
        "_has_submit": has_submit,
        "_ts_start": valid_ts[0] if valid_ts else None,
        "_ts_end": valid_ts[-1] if valid_ts else None,
    }


def segment_episodes(
    rows: list[Mapping[str, Any]],
    inferred: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    row_ids: list[str] | None = None,
    run_key: str = "",
    chart_points: list[dict[str, Any]] | None = None,
    is_live: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Group raw activity rows into clean semantic episodes, folding polling noise."""
    inferred = inferred or {}
    total_raw = len(rows)
    folded_polls_total = 0

    buckets: list[dict[str, Any]] = []
    cur_steps: list[dict[str, Any]] = []
    cur_raw_rows: list[Mapping[str, Any]] = []
    cur_polls = 0
    cur_phase_counts: Counter[str] = Counter()
    cur_lap: int | None = None
    cur_last_ts: float | None = None
    cur_last_cmd_key: tuple[str, float] | None = None

    def flush() -> None:
        nonlocal cur_steps, cur_raw_rows, cur_polls, cur_phase_counts, cur_last_ts
        if not cur_steps:
            return
        buckets.append(
            _rebuild_bucket(cur_steps, cur_raw_rows, folded_polls=cur_polls, lap=cur_lap, run_key=run_key)
        )
        cur_steps = []
        cur_raw_rows = []
        cur_polls = 0
        cur_phase_counts = Counter()
        cur_last_ts = None

    for idx, row in enumerate(rows):
        if _is_poll_row(row):
            folded_polls_total += 1
            cur_polls += 1
            continue

        rid = row_ids[idx] if row_ids and idx < len(row_ids) else None
        inf = inferred.get(rid) if rid else None
        phase, how_known = _row_place(row, inf)
        where = row.get("where") if isinstance(row.get("where"), Mapping) else {}
        lap = where.get("round")
        if not isinstance(lap, int):
            lap = None

        ts_str = instant(row) or row.get("started_at") or row.get("ts")
        ts_num = _parse_ts(ts_str)

        target_str = str(row.get("target") or "").strip()
        if target_str and ts_num is not None and row.get("kind") in ("platform_cmd", "gate"):
            if (
                cur_last_cmd_key is not None
                and cur_last_cmd_key[0] == target_str[:120]
                and abs(ts_num - cur_last_cmd_key[1]) <= 5.0
            ):
                continue
        if target_str and ts_num is not None:
            cur_last_cmd_key = (target_str[:120], ts_num)

        should_split = False
        if cur_steps:
            if lap is not None and cur_lap is not None and lap != cur_lap:
                should_split = True
            elif ts_num is not None and cur_last_ts is not None and (ts_num - cur_last_ts) > GAP_SPLIT_SECONDS:
                should_split = True
            elif len(cur_steps) >= MAX_EVENTS_PER_EPISODE:
                should_split = True
            elif phase and len(cur_steps) >= MIN_PHASE_EVENTS_BEFORE_SPLIT:
                dom = cur_phase_counts.most_common(1)[0][0] if cur_phase_counts else None
                if dom and phase != dom and row.get("kind") != "agent_text":
                    should_split = True
            elif row.get("kind") == "gate" and str(row.get("name") or "") in ("eval.submit_attempt", "eval.checkout"):
                if len(cur_steps) >= 4:
                    should_split = True

        if should_split:
            flush()

        if lap is not None:
            cur_lap = lap
        if phase:
            cur_phase_counts[phase] += 1
        if ts_num is not None:
            cur_last_ts = ts_num
        cur_steps.append(_compact_step(row, phase, how_known))
        cur_raw_rows.append(row)

        if row.get("kind") == "gate" and str(row.get("name") or "") == "eval.submit_attempt":
            flush()

    flush()

    merged: list[dict[str, Any]] = []
    for ep in buckets:
        if (
            merged
            and not merged[-1]["_has_submit"]
            and not ep["_has_submit"]
            and merged[-1]["phase"] == ep["phase"]
            and merged[-1]["lap"] == ep["lap"]
            and (merged[-1]["event_count"] <= MERGE_MAX_STEPS or ep["event_count"] <= MERGE_MAX_STEPS)
            and (merged[-1]["event_count"] + ep["event_count"]) <= MAX_EVENTS_PER_EPISODE
        ):
            prev = merged.pop()
            merged.append(
                _rebuild_bucket(
                    prev["raw_steps"] + ep["raw_steps"],
                    prev["_raw_rows"] + ep["_raw_rows"],
                    folded_polls=prev["folded_polls"] + ep["folded_polls"],
                    lap=prev["lap"] if prev["lap"] is not None else ep["lap"],
                    run_key=run_key,
                )
            )
        else:
            merged.append(ep)
    buckets = merged

    points = list(chart_points or [])
    matched_point_indices: set[int] = set()
    for ep in buckets:
        ep_score = None
        ep_start, ep_end = ep.get("_ts_start"), ep.get("_ts_end")
        for p in points:
            p_idx = p.get("index")
            if p_idx in matched_point_indices:
                continue
            p_ts = _parse_ts(p.get("ts") or p.get("created_at") or p.get("submitted_at"))
            if p_ts is not None and ep_start is not None and ep_end is not None:
                if (ep_start - 120.0) <= p_ts <= (ep_end + 300.0):
                    ep_score = p
                    matched_point_indices.add(p_idx)
                    break
        ep["score"] = (
            {
                "index": ep_score.get("index"),
                "score": ep_score.get("score"),
                "best": ep_score.get("best"),
                "improved": bool(ep_score.get("improved")),
                "label": _clip(ep_score.get("label") or "", 120),
            }
            if ep_score is not None else None
        )

    out: list[dict[str, Any]] = []
    total_eps = len(buckets)
    for i, ep in enumerate(buckets):
        is_tail_running = is_live and (i == total_eps - 1)
        title, summary, highlights = _heuristic_summarize(
            ep["raw_steps"],
            phase=ep["phase"],
            lap=ep["lap"],
            artifacts=ep["artifacts"],
            folded_polls=ep["folded_polls"],
            failed_count=ep["failed_count"],
            score_event=ep["score"],
        )
        if ep["score"] and ep["score"].get("improved"):
            status = "improved"
        elif is_tail_running:
            status = "running"
        elif ep["failed_count"] and ep["failed_count"] >= max(1, ep["event_count"] // 2):
            status = "failed"
        else:
            status = "ok"

        out.append({
            "episode_id": ep["episode_id"],
            "index": i + 1,
            "lap": ep["lap"],
            "phase": ep["phase"],
            "how_known": ep["how_known"],
            "started_at": ep["started_at"],
            "ended_at": ep["ended_at"],
            "duration_s": ep["duration_s"],
            "event_count": ep["event_count"],
            "folded_polls": ep["folded_polls"],
            "failed_count": ep["failed_count"],
            "status": status,
            "score": ep["score"],
            "artifacts": ep["artifacts"],
            "title": title,
            "summary": summary,
            "highlights": highlights,
            "summarized_by": "heuristic",
            "raw_steps": ep["raw_steps"],
        })

    stats = {
        "total_raw_rows": total_raw,
        "folded_polls": folded_polls_total,
        "episode_count": len(out),
    }
    return out, stats


# ------------------------------------------------------------------ driver resolution & credentials

def _read_credential_file(path_str: str, env_name: str) -> str:
    try:
        path = Path(path_str).expanduser()
        if not path.is_file():
            return ""
        raw = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""
    if not raw:
        return ""
    lines = [line.strip() for line in raw.splitlines() if line.strip() and not line.strip().startswith("#")]
    if len(lines) == 1 and "=" not in lines[0]:
        return lines[0].strip().strip("\"'")
    for line in lines:
        cleaned = line[7:].strip() if line.startswith("export ") else line
        if "=" in cleaned:
            k, v = cleaned.split("=", 1)
            if k.strip() == env_name:
                return v.strip().strip("\"'")
    return lines[0].strip().strip("\"'") if lines else ""


def _load_site_credentials(site: Mapping[str, Any] | None = None) -> dict[str, str]:
    if site is None:
        try:
            from multivac_rsi.site_profile import find_profiles, load_site
            paths, _state, _searched = find_profiles()
            if paths:
                try:
                    site = load_site(paths[0])
                except Exception:
                    site = json.loads(Path(paths[0]).read_text(encoding="utf-8"))
        except Exception:
            site = None
    if not isinstance(site, Mapping):
        return {}
    cred_files = site.get("credential_files")
    if not isinstance(cred_files, Mapping):
        return {}
    out: dict[str, str] = {}
    for env_name, file_path in cred_files.items():
        if isinstance(env_name, str) and isinstance(file_path, str) and file_path:
            out[env_name] = file_path
    return out


def _read_run_driver_dict(run_dir: Path) -> tuple[dict[str, Any] | None, str]:
    """Read agent.driver and task name from run_dir (or its parent run) control/run_config.json."""
    candidates = [run_dir]
    cur = run_dir
    for _ in range(3):
        if cur.name == "run" and cur.parent.parent.name == "children":
            cur = cur.parent.parent.parent
            candidates.append(cur)
        else:
            break
    task_name = ""
    for candidate in candidates:
        spec_path = candidate / "task_spec.json"
        if not task_name and spec_path.is_file():
            try:
                tspec = json.loads(spec_path.read_text(encoding="utf-8"))
                if isinstance(tspec, Mapping):
                    task_name = str(tspec.get("task_name") or tspec.get("name") or tspec.get("task") or "")
            except (OSError, ValueError):
                pass
        cfg_path = candidate / "control" / "run_config.json"
        if not cfg_path.is_file():
            continue
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not task_name:
            task = cfg.get("task")
            if isinstance(task, Mapping) and task.get("name"):
                task_name = str(task["name"])
            elif isinstance(cfg.get("task_name"), str):
                task_name = cfg["task_name"]
        agent = cfg.get("agent")
        if isinstance(agent, Mapping) and isinstance(agent.get("driver"), Mapping):
            drv = dict(agent["driver"])
            if drv.get("base_url") and drv.get("model"):
                return drv, task_name
    return None, task_name


def resolve_driver_config(
    run_dir: Path,
    *,
    site: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
) -> tuple[SummaryDriverConfig, str, str]:
    """Return ``(SummaryDriverConfig, api_key, task_name)``."""
    env = os.environ if environ is None else environ
    if str(env.get("MULTIVAC_UI_SUMMARY_DISABLED", "")).strip().lower() in ("1", "true", "yes"):
        return SummaryDriverConfig(enabled=False, reason="disabled by MULTIVAC_UI_SUMMARY_DISABLED"), "", ""

    drv, task_name = _read_run_driver_dict(run_dir)
    base_url = str(env.get("MULTIVAC_UI_SUMMARY_BASE_URL") or (drv or {}).get("base_url") or "").strip()
    model = str(env.get("MULTIVAC_UI_SUMMARY_MODEL") or (drv or {}).get("model") or "").strip()
    api_protocol = str(
        env.get("MULTIVAC_UI_SUMMARY_PROTOCOL")
        or (drv or {}).get("api_protocol")
        or "chat_completions"
    ).strip()
    output_limit_parameter = str(
        (drv or {}).get("output_limit_parameter")
        or ("max_output_tokens" if api_protocol == "responses" else "max_tokens")
    ).strip()
    api_key_env = str(
        env.get("MULTIVAC_UI_SUMMARY_API_KEY_ENV")
        or (drv or {}).get("api_key_env")
        or ""
    ).strip()
    reasoning_allowance = int((drv or {}).get("reasoning_allowance") or 0)

    if not base_url or not model:
        return SummaryDriverConfig(enabled=False, reason="no driver base_url/model configured for this run"), "", task_name

    api_key = str(env.get("MULTIVAC_UI_SUMMARY_API_KEY") or "").strip()
    if not api_key and api_key_env:
        api_key = str(env.get(api_key_env) or "").strip()
    if not api_key and api_key_env:
        cred_map = _load_site_credentials(site)
        if api_key_env in cred_map:
            api_key = _read_credential_file(cred_map[api_key_env], api_key_env)

    if api_key_env and not api_key:
        return (
            SummaryDriverConfig(
                enabled=False,
                base_url=base_url,
                model=model,
                api_protocol=api_protocol,
                output_limit_parameter=output_limit_parameter,
                api_key_env=api_key_env,
                reasoning_allowance=reasoning_allowance,
                reason=f"credential {api_key_env} not available",
            ),
            "",
            task_name,
        )

    return (
        SummaryDriverConfig(
            enabled=True,
            base_url=base_url,
            model=model,
            api_protocol=api_protocol,
            output_limit_parameter=output_limit_parameter,
            api_key_env=api_key_env,
            reasoning_allowance=reasoning_allowance,
        ),
        api_key,
        task_name,
    )


# ------------------------------------------------------------------ Driver LLM call & parsing

def _build_episode_prompt(episode: Mapping[str, Any], *, task_name: str = "", prev_title: str = "") -> str:
    lines = [
        f"Task: {task_name or 'unknown'}",
        f"Episode #{episode.get('index')} | Lap: {episode.get('lap')} | Initial phase: {episode.get('phase')}",
        f"Time: {episode.get('started_at') or '-'} -> {episode.get('ended_at') or '-'} "
        f"(steps={episode.get('event_count')}, failed={episode.get('failed_count')}, folded_polls={episode.get('folded_polls')})",
    ]
    if prev_title:
        lines.append(f"Previous episode: {prev_title}")
    if episode.get("score"):
        sc = episode["score"]
        lines.append(
            f"Evaluation score in this episode: attempt #{sc.get('index')} "
            f"score={sc.get('score')} best={sc.get('best')} improved={sc.get('improved')} label={sc.get('label')}"
        )
    if episode.get("artifacts"):
        lines.append("Files/scripts touched: " + ", ".join(episode["artifacts"]))
    lines.append("Chronological steps:")
    for i, s in enumerate((episode.get("raw_steps") or [])[:24], start=1):
        status = f" [{s.get('status')}]" if s.get("status") else ""
        dur = f" ({s.get('duration_s')}s)" if s.get("duration_s") is not None else ""
        target = f" target={_clip(s.get('target'), 140)}" if s.get("target") else ""
        snip = f" note={_clip(s.get('snippet'), 200)}" if s.get("snippet") else ""
        lines.append(f"{i}. {s.get('kind')}/{s.get('name')}{status}{dur}{target}{snip}")
    return "\n".join(lines)


def _parse_summary_json(raw: str) -> dict[str, Any] | None:
    text = (raw or "").strip()
    if not text:
        return None
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
    except ValueError:
        return None
    if not isinstance(parsed, dict):
        return None
    title = _clip(parsed.get("title") or "", 120)
    summary = _clip(parsed.get("summary") or "", 360)
    if not title or not summary:
        return None
    raw_hl = parsed.get("highlights")
    highlights: list[str] = []
    if isinstance(raw_hl, list):
        for item in raw_hl:
            clipped = _clip(item, 140)
            if clipped:
                highlights.append(clipped)
            if len(highlights) >= 3:
                break
    phase = str(parsed.get("phase") or "").strip().lower()
    if phase not in ("observe", "change", "experiment", "layer"):
        phase = ""
    return {
        "title": title,
        "summary": summary,
        "highlights": highlights,
        "phase": phase,
    }


def call_driver_summarize(
    config: SummaryDriverConfig,
    api_key: str,
    episode: Mapping[str, Any],
    *,
    task_name: str = "",
    prev_title: str = "",
    secrets: Iterable[str] = (),
) -> dict[str, Any]:
    """Call the run's Driver API (unmetered) to semantically summarize one episode."""
    from multivac_rsi.agent_driver import AgentDriverSpec, OpenAICompatibleDriver

    spec = AgentDriverSpec(
        kind="openai_compatible",
        base_url=config.base_url,
        model=config.model,
        api_key_env=config.api_key_env,
        timeout_s=LLM_TIMEOUT_S,
        api_protocol=config.api_protocol,
        output_limit_parameter=config.output_limit_parameter,
        reasoning_allowance=min(config.reasoning_allowance, 1024),
        retry_attempts=2,
        retry_base_delay_s=0.5,
        retry_max_delay_s=2.0,
    )
    driver = OpenAICompatibleDriver(spec, api_key=api_key, budget=None, purpose="ui_semantic_summary")
    prompt = _build_episode_prompt(episode, task_name=task_name, prev_title=prev_title)
    reply = driver.complete(prompt, system=_SYSTEM_PROMPT, max_tokens=LLM_MAX_TOKENS)
    parsed = _parse_summary_json(reply)
    if parsed is None:
        raise ValueError("driver returned non-JSON semantic summary")
    all_secrets = set(secrets) | secret_values()
    if api_key:
        all_secrets.add(api_key)
    parsed["title"] = redact_text(parsed["title"], all_secrets)
    parsed["summary"] = redact_text(parsed["summary"], all_secrets)
    parsed["highlights"] = [redact_text(h, all_secrets) for h in parsed["highlights"]]
    parsed["model"] = config.model
    parsed["updated_at"] = time.time()
    return parsed


# ------------------------------------------------------------------ Co-located sidecar + fallback cache

def default_cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME")
    root = Path(base).expanduser() if base else (Path.home() / ".cache")
    return root / "multivac-rsi" / "semantic_summaries"


def sidecar_path(run_dir: Path) -> Path:
    """Append-only semantic summary log co-located beside ``monitor_trajectory.jsonl``."""
    return Path(run_dir) / SIDECAR_FILENAME


class SummaryCache:
    """Thread-safe persistent store backed by ``<run_dir>/monitor_semantic.jsonl``.

    Reads both the co-located ``<run_dir>/monitor_semantic.jsonl`` sidecar AND any
    legacy external cache entries under ``cache_dir``. Writes append directly to
    ``<run_dir>/monitor_semantic.jsonl`` when ``write_sidecar=True`` and ``run_dir``
    is writable, falling back cleanly to ``cache_dir`` if read-only.
    """

    def __init__(self, cache_dir: Path | None = None, *, write_sidecar: bool = True) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
        self.write_sidecar = write_sidecar
        self._lock = threading.Lock()
        self._mem: dict[str, dict[str, dict[str, Any]]] = {}
        self._sidecar_sig: dict[str, tuple[int, int]] = {}
        self._resolved: dict[str, str] = {}

    def _run_bucket_key(self, run_dir: Path) -> str:
        raw = str(run_dir)
        resolved = self._resolved.get(raw)
        if resolved is None:
            resolved = str(run_dir.resolve())
            self._resolved[raw] = resolved
        return hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:16]

    def _ext_file(self, bucket_key: str) -> Path:
        return self.cache_dir / f"{bucket_key}.json"

    def _stat_sidecar(self, run_dir: Path) -> tuple[int, int]:
        p = sidecar_path(run_dir)
        try:
            st = p.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return (0, 0)

    def _load_locked(self, run_dir: Path, bucket_key: str) -> dict[str, dict[str, Any]]:
        sig = self._stat_sidecar(run_dir)
        if bucket_key in self._mem and self._sidecar_sig.get(bucket_key) == sig:
            return self._mem[bucket_key]

        data: dict[str, dict[str, Any]] = {}
        loaded_from_ext = False
        ext = self._ext_file(bucket_key)
        if ext.is_file():
            try:
                loaded = json.loads(ext.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    for k, v in loaded.items():
                        if isinstance(k, str) and isinstance(v, dict):
                            data[k] = v
                            loaded_from_ext = True
            except (OSError, ValueError):
                pass

        sc = sidecar_path(run_dir)
        if sc.is_file():
            try:
                for line in sc.read_text(encoding="utf-8", errors="replace").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(rec, dict) and isinstance(rec.get("entry_key"), str):
                        data[rec["entry_key"]] = rec
            except OSError:
                pass
        elif loaded_from_ext and self.write_sidecar and run_dir.is_dir():
            # Migrate existing cached summaries into co-located monitor_semantic.jsonl once
            try:
                lines = []
                for k, v in data.items():
                    rec = {"schema": SCHEMA, "entry_key": k, **v}
                    lines.append(json.dumps(rec, ensure_ascii=False))
                if lines:
                    sc.write_text("\n".join(lines) + "\n", encoding="utf-8")
                    sig = self._stat_sidecar(run_dir)
            except OSError:
                pass

        self._mem[bucket_key] = data
        self._sidecar_sig[bucket_key] = sig
        return data

    def snapshot(self, run_dir: Path) -> dict[str, dict[str, Any]]:
        """Return a shallow copy of all cached entries for ``run_dir`` in one single stat."""
        bucket_key = self._run_bucket_key(run_dir)
        with self._lock:
            return dict(self._load_locked(run_dir, bucket_key))

    def get(self, run_dir: Path, entry_key: str) -> dict[str, Any] | None:
        bucket_key = self._run_bucket_key(run_dir)
        with self._lock:
            hit = self._load_locked(run_dir, bucket_key).get(entry_key)
            return dict(hit) if hit is not None else None

    def put(self, run_dir: Path, entry_key: str, value: dict[str, Any]) -> None:
        bucket_key = self._run_bucket_key(run_dir)
        record = {
            "schema": SCHEMA,
            "entry_key": entry_key,
            **dict(value),
        }
        with self._lock:
            store = self._load_locked(run_dir, bucket_key)
            store[entry_key] = record
            wrote_sidecar = False
            if self.write_sidecar and run_dir.is_dir():
                try:
                    sc = sidecar_path(run_dir)
                    with sc.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                    self._sidecar_sig[bucket_key] = self._stat_sidecar(run_dir)
                    wrote_sidecar = True
                except OSError:
                    wrote_sidecar = False
            if not wrote_sidecar:
                try:
                    self.cache_dir.mkdir(parents=True, exist_ok=True)
                    target = self._ext_file(bucket_key)
                    tmp = target.with_suffix(".json.tmp")
                    tmp.write_text(json.dumps(store, ensure_ascii=False, indent=2), encoding="utf-8")
                    tmp.replace(target)
                except OSError:
                    pass


def _sidecar_record(episode: Mapping[str, Any], summary_result: Mapping[str, Any]) -> dict[str, Any]:
    """Store full renderable episode metadata alongside the LLM summary in monitor_semantic.jsonl."""
    merged = {
        "episode_id": episode.get("episode_id"),
        "index": episode.get("index"),
        "lap": episode.get("lap"),
        "phase": summary_result.get("phase") or episode.get("phase") or "observe",
        "how_known": episode.get("how_known") or "unknown",
        "started_at": episode.get("started_at"),
        "ended_at": episode.get("ended_at"),
        "duration_s": episode.get("duration_s"),
        "event_count": episode.get("event_count"),
        "folded_polls": episode.get("folded_polls"),
        "failed_count": episode.get("failed_count"),
        "status": episode.get("status") or "ok",
        "score": episode.get("score"),
        "artifacts": episode.get("artifacts") or [],
        "raw_steps": episode.get("raw_steps") or [],
        "title": summary_result.get("title") or episode.get("title"),
        "summary": summary_result.get("summary") or episode.get("summary"),
        "highlights": summary_result.get("highlights") or episode.get("highlights") or [],
        "summarized_by": "driver_llm",
        "model": summary_result.get("model") or "",
        "updated_at": summary_result.get("updated_at") or time.time(),
    }
    return merged


# ------------------------------------------------------------------ Write-time Log Indexer (attached to TrajectoryJournal)

class SemanticLogIndexer:
    """Write-time non-blocking semantic indexer attached to a run's ``TrajectoryJournal``.

    As substantive events are appended to ``monitor_trajectory.jsonl``, triggers
    an asynchronous background pass that segments newly closed episodes and
    appends their Driver summaries directly to ``<run_dir>/monitor_semantic.jsonl``.
    """

    def __init__(
        self,
        run_dir: Path,
        *,
        summarizer: Callable[..., dict[str, Any]] = call_driver_summarize,
        min_interval_s: float = 30.0,
    ) -> None:
        self.run_dir = Path(run_dir)
        self._summarizer = summarizer
        self._min_interval_s = float(min_interval_s)
        self._cache = SummaryCache(write_sidecar=True)
        self._lock = threading.Lock()
        self._dirty = False
        self._running = False
        self._last_run = 0.0
        self._pending_events = 0

    def notify_event(self, event: str) -> None:
        """Called from ``TrajectoryJournal.append`` when a log line is written."""
        ev = str(event or "")
        if ev in POLL_GATE_NAMES or ev == "driver_unsigned_thinking_block":
            return
        milestone = ev in MILESTONE_GATE_NAMES or ev in (
            "submit", "evidence", "training_finished", "round_end", "attempt_scored",
        )
        now = time.monotonic()
        with self._lock:
            self._pending_events += 1
            if not milestone and self._pending_events < 6 and (now - self._last_run) < self._min_interval_s:
                return
            self._dirty = True
            if self._running:
                return
            self._running = True
            self._pending_events = 0

        thread = threading.Thread(
            target=self._drain, name=f"semantic-log-{self.run_dir.name[:16]}", daemon=True
        )
        thread.start()

    def _drain(self) -> None:
        try:
            while True:
                with self._lock:
                    if not self._dirty:
                        self._running = False
                        return
                    self._dirty = False
                    self._last_run = time.monotonic()
                self._index_once()
        except Exception:  # noqa: BLE001 - write-time indexer must never disturb run execution
            with self._lock:
                self._running = False

    def _index_once(self) -> None:
        config, api_key, task_name = resolve_driver_config(self.run_dir)
        if not config.enabled:
            return
        try:
            data = read_run(self.run_dir)
        except Exception:
            return
        rows = data.get("rows") or []
        if not rows:
            return
        episodes, _stats = segment_episodes(
            rows,
            run_key=str(self.run_dir.resolve()),
            chart_points=_chart_points_for_run(self.run_dir),
            is_live=True,
        )
        snap = self._cache.snapshot(self.run_dir)
        targets = episodes[:-1] if len(episodes) > 1 else episodes
        for idx, ep in enumerate(reversed(targets)):
            ekey = f"{ep['episode_id']}:{config.model}:{PROMPT_VERSION}"
            if ekey in snap:
                continue
            orig_idx = len(targets) - 1 - idx
            prev_title = targets[orig_idx - 1]["title"] if orig_idx > 0 else ""
            try:
                res = self._summarizer(config, api_key, ep, task_name=task_name, prev_title=prev_title)
                self._cache.put(self.run_dir, ekey, _sidecar_record(ep, res))
            except Exception:
                break


# ------------------------------------------------------------------ Console SemanticService (instant read + proactive watcher)

class SemanticService:
    """Fast cached semantic reader + proactive background indexer for the web console."""

    def __init__(
        self,
        *,
        cache_dir: Path | None = None,
        site_loader: Callable[[], Mapping[str, Any] | None] | None = None,
        summarizer: Callable[..., dict[str, Any]] = call_driver_summarize,
        max_workers: int = 3,
        write_sidecar: bool = True,
    ) -> None:
        self.cache = SummaryCache(cache_dir=cache_dir, write_sidecar=write_sidecar)
        self._site_loader = site_loader
        self._summarizer = summarizer
        self._lock = threading.Lock()
        self._closed = False
        self._in_flight: set[str] = set()
        self._in_flight_per_run: Counter[str] = Counter()
        self._failed: dict[str, tuple[float, str]] = {}
        self._tail_last_run: dict[str, float] = {}
        self._queue: deque[tuple[Path, str, str, SummaryDriverConfig, str, dict[str, Any], str, str]] = deque()
        self._queue_keys: set[str] = set()
        self._cond = threading.Condition(self._lock)
        # In-memory segmented episode cache: run_key -> (feed_gen, monotonic_ts, episodes, stats)
        self._seg_cache: dict[str, tuple[int, float, list[dict[str, Any]], dict[str, int]]] = {}
        # Chart points cache: run_key -> (monotonic_ts, points)
        self._chart_cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}
        # Driver config cache: run_key -> (monotonic_ts, config, api_key, task_name)
        self._drv_cache: dict[str, tuple[float, SummaryDriverConfig, str, str]] = {}
        self._resolved: dict[str, str] = {}
        self._workers: list[threading.Thread] = []
        for i in range(max(1, max_workers)):
            t = threading.Thread(target=self._worker_loop, name=f"semantic-ui-{i}", daemon=True)
            t.start()
            self._workers.append(t)
        self._watcher: threading.Thread | None = None
        self._watcher_stop = threading.Event()

    def close(self) -> None:
        self._watcher_stop.set()
        with self._cond:
            self._closed = True
            self._queue.clear()
            self._queue_keys.clear()
            self._cond.notify_all()

    def _run_key(self, run_dir: Path) -> str:
        raw = str(run_dir)
        hit = self._resolved.get(raw)
        if hit is None:
            hit = str(run_dir.resolve())
            self._resolved[raw] = hit
        return hit

    def _entry_key(self, episode_id: str, model: str) -> str:
        return f"{episode_id}:{model}:{PROMPT_VERSION}"

    def _load_site(self) -> Mapping[str, Any] | None:
        if self._site_loader is None:
            return None
        try:
            return self._site_loader()
        except Exception:
            return None

    def _resolve_driver_cached(self, run_dir: Path) -> tuple[SummaryDriverConfig, str, str]:
        key = self._run_key(run_dir)
        now = time.monotonic()
        with self._lock:
            hit = self._drv_cache.get(key)
            if hit is not None and (now - hit[0]) < 120.0:
                return hit[1], hit[2], hit[3]
        cfg, api_key, task_name = resolve_driver_config(run_dir, site=self._load_site())
        with self._lock:
            self._drv_cache[key] = (now, cfg, api_key, task_name)
        return cfg, api_key, task_name

    def _chart_cached(self, run_dir: Path) -> list[dict[str, Any]]:
        key = self._run_key(run_dir)
        now = time.monotonic()
        with self._lock:
            hit = self._chart_cache.get(key)
            if hit is not None and (now - hit[0]) < 60.0:
                return hit[1]
        pts = _chart_points_for_run(run_dir)
        with self._lock:
            self._chart_cache[key] = (now, pts)
        return pts

    def _enqueue(
        self,
        run_dir: Path,
        entry_key: str,
        config: SummaryDriverConfig,
        api_key: str,
        episode: dict[str, Any],
        task_name: str,
        prev_title: str,
        *,
        front: bool = True,
    ) -> bool:
        run_key = self._run_key(run_dir)
        with self._cond:
            if self._closed or entry_key in self._in_flight or entry_key in self._queue_keys:
                return False
            if self._in_flight_per_run[run_key] >= MAX_INFLIGHT_PER_RUN:
                return False
            prev_fail = self._failed.get(entry_key)
            if prev_fail is not None and (time.monotonic() - prev_fail[0]) < 120.0:
                return False
            item = (run_dir, run_key, entry_key, config, api_key, episode, task_name, prev_title)
            if front:
                self._queue.appendleft(item)
            else:
                self._queue.append(item)
            self._queue_keys.add(entry_key)
            self._in_flight_per_run[run_key] += 1
            self._cond.notify()
            return True

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._closed and not self._queue:
                    self._cond.wait()
                if self._closed:
                    return
                run_dir, run_key, entry_key, config, api_key, episode, task_name, prev_title = self._queue.popleft()
                self._queue_keys.discard(entry_key)
                self._in_flight.add(entry_key)
            try:
                result = self._summarizer(
                    config, api_key, episode, task_name=task_name, prev_title=prev_title,
                )
                self.cache.put(run_dir, entry_key, _sidecar_record(episode, result))
                with self._lock:
                    self._failed.pop(entry_key, None)
            except Exception as exc:  # noqa: BLE001
                all_secrets = secret_values()
                if api_key:
                    all_secrets = set(all_secrets) | {api_key}
                msg = redact_text(_clip(f"{type(exc).__name__}: {exc}", 160), all_secrets)
                with self._lock:
                    self._failed[entry_key] = (time.monotonic(), msg)
            finally:
                with self._lock:
                    self._in_flight.discard(entry_key)
                    if self._in_flight_per_run[run_key] > 0:
                        self._in_flight_per_run[run_key] -= 1

    def start_watcher(self, catalog: Any, *, interval_s: float = DEFAULT_WATCHER_INTERVAL_S) -> None:
        """Proactively index active runs in the background so UI reads hit pre-cached summaries."""
        with self._lock:
            if self._watcher is not None and self._watcher.is_alive():
                return
            self._watcher_stop.clear()

            def loop() -> None:
                if self._watcher_stop.wait(1.5):
                    return
                while not self._watcher_stop.is_set():
                    try:
                        self._watch_pass(catalog)
                    except Exception:
                        pass
                    if self._watcher_stop.wait(interval_s):
                        return

            self._watcher = threading.Thread(target=loop, name="semantic-watcher", daemon=True)
            self._watcher.start()

    def _watch_pass(self, catalog: Any) -> None:
        with catalog.lock:
            running_paths = list(catalog.running)
        if not running_paths:
            return
        from multivac_rsi.child_runs import discover_child_runs
        feeds = catalog.activity()
        for run_path in running_paths:
            targets = [run_path]
            try:
                children = discover_child_runs(run_path)
                if children:
                    deepest = max(children, key=lambda c: getattr(c, "depth", 0))
                    cpath = getattr(deepest, "path", None)
                    if cpath is not None:
                        targets.insert(0, Path(cpath))
            except Exception:
                pass
            for target in targets[:2]:
                feed = feeds.feed(target)
                # Pre-warm feed, segment cache, and background Driver summaries into monitor_semantic.jsonl
                self.build_view(target, feed, summarize=True, refresh=False, is_live=True, max_schedule=4, front=False)

    def _get_segmented(self, run_dir: Path, feed: Feed, *, is_live: bool) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, int]]:
        run_key = self._run_key(run_dir)
        now = time.monotonic()
        with self._lock:
            cached = self._seg_cache.get(run_key)
        # Fast-path 1: within 15s TTL (even if eval.status polls bumped feed.gen!), serve cached segmentation in <1ms!
        if cached is not None:
            cached_gen, cached_at, cached_eps, cached_stats = cached
            if (now - cached_at) < 15.0:
                return {"pending": False, "gen": cached_gen, "read_at": None}, [dict(ep) for ep in cached_eps], dict(cached_stats)
            delta = feed.answer(cached_gen)
            if (
                not delta.get("pending")
                and not delta.get("error")
                and delta.get("gen") == cached_gen
                and not delta.get("rows_upsert")
                and not delta.get("removed")
            ):
                with self._lock:
                    self._seg_cache[run_key] = (cached_gen, now, cached_eps, cached_stats)
                return delta, [dict(ep) for ep in cached_eps], dict(cached_stats)

        answer = feed.answer(0)
        if answer.get("pending") or answer.get("error"):
            return answer, [], {"total_raw_rows": 0, "folded_polls": 0, "episode_count": 0}

        upserts = answer.get("rows_upsert") or []
        raw_rows = [item["row"] for item in upserts if isinstance(item, Mapping) and "row" in item]
        row_ids = [str(item.get("id") or "") for item in upserts if isinstance(item, Mapping) and "row" in item]
        inferred = answer.get("inferred") or {}
        chart_points = self._chart_cached(run_dir)

        episodes, stats = segment_episodes(
            raw_rows,
            inferred,
            row_ids=row_ids,
            run_key=run_key,
            chart_points=chart_points,
            is_live=is_live,
        )
        gen = int(answer.get("gen") or 0)
        with self._lock:
            self._seg_cache[run_key] = (gen, now, [dict(ep) for ep in episodes], dict(stats))
        return answer, episodes, stats

    def _sidecar_episodes_instant(self, run_dir: Path, snap: Mapping[str, dict[str, Any]]) -> list[dict[str, Any]]:
        """Build an instant episode list directly from persisted monitor_semantic.jsonl while Feed warms up."""
        eps = [
            dict(rec) for rec in snap.values()
            if isinstance(rec, Mapping) and rec.get("episode_id") and rec.get("title") and rec.get("started_at")
        ]
        eps.sort(key=lambda e: (str(e.get("started_at") or ""), int(e.get("index") or 0)))
        for idx, ep in enumerate(eps, start=1):
            ep["index"] = idx
            ep.setdefault("summarized_by", "driver_llm")
        return eps

    def build_view(
        self,
        run_dir: Path,
        feed: Feed,
        *,
        summarize: bool = True,
        refresh: bool = False,
        is_live: bool = False,
        max_schedule: int = MAX_INFLIGHT_PER_RUN,
        limit: int | None = None,
        front: bool = True,
    ) -> dict[str, Any]:
        """Build the semantic episode view for ``run_dir`` with instant cached reads (<15ms warm)."""
        snap = self.cache.snapshot(run_dir)
        answer, episodes, stats = self._get_segmented(run_dir, feed, is_live=is_live)
        if answer.get("pending"):
            # Even while cold raw trace archives unzip, serve pre-persisted monitor_semantic.jsonl instantly!
            pre = self._sidecar_episodes_instant(run_dir, snap)
            if pre:
                total_pre = len(pre)
                returned_pre = pre[-limit:] if (limit is not None and limit > 0 and total_pre > limit) else pre
                return {
                    "schema": SCHEMA,
                    "pending": False,
                    "warming": True,
                    "read_at": answer.get("read_at"),
                    "total_raw_rows": sum(int(e.get("event_count") or 0) + int(e.get("folded_polls") or 0) for e in pre),
                    "folded_polls": sum(int(e.get("folded_polls") or 0) for e in pre),
                    "total_episodes": total_pre,
                    "truncated": len(returned_pre) < total_pre,
                    "episodes": returned_pre,
                    "llm": {"enabled": True, "cached": total_pre, "pending": 0, "failed": 0, "total": total_pre},
                }
            return {
                "schema": SCHEMA,
                "pending": True,
                "episodes": [],
                "total_episodes": 0,
                "total_raw_rows": 0,
                "folded_polls": 0,
                "read_at": answer.get("read_at"),
                "llm": {"enabled": False, "pending": 0, "cached": 0, "failed": 0},
            }
        if answer.get("error"):
            return {
                "schema": SCHEMA,
                "error": answer["error"],
                "episodes": [],
                "total_episodes": 0,
                "total_raw_rows": 0,
                "folded_polls": 0,
                "read_at": answer.get("read_at"),
                "llm": {"enabled": False, "pending": 0, "cached": 0, "failed": 0},
            }

        config, api_key, task_name = self._resolve_driver_cached(run_dir)

        cached_count = 0
        pending_count = 0
        failed_count = 0
        last_error = ""
        scheduled = 0

        for ep in episodes:
            if not config.model:
                continue
            ekey = self._entry_key(ep["episode_id"], config.model)
            hit = None if refresh else snap.get(ekey)
            if hit is not None:
                ep["title"] = hit.get("title") or ep["title"]
                ep["summary"] = hit.get("summary") or ep["summary"]
                if hit.get("highlights"):
                    ep["highlights"] = hit["highlights"]
                if hit.get("phase") in ("observe", "change", "experiment", "layer"):
                    ep["phase"] = hit["phase"]
                ep["summarized_by"] = "driver_llm"
                ep["summary_model"] = hit.get("model") or config.model
                cached_count += 1

        if summarize and config.enabled and episodes:
            now = time.monotonic()
            tail_key = self._run_key(run_dir)
            for rev_idx, ep in enumerate(reversed(episodes)):
                if ep["summarized_by"] == "driver_llm":
                    continue
                is_live_tail = is_live and rev_idx == 0
                if is_live_tail and not refresh:
                    with self._lock:
                        last_t = self._tail_last_run.get(tail_key, 0.0)
                    if (now - last_t) < LIVE_TAIL_RESUMMARIZE_COOLDOWN_S:
                        continue
                if scheduled >= max_schedule:
                    break
                ekey = self._entry_key(ep["episode_id"], config.model)
                orig_idx = len(episodes) - 1 - rev_idx
                prev_title = episodes[orig_idx - 1]["title"] if orig_idx > 0 else ""
                if self._enqueue(
                    run_dir, ekey, config, api_key, dict(ep), task_name, prev_title, front=front
                ):
                    scheduled += 1
                    if is_live_tail:
                        with self._lock:
                            self._tail_last_run[tail_key] = now

        with self._lock:
            for ep in episodes:
                if not config.model or ep["summarized_by"] == "driver_llm":
                    continue
                ekey = self._entry_key(ep["episode_id"], config.model)
                if ekey in self._in_flight or ekey in self._queue_keys:
                    pending_count += 1
                elif ekey in self._failed:
                    failed_count += 1
                    last_error = self._failed[ekey][1]

        total_eps = len(episodes)
        returned = episodes[-limit:] if (limit is not None and limit > 0 and len(episodes) > limit) else episodes

        return {
            "schema": SCHEMA,
            "pending": False,
            "read_at": answer.get("read_at"),
            "total_raw_rows": stats["total_raw_rows"],
            "folded_polls": stats["folded_polls"],
            "total_episodes": total_eps,
            "truncated": len(returned) < total_eps,
            "episodes": returned,
            "llm": {
                "enabled": config.enabled,
                "model": config.model,
                "protocol": config.api_protocol,
                "reason": config.reason,
                "cached": cached_count,
                "pending": pending_count,
                "failed": failed_count,
                "total": total_eps,
                "last_error": last_error,
            },
        }
