"""Package-1 closing SoT contract (verification-side, no product side effects).

Dean hard rule (2026-09-24):
- ``*_close_loop.py`` / close-loop artifacts (incl. before→after scores) = pathway-only
- Package-1 closing SoT MUST include a harness main-agent trajectory
- Close-loop-only directories → FAIL / not closing
- Host answers / voided session ``t2-fe-rjob-f6f8011b`` → FAIL / not closing
- Closing evidence shape: worker-resident ``runner.main`` + gate_audit ``role=train``
  GPU≤1 + ``eval --kind weights`` (documented in pack docs; trajectory gate here)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

CLOSE_LOOP_SUMMARY_SCHEMA = "rsiplat.rsibench_gpqa_minicpm_close_loop.v1"

# Sessions whose Host-answers / driver_free_explore path is VOID for closing.
VOIDED_HOST_ANSWERS_SESSIONS = frozenset(
    {
        "t2-fe-rjob-f6f8011b",
    }
)

# Filenames that mark a pathway close_loop artifact dump (not closing SoT alone).
_CLOSE_LOOP_MARKER_FILES = frozenset(
    {
        "serve_heval_summary.json",
        "letter_empty_samples.json",
    }
)

# Relative path markers that count as harness main-agent trajectory evidence.
_HARNESS_TRAJECTORY_FILES = (
    ".rsi-harness",
    ".rsi/harness_attached",
    ".rsi/harness_generation",
    ".rsi/harness_config.json",
    "harness_trajectory.json",
    "harness_trajectory.jsonl",
    "harness_session.json",
    "harness_session.jsonl",
    "session_log.jsonl",
    "gate_audit.jsonl",
    "cycles.jsonl",
)

_HARNESS_TRAJECTORY_DIRS = (
    "harness",
)

_CLOSE_LOOP_SCRIPT_RE = re.compile(r".*_close_loop\.py$", re.IGNORECASE)


@dataclass(frozen=True)
class ClosingSotVerdict:
    """Result of assessing whether a directory can serve as package-1 closing SoT."""

    closing_eligible: bool
    reason: str
    has_close_loop_artifacts: bool
    has_harness_trajectory: bool

    @property
    def ok(self) -> bool:
        return self.closing_eligible


def _read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _looks_like_close_loop_summary(data: dict) -> bool:
    schema = str(data.get("schema") or "")
    if schema == CLOSE_LOOP_SUMMARY_SCHEMA:
        return True
    if schema.endswith("close_loop.v1") or "close_loop" in schema:
        return True
    # Heuristic: pathway close_loop dumps always carry before/after + mode.
    if "before_agg" in data and "after_agg" in data and data.get("mode") in {
        "serve_heval",
        "close_loop",
        "dry_run",
    }:
        return True
    return False


def detect_close_loop_artifacts(root: Path) -> bool:
    """True if ``root`` looks like a ``*_close_loop`` pathway artifact directory."""
    root = Path(root)
    if not root.is_dir():
        return False
    name = root.name.lower().replace("_", "-")
    if "close-loop" in name or name.endswith("closeloop"):
        return True
    for marker in _CLOSE_LOOP_MARKER_FILES:
        if (root / marker).is_file():
            return True
    summary = root / "summary.json"
    if summary.is_file():
        data = _read_json(summary)
        if data and _looks_like_close_loop_summary(data):
            return True
    return False


def close_loop_script_forbidden_as_closing_sot(path: Path | str) -> bool:
    """True when ``path`` is a ``*_close_loop.py`` script (never closing package SoT).

    Pathway scripts may exist for smoke; they MUST NOT be accepted as closing SoT.
    """
    p = Path(path)
    name = p.name
    if _CLOSE_LOOP_SCRIPT_RE.match(name):
        return True
    # Also treat the known pack1 pathway script by basename.
    if name == "rsibench_gpqa_minicpm_close_loop.py":
        return True
    return False


def is_voided_host_answers_session(session_id: str | None) -> bool:
    """True if ``session_id`` is a VOID Host-answers / driver_free_explore session."""
    if not session_id:
        return False
    return str(session_id).strip() in VOIDED_HOST_ANSWERS_SESSIONS


def detect_host_answers_proxy(root: Path) -> bool:
    """True if ``root`` looks like Host answers-proxy evidence (not worker-resident close).

    Heuristics (any → True):
    - voided session id mentioned in STATUS / PROGRESS / blocker
    - ``driver_free_explore*.py`` present
    - ``answers.json`` without gate_audit ``role=train`` / weights submit
    """
    root = Path(root)
    if not root.is_dir():
        return False

    for name in (
        "STATUS_NOW.md",
        "PROGRESS_SUMMARY.json",
        "agent_blocker.json",
        "session_boot.json",
        "CONNECT_SUMMARY.json",
    ):
        p = root / name
        if not p.is_file():
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for sid in VOIDED_HOST_ANSWERS_SESSIONS:
            if sid in text:
                return True
        if "driver_free_explore" in text and "answers" in text.lower():
            return True

    for p in root.glob("driver_free_explore*.py"):
        if p.is_file():
            return True

    answers = root / "answers.json"
    gate = root / "gate_audit.jsonl"
    if answers.is_file():
        if not gate.is_file():
            return True
        try:
            gtext = gate.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return True
        has_train = (
            '"role": "train"' in gtext
            or '"role":"train"' in gtext
            or "role=train" in gtext
        )
        has_weights = "kind" in gtext and "weights" in gtext
        # Host answers submit without train/weights → answers-proxy.
        if ("answers" in gtext or '"kind": "answers"' in gtext) and not (
            has_train and has_weights
        ):
            # answers-only trail without train role
            if not has_train:
                return True
    return False


def _gate_audit_has_eval_ops(path: Path) -> bool:
    """True if gate_audit.jsonl records observe / last-result style ops."""
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    needles = (
        "eval.last_result",
        "eval.last-result",
        "eval.task_view",
        "eval.submit_attempt",
        '"last_result"',
        "task_view",
    )
    return any(n in text for n in needles)


def _cycles_look_like_harness(path: Path) -> bool:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    needles = (
        '"execute_mode": "harness"',
        '"execute_mode":"harness"',
        "HarnessExecutor",
        "harness_attached",
        '"initiated_from"',
    )
    return any(n in text for n in needles)


def list_harness_trajectory_hits(root: Path) -> tuple[str, ...]:
    """Return relative paths under ``root`` that count as harness trajectory."""
    root = Path(root)
    if not root.is_dir():
        return ()
    hits: list[str] = []
    for rel in _HARNESS_TRAJECTORY_FILES:
        p = root / rel
        if not p.is_file():
            continue
        if rel == "gate_audit.jsonl" and not _gate_audit_has_eval_ops(p):
            continue
        if rel == "cycles.jsonl" and not _cycles_look_like_harness(p):
            continue
        hits.append(rel)
    for rel in _HARNESS_TRAJECTORY_DIRS:
        p = root / rel
        if p.is_dir() and any(p.iterdir()):
            hits.append(rel + "/")
    # Nested .rsi-harness (e.g. staged workspaces)
    for p in root.rglob(".rsi-harness"):
        if p.is_file():
            rel = str(p.relative_to(root)).replace("\\", "/")
            if rel not in hits:
                hits.append(rel)
    return tuple(hits)


def has_harness_trajectory(root: Path) -> bool:
    return bool(list_harness_trajectory_hits(root))


def assert_closing_sot_has_harness_trajectory(path: Path | str) -> bool:
    """Return True iff ``path`` contains harness trajectory suitable for closing SoT.

    Close-loop-only artifact directories return False (pathway-only ≠ closing).
    """
    return has_harness_trajectory(Path(path))


def assess_closing_sot(path: Path | str) -> ClosingSotVerdict:
    """Judge whether a directory may be treated as package-1 closing SoT.

    This checks the *harness-trajectory presence* contract only — it does **not**
    claim package-1 is closed. Scores from close_loop are never treated as closing.
    Host answers-proxy / voided sessions are never closing-eligible.
    """
    root = Path(path)

    # A ``*_close_loop.py`` path is never closing SoT (fold script check here).
    if root.is_file() and close_loop_script_forbidden_as_closing_sot(root):
        return ClosingSotVerdict(
            closing_eligible=False,
            reason=(
                "FAIL: *_close_loop.py is pathway-only — forbidden as closing package SoT"
            ),
            has_close_loop_artifacts=True,
            has_harness_trajectory=False,
        )

    if not root.exists():
        return ClosingSotVerdict(
            closing_eligible=False,
            reason="path does not exist",
            has_close_loop_artifacts=False,
            has_harness_trajectory=False,
        )
    if not root.is_dir():
        return ClosingSotVerdict(
            closing_eligible=False,
            reason="path is not a directory",
            has_close_loop_artifacts=False,
            has_harness_trajectory=False,
        )

    if detect_host_answers_proxy(root):
        return ClosingSotVerdict(
            closing_eligible=False,
            reason=(
                "FAIL: Host answers-proxy / voided session "
                f"({', '.join(sorted(VOIDED_HOST_ANSWERS_SESSIONS))}) — "
                "not package-1 closing SoT"
            ),
            has_close_loop_artifacts=detect_close_loop_artifacts(root),
            has_harness_trajectory=has_harness_trajectory(root),
        )

    close_only = detect_close_loop_artifacts(root)
    harness = has_harness_trajectory(root)

    if close_only and not harness:
        return ClosingSotVerdict(
            closing_eligible=False,
            reason=(
                "FAIL: close_loop / serve_heval artifacts only — pathway-only; "
                "package-1 closing SoT requires harness main-agent trajectory"
            ),
            has_close_loop_artifacts=True,
            has_harness_trajectory=False,
        )
    if not harness:
        return ClosingSotVerdict(
            closing_eligible=False,
            reason="FAIL: no harness trajectory / session log / eval last-result trail",
            has_close_loop_artifacts=close_only,
            has_harness_trajectory=False,
        )
    return ClosingSotVerdict(
        closing_eligible=True,
        reason=(
            "harness trajectory present (SoT trajectory gate only; "
            "not a package-1 closing claim)"
        ),
        has_close_loop_artifacts=close_only,
        has_harness_trajectory=True,
    )


def package_docs_closing_contract_phrases() -> dict[str, tuple[str, ...]]:
    """Required substrings in package-1 Dean docs (script ≠ closing; GPU via AgentGate).

    Worker-resident tip (DRAFT 2026-09-24 §5) — phrases taken from live pack1 docs:
    harness on agent_cpu/root_v2, forbid Host answers as closing, lease+--role train
    (not tools_missing false positive), void session f6f8011b + 作废.
    """
    # Shared tip §5 short needles (stable substrings present in STATUS/brief/checklist).
    tip = (
        "t2-fe-rjob-f6f8011b",
        "f6f8011b",
        "作废",
        "role=train",
        "--role train",
        "kind weights",
        "agent_cpu",
        "root_v2",
        "worker-resident",
        "Host answers",
        "train_orchestration_tools_missing",
    )
    return {
        "STATUS.md": (
            "pathway-only",
            "不算包1关单",
            "harness",
            "KeepGoal",
            "own-loop",
            "必须含 harness 轨迹",
            "AgentGate",
            "禁外环代 submit",
        )
        + tip,
        "opening_brief.md": (
            "pathway-only",
            "不算关单",
            "harness",
            "KeepGoal",
            "own-loop",
            "必须含 harness 轨迹",
            "AgentGate",
            "禁止外环",
        )
        + tip,
        "RSIBENCH_GPQA_REAL_RUN_CHECKLIST.md": (
            "pathway-only",
            "不算包1关单",
            "harness",
            "KeepGoal",
            "own-loop",
            "无 harness 轨迹",
            "AgentGate",
            "禁外环代 submit",
        )
        + tip,
    }


__all__ = [
    "CLOSE_LOOP_SUMMARY_SCHEMA",
    "ClosingSotVerdict",
    "VOIDED_HOST_ANSWERS_SESSIONS",
    "assert_closing_sot_has_harness_trajectory",
    "assess_closing_sot",
    "close_loop_script_forbidden_as_closing_sot",
    "detect_close_loop_artifacts",
    "detect_host_answers_proxy",
    "has_harness_trajectory",
    "is_voided_host_answers_session",
    "list_harness_trajectory_hits",
    "package_docs_closing_contract_phrases",
]
