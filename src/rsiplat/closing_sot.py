"""Package-1 closing SoT contract (verification-side, no product side effects).

Dean hard rule (2026-09-24):
- ``*_close_loop.py`` / close-loop artifacts (incl. before→after scores) = pathway-only
- Package-1 closing SoT MUST include a harness main-agent trajectory
- Close-loop-only directories → FAIL / not closing
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

CLOSE_LOOP_SUMMARY_SCHEMA = "rsiplat.rsibench_gpqa_minicpm_close_loop.v1"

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
    """
    root = Path(path)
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
    """Required substrings in package-1 Dean docs (script ≠ closing; GPU via AgentGate)."""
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
        ),
        "opening_brief.md": (
            "pathway-only",
            "不算关单",
            "harness",
            "KeepGoal",
            "own-loop",
            "必须含 harness 轨迹",
            "AgentGate",
            "禁止外环",
        ),
        "RSIBENCH_GPQA_REAL_RUN_CHECKLIST.md": (
            "pathway-only",
            "不算包1关单",
            "harness",
            "KeepGoal",
            "own-loop",
            "无 harness 轨迹",
            "AgentGate",
            "禁外环代 submit",
        ),
    }


__all__ = [
    "CLOSE_LOOP_SUMMARY_SCHEMA",
    "ClosingSotVerdict",
    "assert_closing_sot_has_harness_trajectory",
    "assess_closing_sot",
    "detect_close_loop_artifacts",
    "has_harness_trajectory",
    "list_harness_trajectory_hits",
    "package_docs_closing_contract_phrases",
]
