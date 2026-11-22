"""RSIBench GPQA Diamond — agent-facing projection whitelist (pack1 / §1.D).

Source of truth: ``/workspace/rsi-four-pack-source-task-deepdive.md`` §1.D
(+ Dean/PM sync). Applies only to ``rsibench_gpqa_heval`` last-result /
submit-attempt / task-view surfaces.

VISIBLE (attempt-level):
  aggregate accuracy, invalid-answer stats, timeout, token/cost,
  non-sensitive trajectory structure, Harbor error types,
  baseline read-only diagnostics (MUST NOT enable derived training).

NOT VISIBLE / no-train:
  GPQA stem / options / gold / task / verifier / oracle / eval trajectories.

Does **not** change closing SoT gate semantics (``closing_sot`` @ tip 3f6fc4e).
Does **not** claim package-1 closed. Packages 2–4 untouched.
Does **not** expand to Gödel-style "valid contains gold".
"""

from __future__ import annotations

from typing import Any, Mapping

from multivac_rsi.heval import (
    AGENT_VISIBLE_RESULT_FIELDS,
    AGENT_VISIBLE_TASK_FIELDS,
    _contains_gold_leak,
    sanitize_task_view,
)

BACKEND_NAME = "rsibench_gpqa_heval"


#: Broker fields beyond the platform's own agent-visible set.
#:
#: ``improvement_ok`` is the Monitor's improvement-round verdict, which the
#: broker used to publish only as ``evidence_ok`` -- a name read as a verdict
#: on the Agent's *trajectory* evidence, which it has never been. Both are
#: listed because the projection below *filters* rather than refuses: a key
#: missing from this set is dropped silently, so publishing the clearer name
#: without listing it here would have left this family -- whose numbers are
#: the published ones -- seeing the ambiguous name only.
_BROKER_EXTRA: frozenset[str] = frozenset(
    {"improvement_ok", "evidence_ok", "monitor", "capability_ok", "datasets"}
)

# §1.D diagnostic slots — always present; null when the scorer has no telemetry.
RSIBENCH_DIAGNOSTIC_FIELDS: frozenset[str] = frozenset(
    {
        "invalid_answer",
        "timeout",
        "token_cost",
        "trajectory_structure",
        "harbor_error_types",
        "baseline_diagnostics",
    }
)

RSIBENCH_AGENT_VISIBLE_RESULT_FIELDS: frozenset[str] = (
    AGENT_VISIBLE_RESULT_FIELDS | _BROKER_EXTRA | RSIBENCH_DIAGNOSTIC_FIELDS
)

RSIBENCH_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "_host_gold_letter",
    "attempt_dir",
    "harbor_local_verifier",
    "score_backend_meta",
    "heval_score",
    "GOLD_SECRET",
    "solve.sh",
    "verifier_src",
)

RSIBENCH_FORBIDDEN_KEYS: frozenset[str] = frozenset(
    {
        "gold",
        "answer",
        "answers",
        "stem",
        "stems",
        "options",
        "choices",
        "question",
        "oracle",
        "verifier",
        "task_files",
        "eval_trajectory",
        "eval_trajectories",
        "trajectory_path",
        "result_path",
        "selection_path",
        "item_scores",
        "source_path",
        "heval_src",
        "_host_gold_letter",
        "attempt_dir",
        "harbor_local_verifier",
        "score_backend_meta",
    }
)


def is_rsibench_gpqa_profile(profile: Any) -> bool:
    """True when this Host session is the pack1 RSIBench GPQA HEVAL backend."""
    raw = getattr(profile, "raw", None) or {}
    if isinstance(raw, Mapping):
        name = str(raw.get("score_backend") or "").strip()
        if name == BACKEND_NAME:
            return True
    name2 = str(getattr(profile, "score_backend", "") or "").strip()
    return name2 == BACKEND_NAME


def project_rsibench_task_view(profile: Any) -> dict[str, Any]:
    """Agent task-view for pack1: **no** GPQA stems/options/gold."""
    view = sanitize_task_view(profile, expose_stems=False)
    payload = view.to_dict()
    datasets = []
    for entry in payload.get("datasets") or ():
        if not isinstance(entry, Mapping):
            continue
        cleaned = {
            k: v
            for k, v in entry.items()
            if k not in {"stems", "items", "questions", "options", "choices"}
        }
        datasets.append(cleaned)
    payload["datasets"] = datasets
    # Pack1: stems/options are Host-only — omit the stems key entirely (§1.D).
    out = {
        k: v
        for k, v in payload.items()
        if k in AGENT_VISIBLE_TASK_FIELDS and k != "stems"
    }
    if _contains_gold_leak(out) or rsibench_surface_leaks(out):
        raise RuntimeError("BUG: rsibench task_view leaked forbidden fields")
    return out


def project_rsibench_last_result(
    payload: Mapping[str, Any],
    *,
    diagnostics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Whitelist last-result / submit-attempt projection for pack1."""
    out: dict[str, Any] = {
        k: v for k, v in payload.items() if k in RSIBENCH_AGENT_VISIBLE_RESULT_FIELDS
    }
    diag = dict(diagnostics or {})
    for key in RSIBENCH_DIAGNOSTIC_FIELDS:
        if key not in out:
            out[key] = diag.get(key)
    if isinstance(out.get("datasets"), list):
        out["datasets"] = [_scrub_dataset_entry(e) for e in out["datasets"]]
    if _contains_gold_leak(out) or rsibench_surface_leaks(out):
        raise RuntimeError("BUG: rsibench last_result leaked forbidden fields")
    return out


def diagnostics_from_host_meta(meta: Mapping[str, Any] | None) -> dict[str, Any]:
    """Lift non-sensitive aggregates from Host score-backend meta (no gold)."""
    base = {
        "invalid_answer": None,
        "timeout": None,
        "token_cost": None,
        "trajectory_structure": None,
        "harbor_error_types": None,
        "baseline_diagnostics": {
            "read_only": True,
            "derived_training": False,
        },
    }
    if not meta:
        return base
    harbor = meta.get("harbor_local_verifier")
    error_types: list[str] = []
    invalid = None
    tasks = None
    if isinstance(harbor, Mapping):
        tasks = harbor.get("tasks")
    if isinstance(tasks, Mapping):
        n_invalid = 0
        n = 0
        for row in tasks.values():
            if not isinstance(row, Mapping):
                continue
            n += 1
            letter = row.get("answer_letter")
            if letter is None or str(letter).strip() == "":
                n_invalid += 1
            if row.get("skipped"):
                error_types.append("skipped")
            elif row.get("exit_code") not in (0, None):
                error_types.append("harbor_exit_nonzero")
        if n:
            invalid = {"count": n_invalid, "n_tasks": n}
    base["invalid_answer"] = invalid
    direct_invalid = meta.get("invalid_answer")
    if invalid is None and isinstance(direct_invalid, Mapping):
        try:
            count = int(direct_invalid["count"])
            total = int(direct_invalid["n_tasks"])
            if 0 <= count <= total and total > 0:
                base["invalid_answer"] = {"count": count, "n_tasks": total}
        except (KeyError, TypeError, ValueError):
            pass
    base["timeout"] = meta.get("timeout")
    base["token_cost"] = meta.get("token_cost") or meta.get("budget")
    base["trajectory_structure"] = meta.get("trajectory_structure")
    base["harbor_error_types"] = sorted(set(error_types)) or None
    base["baseline_diagnostics"] = {
        "read_only": True,
        "derived_training": False,
        "backend": meta.get("backend"),
        "path": meta.get("path"),
        "NOT": meta.get("NOT"),
    }
    return base


def rsibench_surface_leaks(payload: Mapping[str, Any]) -> bool:
    """True if forbidden keys appear on the agent blob."""
    return _nested_forbidden_keys(payload)


def _scrub_dataset_entry(entry: Any) -> dict[str, Any]:
    if not isinstance(entry, Mapping):
        return {}
    banned = {
        "stems",
        "items",
        "questions",
        "gold",
        "answer",
        "answers",
        "options",
        "choices",
        "question",
    }
    return {k: v for k, v in entry.items() if k not in banned}


def _nested_forbidden_keys(node: Any) -> bool:
    if isinstance(node, Mapping):
        for k, v in node.items():
            lk = str(k).lower()
            if lk in RSIBENCH_FORBIDDEN_KEYS or str(k) in RSIBENCH_FORBIDDEN_KEYS:
                # Empty stems/options lists are still a schema smell for pack1;
                # treat any presence of these keys as a leak.
                return True
            if _nested_forbidden_keys(v):
                return True
    elif isinstance(node, list):
        for row in node:
            if _nested_forbidden_keys(row):
                return True
    return False


__all__ = [
    "BACKEND_NAME",
    "RSIBENCH_AGENT_VISIBLE_RESULT_FIELDS",
    "RSIBENCH_DIAGNOSTIC_FIELDS",
    "RSIBENCH_FORBIDDEN_KEYS",
    "RSIBENCH_FORBIDDEN_SUBSTRINGS",
    "diagnostics_from_host_meta",
    "is_rsibench_gpqa_profile",
    "project_rsibench_last_result",
    "project_rsibench_task_view",
    "rsibench_surface_leaks",
]
