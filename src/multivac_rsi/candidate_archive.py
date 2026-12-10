"""Objective candidate archive helpers: lineage DAG, safe checkout, dedup hints, replicate stats.

Pure-Core module with zero domain semantics and zero subjective frontier selection.
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any, Mapping, Sequence

from multivac_rsi.workspace_inputs import workspace_relative

RANKING_METRICS = frozenset({"score", "mean", "lcb"})


def normalize_parent_attempt_ids(raw: Any) -> tuple[str, ...]:
    """Validate and deduplicate optional parent_attempt_ids while preserving order."""
    if raw is None:
        return ()
    if isinstance(raw, str):
        items: Sequence[Any] = [part.strip() for part in raw.split(",") if part.strip()]
    elif isinstance(raw, (list, tuple)):
        items = raw
    else:
        raise ValueError("parent_attempt_ids must be a list of attempt IDs or comma-separated string")
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("each parent_attempt_id must be a non-empty string")
        aid = item.strip()
        if aid not in seen:
            seen.add(aid)
            out.append(aid)
    return tuple(out)


def normalize_branch_path(raw: Any) -> str:
    """Validate optional branch_path tag (empty string for single-branch runs)."""
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise ValueError("branch_path must be a string")
    cleaned = raw.strip()
    if len(cleaned) > 256 or ".." in cleaned or "\0" in cleaned:
        raise ValueError("invalid branch_path")
    return cleaned


def _record_artifact_sha(record: Any) -> str | None:
    ref = getattr(record, "candidate_ref", None)
    if isinstance(ref, Mapping):
        art = ref.get("artifact")
        if isinstance(art, Mapping) and isinstance(art.get("sha256"), str) and art["sha256"]:
            return art["sha256"]
    return None


def find_duplicate_output_of(
    history: Sequence[Any],
    *,
    payload_sha256: str | None,
    artifact_sha256: str | None = None,
    exclude_attempt_id: str | None = None,
) -> str | None:
    """Return the earliest prior attempt_id with identical payload/artifact digest, or None.

    Purely informational: never rejects or blocks submissions.
    """
    for item in history:
        aid = getattr(item, "attempt_id", None)
        if not aid or aid == exclude_attempt_id:
            continue
        if artifact_sha256:
            prior_art = _record_artifact_sha(item)
            if prior_art and prior_art == artifact_sha256:
                return str(aid)
        if payload_sha256 and getattr(item, "payload_sha256", None) == payload_sha256:
            return str(aid)
    return None


def compute_score_stats(
    replicates: Sequence[Mapping[str, Any]],
    *,
    lcb_z: float = 1.96,
    minimize: bool = False,
    pass_threshold: float | None = None,
    ranking_metric: str = "mean",
) -> dict[str, Any]:
    """Compute honest replicate statistics (mean, std, lcb, optional pass_at_k). Never takes max."""
    if ranking_metric not in RANKING_METRICS:
        raise ValueError(f"ranking_metric must be one of {sorted(RANKING_METRICS)}, got {ranking_metric!r}")
    vals: list[float] = []
    for rep in replicates:
        if not isinstance(rep, Mapping):
            continue
        val = rep.get("score")
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            vals.append(float(val))
    n = len(vals)
    if n == 0:
        return {
            "n_replicates": 0,
            "mean": None,
            "std": None,
            "lcb": None,
            "pass_at_k": None,
            "metric": ranking_metric,
            "effective_score": None,
        }
    mean = sum(vals) / n
    if n >= 2:
        var = sum((v - mean) ** 2 for v in vals) / (n - 1)
        std = math.sqrt(max(0.0, var))
        margin = float(lcb_z) * std / math.sqrt(n)
        # Conservative bound: lower bound when maximizing, upper bound when minimizing.
        lcb = mean + margin if minimize else mean - margin
    else:
        std = 0.0
        lcb = mean
    pass_at_k: float | None = None
    if pass_threshold is not None:
        passed = any((v <= pass_threshold if minimize else v >= pass_threshold) for v in vals)
        pass_at_k = 1.0 if passed else 0.0
    elif all(v in (0.0, 1.0) for v in vals):
        pass_at_k = 1.0 if any(v >= 1.0 for v in vals) else 0.0
    if ranking_metric == "lcb":
        effective = lcb
    elif ranking_metric == "score":
        effective = vals[-1]
    else:
        effective = mean
    return {
        "n_replicates": n,
        "mean": mean,
        "std": std,
        "lcb": lcb,
        "pass_at_k": pass_at_k,
        "metric": ranking_metric,
        "effective_score": effective,
    }


def list_candidates(
    history: Sequence[Any],
    scores: Mapping[str, float],
    *,
    replicates_by_attempt: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    duplicate_of_by_attempt: Mapping[str, str] | None = None,
    public_metrics_by_attempt: Mapping[str, Mapping[str, Any]] | None = None,
    minimize: bool = False,
    ranking_metric: str = "mean",
    limit: int | None = None,
    offset: int = 0,
) -> dict[str, Any]:
    """Return an objective, read-only listing of archived candidates and their lineage DAG."""
    reps_map = replicates_by_attempt or {}
    dup_map = duplicate_of_by_attempt or {}
    metrics_map = public_metrics_by_attempt or {}
    rows: list[dict[str, Any]] = []
    for item in history:
        aid = str(item.attempt_id)
        reps = list(reps_map.get(aid) or ())
        stats = (
            compute_score_stats(reps, minimize=minimize, ranking_metric=ranking_metric)
            if reps
            else None
        )
        art_sha = _record_artifact_sha(item)
        row: dict[str, Any] = {
            "attempt_id": aid,
            "parent_attempt_ids": list(getattr(item, "parent_attempt_ids", ()) or ()),
            "branch_path": str(getattr(item, "branch_path", "") or ""),
            "kind": str(item.kind),
            "score": scores.get(aid),
            "score_stats": stats,
            "public_metrics": dict(metrics_map[aid]) if aid in metrics_map else None,
            "duplicate_output_of": dup_map.get(aid),
            "changed_surface": str(item.changed_surface or ""),
            "rationale": str(item.rationale or ""),
            "digest": (art_sha or str(item.payload_sha256 or ""))[:16],
            "has_frozen_artifact": bool(item.candidate_ref),
        }
        rows.append(row)
    total = len(rows)
    start = max(0, int(offset or 0))
    sliced = rows[start:] if limit is None else rows[start : start + max(0, int(limit))]
    return {
        "total": total,
        "offset": start,
        "candidates": sliced,
    }


def _copy_no_symlinks(src: Path, dst: Path) -> tuple[int, int]:
    """Copy a file or directory tree without following or creating symlinks."""
    if src.is_symlink():
        raise ValueError(f"refusing to checkout symlink source: {src.name}")
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return 1, dst.stat().st_size
    if not src.is_dir():
        raise FileNotFoundError(f"frozen source missing: {src}")
    files = 0
    total_bytes = 0
    dst.mkdir(parents=True, exist_ok=True)
    for child in sorted(src.rglob("*")):
        if child.is_symlink():
            raise ValueError(f"refusing to checkout symlink inside frozen candidate: {child.name}")
        rel = child.relative_to(src)
        target = dst / rel
        if child.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif child.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(child, target)
            files += 1
            total_bytes += target.stat().st_size
    return files, total_bytes


def safe_checkout_frozen_candidate(
    *,
    attempt_id: str,
    dest_rel: str,
    workspace_root: Path,
    frozen_root: Path,
    record: Any,
    artifact_adapter: Any = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Safely materialize a frozen historical candidate into <workspace_root>/<dest_rel>.

    Guards against path traversal, absolute paths, and symlinks anywhere in source or destination.
    """
    rel = workspace_relative(dest_rel)
    root = Path(workspace_root).resolve(strict=True)
    dst = root / str(rel)
    cur = root
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError("checkout destination cannot traverse symlinks")
    if not dst.resolve(strict=False).is_relative_to(root):
        raise ValueError("checkout destination escapes workspace root")
    if dst.exists():
        if not overwrite:
            raise ValueError(f"checkout destination already exists: {rel.as_posix()} (pass overwrite=True to replace)")
        if dst.is_symlink():
            raise ValueError("checkout destination cannot be a symlink")
        if dst.is_dir():
            shutil.rmtree(dst)
        else:
            dst.unlink()

    # Locate materialized frozen candidate on disk, or restore via artifact_adapter into frozen_root.
    source_path: Path | None = None
    ref = getattr(record, "candidate_ref", None)
    if isinstance(ref, Mapping):
        fp = ref.get("frozen_path")
        if isinstance(fp, str) and fp and Path(fp).exists():
            source_path = Path(fp)
        elif artifact_adapter is not None and callable(getattr(artifact_adapter, "restore", None)):
            artifact = ref.get("artifact")
            if isinstance(artifact, Mapping):
                restore_dir = frozen_root / attempt_id
                restore_dir.mkdir(parents=True, exist_ok=True)
                payload_name = Path(str(getattr(record, "payload_path", None) or "candidate")).name
                restored = artifact_adapter.restore(
                    json.dumps(dict(artifact), sort_keys=True),
                    destination=restore_dir / payload_name,
                )
                if Path(restored).exists():
                    source_path = Path(restored)
    if source_path is None:
        candidate_dir = frozen_root / attempt_id
        if candidate_dir.is_dir():
            entries = sorted(candidate_dir.iterdir())
            source_path = entries[0] if len(entries) == 1 else candidate_dir
    if source_path is None or not source_path.exists():
        raise FileNotFoundError(f"no frozen artifact available for attempt {attempt_id!r}")

    files_copied, bytes_copied = _copy_no_symlinks(source_path, dst)
    return {
        "attempt_id": attempt_id,
        "dest": rel.as_posix(),
        "files_copied": files_copied,
        "bytes_copied": bytes_copied,
    }
