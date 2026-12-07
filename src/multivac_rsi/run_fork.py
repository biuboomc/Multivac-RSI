"""In-place run resume preparation and read-only fork creation after attempt K.

This module implements Layer 2 resume/fork semantics:

* :func:`validate_resume_vs_fork_mode` enforces the guardrail that rolling back
  to an earlier attempt ``K < latest`` must NEVER mutate a run in-place and must
  use ``--fork-from <run_dir> --after-attempt <K> --into <new_run_dir>``.
* :func:`prepare_in_place_resume` checks ownership via :mod:`multivac_rsi.run_takeover`,
  validates resumability via :mod:`multivac_rsi.run_resumability`, writes off
  unresumable in-flight attempts into ``heval/attempt_disposition.jsonl`` with
  ``reason="abandoned_on_resume"`` (burning IDs without deducting quota),
  optionally reclaims dead leases, records downtime-excluded ``budget.resume``
  accounting idempotently into ``ledger.jsonl`` and ``control/resume_history.jsonl``,
  and resolves the latest attempt checkpoint.
* :func:`create_forked_run` creates a brand-new run directory forked after any
  completed attempt ``K`` while leaving ``source_run_dir`` strictly untouched
  (read-only).
"""
from __future__ import annotations

import copy
import json
import math
import os
import shutil
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from multivac_rsi import attempt_disposition, legacy_identifiers
from multivac_rsi.budget import (
    Ledger,
    LedgerEntry,
    LedgerKind,
    resume_adjustments_from_ledger,
)
from multivac_rsi.eval_broker import trim_broker_state_after_attempt
from multivac_rsi.run_resumability import BLOCKED, inspect_run
from multivac_rsi.run_takeover import (
    HISTORY_FILE as RESUME_HISTORY_REL,
    OwnershipRefused,
    _owner_document,
    _owner_path,
    owner_verdict,
)

FORK_LINEAGE_REL = "control/fork_lineage.json"
FORK_LINEAGE_SCHEMA = "multivac_rsi.fork_lineage.v1"
FORK_CHECKPOINT_REL = "control/fork_checkpoint.json"
FORK_CHECKPOINT_SCHEMA = "multivac_rsi.fork_checkpoint.v1"


# ---------------------------------------------------------------------- helpers
def _validate_extensions(
    extend_wall_hours: float | None,
    extend_attempts: int | None,
) -> tuple[float | None, int | None]:
    extend_wall_s: float | None = None
    if extend_wall_hours is not None:
        if (
            type(extend_wall_hours) not in (int, float)
            or not math.isfinite(extend_wall_hours)
            or extend_wall_hours < 0
        ):
            raise ValueError("extend_wall_hours must be a finite nonnegative number")
        extend_wall_s = float(extend_wall_hours) * 3600.0
    ext_att: int | None = None
    if extend_attempts is not None:
        if type(extend_attempts) is not int or extend_attempts < 0:
            raise ValueError("extend_attempts must be a nonnegative integer")
        ext_att = int(extend_attempts)
    return extend_wall_s, ext_att


def _read_json_file(path: Path, *, label: str) -> dict[str, Any]:
    if path.is_symlink():
        raise ValueError(f"{label} cannot be a symlink: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"{label} is missing: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{label} must be a JSON object: {path}")
    return raw


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def _append_resume_history(run_dir: Path, entry: Mapping[str, Any]) -> None:
    path = run_dir / RESUME_HISTORY_REL
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell():
            stream.seek(stream.tell() - 1)
            if stream.read(1) != "\n":
                stream.write("\n")
        stream.write(json.dumps(dict(entry), ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _read_resume_history(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / RESUME_HISTORY_REL
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    except (OSError, UnicodeError):
        return []
    return rows


def _completed_history_ids(run_dir: Path) -> list[str]:
    state_path = run_dir / "heval" / "broker_state.json"
    if not state_path.is_file() or state_path.is_symlink():
        return []
    raw = _read_json_file(state_path, label="heval/broker_state.json")
    if legacy_identifiers.current(raw.get("schema")) != "multivac_rsi.eval_broker_state.v2":
        raise ValueError("unsupported broker state schema")
    history = raw.get("history")
    if not isinstance(history, list):
        raise ValueError("broker state history must be a list")
    return [
        str(item["attempt_id"])
        for item in history
        if isinstance(item, Mapping) and isinstance(item.get("attempt_id"), str)
    ]


def _read_run_identity(run_dir: Path) -> tuple[str, str, str]:
    """Return ``(run_id, harness, session_id)`` from run metadata without mutating."""
    run_id = run_dir.name
    harness = ""
    session_id = ""
    spec_path = run_dir / "task_spec.json"
    if spec_path.is_file() and not spec_path.is_symlink():
        try:
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            if isinstance(spec, Mapping) and isinstance(spec.get("run_id"), str) and spec["run_id"].strip():
                run_id = str(spec["run_id"])
        except (OSError, ValueError):
            pass
    cfg_path = run_dir / "control" / "run_config.json"
    if cfg_path.is_file() and not cfg_path.is_symlink():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            agent = cfg.get("agent") if isinstance(cfg, Mapping) else None
            if isinstance(agent, Mapping):
                if isinstance(agent.get("harness"), str):
                    harness = str(agent["harness"])
                if isinstance(agent.get("session_id"), str):
                    session_id = str(agent["session_id"])
        except (OSError, ValueError):
            pass
    return run_id, harness, session_id


def _last_activity_wall(run_dir: Path, ledger: Ledger | None) -> float | None:
    """Compute the latest wall-clock activity timestamp from ledger and owner heartbeat."""
    timestamps: list[float] = []
    if ledger is not None:
        for entry in ledger:
            timestamps.append(float(entry.ts))
            if entry.kind == LedgerKind.NOTE and isinstance(entry.data, Mapping):
                if entry.ref == "budget.start" and type(entry.data.get("started_at_wall")) in (int, float):
                    timestamps.append(float(entry.data["started_at_wall"]))
                elif entry.ref == "budget.resume" and type(entry.data.get("resumed_at_wall")) in (int, float):
                    timestamps.append(float(entry.data["resumed_at_wall"]))
    owner_path = _owner_path(run_dir)
    if owner_path.is_file() and not owner_path.is_symlink():
        try:
            owner = json.loads(owner_path.read_text(encoding="utf-8"))
            if isinstance(owner, Mapping):
                for key in ("heartbeat_at_wall", "released_at_wall", "started_at_wall"):
                    val = owner.get(key)
                    if type(val) in (int, float) and math.isfinite(val) and val >= 0:
                        timestamps.append(float(val))
        except (OSError, ValueError):
            pass
    return max(timestamps) if timestamps else None


def _resolve_attempt_checkpoint(
    run_dir: Path,
    attempt_id: str | None,
    *,
    harness: str = "",
    session_id: str = "",
) -> dict[str, Any] | None:
    """Resolve an attempt checkpoint via ``attempt_checkpoint`` when installed, else fallback."""
    if not attempt_id:
        return None
    try:
        from multivac_rsi import attempt_checkpoint as ac_mod
    except ImportError:
        ac_mod = None

    if ac_mod is not None:
        load_fn = getattr(ac_mod, "load_attempt_checkpoint", None)
        if callable(load_fn):
            try:
                loaded = load_fn(run_dir, attempt_id)
                if isinstance(loaded, Mapping):
                    return {"source": "attempt_checkpoint", "attempt_id": attempt_id, **dict(loaded)}
            except (FileNotFoundError, KeyError, ValueError, OSError):
                pass
        synth_fn = getattr(ac_mod, "synthesize_attempt_checkpoint_from_legacy", None)
        if callable(synth_fn):
            try:
                synthesized = synth_fn(
                    run_dir,
                    after_attempt=attempt_id,
                    harness=harness or None,
                    session_id=session_id or None,
                )
                if isinstance(synthesized, Mapping):
                    return {"source": "legacy_synthesized", "attempt_id": attempt_id, **dict(synthesized)}
            except (FileNotFoundError, KeyError, ValueError, OSError):
                pass

    frozen_candidate = run_dir / "heval" / "frozen_candidates" / attempt_id
    native_snap = run_dir / "agent_process" / "native_checkpoint" / "native_checkpoint_snapshot.tar.gz"
    native_final = run_dir / "agent_process" / "native_checkpoint" / "native_checkpoint.tar.gz"
    evidence_snap = run_dir / "agent_process" / "native_trace" / "session_evidence_snapshot.tar.gz"
    session_archive = (
        str(native_snap)
        if native_snap.is_file() and not native_snap.is_symlink()
        else str(native_final)
        if native_final.is_file() and not native_final.is_symlink()
        else str(evidence_snap)
        if evidence_snap.is_file() and not evidence_snap.is_symlink()
        else None
    )
    return {
        "source": "fallback",
        "attempt_id": attempt_id,
        "harness": harness or None,
        "session_id": session_id or None,
        "frozen_candidate_path": str(frozen_candidate) if frozen_candidate.exists() else None,
        "session_archive": session_archive,
    }


def _rewrite_paths(obj: Any, source_prefixes: tuple[str, ...], target_prefix: str) -> Any:
    """Recursively rewrite string paths rooted at any of ``source_prefixes`` to ``target_prefix``."""
    if isinstance(obj, str):
        for prefix in source_prefixes:
            if obj == prefix:
                return target_prefix
            if obj.startswith(prefix + os.sep):
                return target_prefix + obj[len(prefix) :]
        return obj
    if isinstance(obj, list):
        return [_rewrite_paths(item, source_prefixes, target_prefix) for item in obj]
    if isinstance(obj, dict):
        return {k: _rewrite_paths(v, source_prefixes, target_prefix) for k, v in obj.items()}
    return obj


def _merge_patch(base: Any, patch: Any) -> Any:
    """Apply an RFC 7396 JSON merge patch without mutating ``base``."""
    if not isinstance(patch, Mapping):
        return copy.deepcopy(patch)
    result = copy.deepcopy(dict(base)) if isinstance(base, Mapping) else {}
    for key, value in patch.items():
        if value is None:
            result.pop(key, None)
        elif isinstance(value, Mapping):
            result[key] = _merge_patch(result.get(key), value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _safe_copy_path(src: Path, dst: Path, *, source_root: Path) -> bool:
    """Copy a file or directory from ``src`` to ``dst`` refusing symlinks escaping ``source_root``."""
    if not src.exists() and not src.is_symlink():
        return False
    if src.is_symlink():
        if not _is_within(src, source_root):
            raise ValueError(f"refusing to copy symlink escaping source run: {src}")
    if src.is_dir():
        dst.mkdir(parents=True, exist_ok=True)
        for item in sorted(src.iterdir()):
            _safe_copy_path(item, dst / item.name, source_root=source_root)
        return True
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return True
    return False


def _attempt_cutoff_ts(source_run_dir: Path, after_attempt: str) -> float | None:
    """Find the completion timestamp of ``after_attempt`` from evaluation receipts or trajectory."""
    backend_state = source_run_dir / "heval" / "evaluation_runs" / after_attempt / "backend_state.json"
    if backend_state.is_file() and not backend_state.is_symlink():
        try:
            doc = json.loads(backend_state.read_text(encoding="utf-8"))
            if isinstance(doc, Mapping):
                ended = doc.get("ended_at")
                if type(ended) in (int, float) and math.isfinite(ended) and ended > 0:
                    return float(ended)
        except (OSError, ValueError):
            pass
    traj = source_run_dir / "monitor_trajectory.jsonl"
    if traj.is_file() and not traj.is_symlink():
        try:
            for line in traj.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if (
                    isinstance(row, Mapping)
                    and row.get("event") == "submit"
                    and row.get("attempt_id") == after_attempt
                ):
                    ts = row.get("ts") or row.get("at_wall")
                    if type(ts) in (int, float) and math.isfinite(ts) and ts > 0:
                        return float(ts)
        except (OSError, UnicodeError):
            pass
    return None


def _copy_ledger_prefix(
    source_run_dir: Path,
    target_run_dir: Path,
    *,
    after_attempt: str,
    is_latest: bool,
    cutoff_line_count: int | None = None,
) -> float | None:
    """Copy a clean valid JSONL prefix of ``ledger.jsonl`` into ``target_run_dir``.

    Returns the last copied entry timestamp (or ``None`` if no source ledger).
    """
    src_ledger = source_run_dir / "ledger.jsonl"
    if not src_ledger.is_file() or src_ledger.is_symlink():
        return None
    cutoff_ts = None if is_latest else _attempt_cutoff_ts(source_run_dir, after_attempt)
    kept_lines: list[str] = []
    last_ts: float | None = None
    raw_lines = src_ledger.read_text(encoding="utf-8").splitlines()
    for idx, line in enumerate(raw_lines, 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            if not isinstance(raw, dict) or "kind" not in raw or "ts" not in raw:
                continue
            ts_val = raw["ts"]
            if type(ts_val) not in (int, float) or not math.isfinite(ts_val) or ts_val < 0:
                continue
            ts = float(ts_val)
        except ValueError:
            # Drop any torn trailing line cleanly.
            break
        if cutoff_line_count is not None and idx > cutoff_line_count:
            break
        if (
            cutoff_ts is not None
            and ts > cutoff_ts
            and not (raw.get("kind") == LedgerKind.NOTE.value and raw.get("ref") == "budget.start")
        ):
            break
        kept_lines.append(line)
        if last_ts is None or ts > last_ts:
            last_ts = ts
    dst_ledger = target_run_dir / "ledger.jsonl"
    dst_ledger.parent.mkdir(parents=True, exist_ok=True)
    with dst_ledger.open("w", encoding="utf-8") as stream:
        for line in kept_lines:
            stream.write(line + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return last_ts


def _apply_fork_config_extensions(
    config: dict[str, Any],
    *,
    source_run_dir: Path,
    extend_wall_s: float | None,
    extend_attempts: int | None,
) -> tuple[bool, bool]:
    """Apply wall/attempt extensions to a forked ``run_config.json`` when overrides are present.

    Returns ``(wall_applied_in_config, attempts_applied_in_config)`` so callers
    avoid double-counting extensions in both config and ``budget.resume``.
    """
    wall_applied = False
    attempts_applied = False
    task_setup = config.get("task_setup")
    if not isinstance(task_setup, dict):
        return False, False
    options = task_setup.setdefault("options", {})
    if not isinstance(options, dict):
        return False, False
    overrides = options.setdefault("overrides", {})
    if not isinstance(overrides, dict):
        return False, False

    spec_data: dict[str, Any] = {}
    spec_path = source_run_dir / "task_spec.json"
    if spec_path.is_file() and not spec_path.is_symlink():
        try:
            raw_spec = json.loads(spec_path.read_text(encoding="utf-8"))
            if isinstance(raw_spec, dict):
                spec_data = raw_spec
        except (OSError, ValueError):
            pass

    if extend_wall_s is not None and extend_wall_s > 0:
        budget_ovr = overrides.get("budget")
        if isinstance(budget_ovr, dict) and type(budget_ovr.get("wall_s")) in (int, float):
            budget_ovr["wall_s"] = float(budget_ovr["wall_s"]) + extend_wall_s
            wall_applied = True
        elif isinstance(spec_data.get("budget"), Mapping) and type(spec_data["budget"].get("wall_s")) in (int, float):
            if not isinstance(budget_ovr, dict):
                budget_ovr = {}
                overrides["budget"] = budget_ovr
            budget_ovr["wall_s"] = float(spec_data["budget"]["wall_s"]) + extend_wall_s
            wall_applied = True

    if extend_attempts is not None and extend_attempts > 0:
        stop_key = "iteration_stop" if "iteration_stop" in overrides else ("stop" if "stop" in overrides else None)
        if stop_key is not None and isinstance(overrides.get(stop_key), dict):
            stop_ovr = overrides[stop_key]
            if type(stop_ovr.get("max_attempts")) is int:
                stop_ovr["max_attempts"] = int(stop_ovr["max_attempts"]) + extend_attempts
                attempts_applied = True
        else:
            extra = spec_data.get("extra") if isinstance(spec_data.get("extra"), Mapping) else {}
            declared_stop = extra.get("iteration_stop") if isinstance(extra, Mapping) else None
            if isinstance(declared_stop, Mapping) and type(declared_stop.get("max_attempts")) is int:
                new_stop = copy.deepcopy(dict(declared_stop))
                new_stop["max_attempts"] = int(new_stop["max_attempts"]) + extend_attempts
                overrides["iteration_stop"] = new_stop
                attempts_applied = True

    return wall_applied, attempts_applied


# ------------------------------------------------------------------- public API
def validate_resume_vs_fork_mode(
    run_dir: str | Path,
    *,
    after_attempt: str | None = None,
    target_run_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Enforce resume vs fork policy: never roll back a run in-place.

    * In-place resume (``target_run_dir is None``) may only continue from the
      latest completed attempt (or omit ``after_attempt``). Passing an earlier
      ``after_attempt`` raises :class:`ValueError` instructing the caller to use
      ``--fork-from <run_dir> --after-attempt <attempt_id> --into <new_run_dir>``.
    * Fork mode (``target_run_dir is not None``) requires a distinct
      ``target_run_dir`` outside ``run_dir`` and a valid completed
      ``after_attempt``.
    """
    source = Path(run_dir)
    if source.is_symlink() or not source.is_dir():
        raise ValueError(f"source run directory does not exist: {source}")
    history = _completed_history_ids(source)
    latest_attempt = history[-1] if history else None

    if target_run_dir is None:
        if after_attempt is not None:
            if not isinstance(after_attempt, str) or not after_attempt.strip():
                raise ValueError("after_attempt must be a nonempty attempt id")
            if latest_attempt is None or after_attempt != latest_attempt:
                if after_attempt in history:
                    raise ValueError(
                        f"refusing in-place rollback to earlier attempt {after_attempt!r} "
                        f"(latest completed attempt is {latest_attempt!r}); "
                        f"use --fork-from {source} --after-attempt {after_attempt} --into <new_run_dir> "
                        "to branch into a new run directory without mutating history"
                    )
                raise ValueError(
                    f"attempt {after_attempt!r} is not the latest completed attempt of {source} "
                    f"(latest={latest_attempt!r}); use --fork-from {source} --after-attempt <attempt_id> "
                    "--into <new_run_dir> to fork from a completed attempt"
                )
        return {
            "mode": "in_place_resume",
            "run_dir": str(source),
            "latest_attempt": latest_attempt,
            "after_attempt": after_attempt,
            "completed_attempts": len(history),
        }

    target = Path(target_run_dir)
    if target.is_symlink():
        raise ValueError(f"target fork directory cannot be a symlink: {target}")
    if target.resolve() == source.resolve() or _is_within(target, source):
        raise ValueError(
            f"target directory {target} must be a distinct directory outside source run {source}"
        )
    if after_attempt is None or not isinstance(after_attempt, str) or not after_attempt.strip():
        raise ValueError("--fork-from requires --after-attempt <attempt_id>")
    if after_attempt not in history:
        raise ValueError(
            f"attempt {after_attempt!r} not found in completed broker history of {source}"
        )
    return {
        "mode": "fork",
        "run_dir": str(source),
        "target_run_dir": str(target),
        "latest_attempt": latest_attempt,
        "after_attempt": after_attempt,
        "completed_attempts": len(history),
    }


def prepare_in_place_resume(
    run_dir: str | Path,
    *,
    force_takeover: bool = False,
    extend_wall_hours: float | None = None,
    extend_attempts: int | None = None,
    now_wall: float | None = None,
    reclaim_backend: Any = None,
    resume_episode_id: str | None = None,
    check_only: bool = False,
) -> dict[str, Any]:
    """Validate and prepare an interrupted run directory for safe in-place resume.

    1. Checks run ownership via :func:`multivac_rsi.run_takeover.owner_verdict`
       (refuses live owners unless ``force_takeover=True`` where permitted).
    2. Inspects resumability via :func:`multivac_rsi.run_resumability.inspect_run`.
    3. Records unresumable in-flight / orphaned / burned attempts into
       ``heval/attempt_disposition.jsonl`` with ``reason="abandoned_on_resume"``
       so their IDs stay burned without deducting from ``max_attempts``.
    4. Optionally reclaims dead compute leases when ``reclaim_backend`` is given.
    5. Computes downtime ``paused_wall_s`` and idempotently appends a
       ``budget.resume`` ledger note + ``run_resumed`` entry to
       ``control/resume_history.jsonl``.
    6. Resolves the latest completed attempt checkpoint (lazily delegating to
       ``attempt_checkpoint`` when available).

    When ``check_only=True``, performs every check without mutating disk.
    """
    root = Path(run_dir)
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"run directory does not exist: {root}")
    extend_wall_s, ext_attempts = _validate_extensions(extend_wall_hours, extend_attempts)
    if resume_episode_id is not None and (
        not isinstance(resume_episode_id, str) or not resume_episode_id.strip() or len(resume_episode_id) > 200
    ):
        raise ValueError("resume_episode_id must be a bounded nonempty string")

    # 1. Ownership check (same unreadable-record safeguard as claim_ownership).
    if _owner_path(root).exists():
        try:
            _owner_document(root)
        except (OSError, ValueError) as exc:
            raise OwnershipRefused(
                f"this run directory has an unreadable ownership record ({type(exc).__name__}); refusing resume"
            ) from exc
    verdict = owner_verdict(root, force=bool(force_takeover))
    if verdict.get("owned"):
        raise OwnershipRefused(
            f"another controller owns this run directory ({verdict.get('reason')}); "
            f"its heartbeat is {verdict.get('heartbeat_age_s')} s old"
        )

    # 2. Resumability inspection.
    resumability = inspect_run(root)
    blockers = [
        facet
        for facet in resumability.blockers
        if not (force_takeover and facet.name == "ownership" and not verdict.get("owned"))
    ]
    if blockers:
        detail = "; ".join(f"{f.name} ({f.reason})" for f in blockers)
        raise ValueError(f"run cannot be resumed: {detail}")

    # 3. Identify unresumable attempts to write off as abandoned_on_resume.
    heval_dir = root / "heval"
    already_written_off = attempt_disposition.written_off(heval_dir)
    to_abandon = [
        item
        for item in resumability.attempts
        if item.disposition in attempt_disposition.WRITTEN_OFF and item.attempt_id not in already_written_off
    ]
    history_rows = _read_resume_history(root)
    prior_resumes = [row for row in history_rows if row.get("event") == "run_resumed"]
    max_disp_seq = max((int(e.get("resume_seq", 0)) for e in attempt_disposition.entries(heval_dir)), default=0)
    resume_seq = max(len(prior_resumes), max_disp_seq) + 1
    abandoned_ids = [item.attempt_id for item in to_abandon]
    if to_abandon and not check_only:
        attempt_disposition.record(
            heval_dir,
            [
                {
                    "attempt_id": item.attempt_id,
                    "disposition": item.disposition,
                    "reason": "abandoned_on_resume",
                    "evaluation_dir": item.evaluation_dir,
                    "candidate_sha256": item.candidate_sha256,
                }
                for item in to_abandon
            ],
            resume_seq=resume_seq,
        )

    # 4. Optional dead lease reclamation.
    lease_reclaim_result: dict[str, Any] | None = None
    if reclaim_backend is not None:
        from multivac_rsi import lease_reclaim

        lease_reclaim_result = (
            lease_reclaim.held_report(root)
            if check_only
            else lease_reclaim.release(root, backend=reclaim_backend)
        )

    # 5. Downtime calculation & idempotent budget.resume + resume_history append.
    now = float(time.time() if now_wall is None else now_wall)
    if not math.isfinite(now) or now < 0:
        raise ValueError("now_wall must be a finite nonnegative timestamp")
    ledger_path = root / "ledger.jsonl"
    ledger = Ledger(ledger_path, load_existing=True) if ledger_path.is_file() else None
    existing_adj = resume_adjustments_from_ledger(ledger) if ledger is not None else {"resume_episodes": {}}
    existing_episodes: dict[str, Any] = dict(existing_adj.get("resume_episodes") or {})
    last_activity = _last_activity_wall(root, ledger)
    paused_wall_s = max(0.0, now - last_activity) if last_activity is not None else 0.0

    # Determine idempotent episode id.
    already_recorded = False
    if resume_episode_id is not None:
        episode_id = resume_episode_id
        if episode_id in existing_episodes:
            already_recorded = True
            prior_paused, prior_ext_w, prior_ext_a, prior_resumed = existing_episodes[episode_id]
            paused_wall_s = prior_paused
            if extend_wall_s is None and prior_ext_w > 0:
                extend_wall_s = prior_ext_w
            if ext_attempts is None and prior_ext_a > 0:
                ext_attempts = prior_ext_a
            now = prior_resumed
    else:
        # Check if the very last ledger entry is already an identical resume at `now`.
        entries_list = list(ledger) if ledger is not None else []
        last_entry = entries_list[-1] if entries_list else None
        if (
            last_entry is not None
            and last_entry.kind == LedgerKind.NOTE
            and last_entry.ref == "budget.resume"
            and float(last_entry.data.get("resumed_at_wall", -1.0)) == now
            and (last_entry.data.get("extend_wall_s") or 0.0) == (extend_wall_s or 0.0)
            and (last_entry.data.get("extend_attempts") or 0) == (ext_attempts or 0)
        ):
            already_recorded = True
            episode_id = str(last_entry.data.get("resume_episode_id") or f"resume:{resume_seq}:{now:.6f}")
            paused_wall_s = float(last_entry.data.get("paused_wall_s", 0.0))
        else:
            anchor = f"{last_activity:.6f}" if last_activity is not None else "none"
            episode_id = f"resume:{resume_seq}:{anchor}:{now:.6f}"

    if not check_only and not already_recorded:
        if ledger is not None:
            note_data: dict[str, Any] = {
                "resumed_at_wall": now,
                "paused_wall_s": paused_wall_s,
                "resume_episode_id": episode_id,
            }
            if extend_wall_s is not None and extend_wall_s > 0:
                note_data["extend_wall_s"] = extend_wall_s
            if ext_attempts is not None and ext_attempts > 0:
                note_data["extend_attempts"] = ext_attempts
            ledger.append(
                LedgerEntry(
                    ts=now,
                    kind=LedgerKind.NOTE,
                    ref="budget.resume",
                    charged=False,
                    note="in_place_resume",
                    data=note_data,
                )
            )
        _append_resume_history(
            root,
            {
                "at_wall": now,
                "event": "run_resumed",
                "resume_episode_id": episode_id,
                "resume_seq": resume_seq,
                "paused_wall_s": paused_wall_s,
                "extend_wall_s": extend_wall_s,
                "extend_attempts": ext_attempts,
                "abandoned_attempts": abandoned_ids,
                "force_takeover": bool(force_takeover),
                "owner_verdict": verdict.get("reason"),
            },
        )

    # 6. Resolve latest completed attempt checkpoint.
    completed = _completed_history_ids(root)
    latest_completed = completed[-1] if completed else None
    _run_id, harness, session_id = _read_run_identity(root)
    checkpoint_info = _resolve_attempt_checkpoint(
        root, latest_completed, harness=harness, session_id=session_id
    )

    return {
        "mode": "in_place_resume",
        "run_dir": str(root),
        "check_only": bool(check_only),
        "resume_episode_id": episode_id,
        "resume_seq": resume_seq,
        "resumed_at_wall": now,
        "last_activity_wall": last_activity,
        "paused_wall_s": paused_wall_s,
        "extend_wall_s": extend_wall_s,
        "extend_attempts": ext_attempts,
        "owner_verdict": verdict,
        "resumability": resumability.to_dict(),
        "abandoned_attempts": abandoned_ids,
        "already_recorded": already_recorded,
        "lease_reclaim": lease_reclaim_result,
        "latest_completed_attempt": latest_completed,
        "completed_attempts": len(completed),
        "attempt_checkpoint": checkpoint_info,
    }


def create_forked_run(
    source_run_dir: str | Path,
    *,
    after_attempt: str,
    target_run_dir: str | Path,
    config_patch: Mapping[str, Any] | None = None,
    extend_wall_hours: float | None = None,
    extend_attempts: int | None = None,
    now_wall: float | None = None,
    check_only: bool = False,
) -> dict[str, Any]:
    """Create a brand-new run directory forked after completed attempt ``after_attempt``.

    Strictly READ-ONLY on ``source_run_dir``; refuses if ``target_run_dir``
    already exists and is non-empty. When ``check_only=True``, performs full
    validation without creating or modifying any files.
    """
    source = Path(source_run_dir)
    target = Path(target_run_dir)
    if config_patch is not None and not isinstance(config_patch, Mapping):
        raise ValueError("config_patch must be a mapping")
    extend_wall_s, ext_attempts = _validate_extensions(extend_wall_hours, extend_attempts)
    mode_info = validate_resume_vs_fork_mode(
        source, after_attempt=after_attempt, target_run_dir=target
    )

    # Refuse non-empty existing target directory (or file).
    if target.exists():
        if not target.is_dir():
            raise ValueError(f"target fork path already exists and is not a directory: {target}")
        if any(target.iterdir()):
            raise ValueError(f"target fork directory already exists and is non-empty: {target}")

    # Load required source documents (read-only).
    source_config = _read_json_file(source / "control" / "run_config.json", label="control/run_config.json")
    source_broker_state = _read_json_file(source / "heval" / "broker_state.json", label="heval/broker_state.json")
    trimmed_state, dropped_attempts = trim_broker_state_after_attempt(source_broker_state, after_attempt)

    parent_run_id, harness, session_id = _read_run_identity(source)
    parent_depth = 0
    parent_lineage_path = source / FORK_LINEAGE_REL
    if parent_lineage_path.is_file() and not parent_lineage_path.is_symlink():
        try:
            parent_lineage = json.loads(parent_lineage_path.read_text(encoding="utf-8"))
            if isinstance(parent_lineage, Mapping) and type(parent_lineage.get("depth")) is int:
                parent_depth = int(parent_lineage["depth"])
        except (OSError, ValueError):
            pass

    now = float(time.time() if now_wall is None else now_wall)
    if not math.isfinite(now) or now < 0:
        raise ValueError("now_wall must be a finite nonnegative timestamp")

    lineage_doc: dict[str, Any] = {
        "schema_version": FORK_LINEAGE_SCHEMA,
        "parent_run_id": parent_run_id,
        "parent_run_dir": str(source.resolve()),
        "forked_after_attempt": after_attempt,
        "forked_at_wall": now,
        "harness": harness or "unknown",
        "depth": parent_depth + 1,
        "dropped_attempts": list(dropped_attempts),
    }

    kept_history_ids = [str(item["attempt_id"]) for item in trimmed_state["history"]]
    reference_attempt_ids = [
        str(ref["attempt_id"])
        for ref in (trimmed_state.get("references") or {}).values()
        if isinstance(ref, Mapping) and isinstance(ref.get("attempt_id"), str) and ref["attempt_id"]
    ]
    kept_eval_ids = sorted(set(kept_history_ids) | set(reference_attempt_ids))
    is_latest = mode_info["latest_attempt"] == after_attempt

    if check_only:
        return {
            "mode": "fork",
            "check_only": True,
            "source_run_dir": str(source.resolve()),
            "target_run_dir": str(target.resolve()),
            "after_attempt": after_attempt,
            "kept_attempts": kept_history_ids,
            "dropped_attempts": dropped_attempts,
            "reference_attempts": reference_attempt_ids,
            "extend_wall_s": extend_wall_s,
            "extend_attempts": ext_attempts,
            "fork_lineage": lineage_doc,
        }

    # Create target skeleton.
    target.mkdir(parents=True, exist_ok=True)
    (target / "control").mkdir(parents=True, exist_ok=True)
    (target / "heval").mkdir(parents=True, exist_ok=True)
    (target / "workspace").mkdir(parents=True, exist_ok=True)

    source_resolved = str(source.resolve())
    source_raw = str(source)
    source_prefixes = (
        (source_resolved, source_raw) if source_raw != source_resolved else (source_resolved,)
    )
    target_resolved = str(target.resolve())

    # 1. Config: copy + rewrite run_dir + apply config_patch + extensions.
    forked_config = _rewrite_paths(copy.deepcopy(source_config), source_prefixes, target_resolved)
    forked_config["run_dir"] = target_resolved
    if config_patch is not None:
        forked_config = _merge_patch(forked_config, config_patch)
        forked_config["run_dir"] = target_resolved
    wall_applied_in_cfg, attempts_applied_in_cfg = _apply_fork_config_extensions(
        forked_config,
        source_run_dir=source,
        extend_wall_s=extend_wall_s,
        extend_attempts=ext_attempts,
    )
    _write_json_atomic(target / "control" / "run_config.json", forked_config)

    # 2. Fork lineage document.
    _write_json_atomic(target / FORK_LINEAGE_REL, lineage_doc)

    # 3. Trimmed broker_state.json (with rewritten paths into target_run_dir).
    rewritten_broker = _rewrite_paths(trimmed_state, source_prefixes, target_resolved)
    _write_json_atomic(target / "heval" / "broker_state.json", rewritten_broker)

    # 4. Copy heval/frozen_candidates for references + kept attempts 1..K.
    src_frozen_root = source / "heval" / "frozen_candidates"
    dst_frozen_root = target / "heval" / "frozen_candidates"
    if src_frozen_root.is_dir() and not src_frozen_root.is_symlink():
        copied_frozen: set[Path] = set()
        # References by explicit path
        for ref in (trimmed_state.get("references") or {}).values():
            if isinstance(ref, Mapping) and isinstance(ref.get("path"), str):
                ref_path = Path(ref["path"])
                if _is_within(ref_path, src_frozen_root) and ref_path.exists():
                    rel = ref_path.resolve().relative_to(src_frozen_root.resolve())
                    if rel not in copied_frozen:
                        _safe_copy_path(ref_path, dst_frozen_root / rel, source_root=source)
                        copied_frozen.add(rel)
        # Kept attempts by explicit candidate_ref.frozen_path or directory/file matching aid
        for item in trimmed_state["history"]:
            aid = str(item["attempt_id"])
            cref = item.get("candidate_ref") if isinstance(item.get("candidate_ref"), Mapping) else {}
            fpath_str = cref.get("frozen_path") if isinstance(cref, Mapping) else None
            if isinstance(fpath_str, str):
                fpath = Path(fpath_str)
                if _is_within(fpath, src_frozen_root) and fpath.exists():
                    rel = fpath.resolve().relative_to(src_frozen_root.resolve())
                    if rel not in copied_frozen:
                        _safe_copy_path(fpath, dst_frozen_root / rel, source_root=source)
                        copied_frozen.add(rel)
                    continue
            for candidate_entry in (src_frozen_root / aid,):
                if candidate_entry.exists():
                    rel = candidate_entry.resolve().relative_to(src_frozen_root.resolve())
                    if rel not in copied_frozen:
                        _safe_copy_path(candidate_entry, dst_frozen_root / rel, source_root=source)
                        copied_frozen.add(rel)

    # 5. Copy heval/evaluation_runs/<aid> and heval/attempt_claims/<aid> for references + 1..K.
    src_eval_runs = source / "heval" / "evaluation_runs"
    dst_eval_runs = target / "heval" / "evaluation_runs"
    for aid in kept_eval_ids:
        src_run = src_eval_runs / aid
        if src_run.exists():
            _safe_copy_path(src_run, dst_eval_runs / aid, source_root=source)
        src_claim = source / "heval" / "attempt_claims" / aid
        if src_claim.exists():
            _safe_copy_path(src_claim, target / "heval" / "attempt_claims" / aid, source_root=source)

    # 6. Copy heval/baseline_receipt.json and heval/practice_carryover/.
    baseline_receipt = source / "heval" / "baseline_receipt.json"
    if baseline_receipt.is_file() and not baseline_receipt.is_symlink():
        _safe_copy_path(baseline_receipt, target / "heval" / "baseline_receipt.json", source_root=source)

    src_carryover = source / "heval" / "practice_carryover"
    if src_carryover.is_dir() and not src_carryover.is_symlink():
        dropped_set = set(dropped_attempts)
        dst_carryover = target / "heval" / "practice_carryover"
        dst_carryover.mkdir(parents=True, exist_ok=True)
        for item in sorted(src_carryover.iterdir()):
            if item.stem in dropped_set or item.name in dropped_set:
                continue
            _safe_copy_path(item, dst_carryover / item.name, source_root=source)

    # 7. Copy task_spec.json and control/authority.json (updating authority if extensions modified task_spec).
    src_task_spec = source / "task_spec.json"
    if src_task_spec.is_file() and not src_task_spec.is_symlink():
        spec_doc = _read_json_file(src_task_spec, label="task_spec.json")
        if wall_applied_in_cfg and extend_wall_s and isinstance(spec_doc.get("budget"), dict):
            if type(spec_doc["budget"].get("wall_s")) in (int, float):
                spec_doc["budget"]["wall_s"] = float(spec_doc["budget"]["wall_s"]) + extend_wall_s
        if attempts_applied_in_cfg and ext_attempts:
            extra = spec_doc.get("extra")
            if isinstance(extra, dict) and isinstance(extra.get("iteration_stop"), dict):
                if type(extra["iteration_stop"].get("max_attempts")) is int:
                    extra["iteration_stop"]["max_attempts"] = (
                        int(extra["iteration_stop"]["max_attempts"]) + ext_attempts
                    )
        _write_json_atomic(target / "task_spec.json", spec_doc)

    src_authority = source / "control" / "authority.json"
    if src_authority.is_file() and not src_authority.is_symlink():
        auth_doc = _read_json_file(src_authority, label="control/authority.json")
        if (wall_applied_in_cfg or attempts_applied_in_cfg) and isinstance(auth_doc.get("configuration"), dict):
            from multivac_rsi.run_authority import RunAuthority

            cfg_copy = copy.deepcopy(auth_doc["configuration"])
            tspec = cfg_copy.get("task_spec")
            if isinstance(tspec, dict):
                if wall_applied_in_cfg and extend_wall_s and isinstance(tspec.get("budget"), dict):
                    if type(tspec["budget"].get("wall_s")) in (int, float):
                        tspec["budget"]["wall_s"] = float(tspec["budget"]["wall_s"]) + extend_wall_s
                if attempts_applied_in_cfg and ext_attempts:
                    extra = tspec.get("extra")
                    if isinstance(extra, dict) and isinstance(extra.get("iteration_stop"), dict):
                        if type(extra["iteration_stop"].get("max_attempts")) is int:
                            extra["iteration_stop"]["max_attempts"] = (
                                int(extra["iteration_stop"]["max_attempts"]) + ext_attempts
                            )
            auth_doc = RunAuthority(cfg_copy).document()
        _write_json_atomic(target / "control" / "authority.json", auth_doc)

    # 8. Resolve attempt-K checkpoint bundle and stage workspace / session archive.
    checkpoint_info = _resolve_attempt_checkpoint(
        source, after_attempt, harness=harness, session_id=session_id
    )
    cutoff_line_count: int | None = None
    if isinstance(checkpoint_info, Mapping) and type(checkpoint_info.get("ledger_line_count")) is int:
        cutoff_line_count = int(checkpoint_info["ledger_line_count"])

    # 9. Copy ledger.jsonl prefix cleanly + append fresh budget.resume downtime pause note.
    last_prefix_ts = _copy_ledger_prefix(
        source,
        target,
        after_attempt=after_attempt,
        is_latest=is_latest,
        cutoff_line_count=cutoff_line_count,
    )
    dst_ledger_path = target / "ledger.jsonl"
    paused_wall_s = max(0.0, now - last_prefix_ts) if last_prefix_ts is not None else 0.0
    if dst_ledger_path.is_file():
        dst_ledger = Ledger(dst_ledger_path, load_existing=True)
        resume_data: dict[str, Any] = {
            "resumed_at_wall": now,
            "paused_wall_s": paused_wall_s,
            "resume_episode_id": f"fork:{parent_run_id}:{after_attempt}",
            "forked_from": parent_run_id,
            "forked_after_attempt": after_attempt,
        }
        if extend_wall_s is not None and extend_wall_s > 0:
            if wall_applied_in_cfg:
                resume_data["config_applied_extend_wall_s"] = extend_wall_s
            else:
                resume_data["extend_wall_s"] = extend_wall_s
        if ext_attempts is not None and ext_attempts > 0:
            if attempts_applied_in_cfg:
                resume_data["config_applied_extend_attempts"] = ext_attempts
            else:
                resume_data["extend_attempts"] = ext_attempts
        dst_ledger.append(
            LedgerEntry(
                ts=now,
                kind=LedgerKind.NOTE,
                ref="budget.resume",
                charged=False,
                note=f"forked_after:{after_attempt}",
                data=resume_data,
            )
        )

    # 10. Copy .rsi/ stage context (workspace/.rsi and agent_stage/.rsi).
    for rel_rsi in (Path("workspace") / ".rsi", Path("agent_stage") / ".rsi"):
        src_rsi = source / rel_rsi
        if src_rsi.is_dir() and not src_rsi.is_symlink():
            _safe_copy_path(src_rsi, target / rel_rsi, source_root=source)

    # 11. Stage attempt-K workspace & native session checkpoint bundle.
    staged_dir = target / "control" / "staged_checkpoint"
    staged_meta: dict[str, Any] = {
        "schema_version": FORK_CHECKPOINT_SCHEMA,
        "attempt_id": after_attempt,
        "parent_run_id": parent_run_id,
        "harness": harness or None,
        "session_id": session_id or None,
        "source": (checkpoint_info.get("source") if isinstance(checkpoint_info, Mapping) else "fallback"),
        "staged_session_archive": None,
        "staged_workspace_source": None,
    }
    if isinstance(checkpoint_info, Mapping):
        for key in ("session_archive", "archive_path", "native_checkpoint_archive"):
            val = checkpoint_info.get(key)
            if isinstance(val, str) and val:
                arch = Path(val)
                if arch.is_file() and _is_within(arch, source):
                    dst_arch = staged_dir / arch.name
                    _safe_copy_path(arch, dst_arch, source_root=source)
                    staged_meta["staged_session_archive"] = str(dst_arch)
                    break
        for key in ("workspace_archive", "workspace_path", "frozen_candidate_path"):
            val = checkpoint_info.get(key)
            if isinstance(val, str) and val:
                ws_src = Path(val)
                if ws_src.exists() and _is_within(ws_src, source):
                    dst_ws = staged_dir / ("workspace_" + ws_src.name)
                    _safe_copy_path(ws_src, dst_ws, source_root=source)
                    staged_meta["staged_workspace_source"] = str(dst_ws)
                    break
    _write_json_atomic(target / FORK_CHECKPOINT_REL, staged_meta)

    return {
        "mode": "fork",
        "check_only": False,
        "source_run_dir": source_resolved,
        "target_run_dir": target_resolved,
        "after_attempt": after_attempt,
        "kept_attempts": kept_history_ids,
        "dropped_attempts": dropped_attempts,
        "reference_attempts": reference_attempt_ids,
        "paused_wall_s": paused_wall_s,
        "extend_wall_s": extend_wall_s,
        "extend_attempts": ext_attempts,
        "wall_applied_in_config": wall_applied_in_cfg,
        "attempts_applied_in_config": attempts_applied_in_cfg,
        "fork_lineage": lineage_doc,
        "fork_checkpoint": staged_meta,
    }


__all__ = [
    "FORK_CHECKPOINT_REL",
    "FORK_CHECKPOINT_SCHEMA",
    "FORK_LINEAGE_REL",
    "FORK_LINEAGE_SCHEMA",
    "RESUME_HISTORY_REL",
    "create_forked_run",
    "prepare_in_place_resume",
    "validate_resume_vs_fork_mode",
]
