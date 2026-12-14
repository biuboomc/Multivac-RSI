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
import hashlib
import json
import math
import os
import re
import shutil
import tarfile
import tempfile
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
            except (FileNotFoundError, KeyError, ValueError, OSError, tarfile.TarError, RuntimeError) as exc:
                from multivac_rsi.runner.native_checkpoint import NativeCheckpointCredentialError
                if isinstance(exc, NativeCheckpointCredentialError):
                    raise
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
            except (FileNotFoundError, KeyError, ValueError, OSError, tarfile.TarError, RuntimeError) as exc:
                from multivac_rsi.runner.native_checkpoint import NativeCheckpointCredentialError
                if isinstance(exc, NativeCheckpointCredentialError):
                    raise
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



def _local_site_control_host() -> str | None:
    """Return this machine's site profile control_host if configured, else None."""
    try:
        from multivac_rsi.site_profile import load_site, machine_profile
        prof = machine_profile()
        if prof is None or not Path(prof).is_file():
            return None
        site = load_site(prof)
        ch = str(site.get("control_host") or "").strip()
        return ch or None
    except Exception:  # noqa: BLE001 - unit tests without site profile skip cleanly
        return None


def _extract_cfg_advertise_hosts(cfg: Mapping[str, Any]) -> list[str]:
    hosts: list[str] = []
    def walk(obj: Any) -> None:
        if isinstance(obj, Mapping):
            for k, v in obj.items():
                if k == "advertise_host" and isinstance(v, str) and v.strip():
                    val = v.strip()
                    if val not in ("127.0.0.1", "localhost", "0.0.0.0", "auto") and val not in hosts:
                        hosts.append(val)
                else:
                    walk(v)
        elif isinstance(obj, list):
            for item in obj:
                walk(item)
    walk(cfg)
    return hosts



def _retire_stale_reference_evaluations(run_dir: Path, expected_fingerprint: str) -> list[str]:
    """Retire copied reference evaluations whose receipt fingerprint differs from ``expected_fingerprint``.

    Preserves and burns the old reference ``attempt_id`` in ``retired_reference_attempts``
    so a resumed/forked run cleanly re-evaluates its required baseline under the active
    evaluator runtime rather than failing finalization on an outdated receipt.
    """
    heval_dir = Path(run_dir) / "heval"
    broker_path = heval_dir / "broker_state.json"
    if not broker_path.is_file() or broker_path.is_symlink():
        return []
    try:
        state = _read_json_file(broker_path, label="heval/broker_state.json")
    except Exception:
        return []
    if not isinstance(state, dict):
        return []
    ref_evals = state.get("reference_evaluations")
    if not isinstance(ref_evals, dict) or not ref_evals:
        return []
    eval_runs_root = (heval_dir / "evaluation_runs").resolve()
    retired: list[str] = []
    references = state.get("references") if isinstance(state.get("references"), dict) else {}
    ref_failures = state.get("reference_failures") if isinstance(state.get("reference_failures"), dict) else {}
    existing_retired = set(str(x) for x in (state.get("retired_reference_attempts") or []) if isinstance(x, str))

    for aid, entry in list(ref_evals.items()):
        if not isinstance(entry, dict):
            continue
        handle = entry.get("handle")
        if not isinstance(handle, dict) or not isinstance(handle.get("run_dir"), str):
            continue
        ev_dir = Path(handle["run_dir"])
        if ev_dir.is_symlink():
            continue
        try:
            ev_resolved = ev_dir.resolve()
        except OSError:
            continue
        if not ev_resolved.is_relative_to(eval_runs_root):
            continue
        receipt_path = ev_resolved / "receipt.json"
        if not receipt_path.is_file() or receipt_path.is_symlink():
            continue
        try:
            receipt = _read_json_file(receipt_path, label="receipt.json")
        except Exception:
            continue
        rec_fp = receipt.get("evaluator_fingerprint") if isinstance(receipt, dict) else None
        if isinstance(rec_fp, str) and rec_fp and rec_fp != expected_fingerprint:
            rid = entry.get("reference_id")
            ref_evals.pop(aid, None)
            if isinstance(rid, str) and isinstance(references.get(rid), dict):
                if references[rid].get("attempt_id") == aid:
                    references[rid]["attempt_id"] = None
                ref_failures.pop(rid, None)
            existing_retired.add(str(aid))
            retired.append(str(aid))

    if retired:
        state["retired_reference_attempts"] = sorted(existing_retired)
        _write_json_atomic(broker_path, state)
    return retired


def refresh_forked_authority(run_dir: Path, auth_doc: dict[str, Any]) -> dict[str, Any]:
    """Refresh only ``evaluator_runtime.fingerprint`` in a forked ``control/authority.json``.

    When a run is forked onto a different control host (so ``rebind_control_host``
    updates ``advertise_host`` inside nested layer configs) or onto a newer platform
    revision (whose evaluator plugin source digest changed), the prepared
    ``run_intent.evaluation.evaluator_runtime.fingerprint`` changes while every
    other startup-authority field remains identical. Updating only that fingerprint
    and recomputing the ``RunAuthority`` digest keeps ``Host.create(..., resume=True)``
    strictly fail-closed against any unintended mutation of ``task_spec``, budget,
    ownership, or isolation settings.
    """
    if not isinstance(auth_doc, dict) or not isinstance(auth_doc.get("configuration"), dict):
        return auth_doc
    rc_path = Path(run_dir) / "control" / "run_config.json"
    if not rc_path.is_file() or rc_path.is_symlink():
        return auth_doc
    try:
        from multivac_rsi.config_snapshot import thaw_json
        from multivac_rsi.run_authority import RunAuthority
        from multivac_rsi.run_config import RunConfig
        from multivac_rsi.task_setup import DefaultTaskSetup, validate_setup

        cfg = RunConfig.load(rc_path)
        pkg = cfg.check()
        setup = DefaultTaskSetup()
        if cfg.task_setup:
            launch_factories = cfg._launch_factories()
            setup = validate_setup(launch_factories["task_setup"](**thaw_json(cfg.task_setup_options)))
            if cfg.child_control:
                setup.budget_carved_by_parent = True
        obs_plan, _ = cfg.observation_preflight(pkg)
        bind_obs = getattr(setup, "bind_observation", None)
        if callable(bind_obs):
            bind_obs(obs_plan)
        bind_pkg = getattr(setup, "bind_package_root", None)
        if callable(bind_pkg):
            bind_pkg(cfg.package)
        prepared = setup.prepare_package(pkg)
        new_eval = prepared.host.run_intent.to_dict().get("evaluation") or {}
        new_fp = (new_eval.get("evaluator_runtime") or {}).get("fingerprint")
    except Exception:
        # Synthetic unit-test fixtures without full package/plugin bindings retain the copied authority.
        return auth_doc

    if not isinstance(new_fp, str) or not new_fp.strip():
        return auth_doc

    cfg_copy = copy.deepcopy(auth_doc["configuration"])
    ri = cfg_copy.get("run_intent")
    if not isinstance(ri, dict):
        return auth_doc
    ev = ri.get("evaluation")
    if not isinstance(ev, dict):
        return auth_doc
    rt = ev.get("evaluator_runtime")
    if not isinstance(rt, dict):
        return auth_doc
    _retire_stale_reference_evaluations(run_dir, new_fp)
    if rt.get("fingerprint") == new_fp:
        return auth_doc
    rt["fingerprint"] = new_fp
    return RunAuthority(cfg_copy).document()



def _current_platform_source_root() -> str | None:
    """Return the active controller's repository root (parent of ``src/multivac_rsi``) if present."""
    here = Path(__file__).resolve()
    if len(here.parents) >= 3:
        candidate = here.parents[2]
        if (candidate / "src" / "multivac_rsi" / "__init__.py").is_file():
            return str(candidate)
    return None


def rebind_runtime_source_root(cfg: Any, *, target_source_root: str | None = None) -> Any:
    """Update stale ``worker.runtime_source_root`` fields to match the current controller revision.

    When resuming or forking a run created under an older ``platform-snapshot-*``,
    the worker pod would otherwise stage an older ``runner/main.py`` that lacks
    controller-expected flags (such as ``--resume-checkpoint``). Updating only
    ``runtime_source_root`` entries keeps controller and worker protocol aligned.
    """
    if not isinstance(cfg, Mapping):
        return cfg
    new_root = target_source_root if target_source_root is not None else _current_platform_source_root()
    if not new_root:
        return cfg

    def walk(obj: Any) -> Any:
        if isinstance(obj, list):
            return [walk(x) for x in obj]
        if isinstance(obj, dict):
            out = {}
            for k, v in obj.items():
                if k == "runtime_source_root" and isinstance(v, str) and v.strip():
                    out[k] = new_root
                else:
                    out[k] = walk(v)
            return out
        return obj

    return walk(dict(cfg))


def rebind_control_host(cfg: Any, *, target_control_host: str | None = None, extra_old_hosts: Iterable[str] = ()) -> Any:
    """Rebind stale advertise_host / proxy IP strings in a forked run_config to the current host."""
    if not isinstance(cfg, Mapping):
        return cfg
    new_host = target_control_host if target_control_host is not None else _local_site_control_host()
    if not new_host:
        return cfg
    collected = set(_extract_cfg_advertise_hosts(cfg))
    for h in extra_old_hosts:
        if isinstance(h, str) and h.strip():
            collected.add(h.strip())
    old_hosts = sorted(h for h in collected if h and h != new_host)
    if not old_hosts:
        return cfg
    pattern = re.compile(
        r"(?<![A-Za-z0-9._-])(?:"
        + "|".join(re.escape(h) for h in sorted(old_hosts, key=len, reverse=True))
        + r")(?![A-Za-z0-9._-])"
    )
    def replace_str(obj: Any) -> Any:
        if isinstance(obj, str):
            return pattern.sub(lambda _m: new_host, obj)
        if isinstance(obj, list):
            return [replace_str(item) for item in obj]
        if isinstance(obj, dict):
            return {k: replace_str(v) for k, v in obj.items()}
        return obj
    return replace_str(dict(cfg))



def _rebind_forked_evaluation_backend_states(
    target_heval: Path,
    source_prefixes: tuple[str, ...],
    target_prefix: str,
) -> int:
    """Rebind ``run_dir`` & ``receipt.artifact`` in copied ``heval/evaluation_runs/*/backend_state.json``.

    Verifies each file's existing ``evaluation_state_matches_digest`` BEFORE rewriting
    (fail-closed against corrupted source state) and re-signs with
    ``evaluation_state_digest`` so completed baseline/reference receipts restore cleanly
    in the forked run directory without re-running baseline evaluations.
    """
    eval_runs = target_heval / "evaluation_runs"
    if eval_runs.is_symlink() or not eval_runs.is_dir():
        return 0
    from multivac_rsi.evaluation_backend import (
        evaluation_state_digest,
        evaluation_state_matches_digest,
    )

    updated = 0
    for child in sorted(eval_runs.iterdir()):
        if child.is_symlink() or not child.is_dir():
            continue
        state_path = child / "backend_state.json"
        if state_path.is_symlink() or not state_path.is_file():
            continue
        doc = _read_json_file(state_path, label=f"heval/evaluation_runs/{child.name}/backend_state.json")
        if not evaluation_state_matches_digest(doc):
            raise ValueError(f"retained evaluation state digest mismatch: {state_path}")
        body = {k: v for k, v in doc.items() if k != "sha256"}
        changed = False
        if isinstance(body.get("run_dir"), str):
            new_rd = _rewrite_paths(body["run_dir"], source_prefixes, target_prefix)
            if new_rd != body["run_dir"]:
                body["run_dir"] = new_rd
                changed = True
        receipt = body.get("receipt")
        if isinstance(receipt, dict) and isinstance(receipt.get("artifact"), str):
            new_art = _rewrite_paths(receipt["artifact"], source_prefixes, target_prefix)
            if new_art != receipt["artifact"]:
                receipt = dict(receipt)
                receipt["artifact"] = new_art
                body["receipt"] = receipt
                changed = True
        if changed:
            body["sha256"] = evaluation_state_digest(body)
            _write_json_atomic(state_path, body)
            updated += 1
        receipt_path = child / "receipt.json"
        if not receipt_path.is_symlink() and receipt_path.is_file():
            try:
                rdoc = _read_json_file(receipt_path, label=f"heval/evaluation_runs/{child.name}/receipt.json")
            except ValueError:
                rdoc = None
            if isinstance(rdoc, dict) and isinstance(rdoc.get("artifact"), str):
                new_rart = _rewrite_paths(rdoc["artifact"], source_prefixes, target_prefix)
                if new_rart != rdoc["artifact"]:
                    rdoc["artifact"] = new_rart
                    _write_json_atomic(receipt_path, rdoc)
    return updated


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


LARGE_FILE_LINK_THRESHOLD_BYTES = 50 * 1024 * 1024


def _safe_copy_path(
    src: Path,
    dst: Path,
    *,
    source_root: Path,
    link_large_files: bool = False,
    ensure_writable: bool = False,
) -> bool:
    """Copy a file or directory from ``src`` to ``dst`` refusing symlinks escaping ``source_root``.

    When ``link_large_files=True``, files larger than ``LARGE_FILE_LINK_THRESHOLD_BYTES``
    (e.g. immutable multi-GB model weight shards) are hard-linked on the same
    filesystem and copied as regular files across filesystems (never out-of-tree symlinks).
    """
    if not src.exists() and not src.is_symlink():
        return False
    if src.is_symlink():
        if not _is_within(src, source_root):
            raise ValueError(f"refusing to copy symlink escaping source run: {src}")
    if src.is_dir():
        dst.mkdir(parents=True, exist_ok=True)
        if ensure_writable:
            try:
                os.chmod(dst, dst.stat().st_mode | 0o700)
            except OSError:
                pass
        for item in sorted(src.iterdir()):
            _safe_copy_path(
                item,
                dst / item.name,
                source_root=source_root,
                link_large_files=link_large_files,
                ensure_writable=ensure_writable,
            )
        return True
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        if link_large_files:
            try:
                size = src.stat().st_size
            except OSError:
                size = 0
            if size > LARGE_FILE_LINK_THRESHOLD_BYTES:
                if dst.exists() or dst.is_symlink():
                    dst.unlink()
                try:
                    os.link(src.resolve(), dst)
                    return True
                except OSError:
                    # Cross-filesystem fallback: copy regular file (never create out-of-tree symlinks).
                    shutil.copy2(src.resolve(), dst)
                    if ensure_writable:
                        try:
                            os.chmod(dst, dst.stat().st_mode | 0o200)
                        except OSError:
                            pass
                    return True
        if dst.is_symlink() or dst.is_file():
            try:
                if not dst.is_symlink():
                    os.chmod(dst, dst.stat().st_mode | 0o200)
                dst.unlink()
            except OSError:
                pass
        shutil.copy2(src, dst)
        if ensure_writable:
            try:
                os.chmod(dst, dst.stat().st_mode | 0o200)
            except OSError:
                pass
        return True
    return False


def _sanitize_checkpoint_for_json(checkpoint_info: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Return a JSON-safe copy of checkpoint metadata (stripping raw binary blobs)."""
    if checkpoint_info is None:
        return None
    out: dict[str, Any] = {}
    for key, val in checkpoint_info.items():
        if isinstance(val, (bytes, bytearray)):
            out[f"{key}_len"] = len(val)
        else:
            out[key] = val
    return out


def _write_bytes_atomic(path: Path, data: bytes, *, root: Path, mode: int = 0o600) -> str:
    """Atomically write ``data`` to ``path`` inside ``root`` with strict symlink safety."""
    root_resolved = root.resolve()
    # Reject any symlink along the chain under root.
    rel = path.relative_to(root) if not path.is_absolute() or str(path).startswith(str(root)) else None
    if rel is not None:
        cur = root
        for part in rel.parts[:-1]:
            cur = cur / part
            if cur.is_symlink():
                raise ValueError(f"refusing to traverse symlink while staging checkpoint: {cur}")
            cur.mkdir(parents=True, exist_ok=True)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError(f"staged checkpoint path cannot be a symlink: {path}")
    if not path.parent.resolve().is_relative_to(root_resolved):
        raise ValueError(f"staged checkpoint path escapes run directory: {path}")
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(tmp, mode)
        tmp.replace(path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return hashlib.sha256(data).hexdigest()


def _stage_workspace_without_rsi(
    run_dir: Path,
    *,
    workspace_archive: Path | None = None,
    frozen_candidate: Path | None = None,
    source_root: Path | None = None,
) -> dict[str, Any]:
    """Safely stage attempt workspace files into ``run_dir/workspace`` without clobbering ``.rsi/``."""
    ws_dir = run_dir / "workspace"
    if ws_dir.is_symlink():
        raise ValueError(f"workspace cannot be a symlink: {ws_dir}")
    ws_dir.mkdir(parents=True, exist_ok=True)

    if workspace_archive is not None and workspace_archive.is_file() and not workspace_archive.is_symlink():
        if source_root is not None and not _is_within(workspace_archive, source_root):
            raise ValueError(f"workspace archive escapes source root: {workspace_archive}")
        restored_files = 0
        with tempfile.TemporaryDirectory(prefix="rsi-ws-stage-") as td:
            extract_root = Path(td)
            from multivac_rsi.attempt_checkpoint import restore_workspace_archive
            restore_workspace_archive(workspace_archive, extract_root)
            for item in sorted(extract_root.iterdir()):
                if item.name == ".rsi":
                    continue
                dst = ws_dir / item.name
                if dst.is_symlink():
                    continue
                if item.is_dir():
                    shutil.copytree(item, dst, dirs_exist_ok=True, symlinks=False)
                elif item.is_file():
                    shutil.copy2(item, dst)
                restored_files += 1
        return {"source": "workspace_archive", "archive": str(workspace_archive), "entries": restored_files}

    if frozen_candidate is not None and frozen_candidate.exists() and not frozen_candidate.is_symlink():
        if source_root is not None and not _is_within(frozen_candidate, source_root):
            raise ValueError(f"frozen candidate escapes source root: {frozen_candidate}")
        copied = 0
        if frozen_candidate.is_dir():
            for item in sorted(frozen_candidate.iterdir()):
                if item.name == ".rsi":
                    continue
                _safe_copy_path(item, ws_dir / item.name, source_root=source_root or frozen_candidate, link_large_files=False, ensure_writable=True)
                copied += 1
        elif frozen_candidate.is_file():
            _safe_copy_path(frozen_candidate, ws_dir / frozen_candidate.name, source_root=source_root or frozen_candidate.parent, link_large_files=False, ensure_writable=True)
            copied = 1
        return {"source": "frozen_candidate", "path": str(frozen_candidate), "entries": copied}

    return {"source": "none", "entries": 0}


def _pack_upper_layer_session_archive(
    source_layer_dir: Path,
    *,
    harness: str,
    session_id: str,
) -> tuple[bytes, dict[str, Any], Path, str, bool]:
    """Extract & pack a validated native checkpoint archive for an upper layer (read-only).

    Delegates engine dispatch and packing to the single fail-closed registry in
    :func:`multivac_rsi.attempt_checkpoint.pack_synthesized_session_archive`.
    Returns ``(archive_bytes, verified_manifest, source_archive, source_kind, redacted)``.
    """
    from multivac_rsi.attempt_checkpoint import (
        _discover_legacy_session_archive,
        _extract_primary_session_from_archive,
        pack_synthesized_session_archive,
    )
    from multivac_rsi.runner.native_checkpoint import (
        DEFAULT_MAX_BYTES,
        canonical_engine_name,
        validate_native_checkpoint,
    )

    source_archive, source_kind = _discover_legacy_session_archive(source_layer_dir)

    # Fast path: already a native_checkpoint archive (v1 or v2).
    if source_kind.startswith("native_checkpoint"):
        raw_bytes = source_archive.read_bytes()
        resolved_engine = canonical_engine_name(harness) if harness else None
        eff_sid = session_id
        if not eff_sid and tarfile.is_tarfile(source_archive):
            with tarfile.open(source_archive, "r:gz") as tf:
                mf_member = tf.extractfile("manifest.json")
                if mf_member is not None:
                    mf_doc = json.loads(mf_member.read().decode("utf-8"))
                    if isinstance(mf_doc, Mapping) and isinstance(mf_doc.get("session_id"), str):
                        eff_sid = mf_doc["session_id"]
        try:
            verified = validate_native_checkpoint(
                source_archive,
                session_id=eff_sid,
                max_bytes=DEFAULT_MAX_BYTES,
                engine=resolved_engine,
            )
            return raw_bytes, verified, source_archive, source_kind, False
        except ValueError:
            # Retry with manifest session_id if configured session_id was an epoch base.
            with tarfile.open(source_archive, "r:gz") as tf:
                mf_doc = json.loads(tf.extractfile("manifest.json").read().decode("utf-8"))
                mf_sid = str(mf_doc.get("session_id") or "")
            verified = validate_native_checkpoint(
                source_archive,
                session_id=mf_sid,
                max_bytes=DEFAULT_MAX_BYTES,
                engine=resolved_engine,
            )
            return raw_bytes, verified, source_archive, source_kind, False

    raw_session, source_rel, source_encoding, archive_manifest = _extract_primary_session_from_archive(
        source_archive, source_kind
    )
    resolved_engine = str(
        harness or archive_manifest.get("engine") or archive_manifest.get("harness") or ""
    ).strip()
    if not resolved_engine:
        raise ValueError("cannot determine engine for upper-layer session archive")
    resolved_sid = str(session_id or archive_manifest.get("session_id") or "").strip()

    with tempfile.TemporaryDirectory(prefix="rsi-upper-ckpt-") as td:
        out_path = Path(td) / "native_checkpoint.tar.gz"
        packed = pack_synthesized_session_archive(
            engine=resolved_engine,
            session_id=resolved_sid,
            raw_session=raw_session,
            destination=out_path,
            source_rel=source_rel,
            source_kind=source_kind,
            source_encoding=source_encoding,
            max_bytes=DEFAULT_MAX_BYTES,
            allow_auto_redact=True,
        )
        return (
            out_path.read_bytes(),
            packed["verified"],
            source_archive,
            source_kind,
            bool(packed["redacted"]),
        )


def _stage_resume_checkpoint_into_agent_stage(
    run_dir: Path,
    checkpoint_info: Mapping[str, Any] | None,
    *,
    harness: str = "",
    session_id: str = "",
    source_root: Path | None = None,
) -> dict[str, Any]:
    """Materialize a validated native checkpoint into ``<run_dir>/agent_stage/.rsi/resume_checkpoint.tar.gz``.

    Fail-closed: never stages unvalidated bytes or archives containing credentials.
    Also safely stages workspace files into ``<run_dir>/workspace`` without
    clobbering ``.rsi/`` or hard-linking mutable workspace files to ``source_root``.
    """
    dst_rc = run_dir / "agent_stage" / ".rsi" / "resume_checkpoint.tar.gz"
    staged_rc_path: str | None = None
    archive_sha256: str | None = None

    if isinstance(checkpoint_info, Mapping):
        from multivac_rsi.runner.native_checkpoint import (
            DEFAULT_MAX_BYTES,
            NativeCheckpointCredentialError,
            canonical_engine_name,
            validate_native_checkpoint,
        )

        raw_bytes = checkpoint_info.get("archive_bytes")
        if isinstance(raw_bytes, (bytes, bytearray)) and raw_bytes:
            # Verify raw bytes via validate_native_checkpoint (fail-closed) before writing.
            with tempfile.TemporaryDirectory(prefix="rsi-stage-verify-") as td:
                verify_path = Path(td) / "candidate.tar.gz"
                verify_path.write_bytes(bytes(raw_bytes))
                eff_sid = str(checkpoint_info.get("session_id") or session_id or "")
                if not eff_sid:
                    with tarfile.open(verify_path, "r:gz") as tf:
                        mf = json.loads(tf.extractfile("manifest.json").read().decode("utf-8"))
                        eff_sid = str(mf.get("session_id") or "")
                eff_harness = str(checkpoint_info.get("harness") or harness or "")
                eng = canonical_engine_name(eff_harness) if eff_harness else None
                validate_native_checkpoint(
                    verify_path, session_id=eff_sid, max_bytes=DEFAULT_MAX_BYTES, engine=eng
                )
            archive_sha256 = _write_bytes_atomic(dst_rc, bytes(raw_bytes), root=run_dir, mode=0o600)
            staged_rc_path = str(dst_rc)
        else:
            for key in ("session_archive_path", "archive_path", "session_archive", "native_checkpoint_archive"):
                val = checkpoint_info.get(key)
                if not isinstance(val, str) or not val:
                    continue
                arch_path = Path(val)
                if not arch_path.is_file() or arch_path.is_symlink():
                    continue
                if source_root is not None and not _is_within(arch_path, source_root):
                    raise ValueError(f"checkpoint archive escapes source run: {arch_path}")
                # Fail-closed validation: inspect manifest to distinguish native_checkpoint vs session_evidence.
                with tarfile.open(arch_path, "r:gz") as tf:
                    mf_member = tf.extractfile("manifest.json")
                    if mf_member is None:
                        raise ValueError(f"checkpoint archive missing manifest.json: {arch_path}")
                    mf_doc = json.loads(mf_member.read().decode("utf-8"))
                if not isinstance(mf_doc, Mapping):
                    raise ValueError(f"checkpoint archive manifest must be a JSON object: {arch_path}")
                schema_ver = str(mf_doc.get("schema_version") or "")
                eff_sid = str(session_id or mf_doc.get("session_id") or "")
                eff_harness = str(harness or mf_doc.get("engine") or mf_doc.get("harness") or "")
                if schema_ver.startswith("multivac_rsi.native_trace_evidence"):
                    from multivac_rsi.attempt_checkpoint import (
                        _extract_primary_session_from_archive,
                        pack_synthesized_session_archive,
                    )
                    raw_sess, s_rel, s_enc, _mf = _extract_primary_session_from_archive(
                        arch_path, "session_evidence"
                    )
                    with tempfile.TemporaryDirectory(prefix="rsi-stage-pack-") as td:
                        packed_path = Path(td) / "native_checkpoint.tar.gz"
                        pack_synthesized_session_archive(
                            engine=eff_harness,
                            session_id=eff_sid,
                            raw_session=raw_sess,
                            destination=packed_path,
                            source_rel=s_rel,
                            source_kind="session_evidence",
                            source_encoding=s_enc,
                            max_bytes=DEFAULT_MAX_BYTES,
                            allow_auto_redact=False,
                        )
                        data = packed_path.read_bytes()
                else:
                    eng = canonical_engine_name(eff_harness) if eff_harness else None
                    # Always validate strictly; NativeCheckpointCredentialError and any other
                    # integrity failure propagate cleanly (fail-closed, never copy unvalidated bytes).
                    validate_native_checkpoint(
                        arch_path, session_id=eff_sid, max_bytes=DEFAULT_MAX_BYTES, engine=eng
                    )
                    data = arch_path.read_bytes()
                archive_sha256 = _write_bytes_atomic(dst_rc, data, root=run_dir, mode=0o600)
                staged_rc_path = str(dst_rc)
                break

        # Mirror into workspace/.rsi if workspace/.rsi exists (for local_process transport).
        if staged_rc_path is not None and (run_dir / "workspace" / ".rsi").is_dir():
            ws_rc = run_dir / "workspace" / ".rsi" / "resume_checkpoint.tar.gz"
            if not ws_rc.is_symlink():
                _write_bytes_atomic(ws_rc, dst_rc.read_bytes(), root=run_dir, mode=0o600)

        ws_archive: Path | None = None
        for key in ("workspace_archive_path", "workspace_archive"):
            val = checkpoint_info.get(key)
            if isinstance(val, str) and val and Path(val).is_file():
                ws_archive = Path(val)
                break
        frozen_cand: Path | None = None
        fc_val = checkpoint_info.get("frozen_candidate_path")
        if isinstance(fc_val, str) and fc_val and Path(fc_val).exists():
            frozen_cand = Path(fc_val)
        ws_result = _stage_workspace_without_rsi(
            run_dir,
            workspace_archive=ws_archive,
            frozen_candidate=frozen_cand,
            source_root=source_root,
        )
    else:
        ws_result = {"source": "none", "entries": 0}

    return {
        "staged_resume_checkpoint": staged_rc_path,
        "archive_sha256": archive_sha256,
        "workspace_staging": ws_result,
    }


def stage_upper_layer_resume_checkpoint(
    source_layer_dir: str | Path,
    target_layer_dir: str | Path,
    *,
    harness: str | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    """Stage a validated native checkpoint for an upper layer (L2/L1) into ``agent_stage/.rsi/resume_checkpoint.tar.gz``.

    Strictly READ-ONLY on ``source_layer_dir``. Handles both native checkpoint
    archives (DSH v1/v2) and ``session_evidence_snapshot.tar.gz`` (Codex / Claude
    Code / DSH) so multi-layer forks restore native conversations across all layers.
    """
    src_root = Path(source_layer_dir)
    dst_root = Path(target_layer_dir)
    if src_root.is_symlink() or not src_root.is_dir():
        raise ValueError(f"source layer directory does not exist: {src_root}")
    if dst_root.is_symlink() or not dst_root.is_dir():
        raise ValueError(f"target layer directory does not exist: {dst_root}")

    _run_id, detected_harness, detected_sid = _read_run_identity(src_root)
    eff_harness = str(harness or detected_harness or "")
    eff_sid = str(session_id or detected_sid or "")

    try:
        archive_bytes, verified, source_archive, source_kind, redacted = _pack_upper_layer_session_archive(
            src_root, harness=eff_harness, session_id=eff_sid
        )
    except (FileNotFoundError, ValueError, OSError, tarfile.TarError, RuntimeError) as exc:
        return {
            "staged": False,
            "source_layer_dir": str(src_root),
            "target_layer_dir": str(dst_root),
            "reason": f"{type(exc).__name__}: {exc}",
        }

    dst_rc = dst_root / "agent_stage" / ".rsi" / "resume_checkpoint.tar.gz"
    sha = _write_bytes_atomic(dst_rc, archive_bytes, root=dst_root, mode=0o600)
    if (dst_root / "workspace" / ".rsi").is_dir():
        ws_rc = dst_root / "workspace" / ".rsi" / "resume_checkpoint.tar.gz"
        if not ws_rc.is_symlink():
            _write_bytes_atomic(ws_rc, archive_bytes, root=dst_root, mode=0o600)

    return {
        "staged": True,
        "source_layer_dir": str(src_root),
        "target_layer_dir": str(dst_root),
        "resume_checkpoint": str(dst_rc),
        "archive_sha256": sha,
        "harness": verified.get("engine") or eff_harness,
        "session_id": verified.get("session_id") or eff_sid,
        "source_archive": str(source_archive),
        "source_kind": source_kind,
        "redacted": bool(redacted),
    }


def _parse_event_ts(value: Any) -> float | None:
    """Parse a numeric epoch or ISO-8601 UTC timestamp into epoch seconds."""
    if type(value) in (int, float) and math.isfinite(value) and value > 0:
        return float(value)
    if isinstance(value, str) and value.strip():
        from datetime import datetime, timezone
        try:
            dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        parsed = dt.timestamp()
        if math.isfinite(parsed) and parsed > 0:
            return float(parsed)
    return None


def _attempt_cutoff_ts(source_run_dir: Path, after_attempt: str) -> float | None:
    """Find the completion timestamp of ``after_attempt`` from evaluation receipts or trajectory."""
    backend_state = source_run_dir / "heval" / "evaluation_runs" / after_attempt / "backend_state.json"
    if backend_state.is_file() and not backend_state.is_symlink():
        try:
            doc = json.loads(backend_state.read_text(encoding="utf-8"))
            if isinstance(doc, Mapping):
                ended = _parse_event_ts(doc.get("ended_at"))
                if ended is not None:
                    return ended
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
                    ts = _parse_event_ts(row.get("ts") or row.get("at_wall"))
                    if ts is not None:
                        return ts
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
    cutoff_ts = _attempt_cutoff_ts(source_run_dir, after_attempt)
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


def _copy_trajectory_prefix(
    source_run_dir: Path,
    target_run_dir: Path,
    *,
    after_attempt: str,
    dropped_attempts: list[str],
) -> int:
    """Copy a clean prefix of ``monitor_trajectory.jsonl`` through ``after_attempt``.

    Preserves reference measurements (``reference_completed``) and completed
    submissions ``1..K`` while excluding any events after ``after_attempt`` or
    referencing ``dropped_attempts``.
    """
    src_traj = source_run_dir / "monitor_trajectory.jsonl"
    if not src_traj.is_file() or src_traj.is_symlink():
        return 0
    dropped_set = set(dropped_attempts)
    kept_lines: list[str] = []
    for line in src_traj.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            break  # drop torn tail
        if not isinstance(row, Mapping):
            continue
        ev_name = row.get("event")
        if ev_name in {"layer_upper_exhausted", "research_closed"}:
            continue
        if ev_name == "agent_session_end" and row.get("stop_reason") == "upper_graceful_finish":
            continue
        aid = row.get("attempt_id")
        if isinstance(aid, str) and aid in dropped_set:
            continue
        kept_lines.append(line)
        if row.get("event") == "submit" and aid == after_attempt:
            break
    dst_traj = target_run_dir / "monitor_trajectory.jsonl"
    dst_traj.parent.mkdir(parents=True, exist_ok=True)
    with dst_traj.open("w", encoding="utf-8") as stream:
        for line in kept_lines:
            stream.write(line + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return len(kept_lines)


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
        spec_budget = spec_data.get("budget") if isinstance(spec_data.get("budget"), Mapping) else {}
        if isinstance(budget_ovr, dict) and type(budget_ovr.get("wall_s")) in (int, float):
            budget_ovr["wall_s"] = float(budget_ovr["wall_s"]) + extend_wall_s
            wall_applied = True
        elif type(spec_budget.get("wall_s")) in (int, float):
            if not isinstance(budget_ovr, dict):
                budget_ovr = {}
                overrides["budget"] = budget_ovr
            budget_ovr["wall_s"] = float(spec_budget["wall_s"]) + extend_wall_s
            wall_applied = True
        if wall_applied and isinstance(budget_ovr, dict):
            raw_max_gpus = budget_ovr.get("max_concurrent_gpus", spec_budget.get("max_concurrent_gpus", 1))
            gpu_mult = max(1, int(raw_max_gpus)) if isinstance(raw_max_gpus, (int, float)) and not isinstance(raw_max_gpus, bool) else 1
            if type(budget_ovr.get("gpu_s")) in (int, float) and float(budget_ovr["gpu_s"]) > 0:
                budget_ovr["gpu_s"] = float(budget_ovr["gpu_s"]) + float(extend_wall_s) * gpu_mult
            elif type(spec_budget.get("gpu_s")) in (int, float) and float(spec_budget["gpu_s"]) > 0:
                budget_ovr["gpu_s"] = float(spec_budget["gpu_s"]) + float(extend_wall_s) * gpu_mult

    if extend_attempts is not None and extend_attempts > 0:
        stop_key = "iteration_stop" if "iteration_stop" in overrides else ("stop" if "stop" in overrides else None)
        if stop_key is not None and isinstance(overrides.get(stop_key), dict):
            stop_ovr = overrides[stop_key]
            if type(stop_ovr.get("max_attempts")) is int:
                stop_ovr["max_attempts"] = int(stop_ovr["max_attempts"]) + extend_attempts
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
    is_fresh_fork = (
        (root / FORK_LINEAGE_REL).is_file()
        and not (root / FORK_LINEAGE_REL).is_symlink()
        and not _owner_path(root).is_symlink()
        and not _owner_path(root).exists()
        and verdict.get("reason") == "no_owner"
    )
    blockers = [
        facet
        for facet in resumability.blockers
        if not (
            facet.name == "ownership"
            and not verdict.get("owned")
            and (force_takeover or is_fresh_fork)
        )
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

    # 5b. Keep worker.runtime_source_root aligned with the active controller revision on resume.
    if not check_only:
        rc_path = root / "control" / "run_config.json"
        if rc_path.is_file() and not rc_path.is_symlink():
            cur_cfg = _read_json_file(rc_path, label="control/run_config.json")
            rebound_cfg = rebind_runtime_source_root(cur_cfg)
            if rebound_cfg != cur_cfg:
                _write_json_atomic(rc_path, rebound_cfg)
            auth_path = root / "control" / "authority.json"
            if auth_path.is_file() and not auth_path.is_symlink():
                cur_auth = _read_json_file(auth_path, label="control/authority.json")
                new_auth = refresh_forked_authority(root, cur_auth)
                if new_auth != cur_auth:
                    _write_json_atomic(auth_path, new_auth)

    # 6. Resolve latest completed attempt checkpoint.
    completed = _completed_history_ids(root)
    latest_completed = completed[-1] if completed else None
    _run_id, harness, session_id = _read_run_identity(root)
    checkpoint_info = _resolve_attempt_checkpoint(
        root, latest_completed, harness=harness, session_id=session_id
    )
    staged_checkpoint: dict[str, Any] | None = None
    if not check_only:
        if checkpoint_info is not None:
            staged_checkpoint = _stage_resume_checkpoint_into_agent_stage(
                root,
                checkpoint_info,
                harness=harness,
                session_id=session_id,
                source_root=root,
            )
        else:
            # Upper layer or run with 0 completed attempts: still try staging its native session!
            upper = stage_upper_layer_resume_checkpoint(
                root, root, harness=harness or None, session_id=session_id or None
            )
            if upper.get("staged"):
                staged_checkpoint = {
                    "staged_resume_checkpoint": upper["resume_checkpoint"],
                    "archive_sha256": upper["archive_sha256"],
                    "workspace_staging": {"source": "none", "entries": 0},
                }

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
        "attempt_checkpoint": _sanitize_checkpoint_for_json(checkpoint_info),
        "staged_checkpoint": staged_checkpoint,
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
    forked_config = rebind_control_host(forked_config)
    forked_config = rebind_runtime_source_root(forked_config)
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
                        _safe_copy_path(ref_path, dst_frozen_root / rel, source_root=source, link_large_files=True)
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
                        _safe_copy_path(fpath, dst_frozen_root / rel, source_root=source, link_large_files=True)
                        copied_frozen.add(rel)
                    continue
            for candidate_entry in (src_frozen_root / aid,):
                if candidate_entry.exists():
                    rel = candidate_entry.resolve().relative_to(src_frozen_root.resolve())
                    if rel not in copied_frozen:
                        _safe_copy_path(candidate_entry, dst_frozen_root / rel, source_root=source, link_large_files=True)
                        copied_frozen.add(rel)

    # 5. Copy heval/evaluation_runs/<aid> and heval/attempt_claims/<aid> for references + 1..K.
    src_eval_runs = source / "heval" / "evaluation_runs"
    dst_eval_runs = target / "heval" / "evaluation_runs"
    for aid in kept_eval_ids:
        src_run = src_eval_runs / aid
        if src_run.exists():
            _safe_copy_path(src_run, dst_eval_runs / aid, source_root=source, link_large_files=True)
        src_claim = source / "heval" / "attempt_claims" / aid
        if src_claim.exists():
            _safe_copy_path(src_claim, target / "heval" / "attempt_claims" / aid, source_root=source)

    _rebind_forked_evaluation_backend_states(target / "heval", source_prefixes, target_resolved)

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
                    if type(tspec["budget"].get("gpu_s")) in (int, float) and float(tspec["budget"]["gpu_s"]) > 0:
                        raw_mg = tspec["budget"].get("max_concurrent_gpus", 1)
                        gm = max(1, int(raw_mg)) if isinstance(raw_mg, (int, float)) and not isinstance(raw_mg, bool) else 1
                        tspec["budget"]["gpu_s"] = float(tspec["budget"]["gpu_s"]) + float(extend_wall_s) * gm
                if attempts_applied_in_cfg and ext_attempts:
                    def _bump_max(mapping):
                        if isinstance(mapping, dict) and type(mapping.get("max_attempts")) is int:
                            mapping["max_attempts"] = int(mapping["max_attempts"]) + ext_attempts
                    extra = tspec.get("extra")
                    if isinstance(extra, dict):
                        _bump_max(extra.get("iteration_stop"))
                        aib = extra.get("agent_iteration_budget")
                        if isinstance(aib, dict):
                            _bump_max(aib.get("effective"))
                            from multivac_rsi.iteration_stop import budget_record
                            cfg_as = aib.get("configured_as")
                            if not cfg_as or cfg_as == "task package":
                                cfg_as = "overrides.iteration_stop"
                            extra["agent_iteration_budget"] = budget_record(
                                aib.get("effective"),
                                aib.get("package_declared"),
                                configured_as=cfg_as,
                            )
                        egoals = extra.get("evaluation_goals")
                        if isinstance(egoals, dict) and isinstance(egoals.get("targets"), list):
                            for tgt in egoals["targets"]:
                                if isinstance(tgt, dict):
                                    _bump_max(tgt.get("stop"))
                        extra_ri = extra.get("run_intent")
                        if isinstance(extra_ri, dict):
                            _bump_max(extra_ri.get("iteration_stop"))
                            _bump_max(extra_ri.get("stop"))
                            extra_ri_ev = extra_ri.get("evaluation")
                            if isinstance(extra_ri_ev, dict):
                                _bump_max(extra_ri_ev.get("stop"))
                    ri = cfg_copy.get("run_intent")
                    if isinstance(ri, dict):
                        _bump_max(ri.get("iteration_stop"))
                        ri_ev = ri.get("evaluation")
                        if isinstance(ri_ev, dict):
                            _bump_max(ri_ev.get("stop"))
            auth_doc = RunAuthority(cfg_copy).document()
        auth_doc = refresh_forked_authority(target, auth_doc)
        _write_json_atomic(target / "control" / "authority.json", auth_doc)

    # 7b. Copy retained private task protocol (control/task, control/objects, control/references,
    # control/heldout_fingerprints.json, control/observation.json) when present so
    # ConfiguredTaskSetup.restore_agent() / bind_worker_for_resume() / HeldOutGuard work cleanly on forks.
    for rel_ctrl in (Path("control") / "task", Path("control") / "objects", Path("control") / "references"):
        src_ctrl = source / rel_ctrl
        if src_ctrl.is_dir() and not src_ctrl.is_symlink():
            _safe_copy_path(src_ctrl, target / rel_ctrl, source_root=source, link_large_files=False)
    for rel_ctrl_file in (
        Path("control") / "heldout_fingerprints.json",
        Path("control") / "observation.json",
    ):
        src_file = source / rel_ctrl_file
        if src_file.is_file() and not src_file.is_symlink():
            _safe_copy_path(src_file, target / rel_ctrl_file, source_root=source, link_large_files=False)

    # 8. Resolve attempt-K checkpoint bundle and stage workspace / session archive.
    checkpoint_info = _resolve_attempt_checkpoint(
        source, after_attempt, harness=harness, session_id=session_id
    )
    cutoff_line_count: int | None = None
    if isinstance(checkpoint_info, Mapping):
        if type(checkpoint_info.get("ledger_line_count")) is int:
            cutoff_line_count = int(checkpoint_info["ledger_line_count"])
        elif isinstance(checkpoint_info.get("ledger"), Mapping) and type(checkpoint_info["ledger"].get("line_count")) is int:
            cutoff_line_count = int(checkpoint_info["ledger"]["line_count"])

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

    # 9b. Copy clean monitor_trajectory.jsonl prefix through after_attempt so run_facts.chart()
    # preserves reference + attempts 1..K without post-K contamination.
    _copy_trajectory_prefix(
        source,
        target,
        after_attempt=after_attempt,
        dropped_attempts=dropped_attempts,
    )

    # 10. Copy full agent_stage/ (public task assets such as dev/ instances & checker plus .rsi/)
    # and workspace/.rsi/ stage context.
    src_ws_rsi = source / "workspace" / ".rsi"
    if src_ws_rsi.is_dir() and not src_ws_rsi.is_symlink():
        _safe_copy_path(src_ws_rsi, target / "workspace" / ".rsi", source_root=source)
    src_agent_stage = source / "agent_stage"
    if src_agent_stage.is_dir() and not src_agent_stage.is_symlink():
        _safe_copy_path(src_agent_stage, target / "agent_stage", source_root=source)

    # 11. Stage attempt-K workspace & native session checkpoint bundle into agent_stage/.rsi/resume_checkpoint.tar.gz.
    agent_stage_result = _stage_resume_checkpoint_into_agent_stage(
        target,
        checkpoint_info,
        harness=harness,
        session_id=session_id,
        source_root=source,
    )

    # Keep workspace/.rsi/run_intent.json and agent_stage/.rsi/run_intent.json
    # synchronized with any extended max_attempts so prepare_in_place_resume and
    # Host.from_task_package -> write_run_intent agree byte-for-byte.
    if attempts_applied_in_cfg and ext_attempts:
        for ri_path in (
            target / "workspace" / ".rsi" / "run_intent.json",
            target / "agent_stage" / ".rsi" / "run_intent.json",
        ):
            if ri_path.is_file() and not ri_path.is_symlink():
                ri_doc = json.loads(ri_path.read_text(encoding="utf-8"))
                if isinstance(ri_doc, dict):
                    for key in ("iteration_stop", "stop"):
                        blk = ri_doc.get(key)
                        if isinstance(blk, dict) and type(blk.get("max_attempts")) is int:
                            blk["max_attempts"] = int(blk["max_attempts"]) + ext_attempts
                    ev_blk = ri_doc.get("evaluation")
                    if isinstance(ev_blk, dict):
                        ev_stop = ev_blk.get("stop")
                        if isinstance(ev_stop, dict) and type(ev_stop.get("max_attempts")) is int:
                            ev_stop["max_attempts"] = int(ev_stop["max_attempts"]) + ext_attempts
                    ri_path.write_text(
                        json.dumps(ri_doc, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                        encoding="utf-8",
                    )
    staged_dir = target / "control" / "staged_checkpoint"
    staged_meta: dict[str, Any] = {
        "schema_version": FORK_CHECKPOINT_SCHEMA,
        "attempt_id": after_attempt,
        "parent_run_id": parent_run_id,
        "harness": (
            checkpoint_info.get("harness")
            if isinstance(checkpoint_info, Mapping) and checkpoint_info.get("harness")
            else (harness or None)
        ),
        "session_id": (
            checkpoint_info.get("session_id")
            if isinstance(checkpoint_info, Mapping) and checkpoint_info.get("session_id")
            else (session_id or None)
        ),
        "source": (checkpoint_info.get("source") if isinstance(checkpoint_info, Mapping) else "fallback"),
        "staged_session_archive": agent_stage_result.get("staged_resume_checkpoint"),
        "staged_resume_checkpoint": agent_stage_result.get("staged_resume_checkpoint"),
        "archive_sha256": agent_stage_result.get("archive_sha256"),
        "staged_workspace_source": None,
        "workspace_staging": agent_stage_result.get("workspace_staging"),
    }
    if isinstance(checkpoint_info, Mapping):
        if staged_meta["staged_session_archive"] is None:
            for key in ("session_archive_path", "session_archive", "archive_path", "native_checkpoint_archive"):
                val = checkpoint_info.get(key)
                if isinstance(val, str) and val:
                    arch = Path(val)
                    if arch.is_file() and _is_within(arch, source):
                        dst_arch = staged_dir / arch.name
                        _safe_copy_path(arch, dst_arch, source_root=source)
                        staged_meta["staged_session_archive"] = str(dst_arch)
                        break
        for key in ("workspace_archive_path", "workspace_archive", "workspace_path", "frozen_candidate_path"):
            val = checkpoint_info.get(key)
            if isinstance(val, str) and val:
                ws_src = Path(val)
                if ws_src.exists() and _is_within(ws_src, source):
                    dst_ws = staged_dir / ("workspace_" + ws_src.name)
                    _safe_copy_path(ws_src, dst_ws, source_root=source, link_large_files=False)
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
    "stage_upper_layer_resume_checkpoint",
    "validate_resume_vs_fork_mode",
]
