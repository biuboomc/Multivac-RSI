"""Child runs: a layer run starts and observes the run of the layer below it.

In a layer stack (``multivac_rsi.layer_link``) every upper layer run has exactly one
child: the run of the layer below, a complete configured run with its own
controller process, Host, budget and Monitor files in
``<parent run_dir>/children/<child_id>/run``. The child's control socket serves
the parent its status (including the layer boundary), its Agent's live event
log, the boundary release and harness installation, and ssh to the child's
units when the stack allows it.

The parent charges the finished child's ledger usage to its own budget. A child
controller stops when its parent controller is gone; the parent stops its child
when it stops.

Owner and driver
----------------
The **owner** is the run that started the child (``Popen``): it reaps it,
charges it and is the parent its ``_watch_parent`` checks, and that never
moves. The **driver** is whoever may release the child's boundary and apply
a harness, loop or patch to it -- a lease on the child's ``LayerLink`` held by
a token (``layer_claim`` / ``layer_handoff``, accepted only while the boundary
is held). The owner claims it at the first boundary and may hand it to an
**adopter**: another service that built a handle on the same child with
:meth:`ChildRunService.adopt`, without starting anything. An adopter drives,
heartbeats, and cannot reap or stop; its ``stop`` is routed to the owner. A
driver that stops heartbeating loses the lease back to the owner.
"""
from __future__ import annotations

import ast
import base64
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
from typing import Any, Mapping
import uuid

CHILD_SCHEMA = "multivac_rsi.child_run.v1"
CHILDREN_DIR = "children"
PURPOSES = ("layer",)
TRACE_FILE = ".rsi/harness_trajectory.jsonl"
#: Child unit roles a parent may ssh into; evaluator units are never reachable.
SSH_ROLES = frozenset({"agent", "worker", "train", "infer"})
_ID = re.compile(r"[a-z][a-z0-9-]{2,40}")
_SECRET = re.compile(r"(sk-[A-Za-z0-9_-]{8,}|Bearer\s+[A-Za-z0-9._~+/=-]{8,})")
_READ_LIMIT = 262144
#: Control ops that act on the child's boundary, and so carry the driver token.
DRIVER_OPS = frozenset({"layer_release", "layer_apply_harness", "layer_apply_loop", "layer_apply_patch",
                        "layer_heartbeat", "layer_upper_view", "layer_proposal"})


#: How far a run's children are followed. A layered run nests one level per
#: layer, and the depth is bounded so a symlink loop or a run written under
#: its own child cannot walk forever.
MAX_CHILD_DEPTH = 8
FORK_LINEAGE_REL = "control/fork_lineage.json"
FORK_LINEAGE_SCHEMA = "multivac_rsi.fork_lineage.v1"
_TERMINAL_MONITOR_STOPS = frozenset({
    "selected", "budget", "max_attempts", "target_reached",
    "exhausted", "finished", "completed", "no_improvement", "converged",
})


def child_runs(run_dir, *, max_depth: int = MAX_CHILD_DEPTH) -> list:
    """Every nested child run under ``run_dir``, outermost first.

    A layered run does its work in a child: on this site 67 of 176 runs have
    one, and the child holds the trajectory -- 629 rows against a parent whose
    own journal is mostly ``layer.await``. So a console that lists only the
    top level shows a reader the waiting and not the work.

    Symlinked children are skipped rather than followed: a run directory is a
    site's evidence and a link out of it is not part of this run.
    """
    found: list = []

    def walk(path, depth: int) -> None:
        children = Path(path) / CHILDREN_DIR
        if depth >= max_depth or not children.is_dir() or children.is_symlink():
            return
        for child in sorted(children.glob("*/run")):
            if child.is_symlink() or child.parent.is_symlink() or not child.is_dir():
                continue
            found.append(child)
            walk(child, depth + 1)

    walk(Path(run_dir), 0)
    return found


def child_run_id(run_dir, child) -> str:
    """How a console addresses one child of ``run_dir``: its path below it."""
    return Path(child).relative_to(Path(run_dir)).as_posix()


def child_run_path(run_dir, child_id: str):
    """The child ``child_id`` names, or ``None`` if it names anything else.

    The id comes from a request, so it never builds a path by itself: it is
    matched against the children actually found under the run.
    """
    run_dir = Path(run_dir)
    for child in child_runs(run_dir):
        if child_run_id(run_dir, child) == child_id:
            return child
    return None


def _no_symlink_components(base: Path, target: Path) -> bool:
    """True iff ``target`` stays strictly within ``base`` with no symlink component."""
    base = Path(base)
    target = Path(target)
    if base.is_symlink():
        return False
    try:
        rel = target.relative_to(base)
    except ValueError:
        return False
    cursor = base
    for part in rel.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            return False
    try:
        base_resolved = base.resolve()
        target_resolved = target.resolve()
    except OSError:
        return False
    return target_resolved == base_resolved or base_resolved in target_resolved.parents


def _safe_load_json_dict(base: Path, path: Path) -> dict | None:
    """Read a JSON mapping from ``path`` only if it is a regular non-symlink file inside ``base``."""
    if not _no_symlink_components(base, path) or not path.is_file():
        return None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _is_terminal_child_run(child_run: Path, *, containment_root: Path | None = None) -> bool:
    """Whether ``child_run`` already recorded a terminal completion (monitor result or promotion)."""
    base = Path(containment_root) if containment_root is not None else Path(child_run)
    monitor = _safe_load_json_dict(base, Path(child_run) / "control" / "monitor_result.json")
    if monitor is not None:
        if monitor.get("ok") is True:
            return True
        if str(monitor.get("state") or monitor.get("status") or "").strip().lower() == "completed":
            return True
        stop = monitor.get("stop")
        if isinstance(stop, str) and stop.strip().lower() in _TERMINAL_MONITOR_STOPS:
            return True
    for rel in (
        Path("control") / "self_iteration" / "promotion.json",
        Path("control") / "promotion.json",
        Path("promotion.json"),
    ):
        promo = _safe_load_json_dict(base, Path(child_run) / rel)
        if promo is not None:
            if promo.get("terminal") is False:
                continue
            status = str(promo.get("status") or "").strip().lower()
            if status in {"in_progress", "pending", "running"}:
                continue
            return True
    return False


def find_unfinished_child(run_dir: Path) -> dict | None:
    """Locate an active/interrupted child run under ``run_dir/children/<child_id>/run``.

    Symlink-safe: any symlinked ``children`` directory, child entry, ``run``
    directory, ``control`` directory, or ``run_config.json`` is rejected.
    A child is considered unfinished when it has a valid ``control/run_config.json``
    and no terminal completed ``monitor_result.json`` (nor terminal ``promotion.json``).
    """
    base = Path(run_dir)
    if base.is_symlink() or not base.is_dir():
        return None
    children_dir = base / CHILDREN_DIR
    if not _no_symlink_components(base, children_dir) or not children_dir.is_dir():
        return None
    candidates: list[dict] = []
    try:
        entries = sorted(children_dir.iterdir(), key=lambda p: p.name)
    except OSError:
        return None
    for entry in entries:
        name = entry.name
        if not name or name.startswith(".") or "/" in name or "\\" in name or name in {".", ".."}:
            continue
        if not _no_symlink_components(base, entry) or not entry.is_dir():
            continue
        child_run = entry / "run"
        if not _no_symlink_components(base, child_run) or not child_run.is_dir():
            continue
        config_path = child_run / "control" / "run_config.json"
        cfg = _safe_load_json_dict(base, config_path)
        if cfg is None:
            continue
        if _is_terminal_child_run(child_run, containment_root=base):
            continue
        meta = _safe_load_json_dict(base, entry / "child.json") or {}
        ctrl = cfg.get("child_control") if isinstance(cfg.get("child_control"), dict) else {}
        candidates.append({
            "child_id": name,
            "root": entry,
            "run_dir": child_run,
            "config_path": config_path,
            "purpose": str(meta.get("purpose") or ctrl.get("purpose") or "layer"),
            "harness_sha256": str(meta.get("harness_sha256") or ""),
            "started_at": meta.get("started_at"),
            "state": str(meta.get("state") or "interrupted"),
            "child_record": meta,
        })
    if not candidates:
        return None
    candidates.sort(key=lambda item: (
        float(item["started_at"]) if isinstance(item.get("started_at"), (int, float))
        and not isinstance(item.get("started_at"), bool) else 0.0,
        item["child_id"],
    ))
    return candidates[-1]


def _broker_state_owns_attempt(state: Mapping[str, Any], attempt_id: str) -> bool:
    history = state.get("history")
    if isinstance(history, list):
        for item in history:
            if isinstance(item, Mapping) and item.get("attempt_id") == attempt_id:
                return True
    for dict_key in ("scores", "submission_outcomes", "candidate_evaluations", "reference_evaluations"):
        mapping = state.get(dict_key)
        if isinstance(mapping, Mapping) and attempt_id in mapping:
            return True
    references = state.get("references")
    if isinstance(references, Mapping):
        for item in references.values():
            if isinstance(item, Mapping) and item.get("attempt_id") == attempt_id:
                return True
    if state.get("selected_attempt_id") == attempt_id or state.get("target_attempt_id") == attempt_id:
        return True
    retired = state.get("retired_reference_attempts")
    if isinstance(retired, list) and attempt_id in retired:
        return True
    attempts = state.get("attempts")
    if isinstance(attempts, Mapping) and attempt_id in attempts:
        return True
    if isinstance(attempts, list):
        for item in attempts:
            if item == attempt_id or (isinstance(item, Mapping) and item.get("attempt_id") == attempt_id):
                return True
    return False


def locate_attempt_in_tree(root_run_dir: Path, attempt_id: str) -> list[Path]:
    """Locate the chain ``[root_run_dir, ..., leaf_run_dir]`` owning ``attempt_id``.

    Walks ``heval/broker_state.json`` at ``root_run_dir`` and recursively across
    non-symlink ``children/<child_id>/run`` descendants (1-layer, 2-layer, 3-layer,
    up to :data:`MAX_CHILD_DEPTH`). Enforces strict symlink containment inside
    ``root_run_dir``; symlinked directories or broker state files are skipped.
    Returns ``[]`` if ``attempt_id`` is not owned by any non-symlink run in the tree.
    """
    if not isinstance(attempt_id, str) or not attempt_id.strip():
        raise ValueError("attempt_id must be a non-empty string")
    root = Path(root_run_dir)
    if root.is_symlink() or not root.is_dir():
        return []

    def walk(current: Path, chain: list[Path], depth: int) -> list[Path]:
        broker = _safe_load_json_dict(root, current / "heval" / "broker_state.json")
        if broker is not None and _broker_state_owns_attempt(broker, attempt_id):
            return chain
        if depth >= MAX_CHILD_DEPTH:
            return []
        children_dir = current / CHILDREN_DIR
        if not _no_symlink_components(root, children_dir) or not children_dir.is_dir():
            return []
        try:
            entries = sorted(children_dir.iterdir(), key=lambda p: p.name)
        except OSError:
            return []
        for entry in entries:
            if not _no_symlink_components(root, entry) or not entry.is_dir():
                continue
            child_run = entry / "run"
            if not _no_symlink_components(root, child_run) or not child_run.is_dir():
                continue
            found = walk(child_run, [*chain, child_run], depth + 1)
            if found:
                return found
        return []

    return walk(root, [root], 0)


def _rewrite_path_strings(value: Any, replacements: list[tuple[str, str]]) -> Any:
    if isinstance(value, str):
        for old, new in replacements:
            if old and old in value:
                value = value.replace(old, new)
        return value
    if isinstance(value, list):
        return [_rewrite_path_strings(item, replacements) for item in value]
    if isinstance(value, dict):
        return {k: _rewrite_path_strings(v, replacements) for k, v in value.items()}
    return value


def _copy_file_safe(base: Path, src: Path, dst: Path) -> bool:
    if not _no_symlink_components(base, src) or not src.is_file():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def _copy_tree_safe(
    base: Path,
    src_dir: Path,
    dst_dir: Path,
    *,
    rewrite_json_replacements: list[tuple[str, str]] | None = None,
) -> bool:
    """Recursively copy regular files under ``src_dir`` into ``dst_dir``, skipping symlinks."""
    if not _no_symlink_components(base, src_dir) or not src_dir.is_dir():
        return False
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in sorted(src_dir.iterdir(), key=lambda p: p.name):
        if item.is_symlink() or not _no_symlink_components(base, item):
            continue
        target = dst_dir / item.name
        if item.is_dir():
            _copy_tree_safe(base, item, target, rewrite_json_replacements=rewrite_json_replacements)
        elif item.is_file():
            if rewrite_json_replacements and item.suffix == ".json":
                try:
                    parsed = json.loads(item.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    shutil.copy2(item, target)
                else:
                    rewritten = _rewrite_path_strings(parsed, rewrite_json_replacements)
                    target.write_text(json.dumps(rewritten, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
            else:
                shutil.copy2(item, target)
    return True


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(dict(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _lineage_parent_id(source_root: Path, src_layer: Path, index: int) -> str:
    if index == 0:
        return source_root.name
    try:
        rel = src_layer.relative_to(source_root).as_posix()
    except ValueError:
        return src_layer.name
    return f"{source_root.name}/{rel}"


def _trim_forked_layer_state(
    layer_dir: Path,
    *,
    after_attempt: str,
    cutoff_ts: float | None,
    parse_ts,
) -> None:
    """Trim upper-layer ``control/layer/`` records to ``after_attempt`` on fork.

    Removes post-``after_attempt`` rounds (such as trailing ``fin-*`` held-out
    finalization rounds or dropped later attempts) from ``history.json``,
    clamps ``handled_round``, resets terminal fields (``finished``, ``lower``,
    ``open_activation``), and filters ``activations.jsonl`` / ``laps.jsonl`` so
    forked upper layers and Runs UI ``lap`` counts align cleanly with the fork
    anchor.
    """
    if layer_dir.is_symlink() or not layer_dir.is_dir():
        return
    max_round: int | None = None
    hist_path = layer_dir / "history.json"
    if hist_path.is_file() and not hist_path.is_symlink():
        try:
            doc = json.loads(hist_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            doc = None
        if isinstance(doc, dict):
            rounds = doc.get("rounds")
            if isinstance(rounds, list):
                anchor_idx = next(
                    (
                        i
                        for i, item in enumerate(rounds)
                        if isinstance(item, dict) and item.get("attempt_id") == after_attempt
                    ),
                    None,
                )
                if anchor_idx is not None:
                    kept_rounds = list(rounds[: anchor_idx + 1])
                elif cutoff_ts is not None:
                    kept_rounds = []
                    for item in rounds:
                        if not isinstance(item, dict):
                            continue
                        r_ts = parse_ts(item.get("at") or item.get("ts"))
                        if r_ts is not None and r_ts > cutoff_ts:
                            continue
                        kept_rounds.append(item)
                else:
                    kept_rounds = list(rounds)
                doc["rounds"] = kept_rounds
                int_rounds = [
                    int(item["round"])
                    for item in kept_rounds
                    if isinstance(item, dict) and type(item.get("round")) is int
                ]
                max_round = max(int_rounds, default=0)
            if max_round is not None:
                if type(doc.get("handled_round")) is int and int(doc["handled_round"]) > max_round:
                    doc["handled_round"] = max_round
                acts = doc.get("activations")
                if isinstance(acts, list):
                    kept_acts = []
                    for act in acts:
                        if not isinstance(act, dict):
                            continue
                        if type(act.get("round")) is int and int(act["round"]) > max_round:
                            continue
                        if cutoff_ts is not None:
                            a_ts = parse_ts(act.get("closed_at") or act.get("opened_at"))
                            if a_ts is not None and a_ts > cutoff_ts:
                                continue
                        kept_acts.append(act)
                    doc["activations"] = kept_acts
            doc["finished"] = False
            doc["lower"] = None
            doc["open_activation"] = None
            _write_json_atomic(hist_path, doc)

    for jsonl_name, check_ts in (("activations.jsonl", True), ("laps.jsonl", False)):
        fp = layer_dir / jsonl_name
        if not fp.is_file() or fp.is_symlink():
            continue
        kept_lines: list[str] = []
        for raw_line in fp.read_text(encoding="utf-8", errors="replace").splitlines():
            if not raw_line.strip():
                continue
            try:
                row = json.loads(raw_line)
            except ValueError:
                continue
            if not isinstance(row, dict):
                continue
            if max_round is not None and type(row.get("round")) is int and int(row["round"]) > max_round:
                continue
            if check_ts and cutoff_ts is not None:
                r_ts = parse_ts(row.get("closed_at") or row.get("opened_at"))
                if r_ts is not None and r_ts > cutoff_ts:
                    continue
            kept_lines.append(raw_line)
        with fp.open("w", encoding="utf-8") as stream:
            for raw_line in kept_lines:
                stream.write(raw_line + "\n")
            stream.flush()
            os.fsync(stream.fileno())


def fork_layer_chain(
    source_root: Path,
    *,
    after_attempt: str,
    target_root: Path,
    fork_leaf_fn,
    now_wall: float | None = None,
    extend_wall_s: float | None = None,
) -> dict:
    """Fork a 1-, 2-, or 3-layer stack cleanly at ``after_attempt`` without mutating ``source_root``.

    Locates the owning chain ``[L_top, ..., L_leaf]`` via :func:`locate_attempt_in_tree`,
    copies/forks each upper layer's ``control/run_config.json``, ``control/fork_lineage.json``,
    ``control/layer/``, ``ledger.jsonl``, ``loop/``, ``agent_stage/``, and ``agent_process/``
    into ``target_root/children/<child_id>/run`` (rewriting path references cleanly), and
    delegates the leaf layer fork to ``fork_leaf_fn(leaf_source, after_attempt=...,
    target_run_dir=..., now_wall=...)``.
    """
    if not callable(fork_leaf_fn):
        raise TypeError("fork_leaf_fn must be callable")
    source_root = Path(source_root)
    target_root = Path(target_root)
    if source_root.is_symlink() or not source_root.is_dir():
        raise ChildRunError("source_root must be an existing non-symlink directory", "invalid")
    if target_root.is_symlink():
        raise ChildRunError("target_root cannot be a symlink", "invalid")
    src_resolved = source_root.resolve()
    dst_resolved = target_root.resolve()
    if dst_resolved == src_resolved or src_resolved in dst_resolved.parents:
        raise ChildRunError("target_root cannot be inside source_root", "invalid")
    if target_root.exists() and any(target_root.iterdir()):
        raise ChildRunError("target_root already exists and is not empty", "exists")

    chain = locate_attempt_in_tree(source_root, after_attempt)
    if not chain:
        raise ChildRunError(f"attempt {after_attempt!r} not found in run tree", "not_found")

    ts = float(now_wall) if now_wall is not None else time.time()
    dst_dirs: list[Path] = [target_root]
    for src_child in chain[1:]:
        child_id = src_child.parent.name
        dst_dirs.append(dst_dirs[-1] / CHILDREN_DIR / child_id / "run")

    # Longest-prefix-first replacements for both raw and resolved path forms.
    replacement_map: dict[str, str] = {}
    for src_dir, dst_dir in zip(chain, dst_dirs):
        replacement_map[str(src_dir)] = str(dst_dir)
        replacement_map[str(src_dir.resolve())] = str(dst_dir)
        if src_dir != source_root:
            replacement_map[str(src_dir.parent)] = str(dst_dir.parent)
            replacement_map[str(src_dir.parent.resolve())] = str(dst_dir.parent)
    replacements = sorted(replacement_map.items(), key=lambda pair: len(pair[0]), reverse=True)

    # Determine the leaf attempt cutoff timestamp so upper layers roll back cleanly to after_attempt.
    from multivac_rsi.run_fork import _attempt_cutoff_ts, _parse_event_ts
    cutoff_ts = _attempt_cutoff_ts(chain[-1], after_attempt)

    # Copy upper layers (0 .. len(chain) - 2) without mutating source_root.
    stack_depth = len(chain)
    for idx in range(stack_depth - 1):
        src_layer = chain[idx]
        dst_layer = dst_dirs[idx]
        dst_layer.mkdir(parents=True, exist_ok=True)

        src_cfg = _safe_load_json_dict(source_root, src_layer / "control" / "run_config.json")
        if src_cfg is not None:
            rewritten_cfg = _rewrite_path_strings(src_cfg, replacements)
            try:
                from multivac_rsi.run_fork import rebind_control_host, rebind_runtime_source_root
                rewritten_cfg = rebind_control_host(rewritten_cfg)
                rewritten_cfg = rebind_runtime_source_root(rewritten_cfg)
            except ImportError:
                pass
            if extend_wall_s is not None and extend_wall_s > 0:
                ag = rewritten_cfg.get("agent")
                if isinstance(ag, dict) and type(ag.get("timeout_s")) in (int, float):
                    ag["timeout_s"] = int(float(ag["timeout_s"]) + float(extend_wall_s))
                comp = rewritten_cfg.get("compute")
                comp_opts = comp.get("options") if isinstance(comp, dict) else None
                if isinstance(comp_opts, dict) and type(comp_opts.get("placeholder_max_s")) in (int, float):
                    comp_opts["placeholder_max_s"] = int(float(comp_opts["placeholder_max_s"]) + float(extend_wall_s))
                ts_opts = (rewritten_cfg.get("task_setup") or {}).get("options") if isinstance(rewritten_cfg.get("task_setup"), dict) else None
                if isinstance(ts_opts, dict):
                    ovr_b = (ts_opts.get("overrides") or {}).get("budget") if isinstance(ts_opts.get("overrides"), dict) else None
                    if isinstance(ovr_b, dict) and type(ovr_b.get("gpu_s")) in (int, float) and float(ovr_b["gpu_s"]) > 0:
                        raw_mg = ovr_b.get("max_concurrent_gpus", 1)
                        gm = max(1, int(raw_mg)) if isinstance(raw_mg, (int, float)) and not isinstance(raw_mg, bool) else 1
                        ovr_b["gpu_s"] = float(ovr_b["gpu_s"]) + float(extend_wall_s) * gm
                    ev_b = ((ts_opts.get("evaluation") or {}).get("options") or {}).get("budget") if isinstance(ts_opts.get("evaluation"), dict) else None
                    if isinstance(ev_b, dict) and type(ev_b.get("gpu_s")) in (int, float) and float(ev_b["gpu_s"]) > 0:
                        raw_mg = ev_b.get("max_concurrent_gpus", 1)
                        gm = max(1, int(raw_mg)) if isinstance(raw_mg, (int, float)) and not isinstance(raw_mg, bool) else 1
                        ev_b["gpu_s"] = float(ev_b["gpu_s"]) + float(extend_wall_s) * gm
            rewritten_cfg["run_dir"] = str(dst_layer)
            _write_json_atomic(dst_layer / "control" / "run_config.json", rewritten_cfg)

        harness_name = ""
        if isinstance(src_cfg, dict):
            agent = src_cfg.get("agent")
            if isinstance(agent, dict) and isinstance(agent.get("harness"), str):
                harness_name = agent["harness"]

        lineage_doc = {
            "schema_version": FORK_LINEAGE_SCHEMA,
            "parent_run_id": _lineage_parent_id(source_root, src_layer, idx),
            "parent_run_dir": str(src_layer),
            "forked_after_attempt": after_attempt,
            "forked_at_wall": ts,
            "harness": harness_name,
            "depth": idx,
            "stack_depth": stack_depth,
        }
        _write_json_atomic(dst_layer / FORK_LINEAGE_REL, lineage_doc)

        active_child_id = chain[idx + 1].parent.name
        active_child_ref = f"child:{active_child_id}"
        src_upper_ledger = src_layer / "ledger.jsonl"
        dst_upper_ledger = dst_layer / "ledger.jsonl"
        if _no_symlink_components(source_root, src_upper_ledger) and src_upper_ledger.is_file():
            kept_ledger: list[str] = []
            for raw_line in src_upper_ledger.read_text(encoding="utf-8", errors="replace").splitlines():
                if not raw_line.strip():
                    continue
                try:
                    entry = json.loads(raw_line)
                except ValueError:
                    break
                if not isinstance(entry, dict) or "kind" not in entry or "ts" not in entry:
                    continue
                if (
                    entry.get("kind") == "child_run"
                    and str(entry.get("ref") or "").split(":ep:", 1)[0] == active_child_ref
                ):
                    # Fork re-opens the active child layer live; drop its prior terminal/episode rollup
                    # while preserving earlier completed sibling child rollups (<= cutoff_ts).
                    continue
                e_ts = _parse_event_ts(entry.get("ts"))
                if e_ts is None:
                    continue
                if (
                    cutoff_ts is not None
                    and e_ts > cutoff_ts
                    and not (entry.get("kind") == "note" and entry.get("ref") == "budget.start")
                ):
                    continue
                kept_ledger.append(raw_line)
            dst_upper_ledger.parent.mkdir(parents=True, exist_ok=True)
            with dst_upper_ledger.open("w", encoding="utf-8") as stream:
                for raw_line in kept_ledger:
                    stream.write(raw_line + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            try:
                from multivac_rsi.budget import Ledger, LedgerKind
                upper_ledger = Ledger(dst_upper_ledger, load_existing=True)
                last_ts = max((float(e.ts) for e in upper_ledger), default=ts)
                paused_s = max(0.0, ts - last_ts)
                upper_ledger.record(
                    LedgerKind.NOTE,
                    ref="budget.resume",
                    charged=False,
                    note="forked_upper_layer_resume",
                    data={
                        "resumed_at_wall": ts,
                        "paused_wall_s": paused_s,
                        "resume_episode_id": f"fork-upper-{idx}-{int(ts)}",
                        **({"extend_wall_s": float(extend_wall_s)} if extend_wall_s is not None and extend_wall_s > 0 else {}),
                    },
                )
            except (OSError, ValueError):
                pass
        src_upper_traj = src_layer / "monitor_trajectory.jsonl"
        dst_upper_traj = dst_layer / "monitor_trajectory.jsonl"
        if _no_symlink_components(source_root, src_upper_traj) and src_upper_traj.is_file():
            kept_traj: list[str] = []
            for raw_line in src_upper_traj.read_text(encoding="utf-8", errors="replace").splitlines():
                if not raw_line.strip():
                    continue
                try:
                    row = json.loads(raw_line)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                ev_name = row.get("event")
                if ev_name in {"layer_upper_exhausted", "research_closed"}:
                    continue
                if ev_name == "child_run_finished" and row.get("child_id") == active_child_id:
                    continue
                if ev_name == "agent_session_end" and row.get("stop_reason") == "upper_graceful_finish":
                    continue
                r_ts = _parse_event_ts(row.get("ts") or row.get("at_wall"))
                if cutoff_ts is not None and r_ts is not None and r_ts > cutoff_ts:
                    continue
                kept_traj.append(raw_line)
            dst_upper_traj.parent.mkdir(parents=True, exist_ok=True)
            with dst_upper_traj.open("w", encoding="utf-8") as stream:
                for raw_line in kept_traj:
                    stream.write(raw_line + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        _copy_file_safe(source_root, src_layer / "task_spec.json", dst_layer / "task_spec.json")
        # Copy upper-layer startup authority & retained private control state required by Host.create(resume=True).
        src_auth_doc = _safe_load_json_dict(source_root, src_layer / "control" / "authority.json")
        if src_auth_doc is not None:
            from multivac_rsi.run_authority import RunAuthority
            cfg_body = src_auth_doc.get("configuration")
            if isinstance(cfg_body, dict):
                rewritten_auth_cfg = _rewrite_path_strings(cfg_body, replacements)
                if extend_wall_s is not None and extend_wall_s > 0:
                    tspec_a = rewritten_auth_cfg.get("task_spec")
                    b_a = tspec_a.get("budget") if isinstance(tspec_a, dict) else None
                    if isinstance(b_a, dict) and type(b_a.get("gpu_s")) in (int, float) and float(b_a["gpu_s"]) > 0:
                        raw_mg = b_a.get("max_concurrent_gpus", 1)
                        gm = max(1, int(raw_mg)) if isinstance(raw_mg, (int, float)) and not isinstance(raw_mg, bool) else 1
                        b_a["gpu_s"] = float(b_a["gpu_s"]) + float(extend_wall_s) * gm
                auth_doc_out = (
                    RunAuthority(rewritten_auth_cfg).document()
                    if rewritten_auth_cfg != cfg_body
                    else src_auth_doc
                )
            else:
                auth_doc_out = src_auth_doc
            from multivac_rsi.run_fork import refresh_forked_authority
            auth_doc_out = refresh_forked_authority(dst_layer, auth_doc_out)
            _write_json_atomic(dst_layer / "control" / "authority.json", auth_doc_out)
        _copy_file_safe(source_root, src_layer / "control" / "observation.json", dst_layer / "control" / "observation.json")
        _copy_tree_safe(source_root, src_layer / "control" / "task", dst_layer / "control" / "task")
        _copy_tree_safe(source_root, src_layer / "control" / "objects", dst_layer / "control" / "objects")
        _copy_tree_safe(source_root, src_layer / "control" / "references", dst_layer / "control" / "references")
        _copy_tree_safe(source_root, src_layer / "control" / "layer", dst_layer / "control" / "layer",
                        rewrite_json_replacements=replacements)
        _trim_forked_layer_state(
            dst_layer / "control" / "layer",
            after_attempt=after_attempt,
            cutoff_ts=cutoff_ts,
            parse_ts=_parse_event_ts,
        )
        _copy_tree_safe(source_root, src_layer / "heval", dst_layer / "heval",
                        rewrite_json_replacements=replacements)
        _copy_tree_safe(source_root, src_layer / "loop", dst_layer / "loop",
                        rewrite_json_replacements=replacements)
        _copy_tree_safe(source_root, src_layer / "workspace" / ".rsi", dst_layer / "workspace" / ".rsi")
        _copy_tree_safe(source_root, src_layer / "agent_stage", dst_layer / "agent_stage")
        # Do not carry stale post-exit report/session artifacts from a prior run into forked upper layers.
        (dst_layer / "agent_process").mkdir(parents=True, exist_ok=True)

        # Copy next child's wrapper metadata (harness/, child.json, source.json, overlay.json)
        # while leaving dst_dirs[idx + 1] untouched for the next iteration or fork_leaf_fn.
        src_child_wrapper = chain[idx + 1].parent
        dst_child_wrapper = dst_dirs[idx + 1].parent
        dst_child_wrapper.mkdir(parents=True, exist_ok=True)
        _copy_tree_safe(source_root, src_child_wrapper / "harness", dst_child_wrapper / "harness")
        for meta_name in ("child.json", "source.json", "overlay.json"):
            meta_src = src_child_wrapper / meta_name
            if not _no_symlink_components(source_root, meta_src) or not meta_src.is_file():
                continue
            try:
                parsed = json.loads(meta_src.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                _copy_file_safe(source_root, meta_src, dst_child_wrapper / meta_name)
            else:
                rewritten = _rewrite_path_strings(parsed, replacements)
                if meta_name in ("source.json", "overlay.json"):
                    from multivac_rsi.run_fork import (
                        rebind_control_host,
                        rebind_runtime_source_root,
                        _extract_cfg_advertise_hosts,
                    )
                    parent_hosts = _extract_cfg_advertise_hosts(src_cfg) if isinstance(src_cfg, dict) else ()
                    rewritten = rebind_control_host(rewritten, extra_old_hosts=parent_hosts)
                    rewritten = rebind_runtime_source_root(rewritten)
                if meta_name == "child.json" and isinstance(rewritten, dict):
                    old_start = rewritten.get("started_at")
                    old_end = cutoff_ts if cutoff_ts is not None else rewritten.get("ended_at")
                    if (
                        isinstance(old_start, (int, float)) and not isinstance(old_start, bool)
                        and isinstance(old_end, (int, float)) and not isinstance(old_end, bool)
                    ):
                        rewritten["prior_elapsed_s"] = max(0.0, float(old_end) - float(old_start))
                    rewritten["state"] = "interrupted"
                    rewritten.pop("ended_at", None)
                    rewritten.pop("returncode", None)
                    rewritten["pid"] = None
                dst_meta = dst_child_wrapper / meta_name
                dst_meta.write_text(json.dumps(rewritten, ensure_ascii=False, indent=2) + "\n",
                                    encoding="utf-8")

    leaf_source = chain[-1]
    leaf_target = dst_dirs[-1]
    leaf_result = fork_leaf_fn(
        leaf_source,
        after_attempt=after_attempt,
        target_run_dir=leaf_target,
        now_wall=ts,
    )

    leaf_lineage_path = leaf_target / FORK_LINEAGE_REL
    if not leaf_lineage_path.is_file():
        leaf_cfg = _safe_load_json_dict(source_root, leaf_source / "control" / "run_config.json") or {}
        leaf_agent = leaf_cfg.get("agent") if isinstance(leaf_cfg.get("agent"), dict) else {}
        _write_json_atomic(leaf_lineage_path, {
            "schema_version": FORK_LINEAGE_SCHEMA,
            "parent_run_id": _lineage_parent_id(source_root, leaf_source, stack_depth - 1),
            "parent_run_dir": str(leaf_source),
            "forked_after_attempt": after_attempt,
            "forked_at_wall": ts,
            "harness": str(leaf_agent.get("harness") or ""),
            "depth": stack_depth - 1,
            "stack_depth": stack_depth,
        })

    return {
        "source_root": str(source_root),
        "target_root": str(target_root),
        "after_attempt": after_attempt,
        "forked_at_wall": ts,
        "depth": stack_depth,
        "source_chain": [str(p) for p in chain],
        "target_chain": [str(p) for p in dst_dirs],
        "leaf_result": leaf_result,
    }


fork_child_chain = fork_layer_chain


class ChildRunError(RuntimeError):
    """A safe public error; messages never carry child output or credentials."""

    def __init__(self, message: str, code: str = "child_run"):
        super().__init__(message)
        self.code = code


def scrub(text: str) -> str:
    return _SECRET.sub("[REDACTED]", text)


# ------------------------------------------------------------------ overlays
def merge_overlay(base, overlay):
    """JSON Merge Patch (RFC 7396): objects merge key by key, ``null`` removes a key,
    any other overlay value replaces the base value."""
    if not isinstance(overlay, Mapping):
        return json.loads(json.dumps(overlay))
    merged = {key: json.loads(json.dumps(value)) for key, value in base.items()} if isinstance(base, Mapping) else {}
    for key, value in overlay.items():
        if value is None:
            merged.pop(key, None)
        else:
            merged[key] = merge_overlay(merged.get(key), value)
    if "runtime" in merged and "compute" in merged:
        raise ValueError("cannot specify both 'runtime' and 'compute' in the same object")
    return merged


def overlay_list(value, label: str = "overlay") -> list[dict]:
    """Merge patches applied in order: one object, or a list of objects.

    Patches do not compose (a ``null`` inside one only removes a key from the
    config it is applied to), so a list keeps each patch whole. A lower layer's
    ``patch`` given as a list is likewise replaced whole by a parent's patch.
    """
    items = [value] if isinstance(value, Mapping) else value
    if not isinstance(items, (list, tuple)) or not all(isinstance(item, Mapping) for item in items):
        raise ValueError(label + " must be an object or a list of objects")
    return [json.loads(json.dumps(item)) for item in items]


def apply_overlays(raw: Mapping, overlays) -> dict:
    for item in overlay_list(overlays):
        raw = merge_overlay(raw, item)
    return raw


def parse_child_control(raw: Mapping) -> dict:
    """The ``child_control`` section a parent writes into a child's overlay."""
    if not isinstance(raw, Mapping):
        raise ValueError("child_control must be an object")
    allowed = {"child_id", "purpose", "socket", "parent_pid", "ssh"}
    if set(raw) - allowed or {"child_id", "purpose", "socket", "parent_pid"} - set(raw):
        raise ValueError("child_control needs child_id, purpose, socket and parent_pid")
    if not isinstance(raw["child_id"], str) or not _ID.fullmatch(raw["child_id"]):
        raise ValueError("child_control.child_id is not a child id")
    if raw["purpose"] not in PURPOSES:
        raise ValueError("child_control.purpose must be layer")
    path = raw["socket"]
    if not isinstance(path, str) or not Path(path).is_absolute() or len(path) > 100:
        raise ValueError("child_control.socket must be a short absolute path")
    if type(raw["parent_pid"]) is not int or raw["parent_pid"] < 2:
        raise ValueError("child_control.parent_pid must be a process id")
    ssh = raw.get("ssh", False)
    if type(ssh) is not bool:
        raise ValueError("child_control.ssh must be a boolean")
    return {**dict(raw), "ssh": ssh}


# ------------------------------------------------------------ socket framing
def _send(conn: socket.socket, obj: Mapping) -> None:
    conn.sendall((json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))


def _recv_line(conn: socket.socket, limit: int = 1 << 20) -> dict:
    data = bytearray()
    while not data.endswith(b"\n"):
        chunk = conn.recv(1)
        if not chunk:
            break
        data += chunk
        if len(data) > limit:
            raise ChildRunError("control message too large", "invalid")
    try:
        value = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ChildRunError("invalid control message", "invalid") from None
    if not isinstance(value, dict):
        raise ChildRunError("invalid control message", "invalid")
    return value


def _pump(left: socket.socket, right, on_bytes=None) -> None:
    """Relay bytes both ways until either side closes; ``right`` may be an SshTunnel."""
    def upstream():
        try:
            while True:
                data = left.recv(65536)
                if isinstance(right, socket.socket):
                    if data:
                        right.sendall(data)
                    else:
                        right.shutdown(socket.SHUT_WR)
                else:
                    right.send(data)
                if not data:
                    return
        except (OSError, ValueError):
            pass
    thread = threading.Thread(target=upstream, daemon=True, name="child-ssh-up")
    thread.start()
    try:
        while True:
            data = right.recv(65536)
            if not data:
                break
            left.sendall(data)
            if on_bytes is not None:
                on_bytes(len(data))
    except (OSError, ValueError):
        pass
    finally:
        for end in (left, right):
            try:
                end.close()
            except (OSError, ValueError):
                pass
        thread.join(5)


# ------------------------------------------------------------- child side
class ChildControlServer:
    """The child's end of its parent link: observation, boundaries, stop on parent loss, optional ssh.

    Listens on the Unix socket the parent chose (in a 0700 directory). Ops:
    ``status`` (with this run's layer boundary), ``trace`` (the Agent's live
    event log), ``layer_release``, ``layer_apply_harness``,
    ``layer_apply_loop`` and ``layer_apply_patch`` (the parent's decision at a
    boundary), and with
    ``ssh`` the ``ssh_grant``/``ssh_revoke``/``ssh_tunnel`` ops on this run's
    own units.
    """

    def __init__(self, host, control: Mapping, *, workdir: str, poll_s: float = 15.0):
        self.host, self.control = host, parse_child_control(control)
        self.workdir = workdir
        self.poll_s = poll_s
        self._sock: socket.socket | None = None
        self._stop = threading.Event()

    def start(self) -> "ChildControlServer":
        path = Path(self.control["socket"])
        folder = path.parent
        info = folder.stat()
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("child control socket directory must be private to this user")
        if path.exists():
            raise ValueError("child control socket already exists")
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.bind(str(path))
        os.chmod(path, 0o600)
        self._sock.listen(16)
        self.host.gateway.parent_ssh = self.control["ssh"]
        threading.Thread(target=self._accept, daemon=True, name="child-control").start()
        threading.Thread(target=self._watch_parent, daemon=True, name="child-parent-watch").start()
        self.host.trajectory_journal().append("child_control_started", child_id=self.control["child_id"],
                                              purpose=self.control["purpose"], ssh=self.control["ssh"])
        return self

    def close(self) -> None:
        self._stop.set()
        self.host.gateway.parent_ssh = False
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None
                try:
                    os.unlink(self.control["socket"])
                except OSError:
                    pass

    def rebind(self, control: Mapping) -> "ChildControlServer":
        """Re-bind this control server to a fresh parent socket and pid on resume."""
        self.close()
        self.control = parse_child_control(control)
        self._stop = threading.Event()
        link = getattr(self.host, "layer_link", None)
        if link is not None and callable(getattr(link, "reattach", None)):
            link.reattach(reset_driver=True, sync_rounds=True)
        return self.start()

    def _watch_parent(self) -> None:
        while not self._stop.wait(self.poll_s):
            if os.getppid() != self.control["parent_pid"]:
                try:
                    self.host.trajectory_journal().append("child_parent_lost", child_id=self.control["child_id"])
                finally:
                    os.kill(os.getpid(), signal.SIGTERM)
                return

    def _accept(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except (OSError, AttributeError):
                return
            threading.Thread(target=self._serve, args=(conn,), daemon=True, name="child-control-conn").start()

    def _agent_lease(self) -> str:
        ready = self.host.run_dir / "control/agent_lease_ready.json"
        if not ready.is_file():
            raise ChildRunError("the child Agent unit is not ready yet", "not_ready")
        return json.loads(ready.read_text(encoding="utf-8"))["lease_id"]

    def _unit(self, lease: str):
        from multivac_rsi.compute.lease import LeaseId
        rows = {row["lease_id"]: row for row in self.host.gateway.monitor_snapshot()}
        if lease not in rows:
            raise ChildRunError("unknown child unit", "policy")
        if rows[lease]["role"] not in SSH_ROLES:
            raise ChildRunError("evaluator units are not reachable", "policy")
        return LeaseId(lease)

    def _serve(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(60)
            request = _recv_line(conn)
            op = request.get("op")
            if op == "ssh_tunnel":
                self._tunnel(conn, request)
                return
            _send(conn, {"ok": True, "result": self._handle(op, request, peer_pid=_peer_pid(conn))})
        except ChildRunError as error:
            _send(conn, {"ok": False, "error": {"code": error.code, "message": str(error)}})
        except Exception as error:  # noqa: BLE001 - only the type leaves the child
            _send(conn, {"ok": False, "error": {"code": "child_run", "message": type(error).__name__}})
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _handle(self, op, request, peer_pid: int | None = None):
        from multivac_rsi.compute.lease import Requester
        gateway = self.host.gateway
        if op in {"layer_claim", "layer_handoff", "layer_heartbeat", "layer_reclaim"}:
            link = getattr(self.host, "layer_link", None)
            if link is None:
                raise ChildRunError("this run is not a layer of a stack", "not_configured")
            child_id = self.control["child_id"]
            if op in ("layer_claim", "layer_reclaim"):
                # The lease is opened (and taken back) by the owner, the process
                # this child's parent watch already trusts; where the peer can
                # be read it must be that process.
                if peer_pid is not None and peer_pid != self.control["parent_pid"]:
                    raise ChildRunError("only the run that started this child claims its driver lease",
                                        "not_owner")
                if op == "layer_reclaim":
                    return link.reclaim(str(request.get("token") or ""), child_id=child_id)
                return link.claim(str(request.get("token") or ""), str(request.get("holder") or "owner"),
                                  child_id=child_id)
            if op == "layer_handoff":
                return link.handoff(str(request.get("from_token") or ""), str(request.get("to_token") or ""),
                                    str(request.get("to") or ""), child_id=child_id)
            return link.heartbeat(str(request.get("token") or ""))
        if op == "status":
            ready = self.host.run_dir / "control/agent_lease_ready.json"
            agent = json.loads(ready.read_text(encoding="utf-8"))["lease_id"] if ready.is_file() else None
            link = getattr(self.host, "layer_link", None)
            return {"child_id": self.control["child_id"], "purpose": self.control["purpose"],
                    "ssh": self.control["ssh"], "agent_lease": agent,
                    "units": [{key: row[key] for key in ("lease_id", "role", "state")}
                              for row in gateway.monitor_snapshot()],
                    "layer": link.status() if link is not None else None}
        if op in {"layer_release", "layer_apply_harness", "layer_apply_loop", "layer_apply_patch",
                  "layer_upper_view", "layer_proposal", "layer_served_driver"}:
            link = getattr(self.host, "layer_link", None)
            if link is None:
                raise ChildRunError("this run is not a layer of a stack", "not_configured")
            # Whoever drives this child now; a run that never claimed is driven
            # tokenless, as before there were drivers.
            link.check_driver(request.get("token"), op)
            if op == "layer_proposal":
                # What this run has written for the layer above it
                # (``configure_upper``), taken once. A driver operation: taking
                # it consumes it, so a caller who is no longer the driver must
                # not be able to take one the driver will then never see.
                return {"proposal": link.take_proposal()}
            if op == "layer_upper_view":
                # What the layer above may show of itself, built there and
                # carried on the channel that already brings a harness down.
                return link.offer_upper_view(request.get("view") or {})
            if op == "layer_served_driver":
                if link.boundary is None or link.boundary.get("state") != "held":
                    raise ChildRunError("served driver is refreshed only while held at a boundary", "policy")
                from multivac_rsi.managed_driver import refresh_served_driver
                refresh_served_driver(self.host, request.get("offer") or {})
                return {"refreshed": True}
            if op == "layer_release":
                notice = request.get("notice")
                seq = request.get("seq")
                return link.release(int(request.get("round") or 0), notice if isinstance(notice, str) else None,
                                    seq=seq if isinstance(seq, int) and not isinstance(seq, bool) and seq > 0
                                    else None)
            if op == "layer_apply_patch":
                # A typed edit of the loop this run walks (``multivac_rsi.loop_patch``),
                # checked against the structure it was written for.
                return link.apply_patch(request.get("patch") or {}, str(request.get("note") or ""),
                                        str(request.get("author") or "layer_above"))
            if op == "layer_apply_loop":
                # The loop travels as the declaration itself, not as a path: a
                # structure is what a configuration writes, and the only thing
                # the parent could hand over as a directory is a copy of it.
                return link.apply_loop(request.get("loop") or {}, str(request.get("version") or ""),
                                       str(request.get("note") or ""),
                                       str(request.get("author") or "layer_above"))
            return link.apply_harness(str(request.get("path") or ""), str(request.get("version") or ""),
                                      str(request.get("note") or ""),
                                      reset_session=bool(request.get("reset_session", False)))
        if op == "trace":
            offset, limit = int(request.get("offset", 0)), int(request.get("limit", _READ_LIMIT))
            observed = gateway.observe_unit_file(self._agent_lease(), str(PurePosixPath(self.workdir) / TRACE_FILE),
                                                 offset, min(limit, 1 << 20))
            # Bytes, so the parent resumes at exact offsets; it redacts what it shows.
            return {"size": observed["size"], "data": base64.b64encode(observed["data"]).decode("ascii")}
        if op in {"ssh_grant", "ssh_revoke"}:
            if not self.control["ssh"]:
                raise ChildRunError("this child does not accept parent ssh", "policy")
            lease = self._unit(str(request.get("lease") or ""))
            if op == "ssh_grant":
                return gateway.ssh_grant(lease, str(request.get("public_key") or ""), Requester.HOST, parent=True)
            record = gateway.ssh_revoke(lease, str(request.get("grant_id") or ""), Requester.HOST)
            return {"revoked": True, "record": scrub(record[-65536:])}
        raise ChildRunError("unknown child control op", "invalid")

    def _tunnel(self, conn: socket.socket, request) -> None:
        from multivac_rsi.compute.lease import Requester
        if not self.control["ssh"]:
            raise ChildRunError("this child does not accept parent ssh", "policy")
        lease = self._unit(str(request.get("lease") or ""))
        tunnel = self.host.gateway.open_ssh_tunnel(lease, str(request.get("grant_id") or ""), Requester.HOST)
        _send(conn, {"ok": True, "result": {"mode": "ssh_tunnel"}})
        conn.settimeout(None)
        _pump(conn, tunnel)


def _peer_pid(conn: socket.socket) -> int | None:
    """The pid on the other end of a Unix socket, where the platform says (Linux)."""
    option = getattr(socket, "SO_PEERCRED", None)
    if option is None:
        return None
    try:
        import struct
        raw = conn.getsockopt(socket.SOL_SOCKET, option, struct.calcsize("3i"))
        return struct.unpack("3i", raw)[0]
    except (OSError, ValueError):
        return None


class ChildControlClient:
    """A connection to a child's control socket, carrying a driver token when it has one."""

    def __init__(self, path: str | Path, timeout_s: float = 120.0, *, token: str | None = None):
        self.path, self.timeout_s = str(path), timeout_s
        self.token = token

    def _connect(self) -> socket.socket:
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        conn.settimeout(self.timeout_s)
        try:
            conn.connect(self.path)
        except OSError:
            conn.close()
            raise ChildRunError("child control socket is not available", "not_ready") from None
        return conn

    def call(self, op: str, **fields) -> dict:
        if self.token and op in DRIVER_OPS and "token" not in fields:
            fields["token"] = self.token
        conn = self._connect()
        try:
            _send(conn, {"op": op, **fields})
            reply = _recv_line(conn)
        finally:
            conn.close()
        if not reply.get("ok"):
            error = reply.get("error") or {}
            raise ChildRunError(str(error.get("message") or "child control failed"), str(error.get("code") or "child_run"))
        return reply["result"]

    def tunnel(self, lease: str, grant_id: str) -> socket.socket:
        conn = self._connect()
        _send(conn, {"op": "ssh_tunnel", "lease": lease, "grant_id": grant_id})
        reply = _recv_line(conn)
        if not reply.get("ok"):
            conn.close()
            error = reply.get("error") or {}
            raise ChildRunError(str(error.get("message") or "child tunnel refused"), str(error.get("code") or "child_run"))
        conn.settimeout(None)
        return conn


# ------------------------------------------------------------ parent side
@dataclass(frozen=True)
class ChildLimits:
    max_children: int = 1              # a layer run has one lower layer
    max_concurrent: int = 1
    ssh: bool = True                   # the child's units accept the parent Agent's ssh
    timeout_s: float = 172800.0        # wall limit of one child controller
    stop_grace_s: float = 900.0        # SIGTERM to SIGKILL when stopping a child
    finalize_grace_s: float = 1800.0   # wait for a child already past its Agent session
    # Wall time kept back from a child for the parent's own finalization. A
    # child's wall_s is at most the parent's remaining wall minus this (never
    # more than a quarter of what remains), so a deadline set on the top run
    # -- an outside caller's, say -- bounds every layer under it.
    deadline_reserve_s: float = 1800.0  # multivac_rsi.spec.FINALIZATION_RESERVE_S

    @classmethod
    def from_mapping(cls, raw: Mapping | None) -> "ChildLimits":
        raw = dict(raw or {})
        unknown = set(raw) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError("unknown child limits: " + ", ".join(sorted(unknown)))
        limits = cls(**raw)
        for name in ("max_children", "max_concurrent"):
            value = getattr(limits, name)
            if type(value) is not int or value < 1:
                raise ValueError("child limit " + name + " must be a positive integer")
        if type(limits.ssh) is not bool:
            raise ValueError("child limit ssh must be a boolean")
        for name in ("timeout_s", "stop_grace_s", "finalize_grace_s", "deadline_reserve_s"):
            value = getattr(limits, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                raise ValueError("child limit " + name + " must be positive")
        return limits


@dataclass
class _Child:
    id: str
    purpose: str
    root: Path
    harness_sha256: str
    socket: str
    started_at: float
    process: subprocess.Popen | None = None
    state: str = "starting"
    returncode: int | None = None
    ended_at: float | None = None
    result: dict = field(default_factory=dict)
    usage: dict = field(default_factory=dict)
    #: The run finished and the controller's own ``control/result.json`` did
    #: not get written (``_run_finished``). Held here rather than worked out
    #: twice, so the child record and the journal row cannot disagree.
    result_file_missing: bool = False
    stop_requested: bool = False
    done: threading.Event = field(default_factory=threading.Event)
    #: This service's driver token for the child: the owner's from ``start``,
    #: an adopter's own from ``adopt``.
    token: str | None = None
    #: Set on a child this service adopted rather than started: it has no
    #: process to poll or signal, only the pid the owner recorded.
    adopted: bool = False
    pid: int | None = None
    deadline_at: float | None = None
    owner: str | None = None
    #: Adopted children only. How long this service waits, after the pid is
    #: gone, for the owner to write the end before it settles for "ended"; and
    #: when it first saw the pid gone with no end recorded.
    owner_end_grace_s: float = 0.0
    gone_at: float | None = None

    @property
    def run_dir(self) -> Path:
        return self.root / "run"

    def record(self) -> dict:
        return {"schema_version": CHILD_SCHEMA, "child_id": self.id, "purpose": self.purpose,
                "state": self.state, "harness_sha256": self.harness_sha256,
                "started_at": self.started_at, "ended_at": self.ended_at, "returncode": self.returncode,
                "pid": self.process.pid if self.process is not None else self.pid,
                "result": self.result, "usage": self.usage, "run_dir": str(self.run_dir),
                **({"result_file": "not written"} if self.result_file_missing else {})}


def _child_usage(run_dir: Path) -> dict:
    """Charged GPU seconds and tokens in a child's own ledgers (generations included)."""
    gpu_s, tokens = 0.0, 0
    ledgers = [run_dir / "ledger.jsonl", *sorted((run_dir / "generations").glob("gen*/ledger.jsonl"))]
    for ledger in ledgers:
        if not ledger.is_file():
            continue
        for line in ledger.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("charged") and entry.get("kind") in {"lease", "llm", "child_run"}:
                gpu_s += float(entry.get("gpu_s") or 0.0)
                tokens += int(entry.get("tokens") or 0)
    return {"gpu_s": gpu_s, "tokens": tokens}


def _run_finished(code: int, monitor_result: Mapping) -> bool:
    """Did the child's controller finish the run it was given?

    Two things are asked, not one: the exit code, and whether the Monitor left
    a result.

    ``0`` finished. So did ``run_config.RESULT_NOT_WRITTEN_EXIT`` -- *provided
    the Monitor left a result*. That code says the run ended and the
    controller's own summary, ``control/result.json``, could not be written: a
    full volume, a directory gone read-only. It is a different file from the one
    anybody here reads. :func:`child_result` reads
    ``control/monitor_result.json``, written by the Monitor, and the layer stack
    judges a lower layer on ``state == "completed"``
    (``loop_operations/layer.py``, ``loop_operations/stack.py``). So a child
    whose Agent ran, whose Monitor wrote ``ok: true``, and whose summary then
    failed to land was recorded as ``failed``, and the generation was voided on
    the absence of a file the stack never looks at. On the commit before that
    exit code existed the same run ended 0 and the stack called it complete.

    The Monitor's result is required because the exit code on its own is no
    evidence that the run got anywhere. The summary step runs at the end of
    every run, failed ones included, so a controller whose Agent died and whose
    Monitor wrote nothing exits on this code too, and ``stack.py``'s
    ``accepted: top`` reads the state and nothing else -- so accepting the code
    alone would hand a layer an acceptance it never earned, which is worse than
    the fault being fixed. With the file required, such a child stays
    ``failed``: on the absence of that result now rather than on the code.

    The returncode is recorded as it was either way, and a non-zero code that
    passes here puts ``result_file: not written`` on the child record and in the
    journal beside it, so neither row can be read as a contradiction. The
    summary itself is derived and written again by the owner before it ever gets
    this far (``run_config._record_run_result`` tries twice); this is what
    happens when even that did not work.

    Imported here rather than at module scope: ``run_config`` imports this
    module's ``ChildControlServer``.
    """
    from multivac_rsi.run_config import RESULT_NOT_WRITTEN_EXIT
    return code == 0 or (code == RESULT_NOT_WRITTEN_EXIT and bool(monitor_result))


def child_result(run_dir: Path) -> dict:
    """The child's Monitor result: ``ok``, ``stop`` and ``task_finalization``."""
    path = Path(run_dir) / "control/monitor_result.json"
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    if not isinstance(value, dict):
        return {}
    return {key: value.get(key) for key in ("ok", "stop", "task_finalization", "structure_replacements")
            if key in value or key != "structure_replacements"}


class ChildRunService:
    """Start, watch, stop and account for this run's children.

    ``source`` is the child run config: a path, or an object the launcher bound
    for the site (absolute paths). ``patch`` is the parent config author's fixed
    merge patch, or list of them (for example a shorter stop policy); ``budget`` is carved from this
    run for each child and written into the child's budget overrides.
    """

    def __init__(self, host, *, source, patch=None, budget=None, limits: ChildLimits | None = None,
                 python: str | None = None, poll_s: float = 5.0, label: str = ""):
        from multivac_rsi.run_config import RunConfig
        self.host = host
        #: How this service names itself as a driver (``driver_transferred``,
        #: ``child_adopted``).
        self.label = str(label or "owner")
        self._stop_routes: dict[str, Any] = {}
        self.limits = limits or ChildLimits()
        self.python = python or sys.executable
        self.patches = overlay_list(patch or [], "child patch")
        self.budget = dict(budget or {})
        if source is None:
            # An adopter: it drives children somebody else started.
            self.source_raw, self.source_path = None, None
        elif isinstance(source, Mapping):
            self.source_raw, self.source_path = json.loads(json.dumps(source)), None
        else:
            self.source_path = Path(source).resolve()
            self.source_raw = json.loads(self.source_path.read_text(encoding="utf-8"))
        if any(key in item for item in self.patches for key in ("run_dir", "child_control")):
            raise ValueError("a child patch cannot set run_dir or child_control")
        self._RunConfig = RunConfig
        self._children: dict[str, _Child] = {}
        #: Children started while a service was held for this run by a layer
        #: above it (or by this run itself): the runs whose model would go with
        #: that service (:func:`multivac_rsi.managed_driver.release_shared_service`).
        self._served: set[str] = set()
        self._lock = threading.RLock()
        self._closed = False
        self._poll_s = poll_s
        self._reaper = threading.Thread(target=self._reap, daemon=True, name="child-reaper")
        self._reaper.start()

    @classmethod
    def adopter(cls, host, *, label: str, poll_s: float = 5.0) -> "ChildRunService":
        """A service that starts nothing and drives children it adopts."""
        return cls(host, source=None, poll_s=poll_s, label=label)

    # ---- admission
    def _admit(self, purpose: str) -> None:
        children = list(self._children.values())
        if self._closed:
            raise ChildRunError("the run is stopping; no new children", "stopping")
        if len(children) >= self.limits.max_children:
            raise ChildRunError("child run limit reached", "budget")
        if sum(child.state in {"starting", "running"} for child in children) >= self.limits.max_concurrent:
            raise ChildRunError("concurrent child limit reached; wait for a child to finish", "busy")
        remaining = self.host.budget.remaining()
        running = [c for c in children if c.state in {"starting", "running"}]
        need_gpu = float(self.budget.get("gpu_s") or 0.0)
        if remaining.gpu_s - need_gpu * (len(running) + 1) < 0:
            raise ChildRunError("the run's GPU budget cannot carve another child budget", "budget")
        need_tokens = self.budget.get("llm_tokens")
        if remaining.llm_tokens is not None and need_tokens is not None and \
                remaining.llm_tokens - need_tokens * (len(running) + 1) < 0:
            raise ChildRunError("the run's token budget cannot carve another child budget", "budget")
        if remaining.wall_s <= 0:
            raise ChildRunError("the run's wall budget is exhausted", "budget")

    # ---- the parent's deadline reaches the child
    def _own_wall_s(self) -> float | None:
        """The wall budget the child would have without this run's deadline."""
        if "wall_s" in self.budget:
            return float(self.budget["wall_s"])
        raw = apply_overlays(self.source_raw, self.patches)
        options = ((raw.get("task_setup") or {}).get("options") or {}) if isinstance(raw, Mapping) else {}
        override = ((options.get("overrides") or {}).get("budget") or {}).get("wall_s")
        if isinstance(override, (int, float)) and not isinstance(override, bool):
            return float(override)
        package = raw.get("package") if isinstance(raw, Mapping) else None
        if not isinstance(package, str):
            return None
        root = Path(package)
        if not root.is_absolute():
            if self.source_path is None:
                return None
            root = self.source_path.parent / root
        try:
            value = json.loads((root / "task_spec.json").read_text(encoding="utf-8"))["budget"]["wall_s"]
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None

    def _bounded_budget(self, child_run_dir: Path | None = None) -> dict:
        """This child's budget overrides, bounded by what the parent has left.

        ``wall_s = min(own, remaining - reserve)``, and
        ``max_concurrent_weight_sets = min(own, parent's ceiling - what the
        parent's subtree holds outside this child)``. Either is written only
        when it is the tighter one, so a child that already fits is configured
        as before.
        """
        budget = dict(self.budget)
        raw = apply_overlays(self.source_raw, self.patches)
        if not ((raw.get("task_setup") or {}).get("plugin") if isinstance(raw, Mapping) else None):
            # Budget overrides live in the task setup; a config without one has
            # nowhere to carry the bound (only bare test configs are like this).
            return budget
        left = float(self.host.budget.remaining().wall_s)
        from multivac_rsi.spec import finalization_reserve_s
        reserve = finalization_reserve_s(left, self.limits.deadline_reserve_s)
        bound = int(left - reserve)
        if bound <= 0:
            raise ChildRunError("the run's wall budget leaves no time for a child before its own "
                                "finalization", "budget")
        own = self._own_wall_s()
        if own is None or bound < own:
            budget["wall_s"] = bound
        budget = self._bounded_weight_sets(budget, child_run_dir)
        return budget

    def _child_trains(self) -> bool:
        """Whether the configuration this service starts declares training.

        A run without a ``training`` section produces no weight set of its own:
        it holds at most the base it serves from, so one set is all it needs.
        """
        raw = apply_overlays(self.source_raw, self.patches)
        return bool(raw.get("training")) if isinstance(raw, Mapping) else False

    def _bounded_weight_sets(self, budget: dict, child_run_dir: Path | None = None) -> dict:
        """The child's share of the parent's weight-set ceiling.

        Counted over the parent's **subtree**, because that is where a layered
        run's weight products actually live -- every one of
        accept05-osworld-1125h's sat under ``children/l001-6ce3e6/run``, and a
        parent that did not count them would report a number no disk agrees
        with. Never over *this* child's own directory, though: a child started
        again over a directory that still holds its last attempt's sets would
        be charged for them twice and handed a bound smaller than its own disk.

        A ceiling cannot be divided below the working set a run that trains
        needs (``weight_sets.WEIGHT_WORKING_SET``): the base it adopted, the
        current best candidate and the newest one. Measured before this, with
        the parent holding two of three: the child was handed one, its own
        adopted base filled it, and its **first** ``train.submit`` was refused
        for a resource limit hours into the run -- the same wall this budget's
        review found at the top layer, left standing one layer down. So a
        child that cannot be given a working set is refused here, naming the
        number its configuration has to declare, and the default ceiling is
        exactly that working set: a layered weights run declares a larger one
        or there is nothing to divide.
        """
        from multivac_rsi import weight_sets
        ceiling = getattr(self.host.budget.spec, "max_concurrent_weight_sets", None)
        if ceiling is None:
            return budget
        ceiling = int(ceiling)
        mine = Path(child_run_dir).resolve() if child_run_dir is not None else None
        # Any path inside this child, not all of them: one set is one inode,
        # and the object store hard-links a payload into whichever run asks for
        # it, so a single set is routinely reachable from both sides of this
        # line. Requiring every path to be inside the child charged such a set
        # to the parent although nothing else holds it -- at the default
        # ceiling, one shared adapter was enough to refuse the child at its
        # start while the disk held one set in all.
        held = sum(1 for one in weight_sets.census(self.host.run_dir).sets
                   if mine is None
                   or not any(path == mine or mine in path.parents for path in one.paths))
        bound = ceiling - held
        asked = budget.get("max_concurrent_weight_sets")
        own = int(asked) if type(asked) is int else ceiling
        trains = self._child_trains()
        need = weight_sets.WEIGHT_WORKING_SET if trains else 1
        if min(bound, own) < need:
            raise ChildRunError(
                "the run's weight budget leaves no weight set for a child: a child that %s needs "
                "%d on disk at once (%s) and %s. The run allows %d at once and already holds %d, "
                "so a configuration that puts a run below this one declares "
                "max_concurrent_weight_sets %d"
                % ("trains" if trains else "serves one model", need,
                   "the base it adopted, the current best candidate and the newest one" if trains
                   else "the base it serves from",
                   "this run's ceiling leaves %d" % bound if bound <= own
                   else "the child asks for %d" % own,
                   ceiling, held, held + need), "budget")
        if bound < own:
            budget["max_concurrent_weight_sets"] = bound
        return budget

    def _harness_binding(self, source, overlay: list, frozen: Path) -> dict:
        """The patch pointing this child's Agent harness profile at the frozen copy.

        Which field that is belongs to the child's own configuration, so it is
        asked of the configuration the author wrote, before this binding is
        added to it: a run that iterates on itself seeds its Agent from its
        generation harness and is refused if ``agent.harness_profile`` is set
        beside it. Binding the wrong field rejected the child configuration the
        platform had just assembled -- the first two runs to put a layer over a
        self-iteration run could not start at all.

        A configuration that does not load is bound the usual way and left to
        the check below, which reports why far better than this would -- as is
        a configuration object that cannot answer the question at all, which is
        what a test double here is.
        """
        try:
            config = self._RunConfig.load(source, overlay=overlay)
        except (ValueError, KeyError, TypeError, OSError):
            return {"agent": {"harness_profile": str(frozen)}}
        ask = getattr(config, "harness_overlay", None)
        return ask(frozen) if callable(ask) else {"agent": {"harness_profile": str(frozen)}}

    # ---- lifecycle
    def start(self, *, purpose: str, harness: Path, name: str | None = None,
              extra_patch=None) -> str:
        from multivac_rsi.artifacts import path_identity
        from multivac_rsi.self_iteration import validate_harness
        if purpose not in PURPOSES:
            raise ChildRunError("unknown child purpose", "invalid")
        if self.source_raw is None:
            raise ChildRunError("an adopting service starts no children of its own", "policy")
        validate_harness(harness)
        with self._lock:
            self._admit(purpose)
            index = len(self._children) + 1
            child_id = f"{name or purpose[0] + format(index, '03d')}-{uuid.uuid4().hex[:6]}"
            if not _ID.fullmatch(child_id):
                raise ChildRunError("invalid child name", "invalid")
            root = self.host.run_dir / CHILDREN_DIR / child_id
            root.mkdir(parents=True)
            frozen = root / "harness"
            shutil.copytree(harness, frozen)
            validate_harness(frozen)
            folder = _socket_folder()
            control = {"child_id": child_id, "purpose": purpose, "socket": str(folder / "control.sock"),
                       "parent_pid": os.getpid(), "ssh": self.limits.ssh}
            platform = {"run_dir": str(root / "run"), "child_control": control,
                        "agent": {"session_id": "child-" + child_id}}
            budget = self._bounded_budget(root / "run")
            if budget:
                platform["task_setup"] = {"options": {"overrides": {"budget": budget}}}
            # A service held for this run covers the runs it starts: the block
            # comes out of their configuration and the holder's endpoint goes
            # in, beside the carve of their budget, so the configuration this
            # start checks is the configuration it starts.
            #
            # Its own patch in the list rather than merged into the platform
            # one: patches do not compose, and a null in a patch removes a key
            # from the *configuration* it is applied to -- merged into another
            # patch it would only delete a key that patch does not have, and
            # the run below would keep its own service with nothing saying so.
            offer = getattr(self.host, "shared_driver", None)
            served = []
            if offer:
                live = getattr(self.host, "shared_driver_service", None)
                from multivac_rsi.managed_driver import served_reading
                if live is not None and served_reading(live) != dict(offer.get("served") or {}):
                    # A service that has been reloaded since the offer was made
                    # serves something else now, and a run started on the old
                    # offer would be told one model and given another. Sharing
                    # and reloading one service are therefore exclusive in this
                    # batch, and this is where that is enforced rather than
                    # declared: an in-run reload (the pKa lane's #7b) has to
                    # re-make the offer and re-compare, and until it does, the
                    # first start after a reload is refused by name.
                    raise ChildRunError("the service held for the runs below this one no longer serves"
                                        " what it was offered as; it cannot be handed on", "policy")
                from multivac_rsi.run_config import served_driver_overlay
                served = served_driver_overlay(offer)
                self._served.add(child_id)
                consumers = getattr(self.host, "shared_driver_consumers", None)
                if consumers is None:
                    consumers = []
                    self.host.shared_driver_consumers = consumers
                if self not in consumers:
                    consumers.append(self)
            # The config author's patches, then this platform binding.
            author = [*self.patches, *overlay_list(extra_patch or [], "extra patch")]
            source = self.source_path
            if source is None:
                source = root / "source.json"
                source.write_text(json.dumps(self.source_raw, indent=2) + "\n", encoding="utf-8")
            # Decided on the configuration this start will check, platform
            # binding included but for the harness itself: the platform layer
            # supplies the child's run_dir and control, and a decision taken
            # without them would fall back for a configuration that is fine.
            platform = merge_overlay(platform, self._harness_binding(source, [*author, platform, *served],
                                                                       frozen))
            overlay = [*author, platform, *served]
            (root / "overlay.json").write_text(json.dumps(overlay, indent=2) + "\n", encoding="utf-8")
            try:
                self._RunConfig.load(source, overlay=overlay).check()
            except (ValueError, KeyError, TypeError, OSError) as error:
                shutil.rmtree(folder, ignore_errors=True)
                raise ChildRunError("child configuration rejected: " + scrub(str(error))[:500], "invalid") from None
            child = _Child(child_id, purpose, root, path_identity(frozen)["sha256"], control["socket"], time.time(),
                           token=secrets.token_hex(16), owner=self.label)
            env = {key: value for key, value in os.environ.items()
                   if not key.startswith("RSI_AGENT_GATE") and key != "MULTIVAC_RSI_SSH_DIR"}
            with (root / "controller.out").open("w") as out, (root / "controller.log").open("w") as err:
                child.process = subprocess.Popen(
                    [self.python, "-m", "multivac_rsi.run_config", str(source), "--overlay", str(root / "overlay.json")],
                    cwd=root, env=env, stdout=out, stderr=err, stdin=subprocess.DEVNULL, start_new_session=True)
            child.state = "running"
            self._children[child_id] = child
            self._write(child)
        # Which deployment serves it, never where: an address is a site fact and
        # this record is retained evidence. Absent, not null, on a run that was
        # served nothing -- every row of every run that shares nothing has to
        # stay what it was.
        lease = ((offer or {}).get("served") or {}).get("lease_id")
        self.host.trajectory_journal().append("child_run_started", child_id=child_id, purpose=purpose,
                                              harness_sha256=child.harness_sha256, pid=child.process.pid,
                                              wall_s=budget.get("wall_s"),
                                              **({"served_driver_lease": lease} if lease else {}))
        self.host.ledger.record(_note_kind(), ref="child:" + child_id, charged=False, note="child_run_started",
                                data={"purpose": purpose, "harness_sha256": child.harness_sha256})
        return child_id

    def resume_child(
        self,
        child_id: str,
        *,
        force_takeover: bool = False,
        extend_wall_hours: float | None = None,
        extend_attempts: int | None = None,
    ) -> dict:
        """Resume an existing unfinished child under ``children/<child_id>/run``.

        Spawns the child's controller with ``--resume-run <child_run_dir>`` (plus
        optional ``--force-takeover``, ``--extend-wall-hours``, ``--extend-attempts``)
        and re-binds a fresh ``ChildControlServer`` socket + ``parent_pid`` instead of
        creating a duplicate child directory.
        """
        from multivac_rsi.artifacts import path_identity

        if not isinstance(child_id, str) or not _ID.fullmatch(child_id):
            raise ChildRunError("invalid child name", "invalid")
        if not isinstance(force_takeover, bool):
            raise ChildRunError("force_takeover must be a boolean", "invalid")
        if extend_wall_hours is not None:
            if isinstance(extend_wall_hours, bool) or not isinstance(extend_wall_hours, (int, float)) or not math.isfinite(extend_wall_hours) or extend_wall_hours <= 0:
                raise ChildRunError("extend_wall_hours must be positive", "invalid")
        if extend_attempts is not None:
            if type(extend_attempts) is not int or extend_attempts <= 0:
                raise ChildRunError("extend_attempts must be a positive integer", "invalid")

        base = Path(self.host.run_dir)
        root = base / CHILDREN_DIR / child_id
        child_run_dir = root / "run"
        config_path = child_run_dir / "control" / "run_config.json"

        with self._lock:
            if self._closed:
                raise ChildRunError("the run is stopping; no new children", "stopping")
            existing = self._children.get(child_id)
            if existing is not None and existing.state in {"starting", "running"}:
                raise ChildRunError("child run is already running", "busy")
            running_count = sum(c.state in {"starting", "running"} for c in self._children.values())
            if running_count >= self.limits.max_concurrent:
                raise ChildRunError("concurrent child limit reached; wait for a child to finish", "busy")

            if not _no_symlink_components(base, root) or not root.is_dir():
                raise ChildRunError("child directory not found", "not_found")
            if not _no_symlink_components(base, child_run_dir) or not child_run_dir.is_dir():
                raise ChildRunError("child run directory not found", "not_found")
            cfg = _safe_load_json_dict(base, config_path)
            if cfg is None:
                raise ChildRunError("child control/run_config.json missing or unreadable", "not_found")
            if _is_terminal_child_run(child_run_dir, containment_root=base):
                raise ChildRunError("child run has already completed", "already_completed")

            prev_meta = _safe_load_json_dict(base, root / "child.json") or {}
            prev_ctrl = cfg.get("child_control") if isinstance(cfg.get("child_control"), dict) else {}
            purpose = str(prev_meta.get("purpose") or prev_ctrl.get("purpose") or "layer")
            if purpose not in PURPOSES:
                purpose = "layer"
            harness_sha256 = str(prev_meta.get("harness_sha256") or "")
            frozen = root / "harness"
            if not harness_sha256 and _no_symlink_components(base, frozen) and frozen.is_dir():
                try:
                    harness_sha256 = path_identity(frozen)["sha256"]
                except OSError:
                    harness_sha256 = ""

            folder = _socket_folder()
            control = parse_child_control({
                "child_id": child_id,
                "purpose": purpose,
                "socket": str(folder / "control.sock"),
                "parent_pid": os.getpid(),
                "ssh": self.limits.ssh,
            })
            updated_cfg = dict(cfg)
            updated_cfg["child_control"] = dict(control)
            _write_json_atomic(config_path, updated_cfg)
            _write_json_atomic(root / "resume_control.json", control)

            cmd = [self.python, "-m", "multivac_rsi.run_config", "--resume-run", str(child_run_dir)]
            if force_takeover:
                cmd.append("--force-takeover")
            if extend_wall_hours is not None:
                cmd.extend(["--extend-wall-hours", str(float(extend_wall_hours))])
            if extend_attempts is not None:
                cmd.extend(["--extend-attempts", str(int(extend_attempts))])

            env = {key: value for key, value in os.environ.items()
                   if not key.startswith("RSI_AGENT_GATE") and key != "MULTIVAC_RSI_SSH_DIR"}
            try:
                with (root / "controller.out").open("a") as out, (root / "controller.log").open("a") as err:
                    proc = subprocess.Popen(
                        cmd, cwd=root, env=env, stdout=out, stderr=err,
                        stdin=subprocess.DEVNULL, start_new_session=True,
                    )
            except OSError as error:
                shutil.rmtree(folder, ignore_errors=True)
                raise ChildRunError("failed to spawn resumed child controller: " + scrub(str(error))[:300],
                                    "spawn_failed") from None

            now_ts = time.time()
            started_at = prev_meta.get("started_at")
            if not isinstance(started_at, (int, float)) or isinstance(started_at, bool):
                started_at = now_ts
            prior_elapsed = prev_meta.get("prior_elapsed_s")
            if not isinstance(prior_elapsed, (int, float)) or isinstance(prior_elapsed, bool) or prior_elapsed < 0:
                prev_end = prev_meta.get("ended_at")
                if isinstance(prev_end, (int, float)) and not isinstance(prev_end, bool):
                    prior_elapsed = max(0.0, min(float(prev_end), now_ts) - float(started_at))
                else:
                    # Fallback for interrupted child without ended_at: read last trajectory ts so paused outage time is never charged.
                    last_active = float(started_at)
                    traj_p = child_run_dir / "monitor_trajectory.jsonl"
                    if _no_symlink_components(base, traj_p) and traj_p.is_file():
                        try:
                            from multivac_rsi.run_fork import _parse_event_ts
                            for raw in reversed(traj_p.read_text(encoding="utf-8", errors="ignore").splitlines()):
                                if not raw.strip():
                                    continue
                                ev_ts = _parse_event_ts(json.loads(raw).get("ts"))
                                if ev_ts is not None:
                                    last_active = max(last_active, min(ev_ts, now_ts))
                                    break
                        except (OSError, ValueError):
                            pass
                    prior_elapsed = max(0.0, last_active - float(started_at))
            extra_s = float(extend_wall_hours) * 3600.0 if extend_wall_hours is not None else 0.0
            remaining_timeout_s = max(0.0, float(self.limits.timeout_s) - float(prior_elapsed)) + extra_s
            child = _Child(
                child_id, purpose, root, harness_sha256, control["socket"], float(started_at),
                process=proc, state="running", token=secrets.token_hex(16), owner=self.label,
                deadline_at=now_ts + remaining_timeout_s,
            )
            self._children[child_id] = child
            self._write(child)
            if getattr(self.host, "shared_driver", None):
                self._served.add(child_id)
                consumers = getattr(self.host, "shared_driver_consumers", None)
                if consumers is None:
                    consumers = []
                    self.host.shared_driver_consumers = consumers
                if self not in consumers:
                    consumers.append(self)

        self.host.trajectory_journal().append(
            "child_run_resumed",
            child_id=child_id,
            purpose=purpose,
            harness_sha256=child.harness_sha256,
            pid=child.process.pid,
            socket=control["socket"],
            force_takeover=force_takeover,
            **({"extend_wall_hours": float(extend_wall_hours)} if extend_wall_hours is not None else {}),
            **({"extend_attempts": int(extend_attempts)} if extend_attempts is not None else {}),
        )
        self.host.ledger.record(
            _note_kind(),
            ref="child:" + child_id,
            charged=False,
            note="child_run_resumed",
            data={
                "purpose": purpose,
                "harness_sha256": child.harness_sha256,
                "force_takeover": force_takeover,
            },
        )
        return {
            "child_id": child_id,
            "purpose": purpose,
            "root": str(root),
            "run_dir": str(child_run_dir),
            "socket": control["socket"],
            "parent_pid": control["parent_pid"],
            "pid": child.process.pid,
            "state": child.state,
            "command": list(cmd),
            "resumed": True,
        }

    def _write(self, child: _Child, record: Mapping | None = None) -> None:
        path = child.root / "child.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(child.record() if record is None else dict(record), indent=2) + "\n",
                             encoding="utf-8")
        os.replace(temporary, path)

    def _reap(self) -> None:
        while True:
            time.sleep(self._poll_s)
            with self._lock:
                running = [c for c in self._children.values() if c.state == "running"]
            for child in running:
                if child.adopted:
                    self._watch_adopted(child)
                    continue
                code = child.process.poll()
                deadline = child.deadline_at if child.deadline_at is not None else (child.started_at + self.limits.timeout_s)
                if code is None and time.time() > deadline:
                    self.stop(child.id, reason="timeout")
                elif code is not None:
                    self._finish(child, code)
            if self._closed and not running:
                return

    def _finish(self, child: _Child, code: int) -> None:
        with self._lock:
            if child.state != "running":
                return
            child.returncode, child.ended_at = code, time.time()
            # The Monitor's result is read before the state is decided, because
            # the decision needs it: one small file, not the ledger walk below.
            child.result = child_result(child.run_dir)
            state = ("stopped" if child.stop_requested
                     else "completed" if _run_finished(code, child.result) else "failed")
            child.result_file_missing = code != 0 and state == "completed"
            # The end goes on record first, before the child's ledgers are read
            # back. An adopter reads this file to learn how the
            # child ended, and the process it was watching disappeared when
            # poll() reaped it a statement ago; what follows reads the child's
            # ledgers line by line, every generation's, and was measured at 17 s
            # for 100000 lines across 50 generations. Written the old way --
            # once, after that -- the adopter's wait for this record had to
            # outlast the owner's bookkeeping, which grows with the run and has
            # nothing to do with how often anyone polls. The result and usage
            # follow in the second write; an adopter that reads the first one
            # finds the result in the run directory itself, and never needed
            # the usage (the owner charges the run it started). The result is in
            # both writes now, since the state could not be decided without it.
            self._write(child, {**child.record(), "state": state})
            child.usage = _child_usage(child.run_dir)
            child.state = state
            self._write(child)
        shutil.rmtree(Path(child.socket).parent, ignore_errors=True)
        try:
            from multivac_rsi.budget import LedgerIntegrityError, LedgerKind
            charge_ref = "child:" + child.id
            total_gpu_s = float(child.usage["gpu_s"])
            total_tokens = int(child.usage["tokens"])
            wall_s = max(0.0, float(child.ended_at) - float(child.started_at))
            charge_data = {"purpose": child.purpose, "returncode": code, "state": child.state}
            try:
                self.host.budget.charge_child(
                    charge_ref, gpu_s=total_gpu_s, tokens=total_tokens, wall_s=wall_s, data=charge_data
                )
            except LedgerIntegrityError:
                # A resumed child already has prior persisted charge(s) under "child:<id>" / ":ep:*".
                # Subtract already-billed cumulative gpu_s & tokens so episodes are never double-charged.
                prev_gpu_s = 0.0
                prev_tokens = 0
                ep_prefix = charge_ref + ":ep:"
                for entry in self.host.ledger.of_kind(LedgerKind.CHILD_RUN):
                    if entry.ref == charge_ref or entry.ref.startswith(ep_prefix):
                        prev_gpu_s += float(entry.gpu_s or 0.0)
                        prev_tokens += int(entry.tokens or 0)
                delta_gpu_s = max(0.0, total_gpu_s - prev_gpu_s)
                delta_tokens = max(0, total_tokens - prev_tokens)
                self.host.budget.charge_child(
                    f"{charge_ref}:ep:{int(child.ended_at * 1000)}",
                    gpu_s=delta_gpu_s,
                    tokens=delta_tokens,
                    wall_s=wall_s,
                    data=charge_data,
                )
        finally:
            self.host.trajectory_journal().append("child_run_finished", child_id=child.id, purpose=child.purpose,
                state=child.state, returncode=code, ok=child.result.get("ok"), stop=child.result.get("stop"),
                **({"result_file": "not written"} if child.result_file_missing else {}),
                gpu_s=child.usage["gpu_s"], tokens=child.usage["tokens"])
            child.done.set()

    # ---- drivers
    def is_served(self, child_id: str) -> bool:
        return child_id in self._served

    def running_served_children(self) -> list[str]:
        """Children still running that a service held above them is serving."""
        with self._lock:
            return [child.id for child in self._children.values()
                    if child.id in self._served and child.state in {"starting", "running"}]

    def child_ref(self, child_id: str) -> dict:
        """What another service needs to adopt this child: never its token."""
        child = self.get(child_id)
        if child.adopted:
            raise ChildRunError("only the owner hands out a child to adopt", "policy")
        return {"child_id": child.id, "purpose": child.purpose, "root": str(child.root),
                "socket": child.socket, "pid": child.process.pid if child.process is not None else None,
                "harness_sha256": child.harness_sha256, "started_at": child.started_at,
                "owner": self.label, "owner_poll_s": self._poll_s}

    def adopt(self, child_ref: Mapping, *, owner=None, token: str | None = None) -> str:
        """Drive a child another service started, without starting anything.

        The handle has no process: liveness is the pid the owner recorded plus
        the owner's ``child.json``, and the end is read from what the owner
        writes there. ``owner`` is the owning service (or anything with a
        ``stop(child_id, reason=...)``): an adopter's stop is routed to it,
        because only the owner may signal the process it started. ``token``
        is the driver token the owner already lent the lease to, when the
        owner drew it (a stack edit, ``multivac_rsi.stack_host``); otherwise one is
        drawn here and the owner hands the lease to it later.
        """
        ref = dict(child_ref)
        child_id = str(ref.get("child_id") or "")
        pid = ref.get("pid")
        if not _ID.fullmatch(child_id) or type(pid) is not int or pid < 2:
            raise ChildRunError("a child to adopt names its id and the pid its owner started", "invalid")
        with self._lock:
            if child_id in self._children:
                raise ChildRunError("this service already holds that child", "invalid")
            child = _Child(child_id, str(ref.get("purpose") or "layer"), Path(str(ref["root"])),
                           str(ref.get("harness_sha256") or ""), str(ref["socket"]),
                           float(ref.get("started_at") or time.time()), state="running",
                           token=str(token) if token else secrets.token_hex(16), adopted=True, pid=pid,
                           owner=str(ref.get("owner") or ""),
                           owner_end_grace_s=_owner_end_grace_s(ref.get("owner_poll_s")))
            if not _alive(pid):
                raise ChildRunError("the child to adopt is not running", "not_running")
            self._children[child_id] = child
            if owner is not None:
                self._stop_routes[child_id] = owner
        self.host.trajectory_journal().append("child_adopted", child_id=child_id, owner=child.owner,
                                              adopter=self.label, pid=pid)
        return child_id

    def _watch_adopted(self, child: _Child) -> None:
        """An adopted child ended when its owner wrote an end, or its pid is gone and the owner stays silent.

        The owner's record is the end. The pid being gone is only a reason to
        expect one: the owner reaps the process (which is what makes the pid
        disappear) and writes ``child.json`` a moment later, and an adopter
        that looked in between used to settle on "ended" for good -- a stopped,
        completed or failed child, recorded here without its state or its
        return code. So a gone pid with no end recorded waits for the owner,
        bounded by the owner's own reaping interval, and "ended" is what is
        left when the owner never writes: it died, or its directory did.
        """
        recorded = {}
        try:
            recorded = json.loads((child.root / "child.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        state = str(recorded.get("state") or "")
        wrote_an_end = state not in {"", "starting", "running"}
        if not wrote_an_end:
            if _alive(child.pid):
                return
            now = time.time()
            if child.gone_at is None:
                child.gone_at = now
            if now - child.gone_at < child.owner_end_grace_s:
                return
        with self._lock:
            if child.state != "running":
                return
            child.state = state if wrote_an_end else "ended"
            child.returncode = recorded.get("returncode")
            child.ended_at = recorded.get("ended_at") or time.time()
            child.result = dict(recorded.get("result") or {}) or child_result(child.run_dir)
        # Nothing is charged here: the owner charges the run it started.
        child.done.set()

    def claim(self, child_id: str, *, holder: str | None = None) -> dict:
        """Open the child's driver lease with this owner's token (while its boundary is held)."""
        child = self.get(child_id)
        return self.control(child_id).call("layer_claim", token=child.token,
                                           holder=str(holder or self.label))

    def reclaim(self, child_id: str) -> dict:
        """The owner takes the lease back from whoever drives (while held)."""
        child = self.get(child_id)
        if child.adopted:
            raise ChildRunError("only the run that started a child takes its lease back", "policy")
        return self.control(child_id).call("layer_reclaim", token=child.token)

    def handoff(self, child_id: str, *, to_token: str, to: str) -> dict:
        """Give the lease this service holds on ``child_id`` to the holder of ``to_token``."""
        child = self.get(child_id)
        return self.control(child_id).call("layer_handoff", from_token=child.token, to_token=to_token, to=to)

    def token_of(self, child_id: str) -> str:
        """This service's own token for ``child_id``: what a driver hands the lease back to."""
        return str(self.get(child_id).token or "")

    def wait(self, child_id: str, timeout_s: float | None = None) -> dict:
        child = self.get(child_id)
        if not child.done.wait(timeout_s):
            raise TimeoutError("child run is still running")
        return child.record()

    def stop(self, child_id: str, *, reason: str = "parent") -> None:
        child = self.get(child_id)
        if child.adopted:
            owner = self._stop_routes.get(child.id)
            if owner is None:
                raise ChildRunError("an adopted child is stopped by the run that started it", "policy")
            self.host.trajectory_journal().append("child_run_stop_routed", child_id=child.id, reason=reason,
                                                  owner=child.owner, adopter=self.label)
            owner.stop(child.id, reason=f"{reason} (asked by {self.label})")
            return
        with self._lock:
            if child.state != "running" or child.stop_requested:
                return
            child.stop_requested = True
        self.host.trajectory_journal().append("child_run_stop_requested", child_id=child_id, reason=reason)
        try:
            os.killpg(child.process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return

        def escalate():
            if not child.done.wait(self.limits.stop_grace_s):
                try:
                    os.killpg(child.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        threading.Thread(target=escalate, daemon=True, name="child-stop").start()

    def _past_its_agent_session(self, child: _Child) -> bool:
        """True when only the child's own finalization is left to run.

        ``agent_process/`` is created before the subprocess starts, so its
        presence proves nothing; ``report.json`` inside it is written when the
        session ends. A child there is scoring what it has already produced.
        """
        return (child.run_dir / "agent_process" / "report.json").is_file()

    def _finalization_evidence(self, child: _Child) -> dict | None:
        """What the child's own report says about having anything to score.

        ``None`` when the report cannot be read as an object. The grace exists
        for the case where something *is* being finalized, and a report we
        cannot read -- missing, truncated, half-written -- is not evidence that
        nothing is, so a caller that gets ``None`` waits.
        """
        try:
            report = json.loads((child.run_dir / "agent_process" / "report.json")
                                .read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return report if isinstance(report, dict) else None

    def close(self) -> None:
        """Stop every running child and wait for them to release their units.

        A child past its Agent session is in its own finalization -- for a task
        run, the held-out evaluation of the candidate it selected. Signalling it
        there discards work already charged for, so such a child is waited for
        first and only what is still working is stopped.

        Past its session is not the same question as having anything to score.
        ``report.json`` is written when the session fails too, so the file's
        presence alone would buy the whole grace for a child that produced
        nothing -- and the grace is paid in held accelerators. Both questions
        are asked here, and the second is answered from the same file.
        """
        with self._lock:
            self._closed = True
            # An adopter leaves the children it adopted to their owner.
            running = [c for c in self._children.values() if c.state == "running" and not c.adopted]
        finalizing = []
        for child in running:
            if not self._past_its_agent_session(child):
                continue
            report = self._finalization_evidence(child)
            attempts = None if report is None else report.get("completed_attempts")
            # ``bool`` is a subclass of ``int``: ``isinstance(False, int)`` is
            # true and ``False <= 0`` is true, so a report carrying
            # ``completed_attempts: false`` would have been read as "nothing to
            # finalize" on the strength of a value that is not a count at all.
            # A malformed count waits, for the same reason an unreadable report
            # waits -- it is not evidence that nothing is being finalized. The
            # shape is the one ``activity/native.py`` already uses where a
            # number must not be a bool.
            counted = isinstance(attempts, int) and not isinstance(attempts, bool)
            if counted and attempts <= 0:
                # Past its session with nothing it could be scoring. Waiting
                # here would hold its accelerator for the whole grace and
                # produce nothing: measured on ``pkasmoke07-20261126zb``,
                # where such a child held one card for the full 1800 s while
                # the service generated another 940 s for a session that had
                # ended half an hour earlier. Recorded rather than silent,
                # because "it was not waited for" is the fact a reader needs
                # when the number they are checking is a card-hour.
                self.host.trajectory_journal().append("child_run_finalization_not_awaited",
                    child_id=child.id, purpose=child.purpose,
                    grace_s=self.limits.finalize_grace_s,
                    completed_attempts=attempts,
                    ok=report.get("ok"), stop=report.get("stop"))
                continue
            finalizing.append(child)
        if finalizing:
            deadline = time.time() + self.limits.finalize_grace_s
            for child in finalizing:
                self.host.trajectory_journal().append("child_run_finalization_awaited",
                    child_id=child.id, purpose=child.purpose,
                    grace_s=self.limits.finalize_grace_s)
            for child in finalizing:
                child.done.wait(max(0.0, deadline - time.time()))
            with self._lock:
                running = [c for c in self._children.values() if c.state == "running" and not c.adopted]
        for child in running:
            self.stop(child.id, reason="parent_closing")
        deadline = time.time() + self.limits.stop_grace_s + 60
        for child in running:
            if not child.done.wait(max(1.0, deadline - time.time())):
                code = child.process.poll()
                self._finish(child, code if code is not None else -9)

    # ---- views
    def get(self, child_id: str) -> _Child:
        with self._lock:
            child = self._children.get(str(child_id))
        if child is None:
            raise ChildRunError("unknown child of this run", "policy")
        return child

    def list(self) -> list[dict]:
        with self._lock:
            children = list(self._children.values())
        return [self.public(child) for child in children]

    def public(self, child: _Child) -> dict:
        """What the parent Agent sees of its child run."""
        return {"child_id": child.id, "purpose": child.purpose, "state": child.state,
                "harness_sha256": child.harness_sha256, "started_at": child.started_at, "ended_at": child.ended_at,
                "ok": child.result.get("ok"), "stop": child.result.get("stop"), "ssh": self.limits.ssh}

    def control(self, child_id: str) -> ChildControlClient:
        child = self.get(child_id)
        if child.state != "running":
            raise ChildRunError("child run is not running", "not_running")
        return ChildControlClient(child.socket, token=child.token)


#: An owner that never said how often it reaps is taken to use the service default.
_DEFAULT_OWNER_POLL_S = 5.0


def _owner_end_grace_s(owner_poll_s) -> float:
    """How long an adopter waits for the owner's end record once the pid is gone.

    The owner records the end as the first thing it does after reaping the
    process, before it reads the run directory back, so what an adopter waits
    for is a handful of statements and one small write. Two of the owner's
    intervals and a second is far more than that needs; it is sized so that an
    owner which is really gone is not waited on for long. It is not a bound on
    the owner's bookkeeping, and does not have to be: that happens after the
    record this waits for.
    """
    try:
        interval = float(owner_poll_s)
    except (TypeError, ValueError):
        interval = _DEFAULT_OWNER_POLL_S
    if not interval > 0:
        interval = _DEFAULT_OWNER_POLL_S
    return 2 * interval + 1.0


def _alive(pid: int | None) -> bool:
    if pid is None:
        return False
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


_SOCKET_DIR_ENV = "MULTIVAC_RSI_SOCKET_DIR"


def _socket_folder() -> Path:
    """A private directory for a child's control socket, short enough for AF_UNIX.

    The rule is :mod:`multivac_rsi.unix_socket`, which is where it lives now so the
    Host's other sockets are held to the same one; this keeps the name and the
    error type the callers here already expect.
    """
    from multivac_rsi.unix_socket import private_folder
    return private_folder("rsic-", "control.sock", error=ChildRunError)


def _note_kind():
    from multivac_rsi.budget import LedgerKind
    return LedgerKind.NOTE


# --------------------------------------------------------- trace projection
def _literal(value):
    if isinstance(value, str):
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            return None
    return value


def _clip(text, limit):
    text = scrub(str(text))
    return text if len(text) <= limit else text[:limit] + f"... [{len(text) - limit} more chars]"


def project_trace_line(line: str, max_chars: int = 2000) -> dict | None:
    """One harness event as a compact record; bookkeeping events are dropped."""
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        return None
    data = _literal(row.get("data")) if row.get("event") == "sdk_event" else None
    if not isinstance(data, dict):
        return {"event": row.get("event")} if row.get("event") in {"run_turn"} else None
    kind, body = data.get("type"), data.get("data") or {}
    out = {"seq": data.get("seq"), "type": kind}
    if kind == "assistant/message":
        parts = (body.get("message") or {}).get("content") or []
        out["reasoning"] = _clip("".join(p.get("text", "") for p in parts if p.get("type") == "reasoning"), max_chars)
        out["text"] = _clip("".join(p.get("text", "") for p in parts if p.get("type") == "text").strip(), max_chars)
        out["tool_calls"] = [{"name": p.get("name"), "arguments": _clip(p.get("arguments", ""), max_chars)}
                             for p in parts if p.get("type") == "tool-call"]
    elif kind == "tool/result":
        parts = (body.get("message") or {}).get("content") or []
        texts = [c.get("text", "") for p in parts for c in (p.get("content") or []) if isinstance(c, dict)]
        out["text"] = _clip("\n".join(texts), max_chars)
    elif kind in {"user/message", "compaction/summary"}:
        parts = body.get("content") or body.get("summary") or []
        out["text"] = _clip("".join(p.get("text", "") for p in parts if isinstance(p, dict)), max_chars)
    elif kind == "turn/end":
        out["reason"] = body.get("reason")
    else:
        return None
    return out


def retained_trace(run_dir: Path) -> bytes | None:
    """The harness event log a finished child retained as native trace evidence."""
    archive = Path(run_dir) / "agent_process/native_trace/session_evidence.tar.gz"
    if not archive.is_file():
        return None
    with tarfile.open(archive, "r:gz") as bundle:
        try:
            member = bundle.getmember("harness_events.jsonl")
        except KeyError:
            return None
        if not member.isfile():
            return None
        return bundle.extractfile(member).read()
