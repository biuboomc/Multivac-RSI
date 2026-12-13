"""Bounded offline OSWorld CUA self-rollout TaskAction (``cua_rollout``).

Lets an Agent collect additional desktop-interaction trajectories (``step-NNN.png``,
``step-NNN.json``, and stitched ``trajectory.mp4``) on Agent-authored synthetic
tasks inside the Host-owned container-compute backend under strict guardrails:

1. **Backend-agnostic container compute**: reuses the bound OSWorld evaluator's
   generic ``container_host`` / ``container_unit`` (never hardcodes any cluster
   or scheduler backend).
2. **Strict confinement & held-out screening**: accepts only symlink-free
   relative paths under ``workspace/<input_root>/`` (default ``synthetic_tasks/``),
   freezes immutable copies on the Host, refuses internet-requiring task setups,
   screens the frozen snapshot against ``control/heldout_fingerprints.json`` via
   :class:`multivac_rsi.heldout_guard.HeldOutGuard` BEFORE launching any VM,
   runs every nested loop+VM container with ``network="none"`` and ``egress=None``,
   and publishes validated trajectories atomically (``O_EXCL | O_NOFOLLOW``,
   ``0644``) into ``workspace/<output_root>/<method_id>/``.
3. **100% metered model routing & caps**: Phase 1 routes every rollout request
   through the run's existing shared driver (``host._managed_driver_spec``) over
   a per-lease metered ``shared_file`` bridge (``purpose="osworld_self_rollout"``,
   0 extra GPUs). Optional Phase 2 (``candidate_id``) serves a verified completed
   training-job checkpoint through :func:`target_serving.served_target` and the
   same metered ``shared_file`` bridge. Every batch is bounded by hard
   ``max_tasks``, ``max_steps``, ``max_parallel``, ``task_timeout_s``, and
   ``wall_s`` caps.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import threading
import time
from typing import Mapping, Sequence
import uuid

from multivac_rsi.driver_transport import budgeted_endpoint
from multivac_rsi.heldout_guard import HeldOutGuard, HeldOutLeak
from multivac_rsi.task_actions import (
    OPERATIONS,
    TaskActionCapabilities,
    TaskActionError,
    TaskActionExecutionError,
    TaskActionFailure,
    TaskActionPreExecutionError,
)

from .evaluation import container_leases
from .runner import (
    DriverEndpoint,
    OsWorldRunnerError,
    OsWorldUnitRunner,
    TaskResult,
    TaskSpec,
    task_record_dirname,
    tasks_needing_egress,
    validate_osworld_harness,
)
from .target_serving import served_target, session_endpoint, weights_form
from .trajectory_seal import (
    TRAJECTORY_DIRNAME,
    TrajectorySealError,
    assert_sealed,
    assert_under_agent_tree,
    held_out_fingerprints,
    publish,
    publish_round_facts,
)


ACTION_NAME = "cua_rollout"
SCHEMA_VERSION = "multivac_rsi.osworld.self_rollout_request.v1"
PURPOSE = "osworld_self_rollout"
SYNTHETIC_CATEGORY = "synthetic"

MAX_REQUEST_BYTES = 256 * 1024
MAX_TASK_JSON_BYTES = 1024 * 1024
MAX_HARD_TASKS = 32
MAX_HARD_STEPS = 60
MAX_HARD_PARALLEL = 8
MAX_HARD_WALL_S = 7200
MAX_HARD_TASK_TIMEOUT_S = 3600

_REQUEST_FIELDS = frozenset({"schema_version", "tasks", "max_steps", "max_parallel", "candidate_id", "batch_id"})
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def _pre_error(kind: str, code: str) -> TaskActionPreExecutionError:
    return TaskActionPreExecutionError(TaskActionFailure(kind=kind, code=code))


def _exec_error(kind: str, code: str) -> TaskActionExecutionError:
    return TaskActionExecutionError(TaskActionFailure(kind=kind, code=code))


def _positive_int(value: object, name: str, *, ceiling: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1 or value > ceiling:
        raise ValueError(f"{name} must be an integer from 1 to {ceiling}")
    return int(value)


def _canonical_rel_dir(raw: object, name: str) -> str:
    if not isinstance(raw, str) or not raw.strip() or "\\" in raw or "\x00" in raw:
        raise ValueError(f"{name} must be a canonical relative directory path")
    posix = PurePosixPath(raw)
    if posix.is_absolute() or ".." in posix.parts or "." in posix.parts or posix.as_posix() != raw:
        raise ValueError(f"{name} must be a canonical relative directory path")
    if not posix.parts or posix.parts[0] == ".rsi":
        raise ValueError(f"{name} must not target .rsi")
    return raw


def _resolve_confined_file(workspace: Path, allowed_root: Path, rel: object, *, max_bytes: int) -> tuple[str, Path]:
    """Resolve a workspace-relative regular file strictly under ``allowed_root`` without following symlinks."""
    if not isinstance(rel, str) or not rel.strip() or "\\" in rel or "\x00" in rel:
        raise _pre_error("permission", "permission_denied")
    posix = PurePosixPath(rel)
    if posix.is_absolute() or ".." in posix.parts or "." in posix.parts or posix.as_posix() != rel:
        raise _pre_error("permission", "permission_denied")
    ws = workspace.resolve()
    allowed = allowed_root.resolve()
    if not allowed.is_relative_to(ws):
        raise _pre_error("permission", "permission_denied")
    current = ws
    for part in posix.parts:
        current = current / part
        if current.is_symlink():
            raise _pre_error("permission", "permission_denied")
    resolved = current.resolve()
    if not resolved.is_relative_to(allowed) or not resolved.is_file():
        raise _pre_error("permission", "permission_denied")
    try:
        size = resolved.stat().st_size
    except OSError:
        raise _pre_error("permission", "permission_denied") from None
    if size < 2 or size > max_bytes:
        raise _pre_error("permission", "permission_denied")
    return posix.as_posix(), resolved


def _prepare_confined_output_dir(workspace: Path, output_root: str, method_id: str) -> Path:
    """Create ``workspace/<output_root>/<method_id>`` refusing any symlink along the path."""
    ws = workspace.resolve()
    rel = PurePosixPath(output_root) / method_id
    if rel.is_absolute() or ".." in rel.parts or "." in rel.parts or not rel.parts:
        raise TrajectorySealError("invalid self-rollout output path")
    current = ws
    for part in rel.parts[:-1]:
        current = current / part
        if current.is_symlink():
            raise TrajectorySealError(f"refusing symlink in self-rollout output path: {current}")
        if current.exists():
            if not current.is_dir():
                raise TrajectorySealError(f"self-rollout output parent is not a directory: {current}")
        else:
            current.mkdir(mode=0o755, exist_ok=False)
        if not current.resolve().is_relative_to(ws):
            raise TrajectorySealError("self-rollout output parent escapes workspace")
    target = current / rel.parts[-1]
    if target.is_symlink() or target.exists():
        raise TrajectorySealError(f"refusing existing or symlinked self-rollout output path: {target}")
    target.mkdir(mode=0o755, exist_ok=False)
    assert_under_agent_tree(target, ws)
    return target


def _extract_setup_kinds(task_doc: Mapping[str, object]) -> tuple[str, ...]:
    kinds: list[str] = []
    for item in task_doc.get("config") or ():
        if isinstance(item, Mapping):
            kind = str(item.get("type") or "").strip()
            if kind:
                kinds.append(kind)
    return tuple(kinds)


def _parse_synthetic_task(rel_path: str, raw_bytes: bytes, frozen_rel: str) -> TaskSpec:
    try:
        doc = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise _pre_error("permission", "permission_denied") from None
    if not isinstance(doc, Mapping):
        raise _pre_error("permission", "permission_denied")
    task_id = doc.get("id")
    instruction = doc.get("instruction")
    evaluator = doc.get("evaluator")
    if (not isinstance(task_id, str) or not _SAFE_ID.fullmatch(task_id)
            or not isinstance(instruction, str) or not instruction.strip()
            or not isinstance(evaluator, Mapping)):
        raise _pre_error("permission", "permission_denied")
    raw_config = doc.get("config")
    if raw_config is not None:
        if not isinstance(raw_config, list) or any(not isinstance(item, Mapping) for item in raw_config):
            raise _pre_error("permission", "permission_denied")
    category = str(doc.get("snapshot") or SYNTHETIC_CATEGORY).strip() or SYNTHETIC_CATEGORY
    if not _SAFE_ID.fullmatch(category):
        category = SYNTHETIC_CATEGORY
    digest = hashlib.sha256(raw_bytes).hexdigest()
    return TaskSpec(
        category=category,
        task_id=task_id,
        task_path=frozen_rel,
        sha256=digest,
        setup_kinds=_extract_setup_kinds(doc),
    )


class _SyntheticOsWorldRunner(OsWorldUnitRunner):
    """OsWorldUnitRunner reading synthetic task JSONs from a Host-frozen directory."""

    def __init__(self, settings, *, source_root: str | Path, task_root: str | Path,
                 containers, loop_file: str | Path | None = None):
        super().__init__(settings, source_root=source_root, containers=containers, loop_file=loop_file)
        self.task_root = Path(task_root).resolve()

    def _task_bytes(self, task: TaskSpec) -> bytes:
        path = (self.task_root / task.task_path).resolve()
        if not path.is_relative_to(self.task_root) or path.is_symlink() or not path.is_file():
            raise ValueError("synthetic task file escaped its frozen directory")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != task.sha256:
            raise ValueError("synthetic task file changed after submission freeze")
        return raw


def _write_json_atomic(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(dict(payload), ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def _shared_file_transport(base_transport: Mapping[str, object]) -> dict[str, object]:
    """Convert a configured budgeted_proxy transport to per-lease ``shared_file`` delivery."""
    out = {k: v for k, v in dict(base_transport).items()
           if k not in ("listen_host", "advertise_host", "port")}
    out["delivery"] = "shared_file"
    return out


class OsWorldSelfRolloutAction:
    """Host-owned bounded offline CUA self-rollout TaskAction."""

    def __init__(
        self,
        *,
        host,
        setup,
        max_tasks: int = 8,
        max_steps: int = 30,
        max_parallel: int = 2,
        wall_s: int = 1800,
        task_timeout_s: int = 900,
        input_root: str = "synthetic_tasks",
        output_root: str = "data/self_rollouts",
        runner_factory=None,
    ) -> None:
        self.host = host
        self.setup = setup
        self.max_tasks = _positive_int(max_tasks, "max_tasks", ceiling=MAX_HARD_TASKS)
        self.max_steps = _positive_int(max_steps, "max_steps", ceiling=MAX_HARD_STEPS)
        self.max_parallel = _positive_int(max_parallel, "max_parallel", ceiling=MAX_HARD_PARALLEL)
        self.wall_s = _positive_int(wall_s, "wall_s", ceiling=MAX_HARD_WALL_S)
        self.task_timeout_s = _positive_int(task_timeout_s, "task_timeout_s", ceiling=MAX_HARD_TASK_TIMEOUT_S)
        self.input_root = _canonical_rel_dir(input_root, "input_root")
        self.output_root = _canonical_rel_dir(output_root, "output_root")
        self.runner_factory = runner_factory or _SyntheticOsWorldRunner

        self._root = Path(host.run_dir) / "self_rollouts"
        self._lock = threading.Lock()
        self._run_gate = threading.Lock()
        self._jobs: dict[str, dict[str, object]] = {}
        self._request_ids: dict[str, tuple[str, str]] = {}
        self._events: dict[str, threading.Event] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._closed = False

    def capabilities(self) -> TaskActionCapabilities:
        return TaskActionCapabilities(
            name=ACTION_NAME,
            operations=OPERATIONS,
            resume_terminal=False,
            resume_running=False,
            cancel_running=False,
            retry_preexecution=False,
        )

    def _journal(self, event: str, **fields: object) -> None:
        try:
            journal = self.host.trajectory_journal()
            if journal is not None:
                journal.append(event, **fields)
        except Exception:
            pass

    def _workspace(self) -> Path:
        ws = getattr(self.setup, "workspace", None)
        if ws is None:
            raise _pre_error("resource", "resource_unavailable")
        path = Path(ws)
        if path.is_symlink() or not path.is_dir():
            raise _pre_error("resource", "resource_unavailable")
        return path.resolve()

    def _eval_plugin(self):
        plugin = getattr(self.setup, "plugin", None)
        if plugin is None:
            raise _pre_error("resource", "resource_unavailable")
        return plugin

    def _resolve_candidate_artifact(self, candidate_id: str) -> Path:
        if not isinstance(candidate_id, str) or not _SAFE_ID.fullmatch(candidate_id):
            raise _pre_error("permission", "permission_denied")
        training_action = self.host.training_action() if callable(getattr(self.host, "training_action", None)) else None
        if training_action is None:
            raise _pre_error("infrastructure", "capability_unsupported")
        lock = getattr(training_action, "_lock", None)
        jobs = getattr(training_action, "_jobs", None)
        artifacts = getattr(training_action, "artifacts", None)
        if jobs is None or artifacts is None:
            raise _pre_error("infrastructure", "capability_unsupported")
        with (lock if lock is not None else ExitStack()):
            entry = jobs.get(candidate_id)
            if entry is None:
                for item in jobs.values():
                    cand = item.get("candidate")
                    if cand is not None and getattr(cand, "id", None) == candidate_id:
                        entry = item
                        break
            if entry is None or entry.get("state") != "completed" or entry.get("abandoned"):
                raise _pre_error("permission", "permission_denied")
            cand = entry.get("candidate")
            cand_artifacts = getattr(cand, "artifacts", ()) if cand is not None else ()
            if not cand_artifacts:
                raise _pre_error("permission", "permission_denied")
            artifact_path = Path(artifacts.resolve(cand_artifacts[0])).resolve()
        try:
            weights_form(artifact_path)
        except Exception:
            raise _pre_error("permission", "permission_denied") from None
        return artifact_path

    def _can_serve_base_target(self, plugin) -> bool:
        return (
            getattr(plugin, "serve", None) is not None
            and getattr(plugin, "base_model", None) is not None
            and getattr(plugin, "driver", None) is not None
            and bool(getattr(plugin, "driver_transport", None))
        )

    def _resolve_shared_driver(self):
        managed = getattr(self.host, "_managed_driver_spec", None)
        if managed is None:
            raise _pre_error("resource", "resource_unavailable")
        driver = getattr(managed, "driver", None)
        transport = getattr(managed, "driver_transport", None)
        if driver is None or not transport:
            raise _pre_error("resource", "resource_unavailable")
        if not getattr(driver, "image_input", False):
            raise _pre_error("infrastructure", "capability_unsupported")
        return driver, _shared_file_transport(transport)

    # ------------------------------------------------------------ operations
    def call(self, operation: str, payload: Mapping[str, object]) -> Mapping[str, object]:
        if self._closed:
            raise TaskActionError("cua_rollout action is closed")
        if operation == "submit":
            return self._submit(payload)
        if operation == "execute":
            return self._execute(payload)
        if operation == "status":
            return self._status(payload)
        if operation == "wait":
            return self._wait(payload)
        raise TaskActionError("unsupported cua_rollout operation")

    def _submit(self, payload: Mapping[str, object]) -> Mapping[str, object]:
        workspace = self._workspace()
        allowed_input = workspace / self.input_root
        req_rel, req_path = _resolve_confined_file(
            workspace, allowed_input, payload.get("path"), max_bytes=MAX_REQUEST_BYTES
        )
        raw_req = req_path.read_bytes()
        try:
            doc = json.loads(raw_req.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise _pre_error("permission", "permission_denied") from None
        if not isinstance(doc, Mapping) or set(doc) - _REQUEST_FIELDS:
            raise _pre_error("permission", "permission_denied")
        if doc.get("schema_version") != SCHEMA_VERSION:
            raise _pre_error("permission", "permission_denied")

        task_paths = doc.get("tasks")
        if not isinstance(task_paths, list) or not task_paths or len(task_paths) > self.max_tasks:
            raise _pre_error("permission", "permission_denied")

        req_max_steps = doc.get("max_steps", self.max_steps)
        if isinstance(req_max_steps, bool) or not isinstance(req_max_steps, int) or req_max_steps < 1:
            raise _pre_error("permission", "permission_denied")
        effective_steps = min(int(req_max_steps), self.max_steps)

        req_parallel = doc.get("max_parallel", 1)
        if isinstance(req_parallel, bool) or not isinstance(req_parallel, int) or req_parallel < 1:
            raise _pre_error("permission", "permission_denied")
        effective_parallel = min(int(req_parallel), self.max_parallel)

        candidate_id = doc.get("candidate_id")
        candidate_path: Path | None = None
        if candidate_id is not None:
            if not isinstance(candidate_id, str):
                raise _pre_error("permission", "permission_denied")
            candidate_path = self._resolve_candidate_artifact(candidate_id)
        else:
            # Verify Phase-1 shared driver or on-demand base target serving is available.
            if getattr(self.host, "_managed_driver_spec", None) is not None:
                self._resolve_shared_driver()
            elif not self._can_serve_base_target(self._eval_plugin()):
                raise _pre_error("resource", "resource_unavailable")

        request_id = payload.get("request_id")
        if request_id is not None:
            if not isinstance(request_id, str) or not _SAFE_ID.fullmatch(request_id):
                raise _pre_error("permission", "permission_denied")

        # Validate & read every synthetic task file strictly under workspace/<input_root>/.
        task_entries: list[tuple[str, bytes]] = []
        seen_rel: set[str] = set()
        for item in task_paths:
            t_rel, t_path = _resolve_confined_file(
                workspace, allowed_input, item, max_bytes=MAX_TASK_JSON_BYTES
            )
            if t_rel in seen_rel:
                raise _pre_error("permission", "permission_denied")
            seen_rel.add(t_rel)
            task_entries.append((t_rel, t_path.read_bytes()))

        # Compute deterministic submission digest for idempotent request_id retry.
        hasher = hashlib.sha256()
        hasher.update(raw_req)
        for t_rel, t_bytes in task_entries:
            hasher.update(t_rel.encode("utf-8") + b"\x00" + t_bytes + b"\x00")
        submission_sha256 = hasher.hexdigest()

        with self._lock:
            if request_id is not None and request_id in self._request_ids:
                prev_id, prev_digest = self._request_ids[request_id]
                if prev_digest != submission_sha256:
                    raise _pre_error("permission", "permission_denied")
                return self._public_view(self._jobs[prev_id])

        batch_hint = doc.get("batch_id")
        if batch_hint is not None:
            if not isinstance(batch_hint, str) or not _SAFE_ID.fullmatch(batch_hint):
                raise _pre_error("permission", "permission_denied")
            method_id = f"{batch_hint}-{uuid.uuid4().hex[:8]}"
        else:
            method_id = f"rollout-{uuid.uuid4().hex[:12]}"

        job_dir = self._root / method_id
        frozen_dir = job_dir / "frozen"
        frozen_dir.mkdir(parents=True, exist_ok=False)
        try:
            (frozen_dir / "request.json").write_bytes(raw_req)

            tasks: list[TaskSpec] = []
            seen_dirnames: set[str] = set()
            for idx, (t_rel, t_bytes) in enumerate(task_entries):
                frozen_name = f"task-{idx:03d}.json"
                (frozen_dir / frozen_name).write_bytes(t_bytes)
                spec = _parse_synthetic_task(t_rel, t_bytes, frozen_name)
                dirname = task_record_dirname(spec)
                if dirname in seen_dirnames:
                    raise _pre_error("permission", "permission_denied")
                seen_dirnames.add(dirname)
                tasks.append(spec)

            # Refuse tasks whose setup requires internet downloads (synthetic rollouts run network="none").
            if tasks_needing_egress(tasks):
                self._journal("osworld_self_rollout_egress_refused", method_id=method_id, request=req_rel)
                raise _pre_error("permission", "permission_denied")

            # HeldOutGuard screening on the ENTIRE frozen directory BEFORE any VM launch.
            guard = HeldOutGuard.load(self.host.run_dir)
            if guard is not None:
                try:
                    guard.check(frozen_dir)
                except HeldOutLeak as leak:
                    self._journal(
                        "osworld_self_rollout_heldout_refused",
                        method_id=method_id,
                        path=leak.path,
                        kind=leak.kind,
                        instance=leak.instance,
                        split=leak.split,
                    )
                    raise _pre_error("permission", "permission_denied") from None
                guard_facts: dict[str, object] = {
                    "checked": True,
                    "record_sha256": guard.digest,
                    "held_out_instances": len(guard.instances),
                }
            else:
                task_sets = getattr(getattr(self.setup, "plugin", None), "task_sets", None)
                if task_sets is not None and held_out_fingerprints(task_sets, gate=task_sets.gate):
                    self._journal(
                        "osworld_self_rollout_heldout_record_missing",
                        method_id=method_id,
                        request=req_rel,
                    )
                    raise _pre_error("permission", "permission_denied")
                guard_facts = {"checked": False, "reason": "no_heldout_fingerprints_record"}
        except BaseException:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise

        output_rel = f"{self.output_root}/{method_id}"
        job: dict[str, object] = {
            "method_id": method_id,
            "state": "submitted",
            "request_path": req_rel,
            "submission_sha256": submission_sha256,
            "tasks": tasks,
            "task_count": len(tasks),
            "max_steps": effective_steps,
            "max_parallel": min(effective_parallel, len(tasks)),
            "model_source": "served_candidate" if candidate_path is not None else "shared_driver",
            "candidate_id": None if candidate_id is None else str(candidate_id),
            "candidate_path": None if candidate_path is None else str(candidate_path),
            "output_dir": output_rel,
            "frozen_dir": str(frozen_dir),
            "job_dir": str(job_dir),
            "heldout_guard": guard_facts,
            "published_tasks": 0,
            "videos_written": 0,
            "scored_tasks": 0,
            "error": None,
        }
        _write_json_atomic(job_dir / "state.json", self._public_view(job))

        with self._lock:
            self._jobs[method_id] = job
            self._events[method_id] = threading.Event()
            if request_id is not None:
                self._request_ids[request_id] = (method_id, submission_sha256)

        self._journal(
            "osworld_self_rollout_submitted",
            method_id=method_id,
            task_count=len(tasks),
            max_steps=effective_steps,
            model_source=job["model_source"],
            heldout_checked=guard_facts["checked"],
        )
        return self._public_view(job)

    def _execute(self, payload: Mapping[str, object]) -> Mapping[str, object]:
        method_id = str(payload.get("method_id") or "")
        with self._lock:
            job = self._jobs.get(method_id)
            if job is None:
                raise _pre_error("permission", "permission_denied")
            if job["state"] != "submitted":
                return self._public_view(job)
            job["state"] = "running"
            job["started_at"] = time.time()
            _write_json_atomic(Path(str(job["job_dir"])) / "state.json", self._public_view(job))
            thread = threading.Thread(
                target=self._run_batch_thread,
                args=(method_id,),
                name=f"osw-self-rollout-{method_id[:12]}",
                daemon=True,
            )
            self._threads[method_id] = thread
        thread.start()
        return self._public_view(job)

    def _status(self, payload: Mapping[str, object]) -> Mapping[str, object]:
        method_id = str(payload.get("method_id") or "")
        with self._lock:
            job = self._jobs.get(method_id)
            if job is None:
                raise _pre_error("permission", "permission_denied")
            return self._public_view(job)

    def _wait(self, payload: Mapping[str, object]) -> Mapping[str, object]:
        method_id = str(payload.get("method_id") or "")
        timeout_raw = payload.get("timeout_s", self.wall_s)
        try:
            timeout_s = max(0.0, min(float(timeout_raw), float(self.wall_s)))
        except (TypeError, ValueError):
            timeout_s = float(self.wall_s)
        with self._lock:
            if method_id not in self._jobs:
                raise _pre_error("permission", "permission_denied")
            event = self._events[method_id]
        event.wait(timeout=timeout_s)
        with self._lock:
            return self._public_view(self._jobs[method_id])

    def _public_view(self, job: Mapping[str, object]) -> dict[str, object]:
        return {
            "action": ACTION_NAME,
            "method_id": job["method_id"],
            "state": job["state"],
            "task_count": job["task_count"],
            "max_steps": job["max_steps"],
            "max_parallel": job["max_parallel"],
            "model_source": job["model_source"],
            "candidate_id": job["candidate_id"],
            "output_dir": job["output_dir"],
            "heldout_guard": dict(job["heldout_guard"]),
            "published_tasks": job["published_tasks"],
            "videos_written": job["videos_written"],
            "scored_tasks": job["scored_tasks"],
            "error": job["error"],
        }

    # ------------------------------------------------------------ execution
    def _run_batch_thread(self, method_id: str) -> None:
        event = self._events[method_id]
        try:
            with self._run_gate:
                self._execute_batch(method_id)
        except Exception as error:
            with self._lock:
                job = self._jobs[method_id]
                job["state"] = "failed"
                job["error"] = type(error).__name__
                _write_json_atomic(Path(str(job["job_dir"])) / "state.json", self._public_view(job))
            self._journal("osworld_self_rollout_failed", method_id=method_id, error=type(error).__name__)
        finally:
            event.set()

    def _execute_batch(self, method_id: str) -> None:
        with self._lock:
            job = dict(self._jobs[method_id])
        plugin = self._eval_plugin()
        container_host = getattr(plugin, "container_host", None)
        container_unit = getattr(plugin, "container_unit", None)
        source_root = getattr(plugin, "source_root", None)
        harness_path = getattr(plugin, "harness_path", None)
        base_settings = getattr(plugin, "settings", None)
        if (container_host is None or container_unit is None
                or source_root is None or harness_path is None or base_settings is None):
            raise _exec_error("resource", "resource_unavailable")

        validate_osworld_harness(harness_path)
        workspace = self._workspace()
        job_dir = Path(str(job["job_dir"]))
        frozen_dir = Path(str(job["frozen_dir"]))
        raw_root = job_dir / "raw"
        raw_root.mkdir(parents=True, exist_ok=True)
        tasks: list[TaskSpec] = list(job["tasks"])
        max_steps = int(job["max_steps"])
        max_parallel = max(1, min(int(job["max_parallel"]), len(tasks)))
        deadline = time.monotonic() + float(self.wall_s)

        # Clone runner settings with strict offline isolation (network="none", egress=None).
        rollout_settings = replace(
            base_settings,
            network="none",
            egress=None,
            max_steps=max_steps,
            history_steps=min(int(base_settings.history_steps), max(0, max_steps - 1)),
            task_timeout_s=min(int(base_settings.task_timeout_s), self.task_timeout_s),
        )
        rollout_unit = {
            **dict(container_unit),
            "wall_s": min(int(container_unit.get("wall_s", self.wall_s)), self.wall_s + 600),
        }

        with ExitStack() as stack:
            served_base_url: str | None = None
            served_model_name: str | None = None
            shared_driver = None
            shared_transport: dict[str, object] | None = None

            if job["candidate_path"] is not None:
                cand_path = Path(str(job["candidate_path"]))
                form, _ = weights_form(cand_path)
                weights = cand_path if form == "full" else Path(plugin.base_model)
                adapter = None if form == "full" else cand_path
                serve = plugin.serve
                label = "osworld-self-rollout-" + method_id[:10]
                served_base_url = stack.enter_context(
                    served_target(
                        self.host, serve, weights, adapter=adapter, label=label,
                        journal_fields={"purpose": PURPOSE, "method_id": method_id},
                    )
                )
                served_model_name = serve.served_model
                shared_transport = _shared_file_transport(plugin.driver_transport)
            elif getattr(self.host, "_managed_driver_spec", None) is not None:
                shared_driver, shared_transport = self._resolve_shared_driver()
            elif self._can_serve_base_target(plugin):
                serve = plugin.serve
                label = "osworld-self-rollout-" + method_id[:10]
                served_base_url = stack.enter_context(
                    served_target(
                        self.host, serve, Path(plugin.base_model), adapter=None, label=label,
                        journal_fields={"purpose": PURPOSE, "method_id": method_id},
                    )
                )
                served_model_name = serve.served_model
                shared_transport = _shared_file_transport(plugin.driver_transport)
            else:
                shared_driver, shared_transport = self._resolve_shared_driver()

            leases = stack.enter_context(
                container_leases(container_host, rollout_unit, count=max_parallel, label="osworld-rollout")
            )
            workers: list[tuple[object, DriverEndpoint]] = []
            for compute, lease, boxes in leases:
                if served_base_url is not None:
                    endpoint = stack.enter_context(
                        session_endpoint(
                            self.host,
                            plugin.driver,
                            shared_transport,
                            base_url=served_base_url,
                            model=served_model_name,
                            purpose=PURPOSE,
                            compute=compute,
                            lease=lease,
                        )
                    )
                else:
                    raw_ep = stack.enter_context(
                        budgeted_endpoint(
                            self.host,
                            shared_driver,
                            shared_transport,
                            shared_root=compute.host_mount_path(lease),
                            consumer_shared_root=compute.agent_mount_path(lease),
                            purpose=PURPOSE,
                        )
                    )
                    endpoint = DriverEndpoint(
                        raw_ep.base_url,
                        raw_ep.api_key,
                        raw_ep.model,
                        float(shared_driver.timeout_s),
                        scope_id=raw_ep.scope_id,
                        operation=raw_ep.operation,
                        transport=raw_ep.delivery,
                        bridge_root=raw_ep.bridge_root,
                    )
                runner = self.runner_factory(
                    rollout_settings,
                    source_root=source_root,
                    task_root=frozen_dir,
                    containers=boxes,
                )
                workers.append((runner, endpoint))

            results = self._run_on_workers(
                workers,
                harness_path=Path(harness_path),
                tasks=tasks,
                record_dir=raw_root,
                trajectory_root=raw_root,
                deadline=deadline,
            )

        # Publish validated trajectories atomically into workspace/<output_root>/<method_id>/
        publish_root = _prepare_confined_output_dir(workspace, self.output_root, method_id)
        published_names: list[str] = []
        refused: list[dict[str, str]] = []
        videos_written = 0
        outcomes: dict[str, dict[str, object]] = {}

        for task, result in zip(tasks, results):
            dirname = task_record_dirname(task)
            src = raw_root / dirname / TRAJECTORY_DIRNAME
            if src.is_dir():
                try:
                    publish(src, publish_root / dirname, split="synthetic", gate="synthetic", agent_root=workspace)
                    published_names.append(dirname)
                    has_video = (publish_root / dirname / "trajectory.mp4").is_file()
                    if has_video:
                        videos_written += 1
                    outcomes[dirname] = {
                        "score": float(result.score),
                        "scored": bool(result.scored),
                        "steps": int(result.steps),
                        "timed_out": bool(result.timed_out),
                        "error": result.error,
                        "invalid_replies": int(result.invalid_replies),
                        "has_video": has_video,
                    }
                except (TrajectorySealError, OsWorldRunnerError, OSError, ValueError) as err:
                    refused.append({"task": dirname, "error": type(err).__name__})

        publish_round_facts(
            publish_root,
            {
                "action": ACTION_NAME,
                "method_id": method_id,
                "split": "synthetic",
                "model_source": job["model_source"],
                "candidate_id": job["candidate_id"],
                "heldout_guard": job["heldout_guard"],
                "tasks": published_names,
                "refused_tasks": refused,
                "outcomes": outcomes,
            },
            agent_root=workspace,
        )
        task_sets = getattr(plugin, "task_sets", None)
        if task_sets is not None:
            assert_sealed(workspace, task_sets, gate=task_sets.gate)

        scored_count = sum(1 for r in results if r.scored)
        with self._lock:
            live = self._jobs[method_id]
            live["state"] = "completed"
            live["published_tasks"] = len(published_names)
            live["videos_written"] = videos_written
            live["scored_tasks"] = scored_count
            live["error"] = None
            _write_json_atomic(job_dir / "state.json", self._public_view(live))

        self._journal(
            "osworld_self_rollout_completed",
            method_id=method_id,
            published_tasks=len(published_names),
            videos_written=videos_written,
            scored_tasks=scored_count,
        )

    def _run_on_workers(
        self,
        workers: Sequence[tuple[object, DriverEndpoint]],
        *,
        harness_path: Path,
        tasks: Sequence[TaskSpec],
        record_dir: Path,
        trajectory_root: Path,
        deadline: float,
    ) -> list[TaskResult]:
        buckets: list[list[TaskSpec]] = [[] for _ in workers]
        for idx, task in enumerate(tasks):
            buckets[idx % len(workers)].append(task)
        done: dict[str, TaskResult] = {}
        errors: list[BaseException] = []
        done_lock = threading.Lock()

        def _worker(runner, endpoint, share):
            for task in share:
                if self._closed or time.monotonic() >= deadline:
                    break
                try:
                    res = runner.evaluate(
                        harness_path, [task], endpoint, record_dir=record_dir, trajectory_root=trajectory_root
                    )
                    with done_lock:
                        for item in res:
                            done[task_record_dirname(item)] = item
                except BaseException as exc:
                    with done_lock:
                        errors.append(exc)
                    return

        if len(workers) == 1:
            _worker(workers[0][0], workers[0][1], buckets[0])
        else:
            threads = [
                threading.Thread(target=_worker, args=(r, ep, b), daemon=True)
                for (r, ep), b in zip(workers, buckets)
            ]
            for t in threads:
                t.start()
            # Always wait for in-flight single-task calls to finish before ExitStack
            # tears down container leases underneath them.
            for t in threads:
                t.join()
        if errors:
            raise errors[0]
        ordered: list[TaskResult] = []
        for task in tasks:
            key = task_record_dirname(task)
            if key in done:
                ordered.append(done[key])
            else:
                ordered.append(
                    TaskResult(
                        category=task.category,
                        task_id=task.task_id,
                        score=0.0,
                        scored=False,
                        steps=0,
                        elapsed_s=0.0,
                        error="wall_budget_exceeded",
                        timed_out=True,
                    )
                )
        return ordered

    def close(self) -> None:
        self._closed = True
        with self._lock:
            threads = list(self._threads.values())
        for thread in threads:
            thread.join(timeout=5.0)


def create(
    *,
    host,
    setup,
    max_tasks: int = 8,
    max_steps: int = 30,
    max_parallel: int = 2,
    wall_s: int = 1800,
    task_timeout_s: int = 900,
    input_root: str = "synthetic_tasks",
    output_root: str = "data/self_rollouts",
    runner_factory=None,
) -> OsWorldSelfRolloutAction:
    """Factory entry point for ``task_setup.options.actions.cua_rollout``."""
    return OsWorldSelfRolloutAction(
        host=host,
        setup=setup,
        max_tasks=max_tasks,
        max_steps=max_steps,
        max_parallel=max_parallel,
        wall_s=wall_s,
        task_timeout_s=task_timeout_s,
        input_root=input_root,
        output_root=output_root,
        runner_factory=runner_factory,
    )


__all__ = [
    "ACTION_NAME",
    "OsWorldSelfRolloutAction",
    "PURPOSE",
    "SCHEMA_VERSION",
    "create",
]
