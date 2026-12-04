"""Versioned evaluation lifecycle, independent of library and compute vendor.

The threaded bridge runs existing synchronous library adapters asynchronously.
It can cancel queued work and restore completed receipts. Running restoration
requires an explicitly selected trusted callback; running cancellation is unsupported.
Native backends implement the same contract with their actual capabilities.
"""

from __future__ import annotations

import errno
import hashlib
import json
import math
import threading
import re
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FutureWaitTimeout
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Mapping, Protocol

from multivac_rsi.adapters import EvaluationReceipt
from multivac_rsi.config_snapshot import freeze_json, thaw_json
from multivac_rsi.controller_stop import close_pool
from multivac_rsi import legacy_identifiers

API_VERSION = "multivac_rsi.evaluation_backend.v1"
STATE_VERSION = 'multivac_rsi.threaded_evaluation_state.v2'
LIFECYCLE_CAPABILITIES = frozenset({"asynchronous", "cancel_pending", "cancel_running", "resume_running", "resume_completed"})
#: The attempt states that will not change again. Public because the
#: loop waits on the same vocabulary and a second copy of the literal
#: is a second thing to keep in step.
TERMINAL_STATES = frozenset({"completed", "failed", "cancelled"})
_TERMINAL = TERMINAL_STATES
FAILURE_STAGES = frozenset({
    "lease_placement_timeout",
    "lease_readiness_timeout",
    "lease_not_ready",
    "disk_full",
    "infra_failure",
})


class EvaluationBackendError(RuntimeError):
    pass


class EvaluationCapabilityError(EvaluationBackendError):
    pass


class EvaluationObservationError(EvaluationBackendError):
    """Observation or protocol failure; the original job is not terminal."""


@dataclass(frozen=True)
class EvaluationFailure:
    """Public diagnostic category; never carries arbitrary exception text.

    ``detail`` is Host-side identity of an infrastructure failure (the lease,
    its scheduler handle and node) for run reports and ``backend_state.json``;
    it is not part of the Agent's projection and not of equality.

    ``code`` is an adapter's own name for the failure's class, from a code set
    (``driver_admission_refused``), never text: what the broker keys repeated
    reference failures on (``eval_broker.REFERENCE_FAILURE_CAP``). Host-side
    like ``detail``, and not part of equality either.
    """
    kind: str
    retryable: bool = False
    detail: Mapping[str, object] | None = field(default=None, compare=False)
    code: str | None = field(default=None, compare=False)

    def __post_init__(self):
        if type(self.kind) is not str or self.kind not in {"infrastructure", "candidate", "evaluator", "provider", "unknown"}:
            raise ValueError("invalid evaluation failure kind")
        if type(self.retryable) is not bool:
            raise ValueError("evaluation failure retryable must be boolean")
        if self.code is not None and (type(self.code) is not str
                                      or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", self.code)):
            raise ValueError("evaluation failure code must be a code-set identifier")

    def agent_projection(self) -> dict[str, object]:
        return {"kind": self.kind, "retryable": self.retryable}

    def sanitized_stage(self) -> str | None:
        """Return an allowlisted, cluster-agnostic failure stage, or None."""
        if self.kind != "infrastructure":
            return self.code if self.code in FAILURE_STAGES else None
        detail = self.detail if isinstance(self.detail, Mapping) else {}
        if "placement_timeout" in detail:
            return "lease_placement_timeout"
        if "ready_deadline_s" in detail:
            return "lease_readiness_timeout"
        detail_stage = detail.get("failure_stage")
        if isinstance(detail_stage, str) and detail_stage in FAILURE_STAGES:
            return detail_stage
        if self.code in FAILURE_STAGES:
            return self.code
        if "lease_id" in detail and "lease_state" in detail:
            return "lease_not_ready"
        return "infra_failure"

    def sanitized_held_s(self) -> float | None:
        """Return non-negative held compute seconds if known, or 0.0 when unplaced."""
        detail = self.detail if isinstance(self.detail, Mapping) else {}
        held_s = detail.get("held_s")
        if isinstance(held_s, (int, float)) and not isinstance(held_s, bool) and math.isfinite(held_s) and held_s >= 0:
            return float(held_s)
        if self.sanitized_stage() == "lease_placement_timeout" or detail.get("placed") is False:
            return 0.0
        return None


class EvaluationExecutionError(EvaluationBackendError):
    """An adapter declares failure semantics while retaining private details."""
    def __init__(self, message: str, *, kind: str, retryable: bool = False, code: str | None = None):
        super().__init__(message)
        self.failure = EvaluationFailure(kind, retryable, code=code)


def infrastructure_cause(error: BaseException):
    """The infrastructure failure behind ``error`` (its ``__cause__``/``__context__`` chain), or None.

    Recognised by an ``infrastructure`` attribute that is True -- today
    :class:`multivac_rsi.compute.lease.LeaseNotReady`, a lease that never became
    usable -- so no adapter has to translate it for it to be classified.
    """
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        if getattr(current, "infrastructure", False) is True:
            return current
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return None


def _is_disk_full(error: BaseException | None) -> bool:
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        if isinstance(current, OSError) and current.errno == errno.ENOSPC:
            return True
        if "no space left on device" in str(current).lower():
            return True
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return False


def _stage_for_cause(cause: BaseException) -> str | None:
    from multivac_rsi.compute.lease import PlacementTimeout, ReadyDeadlinePassed
    from multivac_rsi.compute.readiness import ResourceReadinessError

    if isinstance(cause, PlacementTimeout) or getattr(cause, "placement_timeout", None) is not None:
        return "lease_placement_timeout"
    if isinstance(cause, (ReadyDeadlinePassed, ResourceReadinessError)) or getattr(cause, "deadline_s", None) is not None:
        return "lease_readiness_timeout"
    return None


def _detail_with_stage(detail: dict[str, object] | None, stage: str | None) -> dict[str, object] | None:
    if stage is None:
        return detail
    if detail is None:
        return {"failure_stage": stage}
    if "placement_timeout" in detail or "ready_deadline_s" in detail or detail.get("failure_stage") == stage:
        return detail
    return {**detail, "failure_stage": stage}


def classify_failure(error: BaseException) -> EvaluationFailure:
    """The failure category an evaluation that raised ``error`` is recorded under.

    An adapter's own declaration wins. Otherwise a lease that failed before it
    was usable is ``infrastructure`` and retryable -- nothing of the candidate
    ran on it -- and everything else stays ``unknown``.
    """
    if isinstance(error, EvaluationExecutionError):
        declared = error.failure
        if declared.kind == "infrastructure":
            cause = infrastructure_cause(error)
            disk_full = _is_disk_full(error)
            cause_stage = _stage_for_cause(cause) if cause is not None else None
            stage = "disk_full" if disk_full else cause_stage
            base_detail = _failure_detail(cause) if cause is not None and callable(getattr(cause, "detail", None)) else (
                dict(declared.detail) if isinstance(declared.detail, Mapping) else None
            )
            detail = _detail_with_stage(base_detail, stage)
            retryable = declared.retryable and (getattr(cause, "retryable", True) is not False if cause is not None else True)
            if detail != declared.detail or retryable != declared.retryable:
                return EvaluationFailure(declared.kind, retryable, detail=detail, code=declared.code)
        return declared
    cause = infrastructure_cause(error)
    if cause is not None:
        # A lease that was never placed (compute.lease.PlacementTimeout) is not
        # retried: a fresh one would wait in the same queue.
        stage = "disk_full" if _is_disk_full(error) else _stage_for_cause(cause)
        detail = _detail_with_stage(_failure_detail(cause), stage)
        return EvaluationFailure(
            "infrastructure",
            getattr(cause, "retryable", True) is not False,
            detail=detail,
        )
    if _is_disk_full(error):
        return EvaluationFailure("infrastructure", False, detail={"failure_stage": "disk_full"})
    return EvaluationFailure("unknown")


def _failure_detail(cause) -> dict[str, object] | None:
    detail = getattr(cause, "detail", None)
    if not callable(detail):
        return None
    body = dict(detail())
    for name in ("attempts", "failed_leases"):
        value = getattr(cause, name, None)
        if value is not None:
            body[name] = list(value) if isinstance(value, (list, tuple)) else value
    if getattr(cause, "placed", None) is False:
        body["placed"] = False
    return body


def _digest(value: object) -> str:
    blob = json.dumps(thaw_json(value), sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def evaluation_state_digest(value: object) -> str:
    """The digest a persisted evaluation state and its retained target are signed with."""
    return _digest(value)


def evaluation_state_matches_digest(document: Mapping[str, object]) -> bool:
    """Whether a persisted evaluation state still matches its own ``sha256``.

    One implementation with two readers: the bridge, which refuses to restore a
    document that does not match, and :mod:`multivac_rsi.run_resumability`, which
    only reports what it found. A document with no ``sha256`` at all does not
    match -- it was never signed, so nothing about it can be believed.
    """
    recorded = document.get("sha256")
    body = {key: value for key, value in document.items() if key != "sha256"}
    return isinstance(recorded, str) and recorded == _digest(body)


def validate_evaluation_receipt(receipt, target, *, candidate_sha256=None) -> EvaluationReceipt:
    """One receipt contract for library bridges, native backends and Broker.

    The caller supplies configured identities, never values derived from the
    returned receipt. Candidate identity is required when an execution context
    exists; a standalone backend without one only validates its declared target.
    """
    def reject(message):
        raise EvaluationExecutionError(message, kind="evaluator")
    if not isinstance(receipt, EvaluationReceipt):
        reject("evaluation must return an EvaluationReceipt")
    if not isinstance(receipt.adapter, str) or not receipt.adapter:
        reject("evaluation receipt adapter identity is missing")
    for identity in (receipt.evaluator_fingerprint, receipt.model_fingerprint):
        if identity is not None and (not isinstance(identity, str) or not identity):
            reject("evaluation receipt fingerprint must be a nonempty string or null")
    runtime, context = target.get("evaluator_runtime", {}), target.get("execution_context", {})
    if not isinstance(runtime, Mapping) or not isinstance(context, Mapping):
        reject("evaluation target identity declarations must be objects")
    expected = runtime.get("fingerprint")
    if expected and receipt.evaluator_fingerprint != expected:
        reject("evaluator fingerprint differs from configured target")
    candidate = candidate_sha256 or context.get("candidate_sha256")
    if candidate and receipt.model_fingerprint != candidate:
        reject("evaluation receipt candidate digest differs")
    if not isinstance(receipt.metrics, Mapping):
        reject("evaluation receipt metrics must be an object")
    goals = target.get("metrics", ())
    if not isinstance(goals, (list, tuple)):
        reject("configured evaluation metrics must be a list")
    if any(str(goal["id"]) not in receipt.metrics for goal in goals
           if isinstance(goal, Mapping) and goal.get("id")):
        reject("evaluator receipt missing configured metrics")
    try:
        if (any(not isinstance(key, str) or not key for key in receipt.metrics)
                or any(isinstance(value, bool) or not isinstance(value, (int, float))
                       or not math.isfinite(value) for value in receipt.metrics.values())):
            raise ValueError("non-finite metric")
        if not isinstance(receipt.metadata, Mapping) or (receipt.artifact is not None and not isinstance(receipt.artifact, str)):
            raise ValueError("invalid receipt metadata or artifact")
        detached = replace(receipt, metrics=freeze_json(receipt.metrics), metadata=freeze_json(receipt.metadata))
        _digest({"adapter": detached.adapter, "evaluator_fingerprint": detached.evaluator_fingerprint,
                 "model_fingerprint": detached.model_fingerprint, "metrics": detached.metrics,
                 "artifact": detached.artifact, "metadata": detached.metadata})
    except (TypeError, ValueError, OverflowError):
        reject("evaluator receipt has invalid numeric metrics or non-JSON content")
    return detached


@dataclass(frozen=True)
class EvaluationCapabilities:
    name: str
    modalities: frozenset[str] = frozenset()
    candidate_kinds: frozenset[str] = frozenset()
    feedback_modes: frozenset[str] = frozenset({"aggregate", "none"})
    api_version: str = API_VERSION
    asynchronous: bool = True
    cancel_pending: bool = True
    cancel_running: bool = False
    resume_running: bool = False
    resume_completed: bool = True

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("evaluation backend name is required")
        if not isinstance(self.api_version, str) or not self.api_version.strip():
            raise ValueError("evaluation backend API version is required")
        for field_name in LIFECYCLE_CAPABILITIES:
            if type(getattr(self, field_name)) is not bool:
                raise ValueError("evaluation capability flags must be boolean")
        for field_name in ("modalities", "candidate_kinds", "feedback_modes"):
            names = getattr(self, field_name)
            if (not isinstance(names, (set, frozenset, list, tuple))
                    or any(not isinstance(name, str) or not name.strip() for name in names)):
                raise ValueError("evaluation capability sets must contain nonempty names")
            object.__setattr__(self, field_name, frozenset(names))

    def unsupported(self, target: Mapping[str, object]) -> list[str]:
        reasons = evaluation_requirement_errors(target)
        if not isinstance(target, Mapping):
            return reasons
        if self.api_version != API_VERSION:
            reasons.append("unsupported evaluation backend API version")
        for key, supported in (("modality", self.modalities), ("candidate_kind", self.candidate_kinds), ("feedback", self.feedback_modes)):
            value = str(target.get(key) or ("aggregate" if key == "feedback" else ""))
            if value and value not in supported and "*" not in supported:
                reasons.append(f"unsupported {key}={value}")
        if target.get("execution_mode") == "async" and not self.asynchronous:
            reasons.append("async execution requires asynchronous capability")
        if not reasons:
            for capability in target.get("required_capabilities", ()):
                if not getattr(self, capability):
                    reasons.append(f"unsupported capability {capability}")
        return reasons


def evaluation_requirement_errors(target):
    """Validate lifecycle requests without importing or constructing a plugin."""
    reasons = []
    if not isinstance(target, Mapping):
        return ["evaluation target must be an object"]
    mode = target.get("execution_mode", "sync")
    if not isinstance(mode, str) or mode not in {"sync", "async"}:
        reasons.append("evaluation execution_mode must be sync or async")
    if target.get('backend_api_version', API_VERSION) != API_VERSION:
        reasons.append('unsupported evaluation backend API version')
    required = target.get("required_capabilities", ())
    if (not isinstance(required, (list, tuple))
            or any(not isinstance(name, str) or name not in LIFECYCLE_CAPABILITIES for name in required)):
        reasons.append("required_capabilities must be a list of supported lifecycle names")
    elif len(set(required)) != len(required):
        reasons.append("required_capabilities contains duplicate names")
    return reasons


def negotiate_evaluation_backend(backend, target) -> EvaluationCapabilities:
    """Validate the same contract for registered and directly bound backends."""
    from multivac_rsi.adapters import AdapterRegistry
    reasons = evaluation_requirement_errors(target)
    if reasons:
        raise EvaluationCapabilityError("; ".join(reasons))
    AdapterRegistry().validate("evaluation_backend", backend)
    capabilities = backend.capabilities()
    if not isinstance(capabilities, EvaluationCapabilities):
        raise TypeError("evaluation backend must return EvaluationCapabilities")
    reasons = capabilities.unsupported(target)
    if reasons:
        raise EvaluationCapabilityError("; ".join(reasons))
    return capabilities


@dataclass(frozen=True)
class EvaluationHandle:
    id: str
    backend: str
    run_dir: Path

    def agent_projection(self) -> dict[str, str]:
        return {"id": self.id, "backend": self.backend}


@dataclass(frozen=True)
class EvaluationStatus:
    handle: EvaluationHandle
    state: str
    created_at: float
    started_at: float | None = None
    ended_at: float | None = None
    error: str | None = None
    failure: EvaluationFailure | None = None


def validate_evaluation_handle(handle, *, backend_name=None, run_dir=None) -> EvaluationHandle:
    if (not isinstance(handle, EvaluationHandle)
            or any(not isinstance(value, str) or not value.strip() for value in (handle.id, handle.backend))
            or not isinstance(handle.run_dir, Path)):
        raise EvaluationObservationError('evaluation backend returned an invalid handle')
    if backend_name is not None and handle.backend != backend_name:
        raise EvaluationObservationError('evaluation handle backend identity differs')
    if run_dir is not None and handle.run_dir.resolve() != Path(run_dir).resolve():
        raise EvaluationObservationError('evaluation handle evidence directory differs')
    return handle


def validate_evaluation_status(status, handle, *, previous=None) -> EvaluationStatus:
    validate_evaluation_handle(handle)
    if not isinstance(status, EvaluationStatus) or status.handle != handle:
        raise EvaluationObservationError('evaluation status handle identity differs')
    if not isinstance(status.state, str) or status.state not in {'queued', 'running', *_TERMINAL}:
        raise EvaluationObservationError('evaluation backend returned an invalid state')
    for name in ('created_at', 'started_at', 'ended_at'):
        value = getattr(status, name)
        if value is None and name != 'created_at':
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise EvaluationObservationError('evaluation status timestamps must be finite nonnegative numbers')
    if status.error is not None and not isinstance(status.error, str):
        raise EvaluationObservationError('evaluation status error must be private text or null')
    if status.failure is not None and not isinstance(status.failure, EvaluationFailure):
        raise EvaluationObservationError('evaluation status failure must use the declared failure contract')
    if previous is not None and previous.state in _TERMINAL and status.state != previous.state:
        raise EvaluationObservationError('terminal evaluation state changed')
    return status


def validate_evaluation_usage(value):
    if not isinstance(value, Mapping):
        raise EvaluationObservationError('evaluation usage must be an object')
    for name in ('wall_s', 'gpu_s', 'tokens'):
        amount = value.get(name)
        if amount is None:
            continue
        if (isinstance(amount, bool) or not isinstance(amount, (int, float))
                or not math.isfinite(amount) or amount < 0
                or name == 'tokens' and not isinstance(amount, int)):
            raise EvaluationObservationError('evaluation usage must contain measured nonnegative values or null')
    return value


class EvaluationBackend(Protocol):
    def capabilities(self) -> EvaluationCapabilities: ...
    def evaluate(self, candidate: object, target: Mapping[str, object], *, run_dir: Path) -> EvaluationHandle: ...
    def status(self, handle: EvaluationHandle) -> EvaluationStatus: ...
    def wait(self, handle: EvaluationHandle, *, timeout_s: float | None = None) -> EvaluationStatus: ...
    def cancel(self, handle: EvaluationHandle) -> EvaluationStatus: ...
    def resume(self, handle: EvaluationHandle) -> EvaluationHandle: ...
    def receipt(self, handle: EvaluationHandle) -> EvaluationReceipt | None: ...
    def usage(self, handle: EvaluationHandle) -> Mapping[str, object]: ...


@dataclass
class _Evaluation:
    status: EvaluationStatus
    target: Mapping[str, object]
    receipt: EvaluationReceipt | None = None
    measured_usage: Mapping[str, object] | None = None
    future: Future | None = None
    lock: threading.RLock = field(default_factory=threading.RLock)


class ThreadedEvaluationBackend:
    def __init__(self, factory: Callable[[Mapping[str, object]], object], capabilities: EvaluationCapabilities, *, max_workers: int = 1, resume_callback=None):
        if not capabilities.asynchronous:
            raise EvaluationCapabilityError("threaded bridge must declare asynchronous execution")
        if capabilities.cancel_running or capabilities.resume_running != (resume_callback is not None):
            raise EvaluationCapabilityError("synchronous bridge cannot provide running cancellation or live resume")
        if resume_callback is not None and not callable(resume_callback):raise TypeError('evaluation recovery must be callable')
        self._resume_callback=resume_callback
        self._factory = factory
        self._capabilities = capabilities
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="multivac-rsi-eval")
        self._jobs: dict[str, _Evaluation] = {}
        self._lock = threading.RLock()

    def capabilities(self) -> EvaluationCapabilities:
        return self._capabilities

    def _entry(self, handle: EvaluationHandle) -> _Evaluation:
        with self._lock:
            entry = self._jobs.get(handle.id)
        if entry is None or entry.status.handle != handle:
            raise EvaluationBackendError("unknown or mismatched evaluation handle")
        return entry

    def _persist(self, entry: _Evaluation) -> None:
        status = entry.status
        receipt = entry.receipt
        receipt_data = None if receipt is None else {
            "adapter": receipt.adapter, "evaluator_fingerprint": receipt.evaluator_fingerprint,
            "model_fingerprint": receipt.model_fingerprint, "metrics": thaw_json(receipt.metrics),
            "artifact": receipt.artifact, "metadata": thaw_json(receipt.metadata),
        }
        document = {
            "schema_version": API_VERSION, "state_schema_version":STATE_VERSION, "id": status.handle.id, "backend": status.handle.backend,
            "run_dir": str(status.handle.run_dir), "state": status.state,
            "created_at": status.created_at, "started_at": status.started_at, "ended_at": status.ended_at,
            "error": status.error, "target_sha256": _digest(entry.target), "target":thaw_json(entry.target), "receipt": receipt_data,
            "failure": status.failure.agent_projection() if status.failure is not None else None,
            "measured_usage": thaw_json(entry.measured_usage) if entry.measured_usage is not None else None,
        }
        if status.failure is not None and status.failure.detail:
            # Only on a failure that has one, so every other document is
            # byte-for-byte what it was: which lease, job and node it was.
            document["infrastructure"] = thaw_json(status.failure.detail)
        if status.failure is not None and status.failure.code:
            # The same rule: only a failure that names its class carries it.
            document["failure_code"] = status.failure.code
        document["sha256"] = _digest(document)
        path = status.handle.run_dir / "backend_state.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(document, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(path)

    def evaluate(self, candidate: object, target: Mapping[str, object], *, run_dir: Path) -> EvaluationHandle:
        reasons = self._capabilities.unsupported(target)
        if reasons:
            raise EvaluationCapabilityError("; ".join(reasons))
        snapshot = freeze_json(target)
        run = Path(run_dir).resolve()
        run.mkdir(parents=True, exist_ok=True)
        handle = EvaluationHandle("eval-" + uuid.uuid4().hex, self._capabilities.name, run)
        # A directory cannot silently be repurposed for a second invocation.
        try:
            with (run / "backend_state.json").open("x", encoding="utf-8"):
                pass
        except FileExistsError as exc:
            raise EvaluationBackendError("evaluation run directory already has a handle") from exc
        entry = _Evaluation(EvaluationStatus(handle, "queued", time.time()), snapshot)
        self._persist(entry)
        with self._lock:
            self._jobs[handle.id] = entry
        entry.future = self._pool.submit(self._run, entry, candidate)
        return handle

    def _run(self, entry: _Evaluation, candidate: object) -> None:
        adapter=None
        try:
            with entry.lock:
                entry.status = replace(entry.status, state="running", started_at=time.time())
                self._persist(entry)
            target = thaw_json(entry.target)
            adapter = self._factory(target)
            receipt = adapter.score(candidate, target, run_dir=entry.status.handle.run_dir)
            receipt = validate_evaluation_receipt(receipt, entry.target)
            usage=getattr(adapter,'usage',None)
            measured=freeze_json(validate_evaluation_usage(usage())) if callable(usage) else None
            with entry.lock:
                entry.receipt = receipt
                entry.measured_usage=measured
                entry.status = replace(entry.status, state="completed", ended_at=time.time())
                self._persist(entry)
        except Exception as exc:
            with entry.lock:
                entry.receipt = None
                usage=getattr(adapter,'usage',None)
                if callable(usage):
                    try:entry.measured_usage=freeze_json(validate_evaluation_usage(usage()))
                    except Exception:pass  # Preserve the failure; unknown is never reported as zero.
                failure = classify_failure(exc)
                entry.status = replace(entry.status, state="failed", ended_at=time.time(), error=str(exc), failure=failure)
                try:
                    self._persist(entry)
                except OSError:
                    pass

    def status(self, handle: EvaluationHandle) -> EvaluationStatus:
        entry = self._entry(handle)
        with entry.lock:
            if entry.status.state=='running' and entry.future is not None and entry.future.done() and entry.future.exception() is not None:
                raise EvaluationObservationError('evaluation recovery unresolved; original handle retained')
            return entry.status

    def wait(self, handle: EvaluationHandle, *, timeout_s: float | None = None) -> EvaluationStatus:
        entry = self._entry(handle)
        if entry.future is not None and not entry.future.cancelled():
            try:
                entry.future.result(timeout=timeout_s)
            except FutureWaitTimeout as exc:
                if entry.future.done() and entry.future.exception() is not None:
                    raise EvaluationObservationError('evaluation recovery unresolved; original handle retained') from exc
                # Python 3.10's Future timeout is not the built-in exception.
                # Keep one public observation contract across runtime versions.
                raise TimeoutError("evaluation observation timed out; original handle remains live") from exc
            except Exception as exc:
                raise EvaluationObservationError('evaluation recovery unresolved; original handle retained') from exc
        return self.status(handle)

    def cancel(self, handle: EvaluationHandle) -> EvaluationStatus:
        entry = self._entry(handle)
        with entry.lock:
            if entry.status.state in _TERMINAL:
                return entry.status
            if entry.status.state=='running':
                raise EvaluationCapabilityError('running cancellation is not supported by this evaluation bridge')
            if not self._capabilities.cancel_pending:
                raise EvaluationCapabilityError("queued cancellation is disabled for this evaluation backend")
            if entry.future is not None and entry.future.cancel():
                entry.status = replace(entry.status, state="cancelled", ended_at=time.time())
                self._persist(entry)
                return entry.status
        raise EvaluationCapabilityError("running cancellation is not supported by this evaluation bridge")

    def resume(self, handle: EvaluationHandle) -> EvaluationHandle:
        with self._lock:return self._resume_locked(handle)

    def _resume_locked(self,handle):
        if not self._capabilities.resume_completed and not self._capabilities.resume_running:
            raise EvaluationCapabilityError("completed receipt restoration is disabled for this evaluation backend")
        if handle.id in self._jobs:
            if self._capabilities.resume_running and self._jobs[handle.id].status.state=='running':return handle
            if self.status(handle).state != "completed":
                raise EvaluationCapabilityError("live resume is not supported by this evaluation bridge")
            return handle
        try:
            document = json.loads((handle.run_dir / "backend_state.json").read_text(encoding="utf-8"))
            if not evaluation_state_matches_digest(document):
                raise EvaluationBackendError("evaluation state integrity mismatch")
            document.pop("sha256")
            if legacy_identifiers.current(document.get('state_schema_version'))!=STATE_VERSION:raise EvaluationBackendError('unsupported evaluation state schema')
            if (legacy_identifiers.current(document["schema_version"]), document["id"], document["backend"], document["run_dir"]) != (API_VERSION, handle.id, self._capabilities.name, str(handle.run_dir)):
                raise EvaluationBackendError("evaluation handle identity mismatch")
            target=freeze_json(document['target'])
            if document['target_sha256']!=_digest(target):raise EvaluationBackendError('retained evaluation target differs')
            if document['state']=='running' and self._capabilities.resume_running:
                if document['receipt'] is not None or document['failure'] is not None or document['ended_at'] is not None:
                    raise EvaluationBackendError('running evaluation conflicts with terminal evidence')
                status=EvaluationStatus(handle,'running',document['created_at'],document['started_at'])
                validate_evaluation_status(status,handle)
                reasons=self._capabilities.unsupported(target)
                if reasons:raise EvaluationCapabilityError('; '.join(reasons))
                measured=document['measured_usage']
                if measured is not None:measured=freeze_json(validate_evaluation_usage(measured))
                entry=_Evaluation(status,target,measured_usage=measured)
                self._jobs[handle.id]=entry
                entry.future=self._pool.submit(self._recover,entry)
                return handle
            if document["state"] != "completed":
                raise EvaluationCapabilityError("only completed receipts can be restored by this bridge")
            if not self._capabilities.resume_completed:raise EvaluationCapabilityError('completed receipt restoration is disabled')
            receipt = EvaluationReceipt(**document["receipt"])
            receipt = validate_evaluation_receipt(receipt, target)
            status = EvaluationStatus(handle, "completed", document["created_at"], document["started_at"], document["ended_at"])
            measured=document['measured_usage']
            if measured is not None:measured=freeze_json(validate_evaluation_usage(measured))
            entry = _Evaluation(status, target, receipt=receipt,measured_usage=measured)
            with self._lock:
                self._jobs[handle.id] = entry
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise EvaluationBackendError(f"cannot restore evaluation receipt: {exc}") from exc
        return handle

    def _recover(self,entry):
        # Failure to observe original work is not proof it stopped. Do not
        # overwrite its persisted running identity or call ordinary score.
        receipt=self._resume_callback(entry.status.handle,entry.target)
        receipt=validate_evaluation_receipt(receipt,entry.target)
        with entry.lock:
            original_status=entry.status
            entry.receipt=receipt
            entry.status=replace(entry.status,state='completed',ended_at=time.time())
            try:self._persist(entry)
            except Exception:
                entry.status=original_status;entry.receipt=None
                raise

    def receipt(self, handle: EvaluationHandle) -> EvaluationReceipt | None:
        entry = self._entry(handle)
        with entry.lock:
            return entry.receipt if entry.status.state == "completed" else None

    def usage(self, handle: EvaluationHandle) -> Mapping[str, object]:
        entry=self._entry(handle)
        if entry.measured_usage is not None:
            return {name:entry.measured_usage.get(name) for name in ('wall_s','gpu_s','tokens')}
        status = self.status(handle)
        started = status.started_at
        return {"wall_s": None if started is None else max(0.0, (status.ended_at or time.time()) - started), "gpu_s": None, "tokens": None}

    def close(self) -> None:
        close_pool(self._pool)
