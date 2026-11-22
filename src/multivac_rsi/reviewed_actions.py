"""Frozen, reviewed method execution through trusted task-selected callbacks.

Running execution recovery requires a declared trusted callback. In-progress
review and callback cancellation are unsupported and remain explicitly limited.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as WaitTimeout
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import threading
import uuid
from typing import Mapping

from multivac_rsi.artifacts import ArtifactStore, _hash_path
from multivac_rsi.candidate import ArtifactRef
from multivac_rsi.controller_stop import close_pool, stop_requested
from multivac_rsi.config_snapshot import freeze_json, thaw_json
from multivac_rsi.task_actions import TaskActionCapabilities, TaskActionError,TaskActionFailure,TaskActionPreExecutionError,TaskActionExecutionError

TERMINAL = frozenset({"approved", "rejected", "review_failed", "completed", "execution_failed"})


def _digest(value):
    data = json.dumps(thaw_json(value), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


class ClosureRejected(ValueError):
    """A reviewer's rejection of a closure's shape, safe to show the Agent.

    Reviewers raise it only with fixed text that names files from the
    Agent's own closure, so the submitting Agent can correct and resubmit.
    """


@dataclass(frozen=True)
class ReviewVerdict:
    approved: bool
    checks: Mapping[str, bool] = field(default_factory=dict)
    private_evidence: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self):
        if type(self.approved) is not bool or any(type(value) is not bool for value in self.checks.values()):
            raise ValueError("review decision and checks must be boolean")
        object.__setattr__(self, "checks", freeze_json(self.checks))
        object.__setattr__(self, "private_evidence", freeze_json(self.private_evidence))


@dataclass(frozen=True)
class MethodBinding:
    method_id: str
    closure: ArtifactRef
    protocol_sha256: str
    reviewer_fingerprint: str
    executor_fingerprint: str

    @property
    def sha256(self):
        return _digest(asdict(self))


@dataclass
class _Method:
    binding: MethodBinding
    submitted_path: str
    state: str = "reviewing"
    checks: Mapping[str, bool] = field(default_factory=dict)
    approval_sha256: str | None = None
    output: ArtifactRef | None = None
    failure_phase: str | None = None
    failure: TaskActionFailure | None = None
    execution_attempts: int = 0
    future: object | None = None
    lock: object = field(default_factory=threading.RLock)


class ReviewedMethodAction:
    """One separate Agent request reviews, another executes the approved closure."""
    def __init__(self, *, name, workroot, run_dir, artifacts: ArtifactStore,
                 protocol, reviewer, executor, reviewer_fingerprint, executor_fingerprint,
                 required_files=("run.py", "method.md"), public_checks=(), max_bytes=16 << 20,
                 required_checks=(), sensitive_values=(), journal=None,
                 snapshot_source=None, source_fingerprint="host-workroot.v1",resume_execution=None):
        if resume_execution is not None and not callable(resume_execution):raise TypeError('execution recovery must be callable')
        self._caps = TaskActionCapabilities(name=name, resume_terminal=True,retry_preexecution=True,
            resume_running=resume_execution is not None)
        if not callable(reviewer) or not callable(executor):
            raise TypeError("reviewed actions require a reviewer and executor")
        if not reviewer_fingerprint or not executor_fingerprint:
            raise ValueError("reviewer and executor identities are required")
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError("method closure limit must be positive")
        for rel in required_files:
            path = PurePosixPath(rel)
            if path.is_absolute() or ".." in path.parts or not path.parts or "\\" in rel:
                raise ValueError("required method files must be closure-relative")
        if snapshot_source is not None and not callable(snapshot_source):
            raise TypeError("method snapshot source must be callable")
        if not source_fingerprint or (workroot is None and snapshot_source is None):
            raise ValueError("method requires a declared snapshot source")
        self.workroot = Path(workroot).resolve() if workroot is not None else None
        self.root = Path(run_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.artifacts, self.protocol = artifacts, freeze_json(protocol)
        self.reviewer, self.executor = reviewer, executor
        self.resume_execution=resume_execution
        self.reviewer_fingerprint, self.executor_fingerprint = reviewer_fingerprint, executor_fingerprint
        self.required_files, self.public_checks = tuple(required_files), frozenset(public_checks)
        self.required_checks = frozenset(required_checks)
        self.sensitive_values = tuple(value for value in sensitive_values if value)
        self.max_bytes, self.journal = max_bytes, journal
        self.snapshot_source = snapshot_source
        self.protocol_sha256 = _digest({"api_version": self._caps.api_version, "action": self._caps.name,
            "protocol": self.protocol, "required_files": self.required_files,
            "required_checks": sorted(self.required_checks), "public_checks": sorted(self.public_checks),
            "max_bytes": self.max_bytes, "source_fingerprint": source_fingerprint})
        self._methods, self._lock, self._closed = {}, threading.RLock(), False
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="reviewed-method")

    def capabilities(self):
        return self._caps

    def _persist(self, entry):
        body = {"schema_version": "multivac_rsi.reviewed_method.v1", "binding": asdict(entry.binding),
                "submitted_path": entry.submitted_path, "state": entry.state,
                "checks": thaw_json(entry.checks), "approval_sha256": entry.approval_sha256,
                "output": asdict(entry.output) if entry.output else None, "failure_phase": entry.failure_phase,
                "failure":entry.failure.agent_projection() if entry.failure else None,
                "execution_attempts":entry.execution_attempts}
        folder = self.root / entry.binding.method_id
        folder.mkdir(exist_ok=True)
        temporary = folder / "state.tmp"
        temporary.write_text(json.dumps(body, indent=2)+"\n", encoding="utf-8")
        os.replace(temporary, folder / "state.json")

    def _private_json(self, value):
        text = json.dumps(thaw_json(value), indent=2)
        for secret in self.sensitive_values:
            text = text.replace(secret, "[REDACTED]")
        return text + "\n"

    def _project(self, entry, *, timed_out=False):
        result = {"method_id": entry.binding.method_id, "state": entry.state,
                  "closure_sha256": entry.binding.closure.sha256,
                  "binding_sha256": entry.binding.sha256,
                  "checks": {key:value for key,value in entry.checks.items() if key in self.public_checks}}
        if entry.failure_phase:
            result["failure"] = {"phase": entry.failure_phase,**(entry.failure.agent_projection()
                if entry.failure else {'retryable':False})}
        result['execution_attempts']=entry.execution_attempts
        if entry.state=='running' and entry.future is not None and entry.future.done() and entry.future.exception() is not None:
            result['state']='unresolved'
            result['failure']={'phase':'recovery','code':'recovery_unresolved','retryable':False}
        if entry.state == "completed" and entry.output:
            result["output_artifact"] = asdict(entry.output)
        if timed_out:
            result["observation_timed_out"] = True
        return result

    def _lookup(self, identifier):
        if not isinstance(identifier, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", identifier):
            raise TaskActionError("invalid method identifier")
        with self._lock:
            if identifier in self._methods:
                return self._methods[identifier]
            path = self.root / identifier / "state.json"
            if not path.is_file():
                raise TaskActionError("method is not registered")
            body = json.loads(path.read_text(encoding="utf-8"))
            recovering=body['state']=='running' and self.resume_execution is not None
            if body["state"] not in TERMINAL and not recovering:
                raise TaskActionError("running method cannot be restored by this backend")
            binding = dict(body["binding"])
            binding["closure"] = ArtifactRef(**binding["closure"])
            bound = MethodBinding(**binding)
            if (bound.method_id != identifier or bound.protocol_sha256 != self.protocol_sha256
                or bound.reviewer_fingerprint != self.reviewer_fingerprint
                or bound.executor_fingerprint != self.executor_fingerprint):
                raise TaskActionError("method differs from configured review/execution identities")
            self.artifacts.resolve(bound.closure)
            entry = _Method(bound, body["submitted_path"], state=body["state"], checks=body["checks"],
                approval_sha256=body["approval_sha256"], failure_phase=body["failure_phase"],
                output=ArtifactRef(**body["output"]) if body["output"] else None)
            entry.failure=TaskActionFailure(**body['failure']) if body.get('failure') else None
            entry.execution_attempts=body.get('execution_attempts',0)
            if type(entry.execution_attempts) is not int or entry.execution_attempts<0:
                raise TaskActionError('invalid method execution attempt count')
            if entry.failure and entry.failure.retryable and (
                entry.state!='execution_failed' or entry.failure_phase!='execution'
                or entry.execution_attempts<1 or entry.output is not None):
                raise TaskActionError('retryable failure differs from pre-execution terminal state')
            if (entry.state in {"approved", "completed",'running'} or entry.failure and entry.failure.retryable) and entry.approval_sha256 != bound.sha256:
                raise TaskActionError("method approval does not bind its frozen closure")
            if (entry.state in {'approved','completed','running'} or entry.failure and entry.failure.retryable) and any(
                entry.checks.get(check) is not True for check in self.required_checks):
                raise TaskActionError('restored method approval lacks required successful checks')
            if entry.output:
                self.artifacts.resolve(entry.output)
            if recovering and (entry.execution_attempts<1 or entry.output is not None or entry.failure is not None):
                raise TaskActionError('running method differs from approved original execution')
            self._methods[identifier] = entry
            if recovering:
                entry.future=self._pool.submit(self._execute,entry,self.resume_execution)
                if self.journal:self.journal.append('method_execution_recovery_requested',
                    method_id=identifier,binding_sha256=bound.sha256,research_owner='agent')
            return entry

    def submit(self, rel, request_id=None):
        if not isinstance(rel, str) or not rel.strip():
            raise TaskActionError("method path must be workroot-relative")
        path = PurePosixPath(str(rel))
        if not path.parts or path.is_absolute() or ".." in path.parts or "\\" in str(rel):
            raise TaskActionError("method path must be workroot-relative")
        identifier = request_id or "method-"+uuid.uuid4().hex
        if not isinstance(identifier, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", identifier):
            raise TaskActionError("invalid method request identifier")
        with self._lock:
            if self._closed:
                raise TaskActionError("reviewed method action is closed")
            if identifier in self._methods or (self.root / identifier / "state.json").exists():
                entry = self._lookup(identifier)
                if entry.submitted_path != str(path):
                    raise TaskActionError("method request identifier was already used")
                return self._project(entry)
            if self.snapshot_source is not None:
                # A selected Compute/Environment binding snapshots the Agent's
                # closure through its public interface, without private backend
                # workspace attributes or assuming a shared Host filesystem.
                ref = self.snapshot_source(str(path))
                if not isinstance(ref, ArtifactRef) or not ref.is_dir:
                    raise TaskActionError("snapshot source returned no closure artifact")
            else:
                source = self.workroot
                for part in path.parts:
                    source = source / part
                    if source.is_symlink() or getattr(source, "is_junction", lambda: False)():
                        raise TaskActionError("method closure cannot contain links")
                if not source.is_dir():
                    raise TaskActionError("method submission requires a complete closure directory")
                ref = self.artifacts.add_path(source, name="method", source_root=self.workroot)
            frozen = self.artifacts.resolve(ref)
            if ref.size_bytes > self.max_bytes or any(not (frozen / name).is_file() for name in self.required_files):
                raise TaskActionError("method closure is too large or lacks required files")
            validate = getattr(self.reviewer, "validate_closure", None)
            if validate is not None:
                try:
                    validate(frozen)
                except ClosureRejected as error:
                    raise TaskActionError(str(error)) from None
            binding = MethodBinding(identifier, ref, self.protocol_sha256,
                                    self.reviewer_fingerprint, self.executor_fingerprint)
            entry = _Method(binding, str(path))
            self._methods[identifier] = entry
            self._persist(entry)
            entry.future = self._pool.submit(self._review, entry)
            return self._project(entry)

    def _review(self, entry):
        try:
            frozen = self.artifacts.resolve(entry.binding.closure)
            verdict = self.reviewer(frozen, entry.binding, self.protocol)
            if not isinstance(verdict, ReviewVerdict):
                raise TypeError("reviewer returned no typed decision")
            if verdict.approved and any(verdict.checks.get(key) is not True for key in self.required_checks):
                raise ValueError("reviewer approval lacks required successful checks")
            self.artifacts.resolve(entry.binding.closure)
            with entry.lock:
                entry.checks = verdict.checks
                entry.approval_sha256 = entry.binding.sha256 if verdict.approved else None
                entry.state = "approved" if verdict.approved else "rejected"
                (self.root / entry.binding.method_id / "private_review.json").write_text(
                    self._private_json(verdict.private_evidence), encoding="utf-8")
                self._persist(entry)
                if self.journal:
                    self.journal.append("method_review", method_id=entry.binding.method_id,
                        closure_sha256=entry.binding.closure.sha256, approved=verdict.approved)
        except Exception as error:
            self._fail(entry, "review", error)

    def _fail(self, entry, phase, error):
        from multivac_rsi.compute.lease import LeaseRejected
        failure=TaskActionFailure('unknown','unknown_failure')
        if isinstance(error,LeaseRejected):
            kind,code={'policy':('permission','permission_denied'),'authz':('permission','permission_denied'),
                'budget':('budget','budget_exhausted'),'capability':('infrastructure','capability_unsupported'),
                'quota':('resource','resource_unavailable'),'resource_limit':('resource','resource_unavailable')}.get(
                    error.code,('unknown','unknown_failure'))
            # A later lease request can fail after earlier work has executed.
            # Raw rejection alone is insufficient proof of safe replay.
            failure=TaskActionFailure(kind,code)
        if phase=='execution' and isinstance(error,(TaskActionPreExecutionError,TaskActionExecutionError)):
            failure=error.failure
        with entry.lock:
            entry.state = "review_failed" if phase == "review" else "execution_failed"
            entry.failure_phase = phase
            entry.failure=failure
            entry.approval_sha256 = None if phase == "review" else entry.approval_sha256
            (self.root / entry.binding.method_id / ("private_"+phase+"_failure.json")).write_text(
                self._private_json({"error_type": type(error).__name__, "error": str(error)}), encoding="utf-8")
            self._persist(entry)

    def execute(self, identifier):
        entry = self._lookup(identifier)
        with entry.lock:
            if self._closed:
                raise TaskActionError("reviewed method action is closed")
            retry=entry.state=='execution_failed' and entry.failure is not None and entry.failure.retryable
            if entry.state in {"running", "completed"} or entry.state=='execution_failed' and not retry:
                return self._project(entry)
            if (entry.state != "approved" and not retry) or entry.approval_sha256 != entry.binding.sha256:
                raise TaskActionError("method is not approved for execution")
            try:
                self.artifacts.resolve(entry.binding.closure)
            except Exception as error:
                self._fail(entry, "execution", error)
                raise TaskActionError("approved closure integrity check failed") from error
            entry.state = "running"
            entry.failure=entry.failure_phase=None
            entry.execution_attempts+=1
            self._persist(entry)
            entry.future = self._pool.submit(self._execute, entry)
            return self._project(entry)

    def _execute(self, entry,executor=None):
        try:
            frozen = self.artifacts.resolve(entry.binding.closure)
            output = (self.executor if executor is None else executor)(frozen, entry.binding, self.protocol)
            if not isinstance(output, ArtifactRef):
                raise TypeError("method executor must return a stored output artifact")
            self.artifacts.resolve(entry.binding.closure)
            self.artifacts.resolve(output)
            with entry.lock:
                entry.output, entry.state = output, "completed"
                self._persist(entry)
                if self.journal:
                    self.journal.append("method_executed", method_id=entry.binding.method_id,
                                        closure_sha256=entry.binding.closure.sha256, output_sha256=output.sha256)
        except Exception as error:
            if executor is not None:
                # A failed attachment/observation does not prove the original
                # execution stopped. Keep its persisted identity and state.
                (self.root/entry.binding.method_id/'private_recovery_failure.json').write_text(
                    self._private_json({'error_type':type(error).__name__,'error':str(error)}),encoding='utf-8')
                raise
            self._fail(entry, "execution", error)

    def require_output(self, identifier, candidate):
        """Task evaluator invokes this before accepting an arbitrary candidate path."""
        entry = self._lookup(identifier)
        with entry.lock:
            if entry.state != "completed" or not entry.output or entry.approval_sha256 != entry.binding.sha256:
                raise TaskActionError("candidate requires completed approved method execution")
            self.artifacts.resolve(entry.output)
            if _hash_path(Path(candidate))[0] != entry.output.sha256:
                raise TaskActionError("candidate differs from approved execution output")
            return entry.binding

    def require_any_output(self, candidate):
        """Authorize a candidate only if it equals a completed reviewed output.

        The caller need not trust an Agent-supplied method ID or metadata file.
        This is a Host-side candidate gate, not an Agent-visible listing.
        """
        digest = _hash_path(Path(candidate))[0]
        with self._lock:
            identifiers = sorted({*self._methods,
                *(path.name for path in self.root.iterdir() if path.is_dir())})
        for identifier in identifiers:
            entry = self._lookup(identifier)
            with entry.lock:
                if (entry.state != "completed" or not entry.output
                    or entry.approval_sha256 != entry.binding.sha256
                    or entry.output.sha256 != digest):
                    continue
                self.artifacts.resolve(entry.binding.closure)
                self.artifacts.resolve(entry.output)
                return entry.binding
        raise TaskActionError("candidate is not a completed approved method output")

    def call(self, operation, payload):
        allowed = {"submit": {"path", "request_id"}, "execute": {"method_id"},
                   "status": {"method_id"}, "wait": {"method_id", "timeout_s"}}
        if operation not in allowed or set(payload) - allowed[operation]:
            raise TaskActionError("invalid reviewed method request")
        if operation == "submit":
            return self.submit(payload.get("path"), payload.get("request_id"))
        if operation == "execute":
            return self.execute(payload.get("method_id"))
        entry = self._lookup(payload.get("method_id"))
        timed_out = False
        if operation == "wait":
            timeout = payload.get("timeout_s", 120)
            if type(timeout) not in {int, float} or not math.isfinite(timeout) or timeout < 0:
                raise TaskActionError("method wait timeout must be finite and nonnegative")
            if entry.future and not entry.future.cancelled():
                try:
                    entry.future.result(timeout=timeout)
                except WaitTimeout:
                    timed_out = True
        with entry.lock:
            return self._project(entry, timed_out=timed_out)

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
        # No fabricated cancellation or reattachment; callbacks finish before
        # the owning Host releases their resources.
        if stop_requested():
            close_pool(self._pool)
        else:
            self._pool.shutdown(wait=True, cancel_futures=True)
        for entry in self._methods.values():
            if entry.future and entry.future.cancelled():
                self._fail(entry, "review" if entry.state == "reviewing" else "execution",
                           TaskActionError("owning run closed before callback started"))
