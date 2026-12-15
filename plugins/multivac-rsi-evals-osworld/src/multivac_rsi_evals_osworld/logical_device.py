"""OSWorld managed Logical Device plugin (docs/RFC_LOGICAL_DEVICES.md §6 · PR 3A).

Adapts the run's already-bound :class:`OsWorldSelfRolloutAction` (``cua_rollout``)
to the unified Logical Device protocol (``desktop.collect``) without duplicating
authorization, frozen-input storage, held-out fingerprint screening, model
serving/metering, or VM execution.

Strict invariants:
- Single shared executor: wraps the bound ``OsWorldSelfRolloutAction`` instance;
  submitting/executing across ``device.call`` and legacy ``action.*`` shares the
  same ``method_id``, frozen inputs, job table, and executes at most one batch.
- Strict two-phase intent: ``phase="submit"`` freezes and validates inputs only
  (never auto-executes); ``phase="execute"`` runs a previously frozen ``method_id``.
- No live desktop control, no cancellation, no checkpoint resume in v1.
- ``screen`` stays ``inner_model``-only via ``step_request``; ``desktop.collect``
  declares ``synthetic_rollouts`` as a distinct discoverable observation source
  (never auto-published).
"""
from __future__ import annotations

import threading
from typing import Any, Mapping

from multivac_rsi.logical_devices.contracts import (
    CallContext,
    DESCRIPTOR_SCHEMA,
    DeviceAccessError,
    DeviceConfigError,
    DeviceValidationError,
    OperationRef,
    STATE_SCHEMA,
)
from multivac_rsi.task_actions import (
    TaskActionError,
    TaskActionExecutionError,
    TaskActionPreExecutionError,
    TaskActionRegistry,
)
from multivac_rsi_evals_osworld.self_rollout import ACTION_NAME, OsWorldSelfRolloutAction

CAPABILITY_ID = "desktop.collect"
DEFAULT_MEMBER = "desktop"

_INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "phase": {
            "type": "string",
            "enum": ["submit", "execute"],
        },
        "path": {
            "type": "string",
            "minLength": 1,
        },
        "method_id": {
            "type": "string",
            "minLength": 1,
        },
        "wait": {
            "type": "boolean",
        },
        "timeout_s": {
            "type": "number",
            "minimum": 0,
        },
    },
    "required": ["phase"],
}

_RESULT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "phase": {"type": "string", "enum": ["submit", "execute"]},
        "action": {"type": "string"},
        "method_id": {"type": "string"},
        "state": {"type": "string"},
        "task_count": {"type": "integer"},
        "max_steps": {"type": "integer"},
        "max_parallel": {"type": "integer"},
        "model_source": {"type": ["string", "null"]},
        "candidate_id": {"type": ["string", "null"]},
        "output_dir": {"type": ["string", "null"]},
        "heldout_guard": {"type": "object", "additionalProperties": True},
        "published_tasks": {"type": "integer"},
        "videos_written": {"type": "integer"},
        "scored_tasks": {"type": "integer"},
        "error": {"type": ["string", "null"]},
    },
    "required": ["phase", "action", "method_id", "state", "task_count"],
}


def _resolve_bound_action(options: Mapping[str, Any]) -> OsWorldSelfRolloutAction:
    """Locate the run's single already-bound OsWorldSelfRolloutAction (never create a second one)."""
    direct = options.get("task_action")
    if isinstance(direct, OsWorldSelfRolloutAction):
        return direct
    services = options.get("_host_services") or options.get("host_services")
    if isinstance(services, Mapping):
        reg = services.get("task_actions")
        if isinstance(reg, TaskActionRegistry):
            inner = getattr(reg, "_actions", {}).get(ACTION_NAME)
            if isinstance(inner, OsWorldSelfRolloutAction):
                return inner
        direct_svc = services.get(ACTION_NAME)
        if isinstance(direct_svc, OsWorldSelfRolloutAction):
            return direct_svc
    raise DeviceConfigError(
        "OSWorld logical device requires an already-bound cua_rollout TaskAction instance",
        code="missing_bound_action",
    )


def _map_job_state(phase: str, job_state: str) -> str:
    if phase == "submit":
        return "succeeded" if job_state in {"submitted", "running", "succeeded", "completed"} else "failed"
    if job_state in {"submitted", "running"}:
        return "running"
    if job_state in {"succeeded", "completed"}:
        return "succeeded"
    if job_state == "cancelled":
        return "cancelled"
    return "failed"


def _map_action_error(exc: Exception) -> DeviceAccessError | DeviceValidationError:
    if isinstance(exc, TaskActionPreExecutionError):
        code = getattr(getattr(exc, "failure", None), "code", "permission_denied") or "permission_denied"
        return DeviceAccessError(f"desktop.collect rejected: {code}", code=str(code))
    if isinstance(exc, TaskActionExecutionError):
        code = getattr(getattr(exc, "failure", None), "code", "execution_failed") or "execution_failed"
        return DeviceAccessError(f"desktop.collect execution failed: {code}", code=str(code))
    return DeviceValidationError(str(exc), code="action_error")


class OsWorldLogicalDevice:
    """Managed LogicalDevice view over a bound :class:`OsWorldSelfRolloutAction`."""

    def __init__(
        self,
        *,
        device_id: str,
        action: OsWorldSelfRolloutAction,
        allowed_splits: tuple[str, ...] = ("synthetic",),
    ) -> None:
        self._device_id = str(device_id)
        self._action = action
        self._splits = tuple(s for s in allowed_splits if s and s not in {"heldout", "test", "sealed"})
        if not self._splits:
            raise DeviceConfigError("OSWorld logical device requires non-sealed allowed_splits", code="invalid_config")
        self._lock = threading.Lock()
        # operation_id -> (phase, method_id)
        self._op_to_method: dict[str, tuple[str, str]] = {}

    def describe(self) -> Mapping[str, Any]:
        return {
            "schema_version": DESCRIPTOR_SCHEMA,
            "device_id": self._device_id,
            "device_class": "environment",
            "capabilities": [
                {
                    "capability_id": CAPABILITY_ID,
                    "version": "1",
                    "family": "collect",
                    "access_modes": ["managed"],
                    "audiences": ["outer_agent"],
                    "splits": list(self._splits),
                    "limits": {
                        "max_tasks": int(self._action.max_tasks),
                        "max_steps": int(self._action.max_steps),
                        "max_parallel": int(self._action.max_parallel),
                        "wall_s": int(self._action.wall_s),
                    },
                    "input_schema": _INPUT_SCHEMA,
                    "result_schema": _RESULT_SCHEMA,
                    "completion_criteria": (
                        "phase=submit freezes and screens synthetic task manifest without launching VMs; "
                        "phase=execute launches bounded offline rollout batch for a frozen method_id."
                    ),
                    "cancellation_supported": False,
                    "observation_sources": ["synthetic_rollouts"],
                }
            ],
        }

    def state(self) -> Mapping[str, Any]:
        closed = bool(getattr(self._action, "_closed", False))
        with self._action._lock:
            total = len(self._action._jobs)
            active = sum(1 for j in self._action._jobs.values() if j.get("state") == "running")
        return {
            "schema_version": STATE_SCHEMA,
            "device_id": self._device_id,
            "status": "closed" if closed else "ready",
            "jobs_total": total,
            "jobs_running": active,
            "limits": {
                "max_tasks": int(self._action.max_tasks),
                "max_steps": int(self._action.max_steps),
                "max_parallel": int(self._action.max_parallel),
                "wall_s": int(self._action.wall_s),
            },
        }

    def submit(self, ctx: CallContext, capability_id: str, arguments: Mapping[str, Any]) -> OperationRef:
        if capability_id != CAPABILITY_ID:
            raise DeviceAccessError("device or capability is not available", code="not_available")

        phase = str(arguments.get("phase") or "")
        if phase == "submit":
            if "method_id" in arguments or "wait" in arguments or "timeout_s" in arguments:
                raise DeviceValidationError(
                    "phase='submit' accepts only 'path' (cannot combine submit and execute)",
                    code="invalid_phase_arguments",
                )
            path = arguments.get("path")
            if not isinstance(path, str) or not path.strip():
                raise DeviceValidationError("phase='submit' requires workspace-relative 'path'", code="missing_path")
            try:
                view = dict(self._action.call("submit", {"path": path, "request_id": ctx.request_id}))
            except TaskActionError as exc:
                raise _map_action_error(exc) from exc
            method_id = str(view["method_id"])
            with self._lock:
                self._op_to_method[ctx.operation_id] = ("submit", method_id)
            result = {"phase": "submit", **view}
            return OperationRef(
                operation_id=ctx.operation_id,
                status=_map_job_state("submit", str(view.get("state") or "")),
                result=result,
                error=view.get("error"),
            )

        if phase == "execute":
            if "path" in arguments:
                raise DeviceValidationError(
                    "phase='execute' requires frozen 'method_id' and forbids 'path'",
                    code="invalid_phase_arguments",
                )
            method_id = arguments.get("method_id")
            if not isinstance(method_id, str) or not method_id.strip():
                raise DeviceValidationError("phase='execute' requires 'method_id'", code="missing_method_id")
            wait = bool(arguments.get("wait", False))
            if "timeout_s" in arguments and not wait:
                raise DeviceValidationError("timeout_s is only valid when wait=true", code="invalid_phase_arguments")
            try:
                view = dict(self._action.call("execute", {"method_id": method_id}))
                if wait:
                    cap_wall = float(ctx.limits.get("wall_s", self._action.wall_s))
                    req_timeout = float(arguments.get("timeout_s", cap_wall))
                    view = dict(self._action.call("wait", {"method_id": method_id, "timeout_s": min(req_timeout, cap_wall)}))
            except TaskActionError as exc:
                raise _map_action_error(exc) from exc
            with self._lock:
                self._op_to_method[ctx.operation_id] = ("execute", method_id)
            result = {"phase": "execute", **view}
            status = _map_job_state("execute", str(view.get("state") or ""))
            return OperationRef(
                operation_id=ctx.operation_id,
                status=status,
                result=result if status == "succeeded" else None,
                error=view.get("error"),
            )

        raise DeviceValidationError(f"unsupported desktop.collect phase {phase!r}", code="invalid_phase")

    def lookup(self, ctx: CallContext, operation_id: str) -> OperationRef:
        with self._lock:
            entry = self._op_to_method.get(operation_id)
        if entry is None:
            raise DeviceAccessError("device or operation is not available", code="not_available")
        phase, method_id = entry
        try:
            view = dict(self._action.call("status", {"method_id": method_id}))
        except TaskActionError as exc:
            raise _map_action_error(exc) from exc
        status = _map_job_state(phase, str(view.get("state") or ""))
        result = {"phase": phase, **view}
        return OperationRef(
            operation_id=operation_id,
            status=status,
            result=result if status == "succeeded" else None,
            error=view.get("error"),
        )

    def close(self) -> None:
        """Idempotent no-op: shared OsWorldSelfRolloutAction lifecycle stays owned by Host._task_actions."""
        return None


class OsWorldLogicalDeviceProvider:
    """Trusted entry-point provider for OSWorld managed logical devices."""

    def members(self) -> Mapping[str, Mapping[str, Any]]:
        return {
            DEFAULT_MEMBER: {
                "device_class": "environment",
                "description": "Bounded offline OSWorld desktop environment (managed synthetic rollout collection)",
            }
        }

    def open(self, member: str, options: Mapping[str, Any]) -> OsWorldLogicalDevice:
        if member != DEFAULT_MEMBER:
            raise DeviceConfigError(f"unknown OSWorld logical device member {member!r}", code="unknown_member")
        action = _resolve_bound_action(options)
        device_id = str(options.get("device_id") or DEFAULT_MEMBER)
        raw_splits = options.get("allowed_splits", ("synthetic",))
        if isinstance(raw_splits, str) or not isinstance(raw_splits, (list, tuple)):
            raise DeviceConfigError("allowed_splits must be a list of split names", code="invalid_config")
        return OsWorldLogicalDevice(
            device_id=device_id,
            action=action,
            allowed_splits=tuple(str(s) for s in raw_splits),
        )
