"""Host-side agent gate: Unix-domain JSON control plane for the agent CLI.

Design A (2026-09-17): the model resides in the harness and drives compute only
through the unified platform CLI (``multivac-rsi lease …``). This module is the
Host-side peer of that CLI.

* Socket path defaults to ``<run_dir>/agent.gate.sock``.
* One JSON object request → one JSON object response per connection.
* Backed by ``ComputeClient`` / ``PolicyGateway`` — never exposes scheduler CLIs /
  ``sandboxctl`` / backend handles / secrets.
* ``RSI_AGENT_GATE`` env (socket path) is policy-injected into work-unit env
  when the gate is running so in-unit agents can find the socket.
"""

from __future__ import annotations

import enum
import hmac
import json
import math
import logging
from datetime import datetime, timezone
import os
import shutil
import socket
import threading
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from multivac_rsi import event_outcome, gate_ops

from multivac_rsi.candidate import ArtifactRef
from multivac_rsi.compatibility import CompatibilityView
from multivac_rsi.compute.backend import BackendError, BackendObservationError, Capabilities
from multivac_rsi.compute.client import ComputeClient
from multivac_rsi.compute.gateway import PolicyGateway
from multivac_rsi.compute.session import CommandDenied
from multivac_rsi.compute.lease import (
    MachineEntry,
    ExecResult,
    LeaseId,
    LeaseReceipt,
    LeaseRejected,
    LeaseSpec,
    LeaseState,
    Requester,
    Role,
    Usage,
)

# Unexpected operation failures go to the controller's stderr, which only the Host reads.
_LOG = logging.getLogger(__name__)

# Env var name documented for agents / work units.
AGENT_GATE_ENV = "RSI_AGENT_GATE"
# TCP listen and shared token are runtime env only. Never bake an address or token into an image.
AGENT_GATE_TOKEN_ENV = "RSI_AGENT_GATE_TOKEN"
AGENT_GATE_LISTEN_ENV = "RSI_AGENT_GATE_LISTEN"

#: The runner's read of the Agent's activity on its gate
#: (:meth:`AgentGateServer.activity`). Not an Agent call: never counted, never
#: audited.
ACTIVITY_OP = "gate.activity"
#: The Agent's acknowledgement that it printed a reply carrying layer
#: messages (``layer_message_ids``): only this marks them delivered.
LAYER_ACK_OP = "layer.ack"
#: ``requester`` value the worker relay stamps on the runner's own calls.
RUNNER_REQUESTER = "runner"
#: Error code of an Agent call past the session's deadline
#: (``runner.gate_wait.SESSION_OVER`` reads the same).
SESSION_OVER = "session_over"


def _jsonable(obj: Any) -> Any:
    """Convert dataclasses / enums / frozensets into plain JSON structures.

    Never includes secret values — callers must not pass policy.env here.
    """
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(x) for x in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(_jsonable(x) for x in obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        return {k: _jsonable(v) for k, v in asdict(obj).items()}
    if isinstance(obj, ArtifactRef):
        return {
            "id": obj.id,
            "sha256": obj.sha256,
            "size_bytes": obj.size_bytes,
            "name": obj.name,
            "is_dir": obj.is_dir,
        }
    return str(obj)


def _agent_entry(entry: Any) -> dict[str, str]:
    """The Agent connects by lease ID through Gate; SSH topology stays private."""
    return {"lease_id": str(entry.lease_id), "protocol": "gate"}


def _ok(result: Any) -> dict[str, Any]:
    return {"ok": True, "result": _jsonable(result)}


def _err(exc: BaseException, *, typ: str | None = None, code: str | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "type": typ or type(exc).__name__,
        "message": "compute backend operation failed; contact platform operator for diagnostics" if isinstance(exc, BackendError) else str(exc),
    }
    if code is not None:
        payload["code"] = code
    elif isinstance(exc, LeaseRejected):
        payload["code"] = exc.code
    if isinstance(exc, BackendObservationError):
        payload.update(message="lease status observation unavailable; retry the same lease",
                       code="observation_unavailable", retryable=True, lease_retained=True)
    return {"ok": False, "error": payload}


class AgentGateHandler:
    """Dispatch one JSON request against a ComputeClient (+ optional describe)."""

    def __init__(
        self,
        client: ComputeClient,
        *,
        artifacts_resolve: Callable[[ArtifactRef], Path] | None = None,
        describe_view: Callable[[], CompatibilityView | None] | None = None,
        default_image: str = "local:agent",
        gateway: PolicyGateway | None = None,
        eval_broker: Any | None = None,
        task_actions: Any | None = None,
        training_action: Any | None = None,
        inference_action: Any | None = None,
        layer_action: Any | None = None,
    ):
        self._client = client
        self._resolve = artifacts_resolve
        self._describe_view = describe_view
        self._default_image = default_image or "local:agent"
        self._gateway = gateway
        self._eval_broker = eval_broker
        self._task_actions = task_actions
        self._training_action = training_action
        self._inference_action = inference_action
        self._layer_action = layer_action
        #: Mixed mode (``multivac_rsi.loop_session``): the configured loop's hand-over
        #: to this Agent session. ``None`` for every run without one.
        self._loop_action = None
        #: The run's derived observation channels (``multivac_rsi.observation.derived``):
        #: ``observation.status`` and ``observation.patch``. ``None`` when the
        #: run's Agent observes no declared channel.
        self._observation_action = None
        self._verify_action = None
        self._memory_action = None
        self._device_action = None
        self._storage_guard = None
        self._as_host = False
        self._pending_job_policy: str = "async"
        self._max_inflight_jobs: int | None = None
        self._serial_poll_lock = threading.Lock()
        self._serial_poll_counts: dict[tuple[str, str], int] = {}

    def set_eval_broker(self, broker: Any | None) -> None:
        self._eval_broker = broker

    def set_task_actions(self, actions: Any | None) -> None:
        self._task_actions = actions

    def set_device_action(self, action: Any | None) -> None:
        self._device_action = action

    def set_training_action(self, action) -> None:
        self._training_action=action

    def set_inference_action(self,action):self._inference_action=action

    def set_storage_guard(self, guard) -> None:
        self._storage_guard = guard

    def set_layer_action(self, action) -> None:
        self._layer_action = action

    def set_loop_action(self, action) -> None:
        self._loop_action = action

    def set_observation_action(self, action) -> None:
        self._observation_action = action

    def set_verify_action(self, action) -> None:
        self._verify_action = action

    def set_memory_action(self, action) -> None:
        self._memory_action = action

    def set_pending_job_policy(self, policy: str) -> None:
        normalized = str(policy or "async").strip().lower() or "async"
        if normalized not in {"async", "wait"}:
            raise ValueError("pending_job_policy must be 'async' or 'wait'")
        self._pending_job_policy = normalized

    def set_max_inflight_jobs(self, limit: int | None) -> None:
        if limit is None or (isinstance(limit, str) and not limit.strip()):
            self._max_inflight_jobs = None
            return
        if isinstance(limit, bool):
            raise ValueError("max_inflight_jobs must be a positive integer or null")
        try:
            val = int(limit)
        except (TypeError, ValueError) as exc:
            raise ValueError("max_inflight_jobs must be a positive integer or null") from exc
        if val < 1:
            raise ValueError("max_inflight_jobs must be a positive integer or null")
        self._max_inflight_jobs = val

    def _active_inflight_count(self) -> int:
        active = int(self._agent_jobs().get("active") or 0)
        broker = self._eval_broker
        if broker is not None:
            try:
                marks = broker.idle_marks() if callable(getattr(broker, "idle_marks", None)) else None
                if isinstance(marks, Mapping):
                    evals = marks.get("evaluations") or ()
                    for item in evals:
                        if isinstance(item, Mapping):
                            st = str(item.get("status") or "").strip().lower()
                            if st in {"pending", "queued", "running", "starting"}:
                                active += 1
            except Exception:
                pass
        return active

    def _check_inflight_cap_before_submit(self, req: Mapping[str, Any]) -> None:
        if (self._max_inflight_jobs is None or self._as_host
                or req.get("requester") == RUNNER_REQUESTER):
            return
        active = self._active_inflight_count()
        if active >= self._max_inflight_jobs:
            raise LeaseRejected(
                f"bounded concurrency limit (max_inflight_jobs={self._max_inflight_jobs}) reached: "
                f"{active} job(s)/evaluation(s) are currently in flight; end your turn so the runner "
                "parks at zero token cost until a slot frees up",
                "policy",
            )

    def _annotate_inflight_cap_after_submit(self, kind: str, ident: str, result: Any,
                                            req: Mapping[str, Any]) -> Any:
        if (self._max_inflight_jobs is None or self._as_host
                or req.get("requester") == RUNNER_REQUESTER
                or not isinstance(result, Mapping)
                or not self._is_non_terminal_handle(kind, result)):
            return result
        active = max(1, self._active_inflight_count())
        if active < self._max_inflight_jobs:
            return result
        handle = f"{kind}:{ident}" if ident else kind
        return {
            **result,
            "max_inflight_jobs": self._max_inflight_jobs,
            "inflight_jobs": active,
            "next_step": (
                f"Bounded concurrency cap reached ({active}/{self._max_inflight_jobs} in flight, latest={handle}). "
                "End your turn now so the runner parks at zero token cost and wakes you as soon as any job completes."
            ),
        }

    _READONLY_PROBE_OPS = frozenset({"eval.attempt_status", "train.status", "infer.status", "lease.state"})

    @staticmethod
    def _clamp_serial_wait_timeout(value: Any, cap_s: float = 5.0) -> float:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            val = float(value)
            if math.isfinite(val) and val > 0:
                return min(val, cap_s)
        return cap_s

    def _is_agent_serial_wait(self, req: Mapping[str, Any]) -> bool:
        if self._pending_job_policy != "wait" or self._as_host or req.get("requester") == RUNNER_REQUESTER:
            return False
        if req.get(PROBE_FIELD) and req.get("op") in self._READONLY_PROBE_OPS:
            return False
        return True

    @staticmethod
    def _is_non_terminal_handle(kind: str, result: Any) -> bool:
        if not isinstance(result, Mapping):
            return False
        if kind == "eval":
            if result.get("submission_absent") is True or result.get("terminal") is True:
                return False
            st = str(result.get("status") or "").strip().lower()
            return bool(st) and st not in {"completed", "failed", "cancelled", "canceled", "error"}
        if kind in {"train", "infer"}:
            if result.get("abandoned") is True:
                return False
            st = str(result.get("state") or result.get("status") or "").strip().lower()
            return bool(st) and st not in {"completed", "failed", "cancelled", "canceled", "unresolved", "abandoned", "error"}
        if kind == "lease":
            st = str(result.get("state") or "").strip().lower()
            return st in {"requested", "queued", "provisioning"}
        return False

    def _serial_next_step(self, kind: str, ident: str, *, verb: str) -> str:
        handle = f"{kind}:{ident}"
        return (
            f"Strict serial wait mode (pending_job_policy=wait): {handle} is queued/running. "
            f"Do NOT {verb} in a shell loop inside this turn. Write .rsi/agent_next.json with "
            f'{{"wait_for": ["{handle}"], "prompt": "Inspect the completed job and continue."}} '
            "and END YOUR TURN NOW so the runner parks at zero token cost until it completes."
        )

    def _serial_annotate_submit(self, kind: str, ident: str, result: Any) -> Any:
        if not ident or not isinstance(result, Mapping):
            return result
        key = (kind, ident)
        if not self._is_non_terminal_handle(kind, result):
            with self._serial_poll_lock:
                self._serial_poll_counts.pop(key, None)
            return result
        with self._serial_poll_lock:
            self._serial_poll_counts[key] = 0
        return {
            **result,
            "pending_job_policy": "wait",
            "wait_for": [f"{kind}:{ident}"],
            "next_step": self._serial_next_step(kind, ident, verb="poll wait/status"),
        }

    def _serial_observe_or_refuse(self, kind: str, ident: str, result: Any) -> Any:
        if not ident or not isinstance(result, Mapping):
            return result
        key = (kind, ident)
        if not self._is_non_terminal_handle(kind, result):
            with self._serial_poll_lock:
                self._serial_poll_counts.pop(key, None)
            return result
        with self._serial_poll_lock:
            count = self._serial_poll_counts.get(key, 0) + 1
            self._serial_poll_counts[key] = count
        if count >= 2:
            handle = f"{kind}:{ident}"
            raise LeaseRejected(
                f"strict serial wait mode refused repeated in-turn polling for still-pending {handle}; "
                f'write .rsi/agent_next.json with {{"wait_for": ["{handle}"], '
                '"prompt": "Inspect the completed job and continue."} and end your turn immediately '
                "so the runner waits at zero token cost",
                "policy",
            )
        return {
            **result,
            "pending_job_policy": "wait",
            "wait_for": [f"{kind}:{ident}"],
            "next_step": self._serial_next_step(kind, ident, verb="call wait/status again"),
        }

    def _serial_poll_count(self, kind: str, ident: str) -> int:
        with self._serial_poll_lock:
            return self._serial_poll_counts.get((kind, ident), 0)

    def host_handle(self, req: Mapping[str, Any]) -> dict[str, Any]:
        """Host enters through this gate. Sealed roles such as HEVAL are allowed.

        Uses its own client so a long eval lease does not block agent calls.
        Agent connections keep using ``handle`` and cannot request those roles.
        """
        if self._gateway is None:
            raise RuntimeError("host gate call requires the policy gateway")
        host = AgentGateHandler(
            ComputeClient(self._gateway, Requester.HOST),
            artifacts_resolve=self._resolve,
            describe_view=self._describe_view,
            default_image=self._default_image,
            gateway=self._gateway,
            eval_broker=self._eval_broker,
            task_actions=self._task_actions,
            training_action=self._training_action,
            inference_action=self._inference_action,
            layer_action=self._layer_action,
        )
        host._as_host = True
        return host._dispatch(req)

    def handle(self, req: Mapping[str, Any]) -> dict[str, Any]:
        return self._dispatch(req)

    def layer_ack(self, req: Mapping[str, Any]) -> dict[str, Any]:
        """Mark the layer messages the Agent printed delivered (``layer.ack``)."""
        if req.get("requester") == RUNNER_REQUESTER:
            return _err(PermissionError("layer.ack is the Agent's"), typ="PermissionError")
        ids = req.get("ids")
        if not isinstance(ids, list) or not all(isinstance(key, (str, int)) and not isinstance(key, bool)
                                                for key in ids):
            return _err(ValueError("layer.ack takes ids: a list of message ids"), typ="ValueError")
        ack = getattr(self._layer_action, "ack_messages", None)
        if not callable(ack):
            return _ok({"delivered": []})
        try:
            return _ok({"delivered": ack([str(key) for key in ids])})
        except Exception as error:  # noqa: BLE001 - an ack that fails leaves them pending
            return _err(error)

    def _dispatch(self, req: Mapping[str, Any]) -> dict[str, Any]:
        op = str(req.get("op") or "").strip()
        if not op:
            return _err(ValueError("missing op"), typ="ValueError")
        if self._layer_action is not None and not self._as_host:
            from multivac_rsi.layer_link import LayerError
            try:
                self._layer_action.check_round_start(op)
            except LayerError as error:
                return _err(error, typ="LayerError", code=error.code)
        if self._loop_action is not None and not self._as_host:
            from multivac_rsi.loop_session import LoopSessionError
            try:
                self._loop_action.check(op, req)
            except LoopSessionError as error:
                return _err(error, typ="LoopSessionError", code=error.code)
            if op.startswith("loop."):
                try:
                    return _ok(self._loop_action.call(op.split(".", 1)[1],
                                                      {key: value for key, value in req.items() if key != "op"}))
                except LoopSessionError as error:
                    return _err(error, typ="LoopSessionError", code=error.code)
        if self._loop_action is None and op.startswith("loop.") and op.split(".", 1)[1] in gate_ops.LOOP:
            # A run with no configured loop: the operation exists, there is just nothing here to answer it.
            return _err(ValueError("this run has no configured loop"), typ="LoopSessionError", code="not_configured")
        if op in gate_ops.EVAL:
            # A base run in a stack observes its Agent here, not only at turn
            # ends: one DSH turn can hold a whole session (multivac_rsi.idle_boundary).
            # Never the runner's reads (stamped by the worker relay, Q8 A): they
            # are not the Agent's, so no hold, no observation, no message. The
            # probe flag is honoured on a host-local unix Gate alone, where no
            # relay stamps; the relay strips it.
            idle = (self._layer_action if self._layer_action is not None and not self._as_host
                    and req.get("requester") != RUNNER_REQUESTER
                    and not (op in {"eval.status", "eval.attempt_status"} and req.get(PROBE_FIELD))
                    and callable(getattr(self._layer_action, "after_eval", None)) else None)
            try:
                if idle is not None:
                    idle.before_eval(op, req)
                reply = self._op_eval(op, req)
                return idle.after_eval(op, reply) if idle is not None else reply
            except LeaseRejected as e:
                return _err(e, typ="LeaseRejected", code=e.code)
            except PermissionError as e:
                return _err(e, typ="LeaseRejected", code="policy")
            except Exception as e:  # noqa: BLE001
                return _err(e)
        if gate_ops.is_sealed(op):
            return _err(
                LeaseRejected(
                    f"agent gate refuses sealed eval op {op!r}; Host-only (multivac_rsi.heval)",
                    "policy",
                ),
                typ="LeaseRejected",
                code="policy",
            )
        try:
            if op.startswith(('train.','infer.')):
                from multivac_rsi.task_actions import TaskActionError
                if self._as_host:raise PermissionError('research operation requires an Agent request')
                kind, action_op = op.split('.', 1)
                selected=self._training_action if kind=='train' else self._inference_action
                if selected is None:raise TaskActionError('research operation is not configured')
                if self._storage_guard is not None and action_op=='submit':self._storage_guard.check(op)
                serial_wait = self._is_agent_serial_wait(req)
                if action_op == 'submit':
                    self._check_inflight_cap_before_submit(req)
                if serial_wait and action_op == 'submit':
                    activity_fn = getattr(selected, 'activity', None)
                    if callable(activity_fn):
                        counts = activity_fn() or {}
                        if int(counts.get('active') or 0) > 0:
                            raise LeaseRejected(
                                f"strict serial wait mode allows one active {kind} job at a time; "
                                "wait for the active job to finish by ending your turn with .rsi/agent_next.json "
                                "so the runner parks at zero token cost",
                                "policy",
                            )
                clean_payload = {
                    key: value for key, value in req.items()
                    if key not in {'op', 'requester', PROBE_FIELD}
                }
                if serial_wait and action_op == 'wait':
                    jid = str(clean_payload.get('job_id') or '')
                    if jid and self._serial_poll_count(kind, jid) >= 1:
                        # Already warned once for this handle: switch to status so it runs inside the sanitized try/except without sleeping.
                        action_op = 'status'
                        clean_payload = {'job_id': jid}
                    else:
                        clean_payload['timeout_s'] = self._clamp_serial_wait_timeout(clean_payload.get('timeout_s'))
                try:
                    res = selected.call(action_op, clean_payload)
                except (TaskActionError,LeaseRejected):raise  # written for the Agent, e.g. evaluation policy
                except Exception as error:
                    _LOG.error('research operation %s failed',op,exc_info=error)
                    raise TaskActionError('research operation failed; private diagnostics retained') from error
                if serial_wait and isinstance(res, Mapping):
                    jid = str(res.get('job_id') or clean_payload.get('job_id') or '')
                    if action_op == 'submit':
                        res = self._serial_annotate_submit(kind, jid, res)
                    elif action_op in {'status', 'wait'}:
                        res = self._serial_observe_or_refuse(kind, jid, res)
                elif action_op == 'submit' and isinstance(res, Mapping):
                    jid = str(res.get('job_id') or clean_payload.get('job_id') or '')
                    res = self._annotate_inflight_cap_after_submit(kind, jid, res, req)
                return _ok(res)
            if op.startswith("layer."):
                from multivac_rsi.child_runs import ChildRunError
                if self._as_host:
                    raise PermissionError("layer operations require an Agent request")
                if self._layer_action is None:
                    raise ChildRunError("this run is not a layer of a stack", "not_configured")
                try:
                    return _ok(self._layer_action.call(op.split(".", 1)[1],
                                                       {key: value for key, value in req.items() if key != "op"}))
                except ChildRunError as error:
                    return _err(error, typ="LayerError", code=error.code)
                except Exception as error:
                    _LOG.error("layer operation %s failed", op, exc_info=error)
                    raise ChildRunError("layer operation failed; diagnostics retained by Host") from error
            if op.startswith("verify."):
                if self._as_host:
                    raise PermissionError("verify operations require an Agent request")
                if self._verify_action is None:
                    return _err(ValueError("verify service is not configured on this gate"),
                                typ="VerifyError", code="not_configured")
                try:
                    return _ok(self._verify_action.call(op.split(".", 1)[1],
                                                        {k: v for k, v in req.items() if k != "op"}))
                except (ValueError, KeyError, FileNotFoundError) as error:
                    return _err(error, typ=type(error).__name__, code="invalid")
            if op.startswith("mem."):
                from multivac_rsi.memory_store import MemoryError as _MemError
                if self._memory_action is None:
                    return _err(_MemError("memory store is not configured on this gate", "not_configured"),
                                typ="MemoryError", code="not_configured")
                try:
                    return _ok(self._memory_action.call(op.split(".", 1)[1],
                                                        {k: v for k, v in req.items() if k != "op"}))
                except _MemError as error:
                    return _err(error, typ="MemoryError", code=error.code)
            if op.startswith("observation."):
                from multivac_rsi.observation.errors import ObservationError
                if self._as_host:
                    raise PermissionError("observation operations require an Agent request")
                if self._observation_action is None:
                    return _err(ObservationError("this run's Agent has no observation plan to derive channels from"),
                                typ="ObservationError", code="not_configured")
                try:
                    return _ok(self._observation_action.call(op.split(".", 1)[1],
                                                             {key: value for key, value in req.items() if key != "op"}))
                except ObservationError as error:
                    return _err(error, typ="ObservationError", code=getattr(error, "code", "invalid"))
            if op.startswith("device."):
                from multivac_rsi.logical_devices.contracts import DeviceAccessError, DeviceError
                if self._as_host:
                    raise PermissionError("logical device operations require an Agent request")
                if self._device_action is None:
                    err = DeviceAccessError("device or capability is not available", code="not_available")
                    return _err(err, typ="DeviceAccessError", code=err.code)
                try:
                    return _ok(self._device_action.call(
                        op.split(".", 1)[1],
                        {k: v for k, v in req.items() if k != "op"},
                    ))
                except DeviceError as error:
                    return _err(error, typ=type(error).__name__, code=error.code)
                except Exception as error:
                    _LOG.error("logical device operation %s failed", op, exc_info=error)
                    err = DeviceError("device operation failed; private diagnostics retained", code="internal_error")
                    return _err(err, typ="DeviceError", code=err.code)
            if op.startswith("action."):
                from multivac_rsi.task_actions import TaskActionError
                if self._task_actions is None:
                    raise TaskActionError("task actions are not configured")
                if self._as_host:
                    raise PermissionError("research task actions require an Agent request")
                if op == "action.list":
                    return _ok(self._task_actions.describe())
                operation = op.split(".", 1)[1]
                name = req.get("action")
                payload = req.get("payload", {})
                if not isinstance(name, str) or not isinstance(payload, Mapping):
                    raise ValueError("task action name and payload are required")
                try:
                    return _ok(self._task_actions.call(name, operation, payload))
                except (TaskActionError, LeaseRejected):
                    raise
                except Exception as error:
                    _LOG.error("task action %s.%s failed", name, operation, exc_info=error)
                    raise TaskActionError("task action operation failed; private diagnostics retained") from error
            if op == "ping":
                return _ok({"pong": True})
            if op == "describe":
                return self._op_describe()
            if op == "lease.request":
                return self._op_request(req)
            if op == "lease.wait":
                return self._op_wait(req)
            if op == "lease.state":
                return self._op_state(req)
            if op == "lease.exec":
                return self._op_exec(req)
            if op == "lease.put":
                return self._op_put(req)
            if op == "lease.get":
                return self._op_get(req)
            if op == "lease.logs":
                return self._op_logs(req)
            if op == "lease.release":
                return self._op_release(req)
            if op == "lease.entry":
                return self._op_entry(req)
            if op == "lease.connect":
                return self._op_connect(req)
            if op == "lease.ssh_grant":
                return self._op_ssh_grant(req)
            if op == "lease.ssh_revoke":
                self._client.ssh_revoke(self._lease_id(req), str(req.get("grant_id") or ""))
                return _ok({"id": str(self._lease_id(req)), "revoked": True})
            if op == "lease.handover_stop":
                return self._op_handover_stop(req)
            if op == "generation.status":
                return self._op_generation_status()
            return _err(ValueError(f"unknown op: {op}"), typ="ValueError")
        except LeaseRejected as e:
            return _err(e, typ="LeaseRejected", code=e.code)
        except BackendError as e:
            return _err(e, typ="BackendError")
        except KeyError as e:
            return _err(e, typ="KeyError")
        except FileNotFoundError as e:
            return _err(e, typ="FileNotFoundError")
        except ValueError as e:
            return _err(e, typ="ValueError")
        except Exception as e:  # noqa: BLE001 — surface honest error to CLI
            return _err(e)

    def _lease_id(self, req: Mapping[str, Any]) -> LeaseId:
        lid = req.get("id")
        if not lid:
            raise ValueError("missing lease id")
        return LeaseId(str(lid))

    def _op_eval(self, op: str, req: Mapping[str, Any]) -> dict[str, Any]:
        broker = self._eval_broker
        if broker is None:
            raise LeaseRejected("eval session not bound on this gate", "policy")
        if op == "eval.task_view":
            return _ok(broker.task_view(req))
        if op == "eval.status":
            status = broker.iteration_status()
            if isinstance(status, dict):
                status = {**status, "agent_jobs": self._agent_jobs()}
                if (
                    self._layer_action is not None
                    and not self._as_host
                    and "layer_above" not in status
                    and callable(getattr(self._layer_action, "review_status", None))
                ):
                    try:
                        review = self._layer_action.review_status()
                    except Exception:  # noqa: BLE001
                        review = None
                    if review is not None:
                        status = {**status, "layer_above": review}
            return _ok(self._with_handoff_reconciliation(status, None))
        if op == "eval.attempt_status":
            identifier = req.get("attempt_id")
            reconciled = self._reconcile_handoff(identifier)
            if reconciled.get(identifier) == "absent":
                # The Broker holds nothing under this identity, so there is no
                # attempt to report on -- and saying so is what lets the Agent
                # submit it again instead of asking a Broker that never saw it.
                return _ok({"attempt_id": identifier, "submission_absent": True,
                            "handoff_reconciled": reconciled,
                            "next_step": "this identity holds no submission in the Broker; "
                                         "submit the same candidate under it once more"})
            answer = self._with_handoff_reconciliation(broker.attempt_status(req), identifier,
                                                       reconciled=reconciled)
            if reconciled.get(identifier) == "conflict" and isinstance(answer, dict):
                # The Broker holds a submission under this identity that is not
                # the one the handoff recorded. In v02lora-chain-20261117b the
                # Agent had submitted the same attempt id directly, beside its
                # own training handoff, and then had no operation that said so.
                answer = {**answer, "next_step": "this attempt identity holds a submission that is "
                                                 "not the one your training handoff recorded; "
                                                 "evaluate the candidate under a new attempt_id"}
            elif self._is_agent_serial_wait(req) and isinstance(identifier, str) and identifier:
                answer = self._serial_observe_or_refuse("eval", identifier, answer)
            return _ok(answer)
        if op == "eval.wait":
            aid = req.get("attempt_id")
            if self._is_agent_serial_wait(req) and isinstance(aid, str) and aid:
                if self._serial_poll_count("eval", aid) >= 1:
                    st_ans = broker.attempt_status(req)
                    return _ok(self._serial_observe_or_refuse("eval", aid, st_ans))
                capped_req = dict(req)
                capped_req["timeout_s"] = self._clamp_serial_wait_timeout(capped_req.get("timeout_s"))
                ans = broker.wait_attempt(capped_req)
                return _ok(self._serial_observe_or_refuse("eval", aid, ans))
            return _ok(broker.wait_attempt(req))
        if op == "eval.cancel":
            return _ok(broker.cancel_attempt(req))
        if op == "eval.submit_attempt":
            # An attempt id a training handoff has claimed belongs to that
            # handoff. In v02lora-chain-20261117b the Agent submitted the same
            # id straight to the Broker; the Broker then held a submission the
            # handoff had not recorded and every later operation conflicted.
            holds = getattr(self._training_action, "handoff_holds", None)
            identifier = req.get("attempt_id")
            if not self._as_host and holds is not None and identifier is not None and holds(str(identifier)):
                raise LeaseRejected(
                    "attempt_id " + str(identifier) + " belongs to a training evaluation handoff; "
                    "observe it with eval.attempt_status, or submit a candidate under a new attempt_id", "policy")
            self._check_inflight_cap_before_submit(req)
            submitted = broker.submit_attempt(req, requester=Requester.HOST if self._as_host else Requester.AGENT)
            if self._is_agent_serial_wait(req) and isinstance(submitted, Mapping):
                aid = str(submitted.get("attempt_id") or "")
                submitted = self._serial_annotate_submit("eval", aid, submitted)
            elif isinstance(submitted, Mapping):
                aid = str(submitted.get("attempt_id") or "")
                submitted = self._annotate_inflight_cap_after_submit("eval", aid, submitted, req)
            return _ok(submitted)
        if op == "eval.submit_reference":
            return _ok(broker.submit_reference(req, requester=Requester.HOST if self._as_host else Requester.AGENT))
        if op == "eval.last_result":
            return _ok(broker.last_result(req))
        if op == "eval.request_final":
            return _ok(broker.request_final(req))
        if op == "eval.candidates":
            return _ok(broker.list_candidates(req))
        if op == "eval.checkout":
            return _ok(broker.checkout_candidate(req))
        if op == "eval.replicate":
            return _ok(broker.replicate_attempt(req, requester=Requester.HOST if self._as_host else Requester.AGENT))
        raise ValueError(f"unknown eval op: {op}")

    def _agent_jobs(self) -> dict[str, int]:
        """The Agent's own training and inference jobs: how many are going, how many ended.

        Part of ``eval.status`` because that is the reply the runner already
        reads after every turn; an Agent polling its own training job is waiting
        on something, and the runner's empty-turn wait must wake when it ends
        (``multivac_rsi.runner.own_loop.EmptyTurnBackoff``).
        """
        active = finished = 0
        for action in (self._training_action, self._inference_action):
            activity = getattr(action, "activity", None)
            if not callable(activity):
                continue
            try:
                counts = activity()
            except Exception as error:  # noqa: BLE001 - a status read must still answer
                _LOG.error("agent job activity could not be read", exc_info=error)
                continue
            active += int(counts.get("active") or 0)
            finished += int(counts.get("finished") or 0)
        return {"active": active, "finished": finished}

    def _reconcile_handoff(self, attempt_id: str | None) -> dict[str, Any]:
        """What this observation resolved in the artifact handoff registry.

        An acknowledgment whose dispatch raised is latched unresolved, and only
        an observation against the Broker can say whether that dispatch landed.
        Without this, an Agent that was told to observe had no operation that
        resolved the latch, and its attempt identity stayed refused for the
        rest of the generation.
        """
        action = self._training_action
        observe = getattr(action, "observe_handoff", None)
        if observe is None:
            return {}
        return observe(attempt_id) or {}

    def _with_handoff_reconciliation(self, response: Any, attempt_id: str | None,
                                     reconciled: dict[str, Any] | None = None) -> Any:
        if reconciled is None:
            reconciled = self._reconcile_handoff(attempt_id)
        if reconciled and isinstance(response, dict):
            return {**response, "handoff_reconciled": reconciled}
        return response

    def _op_describe(self) -> dict[str, Any]:
        if self._describe_view is None:
            return _ok(None)
        view = self._describe_view()
        if view is None:
            return _ok(None)
        public=_compat_view_dict(view)
        if self._gateway is not None:public['request_routes']=self._gateway.agent_request_routes()
        return _ok(public)

    def _op_request(self, req: Mapping[str, Any]) -> dict[str, Any]:
        allowed = {
            "op", "role", "image", "timeout_s", "gpu", "gpu_mem_gb",
            "cpu", "mem_gb", "disk_gb", "exclusive", "label",
        }
        unknown = set(req) - allowed
        if unknown:
            aliases = {"mem": "mem_gb", "disk": "disk_gb", "timeout": "timeout_s", "gpu_mem": "gpu_mem_gb"}
            hints = [f"{name} uses protocol field {aliases[name]}" for name in sorted(unknown) if name in aliases]
            message = "unknown lease request fields: " + ", ".join(sorted(unknown))
            if hints:
                message += "; " + "; ".join(hints)
            raise ValueError(message)
        role_raw = req.get("role", "env")
        role = Role(str(role_raw))
        if not self._as_host and role in (Role.DEPLOY, Role.HEVAL, Role.JUDGE):
            raise LeaseRejected(f"agent may not request role {role.value}", "policy")
        # No heval.* / score / gold ops on the agent gate — sealed Host surface.
        # (Scorer lives in multivac_rsi.heval; AgentGate never dispatches it.)
        role_images = self._gateway.role_images if self._gateway else {}
        image = str(req.get("image") or role_images.get(role.value) or self._default_image)
        if not self._as_host and role.value in role_images:
            from multivac_rsi.compute.role_images import matches_configured_image
            if not matches_configured_image(image, role_images[role.value]):
                raise LeaseRejected(f"lease image must match configured {role.value} image", "policy")
        # Image transport/registry requirements belong to the selected backend.
        # No shared gate branch assumes any specific nonlocal scheduler backend.
        timeout_s = int(req.get("timeout_s", 300))
        spec = LeaseSpec(
            role=role,
            image=image,
            timeout_s=timeout_s,
            gpu=int(req.get("gpu", 0)),
            gpu_mem_gb=req.get("gpu_mem_gb"),
            cpu=float(req.get("cpu", 2.0)),
            mem_gb=int(req.get("mem_gb", 8)),
            disk_gb=int(req.get("disk_gb", 20)),
            exclusive=bool(req.get("exclusive", True)),
            label=str(req.get("label", "")),
        )
        lid = self._client.request(spec)
        return _ok({
            "id": str(lid),
            "resources": {
                "role": spec.role.value, "image": spec.image,
                "gpu": spec.gpu, "gpu_mem_gb": spec.gpu_mem_gb, "cpu": spec.cpu,
                "mem_gb": spec.mem_gb, "disk_gb": spec.disk_gb,
                "exclusive": spec.exclusive, "timeout_s": spec.timeout_s,
            },
        })

    def _op_handover_stop(self, req: Mapping[str, Any]) -> dict[str, Any]:
        """Model may initiate only as next_generation; never as platform.

        Gate requires explicit ``initiator`` and it must equal ``next_generation``.
        Claiming ``platform`` (or omitting initiator) is rejected here so the
        gateway HOST default cannot launder a model call into a platform stop.
        Host.handover_stop keeps default initiator=platform outside this gate.
        """
        if self._gateway is None:
            raise RuntimeError("handover_stop requires gateway")
        lid = self._lease_id(req)
        next_gen = str(req.get("next_generation") or "").strip()
        if not next_gen:
            raise ValueError("missing next_generation")
        initiator = str(req.get("initiator") or "").strip()
        if not initiator:
            raise ValueError(
                "handover_stop via agent gate requires initiator "
                "(must equal next_generation; platform not allowed from gate)"
            )
        if initiator != next_gen:
            raise LeaseRejected(
                f"agent gate handover_stop initiator must equal next_generation "
                f"{next_gen!r} (got {initiator!r}; platform not allowed from gate)",
                "policy",
            )
        receipt = self._gateway.handover_stop(
            lid,
            next_generation=next_gen,
            initiator=initiator,
            requester=Requester.AGENT,
        )
        return _ok(_receipt_dict(receipt))

    def _op_generation_status(self) -> dict[str, Any]:
        """Read-only generation snapshot (platform served / harness attachment)."""
        if self._gateway is None:
            return _ok({"generations": [], "harness_generation": None})
        return _ok(self._gateway.generations.snapshot())

    def _op_wait(self, req: Mapping[str, Any]) -> dict[str, Any]:
        lid = self._lease_id(req)
        until = str(req.get("until") or "READY")
        timeout_s = float(req.get("timeout_s", 7200))
        st = self._client.wait(lid, until=until, timeout_s=timeout_s)
        out: dict[str, Any] = {"id": str(lid), "state": st.value}
        if st.value in ("READY", "RUNNING"):
            try:
                entry = self._client.machine_entry(lid)
                out["entry"] = entry.to_dict() if self._as_host else _agent_entry(entry)
            except Exception as e:  # noqa: BLE001 — entry is best-effort on wait
                out["entry_error"] = "worker connection entry is not available yet"
        return _ok(out)

    def _op_state(self, req: Mapping[str, Any]) -> dict[str, Any]:
        lid = self._lease_id(req)
        st = self._client.state(lid)
        return _ok({"id": str(lid), "state": st.value})

    def _op_exec(self, req: Mapping[str, Any]) -> dict[str, Any]:
        lid = self._lease_id(req)
        argv = req.get("argv")
        if not isinstance(argv, list) or not argv:
            raise ValueError("lease.exec requires non-empty argv list")
        timeout_s = int(req.get("timeout_s", 60))
        env = req.get("env")
        if env is not None and not isinstance(env, Mapping):
            raise ValueError("env must be a mapping if provided")
        res = self._client.exec(lid, [str(a) for a in argv], timeout_s, env)
        return _ok(_exec_result_dict(res))

    def _op_put(self, req: Mapping[str, Any]) -> dict[str, Any]:
        lid = self._lease_id(req)
        src = req.get("src")
        dst = req.get("dst")
        if not src or not dst:
            raise ValueError("lease.put requires src and dst")
        self._client.put(lid, str(src), str(dst))
        return _ok({"id": str(lid), "src": str(src), "dst": str(dst)})

    def _op_get(self, req: Mapping[str, Any]) -> dict[str, Any]:
        lid = self._lease_id(req)
        src = req.get("src")
        if not src:
            raise ValueError("lease.get requires src")
        ref = self._client.get(lid, str(src))
        out = req.get("out")
        out_path = None
        if out:
            if self._resolve is None:
                raise RuntimeError("artifact resolve not configured; cannot write --out")
            host_src = self._resolve(ref)
            # Agent must not materialize artifacts to arbitrary Host paths.
            out_path = self._client.sandbox_host_path(str(out), op="get-out")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if host_src.is_dir():
                if out_path.exists():
                    shutil.rmtree(out_path)
                shutil.copytree(host_src, out_path)
            else:
                shutil.copy2(host_src, out_path)
            out_path = str(out_path)
        return _ok({"id": str(lid), "ref": _jsonable(ref), "out": out_path})

    def _op_logs(self, req: Mapping[str, Any]) -> dict[str, Any]:
        lid = self._lease_id(req)
        since = req.get("since")
        lines = list(self._client.logs(lid, None if since is None else float(since)))
        return _ok({"id": str(lid), "lines": lines})

    def _op_release(self, req: Mapping[str, Any]) -> dict[str, Any]:
        lid = self._lease_id(req)
        receipt = self._client.release(lid)
        return _ok(_receipt_dict(receipt))

    def _op_entry(self, req: Mapping[str, Any]) -> dict[str, Any]:
        lid = self._lease_id(req)
        entry = self._client.machine_entry(lid)
        return _ok({"id": str(lid), "entry": entry.to_dict() if self._as_host else _agent_entry(entry)})

    def _op_ssh_grant(self, req: Mapping[str, Any]) -> dict[str, Any]:
        lid = self._lease_id(req)
        key = req.get("public_key")
        if not isinstance(key, str):
            raise ValueError("lease.ssh_grant requires public_key (the private key never leaves the agent)")
        grant = self._client.ssh_grant(lid, key)
        return _ok({"id": str(lid), **grant})

    def _op_connect(self, req: Mapping[str, Any]) -> dict[str, Any]:
        """One-shot connect (argv required). Interactive uses duplex shell mode."""
        lid = self._lease_id(req)
        argv = req.get("argv")
        if not isinstance(argv, list) or not argv:
            raise ValueError(
                "lease.connect (one-shot) requires non-empty argv; "
                "for interactive use mode=shell / multivac-rsi connect <id>"
            )
        timeout_s = int(req.get("timeout_s", 60))
        res = self._client.connect_exec(lid, [str(a) for a in argv], timeout_s)
        out = _exec_result_dict(res)
        out["id"] = str(lid)
        entry = self._client.machine_entry(lid)
        out["entry"] = entry.to_dict() if self._as_host else _agent_entry(entry)
        return _ok(out)



def _exec_result_dict(res: ExecResult) -> dict[str, Any]:
    return {
        "exit_code": res.exit_code,
        "stdout": res.stdout,
        "stderr": res.stderr,
        "duration_s": res.duration_s,
        "timed_out": res.timed_out,
        "ok": res.ok,
    }


def _receipt_dict(r: LeaseReceipt) -> dict[str, Any]:
    return {
        "lease": str(r.lease),
        "role": r.role.value,
        "final_state": r.final_state.value,
        "queued_s": r.queued_s,
        "provisioning_s": r.provisioning_s,
        "held_s": r.held_s,
        "gpu_count": r.gpu_count,
        "usage": _jsonable(r.usage if isinstance(r.usage, Usage) else r.usage),
        "infra_failure": r.infra_failure,
    }


def _compat_view_dict(view: CompatibilityView) -> dict[str, Any]:
    caps = view.backend
    caps_d: dict[str, Any]
    if isinstance(caps, Capabilities):
        caps_d = {
            "name": "platform-compute",
            "max_gpu_per_lease": caps.max_gpu_per_lease,
            "gpu_types": sorted(caps.gpu_types),
            "network_modes": sorted(m.value for m in caps.network_modes),
            "read_only_mounts": caps.read_only_mounts,
            "read_write_mounts": caps.read_write_mounts,
            "env_injection": caps.env_injection,
            "sessions": caps.sessions,
            "exclusive": caps.exclusive,
            "measures_gpu_time": caps.measures_gpu_time,
            "measures_gpu_idle": caps.measures_gpu_idle,
            "may_queue": caps.may_queue,
            "may_preempt": caps.may_preempt,
            "supports_pools": caps.supports_pools,
        }
    else:
        caps_d = _jsonable(caps)
    return {
        "backend": caps_d,
        "targets": [_jsonable(t) for t in view.targets],
        "features": sorted(view.features),
        "resources": {str(k): _jsonable(v) for k, v in dict(view.resources).items()},
    }


#: Beside the gate's audit file: its own failed writes and the trajectory
#: journal's (:mod:`multivac_rsi.evidence_failures`), which used to be dropped.
GATE_FAILURES = "gate_evidence_failures.json"


class AgentGateServer:
    """Background thread accepting Unix-domain connections for the agent gate."""

    def __init__(
        self,
        gateway: PolicyGateway,
        sock_path: str | Path,
        *,
        requester: Requester = Requester.AGENT,
        describe_view: Callable[[], CompatibilityView | None] | None = None,
        default_image: str = "local:agent",
        audit_path: str | Path | None = None,
    ):
        self.gateway = gateway
        self.sock_path = Path(sock_path)
        self._client = ComputeClient(gateway, requester)
        self._handler = AgentGateHandler(
            self._client,
            artifacts_resolve=gateway.artifacts.resolve,
            describe_view=describe_view,
            default_image=default_image,
            gateway=gateway,
        )
        self._eval_broker = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._listen: socket.socket | None = None
        self._tcp_listen: socket.socket | None = None
        self._tcp_thread: threading.Thread | None = None
        self._tcp_token = ""
        self._tcp_address: tuple[str, int] | None = None
        self._audit_path = Path(audit_path) if audit_path else None
        self._audit_lock = threading.Lock()
        # What the Agent's side is doing on this gate, for the runner's turn
        # watch (``gate.activity``): calls open now, and when the last ended.
        self._activity_lock = threading.Lock()
        self._calls_open = 0
        self._last_call_at: float | None = None
        self._trajectory = None
        #: The session's deadline (epoch seconds) as the Host gave it to the
        #: runner, stored and never recomputed; None until a session starts.
        self._session_deadline_at: float | None = None
        #: Set when the Host ends the session (:meth:`end_session`); from then
        #: the Agent's calls are ``session_over`` even before the deadline.
        self._session_ended = False

    def end_session(self) -> None:
        """The Agent session has ended, at its deadline or before it: refuse the Agent from now.

        A session can end early (an early finish, a runner that died). The
        clock alone left ``eval.submit_attempt`` open until the deadline, and
        once an evaluation's leases stay open after the session (so that one in
        flight is measured), a submission made then would start an evaluation
        the drain waits for. The Host calls this before it closes research
        compute; the runner's own reads stay exempt as before.
        """
        self._session_ended = True

    def set_session_deadline(self, deadline_at: float | None) -> None:
        """Past this, the Agent's ``eval.*`` and ``layer.*`` calls are answered ``session_over``.

        The value is the runner's own ``RSI_SESSION_DEADLINE_AT``, so one clock
        ends both. A tool still running after the turn's processes were stopped
        -- a setsid'd one the stop could not reach -- gets nothing more from
        the Gate. The runner's own calls are exempt: it reads its progress
        once past the deadline to write its report.
        """
        self._session_deadline_at = None if deadline_at is None else float(deadline_at)
        # A new session on this Gate starts open; end_session closed the last one.
        self._session_ended = False
        if deadline_at is not None:
            # Recorded where it is set, so "deadline to session end" is measured
            # from this value, not from a start time plus the configured limit.
            from datetime import datetime, timezone
            at = float(deadline_at)
            self._journal_event("agent_session_deadline", deadline_at=at,
                                deadline_at_utc=datetime.fromtimestamp(at, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"))

    def _session_over(self, op: str) -> bool:
        at = self._session_deadline_at
        over = self._session_ended or (at is not None and time.time() >= at)
        return over and (op.startswith("eval.") or op.startswith("layer.")) and op != LAYER_ACK_OP

    def set_eval_broker(self, broker: Any | None) -> None:
        self._eval_broker = broker
        self._handler.set_eval_broker(broker)

    def set_task_actions(self, actions: Any | None) -> None:
        self._handler.set_task_actions(actions)

    def set_training_action(self, action) -> None:
        self._handler.set_training_action(action)

    def set_inference_action(self,action):self._handler.set_inference_action(action)

    def set_storage_guard(self, guard) -> None:
        self._handler.set_storage_guard(guard)

    def set_layer_action(self, action) -> None:
        self._handler.set_layer_action(action)

    def set_loop_action(self, action) -> None:
        self._handler.set_loop_action(action)

    def set_observation_action(self, action) -> None:
        self._handler.set_observation_action(action)

    def set_pending_job_policy(self, policy: str) -> None:
        self._handler.set_pending_job_policy(policy)

    def set_max_inflight_jobs(self, limit: int | None) -> None:
        self._handler.set_max_inflight_jobs(limit)

    def set_verify_action(self, action) -> None:
        self._handler.set_verify_action(action)

    def set_device_action(self, action) -> None:
        self._handler.set_device_action(action)

    def set_memory_action(self, action) -> None:
        self._handler.set_memory_action(action)

    def set_trajectory(self, journal: Any | None) -> None:
        """Attach the Host Monitor journal. Gate audit JSONL stays argv-free."""
        self._trajectory = journal

    def host_handle(self, req: Mapping[str, Any]) -> dict[str, Any]:
        """Host starts leases, including HEVAL, through this gate."""
        return self._handler.host_handle(req)

    def _journal_event(self, event: str, **fields: Any) -> None:
        journal = self._trajectory
        if journal is None:
            return
        from multivac_rsi.evidence_failures import note
        record = self._audit_path.with_name(GATE_FAILURES) if self._audit_path is not None else None
        try:
            journal.append(event, **fields)
        except OSError as error:  # best-effort: counted and said, never failing the call
            note(record, "trajectory_journal", "failed", error, count=False)
            return
        note(record, "trajectory_journal", "written", count=False)

    @property
    def path(self) -> Path:
        return self.sock_path

    @property
    def audit_path(self) -> Path | None:
        return self._audit_path

    def _audit(self, req: Mapping[str, Any], resp: Mapping[str, Any] | None) -> None:
        """Append one redacted JSONL audit line (no secrets / argv bodies).

        The Monitor trajectory receives the same op plus a short argv head.
        stdout, stderr, and env stay out of both files.
        """
        op = str(req.get("op") or "")
        if not op or op == "ping":
            return
        row = {
            "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "op": op,
            # The network gate is the Agent-owned action boundary. Persist the
            # requester class so closing audits can distinguish model-issued
            # typed operations from Host-side evaluator activity without
            # recording secrets or request payloads.
            "requester": RUNNER_REQUESTER if req.get("requester") == RUNNER_REQUESTER else "agent",
            "ok": bool(resp.get("ok")) if isinstance(resp, Mapping) else None,
            "id": str(req["id"]) if req.get("id") else None,
            "role": str(req["role"]) if req.get("role") else None,
            "image": str(req["image"]) if req.get("image") else None,
            "has_argv": bool(isinstance(req.get("argv"), list) and req.get("argv")),
            "mode": str(req["mode"]) if req.get("mode") else None,
            "error_type": None,
        }
        kind = req.get("kind")
        if req.get("reference_id"):
            row["reference_id"] = str(req["reference_id"])[:128]
        if kind:
            row["kind"] = str(kind)[:32]
        path = req.get("path")
        if path:
            row["path"] = str(path)[:200]
        answer: dict[str, Any] = {"ok": row["ok"]}
        if isinstance(resp, Mapping) and not resp.get("ok"):
            err = resp.get("error") or {}
            if isinstance(err, Mapping):
                row["error_type"] = err.get("type")
                msg = err.get("message")
                if msg:
                    row["error"] = str(msg)[:240]
                answer.update(error=str(msg or ""), code=err.get("code"))
        if isinstance(resp, Mapping) and isinstance(resp.get("result"), Mapping):
            for key in ("status", "observation_timed_out", "timed_out"):
                if key in resp["result"]:
                    answer[key] = resp["result"][key]
        # What came of the call, from the whole answer (docs/ACTIVITY.md); the trajectory gets the same.
        outcome = event_outcome.classify(op, answer)
        if outcome is not None:
            row["outcome"] = outcome
        # Optional lease.entry fingerprint (never keys / private material).
        if isinstance(resp, Mapping) and resp.get("ok"):
            result = resp.get("result")
            if isinstance(result, Mapping):
                # lease.request returns {id: ...} in result — record for smoke evidence
                rid = result.get("id") or result.get("lease_id")
                if result.get("attempt_id"):
                    row["attempt_id"] = str(result["attempt_id"])
                handle = result.get("evaluation_handle")
                if isinstance(handle, Mapping) and handle.get("id"):
                    row["evaluation_handle"] = str(handle["id"])
                if rid and not row["id"]:
                    row["id"] = str(rid)
                entry = result.get("entry")
                if isinstance(entry, Mapping) and entry:
                    row["has_entry"] = True
                    host = entry.get("host")
                    if host:
                        row["entry_host"] = str(host)[:128]
                    proto = entry.get("protocol")
                    if proto:
                        row["entry_protocol"] = str(proto)[:32]
        if self._audit_path is not None:
            from multivac_rsi.evidence_failures import note
            record = self._audit_path.with_name(GATE_FAILURES)
            try:
                self._audit_path.parent.mkdir(parents=True, exist_ok=True)
                line = json.dumps(row, ensure_ascii=False) + "\n"
                with self._audit_lock:
                    with self._audit_path.open("a", encoding="utf-8") as fh:
                        fh.write(line)
            except OSError as error:  # best-effort: counted and said, never failing the call
                note(record, "gate_audit", "failed", error, count=False)
            else:
                note(record, "gate_audit", "written", count=False)
        exit_code = None
        timed_out = None
        if isinstance(resp, Mapping):
            result = resp.get("result")
            if isinstance(result, Mapping):
                code = result.get("exit_code")
                if isinstance(code, int) and not isinstance(code, bool):
                    exit_code = code
                if isinstance(result.get("timed_out"), bool):
                    timed_out = result["timed_out"]
        self._journal_event(
            op,
            ok=row["ok"],
            lease_id=row["id"],
            role=row["role"],
            kind=row.get("kind"),
            path=row.get("path"),
            image=row.get("image"),
            mode=row.get("mode"),
            error=row.get("error") or row.get("error_type"),
            argv=req.get("argv"),
            exit_code=exit_code,
            timed_out=timed_out,
            outcome=row.get("outcome"),
        )

    def start(self) -> Path:
        if self._thread is not None and self._thread.is_alive():
            return self.sock_path
        if self.sock_path.exists():
            self.sock_path.unlink()
        self.sock_path.parent.mkdir(parents=True, exist_ok=True)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(self.sock_path))
        srv.listen(32)
        srv.settimeout(0.5)
        self._listen = srv
        self._stop.clear()
        self._thread = threading.Thread(target=self._serve_loop, name="multivac-rsi-agent-gate", daemon=True)
        self._thread.start()
        # Advertise to future work units via policy env.
        self.gateway.set_extra_policy_env(**{AGENT_GATE_ENV: str(self.sock_path)})
        return self.sock_path

    def stop(self) -> None:
        self._stop.set()
        if self._listen is not None:
            try:
                self._listen.close()
            except OSError:
                pass
            self._listen = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self.sock_path.exists():
            try:
                self.sock_path.unlink()
            except OSError:
                pass
        if self._tcp_listen is not None:
            try:
                self._tcp_listen.close()
            except OSError:
                pass
            self._tcp_listen = None
        if self._tcp_thread is not None:
            self._tcp_thread.join(timeout=2.0)
            self._tcp_thread = None
        self._tcp_token = ""
        self._tcp_address = None
        self.gateway.clear_extra_policy_env(AGENT_GATE_ENV)

    def _serve_loop(self) -> None:
        assert self._listen is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._listen.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            # One thread per connection so one-shot ops are not head-of-line blocked.
            t = threading.Thread(
                target=self._handle_conn_safe,
                args=(conn,),
                kwargs={"tcp": False},
                name="multivac-rsi-agent-gate-conn",
                daemon=True,
            )
            t.start()

    def listen_tcp(self, endpoint: str, token: str) -> tuple[str, int]:
        """Listen on TCP. Refuses an empty token so the port is not open to anyone."""
        if self._tcp_listen is not None and self._tcp_address is not None:
            return self._tcp_address
        presented = (token or "").strip()
        if not presented:
            raise RuntimeError(
                f"{AGENT_GATE_TOKEN_ENV} is not set; refusing to open a TCP agent gate without a token"
            )
        host, port = _tcp_host_port(endpoint, allow_zero=True)
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind((host, port))
            srv.listen(32)
            srv.settimeout(0.5)
        except OSError:
            srv.close()
            raise
        bound_host, bound_port = srv.getsockname()[:2]
        self._tcp_listen = srv
        self._tcp_token = presented
        self._tcp_address = (str(bound_host), int(bound_port))
        self._tcp_thread = threading.Thread(
            target=self._serve_tcp_loop, name="multivac-rsi-agent-gate-tcp", daemon=True
        )
        self._tcp_thread.start()
        return self._tcp_address

    @property
    def tcp_endpoint(self) -> str | None:
        if self._tcp_address is None:
            return None
        host, port = self._tcp_address
        return f"tcp://{host}:{port}"

    def _serve_tcp_loop(self) -> None:
        assert self._tcp_listen is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._tcp_listen.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            t = threading.Thread(
                target=self._handle_conn_safe,
                args=(conn,),
                kwargs={"tcp": True},
                name="multivac-rsi-agent-gate-tcp-conn",
                daemon=True,
            )
            t.start()

    def _handle_conn_safe(self, conn: socket.socket, tcp: bool = False) -> None:
        try:
            self._handle_conn(conn, tcp=tcp)
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _handle_conn(self, conn: socket.socket, tcp: bool = False) -> None:
        conn.settimeout(30.0)
        raw = _recv_json(conn)
        if raw is None:
            _send_json(conn, _err(ValueError("empty or invalid JSON request"), typ="ValueError"))
            return
        presented = str(raw.pop("gate_token", "") or "")
        if tcp and not _token_ok(presented, self._tcp_token):
            _send_json(
                conn,
                _err(PermissionError("agent gate token rejected"), typ="PermissionError"),
            )
            return
        # Who called: the worker relay stamps the runner's calls, and only it
        # holds the token, so the stamp counts on a token connection alone.
        # A unix connection's ``requester`` is the caller's own claim.
        stamped = raw.pop("requester", None)
        if tcp and stamped == RUNNER_REQUESTER:
            raw["requester"] = RUNNER_REQUESTER
        op = str(raw.get("op") or "")
        if op == ACTIVITY_OP:
            # The runner's own question about the Agent's calls; it is not one.
            _send_json(conn, _ok(self.activity()))
            return
        if op == LAYER_ACK_OP:
            # Not an observation: no open call, no last call (Q8 A).
            resp = self._handler.layer_ack(raw)
            self._audit(raw, resp)
            _send_json(conn, resp)
            return
        if raw.get("requester") == RUNNER_REQUESTER:
            # The runner's read: not an Agent call, so not activity either.
            self._serve_call(conn, raw, op)
            return
        if self._session_over(op):
            resp = _err(RuntimeError("the session's deadline has passed; the platform is ending it"),
                        typ="SessionOver", code=SESSION_OVER)
            self._audit(raw, resp)
            _send_json(conn, resp)
            return
        with self._activity_lock:
            self._calls_open += 1
            self._last_call_at = time.monotonic()
        try:
            self._serve_call(conn, raw, op)
        finally:
            with self._activity_lock:
                self._calls_open -= 1
                self._last_call_at = time.monotonic()

    def activity(self) -> dict[str, Any]:
        """The Agent's activity on this gate, as the runner's turn watch reads it.

        ``calls_open`` counts Agent calls the gate is still serving (an
        ``eval.wait`` blocks here for as long as the evaluation runs);
        ``last_call_age_s`` is how long ago the last one started or ended, on
        the gate's own clock, so no clock is compared across hosts;
        ``evaluations_in_flight`` counts this session's platform evaluations
        that are still queued or running.
        """
        with self._activity_lock:
            open_calls, last = self._calls_open, self._last_call_at
        return {"calls_open": open_calls,
                "last_call_age_s": None if last is None else max(0.0, time.monotonic() - last),
                "evaluations_in_flight": self._evaluations_in_flight()}

    def _evaluations_in_flight(self) -> int:
        active = getattr(self._eval_broker, "active_evaluations", None)
        if not callable(active):
            return 0
        try:
            return int(active())
        except Exception:  # noqa: BLE001 - no answer is not an evaluation
            return 0

    def _serve_call(self, conn: socket.socket, raw: dict[str, Any], op: str) -> None:
        if op == "lease.ssh_tunnel":
            self._handle_ssh_tunnel(conn, raw)
            return
        if op == "layer.ssh_tunnel":
            self._handle_layer_ssh_tunnel(conn, raw)
            return
        # Interactive: Session-mediated REPL (unit isolation + denylist). Never Host bash -i.
        if op == "lease.connect" and (
            raw.get("mode") == "shell"
            or raw.get("interactive") is True
            or not (isinstance(raw.get("argv"), list) and raw.get("argv"))
        ):
            if isinstance(raw.get("argv"), list) and raw.get("argv"):
                resp = self._handler.handle(raw)
                self._audit(raw, resp)
                _send_json(conn, resp)
                return
            self._audit(raw, {"ok": True, "result": {"mode": "shell"}})
            self._handle_connect_shell(conn, raw)
            return
        resp = self._handler.handle(raw)
        after = take_after_send(resp)
        self._audit(raw, resp)
        if _send_json(conn, resp) and after is not None:
            after()

    def _handle_ssh_tunnel(self, conn: socket.socket, raw: Mapping[str, Any]) -> None:
        """Relay raw bytes between the agent's ssh client and the unit's sshd.

        Protocol: one JSON ack line, then the ssh byte stream in both directions. The
        Host sees only ciphertext; the unit-side record is collected on revoke.
        """
        tunnel = None
        try:
            lid = self._handler._lease_id(raw)  # noqa: SLF001
            grant_id = str(raw.get("grant_id") or "")
            requester = Requester.HOST if self._handler._as_host else Requester.AGENT  # noqa: SLF001
            tunnel = self.gateway.open_ssh_tunnel(lid, grant_id, requester=requester)
        except Exception as e:  # noqa: BLE001
            resp = _err(e, typ=type(e).__name__, code=getattr(e, "code", None))
            self._audit(raw, resp)
            conn.sendall((json.dumps(resp, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
            return
        self._audit(raw, {"ok": True, "result": {"mode": "ssh_tunnel"}})
        self._journal_event("lease.ssh_tunnel", lease_id=str(lid), grant_id=grant_id, phase="open")
        conn.sendall((json.dumps(_ok({"id": str(lid), "mode": "ssh_tunnel"}), separators=(",", ":")) + "\n")
                     .encode("utf-8"))
        conn.settimeout(None)

        def upstream() -> None:
            try:
                while True:
                    data = conn.recv(65536)
                    tunnel.send(data)  # b"" closes the unit side's input
                    if not data:
                        return
            except (OSError, ValueError):
                tunnel.close()

        pump = threading.Thread(target=upstream, name=f"ssh-up-{lid}", daemon=True)
        pump.start()
        try:
            while True:
                data = tunnel.recv(65536)
                if not data:
                    break
                conn.sendall(data)
        except (OSError, ValueError):
            pass
        finally:
            tunnel.close()
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            pump.join(5)
            self._journal_event("lease.ssh_tunnel", lease_id=str(lid), grant_id=grant_id, phase="close",
                                bytes_in=tunnel.bytes_in, bytes_out=tunnel.bytes_out)

    def _handle_layer_ssh_tunnel(self, conn: socket.socket, raw: Mapping[str, Any]) -> None:
        """Relay the Agent's ssh bytes to a unit of the layer below it.

        Same protocol as ``lease.ssh_tunnel``; the lower layer's control socket
        opens the unit side through that run's own gateway and grant.
        """
        from multivac_rsi.child_runs import ChildRunError, _pump
        action = self._handler._layer_action  # noqa: SLF001
        try:
            if action is None:
                raise ChildRunError("this run is not a layer of a stack", "not_configured")
            upstream = action.open_ssh_tunnel({key: value for key, value in raw.items() if key != "op"})
        except ChildRunError as error:
            resp = _err(error, typ="LayerError", code=error.code)
            self._audit(raw, resp)
            conn.sendall((json.dumps(resp, separators=(",", ":")) + "\n").encode("utf-8"))
            return
        except Exception as error:  # noqa: BLE001
            resp = _err(RuntimeError("layer ssh tunnel failed"), typ=type(error).__name__)
            self._audit(raw, resp)
            conn.sendall((json.dumps(resp, separators=(",", ":")) + "\n").encode("utf-8"))
            return
        self._audit(raw, {"ok": True, "result": {"mode": "layer_ssh_tunnel"}})
        fields = {"lease_id": str(raw.get("lease") or ""), "grant_id": str(raw.get("grant_id") or "")}
        self._journal_event("layer.ssh_tunnel", phase="open", **fields)
        conn.sendall((json.dumps(_ok({"mode": "ssh_tunnel"}), separators=(",", ":")) + "\n").encode("utf-8"))
        conn.settimeout(None)
        counted = [0]
        _pump(conn, upstream, on_bytes=lambda n: counted.__setitem__(0, counted[0] + n))
        self._journal_event("layer.ssh_tunnel", phase="close", bytes_out=counted[0], **fields)

    def _handle_connect_shell(self, conn: socket.socket, raw: Mapping[str, Any]) -> None:
        """Interactive connect via Session / open_channel (not Host bash -i).

        Protocol: newline JSON ack, then line-oriented commands; each reply is one
        JSON line ``{ok, exit_code, stdout, stderr, denied?}``. Commands run inside
        the lease unit through ``Session.run`` (denylist + ledger). Adapter-held
        keys never enter the agent workspace.
        """
        session = None
        try:
            lid = self._handler._lease_id(raw)  # noqa: SLF001
            timeout_s = int(raw.get("timeout_s") or 3600)
            session, entry = self.gateway.connect_interactive_session(
                lid, default_timeout_s=timeout_s, requester=Requester.AGENT
            )
        except Exception as e:  # noqa: BLE001
            conn.sendall(
                (json.dumps(_err(e), ensure_ascii=False, separators=(",", ":")) + "\n").encode(
                    "utf-8"
                )
            )
            return
        ack = _ok(
            {
                "id": str(entry.lease_id),
                "mode": "interactive",
                "isolation": "session",
                "entry": _agent_entry(entry),
                "heval_requested": False,
            }
        )
        conn.sendall(
            (json.dumps(ack, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        )
        buf = bytearray()
        try:
            conn.settimeout(None)
            while True:
                while b"\n" not in buf:
                    try:
                        chunk = conn.recv(65536)
                    except OSError:
                        chunk = b""
                    if not chunk:
                        return
                    buf.extend(chunk)
                    if len(buf) > 16 << 20:
                        conn.sendall(
                            (
                                json.dumps(
                                    {"ok": False, "error": "command line too large", "denied": False},
                                    ensure_ascii=False,
                                    separators=(",", ":"),
                                )
                                + "\n"
                            ).encode("utf-8")
                        )
                        return
                line_b, _, rest = buf.partition(b"\n")
                buf = bytearray(rest)
                try:
                    line = line_b.decode("utf-8").strip()
                except UnicodeDecodeError:
                    conn.sendall(
                        (
                            json.dumps(
                                {"ok": False, "error": "invalid utf-8 command", "denied": False},
                                ensure_ascii=False,
                                separators=(",", ":"),
                            )
                            + "\n"
                        ).encode("utf-8")
                    )
                    continue
                if not line:
                    continue
                if line.lower() in ("exit", "logout", "quit"):
                    conn.sendall(
                        (
                            json.dumps(
                                {
                                    "ok": True,
                                    "exit_code": 0,
                                    "stdout": "",
                                    "stderr": "",
                                    "eof": True,
                                },
                                ensure_ascii=False,
                                separators=(",", ":"),
                            )
                            + "\n"
                        ).encode("utf-8")
                    )
                    return
                try:
                    assert session is not None
                    res = session.run(line)
                    out = {
                        "ok": True,
                        "exit_code": res.exit_code,
                        "stdout": res.stdout or "",
                        "stderr": res.stderr or "",
                        "timed_out": bool(res.timed_out),
                        "denied": False,
                    }
                except CommandDenied as e:
                    out = {
                        "ok": False,
                        "exit_code": 126,
                        "stdout": "",
                        "stderr": str(e),
                        "denied": True,
                        "error": str(e),
                    }
                except Exception as e:  # noqa: BLE001
                    out = {
                        "ok": False,
                        "exit_code": 1,
                        "stdout": "",
                        "stderr": f"{type(e).__name__}: {e}",
                        "denied": False,
                        "error": f"{type(e).__name__}: {e}",
                    }
                code = out.get("exit_code")
                self._journal_event(
                    "lease.shell",
                    lease_id=str(lid),
                    command=line,
                    ok=bool(out.get("ok")),
                    denied=bool(out.get("denied")),
                    exit_code=code if isinstance(code, int) and not isinstance(code, bool) else None,
                    error=out.get("error"),
                )
                conn.sendall(
                    (json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n").encode(
                        "utf-8"
                    )
                )
        finally:
            if session is not None:
                try:
                    session.close()
                except Exception:
                    pass



def _recv_json(conn: socket.socket, max_bytes: int = 16 << 20) -> dict[str, Any] | None:
    buf = bytearray()
    while len(buf) < max_bytes:
        try:
            chunk = conn.recv(65536)
        except socket.timeout:
            break
        if not chunk:
            break
        buf.extend(chunk)
        # Complete object when we can decode a full JSON value.
        try:
            text = buf.decode("utf-8")
            obj = json.loads(text)
            if isinstance(obj, dict):
                return obj
            return None
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    if not buf:
        return None
    try:
        obj = json.loads(buf.decode("utf-8"))
        return obj if isinstance(obj, dict) else None
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None


def _send_json(conn: socket.socket, obj: Mapping[str, Any]) -> bool:
    """Write one reply; False when the client had gone (a reply nobody read)."""
    data = (json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    try:
        conn.sendall(data)
    except (BrokenPipeError, ConnectionResetError, OSError):
        return False
    return True


#: Set on a request by the runner's turn-watch probe (``runner.turn_watch``):
#: not the Agent's call, so no idle observation, hold or message delivery.
#: The gate cannot tell the runner's connection from the Agent's, so this is
#: a courtesy flag, honoured on ``eval.status`` alone -- a read the probe makes.
#: On any other op it is ignored: a submit carrying it is still the progress
#: that answers an idle report (review of b68d5cf1).
PROBE_FIELD = "_runner_probe"


#: A reply's private hook, run once the reply has been written to the client:
#: a message from the layer above is delivered only when a reply carrying it
#: reached someone (multivac_rsi.layer_link.BaseLayerAction.after_eval).
AFTER_SEND = "_after_send"


def take_after_send(resp: Any) -> Callable[[], None] | None:
    """Remove and return a reply's :data:`AFTER_SEND` hook, so it never goes on the wire."""
    hook = resp.pop(AFTER_SEND, None) if isinstance(resp, dict) else None
    return hook if callable(hook) else None


def _token_ok(presented: str, expected: str) -> bool:
    """Constant-time token compare. Empty or mismatched tokens fail closed."""
    if not presented or not expected:
        return False
    try:
        return hmac.compare_digest(presented.encode("utf-8"), expected.encode("utf-8"))
    except (TypeError, ValueError):
        return False


def _tcp_host_port(endpoint: str, *, allow_zero: bool) -> tuple[str, int]:
    text = endpoint.strip()
    if text.startswith("tcp://"):
        text = text[len("tcp://") :]
    if text.count(":") != 1:
        raise ValueError(f"TCP agent gate endpoint must be host:port, got {endpoint!r}")
    host, port_s = text.rsplit(":", 1)
    try:
        port = int(port_s)
    except ValueError as exc:
        raise ValueError(f"TCP agent gate port is not an integer: {endpoint!r}") from exc
    if not host or port < 0 or port > 65535 or (port == 0 and not allow_zero):
        raise ValueError(f"TCP agent gate endpoint out of range: {endpoint!r}")
    return host, port


def parse_gate_endpoint(raw: str, *, allow_zero: bool = False) -> tuple[str, str] | tuple[str, str, int]:
    """Unix path, or ``tcp://host:port``. A path is never parsed as a host."""
    text = str(raw).strip()
    if text.startswith("tcp://"):
        host, port = _tcp_host_port(text, allow_zero=allow_zero)
        return ("tcp", host, port)
    return ("unix", text)


def gate_endpoint_from_env(env: Mapping[str, str] | None = None) -> str:
    e = env if env is not None else os.environ
    raw = e.get(AGENT_GATE_ENV)
    if raw is None or not str(raw).strip():
        raise RuntimeError(
            f"{AGENT_GATE_ENV} is not set; Host must start the agent gate "
            f"(host.start_agent_gate()) and inject the socket path."
        )
    return str(raw).strip()


def connect_gate(
    endpoint: str,
    timeout_s: float,
    *,
    token: str | None = None,
    payload: dict[str, Any] | None = None,
) -> socket.socket:
    """Open the gate socket. TCP requests get ``gate_token`` copied into ``payload``."""
    parsed = parse_gate_endpoint(endpoint)
    if parsed[0] == "unix":
        path = parsed[1]
        if not path:
            raise RuntimeError(f"{AGENT_GATE_ENV} is empty")
        if not Path(path).exists():
            raise FileNotFoundError(f"agent gate socket not found: {path}")
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        conn.settimeout(timeout_s)
        conn.connect(path)
        return conn
    _kind, host, port = parsed
    tok = token if token is not None else os.environ.get(AGENT_GATE_TOKEN_ENV, "")
    if not tok:
        raise RuntimeError(
            f"{AGENT_GATE_TOKEN_ENV} is not set; TCP agent gate requires a token"
        )
    if payload is not None:
        payload["gate_token"] = tok
    conn = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    conn.settimeout(timeout_s)
    conn.connect((host, int(port)))
    return conn


class GateNoReply(RuntimeError):
    """The gate connection ended (closed or timed out) before any reply arrived."""


def call_gate(
    sock_path: str | Path,
    request: Mapping[str, Any],
    *,
    timeout_s: float = 60.0,
    token: str | None = None,
) -> dict[str, Any]:
    """Client helper: one request / one response over the agent gate."""
    payload = dict(request)
    conn = connect_gate(str(sock_path), timeout_s, token=token, payload=payload)
    try:
        _send_json(conn, payload)
        conn.shutdown(socket.SHUT_WR)
        raw = _recv_json(conn)
        if raw is None:
            raise GateNoReply("empty response from agent gate")
        return raw
    finally:
        try:
            conn.close()
        except OSError:
            pass


def gate_path_from_env(env: Mapping[str, str] | None = None) -> Path:
    raw = gate_endpoint_from_env(env)
    if raw.startswith("tcp://"):
        raise RuntimeError(
            f"{AGENT_GATE_ENV} is a TCP endpoint; use gate_endpoint_from_env()"
        )
    return Path(raw)


__all__ = [
    "ACTIVITY_OP",
    "AGENT_GATE_ENV",
    "LAYER_ACK_OP",
    "RUNNER_REQUESTER",
    "SESSION_OVER",
    "AgentGateHandler",
    "AgentGateServer",
    "AGENT_GATE_LISTEN_ENV",
    "AGENT_GATE_TOKEN_ENV",
    "call_gate",
    "connect_gate",
    "gate_endpoint_from_env",
    "gate_path_from_env",
]
