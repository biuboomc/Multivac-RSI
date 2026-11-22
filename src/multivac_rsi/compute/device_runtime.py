"""Runtime for the SCP-Lab compute profile: one compute backend served as one device.

``ComputeDeviceRuntime`` accepts SCP-Lab execution requests for the backend's
capabilities (``scp_profile.capability_catalog``) and keeps their execution
records. Compared with the SCP-Lab v0.1 runtime it adds the profile
extensions: concurrent executions up to ``max_concurrent_executions``, a
durable journal, device-owned resources (lease handles), trusted-caller-only
arguments, digests instead of sensitive values, and copy progress and
cancellation.

``RuntimeBackend`` presents the runtime as an ordinary ``ComputeBackend`` so
the gateway keeps its interface while every call becomes an execution record.
"""

from __future__ import annotations

import collections
import copy
import datetime
import hashlib
import inspect
import json
import os
import threading
import uuid
from pathlib import Path
from typing import Any, Iterator, Mapping

from multivac_rsi.compute import scp_profile as profile
from multivac_rsi.compute.backend import (
    BackendError,
    BackendObservationError,
    BackendState,
    DestroyReport,
    Handle,
    ResolvedLease,
    SessionChannel,
    TransferCancelled,
    TransferControl,
)
from multivac_rsi.compute.lease import ExecResult, LeaseRejected, Role, Usage
from multivac_rsi.compute.retention import ResourceAttachment
from multivac_rsi.compute.scp_profile import ProtocolError

# Capabilities that act on a unit and therefore need it to be unreleased.
_LIVE_ONLY = frozenset({"compute.exec", "compute.copy_in", "compute.copy_out", "compute.session_entry",
                        "compute.ssh_grant"})
_JOURNAL_RESULT_BYTES = 64 << 10
_REQUEST_FIELDS = frozenset({"device_id", "capability_id", "arguments", "idempotency_key",
                             "expected_descriptor_revision"})


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def _get(body: Mapping, path: tuple[str, ...]) -> Any:
    for name in path:
        if not isinstance(body, Mapping) or name not in body:
            return None
        body = body[name]
    return body


def _redacted(arguments: Mapping, paths: list[tuple[str, ...]]) -> dict:
    """Replace sensitive values by their digest; records and the journal never hold them."""
    body = copy.deepcopy(dict(arguments))
    for path in paths:
        parent = _get(body, path[:-1]) if len(path) > 1 else body
        if isinstance(parent, dict) and path[-1] in parent:
            value = parent[path[-1]]
            parent[path[-1]] = {"redacted": True, "sha256": hashlib.sha256(_canonical(value)).hexdigest(),
                                **({"keys": sorted(value)} if isinstance(value, Mapping) else {})}
    return body


class DeviceJournal:
    """Append-only JSON lines, flushed and fsynced per entry; the last entry per key wins."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if self.path.is_symlink():
            raise ValueError("device journal must not be a link")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def append(self, entry: Mapping) -> None:
        line = _canonical(entry) + b"\n"
        with self._lock, self.path.open("ab") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())

    def load(self) -> list[dict]:
        if not self.path.exists():
            return []
        entries = []
        for line in self.path.read_bytes().splitlines():
            try:
                entries.append(json.loads(line))
            except ValueError:  # a torn final line from a crash
                continue
        return entries


class ComputeDeviceRuntime:
    def __init__(self, device_id: str, backend, *, options: Mapping | None = None,
                 execution_mode: str = "compute", max_concurrent_executions: int | None = None,
                 journal: str | Path | None = None, display_name: str | None = None,
                 retained_records: int = 1000):
        if not isinstance(device_id, str) or not device_id:
            raise ValueError("device_id is required")
        if max_concurrent_executions is not None and (type(max_concurrent_executions) is not int
                                                      or max_concurrent_executions < 1):
            raise ValueError("max_concurrent_executions must be a positive integer or None")
        self.device_id = device_id
        self.backend = backend
        self._descriptor = profile.describe(device_id, backend, options=options, execution_mode=execution_mode,
                                            max_concurrent_executions=max_concurrent_executions,
                                            display_name=display_name)
        self._capabilities = {item["capability_id"]: item for item in self._descriptor["capabilities"]}
        self._max = max_concurrent_executions
        self._lock = threading.RLock()
        self._changed = threading.Condition(self._lock)
        self._runs: dict[str, dict] = {}
        self._keys: dict[str, tuple[str, str]] = {}
        self._fingerprints: dict[str, str] = {}
        self._cancel: dict[str, threading.Event] = {}
        self._failures: dict[str, BaseException] = {}
        self._resources: dict[str, dict] = {}
        self._channels: dict[str, tuple[str, SessionChannel]] = {}  # channel id -> (handle, channel)
        self._unavailable: str | None = None
        # Finished records kept for get()/idempotency; unknown outcomes are never dropped.
        self._retained = max(1, int(retained_records))
        self._finished: collections.deque[str] = collections.deque()
        self._journal = DeviceJournal(journal) if journal is not None else None
        if self._journal is not None:
            self._restore()

    # ------------------------------------------------------------- discovery
    def describe(self) -> dict:
        return copy.deepcopy(self._descriptor)

    def state(self) -> dict:
        with self._lock:
            active = [run_id for run_id, record in self._runs.items() if not record["device_released"]]
            occupying = [run_id for run_id in active if self._occupies(self._runs[run_id])]
            unreleased = sorted(handle for handle, item in self._resources.items() if not item["released"])
            attention = (any(self._runs[run_id]["status"] == "unknown" for run_id in active)
                         or any(item.get("release_unconfirmed") for item in self._resources.values()))
            if attention:
                state = "needs_attention"
            elif self._unavailable is not None:
                state = "unavailable"
            elif self._max is not None and len(occupying) >= self._max:
                state = "busy"
            else:
                state = "idle"
            now = _now()
            return {
                "schema_version": profile.STATE_SCHEMA,
                "device_id": self.device_id,
                "state": state,
                "available": self._unavailable is None,
                "availability_message": self._unavailable,
                "active_run_id": active[0] if active else None,
                "reported_at": now,
                "source": "local_execution_runtime",
                "scope": "this_server_process",
                "durability": "durable_journal" if self._journal is not None else "this_server_process",
                "observation": {
                    "values": {"resources": copy.deepcopy(self._resources), "active_run_ids": active,
                               "unreleased_resources": unreleased},
                    "observed_at": now, "source": self.device_id, "kind": "device_reported"},
                "profile": profile.PROFILE,
                "active_run_ids": active,
            }

    # ------------------------------------------------------------- execution
    def submit(self, request: Mapping, *, trusted: bool = False) -> dict:
        """Accept a request and start it; returns the accepted (or idempotently existing) record."""
        capability, arguments, key = self._validated(request, trusted)
        fingerprint = hashlib.sha256(_canonical({name: request.get(name) for name in
                                                 ("device_id", "capability_id", "arguments",
                                                  "expected_descriptor_revision")})).hexdigest()
        sensitive = profile.annotated_paths(capability["input_schema"], "x-scp-sensitive")
        with self._lock:
            if key is not None and key in self._keys:
                known, run_id = self._keys[key]
                if known != fingerprint:
                    raise ProtocolError("idempotency_conflict", "idempotency key was used for a different request")
                return copy.deepcopy(self._runs[run_id])
            if capability["occupies_device"] and self._max is not None:
                occupying = sum(1 for record in self._runs.values()
                                if not record["device_released"] and self._occupies(record))
                if occupying >= self._max:
                    raise ProtocolError("device_busy", f"{occupying} executions occupy the device "
                                                       f"(max_concurrent_executions={self._max})")
            run_id = "run-" + uuid.uuid4().hex
            now = _now()
            stored = _redacted(arguments, sensitive)
            record = {
                "schema_version": profile.EXECUTION_SCHEMA,
                "run_id": run_id,
                "request": {"device_id": self.device_id, "capability_id": capability["capability_id"],
                            "arguments": stored, "idempotency_key": key,
                            "expected_descriptor_revision": request.get("expected_descriptor_revision")},
                "descriptor_revision": self._descriptor["descriptor_revision"],
                "capability_version": capability["version"],
                "effective_arguments": copy.deepcopy(stored),
                "backend_id": self._descriptor["backend_id"],
                "execution_mode": self._descriptor["execution_mode"],
                "physical_execution": False,
                "status": "accepted",
                "submitted_at": now,
                "updated_at": now,
                "started_at": None,
                "finished_at": None,
                "progress": {},
                "result": {},
                "completion_evidence": None,
                "error": None,
                "device_released": False,
                "profile": profile.PROFILE,
                "resource_released": None,
            }
            self._runs[run_id] = record
            self._fingerprints[run_id] = fingerprint
            self._cancel[run_id] = threading.Event()
            if key is not None:
                self._keys[key] = (fingerprint, run_id)
            self._persist_run(run_id)
            accepted = copy.deepcopy(record)
        threading.Thread(target=self._execute, args=(run_id, capability, dict(arguments)),
                         name=f"{self.device_id}:{run_id}", daemon=True).start()
        return accepted

    def get(self, run_id: str) -> dict:
        with self._lock:
            if run_id not in self._runs:
                raise ProtocolError("unknown_run", f"unknown run {run_id!r}")
            return copy.deepcopy(self._runs[run_id])

    def wait(self, run_id: str, timeout: float | None = None) -> dict:
        with self._changed:
            if run_id not in self._runs:
                raise ProtocolError("unknown_run", f"unknown run {run_id!r}")
            self._changed.wait_for(lambda: self._runs[run_id]["status"] in profile.TERMINAL, timeout)
            return copy.deepcopy(self._runs[run_id])

    def cancel(self, run_id: str) -> dict:
        with self._lock:
            record = self._runs.get(run_id)
            if record is None:
                raise ProtocolError("unknown_run", f"unknown run {run_id!r}")
            capability = self._capabilities.get(record["request"]["capability_id"], {})
            if not capability.get("cancellation_supported"):
                raise ProtocolError("cancellation_unsupported",
                                    f"{record['request']['capability_id']} cannot be cancelled")
            if record["status"] in profile.TERMINAL:
                return copy.deepcopy(record)
            record["status"] = "cancel_requested"
            record["updated_at"] = _now()
            self._cancel[run_id].set()
            self._persist_run(run_id)
            self._changed.notify_all()
            return copy.deepcopy(record)

    def call(self, capability_id: str, arguments: Mapping, *, trusted: bool = True,
             idempotency_key: str | None = None) -> dict:
        """Submit, wait, and return the result; re-raise the backend's own exception on failure."""
        record = self.submit({"device_id": self.device_id, "capability_id": capability_id,
                              "arguments": dict(arguments), "idempotency_key": idempotency_key}, trusted=trusted)
        record = self.wait(record["run_id"])
        failure = self._failures.pop(record["run_id"], None)
        if record["status"] == "succeeded":
            return record["result"]
        if failure is not None:
            raise failure
        if record["status"] == "cancelled":
            raise TransferCancelled(f"{capability_id} cancelled")
        error = record["error"] or {}
        raise BackendError(f"{capability_id} {record['status']}: {error.get('code')}: {error.get('message')}")

    def register_channel(self, handle: str, channel: SessionChannel) -> str:
        """Keep an interactive channel in-process; its commands are ``compute.exec`` records."""
        channel_id = "session-" + uuid.uuid4().hex[:12]
        with self._lock:
            self._channels[channel_id] = (handle, channel)
        return channel_id

    def unregister_channel(self, channel_id: str) -> None:
        with self._lock:
            self._channels.pop(channel_id, None)

    def adopt_resource(self, handle: str, *, lease_id: str = "", role: str = "") -> None:
        """Register a unit this device did not provision in this process (retention attach)."""
        with self._lock:
            self._resources[handle] = {"lease_id": lease_id, "role": role, "state": None, "created_at": _now(),
                                       "released": False, "release_unconfirmed": False, "run_id": None}
            self._persist_resource(handle)

    # -------------------------------------------------------------- internals
    def _occupies(self, record: Mapping) -> bool:
        return self._capabilities.get(record["request"]["capability_id"], {}).get("occupies_device", True)

    def _validated(self, request: Mapping, trusted: bool) -> tuple[dict, dict, str | None]:
        if not isinstance(request, Mapping) or set(request) - _REQUEST_FIELDS:
            raise ProtocolError("invalid_arguments", "request has unknown fields",
                                {"fields": sorted(set(request) - _REQUEST_FIELDS) if isinstance(request, Mapping)
                                 else []})
        if request.get("device_id") != self.device_id:
            raise ProtocolError("unknown_device", f"unknown device {request.get('device_id')!r}")
        capability = self._capabilities.get(request.get("capability_id"))
        if capability is None:
            raise ProtocolError("unknown_capability", f"unknown capability {request.get('capability_id')!r}")
        arguments = request.get("arguments")
        if not isinstance(arguments, Mapping):
            raise ProtocolError("invalid_arguments", "arguments must be an object")
        key = request.get("idempotency_key")
        if key is not None and (not isinstance(key, str) or not 1 <= len(key) <= 256):
            raise ProtocolError("invalid_arguments", "idempotency_key must be 1-256 characters")
        expected = request.get("expected_descriptor_revision")
        if expected is not None and expected != self._descriptor["descriptor_revision"]:
            raise ProtocolError("descriptor_changed", "descriptor revision differs",
                                {"descriptor_revision": self._descriptor["descriptor_revision"]})
        errors = profile.validate(capability["input_schema"], dict(arguments))
        if errors:
            raise ProtocolError("invalid_arguments", "arguments do not match the capability", {"errors": errors})
        if not trusted:
            restricted = [".".join(path) for path in profile.annotated_paths(capability["input_schema"],
                                                                             "x-scp-caller")
                          if _get(arguments, path) is not None]
            if restricted:
                raise ProtocolError("caller_not_trusted", "only a trusted caller may set these arguments",
                                    {"fields": restricted})
        with self._lock:
            for path in profile.annotated_paths(capability["input_schema"], "x-scp-resource"):
                handle = _get(arguments, path)
                if handle is None:
                    continue
                resource = self._resources.get(handle)
                if resource is None or (resource["released"] and (capability["capability_id"] in _LIVE_ONLY
                                                                 or capability.get(profile.DECLARED_BY_BACKEND))):
                    raise ProtocolError("unknown_resource", f"{handle!r} is not a live resource of this device")
            channel_id = arguments.get("channel")
            if channel_id is not None and (self._channels.get(channel_id, (None,))[0] != arguments.get("handle")
                                           or arguments.get("env")):
                raise ProtocolError("unknown_resource", "no open session channel of this unit with that id")
        return capability, dict(arguments), key

    def _execute(self, run_id: str, capability: Mapping, arguments: dict) -> None:
        with self._lock:
            record = self._runs[run_id]
            if record["status"] == "accepted":
                record["status"] = "running"
            record["started_at"] = record["updated_at"] = _now()
            self._persist_run(run_id)
            self._changed.notify_all()
        status, result, evidence, error, failure = "succeeded", {}, None, None, None
        try:
            result, evidence = self._dispatch(run_id, capability["capability_id"], arguments)
        except TransferCancelled as exc:
            status, failure = "cancelled", exc
        except FileNotFoundError as exc:
            status, failure = "failed", exc
            error = {"code": "source_not_found", "message": str(exc), "details": {}}
        except BackendObservationError as exc:
            # A read-only query changed nothing; an effectful call may have taken effect.
            status = "unknown" if capability["occupies_device"] else "failed"
            failure = exc
            error = {"code": "observation_unavailable", "message": str(exc), "details": {}}
            with self._lock:
                self._unavailable = str(exc)
        except BackendError as exc:
            status, failure = "failed", exc
            error = {"code": "backend_error", "message": str(exc), "details": {}}
        except (LeaseRejected, PermissionError, ValueError) as exc:
            # The adapter's own checks refused the request before acting.
            status, failure = "failed", exc
            error = {"code": "backend_rejected", "message": str(exc),
                     "details": {"type": type(exc).__name__, "code": getattr(exc, "code", None)}}
        except Exception as exc:  # noqa: BLE001 - unexpected adapter failure: outcome unconfirmed
            status, failure = "unknown", exc
            error = {"code": "backend_error", "message": f"{type(exc).__name__}: {exc}", "details": {}}
        else:
            with self._lock:
                self._unavailable = None
        with self._lock:
            record = self._runs[run_id]
            record["status"] = status
            record["result"] = result
            record["error"] = error
            if evidence is not None:
                record["completion_evidence"] = {"physical_completion_verified": False, **evidence}
            record["finished_at"] = record["updated_at"] = _now()
            record["device_released"] = status != "unknown"
            if failure is not None:
                self._failures[run_id] = failure
            self._persist_run(run_id)
            self._finish(run_id)
            self._changed.notify_all()

    def _finish(self, run_id: str) -> None:
        if self._runs[run_id]["status"] == "unknown":
            return
        self._finished.append(run_id)
        while len(self._finished) > self._retained:
            old = self._finished.popleft()
            record = self._runs.pop(old, None)
            for table in (self._fingerprints, self._cancel, self._failures):
                table.pop(old, None)
            key = record and record["request"].get("idempotency_key")
            if key is not None and self._keys.get(key, (None, None))[1] == old:
                del self._keys[key]

    def _transfer(self, run_id: str, method) -> dict:
        if not getattr(self.backend, "supports", lambda _: False)("transfer_control"):
            return {}
        try:
            parameters = inspect.signature(method).parameters
        except (TypeError, ValueError):
            return {}
        if "control" not in parameters and not any(p.kind is p.VAR_KEYWORD for p in parameters.values()):
            return {}  # e.g. a replaced method without transfer control

        def progress(done: int, total: int | None) -> None:
            with self._lock:
                record = self._runs[run_id]
                record["progress"] = {"bytes_done": done, "bytes_total": total}
                record["updated_at"] = _now()
                self._changed.notify_all()

        return {"control": TransferControl(cancelled=self._cancel[run_id].is_set, progress=progress)}

    def _dispatch(self, run_id: str, capability_id: str, arguments: dict) -> tuple[dict, dict]:
        backend = self.backend
        handle = arguments.get("handle")
        if capability_id == "compute.provision":
            created = str(backend.provision(profile.resolved_lease(arguments)))
            with self._lock:
                self._resources[created] = {"lease_id": arguments["lease_id"], "role": arguments["spec"]["role"],
                                            "state": None, "created_at": _now(), "released": False,
                                            "release_unconfirmed": False, "run_id": run_id}
                self._persist_resource(created)
            return {"handle": created}, {"kind": "scheduler_submission", "details": {"handle": created}}
        if capability_id == "compute.status":
            state = BackendState(backend.status(Handle(handle))).value
            self._observed(handle, state)
            return {"state": state}, {"kind": "scheduler_record", "details": {"state": state}}
        if capability_id == "compute.exec" and arguments.get("channel"):
            if int(arguments.get("inactivity_timeout_s") or 0):
                # Refused rather than dropped, and before the channel is looked
                # up so an unrelated lookup failure cannot mask it: an
                # interactive channel's commands run through the channel the
                # caller already holds, whose own target carries the deadline,
                # so accepting it here would report a bound nothing applies.
                raise BackendError(
                    "an interactive channel's commands carry no per-execution inactivity "
                    "deadline; set it on the channel's own target")
            with self._lock:
                owner, channel = self._channels.get(arguments["channel"], (None, None))
            if channel is None:  # closed after the request was accepted
                raise BackendError("session channel closed")
            outcome = channel.run(list(arguments["argv"]), arguments["timeout_s"])
            body = profile.exec_result_json(outcome)
            return body, {"kind": "command_result", "details": {"exit_code": body["exit_code"],
                                                                "channel": "session"}}
        if capability_id == "compute.exec":
            # Absent for every caller that does not ask, so the recorded
            # arguments of an ordinary execution are unchanged.
            quiet = int(arguments.get("inactivity_timeout_s") or 0)
            outcome = (backend.exec(Handle(handle), list(arguments["argv"]), dict(arguments["env"]),
                                    arguments["timeout_s"], inactivity_timeout_s=quiet)
                       if quiet else
                       backend.exec(Handle(handle), list(arguments["argv"]), dict(arguments["env"]),
                                    arguments["timeout_s"]))
            body = profile.exec_result_json(outcome)
            return body, {"kind": "command_result", "details": {"exit_code": body["exit_code"]}}
        if capability_id in ("compute.copy_in", "compute.copy_out"):
            method = backend.copy_in if capability_id == "compute.copy_in" else backend.copy_out
            method(Handle(handle), arguments["src"], arguments["dst"], **self._transfer(run_id, method))
            with self._lock:
                moved = dict(self._runs[run_id]["progress"])
            return {}, {"kind": "transfer_complete", "details": moved}
        if capability_id == "compute.logs":
            reader = backend.agent_logs if arguments.get("audience") == "agent" and hasattr(backend, "agent_logs") \
                else backend.logs
            lines = [str(line) for line in reader(Handle(handle), arguments.get("since"))]
            return {"lines": lines}, {"kind": "scheduler_record", "details": {"lines": len(lines)}}
        if capability_id == "compute.usage":
            return profile.usage_json(backend.usage(Handle(handle))), {"kind": "scheduler_record", "details": {}}
        if capability_id == "compute.release":
            with self._lock:
                self._resources[handle]["release_unconfirmed"] = True
                self._persist_resource(handle)
            report = backend.destroy(Handle(handle))
            final = BackendState(report.final_state).value
            released = final == BackendState.GONE.value
            with self._lock:
                resource = self._resources[handle]
                resource.update(state=final, released=released, release_unconfirmed=not released)
                self._runs[run_id]["resource_released"] = released
                self._persist_resource(handle)
            return ({"final_state": final, "usage": profile.usage_json(report.usage), "resource_released": released},
                    {"kind": "scheduler_record", "details": {"final_state": final}})
        if capability_id == "compute.execution_begin":
            started = backend.begin_execution(Handle(handle), profile.execution_request(arguments))
            body = profile.execution_handle_json(started)
            return body, {"kind": "scheduler_submission", "details": dict(body)}
        if capability_id == "compute.execution_lookup":
            found = backend.lookup_execution(Handle(handle), arguments["request_id"])
            return ({"execution": None if found is None else profile.execution_handle_json(found)},
                    {"kind": "scheduler_record", "details": {}})
        if capability_id in ("compute.execution_observe", "compute.execution_cancel"):
            method = backend.observe_execution if capability_id == "compute.execution_observe" \
                else backend.cancel_execution
            seen = method(Handle(handle), profile.execution_handle(arguments))
            body = profile.execution_observation_json(seen)
            return body, {"kind": "scheduler_record", "details": {"state": body["state"]}}
        if capability_id == "compute.attach":
            attached = backend.attach_resource(handle, arguments["resolved_sha256"])
            self.adopt_resource(str(attached.handle))
            return ({"handle": str(attached.handle), "resolved_sha256": attached.resolved_sha256},
                    {"kind": "scheduler_record", "details": {"handle": str(attached.handle)}})
        if capability_id == "compute.workspace.restore":
            backend.prepare_workspace_restore(Path(arguments["path"]), Role(arguments["role"]))
            return {}, {"kind": "scheduler_record", "details": {}}
        if capability_id == "compute.runtime.install":
            outcome = backend.install_platform_runtime(Handle(handle), arguments["archive"], arguments["sha256"],
                                                       arguments["destination"])
            body = profile.exec_result_json(outcome)
            return body, {"kind": "command_result", "details": {"exit_code": body["exit_code"]}}
        if capability_id == "compute.ssh_grant":
            entry = dict(backend.ssh_grant(Handle(handle), arguments["grant_id"], arguments["public_key"]) or {})
            return {"user": str(entry.get("user") or "")}, {"kind": "scheduler_record", "details": {}}
        if capability_id == "compute.ssh_revoke":
            record = str(backend.ssh_revoke(Handle(handle), arguments["grant_id"]) or "")
            return {"record": record}, {"kind": "scheduler_record",
                                        "details": {"record_sha256": hashlib.sha256(record.encode()).hexdigest()}}
        if capability_id == "compute.session_entry":
            entry = dict(backend.machine_entry(Handle(handle), arguments.get("lease_id", "")))
            return entry, {"kind": "scheduler_record", "details": {}}
        if self._capabilities.get(capability_id, {}).get(profile.DECLARED_BY_BACKEND):
            body = dict(backend.call_device_capability(capability_id, dict(arguments)) or {})
            return body, {"kind": "command_result", "details": {
                key: body[key] for key in ("exit_code", "timed_out") if key in body}}
        raise ProtocolError("unknown_capability", capability_id)

    def declared_capability_ids(self) -> frozenset[str]:
        """Capabilities this device's backend added beyond the profile."""
        return frozenset(identifier for identifier, capability in self._capabilities.items()
                         if capability.get(profile.DECLARED_BY_BACKEND))

    def _observed(self, handle: str, state: str) -> None:
        # Where the scheduler placed the unit, when the backend can say
        # (``node_of``): the resource record is what maps a lease to its job,
        # and without the node a failed lease could not be tied to a machine.
        node_of = getattr(self.backend, "node_of", None)
        node = None
        if callable(node_of):
            try:
                node = node_of(Handle(handle))
            except Exception:  # noqa: BLE001 - a label, never a failure of the query
                node = None
        with self._lock:
            resource = self._resources.get(handle)
            if resource is None:
                return
            changed = resource["state"] != state
            if node and resource.get("node") != node:
                resource["node"] = str(node)
                changed = True
            if changed:
                resource["state"] = state
                self._persist_resource(handle)

    def _persist_run(self, run_id: str) -> None:
        """Journal effectful executions only; queries change nothing a restart must know."""
        record = self._runs[run_id]
        if self._journal is None or not self._occupies(record):
            return
        result = record["result"]
        size = len(_canonical(result))
        if size > _JOURNAL_RESULT_BYTES:  # e.g. large stdout: keep its digest, not its bytes
            record = dict(record, result={"journal_omitted": True, "bytes": size,
                                          "sha256": hashlib.sha256(_canonical(result)).hexdigest()})
        self._journal.append({"type": "run", "record": record, "fingerprint": self._fingerprints.get(run_id)})

    def _persist_resource(self, handle: str) -> None:
        if self._journal is not None:
            self._journal.append({"type": "resource", "handle": handle, "data": self._resources[handle]})

    def _restore(self) -> None:
        for entry in self._journal.load():
            if entry.get("type") == "run":
                record = entry["record"]
                self._runs[record["run_id"]] = record
                self._fingerprints[record["run_id"]] = entry.get("fingerprint")
            elif entry.get("type") == "resource":
                self._resources[entry["handle"]] = entry["data"]
        for run_id, record in self._runs.items():
            self._cancel[run_id] = threading.Event()
            key = record["request"].get("idempotency_key")
            if key is not None and self._fingerprints.get(run_id):
                self._keys[key] = (self._fingerprints[run_id], run_id)
            if record["status"] not in profile.TERMINAL:
                # The process ended before the outcome was observed; never assume either way.
                record.update(status="unknown", updated_at=_now(), device_released=False,
                              error={"code": "execution_interrupted",
                                     "message": "runtime restarted before the outcome was observed", "details": {}})
                self._persist_run(run_id)
        for run_id in [r for r, record in self._runs.items() if record["status"] in profile.TERMINAL]:
            self._finish(run_id)


class RecordedChannel:
    """A ``SessionChannel`` whose commands are ``compute.exec`` records (``channel = session-…``)."""

    def __init__(self, proxy: "RuntimeBackend", handle: Handle, channel: SessionChannel):
        self._proxy, self._handle, self._channel = proxy, handle, channel
        self.channel_id = proxy.runtime.register_channel(str(handle), channel)

    def run(self, argv: list[str], timeout_s: int, **kwargs) -> ExecResult:
        if kwargs:  # e.g. stdin_text: not part of the profile; run directly
            return self._channel.run(argv, timeout_s, **kwargs)
        return profile.exec_result(self._proxy._call("compute.exec", {
            "handle": self._handle, "argv": list(argv), "env": {}, "timeout_s": timeout_s,
            "channel": self.channel_id}))

    def close(self) -> None:
        self._proxy.runtime.unregister_channel(self.channel_id)
        self._channel.close()

    def __getattr__(self, name: str):
        return getattr(self.__dict__["_channel"], name)


class RuntimeBackend:
    """The ``ComputeBackend`` interface over a ``ComputeDeviceRuntime``.

    Every call is an execution record of the device. Interactive byte streams
    (``open_channel``, ``open_ssh_tunnel``) stay in-process. Optional backend
    methods exist on the proxy only when the backend has them, because callers
    detect features with ``getattr``; methods outside the profile are delegated.
    """

    _OPTIONAL = frozenset({"agent_logs", "machine_entry", "attach_resource", "ssh_grant", "ssh_revoke",
                           "open_ssh_tunnel", "begin_execution", "lookup_execution", "observe_execution",
                           "cancel_execution", "prepare_workspace_restore", "install_platform_runtime",
                           "call_device_capability"})

    def __init__(self, runtime: ComputeDeviceRuntime):
        self.runtime = runtime
        self.backend = runtime.backend

    def _call(self, capability_id: str, arguments: Mapping) -> dict:
        try:
            return self.runtime.call(capability_id, arguments)
        except ProtocolError as exc:
            raise BackendError(f"{exc.code}: {exc.message}") from exc

    def supports(self, feature: str) -> bool:
        return bool(getattr(self.backend, "supports", lambda _: False)(feature))

    def capabilities(self):
        return self.backend.capabilities()

    def provision(self, req: ResolvedLease) -> Handle:
        return Handle(self._call("compute.provision", profile.lease_arguments(req))["handle"])

    def status(self, h: Handle) -> BackendState:
        return BackendState(self._call("compute.status", {"handle": h})["state"])

    def exec(self, h: Handle, argv: list[str], env: Mapping[str, str], timeout_s: int,
             *, inactivity_timeout_s: int = 0) -> ExecResult:
        """The device is in-process, so it carries the deadline to the real backend.

        This wrapper sits between the gateway and every backend, and it
        forwards ``capabilities()`` unchanged -- so refusing the deadline here
        would make ``exec_inactivity_bound`` unreachable for all of them. The
        argument is added to the recorded arguments only when a caller asked
        for it, which leaves every ordinary execution's record as it was.
        """
        arguments = {"handle": h, "argv": list(argv), "env": dict(env), "timeout_s": timeout_s}
        if int(inactivity_timeout_s or 0):
            arguments["inactivity_timeout_s"] = int(inactivity_timeout_s)
        return profile.exec_result(self._call("compute.exec", arguments))

    def copy_in(self, h: Handle, src: str, dst: str) -> None:
        self._call("compute.copy_in", {"handle": h, "src": str(src), "dst": str(dst)})

    def copy_out(self, h: Handle, src: str, dst: str) -> None:
        self._call("compute.copy_out", {"handle": h, "src": str(src), "dst": str(dst)})

    def logs(self, h: Handle, since: float | None = None) -> Iterator[str]:
        return iter(self._call("compute.logs", {"handle": h, "since": since})["lines"])

    def usage(self, h: Handle) -> Usage:
        return profile.usage(self._call("compute.usage", {"handle": h}))

    def destroy(self, h: Handle) -> DestroyReport:
        body = self._call("compute.release", {"handle": h})
        return DestroyReport(handle=h, usage=profile.usage(body["usage"]),
                             final_state=BackendState(body["final_state"]))

    def open_channel(self, h: Handle) -> SessionChannel:
        return RecordedChannel(self, h, self.backend.open_channel(h))

    # ------------------------------------------------- optional, when present
    def _agent_logs(self, h: Handle, since: float | None = None) -> Iterator[str]:
        return iter(self._call("compute.logs", {"handle": h, "since": since, "audience": "agent"})["lines"])

    def _machine_entry(self, h: Handle, lease_id: str = "") -> dict:
        return self._call("compute.session_entry", {"handle": h, "lease_id": lease_id})

    def _attach_resource(self, handle: str, resolved_sha256: str):
        body = self._call("compute.attach", {"handle": str(handle), "resolved_sha256": resolved_sha256})
        return ResourceAttachment(body["handle"], body["resolved_sha256"])

    def _prepare_workspace_restore(self, workspace, role) -> None:
        self._call("compute.workspace.restore", {"path": str(workspace), "role": Role(role).value})

    def _install_platform_runtime(self, h: Handle, archive: str, digest: str, destination: str) -> ExecResult:
        return profile.exec_result(self._call("compute.runtime.install", {
            "handle": h, "archive": str(archive), "sha256": digest, "destination": str(destination)}))

    def _ssh_grant(self, h: Handle, grant_id: str, public_key: str) -> dict:
        return self._call("compute.ssh_grant", {"handle": h, "grant_id": grant_id, "public_key": public_key})

    def _ssh_revoke(self, h: Handle, grant_id: str) -> str:
        return self._call("compute.ssh_revoke", {"handle": h, "grant_id": grant_id})["record"]

    def _call_device_capability(self, capability_id: str, arguments: Mapping) -> dict:
        return self._call(capability_id, arguments)

    def _open_ssh_tunnel(self, h: Handle):
        return self.backend.open_ssh_tunnel(h)

    def _begin_execution(self, resource, request):
        body = self._call("compute.execution_begin", {"handle": resource, **profile.execution_request_json(request)})
        return profile.execution_handle(body)

    def _lookup_execution(self, resource, request_id: str):
        body = self._call("compute.execution_lookup", {"handle": resource, "request_id": request_id})
        return None if body["execution"] is None else profile.execution_handle(body["execution"])

    def _observe_execution(self, resource, handle):
        return profile.execution_observation(self._call(
            "compute.execution_observe", {"handle": resource, **profile.execution_handle_json(handle)}))

    def _cancel_execution(self, resource, handle):
        return profile.execution_observation(self._call(
            "compute.execution_cancel", {"handle": resource, **profile.execution_handle_json(handle)}))

    def __getattr__(self, name: str):
        backend = self.__dict__.get("backend")
        if backend is None:
            raise AttributeError(name)
        if name in RuntimeBackend._OPTIONAL:
            if not callable(getattr(backend, name, None)):
                raise AttributeError(name)
            return getattr(self, "_" + name)
        return getattr(backend, name)
