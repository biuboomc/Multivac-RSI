"""SCP-Lab compute profile: descriptor conformance and the device runtime over LocalProcessBackend."""

from __future__ import annotations

import json
import threading
import time

import pytest

from multivac_rsi.compute import scp_profile as profile
from multivac_rsi.compute.backend import (
    BackendError,
    BackendObservationError,
    BackendState,
    NetworkMode,
    Policy,
    ResolvedLease,
    TransferCancelled,
)
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.device_runtime import ComputeDeviceRuntime, RuntimeBackend
from multivac_rsi.compute.lease import LeaseSpec, Requester, Role, new_lease_id
from multivac_rsi.compute.scp_profile import ProtocolError

# SCP-Lab v0.1 base objects, transcribed (required fields and closed roots only).
_UPSTREAM_DESCRIPTOR = {
    "type": "object", "additionalProperties": False,
    "required": ["schema_version", "device_id", "model_id", "device_class", "display_name", "backend_id",
                 "execution_mode", "descriptor_revision", "capabilities"],
    "properties": {
        "schema_version": {"const": "scp-lab.device-descriptor.v0.1"},
        "device_id": {"type": "string", "minLength": 1}, "model_id": {"type": "string"},
        "device_class": {"type": "string"}, "display_name": {"type": "string"},
        "backend_id": {"type": "string", "pattern": r"^[\w.]+:[\w.]+$"},
        "execution_mode": {"enum": ["schema_validation", "official_simulation", "mock", "hardware"]},
        "physical_execution": {"type": "boolean"}, "cancellation_supported": {"type": "boolean"},
        "provider": {"type": ["string", "null"]}, "configuration_version": {"type": ["string", "null"]},
        "state_schema": {"type": "object"}, "descriptor_revision": {"type": "string", "minLength": 1},
        "capabilities": {"type": "array", "items": {"$ref": "#/$defs/capability"}},
    },
    "$defs": {"capability": {
        "type": "object", "additionalProperties": False,
        "required": ["capability_id", "version", "description", "input_schema", "result_schema",
                     "completion_criteria", "access_level", "defaults_policy"],
        "properties": {
            "capability_id": {"type": "string"}, "version": {"const": "0.1.0"}, "description": {"type": "string"},
            "input_schema": {"type": "object"}, "result_schema": {"type": "object"},
            "completion_criteria": {"type": "string"}, "limitations": {"type": "array"},
            "access_level": {"enum": ["L1", "L2", "L3", "L4", "L5", None]},
            "defaults_policy": {"enum": ["not_applied", "backend_resolved"]},
        }}},
}
_UPSTREAM_STATE = {
    "type": "object", "additionalProperties": False,
    "required": ["schema_version", "device_id", "state", "reported_at", "available", "availability_message",
                 "observation", "active_run_id", "source", "scope"],
    "properties": {
        "schema_version": {"const": "scp-lab.device-state.v0.1"}, "device_id": {"type": "string"},
        "state": {"enum": ["idle", "busy", "unavailable", "needs_attention"]}, "reported_at": {"type": "string"},
        "available": {"type": "boolean"}, "availability_message": {"type": ["string", "null"]},
        "observation": {"type": "object", "required": ["values", "observed_at", "source", "kind"],
                        "properties": {"kind": {"enum": ["measured", "device_reported", "simulated", "declared"]}}},
        "active_run_id": {"type": ["string", "null"]}, "source": {"const": "local_execution_runtime"},
        "scope": {"const": "this_server_process"},
    },
}
_UPSTREAM_STATUS = ["accepted", "running", "cancel_requested", "succeeded", "failed", "cancelled", "unknown"]


def _lease(role=Role.ENV, env=None) -> ResolvedLease:
    return ResolvedLease(id=new_lease_id(), spec=LeaseSpec(role=role, image="python:3.11", timeout_s=60),
                         policy=Policy(network=NetworkMode.OPEN, env=env or {}), requester=Requester.HOST,
                         task_id="task", run_id="run")


@pytest.fixture
def backend(tmp_path):
    return LocalProcessBackend(tmp_path / "units")


@pytest.fixture
def runtime(backend):
    return ComputeDeviceRuntime("local-dev", backend, options={"root": "units", "api_key": "s3cret"})


def _request(runtime, capability_id, arguments, **extra):
    return {"device_id": runtime.device_id, "capability_id": capability_id, "arguments": arguments, **extra}


def _provision(runtime, **kwargs):
    return runtime.call("compute.provision", profile.lease_arguments(_lease(**kwargs)))["handle"]


# ------------------------------------------------------------------- descriptor
def test_descriptor_is_upstream_object_after_stripping_extensions(runtime):
    descriptor = runtime.describe()
    assert descriptor["profile"] == profile.PROFILE
    assert descriptor["device_class"] == "compute_backend"
    base = profile.strip_extensions(descriptor, "descriptor")
    assert base["execution_mode"] == "hardware"
    assert profile.validate(_UPSTREAM_DESCRIPTOR, base) == []
    ids = [item["capability_id"] for item in descriptor["capabilities"]]
    assert ids[:8] == ["compute.provision", "compute.status", "compute.exec", "compute.copy_in", "compute.copy_out",
                       "compute.logs", "compute.usage", "compute.release"]
    for capability in descriptor["capabilities"]:
        for name in ("input_schema", "result_schema"):
            json.dumps(capability[name])  # serialisable JSON Schema


def test_descriptor_follows_backend_declarations(runtime):
    by_id = {item["capability_id"]: item for item in runtime.describe()["capabilities"]}
    spec = by_id["compute.provision"]["input_schema"]["properties"]["spec"]
    assert spec["properties"]["gpu"]["maximum"] == 0
    policy = by_id["compute.provision"]["input_schema"]["properties"]["policy"]
    assert policy["properties"]["network"]["enum"] == ["open"]
    assert policy["properties"]["mounts"]["maxItems"] == 0
    assert by_id["compute.copy_in"]["cancellation_supported"] is True
    assert by_id["compute.status"]["occupies_device"] is False
    assert runtime.describe()["cancellation_supported"] is True


def test_descriptor_revision_excludes_secrets_and_tracks_options(backend):
    first = profile.descriptor_revision(backend, {"root": "a", "api_key": "x"})
    assert first == profile.descriptor_revision(backend, {"root": "a", "api_key": "y"})
    assert first != profile.descriptor_revision(backend, {"root": "b", "api_key": "x"})
    descriptor = profile.describe("d", backend, options={"ssh_identity": "/k", "root": "a"})
    assert "/k" not in json.dumps(descriptor)


def test_lease_arguments_round_trip():
    lease = _lease(env={"A": "1"})
    assert profile.resolved_lease(json.loads(json.dumps(profile.lease_arguments(lease)))) == lease


# --------------------------------------------------------------------- runtime
def test_lifecycle_records_every_call(runtime, tmp_path):
    handle = _provision(runtime)
    assert runtime.call("compute.status", {"handle": handle})["state"] in ("running", "starting")
    result = runtime.call("compute.exec", {"handle": handle, "argv": ["sh", "-c", "echo hi; exit 3"], "env": {},
                                           "timeout_s": 30})
    assert result["exit_code"] == 3 and result["stdout"].strip() == "hi"
    source = tmp_path / "in.txt"
    source.write_text("payload")
    runtime.call("compute.copy_in", {"handle": handle, "src": str(source), "dst": "work/in.txt"})
    out = tmp_path / "out"
    out.mkdir()
    runtime.call("compute.copy_out", {"handle": handle, "src": "work/in.txt", "dst": str(out)})
    assert (out / "in.txt").read_text() == "payload"
    released = runtime.call("compute.release", {"handle": handle})
    assert released["final_state"] == "gone" and released["resource_released"] is True
    state = runtime.state()
    assert state["state"] == "idle" and state["observation"]["values"]["unreleased_resources"] == []
    assert profile.validate(_UPSTREAM_STATE, profile.strip_extensions(state, "state")) == []
    records = [runtime.get(run_id) for run_id in list(runtime._runs)]
    assert [record["request"]["capability_id"] for record in records][:3] == [
        "compute.provision", "compute.status", "compute.exec"]
    assert all(record["status"] == "succeeded" and record["device_released"] for record in records)
    assert all(record["status"] in _UPSTREAM_STATUS for record in records)
    assert records[-1]["resource_released"] is True


def test_nonzero_exit_is_success_and_released_handle_is_unknown(runtime):
    handle = _provision(runtime)
    runtime.call("compute.release", {"handle": handle})
    with pytest.raises(ProtocolError) as caught:
        runtime.submit(_request(runtime, "compute.exec", {"handle": handle, "argv": ["true"], "env": {},
                                                          "timeout_s": 5}), trusted=True)
    assert caught.value.code == "unknown_resource"
    with pytest.raises(ProtocolError) as caught:
        runtime.submit(_request(runtime, "compute.status", {"handle": "never-made"}))
    assert caught.value.code == "unknown_resource"


def test_request_validation_errors(runtime):
    cases = [
        ({"device_id": "other", "capability_id": "compute.status", "arguments": {}}, "unknown_device"),
        (_request(runtime, "compute.teleport", {}), "unknown_capability"),
        (_request(runtime, "compute.status", {"handle": 3}), "invalid_arguments"),
        (_request(runtime, "compute.status", {"handle": "h"}, expected_descriptor_revision="old"),
         "descriptor_changed"),
        (dict(_request(runtime, "compute.status", {"handle": "h"}), extra=1), "invalid_arguments"),
    ]
    for request, code in cases:
        with pytest.raises(ProtocolError) as caught:
            runtime.submit(request, trusted=True)
        assert caught.value.code == code
    assert runtime._runs == {}


def test_trusted_fields_are_rejected_for_untrusted_callers(runtime):
    arguments = profile.lease_arguments(_lease())
    with pytest.raises(ProtocolError) as caught:
        runtime.submit(_request(runtime, "compute.provision", arguments))
    assert caught.value.code == "caller_not_trusted"
    assert set(caught.value.details["fields"]) == {"policy", "requester"}


def test_idempotency_returns_same_run_and_rejects_conflicts(runtime):
    arguments = profile.lease_arguments(_lease())
    first = runtime.submit(_request(runtime, "compute.provision", arguments, idempotency_key="k1"), trusted=True)
    again = runtime.submit(_request(runtime, "compute.provision", arguments, idempotency_key="k1"), trusted=True)
    assert again["run_id"] == first["run_id"]
    other = profile.lease_arguments(_lease())
    with pytest.raises(ProtocolError) as caught:
        runtime.submit(_request(runtime, "compute.provision", other, idempotency_key="k1"), trusted=True)
    assert caught.value.code == "idempotency_conflict"
    assert runtime.wait(first["run_id"], 30)["status"] == "succeeded"


def test_sensitive_env_values_never_enter_records_or_journal(backend, tmp_path):
    journal = tmp_path / "device.jsonl"
    runtime = ComputeDeviceRuntime("local-dev", backend, journal=journal)
    handle = runtime.call("compute.provision", profile.lease_arguments(_lease(env={"TOKEN": "hunter2"})))["handle"]
    result = runtime.call("compute.exec", {"handle": handle, "argv": ["sh", "-c", 'test ${#X_SECRET} -eq 9'],
                                           "env": {"X_SECRET": "swordfish"}, "timeout_s": 30})
    assert result["exit_code"] == 0  # the backend received the real value
    text = journal.read_text() + json.dumps([runtime.get(run_id) for run_id in runtime._runs])
    assert "hunter2" not in text and "swordfish" not in text
    exec_record = [runtime.get(r) for r in runtime._runs
                   if runtime.get(r)["request"]["capability_id"] == "compute.exec"][0]
    env = exec_record["request"]["arguments"]["env"]
    assert env["redacted"] is True and env["keys"] == ["X_SECRET"] and len(env["sha256"]) == 64


def test_concurrency_limit_counts_only_occupying_capabilities(backend):
    runtime = ComputeDeviceRuntime("local-dev", backend, max_concurrent_executions=1)
    handle = runtime.call("compute.provision", profile.lease_arguments(_lease()))["handle"]
    slow = runtime.submit(_request(runtime, "compute.exec", {"handle": handle, "argv": ["sleep", "1"], "env": {},
                                                             "timeout_s": 30}), trusted=True)
    assert runtime.state()["state"] == "busy"
    with pytest.raises(ProtocolError) as caught:
        runtime.submit(_request(runtime, "compute.exec", {"handle": handle, "argv": ["true"], "env": {},
                                                          "timeout_s": 30}), trusted=True)
    assert caught.value.code == "device_busy"
    assert runtime.call("compute.status", {"handle": handle})["state"]  # queries never occupy
    assert runtime.wait(slow["run_id"], 30)["status"] == "succeeded"
    assert runtime.state()["state"] == "idle"
    runtime.call("compute.release", {"handle": handle})


def test_journal_restart_marks_interrupted_runs_unknown(backend, tmp_path):
    journal = tmp_path / "device.jsonl"
    runtime = ComputeDeviceRuntime("local-dev", backend, journal=journal)
    handle = runtime.call("compute.provision", profile.lease_arguments(_lease()))["handle"]
    done = runtime.call("compute.status", {"handle": handle})
    assert done
    pending = runtime.submit(_request(runtime, "compute.exec", {"handle": handle, "argv": ["sleep", "2"], "env": {},
                                                                "timeout_s": 30}, idempotency_key="exec-1"),
                             trusted=True)
    time.sleep(0.2)
    restarted = ComputeDeviceRuntime("local-dev", backend, journal=journal)  # the old process is gone
    record = restarted.get(pending["run_id"])
    assert record["status"] == "unknown" and record["error"]["code"] == "execution_interrupted"
    assert record["device_released"] is False
    state = restarted.state()
    assert state["state"] == "needs_attention" and state["durability"] == "durable_journal"
    assert state["active_run_id"] == pending["run_id"]
    assert profile.validate(_UPSTREAM_STATE, profile.strip_extensions(state, "state")) == []
    assert handle in state["observation"]["values"]["unreleased_resources"]
    again = restarted.submit(_request(restarted, "compute.exec", {"handle": handle, "argv": ["sleep", "2"],
                                                                  "env": {}, "timeout_s": 30},
                                      idempotency_key="exec-1"), trusted=True)
    assert again["run_id"] == pending["run_id"]  # a retry never re-runs an unknown outcome
    runtime.wait(pending["run_id"], 30)
    restarted.call("compute.release", {"handle": handle})


def test_journal_ignores_torn_last_line(backend, tmp_path):
    journal = tmp_path / "device.jsonl"
    runtime = ComputeDeviceRuntime("local-dev", backend, journal=journal)
    _provision(runtime)
    with journal.open("ab") as handle:
        handle.write(b'{"type": "run", "rec')
    assert len(ComputeDeviceRuntime("local-dev", backend, journal=journal)._runs) == 1


def test_copy_reports_progress_and_cancels_cleanly(runtime, tmp_path, monkeypatch):
    import multivac_rsi.compute.backends.local as local

    monkeypatch.setattr(local, "_CHUNK", 1024)
    handle = _provision(runtime)
    source = tmp_path / "big"
    source.mkdir()
    for index in range(4):
        (source / f"part{index}").write_bytes(b"x" * 8192)
    runtime.call("compute.copy_in", {"handle": handle, "src": str(source), "dst": "big"})
    copied = [runtime.get(r) for r in runtime._runs if runtime.get(r)["request"]["capability_id"] == "compute.copy_in"]
    assert copied[0]["progress"] == {"bytes_done": 32768, "bytes_total": 32768}
    assert copied[0]["completion_evidence"]["kind"] == "transfer_complete"

    gate = threading.Event()
    real = local._copy_tree

    def slow_copy(src, dst, control):
        def progress(done, total):
            control_progress(done, total)
            gate.wait(5)
        control_progress = control.progress
        control.progress = progress
        return real(src, dst, control)

    monkeypatch.setattr(local, "_copy_tree", slow_copy)
    out = tmp_path / "out"
    out.mkdir()
    running = runtime.submit(_request(runtime, "compute.copy_out", {"handle": handle, "src": "big",
                                                                    "dst": str(out)}), trusted=True)
    for _ in range(100):
        if runtime.get(running["run_id"])["progress"]:
            break
        time.sleep(0.02)
    assert runtime.cancel(running["run_id"])["status"] == "cancel_requested"
    gate.set()
    record = runtime.wait(running["run_id"], 30)
    assert record["status"] == "cancelled" and record["device_released"] is True
    assert not (out / "big").exists()
    with pytest.raises(ProtocolError) as caught:
        status = runtime.submit(_request(runtime, "compute.status", {"handle": handle}), trusted=True)
        runtime.cancel(status["run_id"])
    assert caught.value.code == "cancellation_unsupported"
    runtime.call("compute.release", {"handle": handle})


class _FlakyBackend(LocalProcessBackend):
    observe_fails = False

    def status(self, h):
        if self.observe_fails:
            raise BackendObservationError("scheduler unreachable")
        return super().status(h)

    def exec(self, h, argv, env, timeout_s):
        if self.observe_fails:
            raise BackendObservationError("lost connection after submit")
        return super().exec(h, argv, env, timeout_s)


def test_observation_errors_fail_queries_and_leave_effects_unknown(tmp_path):
    backend = _FlakyBackend(tmp_path / "units")
    runtime = ComputeDeviceRuntime("flaky", backend)
    handle = _provision(runtime)
    backend.observe_fails = True
    with pytest.raises(BackendObservationError):
        runtime.call("compute.status", {"handle": handle})
    assert runtime.state()["state"] == "unavailable"
    with pytest.raises(BackendObservationError):
        runtime.call("compute.exec", {"handle": handle, "argv": ["true"], "env": {}, "timeout_s": 5})
    records = [runtime.get(r) for r in runtime._runs]
    assert [(r["status"], r["error"]["code"]) for r in records[1:]] == [
        ("failed", "observation_unavailable"), ("unknown", "observation_unavailable")]
    assert runtime.state()["state"] == "needs_attention"
    backend.observe_fails = False
    runtime.call("compute.release", {"handle": handle})


def test_runtime_backend_is_a_drop_in_compute_backend(backend, tmp_path):
    proxy = RuntimeBackend(ComputeDeviceRuntime("local-dev", backend))
    lease = _lease()
    handle = proxy.provision(lease)
    assert proxy.status(handle) in (BackendState.RUNNING, BackendState.STARTING)
    assert proxy.exec(handle, ["sh", "-c", "echo ok"], {}, 30).stdout.strip() == "ok"
    with pytest.raises(FileNotFoundError):
        proxy.copy_out(handle, "missing", str(tmp_path))
    with pytest.raises(BackendError, match="unknown_resource"):
        proxy.exec("nope", ["true"], {}, 5)
    report = proxy.destroy(handle)
    assert report.final_state is BackendState.GONE and report.handle == handle
    assert proxy.capabilities() == backend.capabilities()
    with pytest.raises(TransferCancelled):
        raise TransferCancelled("type is exported")
