"""PR 2 acceptance & negative tests for Logical Devices (docs/RFC_LOGICAL_DEVICES.md §4.1, §5, §7)."""
from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any, Mapping

import pytest

from conftest import make_task
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.budget import LedgerKind
from multivac_rsi.compute.lease import LeaseSpec, Requester, Role
from multivac_rsi.host import Host
from multivac_rsi.logical_devices import (
    ArtifactPublisher,
    DESCRIPTOR_SCHEMA,
    DeviceAccessError,
    DeviceConfigError,
    DeviceConflictError,
    EXECUTION_SCHEMA,
    ExecutionRecord,
    LogicalDeviceAction,
    LogicalDeviceRegistry,
    ObservationBindingRule,
    OperationJournal,
    OperationRef,
    STATE_SCHEMA,
    derive_audience,
    discover_observation_sources,
    resolve_bindings,
)
from multivac_rsi.observation.sealing import sealed_digests


class _CountingDevice:
    """Test logical device with configurable submit behavior, delay, lookup, and publish candidates."""

    def __init__(
        self,
        *,
        device_id: str = "worker_dev",
        delay_s: float = 0.0,
        lease_refs: tuple[str, ...] = (),
        publish_candidates: tuple[Mapping[str, Any], ...] = (),
        observation_sources: tuple[str, ...] = ("rollout_bundle",),
    ) -> None:
        self.device_id = device_id
        self.delay_s = delay_s
        self.lease_refs = lease_refs
        self.publish_candidates = publish_candidates
        self.observation_sources = observation_sources
        self.submit_calls = 0
        self.lookup_calls = 0
        self._lock = threading.Lock()
        self.entered = threading.Event()
        self.release = threading.Event()
        self.release.set()
        self.ops: dict[str, OperationRef] = {}

    def describe(self) -> Mapping[str, Any]:
        return {
            "schema_version": DESCRIPTOR_SCHEMA,
            "device_id": self.device_id,
            "device_class": "dataset",
            "capabilities": [
                {
                    "capability_id": "work.run",
                    "version": "1",
                    "family": "collect",
                    "access_modes": ["managed"],
                    "audiences": ["outer_agent", "inner_model"],
                    "splits": ["practice"],
                    "limits": {"max_items": 10},
                    "observation_sources": list(self.observation_sources),
                    "completion_criteria": "returns summary ref",
                    "input_schema": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {"payload": {"type": "string"}},
                        "required": ["payload"],
                    },
                    "result_schema": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {"summary": {"type": "string"}},
                        "required": ["summary"],
                    },
                }
            ],
        }

    def state(self) -> Mapping[str, Any]:
        return {"schema_version": STATE_SCHEMA, "device_id": self.device_id, "status": "ready"}

    def submit(self, ctx, capability_id: str, arguments: Mapping[str, Any]) -> OperationRef:
        with self._lock:
            self.submit_calls += 1
        self.entered.set()
        self.release.wait(timeout=5.0)
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        ref = OperationRef(
            operation_id=ctx.operation_id,
            status="succeeded",
            result={"summary": f"done:{ctx.operation_id}"},
            lease_refs=self.lease_refs,
            publish_candidates=self.publish_candidates,
        )
        with self._lock:
            self.ops[ctx.operation_id] = ref
        return ref

    def lookup(self, ctx, operation_id: str) -> OperationRef:
        with self._lock:
            self.lookup_calls += 1
            if operation_id in self.ops:
                return self.ops[operation_id]
        return OperationRef(
            operation_id=operation_id,
            status="succeeded",
            result={"summary": f"reconciled:{operation_id}"},
        )

    def close(self) -> None:
        return None


class _SingleProvider:
    def __init__(self, device: _CountingDevice) -> None:
        self._device = device

    def members(self) -> Mapping[str, Mapping[str, Any]]:
        return {"default": {"device_class": "dataset"}}

    def open(self, member: str, options: Mapping[str, Any]):
        return self._device


def _bind_counting(device: _CountingDevice, *, device_id: str = "worker_dev", audience: str = "outer_agent"):
    reg = LogicalDeviceRegistry(load_entry_points=False)
    reg.register("counting", _SingleProvider(device))
    return resolve_bindings(
        [
            {
                "device_id": device_id,
                "provider": "counting",
                "grants": [
                    {
                        "capability_id": "work.run",
                        "mode": "managed",
                        "audience": audience,
                        "split": "practice",
                    }
                ],
            }
        ],
        registry=reg,
    )


def test_concurrent_double_submission_executes_once_and_conflicts_on_diff_args(tmp_path):
    dev = _CountingDevice()
    dev.release.clear()  # Hold thread 1 inside submit() so thread 2 races concurrently
    bound = _bind_counting(dev)
    action = LogicalDeviceAction(bound, run_id="run-conc", journal_dir=tmp_path / "ctrl")
    rev = action.call("describe", {"device_id": "worker_dev"})["descriptor_revision"]

    results: list[dict[str, Any]] = []
    errors: list[BaseException] = []

    def _submit_same():
        try:
            res = action.call(
                "call",
                {
                    "device_id": "worker_dev",
                    "capability_id": "work.run",
                    "expected_descriptor_revision": rev,
                    "request_id": "req-dup-1",
                    "arguments": {"payload": "secret-input-arg-xyz"},
                },
            )
            results.append(res)
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_submit_same)
    t1.start()
    assert dev.entered.wait(timeout=3.0)

    # Start second concurrent thread with identical request_id + args while t1 is still inside submit()
    t2 = threading.Thread(target=_submit_same)
    t2.start()

    # Concurrently, a third call with SAME request_id and DIFFERENT args must fail immediately with conflict
    with pytest.raises(DeviceConflictError) as conflict_exc:
        action.call(
            "call",
            {
                "device_id": "worker_dev",
                "capability_id": "work.run",
                "expected_descriptor_revision": rev,
                "request_id": "req-dup-1",
                "arguments": {"payload": "different-intent"},
            },
        )
    assert conflict_exc.value.code == "request_id_conflict"

    # Let t1 finish; both t1 and t2 must get the exact same operation_id and submit() ran strictly ONCE
    dev.release.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert not errors
    assert len(results) == 2
    assert dev.submit_calls == 1
    assert results[0]["operation_id"] == results[1]["operation_id"]
    assert results[0]["result"] == results[1]["result"]

    # Raw input argument must NOT appear anywhere in persisted ops or audit journals (RFC §4.1)
    ops_raw = action.ops_journal_path.read_text(encoding="utf-8")
    audit_raw = action.audit_journal_path.read_text(encoding="utf-8")
    assert "secret-input-arg-xyz" not in ops_raw
    assert "secret-input-arg-xyz" not in audit_raw
    entries = [json.loads(line) for line in ops_raw.splitlines() if line.strip()]
    assert entries[-1]["schema_version"] == EXECUTION_SCHEMA
    assert entries[-1]["platform_run_id"] == "run-conc"
    assert entries[-1]["execution_run_id"].startswith("exec-")
    assert entries[-1]["operation_id"] != entries[-1]["execution_run_id"]


def test_restart_recovery_never_redispatches_and_reconciles_unknown_via_state(tmp_path):
    journal_dir = tmp_path / "ctrl"

    # 1. Completed operation survives restart without re-dispatching
    dev1 = _CountingDevice()
    bound1 = _bind_counting(dev1)
    action1 = LogicalDeviceAction(bound1, run_id="run-restart", journal_dir=journal_dir)
    rev = action1.call("describe", {"device_id": "worker_dev"})["descriptor_revision"]
    first = action1.call(
        "call",
        {
            "device_id": "worker_dev",
            "capability_id": "work.run",
            "expected_descriptor_revision": rev,
            "request_id": "req-done",
            "arguments": {"payload": "hello"},
        },
    )
    assert dev1.submit_calls == 1

    # Simulate a crash mid-flight for a second operation by writing an accepted record directly to DeviceJournal
    j = OperationJournal(journal_dir)
    from multivac_rsi.logical_devices.contracts import sha256_canonical

    crash_fp = sha256_canonical({
        "capability_id": "work.run",
        "version": "1",
        "descriptor_revision": rev,
        "arguments": {"payload": "in-flight"},
        "frozen_input_digest": "",
    })
    j.append_operation(
        ExecutionRecord(
            operation_id="op-crashed-1",
            execution_run_id="exec-crashed-1",
            platform_run_id="run-restart",
            layer=0,
            audience="outer_agent",
            device_id="worker_dev",
            capability_id="work.run",
            version="1",
            descriptor_revision=rev,
            request_id="req-crashed",
            fingerprint=crash_fp,
            status="running",
        )
    )

    # 2. Restart: new LogicalDeviceAction on same journal_dir
    dev2 = _CountingDevice()
    bound2 = _bind_counting(dev2)
    action2 = LogicalDeviceAction(bound2, run_id="run-restart", journal_dir=journal_dir)

    # Retry completed request -> cached result, ZERO new submit calls!
    replay_done = action2.call(
        "call",
        {
            "device_id": "worker_dev",
            "capability_id": "work.run",
            "expected_descriptor_revision": rev,
            "request_id": "req-done",
            "arguments": {"payload": "hello"},
        },
    )
    assert replay_done["operation_id"] == first["operation_id"]
    assert replay_done["status"] == "succeeded"
    assert dev2.submit_calls == 0

    # Retry interrupted request -> status == unknown, ZERO new submit calls (blocks blind re-dispatch!)
    replay_crash = action2.call(
        "call",
        {
            "device_id": "worker_dev",
            "capability_id": "work.run",
            "expected_descriptor_revision": rev,
            "request_id": "req-crashed",
            "arguments": {"payload": "in-flight"},
        },
    )
    assert replay_crash["operation_id"] == "op-crashed-1"
    assert replay_crash["status"] == "unknown"
    assert dev2.submit_calls == 0

    # Reconcile via device.state(operation_id=...) -> queries lookup() and recovers final state
    reconciled = action2.call("state", {"device_id": "worker_dev", "operation_id": "op-crashed-1"})
    assert dev2.lookup_calls == 1
    assert reconciled["status"] == "succeeded"
    assert reconciled["result"] == {"summary": "reconciled:op-crashed-1"}

    # Cross-audience read of that operation does NOT leak existence
    with pytest.raises(DeviceAccessError) as denied:
        action2.call("state", {"device_id": "worker_dev", "operation_id": "op-crashed-1"}, audience="inner_model")
    assert denied.value.code == "not_available"


def test_monitor_integration_and_single_lease_settlement(tmp_path):
    run_dir = tmp_path / "run-mon"
    task = make_task(strict=False, train_gpu=0)
    host = Host.create(task, LocalProcessBackend(tmp_path / "units"), run_dir)
    try:
        host.start_agent_gate(listen_tcp="")

        # Acquire one real compute lease through PolicyGateway
        lease = host.gateway.request(
            LeaseSpec(role=Role.TRAIN, image="local", timeout_s=60, gpu=0, cpu=1.0, mem_gb=1),
            Requester.AGENT,
        )
        assert len(host.gateway.monitor_snapshot()) == 1
        assert len(host.budget.ledger.of_kind(LedgerKind.LEASE)) == 0

        # Bind logical device whose operation references that existing lease
        dev = _CountingDevice(lease_refs=(lease,))
        bound = _bind_counting(dev)
        host.bind_devices(bound)

        desc = host._agent_gate._handler.handle({"op": "device.describe", "device_id": "worker_dev"})
        rev = desc["result"]["descriptor_revision"]
        res = host._agent_gate._handler.handle({
            "op": "device.call",
            "device_id": "worker_dev",
            "capability_id": "work.run",
            "expected_descriptor_revision": rev,
            "request_id": "mon-req-1",
            "arguments": {"payload": "super-secret-raw-arg"},
        })
        assert res["ok"] is True
        assert res["result"]["lease_refs"] == [lease]

        # Single settlement: device.call added ZERO extra leases or ledger entries; release settles ONCE
        assert len(host.gateway.monitor_snapshot()) == 1
        assert len(host.budget.ledger.of_kind(LedgerKind.LEASE)) == 0
        host.gateway.release(lease, Requester.AGENT)
        assert len(host.budget.ledger.of_kind(LedgerKind.LEASE)) == 1

        # Monitor trajectory recorded sanitized logical_device_op events without leaking raw args
        traj_path = run_dir / "monitor_trajectory.jsonl"
        assert traj_path.is_file()
        traj_text = traj_path.read_text(encoding="utf-8")
        assert "logical_device_op" in traj_text
        assert lease in traj_text
        assert "super-secret-raw-arg" not in traj_text
    finally:
        host.close()


def test_observation_discovery_and_controlled_artifact_publication(tmp_path):
    # 1. Derived audience is strictly the intersection of input audiences (RFC §5.3)
    assert derive_audience([{"outer_agent", "inner_model"}, {"inner_model"}]) == frozenset({"inner_model"})
    assert derive_audience([{"outer_agent"}, {"inner_model"}]) == frozenset()

    # 2. step_request / session_inline cannot be granted to outer_agent (RFC §5.1)
    with pytest.raises(DeviceConfigError):
        ObservationBindingRule(
            source_id="screen",
            device_id="desktop",
            capability_id="desktop.collect",
            modality="image",
            delivery="step_request",
            allowed_audiences=frozenset({"outer_agent"}),
            allowed_splits=frozenset({"practice"}),
        )

    # 3. Discovery lists declared sources as published=False and NEVER auto-publishes
    pub_root = tmp_path / "pub_root"
    pub_root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("outside-secret", encoding="utf-8")
    sealed_dir = tmp_path / "sealed"
    sealed_dir.mkdir()
    sealed_file = sealed_dir / "heldout.txt"
    sealed_file.write_text("HELD_OUT_BYTES_999", encoding="utf-8")
    sealed_set = sealed_digests([sealed_dir])

    good_file = pub_root / "traj.json"
    good_file.write_text('{"steps": 3}', encoding="utf-8")
    copied_sealed = pub_root / "renamed_heldout.json"
    copied_sealed.write_text("HELD_OUT_BYTES_999", encoding="utf-8")  # same bytes as sealed!
    symlink_file = pub_root / "link.json"
    symlink_file.symlink_to(outside)

    rule = ObservationBindingRule(
        source_id="rollout_bundle",
        device_id="worker_dev",
        capability_id="work.run",
        modality="text",
        delivery="workspace_file",
        allowed_audiences=frozenset({"outer_agent"}),
        allowed_splits=frozenset({"practice"}),
        allowed_extensions=frozenset({".json"}),
        max_bytes=1024,
    )
    publisher = ArtifactPublisher(
        allowed_roots=[pub_root],
        rules=[rule],
        sealed_digests=sealed_set,
        platform_run_id="run-pub",
    )

    dev_ok = _CountingDevice(
        publish_candidates=({"source_id": "rollout_bundle", "path": str(good_file), "name": "traj.json"},),
    )
    bound_ok = _bind_counting(dev_ok)
    discovered = discover_observation_sources(bound_ok)
    assert len(discovered) == 1 and discovered[0]["source_id"] == "rollout_bundle" and discovered[0]["published"] is False

    action_ok = LogicalDeviceAction(
        bound_ok, run_id="run-pub", journal_dir=tmp_path / "ctrl-ok", publisher=publisher
    )
    rev = action_ok.call("describe", {"device_id": "worker_dev"})["descriptor_revision"]
    res_ok = action_ok.call(
        "call",
        {
            "device_id": "worker_dev",
            "capability_id": "work.run",
            "expected_descriptor_revision": rev,
            "request_id": "pub-ok-1",
            "arguments": {"payload": "go"},
        },
    )
    assert res_ok["status"] == "succeeded"
    assert len(res_ok["artifact_refs"]) == 1
    art_ref = res_ok["artifact_refs"][0]

    # Authorized read succeeds; cross-audience & cross-run reads fail uniformly with not_available
    info = publisher.read_artifact(art_ref, audience="outer_agent", platform_run_id="run-pub")
    assert info["name"] == "traj.json" and info["source_id"] == "rollout_bundle"
    with pytest.raises(DeviceAccessError) as e_aud:
        publisher.read_artifact(art_ref, audience="inner_model", platform_run_id="run-pub")
    assert e_aud.value.code == "not_available"
    with pytest.raises(DeviceAccessError) as e_run:
        publisher.read_artifact(art_ref, audience="outer_agent", platform_run_id="other-run")
    assert e_run.value.code == "not_available"

    # Direct negative checks on symlink & path escape
    with pytest.raises(DeviceAccessError) as e_sym:
        publisher.publish(
            operation_id="op-x", device_id="worker_dev", capability_id="work.run",
            source_id="rollout_bundle", split="practice", audience="outer_agent", file_path=symlink_file,
        )
    assert e_sym.value.code == "publication_rejected"
    with pytest.raises(DeviceAccessError) as e_esc:
        publisher.publish(
            operation_id="op-x", device_id="worker_dev", capability_id="work.run",
            source_id="rollout_bundle", split="practice", audience="outer_agent", file_path=outside,
        )
    assert e_esc.value.code == "publication_rejected"

    # 4. Execution succeeds but sealed artifact publication is rejected:
    #    retains Host-private receipt, returns publication_rejected, and retrying does NOT re-run submit()!
    dev_sealed = _CountingDevice(
        publish_candidates=({"source_id": "rollout_bundle", "path": str(copied_sealed), "name": "copy.json"},),
    )
    bound_sealed = _bind_counting(dev_sealed)
    ctrl_rej = tmp_path / "ctrl-rej"
    action_rej = LogicalDeviceAction(bound_sealed, run_id="run-pub", journal_dir=ctrl_rej, publisher=publisher)
    rev_s = action_rej.call("describe", {"device_id": "worker_dev"})["descriptor_revision"]

    with pytest.raises(DeviceAccessError) as pub_rej:
        action_rej.call(
            "call",
            {
                "device_id": "worker_dev",
                "capability_id": "work.run",
                "expected_descriptor_revision": rev_s,
                "request_id": "pub-sealed-1",
                "arguments": {"payload": "go"},
            },
        )
    assert pub_rej.value.code == "publication_rejected"
    assert dev_sealed.submit_calls == 1

    # Host private receipt was persisted!
    priv = OperationJournal(ctrl_rej).load_private_receipts()
    assert len(priv) == 1 and priv[0]["event"] == "publication_rejected" and priv[0]["execution_status"] == "succeeded"

    # Retrying same request_id still returns publication_rejected WITHOUT re-executing submit()
    with pytest.raises(DeviceAccessError) as pub_rej2:
        action_rej.call(
            "call",
            {
                "device_id": "worker_dev",
                "capability_id": "work.run",
                "expected_descriptor_revision": rev_s,
                "request_id": "pub-sealed-1",
                "arguments": {"payload": "go"},
            },
        )
    assert pub_rej2.value.code == "publication_rejected"
    assert dev_sealed.submit_calls == 1
