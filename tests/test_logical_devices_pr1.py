"""PR 1 acceptance & negative tests for Logical Devices (docs/RFC_LOGICAL_DEVICES.md §7)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import pytest

from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.host import Host
from multivac_rsi.logical_devices import (
    ComputeStatusDeviceProvider,
    DESCRIPTOR_SCHEMA,
    DeviceAccessError,
    DeviceConfigError,
    DeviceConflictError,
    DeviceValidationError,
    LogicalDeviceAction,
    LogicalDeviceRegistry,
    OperationRef,
    ReadOnlyDatasetProvider,
    STATE_SCHEMA,
    resolve_bindings,
    validate_schema_definition,
)
from conftest import make_task
from multivac_rsi.run_config import RunConfig


def _make_host(tmp_path: Path, name: str = "demo-run", *, resume: bool = False) -> Host:
    run_dir = tmp_path / name
    task = make_task(strict=False, train_gpu=0)
    return Host.create(task, LocalProcessBackend(tmp_path / f"{name}-units"), run_dir, resume=resume)


def _sample_dataset() -> dict[str, Any]:
    return {
        "description": "Published practice dataset",
        "allowed_splits": ["practice", "dev"],
        "samples": {
            "sample-7": {"artifact_ref": "artifact-007", "split": "practice", "summary": "Practice sample 7"},
            "held-1": {"artifact_ref": "artifact-held", "split": "heldout", "summary": "Should not be readable"},
        },
    }


def _gate_call(host: Host, req: Mapping[str, Any]) -> dict[str, Any]:
    assert host._agent_gate is not None
    return host._agent_gate._handler.handle(dict(req))


# ------------------------------------------------------------------ 1. Lease-free dataset + Compute restricted view

def test_pr1_dataset_and_compute_share_discovery_gate_and_audit(tmp_path):
    host = _make_host(tmp_path)
    try:
        host.start_agent_gate(listen_tcp="")
        registry = LogicalDeviceRegistry(load_entry_points=False)
        registry.register("practice_ds", ReadOnlyDatasetProvider({"alpha": _sample_dataset()}))
        registry.register("bound_compute", ComputeStatusDeviceProvider())

        bound = resolve_bindings(
            [
                {
                    "device_id": "practice",
                    "provider": "practice_ds",
                    "grants": [
                        {
                            "capability_id": "dataset.read",
                            "mode": "managed",
                            "audience": "outer_agent",
                            "split": "practice",
                        }
                    ],
                },
                {
                    "device_id": "compute",
                    "provider": "bound_compute",
                    "grants": [
                        {
                            "capability_id": "compute.status",
                            "mode": "managed",
                            "audience": "outer_agent",
                            "split": "runtime",
                        },
                        {
                            "capability_id": "compute.execute",
                            "mode": "leased",
                            "audience": "outer_agent",
                            "split": "runtime",
                        },
                    ],
                },
            ],
            registry=registry,
            host_services={"gateway": host.gateway},
        )
        host.bind_devices(bound)

        # 1. device.list returns both bound devices (zero compute leases allocated!)
        listed = _gate_call(host, {"op": "device.list"})
        assert listed["ok"] is True
        ids = [d["device_id"] for d in listed["result"]["devices"]]
        assert ids == ["compute", "practice"]
        assert host.gateway.monitor_snapshot() == []

        # 2. device.describe projects only authorized capabilities and strips trusted-only fields
        desc_ds = _gate_call(host, {"op": "device.describe", "device_id": "practice"})
        assert desc_ds["ok"] is True
        rev_ds = desc_ds["result"]["descriptor_revision"]
        cap_ds = desc_ds["result"]["capabilities"][0]
        assert cap_ds["capability_id"] == "dataset.read"
        assert "internal_override" not in cap_ds["input_schema"]["properties"]

        # 3. device.call succeeds lease-free for dataset.read
        call_ds = _gate_call(host, {
            "op": "device.call",
            "device_id": "practice",
            "capability_id": "dataset.read",
            "expected_descriptor_revision": rev_ds,
            "request_id": "read-007",
            "arguments": {"sample_id": "sample-7"},
        })
        assert call_ds["ok"] is True
        assert call_ds["result"]["status"] == "succeeded"
        assert call_ds["result"]["result"]["artifact_ref"] == "artifact-007"
        op_id = call_ds["result"]["operation_id"]

        # 4. device.state returns restricted device state & operation lookup
        st_dev = _gate_call(host, {"op": "device.state", "device_id": "practice"})
        assert st_dev["ok"] is True and st_dev["result"]["schema_version"] == STATE_SCHEMA
        st_op = _gate_call(host, {"op": "device.state", "device_id": "practice", "operation_id": op_id})
        assert st_op["ok"] is True and st_op["result"]["result"]["artifact_ref"] == "artifact-007"

        # 5. Compute restricted view exposes status via device.call, refuses leased compute.execute via device.call
        desc_c = _gate_call(host, {"op": "device.describe", "device_id": "compute"})
        assert desc_c["ok"] is True
        rev_c = desc_c["result"]["descriptor_revision"]
        dumped_desc = json.dumps(desc_c["result"])
        assert str(tmp_path) not in dumped_desc  # no host path leaked
        assert "trusted" not in dumped_desc

        call_c_status = _gate_call(host, {
            "op": "device.call",
            "device_id": "compute",
            "capability_id": "compute.status",
            "expected_descriptor_revision": rev_c,
            "request_id": "cstat-1",
            "arguments": {},
        })
        assert call_c_status["ok"] is True
        assert call_c_status["result"]["result"]["active_leases"] == 0

        call_c_exec = _gate_call(host, {
            "op": "device.call",
            "device_id": "compute",
            "capability_id": "compute.execute",
            "expected_descriptor_revision": rev_c,
            "request_id": "cexec-1",
            "arguments": {},
        })
        assert call_c_exec["ok"] is False
        assert call_c_exec["error"]["code"] == "wrong_access_mode"
        assert "lease.request" in call_c_exec["error"]["message"]
        assert host.gateway.monitor_snapshot() == []  # never auto-allocates a lease!

        # 6. Binding summary & audit log written under control/
        assert (host.run_dir / "control" / "logical_devices.json").is_file()
        assert (host.run_dir / "control" / "logical_device_audit.jsonl").is_file()

        # 7. Closing bound devices does NOT break shared gateway
        bound.close()
        bound.close()  # idempotent
        assert host.gateway.monitor_snapshot() == []
    finally:
        host.close()


# ------------------------------------------------------------------ 2. Component vs Collection equivalence & strictness

def test_component_and_collection_produce_identical_result_for_same_member():
    reg = LogicalDeviceRegistry(load_entry_points=False)
    reg.register("single_ds", ReadOnlyDatasetProvider({"alpha": _sample_dataset()}))
    reg.register("multi_ds", ReadOnlyDatasetProvider({"alpha": _sample_dataset(), "beta": _sample_dataset()}))

    # Collection without explicit member is refused at startup
    with pytest.raises(DeviceConfigError) as exc_info:
        resolve_bindings(
            [{
                "device_id": "ds",
                "provider": "multi_ds",
                "grants": [{"capability_id": "dataset.read", "mode": "managed", "audience": "outer_agent", "split": "practice"}],
            }],
            registry=reg,
        )
    assert exc_info.value.code == "member_required"

    # Unknown member is refused at startup
    with pytest.raises(DeviceConfigError) as exc_info2:
        resolve_bindings(
            [{
                "device_id": "ds",
                "provider": "multi_ds",
                "member": "does_not_exist",
                "grants": [{"capability_id": "dataset.read", "mode": "managed", "audience": "outer_agent", "split": "practice"}],
            }],
            registry=reg,
        )
    assert exc_info2.value.code == "unknown_member"

    # Same member selected as Component (omitted member) vs Collection (member="alpha") matches identically
    b_single = resolve_bindings(
        [{
            "device_id": "ds",
            "provider": "single_ds",
            "grants": [{"capability_id": "dataset.read", "mode": "managed", "audience": "outer_agent", "split": "practice"}],
        }],
        registry=reg,
    )
    b_multi = resolve_bindings(
        [{
            "device_id": "ds",
            "provider": "multi_ds",
            "member": "alpha",
            "grants": [{"capability_id": "dataset.read", "mode": "managed", "audience": "outer_agent", "split": "practice"}],
        }],
        registry=reg,
    )
    act_single = LogicalDeviceAction(b_single, run_id="r1")
    act_multi = LogicalDeviceAction(b_multi, run_id="r1")

    d1 = act_single.call("describe", {"device_id": "ds"})
    d2 = act_multi.call("describe", {"device_id": "ds"})
    assert d1 == d2

    r1 = act_single.call("call", {
        "device_id": "ds", "capability_id": "dataset.read",
        "expected_descriptor_revision": d1["descriptor_revision"],
        "request_id": "req-1", "arguments": {"sample_id": "sample-7"},
    })
    r2 = act_multi.call("call", {
        "device_id": "ds", "capability_id": "dataset.read",
        "expected_descriptor_revision": d2["descriptor_revision"],
        "request_id": "req-1", "arguments": {"sample_id": "sample-7"},
    })
    assert r1["result"] == r2["result"] == {"artifact_ref": "artifact-007", "sample_id": "sample-7", "split": "practice", "summary": "Practice sample 7"}


# ------------------------------------------------------------------ 3. Security, schema, revision, idempotency, & policy denials

def test_security_rejections_and_idempotency(tmp_path):
    reg = LogicalDeviceRegistry(load_entry_points=False)
    reg.register("ds", ReadOnlyDatasetProvider({"alpha": _sample_dataset()}))

    # Duplicate provider rejected
    with pytest.raises(DeviceConfigError) as dup_p:
        reg.register("ds", ReadOnlyDatasetProvider({"alpha": _sample_dataset()}))
    assert dup_p.value.code == "duplicate_provider"

    # Duplicate device_id rejected
    with pytest.raises(DeviceConfigError) as dup_d:
        resolve_bindings(
            [
                {"device_id": "same", "provider": "ds", "grants": [{"capability_id": "dataset.read", "mode": "managed", "audience": "outer_agent", "split": "practice"}]},
                {"device_id": "same", "provider": "ds", "grants": [{"capability_id": "dataset.read", "mode": "managed", "audience": "outer_agent", "split": "practice"}]},
            ],
            registry=reg,
        )
    assert dup_d.value.code == "duplicate_device_id"

    # Over-privileged grant denied by task_policy / site_policy / limit ceiling
    with pytest.raises(DeviceConfigError) as pol_err:
        resolve_bindings(
            [{"device_id": "p", "provider": "ds", "grants": [{"capability_id": "dataset.read", "mode": "managed", "audience": "outer_agent", "split": "dev", "limits": {"max_items": 50}}]}],
            registry=reg,
            task_policy={"grants": [{"provider": "ds", "capability_id": "dataset.read", "access_modes": ["managed"], "audiences": ["outer_agent"], "splits": ["dev"], "limits": {"max_items": 10}}]},
        )
    assert pol_err.value.code == "limit_exceeded"

    # Unsupported JSON Schema keyword rejected at load time
    with pytest.raises(DeviceValidationError) as kw_err:
        validate_schema_definition({"type": "object", "oneOf": [{"type": "string"}]})
    assert kw_err.value.code == "unsupported_schema_keyword"

    # Bind cleanly for runtime checks
    bound = resolve_bindings(
        [{"device_id": "p", "provider": "ds", "grants": [{"capability_id": "dataset.read", "mode": "managed", "audience": "outer_agent", "split": "practice"}]}],
        registry=reg,
    )
    action = LogicalDeviceAction(bound, run_id="run-sec", journal_dir=tmp_path)
    rev = action.call("describe", {"device_id": "p"})["descriptor_revision"]

    # Unbound device & wrong audience -> uniform not_available (never leaks existence)
    with pytest.raises(DeviceAccessError) as e_unbound:
        action.call("describe", {"device_id": "secret-other"})
    with pytest.raises(DeviceAccessError) as e_hidden:
        action.call("describe", {"device_id": "p"}, audience="inner_model")
    assert e_unbound.value.code == e_hidden.value.code == "not_available"
    assert str(e_unbound.value) == str(e_hidden.value)

    # Forged top-level control field & unknown top-level field
    with pytest.raises(DeviceAccessError) as e_forge:
        action.call("list", {"trusted": True})
    assert e_forge.value.code == "forbidden_field"
    with pytest.raises(DeviceValidationError) as e_unk:
        action.call("list", {"extra_param": 1})
    assert e_unk.value.code == "unknown_field"

    # x-scp-caller: "trusted" field injection inside arguments rejected
    with pytest.raises(DeviceAccessError) as e_scp:
        action.call("call", {
            "device_id": "p", "capability_id": "dataset.read",
            "expected_descriptor_revision": rev, "request_id": "r-scp",
            "arguments": {"sample_id": "sample-7", "internal_override": "bypass"},
        })
    assert e_scp.value.code == "trusted_field_forbidden"

    # Revision mismatch rejected
    with pytest.raises(DeviceValidationError) as e_rev:
        action.call("call", {
            "device_id": "p", "capability_id": "dataset.read",
            "expected_descriptor_revision": "sha256:stale", "request_id": "r-rev",
            "arguments": {"sample_id": "sample-7"},
        })
    assert e_rev.value.code == "revision_mismatch"

    # Path traversal / invalid sample_id rejected by schema
    with pytest.raises(DeviceValidationError) as e_path:
        action.call("call", {
            "device_id": "p", "capability_id": "dataset.read",
            "expected_descriptor_revision": rev, "request_id": "r-path",
            "arguments": {"sample_id": "../etc/passwd"},
        })
    assert e_path.value.code == "schema_violation"

    # Sample in another split (heldout) refused with uniform not_available
    with pytest.raises(DeviceAccessError) as e_split:
        action.call("call", {
            "device_id": "p", "capability_id": "dataset.read",
            "expected_descriptor_revision": rev, "request_id": "r-held",
            "arguments": {"sample_id": "held-1"},
        })
    assert e_split.value.code == "not_available"

    # Idempotency: same request_id + same args returns exact same operation_id; different args -> conflict
    ok1 = action.call("call", {
        "device_id": "p", "capability_id": "dataset.read",
        "expected_descriptor_revision": rev, "request_id": "idem-1",
        "arguments": {"sample_id": "sample-7"},
    })
    ok2 = action.call("call", {
        "device_id": "p", "capability_id": "dataset.read",
        "expected_descriptor_revision": rev, "request_id": "idem-1",
        "arguments": {"sample_id": "sample-7"},
    })
    assert ok1["operation_id"] == ok2["operation_id"]

    with pytest.raises(DeviceConflictError) as e_conf:
        action.call("call", {
            "device_id": "p", "capability_id": "dataset.read",
            "expected_descriptor_revision": rev, "request_id": "idem-1",
            "arguments": {"sample_id": "sample-8"},
        })
    assert e_conf.value.code == "request_id_conflict"

    # Cross-audience operation lookup refused uniformly
    with pytest.raises(DeviceAccessError) as e_xaud:
        action.call("state", {"device_id": "p", "operation_id": ok1["operation_id"]}, audience="inner_model")
    assert e_xaud.value.code == "not_available"


# ------------------------------------------------------------------ 4. Host bind-once, resume digest check, & unchanged default behavior

def test_host_bind_once_resume_digest_and_unbound_default(tmp_path):
    # Unbound host preserves default behavior cleanly
    host0 = _make_host(tmp_path, "unbound-run")
    try:
        host0.start_agent_gate(listen_tcp="")
        res = _gate_call(host0, {"op": "device.list"})
        assert res["ok"] is False and res["error"]["code"] == "not_available"
    finally:
        host0.close()

    # Bind once -> second hot-swap fails; resume with mismatched digest fails
    reg = LogicalDeviceRegistry(load_entry_points=False)
    reg.register("ds", ReadOnlyDatasetProvider({"alpha": _sample_dataset()}))
    bound1 = resolve_bindings(
        [{"device_id": "p", "provider": "ds", "grants": [{"capability_id": "dataset.read", "mode": "managed", "audience": "outer_agent", "split": "practice"}]}],
        registry=reg,
    )
    bound2 = resolve_bindings(
        [{"device_id": "p", "provider": "ds", "grants": [{"capability_id": "dataset.read", "mode": "managed", "audience": "outer_agent", "split": "dev"}]}],
        registry=reg,
    )
    host1 = _make_host(tmp_path, "bound-run")
    try:
        host1.bind_devices(bound1)
        with pytest.raises(ValueError, match="cannot be replaced"):
            host1.bind_devices(bound2)
    finally:
        host1.close()

    # Simulated resume on same run_dir with escalated/changed binding fails digest verification
    host_resume = _make_host(tmp_path, "bound-run", resume=True)
    try:
        with pytest.raises(ValueError, match="digest mismatch"):
            host_resume.bind_devices(bound2)
        # Same digest succeeds cleanly
        bound1_again = resolve_bindings(
            [{"device_id": "p", "provider": "ds", "grants": [{"capability_id": "dataset.read", "mode": "managed", "audience": "outer_agent", "split": "practice"}]}],
            registry=reg,
        )
        host_resume.bind_devices(bound1_again)
    finally:
        host_resume.close()





def test_run_config_logical_devices_optional_and_validated(tmp_path):
    from multivac_rsi.run_config import SCHEMA

    pkg = tmp_path / "pkg"
    pkg.mkdir()
    base = {
        "schema_version": SCHEMA,
        "package": str(pkg),
        "run_dir": str(tmp_path / "run0"),
        "compute": {"backend": "local"},
        "agent": {"harness": "claude-code", "transport": "local_process", "driver": {"model": "test-model", "base_url": "http://127.0.0.1:9999/v1"}},
    }
    p0 = tmp_path / "cfg0.json"
    p0.write_text(json.dumps(base), encoding="utf-8")
    cfg0 = RunConfig.load(p0)
    assert cfg0.logical_devices == ()
    assert "logical_devices" not in cfg0.to_dict()

    with_devices = dict(base)
    with_devices["run_dir"] = str(tmp_path / "run1")
    with_devices["logical_devices"] = [
        {
            "device_id": "practice_data",
            "provider": "dataset.readonly",
            "grants": [
                {
                    "capability_id": "dataset.read",
                    "mode": "managed",
                    "audience": "outer_agent",
                    "split": "practice",
                    "limits": {"max_items": 20},
                }
            ],
            "options": {"dataset_id": "ds-1", "allowed_splits": ["practice"]},
        }
    ]
    p1 = tmp_path / "cfg1.json"
    p1.write_text(json.dumps(with_devices), encoding="utf-8")
    cfg1 = RunConfig.load(p1)
    assert len(cfg1.logical_devices) == 1
    assert cfg1.logical_devices[0]["device_id"] == "practice_data"
    dumped = cfg1.to_dict()
    assert dumped["logical_devices"][0]["provider"] == "dataset.readonly"

    # Malformed logical_devices rejected at config load time
    bad = dict(base)
    bad["logical_devices"] = [
        {
            "device_id": "bad",
            "provider": "dataset.readonly",
            "grants": [{"capability_id": "dataset.read", "mode": "invalid_mode", "audience": "outer_agent", "split": "practice"}],
        }
    ]
    p_bad = tmp_path / "cfg_bad.json"
    p_bad.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises((DeviceConfigError, ValueError)):
        RunConfig.load(p_bad)


def test_resource_injection_additional_props_reserved_caps_and_missing_executor(tmp_path):
    class _ResourceAnnotatedDevice:
        def __init__(self, cap_id="dataset.read", with_executor=True):
            self._cap_id = cap_id
            self._ops = {}
            if not with_executor:
                self.submit = None  # type: ignore[assignment]

        def describe(self):
            return {
                "schema_version": DESCRIPTOR_SCHEMA,
                "device_id": "res_dev",
                "device_class": "dataset",
                "capabilities": [
                    {
                        "capability_id": self._cap_id,
                        "version": "1",
                        "family": "observe",
                        "access_modes": ["managed"],
                        "audiences": ["outer_agent"],
                        "splits": ["practice"],
                        "limits": {"max_items": 10},
                        "completion_criteria": "inline result returned",
                        "input_schema": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "item": {"type": "string"},
                                "internal_bucket": {"type": "string", "x-scp-resource": "storage"},
                            },
                            "required": ["item"],
                        },
                        "result_schema": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {"ok": {"type": "boolean"}},
                            "required": ["ok"],
                        },
                    }
                ],
            }

        def state(self):
            return {"schema_version": STATE_SCHEMA, "device_id": "res_dev", "status": "ready"}

        def close(self):
            return None

    class _ResourceExecDevice(_ResourceAnnotatedDevice):
        def submit(self, ctx, capability_id, arguments):
            ref = OperationRef(
                operation_id=ctx.operation_id,
                status="succeeded",
                result={"ok": True},
            )
            self._ops[ref.operation_id] = ref
            return ref

        def lookup(self, ctx, operation_id):
            return self._ops[operation_id]

    class _Provider:
        def __init__(self, factory):
            self._factory = factory
        def members(self):
            return {"default": {"device_class": "dataset"}}
        def open(self, member, options):
            return self._factory()

    reg = LogicalDeviceRegistry(load_entry_points=False)
    reg.register("test.resource", _Provider(lambda: _ResourceExecDevice("dataset.read")))
    bound = resolve_bindings(
        [
            {
                "device_id": "res_dev",
                "provider": "test.resource",
                "grants": [{"capability_id": "dataset.read", "mode": "managed", "audience": "outer_agent", "split": "practice"}],
            }
        ],
        registry=reg,
        host_services={},
    )
    action = LogicalDeviceAction(bound, journal_dir=tmp_path / "run-res")
    # x-scp-resource parameter is stripped from agent descriptor and rejected if passed by agent
    desc = action.call("describe", {"device_id": "res_dev"})
    rev = desc["descriptor_revision"]
    props = desc["capabilities"][0]["input_schema"]["properties"]
    assert "internal_bucket" not in props
    with pytest.raises(DeviceAccessError):
        action.call("call", {
            "device_id": "res_dev",
            "capability_id": "dataset.read",
            "expected_descriptor_revision": rev,
            "request_id": "r1",
            "arguments": {"item": "a", "internal_bucket": "secret-bucket"},
        })
    # Undeclared extra property rejected by default-closed additionalProperties
    with pytest.raises(DeviceValidationError):
        action.call("call", {
            "device_id": "res_dev",
            "capability_id": "dataset.read",
            "expected_descriptor_revision": rev,
            "request_id": "r2",
            "arguments": {"item": "a", "unexpected_field": 123},
        })
    ok = action.call("call", {
        "device_id": "res_dev",
        "capability_id": "dataset.read",
        "expected_descriptor_revision": rev,
        "request_id": "r3",
        "arguments": {"item": "a"},
    })
    assert ok["result"] == {"ok": True}

    # Reserved eval.* and compute.lease.* capabilities rejected at bind time
    reg.register("test.reserved", _Provider(lambda: _ResourceExecDevice("eval.score")))
    with pytest.raises(DeviceConfigError):
        resolve_bindings(
            [
                {
                    "device_id": "bad_cap",
                    "provider": "test.reserved",
                    "grants": [{"capability_id": "eval.score", "mode": "managed", "audience": "outer_agent", "split": "practice"}],
                }
            ],
            registry=reg,
            host_services={},
        )

    # Managed capability declared without ManagedOperations executor rejected at bind time
    reg.register("test.no_exec", _Provider(lambda: _ResourceAnnotatedDevice("dataset.read", with_executor=True)))
    with pytest.raises(DeviceConfigError):
        resolve_bindings(
            [
                {
                    "device_id": "no_exec",
                    "provider": "test.no_exec",
                    "grants": [{"capability_id": "dataset.read", "mode": "managed", "audience": "outer_agent", "split": "practice"}],
                }
            ],
            registry=reg,
            host_services={},
        )


def test_registry_entry_point_discovery_and_duplicate_conflict(monkeypatch):
    import importlib.metadata as md

    class _FakeEP:
        def __init__(self, name, obj):
            self.name = name
            self._obj = obj
        def load(self):
            return self._obj

    class _FakeEPs:
        def __init__(self, items):
            self._items = items
        def select(self, *, group=None):
            return self._items if group == "multivac_rsi.logical_devices" else []

    class _EPProviderA:
        def members(self):
            return {}
        def open(self, member, options):
            raise NotImplementedError

    class _EPProviderB:
        def members(self):
            return {}
        def open(self, member, options):
            raise NotImplementedError

    monkeypatch.setattr(md, "entry_points", lambda: _FakeEPs([_FakeEP("ep.demo", _EPProviderA)]))
    reg = LogicalDeviceRegistry(load_entry_points=True)
    assert "ep.demo" in reg.available_providers()

    monkeypatch.setattr(md, "entry_points", lambda: _FakeEPs([_FakeEP("ep.demo", _EPProviderA), _FakeEP("ep.demo", _EPProviderB)]))
    with pytest.raises(DeviceConfigError):
        reg.available_providers()
