"""PR 3A acceptance & negative tests for OSWorld managed Logical Device (docs/RFC_LOGICAL_DEVICES.md §6-§7)."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.agent_driver import AgentDriverSpec
from multivac_rsi.heldout_guard import record_fingerprints
from multivac_rsi.logical_devices import (
    DeviceAccessError,
    DeviceConfigError,
    DeviceValidationError,
    LogicalDeviceAction,
    LogicalDeviceRegistry,
    ObservationBindingRule,
    discover_observation_sources,
    resolve_bindings,
)
from multivac_rsi.task_actions import TaskActionRegistry

self_rollout = importlib.import_module("multivac_rsi_evals_osworld.self_rollout")
runner_mod = importlib.import_module("multivac_rsi_evals_osworld.runner")
seal_mod = importlib.import_module("multivac_rsi_evals_osworld.trajectory_seal")
osw_ld = importlib.import_module("multivac_rsi_evals_osworld.logical_device")

PNG = b"\x89PNG\r\n\x1a\n" + b"x" * 64
MP4_VALID = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2avc1mp41" + b"\x00" * 64


class _Journal:
    def __init__(self):
        self.events = []

    def append(self, event, **fields):
        self.events.append({"event": event, **fields})


def _make_task_file(path: Path, *, task_id: str, instruction: str = "Open terminal") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "id": task_id,
        "snapshot": "os",
        "instruction": instruction,
        "config": [],
        "evaluator": {"func": "exact_match"},
    }
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return path


def _make_request(workspace: Path, rel: str, payload: dict) -> str:
    target = workspace / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return rel


def _fake_settings() -> runner_mod.RunnerSettings:
    return runner_mod.RunnerSettings(
        vm_image="example/vm@sha256:" + "a" * 64,
        env_image="example/env@sha256:" + "b" * 64,
        path_to_vm="/vm/disk.qcow2",
        max_steps=50,
        task_timeout_s=1800,
        history_steps=3,
        network="default",
        egress=None,
    )


def _patch_osw_infra(monkeypatch, tmp_path: Path, launch_log: list[dict], *, runner_out: list | None = None):
    class _FakeRunner:
        def __init__(self, settings, *, source_root, task_root, containers):
            self.settings = settings
            self.task_root = Path(task_root)
            if runner_out is not None:
                runner_out.append(self)

        def evaluate(self, harness_path, tasks, endpoint, *, record_dir, trajectory_root):
            results = []
            for task in tasks:
                assert (self.task_root / task.task_path).is_file()
                launch_log.append({
                    "task_id": task.task_id,
                    "network": self.settings.network,
                    "model": endpoint.model,
                })
                tdir = Path(trajectory_root) / runner_mod.task_record_dirname(task) / seal_mod.TRAJECTORY_DIRNAME
                tdir.mkdir(parents=True, exist_ok=True)
                (tdir / "step-000.png").write_bytes(PNG)
                (tdir / "step-000.json").write_text(json.dumps({"step": 0}), encoding="utf-8")
                (tdir / "trajectory.mp4").write_bytes(MP4_VALID)
                results.append(
                    runner_mod.TaskResult(
                        category=task.category,
                        task_id=task.task_id,
                        score=1.0,
                        scored=True,
                        steps=1,
                        elapsed_s=1.0,
                    )
                )
            return results

    @contextmanager
    def _fake_container_leases(container_host, unit, *, count, label):
        items = []
        for idx in range(count):
            mount = tmp_path / f"mount_{label}_{idx}"
            mount.mkdir(parents=True, exist_ok=True)
            compute = SimpleNamespace(
                host_mount_path=lambda _l, m=mount: m,
                agent_mount_path=lambda _l, m=mount: str(m),
            )
            items.append((compute, SimpleNamespace(id=f"lease-{idx}"), SimpleNamespace(id=f"box-{idx}")))
        yield items

    @contextmanager
    def _fake_budgeted_endpoint(host, driver_spec, transport, *, shared_root, consumer_shared_root, purpose):
        yield SimpleNamespace(
            base_url="http://127.0.0.1:0/v1",
            api_key="scoped-key",
            model=driver_spec.model,
            scope_id="scope-1",
            operation="/chat/completions",
            delivery="shared_file",
            bridge_root=str(consumer_shared_root),
        )

    @contextmanager
    def _fake_served_target(host_obj, serve, weights, *, adapter=None, label="", journal_fields=None):
        kind = "candidate" if adapter is not None else "base_target"
        launch_log.append({"served_kind": kind, "adapter": str(adapter) if adapter else None})
        yield "http://127.0.0.1:8099/v1"

    @contextmanager
    def _fake_session_endpoint(host_obj, driver, transport, *, base_url, model, purpose, compute, lease):
        yield SimpleNamespace(
            base_url=base_url,
            api_key="scoped-key",
            model=model,
            scope_id="scope-served",
            operation="/chat/completions",
            delivery="shared_file",
            bridge_root=str(tmp_path),
        )

    monkeypatch.setattr(self_rollout, "container_leases", _fake_container_leases)
    monkeypatch.setattr(self_rollout, "budgeted_endpoint", _fake_budgeted_endpoint)
    monkeypatch.setattr(self_rollout, "served_target", _fake_served_target)
    monkeypatch.setattr(self_rollout, "session_endpoint", _fake_session_endpoint)
    return _FakeRunner


def _make_osw_env(
    tmp_path: Path,
    *,
    runner_factory,
    with_shared_driver: bool = True,
    with_base_target: bool = False,
    training_action=None,
    task_sets=None,
):
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    workspace = tmp_path / "workspace"
    (workspace / "synthetic_tasks").mkdir(parents=True, exist_ok=True)
    (workspace / "data").mkdir(parents=True, exist_ok=True)
    source_root = tmp_path / "osworld_src"
    (source_root / "desktop_env").mkdir(parents=True, exist_ok=True)
    harness_path = tmp_path / "harness"
    harness_path.mkdir(parents=True, exist_ok=True)
    (harness_path / "AGENTS.md").write_text("Emit one JSON GUI action.\n", encoding="utf-8")
    base_model = tmp_path / "base_model"
    base_model.mkdir(parents=True, exist_ok=True)
    (base_model / "config.json").write_text("{}\n", encoding="utf-8")

    journal = _Journal()
    served_calls: list[dict] = []

    driver_spec = AgentDriverSpec(
        kind="local_serve",
        base_url="http://127.0.0.1:8000/v1",
        model="shared-27b",
        timeout_s=300,
        api_protocol="chat_completions",
        output_limit_parameter="max_tokens",
        image_input=True,
    )
    transport = {
        "kind": "budgeted_proxy",
        "bounds_plugin": "declared-api-limits",
        "options": {"max_output_tokens": 8192},
        "listen_host": "0.0.0.0",
        "advertise_host": "127.0.0.1",
        "port": 0,
        "delivery": "tcp",
    }

    plugin = SimpleNamespace(
        container_host=SimpleNamespace(kind="fake_container_host"),
        container_unit={"image": "example/unit@sha256:" + "c" * 64, "cpu": 4, "mem_gb": 16, "wall_s": 3600},
        source_root=source_root,
        harness_path=harness_path,
        base_model=base_model if with_base_target else None,
        settings=_fake_settings(),
        driver=driver_spec.to_dict(),
        driver_transport=dict(transport),
        serve=SimpleNamespace(served_model="base-27b") if with_base_target else None,
        task_sets=task_sets,
    )

    host = SimpleNamespace(
        run_dir=run_dir,
        workspace=workspace,
        gateway=SimpleNamespace(),
        _managed_driver_spec=(
            SimpleNamespace(driver=driver_spec, driver_transport=dict(transport))
            if with_shared_driver
            else None
        ),
        trajectory_journal=lambda: journal,
        training_action=lambda: training_action,
    )

    action = self_rollout.create(
        host=host,
        setup=SimpleNamespace(workspace=workspace, plugin=plugin),
        input_root="synthetic_tasks",
        output_root="data/self_rollouts",
        max_tasks=8,
        max_steps=30,
        max_parallel=2,
        wall_s=300,
        task_timeout_s=300,
        runner_factory=runner_factory,
    )
    registry_actions = TaskActionRegistry({"cua_rollout": action})
    return host, action, registry_actions, journal, served_calls


def _bind_osw_device(host, registry_actions, *, limits=None):
    reg = LogicalDeviceRegistry(load_entry_points=False)
    reg.register("osworld", osw_ld.OsWorldLogicalDeviceProvider())
    grant = {
        "capability_id": "desktop.collect",
        "mode": "managed",
        "audience": "outer_agent",
        "split": "synthetic",
    }
    if limits:
        grant["limits"] = limits
    bound = resolve_bindings(
        [{"device_id": "desktop", "provider": "osworld", "grants": [grant]}],
        registry=reg,
        host_services={"task_actions": registry_actions},
    )
    dev_action = LogicalDeviceAction(
        bound,
        run_id="osw-pr3a",
        journal_dir=host.run_dir / "control",
        trajectory_journal=host.trajectory_journal(),
    )
    return bound, dev_action


def test_pr3a_cross_entry_single_batch_shared_driver_and_no_auto_exec(tmp_path, monkeypatch):
    launch_log: list[dict] = []
    fake_runner = _patch_osw_infra(monkeypatch, tmp_path, launch_log)
    host, action, reg_actions, journal, _ = _make_osw_env(
        tmp_path, runner_factory=fake_runner, with_shared_driver=True
    )
    record_fingerprints(
        host.run_dir,
        [{"id": "os__heldout-01", "split": "domains_n3_v1", "strings": ["unrelated-heldout-sentinel"]}],
        source="osworld",
    )
    bound, dev_action = _bind_osw_device(host, reg_actions, limits={"max_tasks": 4, "max_steps": 15, "max_parallel": 1})

    # Describe narrows limits, exposes desktop.collect only (no live desktop.act, no cancellation)
    desc = dev_action.call("describe", {"device_id": "desktop"})
    rev = desc["descriptor_revision"]
    assert len(desc["capabilities"]) == 1
    cap = desc["capabilities"][0]
    assert cap["capability_id"] == "desktop.collect"
    assert cap["cancellation_supported"] is False
    assert cap["limits"]["max_tasks"] == 4
    assert cap["limits"]["max_steps"] == 15
    assert cap["limits"]["max_parallel"] == 1

    # Observation discovery exposes synthetic_rollouts (never auto-published)
    discovered = discover_observation_sources(bound)
    assert discovered == [{
        "device_id": "desktop",
        "capability_id": "desktop.collect",
        "source_id": "synthetic_rollouts",
        "split": "synthetic",
        "audience": "outer_agent",
        "published": False,
    }]
    # screen via step_request is inner_model-only and refused for outer_agent
    with pytest.raises(DeviceConfigError):
        ObservationBindingRule(
            source_id="screen", device_id="desktop", capability_id="desktop.collect",
            modality="image", delivery="step_request",
            allowed_audiences=frozenset({"outer_agent"}), allowed_splits=frozenset({"synthetic"}),
        )

    # Live desktop control is not exposed
    with pytest.raises(DeviceAccessError) as no_act:
        dev_action.call("call", {
            "device_id": "desktop", "capability_id": "desktop.act",
            "expected_descriptor_revision": rev, "request_id": "act-1", "arguments": {},
        })
    assert no_act.value.code == "not_available"

    # Prepare one synthetic task + manifest
    _make_task_file(host.workspace / "synthetic_tasks" / "t1.json", task_id="syn-1")
    req_rel = _make_request(host.workspace, "synthetic_tasks/req1.json", {
        "schema_version": self_rollout.SCHEMA_VERSION,
        "batch_id": "batch_a",
        "tasks": ["synthetic_tasks/t1.json"],
        "max_steps": 10,
        "max_parallel": 1,
    })

    # Cannot combine submit and execute in one call
    with pytest.raises(DeviceValidationError):
        dev_action.call("call", {
            "device_id": "desktop", "capability_id": "desktop.collect",
            "expected_descriptor_revision": rev, "request_id": "bad-combo",
            "arguments": {"phase": "submit", "path": req_rel, "wait": True},
        })

    # Phase 1: submit via device.call -> freezes manifest, NEVER launches VMs
    sub = dev_action.call("call", {
        "device_id": "desktop", "capability_id": "desktop.collect",
        "expected_descriptor_revision": rev, "request_id": "sub-1",
        "arguments": {"phase": "submit", "path": req_rel},
    })
    assert sub["status"] == "succeeded"
    assert sub["result"]["phase"] == "submit"
    assert sub["result"]["state"] == "submitted"
    assert sub["result"]["model_source"] == "shared_driver"
    assert launch_log == []
    method_id = sub["result"]["method_id"]

    # Phase 2: execute via device.call with distinct request_id -> runs strictly 1 offline batch
    exe = dev_action.call("call", {
        "device_id": "desktop", "capability_id": "desktop.collect",
        "expected_descriptor_revision": rev, "request_id": "exe-1",
        "arguments": {"phase": "execute", "method_id": method_id, "wait": True},
    })
    assert exe["status"] == "succeeded"
    assert exe["result"]["state"] in {"completed", "succeeded"}
    assert exe["result"]["published_tasks"] == 1
    assert exe["result"]["videos_written"] == 1
    assert len(launch_log) == 1
    assert launch_log[0]["network"] == "none"
    assert launch_log[0]["model"] == "shared-27b"

    # Cross-entry: calling legacy TaskAction execute on the SAME method_id runs ZERO extra batches!
    legacy_view = reg_actions.call("cua_rollout", "execute", {"method_id": method_id})
    assert legacy_view["method_id"] == method_id
    assert legacy_view["state"] in {"completed", "succeeded"}
    assert len(launch_log) == 1

    # Reverse cross-entry: submit via legacy action.submit -> execute via device.call!
    _make_task_file(host.workspace / "synthetic_tasks" / "t2.json", task_id="syn-2")
    req2_rel = _make_request(host.workspace, "synthetic_tasks/req2.json", {
        "schema_version": self_rollout.SCHEMA_VERSION,
        "batch_id": "batch_b",
        "tasks": ["synthetic_tasks/t2.json"],
    })
    legacy_sub = reg_actions.call("cua_rollout", "submit", {"path": req2_rel, "request_id": "leg-sub-2"})
    assert legacy_sub["state"] == "submitted"
    assert len(launch_log) == 1
    dev_exe2 = dev_action.call("call", {
        "device_id": "desktop", "capability_id": "desktop.collect",
        "expected_descriptor_revision": rev, "request_id": "exe-2",
        "arguments": {"phase": "execute", "method_id": legacy_sub["method_id"], "wait": True},
    })
    assert dev_exe2["status"] == "succeeded"
    assert dev_exe2["result"]["published_tasks"] == 1
    assert len(launch_log) == 2

    # Closing logical device does NOT close shared TaskAction owned by Host
    bound.close()
    bound.close()
    assert action._closed is False


def test_pr3a_heldout_sample_refused_without_launching_vm(tmp_path, monkeypatch):
    launch_log: list[dict] = []
    fake_runner = _patch_osw_infra(monkeypatch, tmp_path, launch_log)

    heldout_root = tmp_path / "heldout_split"
    secret_task = _make_task_file(
        heldout_root / "h1.json", task_id="held-1", instruction="Secret heldout-marker-9981"
    )
    host, action, reg_actions, _, _ = _make_osw_env(
        tmp_path, runner_factory=fake_runner, with_shared_driver=True
    )
    record_fingerprints(
        host.run_dir,
        [{
            "id": "os__held-1",
            "split": "domains_n3_v1",
            "strings": ["heldout-marker-9981"],
            "files": [{"sha256": hashlib.sha256(secret_task.read_bytes()).hexdigest()}],
        }],
        source="osworld",
    )
    _, dev_action = _bind_osw_device(host, reg_actions)
    rev = dev_action.call("describe", {"device_id": "desktop"})["descriptor_revision"]

    _make_task_file(
        host.workspace / "synthetic_tasks" / "sneaky.json",
        task_id="fake-syn",
        instruction="Secret heldout-marker-9981",
    )
    req_rel = _make_request(host.workspace, "synthetic_tasks/req_leak.json", {
        "schema_version": self_rollout.SCHEMA_VERSION,
        "tasks": ["synthetic_tasks/sneaky.json"],
    })
    with pytest.raises(DeviceAccessError) as exc:
        dev_action.call("call", {
            "device_id": "desktop", "capability_id": "desktop.collect",
            "expected_descriptor_revision": rev, "request_id": "leak-1",
            "arguments": {"phase": "submit", "path": req_rel},
        })
    assert exc.value.code == "permission_denied"
    assert launch_log == []  # ZERO VM launches!


def test_pr3a_base_target_and_trained_candidate_serving_paths(tmp_path, monkeypatch):
    launch_log: list[dict] = []
    fake_runner = _patch_osw_infra(monkeypatch, tmp_path, launch_log)

    # 1. On-demand base target serving (no shared driver)
    host_base, _, reg_base, _, served_base = _make_osw_env(
        tmp_path / "base_case", runner_factory=fake_runner, with_shared_driver=False, with_base_target=True
    )
    _, dev_base = _bind_osw_device(host_base, reg_base)
    rev_b = dev_base.call("describe", {"device_id": "desktop"})["descriptor_revision"]
    _make_task_file(host_base.workspace / "synthetic_tasks" / "tb.json", task_id="syn-base")
    req_b = _make_request(host_base.workspace, "synthetic_tasks/req_b.json", {
        "schema_version": self_rollout.SCHEMA_VERSION,
        "tasks": ["synthetic_tasks/tb.json"],
    })
    sub_b = dev_base.call("call", {
        "device_id": "desktop", "capability_id": "desktop.collect",
        "expected_descriptor_revision": rev_b, "request_id": "base-sub",
        "arguments": {"phase": "submit", "path": req_b},
    })
    assert sub_b["status"] == "succeeded"
    exe_b = dev_base.call("call", {
        "device_id": "desktop", "capability_id": "desktop.collect",
        "expected_descriptor_revision": rev_b, "request_id": "base-exe",
        "arguments": {"phase": "execute", "method_id": sub_b["result"]["method_id"], "wait": True},
    })
    assert exe_b["status"] == "succeeded"
    assert any(x.get("served_kind") == "base_target" for x in launch_log)
    assert launch_log[-1]["model"] == "base-27b"

    # 2. Trained candidate adapter serving (and unknown candidate refused before VM launch)
    cand_dir = tmp_path / "cand_case" / "cand_adapter"
    cand_dir.mkdir(parents=True, exist_ok=True)
    (cand_dir / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 8, "lora_alpha": 16}), encoding="utf-8")
    (cand_dir / "adapter_model.safetensors").write_bytes(b"weights")

    class _FakeTrainingAction:
        _lock = None
        _jobs = {
            "cand-ok": {
                "state": "completed",
                "abandoned": False,
                "candidate": SimpleNamespace(id="cand-ok", artifacts=("art-cand-ok",)),
            },
            "cand-abandoned": {
                "state": "completed",
                "abandoned": True,
                "candidate": SimpleNamespace(id="cand-abandoned", artifacts=("art-cand-ok",)),
            },
        }
        artifacts = SimpleNamespace(resolve=lambda ref: cand_dir)

    host_c, _, reg_c, _, served_c = _make_osw_env(
        tmp_path / "cand_case",
        runner_factory=fake_runner,
        with_shared_driver=False,
        with_base_target=True,
        training_action=_FakeTrainingAction(),
    )
    _, dev_c = _bind_osw_device(host_c, reg_c)
    rev_c = dev_c.call("describe", {"device_id": "desktop"})["descriptor_revision"]
    _make_task_file(host_c.workspace / "synthetic_tasks" / "tc.json", task_id="syn-cand")

    req_bad = _make_request(host_c.workspace, "synthetic_tasks/req_bad.json", {
        "schema_version": self_rollout.SCHEMA_VERSION,
        "candidate_id": "cand-missing",
        "tasks": ["synthetic_tasks/tc.json"],
    })
    with pytest.raises(DeviceAccessError):
        dev_c.call("call", {
            "device_id": "desktop", "capability_id": "desktop.collect",
            "expected_descriptor_revision": rev_c, "request_id": "cand-bad",
            "arguments": {"phase": "submit", "path": req_bad},
        })

    req_ab = _make_request(host_c.workspace, "synthetic_tasks/req_ab.json", {
        "schema_version": self_rollout.SCHEMA_VERSION,
        "candidate_id": "cand-abandoned",
        "tasks": ["synthetic_tasks/tc.json"],
    })
    with pytest.raises(DeviceAccessError):
        dev_c.call("call", {
            "device_id": "desktop", "capability_id": "desktop.collect",
            "expected_descriptor_revision": rev_c, "request_id": "cand-ab",
            "arguments": {"phase": "submit", "path": req_ab},
        })

    req_ok = _make_request(host_c.workspace, "synthetic_tasks/req_ok.json", {
        "schema_version": self_rollout.SCHEMA_VERSION,
        "candidate_id": "cand-ok",
        "tasks": ["synthetic_tasks/tc.json"],
    })
    sub_c = dev_c.call("call", {
        "device_id": "desktop", "capability_id": "desktop.collect",
        "expected_descriptor_revision": rev_c, "request_id": "cand-sub",
        "arguments": {"phase": "submit", "path": req_ok},
    })
    assert sub_c["result"]["model_source"] == "served_candidate"
    exe_c = dev_c.call("call", {
        "device_id": "desktop", "capability_id": "desktop.collect",
        "expected_descriptor_revision": rev_c, "request_id": "cand-exe",
        "arguments": {"phase": "execute", "method_id": sub_c["result"]["method_id"], "wait": True},
    })
    assert exe_c["status"] == "succeeded"
    assert any(x.get("served_kind") == "candidate" for x in launch_log)
    assert launch_log[-1]["model"] == "base-27b"
