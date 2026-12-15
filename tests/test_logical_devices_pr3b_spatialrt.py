"""PR 3B acceptance & negative tests for SpatialRT leased Logical Device Collection (RFC §6-§7)."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import make_task
from multivac_rsi.budget import LedgerKind
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.lease import LeaseSpec, Requester, Role
from multivac_rsi.host import Host
from multivac_rsi.logical_devices import (
    DeviceAccessError,
    DeviceConfigError,
    LogicalDeviceRegistry,
    discover_observation_sources,
    resolve_bindings,
)

srt_ld = importlib.import_module("multivac_rsi_evals_spatialrt.logical_device")
collector_mod = importlib.import_module("multivac_rsi_evals_spatialrt.collector")
robocasa_env_mod = importlib.import_module("multivac_rsi_evals_spatialrt.robocasa_srt_env")


def _make_registry() -> LogicalDeviceRegistry:
    reg = LogicalDeviceRegistry(load_entry_points=False)
    reg.register("spatialrt", srt_ld.SpatialRTLogicalDeviceProvider())
    return reg


def test_pr3b_collection_requires_explicit_member_and_approvals(tmp_path):
    reg = _make_registry()
    train_dir = tmp_path / "train_world"
    train_dir.mkdir()
    eval_dir = tmp_path / "eval_heldout"
    eval_dir.mkdir()

    # 1. Omitting member on multi-member SpatialRT Collection MUST fail closed
    with pytest.raises(DeviceConfigError):
        resolve_bindings(
            [
                {
                    "device_id": "sim",
                    "provider": "spatialrt",
                    "options": {"allow_user_code_in_lease": True, "mounted_paths": [str(train_dir)], "forbidden_eval_paths": [str(eval_dir)]},
                    "grants": [{"capability_id": "sim.collect", "mode": "leased", "audience": "outer_agent", "split": "train"}],
                }
            ],
            registry=reg,
        )

    # 2. Missing allow_user_code_in_lease=True MUST fail closed (no unapproved shell/leased execution)
    with pytest.raises(DeviceConfigError) as e_code:
        resolve_bindings(
            [
                {
                    "device_id": "sim_nav",
                    "provider": "spatialrt",
                    "member": "nav3d",
                    "options": {"allow_user_code_in_lease": False},
                    "grants": [{"capability_id": "sim.collect", "mode": "leased", "audience": "outer_agent", "split": "train"}],
                }
            ],
            registry=reg,
        )
    assert e_code.value.code == "user_code_not_approved"

    # 3. Requesting held-out/dev/test split MUST fail closed
    for bad_split in ("dev", "validation", "test", "target"):
        with pytest.raises(DeviceConfigError):
            resolve_bindings(
                [
                    {
                        "device_id": "sim_nav",
                        "provider": "spatialrt",
                        "member": "nav3d",
                        "options": {"allow_user_code_in_lease": True},
                        "grants": [{"capability_id": "sim.collect", "mode": "leased", "audience": "outer_agent", "split": bad_split}],
                    }
                ],
                registry=reg,
            )

    # 4. Physical mount isolation: mounting eval_dir OR a parent OR a symlink into eval_dir MUST fail closed
    with pytest.raises(DeviceConfigError) as e_iso1:
        resolve_bindings(
            [
                {
                    "device_id": "sim_nav",
                    "provider": "spatialrt",
                    "member": "nav3d",
                    "options": {
                        "allow_user_code_in_lease": True,
                        "mounted_paths": [str(eval_dir)],
                        "forbidden_eval_paths": [str(eval_dir)],
                    },
                    "grants": [{"capability_id": "sim.collect", "mode": "leased", "audience": "outer_agent", "split": "train"}],
                }
            ],
            registry=reg,
        )
    assert e_iso1.value.code == "eval_mount_isolation_violation"

    sneaky_link = train_dir / "link_to_eval"
    sneaky_link.symlink_to(eval_dir)
    with pytest.raises(DeviceConfigError) as e_iso2:
        resolve_bindings(
            [
                {
                    "device_id": "sim_nav",
                    "provider": "spatialrt",
                    "member": "nav3d",
                    "options": {
                        "allow_user_code_in_lease": True,
                        "mounted_paths": [str(train_dir)],
                        "forbidden_eval_paths": [str(eval_dir)],
                    },
                    "grants": [{"capability_id": "sim.collect", "mode": "leased", "audience": "outer_agent", "split": "train"}],
                }
            ],
            registry=reg,
        )
    assert e_iso2.value.code == "eval_mount_isolation_violation"
    sneaky_link.unlink()

    # 5. Claiming managed mode on leased-only SpatialRT MUST fail closed at bind time
    with pytest.raises(DeviceConfigError):
        resolve_bindings(
            [
                {
                    "device_id": "sim_nav",
                    "provider": "spatialrt",
                    "member": "nav3d",
                    "options": {"allow_user_code_in_lease": True},
                    "grants": [{"capability_id": "sim.collect", "mode": "managed", "audience": "outer_agent", "split": "train"}],
                }
            ],
            registry=reg,
        )


def test_pr3b_per_track_observation_action_export_and_multi_binding_selection(tmp_path, monkeypatch):
    reg = _make_registry()
    train_dir = tmp_path / "train_only"
    train_dir.mkdir()
    eval_dir = tmp_path / "heldout_eval"
    eval_dir.mkdir()

    common_opts = {
        "allow_user_code_in_lease": True,
        "mounted_paths": [str(train_dir)],
        "forbidden_eval_paths": [str(eval_dir)],
    }

    bound = resolve_bindings(
        [
            {
                "device_id": "sim_nav",
                "provider": "spatialrt",
                "member": "nav3d",
                "options": common_opts,
                "grants": [{"capability_id": "sim.collect", "mode": "leased", "audience": "outer_agent", "split": "train"}],
            },
            {
                "device_id": "sim_isaac",
                "provider": "spatialrt",
                "member": "isaaclab",
                "options": common_opts,
                "grants": [{"capability_id": "sim.collect", "mode": "leased", "audience": "outer_agent", "split": "train"}],
            },
            {
                "device_id": "sim_rc",
                "provider": "spatialrt",
                "member": "robocasa_vla",
                "options": common_opts,
                "grants": [{"capability_id": "sim.collect", "mode": "leased", "audience": "outer_agent", "split": "train"}],
            },
        ],
        registry=reg,
    )

    # Discovery lists all 3 sources as published=False (never auto-published)
    disc = discover_observation_sources(bound)
    assert [d["source_id"] for d in disc] == [
        "isaaclab_train_rgbd",
        "nav3d_train_rgbd",
        "robocasa_train_rgb_proprio",
    ]
    assert all(d["published"] is False for d in disc)

    # Track 1: nav3d contract matches batched RGB-D & collector export manifest
    nav_entry = bound.get("sim_nav").grants[0].leased_entry
    assert set(nav_entry["observation_contract"]["keys"]) >= {"rgbd", "rgb", "depth", "position", "yaw", "goal", "rel_goal"}
    assert nav_entry["action_contract"]["dim"] == 4
    assert nav_entry["export_manifest_contract"]["schema_version"] == "multivac_rsi.spatialrt_collection.v1"

    # Track 2: isaaclab contract honestly declares dual-view online RGB-D & primary-view-only offline save_frames
    isaac_entry = bound.get("sim_isaac").grants[0].leased_entry
    assert {"rgb_agentview", "depth_agentview", "rgb_wrist", "depth_wrist", "proprio"} <= set(
        isaac_entry["observation_contract"]["keys"]
    )
    assert isaac_entry["export_manifest_contract"]["frames_views"] == ["rgbd_agentview"]
    assert "primary rgbd_agentview only" in isaac_entry["export_manifest_contract"]["offline_export_note"]

    # Track 3: robocasa_vla contract matches 3 RGB cameras + 16-dim proprio + 12-dim action & forbids heldout splits
    rc_entry = bound.get("sim_rc").grants[0].leased_entry
    assert rc_entry["observation_contract"]["cameras"] == [
        "robot0_agentview_left",
        "robot0_agentview_right",
        "robot0_eye_in_hand",
    ]
    assert sum(dim for _, dim in robocasa_env_mod.STATE_KEYS) == 16
    assert rc_entry["observation_contract"]["keys"]["state"] == {"shape": [16], "dtype": "float32"}
    assert rc_entry["action_contract"]["dim"] == 12
    with pytest.raises(ValueError):
        robocasa_env_mod.validate_split_access(split="test")
    with pytest.raises(ValueError):
        robocasa_env_mod.validate_split_access(split="train", layout_and_style_ids=[(1, 1)])

    # Verify SpatialRTDataCollector refuses heldout splits and produces manifest matching nav3d/isaaclab schema
    import sys

    class _FakeTensor:
        def __init__(self, arr):
            self._arr = np.asarray(arr)
        def detach(self): return self
        def cpu(self): return self
        def numpy(self): return self._arr
        def __getitem__(self, item): return _FakeTensor(self._arr[item])

    fake_torch = SimpleNamespace(
        float16=np.float16,
        float32=np.float32,
        as_tensor=lambda x: x if isinstance(x, _FakeTensor) else _FakeTensor(x),
        zeros=lambda shape, dtype=np.float32: _FakeTensor(np.zeros(shape, dtype=dtype)),
        ones=lambda shape, dtype=np.float32: _FakeTensor(np.ones(shape, dtype=dtype)),
        tensor=lambda x, dtype=None: _FakeTensor(np.asarray(x, dtype=dtype)),
        all=lambda x: bool(np.all(x.numpy() if isinstance(x, _FakeTensor) else x)),
        cuda=SimpleNamespace(is_available=lambda: False),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    torch = fake_torch

    class _FakeBatchedEnv:
        def __init__(self, track: str, obs_key: str):
            self.track = track
            self.num_envs = 2
            self.horizon = 2
            self._obs_key = obs_key
            self._torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))

        def reset(self, seeds=None, counterfactual=False):
            return {self._obs_key: torch.zeros((2, 8, 8, 4), dtype=torch.float16)}

        def step(self, act):
            obs = {self._obs_key: torch.zeros((2, 8, 8, 4), dtype=torch.float16)}
            rew = torch.ones((2,), dtype=torch.float32)
            done = torch.tensor([True, True])
            info = {"success": torch.tensor([True, False]), "spl": torch.tensor([1.0, 0.0])}
            return obs, rew, done, info

    class _ZeroPolicy:
        def act(self, obs):
            return torch.zeros((2, 4), dtype=torch.float32)

    with pytest.raises(PermissionError):
        collector_mod.SpatialRTDataCollector(_FakeBatchedEnv("nav3d", "rgbd"), split="test")

    for track_name, obs_key in (("nav3d", "rgbd"), ("isaaclab", "rgbd_agentview")):
        out_dir = tmp_path / f"export_{track_name}"
        col = collector_mod.SpatialRTDataCollector(_FakeBatchedEnv(track_name, obs_key), split="train")
        manifest = col.collect_episodes(_ZeroPolicy(), num_episodes=2, out_dir=out_dir, save_frames=True)
        assert manifest["schema_version"] == "multivac_rsi.spatialrt_collection.v1"
        assert manifest["split"] == "train"
        assert manifest["track"] == track_name
        assert (out_dir / "collection_manifest.json").is_file()
        assert (out_dir / "episodes.jsonl").is_file()
        npz = np.load(out_dir / "frames" / "ep_00000.npz")
        assert set(npz.files) == {"rgbd", "actions", "rewards"}

    # Explicit selection across multiple bound simulators (never widens scope)
    env_nav = srt_ld.select_lease_env(bound, device_id="sim_nav")
    assert env_nav == {
        "MULTIVAC_SIM_DEVICE_ID": "sim_nav",
        "MULTIVAC_SIM_TRACK": "nav3d",
        "MULTIVAC_SIM_SPLIT": "train",
        "MUJOCO_GL": "disabled",
    }
    env_rc = srt_ld.select_lease_env(bound, device_id="sim_rc")
    assert env_rc["MULTIVAC_SIM_TRACK"] == "robocasa_vla"
    with pytest.raises(DeviceAccessError):
        srt_ld.select_lease_env(bound, device_id="")
    with pytest.raises(DeviceAccessError):
        srt_ld.select_lease_env(bound, device_id="sim_unknown")


def test_pr3b_leased_gate_guidance_execution_abnormal_exit_and_idempotent_release(tmp_path):
    run_dir = tmp_path / "run-srt"
    task = make_task(strict=False, train_gpu=0)
    host = Host.create(task, LocalProcessBackend(tmp_path / "units"), run_dir)
    try:
        host.start_agent_gate(listen_tcp="")
        reg = _make_registry()
        train_dir = tmp_path / "train_world"
        train_dir.mkdir()
        eval_dir = tmp_path / "eval_world"
        eval_dir.mkdir()

        bound = resolve_bindings(
            [
                {
                    "device_id": "sim_rc",
                    "provider": "spatialrt",
                    "member": "robocasa_vla",
                    "options": {
                        "allow_user_code_in_lease": True,
                        "mounted_paths": [str(train_dir)],
                        "forbidden_eval_paths": [str(eval_dir)],
                    },
                    "grants": [{"capability_id": "sim.collect", "mode": "leased", "audience": "outer_agent", "split": "train"}],
                }
            ],
            registry=reg,
            host_services={"gateway": host.gateway},
        )
        host.bind_devices(bound)

        # 1. device.describe returns leased entrypoints with zero auto-allocated leases
        desc = host._agent_gate._handler.handle({"op": "device.describe", "device_id": "sim_rc"})
        assert desc["ok"] is True
        rev = desc["result"]["descriptor_revision"]
        assert desc["result"]["capabilities"][0]["mode"] == "leased"
        assert "lease.request" in desc["result"]["capabilities"][0]["invocation"]["gate_ops"]
        assert host.gateway.monitor_snapshot() == []

        # 2. device.call on leased sim.collect fails cleanly with wrong_access_mode (0 auto-leases!)
        bad_call = host._agent_gate._handler.handle({
            "op": "device.call",
            "device_id": "sim_rc",
            "capability_id": "sim.collect",
            "expected_descriptor_revision": rev,
            "request_id": "wrong-1",
            "arguments": {},
        })
        assert bad_call["ok"] is False
        assert bad_call["error"]["code"] == "wrong_access_mode"
        assert "lease.request" in bad_call["error"]["message"]
        assert host.gateway.monitor_snapshot() == []

        # 3. Acquire real train lease through PolicyGateway, run smoke + abnormal-exit command, verify receipts
        lease_env = srt_ld.select_lease_env(bound, device_id="sim_rc")
        lease_id = host.gateway.request(
            LeaseSpec(role=Role.TRAIN, image="local", timeout_s=60, gpu=0, cpu=1.0, mem_gb=1),
            Requester.AGENT,
        )
        # device.state reports active_train_leases == 1 without leaking host paths
        st = host._agent_gate._handler.handle({"op": "device.state", "device_id": "sim_rc"})
        assert st["ok"] is True and st["result"]["active_train_leases"] == 1
        assert str(tmp_path) not in json.dumps(st["result"])

        # Smoke exec inside leased environment
        ok_res = host.gateway.exec(
            lease_id,
            ["python3", "-c", "import os; print(os.environ.get('MULTIVAC_SIM_TRACK'), os.environ.get('MUJOCO_GL'))"],
            timeout_s=30,
            requester=Requester.AGENT,
            env=lease_env,
        )
        assert ok_res.exit_code == 0
        assert "robocasa_vla disabled" in ok_res.stdout

        # Abnormal exit inside lease returns non-zero receipt cleanly without crashing gateway
        fail_res = host.gateway.exec(
            lease_id,
            ["python3", "-c", "import sys; sys.exit(7)"],
            timeout_s=30,
            requester=Requester.AGENT,
            env=lease_env,
        )
        assert fail_res.exit_code == 7

        # Release & duplicate release: lease settled strictly ONCE in PolicyGateway ledger
        host.gateway.release(lease_id, Requester.AGENT)
        assert len(host.budget.ledger.of_kind(LedgerKind.LEASE)) == 1
        # Duplicate release does NOT double-bill
        try:
            host.gateway.release(lease_id, Requester.AGENT)
        except Exception:
            pass
        assert len(host.budget.ledger.of_kind(LedgerKind.LEASE)) == 1

        # After release, device.state reports 0 active train leases and closing does not break shared gateway
        st_after = host._agent_gate._handler.handle({"op": "device.state", "device_id": "sim_rc"})
        assert st_after["ok"] is True and st_after["result"]["active_train_leases"] == 0
        bound.close()
        bound.close()
        snap_after = host.gateway.monitor_snapshot()
        assert len(snap_after) == 1 and snap_after[0]["state"] == "RELEASED"
    finally:
        host.close()
