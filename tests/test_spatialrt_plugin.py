"""Unit tests for the decoupled pure-CUDA SpatialRT embodied RSI plugin (Route 1 & Route 2)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_spatialrt_entrypoints_and_zero_egl_devices() -> None:
    from multivac_rsi_evals_spatialrt.evaluation import (
        REQUIRED_DEVICES,
        SpatialRTIsaacLabEvaluation,
        SpatialRTNav3DEvaluation,
    )

    assert REQUIRED_DEVICES == ()
    nav = SpatialRTNav3DEvaluation(split="dev", num_episodes=16, num_envs=16)
    isaac = SpatialRTIsaacLabEvaluation(split="dev", num_episodes=16, num_envs=16)

    assert nav.evaluation_fields()["execution_mode"] == "async"
    assert isaac.evaluation_fields()["execution_mode"] == "async"
    assert nav.evaluation_capabilities().asynchronous is True
    assert isaac.evaluation_capabilities().asynchronous is True


def test_spatialrt_safety_guard_rejects_graphics_capabilities(monkeypatch: pytest.MonkeyPatch) -> None:
    from multivac_rsi_evals_spatialrt.safety import assert_pure_compute_environment, scan_loaded_graphics_libs

    monkeypatch.setenv("NVIDIA_DRIVER_CAPABILITIES", "compute,utility,graphics")
    with pytest.raises(RuntimeError, match="pure compute"):
        assert_pure_compute_environment()

    monkeypatch.setenv("NVIDIA_DRIVER_CAPABILITIES", "compute,utility")
    receipt = assert_pure_compute_environment()
    assert receipt["pure_compute_verified"] is True
    assert receipt["loaded_graphics_libs"] == []
    assert scan_loaded_graphics_libs() == []


def test_spatialrt_collector_refuses_heldout_splits() -> None:
    from multivac_rsi_evals_spatialrt.collector import SpatialRTDataCollector

    dummy_env = SimpleNamespace(track="nav3d", num_envs=4, horizon=10)
    collector = SpatialRTDataCollector(dummy_env, split="train")
    assert collector.split == "train"

    for forbidden in ("dev", "validation", "test"):
        with pytest.raises(PermissionError, match="forbidden on held-out split"):
            SpatialRTDataCollector(dummy_env, split=forbidden)


def test_spatialrt_look_at_quaternion_points_down_at_table() -> None:
    import numpy as np
    from multivac_rsi_evals_spatialrt.env_api import _look_at_quat_ros

    qw, qx, qy, qz = _look_at_quat_ros((0.62, 0.0, 1.32), (0.02, 0.0, 0.78), (0.0, 0.0, 1.0))
    fwd_x = 1.0 - 2.0 * (qy * qy + qz * qz)
    fwd_y = 2.0 * (qx * qy + qw * qz)
    fwd_z = 2.0 * (qx * qz - qw * qy)
    expected = np.array([0.02 - 0.62, 0.0, 0.78 - 1.32])
    expected /= np.linalg.norm(expected)
    assert np.allclose([fwd_x, fwd_y, fwd_z], expected, atol=1e-5)
    assert fwd_z < -0.5, "agentview camera must point downward toward the tabletop!"


def test_spatialrt_remote_gpu_lease_dispatch_and_receipt(tmp_path: Path) -> None:
    from multivac_rsi.adapters import EvaluationReceipt
    from multivac_rsi.compute.lease import Role
    from multivac_rsi_evals_spatialrt.evaluation import (
        SpatialRTAdapter,
        SpatialRTScorer,
        evaluator_fingerprint,
    )

    cand = tmp_path / "cand"
    cand.mkdir()
    (cand / "harness.py").write_text("class Harness:\n  def __init__(self, config=None, model=None): pass\n", encoding="utf-8")

    fake_result = {
        "schema_version": "multivac_rsi.spatialrt_unit_result.v1",
        "track": "nav3d",
        "split": "dev",
        "pure_vision": True,
        "metrics": {
            "success_rate": 0.75,
            "nominal_success_rate": 0.80,
            "counterfactual_sr": 0.70,
            "spl": 0.72,
            "collision_rate": 0.25,
            "episode_error_rate": 0.0,
        },
        "nominal": {"episodes": 128, "success_rate": 0.80, "spl": 0.76, "collision_rate": 0.20, "episode_error_rate": 0.0, "wall_s": 1.2, "fps": 12000.0},
        "counterfactual": {"episodes": 128, "success_rate": 0.70, "spl": 0.68, "collision_rate": 0.30, "episode_error_rate": 0.0, "wall_s": 1.3, "fps": 11500.0},
        "physics_backend": "spatialrt_cuda",
        "pure_compute_post": {"pure_compute_verified": True, "loaded_graphics_libs": []},
        "power_telemetry": {"samples": 10, "avg_w": 580.0, "min_w": 520.0, "max_w": 640.0, "avg_util_pct": 90.0},
    }
    fetched_file = tmp_path / "fetched_unit_result.json"
    fetched_file.write_text(json.dumps(fake_result), encoding="utf-8")

    calls: list[str] = []

    class FakeCompute:
        def request_ready(self, spec, timeout_s=None):
            assert spec.role == Role.HEVAL
            assert spec.gpu == 1
            calls.append("request_ready")
            return "lease-1"

        def put(self, lease, src, dst):
            calls.append(f"put:{dst}")

        def exec(self, lease, argv, timeout_s=None):
            calls.append("exec")
            return SimpleNamespace(ok=True, returncode=0, stdout="OK", stderr="")

        def get(self, lease, src):
            calls.append(f"get:{src}")
            return "artifact-ref-1"

        def release(self, lease):
            calls.append("release")

    fake_host = SimpleNamespace(
        host_compute=lambda: FakeCompute(),
        artifacts=SimpleNamespace(resolve=lambda ref: fetched_file),
    )

    proto = {
        "adapter": "spatialrt_nav3d",
        "track": "nav3d",
        "split": "dev",
        "num_episodes": 128,
        "num_envs": 128,
        "width": 128,
        "height": 128,
        "horizon": 45,
        "evaluate_counterfactual": True,
        "device": "cuda:0",
    }
    fp = evaluator_fingerprint(proto)
    scorer = SpatialRTScorer(
        fake_host,
        track="nav3d",
        adapter_name="spatialrt_nav3d",
        protocol=proto,
        unit={"image": "registry.example/spatialrt@sha256:" + "a" * 64, "cpu": 8, "mem_gb": 64, "wall_s": 600},
        forbidden_agent_root=tmp_path / "live_agent",
    )
    adapter = SpatialRTAdapter(
        scorer,
        adapter_name="spatialrt_nav3d",
        candidate_kind="agent_harness",
        fingerprint=fp,
        receipts_root=tmp_path / "heval",
    )
    receipt = adapter.score(
        cand,
        {"adapter": "spatialrt_nav3d", "split": "dev", "execution_context": {"purpose": "reference"}},
        run_dir=tmp_path / "run_ref",
    )
    assert isinstance(receipt, EvaluationReceipt)
    assert receipt.metrics["success_rate"] == 0.75
    assert receipt.metrics["success_rate_gain"] == 0.0
    assert "request_ready" in calls and "exec" in calls and "release" in calls
    assert calls[-1] == "release"

    from multivac_rsi.eval_broker import per_task_rows

    fb = adapter.project_feedback(receipt, policy={"feedback": "per_task", "metrics": ["success_rate", "spl"]})
    assert fb["pure_compute_verified"] is True
    assert fb["metrics"]["success_rate"] == 0.75
    rows = per_task_rows(fb["per_task"], source="spatialrt_nav3d", measured_values_disclosed=True)
    assert set(rows) == {"nominal", "counterfactual"}
    assert rows["nominal"]["measured_value"] == 0.8
    assert rows["counterfactual"]["measured_value"] == 0.7
    assert "spl=" in rows["nominal"]["note"]


def test_spatialrt_task_packages_and_dockerfiles_present() -> None:
    root = Path(__file__).resolve().parents[1]
    assert (root / "docker/spatialrt/Dockerfile").is_file()
    for pkg in ("spatialrt_nav3d", "spatialrt_isaaclab_manip"):
        pdir = root / "examples/task_packages" / pkg
        assert (pdir / "task_spec.json").is_file()
        assert (pdir / "evaluation.json").is_file()
        assert (pdir / "baseline/harness/harness.py").is_file()
        code = (pdir / "baseline/harness/harness.py").read_text(encoding="utf-8")
        assert "obstacle_centers" not in code
        assert "obj_pos" not in code


def test_spatialrt_fingerprint_and_target_validation(tmp_path: Path) -> None:
    from multivac_rsi_evals_spatialrt.evaluation import (
        SpatialRTAdapter,
        SpatialRTScorer,
        evaluator_fingerprint,
    )

    fp = evaluator_fingerprint({"adapter": "spatialrt_nav3d", "split": "dev", "num_episodes": 128})
    assert fp.startswith("spatialrt_nav3d@sha256:")

    scorer = SpatialRTScorer(track="nav3d", adapter_name="spatialrt_nav3d", protocol={}, unit={})
    adapter = SpatialRTAdapter(
        scorer,
        adapter_name="spatialrt_nav3d",
        candidate_kind="agent_harness",
        fingerprint=fp,
        receipts_root=tmp_path,
    )
    adapter.validate_target({"adapter": "spatialrt_nav3d"})
    with pytest.raises(ValueError, match="spatialrt_nav3d"):
        adapter.validate_target({"adapter": "wrong_adapter"})


def test_spatialrt_isaaclab_per_task_projection(tmp_path: Path) -> None:
    from multivac_rsi.adapters import EvaluationReceipt
    from multivac_rsi.eval_broker import per_task_rows
    from multivac_rsi_evals_spatialrt.evaluation import SpatialRTAdapter, SpatialRTScorer

    scorer = SpatialRTScorer(track="isaaclab_manip", adapter_name="spatialrt_isaaclab_manip", protocol={}, unit={})
    adapter = SpatialRTAdapter(
        scorer,
        adapter_name="spatialrt_isaaclab_manip",
        candidate_kind="agent_harness",
        fingerprint="spatialrt_isaaclab_manip@sha256:" + "0" * 64,
        receipts_root=tmp_path,
    )
    receipt = EvaluationReceipt(
        adapter="spatialrt_isaaclab_manip",
        evaluator_fingerprint=adapter.fingerprint,
        model_fingerprint="1" * 64,
        metrics={"success_rate": 0.35, "nominal_success_rate": 0.4, "elevated_goal_sr": 0.3},
        artifact=str(tmp_path / "receipt.json"),
        metadata={
            "track": "isaaclab_manip",
            "nominal": {"episodes": 128, "success_rate": 0.4, "grasp_rate": 0.5, "episode_error_rate": 0.0, "wall_s": 0.2},
            "counterfactual": {"episodes": 128, "success_rate": 0.3, "grasp_rate": 0.45, "episode_error_rate": 0.0, "wall_s": 0.21},
            "pure_compute_post": {"pure_compute_verified": True},
        },
    )
    fb = adapter.project_feedback(receipt, policy={"feedback": "per_task", "metrics": ["success_rate"]})
    rows = per_task_rows(fb["per_task"], source="spatialrt_isaaclab_manip", measured_values_disclosed=True)
    assert set(rows) == {"nominal", "elevated_goal"}
    assert rows["nominal"]["measured_value"] == 0.4
    assert rows["elevated_goal"]["measured_value"] == 0.3
    assert "grasp=" in rows["elevated_goal"]["note"]
    fb_none = adapter.project_feedback(receipt, policy={"feedback": "none", "metrics": []})
    assert fb_none == {"metrics": {}}
