"""Unit tests for Option A (`spatialrt_robocasa_vla`): RoboCasa365 on SpatialRT pure-CUDA
with a frozen SmolVLA inference shell and weights-only candidates (`candidate_kind="weights"`).
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "examples/task_packages/spatialrt_robocasa_vla"
RUN_CONFIG = ROOT / "examples/run_configs/spatialrt_robocasa_vla_configured.json"
PLUGIN_PYPROJECT = ROOT / "plugins/multivac-rsi-evals-spatialrt/pyproject.toml"

EXPECTED_ATOMIC_SEEN_12 = (
    "CloseBlenderLid",
    "CloseToasterOvenDoor",
    "OpenCabinet",
    "OpenStandMixerHead",
    "PickPlaceCounterToStove",
    "PickPlaceDrawerToCounter",
    "PickPlaceSinkToCounter",
    "PickPlaceToasterToCounter",
    "SlideDishwasherRack",
    "TurnOffStove",
    "TurnOnElectricKettle",
    "TurnOnSinkFaucet",
)


def _quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = [float(x) for x in q]
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qw * qz), 2.0 * (qx * qz + qw * qy)],
            [2.0 * (qx * qy + qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qw * qx)],
            [2.0 * (qx * qz - qw * qy), 2.0 * (qy * qz + qw * qx), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def test_mujoco_cam_to_ros_coordinate_conversion() -> None:
    from multivac_rsi_evals_spatialrt.mujoco_srt_bridge import (
        mujoco_cam_rotmat_to_ros,
        mujoco_cam_to_ros,
    )

    # Identity MuJoCo camera: +X right, +Y up, -Z forward.
    # In ROS frame (+X forward, +Y left, +Z up):
    #   ROS +X (col 0) = MuJoCo -Z = (0, 0, -1)
    #   ROS +Y (col 1) = MuJoCo -X = (-1, 0, 0)
    #   ROS +Z (col 2) = MuJoCo +Y = (0, 1, 0)
    pos_in = np.array([0.5, -0.25, 1.4], dtype=np.float64)
    cam_xmat_id = np.eye(3, dtype=np.float64)
    r_ros = mujoco_cam_rotmat_to_ros(cam_xmat_id)
    expected_r = np.array(
        [
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    assert np.allclose(r_ros, expected_r, atol=1e-6)
    assert np.isclose(np.linalg.det(r_ros), 1.0, atol=1e-6)
    assert np.allclose(r_ros.T @ r_ros, np.eye(3), atol=1e-6)

    pos_out, quat_wxyz = mujoco_cam_to_ros(pos_in, cam_xmat_id)
    assert np.allclose(pos_out, pos_in, atol=1e-6)
    assert np.isclose(np.linalg.norm(quat_wxyz), 1.0, atol=1e-6)
    assert np.allclose(_quat_wxyz_to_rotmat(quat_wxyz), expected_r, atol=1e-5)

    # Check flat (9,) cam_xmat input and xyzw ordering as well.
    pos_xyzw, quat_xyzw = mujoco_cam_to_ros(pos_in, cam_xmat_id.reshape(9), quat_order="xyzw")
    assert np.allclose(pos_xyzw, pos_in, atol=1e-6)
    reordered_wxyz = np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]], dtype=np.float64)
    assert np.allclose(_quat_wxyz_to_rotmat(reordered_wxyz), expected_r, atol=1e-5)

    # MuJoCo camera looking along world +X with +Z up and -Y right:
    #   MuJoCo +X (right) = (0, -1, 0)
    #   MuJoCo +Y (up)    = (0,  0, 1)
    #   MuJoCo +Z (back)  = (-1, 0, 0)  -> -Z (forward) = (+1, 0, 0)
    # ROS frame should match world identity (+X fwd, +Y left, +Z up).
    cam_xmat_world_fwd = np.column_stack(
        [
            np.array([0.0, -1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            np.array([-1.0, 0.0, 0.0]),
        ]
    )
    r_ros_fwd = mujoco_cam_rotmat_to_ros(cam_xmat_world_fwd)
    assert np.allclose(r_ros_fwd, np.eye(3), atol=1e-6)
    _, q_fwd = mujoco_cam_to_ros(np.zeros(3), cam_xmat_world_fwd)
    assert np.allclose(_quat_wxyz_to_rotmat(q_fwd), np.eye(3), atol=1e-5)

    # Arbitrary rotation preserving handedness: MuJoCo -Z -> ROS +X, +X -> -Y, +Y -> +Z.
    theta = 0.73
    rz = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    cam_xmat_rot = rz @ cam_xmat_world_fwd
    r_ros_rot = mujoco_cam_rotmat_to_ros(cam_xmat_rot)
    assert np.allclose(r_ros_rot[:, 0], -cam_xmat_rot[:, 2], atol=1e-6)
    assert np.allclose(-r_ros_rot[:, 1], cam_xmat_rot[:, 0], atol=1e-6)
    assert np.allclose(r_ros_rot[:, 2], cam_xmat_rot[:, 1], atol=1e-6)
    _, q_rot = mujoco_cam_to_ros(pos_in, cam_xmat_rot)
    assert np.allclose(_quat_wxyz_to_rotmat(q_rot), r_ros_rot, atol=1e-5)


def test_validate_vla_weights_candidate_accepts_full_and_lora_and_rejects_python(tmp_path: Path) -> None:
    from multivac_rsi_evals_spatialrt.robocasa_vla_eval import validate_vla_weights_candidate

    # 1. Full SmolVLA checkpoint (model.safetensors + config.json)
    full_dir = tmp_path / "full_ckpt"
    full_dir.mkdir()
    (full_dir / "model.safetensors").write_bytes(b"fake-safetensors")
    (full_dir / "config.json").write_text(json.dumps({"type": "smolvla"}), encoding="utf-8")
    full_info = validate_vla_weights_candidate(full_dir)
    assert full_info is not None

    # 2. PEFT/LoRA adapter (adapter_model.safetensors + adapter_config.json)
    lora_dir = tmp_path / "lora_ckpt"
    lora_dir.mkdir()
    (lora_dir / "adapter_model.safetensors").write_bytes(b"fake-lora")
    (lora_dir / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 8}), encoding="utf-8")
    lora_info = validate_vla_weights_candidate(lora_dir)
    assert lora_info is not None

    # 3. Baseline descriptor (reference=True)
    baseline_dir = PACKAGE / "baseline/weights"
    base_info = validate_vla_weights_candidate(baseline_dir, reference=True)
    assert base_info is not None

    # 4. HARD REJECT any directory containing .py files (even alongside valid weights!)
    py_only = tmp_path / "harness_only"
    py_only.mkdir()
    (py_only / "harness.py").write_text("class Harness: pass\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Python|\\.py|frozen"):
        validate_vla_weights_candidate(py_only)

    smuggled_top = tmp_path / "lora_with_harness"
    smuggled_top.mkdir()
    (smuggled_top / "adapter_model.safetensors").write_bytes(b"fake-lora")
    (smuggled_top / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}), encoding="utf-8")
    (smuggled_top / "harness.py").write_text("def cheat(): return [0]*12\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Python|\\.py|frozen"):
        validate_vla_weights_candidate(smuggled_top)

    smuggled_nested = tmp_path / "full_with_nested_py"
    (smuggled_nested / "sub").mkdir(parents=True)
    (smuggled_nested / "model.safetensors").write_bytes(b"fake-weights")
    (smuggled_nested / "config.json").write_text("{}", encoding="utf-8")
    (smuggled_nested / "sub" / "helper.py").write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Python|\\.py|frozen"):
        validate_vla_weights_candidate(smuggled_nested)

    # 5. Reject empty / incomplete weights dir
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError):
        validate_vla_weights_candidate(empty_dir)


def test_robocasa_srt_env_and_create_train_env_refuse_heldout_splits() -> None:
    from multivac_rsi_evals_spatialrt.robocasa_srt_env import (
        RoboCasaSpatialRTEnv,
        create_train_env,
    )

    for forbidden in ("dev", "validation", "test", "target"):
        with pytest.raises((PermissionError, ValueError)):
            create_train_env("CloseFridge", split=forbidden, enforce_pure_compute=False)
        with pytest.raises((PermissionError, ValueError)):
            RoboCasaSpatialRTEnv("CloseFridge", split=forbidden, enforce_pure_compute=False)

    # Also verify target object_split is refused by create_train_env.
    with pytest.raises((PermissionError, ValueError)):
        create_train_env("CloseFridge", split="train", object_split="target", enforce_pure_compute=False)


def test_adapter_remote_gpu_lease_receipt_and_12_atomic_seen_per_task_rows(tmp_path: Path) -> None:
    from multivac_rsi.adapters import EvaluationReceipt
    from multivac_rsi.compute.lease import Role
    from multivac_rsi.eval_broker import per_task_rows
    from multivac_rsi_evals_spatialrt.robocasa_vla_eval import (
        ADAPTER,
        ATOMIC_SEEN_12_TASKS,
        CANDIDATE_KIND,
        REQUIRED_DEVICES,
        SpatialRTRoboCasaVLAAdapter,
        SpatialRTRoboCasaVLAScorer,
        evaluator_fingerprint,
    )

    assert ADAPTER == "spatialrt_robocasa_vla"
    assert CANDIDATE_KIND == "weights"
    assert REQUIRED_DEVICES == ()
    assert set(ATOMIC_SEEN_12_TASKS) == set(EXPECTED_ATOMIC_SEEN_12)
    assert len(ATOMIC_SEEN_12_TASKS) == 12

    cand = tmp_path / "lora_candidate"
    cand.mkdir()
    (cand / "adapter_model.safetensors").write_bytes(b"fake-lora-weights")
    (cand / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 16}), encoding="utf-8")

    per_task_payload = {
        task: {
            "measured_value": round(0.25 + 0.05 * (idx % 4), 4),
            "seconds": 12.5 + idx,
            "note": f"succ={1 + (idx % 2)}/2 err=0",
        }
        for idx, task in enumerate(ATOMIC_SEEN_12_TASKS)
    }
    mean_sr = sum(row["measured_value"] for row in per_task_payload.values()) / len(per_task_payload)

    fake_unit_result = {
        "schema_version": "multivac_rsi.spatialrt_robocasa_vla_unit_result.v1",
        "adapter": ADAPTER,
        "split": "dev",
        "candidate_kind": "weights",
        "metrics": {
            "success_rate": mean_sr,
            "episode_error_rate": 0.0,
            "avg_episode_steps": 180.0,
        },
        "per_task": per_task_payload,
        "pure_compute_pre": {"pure_compute_verified": True, "loaded_graphics_libs": []},
        "pure_compute_post": {"pure_compute_verified": True, "loaded_graphics_libs": []},
        "power_telemetry": {"samples": 20, "avg_w": 560.0, "min_w": 450.0, "max_w": 640.0, "avg_util_pct": 88.0},
    }
    fetched_file = tmp_path / "fetched_unit_result.json"
    fetched_file.write_text(json.dumps(fake_unit_result), encoding="utf-8")

    calls: list[str] = []

    class FakeCompute:
        def request_ready(self, spec, timeout_s=None):
            assert spec.role == Role.HEVAL
            assert spec.gpu == 1
            assert tuple(getattr(spec, "devices", ()) or ()) == ()
            calls.append("request_ready")
            return "lease-heval-1"

        def put(self, lease, src, dst):
            assert lease == "lease-heval-1"
            calls.append(f"put:{dst}")

        def exec(self, lease, cmd, env=None, timeout_s=None):
            assert lease == "lease-heval-1"
            if env is not None:
                assert env.get("NVIDIA_DRIVER_CAPABILITIES", "compute,utility") == "compute,utility"
            calls.append("exec")
            return type("ExecResult", (), {"ok": True, "exit_code": 0, "returncode": 0, "stdout": "ok\n", "stderr": ""})()

        def get(self, lease, src):
            assert lease == "lease-heval-1"
            calls.append(f"get:{src}")
            return "artifact-unit-result"

        def release(self, lease):
            assert lease == "lease-heval-1"
            calls.append("release")

    class FakeArtifacts:
        def resolve(self, ref):
            assert ref == "artifact-unit-result"
            return fetched_file

    class FakeHost:
        def __init__(self) -> None:
            self.compute = FakeCompute()
            self.artifacts = FakeArtifacts()

        def host_compute(self):
            return self.compute

    proto = {
        "adapter": ADAPTER,
        "split": "dev",
        "candidate_kind": CANDIDATE_KIND,
        "tasks": list(ATOMIC_SEEN_12_TASKS),
        "episodes_per_task": 2,
        "source_root": str(tmp_path / "robocasa365_src"),
        "pure_compute_only": True,
    }
    fp = evaluator_fingerprint(proto)
    assert fp.startswith("spatialrt_robocasa_vla@sha256:")

    scorer = SpatialRTRoboCasaVLAScorer(
        FakeHost(),
        protocol=proto,
        unit={
            "image": "registry.example/spatialrt-robocasa@sha256:" + "a" * 64,
            "python": "/opt/robocasa-env/bin/python",
            "cpu": 16,
            "mem_gb": 64,
            "wall_s": 1800,
        },
        forbidden_agent_root=tmp_path / "live_agent",
    )
    adapter = SpatialRTRoboCasaVLAAdapter(
        scorer,
        fingerprint=fp,
        receipts_root=tmp_path / "heval",
    )
    receipt = adapter.score(
        cand,
        {"adapter": ADAPTER, "split": "dev", "execution_context": {"purpose": "candidate"}},
        run_dir=tmp_path / "run_cand",
    )
    assert isinstance(receipt, EvaluationReceipt)
    assert Path(receipt.artifact).is_file()
    assert receipt.metrics["success_rate"] == pytest.approx(mean_sr)
    assert receipt.metrics["episode_error_rate"] == 0.0
    assert "request_ready" in calls and "exec" in calls and "release" in calls
    assert calls[-1] == "release"

    fb = adapter.project_feedback(
        receipt,
        policy={"feedback": "per_task", "metrics": ["success_rate", "episode_error_rate"]},
    )
    assert fb["metrics"]["success_rate"] == pytest.approx(mean_sr)
    rows = per_task_rows(fb["per_task"], source=ADAPTER, measured_values_disclosed=True)
    assert len(rows) == 12
    assert set(rows) == set(ATOMIC_SEEN_12_TASKS)
    for task in ATOMIC_SEEN_12_TASKS:
        assert rows[task]["measured_value"] == pytest.approx(per_task_payload[task]["measured_value"])
        assert "succ=" in rows[task]["note"]

    fb_agg = adapter.project_feedback(receipt, policy={"feedback": "aggregate", "metrics": ["success_rate"]})
    assert "per_task" not in fb_agg
    assert fb_agg["metrics"]["success_rate"] == pytest.approx(mean_sr)

    fb_none = adapter.project_feedback(receipt, policy={"feedback": "none", "metrics": []})
    assert fb_none == {"metrics": {}}

    # Verify release is ALWAYS called in finally even when exec fails.
    fail_calls: list[str] = []

    class FailingCompute(FakeCompute):
        def request_ready(self, spec, timeout_s=None):
            fail_calls.append("request_ready")
            return "lease-fail-1"

        def put(self, lease, src, dst):
            fail_calls.append("put")

        def exec(self, lease, cmd, env=None, timeout_s=None):
            fail_calls.append("exec")
            raise RuntimeError("simulated heval crash")

        def release(self, lease):
            assert lease == "lease-fail-1"
            fail_calls.append("release")

    class FailingHost:
        def __init__(self) -> None:
            self.compute = FailingCompute()

        def host_compute(self):
            return self.compute

    fail_scorer = SpatialRTRoboCasaVLAScorer(
        FailingHost(),
        protocol=proto,
        unit={
            "image": "registry.example/spatialrt-robocasa@sha256:" + "a" * 64,
            "python": "/opt/robocasa-env/bin/python",
            "cpu": 16,
            "mem_gb": 64,
            "wall_s": 1800,
        },
    )
    fail_adapter = SpatialRTRoboCasaVLAAdapter(
        fail_scorer,
        fingerprint=fp,
        receipts_root=tmp_path / "heval_fail",
    )
    with pytest.raises(RuntimeError, match="simulated heval crash"):
        fail_adapter.score(
            cand,
            {"adapter": ADAPTER, "split": "dev"},
            run_dir=tmp_path / "run_fail",
        )
    assert fail_calls[-1] == "release"


def test_entrypoint_capabilities_and_required_devices() -> None:
    from multivac_rsi_evals_spatialrt.robocasa_vla_eval import (
        ADAPTER,
        CANDIDATE_KIND,
        REQUIRED_DEVICES,
        SpatialRTRoboCasaVLAEvaluation,
        backend_capabilities,
    )

    assert REQUIRED_DEVICES == ()
    assert CANDIDATE_KIND == "weights"
    assert ADAPTER == "spatialrt_robocasa_vla"

    from multivac_rsi.plugin_reference import resolve

    pyproject_text = PLUGIN_PYPROJECT.read_text(encoding="utf-8")
    assert "spatialrt-robocasa-vla" in pyproject_text
    assert "SpatialRTRoboCasaVLAEvaluation" in pyproject_text
    (entry,) = resolve("multivac_rsi.task_evaluations", ("spatialrt-robocasa-vla",))
    assert entry.load() is SpatialRTRoboCasaVLAEvaluation

    cfg = json.loads(RUN_CONFIG.read_text(encoding="utf-8"))
    eval_opts = dict(cfg["task_setup"]["options"]["evaluation"]["options"])
    plugin = SpatialRTRoboCasaVLAEvaluation(**eval_opts)
    fields = plugin.evaluation_fields()
    assert fields["execution_mode"] == "async"
    assert fields["candidate_kind"] == "weights"
    assert fields["adapter"] == "spatialrt_robocasa_vla"
    assert plugin.evaluation_capabilities().asynchronous is True

    eval_cfg = json.loads((PACKAGE / "evaluation.json").read_text(encoding="utf-8"))
    caps = backend_capabilities()
    assert eval_cfg["targets"]
    for target in eval_cfg["targets"]:
        assert caps.unsupported(target) == [], target["id"]
        assert caps.unsupported({**target, "split": "test", "feedback": "none"}) == []


def test_task_package_and_public_run_config_validity() -> None:
    from multivac_rsi.compute.lease import Role
    from multivac_rsi.spec import NetworkMode
    from multivac_rsi.task_package import load_task_package

    required_files = (
        "task_spec.json",
        "evaluation.json",
        "manifest.json",
        "monitor_rules.json",
        "targets.json",
        "opening_brief.md",
        "agent_protocol.md",
        "README.md",
        "baseline/weights/baseline_weights.json",
    )
    for rel in required_files:
        assert (PACKAGE / rel).is_file(), f"missing task package file: {rel}"

    # No Python files allowed in baseline/weights.
    assert list((PACKAGE / "baseline/weights").rglob("*.py")) == []

    pkg = load_task_package(PACKAGE)
    assert pkg.host.run_intent.candidate_kind == "weights"
    assert pkg.host.task_spec.extra["candidate_kind"] == "weights"
    assert pkg.host.evaluation_config.execution_target()["candidate_kind"] == "weights"
    assert pkg.host.evaluation_config.execution_target()["adapter"] == "spatialrt_robocasa_vla"

    roles = pkg.host.task_spec.roles
    assert roles[Role.TRAIN].max_gpu == 1 and roles[Role.TRAIN].network == NetworkMode.OPEN
    assert roles[Role.ENV].max_gpu == 1 and roles[Role.ENV].network == NetworkMode.OPEN
    assert roles[Role.HEVAL].max_gpu == 1 and roles[Role.HEVAL].network == NetworkMode.OPEN
    assert roles[Role.AGENT].max_gpu == 0 and roles[Role.AGENT].network == NetworkMode.OPEN
    assert roles[Role.WORKER].max_gpu == 0 and roles[Role.WORKER].network == NetworkMode.OPEN
    assert pkg.host.task_spec.agent_requestable == frozenset({Role.TRAIN, Role.ENV, Role.WORKER})

    brief = (PACKAGE / "opening_brief.md").read_text(encoding="utf-8")
    protocol = (PACKAGE / "agent_protocol.md").read_text(encoding="utf-8")
    for text in (brief, protocol):
        assert "smolvla_robocasa" in text
        assert "NVIDIA_DRIVER_CAPABILITIES=compute,utility" in text
        assert "adapter_model.safetensors" in text
        assert "model.safetensors" in text
        assert ".py" in text

    cfg = json.loads(RUN_CONFIG.read_text(encoding="utf-8"))
    assert cfg["schema_version"] == "multivac_rsi.run_config.v1"
    assert cfg["package"] == "../task_packages/spatialrt_robocasa_vla"
    ts_opts = cfg["task_setup"]["options"]
    assert ts_opts["evaluation"]["plugin"] == "spatialrt-robocasa-vla"
    assert ts_opts["sources"]["spatialrt_sdk"]["path"] == (
        "{config_dir}/../../plugins/multivac-rsi-evals-spatialrt/src/multivac_rsi_evals_spatialrt"
    )
    assert ts_opts["sources"]["robocasa365"]["path"] == "{site:rsi_root}/source/sources/robocasa365"
    assert ts_opts["overrides"]["lease_images"]["train"] == "{site:spatialrt_robocasa_image}"
    assert ts_opts["overrides"]["lease_images"]["env"] == "{site:spatialrt_robocasa_image}"
    assert ts_opts["overrides"]["lease_images"]["worker"] == "{site:agent_runner_image}"
    assert cfg["agent"]["env"]["NVIDIA_DRIVER_CAPABILITIES"] == "compute,utility"
    assert "rjob-gpu-render" not in json.dumps(cfg)
    assert ts_opts["evaluation"]["options"].get("devices", ()) == ()
    ev_compute = ts_opts["evaluation"]["options"]["evaluator_compute"]
    assert ev_compute["backend"] == "rjob"
    assert ev_compute["options"]["job_prefix"] == "srt-rc-heval"
    assert ev_compute["options"]["placeholder_max_s"] == 190000
    assert ev_compute["options"]["rsi_host_root"] == "{run_dir}/heval_device"
    assert ev_compute["options"]["transfer_temp_root"] == "{run_dir}/heval_device/transfer_temp"
    assert ev_compute["options"]["image"] == "{site:spatialrt_robocasa_image}"
    assert ev_compute["options"].get("devices", ()) == ()

    seeds = {item["to"]: item["from"] for item in ts_opts["workspace"]["seed"]}
    assert seeds["self/weights"] == "package:baseline/weights"
    assert seeds["train_sdk/multivac_rsi_evals_spatialrt"] == "source:spatialrt_sdk"


def test_zero_site_leaks_in_package_config_and_tests() -> None:
    spec = importlib.util.spec_from_file_location("site_leak_check", ROOT / "scripts/site_leak_check.py")
    assert spec is not None and spec.loader is not None
    slc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(slc)

    files_to_scan = sorted(p for p in PACKAGE.rglob("*") if p.is_file()) + [RUN_CONFIG, Path(__file__)]
    shape_hits: list[str] = []
    for path in files_to_scan:
        rel = path.relative_to(ROOT)
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            for hit in slc.shapes_in(line):
                shape_hits.append(f"{rel}:{lineno}: {hit}")
    assert shape_hits == [], f"site-shaped leaks found: {shape_hits}"

    # Also check against any discovered local site profile values (if present on this host).
    profiles = slc.site_profiles(ROOT)
    site_values: set[str] = set()
    for profile_path in profiles:
        try:
            site_values |= slc.identifying(json.loads(profile_path.read_text(encoding="utf-8")))
        except Exception:
            continue
    value_hits: list[str] = []
    for path in files_to_scan:
        text = path.read_text(encoding="utf-8")
        for val in sorted(site_values):
            if val in text:
                value_hits.append(f"{path.relative_to(ROOT)}: {val}")
    assert value_hits == [], f"site profile values leaked: {value_hits}"
