"""Unit & decoupling tests for the pure-CUDA SpatialRT embodied RSI plugin (Route 1 & Route 2)."""
from __future__ import annotations

import json
from pathlib import Path
import pytest

import multivac_rsi  # noqa: F401 - activates plugins/*/src on sys.path
from multivac_rsi import task_evaluation
from multivac_rsi_evals_spatialrt import (
    ALLOWED_COLLECTION_SPLITS,
    SpatialRTDataCollector,
    SpatialRTIsaacLabEvaluation,
    SpatialRTNav3DEvaluation,
    assert_pure_compute_environment,
)
from multivac_rsi_evals_spatialrt.safety import scan_loaded_graphics_libs

ROOT = Path(__file__).resolve().parents[1]


def test_spatialrt_plugins_registered_and_require_no_egl_device():
    roles = task_evaluation.registered_roles()
    assert roles.get("spatialrt-nav3d") == "scorer"
    assert roles.get("spatialrt-isaaclab") == "scorer"

    nav = task_evaluation.load_task_evaluation("spatialrt-nav3d", {"split": "dev"})
    isaac = task_evaluation.load_task_evaluation("spatialrt-isaaclab", {"split": "dev"})
    assert isinstance(nav, SpatialRTNav3DEvaluation)
    assert isinstance(isaac, SpatialRTIsaacLabEvaluation)
    assert nav.evaluation_fields()["required_devices"] == []
    assert isaac.evaluation_fields()["required_devices"] == []
    assert "embodied" in nav.evaluation_capabilities().modalities
    assert "embodied" in isaac.evaluation_capabilities().modalities
    assert "agent_harness" in nav.evaluation_capabilities().candidate_kinds
    assert "weights" in nav.evaluation_capabilities().candidate_kinds
    assert "agent_harness" in isaac.evaluation_capabilities().candidate_kinds
    assert "weights" in isaac.evaluation_capabilities().candidate_kinds


def test_collector_strictly_refuses_held_out_splits():
    assert ALLOWED_COLLECTION_SPLITS == frozenset({"train"})

    class _DummyEnv:
        track = "nav3d"
        num_envs = 4

    for forbidden in ("dev", "validation", "test", "heldout"):
        with pytest.raises(PermissionError, match="held-out split"):
            SpatialRTDataCollector(_DummyEnv(), split=forbidden)

    ok = SpatialRTDataCollector(_DummyEnv(), split="train")
    assert ok.split == "train"


def test_pure_compute_safety_guard_blocks_graphics_env_and_egl_maps(monkeypatch, tmp_path):
    monkeypatch.setenv("NVIDIA_DRIVER_CAPABILITIES", "compute,utility,graphics")
    with pytest.raises(RuntimeError, match="Xid 109"):
        assert_pure_compute_environment()

    monkeypatch.setenv("NVIDIA_DRIVER_CAPABILITIES", "compute,utility")
    fake_maps = tmp_path / "maps"
    fake_maps.write_text(
        "7f0000-7f1000 r-xp 00000000 00:00 0 /usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0\n"
        "7f2000-7f3000 r-xp 00000000 00:00 0 /usr/lib/x86_64-linux-gnu/libcudart.so.13\n",
        encoding="utf-8",
    )
    hits = scan_loaded_graphics_libs(fake_maps)
    assert hits == ["/usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0"]

    clean_maps = tmp_path / "clean_maps"
    clean_maps.write_text("7f2000-7f3000 r-xp 00000000 00:00 0 /usr/lib/x86_64-linux-gnu/libcudart.so.13\n", encoding="utf-8")
    assert scan_loaded_graphics_libs(clean_maps) == []


def test_spatialrt_public_dockerfile_is_pure_compute_and_zero_site_leaks():
    df = (ROOT / "docker/spatialrt/Dockerfile").read_text(encoding="utf-8")
    assert "AS spatialrt-nav3d" in df
    assert "AS spatialrt-isaaclab" in df
    assert "NVIDIA_DRIVER_CAPABILITIES=compute,utility" in df
    assert "graphics" not in df.split("NVIDIA_DRIVER_CAPABILITIES=")[1].splitlines()[0]
    assert "pjlab" not in df.lower()


def test_spatialrt_task_packages_and_run_configs_are_well_formed_and_decoupled():
    for pkg_name, cfg_name, expected_plugin in (
        ("spatialrt_nav3d", "spatialrt_nav3d_configured.json", "spatialrt-nav3d"),
        ("spatialrt_isaaclab_manip", "spatialrt_isaaclab_manip_configured.json", "spatialrt-isaaclab"),
    ):
        pkg = ROOT / "examples/task_packages" / pkg_name
        assert (pkg / "manifest.json").is_file()
        assert (pkg / "task_spec.json").is_file()
        assert (pkg / "baseline/harness/harness.py").is_file()
        assert not (pkg / "adapters").exists(), "adapters must live in plugins/, never inside task_packages/"

        cfg = json.loads((ROOT / "examples/run_configs" / cfg_name).read_text(encoding="utf-8"))
        ev = cfg["task_setup"]["options"]["evaluation"]
        assert ev["plugin"] == expected_plugin
        assert cfg["agent"]["env"]["NVIDIA_DRIVER_CAPABILITIES"] == "compute,utility"

    # Strict core decoupling: src/multivac_rsi/ must never hardcode spatialrt
    for py_file in (ROOT / "src/multivac_rsi").rglob("*.py"):
        text = py_file.read_text(encoding="utf-8", errors="ignore").lower()
        assert "spatialrt" not in text, f"core file {py_file} must not hardcode spatialrt"


def test_spatialrt_fingerprint_and_target_validation(tmp_path: Path) -> None:
    from multivac_rsi_evals_spatialrt.evaluation import (
        SpatialRTAdapter,
        SpatialRTScorer,
        evaluator_fingerprint,
    )

    fp = evaluator_fingerprint({"adapter": "spatialrt_nav3d", "split": "dev", "num_episodes": 64})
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
