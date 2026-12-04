"""Batch 79a-1: deterministic OSWorld rollout video (trajectory.mp4) export,
validation, practice-only sealing, and optional observations.json declaration.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import stat
import subprocess

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = REPO_ROOT / "examples" / "task_packages" / "osworld_harness"

runner = importlib.import_module("examples.task_packages.osworld_harness.adapters.runner")
unit_loop = importlib.import_module("examples.task_packages.osworld_harness.adapters.unit_loop")
seal = importlib.import_module("examples.task_packages.osworld_harness.adapters.trajectory_seal")

PNG = b"\x89PNG\r\n\x1a\n" + b"x" * 64
MP4_VALID = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2avc1mp41" + b"\x00" * 64


def _write_steps(root: Path, steps: int = 2) -> unit_loop.TrajectoryWriter:
    writer = unit_loop.TrajectoryWriter(root)
    for idx in range(steps):
        writer.step(
            instruction="open calculator",
            harness="Inspect the screenshot before acting.",
            recent_actions=["click"] if idx else [],
            screenshot=PNG,
            reply=json.dumps({"action": "click", "x": 100 + idx, "y": 200}),
        )
    return writer


def _make_fake_ffmpeg(tmp_path: Path) -> Path:
    fake = tmp_path / "fake_ffmpeg"
    fake.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake.chmod(0o755)
    return fake


# ----------------------------------------------------------- unit_loop writer
def test_finalize_video_happy_path_and_facts_contract(tmp_path, monkeypatch):
    traj = tmp_path / "traj"
    writer = _write_steps(traj, steps=2)
    bytes_before = writer.bytes
    fake_ffmpeg = _make_fake_ffmpeg(tmp_path)
    calls = []

    def fake_run(argv, **kwargs):
        calls.append((list(argv), dict(kwargs)))
        out = Path(argv[-1])
        assert out.name == ".trajectory.tmp.mp4"
        out.write_bytes(MP4_VALID)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(unit_loop.subprocess, "run", fake_run)
    ok = writer.finalize_video(fps=2.0, timeout_s=15.0, ffmpeg_bin=str(fake_ffmpeg))

    assert ok is True
    assert writer.video_written is True
    assert (traj / "trajectory.mp4").read_bytes() == MP4_VALID
    assert not (traj / ".trajectory.tmp.mp4").exists()
    assert writer.bytes == bytes_before + len(MP4_VALID)

    facts = writer.facts()
    assert set(facts) == {"steps", "bytes", "truncated"}
    assert facts == {"steps": 2, "bytes": bytes_before + len(MP4_VALID), "truncated": False}

    assert len(calls) == 1
    argv, kwargs = calls[0]
    assert kwargs["shell"] is False
    assert kwargs["stdin"] is subprocess.DEVNULL
    assert kwargs["timeout"] == 15.0
    assert "-nostdin" in argv
    assert "-start_number" in argv and argv[argv.index("-start_number") + 1] == "0"
    assert "-framerate" in argv and argv[argv.index("-framerate") + 1] == "2.0"
    assert "-vf" in argv and argv[argv.index("-vf") + 1] == "scale=1280:-2"
    assert "libx264" in argv and "yuv420p" in argv and "+faststart" in argv


def test_finalize_video_skips_when_zero_steps_or_missing_ffmpeg(tmp_path, monkeypatch):
    writer = unit_loop.TrajectoryWriter(tmp_path / "empty")
    called = []
    monkeypatch.setattr(unit_loop.subprocess, "run", lambda *a, **k: called.append(a))
    assert writer.finalize_video(ffmpeg_bin=str(_make_fake_ffmpeg(tmp_path))) is False
    assert called == []

    writer2 = _write_steps(tmp_path / "no_bin", steps=1)
    monkeypatch.setattr(unit_loop.shutil, "which", lambda name: None)
    assert writer2.finalize_video(ffmpeg_bin="ffmpeg") is False
    assert not (tmp_path / "no_bin" / "trajectory.mp4").exists()
    assert called == []


@pytest.mark.parametrize("mode", ["nonzero", "timeout", "bad_magic", "too_large", "budget_cap"])
def test_finalize_video_fail_closed_cleans_temp_and_never_raises(tmp_path, monkeypatch, mode):
    traj = tmp_path / mode
    writer = _write_steps(traj, steps=2)
    if mode == "budget_cap":
        writer.max_bytes = writer.bytes + 16
    bytes_before = writer.bytes
    fake_ffmpeg = _make_fake_ffmpeg(tmp_path)

    def fake_run(argv, **kwargs):
        out = Path(argv[-1])
        if mode == "nonzero":
            out.write_bytes(MP4_VALID)
            return subprocess.CompletedProcess(argv, 1)
        if mode == "timeout":
            out.write_bytes(MP4_VALID)
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"])
        if mode == "bad_magic":
            out.write_bytes(b"NOT_AN_MP4_HEADER_BYTES")
            return subprocess.CompletedProcess(argv, 0)
        if mode == "too_large":
            out.write_bytes(MP4_VALID + b"\x00" * 512)
            return subprocess.CompletedProcess(argv, 0)
        if mode == "budget_cap":
            out.write_bytes(MP4_VALID)
            return subprocess.CompletedProcess(argv, 0)
        raise AssertionError(mode)

    monkeypatch.setattr(unit_loop.subprocess, "run", fake_run)
    max_bytes = 64 if mode == "too_large" else unit_loop.MAX_TRAJECTORY_VIDEO_BYTES
    ok = writer.finalize_video(max_bytes=max_bytes, ffmpeg_bin=str(fake_ffmpeg))

    assert ok is False
    assert writer.video_written is False
    assert writer.bytes == bytes_before
    assert not (traj / "trajectory.mp4").exists()
    assert not (traj / ".trajectory.tmp.mp4").exists()


# ------------------------------------------- runner validation & sealing
def _clean_export_with_video(root: Path, *, steps: int = 2, video: bytes | None = MP4_VALID) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for idx in range(steps):
        (root / ("step-%03d.png" % idx)).write_bytes(PNG)
        (root / ("step-%03d.json" % idx)).write_text(json.dumps({"step": idx}), encoding="utf-8")
    if video is not None:
        (root / "trajectory.mp4").write_bytes(video)
    return root


def test_validate_trajectory_export_accepts_valid_video_and_preserves_3_keys(tmp_path):
    root = _clean_export_with_video(tmp_path / "valid", steps=2)
    facts = runner.validate_trajectory_export(root)
    assert set(facts) == {"steps", "files", "bytes"}
    assert facts["steps"] == 2
    assert facts["files"] == 5
    assert facts["bytes"] > len(MP4_VALID)
    assert runner.MAX_TRAJECTORY_FILES == 121


def test_validate_trajectory_export_refuses_invalid_videos(tmp_path, monkeypatch):
    bad = _clean_export_with_video(tmp_path / "bad_magic", steps=1, video=b"RIFF\x00\x00\x00\x00AVI ")
    with pytest.raises(runner.OsWorldRunnerError, match="trajectory_video_invalid"):
        runner.validate_trajectory_export(bad)

    short = _clean_export_with_video(tmp_path / "short", steps=1, video=b"\x00\x00\x00ftyp")
    with pytest.raises(runner.OsWorldRunnerError, match="trajectory_video_invalid"):
        runner.validate_trajectory_export(short)

    orphan = _clean_export_with_video(tmp_path / "orphan", steps=0, video=MP4_VALID)
    with pytest.raises(runner.OsWorldRunnerError, match="trajectory_step_incomplete"):
        runner.validate_trajectory_export(orphan)

    unexpected = _clean_export_with_video(tmp_path / "unexpected", steps=1, video=None)
    (unexpected / "rollout.mp4").write_bytes(MP4_VALID)
    with pytest.raises(runner.OsWorldRunnerError, match="trajectory_member_unexpected"):
        runner.validate_trajectory_export(unexpected)

    sym = _clean_export_with_video(tmp_path / "symlink", steps=1, video=None)
    elsewhere = tmp_path / "outside.mp4"
    elsewhere.write_bytes(MP4_VALID)
    (sym / "trajectory.mp4").symlink_to(elsewhere)
    with pytest.raises(runner.OsWorldRunnerError, match="trajectory_member_not_a_file"):
        runner.validate_trajectory_export(sym)

    big = _clean_export_with_video(tmp_path / "big", steps=1, video=MP4_VALID)
    monkeypatch.setattr(runner, "MAX_TRAJECTORY_VIDEO_BYTES", 16)
    with pytest.raises(runner.OsWorldRunnerError, match="trajectory_video_too_large"):
        runner.validate_trajectory_export(big)


class _FakeTask:
    def __init__(self, task_id: str, category: str = "os"):
        self.task_id = task_id
        self.category = category


class _FakeTaskSets:
    def __init__(self, mapping):
        self._mapping = mapping
        self.splits = tuple(mapping.keys())

    def of(self, split: str):
        return self._mapping[split]


def test_trajectory_seal_publishes_practice_video_and_refuses_heldout(tmp_path):
    practice_task = _FakeTask("practice-task-01")
    heldout_task = _FakeTask("heldout-task-99")
    sets = _FakeTaskSets({"practice_n1_v1": [practice_task], "heldout_v1": [heldout_task]})

    agent_root = tmp_path / "workspace"
    agent_root.mkdir()
    src_practice = _clean_export_with_video(tmp_path / "host_practice", steps=2)
    dst_practice = agent_root / "data" / "trajectories" / "round-001" / runner.task_record_dirname(practice_task)

    receipt = seal.publish(
        src_practice, dst_practice, split="practice_n1_v1", gate="practice_n1_v1", agent_root=agent_root
    )
    assert receipt["steps"] == 2
    assert receipt["published_files"] == 5
    published_video = dst_practice / "trajectory.mp4"
    assert published_video.read_bytes() == MP4_VALID
    assert stat.S_IMODE(published_video.stat().st_mode) == seal.PUBLISHED_FILE_MODE
    assert seal.assert_sealed(agent_root, sets, gate="practice_n1_v1")["checked"] is True

    src_heldout = _clean_export_with_video(tmp_path / "host_heldout", steps=2)
    dst_heldout = agent_root / "data" / "trajectories" / "round-001" / runner.task_record_dirname(heldout_task)
    with pytest.raises(seal.TrajectorySealError):
        seal.publish(src_heldout, dst_heldout, split="heldout_v1", gate="practice_n1_v1", agent_root=agent_root)
    assert not dst_heldout.exists()


# ----------------------------------------- observations.json & protocol doc
def test_osworld_observations_declares_optional_practice_videos_channel():
    raw = json.loads((PACKAGE_ROOT / "observations.json").read_text(encoding="utf-8"))
    by_id = {ch["id"]: ch for ch in raw["channels"]}
    assert set(by_id) == {"screen", "practice_videos"}

    screen = by_id["screen"]
    assert screen["role"] == "inner_model"
    assert screen["modality"] == "image"
    assert screen["delivery"] == "step_request"
    assert screen["required"] is True

    videos = by_id["practice_videos"]
    assert videos["role"] == "outer_agent"
    assert videos["modality"] == "video"
    assert videos["delivery"] == "workspace_file"
    assert videos["paths"] == ["data/trajectories/*/*/trajectory.mp4"]
    assert videos["media_types"] == ["video/mp4"]
    assert videos["max_items"] == 200
    assert videos["max_bytes_per_item"] == runner.MAX_TRAJECTORY_VIDEO_BYTES == 32 * 1024 * 1024
    assert videos["max_total_bytes"] == 512 * 1024 * 1024
    assert videos["required"] is False

    # Once Batch 77a multimodal observation channels are present on the branch,
    # also validate end-to-end through load_package_declaration + resolve_plan.
    from multivac_rsi.observation import channels as obs_channels
    from multivac_rsi.observation import plan as obs_plan
    from multivac_rsi.observation.roles import OUTER_AGENT

    if "video" in obs_channels.CHANNEL_MODALITIES:
        manifest = json.loads((PACKAGE_ROOT / "manifest.json").read_text(encoding="utf-8"))
        decl = obs_channels.load_package_declaration(PACKAGE_ROOT, manifest)
        resolved = obs_plan.resolve_plan(decl)
        outer = [ch["id"] for ch in resolved.channels(OUTER_AGENT)]
        assert outer == ["practice_videos"]
        assert resolved.visible(OUTER_AGENT) == ["practice_videos"]


def test_agent_protocol_weights_documents_trajectory_video_and_seal():
    text = (PACKAGE_ROOT / "agent_protocol_weights.md").read_text(encoding="utf-8")
    assert "trajectory.mp4" in text
    assert "practice_videos" in text
    assert "ffmpeg" in text
    assert "held-out split" in text
    for forbidden in ("rjob", "pjlab", "brainpp", "rlaunch", "private_machine"):
        assert forbidden not in text.lower()
