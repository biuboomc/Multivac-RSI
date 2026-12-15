"""PR 4 acceptance & negative tests: μ-Bench audio, camera, data source, examples, docs, and skills."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

from conftest import make_task
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.host import Host
from multivac_rsi.logical_devices import (
    ArtifactPublisher,
    DeviceAccessError,
    DeviceConfigError,
    DeviceValidationError,
    LogicalDeviceAction,
    LogicalDeviceRegistry,
    ObservationBindingRule,
    discover_observation_sources,
    resolve_bindings,
)
from multivac_rsi.observation.sealing import sealed_digests
from multivac_rsi.run_config import RunConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

mubench_ld = importlib.import_module("multivac_rsi_evals_mubench.logical_device")
from examples.logical_devices import (
    CatalogDataSourceProvider,
    SimulatedCameraProvider,
)

WAV_HEADER = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 32


def test_pr4_mubench_audio_device_plugs_in_without_core_changes(tmp_path):
    pub_root = tmp_path / "audio_pub"
    pub_root.mkdir()
    good_wav = pub_root / "dev_clip_1.wav"
    good_wav.write_bytes(WAV_HEADER + b"dev-audio-bytes")

    sealed_dir = tmp_path / "sealed_unseen"
    sealed_dir.mkdir()
    sealed_wav = sealed_dir / "unseen_1.wav"
    sealed_wav.write_bytes(WAV_HEADER + b"SECRET_UNSEEN_AUDIO_99")
    leaked_copy = pub_root / "disguised.wav"
    leaked_copy.write_bytes(WAV_HEADER + b"SECRET_UNSEEN_AUDIO_99")

    clips = {
        "clip-1": {
            "split": "dev",
            "sample_rate_hz": 16000,
            "duration_s": 2.5,
            "transcript": "Check flight status for tomorrow.",
            "tool_feedback": "status=on_time",
            "audio_ref": "audio-dev-1",
            "audio_path": str(good_wav),
        },
        "clip-leaked": {
            "split": "dev",
            "sample_rate_hz": 16000,
            "duration_s": 1.0,
            "transcript": "Disguised sealed clip",
            "audio_ref": "audio-leak",
            "audio_path": str(leaked_copy),
        },
        "clip-unseen": {
            "split": "unseen",
            "sample_rate_hz": 16000,
            "duration_s": 3.0,
            "transcript": "Must never be readable",
            "audio_ref": "audio-unseen",
        },
    }

    reg = LogicalDeviceRegistry(load_entry_points=False)
    reg.register("mubench", mubench_ld.MuBenchAudioDeviceProvider(clips))

    # Held-out splits (unseen / validation / heldout / test) MUST fail closed at bind time
    for bad_split in ("validation", "unseen", "heldout", "test"):
        with pytest.raises(DeviceConfigError):
            resolve_bindings(
                [
                    {
                        "device_id": "mubench_audio",
                        "provider": "mubench",
                        "grants": [{"capability_id": "audio.observe", "mode": "managed", "audience": "outer_agent", "split": bad_split}],
                    }
                ],
                registry=reg,
            )

    bound = resolve_bindings(
        [
            {
                "device_id": "mubench_audio",
                "provider": "mubench",
                "options": {"allowed_splits": ["practice", "dev"], "max_clips": 6, "max_turns": 10},
                "grants": [
                    {"capability_id": "audio.observe", "mode": "managed", "audience": "outer_agent", "split": "dev"},
                    {
                        "capability_id": "audio.collect",
                        "mode": "managed",
                        "audience": "outer_agent",
                        "split": "dev",
                        "limits": {"max_clips": 2, "max_turns": 4},
                    },
                ],
            }
        ],
        registry=reg,
    )

    # Discovery lists audio observation sources without auto-publishing
    disc = discover_observation_sources(bound)
    assert [d["source_id"] for d in disc] == ["mubench_dialogue_traces", "mubench_practice_audio"]
    assert all(d["published"] is False for d in disc)

    publisher = ArtifactPublisher(
        allowed_roots=[pub_root],
        rules=[
            ObservationBindingRule(
                source_id="mubench_practice_audio",
                device_id="mubench_audio",
                capability_id="audio.observe",
                modality="audio",
                delivery="workspace_file",
                allowed_audiences=frozenset({"outer_agent"}),
                allowed_splits=frozenset({"dev", "practice"}),
                allowed_extensions=frozenset({".wav"}),
                max_bytes=1024 * 1024,
            )
        ],
        sealed_digests=sealed_digests([sealed_dir]),
        platform_run_id="run-mb",
    )

    action = LogicalDeviceAction(bound, run_id="run-mb", journal_dir=tmp_path / "ctrl", publisher=publisher)
    desc = action.call("describe", {"device_id": "mubench_audio"})
    rev = desc["descriptor_revision"]
    st = action.call("state", {"device_id": "mubench_audio"})
    assert st["modality"] == "audio"
    assert st["verification_status"] == "simulated_fixture"

    # Authorized dev clip succeeds and publishes audio artifact
    obs = action.call("call", {
        "device_id": "mubench_audio",
        "capability_id": "audio.observe",
        "expected_descriptor_revision": rev,
        "request_id": "mb-obs-1",
        "arguments": {"clip_id": "clip-1"},
    })
    assert obs["status"] == "succeeded"
    assert obs["result"]["transcript"] == "Check flight status for tomorrow."
    assert len(obs["artifact_refs"]) == 1

    # Unseen split clip refused uniformly with not_available
    with pytest.raises(DeviceAccessError) as e_unseen:
        action.call("call", {
            "device_id": "mubench_audio",
            "capability_id": "audio.observe",
            "expected_descriptor_revision": rev,
            "request_id": "mb-obs-unseen",
            "arguments": {"clip_id": "clip-unseen"},
        })
    assert e_unseen.value.code == "not_available"

    # Disguised byte-identical sealed audio rejected by ArtifactPublisher
    with pytest.raises(DeviceAccessError) as e_seal:
        action.call("call", {
            "device_id": "mubench_audio",
            "capability_id": "audio.observe",
            "expected_descriptor_revision": rev,
            "request_id": "mb-obs-leak",
            "arguments": {"clip_id": "clip-leaked"},
        })
    assert e_seal.value.code == "publication_rejected"

    # Bounded audio.collect respects narrowed limits (max_clips=2, max_turns=4)
    col_ok = action.call("call", {
        "device_id": "mubench_audio",
        "capability_id": "audio.collect",
        "expected_descriptor_revision": rev,
        "request_id": "mb-col-1",
        "arguments": {"prompts": ["p1", "p2"], "max_turns": 3},
    })
    assert col_ok["status"] == "succeeded"
    assert col_ok["result"]["dialogues_collected"] == 2
    assert col_ok["result"]["turns_executed"] == 6
    assert col_ok["result"]["verification_status"] == "simulated_fixture"

    with pytest.raises(DeviceValidationError) as e_lim:
        action.call("call", {
            "device_id": "mubench_audio",
            "capability_id": "audio.collect",
            "expected_descriptor_revision": rev,
            "request_id": "mb-col-over",
            "arguments": {"prompts": ["p1", "p2", "p3"], "max_turns": 3},
        })
    assert e_lim.value.code == "limit_exceeded"
    bound.close()


def test_pr4_camera_component_and_collection_and_datasource_examples(tmp_path):
    # 1. Single-camera Component (omitted member) vs Multi-camera Collection (explicit member required)
    out_dir = tmp_path / "cam_out"
    reg = LogicalDeviceRegistry(load_entry_points=False)
    reg.register("single_cam", SimulatedCameraProvider({"front": {"width": 320, "height": 240, "output_dir": out_dir}}))
    reg.register("cam_rig", SimulatedCameraProvider({
        "front": {"width": 320, "height": 240, "output_dir": out_dir},
        "wrist": {"width": 160, "height": 120, "output_dir": out_dir},
    }))

    # Multi-camera Collection MUST reject omitting member
    with pytest.raises(DeviceConfigError):
        resolve_bindings(
            [
                {
                    "device_id": "rig",
                    "provider": "cam_rig",
                    "grants": [{"capability_id": "camera.observe", "mode": "managed", "audience": "outer_agent", "split": "practice"}],
                }
            ],
            registry=reg,
        )

    bound_cams = resolve_bindings(
        [
            {
                "device_id": "cam_single",
                "provider": "single_cam",
                "grants": [
                    {"capability_id": "camera.observe", "mode": "managed", "audience": "outer_agent", "split": "practice"},
                    {
                        "capability_id": "camera.collect",
                        "mode": "managed",
                        "audience": "outer_agent",
                        "split": "practice",
                        "limits": {"max_fps": 10, "max_duration_s": 2.0},
                    },
                ],
            },
            {
                "device_id": "cam_wrist",
                "provider": "cam_rig",
                "member": "wrist",
                "grants": [{"capability_id": "camera.observe", "mode": "managed", "audience": "outer_agent", "split": "practice"}],
            },
        ],
        registry=reg,
    )

    pub = ArtifactPublisher(
        allowed_roots=[out_dir],
        rules=[
            ObservationBindingRule(
                source_id="camera_front_frame", device_id="cam_single", capability_id="camera.observe",
                modality="image", delivery="workspace_file",
                allowed_audiences=frozenset({"outer_agent"}), allowed_splits=frozenset({"practice"}),
                allowed_extensions=frozenset({".png"}),
            ),
            ObservationBindingRule(
                source_id="camera_wrist_frame", device_id="cam_wrist", capability_id="camera.observe",
                modality="image", delivery="workspace_file",
                allowed_audiences=frozenset({"outer_agent"}), allowed_splits=frozenset({"practice"}),
                allowed_extensions=frozenset({".png"}),
            ),
        ],
        platform_run_id="run-cam",
    )
    cam_action = LogicalDeviceAction(bound_cams, run_id="run-cam", journal_dir=tmp_path / "ctrl-cam", publisher=pub)
    rev_s = cam_action.call("describe", {"device_id": "cam_single"})["descriptor_revision"]
    rev_w = cam_action.call("describe", {"device_id": "cam_wrist"})["descriptor_revision"]

    obs_s = cam_action.call("call", {
        "device_id": "cam_single", "capability_id": "camera.observe",
        "expected_descriptor_revision": rev_s, "request_id": "f1", "arguments": {"encoding": "png"},
    })
    assert obs_s["status"] == "succeeded" and obs_s["result"]["verification_status"] == "simulated_fixture"
    assert len(obs_s["artifact_refs"]) == 1

    obs_w = cam_action.call("call", {
        "device_id": "cam_wrist", "capability_id": "camera.observe",
        "expected_descriptor_revision": rev_w, "request_id": "f2", "arguments": {"encoding": "png"},
    })
    assert obs_w["result"]["width"] == 160 and len(obs_w["artifact_refs"]) == 1

    clip = cam_action.call("call", {
        "device_id": "cam_single", "capability_id": "camera.collect",
        "expected_descriptor_revision": rev_s, "request_id": "c1",
        "arguments": {"duration_s": 1.5, "fps": 10},
    })
    assert clip["result"]["frames_recorded"] == 15
    with pytest.raises(DeviceValidationError):
        cam_action.call("call", {
            "device_id": "cam_single", "capability_id": "camera.collect",
            "expected_descriptor_revision": rev_s, "request_id": "c-over",
            "arguments": {"duration_s": 5.0, "fps": 10},
        })
    bound_cams.close()

    # 2. Standalone Data Source Platform Collection (lease-free, zero compute leases on Host!)
    host = Host.create(make_task(strict=False, train_gpu=0), LocalProcessBackend(tmp_path / "units"), tmp_path / "run-ds")
    try:
        host.start_agent_gate(listen_tcp="")
        reg.register("data_platform", CatalogDataSourceProvider({
            "kitchen_demos": {
                "allowed_splits": ["train", "practice"],
                "records": [
                    {"id": "s1", "split": "train", "artifact_ref": "art-1", "summary": "Demo 1"},
                    {"id": "s2", "split": "train", "artifact_ref": "art-2", "summary": "Demo 2"},
                    {"id": "s3", "split": "train", "artifact_ref": "art-3", "summary": "Demo 3"},
                    {"id": "h1", "split": "heldout", "artifact_ref": "art-h", "summary": "Heldout"},
                ],
            },
            "nav_demos": {"allowed_splits": ["train"], "records": []},
        }))
        bound_ds = resolve_bindings(
            [
                {
                    "device_id": "kitchen_data",
                    "provider": "data_platform",
                    "member": "kitchen_demos",
                    "grants": [
                        {"capability_id": "data.sample", "mode": "managed", "audience": "outer_agent", "split": "train"},
                        {
                            "capability_id": "data.batch_sample",
                            "mode": "managed",
                            "audience": "outer_agent",
                            "split": "train",
                            "limits": {"max_batch_size": 2},
                        },
                    ],
                }
            ],
            registry=reg,
        )
        host.bind_devices(bound_ds)
        rev_ds = host._agent_gate._handler.handle({"op": "device.describe", "device_id": "kitchen_data"})["result"]["descriptor_revision"]
        batch = host._agent_gate._handler.handle({
            "op": "device.call",
            "device_id": "kitchen_data",
            "capability_id": "data.batch_sample",
            "expected_descriptor_revision": rev_ds,
            "request_id": "b1",
            "arguments": {"batch_size": 2, "offset": 0},
        })
        assert batch["ok"] is True and batch["result"]["result"]["count"] == 2
        assert host.gateway.monitor_snapshot() == []  # zero compute leases!
        # Held-out item refused uniformly
        held = host._agent_gate._handler.handle({
            "op": "device.call",
            "device_id": "kitchen_data",
            "capability_id": "data.sample",
            "expected_descriptor_revision": rev_ds,
            "request_id": "h1",
            "arguments": {"sample_id": "h1"},
        })
        assert held["ok"] is False and held["error"]["code"] == "not_available"
    finally:
        host.close()


def test_pr4_example_run_configs_docs_and_skills_hygiene():
    # 1. All 3 new example RunConfigs parse cleanly via RunConfig.load()
    for name in (
        "logical_devices_osworld_managed.json",
        "logical_devices_spatialrt_leased.json",
        "logical_devices_mubench_audio.json",
    ):
        cfg = RunConfig.load(REPO_ROOT / "examples" / "run_configs" / name)
        assert len(cfg.logical_devices) == 1, name
        dumped = cfg.to_dict()
        assert "logical_devices" in dumped and len(dumped["logical_devices"]) == 1

    # 2. Documentation explicitly distinguishes simulated vs real device verification status
    doc_txt = (REPO_ROOT / "docs" / "LOGICAL_DEVICES.md").read_text(encoding="utf-8")
    assert "Simulated / Fixture Verified" in doc_txt
    assert "Real Hardware / VM / Live GPU Verified" in doc_txt
    assert "simulated_fixture" in doc_txt
    assert "LOGICAL_DEVICES.md" in (REPO_ROOT / "docs" / "README.md").read_text(encoding="utf-8")

    # 3. Skill and docs remain cluster-agnostic (zero local-cluster scheduler vocabulary)
    skill_txt = (REPO_ROOT / "skills" / "multivac-rsi-run" / "SKILL.md").read_text(encoding="utf-8")
    assert "Logical Devices" in skill_txt and "device.call" in skill_txt
    for forbidden in ("rjob", "rlaunch", "pjlab"):
        assert forbidden not in skill_txt.lower(), f"skill leaked {forbidden}"
        assert forbidden not in doc_txt.lower(), f"doc leaked {forbidden}"
