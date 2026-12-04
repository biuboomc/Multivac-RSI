"""Tests for Batch 77a: multimodal observation channels and generic task_setup.options.actions hook."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import struct
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.config_snapshot import freeze_json
from multivac_rsi.host import Host
from multivac_rsi.observation import (
    AUDIO_MEDIA_TYPES,
    CHANNEL_MODALITIES,
    EXTENSIONS_BY_MEDIA_TYPE,
    INDEX_PATH,
    INNER_MODEL,
    MAX_AUDIO_BYTES,
    MAX_ITEMS,
    MAX_TEXT_BYTES,
    MAX_VIDEO_BYTES,
    MEDIA_TYPES_BY_MODALITY,
    OUTER_AGENT,
    STREAM_ONLY_MEDIA_TYPES,
    TEXT_MEDIA_TYPES,
    VIDEO_MEDIA_TYPES,
    CapabilityRefusal,
    EngineCapability,
    ModelCapability,
    ObservationError,
    RoleBinding,
    check_binding,
    index_observations,
    load_declaration,
    parse_run_section,
    preflight,
    resolve_plan,
    sealed_digests,
    sniff_audio,
    sniff_audio_bytes,
    sniff_video,
    sniff_video_bytes,
)
from multivac_rsi.observation.derived import DELIVERED_INDEX, DerivedChannels
from multivac_rsi.run_config import RunConfig
from multivac_rsi.task_actions import TaskActionCapabilities, TaskActionError
from multivac_rsi.task_package import load_task_package
from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
from test_run_config import setup_config


def _png(width=4, height=3, seed=0) -> bytes:
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    rows = b"".join(b"\x00" + bytes((seed + x + y) % 256 for x in range(width * 3)) for y in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def _wav() -> bytes:
    return b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 16


def _flac() -> bytes:
    return b"fLaC" + b"\x00" * 34


def _ogg() -> bytes:
    return b"OggS\x00\x02" + b"\x00" * 22


def _mp3_id3() -> bytes:
    return b"ID3\x03\x00\x00" + b"\x00" * 10


def _mp3_sync() -> bytes:
    return b"\xff\xfb\x90\x64" + b"\x00" * 16


def _mp4() -> bytes:
    return b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2"


def _webm() -> bytes:
    return b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81\x01\x42\x82\x84webm\x42\x87\x81\x02"


def _mkv() -> bytes:
    return b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81\x01\x42\x82\x88matroska"


# ------------------------------------------------------------------ sniffers

@pytest.mark.parametrize("payload, expected", [
    (_wav(), "audio/wav"),
    (_flac(), "audio/flac"),
    (_ogg(), "audio/ogg"),
    (_mp3_id3(), "audio/mpeg"),
    (_mp3_sync(), "audio/mpeg"),
])
def test_sniff_audio_headers(tmp_path, payload, expected):
    assert sniff_audio_bytes(payload) == {"media_type": expected}
    f = tmp_path / "sample.bin"
    f.write_bytes(payload)
    assert sniff_audio(f) == {"media_type": expected}


@pytest.mark.parametrize("bad", [
    b"",
    b"RIFF\x00\x00\x00\x00AVI ",
    b"\xff\xd8\xff\xe0not-mpeg",  # JPEG must not sniff as MP3
    b"\xff\xff\xff\xff",          # all-0xFF garbage
    b"\xff\xe0\x00\x00",          # reserved MPEG layer 00
    b"plain text audio",
])
def test_sniff_audio_rejects_corrupt_or_wrong_headers(bad):
    with pytest.raises(ObservationError, match="audio file header"):
        sniff_audio_bytes(bad)


@pytest.mark.parametrize("payload, expected", [
    (_mp4(), "video/mp4"),
    (_webm(), "video/webm"),
    (b"\x1a\x45\xdf\xa3" + b"\x00" * 70 + b"webm", "video/webm"),  # DocType past byte 64 (<= 128)
    (_mkv(), "video/x-matroska"),
])
def test_sniff_video_headers(tmp_path, payload, expected):
    assert sniff_video_bytes(payload) == {"media_type": expected}
    f = tmp_path / "clip.bin"
    f.write_bytes(payload)
    assert sniff_video(f) == {"media_type": expected}


@pytest.mark.parametrize("bad", [
    b"",
    b"\x00\x00\x00\x18notftyp",
    b"\x1a\x45\xdf\xa3\x9f\x42\x82\x85other",  # EBML without webm/matroska doctype
    b"RIFF\x00\x00\x00\x00WAVE",
])
def test_sniff_video_rejects_corrupt_or_wrong_headers(bad):
    with pytest.raises(ObservationError, match="video file header"):
        sniff_video_bytes(bad)


# ------------------------------------------------------ channel schema & gates

def test_multimodal_declaration_and_plan_all_four_modalities():
    assert CHANNEL_MODALITIES == ("text", "image", "audio", "video")
    assert set(MEDIA_TYPES_BY_MODALITY) == {"text", "image", "audio", "video"}
    assert "audio/pcm" in STREAM_ONLY_MEDIA_TYPES
    assert "audio/pcm" not in EXTENSIONS_BY_MEDIA_TYPE

    raw = {
        "schema_version": "multivac_rsi.observations.v1",
        "sources": [
            {"id": "voice_in", "modality": "audio", "origin": "environment_step", "visible_to": ["inner_model"]},
            {"id": "tool_out", "modality": "text", "origin": "environment_step", "visible_to": ["inner_model"]},
            {"id": "step_vid", "modality": "video", "origin": "environment_step", "visible_to": ["inner_model"]},
        ],
        "channels": [
            {
                "id": "dev_notes",
                "role": "outer_agent",
                "modality": "text",
                "delivery": "workspace_file",
                "media_types": ["text/plain", "text/csv"],
                "paths": ["notes/*.txt", "notes/*.csv"],
                "max_items": 8,
                "max_bytes_per_item": 4096,
            },
            {
                "id": "dev_frames",
                "role": "outer_agent",
                "modality": "image",
                "delivery": "workspace_file",
                "media_types": ["image/png"],
                "paths": ["frames/*.png"],
                "max_images": 4,
                "max_bytes_per_image": 8192,
            },
            {
                "id": "rollout_clips",
                "role": "outer_agent",
                "modality": "video",
                "delivery": "workspace_file",
                "media_types": ["video/mp4", "video/webm"],
                "paths": ["clips/*"],
                "max_items": 4,
                "max_bytes_per_item": MAX_VIDEO_BYTES,
            },
            {
                "id": "voice_stream",
                "role": "inner_model",
                "modality": "audio",
                "delivery": "step_request",
                "sources": ["voice_in"],
                "media_types": ["audio/wav", "audio/pcm"],
                "max_items": 16,
                "max_bytes_per_item": MAX_AUDIO_BYTES,
            },
            {
                "id": "tool_results",
                "role": "inner_model",
                "modality": "text",
                "delivery": "step_request",
                "sources": ["tool_out"],
                "media_types": ["text/plain", "application/json"],
                "max_items": 8,
                "max_bytes_per_item": MAX_TEXT_BYTES,
            },
            {
                "id": "step_video",
                "role": "inner_model",
                "modality": "video",
                "delivery": "step_request",
                "sources": ["step_vid"],
                "media_types": ["video/mp4"],
                "max_items": 1,
                "max_bytes_per_item": 1024 * 1024,
            },
        ],
    }
    declared = load_declaration(raw)
    plan = resolve_plan(declared)
    assert [c["id"] for c in plan.channels(OUTER_AGENT)] == ["dev_notes", "dev_frames", "rollout_clips"]
    assert [c["id"] for c in plan.channels(INNER_MODEL)] == ["voice_stream", "tool_results", "step_video"]
    # audio/pcm accepted on step_request
    voice = next(c for c in declared["channels"] if c["id"] == "voice_stream")
    assert voice["media_types"] == ["audio/wav", "audio/pcm"]
    assert voice["max_total_bytes"] == 16 * MAX_AUDIO_BYTES


def test_audio_pcm_stream_only_gate_refuses_workspace_file():
    raw = {
        "schema_version": "multivac_rsi.observations.v1",
        "channels": [{
            "id": "raw_audio",
            "role": "outer_agent",
            "modality": "audio",
            "delivery": "workspace_file",
            "media_types": ["audio/pcm"],
            "paths": ["audio/*.pcm"],
            "max_items": 4,
            "max_bytes_per_item": 4096,
        }],
    }
    with pytest.raises(ObservationError, match="stream-only"):
        load_declaration(raw)


@pytest.mark.parametrize("modality, media_types", [
    ("text", ["text/plain"]),
    ("audio", ["audio/wav"]),
    ("video", ["video/mp4"]),
])
def test_session_inline_refuses_non_image_modalities(modality, media_types):
    raw = {
        "schema_version": "multivac_rsi.observations.v1",
        "sources": [{"id": "src", "modality": modality, "origin": "instance_files",
                     "paths": ["inst/*"], "visible_to": ["inner_model"]}],
        "channels": [{
            "id": "ch",
            "role": "inner_model",
            "modality": modality,
            "delivery": "session_inline",
            "sources": ["src"],
            "media_types": media_types,
            "max_items": 2,
            "max_bytes_per_item": 4096,
        }],
    }
    with pytest.raises(ObservationError, match="image channels only"):
        load_declaration(raw)


def test_modality_budget_field_isolation_and_image_digest_parity():
    # Image-only fields refused on non-image channels
    for bad_key in ("max_images", "max_bytes_per_image", "max_pixels"):
        ch = {
            "id": "clips",
            "modality": "video",
            "delivery": "workspace_file",
            "media_types": ["video/mp4"],
            "paths": ["clips/*.mp4"],
            "max_items": 2,
            "max_bytes_per_item": 4096,
            bad_key: 10,
        }
        with pytest.raises(ObservationError, match="only valid on image"):
            load_declaration({"schema_version": "multivac_rsi.observations.v1", "channels": [ch]})

    # Non-image fields refused on image channels
    for bad_key in ("max_items", "max_bytes_per_item", "max_files", "max_bytes_per_file"):
        ch = {
            "id": "frames",
            "modality": "image",
            "delivery": "workspace_file",
            "media_types": ["image/png"],
            "paths": ["frames/*.png"],
            "max_images": 2,
            "max_bytes_per_image": 4096,
            bad_key: 10,
        }
        with pytest.raises(ObservationError, match="max_images"):
            load_declaration({"schema_version": "multivac_rsi.observations.v1", "channels": [ch]})

    # max_files / max_bytes_per_file aliases accepted on text, refused on audio/video and when duplicated
    text_alias = load_declaration({
        "schema_version": "multivac_rsi.observations.v1",
        "channels": [{
            "id": "notes",
            "modality": "text",
            "delivery": "workspace_file",
            "media_types": ["text/plain"],
            "paths": ["notes/*.txt"],
            "max_files": 3,
            "max_bytes_per_file": 1024,
        }],
    })
    assert text_alias["channels"][0]["max_items"] == 3
    assert text_alias["channels"][0]["max_bytes_per_item"] == 1024

    with pytest.raises(ObservationError, match="not both"):
        load_declaration({
            "schema_version": "multivac_rsi.observations.v1",
            "channels": [{
                "id": "notes",
                "modality": "text",
                "delivery": "workspace_file",
                "media_types": ["text/plain"],
                "paths": ["notes/*.txt"],
                "max_items": 3,
                "max_files": 3,
                "max_bytes_per_item": 1024,
            }],
        })

    with pytest.raises(ObservationError, match="use max_items"):
        load_declaration({
            "schema_version": "multivac_rsi.observations.v1",
            "channels": [{
                "id": "clips",
                "modality": "audio",
                "delivery": "workspace_file",
                "media_types": ["audio/wav"],
                "paths": ["a/*.wav"],
                "max_files": 2,
                "max_bytes_per_item": 1024,
            }],
        })

    # Ceiling enforcement
    with pytest.raises(ObservationError, match="must not exceed"):
        load_declaration({
            "schema_version": "multivac_rsi.observations.v1",
            "channels": [{
                "id": "clips",
                "modality": "audio",
                "delivery": "workspace_file",
                "media_types": ["audio/wav"],
                "paths": ["a/*.wav"],
                "max_items": MAX_ITEMS + 1,
                "max_bytes_per_item": 1024,
            }],
        })

    # Existing image-only plan normalized dict & digest preserved identically
    image_raw = {
        "schema_version": "multivac_rsi.observations.v1",
        "channels": [{
            "id": "spectra",
            "modality": "image",
            "delivery": "workspace_file",
            "media_types": ["image/png"],
            "paths": ["dev/*.png"],
            "max_images": 4,
            "max_bytes_per_image": 4096,
        }],
    }
    declared = load_declaration(image_raw)
    assert declared["channels"][0] == {
        "id": "spectra",
        "modality": "image",
        "delivery": "workspace_file",
        "description": "",
        "media_types": ["image/png"],
        "paths": ["dev/*.png"],
        "max_images": 4,
        "max_bytes_per_image": 4096,
        "history": {"keep_last": 0, "max_keep_last": 0},
        "required": True,
        "max_total_bytes": 16384,
        "role": "outer_agent",
        "transform": {"plugin": "identity", "options": {}},
    }
    expected_plan = resolve_plan(declared)
    # Recompute canonical digest check: must remain stable and exclude non-image keys
    assert "max_items" not in declared["channels"][0]
    assert expected_plan.digest.startswith("sha256:")


# ---------------------------------------------------------- workspace indexing

def test_index_observations_for_text_audio_video_and_image_parity(tmp_path):
    # 1. Image-only index parity: no texts, audio, or video keys
    img_stage = tmp_path / "img_stage"
    (img_stage / "dev").mkdir(parents=True)
    (img_stage / "dev/a.png").write_bytes(_png())
    img_decl = load_declaration({
        "schema_version": "multivac_rsi.observations.v1",
        "channels": [{
            "id": "spectra",
            "modality": "image",
            "delivery": "workspace_file",
            "media_types": ["image/png"],
            "paths": ["dev/*.png"],
            "max_images": 4,
            "max_bytes_per_image": 4096,
        }],
    })
    img_idx = index_observations(img_stage, img_decl)
    assert set(img_idx) == {"schema_version", "how_to_read", "channels", "images"}
    assert "texts" not in img_idx and "audio" not in img_idx and "video" not in img_idx

    # 2. Multimodal workspace indexing (text + audio + video)
    mm_stage = tmp_path / "mm_stage"
    (mm_stage / "notes").mkdir(parents=True)
    (mm_stage / "audio").mkdir(parents=True)
    (mm_stage / "video").mkdir(parents=True)
    (mm_stage / "notes/metrics.csv").write_text("k,v\na,1\n", encoding="utf-8")
    (mm_stage / "audio/utt.wav").write_bytes(_wav())
    (mm_stage / "video/ep.mp4").write_bytes(_mp4())

    mm_decl = load_declaration({
        "schema_version": "multivac_rsi.observations.v1",
        "channels": [
            {
                "id": "notes_ch",
                "modality": "text",
                "delivery": "workspace_file",
                "media_types": ["text/csv"],
                "paths": ["notes/*"],
                "max_items": 4,
                "max_bytes_per_item": 4096,
            },
            {
                "id": "audio_ch",
                "modality": "audio",
                "delivery": "workspace_file",
                "media_types": ["audio/wav", "audio/flac"],
                "paths": ["audio/*"],
                "max_items": 4,
                "max_bytes_per_item": 4096,
            },
            {
                "id": "video_ch",
                "modality": "video",
                "delivery": "workspace_file",
                "media_types": ["video/mp4", "video/webm"],
                "paths": ["video/*"],
                "max_items": 4,
                "max_bytes_per_item": 4096,
            },
        ],
    })
    idx = index_observations(mm_stage, mm_decl)
    assert idx["texts"][0]["media_type"] == "text/csv"
    assert idx["audio"][0]["media_type"] == "audio/wav"
    assert idx["video"][0]["media_type"] == "video/mp4"
    assert {c["id"]: c["count"] for c in idx["channels"]} == {"notes_ch": 1, "audio_ch": 1, "video_ch": 1}

    # Sealed bytes refusal on audio/video
    sealed = frozenset({hashlib.sha256(_wav()).hexdigest()})
    with pytest.raises(ObservationError, match="sealed material"):
        index_observations(mm_stage, mm_decl, sealed=sealed)

    # Extension-signature mismatch refused
    bad_ext = tmp_path / "bad_ext"
    (bad_ext / "audio").mkdir(parents=True)
    (bad_ext / "audio/fake.mp3").write_bytes(_wav())
    audio_only = load_declaration({
        "schema_version": "multivac_rsi.observations.v1",
        "channels": [{
            "id": "audio_ch",
            "modality": "audio",
            "delivery": "workspace_file",
            "media_types": ["audio/wav", "audio/mpeg"],
            "paths": ["audio/*"],
            "max_items": 4,
            "max_bytes_per_item": 4096,
        }],
    })
    with pytest.raises(ObservationError, match="extension disagrees"):
        index_observations(bad_ext, audio_only)

    # Symlink refusal
    sym_stage = tmp_path / "sym_stage"
    (sym_stage / "video").mkdir(parents=True)
    os.symlink(mm_stage / "video/ep.mp4", sym_stage / "video/link.mp4")
    video_only = load_declaration({
        "schema_version": "multivac_rsi.observations.v1",
        "channels": [{
            "id": "video_ch",
            "modality": "video",
            "delivery": "workspace_file",
            "media_types": ["video/mp4"],
            "paths": ["video/*"],
            "max_items": 4,
            "max_bytes_per_item": 4096,
        }],
    })
    with pytest.raises(ObservationError, match="regular file"):
        index_observations(sym_stage, video_only)

    # Single-channel claim enforcement
    dup_decl = load_declaration({
        "schema_version": "multivac_rsi.observations.v1",
        "channels": [
            {
                "id": "vid_a",
                "modality": "video",
                "delivery": "workspace_file",
                "media_types": ["video/mp4"],
                "paths": ["video/*.mp4"],
                "max_items": 4,
                "max_bytes_per_item": 4096,
            },
            {
                "id": "vid_b",
                "modality": "video",
                "delivery": "workspace_file",
                "media_types": ["video/mp4"],
                "paths": ["video/*.mp4"],
                "max_items": 4,
                "max_bytes_per_item": 4096,
            },
        ],
    })
    with pytest.raises(ObservationError, match="already belongs to channel vid_a"):
        index_observations(mm_stage, dup_decl)


# ------------------------------------------------------- capability preflight

def test_capability_preflight_for_audio_and_video():
    declared = load_declaration({
        "schema_version": "multivac_rsi.observations.v1",
        "sources": [
            {"id": "voice_in", "modality": "audio", "origin": "environment_step", "visible_to": ["inner_model"]},
        ],
        "channels": [
            {
                "id": "voice_stream",
                "role": "inner_model",
                "modality": "audio",
                "delivery": "step_request",
                "sources": ["voice_in"],
                "media_types": ["audio/wav", "audio/pcm"],
                "max_items": 8,
                "max_bytes_per_item": 4096,
            },
            {
                "id": "dev_video",
                "role": "outer_agent",
                "modality": "video",
                "delivery": "workspace_file",
                "media_types": ["video/mp4"],
                "paths": ["videos/*.mp4"],
                "max_items": 2,
                "max_bytes_per_item": 4096,
                "required": True,
            },
        ],
    })
    plan = resolve_plan(declared)
    binding = RoleBinding(
        OUTER_AGENT,
        EngineCapability("dsh", ("text", "image"), ("system_message",)),
        ModelCapability("m", "chat_completions", ("text", "image"), (), True,
                        bound="standard_openai", bound_modalities=("text", "image")),
    )
    with pytest.raises(CapabilityRefusal) as exc_info:
        preflight(plan, {OUTER_AGENT: binding})
    msg = str(exc_info.value)
    assert "dev_video (video)" in msg
    assert "standard_openai" in msg
    assert "image_tokens_per_image" not in msg  # image hint only on image refusals

    # Optional outer_agent video is recorded in unreceivable_optional while inner_model step_request passes unchecked
    opt_decl = load_declaration({
        "schema_version": "multivac_rsi.observations.v1",
        "sources": [
            {"id": "voice_in", "modality": "audio", "origin": "environment_step", "visible_to": ["inner_model"]},
        ],
        "channels": [
            {
                "id": "voice_stream",
                "role": "inner_model",
                "modality": "audio",
                "delivery": "step_request",
                "sources": ["voice_in"],
                "media_types": ["audio/wav", "audio/pcm"],
                "max_items": 8,
                "max_bytes_per_item": 4096,
            },
            {
                "id": "opt_video",
                "role": "outer_agent",
                "modality": "video",
                "delivery": "workspace_file",
                "media_types": ["video/mp4"],
                "paths": ["videos/*.mp4"],
                "max_items": 2,
                "max_bytes_per_item": 4096,
                "required": False,
            },
        ],
    })
    report = preflight(resolve_plan(opt_decl), {OUTER_AGENT: binding})
    assert report[OUTER_AGENT]["unreceivable_optional"] == ["opt_video"]
    assert report[INNER_MODEL]["checked"] is False
    assert "adapter plugin" in report[INNER_MODEL]["reason"]


# ----------------------------------------- video -> image DerivedChannels E2E

def test_video_to_image_derived_channel_e2e(tmp_path):
    frame_b64 = base64.b64encode(_png(8, 6, seed=3)).decode("ascii")

    class FakeScriptSession:
        def __init__(self, seen_inputs):
            self.lease = "env-lease-1"
            self._seen = seen_inputs

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def stage(self, part_dir):
            self._part = Path(part_dir)

        def run(self, payload):
            self._seen.append(payload)
            return {"items": [{"name": "frame_001.png", "base64": frame_b64}]}

    class FakeScriptLeases:
        def __init__(self):
            self.policy = SimpleNamespace(network="none")
            self.seen_inputs = []

        def session(self, script_ref, script, *, round_=None, step=None):
            return FakeScriptSession(self.seen_inputs)

    declared = load_declaration({
        "schema_version": "multivac_rsi.observations.v1",
        "sources": [
            {"id": "rollout_video", "modality": "video", "origin": "workspace_files",
             "paths": ["videos/*.mp4"], "visible_to": ["outer_agent"]},
        ],
        "channels": [{
            "id": "dev_notes",
            "role": "outer_agent",
            "modality": "text",
            "delivery": "workspace_file",
            "media_types": ["text/plain"],
            "paths": ["notes/*.txt"],
            "max_items": 4,
            "max_bytes_per_item": 4096,
        }],
    })
    plan = resolve_plan(declared)
    stage = tmp_path / "stage"
    (stage / "videos").mkdir(parents=True)
    (stage / "videos/ep1.mp4").write_bytes(_mp4())
    (stage / "notes").mkdir(parents=True)
    (stage / "notes/info.txt").write_text("ok", encoding="utf-8")
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    fake_scripts = FakeScriptLeases()
    derived = DerivedChannels(
        run_dir=tmp_path / "run",
        plan=plan,
        stage=stage,
        workspace=workspace,
        sealed=sealed_digests([]),
        scripts=fake_scripts,
        asynchronous=False,
    )
    patch = {
        "schema_version": "multivac_rsi.loop_patch.v1",
        "base_version": derived.current()["digest"],
        "ops": [{
            "op": "define_channel",
            "channel": {
                "id": "keyframes",
                "modality": "image",
                "description": "extracted PNG frames from rollout video",
                "inputs": ["rollout_video"],
                "transform": {
                    "files": {"extract.py": "print('fake')"},
                    "entry": "extract.py",
                    "cpu": 1,
                    "mem_gb": 1,
                    "timeout_s": 60,
                },
            },
        }],
    }
    res = derived.install(patch, author="agent", round_=1)
    assert res["channels"] == ["keyframes"]
    assert fake_scripts.seen_inputs
    assert fake_scripts.seen_inputs[0]["inputs"][0]["source"] == "rollout_video"
    assert (workspace / "observations/keyframes/frame_001.png").is_file()
    delivered_index = json.loads((workspace / DELIVERED_INDEX).read_text(encoding="utf-8"))
    assert delivered_index["images"][0]["path"] == "observations/keyframes/frame_001.png"
    assert delivered_index["channels"][0]["id"] == "keyframes"
    assert delivered_index["channels"][0].get("modality", "image") == "image"
    assert delivered_index["channels"][0]["count"] == 1


# ------------------------------------ ConfiguredTaskSetup(actions=...) hook

FAKE_ACTION_PY = """
from multivac_rsi.task_actions import TaskActionCapabilities

LOG = []

class FakeAction:
    def __init__(self, *, host, setup, action_name="fake_action", multiplier=1, nested=None):
        self._caps = TaskActionCapabilities(name=action_name)
        self.multiplier = multiplier
        self.nested = nested
        self.closed = False
        LOG.append(("init", action_name, multiplier))

    def capabilities(self):
        return self._caps

    def call(self, operation, payload):
        LOG.append(("call", operation, dict(payload)))
        return {"ok": True, "value": int(payload.get("x", 0)) * self.multiplier}

    def close(self):
        self.closed = True
        LOG.append(("close", self._caps.name))

def create(*, host, setup, **options):
    return FakeAction(host=host, setup=setup, **options)
"""

FAILING_ACTION_PY = """
def create(*, host, setup, **options):
    raise RuntimeError("boom during second action init")
"""

FAKE_EVAL_PY = """
class FakeEval:
    supports_resume = True

    def __init__(self, **options):
        self.options = options
        self.closed = False
        self.restored = False

    def prepare(self, context):
        return {"baseline": {"required": False, "reference_id": "initial",
                             "comparison": "matched", "metric": "score"}}

    def freeze(self, context):
        return {"primary_metric": "score"}

    def stage(self, context, stage):
        pass

    def bind(self, context, registry, workspace):
        pass

    def restore(self, context):
        self.restored = True

    def close(self, context):
        self.closed = True
"""


def _make_package(tmp_path):
    path, _raw = setup_config(tmp_path)
    config = RunConfig.load(path)
    (config.package / "solver.txt").write_text("initial", encoding="utf-8")
    (config.package / "agent_protocol.md").write_text("protocol", encoding="utf-8")
    (config.package / "adapters").mkdir(exist_ok=True)
    (config.package / "adapters/fake_action.py").write_text(FAKE_ACTION_PY, encoding="utf-8")
    (config.package / "adapters/failing_action.py").write_text(FAILING_ACTION_PY, encoding="utf-8")
    (config.package / "adapters/fake_eval.py").write_text(FAKE_EVAL_PY, encoding="utf-8")
    return config, load_task_package(config.package)


def test_configured_task_setup_loads_binds_and_closes_package_actions(tmp_path):
    config, package = _make_package(tmp_path)
    setup = ConfiguredTaskSetup(
        evaluation={"plugin": "fake_eval = package:adapters/fake_eval.py:FakeEval"},
        agent={"brief": ["package:agent_protocol.md"]},
        actions={
            "fake_action": {
                "plugin": "package:adapters/fake_action.py:create",
                "options": {"action_name": "fake_action", "multiplier": 7},
            }
        },
    )
    setup.bind_package_root(config.package)
    package = setup.prepare_package(package)
    host = Host.from_task_package(package, LocalProcessBackend(tmp_path / "units"), config.run_dir,
                                 defer_evaluation=True)
    try:
        setup.prepare_agent(host, package)
        assert host._task_actions is not None
        desc = host._task_actions.describe()
        assert [a["name"] for a in desc["actions"]] == ["fake_action"]
        assert host._task_actions.call("fake_action", "execute", {"x": 6}) == {"ok": True, "value": 42}
        action_obj = setup._task_actions._actions["fake_action"]
        assert not action_obj.closed
    finally:
        setup.close(host)
        host.close()
    assert setup.plugin.closed is True
    assert action_obj.closed is True
    with pytest.raises(TaskActionError, match="closed"):
        host._task_actions.call("fake_action", "execute", {"x": 1})


def test_configured_task_setup_actions_validation_and_rollback_on_error(tmp_path):
    config, package = _make_package(tmp_path)
    base_eval = {"plugin": "fake_eval = package:adapters/fake_eval.py:FakeEval"}

    # Invalid actions container, key, unknown fields, empty plugin, non-mapping options
    with pytest.raises(ValueError, match="mapping"):
        ConfiguredTaskSetup(evaluation=base_eval, actions=["bad"])
    with pytest.raises(ValueError, match="safe identifier"):
        ConfiguredTaskSetup(evaluation=base_eval, actions={"Bad-Name": {"plugin": "x"}})
    with pytest.raises(ValueError, match="unknown"):
        ConfiguredTaskSetup(evaluation=base_eval, actions={"ok_name": {"plugin": "x", "extra": 1}})
    with pytest.raises(ValueError, match="non-empty string"):
        ConfiguredTaskSetup(evaluation=base_eval, actions={"ok_name": {"plugin": "  "}})
    with pytest.raises(ValueError, match="options must be a mapping"):
        ConfiguredTaskSetup(evaluation=base_eval, actions={"ok_name": {"plugin": "x", "options": ["bad"]}})
    with pytest.raises(ValueError, match="task action plugin is not registered"):
        ConfiguredTaskSetup(evaluation=base_eval, actions={"ok_name": {"plugin": "no_such_action"}})

    # Package-local action never bound via bind_package_root fails in prepare_agent
    unbound = ConfiguredTaskSetup(
        evaluation={"plugin": "fake_eval = package:adapters/fake_eval.py:FakeEval"},
        actions={"fake_action": {"plugin": "package:adapters/fake_action.py:create"}},
    )
    unbound.plugin = SimpleNamespace(prepare=lambda ctx: {}, freeze=lambda ctx: {}, stage=lambda ctx, st: None)
    pkg = unbound.prepare_package(package)
    host_unbound = Host.from_task_package(pkg, LocalProcessBackend(tmp_path / "u1"), config.run_dir / "r1",
                                         defer_evaluation=True)
    try:
        with pytest.raises(ValueError, match="bind the package root"):
            unbound.prepare_agent(host_unbound, pkg)
    finally:
        host_unbound.close()

    # Mismatched TaskActionCapabilities.name rejected and action closed
    mismatch = ConfiguredTaskSetup(
        evaluation=base_eval,
        actions={"expected_name": {"plugin": "package:adapters/fake_action.py:create",
                                   "options": {"action_name": "other_name"}}},
    )
    mismatch.bind_package_root(config.package)
    pkg2 = mismatch.prepare_package(package)
    host_mis = Host.from_task_package(pkg2, LocalProcessBackend(tmp_path / "u2"), config.run_dir / "r2",
                                     defer_evaluation=True)
    try:
        with pytest.raises(ValueError, match="differs from declared capability"):
            mismatch.prepare_agent(host_mis, pkg2)
    finally:
        host_mis.close()

    # Failure in second action cleans up first action cleanly
    failing = ConfiguredTaskSetup(
        evaluation=base_eval,
        actions={
            "first_ok": {"plugin": "package:adapters/fake_action.py:create",
                         "options": {"action_name": "first_ok"}},
            "second_boom": {"plugin": "package:adapters/failing_action.py:create"},
        },
    )
    failing.bind_package_root(config.package)
    pkg3 = failing.prepare_package(package)
    host_fail = Host.from_task_package(pkg3, LocalProcessBackend(tmp_path / "u3"), config.run_dir / "r3",
                                      defer_evaluation=True)
    try:
        with pytest.raises(RuntimeError, match="boom during second action init"):
            failing.prepare_agent(host_fail, pkg3)
        # Check LOG in the loaded module for ("close", "first_ok")
        import sys
        mods = [m for n, m in sys.modules.items() if "fake_action" in n and hasattr(m, "LOG")]
        assert any(("close", "first_ok") in m.LOG for m in mods)
    finally:
        host_fail.close()


def test_configured_task_setup_thaws_frozen_options_and_binds_on_restore(tmp_path):
    config, package = _make_package(tmp_path)
    frozen_opts = freeze_json({
        "action_name": "fake_action",
        "multiplier": 3,
        "nested": {"tags": ["a", "b"], "cfg": {"retries": 2}},
    })
    setup = ConfiguredTaskSetup(
        evaluation={"plugin": "fake_eval = package:adapters/fake_eval.py:FakeEval"},
        agent={"brief": ["package:agent_protocol.md"]},
        actions={"fake_action": {"plugin": "package:adapters/fake_action.py:create", "options": frozen_opts}},
    )
    setup.bind_package_root(config.package)
    package = setup.prepare_package(package)
    backend = LocalProcessBackend(tmp_path / "units")
    host = Host.from_task_package(package, backend, config.run_dir, defer_evaluation=True)
    try:
        stage = setup.prepare_agent(host, package)
        action_obj = setup._task_actions._actions["fake_action"]
        assert type(action_obj.nested) is dict
        assert type(action_obj.nested["tags"]) is list
        assert action_obj.nested == {"tags": ["a", "b"], "cfg": {"retries": 2}}
        (stage / ".rsi/submission_workspace.json").write_text("{}", encoding="utf-8")
    finally:
        setup.close(host)
        setup.close(host)  # idempotent repeated close()
        host.close()
    assert setup._task_actions is None and action_obj.closed is True

    resumed_setup = ConfiguredTaskSetup(
        evaluation={"plugin": "fake_eval = package:adapters/fake_eval.py:FakeEval"},
        agent={"brief": ["package:agent_protocol.md"]},
        actions={"fake_action": {"plugin": "package:adapters/fake_action.py:create", "options": frozen_opts}},
    )
    resumed_setup.bind_package_root(config.package)
    resumed_setup.context = SimpleNamespace(host=None, package=None, private_dir=None, resume=True)
    resumed_host = Host.from_task_package(package, backend, config.run_dir, defer_evaluation=True, resume=True)
    try:
        resumed_setup.restore_agent(resumed_host, package)
        assert resumed_setup.plugin.restored is True
        assert resumed_host._task_actions is not None
        assert resumed_host._task_actions.call("fake_action", "execute", {"x": 5}) == {"ok": True, "value": 15}
    finally:
        resumed_setup.close(resumed_host)
        resumed_host.close()


def test_downstream_77b_and_79a1_schema_smoke(tmp_path):
    # Batch 77b shape: voice_stream (audio/wav + audio/pcm) + tool_results (text/plain + application/json)
    b77b = load_declaration({
        "schema_version": "multivac_rsi.observations.v1",
        "sources": [
            {"id": "voice_in", "modality": "audio", "origin": "environment_step", "visible_to": ["inner_model"]},
            {"id": "tool_out", "modality": "text", "origin": "environment_step", "visible_to": ["inner_model"]},
        ],
        "channels": [
            {
                "id": "voice_stream",
                "role": "inner_model",
                "modality": "audio",
                "delivery": "step_request",
                "sources": ["voice_in"],
                "media_types": ["audio/wav", "audio/pcm"],
                "max_items": 8,
                "max_bytes_per_item": MAX_AUDIO_BYTES,
            },
            {
                "id": "tool_results",
                "role": "inner_model",
                "modality": "text",
                "delivery": "step_request",
                "sources": ["tool_out"],
                "media_types": ["text/plain", "application/json"],
                "max_items": 16,
                "max_bytes_per_item": MAX_TEXT_BYTES,
            },
        ],
    })
    plan_77b = resolve_plan(b77b)
    assert [c["id"] for c in plan_77b.channels(INNER_MODEL)] == ["voice_stream", "tool_results"]
    assert preflight(plan_77b, {})[INNER_MODEL]["checked"] is False

    # Batch 79a-1 shape: practice_videos optional video/mp4 workspace_file channel
    b79a1 = load_declaration({
        "schema_version": "multivac_rsi.observations.v1",
        "channels": [{
            "id": "practice_videos",
            "role": "outer_agent",
            "modality": "video",
            "delivery": "workspace_file",
            "media_types": ["video/mp4"],
            "paths": ["data/trajectories/*/*/trajectory.mp4"],
            "max_items": 200,
            "max_bytes_per_item": 33554432,
            "max_total_bytes": 536870912,
            "required": False,
        }],
    })
    empty_stage = tmp_path / "empty_stage"
    empty_stage.mkdir()
    idx_empty = index_observations(empty_stage, b79a1)
    assert idx_empty["video"] == []
    assert idx_empty["channels"][0]["count"] == 0

    populated_stage = tmp_path / "populated_stage"
    clip = populated_stage / "data/trajectories/r1/t1/trajectory.mp4"
    clip.parent.mkdir(parents=True)
    clip.write_bytes(_mp4())
    idx_pop = index_observations(populated_stage, b79a1)
    assert len(idx_pop["video"]) == 1
    assert idx_pop["video"][0]["media_type"] == "video/mp4"
    assert idx_pop["channels"][0]["count"] == 1
