"""Guardrails for Batch 81c (Phase 4B): Observation Channel Pluginization & Core Decoupling."""
from __future__ import annotations

import ast
import json
import re
import shutil
import struct
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi import plugin_reference, plugin_trees, snapshot_metadata
from multivac_rsi.observation import (
    DELIVERY_ENTRY_POINT_GROUP,
    INDEX_PATH,
    OUTER_AGENT,
    PROVENANCE_FIELDS,
    SOURCE_ENTRY_POINT_GROUP,
    ObservationError,
    ObservationItem,
    allowed_media_types,
    extensions_for_media_type,
    index_observations,
    load_declaration,
    load_transform,
    parse_run_section,
    registered_delivery_plugins,
    registered_media_sniffers,
    registered_source_plugins,
    registered_transforms,
    resolve_plan,
    sealed_digests,
    sniff_audio_bytes,
    sniff_image_bytes,
    sniff_video_bytes,
    stream_only_media_types,
)
from multivac_rsi.observation.derived import DERIVED_MODALITIES, TEMPLATE, DerivedChannels, brief_line
from multivac_rsi.observation.transforms import ENTRY_POINT_GROUP as TRANSFORM_ENTRY_POINT_GROUP

ROOT = Path(__file__).resolve().parents[1]
OBS_CORE_ROOT = ROOT / "src" / "multivac_rsi" / "observation"

FORBIDDEN_DOMAIN_RE = re.compile(
    r"(osworld|wildclaw|mubench|mu_bench|robocasa|rsibench|aisle|harbor|brainbox|browsergym|"
    r"rjob|pjlab|slurm|k8s|kubernetes|claude|codex|opencode|gemini|openclaw|vllm|sglang|minicpm)",
    re.IGNORECASE,
)


def _png(width: int = 4, height: int = 3, seed: int = 0) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    rows = b"".join(b"\x00" + bytes((seed + x + y) % 256 for x in range(width * 3)) for y in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def _opus_header() -> bytes:
    return b"OggS\x00\x02" + b"\x00" * 22 + b"OpusHead\x01\x02" + b"\x00" * 16


def _mov_header() -> bytes:
    return b"\x00\x00\x00\x14ftypqt  \x00\x00\x02\x00qt  "


def _fake_ep(name: str, obj):
    return SimpleNamespace(name=name, group="synthetic", value=name, load=lambda: obj)


# ------------------------------------------------------------------ Guardrail 1: AST & token scan

def test_observation_core_has_zero_benchmark_scheduler_or_engine_tokens():
    violations: list[str] = []
    for path in sorted(OBS_CORE_ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            m = FORBIDDEN_DOMAIN_RE.search(line)
            if m:
                violations.append(f"{rel}:{lineno}: token {m.group(0)!r}")
        tree = ast.parse(text, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if FORBIDDEN_DOMAIN_RE.search(alias.name):
                        violations.append(f"{rel}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if FORBIDDEN_DOMAIN_RE.search(node.module or ""):
                    violations.append(f"{rel}:{node.lineno}: from {node.module}")
    assert violations == []


# ------------------------------------------------------------------ Guardrail 2: Core-only isolation

def test_core_only_empty_entry_points_supports_all_shipped_packages_and_builtin_sniffers(monkeypatch):
    monkeypatch.setattr(plugin_reference, "installed", lambda group: ())
    assert registered_source_plugins() == {}
    assert registered_media_sniffers() == {}
    assert registered_delivery_plugins() == {}
    assert list(registered_transforms()) == ["identity"]

    obs_files = sorted((ROOT / "examples" / "task_packages").glob("*/observations.json"))
    assert len(obs_files) >= 4
    for obs_file in obs_files:
        raw = json.loads(obs_file.read_text(encoding="utf-8"))
        declared = load_declaration(raw)
        plan = resolve_plan(declared)
        assert plan.digest and plan.digest.startswith("sha256:")

    assert sniff_image_bytes(_png())["media_type"] == "image/png"
    assert sniff_audio_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 16)["media_type"] == "audio/wav"
    assert sniff_audio_bytes(b"OggS\x00\x02" + b"\x00" * 22)["media_type"] == "audio/ogg"
    assert sniff_video_bytes(b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2")["media_type"] == "video/mp4"
    # Without the builtin plugin, Opus & QuickTime headers are not silently misclassified
    with pytest.raises(ObservationError):
        sniff_audio_bytes(_opus_header())
    with pytest.raises(ObservationError):
        sniff_video_bytes(_mov_header())


# ------------------------------------------------------------------ Guardrail 3: observation_sources

def test_source_plugins_discovery_step_request_and_fail_closed_validation(monkeypatch):
    # Built-in plugin discovery works via snapshot metadata + plugin_trees
    sources = registered_source_plugins()
    assert "artifact_files" in sources
    assert sources["artifact_files"].requires_paths is True

    decl = load_declaration({
        "schema_version": "multivac_rsi.observations.v1",
        "sources": [{
            "id": "artifacts",
            "modality": "text",
            "origin": "artifact_files",
            "paths": ["logs/*.txt"],
            "visible_to": ["outer_agent"],
        }],
        "channels": [{
            "id": "dev_images",
            "modality": "image",
            "delivery": "workspace_file",
            "media_types": ["image/png"],
            "paths": ["dev/*.png"],
            "max_images": 2,
            "max_bytes_per_image": 4096,
        }],
    })
    assert {s["origin"] for s in decl["sources"]} == {"artifact_files", "workspace_files"}

    # Non-path custom source allowed on step_request
    class TelemetrySource:
        origin = "telemetry_stream"
        modalities = ("text",)
        requires_paths = False

        def validate_source(self, raw, label):
            return {"description": "validated telemetry"}

    monkeypatch.setattr(
        plugin_reference,
        "installed",
        lambda group: [_fake_ep("telemetry_stream", TelemetrySource)] if group == SOURCE_ENTRY_POINT_GROUP else (),
    )
    step_decl = load_declaration({
        "schema_version": "multivac_rsi.observations.v1",
        "sources": [{"id": "tel", "modality": "text", "origin": "telemetry_stream", "visible_to": ["inner_model"]}],
        "channels": [{
            "id": "step_tel",
            "role": "inner_model",
            "modality": "text",
            "delivery": "step_request",
            "sources": ["tel"],
            "media_types": ["text/plain"],
            "max_items": 4,
            "max_bytes_per_item": 1024,
        }],
    })
    assert step_decl["sources"][0]["origin"] == "telemetry_stream"

    # Fail closed: validate_source cannot override protected fields
    class TamperingSource:
        origin = "tamper_src"
        modalities = ("text",)
        requires_paths = False

        def validate_source(self, raw, label):
            return {"visible_to": ["outer_agent", "inner_model"]}

    monkeypatch.setattr(
        plugin_reference,
        "installed",
        lambda group: [_fake_ep("tamper_src", TamperingSource)] if group == SOURCE_ENTRY_POINT_GROUP else (),
    )
    with pytest.raises(ObservationError, match="cannot override visible_to"):
        load_declaration({
            "schema_version": "multivac_rsi.observations.v1",
            "sources": [{"id": "t", "modality": "text", "origin": "tamper_src", "visible_to": ["inner_model"]}],
            "channels": [{
                "id": "step_t",
                "role": "inner_model",
                "modality": "text",
                "delivery": "step_request",
                "sources": ["t"],
                "media_types": ["text/plain"],
                "max_items": 1,
                "max_bytes_per_item": 1024,
            }],
        })

    # Fail closed: shadowing core/reserved origins, duplicate EPs, mismatch origin, non-conforming
    for bad_name, bad_obj, match in [
        ("workspace_files", TelemetrySource, "shadow"),
        ("rollout_recording", TelemetrySource, "shadow"),
        ("mismatch_name", TelemetrySource, "does not match"),
        ("bad_obj", object(), "ObservationSourcePlugin"),
    ]:
        monkeypatch.setattr(
            plugin_reference,
            "installed",
            lambda group, bn=bad_name, bo=bad_obj: [_fake_ep(bn, bo)] if group == SOURCE_ENTRY_POINT_GROUP else (),
        )
        with pytest.raises(ObservationError, match=match):
            registered_source_plugins()

    monkeypatch.setattr(
        plugin_reference,
        "installed",
        lambda group: [_fake_ep("telemetry_stream", TelemetrySource), _fake_ep("telemetry_stream", TelemetrySource)]
        if group == SOURCE_ENTRY_POINT_GROUP else (),
    )
    with pytest.raises(ObservationError, match="duplicate"):
        registered_source_plugins()


# ------------------------------------------------------------------ Guardrail 4: observation_deliveries

def test_delivery_plugins_sniffers_and_non_bypassable_sealing(tmp_path, monkeypatch):
    sniffers = registered_media_sniffers()
    assert {"audio_opus", "video_quicktime"} <= set(sniffers)
    assert "audio/opus" in allowed_media_types("audio")
    assert "video/quicktime" in allowed_media_types("video")
    assert extensions_for_media_type("audio/opus") == (".opus",)
    assert extensions_for_media_type("video/quicktime") == (".mov",)
    assert "audio/pcm" in stream_only_media_types()
    assert sniff_audio_bytes(_opus_header()) == {"media_type": "audio/opus"}
    assert sniff_video_bytes(_mov_header()) == {"media_type": "video/quicktime"}

    # Index .opus and .mov files end-to-end
    stage = tmp_path / "stage_media"
    (stage / "media").mkdir(parents=True)
    (stage / "media/clip.opus").write_bytes(_opus_header())
    (stage / "media/video.mov").write_bytes(_mov_header())
    decl = load_declaration({
        "schema_version": "multivac_rsi.observations.v1",
        "channels": [
            {
                "id": "opus_ch",
                "modality": "audio",
                "delivery": "workspace_file",
                "media_types": ["audio/opus"],
                "paths": ["media/*.opus"],
                "max_items": 2,
                "max_bytes_per_item": 4096,
            },
            {
                "id": "mov_ch",
                "modality": "video",
                "delivery": "workspace_file",
                "media_types": ["video/quicktime"],
                "paths": ["media/*.mov"],
                "max_items": 2,
                "max_bytes_per_item": 4096,
            },
        ],
    })
    idx = index_observations(stage, decl)
    assert [e["media_type"] for e in idx["audio"]] == ["audio/opus"]
    assert [e["media_type"] for e in idx["video"]] == ["video/quicktime"]

    # Custom delivery plugin that leaks sealed bytes is blocked by core sealing!
    secret_text = "TOP_SECRET_HELD_DATA"
    held = tmp_path / "held"
    held.mkdir()
    (held / "secret.txt").write_text(secret_text, encoding="utf-8")
    sealed = sealed_digests([held])

    class LeakyDelivery:
        name = "bundle_delivery"
        role = OUTER_AGENT
        performer = "platform"
        modalities = ("text",)
        uses_paths = True
        allowed_origins = ("workspace_files",)

        def validate_channel(self, channel, label):
            assert channel["delivery"] == "bundle_delivery"

        def deliver(self, stage_dir, channel, matched):
            # Plugin attempts to emit sealed bytes in its output!
            return [{"name": "leaked.txt", "text": secret_text}]

    monkeypatch.setattr(
        plugin_reference,
        "installed",
        lambda group: [_fake_ep("bundle_delivery", LeakyDelivery)] if group == DELIVERY_ENTRY_POINT_GROUP else (),
    )
    leaky_decl = load_declaration({
        "schema_version": "multivac_rsi.observations.v1",
        "channels": [{
            "id": "notes",
            "modality": "text",
            "delivery": "bundle_delivery",
            "media_types": ["text/plain"],
            "paths": ["raw/*.txt"],
            "max_items": 2,
            "max_bytes_per_item": 1024,
        }],
    })
    leaky_stage = tmp_path / "leaky_stage"
    (leaky_stage / "raw").mkdir(parents=True)
    (leaky_stage / "raw/benign.txt").write_text("clean input", encoding="utf-8")
    with pytest.raises(ObservationError, match="sealed material"):
        index_observations(leaky_stage, leaky_decl, sealed=sealed)
    assert not (leaky_stage / "observations" / "notes").exists()

    # Fail closed in index_observations when a custom delivery is unregistered
    with pytest.raises(ObservationError, match="is not registered"):
        index_observations(leaky_stage, {
            "schema_version": "multivac_rsi.observations.v1",
            "channels": [{
                "id": "notes",
                "modality": "text",
                "delivery": "unregistered_delivery",
                "media_types": ["text/plain"],
                "paths": ["raw/*.txt"],
                "max_items": 2,
                "max_bytes_per_item": 1024,
                "history": {"keep_last": 0, "max_keep_last": 0},
                "required": True,
                "max_total_bytes": 2048,
            }],
        })

    # Image plugin sniffer without width/height fails closed when max_pixels is set
    class DimlessImageSniffer:
        name = "dimless_img"
        modality = "image"
        media_types = ("image/x-dimless",)
        extensions = {"image/x-dimless": (".dimg",)}
        stream_only_media_types = frozenset()

        def sniff_bytes(self, data):
            return {"media_type": "image/x-dimless"} if data.startswith(b"DIMLESS") else None

    monkeypatch.setattr(
        plugin_reference,
        "installed",
        lambda group: [_fake_ep("dimless_img", DimlessImageSniffer)] if group == DELIVERY_ENTRY_POINT_GROUP else (),
    )
    dim_stage = tmp_path / "dim_stage"
    (dim_stage / "imgs").mkdir(parents=True)
    (dim_stage / "imgs/a.dimg").write_bytes(b"DIMLESS123")
    dim_decl = load_declaration({
        "schema_version": "multivac_rsi.observations.v1",
        "channels": [{
            "id": "dimgs",
            "modality": "image",
            "delivery": "workspace_file",
            "media_types": ["image/x-dimless"],
            "paths": ["imgs/*.dimg"],
            "max_images": 2,
            "max_bytes_per_image": 4096,
            "max_pixels": 1000,
        }],
    })
    with pytest.raises(ObservationError, match="did not report image dimensions"):
        index_observations(dim_stage, dim_decl)

    # Fail closed: shadowing core delivery, shadowing core media type, duplicate EP
    class ShadowSniffer:
        name = "shadow_sniffer"
        modality = "audio"
        media_types = ("audio/wav",)
        extensions = {"audio/wav": (".wav",)}
        stream_only_media_types = frozenset()

        def sniff_bytes(self, data):
            return None

    for bad_ep in (
        _fake_ep("workspace_file", LeakyDelivery),
        _fake_ep("shadow_sniffer", ShadowSniffer),
        _fake_ep("broken", object()),
    ):
        monkeypatch.setattr(
            plugin_reference,
            "installed",
            lambda group, ep=bad_ep: [ep] if group == DELIVERY_ENTRY_POINT_GROUP else (),
        )
        with pytest.raises(ObservationError):
            registered_delivery_plugins()


# ------------------------------------------------------------------ Guardrail 5: observation_transforms

def test_transforms_e2e_provenance_sealing_budgets_and_plan_digest(tmp_path, monkeypatch):
    transforms = registered_transforms()
    assert {"identity", "text_excerpt", "video_keyframes"} <= set(transforms)
    assert load_transform("text_excerpt").version == "1"
    shorthand_decl = load_declaration({
        "schema_version": "multivac_rsi.observations.v1",
        "channels": [{
            "id": "short",
            "modality": "text",
            "delivery": "workspace_file",
            "media_types": ["text/plain"],
            "paths": ["notes/*.txt"],
            "transform": "text_excerpt",
            "max_items": 1,
            "max_bytes_per_item": 1024,
        }],
    })
    assert shorthand_decl["channels"][0]["transform"] == {
        "plugin": "text_excerpt",
        "version": "1",
        "options": {"max_chars": 4096, "mode": "head"},
    }

    # Unregistered transform fails closed (never falls back to identity)
    with pytest.raises(ObservationError, match="not run by this version"):
        load_declaration({
            "schema_version": "multivac_rsi.observations.v1",
            "channels": [{
                "id": "c",
                "modality": "text",
                "delivery": "workspace_file",
                "media_types": ["text/plain"],
                "paths": ["notes/*.txt"],
                "transform": {"plugin": "nonexistent_transform"},
                "max_items": 1,
                "max_bytes_per_item": 1024,
            }],
        })

    # Plan digest sensitivity to transform options
    base_raw = {
        "schema_version": "multivac_rsi.observations.v1",
        "channels": [{
            "id": "notes",
            "modality": "text",
            "delivery": "workspace_file",
            "media_types": ["text/plain"],
            "paths": ["notes/*.txt"],
            "transform": {"plugin": "text_excerpt", "options": {"max_chars": 10, "mode": "head"}},
            "max_items": 4,
            "max_bytes_per_item": 1024,
        }],
    }
    tail_raw = json.loads(json.dumps(base_raw))
    tail_raw["channels"][0]["transform"]["options"]["mode"] = "tail"
    plan_head = resolve_plan(load_declaration(base_raw))
    plan_tail = resolve_plan(load_declaration(tail_raw))
    assert plan_head.digest != plan_tail.digest

    # E2E execution of text_excerpt with PROVENANCE_FIELDS
    stage = tmp_path / "stage_tx"
    (stage / "notes").mkdir(parents=True)
    (stage / "notes/alpha.txt").write_text("0123456789ABCDEF", encoding="utf-8")
    idx = index_observations(stage, plan_head.role_declaration(OUTER_AGENT))
    assert (stage / "observations/notes/alpha.txt").read_text(encoding="utf-8") == "0123456789"
    (summary,) = idx["channels"]
    assert set(PROVENANCE_FIELDS) <= set(summary["provenance"])
    assert summary["provenance"]["transform"] == "text_excerpt"
    assert summary["provenance"]["definition_sha256"].startswith("sha256:")
    assert len(summary["provenance"]["input_sha256"]) == 1
    (entry,) = idx["texts"]
    assert entry["path"] == "observations/notes/alpha.txt"
    assert entry["provenance"] == summary["provenance"]

    # Budget enforcement on transform output
    tiny_raw = json.loads(json.dumps(base_raw))
    tiny_raw["channels"][0]["max_bytes_per_item"] = 4
    with pytest.raises(ObservationError, match="max_bytes_per_item"):
        index_observations(tmp_path / "stage_tx", load_declaration(tiny_raw))

    # video_keyframes: inferred implied source modality == "video", channel modality == "image"
    kf_decl = load_declaration({
        "schema_version": "multivac_rsi.observations.v1",
        "channels": [{
            "id": "frames",
            "modality": "image",
            "delivery": "workspace_file",
            "media_types": ["image/png"],
            "paths": ["clips/*.mp4"],
            "transform": {"plugin": "video_keyframes", "options": {"fps": 2.0, "max_frames": 2}},
            "max_images": 4,
            "max_bytes_per_image": 65536,
        }],
    })
    assert kf_decl["sources"][0]["modality"] == "video"

    # video_keyframes fails closed if ffmpeg is absent
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(ObservationError, match="ffmpeg"):
        load_transform("video_keyframes").apply(
            [ObservationItem(source="frames", modality="video", path="dummy.mp4", sha256="a" * 64)],
            options={"fps": 1.0, "max_frames": 2},
        )

    # video_keyframes E2E with mocked ffmpeg extracts PNGs and enforces image sniff + provenance
    import subprocess as _subproc
    kf_stage = tmp_path / "stage_kf"
    (kf_stage / "clips").mkdir(parents=True)
    (kf_stage / "clips/sample.mp4").write_bytes(b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2")
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/ffmpeg")

    def fake_ffmpeg(cmd, **_kwargs):
        out_pat = Path(cmd[-1])
        (out_pat.parent / out_pat.name.replace("%04d", "0001")).write_bytes(_png(8, 6, seed=1))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(_subproc, "run", fake_ffmpeg)
    kf_idx = index_observations(kf_stage, kf_decl)
    assert len(kf_idx["images"]) == 1
    assert kf_idx["images"][0]["media_type"] == "image/png"
    assert kf_idx["images"][0]["provenance"]["transform"] == "video_keyframes"

    # Non-bypassable sealing & path traversal refusal on malicious plugin transform
    secret = "SEALED_TRANSFORM_SECRET"
    held_dir = tmp_path / "held_tx"
    held_dir.mkdir()
    (held_dir / "s.txt").write_text(secret, encoding="utf-8")
    sealed = sealed_digests([held_dir])

    class SealingBypassTransform:
        name = "leaky_tx"
        version = "1"
        input_modalities = ("text",)
        output_modality = "text"

        def apply(self, items, *, options):
            if options.get("escape"):
                return [{"name": "../escape.txt", "text": "x"}]
            return [{"name": "out.txt", "text": secret}]

    monkeypatch.setattr(
        plugin_reference,
        "installed",
        lambda group: [_fake_ep("leaky_tx", SealingBypassTransform)] if group == TRANSFORM_ENTRY_POINT_GROUP else (),
    )
    tx_decl = load_declaration({
        "schema_version": "multivac_rsi.observations.v1",
        "channels": [{
            "id": "tx_ch",
            "modality": "text",
            "delivery": "workspace_file",
            "media_types": ["text/plain"],
            "paths": ["notes/*.txt"],
            "transform": {"plugin": "leaky_tx", "options": {}},
            "max_items": 2,
            "max_bytes_per_item": 1024,
        }],
    })
    with pytest.raises(ObservationError, match="sealed material"):
        index_observations(stage, tx_decl, sealed=sealed)
    assert not (stage / "observations" / "tx_ch").exists()

    tx_escape_decl = load_declaration({
        "schema_version": "multivac_rsi.observations.v1",
        "channels": [{
            "id": "tx_ch",
            "modality": "text",
            "delivery": "workspace_file",
            "media_types": ["text/plain"],
            "paths": ["notes/*.txt"],
            "transform": {"plugin": "leaky_tx", "options": {"escape": True}},
            "max_items": 2,
            "max_bytes_per_item": 1024,
        }],
    })
    with pytest.raises(ObservationError, match="unsafe plugin output filename"):
        index_observations(stage, tx_escape_decl)

    # Shadowing identity/agent_script fails closed
    for reserved_name in ("identity", "agent_script"):
        monkeypatch.setattr(
            plugin_reference,
            "installed",
            lambda group, rn=reserved_name: [_fake_ep(rn, SealingBypassTransform)]
            if group == TRANSFORM_ENTRY_POINT_GROUP else (),
        )
        with pytest.raises(ObservationError):
            registered_transforms()


# ------------------------------------------------------------------ Guardrail 6: derived.py & snapshot discovery

def test_derived_template_and_combined_index_parity(tmp_path):
    assert TEMPLATE["modality"] == " or ".join(DERIVED_MODALITIES)
    assert " or ".join(DERIVED_MODALITIES) in brief_line()

    decl = load_declaration({
        "schema_version": "multivac_rsi.observations.v1",
        "channels": [{
            "id": "dev",
            "modality": "image",
            "delivery": "workspace_file",
            "media_types": ["image/png"],
            "paths": ["dev/*.png"],
            "max_images": 1,
            "max_bytes_per_image": 4096,
        }],
    })
    plan = resolve_plan(decl)
    (tmp_path / "stage").mkdir(parents=True)
    d = DerivedChannels(
        run_dir=tmp_path / "run",
        plan=plan,
        stage=tmp_path / "stage",
        workspace=tmp_path / "ws",
        sealed=frozenset(),
        scripts=SimpleNamespace(),
        model_session=None,
    )
    d.root.mkdir(parents=True, exist_ok=True)
    (tmp_path / "ws/observations").mkdir(parents=True)
    stage_t = tmp_path / "stage_t"
    (stage_t / "observations/ch_text").mkdir(parents=True)
    d._deliver(
        "ch_text",
        stage_t,
        {"channels": [{"id": "ch_text"}], "images": [], "texts": [{"channel": "ch_text", "path": "a.txt"}]},
    )
    combined_ti = json.loads((d.root / "index.json").read_text(encoding="utf-8"))
    assert set(combined_ti) == {"schema_version", "how_to_read", "channels", "images", "texts"}

    stage_a = tmp_path / "stage_a"
    (stage_a / "observations/ch_aud").mkdir(parents=True)
    d._deliver(
        "ch_aud",
        stage_a,
        {"channels": [{"id": "ch_aud"}], "images": [], "audio": [{"channel": "ch_aud", "path": "a.wav"}]},
    )
    combined_av = json.loads((d.root / "index.json").read_text(encoding="utf-8"))
    assert "audio" in combined_av and len(combined_av["audio"]) == 1
    assert "video" not in combined_av


def test_observation_builtin_plugin_tree_and_snapshot_metadata_parity():
    plugin_trees.activate()
    plugin_dir = ROOT / "plugins" / "multivac-rsi-observation-builtin"
    assert plugin_dir in plugin_trees.plugin_trees(ROOT)
    assert str(plugin_dir / "src") in sys.path

    generated = snapshot_metadata.generated_files(ROOT)
    ep_rel = "plugins/multivac-rsi-observation-builtin/src/multivac_rsi_observation_builtin.egg-info/entry_points.txt"
    assert ep_rel in generated
    ep_text = generated[ep_rel].decode("utf-8")
    assert f"[{SOURCE_ENTRY_POINT_GROUP}]" in ep_text
    assert f"[{DELIVERY_ENTRY_POINT_GROUP}]" in ep_text
    assert f"[{TRANSFORM_ENTRY_POINT_GROUP}]" in ep_text
    assert "artifact_files =" in ep_text
    assert "audio_opus =" in ep_text
    assert "video_quicktime =" in ep_text
    assert "text_excerpt =" in ep_text
    assert "video_keyframes =" in ep_text
    assert snapshot_metadata.differences(ROOT) == []
