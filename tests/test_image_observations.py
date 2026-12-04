"""Image observations: a package declares channels, the platform checks and indexes the staged images."""
import json
import struct
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.host import Host
from multivac_rsi.observations import (INDEX_PATH, ObservationError, ObservationHistory, apply_run_overrides,
                                  index_observations, load_declaration, sealed_digests, sniff_image)
from multivac_rsi.run_config import RunConfig
from multivac_rsi.task_package import TaskPackageError, load_task_package
from multivac_rsi.task_setups import configured
from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
from test_configured_task_setup import FakeEvaluation, _options
from test_run_config import setup_config


def png(width=4, height=3, seed=0):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = b"".join(b"\x00" + bytes((seed + x + y) % 256 for x in range(width * 3)) for y in range(height))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def jpeg(width=7, height=5):
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    sof = b"\xff\xc0" + struct.pack(">HBHHB", 11, 8, height, width, 1) + b"\x01\x11\x00"
    return b"\xff\xd8" + app0 + sof + b"\xff\xd9"


def webp_lossless(width=9, height=6):
    bits = (width - 1) | ((height - 1) << 14)
    payload = b"\x2f" + bits.to_bytes(4, "little") + b"\x00" * 4
    body = b"WEBP" + b"VP8L" + struct.pack("<I", len(payload)) + payload
    return b"RIFF" + struct.pack("<I", len(body)) + body


def channel(**overrides):
    raw = {"id": "spectra", "modality": "image", "delivery": "workspace_file", "media_types": ["image/png"],
           "paths": ["dev/instances/*/spectra/*.png"], "max_images": 4, "max_bytes_per_image": 4096}
    raw.update(overrides)
    return raw


def declaration(*channels):
    return load_declaration({"schema_version": "multivac_rsi.observations.v1", "channels": list(channels) or [channel()]})


def stage_with(tmp_path, files):
    stage = tmp_path / "stage"
    for rel, data in files.items():
        (stage / rel).parent.mkdir(parents=True, exist_ok=True)
        (stage / rel).write_bytes(data)
    stage.mkdir(exist_ok=True)
    return stage


# -- headers -----------------------------------------------------------------

@pytest.mark.parametrize("data,kind,size", [(png(4, 3), "image/png", (4, 3)), (jpeg(7, 5), "image/jpeg", (7, 5)),
                                            (webp_lossless(9, 6), "image/webp", (9, 6))])
def test_the_media_type_and_size_come_from_the_file_itself(tmp_path, data, kind, size):
    path = tmp_path / "frame"
    path.write_bytes(data)
    assert sniff_image(path) == {"media_type": kind, "width": size[0], "height": size[1]}


def test_a_file_that_is_no_image_is_refused(tmp_path):
    path = tmp_path / "fake.png"
    path.write_text("not an image")
    with pytest.raises(ObservationError, match="not a PNG"):
        sniff_image(path)


# -- declaration -------------------------------------------------------------

@pytest.mark.parametrize("override,message", [
    ({"modality": "hologram"}, "modality must be one of"),
    ({"delivery": "tool_result"}, "reserved"),
    ({"media_types": ["image/gif"]}, "media_types"),
    ({"paths": ["/abs/*.png"]}, "canonical workspace-relative"),
    ({"paths": ["../up/*.png"]}, "canonical workspace-relative"),
    ({"paths": [".rsi/*.png"]}, ".rsi"),
    ({"max_bytes_per_image": (10 << 20) + 1}, "must not exceed"),
    ({"history": {"keep_last": 0, "max_keep_last": 3}}, "static channel"),
    ({"history": {"keep_last": 65}}, "keep_last"),
    ({"surprise": True}, "unknown fields"),
])
def test_a_malformed_channel_is_refused(override, message):
    with pytest.raises(ObservationError, match=message):
        declaration(channel(**override))


def test_channel_ids_are_unique():
    with pytest.raises(ObservationError, match="unique"):
        declaration(channel(), channel())


def test_a_run_may_choose_history_only_inside_the_package_ceiling():
    stepped = declaration(channel(id="screen", history={"keep_last": 3, "max_keep_last": 5}))
    assert apply_run_overrides(stepped, {"history": {"screen": 5}})["channels"][0]["history"]["keep_last"] == 5
    assert stepped["channels"][0]["history"]["keep_last"] == 3
    with pytest.raises(ObservationError, match="1..5"):
        apply_run_overrides(stepped, {"history": {"screen": 6}})
    with pytest.raises(ObservationError, match="undeclared"):
        apply_run_overrides(stepped, {"history": {"other": 1}})
    with pytest.raises(ObservationError, match="1..0"):
        apply_run_overrides(declaration(), {"history": {"spectra": 1}})


# -- indexing ----------------------------------------------------------------

def test_staged_images_are_checked_and_indexed_for_the_agent(tmp_path):
    stage = stage_with(tmp_path, {"dev/instances/a/spectra/p1.png": png(4, 3),
                                  "dev/instances/a/spectra/p2.png": png(5, 2, seed=9),
                                  "dev/instances/a/instance.json": b"{}"})
    index = index_observations(stage, declaration())
    written = json.loads((stage / INDEX_PATH).read_text())
    assert written == index
    assert [(e["path"], e["width"], e["height"], e["media_type"]) for e in index["images"]] == [
        ("dev/instances/a/spectra/p1.png", 4, 3, "image/png"), ("dev/instances/a/spectra/p2.png", 5, 2, "image/png")]
    assert index["channels"] == [{"id": "spectra", "description": "", "delivery": "workspace_file",
                                  "keep_last": 0, "count": 2}]
    assert all(len(e["sha256"]) == 64 for e in index["images"])


@pytest.mark.parametrize("files,override,message", [
    ({}, {}, "required and no staged file"),
    ({"dev/instances/a/spectra/%d.png" % i: png(seed=i) for i in range(5)}, {}, "more than its max_images"),
    ({"dev/instances/a/spectra/big.png": png(64, 64)}, {"max_bytes_per_image": 100}, "over max_bytes_per_image"),
    ({"dev/instances/a/spectra/a.png": png(seed=1), "dev/instances/a/spectra/b.png": png(seed=2)},
     {"max_total_bytes": 100}, "over max_total_bytes"),
    ({"dev/instances/a/spectra/wide.png": png(10, 10)}, {"max_pixels": 99}, "over max_pixels"),
    ({"dev/instances/a/spectra/photo.png": jpeg()}, {}, "not a declared media type"),
    ({"dev/instances/a/spectra/photo.png": jpeg()}, {"media_types": ["image/png", "image/jpeg"]},
     "extension disagrees"),
    ({"dev/instances/a/spectra/text.png": b"plain text"}, {}, "not a PNG"),
])
def test_a_stage_that_breaks_its_channel_is_refused(tmp_path, files, override, message):
    stage = stage_with(tmp_path, files)
    with pytest.raises(ObservationError, match=message):
        index_observations(stage, declaration(channel(**override)))
    assert not (stage / INDEX_PATH).exists()


def test_an_optional_channel_may_be_empty(tmp_path):
    index = index_observations(stage_with(tmp_path, {}), declaration(channel(required=False)))
    assert index["images"] == [] and index["channels"][0]["count"] == 0


def test_a_linked_observation_is_refused(tmp_path):
    outside = tmp_path / "outside.png"
    outside.write_bytes(png())
    stage = stage_with(tmp_path, {"dev/instances/a/spectra/real.png": png(seed=3)})
    (stage / "dev/instances/a/spectra/link.png").symlink_to(outside)
    with pytest.raises(ObservationError, match="not a regular file"):
        index_observations(stage, declaration())


def test_one_file_belongs_to_one_channel(tmp_path):
    stage = stage_with(tmp_path, {"dev/instances/a/spectra/p.png": png()})
    with pytest.raises(ObservationError, match="already belongs"):
        index_observations(stage, declaration(channel(), channel(id="again")))


def test_sealed_material_is_refused_by_content_whatever_it_is_called(tmp_path):
    held_out = tmp_path / "source/instances/test-1"
    held_out.mkdir(parents=True)
    (held_out / "B2.png").write_bytes(png(seed=42))
    sealed = sealed_digests([held_out])
    clean = stage_with(tmp_path, {"dev/instances/a/spectra/p.png": png(seed=1)})
    assert index_observations(clean, declaration(), sealed=sealed)["images"]
    # The held-out spectrum renamed into the dev split, and as a non-image file elsewhere.
    for rel in ("dev/instances/a/spectra/renamed.png", "notes/copy.bin"):
        (clean / rel).parent.mkdir(parents=True, exist_ok=True)
        (clean / rel).write_bytes(png(seed=42))
        with pytest.raises(ObservationError, match="sealed material: " + rel):
            index_observations(clean, declaration(), sealed=sealed)
        (clean / rel).unlink()


def test_missing_sealed_material_is_an_error_not_an_empty_seal(tmp_path):
    with pytest.raises(ObservationError, match="missing"):
        sealed_digests([tmp_path / "nowhere"])


# -- stepped history ---------------------------------------------------------

def test_a_stepped_channel_keeps_exactly_its_window(tmp_path):
    screen = declaration(channel(id="screen", paths=["observations/screen/*.png"], max_images=3,
                                 history={"keep_last": 3}))["channels"][0]
    history = ObservationHistory(tmp_path, screen)
    for step in range(5):
        history.append(step, png(seed=step))
    assert [p.name for p in history.frames()] == ["00000002.png", "00000003.png", "00000004.png"]
    assert index_observations(tmp_path, {"schema_version": "multivac_rsi.observations.v1", "channels": [screen]}
                              )["channels"][0]["count"] == 3
    with pytest.raises(ObservationError, match="already has a frame"):
        history.append(4, png(seed=99))
    with pytest.raises(ObservationError, match="not a declared media type"):
        history.append(5, jpeg())
    assert [p.name for p in history.frames()] == ["00000002.png", "00000003.png", "00000004.png"]


def test_a_static_channel_has_no_history(tmp_path):
    with pytest.raises(ObservationError, match="static"):
        ObservationHistory(tmp_path, declaration()["channels"][0])


# -- configured lifecycle ----------------------------------------------------

class ImageStagingEvaluation(FakeEvaluation):
    """A plugin whose dev split carries images, the way a solver-checker split does."""

    def stage(self, context, stage):
        super().stage(context, stage)
        for name, seed in (("A2", 1), ("B2", 2)):
            target = stage / "dev/instances/dev-1/spectra" / (name + ".png")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(png(seed=seed))


@pytest.fixture
def image_plugin(monkeypatch):
    monkeypatch.setattr(configured, "load_task_evaluation", lambda name, options: ImageStagingEvaluation(**options))


def _declare(config, **override):
    manifest = json.loads((config.package / "manifest.json").read_text())
    manifest["observations"] = "observations.json"
    (config.package / "manifest.json").write_text(json.dumps(manifest))
    (config.package / "observations.json").write_text(json.dumps(
        {"schema_version": "multivac_rsi.observations.v1", "channels": [channel(**override)]}))


def _lifecycle(tmp_path, options, **override):
    path, _raw = setup_config(tmp_path)
    config = RunConfig.load(path)
    (config.package / "solver.txt").write_text("initial solver")
    (config.package / "agent_protocol.md").write_text("Submit solver.txt.")
    _declare(config, **override)
    package = load_task_package(config.package)
    setup = ConfiguredTaskSetup(**options)
    package = setup.prepare_package(package)
    host = Host.from_task_package(package, LocalProcessBackend(tmp_path / "units"), config.run_dir,
                                  defer_evaluation=True)
    return setup, host, package


def test_an_agent_with_no_channel_is_not_told_it_may_derive_observations(tmp_path, image_plugin):
    """The sealed-sweep fact is not permission to describe channels the Agent has none of.

    b0299d25 made _index_observations return a fact instead of None when the
    Agent has no channel, and prepare_agent decided the derived-observation
    brief line on "a fact came back". That put the line in front of the one
    Agent shape that branch exists for -- the pKa harness run, whose Agent
    declines the only channel it is offered -- describing a capability built on
    observations it does not receive.
    """
    from multivac_rsi.observation import load_package_declaration, parse_run_section, resolve_plan
    from multivac_rsi.observation.derived import brief_line
    setup, host, package = _lifecycle(tmp_path, _options(tmp_path))
    declared = load_package_declaration(package.root, package.host.manifest)
    setup.bind_observation(resolve_plan(declared, parse_run_section(
        {"roles": {"outer_agent": {"declines": ["spectra"]}}})))
    try:
        stage = setup.prepare_agent(host, package)
        brief = (stage / ".rsi/opening_brief.md").read_text(encoding="utf-8")
        assert "Derived observation channels" not in brief
        assert brief_line().split(":")[0] not in brief
        # The sweep is still recorded: the fact and the brief line are now two
        # separate decisions, and only the second one moved.
        inventory = json.loads((stage / ".rsi/inventory.json").read_text())
        assert inventory["observations"] == {"sealed_files_checked": 0}
        assert not (stage / INDEX_PATH).exists()
    finally:
        host.close()


def test_an_agent_with_a_channel_is_still_told_it_may_derive_observations(tmp_path, image_plugin):
    setup, host, package = _lifecycle(tmp_path, _options(tmp_path))
    try:
        stage = setup.prepare_agent(host, package)
        assert "Derived observation channels" in (stage / ".rsi/opening_brief.md").read_text(encoding="utf-8")
    finally:
        host.close()


def test_the_configured_setup_indexes_the_stage_the_agent_receives(tmp_path, image_plugin):
    setup, host, package = _lifecycle(tmp_path, _options(tmp_path))
    try:
        stage = setup.prepare_agent(host, package)
        inventory = json.loads((stage / ".rsi/inventory.json").read_text())
        assert inventory["observations"] == {"index": INDEX_PATH, "channels": {"spectra": 2},
                                             "sealed_files_checked": 0}
        index = json.loads((stage / INDEX_PATH).read_text())
        assert [e["path"] for e in index["images"]] == ["dev/instances/dev-1/spectra/A2.png",
                                                        "dev/instances/dev-1/spectra/B2.png"]
    finally:
        host.close()


def test_the_configured_setup_refuses_a_stage_holding_sealed_images(tmp_path, image_plugin):
    options = _options(tmp_path)
    held_out = tmp_path / "upstream/held_out"
    held_out.mkdir(parents=True)
    (held_out / "B2.png").write_bytes(png(seed=2))  # the same bytes the dev split stages
    options["agent"]["observations"] = {"sealed": ["source:upstream/held_out"]}
    setup, host, package = _lifecycle(tmp_path, options)
    try:
        with pytest.raises(ObservationError, match="sealed material"):
            setup.prepare_agent(host, package)
    finally:
        host.close()


def test_observation_settings_without_a_declaration_are_refused(tmp_path, image_plugin):
    path, _raw = setup_config(tmp_path)
    config = RunConfig.load(path)
    (config.package / "solver.txt").write_text("initial solver")
    (config.package / "agent_protocol.md").write_text("Submit solver.txt.")
    options = _options(tmp_path)
    options["agent"]["observations"] = {"history": {}}
    setup = ConfiguredTaskSetup(**options)
    package = setup.prepare_package(load_task_package(config.package))
    host = Host.from_task_package(package, LocalProcessBackend(tmp_path / "units"), config.run_dir,
                                  defer_evaluation=True)
    try:
        with pytest.raises(ValueError, match="declares no observations"):
            setup.prepare_agent(host, package)
    finally:
        host.close()


@pytest.mark.parametrize("agent_observations,message", [
    ({"sealed": ["workspace:x"]}, "agent.observations.sealed"),
    ({"sealed": "source:upstream"}, "lists path references"),
    ({"other": 1}, "unknown fields"),
])
def test_malformed_run_observation_settings_are_refused(tmp_path, agent_observations, message):
    options = _options(tmp_path)
    options["agent"]["observations"] = agent_observations
    with pytest.raises(ValueError, match=message):
        ConfiguredTaskSetup(**options)


def test_a_malformed_package_declaration_fails_at_package_load(tmp_path):
    path, _raw = setup_config(tmp_path)
    config = RunConfig.load(path)
    _declare(config, delivery="tool_result")
    with pytest.raises(TaskPackageError, match="reserved"):
        load_task_package(config.package)
