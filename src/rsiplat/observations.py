"""Image observations a task package declares and the platform delivers to the Agent.

A task package names its image observation *channels* in ``observations.json``
(manifest key ``observations``); this module is the one place that reads that
declaration, checks images against it and writes the Agent's index of them.

Delivery in this version is ``workspace_file``: the images are files inside the
Agent's staged workspace and the harness opens them with its own image-reading
tool. Which files a channel holds is declared by workspace-relative glob
patterns, so it does not matter who staged them -- an evaluation plugin's dev
split, a run configuration's ``agent.files`` or, for a stepped channel, an
:class:`ObservationHistory` writing one frame per step.

Nothing here decodes pixels. The media type is read from the file signature,
the dimensions from the header, and both are checked against the channel's
declared limits; a file whose extension disagrees with its signature is
refused, because an engine's image tool trusts the signature and the index
would otherwise describe a different file than the model receives.

Sealing: a run names the material the Agent must never hold before evaluation
(held-out instances). :func:`index_observations` refuses a stage that contains
any file whose bytes equal a sealed file, whatever its name or channel -- an
image is sealed by content, not by path, since the same spectrum copied under a
dev name is still the held-out spectrum.

Standard library only: this runs on the controller.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import struct
from pathlib import Path, PurePosixPath
from typing import Iterable, Mapping

SCHEMA = "rsiplat.observations.v1"
INDEX_SCHEMA = "rsiplat.observation_index.v1"
#: Where the Agent's index lives inside its staged workspace.
INDEX_PATH = ".rsi/observations.json"

MEDIA_TYPES = ("image/png", "image/jpeg", "image/webp")
_EXTENSIONS = {"image/png": (".png",), "image/jpeg": (".jpg", ".jpeg"), "image/webp": (".webp",)}
#: The one implemented delivery. ``tool_result`` (an image returned inside a
#: platform tool's result) is reserved: it needs every engine adapter and the
#: driver bound to carry image content, which this version does not claim.
DELIVERIES = ("workspace_file",)
#: Hard ceilings no declaration may raise. 10 MiB per image is the driver
#: bound's own inline-image ceiling (``declared_driver_bounds``), so a declared
#: image is never one the metered driver would refuse for size alone.
MAX_IMAGE_BYTES = 10 << 20
MAX_IMAGES = 4096
MAX_KEEP_LAST = 64

_ID = re.compile(r"[a-z][a-z0-9_]{0,63}")
_CHANNEL_FIELDS = {"id", "modality", "delivery", "description", "media_types", "paths", "max_images",
                   "max_bytes_per_image", "max_total_bytes", "max_pixels", "history", "required"}
_HISTORY_FIELDS = {"keep_last", "max_keep_last"}


class ObservationError(ValueError):
    """An observation declaration, image or stage that breaks its contract."""


def _positive_int(value, label, ceiling=None):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ObservationError(label + " must be a positive integer")
    if ceiling is not None and value > ceiling:
        raise ObservationError("%s must not exceed %d" % (label, ceiling))
    return value


def _pattern(text, label):
    if not isinstance(text, str) or not text or "\\" in text or "\0" in text:
        raise ObservationError(label + " must be a workspace-relative glob")
    path = PurePosixPath(text)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != text:
        raise ObservationError(label + " must be a canonical workspace-relative glob")
    if path.parts and path.parts[0] == ".rsi":
        raise ObservationError(label + " must not name the platform's .rsi directory")
    return text


def _history(raw, label):
    if raw is None:
        return {"keep_last": 0, "max_keep_last": 0}
    if not isinstance(raw, Mapping) or set(raw) - _HISTORY_FIELDS or "keep_last" not in raw:
        raise ObservationError(label + " is {keep_last, max_keep_last?}")
    keep = raw["keep_last"]
    if isinstance(keep, bool) or not isinstance(keep, int) or not 0 <= keep <= MAX_KEEP_LAST:
        raise ObservationError("%s.keep_last is an integer from 0 to %d" % (label, MAX_KEEP_LAST))
    ceiling = raw.get("max_keep_last", keep)
    if isinstance(ceiling, bool) or not isinstance(ceiling, int) or not keep <= ceiling <= MAX_KEEP_LAST:
        raise ObservationError("%s.max_keep_last is an integer from keep_last to %d" % (label, MAX_KEEP_LAST))
    if keep == 0 and ceiling:
        raise ObservationError(label + ": a static channel (keep_last 0) has no history to raise")
    return {"keep_last": keep, "max_keep_last": ceiling}


def _channel(raw, index):
    label = "observations.channels[%d]" % index
    if not isinstance(raw, Mapping):
        raise ObservationError(label + " must be an object")
    unknown = set(raw) - _CHANNEL_FIELDS
    if unknown:
        raise ObservationError(label + " has unknown fields: " + ", ".join(sorted(unknown)))
    for name in ("id", "modality", "delivery", "media_types", "paths", "max_images", "max_bytes_per_image"):
        if name not in raw:
            raise ObservationError(label + " is missing " + name)
    if not isinstance(raw["id"], str) or not _ID.fullmatch(raw["id"]):
        raise ObservationError(label + ".id must be a lower-case safe name")
    label = "observation channel " + raw["id"]
    if raw["modality"] != "image":
        raise ObservationError(label + ": only the image modality is defined")
    if raw["delivery"] not in DELIVERIES:
        raise ObservationError(label + ": delivery must be one of " + ", ".join(DELIVERIES)
                               + " (tool_result is reserved, not implemented)")
    types = raw["media_types"]
    if (not isinstance(types, list) or not types or len(set(types)) != len(types)
            or any(kind not in MEDIA_TYPES for kind in types)):
        raise ObservationError(label + ".media_types is a non-empty subset of " + ", ".join(MEDIA_TYPES))
    paths = raw["paths"]
    if not isinstance(paths, list) or not paths:
        raise ObservationError(label + ".paths must list at least one glob")
    paths = [_pattern(item, label + ".paths") for item in paths]
    channel = {
        "id": raw["id"], "modality": "image", "delivery": raw["delivery"],
        "description": str(raw.get("description") or ""), "media_types": list(types), "paths": paths,
        "max_images": _positive_int(raw["max_images"], label + ".max_images", MAX_IMAGES),
        "max_bytes_per_image": _positive_int(raw["max_bytes_per_image"], label + ".max_bytes_per_image",
                                             MAX_IMAGE_BYTES),
        "history": _history(raw.get("history"), label + ".history"),
        "required": raw.get("required", True),
    }
    if type(channel["required"]) is not bool:
        raise ObservationError(label + ".required must be a boolean")
    total = raw.get("max_total_bytes", channel["max_images"] * channel["max_bytes_per_image"])
    channel["max_total_bytes"] = _positive_int(total, label + ".max_total_bytes")
    if "max_pixels" in raw:
        channel["max_pixels"] = _positive_int(raw["max_pixels"], label + ".max_pixels")
    return channel


def load_declaration(raw) -> dict:
    """Validate an ``observations.json`` document; returns its normalised form."""
    if not isinstance(raw, Mapping) or set(raw) - {"schema_version", "channels", "NOTE"}:
        raise ObservationError("observations must be {schema_version, channels}")
    if raw.get("schema_version") != SCHEMA:
        raise ObservationError("observations.schema_version must be " + SCHEMA)
    channels = raw.get("channels")
    if not isinstance(channels, list) or not channels:
        raise ObservationError("observations.channels must list at least one channel")
    loaded = [_channel(item, index) for index, item in enumerate(channels)]
    ids = [item["id"] for item in loaded]
    if len(set(ids)) != len(ids):
        raise ObservationError("observation channel ids must be unique")
    return {"schema_version": SCHEMA, "channels": loaded}


def load_package_declaration(root, manifest) -> dict | None:
    """The package's declaration (``manifest["observations"]``), or None when it declares none."""
    rel = manifest.get("observations")
    if rel is None:
        return None
    path = PurePosixPath(str(rel))
    if not rel or path.is_absolute() or ".." in path.parts:
        raise ObservationError("manifest observations must be a package-relative path")
    file = Path(root) / str(path)
    if file.is_symlink() or not file.is_file():
        raise ObservationError("manifest observations file is missing: " + str(rel))
    try:
        raw = json.loads(file.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ObservationError("observations file is not valid JSON: %s" % error) from error
    return load_declaration(raw)


def apply_run_overrides(declaration, overrides) -> dict:
    """A run's ``agent.observations.history`` choices, inside each channel's declared ceiling."""
    history = dict((overrides or {}).get("history") or {})
    channels = {item["id"]: item for item in declaration["channels"]}
    unknown = set(history) - set(channels)
    if unknown:
        raise ObservationError("agent.observations.history names undeclared channels: "
                               + ", ".join(sorted(unknown)))
    result = {"schema_version": declaration["schema_version"], "channels": []}
    for channel in declaration["channels"]:
        channel = dict(channel, history=dict(channel["history"]))
        if channel["id"] in history:
            keep = history[channel["id"]]
            ceiling = channel["history"]["max_keep_last"]
            if isinstance(keep, bool) or not isinstance(keep, int) or not 1 <= keep <= ceiling:
                raise ObservationError("agent.observations.history.%s must be 1..%d (the package ceiling)"
                                       % (channel["id"], ceiling))
            channel["history"]["keep_last"] = keep
        result["channels"].append(channel)
    return result


# -- image headers -----------------------------------------------------------

def _png(head):
    if len(head) >= 24 and head[12:16] == b"IHDR":
        return struct.unpack(">II", head[16:24])
    raise ObservationError("PNG without a leading IHDR chunk")


def _jpeg(stream):
    stream.seek(2)
    while True:
        marker = stream.read(2)
        if len(marker) < 2 or marker[0] != 0xFF:
            raise ObservationError("JPEG without a frame header")
        kind = marker[1]
        if kind in (0xD8, 0x01) or 0xD0 <= kind <= 0xD7:
            continue
        size = stream.read(2)
        if len(size) < 2:
            raise ObservationError("truncated JPEG segment")
        length = struct.unpack(">H", size)[0]
        if length < 2:
            raise ObservationError("invalid JPEG segment length")
        if kind in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            frame = stream.read(5)
            if len(frame) < 5:
                raise ObservationError("truncated JPEG frame header")
            height, width = struct.unpack(">HH", frame[1:5])
            return width, height
        stream.seek(length - 2, os.SEEK_CUR)


def _webp(head):
    chunk = head[12:16]
    if chunk == b"VP8X" and len(head) >= 30:
        return (int.from_bytes(head[24:27], "little") + 1, int.from_bytes(head[27:30], "little") + 1)
    if chunk == b"VP8L" and len(head) >= 25 and head[20] == 0x2F:
        bits = int.from_bytes(head[21:25], "little")
        return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    if chunk == b"VP8 " and len(head) >= 30 and head[23:26] == b"\x9d\x01\x2a":
        width, height = struct.unpack("<HH", head[26:30])
        return width & 0x3FFF, height & 0x3FFF
    raise ObservationError("WebP without a readable frame header")


def _sniff_stream(stream) -> dict:
    head = stream.read(32)
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        kind, (width, height) = "image/png", _png(head)
    elif head.startswith(b"\xff\xd8\xff"):
        kind, (width, height) = "image/jpeg", _jpeg(stream)
    elif head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        kind, (width, height) = "image/webp", _webp(head)
    else:
        raise ObservationError("not a PNG, JPEG or WebP image")
    if not width or not height:
        raise ObservationError("image has a zero dimension")
    return {"media_type": kind, "width": int(width), "height": int(height)}


def sniff_image(path) -> dict:
    """Media type and dimensions from the file's own signature and header."""
    with Path(path).open("rb") as stream:
        return _sniff_stream(stream)


def sniff_image_bytes(data: bytes) -> dict:
    """``sniff_image`` for bytes already in memory, such as a decoded inline image."""
    import io
    return _sniff_stream(io.BytesIO(data))


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sealed_digests(paths: Iterable) -> frozenset:
    """Content digests of every regular file under the sealed paths."""
    found = set()
    for item in paths:
        item = Path(item)
        if item.is_symlink():
            raise ObservationError("sealed material must not be a link: " + item.name)
        files = [item] if item.is_file() else sorted(p for p in item.rglob("*") if p.is_file()) if item.is_dir() else None
        if files is None:
            raise ObservationError("sealed material is missing: " + item.name)
        found.update(_sha256(path) for path in files)
    return frozenset(found)


def _walk(root):
    for directory, names, files in os.walk(root):
        names.sort()
        for name in sorted(files) + [n for n in names if (Path(directory) / n).is_symlink()]:
            path = Path(directory) / name
            yield path, path.relative_to(root).as_posix()


def index_observations(stage, declaration, *, sealed=frozenset()) -> dict:
    """Check every declared image in ``stage`` and write the Agent's index.

    Raises :class:`ObservationError` when a channel's files break its limits, a
    required channel is empty, a matched path is a link or not an image of a
    declared type, or any staged file has the bytes of sealed material.
    """
    stage = Path(stage).resolve(strict=True)
    entries, claimed = [], {}
    files = list(_walk(stage))
    if sealed:
        for path, rel in files:
            if not path.is_symlink() and path.is_file() and _sha256(path) in sealed:
                raise ObservationError("the Agent stage holds sealed material: " + rel)
    for channel in declaration["channels"]:
        matched = [(path, rel) for path, rel in files
                   if not rel.startswith(".rsi/") and any(fnmatch.fnmatchcase(rel, pattern)
                                                          for pattern in channel["paths"])]
        label = "observation channel " + channel["id"]
        if not matched and channel["required"]:
            raise ObservationError(label + " is required and no staged file matches its paths")
        if len(matched) > channel["max_images"]:
            raise ObservationError("%s holds %d images, more than its max_images %d"
                                   % (label, len(matched), channel["max_images"]))
        total = 0
        for path, rel in matched:
            if path.is_symlink() or not path.is_file():
                raise ObservationError(label + ": observation is not a regular file: " + rel)
            if rel in claimed:
                raise ObservationError("%s: %s already belongs to channel %s" % (label, rel, claimed[rel]))
            claimed[rel] = channel["id"]
            size = path.stat().st_size
            if size > channel["max_bytes_per_image"]:
                raise ObservationError("%s: %s is %d bytes, over max_bytes_per_image %d"
                                       % (label, rel, size, channel["max_bytes_per_image"]))
            facts = sniff_image(path)
            if facts["media_type"] not in channel["media_types"]:
                raise ObservationError("%s: %s is %s, not a declared media type" % (label, rel, facts["media_type"]))
            if PurePosixPath(rel).suffix.lower() not in _EXTENSIONS[facts["media_type"]]:
                raise ObservationError("%s: %s's extension disagrees with its %s signature"
                                       % (label, rel, facts["media_type"]))
            if "max_pixels" in channel and facts["width"] * facts["height"] > channel["max_pixels"]:
                raise ObservationError("%s: %s is %dx%d, over max_pixels %d"
                                       % (label, rel, facts["width"], facts["height"], channel["max_pixels"]))
            total += size
            entries.append({"channel": channel["id"], "path": rel, "bytes": size, "sha256": _sha256(path), **facts})
        if total > channel["max_total_bytes"]:
            raise ObservationError("%s holds %d bytes, over max_total_bytes %d"
                                   % (label, total, channel["max_total_bytes"]))
    index = {
        "schema_version": INDEX_SCHEMA,
        "how_to_read": "Each path is an image file in this workspace, relative to its root. Open it with "
                       "your harness's own image-reading tool; reading it as text shows only bytes.",
        "channels": [{"id": c["id"], "description": c["description"], "delivery": c["delivery"],
                      "keep_last": c["history"]["keep_last"],
                      "count": sum(1 for e in entries if e["channel"] == c["id"])}
                     for c in declaration["channels"]],
        "images": entries,
    }
    target = stage / INDEX_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    return index


class ObservationHistory:
    """The last ``keep_last`` frames of one stepped channel, as workspace files.

    Frames are written as ``<root>/<channel>/<step:08d><ext>`` and older ones
    removed, so what the Agent can open is exactly the configured window. The
    caller (an engine adapter or environment plugin) still decides when a step
    happens; this class only owns the files and their bounds.
    """

    def __init__(self, workspace, channel, *, root="observations"):
        if channel["history"]["keep_last"] < 1:
            raise ObservationError("observation channel %s is static; it keeps no history" % channel["id"])
        self.channel = channel
        self.workspace = Path(workspace)
        self.directory = self.workspace / _pattern(root, "history root") / channel["id"]

    def frames(self):
        if not self.directory.is_dir():
            return []
        return sorted(p for p in self.directory.iterdir() if p.is_file() and not p.is_symlink())

    def append(self, step, data: bytes) -> Path:
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ObservationError("a step is a non-negative integer")
        if not isinstance(data, (bytes, bytearray)) or not data:
            raise ObservationError("a frame is non-empty bytes")
        if len(data) > self.channel["max_bytes_per_image"]:
            raise ObservationError("frame is %d bytes, over max_bytes_per_image %d"
                                   % (len(data), self.channel["max_bytes_per_image"]))
        self.directory.mkdir(parents=True, exist_ok=True)
        if self.directory.is_symlink():
            raise ObservationError("history directory must not be a link")
        temporary = self.directory / (".incoming-%08d" % step)
        temporary.write_bytes(bytes(data))
        try:
            facts = sniff_image(temporary)
            if facts["media_type"] not in self.channel["media_types"]:
                raise ObservationError("frame is %s, not a declared media type" % facts["media_type"])
            if "max_pixels" in self.channel and facts["width"] * facts["height"] > self.channel["max_pixels"]:
                raise ObservationError("frame is over max_pixels")
            target = self.directory / ("%08d%s" % (step, _EXTENSIONS[facts["media_type"]][0]))
            if any(frame.stem == target.stem for frame in self.frames()):
                raise ObservationError("step %d already has a frame" % step)
            os.replace(temporary, target)
        finally:
            if temporary.exists():
                temporary.unlink()
        for old in self.frames()[:-self.channel["history"]["keep_last"]]:
            old.unlink()
        return target
