"""Sources: the raw observables a task package or benchmark adapter declares.

A source has a modality, an origin and a visibility ceiling (the roles that may
ever read it). Three origins can be declared in this version:

``workspace_files``
    files staged into the Agent's workspace, named by workspace-relative globs.
    A ``workspace_file`` channel that lists ``paths`` declares one of these
    implicitly, under the channel's own id, which is every declaration written
    before sources had a name of their own.
``environment_step``
    what a benchmark environment produces each step for the model under test
    (a desktop benchmark's per-step screenshot and accessibility tree). The benchmark's adapter
    plugin reads and delivers it; the declaration names the upstream types so
    a run can only choose among them.
``instance_files``
    files inside each evaluated task instance, named by instance-relative
    globs (``spectra/*.png``). They exist only in the Host's frozen copy of a
    split and reach no workspace: the platform's evaluated-session worker gives
    one session the matching files of the one instance it is solving
    (delivery ``session_inline``).

``evaluation_feedback``, ``rollout_recording`` and ``transform_output`` are
named for the diagnostic sources and Agent-authored channels that come next
and are refused until something produces them.

Media facts (image, audio, video) are read from the file's own signature and
header, never from its name; nothing here decodes pixels, waveforms, or frames.
"""
from __future__ import annotations

import io
import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Mapping

from multivac_rsi.observation.errors import ObservationError
from multivac_rsi.observation.roles import ROLES

#: Every modality a source may have.
MODALITIES = ("text", "image", "audio", "video")
WORKSPACE_FILES = "workspace_files"
ENVIRONMENT_STEP = "environment_step"
INSTANCE_FILES = "instance_files"
#: Origins a declaration may use now, and those reserved for later steps.
ORIGINS = (WORKSPACE_FILES, ENVIRONMENT_STEP, INSTANCE_FILES)
#: Origins whose ``paths`` are part of the declaration.
PATH_ORIGINS = (WORKSPACE_FILES, INSTANCE_FILES)
RESERVED_ORIGINS = {
    "evaluation_feedback": "evaluation feedback as a source is not produced yet",
    "rollout_recording": "rollout recordings as a source are not produced yet",
    "transform_output": "a transform's output is a channel; an Agent defines one with a define_channel patch, "
                        "not a package with a source",
}

MEDIA_TYPES = ("image/png", "image/jpeg", "image/webp")
EXTENSIONS = {"image/png": (".png",), "image/jpeg": (".jpg", ".jpeg"), "image/webp": (".webp",)}

TEXT_MEDIA_TYPES = ("text/plain", "text/markdown", "application/json", "text/csv", "text/tab-separated-values")
AUDIO_MEDIA_TYPES = ("audio/wav", "audio/flac", "audio/mpeg", "audio/ogg", "audio/pcm")
VIDEO_MEDIA_TYPES = ("video/mp4", "video/webm", "video/x-matroska")
#: Raw headerless PCM has no magic bytes or file sniffer; admitted on step_request only.
STREAM_ONLY_MEDIA_TYPES = frozenset({"audio/pcm"})
MEDIA_TYPES_BY_MODALITY = {
    "text": TEXT_MEDIA_TYPES,
    "image": MEDIA_TYPES,
    "audio": AUDIO_MEDIA_TYPES,
    "video": VIDEO_MEDIA_TYPES,
}
EXTENSIONS_BY_MEDIA_TYPE = {
    **EXTENSIONS,
    "text/plain": (".txt",),
    "text/markdown": (".md",),
    "application/json": (".json", ".jsonl"),
    "text/csv": (".csv",),
    "text/tab-separated-values": (".tsv",),
    "audio/wav": (".wav",),
    "audio/flac": (".flac",),
    "audio/mpeg": (".mp3",),
    "audio/ogg": (".ogg",),
    "video/mp4": (".mp4",),
    "video/webm": (".webm",),
    "video/x-matroska": (".mkv",),
}

ID = re.compile(r"[a-z][a-z0-9_]{0,63}")
_SOURCE_FIELDS = {"id", "modality", "origin", "description", "paths", "visible_to"}


def workspace_glob(text, label):
    """A canonical workspace-relative glob that does not reach into ``.rsi``."""
    if not isinstance(text, str) or not text or "\\" in text or "\0" in text:
        raise ObservationError(label + " must be a workspace-relative glob")
    path = PurePosixPath(text)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != text:
        raise ObservationError(label + " must be a canonical workspace-relative glob")
    if path.parts and path.parts[0] == ".rsi":
        raise ObservationError(label + " must not name the platform's .rsi directory")
    return text


def role_list(raw, label):
    if (not isinstance(raw, list) or not raw or len(set(raw)) != len(raw)
            or any(item not in ROLES for item in raw)):
        raise ObservationError(label + " is a non-empty list of roles: " + ", ".join(ROLES))
    return [role for role in ROLES if role in raw]


@dataclass(frozen=True)
class Source:
    """One raw observable and who may ever read it."""

    id: str
    modality: str
    origin: str
    visible_to: tuple = ()
    paths: tuple = ()
    description: str = ""

    def to_dict(self) -> dict:
        out = {"id": self.id, "modality": self.modality, "origin": self.origin,
               "visible_to": list(self.visible_to), "description": self.description}
        if self.origin in PATH_ORIGINS:
            out["paths"] = list(self.paths)
        return out

    @classmethod
    def from_dict(cls, raw: Mapping) -> "Source":
        return cls(raw["id"], raw["modality"], raw["origin"], tuple(raw.get("visible_to", ())),
                   tuple(raw.get("paths", ())), str(raw.get("description") or ""))


def load_source(raw, index) -> dict:
    """One entry of a declaration's ``sources``, normalised."""
    label = "observations.sources[%d]" % index
    if not isinstance(raw, Mapping):
        raise ObservationError(label + " must be an object")
    unknown = set(raw) - _SOURCE_FIELDS
    if unknown:
        raise ObservationError(label + " has unknown fields: " + ", ".join(sorted(unknown)))
    for name in ("id", "modality", "origin", "visible_to"):
        if name not in raw:
            raise ObservationError(label + " is missing " + name)
    if not isinstance(raw["id"], str) or not ID.fullmatch(raw["id"]):
        raise ObservationError(label + ".id must be a lower-case safe name")
    label = "observation source " + raw["id"]
    if raw["modality"] not in MODALITIES:
        raise ObservationError(label + ".modality must be one of " + ", ".join(MODALITIES))
    origin = raw["origin"]
    if origin in RESERVED_ORIGINS:
        raise ObservationError("%s: origin %s is reserved (%s)" % (label, origin, RESERVED_ORIGINS[origin]))
    if origin not in ORIGINS:
        raise ObservationError(label + ".origin must be one of " + ", ".join(ORIGINS))
    source = Source(raw["id"], raw["modality"], origin, tuple(role_list(raw["visible_to"], label + ".visible_to")),
                    description=str(raw.get("description") or ""))
    if origin in PATH_ORIGINS:
        paths = raw.get("paths")
        if not isinstance(paths, list) or not paths:
            raise ObservationError(label + ".paths must list at least one glob")
        source = Source(source.id, source.modality, origin, source.visible_to,
                        tuple(workspace_glob(item, label + ".paths") for item in paths), source.description)
    elif "paths" in raw:
        raise ObservationError(label + ": only a workspace_files or instance_files source has paths")
    if origin == INSTANCE_FILES and source.visible_to != ("inner_model",):
        # Held-out instances are Host-private; an outer Agent reads an instance
        # only through a split staged into its workspace (workspace_files).
        raise ObservationError(label + ": an instance_files source is visible to inner_model only")
    return source.to_dict()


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
    return _sniff_stream(io.BytesIO(data))


# -- audio & video headers ---------------------------------------------------

def sniff_audio_bytes(data: bytes) -> dict:
    """Audio media type from the stream's own magic bytes; zero decoding."""
    head = bytes(data[:64])
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return {"media_type": "audio/wav"}
    if head[:4] == b"fLaC":
        return {"media_type": "audio/flac"}
    if head[:4] == b"OggS":
        return {"media_type": "audio/ogg"}
    if head[:3] == b"ID3" or (
        len(head) >= 4
        and head[0] == 0xFF
        and (head[1] & 0xE0) == 0xE0
        and (head[1] & 0x18) != 0x08
        and (head[1] & 0x06) != 0x00
        and (head[2] & 0xF0) != 0xF0
        and (head[2] & 0x0C) != 0x0C
    ):
        return {"media_type": "audio/mpeg"}
    raise ObservationError("unsupported or corrupt audio file header")


def sniff_audio(path) -> dict:
    """Audio media type from the file's own signature and header."""
    with Path(path).open("rb") as stream:
        return sniff_audio_bytes(stream.read(64))


def sniff_video_bytes(data: bytes) -> dict:
    """Video media type from the stream's own magic bytes; zero decoding."""
    head = bytes(data[:128])
    if len(head) >= 12 and head[4:8] == b"ftyp":
        return {"media_type": "video/mp4"}
    if head[:4] == b"\x1a\x45\xdf\xa3":
        if b"webm" in head:
            return {"media_type": "video/webm"}
        if b"matroska" in head:
            return {"media_type": "video/x-matroska"}
        raise ObservationError("unsupported or corrupt video file header")
    raise ObservationError("unsupported or corrupt video file header")


def sniff_video(path) -> dict:
    """Video media type from the file's own signature and header."""
    with Path(path).open("rb") as stream:
        return sniff_video_bytes(stream.read(128))
