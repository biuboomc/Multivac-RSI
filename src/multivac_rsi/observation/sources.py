"""Sources: the raw observables a task package declares.

A source has a modality, an origin and a visibility ceiling (the roles that may
ever read it). Three built-in origins can be declared in core:

``workspace_files``
    files staged into the Agent's workspace, named by workspace-relative globs.
    A ``workspace_file`` channel that lists ``paths`` declares one of these
    implicitly, under the channel's own id, which is every declaration written
    before sources had a name of their own.
``environment_step``
    what an environment produces each step for the model under test
    (a per-step screenshot and accessibility tree). The environment adapter
    plugin reads and delivers it; the declaration names the upstream types so
    a run can only choose among them.
``instance_files``
    files inside each evaluated task instance, named by instance-relative
    globs (``spectra/*.png``). They exist only in the Host's frozen copy of a
    split and reach no workspace: the platform's evaluated-session worker gives
    one session the matching files of the one instance it is solving
    (delivery ``session_inline``).

Additional origins may be supplied by plugins via the
``multivac_rsi.observation_sources`` entry-point group. ``evaluation_feedback``,
``rollout_recording`` and ``transform_output`` remain reserved in core.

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
from typing import Mapping, Protocol, runtime_checkable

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

SOURCE_ENTRY_POINT_GROUP = "multivac_rsi.observation_sources"
DELIVERY_ENTRY_POINT_GROUP = "multivac_rsi.observation_deliveries"
_CORE_DELIVERY_NAMES = frozenset({"workspace_file", "step_request", "session_inline", "tool_result"})
_SNIFF_READ_BYTES = 256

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
_ALL_CORE_MEDIA_TYPES = frozenset(
    mt for types in MEDIA_TYPES_BY_MODALITY.values() for mt in types
)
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
_PROTECTED_SOURCE_KEYS = ("id", "modality", "origin", "visible_to", "paths")


@runtime_checkable
class ObservationSourcePlugin(Protocol):
    """Plugin contract for an observation source origin.

    Plugins may also define an optional ``validate_source(self, raw: Mapping, label: str) -> dict``
    hook; returned mappings may not override ``id``, ``modality``, ``origin``, ``visible_to``,
    or ``paths``.
    """

    origin: str
    modalities: tuple[str, ...]
    requires_paths: bool


@runtime_checkable
class ObservationMediaSnifferPlugin(Protocol):
    """Plugin contract for extending header-based media sniffing and media types."""

    name: str
    modality: str
    media_types: tuple[str, ...]
    extensions: Mapping[str, tuple[str, ...]]
    stream_only_media_types: frozenset[str]

    def sniff_bytes(self, data: bytes) -> dict | None:
        ...


@runtime_checkable
class ObservationDeliveryPlugin(Protocol):
    """Plugin contract for custom observation channel deliveries.

    Plugins may also define optional ``validate_channel(self, channel: Mapping, label: str) -> None``
    and ``deliver(self, stage: Path, channel: Mapping, matched: list[tuple[Path, str]]) -> list[Mapping]``
    hooks. Core always enforces sealing, symlink refusal, single-channel claim, and budgets.
    """

    name: str
    role: str
    performer: str
    modalities: tuple[str, ...]
    uses_paths: bool
    allowed_origins: tuple[str, ...]


def _instantiate(loaded, label: str):
    if isinstance(loaded, type):
        try:
            return loaded()
        except Exception as error:
            raise ObservationError("%s failed to instantiate: %s" % (label, error)) from error
    return loaded


def registered_source_plugins() -> dict[str, ObservationSourcePlugin]:
    """Return validated source plugins keyed by ``origin`` (fresh scan every call)."""
    from multivac_rsi.plugin_reference import installed

    found: dict[str, ObservationSourcePlugin] = {}
    for entry in installed(SOURCE_ENTRY_POINT_GROUP):
        ep_name = str(getattr(entry, "name", "")).strip()
        if not ep_name or not ID.fullmatch(ep_name):
            raise ObservationError("%s registers invalid origin name %r" % (SOURCE_ENTRY_POINT_GROUP, ep_name))
        if ep_name in found:
            raise ObservationError("%s registers duplicate origin %r" % (SOURCE_ENTRY_POINT_GROUP, ep_name))
        if ep_name in ORIGINS or ep_name in RESERVED_ORIGINS:
            raise ObservationError("%s cannot shadow built-in or reserved origin %r"
                                   % (SOURCE_ENTRY_POINT_GROUP, ep_name))
        plugin = _instantiate(entry.load(), "%s:%s" % (SOURCE_ENTRY_POINT_GROUP, ep_name))
        if not isinstance(plugin, ObservationSourcePlugin):
            raise ObservationError("%s:%s does not conform to ObservationSourcePlugin"
                                   % (SOURCE_ENTRY_POINT_GROUP, ep_name))
        if not isinstance(plugin.origin, str) or not ID.fullmatch(plugin.origin):
            raise ObservationError("%s:%s has invalid origin %r"
                                   % (SOURCE_ENTRY_POINT_GROUP, ep_name, plugin.origin))
        if plugin.origin != ep_name:
            raise ObservationError("%s:%s origin %r does not match entry point name"
                                   % (SOURCE_ENTRY_POINT_GROUP, ep_name, plugin.origin))
        if (not isinstance(plugin.modalities, (tuple, list)) or not plugin.modalities
                or len(set(plugin.modalities)) != len(plugin.modalities)
                or any(not isinstance(m, str) or m not in MODALITIES for m in plugin.modalities)):
            raise ObservationError("%s:%s modalities must be a non-empty subset of %s"
                                   % (SOURCE_ENTRY_POINT_GROUP, ep_name, ", ".join(MODALITIES)))
        if type(plugin.requires_paths) is not bool:
            raise ObservationError("%s:%s requires_paths must be a boolean"
                                   % (SOURCE_ENTRY_POINT_GROUP, ep_name))
        validator = getattr(plugin, "validate_source", None)
        if validator is not None and not callable(validator):
            raise ObservationError("%s:%s validate_source must be callable"
                                   % (SOURCE_ENTRY_POINT_GROUP, ep_name))
        found[ep_name] = plugin
    return found


def _validate_sniffer_plugin(plugin, ep_name: str, seen_media_types: set[str]) -> None:
    if not isinstance(plugin.name, str) or plugin.name != ep_name:
        raise ObservationError("%s:%s sniffer name %r does not match entry point name"
                               % (DELIVERY_ENTRY_POINT_GROUP, ep_name, plugin.name))
    if not isinstance(plugin.modality, str) or plugin.modality not in MODALITIES:
        raise ObservationError("%s:%s sniffer modality must be one of %s"
                               % (DELIVERY_ENTRY_POINT_GROUP, ep_name, ", ".join(MODALITIES)))
    if (not isinstance(plugin.media_types, (tuple, list)) or not plugin.media_types
            or any(not isinstance(mt, str) or not mt.strip() for mt in plugin.media_types)
            or len(set(plugin.media_types)) != len(plugin.media_types)):
        raise ObservationError("%s:%s sniffer media_types must be a non-empty sequence of distinct strings"
                               % (DELIVERY_ENTRY_POINT_GROUP, ep_name))
    for mt in plugin.media_types:
        if mt in _ALL_CORE_MEDIA_TYPES or mt in STREAM_ONLY_MEDIA_TYPES:
            raise ObservationError("%s:%s cannot shadow built-in media type %r"
                                   % (DELIVERY_ENTRY_POINT_GROUP, ep_name, mt))
        if mt in seen_media_types:
            raise ObservationError("%s:%s registers duplicate media type %r"
                                   % (DELIVERY_ENTRY_POINT_GROUP, ep_name, mt))
        seen_media_types.add(mt)
    if not isinstance(plugin.stream_only_media_types, (frozenset, set, tuple, list)):
        raise ObservationError("%s:%s stream_only_media_types must be a collection of strings"
                               % (DELIVERY_ENTRY_POINT_GROUP, ep_name))
    for mt in plugin.stream_only_media_types:
        if mt in STREAM_ONLY_MEDIA_TYPES or mt in _ALL_CORE_MEDIA_TYPES:
            raise ObservationError("%s:%s cannot shadow built-in stream-only media type %r"
                                   % (DELIVERY_ENTRY_POINT_GROUP, ep_name, mt))
        if mt not in plugin.media_types:
            raise ObservationError("%s:%s stream_only_media_types names undeclared media type %r"
                                   % (DELIVERY_ENTRY_POINT_GROUP, ep_name, mt))
    if not isinstance(plugin.extensions, Mapping):
        raise ObservationError("%s:%s extensions must be a mapping" % (DELIVERY_ENTRY_POINT_GROUP, ep_name))
    for mt, exts in plugin.extensions.items():
        if mt not in plugin.media_types:
            raise ObservationError("%s:%s extensions names undeclared media type %r"
                                   % (DELIVERY_ENTRY_POINT_GROUP, ep_name, mt))
        if (not isinstance(exts, (tuple, list)) or not exts
                or any(not isinstance(ext, str) or not ext.startswith(".") or ext != ext.lower() for ext in exts)):
            raise ObservationError("%s:%s extensions[%r] must be lowercase extensions starting with '.'"
                                   % (DELIVERY_ENTRY_POINT_GROUP, ep_name, mt))
    stream_only = set(plugin.stream_only_media_types)
    for mt in plugin.media_types:
        if mt not in stream_only and mt not in plugin.extensions:
            raise ObservationError("%s:%s non-stream media type %r must declare extensions"
                                   % (DELIVERY_ENTRY_POINT_GROUP, ep_name, mt))
    if not callable(plugin.sniff_bytes):
        raise ObservationError("%s:%s sniff_bytes must be callable" % (DELIVERY_ENTRY_POINT_GROUP, ep_name))


def _validate_delivery_plugin(plugin, ep_name: str) -> None:
    if not isinstance(plugin.name, str) or plugin.name != ep_name:
        raise ObservationError("%s:%s delivery name %r does not match entry point name"
                               % (DELIVERY_ENTRY_POINT_GROUP, ep_name, plugin.name))
    if not isinstance(plugin.role, str) or plugin.role not in ROLES:
        raise ObservationError("%s:%s role must be one of %s"
                               % (DELIVERY_ENTRY_POINT_GROUP, ep_name, ", ".join(ROLES)))
    if not isinstance(plugin.performer, str) or not plugin.performer.strip():
        raise ObservationError("%s:%s performer must be a non-empty string"
                               % (DELIVERY_ENTRY_POINT_GROUP, ep_name))
    if (not isinstance(plugin.modalities, (tuple, list)) or not plugin.modalities
            or len(set(plugin.modalities)) != len(plugin.modalities)
            or any(not isinstance(m, str) or m not in MODALITIES for m in plugin.modalities)):
        raise ObservationError("%s:%s modalities must be a non-empty subset of %s"
                               % (DELIVERY_ENTRY_POINT_GROUP, ep_name, ", ".join(MODALITIES)))
    if type(plugin.uses_paths) is not bool:
        raise ObservationError("%s:%s uses_paths must be a boolean" % (DELIVERY_ENTRY_POINT_GROUP, ep_name))
    if (not isinstance(plugin.allowed_origins, (tuple, list))
            or any(not isinstance(o, str) or not ID.fullmatch(o) for o in plugin.allowed_origins)):
        raise ObservationError("%s:%s allowed_origins must be a sequence of valid origin ids"
                               % (DELIVERY_ENTRY_POINT_GROUP, ep_name))
    if not plugin.uses_paths and not plugin.allowed_origins:
        raise ObservationError("%s:%s non-path delivery must declare allowed_origins"
                               % (DELIVERY_ENTRY_POINT_GROUP, ep_name))
    for hook_name in ("validate_channel", "deliver"):
        hook = getattr(plugin, hook_name, None)
        if hook is not None and not callable(hook):
            raise ObservationError("%s:%s %s must be callable"
                                   % (DELIVERY_ENTRY_POINT_GROUP, ep_name, hook_name))


def _scan_delivery_group() -> tuple[dict[str, ObservationMediaSnifferPlugin], dict[str, ObservationDeliveryPlugin]]:
    from multivac_rsi.plugin_reference import installed

    sniffers: dict[str, ObservationMediaSnifferPlugin] = {}
    deliveries: dict[str, ObservationDeliveryPlugin] = {}
    seen_names: set[str] = set()
    seen_media_types: set[str] = set()
    for entry in installed(DELIVERY_ENTRY_POINT_GROUP):
        ep_name = str(getattr(entry, "name", "")).strip()
        if not ep_name or not ID.fullmatch(ep_name):
            raise ObservationError("%s registers invalid entry point name %r"
                                   % (DELIVERY_ENTRY_POINT_GROUP, ep_name))
        if ep_name in seen_names:
            raise ObservationError("%s registers duplicate entry point %r"
                                   % (DELIVERY_ENTRY_POINT_GROUP, ep_name))
        if ep_name in _CORE_DELIVERY_NAMES:
            raise ObservationError("%s cannot shadow built-in delivery %r"
                                   % (DELIVERY_ENTRY_POINT_GROUP, ep_name))
        seen_names.add(ep_name)
        plugin = _instantiate(entry.load(), "%s:%s" % (DELIVERY_ENTRY_POINT_GROUP, ep_name))
        is_sniffer = isinstance(plugin, ObservationMediaSnifferPlugin)
        is_delivery = isinstance(plugin, ObservationDeliveryPlugin)
        if is_sniffer == is_delivery:
            raise ObservationError("%s:%s must implement ObservationMediaSnifferPlugin or ObservationDeliveryPlugin"
                                   % (DELIVERY_ENTRY_POINT_GROUP, ep_name))
        if is_sniffer:
            _validate_sniffer_plugin(plugin, ep_name, seen_media_types)
            sniffers[ep_name] = plugin
        else:
            _validate_delivery_plugin(plugin, ep_name)
            deliveries[ep_name] = plugin
    return sniffers, deliveries


def registered_media_sniffers() -> dict[str, ObservationMediaSnifferPlugin]:
    """Return validated media sniffer plugins keyed by entry-point name (fresh scan every call)."""
    sniffers, _ = _scan_delivery_group()
    return sniffers


def registered_delivery_plugins() -> dict[str, ObservationDeliveryPlugin]:
    """Return validated delivery plugins keyed by entry-point name (fresh scan every call)."""
    _, deliveries = _scan_delivery_group()
    return deliveries


def allowed_media_types(modality: str) -> tuple[str, ...]:
    """Built-in plus plugin-registered media types for ``modality``."""
    if modality not in MODALITIES:
        raise ObservationError("unknown modality: " + repr(modality))
    extra = [
        mt
        for plugin in registered_media_sniffers().values()
        if plugin.modality == modality
        for mt in plugin.media_types
    ]
    return tuple(MEDIA_TYPES_BY_MODALITY[modality]) + tuple(extra)


def extensions_for_media_type(media_type: str) -> tuple[str, ...]:
    """Built-in or plugin-declared filename extensions for ``media_type``."""
    if media_type in EXTENSIONS_BY_MEDIA_TYPE:
        return EXTENSIONS_BY_MEDIA_TYPE[media_type]
    for plugin in registered_media_sniffers().values():
        if media_type in plugin.extensions:
            return tuple(plugin.extensions[media_type])
    return ()


def stream_only_media_types() -> frozenset[str]:
    """Built-in plus plugin-registered stream-only media types."""
    extra = {
        mt
        for plugin in registered_media_sniffers().values()
        for mt in plugin.stream_only_media_types
    }
    return STREAM_ONLY_MEDIA_TYPES | frozenset(extra)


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
        if self.origin in PATH_ORIGINS or self.paths:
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
    if origin in ORIGINS:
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

    source_plugins = registered_source_plugins()
    plugin = source_plugins.get(origin)
    if plugin is None:
        valid = (*ORIGINS, *sorted(source_plugins))
        raise ObservationError(label + ".origin must be one of " + ", ".join(valid))
    if raw["modality"] not in plugin.modalities:
        raise ObservationError(label + ".modality must be one of " + ", ".join(plugin.modalities))
    visible_to = tuple(role_list(raw["visible_to"], label + ".visible_to"))
    paths_tuple: tuple = ()
    if plugin.requires_paths:
        paths = raw.get("paths")
        if not isinstance(paths, list) or not paths:
            raise ObservationError(label + ".paths must list at least one glob")
        paths_tuple = tuple(workspace_glob(item, label + ".paths") for item in paths)
    elif "paths" in raw:
        raise ObservationError(label + ": origin %s does not accept paths" % origin)
    out = Source(raw["id"], raw["modality"], origin, visible_to, paths_tuple,
                 str(raw.get("description") or "")).to_dict()
    validator = getattr(plugin, "validate_source", None)
    if callable(validator):
        extra = validator(dict(raw), label)
        if extra is not None:
            if not isinstance(extra, Mapping):
                raise ObservationError(label + ": source plugin validate_source must return a mapping")
            for key in _PROTECTED_SOURCE_KEYS:
                if key in extra and extra[key] != out.get(key):
                    raise ObservationError("%s: source plugin %r cannot override %s" % (label, origin, key))
            for key, value in extra.items():
                if key not in _PROTECTED_SOURCE_KEYS:
                    out[key] = str(value or "") if key == "description" else value
    return out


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


def _run_sniffer_plugins(modality: str, head: bytes) -> dict | None:
    for plugin in registered_media_sniffers().values():
        if plugin.modality != modality:
            continue
        result = plugin.sniff_bytes(head)
        if result is None:
            continue
        if not isinstance(result, Mapping):
            raise ObservationError("media sniffer %r must return a mapping or None" % plugin.name)
        mt = result.get("media_type")
        if not isinstance(mt, str) or mt not in plugin.media_types:
            raise ObservationError("media sniffer %r returned undeclared media_type %r" % (plugin.name, mt))
        return dict(result)
    return None


def _sniff_stream(stream) -> dict:
    head = stream.read(32)
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        kind, (width, height) = "image/png", _png(head)
    elif head.startswith(b"\xff\xd8\xff"):
        kind, (width, height) = "image/jpeg", _jpeg(stream)
    elif head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        kind, (width, height) = "image/webp", _webp(head)
    else:
        stream.seek(0)
        plugin_hit = _run_sniffer_plugins("image", stream.read(_SNIFF_READ_BYTES))
        if plugin_hit is not None:
            return plugin_hit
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
    head = bytes(data[:_SNIFF_READ_BYTES])
    plugin_hit = _run_sniffer_plugins("audio", head)
    if plugin_hit is not None:
        return plugin_hit
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return {"media_type": "audio/wav"}
    if head[:4] == b"fLaC":
        return {"media_type": "audio/flac"}
    if head[:4] == b"OggS" and b"OpusHead" not in head:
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
        return sniff_audio_bytes(stream.read(_SNIFF_READ_BYTES))


def sniff_video_bytes(data: bytes) -> dict:
    """Video media type from the stream's own magic bytes; zero decoding."""
    head = bytes(data[:_SNIFF_READ_BYTES])
    plugin_hit = _run_sniffer_plugins("video", head)
    if plugin_hit is not None:
        return plugin_hit
    if len(head) >= 12 and head[4:8] == b"ftyp" and head[8:12] != b"qt  ":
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
        return sniff_video_bytes(stream.read(_SNIFF_READ_BYTES))
