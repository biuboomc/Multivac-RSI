"""Channels: what one role actually perceives, as a task package declares it.

A task package names its channels in ``observations.json`` (manifest key
``observations``); this is the one place that reads that declaration. A channel
is some sources, a transform, a delivery and a budget (image count, bytes,
history length), for one role:

* an ``outer_agent`` channel is delivered as ``workspace_file``; it lists the
  workspace-relative globs its files are staged under (``paths``), which
  declares its source implicitly under the channel's own id;
* an ``inner_model`` channel is delivered as ``step_request`` by an
  environment adapter plugin, naming declared ``environment_step`` (or
  registered non-path source plugin) sources, or as ``session_inline`` by the
  platform's evaluated-session worker, naming declared ``instance_files``
  sources: each evaluated session receives the matching files of the one
  instance it solves, with its opening turn.

``role`` defaults to ``outer_agent`` and ``transform`` to ``identity``, so a
declaration written before either existed means what it always meant.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Mapping

from multivac_rsi import legacy_identifiers
from multivac_rsi.observation.delivery import (DELIVERY_KINDS, SESSION_INLINE, STEP_REQUEST, TOOL_RESULT,
                                               WORKSPACE_FILE)
from multivac_rsi.observation.errors import ObservationError
from multivac_rsi.observation.roles import OUTER_AGENT, ROLES
from multivac_rsi.observation.sources import (ENVIRONMENT_STEP, ID, INSTANCE_FILES, WORKSPACE_FILES, Source,
                                              allowed_media_types, load_source, registered_delivery_plugins,
                                              registered_source_plugins, stream_only_media_types, workspace_glob)
from multivac_rsi.observation.transforms import IDENTITY, declared_transform, registered_transforms

SCHEMA = "multivac_rsi.observations.v1"
#: Hard ceilings no declaration may raise. 10 MiB per image is the driver
#: bound's own inline-image ceiling (``declared_driver_bounds``), so a declared
#: image is never one the metered driver would refuse for size alone.
MAX_IMAGE_BYTES = 10 << 20
MAX_IMAGES = 4096
MAX_KEEP_LAST = 64
MAX_ITEMS = 4096
MAX_TEXT_BYTES = 10 << 20
MAX_AUDIO_BYTES = 50 << 20
MAX_VIDEO_BYTES = 200 << 20
MAX_BYTES_BY_MODALITY = {
    "text": MAX_TEXT_BYTES,
    "image": MAX_IMAGE_BYTES,
    "audio": MAX_AUDIO_BYTES,
    "video": MAX_VIDEO_BYTES,
}
#: The modalities a channel may deliver in this version.
CHANNEL_MODALITIES = ("text", "image", "audio", "video")

_CHANNEL_FIELDS = {"id", "role", "modality", "delivery", "description", "media_types", "paths", "sources",
                   "transform", "max_images", "max_bytes_per_image", "max_items", "max_bytes_per_item",
                   "max_files", "max_bytes_per_file", "max_total_bytes", "max_pixels", "history", "required"}
_HISTORY_FIELDS = {"keep_last", "max_keep_last"}


@dataclass(frozen=True)
class Channel:
    """A typed view of one normalised channel; ``declared`` is its record form."""

    id: str
    role: str
    modality: str
    delivery: str
    sources: tuple
    required: bool
    keep_last: int
    declared: Mapping = field(default=None, compare=False, repr=False)

    @classmethod
    def from_dict(cls, raw: Mapping) -> "Channel":
        return cls(raw["id"], raw.get("role", OUTER_AGENT), raw["modality"], raw.get("delivery", WORKSPACE_FILE),
                   tuple(raw.get("sources") or (raw["id"],)), bool(raw.get("required", True)),
                   int(raw["history"]["keep_last"]), raw)


def _positive_int(value, label, ceiling=None):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ObservationError(label + " must be a positive integer")
    if ceiling is not None and value > ceiling:
        raise ObservationError("%s must not exceed %d" % (label, ceiling))
    return value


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


def _delivery(raw, role, label):
    delivery = raw.get("delivery")
    if delivery == TOOL_RESULT:
        raise ObservationError(label + ": delivery tool_result is reserved, not implemented")
    kind = DELIVERY_KINDS.get(delivery)
    if kind is not None and kind.implemented:
        if kind.role != role:
            raise ObservationError("%s: delivery %s delivers to %s, not to %s" % (label, delivery, kind.role, role))
        return delivery, None
    delivery_plugins = registered_delivery_plugins()
    plugin = delivery_plugins.get(delivery)
    if plugin is not None:
        if plugin.role != role:
            raise ObservationError("%s: delivery %s delivers to %s, not to %s" % (label, delivery, plugin.role, role))
        return delivery, plugin
    valid = [name for name, item in DELIVERY_KINDS.items() if item.implemented] + sorted(delivery_plugins)
    raise ObservationError(label + ": delivery must be one of " + ", ".join(valid)
                           + " (tool_result is reserved, not implemented)")


def _infer_path_source_modality(raw_transform, modality: str, label: str) -> str:
    if raw_transform is None or raw_transform == IDENTITY:
        return modality
    if isinstance(raw_transform, str):
        plugin_name = raw_transform
        if plugin_name == "agent_script":
            declared_transform(raw_transform, label)
    elif isinstance(raw_transform, Mapping):
        if "agent_script" in raw_transform:
            declared_transform(raw_transform, label)
        plugin_name = raw_transform.get("plugin")
    else:
        return modality
    if plugin_name == IDENTITY:
        return modality
    if isinstance(plugin_name, str) and plugin_name.strip():
        available = registered_transforms()
        if plugin_name in available:
            t = available[plugin_name]
            if modality in t.input_modalities:
                return modality
            if len(t.input_modalities) == 1:
                return t.input_modalities[0]
    return modality


def _channel(raw, index, sources):
    label = "observations.channels[%d]" % index
    if not isinstance(raw, Mapping):
        raise ObservationError(label + " must be an object")
    unknown = set(raw) - _CHANNEL_FIELDS
    if unknown:
        raise ObservationError(label + " has unknown fields: " + ", ".join(sorted(unknown)))
    for name in ("id", "modality", "delivery", "media_types"):
        if name not in raw:
            raise ObservationError(label + " is missing " + name)
    if not isinstance(raw["id"], str) or not ID.fullmatch(raw["id"]):
        raise ObservationError(label + ".id must be a lower-case safe name")
    label = "observation channel " + raw["id"]
    role = raw.get("role", OUTER_AGENT)
    if role not in ROLES:
        raise ObservationError(label + ".role must be one of " + ", ".join(ROLES))
    modality = raw["modality"]
    if modality not in CHANNEL_MODALITIES:
        raise ObservationError(label + ".modality must be one of " + ", ".join(CHANNEL_MODALITIES))
    delivery, delivery_plugin = _delivery(raw, role, label)
    if delivery == SESSION_INLINE and modality != "image":
        raise ObservationError("%s: delivery %s currently supports image channels only, not %s"
                               % (label, SESSION_INLINE, modality))
    if delivery_plugin is not None and modality not in delivery_plugin.modalities:
        raise ObservationError("%s: delivery %s supports modalities %s, not %s"
                               % (label, delivery, ", ".join(delivery_plugin.modalities), modality))
    allowed_types = allowed_media_types(modality)
    types = raw["media_types"]
    if (not isinstance(types, list) or not types or len(set(types)) != len(types)
            or any(kind not in allowed_types for kind in types)):
        raise ObservationError(label + ".media_types is a non-empty subset of " + ", ".join(allowed_types))
    if delivery != STEP_REQUEST:
        stream_only = [kind for kind in types if kind in stream_only_media_types()]
        if stream_only:
            raise ObservationError("%s: stream-only media types (%s) are allowed only on %s channels"
                                   % (label, ", ".join(stream_only), STEP_REQUEST))
    channel = {"id": raw["id"], "modality": modality, "delivery": delivery,
               "description": str(raw.get("description") or ""), "media_types": list(types)}
    uses_paths = (delivery == WORKSPACE_FILE) or (delivery_plugin is not None and delivery_plugin.uses_paths)
    raw_transform = raw.get("transform")
    if uses_paths:
        if "sources" in raw:
            raise ObservationError(label + ": a %s channel names its files with paths, not sources" % delivery)
        paths = raw.get("paths")
        if not isinstance(paths, list) or not paths:
            raise ObservationError(label + ".paths must list at least one glob")
        channel["paths"] = [workspace_glob(item, label + ".paths") for item in paths]
        source_modality = _infer_path_source_modality(raw_transform, modality, label)
        implied_origin = (WORKSPACE_FILES if delivery_plugin is None
                          else (delivery_plugin.allowed_origins[0] if delivery_plugin.allowed_origins
                                else WORKSPACE_FILES))
        implied = Source(raw["id"], source_modality, implied_origin, (role,), tuple(channel["paths"]),
                         channel["description"]).to_dict()
        input_modalities = (source_modality,)
    else:
        if "paths" in raw:
            raise ObservationError(label + ": a %s channel names declared sources, not paths" % delivery)
        named = raw.get("sources")
        if not isinstance(named, list) or not named or len(set(named)) != len(named):
            raise ObservationError(label + ".sources must list at least one declared source")
        if delivery == SESSION_INLINE:
            allowed_origins = (INSTANCE_FILES,)
        elif delivery == STEP_REQUEST:
            non_path_origins = tuple(
                origin for origin, sp in sorted(registered_source_plugins().items())
                if not sp.requires_paths
            )
            allowed_origins = (ENVIRONMENT_STEP,) + non_path_origins
        else:
            allowed_origins = tuple(delivery_plugin.allowed_origins)
        is_identity_transform = (
            raw_transform is None
            or raw_transform == IDENTITY
            or (isinstance(raw_transform, Mapping) and raw_transform.get("plugin") == IDENTITY)
        )
        for name in named:
            source = sources.get(name)
            if source is None:
                raise ObservationError("%s names undeclared source %r" % (label, name))
            if source["origin"] not in allowed_origins:
                raise ObservationError("%s: a %s channel reads %s sources; %s is %s"
                                       % (label, delivery, ", ".join(allowed_origins), name, source["origin"]))
            if role not in source["visible_to"]:
                raise ObservationError("%s: source %s is not visible to %s" % (label, name, role))
            if is_identity_transform and source["modality"] != modality:
                raise ObservationError("%s: source %s has modality %s, expected %s"
                                       % (label, name, source["modality"], modality))
        channel["sources"] = list(named)
        implied = None
        input_modalities = tuple(sources[name]["modality"] for name in named)
    if modality == "image":
        for forbidden in ("max_items", "max_bytes_per_item", "max_files", "max_bytes_per_file"):
            if forbidden in raw:
                raise ObservationError("%s: image channels use max_images and max_bytes_per_image, not %s"
                                       % (label, forbidden))
        for name in ("max_images", "max_bytes_per_image"):
            if name not in raw:
                raise ObservationError(label + " is missing " + name)
        count = _positive_int(raw["max_images"], label + ".max_images", MAX_IMAGES)
        per_item = _positive_int(raw["max_bytes_per_image"], label + ".max_bytes_per_image", MAX_IMAGE_BYTES)
        channel.update({"max_images": count, "max_bytes_per_image": per_item})
    else:
        for forbidden in ("max_images", "max_bytes_per_image", "max_pixels"):
            if forbidden in raw:
                raise ObservationError("%s (%s): %s is only valid on image channels"
                                       % (label, modality, forbidden))
        if modality != "text":
            for forbidden in ("max_files", "max_bytes_per_file"):
                if forbidden in raw:
                    raise ObservationError("%s (%s): use max_items and max_bytes_per_item, not %s"
                                           % (label, modality, forbidden))
        else:
            if "max_items" in raw and "max_files" in raw:
                raise ObservationError(label + ": specify max_items or max_files, not both")
            if "max_bytes_per_item" in raw and "max_bytes_per_file" in raw:
                raise ObservationError(label + ": specify max_bytes_per_item or max_bytes_per_file, not both")
        count_key = "max_items" if "max_items" in raw else ("max_files" if modality == "text" and "max_files" in raw else None)
        if count_key is None:
            raise ObservationError(label + " is missing max_items")
        per_key = ("max_bytes_per_item" if "max_bytes_per_item" in raw
                   else ("max_bytes_per_file" if modality == "text" and "max_bytes_per_file" in raw else None))
        if per_key is None:
            raise ObservationError(label + " is missing max_bytes_per_item")
        count = _positive_int(raw[count_key], label + "." + count_key, MAX_ITEMS)
        per_item = _positive_int(raw[per_key], label + "." + per_key, MAX_BYTES_BY_MODALITY[modality])
        channel.update({"max_items": count, "max_bytes_per_item": per_item})
    channel.update({
        "history": _history(raw.get("history"), label + ".history"),
        "required": raw.get("required", True),
    })
    if type(channel["required"]) is not bool:
        raise ObservationError(label + ".required must be a boolean")
    if delivery == SESSION_INLINE and channel["history"]["keep_last"]:
        raise ObservationError(label + ": a session_inline channel is static (one instance's files); "
                               "it has no history")
    total = raw.get("max_total_bytes", count * per_item)
    channel["max_total_bytes"] = _positive_int(total, label + ".max_total_bytes")
    if modality == "image" and "max_pixels" in raw:
        channel["max_pixels"] = _positive_int(raw["max_pixels"], label + ".max_pixels")
    channel["role"] = role
    channel["transform"] = declared_transform(
        raw_transform, label, input_modalities=input_modalities, output_modality=modality,
    )
    if delivery_plugin is not None:
        validator = getattr(delivery_plugin, "validate_channel", None)
        if callable(validator):
            validator(dict(channel), label)
    return channel, implied


def load_declaration(raw) -> dict:
    """Validate an ``observations.json`` document; returns its normalised form.

    The result carries ``channels`` (as before) and ``sources``: the declared
    ones and one implied per ``workspace_file`` channel.
    """
    if not isinstance(raw, Mapping) or set(raw) - {"schema_version", "channels", "sources", "NOTE"}:
        raise ObservationError("observations must be {schema_version, sources?, channels}")
    if legacy_identifiers.current(raw.get("schema_version")) != SCHEMA:
        raise ObservationError("observations.schema_version must be " + SCHEMA)
    declared_sources = raw.get("sources", [])
    if not isinstance(declared_sources, list):
        raise ObservationError("observations.sources must be a list")
    sources = {}
    for index, item in enumerate(declared_sources):
        source = load_source(item, index)
        if source["id"] in sources:
            raise ObservationError("observation source ids must be unique")
        sources[source["id"]] = source
    channels = raw.get("channels")
    if not isinstance(channels, list) or not channels:
        raise ObservationError("observations.channels must list at least one channel")
    declared_ids = set(sources)
    loaded, implied_sources = [], []
    for index, item in enumerate(channels):
        channel, implied = _channel(item, index, sources)
        loaded.append(channel)
        if implied is not None:
            implied_sources.append(implied)
    ids = [item["id"] for item in loaded]
    if len(set(ids)) != len(ids):
        raise ObservationError("observation channel ids must be unique")
    for implied in implied_sources:
        if implied["id"] in declared_ids:
            raise ObservationError("observation channel %s has the id of a declared source" % implied["id"])
        sources[implied["id"]] = implied
    return {"schema_version": SCHEMA, "channels": loaded, "sources": list(sources.values())}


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


def choose_keep_last(channel, keep, label) -> dict:
    """``channel`` with a run's history choice, inside the package's ceiling."""
    ceiling = channel["history"]["max_keep_last"]
    if isinstance(keep, bool) or not isinstance(keep, int) or not 1 <= keep <= ceiling:
        raise ObservationError("%s must be 1..%d (the package ceiling)" % (label, ceiling))
    return dict(channel, history=dict(channel["history"], keep_last=keep))


def apply_run_overrides(declaration, overrides) -> dict:
    """A run's ``agent.observations.history`` choices, inside each channel's declared ceiling.

    The task-setup spelling of what ``observation.roles.outer_agent.channels``
    says in a run configuration; :func:`multivac_rsi.observation.plan.resolve_plan`
    reads both and refuses a channel set in each.
    """
    history = dict((overrides or {}).get("history") or {})
    channels = {item["id"]: item for item in declaration["channels"]}
    unknown = set(history) - set(channels)
    if unknown:
        raise ObservationError("agent.observations.history names undeclared channels: "
                               + ", ".join(sorted(unknown)))
    result = {"schema_version": declaration["schema_version"], "channels": []}
    if "sources" in declaration:
        result["sources"] = declaration["sources"]
    for channel in declaration["channels"]:
        channel = dict(channel, history=dict(channel["history"]))
        if channel["id"] in history:
            channel = choose_keep_last(channel, history[channel["id"]],
                                       "agent.observations.history." + channel["id"])
        result["channels"].append(channel)
    return result
