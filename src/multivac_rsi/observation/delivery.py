"""Delivery: how a channel's content reaches its role.

``workspace_file`` (``outer_agent``)
    the observations are files in the Agent's staged workspace and the harness
    opens them with its own reading tools. :func:`index_observations` checks
    every file a channel's globs match (running any declared transform plugin
    and enforcing sealing and budgets) and writes the Agent's index;
    :class:`ObservationHistory` keeps a stepped channel's window of frames.
``step_request`` (``inner_model``)
    each step's observation is put into the model-under-test's request by the
    adapter plugin. The platform validates and records the channel (and its
    digest on evaluation receipts); the plugin does the delivering.
``session_inline`` (``inner_model``)
    an evaluated session -- a model under test solving one task instance under
    a candidate harness -- receives that instance's matching files with its
    opening turn: the platform's evaluated-session worker places them in the
    session's own working directory and names them in the opening prompt, and
    the session's engine shows them to its model with the engine's own image
    tool, which sends each as an inline image part. :func:`session_files`
    checks one instance's files against the channel's budget on the Host before
    anything leaves it; the launch preflight checks the session's engine and
    model (``capabilities.evaluated_session_binding``).
``tool_result``
    returned inside a platform tool's result. Reserved: it needs every engine
    adapter and the driver bound to carry multimodal content.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Mapping

from multivac_rsi.observation.errors import ObservationError
from multivac_rsi.observation.roles import INNER_MODEL, OUTER_AGENT
from multivac_rsi.observation.sealing import refuse_sealed, sha256_file
from multivac_rsi.observation.sources import (
    DELIVERY_ENTRY_POINT_GROUP,
    EXTENSIONS,
    ObservationDeliveryPlugin,
    ObservationMediaSnifferPlugin,
    allowed_media_types,
    extensions_for_media_type,
    registered_delivery_plugins,
    registered_media_sniffers,
    sniff_audio,
    sniff_image,
    sniff_video,
    stream_only_media_types,
    workspace_glob,
)
from multivac_rsi.observation.transforms import (
    AGENT_SCRIPT,
    IDENTITY,
    PROVENANCE_FIELDS,
    ObservationItem,
    load_transform,
)

WORKSPACE_FILE = "workspace_file"
STEP_REQUEST = "step_request"
SESSION_INLINE = "session_inline"
TOOL_RESULT = "tool_result"

INDEX_SCHEMA = "multivac_rsi.observation_index.v1"
#: A text channel's files (a derived channel may be text): their names and type.
TEXT_MEDIA_TYPE = "text/plain"
TEXT_EXTENSIONS = (".txt", ".md", ".csv", ".tsv", ".json")
#: Where the Agent's index lives inside its staged workspace.
INDEX_PATH = ".rsi/observations.json"
_SAFE_OUTPUT_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


@dataclass(frozen=True)
class Delivery:
    """One way content reaches a role, and who performs it."""

    name: str
    role: str
    performer: str  # "platform" or "adapter_plugin"
    implemented: bool = True


DELIVERY_KINDS = {
    WORKSPACE_FILE: Delivery(WORKSPACE_FILE, OUTER_AGENT, "platform"),
    STEP_REQUEST: Delivery(STEP_REQUEST, INNER_MODEL, "adapter_plugin"),
    SESSION_INLINE: Delivery(SESSION_INLINE, INNER_MODEL, "platform"),
    TOOL_RESULT: Delivery(TOOL_RESULT, OUTER_AGENT, "platform", implemented=False),
}
#: The deliveries a declaration may name.
DELIVERIES = tuple(name for name, kind in DELIVERY_KINDS.items() if kind.implemented)


def _walk(root):
    for directory, names, files in os.walk(root):
        names.sort()
        for name in sorted(files) + [n for n in names if (Path(directory) / n).is_symlink()]:
            path = Path(directory) / name
            yield path, path.relative_to(root).as_posix()


def _matches(rel, patterns):
    return not rel.startswith(".rsi/") and any(fnmatch.fnmatchcase(rel, pattern) for pattern in patterns)


def refuse_sealed_stage(stage, sealed) -> int:
    """Refuse a staged tree that holds sealed bytes, with no channel involved.

    :func:`index_observations` does this as its first step, but a role that
    receives no channel never reaches it. The sealed check is not the index's:
    a run that declares sealed material has it checked whether or not its
    Agent was given anything to observe. Returns how many digests were checked
    against, so a caller can record that the check ran.
    """
    stage = Path(stage).resolve(strict=True)
    refuse_sealed(_walk(stage), sealed)
    return len(sealed)


def _claim_inputs(matched, claimed, label, channel_id) -> None:
    for path, rel in matched:
        if path.is_symlink() or not path.is_file():
            raise ObservationError(label + ": observation is not a regular file: " + rel)
        if rel in claimed:
            raise ObservationError("%s: %s already belongs to channel %s" % (label, rel, claimed[rel]))
        claimed[rel] = channel_id


def _materialize_plugin_outputs(stage: Path, channel_id: str, modality: str, outputs, *,
                                sealed, claimed: Mapping[str, str], label: str) -> list[tuple[Path, str]]:
    if not isinstance(outputs, (list, tuple)):
        raise ObservationError("%s: plugin output must be a sequence of items" % label)
    obs_root = stage / "observations"
    if obs_root.is_symlink():
        raise ObservationError("%s: observations output root must not be a symlink" % label)
    out_dir = obs_root / channel_id
    if out_dir.is_symlink():
        raise ObservationError("%s: channel output directory must not be a symlink" % label)
    seen_names: set[str] = set()
    prepared: list[tuple[str, str, bytes]] = []
    for item in outputs:
        if not isinstance(item, Mapping):
            raise ObservationError("%s: plugin output item must be a mapping" % label)
        name = item.get("name")
        if (not isinstance(name, str) or not _SAFE_OUTPUT_NAME.fullmatch(name)
                or ".." in name or "/" in name or "\\" in name):
            raise ObservationError("%s: unsafe plugin output filename %r" % (label, name))
        if name in seen_names:
            raise ObservationError("%s: duplicate plugin output filename %r" % (label, name))
        seen_names.add(name)
        out_rel = "observations/%s/%s" % (channel_id, name)
        if out_rel in claimed:
            raise ObservationError("%s: %s already belongs to channel %s" % (label, out_rel, claimed[out_rel]))
        if modality == "text":
            if "text" in item and isinstance(item["text"], str):
                payload = item["text"].encode("utf-8")
            elif "bytes" in item and isinstance(item["bytes"], (bytes, bytearray)):
                payload = bytes(item["bytes"])
            else:
                raise ObservationError("%s: text output %r must provide text or bytes" % (label, name))
        else:
            raw_bytes = item.get("bytes")
            if not isinstance(raw_bytes, (bytes, bytearray)) or not raw_bytes:
                raise ObservationError("%s: output %r must provide non-empty bytes" % (label, name))
            payload = bytes(raw_bytes)
        if sealed and hashlib.sha256(payload).hexdigest() in sealed:
            raise ObservationError("the Agent stage holds sealed material: " + out_rel)
        prepared.append((name, out_rel, payload))
    if not prepared:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_dir = out_dir.resolve()
    materialized: list[tuple[Path, str]] = []
    for name, out_rel, payload in prepared:
        out_path = out_dir / name
        if out_path.is_symlink():
            raise ObservationError("%s: output path must not be a symlink: %s" % (label, name))
        if out_path.resolve().parent != resolved_dir:
            raise ObservationError("%s: output path escapes channel directory: %s" % (label, name))
        out_path.write_bytes(payload)
        materialized.append((out_path, out_rel))
    # Defense-in-depth: re-verify sealing on disk after writing plugin outputs.
    refuse_sealed(materialized, sealed)
    return materialized


def _image_entries(channel, matched, claimed, label) -> list:
    if len(matched) > channel["max_images"]:
        raise ObservationError("%s holds %d images, more than its max_images %d"
                               % (label, len(matched), channel["max_images"]))
    out, total = [], 0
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
        allowed_exts = extensions_for_media_type(facts["media_type"]) or EXTENSIONS.get(facts["media_type"], ())
        if PurePosixPath(rel).suffix.lower() not in allowed_exts:
            raise ObservationError("%s: %s's extension disagrees with its %s signature"
                                   % (label, rel, facts["media_type"]))
        if "max_pixels" in channel:
            if "width" not in facts or "height" not in facts:
                raise ObservationError("%s: %s did not report image dimensions required for max_pixels" % (label, rel))
            if facts["width"] * facts["height"] > channel["max_pixels"]:
                raise ObservationError("%s: %s is %dx%d, over max_pixels %d"
                                       % (label, rel, facts["width"], facts["height"], channel["max_pixels"]))
        total += size
        out.append({"channel": channel["id"], "path": rel, "bytes": size, "sha256": sha256_file(path), **facts})
    if total > channel["max_total_bytes"]:
        raise ObservationError("%s holds %d bytes, over max_total_bytes %d"
                               % (label, total, channel["max_total_bytes"]))
    return out


def index_observations(stage, declaration, *, sealed=frozenset(), hidden=()) -> dict:
    """Check every declared observation in ``stage`` and write the Agent's index.

    ``declaration`` holds the channels delivered to the Agent; ``hidden`` is
    ``(source id, globs)`` for each declared workspace source outside the
    Agent's visible set, and a staged file matching one is refused.

    Raises :class:`ObservationError` when a channel's files break its limits, a
    required channel is empty, a matched path is a link or fails media/UTF-8
    verification, a staged file belongs to a source the Agent may not see, or
    any staged or plugin-produced file has the bytes of sealed material.
    """
    stage = Path(stage).resolve(strict=True)
    entries, texts, audios, videos, claimed = [], [], [], [], {}
    channel_provenance: dict[str, dict] = {}
    files = list(_walk(stage))
    refuse_sealed(files, sealed)
    for source, patterns in hidden:
        for _path, rel in files:
            if _matches(rel, patterns):
                raise ObservationError("the Agent stage holds %s, which belongs to source %s outside "
                                       "the outer_agent visible set" % (rel, source))
    has_custom_delivery = any(
        channel.get("delivery", WORKSPACE_FILE) not in DELIVERY_KINDS
        for channel in declaration["channels"]
    )
    delivery_plugins = registered_delivery_plugins() if has_custom_delivery else {}
    for channel in declaration["channels"]:
        d = channel.get("delivery", WORKSPACE_FILE)
        if d not in DELIVERY_KINDS and d not in delivery_plugins:
            raise ObservationError("observation channel %s: delivery plugin %r is not registered" % (channel["id"], d))

    def _is_outer_workspace(channel) -> bool:
        d = channel.get("delivery", WORKSPACE_FILE)
        if d == WORKSPACE_FILE:
            return True
        dp = delivery_plugins.get(d)
        return dp is not None and dp.role == OUTER_AGENT and dp.uses_paths

    for channel in declaration["channels"]:
        if not _is_outer_workspace(channel):
            continue
        delivery = channel.get("delivery", WORKSPACE_FILE)
        delivery_plugin = delivery_plugins.get(delivery)
        matched = [(path, rel) for path, rel in files if _matches(rel, channel["paths"])]
        label = "observation channel " + channel["id"]
        if not matched and channel["required"]:
            raise ObservationError(label + " is required and no staged file matches its paths")
        provenance = None
        claimed_inputs = False
        if delivery_plugin is not None and callable(getattr(delivery_plugin, "deliver", None)):
            _claim_inputs(matched, claimed, label, channel["id"])
            claimed_inputs = True
            outputs = delivery_plugin.deliver(stage, dict(channel), list(matched))
            matched = _materialize_plugin_outputs(
                stage, channel["id"], channel.get("modality", "image"), outputs,
                sealed=sealed, claimed=claimed, label=label,
            )
            if not matched and channel["required"]:
                raise ObservationError(label + " is required and delivery plugin produced no files")
        transform_spec = channel.get("transform") or {"plugin": IDENTITY, "options": {}}
        plugin_name = transform_spec.get("plugin", IDENTITY)
        if plugin_name not in (IDENTITY, AGENT_SCRIPT):
            if not claimed_inputs:
                _claim_inputs(matched, claimed, label, channel["id"])
            transform = load_transform(plugin_name)
            modality_default = channel.get("modality", "image")
            input_modality = (
                transform.input_modalities[0] if len(transform.input_modalities) == 1
                else modality_default
            )
            items = [
                ObservationItem(
                    source=channel["id"],
                    modality=input_modality,
                    path=str(path),
                    sha256=sha256_file(path),
                    facts={"rel": rel, "bytes": path.stat().st_size},
                )
                for path, rel in matched
            ]
            outputs = transform.apply(items, options=dict(transform_spec.get("options") or {}))
            matched = _materialize_plugin_outputs(
                stage, channel["id"], modality_default, outputs,
                sealed=sealed, claimed=claimed, label=label,
            )
            if not matched and channel["required"]:
                raise ObservationError(label + " is required and transform produced no output")
            def_bytes = json.dumps(
                transform_spec, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
            ).encode("utf-8")
            provenance = {
                PROVENANCE_FIELDS[0]: plugin_name,
                PROVENANCE_FIELDS[1]: "sha256:" + hashlib.sha256(def_bytes).hexdigest(),
                PROVENANCE_FIELDS[2]: sorted(item.sha256 for item in items),
            }
            channel_provenance[channel["id"]] = provenance
        modality = channel.get("modality", "image")
        if modality == "text":
            channel_entries = _text_entries(channel, matched, claimed, label)
            target_list = texts
        elif modality in ("audio", "video"):
            channel_entries = _media_entries(channel, matched, claimed, label, modality)
            target_list = audios if modality == "audio" else videos
        else:
            channel_entries = _image_entries(channel, matched, claimed, label)
            target_list = entries
        if provenance is not None:
            for entry in channel_entries:
                entry["provenance"] = dict(provenance)
        target_list.extend(channel_entries)
    all_entries = entries + texts + audios + videos
    outer_channels = [c for c in declaration["channels"] if _is_outer_workspace(c)]
    index = {
        "schema_version": INDEX_SCHEMA,
        "how_to_read": "Each path is an image file in this workspace, relative to its root. Open it with "
                       "your harness's own image-reading tool; reading it as text shows only bytes.",
        "channels": [_summary(c, all_entries, provenance=channel_provenance.get(c["id"])) for c in outer_channels],
        "images": entries,
    }
    if any(c.get("modality", "image") == "text" for c in declaration["channels"]):
        # Only an index with a text channel says so, so an image-only index is
        # byte for byte what it was before text channels existed.
        index["how_to_read"] += " Each path under texts is a UTF-8 text file; read it as text."
        index["texts"] = texts
    if any(_is_outer_workspace(c) and c.get("modality", "image") == "audio" for c in declaration["channels"]):
        index["how_to_read"] += " Each path under audio is an audio file; inspect it with audio tools or scripts."
        index["audio"] = audios
    if any(_is_outer_workspace(c) and c.get("modality", "image") == "video" for c in declaration["channels"]):
        index["how_to_read"] += " Each path under video is a video file; inspect it with video tools or scripts."
        index["video"] = videos
    target = stage / INDEX_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    return index


def session_files(instance_dir, channels, sources) -> list:
    """One instance's files for its evaluated session, checked against each channel's budget.

    ``channels`` are the ``inner_model`` channels delivered ``session_inline``;
    ``sources`` maps source id to its declaration, whose ``paths`` are globs
    relative to the instance directory. Returns ``[{channel, path, bytes,
    sha256, media_type, width, height}]`` in channel then path order. Raises
    :class:`ObservationError` on a link, a file that is not an image of a
    declared type, a budget overrun, or a required channel with no file.
    """
    root = Path(instance_dir).resolve(strict=True)
    files = list(_walk(root))
    out, claimed = [], {}
    for channel in channels:
        if channel.get("delivery") != SESSION_INLINE:
            continue
        patterns = [glob for name in channel["sources"] for glob in sources[name]["paths"]]
        matched = [(path, rel) for path, rel in files if _matches(rel, patterns)]
        label = "observation channel %s (instance %s)" % (channel["id"], root.name)
        if not matched and channel["required"]:
            raise ObservationError(label + " is required and no instance file matches its sources")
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
            allowed_exts = extensions_for_media_type(facts["media_type"]) or EXTENSIONS.get(facts["media_type"], ())
            if PurePosixPath(rel).suffix.lower() not in allowed_exts:
                raise ObservationError("%s: %s's extension disagrees with its %s signature"
                                       % (label, rel, facts["media_type"]))
            if "max_pixels" in channel:
                if "width" not in facts or "height" not in facts:
                    raise ObservationError("%s: %s did not report image dimensions required for max_pixels" % (label, rel))
                if facts["width"] * facts["height"] > channel["max_pixels"]:
                    raise ObservationError("%s: %s is %dx%d, over max_pixels %d"
                                           % (label, rel, facts["width"], facts["height"], channel["max_pixels"]))
            total += size
            out.append({"channel": channel["id"], "path": rel, "bytes": size, "sha256": sha256_file(path), **facts})
        if total > channel["max_total_bytes"]:
            raise ObservationError("%s holds %d bytes, over max_total_bytes %d"
                                   % (label, total, channel["max_total_bytes"]))
    return out


def _summary(channel, entries, *, provenance=None) -> dict:
    out = {"id": channel["id"], "description": channel["description"], "delivery": channel["delivery"],
           "keep_last": channel["history"]["keep_last"],
           "count": sum(1 for e in entries if e["channel"] == channel["id"])}
    if channel.get("modality", "image") != "image":
        out["modality"] = channel["modality"]
    prov = provenance if provenance is not None else channel.get("provenance")
    if prov is not None:
        out["provenance"] = dict(prov)
    return out


def _text_entries(channel, matched, claimed, label) -> list:
    """The checked entries of a text channel: regular UTF-8 files inside its budget."""
    count_key = "max_items" if "max_items" in channel else "max_files"
    per_key = "max_bytes_per_item" if "max_bytes_per_item" in channel else "max_bytes_per_file"
    max_count = channel[count_key]
    max_per = channel[per_key]
    if len(matched) > max_count:
        raise ObservationError("%s holds %d files, more than its %s %d"
                               % (label, len(matched), count_key, max_count))
    is_derived = (channel.get("transform") or {}).get("plugin") == "agent_script"
    ext_to_type = {}
    if channel.get("media_types") and not is_derived:
        for mt in channel["media_types"]:
            for ext in extensions_for_media_type(mt):
                ext_to_type.setdefault(ext, mt)
    out, total = [], 0
    for path, rel in matched:
        if path.is_symlink() or not path.is_file():
            raise ObservationError(label + ": observation is not a regular file: " + rel)
        if rel in claimed:
            raise ObservationError("%s: %s already belongs to channel %s" % (label, rel, claimed[rel]))
        claimed[rel] = channel["id"]
        size = path.stat().st_size
        if size > max_per:
            raise ObservationError("%s: %s is %d bytes, over %s %d"
                                   % (label, rel, size, per_key, max_per))
        suffix = PurePosixPath(rel).suffix.lower()
        if ext_to_type:
            if suffix not in ext_to_type:
                raise ObservationError("%s: %s is not named as declared text (%s)"
                                       % (label, rel, ", ".join(sorted(ext_to_type))))
            media_type = ext_to_type[suffix]
        else:
            if suffix not in TEXT_EXTENSIONS:
                raise ObservationError("%s: %s is not named as text (%s)" % (label, rel, ", ".join(TEXT_EXTENSIONS)))
            media_type = TEXT_MEDIA_TYPE
        try:
            path.read_bytes().decode("utf-8")
        except UnicodeDecodeError:
            raise ObservationError("%s: %s is not UTF-8 text" % (label, rel)) from None
        total += size
        out.append({"channel": channel["id"], "path": rel, "bytes": size, "sha256": sha256_file(path),
                    "media_type": media_type})
    if total > channel["max_total_bytes"]:
        raise ObservationError("%s holds %d bytes, over max_total_bytes %d"
                               % (label, total, channel["max_total_bytes"]))
    return out


def _media_entries(channel, matched, claimed, label, modality) -> list:
    """The checked entries of an audio or video channel: header-sniffed regular files inside its budget."""
    if len(matched) > channel["max_items"]:
        raise ObservationError("%s holds %d items, more than its max_items %d"
                               % (label, len(matched), channel["max_items"]))
    sniffer = sniff_audio if modality == "audio" else sniff_video
    out, total = [], 0
    for path, rel in matched:
        if path.is_symlink() or not path.is_file():
            raise ObservationError(label + ": observation is not a regular file: " + rel)
        if rel in claimed:
            raise ObservationError("%s: %s already belongs to channel %s" % (label, rel, claimed[rel]))
        claimed[rel] = channel["id"]
        size = path.stat().st_size
        if size > channel["max_bytes_per_item"]:
            raise ObservationError("%s: %s is %d bytes, over max_bytes_per_item %d"
                                   % (label, rel, size, channel["max_bytes_per_item"]))
        facts = sniffer(path)
        if facts["media_type"] not in channel["media_types"]:
            raise ObservationError("%s: %s is %s, not a declared media type" % (label, rel, facts["media_type"]))
        if PurePosixPath(rel).suffix.lower() not in extensions_for_media_type(facts["media_type"]):
            raise ObservationError("%s: %s's extension disagrees with its %s signature"
                                   % (label, rel, facts["media_type"]))
        total += size
        out.append({"channel": channel["id"], "path": rel, "bytes": size, "sha256": sha256_file(path), **facts})
    if total > channel["max_total_bytes"]:
        raise ObservationError("%s holds %d bytes, over max_total_bytes %d"
                               % (label, total, channel["max_total_bytes"]))
    return out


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
        self.directory = self.workspace / workspace_glob(root, "history root") / channel["id"]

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
            target = self.directory / ("%08d%s" % (step, EXTENSIONS[facts["media_type"]][0]))
            if any(frame.stem == target.stem for frame in self.frames()):
                raise ObservationError("step %d already has a frame" % step)
            os.replace(temporary, target)
        finally:
            if temporary.exists():
                temporary.unlink()
        for old in self.frames()[:-self.channel["history"]["keep_last"]]:
            old.unlink()
        return target
