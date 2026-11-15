"""Delivery: how a channel's content reaches its role.

``workspace_file`` (``outer_agent``)
    the images are files in the Agent's staged workspace and the harness opens
    them with its own image-reading tool. :func:`index_observations` checks
    every file a channel's globs match and writes the Agent's index of them;
    :class:`ObservationHistory` keeps a stepped channel's window of frames.
``step_request`` (``inner_model``)
    each step's observation is put into the model-under-test's request by the
    benchmark's adapter plugin. The platform validates and records the channel
    (and its digest on evaluation receipts); the plugin does the delivering.
``tool_result``
    an image returned inside a platform tool's result. Reserved: it needs every
    engine adapter and the driver bound to carry image content.
"""
from __future__ import annotations

import fnmatch
import json
import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from rsiplat.observation.errors import ObservationError
from rsiplat.observation.roles import INNER_MODEL, OUTER_AGENT
from rsiplat.observation.sealing import refuse_sealed, sha256_file
from rsiplat.observation.sources import EXTENSIONS, sniff_image, workspace_glob

WORKSPACE_FILE = "workspace_file"
STEP_REQUEST = "step_request"
TOOL_RESULT = "tool_result"

INDEX_SCHEMA = "rsiplat.observation_index.v1"
#: Where the Agent's index lives inside its staged workspace.
INDEX_PATH = ".rsi/observations.json"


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


def index_observations(stage, declaration, *, sealed=frozenset(), hidden=()) -> dict:
    """Check every declared image in ``stage`` and write the Agent's index.

    ``declaration`` holds the channels delivered to the Agent; ``hidden`` is
    ``(source id, globs)`` for each declared workspace source outside the
    Agent's visible set, and a staged file matching one is refused.

    Raises :class:`ObservationError` when a channel's files break its limits, a
    required channel is empty, a matched path is a link or not an image of a
    declared type, a staged file belongs to a source the Agent may not see, or
    any staged file has the bytes of sealed material.
    """
    stage = Path(stage).resolve(strict=True)
    entries, claimed = [], {}
    files = list(_walk(stage))
    refuse_sealed(files, sealed)
    for source, patterns in hidden:
        for _path, rel in files:
            if _matches(rel, patterns):
                raise ObservationError("the Agent stage holds %s, which belongs to source %s outside "
                                       "the outer_agent visible set" % (rel, source))
    for channel in declaration["channels"]:
        if channel.get("delivery", WORKSPACE_FILE) != WORKSPACE_FILE:
            continue
        matched = [(path, rel) for path, rel in files if _matches(rel, channel["paths"])]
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
            if PurePosixPath(rel).suffix.lower() not in EXTENSIONS[facts["media_type"]]:
                raise ObservationError("%s: %s's extension disagrees with its %s signature"
                                       % (label, rel, facts["media_type"]))
            if "max_pixels" in channel and facts["width"] * facts["height"] > channel["max_pixels"]:
                raise ObservationError("%s: %s is %dx%d, over max_pixels %d"
                                       % (label, rel, facts["width"], facts["height"], channel["max_pixels"]))
            total += size
            entries.append({"channel": channel["id"], "path": rel, "bytes": size, "sha256": sha256_file(path),
                            **facts})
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
                     for c in declaration["channels"] if c.get("delivery", WORKSPACE_FILE) == WORKSPACE_FILE],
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
