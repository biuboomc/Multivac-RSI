"""Transforms: the program that turns a channel's sources into what the role receives.

A package-declared channel runs one transform, ``identity``: it delivers its
sources' items as they are, which is what every channel did before transforms
had a name. The interface and the registry are here so that a channel can
*say* which transform it uses.

A registered transform is a class or object reached through the entry-point
group :data:`ENTRY_POINT_GROUP` (or :data:`BUILTIN`), the same way harness
engines and task setups are. An Agent-authored transform (``agent_script``) is
not declared in a package: the Agent defines it at run time, through a
``define_channel`` patch (:mod:`multivac_rsi.observation.derived`). It runs as a
script lease (``multivac_rsi.script_lease``) under that lease's rules -- CPU only,
no network, nothing put but the declared sources, which must be in the caller's
visible set -- and its output is indexed with sealing like any staged file,
carrying :data:`PROVENANCE_FIELDS`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Protocol, Sequence, runtime_checkable

from multivac_rsi.observation.errors import ObservationError

ENTRY_POINT_GROUP = "multivac_rsi.observation_transforms"
IDENTITY = "identity"
#: The transform of a channel the Agent defined (:mod:`multivac_rsi.observation.derived`).
AGENT_SCRIPT = "agent_script"
#: What a transform output will carry so its channel can be audited: the
#: transform definition's digest and the digest of every input item it read.
PROVENANCE_FIELDS = ("transform", "definition_sha256", "input_sha256")


@dataclass(frozen=True)
class ObservationItem:
    """One item a source or transform produces: bytes or a file, with its facts."""

    source: str
    modality: str
    path: str = ""
    sha256: str = ""
    facts: Mapping = None


@runtime_checkable
class Transform(Protocol):
    """Sources' items in, one channel's items out.

    ``name`` and ``version`` identify it on the record; ``input_modalities``
    and ``output_modality`` are checked against the channel's sources and the
    channel before anything runs.
    """

    name: str
    version: str
    input_modalities: tuple
    output_modality: str

    def apply(self, items: Sequence[ObservationItem], *, options: Mapping) -> list:
        ...


class IdentityTransform:
    """The channel delivers its sources' items unchanged."""

    name = IDENTITY
    version = "1"
    input_modalities = ("text", "image", "audio", "video")
    output_modality = ""  # whatever came in

    def apply(self, items, *, options):
        if options:
            raise ObservationError("the identity transform takes no options")
        return list(items)


BUILTIN = {IDENTITY: IdentityTransform}


def registered_transforms() -> dict:
    """Built-in transforms plus the entry-point group's; the group may only add."""
    from multivac_rsi.plugin_reference import installed
    found = dict(BUILTIN)
    for entry in installed(ENTRY_POINT_GROUP):
        name = str(entry.name).strip()
        if name in found:
            raise ObservationError(ENTRY_POINT_GROUP + " registers " + name + " twice or over a built-in")
        found[name] = entry
    return found


def declared_transform(raw, label) -> dict:
    """A channel's ``transform``, normalised to ``{"plugin": name, "options": {...}}``.

    Absent is ``identity``. In this version every other transform is refused at
    declaration time: nothing would run it, and a channel whose declared
    transform silently does not run is a channel that lies.
    """
    if raw is None or raw == IDENTITY:
        return {"plugin": IDENTITY, "options": {}}
    if not isinstance(raw, Mapping):
        raise ObservationError(label + ".transform is a transform name or {plugin, options}")
    if "agent_script" in raw:
        raise ObservationError(label + ": an Agent-authored transform (agent_script) is not declared in a "
                               "package; the Agent defines it at run time with a define_channel patch "
                               "(multivac_rsi.observation.derived)")
    unknown = set(raw) - {"plugin", "options"}
    if unknown:
        raise ObservationError(label + ".transform has unknown fields: " + ", ".join(sorted(unknown)))
    plugin = raw.get("plugin")
    options = raw.get("options", {})
    if not isinstance(options, Mapping):
        raise ObservationError(label + ".transform.options must be an object")
    if plugin != IDENTITY:
        raise ObservationError("%s: transform %r is not run by this version; only %s is"
                               % (label, plugin, IDENTITY))
    if options:
        raise ObservationError(label + ": the identity transform takes no options")
    return {"plugin": IDENTITY, "options": {}}
