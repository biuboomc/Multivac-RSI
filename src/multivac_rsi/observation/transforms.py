"""Transforms: the program that turns a channel's sources into what the role receives.

A package-declared channel defaults to ``identity`` (delivering its sources'
items unchanged) or names a registered transform plugin from the entry-point
group :data:`ENTRY_POINT_GROUP`. An unregistered transform is refused at
declaration time: a channel whose declared transform silently does not run is
a channel that lies.

An Agent-authored transform (``agent_script``) is not declared in a package:
the Agent defines it at run time, through a ``define_channel`` patch
(:mod:`multivac_rsi.observation.derived`). It runs as a script lease
(``multivac_rsi.script_lease``) under that lease's rules -- CPU only, no
network, nothing put but the declared sources, which must be in the caller's
visible set -- and its output is indexed with sealing like any staged file,
carrying :data:`PROVENANCE_FIELDS`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Mapping, Protocol, Sequence, runtime_checkable

from multivac_rsi.observation.errors import ObservationError
from multivac_rsi.observation.sources import ID, MODALITIES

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
    channel before anything runs. Plugins may also define an optional
    ``validate_options(self, options: Mapping, label: str) -> Mapping`` hook.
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


def _instantiate_transform(loaded, label: str, expected_name: str) -> Transform:
    if isinstance(loaded, type):
        try:
            obj = loaded()
        except Exception as error:
            raise ObservationError("%s failed to instantiate: %s" % (label, error)) from error
    else:
        obj = loaded
    if not isinstance(obj, Transform):
        raise ObservationError("%s does not conform to Transform" % label)
    if not isinstance(obj.name, str) or obj.name != expected_name:
        raise ObservationError("%s name %r does not match entry point name" % (label, obj.name))
    if not isinstance(obj.version, (str, int)) or not str(obj.version).strip():
        raise ObservationError("%s must declare a non-empty version" % label)
    if (not isinstance(obj.input_modalities, (tuple, list)) or not obj.input_modalities
            or len(set(obj.input_modalities)) != len(obj.input_modalities)
            or any(not isinstance(m, str) or m not in MODALITIES for m in obj.input_modalities)):
        raise ObservationError("%s input_modalities must be a non-empty subset of %s"
                               % (label, ", ".join(MODALITIES)))
    if not isinstance(obj.output_modality, str) or obj.output_modality not in MODALITIES:
        raise ObservationError("%s output_modality must be one of %s" % (label, ", ".join(MODALITIES)))
    if not callable(obj.apply):
        raise ObservationError("%s apply must be callable" % label)
    validator = getattr(obj, "validate_options", None)
    if validator is not None and not callable(validator):
        raise ObservationError("%s validate_options must be callable" % label)
    return obj


def registered_transforms() -> dict[str, Transform]:
    """Built-in transforms plus the entry-point group's; the group may only add."""
    from multivac_rsi.plugin_reference import installed

    found: dict[str, Transform] = {name: cls() for name, cls in BUILTIN.items()}
    seen: set[str] = set()
    for entry in installed(ENTRY_POINT_GROUP):
        name = str(getattr(entry, "name", "")).strip()
        if not name or not ID.fullmatch(name):
            raise ObservationError("%s registers invalid transform name %r" % (ENTRY_POINT_GROUP, name))
        if name in (IDENTITY, AGENT_SCRIPT) or name in found or name in seen:
            raise ObservationError(ENTRY_POINT_GROUP + " registers " + name + " twice or over a built-in")
        seen.add(name)
        found[name] = _instantiate_transform(entry.load(), "%s:%s" % (ENTRY_POINT_GROUP, name), name)
    return found


def load_transform(name: str) -> Transform:
    """Load a registered transform by name, failing closed if absent or reserved."""
    if not isinstance(name, str) or name == AGENT_SCRIPT:
        raise ObservationError("transform %r is not registered" % (name,))
    transforms = registered_transforms()
    if name not in transforms:
        raise ObservationError("transform %r is not registered" % (name,))
    return transforms[name]


def declared_transform(raw, label, *, input_modalities=(), output_modality=None) -> dict:
    """A channel's ``transform``, normalised to ``{"plugin": name, ...}``.

    Absent is ``identity``. Any other transform must be registered in
    :data:`ENTRY_POINT_GROUP`, match ``input_modalities`` and
    ``output_modality``, and pass its option validation; unregistered
    transforms are refused fail-closed.
    """
    if raw is None or raw == IDENTITY:
        return {"plugin": IDENTITY, "options": {}}
    if isinstance(raw, str):
        if raw == AGENT_SCRIPT:
            raise ObservationError(label + ": an Agent-authored transform (agent_script) is not declared in a "
                                   "package; the Agent defines it at run time with a define_channel patch "
                                   "(multivac_rsi.observation.derived)")
        raw = {"plugin": raw, "options": {}}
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
    if plugin == IDENTITY:
        if options:
            raise ObservationError(label + ": the identity transform takes no options")
        return {"plugin": IDENTITY, "options": {}}
    if not isinstance(plugin, str) or not plugin.strip() or plugin == AGENT_SCRIPT:
        raise ObservationError("%s: transform %r is not registered (not run by this version)" % (label, plugin))
    available = registered_transforms()
    if plugin not in available:
        raise ObservationError("%s: transform %r is not registered (not run by this version)" % (label, plugin))
    transform = available[plugin]
    for mod in input_modalities:
        if mod not in transform.input_modalities:
            raise ObservationError("%s: transform %r does not accept input modality %s" % (label, plugin, mod))
    if transform.output_modality and output_modality and transform.output_modality != output_modality:
        raise ObservationError("%s: transform %r outputs %s, expected %s"
                               % (label, plugin, transform.output_modality, output_modality))
    validator = getattr(transform, "validate_options", None)
    opts = dict(options)
    if callable(validator):
        validated = validator(opts, label)
        if validated is not None:
            if not isinstance(validated, Mapping):
                raise ObservationError("%s: transform %r validate_options must return a mapping" % (label, plugin))
            opts = dict(validated)
    try:
        normalized_options = json.loads(json.dumps(opts, sort_keys=True))
    except (TypeError, ValueError) as error:
        raise ObservationError("%s.transform.options must be JSON-serializable: %s" % (label, error)) from error
    return {"plugin": plugin, "version": str(transform.version), "options": normalized_options}
