"""Registered task evaluation plugins for the configured task lifecycle.

A plugin owns one benchmark's fixed scientific protocol: pinned evaluator
inputs, its fingerprint and the adapters it registers. The configured task
setup owns everything else (staging, workspace seeds, broker, references and
the final protocol), so tasks differ by plugin name and configuration only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol

ENTRY_POINT_GROUP = "multivac_rsi.task_evaluations"

#: What a registered evaluation is, in one word. Declared on the entry point
#: itself as an extra -- ``name = "module:Attr [role]"``, which
#: ``importlib.metadata`` parses into ``EntryPoint.extras`` and setuptools
#: writes through to the installed metadata -- so the group in
#: ``pyproject.toml`` says what each name is without a reader opening the
#: module behind it.
#:
#: The group is meant to hold scorers; a benchmark needs no other role. The
#: second role exists because one registered name is not a scorer, and saying
#: so on the entry is better than letting a reader discover it: see
#: :mod:`multivac_rsi.task_evaluations.layer`.
ROLES: Mapping[str, str] = {
    "scorer": "scores a candidate: it registers this benchmark's evaluation adapter and "
              "score backend, and a round's measurement is what it returns",
    "selection": "scores nothing: it is the name a configuration resolves, and it hands "
                 "the work to a registered algorithm object instead",
}

#: Spellings of the two roles, so a caller names one without quoting a string.
SCORER = "scorer"
SELECTION = "selection"


def entry_role(entry) -> str | None:
    """The role one resolved entry declares, or ``None`` if it declares none.

    A reference a configuration supplied (``name = package:evaluation.py:X``)
    puts the code's location where the extra would go and declares no role.
    That is deliberate: this group's shape is a statement about what the
    platform registers, and a task package carrying its own evaluation owes it
    no classification.
    """
    label = ENTRY_POINT_GROUP + ":" + str(getattr(entry, "name", "?"))
    extras = tuple(getattr(entry, "extras", ()) or ())
    if not extras:
        return None
    if len(extras) != 1:
        raise ValueError(label + " declares " + str(len(extras)) + " roles; an entry plays one of "
                         + ", ".join(sorted(ROLES)))
    if extras[0] not in ROLES:
        raise ValueError(label + " declares an unknown role " + repr(extras[0])
                         + "; the roles are " + ", ".join(sorted(ROLES)))
    return extras[0]


def check_entry_role(entry, plugin):
    """Refuse a declared role that disagrees with the plugin the entry loads.

    Without this the role would be a comment. Checked here, a selection shim
    registered as a ``scorer`` -- or a scorer that quietly stopped selecting a
    candidate -- fails when the run starts instead of at the round that needed
    a measurement. ``selection_free`` is the platform's existing word for
    "selects no candidate, reports instead", the attribute
    ``ConfiguredTaskSetup.finalize`` and ``run_config`` already read, so the
    two roles are that one fact declared where the name is registered.
    """
    from multivac_rsi.plugin_reference import ConfiguredEntry
    label = ENTRY_POINT_GROUP + ":" + str(getattr(entry, "name", "?"))
    role = entry_role(entry)
    if role is None:
        if isinstance(entry, ConfiguredEntry):
            return plugin
        raise ValueError(label + " is registered without a role; declare one of "
                         + ", ".join(sorted(ROLES)) + " as an entry-point extra")
    scores_nothing = getattr(plugin, "selection_free", False) is True
    if (role == SELECTION) is not scores_nothing:
        raise ValueError(label + " is registered as " + role + " but the plugin it loads "
                         + ("scores nothing" if scores_nothing else "scores a candidate"))
    return plugin


def registered_roles() -> dict[str, str]:
    """Every name any installed distribution registers in the group, and its role.

    The platform itself registers one (``layer``); every evaluation is a
    plugin's, so this reads the group across every installed distribution
    rather than the core's own metadata. Reading the group is the audit: an
    entry with no role, or a role the vocabulary does not know, fails here
    rather than in a run.
    """
    from multivac_rsi.plugin_reference import installed
    found: dict[str, str] = {}
    for entry in sorted(installed(ENTRY_POINT_GROUP), key=lambda item: item.name):
        role = entry_role(entry)
        if role is None:
            raise ValueError(ENTRY_POINT_GROUP + ":" + entry.name + " declares no role; every "
                             "registered evaluation says what kind of thing it is")
        found[entry.name] = role
    return found


def package_digest(package: str) -> str:
    """sha256 over one top-level package's files, the way a worker runtime pins it."""
    import hashlib
    from multivac_rsi.plugin_trees import package_files
    digest = hashlib.sha256()
    for index, (relative, path) in enumerate(package_files(package)):
        if index:
            digest.update(b"\0")
        digest.update(relative.encode() + b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def evaluation_provenance(name: str, *, package_root=None) -> dict:
    """Where the selected evaluation's code came from, for the run's journal.

    An installed plugin names its distribution, version and top-level package
    and pins that package's bytes; a reference the task package carries pins
    the file or directory it names. A snapshot's own plugins are already
    pinned by its commit, so this is what makes a plugin installed outside the
    snapshot -- a third party's -- just as checkable after the run. It never
    raises: a name that does not resolve here is recorded as unresolved.
    """
    from multivac_rsi.monitor import payload_digest
    from multivac_rsi.plugin_reference import ConfiguredEntry, resolve
    group, _, _member = str(name).partition(MEMBER_SEPARATOR)
    selected = str(name) if "=" in str(name) else group.strip()
    record: dict = {"plugin": str(name)}
    try:
        entry, = resolve(ENTRY_POINT_GROUP, (selected,), package_root=package_root)
    except (ValueError, OSError) as error:
        return {**record, "resolved": False, "reason": str(error)[:500]}
    record.update(resolved=True, entry_point=str(entry.value))
    if isinstance(entry, ConfiguredEntry) and entry.path is not None:
        record["source_sha256"] = payload_digest(kind="code", answers={}, path=entry.path)
        return record
    module = str(entry.value).partition(":")[0].strip()
    package = module.partition(".")[0]
    dist = getattr(entry, "dist", None)
    if dist is not None:
        record.update(distribution=dist.metadata["Name"], version=dist.version)
    try:
        record.update(package=package, package_sha256=package_digest(package))
    except ValueError as error:
        record.update(package=package, package_sha256=None, reason=str(error)[:500])
    return record


@dataclass
class TaskContext:
    """Host-side facts a plugin may read; never exposed to the Agent."""
    package: Any
    sources: Mapping[str, Path] = field(default_factory=dict)
    source_pins: Mapping[str, Mapping[str, object]] = field(default_factory=dict)
    compute_resolver: Any = None
    training: Mapping[str, object] | None = None
    host: Any = None
    private_dir: Path | None = None
    resume: bool = False
    #: The run's resolved ``multivac_rsi.observation.ObservationPlan`` when the
    #: controller bound one: what a plugin that delivers ``inner_model``
    #: channels itself (``session_inline``) reads them from.
    observation_plan: Any = None


class TaskEvaluation(Protocol):
    def prepare(self, context: TaskContext) -> Mapping[str, object]:
        """Validate pinned inputs and return run-intent evaluation fields."""

    def bind(self, context: TaskContext, registry: Any, workspace: Path) -> None:
        """Register this benchmark's adapters after the worker workspace exists."""

    # Optional hooks: configure_compute(resolver), validate_backend(backend),
    # adapt_package(context, package) -> package, freeze(context) -> inventory
    # facts, stage(context, stage_dir), restore(context) for a resumed run,
    # reference_bound(reference_id, path), candidate_digest(path),
    # final(context, broker) -> report, close(context). bind() reads
    # context.resume to reattach instead of creating new private state; only
    # plugins that set supports_resume = True are restored. A plugin whose
    # package declares what identifies an instance records it in freeze
    # (multivac_rsi.practice_carryover.record_instance_fingerprints); the final
    # protocol then reports what each final candidate carries of the splits
    # the Agent practised on.


#: Separates a plugin group from one of its members: ``GROUP:MEMBER``.
MEMBER_SEPARATOR = ":"


def resolve_task_evaluation(name: str, options: Mapping[str, object] | None, *, package_root=None):
    """``(entry, options)`` for one selected evaluation; every caller resolves through here.

    ``name`` is an installed plugin or a configured reference (see
    :mod:`multivac_rsi.plugin_reference`), or ``GROUP:MEMBER``: shorthand for the
    group ``GROUP`` with ``MEMBER`` (comma-separated for several) put into the
    option its factory names as ``member_option``. A group is what one adapted
    evaluation framework provides -- each task the framework knows is a member,
    so the member is the configuration's string and the framework's to accept
    (docs/EVALUATION_PLUGIN_GROUPS.md). A name holding ``=`` is a configured
    reference and never shorthand.
    """
    from multivac_rsi.plugin_reference import resolve
    options = dict(options or {})
    text = str(name)
    group, separator, member = text.partition(MEMBER_SEPARATOR)
    if not separator or "=" in text:
        entry, = resolve(ENTRY_POINT_GROUP, (text,), package_root=package_root,
                         missing="task evaluation plugin is not registered")
        return entry, options
    group, members = group.strip(), [part.strip() for part in member.split(",")]
    if not group or not all(members):
        raise ValueError(ENTRY_POINT_GROUP + ":" + text + " names no member after "
                         + repr(MEMBER_SEPARATOR))
    entry, = resolve(ENTRY_POINT_GROUP, (group,), package_root=package_root,
                     missing="task evaluation plugin is not registered")
    option = getattr(entry.load(), "member_option", None)
    if not isinstance(option, str) or not option:
        raise ValueError(ENTRY_POINT_GROUP + ":" + group + " is not a group of evaluation plugins, "
                         "so " + repr(text) + " cannot select a member of it")
    if option in options:
        raise ValueError(repr(text) + " names its member and the options set " + repr(option)
                         + " as well; give it once, not both")
    options[option] = members
    return entry, options


def load_task_evaluation(name: str, options: Mapping[str, object], *, package_root=None):
    """``name`` is an installed plugin, or where its code is -- see
    :mod:`multivac_rsi.plugin_reference` -- or a member of a plugin group
    (:func:`resolve_task_evaluation`). A benchmark's protocol belongs with its
    task package at least as much as it belongs in this distribution.

    An installed name also declares its :data:`ROLES` role, and the role has to
    agree with the plugin it loads -- see :func:`check_entry_role`."""
    entry, options = resolve_task_evaluation(name, options, package_root=package_root)
    factory = entry.load()
    if not callable(factory):
        raise TypeError("task evaluation plugin must be a factory")
    return check_entry_role(entry, validate_task_evaluation(factory(**dict(options))))


def validate_task_evaluation(plugin):
    for method in ("prepare", "bind"):
        if not callable(getattr(plugin, method, None)):
            raise TypeError("task evaluation plugin is missing " + method)
    for method in ("configure_compute", "validate_backend", "adapt_package", "freeze", "stage", "restore",
                   "reference_bound", "candidate_digest", "final", "close"):
        if hasattr(plugin, method) and not callable(getattr(plugin, method)):
            raise TypeError("task evaluation plugin " + method + " must be callable")
    return plugin
