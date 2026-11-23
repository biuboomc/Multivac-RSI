"""Registered agent harness engines: the one place every engine is named.

A harness engine is the platform's glue onto one coding-agent product's
documented non-interactive CLI or SDK.  A run configuration selects one by
name (``agent.harness``) and nothing else in the run says which engine it is,
so the set of names has to be answerable from one place.  It was not: the same
set was restated in five of them -- two parallel tables at the bottom of
:mod:`multivac_rsi.runner.engines`, a snapshot copy in :mod:`multivac_rsi.runner`, the
set whose surfaces receive the packaged platform skills, and the set that
reads a configured harness profile -- and an engine could be in some of them
and not the others.  A copy taken at import time is also a copy that a later
registration never reaches, which is how the test double registered for the
executor was invisible to ``load_harness``.

The engines the platform ships are declared in code, in :data:`BUILTIN_ENGINES`
below, and the entry-point group ``multivac_rsi.harness_engines`` is purely
additive on top of it: the mechanism by which a distribution that is not
multivac_rsi installs an engine multivac_rsi does not ship.  The declaration is in code
rather than in distribution metadata because the platform runs from source
trees, not from installs, in both of the places that have to be able to
resolve ``agent.harness``.  The controller runs against a ``git archive HEAD``
snapshot on ``PYTHONPATH``, and ``src/multivac_rsi.egg-info`` is git-ignored, so no
snapshot carries it.  The worker runs the protected runtime bundle, whose
members must all be under ``src/multivac_rsi/`` (:mod:`multivac_rsi.protected_runtime`,
:mod:`multivac_rsi.compute.runtime_install`) -- a scope that cannot contain
``src/multivac_rsi.egg-info/`` at all, by design.  A table that is only in metadata
is therefore a table that never reaches the code that needs it; a table in
this module travels with the module.  What an engine *needs*
-- its executable, its install prefix in the image, the gateway settings it
reads and the environment name it reads its credential from -- stays declared
on the engine class next to the code that uses it; :class:`HarnessEngine`
reads those declarations off the class so that one call answers both "which
engines exist" and "what does each one require".

The engines themselves live in :mod:`multivac_rsi.runner.engines`.  This module
imports none of them: the entry points do that on first use, so importing
multivac_rsi still costs no engine import and no metadata scan.

    python -m multivac_rsi.harness_engine            # the whole registry, as JSON
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

#: The additive extension point: where a distribution that is not multivac_rsi
#: registers an engine multivac_rsi does not ship.  It may only *add*; a name a
#: built-in already uses is refused (see :func:`_load_registered`).
ENTRY_POINT_GROUP = "multivac_rsi.harness_engines"

#: The one declaration of which engines the platform itself ships, by the name
#: a run configuration selects with ``agent.harness``.
#:
#: ``module:attribute`` strings rather than imported classes, so that
#: importing multivac_rsi still imports no engine: they are resolved on the first
#: read of the registry, which is also when the entry points are read.
BUILTIN_ENGINES: Mapping[str, str] = MappingProxyType({
    "claude-code": "multivac_rsi.runner.engines:ClaudeCodeHarness",
    "codex": "multivac_rsi.runner.engines:CodexHarness",
    "dsh": "multivac_rsi.runner.engines:DshHarness",
    "opencode": "multivac_rsi.runner.engines:OpenCodeHarness",
    "pi": "multivac_rsi.runner.engines:PiHarness",
})


@dataclass(frozen=True)
class HarnessEngine:
    """One registered engine: the name a config selects, its code, its needs."""

    #: The name a run configuration selects with ``agent.harness``.
    name: str
    engine_class: type
    #: ``module:attribute`` the registration names, when it named one.
    entry_point: str = ""
    #: Whether this engine is one the platform ships (:data:`BUILTIN_ENGINES`)
    #: rather than one an outside distribution registered.
    builtin: bool = False
    open_source: bool = True
    license_note: str = ""
    #: Executables searched on PATH and under ``install_env``.  Empty for an
    #: engine that is an in-process SDK rather than a command.
    binary_candidates: tuple[str, ...] = ()
    #: Environment name pointing at the engine's install prefix in the image.
    install_env: str = ""
    #: Which environment names carry each gateway setting, most specific first.
    driver_settings: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    #: What a gateway setting is when nothing names it.
    driver_defaults: Mapping[str, str] = field(default_factory=dict)
    #: Gateway settings a run must supply once this engine talks to a gateway.
    driver_required: tuple[str, ...] = ()
    prompt_delivery: str = "argv"
    needs_pty: bool = False
    native_trace_export: bool = False
    #: The engine exports a resumable native checkpoint of its session; the
    #: Host retains one only from an engine that declares it.
    native_checkpoint_export: bool = False
    driver_proxy_routed: bool = False
    #: The engine's surface receives the packaged platform skills.
    platform_skills: bool = True
    #: The engine reads a configured ``agent.harness_profile``.
    harness_profile: bool = False
    #: Environment-name prefixes of this engine's own options (``RSI_PI_...``).
    #: Declared on the class as ``option_prefixes``, or else the install
    #: prefix's name without ``HOME`` (``RSI_PI_HOME`` -> ``RSI_PI_``).
    option_prefixes: tuple[str, ...] = ()
    #: Modalities this engine can show its model (``multivac_rsi.observation``):
    #: declared as ``observation_modalities``, or else ``text`` plus ``image``
    #: when the class names an ``image_file_tool``.
    observation_modalities: tuple[str, ...] = ("text",)
    #: What the engine's requests carry that a model or gateway may refuse
    #: (``system_message``, ``tool_role``); the launch preflight compares them
    #: with a run's ``observation.driver_models`` declarations.
    driver_request_features: tuple[str, ...] = ()

    @classmethod
    def describe(cls, name: str, engine_class: type, *, entry_point: str = "",
                 builtin: bool = False) -> "HarnessEngine":
        """Read one engine's declaration off its class.

        ``getattr`` with the same default the base adapter declares, because an
        engine need not derive from it: the test double does not, and neither
        would an engine installed from another distribution.
        """

        def declared(attribute: str, default):
            value = getattr(engine_class, attribute, default)
            return default if value is None else value

        return cls(
            name=name,
            engine_class=engine_class,
            entry_point=entry_point,
            builtin=builtin,
            open_source=bool(declared("open_source", True)),
            license_note=str(declared("license_note", "")),
            binary_candidates=tuple(declared("binary_candidates", ())),
            install_env=str(declared("install_env", "")),
            driver_settings={key: tuple(value)
                             for key, value in dict(declared("driver_settings", {})).items()},
            driver_defaults=dict(declared("driver_defaults", {})),
            driver_required=tuple(declared("driver_required", ())),
            prompt_delivery=str(declared("prompt_delivery", "argv")),
            needs_pty=bool(declared("needs_pty", False)),
            native_trace_export=bool(declared("native_trace_export", False)),
            native_checkpoint_export=bool(declared("native_checkpoint_export", False)),
            driver_proxy_routed=bool(declared("driver_proxy_routed", False)),
            platform_skills=bool(declared("platform_skills", True)),
            harness_profile=bool(declared("harness_profile", False)),
            option_prefixes=tuple(declared("option_prefixes", ())) or _install_prefix(
                str(declared("install_env", ""))),
            observation_modalities=tuple(declared("observation_modalities", ())) or (
                ("text", "image") if declared("image_file_tool", None) else ("text",)),
            driver_request_features=tuple(declared("driver_request_features", ())),
        )

    def configured_modalities(self, env=None) -> tuple[tuple[str, ...], str]:
        """``(modalities, why image is missing)`` for this engine as ``env`` configures it.

        ``observation_modalities`` is what the engine can do; an option in the
        role's environment may remove its image tool (the class answers through
        ``image_tool_removed_by(env)``). The reason is "" when nothing was removed.
        """
        removed_by = getattr(self.engine_class, "image_tool_removed_by", None)
        reason = removed_by(dict(env or {})) if callable(removed_by) and "image" in self.observation_modalities else None
        if not reason:
            return tuple(self.observation_modalities), ""
        return tuple(m for m in self.observation_modalities if m != "image"), str(reason)

    @property
    def credentials(self) -> tuple[str, ...]:
        """Environment names this engine reads its driver credential from."""
        return tuple(self.driver_settings.get("api_key", ()))

    def requirements(self) -> dict:
        """What has to be provided for this engine to run, in one mapping.

        The answer a release has to be able to give about every engine, read
        off the engine instead of written down a second time in a document.
        """
        return {
            "image": {
                "binaries": list(self.binary_candidates),
                "install_env": self.install_env,
                # DSH is the Python SDK in the image, not a command on PATH.
                "in_process_sdk": not self.binary_candidates,
            },
            "credentials": list(self.credentials),
            "config": {
                "required": list(self.driver_required),
                "settings": {key: list(value) for key, value in sorted(self.driver_settings.items())},
                "defaults": dict(sorted(self.driver_defaults.items())),
                "harness_profile": self.harness_profile,
            },
            "platform_skills": self.platform_skills,
            "prompt_delivery": self.prompt_delivery,
            "needs_pty": self.needs_pty,
            "native_trace_export": self.native_trace_export,
            "native_checkpoint_export": self.native_checkpoint_export,
            "driver_proxy_routed": self.driver_proxy_routed,
            "observation": {"modalities": list(self.observation_modalities),
                            "request_features": list(self.driver_request_features)},
            "open_source": self.open_source,
            "license": self.license_note,
            "builtin": self.builtin,
        }


def _install_prefix(install_env: str) -> tuple[str, ...]:
    return (install_env[:-len("HOME")],) if install_env.endswith("_HOME") else ()


#: Names in one engine's namespace that the platform reads whichever engine
#: runs, and are therefore not reported as belonging to another engine. The
#: runner's compute-hint nail is one.
#:
#: ``DSH_MAX_TOKENS`` and ``RSI_PI_MAX_TOKENS`` were the others, on the grounds
#: that ``generation_limits.resolve_max_tokens`` "takes [them] for every
#: engine". It no longer does -- each is read only on a run of the engine whose
#: namespace it is in (``generation_limits.ENGINE_ALLOWANCE_ENV``) -- so they
#: are exactly what this set is for reporting: a name a run sets and the
#: selected engine never reads. A test holds this set to the one reading.
CROSS_ENGINE_SETTINGS = frozenset({"RSI_CODEX_COMPUTE_HINT"})


def foreign_engine_settings(harness: str, names) -> dict[str, str]:
    """Which of ``names`` belong to another engine's options, and to which engine.

    Options for each engine live in its own environment namespace
    (``RSI_CODEX_*``, ``RSI_OPENCODE_*``, ``RSI_PI_*``, ...), and an engine
    reads only its own. A run that selects Pi and sets ``RSI_CODEX_SANDBOX``
    therefore sets nothing, and nothing said so. This names them so a check
    can report them; it does not refuse them, because shared configuration
    fragments carry one engine's settings into runs of another on purpose.
    """
    engines = harness_engines()
    selected = (harness or "").strip().lower()
    own = engines[selected].option_prefixes if selected in engines else ()
    found: dict[str, str] = {}
    for name in sorted(str(item) for item in names):
        if name in CROSS_ENGINE_SETTINGS or any(name.startswith(prefix) for prefix in own):
            continue
        owners = [(len(prefix), other) for other, engine in engines.items() if other != selected
                  for prefix in engine.option_prefixes if name.startswith(prefix)]
        if owners:
            found[name] = max(owners)[1]
    return found


_CLASSES: dict[str, type] | None = None
_ENTRY_POINTS: dict[str, str] = {}


def _engine_class(reference: str, label: str) -> type:
    """The class ``module:attribute`` names, imported on first use."""
    module_name, separator, attribute = reference.partition(":")
    if not module_name or not separator or not attribute:
        raise ValueError(label + " must name module:attribute, not " + repr(reference))
    loaded = getattr(importlib.import_module(module_name), attribute)
    if not isinstance(loaded, type):
        raise TypeError(label + " did not load a harness engine class")
    return loaded


def _load_registered() -> dict[str, type]:
    """The built-in engines, plus whatever the entry-point group adds.

    Built-ins first and from code, because this has to answer on a source tree
    with no distribution metadata at all -- which is every tree the platform
    actually runs from.  The group is then read for engines multivac_rsi does not
    ship, and may only add to what is already here.
    """
    from multivac_rsi.plugin_reference import installed

    registered: dict[str, type] = {}
    for name, reference in sorted(BUILTIN_ENGINES.items()):
        registered[name] = _engine_class(reference, "built-in harness engine " + name)
        _ENTRY_POINTS[name] = reference

    for entry in sorted(installed(ENTRY_POINT_GROUP), key=lambda item: str(item.name)):
        name = str(entry.name).strip().lower()
        value = str(getattr(entry, "value", ""))
        if not name:
            raise ValueError(ENTRY_POINT_GROUP + " registers an engine with no name")
        if name in BUILTIN_ENGINES:
            # Refused, rather than shadowing the built-in or being dropped.
            # Which engine a name selects decides what actually researches in
            # a run, so a disagreement about a name is not something to pick a
            # winner for quietly; and this is the one message that can tell a
            # release which install has to be corrected.
            raise ValueError(
                ENTRY_POINT_GROUP + " registers " + name + " = " + value + ", but "
                + name + " is a built-in engine (" + BUILTIN_ENGINES[name] + "): the group"
                " adds engines the platform does not ship, it never replaces one it does."
                " Register it under a name no built-in uses, or remove the entry point.")
        if name in registered:
            raise ValueError(ENTRY_POINT_GROUP + " registers one name twice: " + name)
        loaded = entry.load()
        if not isinstance(loaded, type):
            raise TypeError(ENTRY_POINT_GROUP + ":" + name + " did not load a harness engine class")
        registered[name] = loaded
        _ENTRY_POINTS[name] = value
    return registered


def harness_engine_classes() -> dict[str, type]:
    """Every registered engine class, by the name a run configuration selects.

    One dict, built once and then handed out: a caller that adds an engine for
    the length of a process -- a test double, say -- adds it here and every
    reader sees it.  The copies this replaced could not, so an engine could be
    registered for the executor and unknown to ``load_harness`` at the same
    time.
    """
    global _CLASSES
    if _CLASSES is None:
        _CLASSES = _load_registered()
    return _CLASSES


def harness_engines() -> dict[str, HarnessEngine]:
    """The registry as declarations: which engines, and what each requires."""
    return {name: HarnessEngine.describe(name, engine_class,
                                         entry_point=_ENTRY_POINTS.get(name, ""),
                                         builtin=name in BUILTIN_ENGINES)
            for name, engine_class in sorted(harness_engine_classes().items())}


def harness_engine_names() -> tuple[str, ...]:
    """Every registered engine name, in one deterministic order."""
    return tuple(sorted(harness_engine_classes()))


def register_harness_engine(name: str, engine_class: type) -> None:
    """Register an engine for the length of this process.

    For an engine that is not installed as an entry point: a test double, or
    one a caller assembles itself.  Installing is still the entry-point group.
    """
    key = (name or "").strip().lower()
    if not key:
        raise ValueError("a harness adapter id is required")
    if not isinstance(engine_class, type):
        raise TypeError("a harness engine registration must be a class")
    harness_engine_classes()[key] = engine_class


def harness_engine_class(name: str) -> type:
    """The class ``name`` selects, or a ValueError that names the known ones.

    An unregistered name is refused here.  There is no default engine to fall
    back to: a run whose configuration names an engine the platform does not
    have must say so rather than quietly research with a different one.
    """
    registry = harness_engine_classes()
    key = (name or "").strip().lower()
    if not key:
        raise ValueError("a harness adapter id is required")
    try:
        return registry[key]
    except KeyError as e:
        raise ValueError(f"unknown harness {name!r}; known open-source adapters: "
                         f"{known_harness_engines()}") from e


#: Evidence status of a native checkpoint an engine does not export at all:
#: nothing was attempted, so nothing failed.
CHECKPOINT_NOT_APPLICABLE = "not_applicable"


def native_checkpoint_refusal(harness, evidence) -> str | None:
    """Why ``evidence`` (an agent ``evidence`` mapping) cannot be met by ``harness``, or None.

    ``native_checkpoint: required`` on an engine that declares no native
    checkpoint export could only fail when the session ends; the run is
    refused before anything is leased instead.
    """
    if not isinstance(harness, str) or not isinstance(evidence, Mapping):
        return None
    if evidence.get("native_checkpoint") != "required" or exports_native_checkpoint(harness):
        return None
    return ("agent.evidence.native_checkpoint is required, but harness %r declares no native "
            "checkpoint export (native_checkpoint_export); use optional or disabled" % harness)


def exports_native_checkpoint(name: str) -> bool:
    """Whether the engine ``name`` declares a native checkpoint export.

    False for a name no engine is registered under: retention then records
    that nothing was exported, as it does for an engine that exports none.
    """
    try:
        engine_class = harness_engine_class(name)
    except ValueError:
        return False
    return bool(getattr(engine_class, "native_checkpoint_export", False))


def exports_native_trace(name: str) -> bool:
    """Whether the engine ``name`` declares a native trace export.

    This is the declaration a run configuration that says nothing about
    ``agent.evidence.native_trace`` is defaulted from
    (:func:`multivac_rsi.agent_process.agent_evidence_spec`), and the same answer
    :mod:`multivac_rsi.runner.main` refuses a ``required`` policy against. False for
    a name no engine is registered under, so an unknown engine is never
    defaulted into a policy its runner would then refuse.
    """
    try:
        engine_class = harness_engine_class(name)
    except ValueError:
        return False
    return bool(getattr(engine_class, "native_trace_export", False))


def native_activity_reader(name: str):
    """The function that reads engine ``name``'s archived trace as activity, or None.

    An engine declares it beside ``native_trace_export`` as ``native_activity``,
    a ``module:function`` reference (:mod:`multivac_rsi.activity.native` documents
    what the function is given). None for a name no engine is registered under
    and for an engine that declares none: a trace nobody can read is then
    reported as unread rather than shown as an empty timeline. A reference that
    does not load raises, so a misspelt declaration is not mistaken for none.
    """
    try:
        engine_class = harness_engine_class(name)
    except ValueError:
        return None
    reference = getattr(engine_class, "native_activity", None)
    if not reference:
        return None
    module_name, separator, attribute = str(reference).partition(":")
    if not module_name or not separator or not attribute:
        raise ValueError("native_activity of harness %r must name module:function, not %r" % (name, reference))
    loaded = getattr(importlib.import_module(module_name), attribute)
    if not callable(loaded):
        raise TypeError("native_activity of harness %r did not load a function" % name)
    return loaded


def known_harness_engines() -> str:
    """The known names as an error message says them.

    Empty means the registry itself could not be built -- the built-in table
    is empty and no entry point added anything -- which is a different fault
    from a misspelt name, and the message has to tell them apart.
    """
    return ", ".join(harness_engine_names()) or (
        "none registered -- the built-in table multivac_rsi.harness_engine."
        "BUILTIN_ENGINES is empty and no " + ENTRY_POINT_GROUP
        + " entry point added an engine")


def fixed_api_protocol(name: str) -> str | None:
    """The one driver ``api_protocol`` this engine can speak, or None for any.

    An engine whose CLI accepts a single wire protocol cannot be pointed at
    another, and the driver proxy opens exactly the one operation the declared
    protocol names (:mod:`multivac_rsi.driver_proxy`). Declaring the wrong one is
    therefore not a slow path but a dead one: every turn gets 404
    ``unsupported_operation``. ``ac001-val-ai4ai-double-20261107a`` and ``-c``
    each spent 80 turns that way, and ``ac001-val-flashrsi-20261105c`` ran its
    whole session with a dead engine while its plugin-driven loop scored
    normally -- which is how the mismatch stayed invisible.

    Returns None when the engine declares nothing, and also when the engine
    cannot be resolved here at all: this answers a validation question, so
    being unable to answer it must not stop a run that would otherwise work.
    """
    try:
        return getattr(harness_engine_class(name), "wire_api_protocol", None) or None
    except Exception:
        return None


def compute_worker_env(name: str) -> dict[str, str]:
    """Environment defaults the engine declares for a configured Compute worker.

    Declared on the engine class as ``compute_worker_env``; an explicit value in
    the run's env still wins (:func:`multivac_rsi.agent_worker.compute_worker_engine_env`).
    Empty when the engine declares nothing or cannot be resolved here.
    """
    try:
        declared = getattr(harness_engine_class(name), "compute_worker_env", None) or {}
    except Exception:
        return {}
    return {str(key): str(value) for key, value in dict(declared).items()}


def load_harness_engine(name: str):
    """Instantiate the engine ``name`` selects; never fall back to a default."""
    return harness_engine_class(name)()


def main(argv: list[str] | None = None) -> int:
    """Print the registry: every engine and what it requires."""
    import argparse
    import json

    parser = argparse.ArgumentParser(
        prog="python -m multivac_rsi.harness_engine",
        description="list the registered agent harness engines and what each one requires")
    parser.add_argument("--name", action="append", default=None,
                        help="limit the listing to this engine (repeatable)")
    parser.add_argument("--names-only", action="store_true", help="print the names and nothing else")
    args = parser.parse_args(argv)

    engines = harness_engines()
    if args.name:
        unknown = [name for name in args.name if name.strip().lower() not in engines]
        if unknown:
            parser.error(f"unknown harness {unknown[0]!r}; known open-source adapters: "
                         f"{known_harness_engines()}")
        engines = {name: engines[name] for name in sorted({n.strip().lower() for n in args.name})}
    if args.names_only:
        print(json.dumps({"group": ENTRY_POINT_GROUP, "harnesses": list(engines)}, ensure_ascii=False))
        return 0
    print(json.dumps({"group": ENTRY_POINT_GROUP, "harnesses": {
        name: {"entry_point": engine.entry_point, **engine.requirements()}
        for name, engine in engines.items()}}, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


__all__ = [
    "BUILTIN_ENGINES",
    "CROSS_ENGINE_SETTINGS",
    "ENTRY_POINT_GROUP",
    "HarnessEngine",
    "foreign_engine_settings",
    "harness_engine_class",
    "harness_engine_classes",
    "harness_engine_names",
    "harness_engines",
    "known_harness_engines",
    "load_harness_engine",
    "register_harness_engine",
]


if __name__ == "__main__":  # pragma: no cover - module CLI
    raise SystemExit(main())
