"""Registered agent harness engines: the one place every engine is named.

A harness engine is the platform's glue onto one coding-agent product's
documented non-interactive CLI or SDK.  A run configuration selects one by
name (``agent.harness``) and nothing else in the run says which engine it is,
so the set of names has to be answerable from one place.  It was not: the same
set was restated in five of them -- two parallel tables at the bottom of
:mod:`rsiplat.runner.engines`, a snapshot copy in :mod:`rsiplat.runner`, the
set whose surfaces receive the packaged platform skills, and the set that
reads a configured harness profile -- and an engine could be in some of them
and not the others.  A copy taken at import time is also a copy that a later
registration never reaches, which is how the test double registered for the
executor was invisible to ``load_harness``.

Registration is the entry-point group ``rsiplat.harness_engines``, the same
mechanism as the other selection groups (``rsiplat.task_evaluations``,
``rsiplat.task_setups``, ``rsiplat.driver_services``, ...), so
``pyproject.toml`` holds the one declaration and an engine outside this
distribution is installable without editing rsiplat.  What an engine *needs*
-- its executable, its install prefix in the image, the gateway settings it
reads and the environment name it reads its credential from -- stays declared
on the engine class next to the code that uses it; :class:`HarnessEngine`
reads those declarations off the class so that one call answers both "which
engines exist" and "what does each one require".

The engines themselves live in :mod:`rsiplat.runner.engines`.  This module
imports none of them: the entry points do that on first use, so importing
rsiplat still costs no engine import and no metadata scan.

    python -m rsiplat.harness_engine            # the whole registry, as JSON
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

#: The one declaration of which harness engines exist (``pyproject.toml``).
ENTRY_POINT_GROUP = "rsiplat.harness_engines"


@dataclass(frozen=True)
class HarnessEngine:
    """One registered engine: the name a config selects, its code, its needs."""

    #: The name a run configuration selects with ``agent.harness``.
    name: str
    engine_class: type
    #: ``module:attribute`` the registration names, when it came from one.
    entry_point: str = ""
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
    driver_proxy_routed: bool = False
    #: The engine's surface receives the packaged platform skills.
    platform_skills: bool = True
    #: The engine reads a configured ``agent.harness_profile``.
    harness_profile: bool = False

    @classmethod
    def describe(cls, name: str, engine_class: type, *, entry_point: str = "") -> "HarnessEngine":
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
            driver_proxy_routed=bool(declared("driver_proxy_routed", False)),
            platform_skills=bool(declared("platform_skills", True)),
            harness_profile=bool(declared("harness_profile", False)),
        )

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
            "driver_proxy_routed": self.driver_proxy_routed,
            "open_source": self.open_source,
            "license": self.license_note,
        }


_CLASSES: dict[str, type] | None = None
_ENTRY_POINTS: dict[str, str] = {}


def _load_registered() -> dict[str, type]:
    """Load every engine the entry-point group registers, by name."""
    from rsiplat.plugin_reference import installed

    registered: dict[str, type] = {}
    for entry in sorted(installed(ENTRY_POINT_GROUP), key=lambda item: str(item.name)):
        name = str(entry.name).strip().lower()
        if not name:
            raise ValueError(ENTRY_POINT_GROUP + " registers an engine with no name")
        if name in registered:
            raise ValueError(ENTRY_POINT_GROUP + " registers one name twice: " + name)
        loaded = entry.load()
        if not isinstance(loaded, type):
            raise TypeError(ENTRY_POINT_GROUP + ":" + name + " did not load a harness engine class")
        registered[name] = loaded
        _ENTRY_POINTS[name] = str(getattr(entry, "value", ""))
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
                                         entry_point=_ENTRY_POINTS.get(name, ""))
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


def known_harness_engines() -> str:
    """The known names as an error message says them.

    Empty means rsiplat's distribution metadata was not found, so the group
    could not be read at all; that is a different fault from a misspelt name
    and the message has to be able to tell them apart.
    """
    return ", ".join(harness_engine_names()) or (
        "none registered -- rsiplat's installed metadata carries no "
        + ENTRY_POINT_GROUP + " group, so no engine could be read from it")


def load_harness_engine(name: str):
    """Instantiate the engine ``name`` selects; never fall back to a default."""
    return harness_engine_class(name)()


def main(argv: list[str] | None = None) -> int:
    """Print the registry: every engine and what it requires."""
    import argparse
    import json

    parser = argparse.ArgumentParser(
        prog="python -m rsiplat.harness_engine",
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
    "ENTRY_POINT_GROUP",
    "HarnessEngine",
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
