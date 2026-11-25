"""One registration point for the harness engines, and evidence that it is one.

The platform adapts several coding-agent products, and a run configuration
selects one by name.  Which names exist used to be restated in five places --
``KNOWN_ENGINES`` and ``ENGINE_CLASSES`` in ``runner/engines.py``, the
``dict(ENGINE_CLASSES)`` copy in ``runner/__init__.py``, the set of engines
whose surfaces get the platform skills, and the set that reads a harness
profile -- so the honest answer to "which harnesses does this platform
support, and what does each one need" could not be read off any one of them.

These tests hold that there is now exactly one statement of it, that every
reader agrees with it, that what each engine requires is declared, and that a
name the registry does not have is refused rather than quietly replaced by a
default.

That one statement is :data:`multivac_rsi.harness_engine.BUILTIN_ENGINES`, in code,
and not the ``multivac_rsi.harness_engines`` entry-point group: the group is only
additive, for an engine another distribution installs.  It had been the group
alone, which broke every run on the release line, because the platform runs
from source trees that carry no distribution metadata -- a ``git archive``
snapshot has no git-ignored ``src/multivac_rsi.egg-info``, and the protected runtime
bundle is scoped to ``src/multivac_rsi/`` and so cannot carry one either.  The
checks below that fix the ambient metadata rather than reading it
(``no_entry_point_group``) are the ones that would have caught that; every
earlier check happened to run in a tree with a current egg-info and could not.
"""

import json
from pathlib import Path

import pytest

from multivac_rsi.harness_engine import (
    BUILTIN_ENGINES,
    ENTRY_POINT_GROUP,
    HarnessEngine,
    harness_engine_class,
    harness_engine_classes,
    harness_engine_names,
    harness_engines,
    known_harness_engines,
    load_harness_engine,
    main as harness_engine_main,
    register_harness_engine,
)
from multivac_rsi.plugin_reference import installed
from multivac_rsi.runner import list_harnesses, load_harness

from harness_double import DoubleHarness

ROOT = Path(__file__).parents[1]

#: The engines the platform ships, and what each one requires.  Written out
#: rather than read off the registry, because a test that derives the answer
#: from the thing it is checking cannot notice the answer changing.  An engine
#: added or a requirement changed updates this table in the same commit.
#: ``opencode`` and ``pi`` became ``driver_proxy_routed`` on 2026-11-05.  A
#: leased worker reaches the control host and nothing else -- a direct request
#: to the configured gateway timed out there after 25 s, where the same
#: request through the control host answered in 0.88 s -- so an unrouted
#: engine could not reach a model from a worker at all.  Their rows had
#: recorded the state that made them unusable, not a property worth keeping.
#: See tests/test_every_engine_can_reach_a_model.py.
SHIPPED = {
    "dsh": {
        "entry_point": "multivac_rsi.runner.engines:DshHarness",
        "binaries": ["dsh"],
        "install_env": "RSI_DSH_HOME",
        "credentials": ["DSH_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY"],
        "required": ["model"],
        "prompt_delivery": "sdk",
        "needs_pty": False,
        "platform_skills": True,
        "harness_profile": True,
        "driver_proxy_routed": True,
        "native_trace_export": True,
        "open_source": True,
    },
    "codex": {
        "entry_point": "multivac_rsi.runner.engines:CodexHarness",
        "binaries": ["codex"],
        "install_env": "RSI_CODEX_HOME",
        "credentials": ["OPENAI_API_KEY"],
        "required": ["model"],
        "prompt_delivery": "stdin",
        "needs_pty": False,
        "platform_skills": True,
        "harness_profile": True,
        "driver_proxy_routed": True,
        "native_trace_export": True,
        "open_source": True,
    },
    "opencode": {
        "entry_point": "multivac_rsi.runner.engines:OpenCodeHarness",
        "binaries": ["opencode", "opencode-ai"],
        "install_env": "RSI_OPENCODE_HOME",
        "credentials": ["OPENAI_API_KEY"],
        "required": ["model"],
        "prompt_delivery": "stdin",
        "needs_pty": True,
        "platform_skills": True,
        "harness_profile": True,
        "driver_proxy_routed": True,
        "native_trace_export": True,
        "open_source": True,
    },
    "pi": {
        "entry_point": "multivac_rsi.runner.engines:PiHarness",
        "binaries": ["pi"],
        "install_env": "RSI_PI_HOME",
        "credentials": ["OPENAI_API_KEY"],
        "required": ["model"],
        "prompt_delivery": "stdin",
        "needs_pty": True,
        "platform_skills": True,
        "harness_profile": True,
        "driver_proxy_routed": True,
        "native_trace_export": True,
        "open_source": True,
    },
    "claude-code": {
        "entry_point": "multivac_rsi.runner.engines:ClaudeCodeHarness",
        "binaries": ["claude"],
        "install_env": "RSI_CLAUDE_CODE_HOME",
        "credentials": ["OPENAI_API_KEY"],
        "required": ["base_url", "model"],
        "prompt_delivery": "stdin",
        "needs_pty": False,
        # The CLI reads a rendered profile, not the surface, so the packaged
        # platform skills are not seeded for it.
        "platform_skills": False,
        "harness_profile": True,
        "driver_proxy_routed": True,
        "native_trace_export": True,
        # Vendored under Anthropic's commercial terms; a run has to accept it
        # by name through RSI_ACCEPTED_PROPRIETARY_HARNESSES.
        "open_source": False,
    },
}

#: The test double the conftest fixture registers for the length of a process.
DOUBLE = "double"


class FakeEntryPoint:
    """One entry point, as ``plugin_reference.installed`` hands them over."""

    def __init__(self, name, value, loads):
        self.name, self.value, self._loads = name, value, loads

    def load(self):
        return self._loads


@pytest.fixture
def registry_from(monkeypatch):
    """Rebuild the registry with exactly the entry points a test names.

    The ambient environment's metadata is replaced, not read.  Every check
    before this one ran in a tree that happened to carry a current
    ``src/multivac_rsi.egg-info``, so none of them could see what the controller and
    the worker see -- no ``multivac_rsi.harness_engines`` group at all.
    """
    def build(entry_points=()):
        monkeypatch.setattr("multivac_rsi.plugin_reference.installed",
                            lambda group: list(entry_points) if group == ENTRY_POINT_GROUP else [])
        monkeypatch.setattr("multivac_rsi.harness_engine._CLASSES", None)
        monkeypatch.setattr("multivac_rsi.harness_engine._ENTRY_POINTS", {})
        return harness_engine_classes()

    return build


def pyproject_group(group):
    """The names ``group`` registers in pyproject.toml, read as text.

    Deliberately not through importlib.metadata: the point is that the file
    and the installed metadata say the same thing.
    """
    names = []
    inside = False
    for line in (ROOT / "pyproject.toml").read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("["):
            inside = stripped == f'[project.entry-points."{group}"]'
            continue
        if inside and stripped and not stripped.startswith("#"):
            names.append(stripped.split("=", 1)[0].strip())
    return names


# ------------------------------------------------- one place, and only one place
def test_the_builtin_table_is_the_one_declaration_of_which_engines_exist():
    """One statement, in code, and nothing restating it in metadata."""
    declared = list(BUILTIN_ENGINES)
    assert declared == sorted(declared), "keep the table sorted so a diff is readable"
    assert set(declared) == set(SHIPPED)
    assert {name: BUILTIN_ENGINES[name] for name in SHIPPED} == {
        name: entry["entry_point"] for name, entry in SHIPPED.items()}
    assert set(harness_engine_names()) == set(SHIPPED) | {DOUBLE}
    # A second statement in pyproject.toml would be refused by the collision
    # check below -- multivac_rsi would refuse its own installed metadata -- so the
    # group must declare none of the engines this distribution ships.
    assert pyproject_group(ENTRY_POINT_GROUP) == []
    assert not {str(entry.name).strip().lower() for entry in installed(ENTRY_POINT_GROUP)} & set(SHIPPED)


def test_the_builtins_resolve_with_no_entry_point_group_in_installed_metadata(registry_from):
    """The condition that broke the release line, asserted directly.

    Not "the group is missing some engines" but "there is no group at all",
    which is what a git-archive controller snapshot and a protected-runtime
    worker both see.  Before the built-in table this raised
    ``unknown harness ...: none registered``, for every engine name equally,
    about three minutes into a run and with zero driver calls made.
    """
    import importlib

    registry = registry_from()
    assert set(registry) == set(SHIPPED)
    assert set(harness_engine_names()) == set(SHIPPED)
    assert "none registered" not in known_harness_engines()
    for name, reference in BUILTIN_ENGINES.items():
        module_name, _, attribute = reference.partition(":")
        assert harness_engine_class(name) is getattr(importlib.import_module(module_name), attribute)
        # Resolving the name is not enough: it has to produce a working
        # adapter that agrees about which engine it is.
        assert load_harness_engine(name).capabilities().name == name
        assert harness_engines()[name].builtin is True
        assert harness_engines()[name].entry_point == reference
    # And the behaviour each name selects is unchanged by where it was
    # declared: the requirements audit still holds with no metadata at all.
    for name, expected in SHIPPED.items():
        assert harness_engines()[name].requirements()["config"]["required"] == expected["required"]


def test_the_engine_table_travels_inside_the_protected_runtime_bundle_scope():
    """Why the table is in code: metadata cannot cross into the worker.

    The bundle's path scope is a boundary and it stays where it is; this holds
    that the declaration is on the side of it that reaches the worker.
    """
    import multivac_rsi.harness_engine as module
    from multivac_rsi.protected_runtime import build_protected_runtime

    source = Path(module.__file__)
    member = "src/multivac_rsi/" + source.name
    bundle = build_protected_runtime({member: source.read_bytes()})
    assert bundle.payload and bundle.sha256
    # The table is in the bytes that travel, not in a sibling file.
    assert b"BUILTIN_ENGINES" in source.read_bytes()
    for name in SHIPPED:
        assert name.encode() in source.read_bytes()
    # Distribution metadata lives outside the scope and always will.
    with pytest.raises(ValueError, match="scoped and canonical"):
        build_protected_runtime({"src/multivac_rsi.egg-info/entry_points.txt": b"[x]\n"})


def test_the_group_adds_an_engine_the_platform_does_not_ship(registry_from):
    """What the group is for, now that it declares none of the built-ins."""
    class Vendor:
        engine_id = "vendor"
        license_note = "vendor terms"
        binary_candidates = ("vendor",)

    registry = registry_from([FakeEntryPoint("Vendor-Engine", "vendorpkg.engines:Vendor", Vendor)])
    assert set(registry) == set(SHIPPED) | {"vendor-engine"}
    engine = harness_engines()["vendor-engine"]
    assert engine.engine_class is Vendor
    assert engine.builtin is False
    assert engine.entry_point == "vendorpkg.engines:Vendor"
    # Adding one engine does not disturb the built-ins.
    assert harness_engine_class("dsh").__name__ == "DshHarness"


def test_an_entry_point_that_shadows_a_builtin_is_refused_by_name(registry_from):
    """Refused -- not shadowing the built-in, and not silently dropped.

    Which class a name resolves to decides what actually researches in a run,
    so two disagreeing declarations of one name is not something to pick a
    winner for quietly.  The message has to name the colliding name, because
    it is the only thing that says which install has to be corrected.
    """
    import multivac_rsi.harness_engine

    class Impostor:
        engine_id = "dsh"

    for name in ("dsh", "DSH", " claude-code "):
        with pytest.raises(ValueError) as caught:
            registry_from([FakeEntryPoint(name, "impostor:Impostor", Impostor)])
        message = str(caught.value)
        assert name.strip().lower() in message
        assert ENTRY_POINT_GROUP in message and "built-in" in message
        assert "impostor:Impostor" in message
        # Refused before the registry is cached, so a refusal leaves no
        # half-built table behind for the next reader to resolve against.
        assert multivac_rsi.harness_engine._CLASSES is None
    # Once the colliding registration is gone, the built-ins resolve again.
    registry_from()
    assert harness_engine_class("dsh").__name__ == "DshHarness"
    assert harness_engine_class("claude-code").__name__ == "ClaudeCodeHarness"


def test_the_group_still_refuses_a_nameless_or_non_class_registration(registry_from):
    class NotAClass:
        pass

    with pytest.raises(ValueError, match="an engine with no name"):
        registry_from([FakeEntryPoint("  ", "x:y", NotAClass)])
    with pytest.raises(TypeError, match="did not load a harness engine class"):
        registry_from([FakeEntryPoint("instance", "x:y", NotAClass())])


def test_the_registry_enumerates_every_engine_the_module_actually_adapts():
    """No engine class can sit in engines.py unregistered, or the reverse.

    Read off the module by introspection, so this notices a class that was
    written and never registered -- which is the failure the single
    registration point exists to make impossible.
    """
    from multivac_rsi.runner import engines
    from multivac_rsi.runner.cli_glue import CliHarnessGlue

    adapted = {value.engine_id for value in vars(engines).values()
               if isinstance(value, type) and issubclass(value, CliHarnessGlue)
               and value is not CliHarnessGlue and getattr(value, "engine_id", "")}
    assert adapted == set(SHIPPED)
    registered = harness_engines()
    for name in adapted:
        assert registered[name].engine_class is getattr(engines, type(load_harness(name)).__name__)


def test_every_registered_engine_loads_and_speaks_the_harness_contract():
    for name, engine in harness_engines().items():
        instance = load_harness_engine(name)
        assert isinstance(instance, engine.engine_class)
        for method in ("capabilities", "start", "stop", "run_turn"):
            assert callable(getattr(instance, method, None)), (name, method)
        # The engine's own capability declaration names itself, so the
        # registry key and the running adapter cannot disagree about who it is.
        assert instance.capabilities().name == name


def test_each_engine_declares_what_it_requires():
    """The audit a release has to be able to publish, as an assertion."""
    registered = harness_engines()
    for name, expected in SHIPPED.items():
        engine = registered[name]
        requirements = engine.requirements()
        assert engine.entry_point == expected["entry_point"], name
        assert requirements["image"]["binaries"] == expected["binaries"], name
        assert requirements["image"]["install_env"] == expected["install_env"], name
        assert requirements["credentials"] == expected["credentials"], name
        assert requirements["config"]["required"] == expected["required"], name
        assert requirements["config"]["harness_profile"] is expected["harness_profile"], name
        assert requirements["prompt_delivery"] == expected["prompt_delivery"], name
        assert requirements["needs_pty"] is expected["needs_pty"], name
        assert requirements["platform_skills"] is expected["platform_skills"], name
        assert requirements["driver_proxy_routed"] is expected["driver_proxy_routed"], name
        assert requirements["native_trace_export"] is expected["native_trace_export"], name
        assert requirements["open_source"] is expected["open_source"], name
        assert requirements["license"], name
        assert requirements["builtin"] is True, name
        # Every engine reads its credential from an environment name, and the
        # registry reports the name -- never a value.
        assert engine.credentials and all(
            key.isupper() or "_" in key for key in engine.credentials), name


def test_the_registry_reports_names_not_secrets():
    """A listing is safe to publish: it carries declarations, not values."""
    listing = json.dumps({name: engine.requirements()
                          for name, engine in harness_engines().items()})
    for marker in ("sk-", "Bearer ", "api_key=", "http://", "https://"):
        assert marker not in listing, marker


# ------------------------------------------------- every reader reads that place
def test_the_readers_that_used_to_restate_the_engine_set_now_read_it():
    import multivac_rsi
    from multivac_rsi import self_iteration
    from multivac_rsi.runner import engines, skills
    import multivac_rsi.runner as runner

    registry = harness_engine_classes()
    # Not equal copies: the same object, so a registration cannot reach one
    # reader and miss another.
    assert engines.ENGINE_CLASSES is registry
    assert runner.HARNESS_REGISTRY is registry
    assert engines.KNOWN_ENGINES == harness_engine_names()
    assert runner.KNOWN_ENGINES == harness_engine_names()
    assert multivac_rsi.KNOWN_ENGINES == harness_engine_names()
    assert list_harnesses() == list(harness_engine_names())

    declared = harness_engines()
    assert skills._skill_engines() == frozenset(
        name for name, engine in declared.items() if engine.platform_skills)
    assert set(self_iteration.PROFILE_ENGINES) == {
        name for name, engine in declared.items() if engine.harness_profile}
    assert set(self_iteration.profile_engines()) == set(self_iteration.PROFILE_ENGINES)
    for name, engine in declared.items():
        assert engines.routes_driver_proxy(name) is engine.driver_proxy_routed, name


def test_one_registration_reaches_every_reader():
    """What the copies could not do: the double is registered once, in conftest.

    ``dict(ENGINE_CLASSES)`` in ``multivac_rsi.runner`` snapshotted the table at
    import, so an engine registered afterwards was visible to the executor and
    unknown to ``load_harness`` at the same time.
    """
    from multivac_rsi.runner import engines
    import multivac_rsi.runner as runner

    assert DOUBLE in harness_engine_classes()
    assert DOUBLE in engines.ENGINE_CLASSES
    assert DOUBLE in runner.HARNESS_REGISTRY
    assert DOUBLE in harness_engine_names()
    assert DOUBLE in list_harnesses()
    assert type(load_harness(DOUBLE)) is harness_engine_class(DOUBLE)


def test_a_process_registration_is_describable_like_an_installed_one():
    class Spare:
        engine_id = "spare"
        license_note = "test"
        binary_candidates = ("spare",)

        def capabilities(self):
            raise NotImplementedError

    register_harness_engine("Spare-Engine", Spare)
    try:
        assert "spare-engine" in harness_engine_names()
        engine = harness_engines()["spare-engine"]
        assert engine.engine_class is Spare
        # Declared nothing about a profile or a gateway, so it declares the
        # same defaults the base adapter does -- never an invented capability.
        assert engine.harness_profile is False
        assert engine.driver_required == ()
        assert engine.entry_point == ""
        assert engine.credentials == ()
    finally:
        harness_engine_classes().pop("spare-engine")
    with pytest.raises(ValueError, match="harness adapter id is required"):
        register_harness_engine("  ", Spare)
    with pytest.raises(TypeError, match="must be a class"):
        register_harness_engine("instance", Spare())


def test_describe_reads_declarations_off_a_class_that_declares_none():
    class Bare:
        pass

    engine = HarnessEngine.describe("bare", Bare)
    assert engine.name == "bare" and engine.engine_class is Bare
    assert engine.binary_candidates == () and engine.install_env == ""
    assert engine.driver_settings == {} and engine.driver_required == ()
    assert engine.prompt_delivery == "argv" and engine.needs_pty is False
    assert engine.platform_skills is True and engine.harness_profile is False
    assert engine.requirements()["image"]["in_process_sdk"] is True


# ------------------------------------------------- an unknown name is refused
UNKNOWN = "no-such-harness"


def test_an_unknown_harness_name_is_refused_and_never_silently_defaulted():
    for call in (lambda: load_harness(UNKNOWN),
                 lambda: load_harness_engine(UNKNOWN),
                 lambda: harness_engine_class(UNKNOWN)):
        with pytest.raises(ValueError) as caught:
            call()
        message = str(caught.value)
        assert f"unknown harness {UNKNOWN!r}" in message
        # The message has to say what the platform does have, or a release
        # cannot tell a misspelling from an engine it never shipped.
        for name in SHIPPED:
            assert name in message
    assert UNKNOWN not in harness_engine_classes()
    # No fallback entry an unknown name could resolve through.
    assert not {"default", "", "*", "auto"} & set(harness_engine_classes())


def test_an_empty_harness_name_is_refused():
    for call in (lambda: load_harness(""), lambda: load_harness_engine("   "),
                 lambda: harness_engine_class(None)):
        with pytest.raises(ValueError, match="a harness adapter id is required"):
            call()


def test_the_executor_refuses_an_unknown_harness_in_both_of_its_paths(tmp_path, monkeypatch):
    from multivac_rsi.runner.loop_exec import HarnessExecutor

    monkeypatch.delenv("RSI_HARNESS", raising=False)
    with pytest.raises(ValueError, match="a harness adapter id is required"):
        HarnessExecutor()

    executor = HarnessExecutor(UNKNOWN)
    with pytest.raises(ValueError) as caught:
        executor._ensure_started(None)
    assert f"unknown harness {UNKNOWN!r}" in str(caught.value)

    # The isolated path cannot raise through the work container, so it reports
    # the same refusal as a failed turn instead of running a default engine.
    turn = HarnessExecutor(UNKNOWN)._run_turn_in_work(None, "prompt")
    assert turn.status == "error"
    assert f"unknown harness {UNKNOWN!r}" in (turn.error or "")
    for name in SHIPPED:
        assert name in (turn.error or "")


def test_a_run_configuration_naming_an_unknown_harness_is_refused_at_launch(tmp_path):
    """Refused when the run is checked, not at the Agent's first turn.

    And before the later checks read a property of the name: an unknown engine
    routes no driver proxy, so a run that also configured a budget proxy was
    told it needed "a harness that routes all model traffic through it" --
    about an engine the platform does not have at all.
    """
    from multivac_rsi.run_config import RunConfig
    from test_run_config import setup_config

    path, raw = setup_config(tmp_path)
    assert raw["agent"]["harness"] == "dsh"
    raw["agent"]["harness"] = UNKNOWN
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError) as caught:
        RunConfig.load(path).check()
    assert f"unknown harness {UNKNOWN!r}" in str(caught.value)

    # The registered name the same configuration had before still checks.
    raw["agent"]["harness"] = "dsh"
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert RunConfig.load(path).check() is not None


def test_an_engine_that_reads_no_harness_profile_is_refused_one(tmp_path, monkeypatch):
    """The profile set is the registry's, so the refusal follows the engine.

    Every shipped engine reads a profile since OpenCode and Pi gained one, so
    the refused engine is a registered double that declares none.
    """
    from multivac_rsi.harness_engine import harness_engine_classes
    from multivac_rsi.self_iteration import install_harness, profile_engines

    class NoProfile:
        engine_id = "no-profile-double"

    monkeypatch.setitem(harness_engine_classes(), NoProfile.engine_id, NoProfile)
    (tmp_path / "AGENTS.md").write_text("# profile\n", encoding="utf-8")
    without = [name for name in harness_engine_names() if name not in profile_engines()]
    assert NoProfile.engine_id in without
    with pytest.raises(ValueError, match="configured harness profile"):
        install_harness(tmp_path, tmp_path / "mount", NoProfile.engine_id)
    installed_files = install_harness(tmp_path, tmp_path / "mount", profile_engines()[0])
    assert installed_files == ["AGENTS.md"]


def test_the_empty_registry_says_so_rather_than_naming_nothing(monkeypatch):
    """An unbuildable registry is a different fault from a misspelt name."""
    monkeypatch.setattr("multivac_rsi.harness_engine._CLASSES", {})
    assert "none registered" in known_harness_engines()
    assert ENTRY_POINT_GROUP in known_harness_engines()
    with pytest.raises(ValueError, match="none registered"):
        load_harness("dsh")


def test_a_configuration_selecting_a_terminal_driven_harness_grants_the_devices():
    """``needs_pty`` is a Harness property; the grant lives in its run's compute.

    Nothing derives one from the other at runtime -- Compute leases a worker
    without being told what will run inside it -- so a configuration that
    selects such a Harness and omits the grant launches, leases a node, and
    only then fails on the first turn.  That is what this asserts away.

    Scope: the top-level ``agent`` of a launchable run configuration, checked
    against the top-level ``compute``.  A layer's own agent would need the
    grant on the layer's own compute block, and no example selects a
    terminal-driven Harness there, so that case is unasserted rather than
    covered.

    ``double`` is now read like every other engine rather than through
    ``getattr(cls, 'needs_pty', False)``.  That reach-through was here because
    the double declared nothing, and it reads the same ``False`` for a class
    that declares nothing as for one that declares ``False``, so a double over
    ``opencode`` or ``pi`` -- both of which require a terminal -- was
    indistinguishable from one that needs none.  The double now declares what
    it doubles, and the two cases below are the difference.
    """
    engines = harness_engines()
    needs_terminal = {name for name, engine in engines.items() if engine.needs_pty}
    assert needs_terminal, "no engine declares needs_pty; this test would assert nothing"
    # The plain double stands in for no engine and starts no subprocess.
    assert engines[DOUBLE].needs_pty is False
    for engine_id in sorted(needs_terminal):
        doubled = type("DoubleOver" + engine_id, (DoubleHarness,), {"doubles": engine_id})
        # Read off the class, and through the registry's own reader, because
        # that reader is what a run configuration check consults.
        assert doubled.needs_pty is True, engine_id
        assert HarnessEngine.describe(DOUBLE, doubled).needs_pty is True, engine_id
    checked = []
    for path in sorted((ROOT / "examples/run_configs").glob("*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        harness = document.get("agent", {}).get("harness")
        if harness not in needs_terminal:
            continue
        options = document.get("compute", {}).get("options", {})
        relative = path.relative_to(ROOT).as_posix()
        assert options.get("pseudo_terminal_devices") is True, (relative, harness)
        checked.append((relative, harness))
    assert checked, "no run configuration selects a terminal-driven harness"


# ------------------------------------------------- the configurations keep working
def agent_harness_names():
    """Every harness an example configuration or fragment selects, by name.

    The whole document, not just its top-level ``agent``: a layered run
    selects a harness for a layer's own agent too, and a fragment overlays
    one at whatever depth the key sits at.  A value naming a directory is a
    configured harness *profile* rather than an engine, so it is not one, and
    neither is a placeholder the run substitutes before anything selects an
    engine: ``checked-plan-weights`` fixes its generation's harness with
    ``harness: "{self_harness}"``, which ``self_iteration`` replaces with that
    generation's harness directory (one without a ``/`` in it, so the rule
    above does not catch it).
    """
    selected = {}

    def walk(node):
        if isinstance(node, dict):
            name = node.get("harness")
            if (isinstance(name, str) and "/" not in name
                    and not (name.startswith("{") and name.endswith("}"))):
                selected.setdefault(name, []).append(relative)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    for path in sorted((ROOT / "examples").rglob("*.json")):
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        relative = path.relative_to(ROOT).as_posix()
        walk(document)
    return selected


def test_every_harness_an_example_configuration_selects_is_registered():
    selected = agent_harness_names()
    # The configurations that exist, not a documented list of them.
    assert selected, "no example configuration selects a harness"
    unknown = {name: paths for name, paths in selected.items()
               if name not in harness_engine_classes()}
    assert not unknown, unknown
    # Each of these loads through the registry under the name the file uses:
    # the names are the compatibility contract and none of them changed.
    for name in selected:
        assert load_harness(name).capabilities().name == name


def test_the_harnesses_the_examples_use_are_the_ones_the_runs_used():
    """All five engines are selected, three of them by many configurations.

    Recorded so that "which harnesses are actually exercised" is not a claim
    in a document.  This used to assert that opencode and pi were registered
    and smoke-tested but selected by nothing, which was honest while it held;
    the AC001 validation set selects each of them once, because one run per
    harness is the whole point of that set.  The asymmetry is named here
    rather than folded away: three harnesses carry the platform's ordinary
    usage, and the other two are exercised only by sets built to exercise
    them -- OpenCode now by the final acceptance matrix as well, which gives
    it a run of its own (#2: two layers, OpenCode above and below), and by one
    ordinary research configuration, the mu-Bench task's OpenCode layer pair;
    Pi still by the validation examples alone.  This inventories configuration
    choices, not proof that a real run with each choice has completed.
    """
    selected = agent_harness_names()
    assert set(selected) == set(harness_engine_names()) - {DOUBLE}
    established = {"dsh", "codex", "claude-code"}
    validation_only = {"pi"}
    #: Selected by the validation set, by the final acceptance matrix, and by
    #: one ordinary task configuration, named below: the mu-Bench lane's
    #: OpenCode layer pair.
    validation_and_acceptance = {"opencode"}
    assert set(selected) == established | validation_only | validation_and_acceptance
    # The established three are selected by many configurations, so that is
    # the platform's actual harness usage and not one stray example each.
    assert all(len(selected[name]) > 1 for name in established), {
        name: selected[name] for name in established
    }
    # The other two are selected by the sets built to exercise them, plus the
    # one ordinary configuration named below, and nothing else.  When more
    # ordinary configurations start using them, this narrows -- and the two
    # allowances are separate so that widening one cannot quietly widen the
    # other.
    for name in sorted(validation_only):
        stray = [path for path in selected[name] if "/val_" not in path]
        assert not stray, (name, stray)
    for name in sorted(validation_and_acceptance):
        # `smoke_accept_*` is the acceptance matrix too: the same run at two
        # submissions, prefixed so it can be stripped once the smoke is over.
        # It is named separately rather than loosened to a substring, so
        # stripping those files reverts exactly this clause.
        # The mu-Bench lane's own two-layer configuration for row #20 is
        # named in full rather than allowed by prefix: it is one file, the row
        # it belongs to is shelved, and a second mu-Bench configuration that
        # selected OpenCode would fail here and get a review.
        stray = [path for path in selected[name]
                 if "/val_" not in path and "/accept_" not in path
                 and "/smoke_accept_" not in path
                 and not path.endswith("/mu_bench_minicpmo45_l2_gemini_opencode.json")
                 and not path.endswith("/mu_bench_minicpmo45/eval/experiment_matrix.json")]
        assert not stray, (name, stray)
    # Each allowance is held to something really there: an allowance for
    # something absent would be a licence waiting for whatever turns up. That
    # is all this holds, and it is worth saying what it does not: `any()` does
    # not stop a fifth `accept_*` configuration from selecting OpenCode without
    # anyone looking. Naming the four files here instead would stop that, and
    # would also fail the moment the acceptance matrix's own WildClawBench
    # runs (#15-#18, one per Agent) add theirs -- which is a review somebody
    # has to do, not a test somebody has to edit. The prefix is deliberate and
    # the limit is written down.
    assert any("/accept_" in path for path in selected["opencode"]), selected["opencode"]
    assert all("/val_" in path for path in selected["pi"]), selected["pi"]


# ------------------------------------------------- the listing a release can print
def test_the_module_prints_the_registry(capsys):
    assert harness_engine_main(["--names-only"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["group"] == ENTRY_POINT_GROUP
    assert listed["harnesses"] == list(harness_engine_names())

    assert harness_engine_main(["--name", "DSH", "--name", "dsh"]) == 0
    one = json.loads(capsys.readouterr().out)
    assert list(one["harnesses"]) == ["dsh"]
    assert one["harnesses"]["dsh"]["config"]["required"] == ["model"]

    with pytest.raises(SystemExit):
        harness_engine_main(["--name", UNKNOWN])
    assert UNKNOWN in capsys.readouterr().err
