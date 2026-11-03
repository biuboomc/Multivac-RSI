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
"""

import json
from pathlib import Path

import pytest

from rsiplat.harness_engine import (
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
from rsiplat.plugin_reference import installed
from rsiplat.runner import list_harnesses, load_harness

ROOT = Path(__file__).parents[1]

#: The engines the platform ships, and what each one requires.  Written out
#: rather than read off the registry, because a test that derives the answer
#: from the thing it is checking cannot notice the answer changing.  An engine
#: added or a requirement changed updates this table in the same commit.
SHIPPED = {
    "dsh": {
        "entry_point": "rsiplat.runner.engines:DshHarness",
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
        "entry_point": "rsiplat.runner.engines:CodexHarness",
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
        "entry_point": "rsiplat.runner.engines:OpenCodeHarness",
        "binaries": ["opencode", "opencode-ai"],
        "install_env": "RSI_OPENCODE_HOME",
        "credentials": ["OPENAI_API_KEY"],
        "required": ["model"],
        "prompt_delivery": "argv",
        "needs_pty": True,
        "platform_skills": True,
        "harness_profile": False,
        "driver_proxy_routed": False,
        "native_trace_export": False,
        "open_source": True,
    },
    "pi": {
        "entry_point": "rsiplat.runner.engines:PiHarness",
        "binaries": ["pi"],
        "install_env": "RSI_PI_HOME",
        "credentials": ["OPENAI_API_KEY"],
        "required": ["model"],
        "prompt_delivery": "argv",
        "needs_pty": True,
        "platform_skills": True,
        "harness_profile": False,
        "driver_proxy_routed": False,
        "native_trace_export": False,
        "open_source": True,
    },
    "claude-code": {
        "entry_point": "rsiplat.runner.engines:ClaudeCodeHarness",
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
def test_the_entry_point_group_is_the_one_declaration_of_which_engines_exist():
    """pyproject, the installed metadata and the registry are one statement."""
    declared = pyproject_group(ENTRY_POINT_GROUP)
    assert declared == sorted(declared), "keep the group sorted so a diff is readable"
    assert set(declared) == set(SHIPPED)
    assert {entry.name for entry in installed(ENTRY_POINT_GROUP)} == set(SHIPPED), (
        "the installed metadata does not match pyproject.toml -- rebuild the "
        "wheel / regenerate src/rsiplat.egg-info")
    assert set(harness_engine_names()) == set(SHIPPED) | {DOUBLE}


def test_the_registry_enumerates_every_engine_the_module_actually_adapts():
    """No engine class can sit in engines.py unregistered, or the reverse.

    Read off the module by introspection, so this notices a class that was
    written and never registered -- which is the failure the single
    registration point exists to make impossible.
    """
    from rsiplat.runner import engines
    from rsiplat.runner.cli_glue import CliHarnessGlue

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
    import rsiplat
    from rsiplat import self_iteration
    from rsiplat.runner import engines, skills
    import rsiplat.runner as runner

    registry = harness_engine_classes()
    # Not equal copies: the same object, so a registration cannot reach one
    # reader and miss another.
    assert engines.ENGINE_CLASSES is registry
    assert runner.HARNESS_REGISTRY is registry
    assert engines.KNOWN_ENGINES == harness_engine_names()
    assert runner.KNOWN_ENGINES == harness_engine_names()
    assert rsiplat.KNOWN_ENGINES == harness_engine_names()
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

    ``dict(ENGINE_CLASSES)`` in ``rsiplat.runner`` snapshotted the table at
    import, so an engine registered afterwards was visible to the executor and
    unknown to ``load_harness`` at the same time.
    """
    from rsiplat.runner import engines
    import rsiplat.runner as runner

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
    from rsiplat.runner.loop_exec import HarnessExecutor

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
    from rsiplat.run_config import RunConfig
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


def test_an_engine_that_reads_no_harness_profile_is_refused_one(tmp_path):
    """The profile set is the registry's, so the refusal follows the engine."""
    from rsiplat.self_iteration import install_harness, profile_engines

    (tmp_path / "AGENTS.md").write_text("# profile\n", encoding="utf-8")
    without = [name for name in harness_engine_names() if name not in profile_engines()]
    assert without, "every engine declares a harness profile; the check is unreachable"
    with pytest.raises(ValueError, match="configured harness profile"):
        install_harness(tmp_path, tmp_path / "mount", without[0])
    installed_files = install_harness(tmp_path, tmp_path / "mount", profile_engines()[0])
    assert installed_files == ["AGENTS.md"]


def test_the_empty_registry_says_so_rather_than_naming_nothing(monkeypatch):
    """A missing distribution is a different fault from a misspelt name."""
    monkeypatch.setattr("rsiplat.harness_engine._CLASSES", {})
    assert "none registered" in known_harness_engines()
    assert ENTRY_POINT_GROUP in known_harness_engines()
    with pytest.raises(ValueError, match="none registered"):
        load_harness("dsh")


# ------------------------------------------------- the configurations keep working
def agent_harness_names():
    """Every harness an example configuration or fragment selects, by name.

    The whole document, not just its top-level ``agent``: a layered run
    selects a harness for a layer's own agent too, and a fragment overlays
    one at whatever depth the key sits at.  A value naming a directory is a
    configured harness *profile* rather than an engine, so it is not one.
    """
    selected = {}

    def walk(node):
        if isinstance(node, dict):
            name = node.get("harness")
            if isinstance(name, str) and "/" not in name:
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
    """dsh, codex and claude-code are selected; opencode and pi are adapted.

    Recorded so that "which harnesses are actually exercised" is not a claim
    in a document.  opencode and pi are registered and smoke-tested but no
    example configuration selects them, which is honest about their status.
    """
    selected = set(agent_harness_names())
    assert selected == {"dsh", "codex", "claude-code"}
    assert set(harness_engine_names()) - selected - {DOUBLE} == {"opencode", "pi"}
    # The three that are selected are selected by many configurations, so this
    # is the platform's actual harness usage and not one stray example each.
    assert all(len(paths) > 1 for paths in agent_harness_names().values())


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
