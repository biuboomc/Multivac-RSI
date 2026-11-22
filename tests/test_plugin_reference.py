"""A configuration may say where a plugin's code is, and only inside its package.

Before this, a name meant an installed entry point and nothing else, so every
library the platform supported had to become a module inside the platform.
"""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import pytest

from multivac_rsi import plugin_reference
from multivac_rsi.plugin_reference import ConfiguredEntry, needs_package_root, resolve

GROUP = "multivac_rsi.task_evaluations"


@pytest.fixture
def package(tmp_path):
    """A task package carrying one adapter file and one adapter directory."""
    root = tmp_path / "pkg"
    (root / "adapters/folded").mkdir(parents=True)
    (root / "adapters/single.py").write_text(textwrap.dedent('''
        MARK = "single"


        def factory(**options):
            return {"from": MARK, "options": options}
    '''), encoding="utf-8")
    (root / "adapters/folded/helper.py").write_text('VALUE = "helped"\n', encoding="utf-8")
    (root / "adapters/folded/__init__.py").write_text(textwrap.dedent('''
        from .helper import VALUE


        class Scorer:
            mark = VALUE
    '''), encoding="utf-8")
    return root


@pytest.fixture(autouse=True)
def _forget_imported_packages():
    """Each test imports its own tmp_path copy; nothing may be reused across them."""
    before = set(sys.modules)
    yield
    for name in set(sys.modules) - before:
        if name.startswith(plugin_reference.MODULE_PREFIX):
            del sys.modules[name]


def test_a_bare_name_is_still_an_installed_entry_point():
    entry, = resolve(GROUP, ("harbor-weights",))
    assert entry.name == "harbor-weights"
    assert callable(entry.load())


def test_an_unknown_bare_name_still_fails_before_anything_is_imported():
    with pytest.raises(ValueError, match="exactly one"):
        resolve(GROUP, ("no_such_plugin",))
    with pytest.raises(ValueError, match="says who"):
        resolve(GROUP, ("no_such_plugin",), missing="says who")


def test_a_dotted_reference_loads_an_attribute_of_an_importable_module():
    entry, = resolve(GROUP, ("counted = multivac_rsi.plugin_reference:ConfiguredEntry",))
    assert entry.name == "counted"
    assert entry.load() is ConfiguredEntry


def test_a_file_the_task_package_carries_loads_without_being_installed(package):
    entry, = resolve(GROUP, ("single = package:adapters/single.py:factory",), package_root=package)
    assert entry.path == (package / "adapters/single.py").resolve()
    assert entry.load()(limit=2) == {"from": "single", "options": {"limit": 2}}


def test_a_directory_the_task_package_carries_may_import_its_own_siblings(package):
    """A benchmark's protocol is rarely one file; AIME's is seven."""
    entry, = resolve(GROUP, ("folded = package:adapters/folded:Scorer",), package_root=package)
    assert entry.load().mark == "helped"


def test_the_same_file_selected_twice_is_imported_once(package):
    """Two adapters out of one file share its module-level state, as they would
    if the package had been installed."""
    first, second = resolve(GROUP, ("a = package:adapters/single.py:factory",
                                    "b = package:adapters/single.py:MARK"), package_root=package)
    factory = first.load()
    assert second.load() == "single"
    module = sys.modules[factory.__module__]
    assert module.__name__.startswith(plugin_reference.MODULE_PREFIX)
    assert module.factory is factory and module.MARK == "single"
    assert module.__file__ == str((package / "adapters/single.py").resolve())


def test_a_reference_may_not_leave_the_task_package(package, tmp_path):
    outside = tmp_path / "elsewhere.py"
    outside.write_text("factory = dict\n", encoding="utf-8")
    (package / "escape.py").symlink_to(outside)
    for relative in ("../elsewhere.py", "/etc/passwd", "escape.py"):
        with pytest.raises(ValueError) as error:
            resolve(GROUP, ("x = package:" + relative + ":factory",), package_root=package)
        assert "task package" in str(error.value), relative


def test_a_reference_names_something_that_is_there_and_is_python(package):
    (package / "notes.txt").write_text("hello\n", encoding="utf-8")
    (package / "plain").mkdir()
    for relative, expected in (("adapters/missing.py", "names nothing"),
                               ("notes.txt", ".py file"),
                               ("plain", "__init__.py")):
        with pytest.raises(ValueError, match=expected):
            resolve(GROUP, ("x = package:" + relative + ":factory",), package_root=package)


def test_a_package_reference_is_refused_where_there_is_no_package(package):
    with pytest.raises(ValueError, match="not known"):
        resolve(GROUP, ("x = package:adapters/single.py:factory",))
    assert needs_package_root("x = package:adapters/single.py:factory")
    assert not needs_package_root("x = multivac_rsi.plugin_reference:ConfiguredEntry")
    assert not needs_package_root("harbor")


def test_a_reference_that_loads_but_has_no_such_attribute_says_so(package):
    entry, = resolve(GROUP, ("x = package:adapters/single.py:absent",), package_root=package)
    with pytest.raises(ValueError, match="has no absent"):
        entry.load()


def test_a_malformed_reference_is_refused_rather_than_guessed(package):
    for selection, expected in (("x = multivac_rsi.plugin_reference", "module:attribute"),
                                ("x = ", "module:attribute"),
                                (" = multivac_rsi.plugin_reference:ConfiguredEntry", "no name"),
                                ("x = package:adapters/single.py", "path:attribute")):
        with pytest.raises(ValueError):
            resolve(GROUP, (selection,), package_root=package)


def test_one_name_cannot_be_selected_twice_under_two_definitions(package):
    with pytest.raises(ValueError, match="twice"):
        resolve(GROUP, ("x = package:adapters/single.py:factory",
                        "x = multivac_rsi.plugin_reference:ConfiguredEntry"), package_root=package)


def test_nothing_selected_resolves_to_nothing():
    assert resolve(GROUP, ()) == ()
    assert resolve(GROUP, None) == ()


# --------------------------------------------- through a whole run configuration

BACKEND_FILE = """
from multivac_rsi.compute.backends.local import LocalProcessBackend


def create(**options):
    return LocalProcessBackend(**options)
"""

EVALUATION_FILE = """
class Evaluation:
    def __init__(self, **options):
        self.options = options

    def prepare(self, context):
        return {"baseline": {"required": False, "reference_id": "initial",
                             "comparison": "matched", "metric": "score"}}

    def bind(self, context, registry, workspace):
        pass
"""


def test_a_run_may_select_a_backend_its_task_package_carries(tmp_path):
    """The selection says where the code is, and the run still knows it by name.

    Nothing compared resolved names before, because a selection could only ever
    be a name; a configuration that said where would have been read as a backend
    called ``packaged = package:...`` and refused as unselected.
    """
    import json

    from multivac_rsi.run_config import RunConfig
    from test_run_config import setup_config

    path, raw = setup_config(tmp_path)
    (tmp_path / "package/compute").mkdir()
    (tmp_path / "package/compute/local_again.py").write_text(BACKEND_FILE, encoding="utf-8")
    raw["plugins"] = {"compute": ["packaged = package:compute/local_again.py:create"]}
    raw["compute"] = {"backend": "packaged", "options": {"root": "{run_dir}/units"}}
    path.write_text(json.dumps(raw), encoding="utf-8")

    config = RunConfig.load(path)
    assert config.compute_plugins == ("packaged = package:compute/local_again.py:create",)
    config.check()
    entry, = resolve("multivac_rsi.backends", config.compute_plugins, package_root=config.package)
    assert entry.name == "packaged" and callable(entry.load())


def test_a_configured_task_setup_loads_the_evaluation_its_package_carries(tmp_path):
    """What A2 and A3 move: a benchmark's protocol beside the benchmark.

    The setup is built from its own options, so a package-carried plugin cannot
    be loaded there -- the run binds the package root before any hook runs.
    """
    from multivac_rsi.run_config import RunConfig
    from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
    from test_run_config import setup_config

    path, _raw = setup_config(tmp_path)
    config = RunConfig.load(path)
    (config.package / "evaluations").mkdir()
    (config.package / "evaluations/fixture.py").write_text(EVALUATION_FILE, encoding="utf-8")

    setup = ConfiguredTaskSetup(evaluation={
        "plugin": "fixture = package:evaluations/fixture.py:Evaluation",
        "options": {"limit": 3}})
    with pytest.raises(ValueError, match="bind the package root"):
        setup.plugin
    setup.bind_package_root(config.package)
    assert setup.plugin.options == {"limit": 3}
    assert setup.bind_package_root(config.package) is setup.plugin


def test_an_installed_evaluation_plugin_still_fails_when_the_setup_is_built():
    """Failing at launch is what the eager path buys; only a package reference waits."""
    from multivac_rsi.task_setups.configured import ConfiguredTaskSetup

    with pytest.raises(ValueError, match="task evaluation plugin is not registered"):
        ConfiguredTaskSetup(evaluation={"plugin": "no_such_evaluation"})
