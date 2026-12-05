"""The distribution metadata a source tree generates from its own pyproject.toml.

A ``git archive`` snapshot and a fresh ``git worktree`` both lack
``src/multivac_rsi.egg-info``, which is build output and git-ignored. Without it
``importlib.metadata`` sees no ``multivac_rsi`` distribution in the tree, every
entry-point group a run configuration selects from resolves to nothing, and the
launch stops at its first check. Everything here is about that one file set
being a function of the commit, because that is the only thing that tells it
apart from the ``src/multivac_rsi.egg-info`` that was once written into a snapshot by
hand -- which ``scripts/launch_example.py`` refuses, and must keep refusing.

The whole test suite was green while no snapshot could launch anything, so a
unit test is necessary and not sufficient: ``docs/KNOWN_ISSUES.md`` records the
end-to-end check that a unit test cannot stand in for.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from multivac_rsi import snapshot_metadata

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = (ROOT / "pyproject.toml").read_text(encoding="utf-8")


def toml_parser():
    try:
        import tomllib
        return tomllib
    except ModuleNotFoundError:
        return pytest.importorskip("tomli", reason="no TOML reader on this interpreter")


def test_the_reader_agrees_with_a_real_toml_parser_on_what_it_is_read_for():
    """One reader everywhere, pinned to a real parser where one is importable.

    ``tomllib`` arrived in 3.11 and this platform runs on 3.10, and ``tomli`` is
    present on the control host but is not a declared dependency. Choosing per
    machine would mean a snapshot generated on one host and verified on another
    could disagree about its own bytes, so there is one reader and this is what
    keeps it honest. The comparison is restricted to what the generator reads:
    inline tables and arrays of anything but strings are deliberately kept as
    raw text, and nothing asks them for a value.
    """
    parsed = toml_parser().loads(PYPROJECT)
    tables = snapshot_metadata.parse_tables(PYPROJECT)
    project = parsed["project"]
    assert tables[("project",)]["name"] == project["name"]
    assert tables[("project",)]["version"] == project["version"]
    assert tables[("project", "scripts")] == project["scripts"]
    groups = project["entry-points"]
    read = {path[2]: entries for path, entries in tables.items()
            if len(path) == 3 and path[:2] == ("project", "entry-points")}
    assert read == groups
    assert (tables[("tool", "setuptools", "packages", "find")]["where"]
            == parsed["tool"]["setuptools"]["packages"]["find"]["where"])


def test_the_generated_entry_points_carry_every_declared_group_and_no_other():
    """Seven section headers for six declared groups, and why that is right.

    ``[project.scripts]`` is written as ``[console_scripts]``, so an installed
    ``entry_points.txt`` has one section more than the
    ``[project.entry-points."..."]`` count. That difference has been read as
    staleness; it is not, and this is where it is pinned.

    The groups the platform reads but never declares -- ``multivac_rsi.adapters``,
    ``multivac_rsi.backends``, ``multivac_rsi.harness_engines``,
    ``multivac_rsi.layer_activations`` -- get no section. They are pure extension
    points for other distributions, and a generator that invented empty
    sections for them would become a second declaration of what this
    distribution ships.
    """
    tables = snapshot_metadata.parse_tables(PYPROJECT)
    text = snapshot_metadata.entry_points_text(tables)
    headers = [line[1:-1] for line in text.splitlines() if line.startswith("[")]
    declared = sorted(path[2] for path in tables
                      if len(path) == 3 and path[:2] == ("project", "entry-points"))
    assert len(declared) == 5
    assert headers == sorted(declared + [snapshot_metadata.SCRIPTS_GROUP])
    for undeclared in ("multivac_rsi.adapters", "multivac_rsi.agent_profiles",
                       "multivac_rsi.backend_deployments", "multivac_rsi.backends",
                       "multivac_rsi.devices", "multivac_rsi.driver_services",
                       "multivac_rsi.harness_engines", "multivac_rsi.inferencers",
                       "multivac_rsi.layer_activations", "multivac_rsi.runtime_deployments",
                       "multivac_rsi.runtimes"):
        assert undeclared not in headers
    # The role extras travel with the registration, brackets and all.
    assert "layer = multivac_rsi.task_evaluations.layer:LayerEvaluation [selection]" in text


def test_a_declared_group_with_no_entries_is_written_as_an_empty_section():
    """Declared-and-empty says something; undeclared says nothing. Both on purpose."""
    tables = snapshot_metadata.parse_tables(
        '[project]\nname = "d"\nversion = "1"\n'
        '[project.entry-points."d.open"]\n'
        '[project.entry-points."d.used"]\nx = "d.m:X"\n')
    assert snapshot_metadata.entry_points_text(tables) == "[d.open]\n\n[d.used]\nx = d.m:X\n"


def fixture_tree(tmp_path, name="fixturedist", groups=('[project.entry-points."fx.setups"]\n'
                                                       'configured = "fxpkg.setups:Configured"\n')):
    """A minimal distribution whose name collides with nothing installed."""
    tree = tmp_path / "tree"
    (tree / "src/fxpkg").mkdir(parents=True)
    (tree / "src/fxpkg/__init__.py").write_text("", encoding="utf-8")
    (tree / "src/fxpkg/setups.py").write_text("class Configured:\n    pass\n", encoding="utf-8")
    (tree / "pyproject.toml").write_text(
        f'[project]\nname = "{name}"\nversion = "0.2.0"\n'
        '[project.scripts]\nfx = "fxpkg:main"\n'
        + groups
        + '[tool.setuptools.packages.find]\nwhere = ["src"]\n', encoding="utf-8")
    return tree


def test_generated_metadata_lets_importlib_discover_the_group_in_a_bare_tree(tmp_path):
    """The failure this exists for, reproduced and then not reproduced.

    A tree with source and no metadata resolves no entry point; the same tree
    with the generated metadata resolves the selection by name. Measured in a
    child interpreter with the tree on ``PYTHONPATH``, which is exactly how the
    controller is given its snapshot -- a check inside this process would be
    answered by whatever is installed here instead.
    """
    tree = fixture_tree(tmp_path)
    probe = ("import json;from importlib import metadata;"
             "eps=metadata.entry_points();"
             "sel=eps.select(group='fx.setups') if hasattr(eps,'select') else eps.get('fx.setups',());"
             "print(json.dumps(sorted(e.name for e in sel)))")

    def ask():
        env = {**os.environ, "PYTHONPATH": str(tree / "src")}
        done = subprocess.run([sys.executable, "-c", probe], check=True, capture_output=True,
                              text=True, env=env)
        return json.loads(done.stdout)

    assert ask() == []
    written = snapshot_metadata.write(tree)
    assert sorted(written) == ["src/fixturedist.egg-info/PKG-INFO",
                               "src/fixturedist.egg-info/entry_points.txt",
                               "src/fixturedist.egg-info/top_level.txt"]
    assert ask() == ["configured"]
    assert (tree / "src/fixturedist.egg-info/top_level.txt").read_text(encoding="utf-8") == "fxpkg\n"


def test_metadata_for_a_distribution_that_is_gone_is_reported(tmp_path):
    """Deleting a distribution leaves its generated metadata, and entry points load from it.

    ``differences`` only walks what the tree expects, so the check printed N/N and
    exited 0 while the tree still held an ``entry_points.txt`` naming a
    distribution that no longer exists -- and that file is exactly what
    ``importlib.metadata`` resolves a plugin name out of.
    """
    tree = fixture_tree(tmp_path)
    snapshot_metadata.write(tree)
    assert snapshot_metadata.orphan_metadata(tree) == []
    assert snapshot_metadata.main([str(tree), "--check"]) == 0
    gone = tree / "src/removeddist.egg-info"
    gone.mkdir()
    (gone / "entry_points.txt").write_text("[fx.setups]" + chr(10) + "bogus = nowhere:Nothing" + chr(10),
                                           encoding="utf-8")
    assert snapshot_metadata.orphan_metadata(tree) == ["src/removeddist.egg-info"]
    assert snapshot_metadata.main([str(tree), "--check"]) == 1
    # An extra file inside a live distribution's own metadata is what an editable
    # install leaves behind, and is not reported: refusing that would make the
    # check unusable on any machine that has one.
    (tree / "src/fixturedist.egg-info/SOURCES.txt").write_text("", encoding="utf-8")
    assert snapshot_metadata.orphan_metadata(tree) == ["src/removeddist.egg-info"]


def test_writing_is_idempotent_and_a_hand_edited_file_is_reported_as_differing(tmp_path):
    tree = fixture_tree(tmp_path)
    assert snapshot_metadata.write(tree)
    before = {path: (tree / path).stat().st_mtime_ns for path in snapshot_metadata.generated_files(tree)}
    assert snapshot_metadata.write(tree) == []
    assert snapshot_metadata.differences(tree) == []
    assert {path: (tree / path).stat().st_mtime_ns for path in before} == before
    entries = tree / "src/fixturedist.egg-info/entry_points.txt"
    entries.write_text(entries.read_text(encoding="utf-8") + "sneaked = fxpkg.setups:Configured\n",
                       encoding="utf-8")
    assert snapshot_metadata.differences(tree) == [("src/fixturedist.egg-info/entry_points.txt", "differs")]
    (tree / "src/fixturedist.egg-info/PKG-INFO").unlink()
    assert ("src/fixturedist.egg-info/PKG-INFO", "absent") in snapshot_metadata.differences(tree)


def test_a_tree_that_declares_no_distribution_generates_nothing(tmp_path):
    """No ``pyproject.toml``, no expectation -- so an egg-info there is an addition.

    ``verify_snapshot`` subtracts the generated set from what it finds. If this
    returned a guess for a tree it cannot read, a hand-written egg-info in such
    a tree would stop being reported.
    """
    bare = tmp_path / "bare"
    (bare / "src").mkdir(parents=True)
    assert snapshot_metadata.generated_files(bare) == {}
    (bare / "pyproject.toml").write_text('[project]\nname = "x"\n', encoding="utf-8")
    assert snapshot_metadata.generated_files(bare) == {}  # declared without a version


def test_this_checkout_carries_the_metadata_its_own_pyproject_generates():
    """A worktree with none of this fails roughly ninety tests on entry points.

    ``python -m multivac_rsi.snapshot_metadata`` is what makes a fresh checkout
    runnable. The ``pip wheel`` line that used to be the remedy still works
    here with build isolation on -- what fails silently, building
    ``UNKNOWN-0.0.0`` with no egg-info and exit status 0, is
    ``--no-build-isolation`` against a setuptools older than ``[project]``. The
    reason this is not a build is ``verify_snapshot``: it has to recompute
    these bytes on a read-only snapshot, offline, at launch time.

    If this assertion ever fails, the suite running at all is luck.

    ``shortfalls`` rather than ``differences``: this checkout is built by
    setuptools, so its ``PKG-INFO`` is the rich one and will never equal this
    module's minimum. What has to hold is that nothing is missing, that
    ``entry_points.txt`` is exactly what the pyproject declares, and that the
    name and version entries are attributed to still agree.
    """
    assert snapshot_metadata.shortfalls(ROOT) == []


def test_a_richer_pkg_info_is_a_difference_but_not_a_shortfall(tmp_path):
    """The distinction the checkout test rests on, in both directions.

    ``verify_snapshot`` still has to report a ``PKG-INFO`` it did not write --
    that is how a hand-doctored snapshot was caught in the first place -- so
    ``differences`` stays byte-exact. Only the runnability question forgives
    the richer file, and a file naming some *other* distribution is forgiven
    by neither.
    """
    tree = tmp_path / "tree"
    (tree / "src").mkdir(parents=True)
    (tree / "pyproject.toml").write_text(
        (ROOT / "pyproject.toml").read_text(encoding="utf-8"), encoding="utf-8")
    expected = snapshot_metadata.generated_files(tree)
    assert expected, "the copied pyproject declares a distribution"
    snapshot_metadata.write(tree)
    assert snapshot_metadata.differences(tree) == []
    assert snapshot_metadata.shortfalls(tree) == []

    pkg_info = next(tree / name for name in expected if name.endswith("PKG-INFO"))
    minimum = pkg_info.read_bytes()
    name, version = snapshot_metadata.distribution_identity(minimum)
    assert name and version

    # Setuptools' shape: same identity, much more of it.
    pkg_info.write_bytes(
        b"Metadata-Version: 2.4\nName: " + name.encode() + b"\nVersion: "
        + version.encode() + b"\nSummary: anything\nRequires-Dist: tzdata\n"
        b"\nA long description, which may itself contain\nName: not-a-header\n")
    assert snapshot_metadata.differences(tree) == [
        (pkg_info.relative_to(tree).as_posix(), "differs")]
    assert snapshot_metadata.shortfalls(tree) == []

    # A different distribution is not forgiven.
    pkg_info.write_bytes(b"Metadata-Version: 2.1\nName: somethingelse\nVersion: "
                         + version.encode() + b"\n")
    assert snapshot_metadata.shortfalls(tree) == [
        (pkg_info.relative_to(tree).as_posix(), "names a different distribution")]

    # And an entry-point file that differs is never forgiven, because that one
    # is what the controller reads.
    pkg_info.write_bytes(minimum)
    entry_points = next(tree / n for n in expected if n.endswith("entry_points.txt"))
    entry_points.write_bytes(entry_points.read_bytes() + b"\n[extra]\nx = y\n")
    assert snapshot_metadata.shortfalls(tree) == [
        (entry_points.relative_to(tree).as_posix(), "differs")]


def test_each_plugin_distribution_a_tree_carries_gets_its_own_metadata(tmp_path):
    """A snapshot has no installs, so every ``plugins/<dist>/pyproject.toml`` is
    a distribution whose metadata is generated beside the core's -- without
    naming any of them -- and a directory without a pyproject is not one."""
    tree = tmp_path / "tree"
    (tree / "src" / "multivac_rsi").mkdir(parents=True)
    (tree / "pyproject.toml").write_text(
        "[project]\nname = \"multivac-rsi\"\nversion = \"0.1.0\"\n", encoding="utf-8")
    plugin = tree / "plugins" / "someone-evals"
    (plugin / "lib" / "someone_evals").mkdir(parents=True)
    (plugin / "pyproject.toml").write_text(
        "[project]\nname = \"someone-evals\"\nversion = \"2.0\"\n\n"
        "[project.entry-points.\"multivac_rsi.task_evaluations\"]\n"
        "someone = \"someone_evals.x:Y [scorer]\"\n\n"
        "[tool.setuptools.packages.find]\nwhere = [\"lib\"]\n", encoding="utf-8")
    (tree / "plugins" / "not-a-distribution").mkdir()
    files = snapshot_metadata.generated_files(tree)
    assert "src/multivac_rsi.egg-info/PKG-INFO" in files
    entry_points = files["plugins/someone-evals/lib/someone_evals.egg-info/entry_points.txt"].decode("utf-8")
    assert "[multivac_rsi.task_evaluations]" in entry_points and "someone = someone_evals.x:Y [scorer]" in entry_points
    assert not any("not-a-distribution" in path for path in files)
    assert snapshot_metadata.write(tree)
    assert snapshot_metadata.shortfalls(tree) == []
