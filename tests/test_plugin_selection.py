"""What the shipped configurations actually select.

The answer decides what belongs to the platform and what is one benchmark's
code sitting in it, so it is measured here rather than asserted in prose.
"""
import importlib.util
from pathlib import Path

import pytest

from rsiplat import plugin_reference

ROOT = Path(__file__).parents[1]


def _report():
    spec = importlib.util.spec_from_file_location(
        "rsiplat_plugin_selection_report", ROOT / "scripts/report_plugin_selection.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


report = _report()

#: Evaluations more than one shipped configuration selects. These are platform
#: capabilities: moving one into a task package would either duplicate it per
#: package or break the containment rule, since a `package:` reference cannot
#: reach outside its own package.
SHARED_EVALUATIONS = {"layer", "rsibench-gpqa-weights", "solver-checker"}


def test_nothing_registered_is_unselected():
    """Three of seven entry points once pointed at modules that did not exist
    and nobody noticed. A registered plugin no configuration selects is the
    same kind of silence."""
    unselected = [(group, name) for group, name, count, _users in report.report() if not count]
    assert not unselected, unselected


def test_the_shared_evaluations_are_exactly_the_ones_we_say_they_are():
    """`solver-checker` is selected by fifteen configurations and `layer` by
    eleven, so neither is a hard-coded task config; the rest are one benchmark
    each. If that changes, the plan for moving them changes with it."""
    shared, single = set(), set()
    for group, name, count, _users in report.report():
        if group != "rsiplat.task_evaluations":
            continue
        (shared if count > 1 else single).add(name)
    assert shared == SHARED_EVALUATIONS, sorted(shared ^ SHARED_EVALUATIONS)
    assert single and not single & SHARED_EVALUATIONS, sorted(single)


def test_every_evaluation_entry_point_resolves():
    """A name that resolves is the whole promise of the registry."""
    for entry in plugin_reference.installed("rsiplat.task_evaluations"):
        assert entry.load() is not None, entry.name


@pytest.mark.parametrize("key", ["bounds_plugin", "plugin"])
def test_the_scanner_reads_the_keys_a_configuration_actually_uses(tmp_path, key):
    """The first version of this scanner knew only `plugin`, and reported three
    live plugins as unselected because driver bounds use `bounds_plugin`."""
    path = tmp_path / "config.json"
    path.write_text('{"a": {"' + key + '": "chosen-name"}}', encoding="utf-8")
    assert report.selected_names(path) == {"chosen-name"}


def test_a_configuration_assembled_in_python_still_counts():
    """One shipped configuration is built in Python, and the task setup it
    selects is otherwise invisible to a JSON-only scan."""
    found = report.selected_names(ROOT / "examples/minimal_agent_loop/prepare.py")
    assert "workspace-evaluation" in found


def test_a_selection_carrying_a_location_is_counted_by_name(tmp_path):
    """`name = package:...` selects `name`; the scanner must not read the whole
    string as the name."""
    path = tmp_path / "config.json"
    path.write_text('{"plugins": {"rsiplat.task_evaluations": ["mine = package:a.py:X"]}}',
                    encoding="utf-8")
    assert report.selected_names(path) == {"mine"}
