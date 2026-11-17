"""What the shipped configurations actually select.

No evaluation belongs to the platform; the answer decides which plugin code
serves many benchmarks and which serves one, so it is measured here rather than
asserted in prose. Every reader here goes through the entry points of every
installed distribution, the core's and each plugin distribution's alike.
"""
import importlib.util
from pathlib import Path

import pytest

from rsiplat import plugin_reference

ROOT = Path(__file__).parents[1]


def _benchmark_report():
    spec = importlib.util.spec_from_file_location(
        "rsiplat_benchmark_code_report", ROOT / "scripts/report_benchmark_code.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _report():
    spec = importlib.util.spec_from_file_location(
        "rsiplat_plugin_selection_report", ROOT / "scripts/report_plugin_selection.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


report = _report()

#: Evaluations more than one benchmark selects, counting a benchmark as a task
#: package or a run configuration belonging to none. These are shared plugin
#: capabilities: moving one into a task package would either duplicate it per
#: package or break the containment rule, since a `package:` reference cannot
#: reach outside its own package. Counting files instead gave the wrong answer
#: twice -- a benchmark names its own evaluation in several of its own files.
SHARED_EVALUATIONS = {"ai4ai-dpo-formal", "checked-plan-harness", "harbor-weights", "layer",
                      "rsibench-gpqa-weights", "solver-checker"}


def test_nothing_registered_is_unselected():
    """Three of seven entry points once pointed at modules that did not exist
    and nobody noticed. A registered plugin no configuration selects is the
    same kind of silence."""
    unselected = [(group, name) for group, name, packages, configurations, _chose
                  in report.report() if not max(packages, configurations)]
    assert not unselected, unselected


def test_the_shared_evaluations_are_exactly_the_ones_we_say_they_are():
    """`solver-checker` is selected by fifteen configurations and `layer` by
    eleven, so neither is a hard-coded task config; the rest are one benchmark
    each. If that changes, the plan for moving them changes with it.

    `ai4ai-dpo-formal` and `harbor-weights` are shared for a different reason
    and the difference matters to that plan: each is one benchmark selected by
    two configurations, rather than one evaluation serving many benchmarks. The
    AC001 validation set runs the ai4ai task twice, single-layer on claude-code
    and double-layer on codex; `harbor-weights` belongs to the AIME26 harbor
    package and is named by `rsibench_aime26_configured.json` and by
    `val_aime26_two_inference_libraries.json`, which is the same benchmark with
    two inference libraries bound. Both are listed as shared because the count
    says so, not because either has become general.

    `checked-plan-harness` is shared the way `solver-checker` is: one
    evaluation over four task packages (the AISLE harness configurations), with
    every task specific in the package and the configuration."""
    shared, single = set(), set()
    for group, name, packages, configurations, _chose in report.report():
        if group != "rsiplat.task_evaluations":
            continue
        (shared if max(packages, configurations) > 1 else single).add(name)
    assert shared == SHARED_EVALUATIONS, sorted(shared ^ SHARED_EVALUATIONS)
    assert single and not single & SHARED_EVALUATIONS, sorted(single)


def test_every_evaluation_entry_point_resolves():
    """A name that resolves is the whole promise of the registry -- for every
    installed distribution, not only the core's, which registers no scorer."""
    entries = plugin_reference.installed("rsiplat.task_evaluations")
    distributions = {getattr(entry.dist, "name", None) for entry in entries}
    assert len(distributions) > 1, distributions
    for entry in entries:
        assert entry.load() is not None, entry.name
    for entry in plugin_reference.installed("rsiplat.evaluation_adapters"):
        assert callable(getattr(entry.load(), "adapter", None)), entry.name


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


def test_a_benchmark_naming_its_own_evaluation_repeatedly_is_still_one_benchmark():
    """`godel_gpqa_drop` selects godel-solver in four of its own files. By files
    that is four users; by benchmarks it is one, which is the question."""
    files = report.users("godel-solver")
    packages, configurations = report.owners("godel-solver")
    assert len(files) > 2, sorted(files)
    assert packages == {"godel_gpqa_drop"}, sorted(packages)
    assert len(configurations) == 1, sorted(configurations)
    assert not report.is_shared("godel-solver")


def test_both_spellings_of_a_name_count_as_the_same_plugin():
    """A configuration writes `plugin: solver-checker` and `adapter:
    solver_checker` for the same thing."""
    assert "solver_checker" in report.spellings("solver-checker")
    assert "solver-checker" in report.spellings("solver_checker")
    assert report.is_shared("solver-checker")


def test_the_benchmark_code_report_accounts_for_every_file():
    """It once put 34 of 35 files into its buckets and said nothing, so the
    totals in two documents did not add up. The script reconciles now, and this
    fails if a file falls through."""
    benchmark = _benchmark_report()
    owners = benchmark.attribute()
    present = benchmark.plugin_files()
    assert present, "no plugin distribution modules found under plugins/"
    attributed = {benchmark.module_name(path) for path in present}
    assert set(owners) >= attributed, sorted(attributed - set(owners))
    # Every file lands in exactly one bucket: owned by one evaluation, by
    # several, or by none.
    for path in present:
        who = owners.get(benchmark.module_name(path)) or set()
        assert isinstance(who, set), path.name


def test_the_benchmark_code_report_exits_zero_while_it_reconciles(capsys):
    """The script returns 1 and prints MISMATCH if its totals disagree with the
    directory, so running it is the check."""
    benchmark = _benchmark_report()
    assert benchmark.main([]) == 0
    printed = capsys.readouterr().out
    assert "MISMATCH" not in printed
    assert "accounted for" in printed
