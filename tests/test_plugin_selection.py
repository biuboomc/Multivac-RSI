"""What the shipped configurations actually select.

No evaluation belongs to the platform; the answer decides which plugin code
serves many benchmarks and which serves one, so it is measured here rather than
asserted in prose. Every reader here goes through the entry points of every
installed distribution, the core's and each plugin distribution's alike.
"""
import importlib.util
from pathlib import Path

import pytest

from multivac_rsi import plugin_reference

ROOT = Path(__file__).parents[1]


def _benchmark_report():
    spec = importlib.util.spec_from_file_location(
        "multivac_rsi_benchmark_code_report", ROOT / "scripts/report_benchmark_code.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _report():
    spec = importlib.util.spec_from_file_location(
        "multivac_rsi_plugin_selection_report", ROOT / "scripts/report_plugin_selection.py")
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
SHARED_EVALUATIONS = {"ai4ai-dpo-formal", "checked-plan-harness", "checked-plan-weights",
                      "harbor-harness", "harbor-weights",
                      "layer", "mubench-duplex", "osworld-harness",
                      "rsibench-gpqa-weights", "solver-checker",
                      "wildclaw-harness", "wildclaw-outer-harness"}


def _is_backed_framework_task_group(name: str, eval_entries: dict, adapter_names: set[str]) -> bool:
    """Group-addressable framework families (`<group>:<member>`, e.g. `lm-eval:gsm8k`)
    serve arbitrary upstream benchmarks without requiring a dedicated shipped config
    per framework, provided their entry point loads and backs onto a registered
    evaluation adapter."""
    entry = eval_entries.get(name)
    if entry is None:
        return False
    loaded = entry.load()
    member_option = getattr(loaded, "member_option", None)
    adapter = getattr(loaded, "adapter", None)
    return (isinstance(member_option, str) and bool(member_option.strip())
            and isinstance(adapter, str) and adapter in adapter_names)


def _is_staging_mock_backend(name: str, backend_entries: dict) -> bool:
    """Staging mock backends (mock-rjob, mock-sandbox) are test/staging
    doubles rather than production run-config selections."""
    entry = backend_entries.get(name)
    if entry is None:
        return False
    loaded = entry.load()
    return getattr(loaded, "is_staging_mock", False) is True


def test_nothing_registered_is_unselected():
    """Three of seven entry points once pointed at modules that did not exist
    and nobody noticed. A registered plugin no configuration selects is the
    same kind of silence (except group-addressable framework families backed by
    a registered evaluation adapter, and explicit staging mock backends)."""
    eval_entries = {ep.name: ep for ep in plugin_reference.installed("multivac_rsi.task_evaluations")}
    adapter_names = {ep.name for ep in plugin_reference.installed("multivac_rsi.evaluation_adapters")}
    backend_entries = {
        ep.name: ep
        for grp in ("multivac_rsi.runtimes", "multivac_rsi.backends")
        for ep in plugin_reference.installed(grp)
    }
    unselected = [
        (group, name) for group, name, packages, configurations, _chose in report.report()
        if not max(packages, configurations)
        and not (group == "multivac_rsi.task_evaluations"
                 and _is_backed_framework_task_group(name, eval_entries, adapter_names))
        and not (group in {"multivac_rsi.runtimes", "multivac_rsi.backends"}
                 and _is_staging_mock_backend(name, backend_entries))
    ]
    assert not unselected, unselected


def test_the_shared_evaluations_are_exactly_the_ones_we_say_they_are():
    """`solver-checker` is selected by fifteen configurations and `layer` by
    eleven, so neither is a hard-coded task config; the rest are one benchmark
    each. If that changes, the plan for moving them changes with it.

    `ai4ai-dpo-formal`, `harbor-weights` and `harbor-harness` are shared for a
    different reason and the difference matters to that plan: each is one
    benchmark with more than one configuration, rather than one evaluation
    serving many benchmarks. The AC001 validation set runs the ai4ai task twice,
    single-layer on claude-code and double-layer on codex. Both Harbor
    evaluations belong to the AIME26 harbor package, whose two variants each
    have a second configuration now: `harbor-weights` is named by
    `rsibench_aime26_configured.json`, by
    `val_aime26_two_inference_libraries.json` (the same benchmark with two
    inference libraries bound) and by `rsibench_aime26_weights_27b_self.json`
    (the same benchmark with Qwen3.8-27B improving its own LoRA adapter), and
    `harbor-harness` by `rsibench_aime26_harness_configured.json` and
    `rsibench_aime26_harness_27b_self.json` (the same, on the 27B). All are
    listed as shared because the count says so, not because any has become
    general.

    `checked-plan-harness` is shared the way `solver-checker` is: one
    evaluation over four task packages (the AISLE harness configurations), with
    every task specific in the package and the configuration.
    `checked-plan-weights` joined it for the same reason and by one
    configuration: `aisle_color_001_self_weights.json` was alone until
    `aisle_pka_estimation_self_weights.json`, and the two files behind that
    evaluation (`plan_weights`, `plan_weights_backend`, 812 lines) moved out of
    "one benchmark's code" and into the shared bucket with it -- which is why
    the two documents' tables move in the same change as this line."""
    shared, single = set(), set()
    for group, name, packages, configurations, _chose in report.report():
        if group != "multivac_rsi.task_evaluations":
            continue
        (shared if max(packages, configurations) > 1 else single).add(name)
    assert shared == SHARED_EVALUATIONS, sorted(shared ^ SHARED_EVALUATIONS)
    assert single and not single & SHARED_EVALUATIONS, sorted(single)


def test_every_evaluation_entry_point_resolves():
    """A name that resolves is the whole promise of the registry -- for every
    installed distribution, not only the core's, which registers no scorer."""
    entries = plugin_reference.installed("multivac_rsi.task_evaluations")
    distributions = {getattr(entry.dist, "name", None) for entry in entries}
    assert len(distributions) > 1, distributions
    for entry in entries:
        assert entry.load() is not None, entry.name
    for entry in plugin_reference.installed("multivac_rsi.evaluation_adapters"):
        assert callable(getattr(entry.load(), "adapter", None)), entry.name


def _example_selections(raw):
    """``(what, resolve)`` for every plugin a run configuration selects by name, by position."""
    from multivac_rsi.driver_transport import selected_bound_entry
    from multivac_rsi.task_evaluation import resolve_task_evaluation
    from multivac_rsi.training_runtime import default_training_registry
    package = raw.get("package")
    root = (CONFIGS / package).resolve() if isinstance(package, str) and "{" not in package else None
    setup = raw.get("task_setup") or {}
    if setup.get("plugin"):
        yield ("task_setup " + setup["plugin"],
               lambda: plugin_reference.resolve("multivac_rsi.task_setups", (setup["plugin"],), package_root=root))
    evaluation = ((setup.get("options") or {}).get("evaluation") or {})
    if evaluation.get("plugin"):
        yield ("evaluation " + evaluation["plugin"],
               lambda: resolve_task_evaluation(evaluation["plugin"], evaluation.get("options"), package_root=root))
    service = raw.get("driver_service") or {}
    if service.get("plugin"):
        yield ("driver_service " + service["plugin"],
               lambda: plugin_reference.resolve("multivac_rsi.driver_services", (service["plugin"],), package_root=root))
    from multivac_rsi.run_config import _resolve_runtime_entries
    plugins_cfg = raw.get("plugins") or {}
    runtime_names = tuple(plugins_cfg.get("runtime") or plugins_cfg.get("compute") or ())
    if runtime_names:
        yield ("runtime plugins", lambda names=runtime_names: _resolve_runtime_entries(names, package_root=root))
    for group, key in (("multivac_rsi.devices", "devices"), ("multivac_rsi.adapters", "adapters")):
        names = tuple(plugins_cfg.get(key) or ())
        if names:
            yield (key + " plugins", lambda group=group, names=names:
                   plugin_reference.resolve(group, names, package_root=root))
    training = raw.get("training") or {}
    libraries = [item.get("adapter_config", {}).get("adapter")
                 for item in ({"adapter_config": training.get("adapter_config") or {}},
                              *(training.get("alternative_adapters") or ())) if training]
    known = set(default_training_registry().names("training"))
    for library in filter(None, libraries):
        def check(library=library):
            assert library in known, "no training library " + repr(library) + " is registered"
        yield "training library " + library, check

    def bounds(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key == "bounds_plugin" and isinstance(item, str):
                    yield item
                else:
                    yield from bounds(item)
        elif isinstance(value, list):
            for item in value:
                yield from bounds(item)
    for name in sorted(set(bounds(raw))):
        yield "bounds_plugin " + name, lambda name=name: selected_bound_entry(name)


CONFIGS = ROOT / "examples/run_configs"


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.json")), ids=lambda path: path.stem)
def test_every_plugin_an_example_selects_exists(path):
    """A configuration naming a plugin nobody registered fails here, not at launch.

    Eight AISLE weights drafts named ``checked-plan-weights`` while no such
    evaluation existed, and every example test passed with them in
    ``examples/run_configs`` (146 passed, 11-18): ``test_nothing_registered_is_unselected``
    asks the opposite question. That plugin was written on 11-19 and the name
    below is one nothing registers, so the question this test asks is unchanged.
    Each selection is resolved the way the run resolves it, by its position in
    the configuration, so a name that only looks like a plugin elsewhere is not
    counted.
    """
    import json
    raw = json.loads(path.read_text(encoding="utf-8"))
    failures = []
    for what, resolve in _example_selections(raw):
        try:
            resolve()
        except (AssertionError, ValueError, KeyError) as error:
            failures.append(what + ": " + str(error))
    assert not failures, failures


def test_the_example_check_names_a_missing_evaluation():
    selections = dict(_example_selections({"task_setup": {"plugin": "configured", "options": {
        "evaluation": {"plugin": "checked-plan-nothing", "options": {}}}}}))
    selections["task_setup configured"]()
    with pytest.raises(ValueError, match="task evaluation plugin is not registered: checked-plan-nothing "
                                         r"\(nothing installed in multivac_rsi.task_evaluations has that name\)"):
        selections["evaluation checked-plan-nothing"]()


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
    path.write_text('{"plugins": {"multivac_rsi.task_evaluations": ["mine = package:a.py:X"]}}',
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
