"""A structure's options are checked when it arrives, not when a lap raises them.

Two of the three two-layer colour-safety runs of 2026-11-24 were killed by
something their own declaration already knew:

* ``acc13h-1124a`` declared an operation at 22:52:03Z and was refused at
  22:53:32Z because the part it rewrites is a directory and its options did not
  say which file inside it to change. The only review a new definition gets --
  ``loop_op_reviewed``, rule ``opdef-path-scan`` -- scans for evaluator-side
  paths and looks at nothing else, so it passed.
* ``acc12g-1124a`` was handed a structure whose ``evolve`` offers one baseline
  plus six variants, and refused at 22:47:04Z by a level that takes four. No
  operation can read ``max_candidates``: it is in ``eval_levels`` and nowhere an
  operation or a layer can see.

Both are answerable at the boundary from the improvement object's parts and the
levels the run performs, and a refusal there costs the patch instead of the run.
The refusal path is the one already there for a stale patch: ``loop_patch_refused``,
the structure untouched, the run walking on.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from multivac_rsi.eval_levels import load_invocation_level
from multivac_rsi.improvement_object import (ObjectDeclaration, ObjectKind, ObjectPart,
                                             PartRole)
from multivac_rsi.loop_host import (batch_size_refusal, options_refusal, part_file_refusal)
from multivac_rsi.loop_structure import parse_declared_loop, require_total
from multivac_rsi.run_config import run_from_config
from test_loop_host import launch_config, total

FLASHRSI = 'evolve = multivac_rsi.loop_operations.flashrsi:evolve'
PACKAGE_OP = 'evolve = package:ops.py:mutate'


def solver_declaration():
    """One mutable part, named the way the colour-safety task names it."""
    return ObjectDeclaration(
        object_id='l0.solver', kind=ObjectKind.HARNESS, declared_by='task',
        parts=(ObjectPart(name='solver', role=PartRole.SOLVER, location='solver',
                          mutable=True),))


def directory_part(tmp_path):
    """The part shape acc13h and acc14o died on: a directory of two files."""
    root = tmp_path / 'object'
    (root / 'solver').mkdir(parents=True, exist_ok=True)
    (root / 'solver' / 'design.py').write_text('x = 1\n', encoding='utf-8')
    (root / 'solver' / 'run.sh').write_text('true\n', encoding='utf-8')
    return {'l0.solver': root}


def structure_of(plugin, options):
    return require_total(parse_declared_loop({
        'schema_version': 'multivac_rsi.loop_structure.v1',
        'positions': total({'change': [{'name': 'evolve', 'plugin': plugin,
                                        'options': dict(options),
                                        'outputs': ['candidate']}]})}))


def services_with(tmp_path, levels=None, declaration=True):
    return {'declaration': solver_declaration() if declaration else None,
            'object_roots': directory_part(tmp_path),
            'levels': dict(levels or {})}


def probe_level(max_candidates, name='probe'):
    return load_invocation_level({'name': name, 'openness': {'purpose': 'train'},
                                  'access': {'billed': False,
                                             'max_candidates': max_candidates},
                                  'receipt_root': name + '_evaluation'})


GATE = load_invocation_level({'name': 'gate', 'openness': {'purpose': 'gate'},
                              'access': {'billed': True, 'max_candidates': 1}})


# ----------------------------------------------- the file inside the part
def test_a_directory_part_with_no_file_option_is_refused(tmp_path):
    """acc13h's and acc14o's refusal, read off the declaration at the boundary."""
    reason = options_refusal(structure_of(FLASHRSI, {'part_role': 'solver'}),
                             services_with(tmp_path))
    assert reason is not None
    assert 'set options.file to one of design.py, run.sh' in reason
    # The operation is named: a patch is refused whole, and its author has to
    # know which operation to fix.
    assert reason.startswith('evolve (' + FLASHRSI + ')')


def test_a_file_option_that_leaves_the_part_is_refused(tmp_path):
    reason = options_refusal(structure_of(FLASHRSI, {'file': '../design.py'}),
                             services_with(tmp_path))
    assert reason is not None and 'options.file stays inside the part' in reason


def test_a_file_option_that_names_a_file_in_the_part_passes(tmp_path):
    assert options_refusal(structure_of(FLASHRSI, {'file': 'design.py'}),
                           services_with(tmp_path)) is None


def test_a_file_option_naming_nothing_in_the_part_is_refused(tmp_path):
    reason = options_refusal(structure_of(FLASHRSI, {'file': 'solve.py'}),
                             services_with(tmp_path))
    assert reason is not None and 'solve.py' in reason


def test_a_task_packages_own_operation_is_not_checked(tmp_path):
    """The stated limit of this check, pinned so it cannot be forgotten.

    The platform knows that its own operation modules reach
    ``part_edit.target_inside``. It does not know that of an operation out of a
    task package, and refusing a patch on a guess would refuse working ones.
    """
    assert options_refusal(structure_of(PACKAGE_OP, {'part_role': 'solver'}),
                           services_with(tmp_path)) is None


def test_a_run_with_no_improvement_object_is_not_checked_for_parts(tmp_path):
    assert options_refusal(structure_of(FLASHRSI, {'part_role': 'solver'}),
                           services_with(tmp_path, declaration=False)) is None


def test_the_refusal_comes_from_the_validator_the_lap_would_reach(tmp_path):
    """Not a copy of its rule: the same function, called with the same options.

    ``part_file_refusal`` locates the part the way the operation does and hands
    ``target_inside`` the options as given, so the boundary cannot come to a
    different answer than the lap. Only a refusal the patch's author can answer
    is returned -- one about the run's own setup is left for the lap to raise,
    which is what an empty declaration shows here.
    """
    roots = directory_part(tmp_path)
    assert part_file_refusal(solver_declaration(), roots, {}) is not None
    assert part_file_refusal(solver_declaration(), {}, {}) is None


# --------------------------------------------- the size of a candidate batch
def test_a_population_over_the_levels_cap_is_refused(tmp_path):
    """acc12g's refusal: one baseline plus six variants against a cap of four."""
    reason = options_refusal(structure_of(FLASHRSI, {'file': 'design.py', 'population': 6}),
                             services_with(tmp_path, {'gate': GATE, 'probe': probe_level(4)}))
    assert reason is not None
    assert "evaluates at most 4 candidate(s) per call, got 7" in reason


def test_a_population_that_fits_the_cap_passes(tmp_path):
    assert options_refusal(structure_of(FLASHRSI, {'file': 'design.py', 'population': 6}),
                           services_with(tmp_path, {'gate': GATE, 'probe': probe_level(7)})) is None


def test_the_default_population_is_what_an_unnamed_one_costs(tmp_path):
    """An operation that names no population is not assumed to offer one.

    ``flashrsi``'s default is 8, so a structure that leaves it out offers 9 --
    but that is the operation's reading of its own default, and this check does
    not stand in for it. What it refuses is a population it was given.
    """
    assert options_refusal(structure_of(FLASHRSI, {'file': 'design.py'}),
                           services_with(tmp_path, {'gate': GATE, 'probe': probe_level(4)})) is None


def test_a_level_that_cannot_be_identified_is_not_guessed(tmp_path):
    """Two unbilled levels and no ``evaluate_level``: nothing to check against."""
    levels = {'gate': GATE, 'probe': probe_level(4), 'screen': probe_level(4, name='screen')}
    assert options_refusal(structure_of(FLASHRSI, {'file': 'design.py', 'population': 6}),
                           services_with(tmp_path, levels)) is None


def test_a_named_level_is_the_one_checked_against(tmp_path):
    levels = {'gate': GATE, 'probe': probe_level(4), 'screen': probe_level(40, name='screen')}
    options = {'file': 'design.py', 'population': 6, 'evaluate_level': 'screen'}
    assert options_refusal(structure_of(FLASHRSI, options),
                           services_with(tmp_path, levels)) is None
    options['evaluate_level'] = 'probe'
    assert options_refusal(structure_of(FLASHRSI, options),
                           services_with(tmp_path, levels)) is not None


def test_a_population_that_is_not_a_number_is_refused(tmp_path):
    reason = batch_size_refusal({'population': 'six'}, {'probe': probe_level(40)})
    assert reason is not None and 'whole number' in reason


# ------------------------------------- the boundary refuses, the run goes on
def test_a_handed_structure_whose_batch_cannot_fit_is_refused_not_walked(
        tmp_path, monkeypatch):
    """The whole point, end to end: the patch is refused and the run survives.

    The layer above hands down, at round 2, a structure whose operation declares
    a population of six -- one baseline plus six variants, the shape
    ``flashrsi.evolve`` produces -- against a run that performs a probe level
    taking four. On 12f8d171 the structure is committed and the lap that runs it
    offers the batch, the broker refuses it and the run ends: that is
    acc12g-1124a. Here the patch is refused at the boundary, the run keeps the
    structure it was walking, and the reason is on the record for its author.
    """
    from tests.test_configured_loop_layer_boundary import handed

    refusing = handed({'change': [{'name': 'evolve',
                                   'plugin': 'evolve = package:ops.py:offer_seven',
                                   'options': {'population': 6},
                                   'outputs': ['candidate']}]},
                      version='v009', note='a batch of seven')
    ops = '''
def mutate_each_round(call):
    (call["workspace"] / "cand.txt").write_text(
        "candidate for round %d" % call["round"], encoding="utf-8")
    return {"candidate": {"path": "cand.txt", "changed_surface": "solver"}}


def offer_seven(call):
    """What a population of six costs: the baseline plus six variants."""
    names = []
    for index in range(7):
        name = "cand-%d.txt" % index
        (call["workspace"] / name).write_text(str(index), encoding="utf-8")
        names.append(name)
    call["evaluate"](candidates=names, level="probe")
    return {"candidate": {"path": names[0], "changed_surface": "solver"}}
'''
    config = launch_config(tmp_path, monkeypatch, {
        'invocation_levels': [{'name': 'probe', 'openness': {'purpose': 'train'},
                               'access': {'billed': False, 'max_candidates': 4},
                               'receipt_root': 'probe_evaluation'}],
        'loop': {'schema_version': 'multivac_rsi.loop_structure.v1', 'rounds': 2,
                 'positions': {'change': [
                     {'name': 'mutate',
                      'plugin': 'mutate = package:ops.py:mutate_each_round',
                      'outputs': ['candidate']}]}}})
    (tmp_path / 'package' / 'ops.py').write_text(ops, encoding='utf-8')
    monkeypatch.setattr('multivac_rsi.loop_host.await_the_layer_above',
                        lambda host, journal, round_: {'loop': refusing} if round_ == 1 else {})

    loop = run_from_config(config)['loop']

    assert loop['rounds_run'] == 2
    assert loop['stopped'] == ''
    # The replacement never became a version, so the run walked one structure.
    assert loop['structure_replacements'] == []
    assert loop['resolved_operations'] == ['mutate']
    summary = json.loads((Path(config.run_dir) / 'loop/summary.json')
                         .read_text(encoding='utf-8'))
    assert [row['kind'] for row in summary['structure_versions']] == ['compile']
    assert summary['failure'] is None

    rows = [json.loads(line) for line in
            (Path(config.run_dir) / 'monitor_trajectory.jsonl')
            .read_text(encoding='utf-8').splitlines() if line.strip()]
    refused = [row for row in rows if row.get('event') == 'loop_patch_refused']
    assert [(row['round'], row['code'], row['source']) for row in refused] == [
        (2, 'options', 'layer_above')]
    assert 'evaluates at most 4 candidate(s) per call, got 7' in refused[0]['reason']


# ------------------------- the structures the three dead runs actually wrote
#: Every structure version the three two-layer runs of 2026-11-24 walked, copied
#: out of their own ``loop/structures/``. Hand-built structures are what let the
#: first version of this check pass review while admitting one of the three
#: killers and refusing a structure that had completed two laps, so the cases
#: below are the runs' own files and the expectations are what each run did.
STRUCTURES = Path(__file__).parent / "data/loop_structures"

#: (file, what the arrival check must answer, why).
REPLAY = [
    ("acc12g-v0000.json", None,
     "gepa's five, every one naming its file: acc12g's launch structure, which "
     "completed a lap"),
    ("acc12g-v0001.json", "at most 4 candidate(s) per call, got 7",
     "acc12g's killer: the layer handed down evolve with population 6 against a "
     "cap of 4, and the lower run ended 22:47:04Z"),
    ("acc13h-v0000.json", None,
     "acc13h's launch structure: nine rsihub operations, four of them without a "
     "file because select, gate, record and reflect read none. It completed two "
     "laps, and the first version of this check refused it"),
    ("acc13h-v0001.json", None, "gepa's five, every one naming its file"),
    ("acc13h-v0002.json", "set options.file to one of design.py, run.sh",
     "acc13h's killer: sanitize_candidate, plugin 'script', options {definition} "
     "and no file. A declared operation's plugin is a bare registered name, so a "
     "module-keyed check never saw it"),
    ("acc14o-v0000.json", None, "evolve with population 6 against a cap of 7"),
    ("acc14o-v0001.json", None, "gepa's five, every one naming its file"),
    ("acc14o-v0002.json", "set options.file to one of design.py, run.sh",
     "acc14o's killer: rsihub:analyze inserted with no options at all. The "
     "prompt operation beside it is not checked -- prompt hands back text, "
     "prompt_edit is the one that writes it into the part"),
]

#: The cap each arm actually ran with, so the batch refusal is replayed at the
#: number that produced it rather than at a convenient one.
ARM_CAP = {"acc12g": 4, "acc13h": 4, "acc14o": 7}


def replayed(name, tmp_path):
    """One real structure, against this task's real part shape."""
    from multivac_rsi.loop_structure import LoopStructure
    raw = json.loads((STRUCTURES / name).read_text(encoding="utf-8"))
    structure = LoopStructure.from_dict(raw)
    cap = ARM_CAP[name.split("-")[0]]
    services = services_with(tmp_path, {"gate": GATE, "probe": probe_level(cap)})
    return options_refusal(structure, services)


@pytest.mark.parametrize("name,expected,why", REPLAY, ids=[row[0] for row in REPLAY])
def test_the_arrival_check_against_the_structures_those_runs_walked(
        name, expected, why, tmp_path):
    reason = replayed(name, tmp_path)
    if expected is None:
        assert reason is None, "%s: %s\nrefused with: %s" % (name, why, reason)
    else:
        assert reason is not None, "%s: %s" % (name, why)
        assert expected in reason, "%s: %s\ngot: %s" % (name, why, reason)


def test_each_killer_is_refused_and_each_structure_that_ran_is_admitted(tmp_path):
    """The same eight files as one statement, so a half-fixed check cannot pass.

    Two of the three killers were refused before this; the count is what says so.
    """
    verdicts = {name: replayed(name, tmp_path) for name, _expected, _why in REPLAY}
    refused = {name for name, reason in verdicts.items() if reason}
    assert refused == {"acc12g-v0001.json", "acc13h-v0002.json", "acc14o-v0002.json"}


# ------------------------------- the set is derived, not read off the source
def test_the_part_file_operations_are_the_ones_that_reach_the_validator():
    """Re-derive the set and refuse a difference.

    The set names the registered operations that must be told which file inside
    the part to rewrite. It is derived here the way it was derived to begin with
    -- a per-module call graph of the functions that reach part_edit's file-level
    entry points -- so an operation that starts editing a part file cannot stay
    out of the set, and one that stops cannot stay in. A module-keyed check was
    wrong in both directions at once; a hand-kept list of operations would rot
    in the same two directions more quietly.
    """
    import ast
    from multivac_rsi.loop_operations import PART_FILE_OPERATIONS, REGISTERED_OPERATIONS

    seeds = {"target_inside", "read_target", "full_target_text", "stage_candidate"}
    root = Path(__file__).resolve().parents[1] / "src"

    def reaching(path):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        calls = {}
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                names = set()
                for inner in ast.walk(node):
                    if isinstance(inner, ast.Call):
                        func = inner.func
                        if isinstance(func, ast.Name):
                            names.add(func.id)
                        elif isinstance(func, ast.Attribute):
                            names.add(func.attr)
                calls[node.name] = names
        reach = {name for name, names in calls.items() if names & seeds}
        changed = True
        while changed:
            changed = False
            for name, names in calls.items():
                if name not in reach and names & reach:
                    reach.add(name)
                    changed = True
        return reach

    derived = set()
    for registered, reference in REGISTERED_OPERATIONS.items():
        module, _, attr = reference.partition(":")
        path = root / (module.replace(".", "/") + ".py")
        assert path.exists(), reference
        if attr in reaching(path):
            derived.add(registered)
    assert derived == set(PART_FILE_OPERATIONS), {
        "reach the validator but are not in the set": sorted(derived - set(PART_FILE_OPERATIONS)),
        "are in the set but reach nothing": sorted(set(PART_FILE_OPERATIONS) - derived)}


@pytest.mark.parametrize("plugin,expected", [
    ("script", "script"),
    ("prompt", "prompt"),
    ("sanitize = script", "script"),
    ("evolve = multivac_rsi.loop_operations.flashrsi:evolve", "flashrsi.evolve"),
    ("select = multivac_rsi.loop_operations.rsihub:select", "rsihub.select"),
    ("mutate = package:ops.py:mutate", None),
    ("", None),
])
def test_a_plugin_selection_resolves_to_the_name_the_registry_knows(plugin, expected):
    """Both spellings a real structure carries, and the one that is not ours.

    The declared operations in acc13h-v0002 and acc14o-v0002 are the bare words
    ``script`` and ``prompt``; everything a configuration writes is
    ``label = module:attr``. A task package's operation resolves to nothing,
    which is what keeps it out of a check the platform cannot answer for it.
    """
    from multivac_rsi.loop_operations import registered_operation
    assert registered_operation(plugin) == expected


def test_an_operation_that_reads_no_part_file_is_not_asked_for_one(tmp_path):
    """The four rsihub operations the first version of this check refused."""
    for name in ("select", "gate", "record", "reflect"):
        plugin = "%s = multivac_rsi.loop_operations.rsihub:%s" % (name, name)
        assert options_refusal(structure_of(plugin, {}), services_with(tmp_path)) is None
