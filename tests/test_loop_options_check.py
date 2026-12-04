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

FLASHRSI = 'flashrsi.evolve'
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
    import importlib.util
    from multivac_rsi.loop_operations import (
        PART_FILE_OPERATIONS,
        REGISTERED_OPERATIONS,
        part_file_operations,
        registered_operations,
    )

    seeds = {"target_inside", "read_target", "full_target_text", "stage_candidate"}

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

    def derive_for(table):
        derived = set()
        for registered, reference in table.items():
            module, _, attr = reference.partition(":")
            spec = importlib.util.find_spec(module)
            assert spec is not None and spec.origin is not None, reference
            path = Path(spec.origin)
            assert path.exists(), reference
            if attr in reaching(path):
                derived.add(registered)
        return derived

    core_derived = derive_for(REGISTERED_OPERATIONS)
    assert core_derived == set(PART_FILE_OPERATIONS), {
        "reach the validator but are not in core set": sorted(core_derived - set(PART_FILE_OPERATIONS)),
        "are in core set but reach nothing": sorted(set(PART_FILE_OPERATIONS) - core_derived)}

    all_ops = registered_operations()
    all_part_file = part_file_operations()
    assert set(REGISTERED_OPERATIONS) < set(all_ops)
    assert set(PART_FILE_OPERATIONS) < set(all_part_file)
    all_derived = derive_for(all_ops)
    assert all_derived == set(all_part_file), {
        "reach the validator but lack [part_file]": sorted(all_derived - set(all_part_file)),
        "declare [part_file] but reach nothing": sorted(set(all_part_file) - all_derived)}

@pytest.mark.parametrize("plugin,expected", [
    ("script", "script"),
    ("prompt", "prompt"),
    ("sanitize = script", "script"),
    ("flashrsi.evolve", "flashrsi.evolve"),
    ("rsihub.select", "rsihub.select"),
    ("evolve = multivac_rsi_algo_flashrsi.operations:evolve", "flashrsi.evolve"),
    ("select = multivac_rsi_algo_rsihub.operations:select", "rsihub.select"),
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
        plugin = "rsihub.%s" % name
        assert options_refusal(structure_of(plugin, {}), services_with(tmp_path)) is None


# ------------------------------------- the operator's patch, the same arrival
#: An operation that writes a candidate and asks for nothing, so that what ends
#: these runs is the arrival check and never the lap.
QUIET_OPS = '''
def mutate_each_round(call):
    (call["workspace"] / "cand.txt").write_text(
        "candidate for round %d" % call["round"], encoding="utf-8")
    return {"candidate": {"path": "cand.txt", "changed_surface": "solver"}}
'''


def operator_queued(tmp_path, monkeypatch, population, *, rounds=2):
    """A configured run whose operator queues one patch before round 2.

    ``multivac-rsi run patch-loop`` writes into ``loop/patches/inbox``; the run
    picks it up at the next boundary, which is the third place a structure
    arrives and the one the review found unguarded -- its mutation (the check
    deleted) left 411 tests passing, and the smoke pre-registration drives the
    refusal path through this very channel.
    """
    from multivac_rsi.loop_patch import StructureChain, queue_operator_patch

    config = launch_config(tmp_path, monkeypatch, {
        'invocation_levels': [{'name': 'probe', 'openness': {'purpose': 'train'},
                               'access': {'billed': False, 'max_candidates': 4},
                               'receipt_root': 'probe_evaluation'}],
        'loop': {'schema_version': 'multivac_rsi.loop_structure.v1', 'rounds': rounds,
                 'positions': {'change': [
                     {'name': 'mutate',
                      'plugin': 'mutate = package:ops.py:mutate_each_round',
                      'outputs': ['candidate']}]}}})
    (tmp_path / 'package' / 'ops.py').write_text(QUIET_OPS, encoding='utf-8')

    def queue(host, journal, round_):
        if round_ == 1:
            chain = StructureChain(Path(host.run_dir) / 'loop/structures')
            queue_operator_patch(Path(host.run_dir) / 'loop', {
                'schema_version': 'multivac_rsi.loop_patch.v1',
                'base_version': chain.current()['digest'],
                'ops': [{'op': 'set_options', 'at': 'change:mutate',
                         'merge': {'population': population}}]})
        return {}

    monkeypatch.setattr('multivac_rsi.loop_host.await_the_layer_above', queue)
    report = run_from_config(config)
    rows = [json.loads(line) for line in
            (Path(config.run_dir) / 'monitor_trajectory.jsonl')
            .read_text(encoding='utf-8').splitlines() if line.strip()]
    return config, report['loop'], rows


def test_an_operator_patch_whose_batch_cannot_fit_is_refused_not_walked(
        tmp_path, monkeypatch):
    """A patch out of the operator's hand gets the arrival check too.

    A population of six is a batch of seven against this run's cap of four --
    acc12g-1124a's shape, arriving through the other door. The patch is refused,
    the run keeps walking the structure it had, and the outcome is filed beside
    the patch so the operator is answered.
    """
    config, loop, rows = operator_queued(tmp_path, monkeypatch, 6)

    assert loop['rounds_run'] == 2
    assert loop['stopped'] == ''
    refused = [row for row in rows if row.get('event') == 'loop_patch_refused']
    assert [(row['round'], row['code'], row['source']) for row in refused] == [
        (2, 'options', 'operator')]
    assert 'evaluates at most 4 candidate(s) per call, got 7' in refused[0]['reason']
    # The structure is untouched: one version, and its options are the launch's.
    summary = json.loads((Path(config.run_dir) / 'loop/summary.json')
                         .read_text(encoding='utf-8'))
    assert [row['kind'] for row in summary['structure_versions']] == ['compile']
    assert summary['failure'] is None
    assert [row for row in rows if row.get('event') == 'loop_structure_patched'] == []
    # Filed, not deleted, with the reason the operator has to read.
    outcomes = sorted((Path(config.run_dir) / 'loop/patches/refused').glob('*.outcome.json'))
    assert len(outcomes) == 1
    outcome = json.loads(outcomes[0].read_text(encoding='utf-8'))
    assert outcome['code'] == 'options' and outcome['round'] == 2
    assert 'got 7' in outcome['reason']
    assert not list((Path(config.run_dir) / 'loop/patches/applied').glob('*.outcome.json'))


def test_an_operator_patch_whose_batch_fits_is_applied(tmp_path, monkeypatch):
    """The other half, on the same channel: the check admits what fits.

    Without this a check that refused every arriving patch would pass the test
    above, and the operator channel would be shut rather than guarded. Three
    variants plus the baseline is four, which is the cap exactly.
    """
    config, loop, rows = operator_queued(tmp_path, monkeypatch, 3)

    assert loop['rounds_run'] == 2
    assert [row for row in rows if row.get('event') == 'loop_patch_refused'] == []
    patched = [row for row in rows if row.get('event') == 'loop_structure_patched']
    assert [(row['author'], row['version']) for row in patched] == [('operator', 'v0001')]
    from multivac_rsi.loop_patch import StructureChain
    chain = StructureChain(Path(config.run_dir) / 'loop/structures')
    assert chain.structure('v0001').operation_at('change', 0).options['population'] == 3
    assert len(list((Path(config.run_dir) / 'loop/patches/applied')
                    .glob('*.outcome.json'))) == 1


# ------------------------------- the level a script would evaluate at
def definition(**rest):
    """An op definition as ``loop/opdefs`` stores one, narrowed to what is read."""
    row = {'kind': 'script', 'name': 'probe_it', 'outputs': ['candidate'],
           'max_evaluations': 2}
    row.update(rest)
    return row


def resolving(ref, row):
    from multivac_rsi.loop_host import stored_definition
    return stored_definition(None, {ref: row})


SCRIPT_REF = 'probe_it@sha256:' + '7' * 64


def script_options(**rest):
    options = {'definition': SCRIPT_REF, 'file': 'design.py'}
    options.update(rest)
    return options


def test_a_level_the_run_does_not_perform_is_refused_on_arrival(tmp_path):
    """``declared._unbilled``'s first refusal, a round earlier.

    The lap refuses it and the lap is what FIX-1 now survives -- but on an
    ``until_stop`` lower every later lap refuses the same way, which is the
    spin the bound had to be invented for. Refusing the patch instead costs the
    run nothing.
    """
    from multivac_rsi.loop_host import options_refusal
    structure = structure_of('script', script_options(evaluate_level='rehearsal'))
    reason = options_refusal(structure, services_with(tmp_path, {'gate': GATE,
                                                                 'probe': probe_level(4)}),
                             resolving(SCRIPT_REF, definition()))
    assert reason is not None
    assert "evaluate_level 'rehearsal' is not a level this run performs (gate, probe)" in reason


def test_a_billed_level_is_refused_on_arrival(tmp_path):
    """The second: a script's evaluations are not submissions.

    ``gate`` is the run's thirty. A script that evaluated there would spend them
    on its own search, and ``_unbilled`` has refused that at the lap all along.
    """
    from multivac_rsi.loop_host import options_refusal
    structure = structure_of('script', script_options(evaluate_level='gate'))
    reason = options_refusal(structure, services_with(tmp_path, {'gate': GATE,
                                                                 'probe': probe_level(4)}),
                             resolving(SCRIPT_REF, definition()))
    assert reason is not None and "is billed" in reason


def test_a_script_that_asks_for_evaluations_and_names_no_level_is_refused(tmp_path):
    """The third, and the one a structure reaches by saying nothing at all."""
    from multivac_rsi.loop_host import options_refusal
    structure = structure_of('script', script_options())
    reason = options_refusal(structure, services_with(tmp_path, {'probe': probe_level(4)}),
                             resolving(SCRIPT_REF, definition()))
    assert reason is not None and 'options.evaluate_level' in reason


def test_an_unbilled_level_the_run_performs_passes(tmp_path):
    """The admit side, so the check is a check and not a wall."""
    from multivac_rsi.loop_host import options_refusal
    structure = structure_of('script', script_options(evaluate_level='probe'))
    assert options_refusal(structure, services_with(tmp_path, {'gate': GATE,
                                                               'probe': probe_level(4)}),
                           resolving(SCRIPT_REF, definition())) is None


def test_a_script_that_asks_for_no_evaluations_is_not_asked_for_a_level(tmp_path):
    """Where the lap does not refuse, nor does the arrival.

    ``declared.script`` reaches ``_unbilled`` only when the definition declares
    ``max_evaluations > 0``. A definition that declares none never gets there,
    so a level it names -- or does not -- is nobody's business, and refusing it
    would be the part-file check's mistake over again.
    """
    from multivac_rsi.loop_host import options_refusal
    structure = structure_of('script', script_options(evaluate_level='rehearsal'))
    assert options_refusal(structure, services_with(tmp_path, {'probe': probe_level(4)}),
                           resolving(SCRIPT_REF, definition(max_evaluations=0))) is None


def test_a_definition_this_run_cannot_read_is_left_to_the_lap(tmp_path):
    """No definition, no claim: the lap refuses an unreadable reference itself.

    ``declared._definition`` is where a missing or tampered definition is
    refused, with its own words and its own recoverable marker. An arrival check
    that guessed here would refuse structures for a store it had not read.
    """
    from multivac_rsi.loop_host import options_refusal, stored_definition
    structure = structure_of('script', script_options(evaluate_level='rehearsal'))
    services = services_with(tmp_path, {'probe': probe_level(4)})
    assert options_refusal(structure, services, stored_definition(None)) is None
    assert options_refusal(structure, services) is None


def test_the_definitions_an_arriving_patch_carries_are_read_before_they_are_stored():
    """The resolver reads the patch's own definitions, then the run's store.

    A patch that inserts a script defines it in the same patch, and definitions
    are written to ``loop/opdefs`` only once the patch takes effect -- after
    this check. A resolver that read the store alone would see nothing for the
    one operation being inserted, which is the operation most likely to be
    wrong.
    """
    from multivac_rsi.loop_host import stored_definition

    class Store:
        def get(self, ref):
            if ref == 'stored@sha256:' + '1' * 64:
                return definition(name='stored')
            raise KeyError(ref)

    resolve = stored_definition(Store(), {SCRIPT_REF: definition(name='carried')})
    assert resolve(SCRIPT_REF)['name'] == 'carried'
    assert resolve('stored@sha256:' + '1' * 64)['name'] == 'stored'
    assert resolve('absent@sha256:' + '2' * 64) is None
    assert resolve(None) is None and resolve('') is None


def test_a_handed_structure_whose_level_is_billed_is_refused_at_the_boundary(
        tmp_path, monkeypatch):
    """The wiring, end to end: the layer hands one down and the run goes on.

    The definition arrives with the patch, which is why the resolver has to read
    it: ``store_definitions`` runs after this check, and only if the patch is
    admitted.
    """
    from tests.test_configured_loop_layer_boundary import handed

    release = handed({'change': [{'name': 'probe_it', 'plugin': 'script',
                                  'options': script_options(evaluate_level='gate'),
                                  'outputs': ['candidate']}]},
                     version='v009', note='a script evaluating at the gate')
    release['definitions'] = {SCRIPT_REF: definition()}
    config = launch_config(tmp_path, monkeypatch, {
        'invocation_levels': [{'name': 'probe', 'openness': {'purpose': 'train'},
                               'access': {'billed': False, 'max_candidates': 4},
                               'receipt_root': 'probe_evaluation'}],
        'loop': {'schema_version': 'multivac_rsi.loop_structure.v1', 'rounds': 2,
                 'positions': {'change': [
                     {'name': 'mutate',
                      'plugin': 'mutate = package:ops.py:mutate_each_round',
                      'outputs': ['candidate']}]}}})
    (tmp_path / 'package' / 'ops.py').write_text(QUIET_OPS, encoding='utf-8')
    monkeypatch.setattr('multivac_rsi.loop_host.await_the_layer_above',
                        lambda host, journal, round_: ({'loop': release}
                                                       if round_ == 1 else {}))

    loop = run_from_config(config)['loop']

    assert loop['rounds_run'] == 2 and loop['stopped'] == ''
    assert loop['structure_replacements'] == []
    rows = [json.loads(line) for line in
            (Path(config.run_dir) / 'monitor_trajectory.jsonl')
            .read_text(encoding='utf-8').splitlines() if line.strip()]
    refused = [row for row in rows if row.get('event') == 'loop_patch_refused']
    assert [(row['round'], row['code'], row['source']) for row in refused] == [
        (2, 'options', 'layer_above')]
    assert "is billed" in refused[0]['reason']
    # Refused before the definition was stored, so nothing was written for it.
    assert not list((Path(config.run_dir) / 'loop/opdefs').glob('**/*.json'))
