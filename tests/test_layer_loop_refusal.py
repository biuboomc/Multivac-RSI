"""An operation that refuses the inputs it was given costs the lap, not the run.

The three two-layer colour-safety formal runs of 2026-11-24 all died this way,
each on the first or second lap after the layer above rewrote the loop
structure, and each with one submission out of the thirty it was given:

* ``acc12g-1124a`` 22:47:04Z -- ``EvalBrokerError``, "level 'probe' evaluates at
  most 4 candidate(s) per call, got 7", one lap after ``loop_structure_replaced``
  handed down an ``evolve`` whose population the arm's own cap had no room for.
* ``acc13h-1124a`` 22:53:32Z -- ``DeclaredOpRefused``, "this part is a directory,
  so an operation has to be told which file inside it to rewrite; set
  options.file to one of design.py, run.sh", on an operation the upper had
  declared one minute earlier.
* ``acc14o-1124a`` 23:52:54Z -- ``PartEditRefused``, the same sentence, from a
  plugin operation the upper had inserted into the structure.

``multivac_rsi.loop_runner.LoopRunner.lap`` caught only :class:`StopLap`, so each
of these propagated to ``run_configured_loop``'s outer handler and ended the
whole lower run. The distinction this file pins is the one the loop already
makes for a refused candidate (``ac001-val-gepa-20261105a``): a refusal of this
lap's own inputs settles the lap, and the run goes on -- rolled back to the
structure that last completed a lap, with the refusal's own text handed to the
layer above, which is the only party that can fix what it wrote. Every one of
those three messages already contains its fix.

The guard in the other direction is tested too: a refusal that says the *run*
cannot edit parts at all (no improvement object declared) is not recoverable by
any later lap, and must still end the run.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.layer_link import LayerLink
from multivac_rsi.loop_operations.part_edit import PartEditRefused
from multivac_rsi.run_config import run_from_config
from test_loop_host import OPS, PROBE_LEVEL, launch_config

#: The part shape that killed acc13h and acc14o: a directory part, and an
#: operation that was not told which file inside it to rewrite. The refusal
#: comes from ``part_edit.target_inside`` itself rather than from a hand-built
#: exception, so the test pins the real validator and not the test's own idea
#: of one.
DIRECTORY_PART_OPS = OPS + '''
from multivac_rsi.loop_operations.part_edit import declaration_of, target_inside


def rewrite_a_directory_part(call):
    part = call["workspace"] / "part"
    part.mkdir(exist_ok=True)
    (part / "design.py").write_text("x = 1\\n", encoding="utf-8")
    (part / "run.sh").write_text("true\\n", encoding="utf-8")
    options = {} if call["round"] == 1 else {"file": "design.py"}
    target = target_inside({"options": options}, part)
    (call["workspace"] / "cand.txt").write_text("rewrote " + target, encoding="utf-8")
    return {"candidate": "cand.txt"}


def read_a_part_this_run_never_declared(call):
    declaration_of({})
    return {"candidate": "cand.txt"}


def mutate_each_round(call):
    """A different payload each lap: an identical one is refused by anti-cheat."""
    (call["workspace"] / "cand.txt").write_text(
        "candidate for round %d" % call["round"], encoding="utf-8")
    return {"candidate": {"path": "cand.txt", "changed_surface": "solver"}}


def probe_seven_against_a_cap_of_four(call):
    if call["round"] == 1:
        names = []
        for index in range(7):
            name = "batch-%d.txt" % index
            (call["workspace"] / name).write_text(str(index), encoding="utf-8")
            names.append(name)
        call["evaluate"](candidates=names, level="probe")
    (call["workspace"] / "cand.txt").write_text("after the refusal", encoding="utf-8")
    return {"candidate": "cand.txt"}
'''

CAPPED_PROBE = {**PROBE_LEVEL, 'access': {'billed': False, 'max_candidates': 4}}


def one_change_operation(name, rounds=2):
    return {'schema_version': 'multivac_rsi.loop_structure.v1',
            'rounds': rounds,
            'positions': {'change': [{'name': 'rewrite',
                                      'plugin': 'rewrite = package:ops.py:' + name,
                                      'outputs': ['candidate']}]}}


def configured(tmp_path, monkeypatch, name, rounds=2, extra=None):
    raw = {'loop': one_change_operation(name, rounds=rounds)}
    raw.update(extra or {})
    config = launch_config(tmp_path, monkeypatch, raw)
    (tmp_path / 'package' / 'ops.py').write_text(DIRECTORY_PART_OPS, encoding='utf-8')
    return config


def journal_rows(run_dir):
    text = (Path(run_dir) / 'monitor_trajectory.jsonl').read_text(encoding='utf-8')
    return [json.loads(line) for line in text.splitlines() if line.strip()]


# ------------------------------------- a refusal of this lap's own inputs
def test_an_operation_refusing_its_own_options_costs_the_lap_not_the_run(
        tmp_path, monkeypatch):
    """acc13h's and acc14o's death, as a lap that stops and a run that goes on.

    Round 1 asks ``target_inside`` without ``options.file`` on a directory part
    and is refused; round 2 asks with it and produces a candidate. Before this,
    the refusal left ``loop_runner.lap`` untouched, reached
    ``run_configured_loop``'s outer handler and ended the run with one lap on
    disk.
    """
    config = configured(tmp_path, monkeypatch, 'rewrite_a_directory_part')
    loop = run_from_config(config)['loop']

    assert loop['rounds_run'] == 2
    assert loop['stopped'] == ''
    summary = json.loads((Path(config.run_dir) / 'loop/summary.json')
                         .read_text(encoding='utf-8'))
    assert summary['failure'] is None
    assert loop['laps'][0]['refused'] is True
    assert 'set options.file to one of design.py, run.sh' in loop['laps'][0]['stopped']
    assert loop['laps'][1]['refused'] is False

    # Exactly one gate was spent: round 2's candidate, not round 1's absence.
    assert len(list((Path(config.run_dir) / 'heval/evaluation_runs').iterdir())) == 1

    rows = journal_rows(config.run_dir)
    refused = [row for row in rows if row.get('event') == 'loop_operation_refused']
    assert [row['round'] for row in refused] == [1]
    assert refused[0]['error_type'] == 'PartEditRefused'
    assert refused[0]['operation'] == 'rewrite'
    # The lap that ended is named, so a reader can see which position refused.
    assert refused[0]['step'].startswith('round/1/change')
    # Not the candidate-refusal row: a candidate was never staged.
    assert [row for row in rows if row.get('event') == 'loop_candidate_refused'] == []


def test_a_refusal_the_run_cannot_fix_still_ends_the_run(tmp_path, monkeypatch):
    """The guard in the other direction, and the reason this is per raise site.

    ``part_edit.declaration_of`` refuses because the run declared no improvement
    object. No later lap can change that, and a loop that keeps walking laps
    which cannot stage anything would spend its whole wall producing nothing. So
    this refusal stays fatal even though it is the same exception class as the
    recoverable one -- which is why the platform marks the *site*, not the type.

    Green before the fix as well as after: it is here to fail if the fix is ever
    widened to the whole class.
    """
    config = configured(tmp_path, monkeypatch, 'read_a_part_this_run_never_declared')
    with pytest.raises(PartEditRefused, match='declared no improvement object'):
        run_from_config(config)

    rows = journal_rows(config.run_dir)
    failed = [row for row in rows if row.get('event') == 'loop_operation_failed']
    assert [row['error_type'] for row in failed] == ['PartEditRefused']
    assert [row for row in rows if row.get('event') == 'loop_operation_refused'] == []


def test_a_candidate_batch_over_the_declared_cap_costs_the_lap_not_the_run(
        tmp_path, monkeypatch):
    """acc12g's death: seven candidates offered to a level that admits four.

    The cap is a real constraint and the call is still refused. What changes is
    that the refusal ends the lap rather than the run, because the operation can
    offer a smaller batch next lap -- and the layer above, told what the cap is,
    can size the structure it hands down.
    """
    config = configured(tmp_path, monkeypatch, 'probe_seven_against_a_cap_of_four',
                        extra={'invocation_levels': [CAPPED_PROBE]})
    loop = run_from_config(config)['loop']

    assert loop['rounds_run'] == 2
    assert loop['stopped'] == ''
    assert loop['laps'][0]['refused'] is True
    assert "at most 4 candidate(s) per call, got 7" in loop['laps'][0]['stopped']
    assert loop['laps'][1]['refused'] is False

    rows = journal_rows(config.run_dir)
    refused = [row for row in rows if row.get('event') == 'loop_operation_refused']
    assert [(row['round'], row['error_type']) for row in refused] == [(1, 'EvalBrokerError')]


def test_a_level_this_session_does_not_perform_is_still_fatal(tmp_path, monkeypatch):
    """The other EvalBrokerError at the same call site stays what it was.

    Asking for a level the session never declared is not a batch an operation
    can resize: nothing in the run performs it. The cap refusal is marked
    recoverable at its own raise site; this one is not.
    """
    config = configured(tmp_path, monkeypatch, 'probe_seven_against_a_cap_of_four')
    from multivac_rsi.eval_broker import EvalBrokerError
    with pytest.raises(EvalBrokerError, match="this session performs the 'gate' level"):
        run_from_config(config)


# ------------------------------------------------------ the rollback
def test_the_structure_rolls_back_to_the_version_that_last_completed_a_lap(
        tmp_path, monkeypatch):
    """What the three dead runs needed and did not have.

    The layer above replaces the structure at round 2 with one whose operation
    refuses its own options. The lap stops; the run then walks round 3 on the
    structure that last completed a lap -- the configuration's own -- rather
    than on the one that cannot run. The rollback is a new version on the chain
    rather than a rewind: ``loop/structures/`` is append-only, so the record
    shows what was tried and what the run went back to.
    """
    from tests.test_configured_loop_layer_boundary import handed

    # The configured structure completes its laps: a rollback goes back to the
    # version that last completed one, so the test has to have one.
    config = configured(tmp_path, monkeypatch, 'mutate_each_round', rounds=3)
    # The replacement refuses on its first lap, the way all three runs did. Its
    # operation is the recoverable refusal, so the run survives it.
    refusing = handed({'change': [{'name': 'rewrite',
                                   'plugin': 'rewrite = package:ops.py:'
                                             'rewrite_a_directory_part_always_unnamed',
                                   'outputs': ['candidate']}]},
                      version='v009', note='an operation that refuses its options')
    ops = DIRECTORY_PART_OPS + '''

def rewrite_a_directory_part_always_unnamed(call):
    part = call["workspace"] / "part"
    part.mkdir(exist_ok=True)
    (part / "design.py").write_text("x = 1\\n", encoding="utf-8")
    (part / "run.sh").write_text("true\\n", encoding="utf-8")
    target_inside({"options": {}}, part)
    return {"candidate": "cand.txt"}
'''
    (tmp_path / 'package' / 'ops.py').write_text(ops, encoding='utf-8')
    handouts = {2: {'loop': refusing}}
    monkeypatch.setattr('multivac_rsi.loop_host.await_the_layer_above',
                        lambda host, journal, round_: handouts.get(round_ + 1, {}))

    loop = run_from_config(config)['loop']

    assert loop['rounds_run'] == 3
    assert loop['stopped'] == ''
    summary = json.loads((Path(config.run_dir) / 'loop/summary.json')
                         .read_text(encoding='utf-8'))
    versions = summary['structure_versions']
    assert [row['kind'] for row in versions] == ['compile', 'replace', 'rollback'], versions
    assert loop['laps'][1]['refused'] is True
    # Round 3 ran the structure the run walked before the replacement.
    assert loop['laps'][2]['refused'] is False, loop['laps'][2]

    rows = journal_rows(config.run_dir)
    rolled = [row for row in rows if row.get('event') == 'loop_structure_rolled_back']
    assert len(rolled) == 1
    assert rolled[0]['round'] == 2
    assert rolled[0]['to_version'] == versions[0]['version']
    assert rolled[0]['from_version'] == versions[1]['version']
    assert rolled[0]['error_type'] == 'PartEditRefused'


# --------------------------------------- what the layer above is handed
def linked(tmp_path, journal):
    host = SimpleNamespace(trajectory_journal=lambda: journal,
                           run_dir=tmp_path / 'run')
    return LayerLink(host, SimpleNamespace(version='v000'), index=0)


class Journal:
    def __init__(self):
        self.rows = []

    def append(self, event, **fields):
        self.rows.append((event, fields))


def test_the_layer_above_is_handed_the_refusal_text_at_the_next_boundary(tmp_path):
    """The fix is in the message, so the message has to reach its author.

    "set options.file to one of design.py, run.sh" is a complete repair
    instruction, and the only party that can apply it is the layer that wrote
    the operation. It travels on the status the layer already reads, through the
    same ``scrub`` the released notice goes through.
    """
    link = linked(tmp_path, Journal())
    link.note_refusal(round_=2, step='round/2/change/0', operation='rewrite',
                      error_type='PartEditRefused',
                      text='set options.file to one of design.py, run.sh')
    link.open_boundary(2)

    refusals = link.status()['refusals']
    assert [row['round'] for row in refusals] == [2]
    assert refusals[0]['operation'] == 'rewrite'
    assert refusals[0]['error_type'] == 'PartEditRefused'
    assert 'set options.file to one of design.py, run.sh' in refusals[0]['text']

    # Released: the layer has read them, and the next boundary is about what
    # happened after this one.
    link.release(2, 'fixing the options')
    assert link.status()['refusals'] == []


def test_a_refusal_handed_up_is_scrubbed_and_bounded(tmp_path):
    """A refusal's text is not known to be free of credentials.

    ``child_runs.scrub`` is what the released notice already goes through, and a
    refusal crosses the same boundary in the other direction, so it goes through
    the same function and the same kind of cap.
    """
    link = linked(tmp_path, Journal())
    link.note_refusal(round_=1, step='round/1/change/0', operation='rewrite',
                      error_type='DeclaredOpRefused',
                      text='token sk-' + 'a' * 40 + ' and ' + 'x' * 9000)
    link.open_boundary(1)
    text = link.status()['refusals'][0]['text']
    assert 'sk-' + 'a' * 40 not in text
    assert len(text) <= 2000
