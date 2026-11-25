"""A loop that only ever refuses has to stop, and say which stop it was.

Before FIX-1 a refusing operation ended the run with an exception, which was the
bug; after it, the lap ends and the round loop goes on. The review measured what
"goes on" costs when nothing ever completes: **400 of 400 laps refused, 184.5
laps a second, about 870 bytes of log a lap, zero attempts spent**. A refused
lap completes no attempt, so ``broker.research_closed()`` is never true, and the
three colour-safety lowers declare ``rounds: "until_stop"`` -- which left the
540,000 s wall as the only way out, and about 86 GB of log on a volume with 32
GB free.

Two shapes reach it. The layer above hands down a structure that refuses every
lap; or the run's **own launch structure** does, which nothing checked --
``options_refusal`` was called for a handed-down loop and for an operator patch,
never for ``chain.ensure_initial``'s.

So: a bound on how many laps in a row may produce nothing, a named stop when it
is reached, the launch structure checked like any other arrival, and a rollback
that fails ending the run as itself rather than as "a lap failed".

The bound is 20, and the number comes from the six colour-safety runs' own
``loop/laps.jsonl``: the longest run of consecutive laps that produced nothing
was **5**, in acc09g-1124a -- which went on to finish ``ok=True`` with 29 of 30
attempts and a held-out 19.1602. acc10h-1124a's longest was 2. Four times the
worst streak a healthy run showed is far enough from normal search behaviour to
mean "this is not going anywhere", and 20 laps cost under a second and about 17
kB instead of a day and 86 GB.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from multivac_rsi.loop_host import REFUSED_LAPS_CAP
from multivac_rsi.run_config import run_from_config
from test_loop_host import OPS, launch_config

REFUSING_OPS = OPS + '''
from multivac_rsi.loop_operations.part_edit import target_inside


def refuse_every_lap(call):
    """The cheapest real refusal: before any model call, like acc14o's."""
    part = call["workspace"] / "part"
    part.mkdir(exist_ok=True)
    (part / "design.py").write_text("x = 1\\n", encoding="utf-8")
    (part / "run.sh").write_text("true\\n", encoding="utf-8")
    target_inside({"options": {}}, part)
    return {"candidate": "cand.txt"}


def refuse_unless_every_third_lap(call):
    part = call["workspace"] / "part"
    part.mkdir(exist_ok=True)
    (part / "design.py").write_text("x = 1\\n", encoding="utf-8")
    (part / "run.sh").write_text("true\\n", encoding="utf-8")
    options = {"file": "design.py"} if call["round"] % 3 == 0 else {}
    target_inside({"options": options}, part)
    (call["workspace"] / "cand.txt").write_text(
        "candidate for round %d" % call["round"], encoding="utf-8")
    return {"candidate": {"path": "cand.txt", "changed_surface": "solver"}}
'''


def configured(tmp_path, monkeypatch, name, rounds, options=None, extra=None):
    raw = {'loop': {'schema_version': 'multivac_rsi.loop_structure.v1',
                    'rounds': rounds,
                    'positions': {'change': [{'name': 'rewrite',
                                              'plugin': 'rewrite = package:ops.py:' + name,
                                              'options': dict(options or {}),
                                              'outputs': ['candidate']}]}}}
    raw.update(extra or {})
    config = launch_config(tmp_path, monkeypatch, raw)
    (tmp_path / 'package' / 'ops.py').write_text(REFUSING_OPS, encoding='utf-8')
    return config


def journal_rows(run_dir):
    text = (Path(run_dir) / 'monitor_trajectory.jsonl').read_text(encoding='utf-8')
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def test_laps_that_all_refuse_stop_the_loop_instead_of_spinning(tmp_path, monkeypatch):
    """The bound, end to end: 20 laps and a stop with a name, not 200 laps."""
    config = configured(tmp_path, monkeypatch, 'refuse_every_lap', rounds=200)
    loop = run_from_config(config)['loop']

    assert loop['rounds_run'] == REFUSED_LAPS_CAP
    assert loop['stopped'] == 'refused_laps_exhausted'
    assert all(lap['refused'] for lap in loop['laps'])
    # No gate was spent: a refused lap submits nothing, which is why nothing
    # else was ever going to end this run.
    runs = Path(config.run_dir) / 'heval/evaluation_runs'
    assert not runs.exists() or not list(runs.iterdir())

    rows = journal_rows(config.run_dir)
    exhausted = [row for row in rows if row.get('event') == 'loop_refused_laps_exhausted']
    assert len(exhausted) == 1
    assert exhausted[0]['laps'] == REFUSED_LAPS_CAP
    assert exhausted[0]['round'] == REFUSED_LAPS_CAP
    # Ended, not aborted: the loop wrote its summary and said why it stopped.
    summary = json.loads((Path(config.run_dir) / 'loop/summary.json')
                         .read_text(encoding='utf-8'))
    assert summary['failure'] is None
    assert summary['stopped'] == 'refused_laps_exhausted'


def test_a_lap_that_completes_resets_the_count(tmp_path, monkeypatch):
    """The bound counts laps in a row, not laps.

    acc09g-1124a refused five in a row and finished ok=True with 29 of 30
    attempts; a bound that counted every refusal would have ended it. Every
    third lap completes here, so 30 laps run with 20 of them refused and the
    loop reaches its declared rounds.
    """
    config = configured(tmp_path, monkeypatch, 'refuse_unless_every_third_lap', rounds=30)
    loop = run_from_config(config)['loop']

    assert loop['rounds_run'] == 30
    assert loop['stopped'] == ''
    refused = [lap for lap in loop['laps'] if lap['refused']]
    assert len(refused) == 20
    rows = journal_rows(config.run_dir)
    assert [row for row in rows if row.get('event') == 'loop_refused_laps_exhausted'] == []


def test_a_launch_structure_whose_options_are_refused_never_walks_a_lap(
        tmp_path, monkeypatch):
    """The one structure nothing checked, and the one that can refuse lap one.

    ``options_refusal`` was asked at two arrivals -- a loop handed down at a
    boundary, an operator's queued patch -- and never for the structure the
    configuration itself declares, which is reached through
    ``chain.ensure_initial``. That is exactly the structure that can refuse on
    the first lap, where there is no earlier version to roll back to.
    """
    config = configured(tmp_path, monkeypatch, 'mutate', rounds=5,
                        options={'population': 6},
                        extra={'invocation_levels': [
                            {'name': 'probe', 'openness': {'purpose': 'train'},
                             'access': {'billed': False, 'max_candidates': 4},
                             'receipt_root': 'probe_evaluation'}]})
    loop = run_from_config(config)['loop']

    assert loop['rounds_run'] == 0
    assert loop['stopped'] == 'configured_structure_refused'
    rows = journal_rows(config.run_dir)
    refused = [row for row in rows if row.get('event') == 'loop_structure_refused']
    assert len(refused) == 1
    assert refused[0]['source'] == 'config'
    assert 'at most 4 candidate(s) per call, got 7' in refused[0]['reason']
    assert [row for row in rows if row.get('event') == 'loop_step_started'] == []


def test_a_rollback_that_cannot_be_written_ends_the_run_as_itself(
        tmp_path, monkeypatch):
    """A failed rollback was recorded as "a lap failed", which it is not.

    The chain write happens inside the round loop's try, so an OSError on it
    reached the outer handler and the run ended with
    ``failure {"stage": "lap", "round": N}`` naming the operation that had
    refused -- a label that sends a reader to the wrong place. The rollback is
    its own step and fails as itself.
    """
    from multivac_rsi import loop_patch

    original = loop_patch.StructureChain.record

    def refusing_record(self, structure, *, kind, **rest):
        if kind == 'rollback':
            raise OSError('the structures directory is read-only')
        return original(self, structure, kind=kind, **rest)

    monkeypatch.setattr(loop_patch.StructureChain, 'record', refusing_record)

    from tests.test_configured_loop_layer_boundary import handed
    refusing = handed({'change': [{'name': 'rewrite',
                                   'plugin': 'rewrite = package:ops.py:refuse_every_lap',
                                   'outputs': ['candidate']}]},
                      version='v009', note='refuses every lap')
    config = configured(tmp_path, monkeypatch, 'mutate', rounds=4)
    monkeypatch.setattr('multivac_rsi.loop_host.await_the_layer_above',
                        lambda host, journal, round_: {'loop': refusing} if round_ == 1 else {})

    loop = run_from_config(config)['loop']

    assert loop['stopped'] == 'structure_rollback_failed'
    rows = journal_rows(config.run_dir)
    failed = [row for row in rows if row.get('event') == 'loop_structure_rollback_failed']
    assert len(failed) == 1
    assert failed[0]['error_type'] == 'OSError'
    assert failed[0]['round'] == 2
    summary = json.loads((Path(config.run_dir) / 'loop/summary.json')
                         .read_text(encoding='utf-8'))
    # Not labelled a lap failure, and not an abort: the loop stopped itself.
    assert (summary['failure'] or {}).get('stage') != 'lap'
    assert summary['stopped'] == 'structure_rollback_failed'


def test_the_bound_is_the_one_the_runs_measured():
    """The number is from the measurement, so it is pinned with it.

    Longest streak of consecutive laps that produced nothing, read from the six
    colour-safety runs' own loop/laps.jsonl: acc09g 5, acc10h 2, acc13h 1, the
    other three 0. acc09g finished ok=True with 29 of 30 attempts, so 5 in a row
    is normal search behaviour and the bound has to sit well above it.
    """
    assert REFUSED_LAPS_CAP == 20
