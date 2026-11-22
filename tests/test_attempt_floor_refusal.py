"""The Agent-side attempt floor refuses out loud, and leaves a record.

``min_attempts`` is the one thing an iteration-budget floor is for: iterate at
least this many times. ``EvalBroker.request_final`` and ``_keep_reference``
enforced it already, and said only ``minimum evaluation attempts required
(N)`` -- a number with no subject, no count of what is left and no instruction
-- raised before any row was written. A refused selection therefore left no
trace at all: a reader of ``monitor_trajectory.jsonl`` saw the submits and then
nothing, and could not tell a session held to its budget from one that never
tried to end.
"""

from pathlib import Path

import pytest

from multivac_rsi.eval_broker import EvalBroker, EvalBrokerError
from multivac_rsi.iteration_stop import IterationStop
from multivac_rsi.monitor import Monitor, TrajectoryJournal
from fakes import IdleEvaluationBackend


def _broker(tmp_path, monkeypatch, *, minimum, journal=None):
    from multivac_rsi.monitor import SubmitRecord
    item = EvalBroker(profile=None, workroot=tmp_path, monitor=Monitor(journal=journal),
                      evaluation_backend=IdleEvaluationBackend(),
                      iteration_stop=IterationStop(mode='attempts', min_attempts=minimum,
                                                   max_attempts=max(minimum, 5)))
    item.evaluation_target = {'split': 'validation',
                              'metrics': [{'id': 'score', 'direction': 'minimize', 'public': True}]}
    item._history.append(SubmitRecord(attempt_id='att-one', kind='candidate', payload_sha256='0' * 64,
                                      saw_last_result=True, rationale='first', changed_surface='solver'))
    item._scores['att-one'] = 1.5
    monkeypatch.setattr(EvalBroker, '_refresh_evaluations', lambda self: None)
    monkeypatch.setattr(EvalBroker, '_run_root', lambda self: tmp_path)
    monkeypatch.setattr(EvalBroker, '_persist_state', lambda self: None)
    return item


def test_the_attempt_floor_says_how_many_are_left_and_to_keep_iterating(tmp_path, monkeypatch):
    journal = TrajectoryJournal(tmp_path / 'monitor_trajectory.jsonl')
    item = _broker(tmp_path, monkeypatch, minimum=3, journal=journal)
    with pytest.raises(EvalBrokerError) as refused:
        item.request_final({'attempt_id': 'att-one'})
    message = str(refused.value)
    assert 'at least 3 of your own completed attempts' in message
    assert '1 is complete' in message and '2 more attempts are required' in message
    assert 'Keep iterating' in message
    assert item.selected_attempt_id is None, 'a refused selection selects nothing'
    # And it is in the trajectory, which it was not: the refusal raised before
    # any row was written, so the journal showed the submits and then nothing.
    rows = [row for row in journal.load() if row.get('refused') == 'iteration_budget_floor']
    assert len(rows) == 1
    assert rows[0]['event'] == 'request_final' and rows[0]['ok'] is False
    assert rows[0]['completed_attempts'] == 1 and rows[0]['min_attempts'] == 3
    assert rows[0]['attempts_remaining'] == 2
    assert 'Keep iterating' in rows[0]['reason']
    assert 'request_final' in journal.render() and 'iteration_budget_floor' in journal.render()


def test_a_one_attempt_budget_is_satisfied_by_one_attempt(tmp_path, monkeypatch):
    """``{1,1}`` is an exit, not a trap: a smoke run may legitimately do one round."""
    item = _broker(tmp_path, monkeypatch, minimum=1)
    assert item.request_final({'attempt_id': 'att-one'}) == {'attempt_id': 'att-one', 'selected': True}


def test_the_host_fallback_still_ends_a_run_the_floor_would_hold_open(tmp_path, monkeypatch):
    """A floor must never trap a session that has to end.

    ``designate_unselected`` is the Host's path -- what a ``session_time`` or
    ``infrastructure_failure`` hand-over and ``unselected_fallback:
    best_scored`` use -- and it does not consult the floor, so an Agent that
    could not improve does not cost the run its measured best attempt.
    """
    item = _broker(tmp_path, monkeypatch, minimum=9)
    with pytest.raises(EvalBrokerError, match='Keep iterating'):
        item.request_final({'attempt_id': 'att-one'})
    assert item.designate_unselected('att-one')['selected_by'] == 'host_fallback'


def test_keeping_a_reference_is_held_to_the_same_floor(tmp_path, monkeypatch):
    """Keeping the baseline ends research as surely as choosing a candidate."""
    journal = TrajectoryJournal(tmp_path / 'monitor_trajectory.jsonl')
    item = _broker(tmp_path, monkeypatch, minimum=3, journal=journal)
    item._reference_candidates = {'base': (tmp_path / 'ref.txt', '0' * 64)}
    item._reference_attempts = {'base': 'att-one'}
    monkeypatch.setattr(EvalBroker, 'attempt_status', lambda self, req: {'status': 'completed'})
    with pytest.raises(EvalBrokerError, match='keep a reference as the final selection'):
        item.request_final({'reference_id': 'base'})
    rows = [row for row in journal.load() if row.get('refused') == 'iteration_budget_floor']
    assert rows and rows[-1]['reference_id'] == 'base'
