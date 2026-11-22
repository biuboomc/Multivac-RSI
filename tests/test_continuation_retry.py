"""Bounded protocol notices when a turn ends without an Agent continuation."""
import json

import pytest

from multivac_rsi.iteration_stop import IterationStop
from multivac_rsi.runner.harness import HarnessTurnResult
from multivac_rsi.runner.own_loop import run_owned_session

STOP = {'mode': 'attempts', 'min_attempts': 1, 'max_attempts': 3}


def _session(tmp_path, decisions, **kwargs):
    prompts = []

    class Harness:
        def run_turn(self, prompt, session_id=None):
            prompts.append(prompt)
            decision = decisions[len(prompts) - 1]
            if decision is not None:
                (tmp_path / '.rsi').mkdir(exist_ok=True)
                (tmp_path / '.rsi' / 'agent_next.json').write_text(decision)
            return HarnessTurnResult((), status='ok')

    report = run_owned_session(Harness(), prompt='objective', workdir=tmp_path,
                               stop=IterationStop.from_mapping(STOP),
                               progress_reader=lambda: {'completed_attempts': 0}, **kwargs)
    return report, prompts


def test_default_keeps_missing_continuation_a_strict_stop(tmp_path):
    report, prompts = _session(tmp_path, [None])
    assert report['stop'] == 'continuation_missing' and report['turns'] == 1
    assert 'continuation_retries' not in report and prompts == ['objective']


def test_notice_resumes_the_session_without_research_content(tmp_path):
    report, prompts = _session(tmp_path, [None, 'not json', json.dumps({'stop': True})],
                               continuation_retries=2)
    assert report['stop'] == 'agent' and report['turns'] == 3
    assert all(p.startswith('[platform notice]') and 'agent_next.json' in p for p in prompts[1:])
    assert 'did not provide a next action' in prompts[1] and 'cannot read' in prompts[2]
    trace = [json.loads(line) for line in (tmp_path / '.rsi' / 'harness_trajectory.jsonl').read_text().splitlines()]
    assert [(row['event'], row['retry']) for row in trace] == [('continuation_retry', 1), ('continuation_retry', 2)]


def test_continuation_retries_are_bounded(tmp_path):
    report, _ = _session(tmp_path, [None, None, None], continuation_retries=2)
    assert report['stop'] == 'continuation_missing' and report['turns'] == 3
    assert report['continuation_retries'] == 2


def test_retry_bounds_apply_to_consecutive_faults(tmp_path):
    # px5-aar: retries at turns 5 and 7 both recovered, yet a third isolated
    # miss at turn 10 ended a ten-hour session. Recovered faults do not count.
    next_step = json.dumps({'prompt': 'next'})
    decisions = [None, next_step, None, next_step, next_step, None, None, json.dumps({'stop': True})]
    report, prompts = _session(tmp_path, decisions, continuation_retries=2)
    assert report['stop'] == 'agent' and report['turns'] == 8
    trace = [json.loads(line) for line in (tmp_path / '.rsi' / 'harness_trajectory.jsonl').read_text().splitlines()]
    assert [row['retry'] for row in trace] == [1, 1, 1, 2]


def test_driver_retry_bound_resets_after_a_recovered_turn(tmp_path):
    waits = []
    script = ['fail', 'ok', 'fail', 'ok', 'fail', 'stop']

    class Harness:
        turns = 0

        def run_turn(self, prompt, session_id=None):
            step = script[self.turns]
            self.turns += 1
            if step == 'fail':
                return HarnessTurnResult((), status='error', error='502', error_kind='driver_upstream_failed')
            (tmp_path / '.rsi').mkdir(exist_ok=True)
            body = {'stop': True} if step == 'stop' else {'prompt': 'next'}
            (tmp_path / '.rsi' / 'agent_next.json').write_text(json.dumps(body))
            return HarnessTurnResult((), status='ok')

    report = run_owned_session(Harness(), prompt='objective', workdir=tmp_path,
                               stop=IterationStop.from_mapping(STOP),
                               progress_reader=lambda: {'completed_attempts': 0},
                               driver_retries=1, sleep=waits.append)
    assert report['stop'] == 'agent' and report['turns'] == 6 and waits == [5, 5, 5]


def test_continuation_retry_bound_rejects_invalid_values(tmp_path):
    with pytest.raises(ValueError):
        _session(tmp_path, [None], continuation_retries=-1)
