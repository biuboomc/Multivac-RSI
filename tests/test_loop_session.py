"""Mixed mode: the run's live Agent session performs the loop's Agent positions.

Verified here: a declared loop with an Agent step runs beside the Agent session
and hands that step to it through the gate's ``loop.*`` operations; what the
session returns enters the lap like a plugin's outputs and a returned candidate
is billed by the framework at ``experiment``; while the loop runs the Agent's
own billed submissions and selection are refused; a loop whose only steps are
the Agent's is walked (Known Issue 10); the runner side runs turns per
activation and continues as an ordinary session afterwards; and runs without a
``loop`` key or without an Agent step keep their old paths.
"""
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.loop_session import (LoopSessionError, POSITION_RESULT_REL, SessionPositions,
                                  hosts_agent_positions)
from multivac_rsi.loop_structure import (LoopStructure, Operation, Performer, Position, Step,
                                    parse_declared_loop)
from multivac_rsi.run_config import run_from_config
from test_loop_host import AGENT_REPORT, launch_config, total


def agent_change(**extra):
    return {'name': 'edit', 'performer': 'agent', 'inputs': [], 'outputs': ['candidate'], **extra}


def fake_session(behaviour):
    """A stand-in for the runner: it works activations through the bound loop action.

    ``behaviour(activation, broker)`` returns the result mapping for one turn
    (or None for a turn that returns nothing).
    """
    seen = {'activations': [], 'turns': 0, 'finished': None}

    def run(host, spec):
        action = host._loop_action
        broker = host.evaluation_session()
        assert action is not None, 'mixed mode binds the hand-over before the session starts'
        assert action.call('describe', {})['mode'] == 'session_positions'
        while True:
            state = action.call('await', {'timeout': 5})
            if state['state'] == 'finished':
                seen['finished'] = state
                return dict(AGENT_REPORT)
            if state['state'] != 'activation':
                continue
            seen['activations'].append(state)
            while True:
                seen['turns'] += 1
                result = behaviour(state, broker)
                payload = {'activation': state['activation'], 'answered': True}
                if result is not None:
                    payload['result'] = result
                ended = action.call('turn_end', payload)
                if not ended['activation_open']:
                    break
    return run, seen


def write_candidate(broker, name='agent-cand.txt', text='agent improved'):
    (Path(broker.workroot) / name).write_text(text, encoding='utf-8')
    return name


def mixed_config(tmp_path, monkeypatch, positions, behaviour, **loop):
    config = launch_config(tmp_path, monkeypatch, {'loop': {
        'schema_version': 'multivac_rsi.loop_structure.v1', 'positions': positions,
        'available': ['gate'], **loop}})
    run, seen = fake_session(behaviour)
    monkeypatch.setattr('multivac_rsi.run_config.run_agent_process', run)
    return config, seen


def rows(run_dir, name='loop/steps.jsonl'):
    return [json.loads(line) for line in (run_dir / name).read_text(encoding='utf-8').splitlines()]


def journal(run_dir):
    path = next(p for p in (run_dir / 'monitor_trajectory.jsonl', run_dir / 'trajectory.jsonl')
                if p.is_file())
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def test_an_agent_position_is_performed_by_the_session_and_its_candidate_is_billed(
        tmp_path, monkeypatch):
    def behaviour(state, broker):
        assert 'change' in state['prompt'] and POSITION_RESULT_REL in state['prompt']
        return {'outputs': {'candidate': write_candidate(broker)}}

    config, seen = mixed_config(tmp_path, monkeypatch, {
        'change': [agent_change()],
        'experiment->observe': [{'name': 'record', 'plugin': 'record = package:ops.py:record',
                                 'inputs': ['gate'], 'outputs': ['verdict']}]}, behaviour)
    report = run_from_config(config)
    assert report['ok'] is True
    loop = report['loop']
    assert loop['laps'][0]['steps'] == ['round/1/change/0', 'round/1/experiment->observe/0']
    assert {'candidate', 'gate', 'verdict'} <= set(loop['laps'][0]['carried'])
    assert [a['step'] for a in seen['activations']] == ['round/1/change/0']
    assert seen['finished']['selected'] is False
    assert loop['session_positions'][0]['performed'] is True
    steps = rows(config.run_dir)
    agent = [row for row in steps if row.get('performer') == 'agent']
    assert agent[0]['performed'] is True and 'Agent session' in agent[0]['note']
    assert [row['step'] for row in steps if row.get('performer') == 'platform'] == [
        'round/1/experiment/0']
    # The session's candidate went through the billed gate, once.
    assert len(list((config.run_dir / 'heval/evaluation_runs').iterdir())) == 1


def test_a_bad_result_is_answered_with_a_notice_and_the_turn_cap_declines(tmp_path, monkeypatch):
    calls = []

    def behaviour(state, broker):
        calls.append(1)
        return {'outputs': {'candidate': '../outside'}}

    config, seen = mixed_config(tmp_path, monkeypatch, {'change': [agent_change()]}, behaviour,
                                rounds=1, session_positions={'max_turns': 2})
    report = run_from_config(config)
    assert len(calls) == 2, 'the cap is the declared max_turns'
    lap = report['loop']['laps'][0]
    assert lap['refused'] is True and 'not returned by the Agent session' in lap['stopped']
    assert not (config.run_dir / 'heval/evaluation_runs').exists() or not list(
        (config.run_dir / 'heval/evaluation_runs').iterdir())


def test_only_agent_positions_are_walked_rather_than_skipped(tmp_path, monkeypatch):
    """Known Issue 10: no operations, one bare Agent position -- the loop runs."""
    def behaviour(state, broker):
        return {'outputs': {'candidate': {'path': write_candidate(broker)}}}

    config, seen = mixed_config(tmp_path, monkeypatch, {'change': {'performer': 'agent'}},
                                behaviour, rounds=2)
    report = run_from_config(config)
    assert report['loop']['rounds_run'] == 2
    assert [a['step'] for a in seen['activations']] == ['round/1/change/0', 'round/2/change/0']
    assert list((config.run_dir / 'heval/evaluation_runs').iterdir()), (
        'the session\'s candidate from a bare Agent position is billed')


def test_a_session_that_ends_stops_the_loop(tmp_path, monkeypatch):
    config = launch_config(tmp_path, monkeypatch, {'loop': {
        'schema_version': 'multivac_rsi.loop_structure.v1', 'rounds': 3,
        'positions': {'change': [agent_change()]}}})
    # The default stand-in returns at once: the session ends before any position.
    report = run_from_config(config)
    assert report['ok'] is True
    assert report['loop']['rounds_run'] == 1
    assert 'session' in report['loop']['stopped']


def test_no_loop_key_and_all_algorithm_loops_take_their_old_paths(tmp_path):
    from multivac_rsi.loop_structure import STANDARD_STAGE_POSITIONS  # noqa: F401 -- the module loads
    assert hosts_agent_positions(LoopStructure.all_free()) is True
    plugin = parse_declared_loop({'schema_version': 'multivac_rsi.loop_structure.v1', 'positions': total(
        {'change': [{'name': 'mutate', 'plugin': 'mutate = package:ops.py:mutate',
                     'outputs': ['candidate']}]})})
    assert hosts_agent_positions(plugin) is False


def test_without_a_loop_key_the_session_is_not_asked_for_positions(tmp_path, monkeypatch):
    config = launch_config(tmp_path, monkeypatch, {})
    assert config.loop_hosts_agent_positions() is False
    seen = {}
    monkeypatch.setattr('multivac_rsi.run_config.run_agent_process',
                        lambda host, spec: seen.setdefault('action', host._loop_action) or dict(AGENT_REPORT))
    report = run_from_config(config)
    assert seen['action'] is None and 'loop' not in report


# ------------------------------------------------------------ the hand-over itself

def step_and_op(outputs=('candidate',)):
    op = Operation(name='edit', performer=Performer.AGENT, outputs=tuple(outputs))
    return Step(round=1, position=Position.CHANGE, index=0, operation='edit',
                performer=Performer.AGENT), op


def test_the_gate_refuses_the_agents_billing_and_selection_until_the_loop_finishes():
    positions = SessionPositions(workroot=None)
    for op, req in (('eval.submit_attempt', {}), ('eval.submit_attempt', {'level': 'gate'}),
                    ('eval.request_final', {}), ('eval.submit_reference', {})):
        with pytest.raises(LoopSessionError):
            positions.check(op, req)
    positions.check('eval.submit_attempt', {'level': 'probe'})
    positions.check('eval.status', {})
    positions.finish()
    positions.check('eval.request_final', {})


def test_the_gate_dispatches_loop_operations_and_the_refusal():
    from multivac_rsi.agent_gate import AgentGateHandler

    handler = AgentGateHandler(SimpleNamespace())
    positions = SessionPositions(workroot=None)
    handler.set_loop_action(positions)
    assert handler.handle({'op': 'loop.describe'})['result']['mode'] == 'session_positions'
    refused = handler.handle({'op': 'eval.request_final', 'attempt_id': 'x'})
    assert refused['ok'] is False and refused['error']['code'] == 'loop_owned'


def test_a_timeout_declines_and_a_missing_output_is_a_notice(tmp_path):
    clock = [0.0]
    positions = SessionPositions(workroot=tmp_path, timeout_s=10, clock=lambda: clock[0])
    step, op = step_and_op(outputs=('candidate', 'mutation'))
    answers = []
    worker = threading.Thread(target=lambda: answers.append(positions.perform(step, op, {})))
    worker.start()
    state = positions.await_activation(5)
    assert state['state'] == 'activation'
    (tmp_path / 'c').write_text('x')
    ended = positions.turn_end({'activation': state['activation'],
                                'result': {'outputs': {'candidate': 'c'}}})
    assert ended['activation_open'] is True and 'mutation' in ended['notice']
    clock[0] = 11.0
    worker.join(1)
    assert worker.is_alive(), 'a position the session has taken is not timed out mid-turn'
    positions.session_ended()
    worker.join(10)
    assert answers[0].performed is False and answers[0].final is True


def test_a_position_the_session_never_takes_times_out(tmp_path):
    clock = [0.0]
    positions = SessionPositions(workroot=tmp_path, timeout_s=10, clock=lambda: clock[0])
    step, op = step_and_op()
    answers = []
    worker = threading.Thread(target=lambda: answers.append(positions.perform(step, op, {})))
    worker.start()
    while positions._activation is None:
        pass
    clock[0] = 11.0
    worker.join(10)
    assert answers[0].performed is False and 'within 10' in answers[0].note


def test_the_runner_performs_activations_then_continues_as_an_owned_session(tmp_path):
    """The worker side: turns per activation, the result file forwarded, then finished."""
    from multivac_rsi.runner.own_loop import run_position_session

    positions = SessionPositions(workroot=tmp_path, max_turns=3)
    step, op = step_and_op()
    answers = []
    worker = threading.Thread(target=lambda: (answers.append(positions.perform(step, op, {})),
                                              positions.finish(selected=False)))
    worker.start()
    prompts = []

    class Harness:
        def run_turn(self, prompt, session_id=None):
            prompts.append(prompt)
            if len(prompts) == 2:
                (tmp_path / 'solver').mkdir(exist_ok=True)
                (tmp_path / '.rsi').mkdir(exist_ok=True)
                (tmp_path / POSITION_RESULT_REL).write_text(json.dumps(
                    {'outputs': {'candidate': 'solver'}}))
            return SimpleNamespace(status='ok', messages=())

    def call(request):
        name = request['op'].split('.', 1)[1]
        return {'ok': True, 'result': positions.call(name, {k: v for k, v in request.items() if k != 'op'})}

    report = run_position_session(Harness(), prompt='OPENING', workdir=tmp_path, call=call,
                                  sleep=lambda s: None)
    worker.join(10)
    assert report['stop'] == 'loop_finished' and report['activations'] == 1 and report['turns'] == 2
    assert prompts[0].startswith('OPENING') and 'change' in prompts[0]
    assert POSITION_RESULT_REL in prompts[1], 'a turn without a result is told what is missing'
    assert answers[0].performed and answers[0].outputs == {'candidate': 'solver'}
    assert report['opening_delivered'] is True
    assert positions.history[0]['turns'] == 2
