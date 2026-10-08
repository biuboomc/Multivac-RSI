"""A stateful SDK session cannot be recreated between Agent-owned turns."""
import json
import sys
import types
from types import SimpleNamespace

import pytest

from rsiplat.iteration_stop import IterationStop
from rsiplat.runner.engines import DshHarness
from rsiplat.runner.own_loop import run_owned_session


def sdk(monkeypatch, tmp_path, *, refusal=False):
    (tmp_path / '.rsi').mkdir(exist_ok=True)
    observed = {'instances': 0, 'entered': 0, 'closed': 0, 'prompts': [], 'session_ids': [], 'disk_sessions': set()}
    class SDK:
        def __init__(self, **options):
            observed['instances'] += 1
            self.sessions, self.history = set(), []
        def __enter__(self):
            observed['entered'] += 1
            return self
        def __exit__(self, *args):
            observed['closed'] += 1
        def run(self, prompt, session_id=None):
            if session_id not in self.sessions:
                if session_id in observed['disk_sessions']:
                    raise RuntimeError('session already exists')
                self.sessions.add(session_id)
                observed['disk_sessions'].add(session_id)
            self.history.append(prompt)
            observed['prompts'].append(prompt)
            observed['session_ids'].append(session_id)
            if refusal:
                return SimpleNamespace(final_response='', finish_reason='content_filter', events=[])
            if len(self.history) == 1:
                (tmp_path / '.rsi/agent_next.json').write_text(json.dumps({'prompt': 'Agent exact continuation: wait on the existing attempt'}))
            else:
                assert self.history[0] == 'initial task'
                (tmp_path / '.rsi/agent_next.json').write_text(json.dumps({'stop': True}))
            return SimpleNamespace(final_response='done', finish_reason='stop', events=[{'type': 'turn/end', 'data': {'history_length': len(self.history)}}])
    module = types.ModuleType('deepseek_harness')
    module.DeepSeekHarness = SDK
    monkeypatch.setitem(sys.modules, 'deepseek_harness', module)
    return observed


def test_agent_continuation_uses_same_sdk_history_and_session_without_host_prompt(tmp_path, monkeypatch):
    observed = sdk(monkeypatch, tmp_path)
    harness = DshHarness()
    harness.start(workdir=tmp_path, config={})
    try:
        report = run_owned_session(harness, prompt='initial task', workdir=tmp_path, session_id='owned-session',
            stop=IterationStop.from_mapping({'mode': 'agent_decides'}),
            progress_reader=lambda: {'completed_attempts': 1, 'feedback_read': True})
        assert report == {'stop': 'agent', 'turns': 2, 'completed_attempts': 1}
        assert observed['prompts'] == ['initial task', 'Agent exact continuation: wait on the existing attempt']
        assert observed['session_ids'] == ['owned-session', 'owned-session']
        assert observed['instances'] == observed['entered'] == 1 and observed['closed'] == 0
        trace = [json.loads(line) for line in (tmp_path / '.rsi/harness_trajectory.jsonl').read_text().splitlines()]
        assert len([row for row in trace if row.get('event') == 'run_turn']) == 2
    finally:
        harness.stop()
    harness.stop()
    assert observed['closed'] == 1


def test_provider_refusal_closes_session_without_hidden_retry(tmp_path, monkeypatch):
    observed = sdk(monkeypatch, tmp_path, refusal=True)
    harness = DshHarness()
    harness.start(workdir=tmp_path, config={})
    try:
        report = run_owned_session(harness, prompt='initial task', workdir=tmp_path, session_id='owned-session',
            stop=IterationStop.from_mapping({'mode': 'agent_decides'}),
            progress_reader=lambda: {'completed_attempts': 0, 'feedback_read': False})
        assert report['stop'] == 'provider_refusal' and observed['prompts'] == ['initial task']
    finally:
        harness.stop()
    assert observed['instances'] == observed['closed'] == 1


def test_runtime_options_change_is_rejected_without_recreating_session(tmp_path, monkeypatch):
    observed = sdk(monkeypatch, tmp_path)
    harness = DshHarness()
    harness.start(workdir=tmp_path, config={})
    try:
        assert harness.run_turn('initial task', session_id='owned-session').status == 'ok'
        monkeypatch.setenv('RSI_MAX_TOKENS', '17')
        result = harness.run_turn('new input', session_id='owned-session')
        assert result.status == 'error' and 'options changed' in result.error
        assert observed['instances'] == 1 and observed['prompts'] == ['initial task']
    finally:
        harness.stop()
