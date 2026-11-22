import sys
import types
from types import SimpleNamespace

import pytest

from multivac_rsi.iteration_stop import IterationStop
from multivac_rsi.runner.engines import DshHarness
from multivac_rsi.runner.harness import HarnessTurnResult
from multivac_rsi.runner.own_loop import run_owned_session


@pytest.mark.parametrize('finish,failure',[
    ('content_filter',None),
    ('error',{'code':'content_filter','message':'provider refused'}),
    ('error',{'message':'model stopped: content_filter'}),
])
def test_sdk_refusal_is_failure_and_preserves_classification(tmp_path,monkeypatch,finish,failure):
    class SDK:
        def __init__(self,**kwargs):pass
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def run(self,prompt,session_id=None):
            return SimpleNamespace(final_response='',finish_reason=finish,
                events=[{'type':'turn/end','data':{'reason':{'error':failure}}}])
    module=types.ModuleType('deepseek_harness'); module.DeepSeekHarness=SDK
    monkeypatch.setitem(sys.modules,'deepseek_harness',module)
    harness=DshHarness()
    harness.start(workdir=tmp_path,config={})
    result=harness.run_turn('same legitimate research objective')
    assert result.status=='error' and result.error_kind=='provider_refusal'




def test_attempt_count_cannot_mask_provider_refusal(tmp_path):
    class Harness:
        def run_turn(self,prompt,session_id=None):
            return HarnessTurnResult((),status='error',error='provider refused',error_kind='provider_refusal')
    report=run_owned_session(Harness(),prompt='objective',workdir=tmp_path,
        stop=IterationStop.from_mapping({'mode':'attempts','min_attempts':1,'max_attempts':1}),
        progress_reader=lambda:{'completed_attempts':1,'feedback_read':True})
    assert report['stop']=='provider_refusal' and report['completed_attempts']==1


def test_bounded_refusal_retries_continue_same_session_with_platform_notice(tmp_path):
    prompts=[]
    class Harness:
        def run_turn(self,prompt,session_id=None):
            prompts.append(prompt)
            if len(prompts)<=2:
                return HarnessTurnResult((),status='error',error='model stopped: content_filter',error_kind='provider_refusal')
            (tmp_path/'.rsi').mkdir(exist_ok=True)
            (tmp_path/'.rsi'/'agent_next.json').write_text('{"stop": true}')
            return HarnessTurnResult((),status='ok')
    report=run_owned_session(Harness(),prompt='objective',workdir=tmp_path,session_id='s',
        stop=IterationStop.from_mapping({'mode':'attempts','min_attempts':1,'max_attempts':3}),
        progress_reader=lambda:{'completed_attempts':0},provider_refusal_retries=2)
    assert report['stop']=='agent' and report['turns']==3
    assert prompts[0]=='objective'
    assert all(p.startswith('[platform notice]') and 'content_filter' in p for p in prompts[1:])
    trace=(tmp_path/'.rsi'/'harness_trajectory.jsonl').read_text().splitlines()
    assert [__import__('json').loads(line)['retry'] for line in trace]==[1,2]


def test_refusal_retries_are_bounded(tmp_path):
    class Harness:
        def run_turn(self,prompt,session_id=None):
            return HarnessTurnResult((),status='error',error='model stopped: content_filter',error_kind='provider_refusal')
    report=run_owned_session(Harness(),prompt='objective',workdir=tmp_path,
        stop=IterationStop.from_mapping({'mode':'attempts','min_attempts':1,'max_attempts':1}),
        progress_reader=lambda:{'completed_attempts':0},provider_refusal_retries=2)
    assert report['stop']=='provider_refusal' and report['turns']==3 and report['provider_refusal_retries']==2


def test_refusal_retry_bound_rejects_invalid_values(tmp_path):
    with pytest.raises(ValueError):
        run_owned_session(object(),prompt='objective',workdir=tmp_path,
            stop=IterationStop.from_mapping({'mode':'attempts','min_attempts':1,'max_attempts':1}),
            provider_refusal_retries=-1)


def test_transient_driver_failure_retries_are_bounded_and_wait(tmp_path):
    prompts,waits=[],[]
    class Harness:
        def run_turn(self,prompt,session_id=None):
            prompts.append(prompt)
            if len(prompts)<=2:
                return HarnessTurnResult((),status='error',error='502 driver_upstream_failed',error_kind='driver_upstream_failed')
            (tmp_path/'.rsi').mkdir(exist_ok=True)
            (tmp_path/'.rsi'/'agent_next.json').write_text('{"stop": true}')
            return HarnessTurnResult((),status='ok')
    stop=IterationStop.from_mapping({'mode':'attempts','min_attempts':1,'max_attempts':3})
    report=run_owned_session(Harness(),prompt='objective',workdir=tmp_path,session_id='s',stop=stop,
        progress_reader=lambda:{'completed_attempts':0},driver_retries=2,sleep=waits.append)
    assert report['stop']=='agent' and report['turns']==3 and waits==[5,10]
    assert all(p.startswith('[platform notice]') and 'transient' in p for p in prompts[1:])
    prompts.clear()
    report=run_owned_session(Harness(),prompt='objective',workdir=tmp_path,session_id='s',stop=stop,
        progress_reader=lambda:{'completed_attempts':0},driver_retries=1,sleep=waits.append)
    assert report['stop']=='driver_upstream_failed' and report['turns']==2


def test_driver_retries_do_not_cover_other_turn_errors(tmp_path):
    class Harness:
        def run_turn(self,prompt,session_id=None):
            return HarnessTurnResult((),status='error',error='harness crashed')
    report=run_owned_session(Harness(),prompt='objective',workdir=tmp_path,
        stop=IterationStop.from_mapping({'mode':'attempts','min_attempts':1,'max_attempts':1}),
        progress_reader=lambda:{'completed_attempts':0},driver_retries=5,sleep=lambda s:pytest.fail('no retry'))
    assert report['stop']=='turn_error' and report['turns']==1


def test_driver_retry_backoff_is_configured(tmp_path,monkeypatch):
    from multivac_rsi.runner.main import _seconds
    waits=[]
    class Harness:
        def run_turn(self,prompt,session_id=None):
            return HarnessTurnResult((),status='error',error='502 driver_upstream_failed',error_kind='driver_upstream_failed')
    stop=IterationStop.from_mapping({'mode':'attempts','min_attempts':1,'max_attempts':3})
    report=run_owned_session(Harness(),prompt='objective',workdir=tmp_path,session_id='s',stop=stop,
        progress_reader=lambda:{'completed_attempts':0},driver_retries=4,sleep=waits.append,
        driver_backoff_s=30,driver_backoff_cap_s=75)
    assert report['stop']=='driver_upstream_failed' and waits==[30,60,75,75]
    monkeypatch.setenv('RSI_DRIVER_RETRY_BACKOFF_CAP_S','120')
    assert _seconds('RSI_DRIVER_RETRY_BACKOFF_CAP_S',60)==120 and _seconds('RSI_UNSET_BACKOFF',5)==5
    monkeypatch.setenv('RSI_DRIVER_RETRY_BACKOFF_S','-1')
    with pytest.raises(ValueError,match='between 0 and 3600'):
        _seconds('RSI_DRIVER_RETRY_BACKOFF_S',5)
