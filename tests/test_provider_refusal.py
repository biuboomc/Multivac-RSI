import sys
import types
from types import SimpleNamespace

import pytest

from rsiplat.iteration_stop import IterationStop
from rsiplat.runner.engines import DshHarness
from rsiplat.runner.harness import HarnessTurnResult
from rsiplat.runner.iteration_session import run_iteration_session
from rsiplat.runner.own_loop import run_owned_session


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


@pytest.mark.parametrize('loop',['agent_owned','legacy'])
def test_refusal_does_not_trigger_hidden_retry_or_new_host_research_prompt(tmp_path,loop):
    calls=[]
    class Harness:
        def run_turn(self,prompt,session_id=None):
            calls.append(prompt)
            return HarnessTurnResult((),status='error',error='model stopped: content_filter',error_kind='provider_refusal')
    stop=IterationStop.from_mapping({'mode':'attempts','min_attempts':5,'max_attempts':5})
    runner=run_owned_session if loop=='agent_owned' else run_iteration_session
    report=runner(Harness(),prompt='original objective',workdir=tmp_path,session_id='same-session',stop=stop)
    assert report['stop']=='provider_refusal'
    assert calls==['original objective'] and report['completed_attempts']==0


def test_attempt_count_cannot_mask_provider_refusal(tmp_path):
    class Harness:
        def run_turn(self,prompt,session_id=None):
            return HarnessTurnResult((),status='error',error='provider refused',error_kind='provider_refusal')
    report=run_owned_session(Harness(),prompt='objective',workdir=tmp_path,
        stop=IterationStop.from_mapping({'mode':'attempts','min_attempts':1,'max_attempts':1}),
        progress_reader=lambda:{'completed_attempts':1,'feedback_read':True})
    assert report['stop']=='provider_refusal' and report['completed_attempts']==1
