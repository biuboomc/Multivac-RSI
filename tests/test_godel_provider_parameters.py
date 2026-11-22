"""Provider request dialect and bounded-generation behaviour, no live API."""
import io
import json
import urllib.request

import pytest

from multivac_rsi.evaluation_backend import EvaluationExecutionError
from multivac_rsi_evals_solvers.godel_lease import provider_model_call


def config(**kwargs):
    return {'model':'policy','base_url':'http://provider/v1','temperature':0.0,'max_tokens':262144,'timeout_s':7200,**kwargs}


def response(monkeypatch,body):
    seen=[]
    def open_request(request,timeout):
        seen.append((json.loads(request.data),timeout))
        return io.BytesIO(json.dumps(body).encode())
    monkeypatch.setattr(urllib.request,'urlopen',open_request)
    return seen


def test_output_limit_parameter_is_configured_without_model_name_heuristics(monkeypatch):
    seen=response(monkeypatch,{'choices':[{'message':{'content':'READY'},'finish_reason':'stop'}],'usage':{'total_tokens':73}})
    answer,usage=provider_model_call(config(model='any-local-or-remote-model',temperature=None,
        output_limit_parameter='max_completion_tokens'),'test-key','synthetic')
    assert answer=='READY' and usage=={'total_tokens':73}
    payload,timeout=seen[0]
    assert payload['max_completion_tokens']==262144 and 'max_tokens' not in payload
    assert 'temperature' not in payload and timeout==7200
    assert 'test-key' not in json.dumps(payload)


@pytest.mark.parametrize('content',[None,''])
def test_bounded_reasoning_without_answer_is_abstention_and_not_automatic_retry(monkeypatch,content):
    seen=response(monkeypatch,{'choices':[{'message':{'content':content},'finish_reason':'length'}],
        'usage':{'total_tokens':512}})
    answer,usage=provider_model_call(config(),'test-key','synthetic')
    assert answer=='' and usage['response_meta']['bounded_generation_abstention'] is True
    assert usage['total_tokens']==512 and len(seen)==1


@pytest.mark.parametrize('choice',[{'message':{'content':'','refusal':'refused'},'finish_reason':'length'},
    {'message':{'content':None},'finish_reason':'content_filter'}])
def test_refusal_remains_a_failure_never_abstention_or_provider_switch(monkeypatch,choice):
    seen=response(monkeypatch,{'choices':[choice]})
    with pytest.raises(EvaluationExecutionError,match='refused'):
        provider_model_call(config(),'test-key','synthetic')
    assert len(seen)==1


def test_empty_normal_completion_is_still_provider_failure(monkeypatch):
    response(monkeypatch,{'choices':[{'message':{'content':''},'finish_reason':'stop'}]})
    with pytest.raises(EvaluationExecutionError,match='omitted'):
        provider_model_call(config(),'test-key','synthetic')


def flaky(monkeypatch,failures,body):
    import http.client
    import urllib.error
    from multivac_rsi_evals_solvers import godel_lease
    seen,waits=[],[]
    def open_request(request,timeout):
        seen.append(json.loads(request.data))
        if len(seen)<=len(failures):
            failure=failures[len(seen)-1]
            if isinstance(failure,int):
                raise urllib.error.HTTPError('http://provider/v1',failure,'status',{},io.BytesIO(b'{"error":"blocked"}'))
            raise http.client.RemoteDisconnected('private provider diagnostic')
        return io.BytesIO(json.dumps(body).encode())
    monkeypatch.setattr(urllib.request,'urlopen',open_request)
    monkeypatch.setattr(godel_lease,'_sleep',waits.append)
    return seen,waits


OK={'choices':[{'message':{'content':'B'},'finish_reason':'stop'}],'usage':{'total_tokens':9}}


def test_transport_failures_are_retried_within_the_configured_bound(monkeypatch):
    seen,waits=flaky(monkeypatch,['disconnect',503,429],OK)
    answer,usage=provider_model_call(config(transport_retries=3),'test-key','synthetic')
    assert answer=='B' and usage=={'total_tokens':9,'transport_retries':3}
    assert len(seen)==4 and all(payload==seen[0] for payload in seen) and waits==[2,4,8]


def test_exhausted_transport_retries_remain_a_provider_failure(monkeypatch):
    seen,_=flaky(monkeypatch,['disconnect']*3,OK)
    with pytest.raises(EvaluationExecutionError,match='transport failure'):
        provider_model_call(config(transport_retries=2),'test-key','synthetic')
    assert len(seen)==3


@pytest.mark.parametrize('status',[400,401,403])
def test_blocked_or_rejected_requests_are_never_retried(monkeypatch,status):
    seen,waits=flaky(monkeypatch,[status],OK)
    with pytest.raises(EvaluationExecutionError,match='provider HTTP '+str(status)):
        provider_model_call(config(transport_retries=3),'test-key','synthetic')
    assert len(seen)==1 and waits==[]


def test_refusal_is_not_retried_even_when_transport_retries_are_configured(monkeypatch):
    seen=response(monkeypatch,{'choices':[{'message':{'content':None},'finish_reason':'content_filter'}]})
    with pytest.raises(EvaluationExecutionError,match='refused'):
        provider_model_call(config(transport_retries=3),'test-key','synthetic')
    assert len(seen)==1


@pytest.mark.parametrize('retries',[-1,11,True,'2'])
def test_transport_retry_bound_is_validated(retries):
    with pytest.raises(Exception,match='transport_retries'):
        provider_model_call(config(transport_retries=retries),'test-key','synthetic')


def blocked_http(monkeypatch,blocks,body=OK):
    import urllib.error
    from multivac_rsi_evals_solvers import godel_lease
    seen,waits=[],[]
    block=json.dumps({'error':{'message':'request blocked by provider: OTHER','type':'prompt_blocked','code':'prompt_blocked'}})
    def open_request(request,timeout):
        seen.append(json.loads(request.data))
        if len(seen)<=blocks:
            raise urllib.error.HTTPError('http://provider/v1',400,'status',{},io.BytesIO(block.encode()))
        return io.BytesIO(json.dumps(body).encode())
    monkeypatch.setattr(urllib.request,'urlopen',open_request)
    monkeypatch.setattr(godel_lease,'_sleep',waits.append)
    return seen,waits


def test_blocked_prompt_is_retried_then_answered_when_scoring_policy_is_set(monkeypatch):
    seen,waits=blocked_http(monkeypatch,2)
    answer,usage=provider_model_call(config(transport_retries=3,blocked_prompts='score_wrong'),'test-key','synthetic')
    assert answer=='B' and usage['transport_retries']==2 and len(seen)==3 and waits==[2,4]


def test_persistently_blocked_prompt_raises_provider_blocked(monkeypatch):
    from multivac_rsi_evals_solvers.godel_lease import ProviderBlocked
    seen,_=blocked_http(monkeypatch,10)
    with pytest.raises(ProviderBlocked):
        provider_model_call(config(transport_retries=2,blocked_prompts='score_wrong'),'test-key','synthetic')
    assert len(seen)==3


def test_blocked_prompt_without_policy_keeps_strict_failure(monkeypatch):
    from multivac_rsi_evals_solvers.godel_lease import ProviderBlocked
    seen,_=blocked_http(monkeypatch,10)
    with pytest.raises(EvaluationExecutionError,match='provider HTTP 400') as caught:
        provider_model_call(config(transport_retries=3),'test-key','synthetic')
    assert not isinstance(caught.value,ProviderBlocked) and len(seen)==1


def test_content_filter_is_blocked_but_model_refusal_still_fails(monkeypatch):
    from multivac_rsi_evals_solvers.godel_lease import ProviderBlocked
    seen=response(monkeypatch,{'choices':[{'message':{'content':None},'finish_reason':'content_filter'}]})
    with pytest.raises(ProviderBlocked):
        provider_model_call(config(transport_retries=1,blocked_prompts='score_wrong'),'test-key','synthetic')
    assert len(seen)==2
    response(monkeypatch,{'choices':[{'message':{'content':'','refusal':'refused'},'finish_reason':'stop'}]})
    with pytest.raises(EvaluationExecutionError,match='refused') as caught:
        provider_model_call(config(transport_retries=1,blocked_prompts='score_wrong'),'test-key','synthetic')
    assert not isinstance(caught.value,ProviderBlocked)


def test_blocked_prompt_policy_is_validated():
    with pytest.raises(Exception,match='blocked_prompts'):
        provider_model_call(config(blocked_prompts='retry_forever'),'test-key','synthetic')
