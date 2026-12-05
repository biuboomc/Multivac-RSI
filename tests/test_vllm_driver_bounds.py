"""Receipt/request contracts only; no claim of real vLLM enforcement."""
import hashlib
import json
from pathlib import Path

import pytest
from multivac_rsi.agent_driver import AgentDriverSpec

from multivac_rsi_serving_builtin import vllm_bounds as module


def bound(tmp_path,**changes):
    driver=AgentDriverSpec(kind='local_serve',base_url='http://reviewed/v1',model='reviewed')
    evidence=tmp_path/'evidence.json';evidence.write_text('{"contract_fixture_only":true}')
    artifact={'path':str(evidence.resolve()),'sha256':hashlib.sha256(evidence.read_bytes()).hexdigest()}
    receipt=tmp_path/'receipt.json'
    receipt.write_text(json.dumps({'schema_version':'multivac_rsi.vllm_context_bound.v1','base_url':driver.base_url,
        'model':driver.model,'max_model_len':262144,'single_sequence_prompt_limit_verified':True,
        'completion_limit_verified':True,'implementation':artifact,'negative_test':artifact,**changes}))
    return module.create(driver=driver,receipt=receipt,receipt_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest())


def request(**changes):
    return json.dumps({'model':'reviewed','messages':[{'role':'user','content':'hello'}],
        'stream':True,'max_tokens':128000,**changes}).encode()


def test_conservative_total_preserves_generation_and_counts_input(tmp_path):
    adapter=bound(tmp_path);payload=request()
    assert adapter.bound_request('/chat/completions',payload)==390144
    assert json.loads(payload)['max_tokens']==128000
    assert adapter.bound_request('/chat/completions',request(store=False))==390144


@pytest.mark.parametrize('field,flag',[('reasoning_content','reasoning_text_replay_verified'),
                                    ('reasoning','reasoning_alias_text_replay_verified')])
def test_textual_assistant_reasoning_replay_uses_same_context_bound(tmp_path,field,flag):
    payload=request(messages=[{'role':'assistant','content':None,field:'think before invoking tools',
                               'tool_calls':[{'id':'call-1','type':'function','function':{'name':'status','arguments':'{}'}}]},
                              {'role':'tool','tool_call_id':'call-1','content':'running'}])
    assert bound(tmp_path,**{flag:True}).bound_request('/chat/completions',payload)==390144
    with pytest.raises(ValueError,match='deployment evidence'):
        bound(tmp_path).bound_request('/chat/completions',payload)
    for role,value in [('user','text'),('assistant',{}),('assistant',[{'type':'text','text':'opaque'}]),('assistant',None)]:
        with pytest.raises(ValueError):
            bound(tmp_path,**{flag:True}).bound_request('/chat/completions',request(messages=[{'role':role,'content':None,field:value}]))
    other='reasoning_alias_text_replay_verified' if field=='reasoning_content' else 'reasoning_text_replay_verified'
    with pytest.raises(ValueError,match='deployment evidence'):
        bound(tmp_path,**{other:True}).bound_request('/chat/completions',payload)


@pytest.mark.parametrize('extra',[{'n':2},{'best_of':2},{'truncate_prompt_tokens':1},
    {'model':'other'},{'max_completion_tokens':128000},{'max_tokens':None},
    {'max_tokens':True},{'store':True},{'store':0},{'tools':[{'type':'web_search'}]},
    {'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'http://image'}}]}]}])
def test_uncovered_requests_refused_before_admission(tmp_path,extra):
    with pytest.raises(ValueError):bound(tmp_path).bound_request('/chat/completions',request(**extra))


@pytest.mark.parametrize('change',[{'max_model_len':True},{'max_model_len':0},
    {'model':'other'},{'completion_limit_verified':False}])
def test_inadequate_or_mismatched_evidence_refused(tmp_path,change):
    with pytest.raises(ValueError):bound(tmp_path,**change)


def test_duplicate_request_key_refused(tmp_path):
    with pytest.raises(ValueError,match='duplicate'):
        bound(tmp_path).bound_request('/chat/completions',b'{"model":"reviewed","model":"other"}')


# -- input modalities are deployment evidence -----------------------------------------

IMAGE = 'data:image/png;base64,iVBORw0KGgo='


def vision_bound(tmp_path, *, image_input=True, **changes):
    driver=AgentDriverSpec(kind='local_serve',base_url='http://reviewed/v1',model='reviewed',image_input=image_input)
    evidence=tmp_path/'evidence.json';evidence.write_text('{"contract_fixture_only":true}')
    artifact={'path':str(evidence.resolve()),'sha256':hashlib.sha256(evidence.read_bytes()).hexdigest()}
    receipt=tmp_path/'receipt.json'
    receipt.write_text(json.dumps({'schema_version':'multivac_rsi.reviewed_context_bound.v1','base_url':driver.base_url,
        'model':driver.model,'max_model_len':262144,'single_sequence_prompt_limit_verified':True,
        'completion_limit_verified':True,'implementation':artifact,'negative_test':artifact,**changes}))
    return module.create(driver=driver,receipt=receipt,receipt_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest())


def image_request(url=IMAGE, **part):
    return request(messages=[{'role':'user','content':[{'type':'text','text':'read the spectrum'},
                                                       {'type':'image_url','image_url':{'url':url,**part}}]}])


def test_a_receipt_that_verified_images_admits_inline_image_parts(tmp_path):
    adapter=vision_bound(tmp_path,input_modalities=['text','image'])
    assert adapter.capabilities()['input_modalities']==['text','image']
    assert adapter.bound_request('/chat/completions',image_request())==390144
    assert adapter.bound_request('/chat/completions',image_request(detail='high'))==390144
    for bad in (image_request(url='http://elsewhere/x.png'), image_request(url='file:///etc/passwd'),
                request(messages=[{'role':'user','content':[{'type':'input_audio','input_audio':{}}]}]),
                request(messages=[{'role':'user','content':[]}])):
        with pytest.raises(ValueError,match='covered'):
            adapter.bound_request('/chat/completions',bad)


def test_a_text_only_receipt_refuses_images_and_a_vision_driver(tmp_path):
    adapter=vision_bound(tmp_path,image_input=False)
    assert adapter.capabilities()['input_modalities']==['text']
    with pytest.raises(ValueError,match='multimodal input is not covered'):
        adapter.bound_request('/chat/completions',image_request())
    with pytest.raises(ValueError,match='does not verify image input'):
        vision_bound(tmp_path)
    with pytest.raises(ValueError,match='does not verify image input'):
        vision_bound(tmp_path,input_modalities=['text'])
    for bad in (['image'],['text','text'],['text','audio'],'text'):
        with pytest.raises(ValueError,match='input modalities'):
            vision_bound(tmp_path,image_input=False,input_modalities=bad)


def test_the_static_declaration_matches_what_the_receipt_will_admit():
    assert module.create.input_modalities(AgentDriverSpec(kind='local_serve',base_url='http://r/v1',model='r',
                                                          image_input=True))==('text','image')
    assert module.create.input_modalities(AgentDriverSpec(kind='local_serve',base_url='http://r/v1',model='r'))==('text',)
