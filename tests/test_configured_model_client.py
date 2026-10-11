"""Trusted Monitor/Judge clients share the same root admission as Agent calls."""
import io
import json
from types import SimpleNamespace
import pytest

from rsiplat.agent_driver import AgentDriverSpec
from rsiplat.driver_transport import configured_model_client,BOUND_VERSION
from rsiplat.driver_requests import DriverUsageUnavailable


def selected(monkeypatch):
    closed=[]
    bound=SimpleNamespace(capabilities=lambda:{'version':BOUND_VERSION,'enforced_total_tokens':True,'protocols':['chat_completions']},
        bound_request=lambda path,payload:100,close=lambda:closed.append(True))
    monkeypatch.setattr('rsiplat.driver_transport.selected_bound_entry',lambda name:SimpleNamespace(load=lambda:lambda **kwargs:bound))
    return closed


def response(usage=True):
    value={'choices':[{'message':{'content':'accepted'}}]}
    if usage:value['usage']={'prompt_tokens':20,'completion_tokens':2,'total_tokens':22}
    return io.BytesIO(json.dumps(value).encode())


def test_direct_client_settles_same_host_budget_without_proxy(gpu_host,monkeypatch):
    closed=selected(monkeypatch)
    driver=AgentDriverSpec(kind='local_serve',base_url='http://local.invalid/v1',model='monitor')
    before=gpu_host.budget.remaining().llm_tokens
    with configured_model_client(gpu_host,driver,{'kind':'budgeted_proxy','bounds_plugin':'fixture'},
                                 opener=lambda request,timeout:response()) as client:
        assert client.request_budget_owner is gpu_host.budget
        assert client.complete('classify',max_tokens=2)=='accepted'
    assert gpu_host.budget.remaining().llm_tokens==before-22
    assert closed==[True]
    with pytest.raises(RuntimeError,match='context is closed'):
        client.complete('late request',max_tokens=2)
    assert gpu_host.budget.remaining().llm_tokens==before-22


def test_missing_receipt_keeps_conservative_reservation(gpu_host,monkeypatch):
    selected(monkeypatch)
    before=gpu_host.budget.remaining().llm_tokens
    driver=AgentDriverSpec(base_url='http://local.invalid/v1',model='judge')
    with configured_model_client(gpu_host,driver,{'kind':'budgeted_proxy','bounds_plugin':'fixture'},
                                 opener=lambda request,timeout:response(False)) as client:
        with pytest.raises(DriverUsageUnavailable):client.complete('classify',max_tokens=2)
    assert gpu_host.budget.remaining().llm_tokens==before-100


def test_direct_client_requires_bound_and_refuses_foreign_service(gpu_host):
    driver=AgentDriverSpec(base_url='http://local.invalid/v1',model='monitor')
    with pytest.raises(ValueError,match='explicit request-bound'):
        with configured_model_client(gpu_host,driver,{}):pass
    with pytest.raises(ValueError,match='not bound'):
        with configured_model_client(gpu_host,driver,{'kind':'budgeted_proxy','bounds_plugin':'fixture','service_binding':'foreign'}):pass


def test_raw_inference_preserves_reasoning_and_request_parameters(gpu_host,monkeypatch):
    selected(monkeypatch);requests=[]
    def send(request,timeout):
        requests.append(json.loads(request.data))
        return io.BytesIO(json.dumps({'choices':[{'message':{'content':None,'reasoning_content':'thinking'}}],
            'usage':{'prompt_tokens':4,'completion_tokens':1,'total_tokens':5,
                     'completion_tokens_details':{'reasoning_tokens':1}}}).encode())
    spec=AgentDriverSpec(base_url='http://local.invalid/v1',model='thinking')
    with configured_model_client(gpu_host,spec,{'kind':'budgeted_proxy','bounds_plugin':'fixture'},opener=send) as client:
        value=client.request_json('/chat/completions',{'model':'thinking','messages':[{'role':'user','content':'judge'}],
                                                    'temperature':0,'max_tokens':1})
        assert value['choices'][0]['message']['reasoning_content']=='thinking'
        assert client.usage().get('completion_tokens')==1
        for operation,payload in [('/models',{'model':'thinking'}),('/chat/completions',{'model':'other'})]:
            with pytest.raises(ValueError):client.request_json(operation,payload)
    assert len(requests)==1 and requests[0]['temperature']==0 and requests[0]['max_tokens']==1
