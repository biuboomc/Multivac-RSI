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
