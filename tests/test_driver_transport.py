import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from rsiplat.agent_driver import AgentDriverSpec
from rsiplat.agent_process import AgentProcessSpec,configured_agent_env,DRIVER_CREDENTIAL_ENV
from rsiplat.driver_transport import configured_driver_transport,BOUND_VERSION,SCOPE_ENV
from rsiplat.runner.driver_errors import proxy_error_kind


@pytest.fixture
def local_driver_host(gpu_host):
    gpu_host.task=replace(gpu_host.task,isolation_label='dev-open')
    gpu_host.gateway.task=gpu_host.task
    return gpu_host


def selected(monkeypatch,*,enforced=True):
    closed=[]
    class Bound:
        def capabilities(self):return {'version':BOUND_VERSION,'enforced_total_tokens':enforced,'protocols':['responses','chat_completions']}
        def bound_request(self,path,payload):return 100
        def close(self):closed.append(True)
    entry=SimpleNamespace(load=lambda:lambda **kwargs:Bound())
    monkeypatch.setattr('rsiplat.driver_transport.selected_bound_entry',lambda name:entry)
    return closed


def spec():
    return AgentProcessSpec('dsh',AgentDriverSpec(kind='openai_compatible',base_url='http://upstream.invalid/v1',
        model='selected-model',api_key_env='UPSTREAM_KEY',timeout_s=7200),
        env={'RSI_MAX_TOKENS':'128000'},driver_transport={'kind':'budgeted_proxy','bounds_plugin':'test-bound'})


def test_host_binding_transforms_only_runtime_driver_and_never_forwards_upstream_key(local_driver_host,monkeypatch):
    gpu_host=local_driver_host
    closed=selected(monkeypatch);monkeypatch.setenv('UPSTREAM_KEY','upstream-secret')
    original=spec()
    try:
        with configured_driver_transport(gpu_host,original) as binding:
            env=configured_agent_env(binding.spec,credential_override=binding.credential)
            assert env[DRIVER_CREDENTIAL_ENV]==env['OPENAI_API_KEY']==binding.credential
            assert env[DRIVER_CREDENTIAL_ENV]!='upstream-secret'
            assert 'upstream-secret' not in json.dumps(env)
            assert 'UPSTREAM_KEY' not in env
            assert binding.spec.driver.model==original.driver.model
            assert binding.spec.driver.timeout_s==7200
            assert env['RSI_MAX_TOKENS']=='128000'
            assert SCOPE_ENV in env
            assert original.driver.base_url=='http://upstream.invalid/v1'
            assert binding.spec.driver.base_url.startswith('http://127.0.0.1:')
        assert closed==[True]
    finally:gpu_host.close()


def test_capability_refusal_closes_plugin_before_opening_proxy(local_driver_host,monkeypatch):
    gpu_host=local_driver_host
    closed=selected(monkeypatch,enforced=False)
    monkeypatch.setattr('rsiplat.driver_transport.DriverStreamProxy',lambda *args,**kwargs:pytest.fail('must not open'))
    try:
        with pytest.raises(ValueError,match='enforced'):
            with configured_driver_transport(gpu_host,spec()):pass
        assert closed==[True]
    finally:gpu_host.close()


def test_compute_proxy_requires_explicit_address_before_plugin_load(gpu_host,monkeypatch):
    monkeypatch.setattr('rsiplat.driver_transport.selected_bound_entry',lambda name:pytest.fail('not yet'))
    try:
        with pytest.raises(ValueError,match='advertise_host'):
            with configured_driver_transport(gpu_host,spec(),worker={}):pass
    finally:gpu_host.close()


def test_local_launch_strips_original_credential_environment(local_driver_host,monkeypatch):
    gpu_host=local_driver_host
    from rsiplat.agent_process import run_agent_process
    selected(monkeypatch);monkeypatch.setenv('UPSTREAM_KEY','upstream-secret')
    observed=[]
    def launch(host,transient,**kwargs):
        observed.append((transient,kwargs))
        assert kwargs['upstream_key_env']=='UPSTREAM_KEY'
        assert kwargs['credential_override']!='upstream-secret'
        return {'ok':True,'stop':'agent'}
    monkeypatch.setattr('rsiplat.agent_process._run_agent_process',launch)
    try:
        assert run_agent_process(gpu_host,spec())['ok']
        assert len(observed)==1 and not observed[0][0].driver_transport
    finally:gpu_host.close()


@pytest.mark.parametrize('code,expected',[('budget_exhausted','budget_exhausted'),('usage_unresolved','driver_usage_unresolved')])
def test_wrapped_sdk_error_requires_selected_scope(code,expected):
    body={'error':{'type':'platform_driver_error','scope_id':'scope-1','code':code}}
    failure={'code':'PI_AI_ERROR','message':'402 '+json.dumps(body)}
    assert proxy_error_kind(failure,'scope-1')==expected
    assert proxy_error_kind(failure,None) is None
    assert proxy_error_kind(failure,'other') is None
    unwrapped={'code':'PI_AI_ERROR','message':'402: '+json.dumps(body['error'])}
    assert proxy_error_kind(unwrapped,'scope-1')==expected
    assert proxy_error_kind(unwrapped,'other') is None
    assert proxy_error_kind({**unwrapped,'code':'INVALID_REQUEST'},'scope-1')==expected
    assert proxy_error_kind({'code':'INVALID_REQUEST','message':'usage_unresolved'},'scope-1') is None
    assert proxy_error_kind({'code':'PI_AI_ERROR','message':failure['message']+' '+unwrapped['message']},'scope-1') is None
    assert proxy_error_kind({'code':'other','message':failure['message']},'scope-1') is None
    assert proxy_error_kind({'code':'PI_AI_ERROR','message':'model mentions budget_exhausted'},'scope-1') is None


def test_ambiguous_error_receipt_does_not_set_stop_kind():
    value='{"error":{"type":"platform_driver_error","scope_id":"scope","code":"budget_exhausted","code":"usage_unresolved"}}'
    assert proxy_error_kind({'code':'PI_AI_ERROR','message':value},'scope') is None
