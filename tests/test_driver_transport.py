import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from multivac_rsi.agent_driver import AgentDriverSpec
from multivac_rsi.agent_process import AgentProcessSpec,configured_agent_env,DRIVER_CREDENTIAL_ENV
from multivac_rsi.driver_transport import configured_driver_transport,BOUND_VERSION,SCOPE_ENV
from multivac_rsi.runner.driver_errors import proxy_error_kind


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
    monkeypatch.setattr('multivac_rsi.driver_transport.selected_bound_entry',lambda name:entry)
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
    monkeypatch.setattr('multivac_rsi.driver_transport.DriverStreamProxy',lambda *args,**kwargs:pytest.fail('must not open'))
    try:
        with pytest.raises(ValueError,match='enforced'):
            with configured_driver_transport(gpu_host,spec()):pass
        assert closed==[True]
    finally:gpu_host.close()


def test_compute_proxy_requires_explicit_address_before_plugin_load(gpu_host,monkeypatch):
    monkeypatch.setattr('multivac_rsi.driver_transport.selected_bound_entry',lambda name:pytest.fail('not yet'))
    try:
        with pytest.raises(ValueError,match='advertise_host'):
            with configured_driver_transport(gpu_host,spec(),worker={}):pass
    finally:gpu_host.close()


def test_compute_proxy_bypasses_image_egress_proxy_for_advertised_host(gpu_host,monkeypatch):
    from multivac_rsi.compute.backend import NetworkMode
    from multivac_rsi.compute.lease import Role
    roles=dict(gpu_host.gateway.task.roles)
    roles[Role.AGENT]=replace(roles[Role.AGENT],network=NetworkMode.OPEN)
    gpu_host.gateway.task=replace(gpu_host.gateway.task,roles=roles)
    selected(monkeypatch);monkeypatch.setenv('UPSTREAM_KEY','upstream-secret')
    original=replace(spec(),env={'NO_PROXY':'localhost,127.0.0.1','no_proxy':'control.internal'},
        driver_transport={**dict(spec().driver_transport),'advertise_host':'host.containers.internal'})
    try:
        with configured_driver_transport(gpu_host,original,worker={'role':'agent'}) as binding:
            env=configured_agent_env(binding.spec,credential_override=binding.credential)
            expected='localhost,127.0.0.1,control.internal,host.containers.internal'
            assert env['NO_PROXY']==expected
            assert env['no_proxy']==expected
    finally:gpu_host.close()


def test_local_launch_strips_original_credential_environment(local_driver_host,monkeypatch):
    gpu_host=local_driver_host
    from multivac_rsi.agent_process import run_agent_process
    selected(monkeypatch);monkeypatch.setenv('UPSTREAM_KEY','upstream-secret')
    observed=[]
    def launch(host,transient,**kwargs):
        observed.append((transient,kwargs))
        assert kwargs['upstream_key_env']=='UPSTREAM_KEY'
        assert kwargs['credential_override']!='upstream-secret'
        return {'ok':True,'stop':'agent'}
    monkeypatch.setattr('multivac_rsi.agent_process._run_agent_process',launch)
    try:
        assert run_agent_process(gpu_host,spec())['ok']
        assert len(observed)==1 and not observed[0][0].driver_transport
    finally:gpu_host.close()


@pytest.mark.parametrize('code,expected',[('budget_exhausted','budget_exhausted'),('usage_unresolved','driver_usage_unresolved'),
    ('driver_service_unavailable','driver_service_unavailable'),('driver_upstream_failed','driver_upstream_failed')])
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


def test_the_journal_separates_a_client_that_never_got_a_byte():
    """Three facts, three names.

    ``driver_client_disconnect`` is documented as a client that left mid-reply:
    the upstream answered and the request is settled. A client that was already
    gone when the slot came free is the opposite in every part that matters --
    nothing sent, nothing billed -- and counting the two together is what hid
    20 fully-charged, undelivered requests inside one run's journal.
    """
    from multivac_rsi.driver_proxy import failure_event
    assert failure_event({'client_disconnect': True, 'response_started': True}) == \
        'driver_client_disconnect'
    assert failure_event({'client_disconnect': True, 'before_dispatch': True,
                          'response_started': False}) == 'driver_client_gone_before_dispatch'
    assert failure_event({'code': 'driver_service_busy'}) == 'driver_refused_request'
    assert failure_event({}) == 'driver_upstream_failure'


def test_ambiguous_error_receipt_does_not_set_stop_kind():
    value='{"error":{"type":"platform_driver_error","scope_id":"scope","code":"budget_exhausted","code":"usage_unresolved"}}'
    assert proxy_error_kind({'code':'PI_AI_ERROR','message':value},'scope') is None


def test_missing_or_stopped_service_refuses_before_plugin_load(local_driver_host,monkeypatch):
    from dataclasses import replace
    from multivac_rsi.compute.lease import LeaseSpec,Role
    from multivac_rsi.driver_service import register_driver_service,DriverServiceUnavailable
    host=local_driver_host
    original=spec()
    configured=replace(original,driver_transport={**dict(original.driver_transport),'service_binding':'driver-v1'})
    monkeypatch.setattr('multivac_rsi.driver_transport.selected_bound_entry',lambda name:pytest.fail('must not load plugin'))
    with pytest.raises(ValueError,match='not bound'):
        with configured_driver_transport(host,configured):pass
    compute=host.host_compute();lease=compute.request(LeaseSpec(Role.DEPLOY,'image',60,gpu=0))
    compute.wait(lease,'READY',timeout_s=10)
    register_driver_service(host,name='driver-v1',lease_id=lease,base_url=original.driver.base_url,model=original.driver.model)
    compute.release(lease)
    with pytest.raises(DriverServiceUnavailable):
        with configured_driver_transport(host,configured):pass


def test_live_proxy_returns_scoped_service_stop_without_upstream_admission(local_driver_host,monkeypatch):
    from dataclasses import replace
    from urllib.request import Request,build_opener,ProxyHandler
    from urllib.error import HTTPError
    from multivac_rsi.compute.lease import LeaseSpec,Role
    from multivac_rsi.driver_service import register_driver_service
    from multivac_rsi.budget import LedgerKind
    host=local_driver_host;original=spec();closed=selected(monkeypatch)
    monkeypatch.setenv('UPSTREAM_KEY','unused-original-key')
    compute=host.host_compute();lease=compute.request(LeaseSpec(Role.DEPLOY,'image',60,gpu=0))
    compute.wait(lease,'READY',timeout_s=10)
    register_driver_service(host,name='driver-v1',lease_id=lease,base_url=original.driver.base_url,model=original.driver.model)
    configured=replace(original,driver_transport={**dict(original.driver_transport),'service_binding':'driver-v1'})
    with configured_driver_transport(host,configured) as binding:
        compute.release(lease)
        payload=json.dumps({'model':original.driver.model,'stream':True,'max_tokens':1}).encode()
        request=Request(binding.spec.driver.base_url+'/chat/completions',data=payload,
            headers={'Authorization':'Bearer '+binding.credential,'Content-Type':'application/json'})
        with pytest.raises(HTTPError) as rejected:
            build_opener(ProxyHandler({})).open(request,timeout=3)
        assert rejected.value.code==409
        body=json.loads(rejected.value.read())
        assert body['error']['code']=='driver_service_unavailable'
        assert body['error']['scope_id']==binding.spec.env[SCOPE_ENV]
        assert not host.ledger.of_kind(LedgerKind.LLM_REQUEST)
    assert closed==[True]


def test_dsh_server_code_carries_the_scoped_upstream_failure():
    body={'type':'platform_driver_error','code':'driver_upstream_failed','message':'driver_upstream_failed','scope_id':'scope-1'}
    failure={'code':'SERVER','message':'502: '+json.dumps(body)}
    assert proxy_error_kind(failure,'scope-1') is None
    assert proxy_error_kind(failure,'scope-1',codes=frozenset({'server'}))=='driver_upstream_failed'
    assert proxy_error_kind(failure,'other',codes=frozenset({'server'})) is None
