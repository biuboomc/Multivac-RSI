"""Bad protocol fields must not silently change the allocated resource shape."""
from argparse import Namespace

import pytest

from fakes import TEST_RUNNER_IMAGE, TEST_RUNNER_DIGEST

from multivac_rsi.agent_gate import AgentGateHandler
from multivac_rsi.agent_cli import cmd_lease_request


def handler(host):
    return AgentGateHandler(host.agent_context().compute,gateway=host.gateway)


def request():
    return {'op':'lease.request','role':'train','image':TEST_RUNNER_IMAGE,
            'gpu':1,'cpu':8,'mem_gb':128,'timeout_s':7200}


@pytest.mark.parametrize('bad,canonical',[('mem','mem_gb'),('disk','disk_gb'),('timeout','timeout_s'),('gpu_mem','gpu_mem_gb')])
def test_cli_style_fields_are_rejected_before_allocation(gpu_host,bad,canonical):
    payload=request()
    payload.pop(canonical,None)
    payload[bad]=128
    response=handler(gpu_host).handle(payload)
    assert response['ok'] is False
    assert canonical in response['error']['message']
    assert not gpu_host.backend.provisioned


def test_direct_request_exposes_accepted_shape_without_policy_or_scheduler(gpu_host):
    response=handler(gpu_host).handle(request())
    assert response['ok'] is True
    resources=response['result']['resources']
    assert resources['mem_gb']==128 and resources['cpu']==8 and resources['gpu']==1
    assert resources['timeout_s']==7200
    assert gpu_host.backend.provisioned[0].spec.mem_gb==128
    assert set(resources)=={'role','image','gpu','gpu_mem_gb','cpu','mem_gb','disk_gb','exclusive','timeout_s'}


def test_requester_field_cannot_change_the_request_identity(gpu_host):
    payload=request();payload['requester']='host'
    response=handler(gpu_host).handle(payload)
    assert response['ok'] is False and not gpu_host.backend.provisioned


def test_cli_translates_memory_and_keeps_opaque_id_output(gpu_host,monkeypatch,capsys):
    gateway_handler=handler(gpu_host)
    seen=[]
    def call(operation,payload,**kwargs):
        seen.append(payload)
        return gateway_handler.handle({'op':operation,**payload})
    monkeypatch.setattr('multivac_rsi.agent_cli._call',call)
    args=Namespace(role='train',image=request()['image'],timeout=7200,gpu=1,cpu=8,mem=128,
                   disk=20,shared=False,label='',gpu_mem=None,raw=False,json=False)
    assert cmd_lease_request(args)==0
    assert seen[0]['mem_gb']==128 and 'mem' not in seen[0]
    assert capsys.readouterr().out.strip().startswith('lease-')
