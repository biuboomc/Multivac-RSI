"""Actual CLI request shape and Host image resolution, not model autonomy evidence."""
from dataclasses import replace
import pytest
from conftest import make_task
from fakes import FakeGpuBackend
from multivac_rsi.host import Host
from multivac_rsi.agent_gate import AgentGateHandler
from multivac_rsi.agent_cli import main

PIN='registry.example/user/train@sha256:'+'a'*64
OTHER='registry.example/user/other@sha256:'+'b'*64


def test_cli_leaves_omitted_image_to_host_and_preserves_explicit_override(monkeypatch,capsys):
    seen=[]
    monkeypatch.setattr('multivac_rsi.agent_cli._call',lambda op,req,**kwargs:(seen.append(req) or {'ok':True,'result':{'id':'fixture'}}))
    monkeypatch.setenv('RSI_TRAIN_IMAGE',OTHER)
    assert main(['lease','request','--role','train','--gpu','1','--cpu','8','--mem','128'])==0
    assert 'image' not in seen[0]
    assert main(['lease','request','--role','train','--image',OTHER])==0
    assert seen[1]['image']==OTHER


@pytest.mark.parametrize('extra',[{'lease_images':{'train':PIN}}])
def test_missing_image_resolves_configured_train_pin_before_remote_allocation(tmp_path,extra):
    task=replace(make_task(strict=False,train_gpu=1),extra=extra)
    backend=FakeGpuBackend();host=Host.create(task,backend,tmp_path/'run')
    from multivac_rsi.compute.client import ComputeClient
    handler=AgentGateHandler(ComputeClient(host.gateway),gateway=host.gateway)
    try:
        response=handler.handle({'op':'lease.request','role':'train','gpu':1,'cpu':8,'mem_gb':128})
        assert response['ok'] is True
        assert next(iter(backend.units.values())).req.spec.image==PIN
        before=len(backend.units)
        denied=handler.handle({'op':'lease.request','role':'train','image':OTHER,'gpu':1})
        assert denied['ok'] is False and denied['error']['code']=='policy'
        assert len(backend.units)==before
    finally:host.close()


@pytest.mark.parametrize('extra',[{'lease_images':[]},{'lease_images':{'unknown':PIN}},
    {'lease_images':{'train':None}},{'train_image':PIN,'lease_images':{'train':OTHER}}])
def test_invalid_or_conflicting_defaults_refused_before_backend_allocation(tmp_path,extra):
    backend=FakeGpuBackend()
    with pytest.raises(ValueError):
        Host.create(replace(make_task(strict=False),extra=extra),backend,tmp_path/'run')
    assert not backend.units
