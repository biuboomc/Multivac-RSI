"""Deployment extension cannot replace research policy or bypass service guard."""
import json
from types import SimpleNamespace

import pytest

from multivac_rsi.agent_driver import AgentDriverSpec
from multivac_rsi.agent_process import AgentProcessSpec
from multivac_rsi.managed_driver import prepare_managed_driver
from multivac_rsi.run_config import RunConfig, run_from_config
from test_run_config import setup_config


def spec():
    return AgentProcessSpec('dsh', AgentDriverSpec(kind='local_serve',base_url='http://pending/v1',model='test',timeout_s=7200),
        env={'RSI_MAX_TOKENS':'128000'},driver_transport={'kind':'budgeted_proxy','bounds_plugin':'proof'})


def test_deployment_can_bind_endpoint_evidence_only(tmp_path,monkeypatch):
    observed=[]
    class Guard:
        def __init__(self,host,name,driver,**kwargs):
            observed.append((host,name,driver,kwargs))
        def request(self):
            from contextlib import nullcontext
            return nullcontext()
    monkeypatch.setattr('multivac_rsi.managed_driver.DriverServiceGuard',Guard)
    (tmp_path/'control').mkdir()
    host=SimpleNamespace(run_dir=tmp_path)
    class Service:
        def prepare(self,host,driver):
            return {'base_url':'http://live/v1','service_binding':'managed','bounds_options':{'receipt':'proof'}}
        def close(self,host):pass
    before=spec()
    bound=prepare_managed_driver(host,Service(),before)
    assert bound.driver.model==before.driver.model
    assert bound.driver.timeout_s==7200 and bound.env==before.env
    assert bound.harness==before.harness and bound.timeout_s==before.timeout_s
    assert observed[0][0] is host and observed[0][3]['require_process_identity'] is True
    assert bound.driver_transport['service_identity']=='process'
    assert json.loads((tmp_path/'control/managed_driver.json').read_text())['driver']['base_url']=='http://live/v1'


def test_service_cannot_return_research_instructions(tmp_path):
    class Service:
        def prepare(self,host,driver):return {'prompt':'Host-written next action'}
        def close(self,host):pass
    with pytest.raises(ValueError,match='endpoint'):
        prepare_managed_driver(SimpleNamespace(run_dir=tmp_path),Service(),spec())


def test_unbound_service_refused(tmp_path):
    class Service:
        def prepare(self,host,driver):return {'base_url':'http://live/v1','service_binding':'external','bounds_options':{}}
        def close(self,host):pass
    with pytest.raises(ValueError,match='not bound'):
        prepare_managed_driver(SimpleNamespace(run_dir=tmp_path),Service(),spec())


def test_service_failure_drains_host_and_closes_plugin(tmp_path,monkeypatch):
    path,raw=setup_config(tmp_path)
    raw['driver_service']={'plugin':'managed','options':{}}
    raw['agent']['driver_transport']={'kind':'budgeted_proxy','bounds_plugin':'proof'}
    path.write_text(json.dumps(raw))
    events=[]
    class Service:
        def prepare(self,host,driver):
            events.append('prepare')
            raise RuntimeError('failed')
        def close(self,host):events.append('service_close')
    class Entry:
        def __init__(self,name,factory):self.name=name;self.factory=factory
        def load(self):return self.factory
    monkeypatch.setattr('multivac_rsi.plugin_reference.metadata.entry_points',lambda:{
        'multivac_rsi.driver_services':[Entry('managed',Service)],'multivac_rsi.driver_bounds':[Entry('proof',object)]})
    from multivac_rsi.host import Host
    original=Host.close
    def close(host):
        original(host);events.append('host_drained')
    monkeypatch.setattr(Host,'close',close)
    config=RunConfig.load(path)
    assert config.to_dict()['driver_service']==raw['driver_service']
    with pytest.raises(RuntimeError):run_from_config(config)
    assert events==['prepare','host_drained','service_close']


def test_managed_service_resume_refused_before_allocation(tmp_path,monkeypatch):
    path,raw=setup_config(tmp_path)
    raw['driver_service']={'plugin':'managed','options':{}}
    path.write_text(json.dumps(raw))
    config=RunConfig.load(path)
    monkeypatch.setattr(RunConfig,'check',lambda self:None)
    with pytest.raises(ValueError,match='restoration'):
        run_from_config(config,resume=object())
    assert not (tmp_path/'run').exists()
