"""Configured API admission boundaries; no claim of physical isolation."""
import sys
import pytest
from conftest import make_task
from multivac_rsi.host import Host
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.lease import Role,LeaseSpec,LeaseRejected
from multivac_rsi.compute.service_scope import ServiceAccess,CURRENT_SERVICE_ACCESS
from multivac_rsi.agent_gate import AgentGateHandler


class CountingBackend(LocalProcessBackend):
    def __init__(self,root):super().__init__(root);self.provisions=0
    def provision(self,resolved):
        self.provisions+=1
        return super().provision(resolved)


@pytest.mark.parametrize('role,service',[(Role.TRAIN,'train'),(Role.INFER,'infer'),(Role.ENV,'env')])
def test_service_only_role_rejects_raw_admission_but_service_executes(tmp_path,role,service):
    task=make_task(strict=False,train_gpu=0,extra={'service_only_roles':[role.value]})
    backend=CountingBackend(tmp_path/'units');host=Host.create(task,backend,tmp_path/'run')
    spec=LeaseSpec(role,'cpu-label',30,gpu=0,cpu=1,mem_gb=1)
    raw=host.agent_context().compute
    gate=AgentGateHandler(raw,gateway=host.gateway,describe_view=host.compatibility_layer().describe)
    try:
        with pytest.raises(LeaseRejected,match='authorized service'):raw.request(spec)
        denied=gate.handle({'op':'lease.request','role':role.value,'image':'cpu-label','timeout_s':30,'gpu':0})
        assert denied['ok'] is False and denied['error']['code']=='authz'
        assert backend.provisions==0
        routes=gate.handle({'op':'describe'})['result']['request_routes']
        assert routes[role.value]=={'direct':False,'services':[service]}
        assert routes['worker']['direct'] is True
        trusted=host.gateway.service_compute(service).for_operation('protocol','one','a'*64,'b'*64)
        fake=ServiceAccess(trusted._access.owner);token=CURRENT_SERVICE_ACCESS.set(fake)
        try:
            with pytest.raises(LeaseRejected):raw.request(spec)
        finally:CURRENT_SERVICE_ACCESS.reset(token)
        assert backend.provisions==0
        lease=trusted.request(spec);trusted.wait(lease,'READY',2)
        assert trusted.exec(lease,[sys.executable,'-c','print("service result")'],10).stdout.strip()=='service result'
        with pytest.raises(LeaseRejected):raw.exec(lease,[sys.executable,'-c','print(1)'],10)
        trusted.release(lease)
        assert backend.provisions==1
        # Host supervision still uses its explicit authority, with the same budgets.
        supervised=host.host_compute().request(spec);host.host_compute().release(supervised)
        assert backend.provisions==2
    finally:host.close()


@pytest.mark.parametrize('selection',['train',['train','train'],['unknown'],['heval'],[True],['worker']])
def test_invalid_service_only_configuration_is_rejected_before_admission(tmp_path,selection):
    backend=CountingBackend(tmp_path/'units')
    task=make_task(strict=False,train_gpu=0,extra={'service_only_roles':selection})
    with pytest.raises(ValueError):Host.create(task,backend,tmp_path/'run')
    assert backend.provisions==0


def test_custom_service_can_own_configured_role_without_task_name_checks(tmp_path):
    task=make_task(strict=False,train_gpu=0,extra={'service_only_roles':['worker'],
        'service_scopes':{'custom_lab':{'roles':['worker']}}})
    backend=CountingBackend(tmp_path/'units');host=Host.create(task,backend,tmp_path/'run')
    try:
        spec=LeaseSpec(Role.WORKER,'cpu-label',30,gpu=0)
        with pytest.raises(LeaseRejected):host.agent_context().compute.request(spec)
        assert host.gateway.agent_request_routes()['worker']=={'direct':False,'services':['custom_lab']}
        service=host.gateway.service_compute('custom_lab');lease=service.request(spec);service.release(lease)
        assert backend.provisions==1
    finally:host.close()
