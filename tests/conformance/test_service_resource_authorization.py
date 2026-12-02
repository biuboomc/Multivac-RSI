"""API ownership boundaries using real CPU processes, not physical isolation."""
from dataclasses import replace
import sys
import pytest
from conftest import make_task
from test_durable_compute_retention import RetainingFixture
from test_tracked_execution_conformance import TrackingBackend
from multivac_rsi.host import Host
from multivac_rsi.compute.lease import Role,LeaseSpec,LeaseRejected,Requester
from multivac_rsi.compute.service_scope import ServiceAccess,CURRENT_SERVICE_ACCESS


@pytest.fixture
def protected(tmp_path):
    backend=TrackingBackend(tmp_path/'units')
    host=Host.create(make_task(strict=False,train_gpu=0),backend,tmp_path/'run')
    service=host.gateway.service_compute('train').for_operation('training','job','a'*64,'b'*64)
    lease=service.request(LeaseSpec(Role.TRAIN,'cpu-label',60,gpu=0));service.wait(lease,'READY',2)
    try:yield host,backend,service,lease
    finally:backend.pool.shutdown(wait=True);host.close()


@pytest.mark.parametrize('operation',['exec','put','get','wait','state','logs','release','open_session','connect_exec','machine_entry',
    'begin_execution','observe_execution','cancel_execution','execution_poll_delay','lease_readiness_timeout_s'])
def test_raw_agent_cannot_operate_known_service_lease(protected,operation):
    host,backend,service,lease=protected
    raw=host.agent_context().compute;ref=host.artifacts.add_text('data','input.txt')
    calls={
        'exec':lambda:raw.exec(lease,[sys.executable,'-c','print(1)'],10),
        'put':lambda:raw.put(lease,ref,'/input.txt'),'get':lambda:raw.get(lease,'/input.txt'),
        'wait':lambda:raw.wait(lease,'READY',1),'state':lambda:raw.state(lease),
        'logs':lambda:list(raw.logs(lease)),'release':lambda:raw.release(lease),
        'open_session':lambda:raw.open_session(lease),'connect_exec':lambda:raw.connect_exec(lease,['echo','x']),
        'machine_entry':lambda:raw.machine_entry(lease),
        'begin_execution':lambda:raw.begin_execution(lease,'one',['echo','x'],10),
        'observe_execution':lambda:raw.observe_execution(lease,'one'),
        'cancel_execution':lambda:raw.cancel_execution(lease,'one'),
        'execution_poll_delay':lambda:raw.execution_poll_delay(lease,1),
        'lease_readiness_timeout_s':lambda:raw.lease_readiness_timeout_s(lease)}
    with pytest.raises(LeaseRejected,match='owning service'):calls[operation]()
    assert service.state(lease).value=='READY' and backend.starts==0


def test_service_operation_cannot_borrow_peer_or_raw_resources(protected):
    host,_,service,lease=protected
    peer=host.gateway.service_compute('train').for_operation('training','other','c'*64,'d'*64)
    with pytest.raises(LeaseRejected):peer.exec(lease,['echo','x'],10)
    raw=host.agent_context().compute
    plain=raw.request(LeaseSpec(Role.TRAIN,'cpu-label',60,gpu=0));raw.wait(plain,'READY',2)
    with pytest.raises(LeaseRejected):service.exec(plain,['echo','x'],10)
    assert raw.exec(plain,[sys.executable,'-c','print(2)'],10).stdout.strip()=='2'
    assert service.exec(lease,[sys.executable,'-c','print(1)'],10).stdout.strip()=='1'
    raw.release(plain)


def test_owner_metadata_does_not_grant_runtime_access(protected):
    host,_,service,lease=protected
    fake=ServiceAccess(service._access.owner)
    token=CURRENT_SERVICE_ACCESS.set(fake)
    try:
        with pytest.raises(LeaseRejected):host.agent_context().compute.exec(lease,['echo','x'],10)
    finally:CURRENT_SERVICE_ACCESS.reset(token)
    with pytest.raises(LeaseRejected):host.gateway.service_compute('train',requester=Requester.AGENT)
    with pytest.raises(LeaseRejected):host.gateway.rebind_service_compute(lease,requester=Requester.AGENT)


def test_agent_gate_cannot_inject_service_access_or_requester(protected):
    from multivac_rsi.agent_gate import AgentGateHandler
    host,backend,_,lease=protected
    gate=AgentGateHandler(host.agent_context().compute,gateway=host.gateway)
    response=gate.handle({'op':'lease.exec','id':lease,'argv':[sys.executable,'-c','print(1)'],
        'timeout_s':10,'requester':'host','service_owner':host.gateway._live[lease].service_owner.to_dict()})
    assert response['ok'] is False
    assert response['error']['code']=='authz'
    assert backend.starts==0


def test_service_roles_are_configured_and_do_not_expand_task_permissions(protected,tmp_path):
    host,_,service,_=protected
    with pytest.raises(LeaseRejected):service.request(LeaseSpec(Role.INFER,'cpu-label',60,gpu=0))
    backend=TrackingBackend(tmp_path/'configured-units')
    task=make_task(strict=False,train_gpu=0,extra={'service_scopes':{'custom':{'roles':['infer','env']}}})
    configured=Host.create(task,backend,tmp_path/'configured-run')
    try:
        client=configured.gateway.service_compute('custom')
        lease=client.request(LeaseSpec(Role.INFER,'cpu-label',60,gpu=0));client.wait(lease,'READY',2)
        assert client.exec(lease,[sys.executable,'-c','print(3)'],10).stdout.strip()=='3'
        with pytest.raises(LeaseRejected):client.request(LeaseSpec(Role.HEVAL,'cpu-label',60,gpu=0))
    finally:backend.pool.shutdown(wait=True);configured.close()


@pytest.mark.parametrize('roles',[['heval'],['judge'],['deploy'],['train','train'],[]])
def test_invalid_service_role_configuration_refused_before_run(roles,tmp_path):
    backend=TrackingBackend(tmp_path/'units')
    try:
        task=make_task(strict=False,train_gpu=0,extra={'service_scopes':{'train':{'roles':roles}}})
        with pytest.raises(ValueError):Host.create(task,backend,tmp_path/'run')
        assert not (tmp_path/'run').exists()
    finally:backend.pool.shutdown(wait=True)


def test_delayed_lease_context_keeps_service_access_and_closes(protected):
    host,_,service,_=protected
    with service.lease(LeaseSpec(Role.TRAIN,'cpu-label',60,gpu=0)) as lease:
        with pytest.raises(LeaseRejected):host.agent_context().compute.state(lease)
        assert service.exec(lease,[sys.executable,'-c','print(4)'],10).stdout.strip()=='4'
    assert host.host_compute().state(lease).terminal


def test_rebind_invalidates_old_client_and_existing_session(tmp_path):
    task=make_task(strict=False,train_gpu=0)
    task=replace(task,roles={**task.roles,Role.TRAIN:replace(task.roles[Role.TRAIN],allow_session=True)})
    backend=TrackingBackend(tmp_path/'units');host=Host.create(task,backend,tmp_path/'run')
    try:
        old=host.gateway.service_compute('train')
        lease=old.request(LeaseSpec(Role.TRAIN,'cpu-label',60,gpu=0));old.wait(lease,'READY',2)
        session=old.open_session(lease)
        assert session.run([sys.executable,'-c','print(1)']).stdout.strip()=='1'
        rebound=host.gateway.rebind_service_compute(lease)
        with pytest.raises(LeaseRejected):old.exec(lease,['echo','x'],10)
        with pytest.raises(LeaseRejected):session.run(['echo','x'])
        assert rebound.exec(lease,[sys.executable,'-c','print(2)'],10).stdout.strip()=='2'
        assert rebound.connect_exec(lease,[sys.executable,'-c','print(3)'],10).stdout.strip()=='3'
    finally:backend.pool.shutdown(wait=True);host.close()


@pytest.mark.parametrize('corruption',[None,'drop','alter'])
def test_retained_service_lease_stays_protected_and_requires_host_rebind(tmp_path,corruption):
    backend=RetainingFixture(tmp_path/'units');old=Host.create(make_task(strict=False,train_gpu=0),backend,tmp_path/'run')
    service=old.gateway.service_compute('train').for_operation('training','job','a'*64,'b'*64)
    lease=service.request(LeaseSpec(Role.TRAIN,'cpu-label',60,gpu=0));service.wait(lease,'READY',2)
    resource=old.gateway._live[lease].handle
    snapshot=old.host_compute().retained_lease_checkpoint(lease)
    if corruption=='drop':snapshot['lease']['service_owner']=None
    elif corruption=='alter':snapshot['lease']['service_owner']['job_id']='other'
    old.gateway._live.clear();resumed=Host.create(old.task,backend,old.run_dir,resume=True)
    try:
        if corruption:
            with pytest.raises(ValueError):resumed.host_compute().restore_retained_lease(snapshot)
            assert not resumed.gateway._live
        else:
            resumed.host_compute().restore_retained_lease(snapshot)
            with pytest.raises(LeaseRejected):resumed.agent_context().compute.exec(lease,['echo','x'],10)
            attached=resumed.gateway.rebind_service_compute(lease)
            assert attached.exec(lease,[sys.executable,'-c','print(5)'],10).stdout.strip()=='5'
    finally:
        backend.destroy(resource);backend.pool.shutdown(wait=True);resumed.close();old.close()
