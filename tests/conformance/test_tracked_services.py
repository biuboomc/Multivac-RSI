"""Common service collection with real CPU subprocesses; no ML library claim."""
from dataclasses import replace
import pytest
from test_tracked_execution_conformance import TrackingBackend
from test_configured_training import prepared,plan_for
from conftest import make_task
from multivac_rsi.host import Host
from multivac_rsi.compute.backend import BackendObservationError
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.candidate import Candidate,CandidateKind
from multivac_rsi.service_execution import ServiceExecutionPolicy
from multivac_rsi.compute.lease import Role,LeaseRejected,LeaseSpec


def configured_task(task):
    return replace(task,extra={**task.extra,'service_execution':{
        'train':{'mode':'tracked','poll_interval_s':.01},'infer':{'mode':'tracked','poll_interval_s':.01}}})


@pytest.mark.parametrize('stage',['sft','dpo'])
def test_training_plan_collects_original_command_after_lost_ack(prepared,tmp_path,stage):
    previous,adapter,refs,_=prepared
    backend=TrackingBackend(tmp_path/'tracked-units')
    host=Host.create(configured_task(previous.task),backend,tmp_path/'tracked-run')
    try:
        refs={key:host.artifacts.add_path(previous.artifacts.resolve(ref)) for key,ref in refs.items()}
        plan=plan_for(host,adapter,refs,stage)
        backend.lose_ack=True
        context=host.agent_context()
        host.task.extra['service_execution']['train']['mode']='sync'
        service,capture=context.train.with_receipt_capture()
        result=adapter.train(plan,service=service,artifacts=host.artifacts)
        assert result.ok and backend.starts==1
        assert (host.artifacts.resolve(result.candidate.artifacts[0])/'model.safetensors').read_bytes()==b'protocol-produced-weights'
        assert result.candidate.meta['training_plan_sha256']==plan.sha256
        assert len(capture.project()['resource_receipts'])==1 and result.receipt.role is Role.TRAIN
    finally:backend.pool.shutdown(wait=True);host.close()


def test_inference_retries_observation_only_and_collects_outputs(tmp_path,monkeypatch):
    backend=TrackingBackend(tmp_path/'units')
    task=configured_task(make_task(strict=False,train_gpu=0))
    host=Host.create(task,backend,tmp_path/'run')
    calls=[];original=backend.observe_execution
    def observe(resource,handle):
        calls.append(handle)
        if len(calls)<=2:raise BackendObservationError('temporary observation unavailable')
        return original(resource,handle)
    monkeypatch.setattr(backend,'observe_execution',observe)
    try:
        weight=host.artifacts.add_text('weights','model.txt')
        candidate=Candidate.new(CandidateKind.WEIGHTS,[weight])
        items=host.artifacts.add_text('question','items.txt')
        script=host.artifacts.add_text("import argparse,pathlib\np=argparse.ArgumentParser()\np.add_argument('--candidate');p.add_argument('--items');p.add_argument('--out')\na=p.parse_args();o=pathlib.Path(a.out);o.mkdir();(o/'answer.txt').write_text(pathlib.Path(a.items).read_text().upper())",'infer.py')
        context=host.agent_context()
        host.task.extra['service_execution']['infer']['mode']='sync'
        service,capture=context.infer.with_receipt_capture()
        result=service.run(candidate,items,runner=script,timeout_s=10)
        assert result.ok and backend.starts==1 and len(calls)>=3
        assert (host.artifacts.resolve(result.outputs)/'answer.txt').read_text()=='QUESTION'
        assert len(capture.project()['resource_receipts'])==1 and result.receipt.role is Role.INFER
        assert len({handle.id for handle in calls})==1
    finally:backend.pool.shutdown(wait=True);host.close()


def test_unsupported_tracked_configuration_is_refused_before_run_directory(tmp_path):
    with pytest.raises(ValueError,match='tracked execution'):
        Host.create(configured_task(make_task(strict=False,train_gpu=0)),LocalProcessBackend(tmp_path/'units'),tmp_path/'run')
    assert not (tmp_path/'run').exists()


@pytest.mark.parametrize('configuration',[{'other':{}},{'train':{'mode':'auto'}},{'train':{'poll_interval_s':0}},
    {'infer':{'poll_interval_s':True}},{'train':{'unknown':'field'}},{'train':{'poll_interval_s':float('inf')}},
    {'train':{'ready_timeout_s':0}},{'infer':{'ready_timeout_s':True}},
    {'train':{'ready_timeout_s':float('inf')}},{'train':{'ready_timeout_s':1.5}}])
def test_invalid_execution_policy_is_refused(configuration):
    from types import SimpleNamespace
    with pytest.raises(ValueError):ServiceExecutionPolicy.from_task(SimpleNamespace(extra={'service_execution':configuration}),'train')


def test_long_queue_window_does_not_extend_execution_timeout(monkeypatch):
    from types import SimpleNamespace
    import multivac_rsi.compute.readiness as readiness
    now=[0.0]
    monkeypatch.setattr(readiness.time,'monotonic',lambda:now[0])
    monkeypatch.setattr(readiness.time,'sleep',lambda seconds:now.__setitem__(0,now[0]+seconds))
    class QueuedCompute:
        def wait(self,lease,state,timeout_s):
            assert lease=='original' and state=='READY'
            now[0]+=timeout_s
            if now[0]<7300:raise TimeoutError('still queued')
            return 'READY'
        def exec(self,lease,argv,timeout_s,env):
            assert lease=='original' and timeout_s==7200
            return 'executed'
    task=SimpleNamespace(extra={'service_execution':{'train':{'ready_timeout_s':172800}}})
    policy=ServiceExecutionPolicy.from_task(task,'train')
    compute=QueuedCompute()
    assert policy.wait_ready(compute,'original',7200)=='READY'
    assert now[0]>7200
    assert policy.execute(compute,'original',['train'],7200)=='executed'


def test_queue_window_expires_without_replacement_request(monkeypatch):
    import multivac_rsi.compute.readiness as readiness
    now=[0.0];observed=[]
    monkeypatch.setattr(readiness.time,'monotonic',lambda:now[0])
    monkeypatch.setattr(readiness.time,'sleep',lambda seconds:now.__setitem__(0,now[0]+seconds))
    class QueuedCompute:
        def wait(self,lease,state,timeout_s):
            observed.append(lease);now[0]+=timeout_s
            raise TimeoutError('still queued')
    with pytest.raises(readiness.ResourceReadinessError):
        ServiceExecutionPolicy(ready_timeout_s=172800).wait_ready(QueuedCompute(),'original',7200)
    assert now[0]>=172800 and set(observed)=={'original'}


def test_poll_delay_obeys_original_lease_deadline_and_ownership(tmp_path):
    backend=TrackingBackend(tmp_path/'units');host=Host.create(make_task(strict=False,train_gpu=0),backend,tmp_path/'run')
    try:
        compute=host.agent_context().compute
        lease=compute.request(LeaseSpec(Role.TRAIN,'cpu',10,gpu=0));compute.wait(lease,'READY',2)
        assert 0<compute.execution_poll_delay(lease,1000)<=10
        hidden=host.host_compute().request(LeaseSpec(Role.HEVAL,'cpu',10,gpu=0))
        host.host_compute().wait(hidden,'READY',2)
        with pytest.raises(LeaseRejected):compute.execution_poll_delay(hidden,1)
        compute.release(lease)
        with pytest.raises(LeaseRejected):compute.execution_poll_delay(lease,1)
    finally:backend.pool.shutdown(wait=True);host.close()
