"""Reviewed TRAIN leases use the frozen method and return a Host artifact."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from rsiplat.artifacts import ArtifactStore
from rsiplat.compute.backend import NetworkMode
from rsiplat.compute.lease import Role
from rsiplat.score_backends import aar_reviewed_train as module


@pytest.mark.parametrize('transient_observations',[False,True])
def test_reviewed_training_executes_frozen_closure_on_offline_host_lease(tmp_path,monkeypatch,transient_observations):
    run=tmp_path/'run';run.mkdir()
    store=ArtifactStore(run/'artifacts')
    live=tmp_path/'method';live.mkdir()
    (live/'run.py').write_text('print("reviewed")')
    (live/'method.md').write_text('Complete reviewed method.')
    frozen_ref=store.add_path(live)
    frozen=store.resolve(frozen_ref)
    (live/'run.py').write_text('print("unreviewed edit")')
    base=tmp_path/'base';base.mkdir();(base/'base.txt').write_text('fixed')

    class Compute:
        def __init__(self):
            self.root=tmp_path/'worker';self.root.mkdir()
            self.presents={};self.released=False;self.requests=0;self.observed=[];self.ready=False
        def request(self,spec):
            assert spec.role is Role.TRAIN and spec.gpu==1
            self.requests+=1
            return 'lease-reviewed'
        def wait(self,handle,state,timeout):
            self.observed.append(handle)
            assert state=='READY' and timeout<=30
            if transient_observations and len(self.observed)==1:raise TimeoutError('observation only')
            if transient_observations and len(self.observed)==2:
                from rsiplat.compute.backend import BackendObservationError
                raise BackendObservationError('temporary observation failure')
            self.ready=True
            return 'READY'
        def put(self,_lease,source,dest):
            assert self.ready
            self.presents[dest]=Path(source)
        def exec(self,_lease,argv,timeout_s,env):
            assert self.ready
            assert argv==['/usr/bin/python3','/job/method/run.py','--base','/job/base',
                          '--out','/job/final_model']
            assert self.presents['/job/method']==frozen
            assert (self.presents['/job/method']/'run.py').read_text()=='print("reviewed")'
            assert self.presents['/job/base']==base
            assert not any('KEY' in key or 'TOKEN' in key for key in env)
            output=self.root/'final_model';output.mkdir();(output/'model.safetensors').write_bytes(b'trained')
            return SimpleNamespace(exit_code=0,timed_out=False,stdout='training complete',stderr='')
        def get(self,_lease,path):
            assert path=='/job/final_model'
            return store.add_path(self.root/'final_model')
        def release(self,*_args):self.released=True

    compute=Compute()
    host=SimpleNamespace(run_dir=run,artifacts=store,host_compute=lambda:compute,
        task=SimpleNamespace(roles={Role.TRAIN:SimpleNamespace(network=NetworkMode.NONE)}))
    monkeypatch.setattr(module,'validate_weights',lambda path:('model-digest',{'model.safetensors':'hash'}))
    spec=module.AarReviewedTrainSpec('registry.example/aar@sha256:'+'a'*64,
        '/usr/bin/python3',base)
    binding=SimpleNamespace(method_id='method-1',closure=frozen_ref,sha256='binding-digest')
    agent_root=run/'agent-mount';agent_root.mkdir()
    result=module.AarReviewedTrainer(host,spec,agent_mount_root=agent_root)(frozen,binding,{})
    assert result.is_dir and compute.released
    assert compute.requests==1 and set(compute.observed)=={'lease-reviewed'}
    assert len(compute.observed)==(3 if transient_observations else 1)
    assert store.resolve(result).joinpath('model.safetensors').read_bytes()==b'trained'
    assert (agent_root/'self/method-1/final_model/model.safetensors').read_bytes()==b'trained'
    assert (run/'reviewed_training/method-1/private_execution_receipt.json').is_file()

    from rsiplat.compute.lease import LeaseRejected
    from rsiplat.task_actions import TaskActionPreExecutionError
    def unavailable(spec):raise LeaseRejected('private held GPU identifier','resource_limit',retryable=True)
    compute.request=unavailable
    with pytest.raises(TaskActionPreExecutionError) as rejected:
        module.AarReviewedTrainer(host,spec,agent_mount_root=agent_root)(frozen,binding,{})
    assert rejected.value.failure.agent_projection()=={
        'kind':'resource','code':'resource_unavailable','retryable':True}
    assert 'private' not in str(rejected.value)

    host.task.roles[Role.TRAIN].network=NetworkMode.OPEN
    with pytest.raises(ValueError,match='no external network'):
        module.AarReviewedTrainer(host,spec,agent_mount_root=agent_root)(frozen,binding,{})


@pytest.mark.parametrize('exit_code,timed_out',[(9,False),(0,True)])
def test_failed_training_retains_private_diagnostics_before_release(tmp_path,exit_code,timed_out):
    import json
    from rsiplat.task_actions import TaskActionExecutionError
    run=tmp_path/'run';run.mkdir()
    closure=tmp_path/'closure';closure.mkdir()
    (closure/'run.py').write_text('print("fixture")')
    (closure/'method.md').write_text('synthetic fixture')
    base=tmp_path/'base';base.mkdir()
    store=ArtifactStore(run/'artifacts')
    frozen=store.add_path(closure)
    binding=SimpleNamespace(method_id='failed-method',closure=frozen,sha256='binding-fixture')
    released=[]
    class Compute:
        def request(self,spec):return 'failure-lease'
        def wait(self,*args):return 'READY'
        def put(self,*args):pass
        def exec(self,*args,**kwargs):
            return SimpleNamespace(exit_code=exit_code,timed_out=timed_out,
                stdout='private fixture training text',stderr='private fixture diagnostic')
        def get(self,*args):pytest.fail('failed worker cannot publish a trained candidate')
        def release(self,*args):
            paths=list((run/'reviewed_training/failed-method').glob('execution-*'))
            assert len(paths)==1
            assert (paths[0]/'stderr.log').read_text()=='private fixture diagnostic'
            released.append(True)
    compute=Compute()
    host=SimpleNamespace(run_dir=run,artifacts=store,host_compute=lambda:compute,
        task=SimpleNamespace(roles={Role.TRAIN:SimpleNamespace(network=NetworkMode.NONE)}))
    agent=run/'agent';agent.mkdir()
    spec=module.AarReviewedTrainSpec('registry.example/aar@sha256:'+'a'*64,'/usr/bin/python3',base)
    with pytest.raises(TaskActionExecutionError) as caught:
        module.AarReviewedTrainer(host,spec,agent_mount_root=agent)(store.resolve(frozen),binding,{})
    assert caught.value.failure.agent_projection()=={
        'kind':'execution','code':'execution_failed','retryable':False}
    assert 'private fixture' not in str(caught.value) and released==[True]
    status=next((run/'reviewed_training/failed-method').glob('execution-*/status.json'))
    evidence=json.loads(status.read_text())
    assert evidence['exit_code']==exit_code and evidence['timed_out']==timed_out
    assert evidence['binding_sha256']==binding.sha256
    assert list(agent.iterdir())==[]


@pytest.mark.parametrize('observation',['FAILED','timeout','unavailable'])
def test_readiness_failure_releases_without_transferring_or_executing(tmp_path,monkeypatch,observation):
    from rsiplat.compute import readiness
    from rsiplat.compute.backend import BackendObservationError
    run=tmp_path/'run';run.mkdir()
    closure=tmp_path/'closure';closure.mkdir()
    (closure/'run.py').write_text('print("fixture")')
    (closure/'method.md').write_text('reviewed fixture')
    base=tmp_path/'base';base.mkdir()
    requests=[];observed=[];released=[]
    clock=[0.0]
    monkeypatch.setattr(readiness.time,'monotonic',lambda:clock[0])
    monkeypatch.setattr(readiness.time,'sleep',lambda seconds:clock.__setitem__(0,clock[0]+seconds))
    class Compute:
        def request(self,spec):
            requests.append(spec)
            return 'original-lease'
        def wait(self,handle,state,timeout):
            observed.append(handle)
            if observation=='timeout':raise TimeoutError('observation only')
            if observation=='unavailable':raise BackendObservationError('observation only')
            return observation
        def put(self,*args):pytest.fail('not READY: cannot transfer')
        def exec(self,*args,**kwargs):pytest.fail('not READY: cannot execute')
        def get(self,*args):pytest.fail('not READY: cannot publish')
        def release(self,handle):released.append(handle)
    host=SimpleNamespace(run_dir=run,host_compute=lambda:Compute(),
        task=SimpleNamespace(roles={Role.TRAIN:SimpleNamespace(network=NetworkMode.NONE)}))
    agent=run/'agent';agent.mkdir()
    spec=module.AarReviewedTrainSpec('registry.example/aar@sha256:'+'a'*64,
        '/usr/bin/python3',base,queue_timeout_s=1)
    with pytest.raises(readiness.ResourceReadinessError):
        module.AarReviewedTrainer(host,spec,agent_mount_root=agent)(closure,None,{})
    assert len(requests)==1 and set(observed)=={'original-lease'}
    assert released==['original-lease'] and list(agent.iterdir())==[]
