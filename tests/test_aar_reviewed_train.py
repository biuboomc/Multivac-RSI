"""Reviewed TRAIN leases use the frozen method and return a Host artifact."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.compute.backend import NetworkMode
from multivac_rsi.compute.lease import Role,ExecResult,LeaseReceipt,LeaseState,Usage
from multivac_rsi.spec import ComputeMode
from multivac_rsi_evals_aar import aar_reviewed_train as module
from host_operation_compute_fixture import ObservedHostComputeFixture


def spec_for(base,queue=172800,mode='sync'):
    return module.AarReviewedTrainSpec(base,{
        'adapter':'python_method','algorithm':'reviewed-posttrain','entrypoint':'run.py',
        'arguments':['--base','{model}','--out','{output}'],'python':'/usr/bin/python3',
        'output_subdir':'final_model','nonempty_output_globs':['*.safetensors'],
        'lease':{'image':'registry.example/aar@sha256:'+'a'*64,'gpu':1,'timeout_s':1800}},
        {'ready_timeout_s':queue,'mode':mode,'poll_interval_s':.001},{'architectures':['FixtureForCausalLM'],'model_type':'fixture'})


def receipt_for(lease):
    return LeaseReceipt(lease,Role.TRAIN,LeaseState.RELEASED,0,0,1,1,Usage(wall_s=1),False)


def task_for():
    return SimpleNamespace(roles={Role.TRAIN:SimpleNamespace(network=NetworkMode.NONE)},
        compute_mode=ComputeMode.INTERACTIVE_WORKER,extra={})


def journal_for(events=None):
    return SimpleNamespace(append=lambda event,**payload:events.append((event,payload)) if events is not None else None)


@pytest.mark.parametrize('transient_observations',[False,True])
@pytest.mark.parametrize('mode',['sync','tracked'])
def test_reviewed_training_executes_frozen_closure_on_offline_host_lease(tmp_path,monkeypatch,transient_observations,mode):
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
            self.starts=0;self.execution_queries=[]
        def request(self,spec):
            assert spec.role is Role.TRAIN and spec.gpu==1
            self.requests+=1
            return 'lease-111111111111'
        def wait(self,handle,state,timeout):
            self.observed.append(handle)
            assert state=='READY' and timeout<=30
            if transient_observations and len(self.observed)==1:raise TimeoutError('observation only')
            if transient_observations and len(self.observed)==2:
                from multivac_rsi.compute.backend import BackendObservationError
                raise BackendObservationError('temporary observation failure')
            self.ready=True
            return 'READY'
        def put(self,_lease,source,dest):
            assert self.ready
            self.presents[dest]=store.resolve(source)
        def exec(self,_lease,argv,timeout_s,env):
            assert self.ready
            from multivac_rsi.training import TRAINING_BOOTSTRAP,TrainingPlan
            import json
            assert argv==['/usr/bin/python3','-c',TRAINING_BOOTSTRAP,'/job/training/request.json']
            plan=TrainingPlan.from_dict(json.loads(self.presents['/job/training/request.json'].read_text()))
            assert plan.inputs['data']==frozen_ref and timeout_s==1800
            assert self.presents['/job/training/inputs/data']==frozen
            assert (frozen/'run.py').read_text()=='print("reviewed")'
            assert (self.presents['/job/training/inputs/model']/'base.txt').read_text()=='fixed'
            assert not any('KEY' in key or 'TOKEN' in key for key in env)
            output=self.root/'final_model';output.mkdir();(output/'model.safetensors').write_bytes(b'trained')
            return ExecResult(0,'training complete','',1)
        def get(self,_lease,path):
            assert path=='/job/training/output/final_model'
            return store.add_path(self.root/'final_model')
        def require_tracked_execution(self):pass
        def begin_execution(self,handle,request_id,argv,timeout_s,env):
            from multivac_rsi.compute.backend import BackendObservationError
            self.starts+=1
            assert self.starts==1 and request_id=='service-command'
            self.result=self.exec(handle,argv,timeout_s,env)
            raise BackendObservationError('lost acceptance acknowledgement')
        def observe_execution(self,handle,request_id):
            from multivac_rsi.compute.backend import BackendObservationError
            self.execution_queries.append((handle,request_id))
            if len(self.execution_queries)==1:raise BackendObservationError('temporary query failure')
            return SimpleNamespace(state='completed',result=self.result)
        def execution_poll_delay(self,*args):return .001
        def logs(self,*args):return []
        def release(self,lease):
            self.released=True
            return receipt_for(lease)

    compute=Compute()
    events=[]
    host=SimpleNamespace(run_dir=run,artifacts=store,host_compute=lambda:ObservedHostComputeFixture(compute,lambda spec:'lease-111111111111'),
        authority=SimpleNamespace(fingerprint='a'*64),
        task=task_for(),trajectory_journal=lambda:journal_for(events))
    monkeypatch.setattr(module,'validate_weights',lambda path,architecture:('model-digest',{'model.safetensors':'hash'}))
    spec=spec_for(base,mode=mode)
    binding=SimpleNamespace(method_id='method-1',closure=frozen_ref,sha256='binding-digest')
    agent_root=run/'agent-mount';agent_root.mkdir()
    trainer=module.AarReviewedTrainer(host,spec,agent_mount_root=agent_root)
    (base/'base.txt').write_text('changed after freeze')
    with pytest.raises(ValueError,match='differs from reviewed binding'):
        trainer(live,binding,{})
    assert compute.requests==0
    result=trainer(frozen,binding,{})
    assert result.is_dir and compute.released
    assert compute.requests==1 and set(compute.observed)=={'lease-111111111111'}
    assert len(compute.observed)==(3 if transient_observations else 1)
    if mode=='tracked':
        assert compute.starts==1 and compute.execution_queries==[('lease-111111111111','service-command')]*2
    assert store.resolve(result).joinpath('model.safetensors').read_bytes()==b'trained'
    assert (agent_root/'self/method-1/final_model/model.safetensors').read_bytes()==b'trained'
    assert (run/'reviewed_training/method-1/private_execution_receipt.json').is_file()
    import json
    receipt=json.loads((run/'reviewed_training/method-1/private_execution_receipt.json').read_text())
    assert receipt['resource_receipt']['role']=='train' and receipt['resource_receipt']['gpu_count']==1
    assert receipt['resource_receipt']['final_state']=='RELEASED'
    assert len(receipt['training_plan_sha256'])==64
    assert 'reviewed_training_resource_released' in [event for event,_ in events]
    assert 'reviewed_training_execution_finished'==events[-1][0]
    states=list((run/'control/reviewed_training_operations').glob('*/state.json'))
    assert len(states)==1
    state=json.loads(states[0].read_text())
    assert state['state']=='completed' and len(state['terminal_sha256'])==64
    assert len(state['compute_bindings'])==(2 if mode=='tracked' else 1)

    from multivac_rsi.compute.lease import LeaseRejected
    from multivac_rsi.task_actions import TaskActionPreExecutionError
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
    from multivac_rsi.task_actions import TaskActionExecutionError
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
        def request(self,spec):return 'lease-222222222222'
        def wait(self,*args):return 'READY'
        def put(self,*args):pass
        def exec(self,*args,**kwargs):
            return ExecResult(exit_code,'private fixture training text','private fixture diagnostic',1,timed_out)
        def get(self,*args):pytest.fail('failed worker cannot publish a trained candidate')
        def release(self,*args):
            paths=list((run/'reviewed_training/failed-method').glob('execution-*'))
            assert len(paths)==1
            assert (paths[0]/'stderr.log').read_text()=='private fixture diagnostic'
            released.append(True)
            return receipt_for('lease-222222222222')
        def logs(self,*args):return []
    compute=Compute()
    host=SimpleNamespace(run_dir=run,artifacts=store,host_compute=lambda:ObservedHostComputeFixture(compute,lambda spec:'lease-222222222222'),
        authority=SimpleNamespace(fingerprint='a'*64),
        task=task_for(),trajectory_journal=lambda:journal_for())
    agent=run/'agent';agent.mkdir()
    spec=spec_for(base)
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


def test_agent_visible_logs_mirror_failed_execution(tmp_path):
    import json
    from multivac_rsi.task_actions import TaskActionExecutionError
    run=tmp_path/'run';run.mkdir()
    closure=tmp_path/'closure';closure.mkdir()
    (closure/'run.py').write_text('print("fixture")')
    (closure/'method.md').write_text('synthetic fixture')
    base=tmp_path/'base';base.mkdir()
    store=ArtifactStore(run/'artifacts')
    frozen=store.add_path(closure)
    binding=SimpleNamespace(method_id='visible-method',closure=frozen,sha256='binding-fixture')
    class Compute:
        def request(self,spec):return 'lease-444444444444'
        def wait(self,*args):return 'READY'
        def put(self,*args):pass
        def exec(self,*args,**kwargs):
            return ExecResult(1,'step 1 loss 2.3','RuntimeError: expected all tensors on cuda:0',1,False)
        def get(self,*args):pytest.fail('failed worker cannot publish a trained candidate')
        def release(self,*args):return receipt_for('lease-444444444444')
        def logs(self,*args):return []
    host=SimpleNamespace(run_dir=run,artifacts=store,host_compute=lambda:ObservedHostComputeFixture(Compute(),lambda spec:'lease-444444444444'),
        authority=SimpleNamespace(fingerprint='a'*64),
        task=task_for(),trajectory_journal=lambda:journal_for())
    agent=run/'agent';agent.mkdir()
    base_spec=spec_for(base)
    with pytest.raises(ValueError,match='execution_logs'):
        module.AarReviewedTrainSpec(base,base_spec.adapter_config,base_spec.execution,base_spec.architecture,
                                    execution_logs='public')
    spec=module.AarReviewedTrainSpec(base,base_spec.adapter_config,base_spec.execution,base_spec.architecture,
                                     execution_logs='agent')
    with pytest.raises(TaskActionExecutionError):
        module.AarReviewedTrainer(host,spec,agent_mount_root=agent)(store.resolve(frozen),binding,{})
    [visible]=list((agent/'training_logs/visible-method').iterdir())
    assert visible.name.startswith('execution-')
    assert (visible/'stderr.log').read_text()=='RuntimeError: expected all tensors on cuda:0'
    assert (visible/'stdout.log').read_text()=='step 1 loss 2.3'
    assert json.loads((visible/'status.json').read_text())['exit_code']==1
    assert (visible/'stderr.log').stat().st_mode&0o777==0o644
    assert not (agent/'self').exists()

    # A link planted by the Agent is refused rather than followed.
    outside=tmp_path/'outside';outside.mkdir()
    (agent/'training_logs/linked').symlink_to(outside)
    linked=SimpleNamespace(method_id='linked',closure=frozen,sha256='binding-fixture')
    with pytest.raises(ValueError,match='unsafe'):
        module.AarReviewedTrainer(host,spec,agent_mount_root=agent)(store.resolve(frozen),linked,{})
    assert list(outside.iterdir())==[]


@pytest.mark.parametrize('observation',['FAILED','timeout','unavailable'])
def test_readiness_failure_releases_without_transferring_or_executing(tmp_path,monkeypatch,observation):
    from multivac_rsi.compute import readiness
    from multivac_rsi.compute.backend import BackendObservationError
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
            return 'lease-333333333333'
        def wait(self,handle,state,timeout):
            observed.append(handle)
            if observation=='timeout':raise TimeoutError('observation only')
            if observation=='unavailable':raise BackendObservationError('observation only')
            return observation
        def put(self,*args):pytest.fail('not READY: cannot transfer')
        def exec(self,*args,**kwargs):pytest.fail('not READY: cannot execute')
        def get(self,*args):pytest.fail('not READY: cannot publish')
        def release(self,handle):
            released.append(handle)
            return receipt_for(handle)
    store=ArtifactStore(run/'artifacts');frozen=store.add_path(closure)
    binding=SimpleNamespace(method_id='waiting-method',closure=frozen,sha256='fixture-binding')
    host=SimpleNamespace(run_dir=run,artifacts=store,host_compute=lambda:ObservedHostComputeFixture(Compute(),lambda spec:'lease-333333333333'),task=task_for(),
        authority=SimpleNamespace(fingerprint='a'*64),
        trajectory_journal=lambda:journal_for())
    agent=run/'agent';agent.mkdir()
    spec=spec_for(base,queue=1)
    with pytest.raises(readiness.ResourceReadinessError):
        module.AarReviewedTrainer(host,spec,agent_mount_root=agent)(store.resolve(frozen),binding,{})
    assert len(requests)==1 and set(observed)=={'lease-333333333333'}
    assert released==['lease-333333333333'] and list(agent.iterdir())==[]
