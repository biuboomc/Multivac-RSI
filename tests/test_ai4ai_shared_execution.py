"""Replay uses shared resource observation and command identities; no GPU claims."""
from types import SimpleNamespace
from dataclasses import replace
import pytest
from multivac_rsi.compute.backend import BackendObservationError
from multivac_rsi.compute import readiness
from multivac_rsi.service_execution import ServiceExecutionPolicy
from multivac_rsi_evals_ai4ai.ai4ai_dpo_lease import Ai4aiDpoLeaseRunner,create_formal_host,replay_lease_specs
from multivac_rsi.compute.lease import Role
from multivac_rsi.task_package import load_task_package
from test_ai4ai_configured_setup import setup
from test_ai4ai_dpo_evaluation import PACKAGE


def leases_for():
    return replay_lease_specs({kind:{'role':role,'image':'registry.example/replay@sha256:'+'a'*64,
        'gpu':1,'cpu':6,'mem_gb':96,'disk_gb':50} for kind,role in (('train','train'),('score','heval'))})


def test_replay_queue_observation_reuses_original_allocation():
    requests=[];observed=[];releases=[]
    class Compute:
        def request(self,spec):requests.append(spec);return 'original'
        def wait(self,lease,state,timeout):
            assert lease=='original' and state=='READY' and timeout<=30
            observed.append(lease)
            if len(observed)==1:raise TimeoutError('observation timeout')
            if len(observed)==2:raise BackendObservationError('temporary query error')
            return 'READY'
        def release(self,lease):releases.append(lease)
    compute=Compute()
    runner=object.__new__(Ai4aiDpoLeaseRunner)
    runner.host=SimpleNamespace(host_compute=lambda:compute)
    runner.leases=leases_for();runner.execution=ServiceExecutionPolicy(ready_timeout_s=172800)
    assert runner._lease('research-operation',3600,'train')=='original'
    assert len(requests)==1 and requests[0].role is Role.TRAIN
    assert (requests[0].cpu,requests[0].mem_gb,requests[0].disk_gb)==(6,96,50)
    assert requests[0].timeout_s==3600 and observed==['original']*3 and not releases


@pytest.mark.parametrize('failure',['FAILED',TimeoutError,BackendObservationError])
def test_replay_queue_failure_releases_original_allocation(monkeypatch,failure):
    clock=[0.0];requests=[];observed=[];released=[]
    monkeypatch.setattr(readiness.time,'monotonic',lambda:clock[0])
    monkeypatch.setattr(readiness.time,'sleep',lambda seconds:clock.__setitem__(0,clock[0]+seconds))
    class Compute:
        def request(self,spec):requests.append(spec);return 'original'
        def wait(self,lease,state,timeout):
            clock[0]+=timeout;observed.append(lease)
            if failure=='FAILED':return failure
            raise failure('observation only')
        def release(self,lease):released.append(lease)
    compute=Compute()
    runner=object.__new__(Ai4aiDpoLeaseRunner)
    runner.host=SimpleNamespace(host_compute=lambda:compute)
    runner.leases=leases_for();runner.execution=ServiceExecutionPolicy(ready_timeout_s=1)
    with pytest.raises(readiness.ResourceReadinessError):runner._lease('operation',3600,'score')
    assert len(requests)==1 and set(observed)=={'original'} and released==['original']
    assert requests[0].role is Role.HEVAL


def test_replay_tracked_phase_queries_original_command_after_lost_ack():
    started=[];queried=[]
    result=SimpleNamespace(ok=True,stdout='fixed protocol result')
    class Compute:
        def require_tracked_execution(self):pass
        def exec(self,*args,**kwargs):pytest.fail('tracked command cannot fall back to raw exec')
        def begin_execution(self,lease,request_id,argv,timeout_s,env):
            started.append((lease,request_id,tuple(argv),timeout_s))
            raise BackendObservationError('lost acknowledgement')
        def observe_execution(self,lease,request_id):
            queried.append((lease,request_id))
            if len(queried)==1:raise BackendObservationError('temporary observation error')
            return SimpleNamespace(state='completed',result=result)
        def execution_poll_delay(self,*args):return .001
    runner=object.__new__(Ai4aiDpoLeaseRunner)
    runner.execution=ServiceExecutionPolicy(mode='tracked',ready_timeout_s=172800)
    assert runner._execute(Compute(),'original',['fixed-command'],7200,'training-command') is result
    assert started==[('original','training-command',('fixed-command',),7200)]
    assert queried==[('original','training-command')]*2


def test_tracked_replay_refuses_unsupported_backend_before_allocation():
    def refuse():raise ValueError('backend lacks tracked commands')
    runner=object.__new__(Ai4aiDpoLeaseRunner)
    runner.execution=ServiceExecutionPolicy(mode='tracked',ready_timeout_s=172800)
    runner.host=SimpleNamespace(host_compute=lambda:SimpleNamespace(require_tracked_execution=refuse,
        request=lambda *args,**kwargs:pytest.fail('must reject before allocation')))
    with pytest.raises(ValueError,match='tracked commands'):runner._lease('operation',3600,'train')


def test_configured_tracked_replay_rejects_before_agent_preparation(tmp_path):
    # rjob tracks original commands only through its sshd sessions.
    task=setup(tmp_path)
    task.plugin.replay_execution['mode']='tracked'
    task.plugin.formal_compute['options']['enable_sshd']=False
    with pytest.raises(ValueError,match='backend original command identities'):
        task.prepare_package(load_task_package(PACKAGE))
    assert task.plugin.formal_host is None and not (tmp_path/'run').exists()


def test_configured_tracked_replay_accepts_rjob_with_sessions(tmp_path):
    task=setup(tmp_path)
    task.plugin.replay_execution['mode']='tracked'
    assert task.plugin.formal_compute['options'].get('enable_sshd',True) is not False
    task.prepare_package(load_task_package(PACKAGE))


def test_formal_host_never_selects_an_implicit_scheduler(tmp_path):
    with pytest.raises(ValueError,match='explicitly configured'):
        create_formal_host(load_task_package(PACKAGE),tmp_path/'run',backend=None)
    assert not (tmp_path/'run').exists()


@pytest.mark.parametrize('value',['legacy-checkpoint',None])
def test_checkpoint_evidence_requires_frozen_artifact_before_allocation(tmp_path,value):
    runner=object.__new__(Ai4aiDpoLeaseRunner)
    runner._lease=lambda *args:pytest.fail('untyped checkpoint cannot allocate scoring')
    with pytest.raises(ValueError,match='frozen ArtifactRef'):
        runner._formal_score(tmp_path/'source.tar.gz',value,'operation')
    with pytest.raises(ValueError,match='frozen ArtifactRef'):
        runner._artifact_metadata(tmp_path/'checkpoint.tar.gz')


@pytest.mark.parametrize('missing',['runtime','agent_boundary'])
def test_missing_protected_runtime_or_agent_boundary_is_not_a_legacy_mode(tmp_path,missing):
    task=setup(tmp_path);task.prepare_package(load_task_package(PACKAGE))
    plugin=task.plugin
    image=plugin.image
    leases={kind:replace(spec,image=image) for kind,spec in leases_for().items()}
    with pytest.raises(ValueError,match='protected runtime' if missing=='runtime' else 'Agent workspace boundary'):
        Ai4aiDpoLeaseRunner(SimpleNamespace(),upstream=tmp_path,asset_dir=tmp_path,
            proxy_file=tmp_path/'proxy',final_file=tmp_path/'private',image=image,
            expected_model_sha256='a'*64,asset_sha256=plugin.asset_sha256,execution={'ready_timeout_s':172800},leases=leases,
            runtime=None if missing=='runtime' else plugin.runtime,
            forbidden_agent_root=tmp_path if missing=='runtime' else None)


def test_replay_execution_policy_changes_frozen_evaluator_fingerprint(tmp_path):
    task=setup(tmp_path);package=load_task_package(PACKAGE)
    first=task.prepare_package(package).host.run_intent.evaluation['evaluator_runtime']['fingerprint']
    task.plugin.replay_execution['ready_timeout_s']=7200
    second=task.prepare_package(package).host.run_intent.evaluation['evaluator_runtime']['fingerprint']
    assert first!=second


def test_replay_resource_change_changes_frozen_evaluator_fingerprint(tmp_path):
    task=setup(tmp_path);package=load_task_package(PACKAGE)
    first=task.prepare_package(package).host.run_intent.evaluation['evaluator_runtime']['fingerprint']
    task.plugin.replay_leases['train']=replace(task.plugin.replay_leases['train'],cpu=6,mem_gb=96)
    second=task.prepare_package(package).host.run_intent.evaluation['evaluator_runtime']['fingerprint']
    assert first!=second


@pytest.mark.parametrize('role',['deploy','agent','judge'])
def test_training_and_private_scoring_roles_cannot_be_reassigned(role):
    configuration={kind:{**vars(spec),'role':spec.role.value} for kind,spec in leases_for().items()}
    for body in configuration.values():
        for key in ('timeout_s','label','rsi_id'):body.pop(key)
    configuration['train']['role']=role
    with pytest.raises(ValueError,match='TRAIN and HEVAL'):replay_lease_specs(configuration)


@pytest.mark.parametrize('dimension',['wall_s','gpu_s','lease_count'])
def test_root_budget_must_cover_replay_descriptor_before_staging(tmp_path,dimension):
    configured=setup(tmp_path,replay_budget={'wall_s':250000,'gpu_s':225000,'lease_count':24})
    package=load_task_package(PACKAGE)
    task=replace(package.task_spec,budget=replace(package.task_spec.budget,**{dimension:1}))
    package=replace(package,host=replace(package.host,task_spec=task))
    with pytest.raises(ValueError,match='root task budget'):
        configured.prepare_package(package)
    assert configured.plugin.formal_host is None and not (tmp_path/'run').exists()
