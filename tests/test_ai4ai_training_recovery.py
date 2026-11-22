"""Task recovery contract over actual CPU settlement; no DPO training claim."""
from dataclasses import asdict,replace
from types import SimpleNamespace
import pytest
from conftest import make_task
from multivac_rsi.host import Host
from multivac_rsi.compute.lease import Role,LeaseSpec
from multivac_rsi.candidate import Candidate,CandidateKind
from multivac_rsi.training import TrainingPlan
from multivac_rsi.service_execution import ServiceExecutionPolicy
from multivac_rsi.service_receipts import ReceiptCapture
from multivac_rsi.operation_record import OperationRecord
from multivac_rsi_evals_ai4ai.ai4ai_dpo_lease import Ai4aiDpoLeaseRunner
from conformance.test_tracked_execution_conformance import TrackingBackend
from test_ai4ai_dpo_evaluation import PACKAGE,receipt
from multivac_rsi.task_package import load_task_package


@pytest.fixture
def recovery(tmp_path,request):
    phase,window,corruption=request.param
    backend=TrackingBackend(tmp_path/'units')
    original=Host.create(make_task(strict=False,train_gpu=0),backend,tmp_path/'run')
    runner=object.__new__(Ai4aiDpoLeaseRunner);runner.host=original
    runner.runtime=SimpleNamespace(bundle=SimpleNamespace(sha256='a'*64))
    runner.execution=ServiceExecutionPolicy('tracked',.01)
    refs={name:original.artifacts.add_text(name,name+'.txt') for name in ('model','data','source')}
    spec=LeaseSpec(Role.TRAIN,'cpu',30,gpu=0)
    plan=TrainingPlan('native_source_replay','dpo',refs,('python3','-c',"print('CPU protocol fixture')"),spec,
        output_type='file',output_path='/job/checkpoint.tar.gz',metadata={'phase':phase})
    runner._training_plan=lambda *args,**kwargs:plan
    runner._verify_assets=lambda:None
    evidence=runner._training_operations()
    record=OperationRecord(evidence=evidence,identifier='1234567890',binding=plan.sha256,
        payload={'plan':plan.to_dict(),'phase':phase},inputs=plan.input_refs(),
        artifacts=original.artifacts,journal=original.trajectory_journal())
    capture=ReceiptCapture(original.host_compute());record.bind_capture(capture)
    lease=capture.compute.request(spec);capture.compute.wait(lease,'READY',2)
    runner.execution.execute(capture.compute,lease,list(plan.command),10)
    checkpoint=original.artifacts.add_bytes(b'CPU checkpoint archive fixture','checkpoint.tar.gz')
    candidate=Candidate.new(CandidateKind.WEIGHTS,[checkpoint],base_ref=refs['model'].sha256,
        meta={'training_plan_sha256':plan.sha256})
    profile=load_task_package(PACKAGE).host.eval_profiles[0 if phase=='proxy' else 1]
    summary={'offline':corruption!='summary','steps_completed':1}
    proxy=receipt(profile,'proxy') if phase=='proxy' else None
    if corruption=='proxy':proxy['partial']=True
    record.record_collection(capture,lease_id=str(lease),request_id='service-command',
        payload={'training_plan_sha256':plan.sha256,'candidate':candidate.to_dict(),
            'train_summary':summary,'proxy_receipt':proxy},outputs=[checkpoint])
    capture.compute.release(lease)
    if window=='sealed':
        evidence.seal_terminal('1234567890',record.manifest_sha256,{'job_id':'1234567890','state':'completed',
            'binding_sha256':plan.sha256,'manifest_sha256':record.manifest_sha256,**capture.project(),
            'phase':phase,'training_plan_sha256':plan.sha256,'train_summary':summary,'proxy_receipt':proxy},[checkpoint])
    resumed=Host.create(original.task,backend,original.run_dir,resume=True);runner.host=resumed
    if corruption=='plan':runner._training_plan=lambda *args,**kwargs:replace(plan,command=('python3','-c','changed'))
    try:yield runner,backend,evidence,profile,checkpoint,summary,proxy
    finally:
        backend.pool.shutdown(wait=True);resumed.close();original.close()


@pytest.mark.parametrize('recovery',[(phase,window,None) for phase in ('proxy','formal') for window in ('collected','sealed')],indirect=True)
def test_settled_training_reuses_checkpoint_summary_and_feedback(recovery):
    runner,backend,evidence,profile,checkpoint,summary,proxy=recovery
    before=runner.host.ledger.path.read_bytes()
    assert runner.restore_training(None,None,profile.raw['ai4ai_phase'],'1234567890',profile)==(proxy,checkpoint,summary)
    assert runner.restore_training(None,None,profile.raw['ai4ai_phase'],'1234567890',profile)==(proxy,checkpoint,summary)
    assert evidence.terminal_snapshots(artifacts=runner.host.artifacts,ledger=runner.host.ledger)[0]['state']['state']=='completed'
    assert backend.starts==1 and runner.host.ledger.path.read_bytes()==before


@pytest.mark.parametrize('recovery',[('formal','sealed','plan'),('formal','collected','summary'),('proxy','sealed','proxy')],indirect=True)
def test_training_recovery_rejects_changed_protocol_before_state_repair(recovery):
    runner,backend,evidence,profile,_,_,_=recovery
    state_path=evidence.control_directory_for('1234567890')/'state.json';before=state_path.read_bytes()
    with pytest.raises(ValueError):runner.restore_training(None,None,profile.raw['ai4ai_phase'],'1234567890',profile)
    assert state_path.read_bytes()==before and backend.starts==1


@pytest.mark.parametrize('recovery',[('proxy','collected',None)],indirect=True)
def test_outer_handle_recovers_through_real_runner_and_original_cpu_settlement(recovery,monkeypatch):
    import json
    from pathlib import Path
    from multivac_rsi.evaluation_backend import _digest
    from multivac_rsi.evaluation_runtime import default_evaluation_registry,evaluation_backend_from_config
    from multivac_rsi_evals_ai4ai.ai4ai_dpo_evaluation import register_dpo_evaluation
    from multivac_rsi_evals_ai4ai import ai4ai_dpo_lease as module
    from test_ai4ai_dpo_evaluation import patch,configured,IMAGE,PROTOCOL
    from multivac_rsi_evals_ai4ai.ai4ai_dpo import validate_source_patch
    runner,compute_backend,evidence,profile,checkpoint,summary,proxy=recovery
    monkeypatch.setattr(module.uuid,'uuid4',lambda:SimpleNamespace(hex='1234567890'+'a'*22))
    runner.forbidden_agent_root=runner.host.workspace
    candidate=patch(runner.host.run_dir/'candidate.patch');digest=validate_source_patch(candidate)
    def initial(frozen,phase,bound_profile,token):
        assert token=='1234567890'
        folder=runner.host.run_dir/'ai4ai_dpo_replay'/f'{digest[:16]}-{token}'
        folder.mkdir(parents=True);(folder/'source.tar.gz').write_bytes(b'CPU source protocol fixture')
        return proxy
    runner._run_replay=initial
    registry=default_evaluation_registry()
    fingerprint=register_dpo_evaluation(registry,runner=runner,profile=profile,image=IMAGE,
        protocol={**PROTOCOL,'replay_recovery':'settled'})
    _,target=configured(profile,lambda *a:None)
    target['evaluator_runtime']['fingerprint']=fingerprint;target['execution_context']={'candidate_sha256':digest}
    first=evaluation_backend_from_config(target,registry=registry)
    handle=first.evaluate(candidate,target,run_dir=runner.host.run_dir/'outer-evaluation')
    assert first.wait(handle,timeout_s=3).state=='completed';first.close()
    state_path=handle.run_dir/'backend_state.json';body=json.loads(state_path.read_text());body.pop('sha256')
    body.update(state='running',receipt=None,ended_at=None,failure=None)
    body['sha256']=_digest(body);state_path.write_text(json.dumps(body))
    runner._run_replay=lambda *a:pytest.fail('recovery must not create another replay')
    before=runner.host.ledger.path.read_bytes()
    restored=evaluation_backend_from_config(target,registry=registry)
    try:
        restored.resume(handle)
        assert restored.wait(handle,timeout_s=3).state=='completed'
        assert restored.receipt(handle).metrics[profile.primary_metric]==proxy['score']
        assert evidence.terminal_snapshots(artifacts=runner.host.artifacts,ledger=runner.host.ledger)[0]['state']['state']=='completed'
        assert compute_backend.starts==1 and runner.host.ledger.path.read_bytes()==before
    finally:restored.close()
