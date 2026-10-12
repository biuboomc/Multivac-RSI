"""Task recovery contract over actual CPU settlement; no DPO training claim."""
from dataclasses import asdict,replace
from types import SimpleNamespace
import pytest
from conftest import make_task
from rsiplat.host import Host
from rsiplat.compute.lease import Role,LeaseSpec
from rsiplat.candidate import Candidate,CandidateKind
from rsiplat.training import TrainingPlan
from rsiplat.service_execution import ServiceExecutionPolicy
from rsiplat.service_receipts import ReceiptCapture
from rsiplat.operation_record import OperationRecord
from rsiplat.score_backends.ai4ai_dpo_lease import Ai4aiDpoLeaseRunner
from conformance.test_tracked_execution_conformance import TrackingBackend
from test_ai4ai_dpo_evaluation import PACKAGE,receipt
from rsiplat.task_package import load_task_package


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
    runner._training_plan=lambda *args:plan
    runner._verify_assets=lambda:None
    evidence=runner._training_operations()
    record=OperationRecord(evidence=evidence,identifier='one',binding=plan.sha256,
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
        evidence.seal_terminal('one',record.manifest_sha256,{'job_id':'one','state':'completed',
            'binding_sha256':plan.sha256,'manifest_sha256':record.manifest_sha256,**capture.project(),
            'phase':phase,'training_plan_sha256':plan.sha256,'train_summary':summary,'proxy_receipt':proxy},[checkpoint])
    resumed=Host.create(original.task,backend,original.run_dir,resume=True);runner.host=resumed
    if corruption=='plan':runner._training_plan=lambda *args:replace(plan,command=('python3','-c','changed'))
    try:yield runner,backend,evidence,profile,checkpoint,summary,proxy
    finally:
        backend.pool.shutdown(wait=True);resumed.close();original.close()


@pytest.mark.parametrize('recovery',[(phase,window,None) for phase in ('proxy','formal') for window in ('collected','sealed')],indirect=True)
def test_settled_training_reuses_checkpoint_summary_and_feedback(recovery):
    runner,backend,evidence,profile,checkpoint,summary,proxy=recovery
    before=runner.host.ledger.path.read_bytes()
    assert runner.restore_training(None,None,profile.raw['ai4ai_phase'],'one',profile)==(proxy,checkpoint,summary)
    assert runner.restore_training(None,None,profile.raw['ai4ai_phase'],'one',profile)==(proxy,checkpoint,summary)
    assert evidence.terminal_snapshots(artifacts=runner.host.artifacts,ledger=runner.host.ledger)[0]['state']['state']=='completed'
    assert backend.starts==1 and runner.host.ledger.path.read_bytes()==before


@pytest.mark.parametrize('recovery',[('formal','sealed','plan'),('formal','collected','summary'),('proxy','sealed','proxy')],indirect=True)
def test_training_recovery_rejects_changed_protocol_before_state_repair(recovery):
    runner,backend,evidence,profile,_,_,_=recovery
    state_path=evidence.control_directory_for('one')/'state.json';before=state_path.read_bytes()
    with pytest.raises(ValueError):runner.restore_training(None,None,profile.raw['ai4ai_phase'],'one',profile)
    assert state_path.read_bytes()==before and backend.starts==1
