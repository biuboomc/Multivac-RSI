"""Controlled AAR collection contract; production attachment tested separately."""
import json
from dataclasses import asdict
from types import SimpleNamespace
import pytest
from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.operation_record import OperationRecord
from multivac_rsi.services import TrainResult
from multivac_rsi.candidate import Candidate,CandidateKind
from multivac_rsi.compute.lease import ExecResult
from multivac_rsi_evals_aar import aar_reviewed_train as module
from test_aar_reviewed_train import spec_for,task_for,journal_for,receipt_for


@pytest.fixture
def recovery(tmp_path,monkeypatch):
    run=tmp_path/'run';run.mkdir();store=ArtifactStore(run/'artifacts')
    base=tmp_path/'base';base.mkdir();(base/'base.txt').write_text('base')
    closure=tmp_path/'method';closure.mkdir()
    (closure/'run.py').write_text('approved');(closure/'method.md').write_text('method')
    ref=store.add_path(closure);closure=store.resolve(ref)
    binding=SimpleNamespace(method_id='one',sha256='b'*64,closure=ref)
    agent=run/'agent';agent.mkdir();(run/'reviewed_training/one').mkdir(parents=True)
    host=SimpleNamespace(run_dir=run,artifacts=store,task=task_for(),resumed=True,
        authority=SimpleNamespace(fingerprint='a'*64),budget=SimpleNamespace(ledger=[]),
        trajectory_journal=lambda:journal_for(),host_compute=lambda:pytest.fail('no new compute request'))
    trainer=module.AarReviewedTrainer(host,spec_for(base,mode='tracked'),agent_mount_root=agent)
    plan=trainer.adapter.prepare(model=trainer.base,data=ref,recipe={},artifacts=store)
    evidence=trainer._operation_evidence()
    record=OperationRecord(evidence=evidence,identifier='original',binding=plan.sha256,
        payload={'method_id':binding.method_id,'review_binding_sha256':binding.sha256,
            'closure_sha256':ref.sha256,'plan':plan.to_dict()},inputs=plan.input_refs(),artifacts=store,journal=journal_for())
    weights=tmp_path/'weights';weights.mkdir();(weights/'model.safetensors').write_bytes(b'weights')
    output=store.add_path(weights)
    result=TrainResult(Candidate.new(CandidateKind.WEIGHTS,[output]),ExecResult(0,'','',1),receipt_for('lease-111111111111'),'')
    monkeypatch.setattr(module,'validate_weights',lambda path,architecture:('digest',{'model.safetensors':'sha'}))
    return SimpleNamespace(trainer=trainer,host=host,plan=plan,evidence=evidence,record=record,
        closure=closure,binding=binding,result=result,output=output)


def test_active_recovery_only_collects_original_command_and_publishes(recovery,monkeypatch):
    r=recovery;calls=[]
    capture=SimpleNamespace(compute=SimpleNamespace(),note=lambda *args:calls.append('note'))
    restored=SimpleNamespace(
        original_execution=lambda **kw:(calls.append(kw) or ('original-lease','service-command')),
        capture_original=lambda host,lease:(calls.append(('attach',lease)) or capture),
        finish=lambda cap,**kw:calls.append(('finish',kw)))
    monkeypatch.setattr(OperationRecord,'restore',lambda **kw:restored)
    def collect(self,plan,**kw):
        assert plan.sha256==r.plan.sha256 and kw['lease']=='original-lease' and kw['request_id']=='service-command'
        calls.append('collect');return r.result
    monkeypatch.setattr(type(r.trainer.adapter),'collect',collect)
    monkeypatch.setattr(type(r.trainer.adapter),'train',lambda *a,**k:pytest.fail('cannot retrain'))
    assert r.trainer.restore_execution(r.closure,r.binding,{})==r.output
    assert calls[0]=={'expected_spec':{**asdict(r.plan.lease),'role':'train'},'request_id':'service-command'}
    assert calls[1:3]==[('attach','original-lease'),'collect']
    assert calls[3][0]=='finish' and calls[3][1]['outputs']==[r.output]
    assert (r.trainer.agent_mount_root/'self/one/final_model/model.safetensors').read_bytes()==b'weights'


def test_observation_failure_keeps_original_running_record(recovery,monkeypatch):
    r=recovery
    from multivac_rsi.compute.backend import BackendObservationError
    restored=SimpleNamespace(original_execution=lambda **kw:('original-lease','service-command'),
        capture_original=lambda *a:SimpleNamespace(compute=SimpleNamespace()),
        finish=lambda *a,**k:pytest.fail('unobserved execution must remain running'))
    monkeypatch.setattr(OperationRecord,'restore',lambda **kw:restored)
    def fail(*a,**kw):raise BackendObservationError('observation only')
    monkeypatch.setattr(type(r.trainer.adapter),'collect',fail)
    with pytest.raises(BackendObservationError):r.trainer.restore_execution(r.closure,r.binding,{})
    assert r.evidence.active_snapshot('original',artifacts=r.host.artifacts)['state']['state']=='running'
    assert not (r.trainer.agent_mount_root/'self').exists()


def test_completed_operation_reuses_validated_publication_without_attachment(recovery,monkeypatch):
    r=recovery;r.trainer._publish(r.result,r.closure,r.binding,r.plan)
    fields={'method_id':'one','review_binding_sha256':r.binding.sha256,'training_plan_sha256':r.plan.sha256,
        'resource_receipts':[asdict(r.result.receipt)]}
    snapshot={'state':fields,'terminal':{'outputs':[asdict(r.output)]}}
    # Sealed evidence validation is covered by OperationEvidence conformance;
    # this fixture isolates the task publication/receipt binding.
    monkeypatch.setattr(module.OperationEvidence,'state_inventory',lambda self:{'original':{
        'state':'completed','manifest_sha256':r.record.manifest_sha256}})
    monkeypatch.setattr(module.OperationEvidence,'terminal_snapshots',lambda *a,**kw:[snapshot])
    monkeypatch.setattr(OperationRecord,'restore',lambda **kw:pytest.fail('terminal must not attach'))
    old_base=r.trainer.base
    r.trainer.base=r.host.artifacts.add_path(r.host.artifacts.resolve(old_base))
    assert r.trainer.base.sha256==old_base.sha256 and r.trainer.base.id!=old_base.id
    assert r.trainer.restore_execution(r.closure,r.binding,{})==r.output
    receipt=r.host.run_dir/'reviewed_training/one/private_execution_receipt.json'
    body=json.loads(receipt.read_text());body['binding_sha256']='c'*64;receipt.write_text(json.dumps(body))
    with pytest.raises(ValueError,match='publication differs'):r.trainer.restore_execution(r.closure,r.binding,{})


def test_changed_base_or_ambiguous_operation_rejected_before_attachment(recovery,monkeypatch):
    r=recovery
    monkeypatch.setattr(OperationRecord,'restore',lambda **kw:pytest.fail('must reject before attachment'))
    original=r.trainer.base;r.trainer.base=r.output
    with pytest.raises(ValueError,match='frozen approval or base'):r.trainer.restore_execution(r.closure,r.binding,{})
    r.trainer.base=original
    OperationRecord(evidence=r.evidence,identifier='duplicate',binding=r.plan.sha256,
        payload={'method_id':'one','review_binding_sha256':r.binding.sha256,'closure_sha256':r.binding.closure.sha256,
            'plan':r.plan.to_dict()},inputs=r.plan.input_refs(),artifacts=r.host.artifacts,journal=journal_for())
    with pytest.raises(ValueError,match='unambiguous'):r.trainer.restore_execution(r.closure,r.binding,{})


@pytest.mark.parametrize('published',[False,True])
def test_settled_collection_finalizes_without_reattachment_or_retraining(recovery,monkeypatch,published):
    from multivac_rsi.budget import LedgerKind
    r=recovery
    candidate=Candidate.new(CandidateKind.WEIGHTS,[r.output],base_ref=r.trainer.base.sha256,
        meta={'training_plan_sha256':r.plan.sha256})
    r.result=TrainResult(candidate,r.result.exec,r.result.receipt,'')
    collected={'lease_id':str(r.result.receipt.lease),'request_id':'service-command',
        'outputs':[asdict(r.output)],'payload':{'training_plan_sha256':r.plan.sha256,
            'candidate':candidate.to_dict(),'execution_result':asdict(r.result.exec)}}
    snapshot={'collection':collected,'compute_records':[{'phase':'lease_request','lease_id':collected['lease_id'],
        'payload':{'spec':{**asdict(r.plan.lease),'role':'train'}}}]}
    (r.evidence.control_directory_for('original')/'collection.json').write_text('controlled checkpoint')
    r.host.budget.ledger=[SimpleNamespace(ref=collected['lease_id'],kind=LedgerKind.LEASE)]
    monkeypatch.setattr(module.OperationEvidence,'collection_snapshot',lambda *a,**kw:snapshot)
    calls=[]
    capture=SimpleNamespace(project=lambda:{'resource_receipts':[asdict(r.result.receipt)]})
    operation=SimpleNamespace(finish=lambda cap,**kw:calls.append(kw))
    monkeypatch.setattr(OperationRecord,'restore_collected',lambda **kw:(operation,capture,snapshot))
    monkeypatch.setattr(OperationRecord,'restore',lambda **kw:pytest.fail('settled command cannot attach'))
    monkeypatch.setattr(type(r.trainer.adapter),'collect',lambda *a,**kw:pytest.fail('settled command cannot recollect'))
    if published:r.trainer._publish(r.result,r.closure,r.binding,r.plan)
    assert r.trainer.restore_execution(r.closure,r.binding,{})==r.output
    assert calls[0]['state']=='completed' and calls[0]['outputs']==[r.output]


@pytest.mark.parametrize('phase',['copy','receipt'])
def test_interrupted_publication_reuses_stored_weights_without_partial_final(recovery,monkeypatch,phase):
    r=recovery
    function=module.shutil.copytree if phase=='copy' else module.os.link
    calls=[]
    def interrupted(source,destination,**kwargs):
        calls.append(True)
        if len(calls)==1:
            if phase=='copy':
                destination.mkdir();(destination/'partial.txt').write_text('interrupted private stage')
            raise OSError('publication interrupted')
        return function(source,destination,**kwargs)
    monkeypatch.setattr(module.shutil if phase=='copy' else module.os,'copytree' if phase=='copy' else 'link',interrupted)
    with pytest.raises(OSError,match='publication interrupted'):r.trainer._publish(r.result,r.closure,r.binding,r.plan)
    receipt=r.host.run_dir/'reviewed_training/one/private_execution_receipt.json'
    assert not receipt.exists()
    published=r.trainer.agent_mount_root/'self/one/final_model'
    if phase=='copy':assert not published.exists()
    assert r.trainer._publish(r.result,r.closure,r.binding,r.plan,recover=True)==r.output
    assert (published/'model.safetensors').read_bytes()==b'weights'
    assert json.loads(receipt.read_text())['artifact_sha256']==r.output.sha256


def test_reviewed_seal_validates_publication_before_state_repair(recovery,monkeypatch):
    r=recovery;r.trainer._publish(r.result,r.closure,r.binding,r.plan)
    (r.evidence.control_directory_for('original')/'terminal.json').write_text('controlled seal')
    fields={'state':'completed','method_id':'one','review_binding_sha256':r.binding.sha256,
        'training_plan_sha256':r.plan.sha256,'resource_receipts':[asdict(r.result.receipt)]}
    calls=[]
    record=SimpleNamespace(repair_terminal_state=lambda:calls.append('repair'))
    monkeypatch.setattr(OperationRecord,'restore_sealed',lambda **kw:(record,{
        'state':fields,'terminal':{'outputs':[asdict(r.output)]}}))
    monkeypatch.setattr(OperationRecord,'restore',lambda **kw:pytest.fail('sealed command cannot attach'))
    assert r.trainer.restore_execution(r.closure,r.binding,{})==r.output
    assert calls==['repair']
    receipt=r.host.run_dir/'reviewed_training/one/private_execution_receipt.json'
    body=json.loads(receipt.read_text());body['artifact_sha256']='c'*64;receipt.write_text(json.dumps(body))
    with pytest.raises(ValueError,match='publication differs'):r.trainer.restore_execution(r.closure,r.binding,{})
    assert calls==['repair']
