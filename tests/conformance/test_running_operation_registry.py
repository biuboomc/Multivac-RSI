"""Recover queued registry records whose original CPU execution already started."""
from concurrent.futures import Future
from dataclasses import replace
import json,shutil,sys
import pytest
from test_configured_training import prepared
from test_vllm_batch_adapter import batch
from test_durable_compute_retention import RetainingFixture
from multivac_rsi.host import Host
from multivac_rsi.training_action import TrainingAction
from multivac_rsi.inference_action import InferenceAction
from multivac_rsi.training import TrainingPlan,TrainingRecipePolicy,TRAINING_BOOTSTRAP
from multivac_rsi.inference_runtime import inference_adapter_from_config
from multivac_rsi.candidate import Candidate,CandidateKind
from multivac_rsi.candidate_catalog import CandidateCatalog
from multivac_rsi.compute.lease import LeaseSpec,Role


def deferred(*args,**kwargs):return Future()


@pytest.fixture
def interrupted_training(prepared,tmp_path,monkeypatch):
    previous,adapter,refs,_=prepared
    task=replace(previous.task,extra={**previous.task.extra,'service_execution':{'train':{'mode':'tracked','poll_interval_s':.01}}})
    backend=RetainingFixture(tmp_path/'retained-units');host=Host.create(task,backend,tmp_path/'retained-run')
    refs={name:host.artifacts.add_path(previous.artifacts.resolve(ref)) for name,ref in refs.items()}
    data=host.workspace/'data';data.mkdir();shutil.copytree(host.artifacts.resolve(refs['data']),data/'round1')
    policy=TrainingRecipePolicy({'stage':'sft','dataset':'train','finetuning_type':'full','learning_rate':1e-5},('/learning_rate',))
    authority={'run':host.authority.fingerprint,'protocol':'CPU-registry'}
    action=TrainingAction(adapter=adapter,service=host.agent_context().train,artifacts=host.artifacts,model=refs['model'],policy=policy,
        workroot=host.workspace,run_dir=host.run_dir/'control/training',journal=host.trajectory_journal(),
        startup_authority=authority,fixed_inputs={'fixture':refs['fixture']})
    monkeypatch.setattr(action._pool,'submit',deferred)
    (host.workspace/'request.json').write_text(json.dumps({'data_path':'data/round1','changes':{'/learning_rate':2e-5}}))
    response=action.submit({'path':'request.json','request_id':'one'})
    manifest=action.evidence.load('one',expected_sha256=response['manifest_sha256'],artifacts=host.artifacts)
    plan=TrainingPlan.from_dict(manifest['payload']['plan'])
    service,capture=host.agent_context().train.with_receipt_capture()
    capture.bind_operation(action.evidence,'one',response['manifest_sha256'],host.trajectory_journal())
    compute=capture.compute;lease=compute.request(plan.lease);compute.wait(lease,'READY',2)
    for name,ref in plan.inputs.items():compute.put(lease,ref,'/job/training/inputs/'+name)
    compute.put(lease,host.artifacts.add_text(json.dumps(plan.to_dict()),'request.json'),'/job/training/request.json')
    compute.begin_execution(lease,'service-command',[plan.python,'-c',TRAINING_BOOTSTRAP,'/job/training/request.json'],plan.lease.timeout_s,env=dict(plan.env))
    state={**response,'state':'running','binding_sha256':manifest['binding_sha256']}
    (action.root/'one/state.json').write_text(json.dumps(state))
    try:yield host,backend,action,refs,policy,authority
    finally:backend.pool.shutdown(wait=True);action.close();host.close()


@pytest.mark.parametrize('prepared',[{}, {'service_only_roles':['train']}],indirect=True)
def test_training_registry_collects_validates_and_seals_original(interrupted_training):
    old,backend,action,refs,policy,authority=interrupted_training
    old.gateway._live.clear();resumed=Host.create(old.task,backend,old.run_dir,resume=True);restored=None
    try:
        restored=TrainingAction(adapter=action.adapter,service=resumed.agent_context().train,artifacts=resumed.artifacts,
            model=refs['model'],policy=policy,workroot=resumed.workspace,run_dir=action.root,journal=resumed.trajectory_journal(),
            startup_authority=authority,fixed_inputs={'fixture':refs['fixture']},restore_running=True,recovery_host=resumed,ledger=resumed.ledger)
        result=restored.call('wait',{'job_id':'one','timeout_s':30})
        assert result['state']=='completed' and len(result['resource_receipts'])==1 and len(result['compute_bindings'])==2
        assert backend.provisions==1 and backend.starts==1
        assert restored.candidate_for_job('one').id==result['candidate']['id']
        snapshots=restored.evidence.terminal_snapshots(artifacts=resumed.artifacts,ledger=resumed.ledger)
        expected={**json.loads(json.dumps(result)),'binding_sha256':snapshots[0]['manifest']['binding_sha256']}
        assert snapshots[0]['state']==expected and result['terminal_sha256']
        duplicate=restored.submit({'path':'request.json','request_id':'one'})
        assert duplicate==result and backend.provisions==1
    finally:
        if restored:restored.close()
        resumed.close()


@pytest.fixture
def interrupted_inference(batch,tmp_path,monkeypatch):
    previous,original,items,configuration,_=batch
    task=replace(previous.task,extra={**previous.task.extra,'service_execution':{'infer':{'mode':'tracked','poll_interval_s':.01}}})
    backend=RetainingFixture(tmp_path/'retained-units');host=Host.create(task,backend,tmp_path/'retained-run')
    model=host.artifacts.add_path(previous.artifacts.resolve(original.artifacts[0]));candidate=Candidate.new(CandidateKind.WEIGHTS,[model])
    items=host.artifacts.add_text(previous.artifacts.read_text(items),'items.json')
    queries=host.workspace/'queries';queries.mkdir();(queries/'items.json').write_text(host.artifacts.read_text(items))
    adapter=inference_adapter_from_config(configuration);authority={'run':host.authority.fingerprint,'adapter':configuration}
    action=InferenceAction(adapter=adapter,service=host.agent_context().infer,artifacts=host.artifacts,
        catalog=CandidateCatalog({'initial':candidate}),workroot=host.workspace,run_dir=host.run_dir/'control/inference',
        journal=host.trajectory_journal(),startup_authority=authority)
    monkeypatch.setattr(action.jobs._pool,'submit',deferred)
    (host.workspace/'request.json').write_text(json.dumps({'model_id':'initial','items_path':'queries/items.json'}))
    response=action.call('submit',{'path':'request.json','request_id':'one'})
    manifest=action.jobs.evidence.load('one',expected_sha256=response['manifest_sha256'],artifacts=host.artifacts)
    assert items.sha256==manifest['inputs']['items']['sha256']
    _,capture=host.agent_context().infer.with_receipt_capture()
    capture.bind_operation(action.jobs.evidence,'one',response['manifest_sha256'],host.trajectory_journal())
    compute=capture.compute
    class Stage:
        def run(self,candidate,items,**kwargs):
            lease=compute.request(LeaseSpec(Role.INFER,kwargs['image'],kwargs['timeout_s']+120,gpu=kwargs['gpu'],
                gpu_mem_gb=kwargs['gpu_mem_gb'],cpu=kwargs['cpu'],mem_gb=kwargs['mem_gb'],disk_gb=kwargs['disk_gb'],label=f'infer:{candidate.id}'))
            compute.wait(lease,'READY',2)
            compute.put(lease,items,'/job/items/'+items.name)
            for ref in candidate.artifacts:compute.put(lease,ref,'/job/candidate/'+ref.name)
            compute.put(lease,kwargs['runner'],'/job/runner.py')
            compute.begin_execution(lease,'service-command',[kwargs['python'],'/job/runner.py','--candidate','/job/candidate/'+candidate.artifacts[0].name,
                '--items','/job/items/'+items.name,'--out','/job/out'],kwargs['timeout_s'],env=kwargs['env'])
            raise KeyboardInterrupt('simulated controller loss after dispatch')
    with pytest.raises(KeyboardInterrupt):adapter.run(candidate,items,service=Stage(),artifacts=host.artifacts)
    (action.jobs.root/'one/state.json').write_text(json.dumps({**response,'state':'running','binding_sha256':manifest['binding_sha256']}))
    try:yield host,backend,action,candidate,authority
    finally:backend.pool.shutdown(wait=True);action.close();host.close()


def test_inference_registry_collects_validates_and_seals_original(interrupted_inference):
    old,backend,action,candidate,authority=interrupted_inference
    old.gateway._live.clear();resumed=Host.create(old.task,backend,old.run_dir,resume=True);restored=None
    try:
        restored=InferenceAction(adapter=action.adapter,service=resumed.agent_context().infer,artifacts=resumed.artifacts,
            catalog=CandidateCatalog({'initial':candidate}),workroot=resumed.workspace,run_dir=action.jobs.root,
            journal=resumed.trajectory_journal(),startup_authority=authority,restore_running=True,recovery_host=resumed,ledger=resumed.ledger)
        result=restored.call('wait',{'job_id':'one','timeout_s':30})
        assert result['state']=='completed' and result['predictions']['predictions'][0]['outputs'][0]['text']=='HELLO'
        assert len(result['compute_bindings'])==2 and len(result['resource_receipts'])==1
        assert backend.starts==1 and backend.provisions==1
        snapshot=restored.jobs.evidence.terminal_snapshots(artifacts=resumed.artifacts,ledger=resumed.ledger)[0]
        assert snapshot['state']==result
        assert restored.call('submit',{'path':'request.json','request_id':'one'})==result and backend.starts==1
    finally:
        if restored:restored.close()
        resumed.close()


def test_training_bad_plan_rejected_before_any_resource_attachment(interrupted_training):
    old,backend,action,refs,policy,authority=interrupted_training
    old.gateway._live.clear();resumed=Host.create(old.task,backend,old.run_dir,resume=True)
    wrong=TrainingRecipePolicy({'stage':'sft','dataset':'train','finetuning_type':'full','learning_rate':9},('/learning_rate',))
    try:
        with pytest.raises(ValueError):TrainingAction(adapter=action.adapter,service=resumed.agent_context().train,artifacts=resumed.artifacts,
            model=refs['model'],policy=wrong,workroot=resumed.workspace,run_dir=action.root,journal=resumed.trajectory_journal(),
            startup_authority=authority,fixed_inputs={'fixture':refs['fixture']},restore_running=True,recovery_host=resumed,ledger=resumed.ledger)
        assert backend.attachments==0 and backend.provisions==1 and backend.starts==1
    finally:
        for resource in backend.admissions:backend.destroy(resource)
        resumed.close()


def test_inference_bad_catalog_rejected_before_any_resource_attachment(interrupted_inference):
    old,backend,action,candidate,authority=interrupted_inference
    other=Candidate.new(CandidateKind.WEIGHTS,[old.artifacts.add_text('wrong','other.txt')])
    old.gateway._live.clear();resumed=Host.create(old.task,backend,old.run_dir,resume=True)
    try:
        with pytest.raises(ValueError):InferenceAction(adapter=action.adapter,service=resumed.agent_context().infer,artifacts=resumed.artifacts,
            catalog=CandidateCatalog({'initial':other}),workroot=resumed.workspace,run_dir=action.jobs.root,
            journal=resumed.trajectory_journal(),startup_authority=authority,restore_running=True,recovery_host=resumed,ledger=resumed.ledger)
        assert backend.attachments==0 and backend.provisions==1 and backend.starts==1
    finally:
        for resource in backend.admissions:backend.destroy(resource)
        resumed.close()


@pytest.mark.parametrize('which',['training','inference'])
def test_running_restore_preparation_is_evidence_only(request,which):
    fixture=request.getfixturevalue('interrupted_'+which)
    host,backend,action=fixture[:3]
    before={path.relative_to(host.run_dir):path.read_bytes() for path in (host.run_dir/'control').rglob('*') if path.is_file()}
    ledger_before=host.ledger.path.read_bytes()
    if which=='training':
        refs,policy,_=fixture[3:]
        terminal,active=TrainingAction.prepare_running_restore(evidence=action.evidence,adapter=action.adapter,
            policy=policy,model=refs['model'],artifacts=host.artifacts,fixed_inputs={'fixture':refs['fixture']},
            data_roots=action.data_roots,allow_model_evolution=False,ledger=host.ledger,
            retention_journal=host.gateway.retention_journal)
    else:
        candidate,_=fixture[3:]
        terminal,active=InferenceAction.prepare_running_restore(evidence=action.jobs.evidence,adapter=action.adapter,
            catalog=CandidateCatalog({'initial':candidate}),artifacts=host.artifacts,input_roots=action.input_roots,
            ledger=host.ledger,retention_journal=host.gateway.retention_journal)
    assert not terminal and len(active)==1
    assert backend.attachments==0 and backend.provisions==1 and backend.starts==1
    assert host.ledger.path.read_bytes()==ledger_before
    assert {path.relative_to(host.run_dir):path.read_bytes() for path in (host.run_dir/'control').rglob('*') if path.is_file()}==before


@pytest.mark.parametrize('which',['training','inference'])
def test_restored_collection_does_not_skip_adapter_output_validation(request,monkeypatch,which):
    fixture=request.getfixturevalue('interrupted_'+which)
    old,backend,action=fixture[:3]
    def reject(*args,**kwargs):raise ValueError('invalid protocol output')
    monkeypatch.setattr(type(action.adapter),'validate_result',reject)
    old.gateway._live.clear();resumed=Host.create(old.task,backend,old.run_dir,resume=True);restored=None
    try:
        if which=='training':
            refs,policy,authority=fixture[3:]
            restored=TrainingAction(adapter=action.adapter,service=resumed.agent_context().train,artifacts=resumed.artifacts,
                model=refs['model'],policy=policy,workroot=resumed.workspace,run_dir=action.root,journal=resumed.trajectory_journal(),
                startup_authority=authority,fixed_inputs={'fixture':refs['fixture']},restore_running=True,recovery_host=resumed,ledger=resumed.ledger)
        else:
            candidate,authority=fixture[3:]
            restored=InferenceAction(adapter=action.adapter,service=resumed.agent_context().infer,artifacts=resumed.artifacts,
                catalog=CandidateCatalog({'initial':candidate}),workroot=resumed.workspace,run_dir=action.jobs.root,
                journal=resumed.trajectory_journal(),startup_authority=authority,restore_running=True,recovery_host=resumed,ledger=resumed.ledger)
        result=restored.call('wait',{'job_id':'one','timeout_s':30})
        assert result['state']=='failed' and 'candidate' not in result and 'outputs' not in result
        assert len(result['resource_receipts'])==1 and backend.starts==1 and backend.provisions==1
        assert all(live.rec.state.terminal for live in resumed.gateway._live.values())
    finally:
        if restored:restored.close()
        resumed.close()
