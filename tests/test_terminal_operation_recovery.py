"""New Host/ArtifactStore reads original terminal jobs without executing again."""
import json
import os
from pathlib import Path
import subprocess
import sys
import pytest
from multivac_rsi.host import Host
from multivac_rsi.training_action import TrainingAction
from multivac_rsi.inference_action import InferenceAction
from multivac_rsi.candidate_catalog import CandidateCatalog
from multivac_rsi.budget import LedgerKind
from test_training_agent_entry import entry
from test_inference_agent_entry import inference_entry
from test_vllm_batch_adapter import batch
from test_configured_training import prepared


def cli_for(host,namespace):
    host.start_agent_gate(unix_socket=False,listen_tcp='tcp://127.0.0.1:0',token='restore-fixture')
    env={**os.environ,'RSI_AGENT_GATE':host._agent_gate.tcp_endpoint,'RSI_AGENT_GATE_TOKEN':'restore-fixture',
        'PYTHONPATH':str(Path(__file__).parents[1]/'src'),'PYTHONIOENCODING':'utf-8'}
    def cli(*args):
        result=subprocess.run([sys.executable,'-m','multivac_rsi.agent_cli','--raw',namespace,*args],cwd=host.workspace,
            env=env,capture_output=True,text=True,encoding='utf-8',timeout=40)
        assert result.returncode==0,result.stderr
        return json.loads(result.stdout)['result']
    return cli


def leases(host):return [entry.to_json() for entry in host.ledger.of_kind(LedgerKind.LEASE)]


@pytest.mark.parametrize('failed',[False,True])
def test_training_cold_host_restores_original_candidate_and_budget(entry,prepared,failed):
    old,action,cli,write=entry
    if failed:
        script=prepared[3]
        script.write_text(script.read_text().replace("output/'model.safetensors'","output/'adapter_model.safetensors'"))
        action.fixed_inputs={'fixture':old.artifacts.add_path(script.parent)}
    write('request.json');cli('submit','--path','request.json','--request-id','one')
    original=cli('wait','one')['result'];old.close()
    prior=leases(old);started=old.budget.started_at_wall
    resumed=Host.create(old.task,old.backend,old.run_dir,resume=True)
    try:
        restored=TrainingAction(adapter=action.adapter,service=resumed.agent_context().train,artifacts=resumed.artifacts,
            model=action.model,policy=action.policy,workroot=resumed.workspace,run_dir=action.root,
            journal=resumed.trajectory_journal(),fixed_inputs=action.fixed_inputs,restore_terminal=True,ledger=resumed.ledger,
            startup_authority={'run':resumed.authority.fingerprint,'fixture':'training-protocol'})
        resumed.bind_training_action(restored);native=cli_for(resumed,'train')
        assert native('status','one')==original
        assert native('wait','one')==original
        assert native('submit','--path','request.json','--request-id','one')==original
        if failed:
            from multivac_rsi.task_actions import TaskActionError
            with pytest.raises(TaskActionError):restored.candidate_for_job('one')
        else:assert json.loads(restored.candidate_for_job('one').to_json())==original['candidate']
        assert not resumed.gateway._live and resumed.agent_driver is None
        assert leases(resumed)==prior and resumed.budget.started_at_wall==started
        assert 'training_restored' in resumed.trajectory_journal().path.read_text()
    finally:resumed.close()


@pytest.mark.parametrize('failed',[False,True])
def test_inference_cold_host_restores_success_or_failure_without_redispatch(inference_entry,batch,failed):
    old,action,cli,write=inference_entry
    _,candidate,_,configuration,package=batch
    if failed:(package/'vllm/__init__.py').write_text('raise RuntimeError("private failure")')
    write();cli('submit','--path','request.json','--request-id','one')
    original=cli('wait','one')['result'];old.close();prior=leases(old)
    resumed=Host.create(old.task,old.backend,old.run_dir,resume=True)
    try:
        restored=InferenceAction(adapter=action.adapter,service=resumed.agent_context().infer,artifacts=resumed.artifacts,
            catalog=CandidateCatalog({'initial':candidate}),workroot=resumed.workspace,run_dir=action.jobs.root,
            journal=resumed.trajectory_journal(),restore_terminal=True,ledger=resumed.ledger,
            startup_authority={'run':resumed.authority.fingerprint,'adapter':configuration})
        resumed.bind_inference_action(restored);native=cli_for(resumed,'infer')
        assert native('status','one')==original and native('wait','one')==original
        assert native('submit','--path','request.json','--request-id','one')==original
        assert not resumed.gateway._live and leases(resumed)==prior
        assert original['state']==('failed' if failed else 'completed')
    finally:resumed.close()


@pytest.mark.parametrize('change',['state','result','output','ledger','running'])
def test_inference_recovery_refuses_conflicting_evidence_before_dispatch(inference_entry,batch,change,tmp_path):
    from multivac_rsi.budget import Ledger
    old,action,cli,write=inference_entry
    _,candidate,_,configuration,_=batch
    write();cli('submit','--path','request.json','--request-id','one')
    result=cli('wait','one')['result'];action.close()
    folder=action.jobs.root/'one';ledger=old.ledger
    if change in {'state','running'}:
        path=folder/'state.json';body=json.loads(path.read_text())
        body['state']='running' if change=='running' else 'failed';path.write_text(json.dumps(body))
    elif change=='result':
        path=folder/'terminal.json';body=json.loads(path.read_text());body['terminal']['result']['model_id']='other'
        path.write_text(json.dumps(body))
    elif change=='output':
        from multivac_rsi.candidate import ArtifactRef
        (old.artifacts.resolve(ArtifactRef(**result['outputs']))/'predictions.json').write_text('{}')
    else:ledger=Ledger(tmp_path/'empty-ledger')
    before=len(old.gateway._live)
    with pytest.raises(ValueError):InferenceAction(adapter=action.adapter,service=old.agent_context().infer,
        artifacts=old.artifacts,catalog=CandidateCatalog({'initial':candidate}),workroot=old.workspace,
        run_dir=action.jobs.root,journal=old.trajectory_journal(),restore_terminal=True,ledger=ledger,
        startup_authority={'run':old.authority.fingerprint,'adapter':configuration})
    assert len(old.gateway._live)==before


def test_terminal_publication_failure_never_reports_success_or_redispatches(inference_entry):
    old,action,cli,write=inference_entry
    action.jobs.evidence.max_terminal_bytes=1
    write();cli('submit','--path','request.json','--request-id','one')
    response=cli('wait','one',ok=False)
    assert not response['ok']
    state=cli('status','one')['result']
    assert state['state']=='unresolved' and 'predictions' not in state
    assert state['failure']['retryable'] is False
    assert cli('submit','--path','request.json','--request-id','one')['result']['state']=='unresolved'
    assert len(old.gateway._live)==1 and all(live.rec.state.terminal for live in old.gateway._live.values())


def test_infrastructure_failure_restores_the_original_settlement(inference_entry,batch,monkeypatch):
    from multivac_rsi.compute.backend import BackendError, BackendState
    old,action,cli,write=inference_entry
    _,candidate,_,configuration,_=batch
    # The unit dies under the exec: an error on a unit still running no longer
    # fails its lease (the gateway asks its status first), so the infrastructure
    # failure is a unit the backend then reports gone.
    died=[]
    def fail(*args,**kwargs):
        died.append(True)
        raise BackendError('private infrastructure diagnostic')
    status=old.backend.status
    monkeypatch.setattr(old.backend,'exec',fail)
    monkeypatch.setattr(old.backend,'status',lambda handle:BackendState.GONE if died else status(handle))
    write();cli('submit','--path','request.json','--request-id','one')
    result=cli('wait','one')['result']
    assert result['state']=='failed' and result['resource_receipts'][0]['infra_failure'] is True
    receipt=next(iter(old.gateway._live.values())).final_receipt
    before=len(old.ledger)
    from multivac_rsi.compute.lease import LeaseRejected
    with pytest.raises(LeaseRejected):old.agent_context().compute.release(receipt.lease)
    assert old.host_compute().release(receipt.lease)==receipt
    assert len(old.ledger)==before
    old.close();resumed=Host.create(old.task,old.backend,old.run_dir,resume=True)
    try:
        restored=InferenceAction(adapter=action.adapter,service=resumed.agent_context().infer,artifacts=resumed.artifacts,
            catalog=CandidateCatalog({'initial':candidate}),workroot=resumed.workspace,run_dir=action.jobs.root,
            journal=resumed.trajectory_journal(),restore_terminal=True,ledger=resumed.ledger,
            startup_authority={'run':resumed.authority.fingerprint,'adapter':configuration})
        assert restored.call('status',{'job_id':'one'})==result
        assert not resumed.gateway._live
        restored.close()
    finally:resumed.close()
