"""Settled Formal recovery with real archive/weight proof and CPU ledger."""
import hashlib
from types import SimpleNamespace
import pytest
from conftest import make_task
from multivac_rsi.host import Host
from multivac_rsi.service_execution import ServiceExecutionPolicy
from multivac_rsi.compute.lease import Role,LeaseSpec
from multivac_rsi_evals_ai4ai.ai4ai_dpo_lease import Ai4aiDpoLeaseRunner
from multivac_rsi.task_package import load_task_package
from test_ai4ai_dpo_evaluation import PACKAGE
from test_ai4ai_dpo_provenance import artifacts
from conformance.test_tracked_execution_conformance import TrackingBackend


@pytest.mark.parametrize('window',['collected','sealed'])
@pytest.mark.parametrize('wrong_receipt',[False,True])
def test_formal_recovery_verifies_trained_weights_before_original_finalization(tmp_path,monkeypatch,window,wrong_receipt):
    backend=TrackingBackend(tmp_path/'units');old=Host.create(make_task(strict=False,train_gpu=0),backend,tmp_path/'run')
    runner=object.__new__(Ai4aiDpoLeaseRunner);runner.host=old;runner.score_timeout_s=60
    runner.execution=ServiceExecutionPolicy('tracked',.01,172800)
    runner.runtime=SimpleNamespace(bundle=SimpleNamespace(sha256='a'*64),layout={'output':'/job/out'})
    runner.leases={'score':LeaseSpec(Role.HEVAL,'cpu',1,gpu=0)}
    runner.asset_dir=tmp_path/'assets';model=runner.asset_dir/'policy_start';model.mkdir(parents=True)
    (model/'model.safetensors').write_bytes(b'fixed CPU model fixture')
    runner.expected_model_sha256=hashlib.sha256(b'fixed CPU model fixture').hexdigest()
    runner.final_file=tmp_path/'formal.jsonl';runner.final_file.write_bytes(b'fixed evaluation fixture')
    runner.asset_sha256={'ultrafeedback_train':'0'*64,'proxy':'0'*64,'formal':hashlib.sha256(b'fixed evaluation fixture').hexdigest()}
    runner._verify_assets=lambda:None
    source=tmp_path/'source.tar.gz';source.write_bytes(b'frozen source fixture')
    training,scoring,raw=artifacts(tmp_path)
    checkpoint=old.artifacts.add_path(training);output=old.artifacts.add_path(scoring)
    if wrong_receipt:raw['artifact']['weight_sha256']='f'*64
    record,capture,inputs=runner._formal_operation(source,checkpoint,'original')
    lease=capture.compute.request(LeaseSpec(Role.HEVAL,'cpu',1800+180,gpu=0,label='dpo-score-original'))
    capture.compute.wait(lease,'READY',2)
    runner.execution.execute(capture.compute,lease,['python3','-c','pass'],10,request_id='formal-score')
    record.record_collection(capture,lease_id=str(lease),request_id='formal-score',payload={'score_receipt':raw},outputs=[output])
    capture.compute.release(lease)
    if window=='sealed':
        record.evidence.seal_terminal('original',record.manifest_sha256,{'job_id':'original','state':'completed',
            'binding_sha256':record.binding,'manifest_sha256':record.manifest_sha256,**capture.project(),'score_receipt':raw},[output])
    resumed=Host.create(old.task,backend,old.run_dir,resume=True);runner.host=resumed
    before=(record.evidence.control_directory_for('original')/'state.json').read_bytes()
    ledger_before=resumed.ledger.path.read_bytes()
    profile=load_task_package(PACKAGE).host.eval_profiles[1]
    try:
        if wrong_receipt:
            with pytest.raises(ValueError):runner.restore_formal_score(source,checkpoint,'original',profile)
            assert (record.evidence.control_directory_for('original')/'state.json').read_bytes()==before
        else:
            assert runner.restore_formal_score(source,checkpoint,'original',profile)==raw
            assert runner.restore_formal_score(source,checkpoint,'original',profile)==raw
            assert runner._scoring_operations(restore=True).terminal_snapshots(artifacts=resumed.artifacts,ledger=resumed.ledger)[0]['state']['state']=='completed'
        assert backend.starts==1 and resumed.ledger.path.read_bytes()==ledger_before
    finally:backend.pool.shutdown(wait=True);resumed.close();old.close()
