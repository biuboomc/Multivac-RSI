"""Formal scoring operation evidence over a CPU command protocol fixture."""
import json
from types import SimpleNamespace
import pytest
from conftest import make_task
from multivac_rsi.host import Host
from multivac_rsi.compute.lease import Role,LeaseSpec,ExecResult
from multivac_rsi.service_execution import ServiceExecutionPolicy
from multivac_rsi_evals_ai4ai.ai4ai_dpo_lease import Ai4aiDpoLeaseRunner
from multivac_rsi.operation_evidence import OperationEvidence
from dataclasses import asdict
from conformance.test_tracked_execution_conformance import TrackingBackend


@pytest.mark.parametrize('fail',[False,True])
def test_formal_score_commits_inputs_before_resource_and_seals_settlement(tmp_path,fail,monkeypatch):
    class Backend(TrackingBackend):
        def host_mount_path(self,handle):return self._unit(handle).dir
        def provision(self,resolved):
            manifest=tmp_path/'run/control/replay_scoring_operations/score-one/manifest.json'
            assert manifest.is_file()
            body=json.loads(manifest.read_text())['manifest']
            assert set(body['inputs'])=={'checkpoint','source','model','formal'}
            assert body['payload']['lease']['role']=='heval'
            (tmp_path/'assets/policy_start/model.safetensors').write_bytes(b'changed after input freezing')
            (tmp_path/'formal.jsonl').write_text('changed after input freezing')
            (tmp_path/'source.tar.gz').write_bytes(b'changed after input freezing')
            return super().provision(resolved)
        def exec(self,handle,argv,env,timeout_s):
            if 'score_checkpoints.py' in argv[-1]:
                unit=self._unit(handle)
                assert self._map(unit,'/job/inputs/models/policy_start/model.safetensors').read_bytes()==b'fixed model protocol fixture'
                assert self._map(unit,'/job/ifeval_input_data.jsonl').read_text()=='fixed private source'
                assert self._map(unit,'/job/source.tar.gz').read_bytes()==b'source protocol fixture'
                return ExecResult(1 if fail else 0,'RSI_DPO_RECEIPT_BEGIN\n'+json.dumps({'score':.4}),'fixture',1)
            if argv[0]=='tar':
                self._map(self._unit(handle),'/job/formal_evidence.tar.gz').write_bytes(b'CPU scoring archive protocol fixture')
            return ExecResult(0,'','',1)
    backend=Backend(tmp_path/'units');host=Host.create(make_task(strict=False,train_gpu=0),backend,tmp_path/'run')
    runner=object.__new__(Ai4aiDpoLeaseRunner);runner.host=host
    runner.execution=ServiceExecutionPolicy('tracked',.01,172800)
    runner.runtime=SimpleNamespace(bundle=SimpleNamespace(sha256='a'*64),
        layout={'workspace':'/job/research','assets':'/job/inputs','output':'/job/results'})
    runner.leases={'score':LeaseSpec(Role.HEVAL,'cpu',1,gpu=0)};runner.score_timeout_s=60
    runner.forbidden_agent_root=host.workspace
    runner.asset_dir=tmp_path/'assets';(runner.asset_dir/'policy_start').mkdir(parents=True)
    (runner.asset_dir/'policy_start/config.json').write_text('{}')
    import hashlib
    (runner.asset_dir/'policy_start/model.safetensors').write_bytes(b'fixed model protocol fixture')
    runner.expected_model_sha256=hashlib.sha256(b'fixed model protocol fixture').hexdigest()
    source=tmp_path/'source.tar.gz';source.write_bytes(b'source protocol fixture')
    runner.final_file=tmp_path/'formal.jsonl';runner.final_file.write_text('fixed private source')
    runner.asset_sha256={'ultrafeedback_train':'0'*64,'proxy':'0'*64,'formal':hashlib.sha256(runner.final_file.read_bytes()).hexdigest()}
    checkpoint=host.artifacts.add_bytes(b'training archive protocol fixture','checkpoint.tar.gz')
    runner._verify_assets=lambda:None
    runner._execution_layout=lambda *a:('/job/research','/job/inputs','/job/results','/opt/fixed-grader','','-c')
    try:
        if fail:
            with pytest.raises(ValueError,match='Formal score phase failed'):runner._formal_score(source,checkpoint,'score-one')
        else:assert runner._formal_score(source,checkpoint,'score-one')=={'score':.4}
        root=host.run_dir/'control/replay_scoring_operations'
        evidence=OperationEvidence(kind='source_replay_scoring',root=root,authority={
            'run_authority_sha256':host.authority.fingerprint,'execution':asdict(runner.execution),
            'protected_runtime_sha256':'a'*64})
        snapshot=evidence.terminal_snapshots(artifacts=host.artifacts,ledger=host.ledger)[0]
        assert snapshot['state']['state']==('failed' if fail else 'completed')
        assert len(snapshot['state']['resource_receipts'])==1
        commands=[row['request_id'] for row in snapshot['state']['compute_bindings'] if row['phase']=='execution_request']
        assert 'formal-score' in commands and 'formal-score-setup' in commands and 'score-guard' in commands
        if not fail:
            assert 'evidence-export' in commands and len(snapshot['terminal']['outputs'])==1
            assert (root/'score-one/collection.json').is_file()
            assert snapshot['state']['score_receipt']=={'score':.4}
        else:assert snapshot['terminal']['outputs']==[]
    finally:backend.pool.shutdown(wait=True);host.close()
