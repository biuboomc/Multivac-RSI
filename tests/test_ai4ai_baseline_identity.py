"""Baseline intent recovery contract; training/scoring are explicit test spies."""
import json
from types import SimpleNamespace
import pytest
from multivac_rsi.compute.backend import BackendError
from multivac_rsi_evals_ai4ai.ai4ai_dpo_lease import Ai4aiDpoLeaseRunner
from multivac_rsi.task_package import load_task_package
from test_ai4ai_dpo_evaluation import PACKAGE,receipt


@pytest.fixture
def baseline(tmp_path):
    runner=object.__new__(Ai4aiDpoLeaseRunner)
    runner.host=SimpleNamespace(run_dir=tmp_path,resumed=False,authority=SimpleNamespace(fingerprint='a'*64))
    runner.runtime=SimpleNamespace(bundle=SimpleNamespace(sha256='b'*64))
    runner.expected_model_sha256='c'*64;runner._verify_assets=lambda:None
    profile=load_task_package(PACKAGE).host.eval_profiles[1];calls=[]
    def source(root):
        path=root/'source.tar.gz';path.write_bytes(b'explicit source fixture');return path
    def train(patch,path,phase,token):
        body=json.loads((tmp_path/'control/baseline_execution.json').read_text())['binding']
        assert patch is None and phase=='formal' and body['token']==token
        calls.append(('train',token));return None,'checkpoint-fixture',{'offline':True,'steps_completed':1}
    def score(path,checkpoint,token):calls.append(('score',token));return receipt(profile,'formal')
    runner._source_archive=source;runner._train=train;runner._formal_score=score
    runner._record_replay=lambda *a:None
    return runner,profile,calls


def test_baseline_binding_precedes_work_and_original_token_is_reused(baseline):
    runner,profile,calls=baseline
    original=runner.run_baseline(profile=profile)
    token=calls[0][1]
    assert calls==[('train',token),('score',token)]
    with pytest.raises(BackendError,match='already registered'):runner.run_baseline(profile=profile)
    assert len(calls)==2
    runner.host.resumed=True
    runner._train=lambda *a:pytest.fail('cannot train another baseline')
    runner._formal_score=lambda *a:pytest.fail('cannot score another baseline')
    def recover_train(patch,path,phase,retained,bound_profile):
        assert patch is None and path.is_file() and retained==token and bound_profile==profile
        calls.append(('recover-train',retained));return None,'checkpoint-fixture',{'offline':True,'steps_completed':1}
    def recover_score(path,checkpoint,retained,bound_profile):
        assert retained==token;calls.append(('recover-score',retained));return original
    runner.restore_training=recover_train;runner.restore_formal_score=recover_score
    assert runner.run_baseline(profile=profile,recovery='settled')==original
    assert calls[-2:]==[('recover-train',token),('recover-score',token)]


def test_baseline_unknown_original_work_does_not_dispatch_again(baseline):
    runner,profile,calls=baseline;runner.run_baseline(profile=profile)
    runner.host.resumed=True
    def unavailable(*a):raise BackendError('original operation unresolved')
    runner.restore_training=unavailable
    with pytest.raises(BackendError,match='unresolved'):runner.run_baseline(profile=profile,recovery='settled')
    assert len(calls)==2


def test_baseline_protocol_change_refuses_before_original_collection(baseline):
    runner,profile,calls=baseline;runner.run_baseline(profile=profile)
    runner.host.resumed=True;runner.expected_model_sha256='d'*64
    runner.restore_training=lambda *a:pytest.fail('must reject changed baseline protocol')
    with pytest.raises(ValueError,match='identity differs'):runner.run_baseline(profile=profile,recovery='settled')
    assert len(calls)==2


def test_replay_metadata_publication_is_idempotent_and_never_overwrites(tmp_path):
    path=tmp_path/'receipt.json';value={'score':.4}
    Ai4aiDpoLeaseRunner._publish_replay_json(path,value)
    before=path.read_bytes()
    Ai4aiDpoLeaseRunner._publish_replay_json(path,value)
    with pytest.raises(ValueError,match='metadata differs'):
        Ai4aiDpoLeaseRunner._publish_replay_json(path,{'score':.5})
    assert path.read_bytes()==before
