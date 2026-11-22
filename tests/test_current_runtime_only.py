"""Removed research controllers and formats must never be selected implicitly."""
import json
from pathlib import Path
import pytest
from multivac_rsi.eval_broker import EvalBroker, EvalBrokerError
from multivac_rsi.run_resume import RunResume
from multivac_rsi.runner.main import select_loop_mode
from fakes import IdleEvaluationBackend


def test_runner_defaults_to_agent_and_rejects_host_control():
    assert not hasattr(EvalBroker, 'restore_completed_code_attempt')
    assert select_loop_mode({}) == 'agent_owned'
    with pytest.raises(ValueError):
        select_loop_mode({}, configured_ownership='host_orchestrated')


@pytest.mark.parametrize('schema,extra', [
    ('multivac_rsi.run_resume.v1', {}),
    ('multivac_rsi.run_resume.v2', {'legacy_workspace_evidence': 'old-collector.json'}),
])
def test_old_resume_manifest_refused_before_loading_artifacts(tmp_path, schema, extra):
    manifest=tmp_path/'resume.json'
    manifest.write_text(json.dumps({'schema_version':schema,'mode':'native_checkpoint_new_worker',
        'checkpoint':'missing','workspace':'missing','runtime_source_root':'missing',**extra}))
    with pytest.raises(ValueError):RunResume.load(manifest)


def test_old_broker_state_is_rejected_without_rewriting_it(tmp_path):
    def open_broker(resume=False):
        return EvalBroker.open(None,workroot=tmp_path/'work',run_dir=tmp_path/'eval',
            evaluation_backend=IdleEvaluationBackend(),evaluation_target={'candidate_kind':'code'},resume=resume)
    broker=open_broker()
    broker._persist_state()
    path=tmp_path/'eval/broker_state.json'
    payload=json.loads(path.read_text());payload['schema']='multivac_rsi.eval_broker_state.v1'
    path.write_text(json.dumps(payload));before=path.read_bytes()
    with pytest.raises(EvalBrokerError):open_broker(resume=True)
    assert path.read_bytes()==before
