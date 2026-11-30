"""Owned artifact handoff through the ordinary Broker; controlled CPU fixtures."""
import json
import os
from pathlib import Path
import sys
import pytest

from multivac_rsi.eval_broker import EvalBroker, EvalBrokerError
from multivac_rsi.compute.lease import Requester
from multivac_rsi.candidate import CandidateArtifactBinding
from test_eval_broker_adapter import _external_package
from test_configured_training import prepared
from test_training_agent_entry import entry


@pytest.fixture
def connected(entry,prepared,tmp_path):
    host,action,cli,write=entry
    script=prepared[3]
    script.write_text(script.read_text().replace("b'protocol-produced-weights'","str(recipe.get('learning_rate')).encode()"))
    action.fixed_inputs={'fixture':host.artifacts.add_path(script.parent)}
    evaluator=tmp_path/'evaluate.py'
    evaluator.write_text('''import json,pathlib,sys
model=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2])
value=float((model/'model.safetensors').read_text())
out.write_text(json.dumps({'metrics':{'score':value}}))
''')
    target={'adapter':'command','candidate_kind':'final_model','modality':'llm','suite':'protocol','feedback':'aggregate',
        'backend_api_version':'multivac_rsi.evaluation_backend.v1','execution_mode':'async','metrics':[{'id':'score','direction':'maximize'}],
        'evaluator_runtime':{'fingerprint':'fixed-cpu-protocol','command':[sys.executable,str(evaluator),'{candidate}','{receipt}']}}
    # The Broker intentionally owns a different ArtifactStore from training.
    broker=EvalBroker.open_from_package(_external_package(target),workroot=host.workspace,
        run_dir=host.run_dir/'heval',journal=host.trajectory_journal())
    host.bind_eval_session(broker=broker);action.bind_evaluator(broker)
    yield host,action,cli,write,broker


def evaluate(cli,job,attempt,ok=True):
    return cli('evaluate',job,'--attempt-id',attempt,'--rationale','Agent selected this trained candidate',
               '--changed-surface','training_data',ok=ok)


def test_only_trusted_handoff_projects_training_source_into_execution(connected):
    host,action,cli,write,broker=connected
    captured=[]
    original=broker.evaluation_backend.evaluate
    def record(candidate,target,**kwargs):
        captured.append(target['execution_context'])
        return original(candidate,target,**kwargs)
    broker.evaluation_backend.evaluate=record
    write('request.json');cli('submit','--path','request.json','--request-id','owned')
    cli('wait','owned');evaluate(cli,'owned','owned-eval')
    assert broker.wait_attempt({'attempt_id':'owned-eval','timeout_s':30})['status']=='completed'
    assert captured[-1]['artifact_source']['job_id']=='owned'
    assert captured[-1]['artifact_source']['source']=='training'
    candidate=action.candidate_for_job('owned')
    import shutil
    shutil.copytree(host.artifacts.resolve(candidate.artifacts[0]),host.workspace/'copy')
    os.chmod(host.workspace/'copy/model.safetensors',0o644);(host.workspace/'copy/model.safetensors').write_text('0.5')
    broker.submit_attempt({'kind':'final_model','path':'copy','attempt_id':'direct',
        'rationale':'test forged metadata','changed_surface':'training_data',
        'artifact_source':captured[-1]['artifact_source'],'async':True},requester=Requester.AGENT)
    assert 'artifact_source' not in captured[-1]
    broker.wait_attempt({'attempt_id':'direct','timeout_s':30})


@pytest.mark.parametrize('prepared',[{}, {'service_only_roles':['train']}],indirect=True)
def test_cli_training_feedback_second_submission_and_explicit_final_selection(connected):
    host,action,cli,write,broker=connected
    if host.task.extra.get('service_only_roles'):
        from multivac_rsi.compute.lease import LeaseSpec,Role,LeaseRejected
        with pytest.raises(LeaseRejected):host.agent_context().compute.request(LeaseSpec(Role.TRAIN,'cpu-label',30,gpu=0))
        assert not host.gateway._live
    assert cli('describe')['result']['evaluation_handoff']['enabled']
    write('request.json');cli('submit','--path','request.json','--request-id','first')
    cli('wait','first')
    assert not broker._history and not broker._pending_evaluations  # Training does not score eagerly.
    evaluate(cli,'first','eval-first')
    assert broker.wait_attempt({'attempt_id':'eval-first','timeout_s':30})['status']=='completed'
    first=broker.last_result()['metrics']['score']
    duplicate=evaluate(cli,'first','eval-first')['result']
    assert duplicate['status']=='completed' and len(broker._history)==1
    # Scripted caller chooses its next request after feedback; no Host decision.
    write('next.json',changes={'/learning_rate':3e-5})
    cli('submit','--path','next.json','--request-id','second');cli('wait','second')
    evaluate(cli,'second','eval-second')
    assert broker.wait_attempt({'attempt_id':'eval-second','timeout_s':30})['status']=='completed'
    assert broker.last_result()['metrics']['score']!=first
    assert broker.selected_attempt_id is None
    assert broker.request_final({'attempt_id':'eval-second'})['selected']
    selected=broker.selected_payload_path()
    assert selected.is_dir() and not selected.is_relative_to(host.workspace)
    assert float((selected/'model.safetensors').read_text())==3e-5
    provenance=broker._history[-1].candidate_ref['metadata']['provenance']
    assert provenance['job_id']=='second' and provenance['source']=='training'
    assert not (host.workspace/'model.safetensors').exists()
    assert 'training_evaluation_requested' in host.trajectory_journal().path.read_text()


def test_unowned_or_unfinished_training_job_cannot_be_scored(connected):
    host,_,cli,_,broker=connected
    evaluate(cli,'unknown','eval-unknown',ok=False)
    assert not broker._pending_evaluations and not host.gateway._live


def test_evaluation_identity_cannot_rebind_metadata(connected):
    _,_,cli,write,broker=connected
    write('request.json');cli('submit','--path','request.json','--request-id','first');cli('wait','first')
    evaluate(cli,'first','eval-first')
    assert broker.wait_attempt({'attempt_id':'eval-first','timeout_s':30})['status']=='completed'
    response=cli('evaluate','first','--attempt-id','eval-first','--rationale','changed rationale',
                 '--changed-surface','weights',ok=False)
    assert not response['ok'] and len(broker._history)==1


def test_raw_reference_cannot_enter_public_broker_submission(connected):
    _,_,_,_,broker=connected
    with pytest.raises(EvalBrokerError,match='raw candidate'):
        broker.submit_attempt({'kind':'final_model','artifact_ref':{'id':'guessed'}},requester=Requester.AGENT)


def test_tampered_owned_source_rejected_before_evaluation(connected):
    host,action,cli,write,broker=connected
    write('request.json');cli('submit','--path','request.json','--request-id','first');cli('wait','first')
    candidate=action._jobs['first']['candidate']
    path=host.artifacts.resolve(candidate.artifacts[0])
    binding=CandidateArtifactBinding(candidate.artifacts[0],{'source':'test-owned'},path)
    os.chmod(path/'model.safetensors',0o644);(path/'model.safetensors').write_bytes(b'tampered')
    with pytest.raises(EvalBrokerError,match='artifact identity'):
        broker.submit_artifact({'kind':'final_model','attempt_id':'tampered','async':True},binding)
    assert not broker._pending_evaluations


def test_bound_source_mutation_during_freeze_cannot_gain_a_score(connected,monkeypatch):
    host,action,cli,write,broker=connected
    write('request.json');cli('submit','--path','request.json','--request-id','first');cli('wait','first')
    ref=action._jobs['first']['candidate'].artifacts[0]
    source=host.artifacts.resolve(ref)
    binding=CandidateArtifactBinding(ref,{'source':'owned'},source)
    freeze=broker.artifact_adapter.freeze
    def mutate(path,**kwargs):
        os.chmod(Path(path)/'model.safetensors',0o644);(Path(path)/'model.safetensors').write_bytes(b'changed while freezing')
        return freeze(path,**kwargs)
    monkeypatch.setattr(broker.artifact_adapter,'freeze',mutate)
    with pytest.raises(EvalBrokerError,match='changed while freezing'):
        broker.submit_artifact({'kind':'final_model','attempt_id':'raced','async':True},binding)
    assert not broker._pending_evaluations and broker.selected_attempt_id is None
