"""Agent IPC training requests on CPU protocol fixtures, not real LLM research."""
import json
import os
from pathlib import Path
import subprocess
import sys
import pytest

from multivac_rsi.training import TrainingRecipePolicy
from multivac_rsi.training_action import TrainingAction
from multivac_rsi.training_launch import parse_training_launch
from multivac_rsi.run_config import RunConfig, run_from_config
from test_run_config import setup_config
from multivac_rsi.agent_gate import AgentGateHandler
from multivac_rsi.compute.client import ComputeClient
from multivac_rsi.compute.lease import Requester
from test_configured_training import prepared
from multivac_rsi.task_actions import TaskActionError


@pytest.mark.parametrize('namespace',['train','infer'])
def test_submit_does_not_treat_invented_request_flag_as_request_id(namespace):
    from multivac_rsi.agent_cli import build_parser
    parser=build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([namespace,'submit','--path','request.json','--request','{"data_path":"data"}'])
    parsed=parser.parse_args([namespace,'submit','--path','request.json','--request-id','round-1'])
    assert parsed.path=='request.json' and parsed.request_id=='round-1'


@pytest.fixture
def entry(prepared):
    host,adapter,refs,_=prepared
    data=host.workspace/'data';data.mkdir()
    import shutil
    shutil.copytree(host.artifacts.resolve(refs['data']),data/'round1')
    policy=TrainingRecipePolicy({'stage':'sft','dataset':'train','finetuning_type':'full','learning_rate':1e-5},('/learning_rate',))
    action=TrainingAction(adapter=adapter,service=host.agent_context().train,artifacts=host.artifacts,
        model=refs['model'],policy=policy,workroot=host.workspace,run_dir=host.run_dir/'control/training',
        journal=host.trajectory_journal(),fixed_inputs={'fixture':refs['fixture']},
        startup_authority={'run':host.authority.fingerprint,'fixture':'training-protocol'})
    host.bind_training_action(action)
    host.start_agent_gate(unix_socket=False,listen_tcp='tcp://127.0.0.1:0',token='training-test-token')
    gate=host._agent_gate
    env={**os.environ,'RSI_AGENT_GATE':gate.tcp_endpoint,'RSI_AGENT_GATE_TOKEN':'training-test-token',
         'PYTHONPATH':str(Path(__file__).parents[1]/'src'),'PYTHONIOENCODING':'utf-8'}
    def cli(*args,ok=True):
        result=subprocess.run([sys.executable,'-m','multivac_rsi.agent_cli','--raw','train',*args],cwd=host.workspace,
                              env=env,capture_output=True,text=True,encoding='utf-8',timeout=40)
        if ok:assert result.returncode==0,result.stderr
        else:assert result.returncode!=0
        return json.loads(result.stdout)
    def write(name,**changes):
        body={'data_path':'data/round1','changes':{'/learning_rate':2e-5},**changes}
        (host.workspace/name).write_text(json.dumps(body),encoding='utf-8')
    yield host,action,cli,write


def test_cli_submits_observes_and_reuses_only_identical_request(entry):
    host,action,cli,write=entry
    description=cli('describe')['result']
    assert description['mutable_fields']==['/learning_rate']
    assert description['request_schema']['properties']['changes']['propertyNames']['pattern']=='^/'
    assert str(host.run_dir) not in json.dumps(description)
    write('request.json')
    first=cli('submit','--path','request.json','--request-id','round1')['result']
    assert first['job_id']=='round1'
    finished=cli('wait','round1','--timeout','30')['result']
    assert finished['state']=='completed' and finished['candidate']['kind']=='weights'
    manifest=action.evidence.load('round1',expected_sha256=finished['manifest_sha256'],artifacts=host.artifacts)
    assert manifest['payload']['plan']['metadata']['requested_model_sha256']==action.model.sha256
    assert manifest['payload']['request']['data_path']=='data/round1'
    duplicate=cli('submit','--path','request.json','--request-id','round1')['result']
    assert duplicate['plan_sha256']==finished['plan_sha256']
    assert len(host.gateway._live)==1
    (host.workspace/'data/round1/train.json').write_text('[{"instruction":"new","output":"new"}]')
    assert action.evidence.load('round1',expected_sha256=finished['manifest_sha256'],artifacts=host.artifacts)==manifest
    cli('submit','--path','request.json','--request-id','round1',ok=False)
    second=cli('submit','--path','request.json','--request-id','round2')['result']
    assert cli('wait','round2','--timeout','30')['result']['state']=='completed'
    assert second['plan_sha256']!=first['plan_sha256']
    assert len(host.gateway._live)==2
    assert all(live.rec.state.terminal for live in host.gateway._live.values())
    events=host.trajectory_journal().path.read_text()
    assert 'training_submitted' in events and 'training_finished' in events
    assert 'training-test-token' not in events


@pytest.mark.parametrize('body',[{'image':'other'},{'changes':{'/stage':'dpo'}},
    {'data_path':'../private'},{'data_path':'other'},{'base_job_id':'unowned'}])
def test_agent_cannot_override_execution_scope_or_model_source(entry,body):
    host,_,cli,write=entry
    write('denied.json',**body)
    result=cli('submit','--path','denied.json','--request-id','denied',ok=False)
    assert not result['ok'] and not host.gateway._live
    assert str(host.run_dir) not in json.dumps(result)


@pytest.mark.parametrize('changes',[{'learning_rate':2e-5},{'/dataset':'private sentinel'}])
def test_recipe_rejection_guides_correction_without_exposing_values(entry,changes):
    host,_,cli,write=entry
    write('request.json',changes=changes)
    rejected=cli('submit','--path','request.json','--request-id','correctable',ok=False)
    projected=json.dumps(rejected)
    assert 'canonical JSON pointers' in projected and 'mutable_fields' in projected
    assert 'private sentinel' not in projected and str(host.run_dir) not in projected
    assert not host.gateway._live
    write('request.json')
    cli('submit','--path','request.json','--request-id','correctable')
    assert cli('wait','correctable')['result']['state']=='completed'
    assert len(host.gateway._live)==1


@pytest.mark.parametrize('identifier',['{"data_path":"private sentinel"}','bad/id','-bad','x'*129])
def test_submit_envelope_guides_correctable_identity_without_registration(entry,identifier):
    host,action,cli,write=entry
    schema=cli('describe')['result']['submit_schema']
    assert schema['required']==['path','request_id']
    import re
    assert re.fullmatch(schema['properties']['request_id']['pattern'],identifier) is None
    write('request.json')
    rejected=cli('submit','--path','request.json','--request-id='+identifier,ok=False)
    text=json.dumps(rejected)
    assert 'submit_schema' in text and '1-128' in text
    assert 'private sentinel' not in text and not action._jobs and not host.gateway._live
    cli('submit','--path','request.json','--request-id','corrected-1')
    assert cli('wait','corrected-1')['result']['state']=='completed'


def test_host_side_research_submission_is_rejected(entry):
    host,_,_,write=entry
    write('request.json')
    response=host._agent_gate.host_handle({'op':'train.submit','path':'request.json'})
    assert not response['ok'] and not host.gateway._live


def test_frozen_training_authorization_uses_owned_evidence_not_files(entry,tmp_path):
    host,action,cli,write=entry
    write('request.json')
    cli('submit','--path','request.json','--request-id','owned')
    result=cli('wait','owned')['result'];candidate=action.candidate_for_job('owned')
    import shutil
    frozen=tmp_path/'frozen';shutil.copytree(host.artifacts.resolve(candidate.artifacts[0]),frozen)
    provenance={'source':'training','job_id':'owned','candidate_id':candidate.id,
                'training_plan_sha256':result['plan_sha256']}
    assert action.authorize_artifact(provenance,frozen)['artifact_sha256']==candidate.artifacts[0].sha256
    with pytest.raises(TaskActionError,match='GPU training receipt'):
        action.authorize_artifact(provenance,frozen,require_gpu=True)
    with pytest.raises(ValueError,match='completed owned training candidate'):
        action.authorize_artifact({**provenance,'job_id':'foreign'},frozen)
    (frozen/'trainer_meta.json').write_text(json.dumps({'mode':'sft','device':'cuda'}))
    with pytest.raises(ValueError,match='completed owned training candidate'):
        action.authorize_artifact(provenance,frozen)


def test_request_symlink_cannot_escape_workspace(entry,tmp_path):
    host,_,cli,_=entry
    secret=tmp_path/'outside.json';secret.write_text('{}')
    link=host.workspace/'linked.json'
    try:link.symlink_to(secret)
    except OSError:pytest.skip('symlink creation unavailable')
    cli('submit','--path','linked.json','--request-id','linked',ok=False)


def test_training_launch_shape_and_relative_asset_binding(tmp_path):
    raw={'adapter_config':{'adapter':'custom'},'model':{'path':'model','sha256':'a'*64},
         'recipe':{'custom':1},'mutable_fields':['/custom'],'data_roots':['datasets']}
    parsed=parse_training_launch(raw,tmp_path)
    assert parsed['model']['path']==str((tmp_path/'model').resolve())
    assert parsed['data_roots']==['datasets']
    assert parsed['allow_model_evolution'] is False


def test_output_validation_failure_retains_actual_usage(entry,prepared):
    host,action,cli,write=entry
    _,_,refs,script=prepared
    script.write_text(script.read_text().replace("output/'model.safetensors'","output/'adapter_model.safetensors'"))
    action.fixed_inputs={'fixture':host.artifacts.add_path(script.parent)}
    write('request.json')
    cli('submit','--path','request.json','--request-id','invalid-output')
    result=cli('wait','invalid-output')['result']
    assert result['state']=='failed' and 'candidate' not in result
    assert result['usage']['wall_s']>0
    assert len(host.gateway._live)==1


def test_formal_launch_binds_training_before_agent_execution(tmp_path,prepared,monkeypatch):
    _,_,refs,_=prepared
    source=prepared[0].artifacts
    path,raw=setup_config(tmp_path)
    raw['run_dir']='formal-run'
    raw['training']={'adapter_config':{'adapter':'llamafactory','version':'1.0',
        'lease':{'image':'cpu-label','timeout_s':30,'gpu':0},'env':{'PYTHONPATH':'{input:fixture}'}},
        'model':{'path':str(source.resolve(refs['model'])),'sha256':refs['model'].sha256},
        'assets':{'fixture':{'path':str(source.resolve(refs['fixture'])),'sha256':refs['fixture'].sha256}},
        'recipe':{'stage':'sft','dataset':'train','finetuning_type':'full'},'data_roots':['datasets']}
    path.write_text(json.dumps(raw))
    config=RunConfig.load(path)
    assert config.to_dict()['training']['model']['sha256']==refs['model'].sha256
    def agent(host,spec):
        assert host._training_action.describe()['data_roots']==['datasets']
        assert not host.gateway._live  # Binding itself does not train.
        return {'ok':True}
    monkeypatch.setattr('multivac_rsi.run_config.run_agent_process',agent)
    assert run_from_config(config)['ok']


def test_authorized_evolution_uses_only_completed_job_weights(entry,prepared):
    host,action,cli,write=entry
    script=prepared[3]
    script.write_text(script.read_text().replace("==b'base'","in (b'base',b'protocol-produced-weights')"))
    action.fixed_inputs={'fixture':host.artifacts.add_path(script.parent)}
    action.allow_model_evolution=True
    write('first.json');cli('submit','--path','first.json','--request-id','first')
    first=cli('wait','first')['result']['candidate']
    write('second.json',base_job_id='first');cli('submit','--path','second.json','--request-id','second')
    second=cli('wait','second')['result']['candidate']
    assert second['parent_ids']==[first['id']]
    assert second['base_ref']==first['artifacts'][0]['sha256']
    assert len(host.gateway._live)==2


def test_training_wait_timeout_observes_same_job_without_resubmission(entry):
    import threading
    host,action,cli,write=entry
    release=threading.Event();original=action.adapter
    class PausedAdapter:
        def capabilities(self):return original.capabilities()
        def prepare(self,**kwargs):return original.prepare(**kwargs)
        def train(self,*args,**kwargs):
            assert release.wait(15)
            return original.train(*args,**kwargs)
    action.adapter=PausedAdapter()
    try:
        write('request.json');cli('submit','--path','request.json','--request-id','observed')
        result=cli('wait','observed','--timeout','.01')['result']
        assert result['observation_timed_out'] is True and result['state']=='running'
        assert not host.gateway._live
        release.set()
        assert cli('wait','observed')['result']['state']=='completed'
        assert len(host.gateway._live)==1
    finally:release.set()


def test_data_copy_limit_refuses_request_before_any_job_is_created(entry):
    host,action,cli,write=entry
    action.limits=(2,65536)
    write('request.json')
    response=cli('submit','--path','request.json','--request-id','oversized',ok=False)
    assert not response['ok'] and not action._jobs and not host.gateway._live


def test_identical_plans_do_not_inherit_another_requests_receipts(entry):
    host,action,cli,write=entry
    original=action.adapter
    class RepeatedPlanAdapter:
        plan=None;calls=0
        def capabilities(self):return original.capabilities()
        def prepare(self,**kwargs):
            if self.plan is None:self.plan=original.prepare(**kwargs)
            return self.plan
        def train(self,*args,**kwargs):
            self.calls+=1
            if self.calls==2:raise RuntimeError('private preexecution refusal')
            return original.train(*args,**kwargs)
    action.adapter=RepeatedPlanAdapter()
    write('request.json')
    cli('submit','--path','request.json','--request-id','first')
    first=cli('wait','first')['result']
    assert first['state']=='completed' and len(first['resource_receipts'])==1
    cli('submit','--path','request.json','--request-id','second')
    second=cli('wait','second')['result']
    assert first['plan_sha256']==second['plan_sha256']
    assert second['state']=='failed' and second['usage'] is None and second['resource_receipts']==[]
    cli('submit','--path','request.json','--request-id','third')
    third=cli('wait','third')['result']
    assert third['state']=='completed' and len(third['resource_receipts'])==1
    assert first['resource_receipts'][0]['lease']!=third['resource_receipts'][0]['lease']
    assert cli('status','first')['result']['resource_receipts']==first['resource_receipts']
    assert len(host.gateway._live)==2
    persisted=json.loads((action.root/'second/state.json').read_text())
    assert persisted['usage'] is None and persisted['resource_receipts']==[]


def test_failed_training_preserves_released_resource_event(entry,prepared):
    host,action,cli,write=entry
    script=prepared[3]
    script.write_text(script.read_text().replace("output/'model.safetensors'","output/'adapter_model.safetensors'"))
    action.fixed_inputs={'fixture':host.artifacts.add_path(script.parent)}
    write('request.json');cli('submit','--path','request.json','--request-id','failed')
    result=cli('wait','failed')['result']
    assert result['state']=='failed' and len(result['resource_receipts'])==1
    events=[json.loads(line) for line in host.trajectory_journal().path.read_text().splitlines()]
    resource=next(event for event in events if event['event']=='training_resource_released')
    assert resource['lease_id']==result['resource_receipts'][0]['lease']
    assert resource['usage']['wall_s']==result['usage']['wall_s']
    assert all(live.rec.state.terminal for live in host.gateway._live.values())


def test_failed_training_retains_private_command_text_outside_agent_result(entry,prepared):
    host,action,cli,write=entry
    script=prepared[3]
    script.write_text(script.read_text()+"\nimport sys\nprint('fixture-private-stderr',file=sys.stderr)\nraise SystemExit(7)\n")
    action.fixed_inputs={'fixture':host.artifacts.add_path(script.parent)}
    write('request.json');cli('submit','--path','request.json','--request-id','exits')
    result=cli('wait','exits')['result']
    assert result['state']=='failed'
    assert 'fixture-private-stderr' not in json.dumps(result)
    private=json.loads((action.root/'exits/private_failure.json').read_text())
    assert private['schema_version']=='multivac_rsi.training_failure.v1'
    assert private['exit_code']==7 and private['timed_out'] is False
    assert 'fixture-private-stderr' in private['stderr_tail']


def test_stderr_tail_feedback_shows_the_agent_its_own_failure_without_changing_sealed_state(entry,prepared):
    host,action,cli,write=entry
    script=prepared[3]
    script.write_text(script.read_text()+"\nimport sys\nprint('fixture-own-stderr sk-'+'A'*24,file=sys.stderr)\nraise SystemExit(7)\n")
    action.fixed_inputs={'fixture':host.artifacts.add_path(script.parent)}
    action.failure_feedback='stderr_tail'
    assert cli('describe')['result']['failure_feedback']=='stderr_tail'
    write('request.json');cli('submit','--path','request.json','--request-id','exits')
    result=cli('wait','exits')['result']
    failure=result['failure']
    assert failure['code']=='training_failed' and failure['exit_code']==7 and failure['timed_out'] is False
    assert 'fixture-own-stderr' in failure['stderr_tail'] and 'A'*24 not in failure['stderr_tail']
    assert cli('status','exits')['result']['failure']==failure
    persisted=json.loads((action.root/'exits/state.json').read_text())
    assert persisted['failure']=={'code':'training_failed','retryable':False}


def test_compute_refusal_tells_the_agent_why_its_training_failed(entry,prepared):
    """A refused lease (here: lease budget used up) is reported, not hidden behind training_failed."""
    host,action,cli,write=entry
    budget=host.gateway.budget
    budget._leases=budget.spec.lease_count
    write('request.json');cli('submit','--path','request.json','--request-id','no-budget')
    failure=cli('wait','no-budget')['result']['failure']
    assert failure['code']=='training_failed' and failure['compute_refused']=='budget'
    assert failure['reason']=='budget exhausted' and failure['retryable'] is False
    persisted=json.loads((action.root/'no-budget/state.json').read_text())
    assert persisted['failure']=={'code':'training_failed','retryable':False}


def test_lease_refusal_finds_the_rejection_through_wrapping_errors():
    from multivac_rsi.compute.lease import LeaseRejected, lease_refusal
    try:
        try:
            raise LeaseRejected("max_concurrent_gpus=1 exceeded (held=1 + asked=1)", "resource_limit", retryable=True)
        except LeaseRejected as error:
            raise RuntimeError("service could not start") from error
    except RuntimeError as wrapped:
        refusal=lease_refusal(wrapped)
    assert refusal=={'compute_refused':'resource_limit','reason':'max_concurrent_gpus=1 exceeded (held=1 + asked=1)',
                     'retryable':True}
    assert lease_refusal(ValueError('unrelated')) is None

def test_failure_feedback_is_a_validated_training_launch_field(tmp_path):
    from multivac_rsi.training_launch import parse_training_launch
    base={'adapter_config':{'adapter':'python_method'},'recipe':{},'mutable_fields':[],
          'model':{'path':'model','sha256':'0'*64}}
    assert 'failure_feedback' not in parse_training_launch(base,tmp_path)
    assert parse_training_launch({**base,'failure_feedback':'stderr_tail'},tmp_path)['failure_feedback']=='stderr_tail'
    with pytest.raises(ValueError,match='failure_feedback'):
        parse_training_launch({**base,'failure_feedback':'all'},tmp_path)


@pytest.mark.parametrize('info, message', [
    ({'dataset': 'round1', 'train_path': 'sample.jsonl'}, 'missing: train'),
    (None, 'must include dataset_info.json'),
    ({'train': {'dataset': 'round1', 'train_path': 'sample.jsonl'}}, 'must be an object with \\"file_name\\"'),
    ({'train': {'file_name': '../outside.jsonl'}}, 'is not a file in the data directory'),
    ({'train': {'file_name': 'qa.jsonl'}}, "records lack the alpaca columns 'instruction', 'output'"),
])
def test_input_contract_rejection_tells_the_agent_what_to_fix(entry, info, message):
    host, action, cli, write = entry
    registry = host.workspace / 'data/round1/dataset_info.json'
    if info is None:
        registry.unlink()
    else:
        registry.write_text(json.dumps(info), encoding='utf-8')
        (registry.parent / 'qa.jsonl').write_text(json.dumps({'question': 'q', 'answer': 'A'}) + '\n', encoding='utf-8')
    write('request.json')
    response = cli('submit', '--path', 'request.json', '--request-id', 'bad-data', ok=False)
    assert not response['ok'] and 'input contract' in json.dumps(response) and message in json.dumps(response)
    assert 'private diagnostics' not in json.dumps(response)
    assert not action._jobs and not host.gateway._live


# ---- the drop count, under the name its readers read ------------------------
#: What the filter writes into /job/training/length_filter.json, trimmed to the
#: fields a reader acts on. Its shape is pinned by tests/test_training_length_filter.py;
#: what is pinned here is that it arrives, under this name, at all three places
#: that claim to carry it.
DROP_NOTE={'max_length':64,'samples':10,'kept':9,'longest_sample_tokens':70,
           'max_dropped_fraction':0.5,'rebound':True,
           'dropped_over_length':{'count':1,'fraction':0.1,'longest_dropped_tokens':70,
                                  'rows':[{'file':'train.json','row':3,'tokens':70}]}}


def _reporting_the_note(monkeypatch):
    """Make the training service report a filter note, whatever the fixture trains.

    The CPU protocol fixture declares no length filter, so nothing downstream of
    it would ever carry a count; patching the one method that fetches the note
    puts the plumbing under test without pretending this fixture tokenizes
    anything.
    """
    from multivac_rsi.services import TrainService
    monkeypatch.setattr(TrainService,'_length_filter_note',
                        lambda self,plan,lease:dict(DROP_NOTE))


def test_the_drop_count_reaches_the_status_the_state_file_and_the_restore(entry,monkeypatch):
    """"The platform writes the count" is the whole reason the Agent is not asked to.

    The count travels three hops -- the service's result, the job's state file,
    and ``train.status`` -- and the field is renamed on the way
    (``data_filter`` inside, ``data_length_filter`` out). Before this test no
    test named ``data_length_filter`` at all: the shipped tests stopped at the
    service's own return value, one hop short of every reader. A missed
    assignment on any later hop, or a rename of the key, would have left a
    receipt that says nothing while every test stayed green -- which is the
    defect this run already hit once (a renamed drop-count field) and the
    reason the 27B weights gate asks for the platform to carry the number.
    """
    host,action,cli,write=entry
    _reporting_the_note(monkeypatch)
    write('request.json')
    cli('submit','--path','request.json','--request-id','counted')
    finished=cli('wait','counted','--timeout','30')['result']
    assert finished['state']=='completed'
    # Hop 3: what the Agent is handed.
    assert finished['data_length_filter']==DROP_NOTE
    assert cli('status','counted')['result']['data_length_filter']==DROP_NOTE
    # Hop 2: sealed with the rest of the body, so a later persist cannot lose it.
    persisted=json.loads((action.root/'counted/state.json').read_text())
    assert persisted['data_length_filter']==DROP_NOTE
    # Hop 2 -> 3 across a controller restart: the restore carries the field, and
    # the projection of the restored entry still reports it.
    snapshots=action.evidence.terminal_snapshots(artifacts=host.artifacts,ledger=host.ledger)
    restored=action.validate_retained_snapshots(snapshots,adapter=action.adapter,adapters=action.adapters,
        policy=action.policy,policies=action.policies or None,
        allow_model_evolution=action.allow_model_evolution)
    assert restored['counted']['data_filter']==DROP_NOTE
    assert action._project(restored['counted'])['data_length_filter']==DROP_NOTE


def test_a_failed_job_still_carries_the_count_that_explains_it(entry,prepared,monkeypatch):
    """The case the count explains best is the job that did not finish."""
    host,action,cli,write=entry
    _reporting_the_note(monkeypatch)
    script=prepared[3]
    script.write_text(script.read_text().replace("output/'model.safetensors'","output/'adapter_model.safetensors'"))
    action.fixed_inputs={'fixture':host.artifacts.add_path(script.parent)}
    write('request.json')
    cli('submit','--path','request.json','--request-id','shortfall')
    result=cli('wait','shortfall')['result']
    assert result['state']=='failed'
    assert result['data_length_filter']==DROP_NOTE
    assert json.loads((action.root/'shortfall/state.json').read_text())['data_length_filter']==DROP_NOTE


def test_a_job_whose_plan_declares_no_filter_reports_no_count(entry):
    """The control: the field is absent rather than zero, and absent is not "measured 0"."""
    host,action,cli,write=entry
    write('request.json')
    cli('submit','--path','request.json','--request-id','unfiltered')
    finished=cli('wait','unfiltered','--timeout','30')['result']
    assert finished['state']=='completed'
    assert 'data_length_filter' not in finished
    assert 'data_length_filter' not in json.loads((action.root/'unfiltered/state.json').read_text())
