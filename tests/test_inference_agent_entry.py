"""Native Agent CLI uses fixed inference environment and run-owned model catalog."""
import json
import os
from pathlib import Path
import subprocess
import sys
import pytest

from multivac_rsi.candidate_catalog import CandidateCatalog
from multivac_rsi.inference_action import InferenceAction
from multivac_rsi.inference_runtime import inference_adapter_from_config
from multivac_rsi.run_config import RunConfig,run_from_config
from test_configured_training import prepared
from test_vllm_batch_adapter import batch
from test_run_config import setup_config
from test_training_agent_entry import entry


@pytest.fixture
def inference_entry(batch):
    host,candidate,items,configuration,_=batch
    root=host.workspace/'queries';root.mkdir()
    (root/'items.json').write_text(host.artifacts.read_text(items))
    action=InferenceAction(adapter=inference_adapter_from_config(configuration),service=host.agent_context().infer,
        artifacts=host.artifacts,catalog=CandidateCatalog({'initial':candidate}),workroot=host.workspace,
        run_dir=host.run_dir/'control/inference',journal=host.trajectory_journal(),
        startup_authority={'run':host.authority.fingerprint,'adapter':configuration})
    host.bind_inference_action(action)
    host.start_agent_gate(unix_socket=False,listen_tcp='tcp://127.0.0.1:0',token='infer-fixture-token')
    env={**os.environ,'RSI_AGENT_GATE':host._agent_gate.tcp_endpoint,'RSI_AGENT_GATE_TOKEN':'infer-fixture-token',
         'PYTHONPATH':str(Path(__file__).parents[1]/'src'),'PYTHONIOENCODING':'utf-8'}
    def cli(*args,ok=True):
        result=subprocess.run([sys.executable,'-m','multivac_rsi.agent_cli','--raw','infer',*args],cwd=host.workspace,
            env=env,capture_output=True,text=True,encoding='utf-8',timeout=40)
        assert (result.returncode==0)==ok,result.stderr
        return json.loads(result.stdout)
    def write(**changes):
        (host.workspace/'request.json').write_text(json.dumps({'model_id':'initial','items_path':'queries/items.json',**changes}))
    yield host,action,cli,write


def test_agent_reads_outputs_and_duplicate_submission_does_not_generate_again(inference_entry):
    host,_,cli,write=inference_entry
    assert cli('describe')['result']['model_sources']['models']==['initial']
    description=cli('describe')['result']
    assert description['submit_schema']['required']==['path','request_id']
    assert description['request_schema']['required']==['model_id','items_path']
    schema=description['input_contract']['schema']
    assert schema['required']==['items']
    assert schema['properties']['items']['items']['required']==['id','prompt']
    write();cli('submit','--path','request.json','--request-id','query1')
    result=cli('wait','query1')['result']
    assert result['state']=='completed'
    assert result['predictions']['predictions'][0]['outputs'][0]['text']=='HELLO'
    assert result['usage']['wall_s']>0
    manifest=host._inference_action.jobs.evidence.load('query1',expected_sha256=result['manifest_sha256'],artifacts=host.artifacts)
    assert manifest['payload']['request']['model_id']=='initial'
    assert cli('submit','--path','request.json','--request-id','query1')['result']['state']=='completed'
    assert len(host.gateway._live)==1 and host.agent_driver is None
    assert str(host.run_dir) not in json.dumps(result)
    (host.workspace/'queries/items.json').write_text('{"items":[{"id":"new","prompt":"new"}]}')
    assert host._inference_action.jobs.evidence.load('query1',expected_sha256=result['manifest_sha256'],artifacts=host.artifacts)==manifest
    cli('submit','--path','request.json','--request-id','query1',ok=False)
    assert len(host.gateway._live)==1


@pytest.mark.parametrize('changes',[{'model_id':'unowned'},{'model_id':'training/unknown'},
    {'items_path':'../private'},{'items_path':'other/items.json'},{'engine_args':{'model':'other'}},
    {'image':'other'}])
def test_scope_and_environment_cannot_be_overridden(inference_entry,changes):
    host,_,cli,write=inference_entry
    write(**changes);cli('submit','--path','request.json','--request-id','denied',ok=False)
    assert not host.gateway._live


def test_host_side_research_inference_is_not_an_agent_request(inference_entry):
    host,_,_,write=inference_entry
    write()
    response=host._agent_gate.host_handle({'op':'infer.submit','path':'request.json','request_id':'denied'})
    assert not response['ok'] and not host.gateway._live


def test_formal_startup_binds_inference_without_model_calls(batch,tmp_path,monkeypatch):
    host,candidate,_,configuration,_=batch
    path,raw=setup_config(tmp_path);raw['run_dir']='inference-formal-run'
    raw['inference']={'adapter_config':configuration,'models':{'initial':{
        'path':str(host.artifacts.resolve(candidate.artifacts[0])),'sha256':candidate.artifacts[0].sha256}}}
    path.write_text(json.dumps(raw));config=RunConfig.load(path)
    def agent(actual,spec):
        assert actual._inference_action.describe()['model_sources']['models']==['initial']
        assert not actual.gateway._live
        return {'ok':True}
    monkeypatch.setattr('multivac_rsi.run_config.run_agent_process',agent)
    assert run_from_config(config)['ok']


def test_agent_infers_only_completed_owned_training_output(entry,batch):
    host,training,train_cli,write=entry
    actual,_,items,configuration,package=batch
    assert actual is host
    script=package/'vllm/__init__.py'
    script.write_text(script.read_text().replace("b'base'","b'protocol-produced-weights'"))
    action=InferenceAction(adapter=inference_adapter_from_config(configuration),service=host.agent_context().infer,
        artifacts=host.artifacts,catalog=CandidateCatalog(resolvers={'training':training.candidate_for_job}),
        workroot=host.workspace,run_dir=host.run_dir/'control/inference',journal=host.trajectory_journal(),
        startup_authority={'run':host.authority.fingerprint,'adapter':configuration,'models':'training'})
    host.bind_inference_action(action)
    (host.workspace/'queries').mkdir()
    (host.workspace/'queries/items.json').write_text(host.artifacts.read_text(items))
    request=host.workspace/'infer.json'
    request.write_text(json.dumps({'model_id':'training/missing','items_path':'queries/items.json'}))
    env={**os.environ,'RSI_AGENT_GATE':host._agent_gate.tcp_endpoint,'RSI_AGENT_GATE_TOKEN':'training-test-token',
         'PYTHONPATH':str(Path(__file__).parents[1]/'src')}
    def infer(*args,ok=True):
        result=subprocess.run([sys.executable,'-m','multivac_rsi.agent_cli','--raw','infer',*args],cwd=host.workspace,
            env=env,capture_output=True,text=True,timeout=40)
        assert (result.returncode==0)==ok,result.stderr
        return json.loads(result.stdout)['result'] if ok else None
    infer('submit','--path','infer.json','--request-id','not-owned',ok=False)
    assert not host.gateway._live
    write('train.json');train_cli('submit','--path','train.json','--request-id','trained')
    assert train_cli('wait','trained')['result']['state']=='completed'
    template=infer('describe')['model_sources']['selector_templates']['training']
    assert template=='training/<source_id>'
    request.write_text(json.dumps({'model_id':template.replace('<source_id>','trained'),'items_path':'queries/items.json'}))
    infer('submit','--path','infer.json','--request-id','trained-query')
    result=infer('wait','trained-query')
    assert result['state']=='completed'
    assert result['predictions']['model_sha256']==training.candidate_for_job('trained').artifacts[0].sha256
    assert result['predictions']['predictions'][0]['outputs'][0]['text']=='HELLO'
    assert len(host.gateway._live)==2 and host.agent_driver is None


@pytest.mark.parametrize('failure',['command','validation','projection','transfer','before-allocation'])
def test_failed_inference_preserves_only_its_released_receipts(inference_entry,batch,monkeypatch,failure):
    host,action,cli,write=inference_entry
    _,_,_,_,package=batch
    private='private diagnostic never projected'
    if failure in {'command','validation'}:
        script=package/'vllm/__init__.py'
        script.write_text('raise RuntimeError('+repr(private)+')' if failure=='command' else
            script.read_text().replace('text=value.upper()','text=True'))
    elif failure=='projection':
        def project(*args,**kwargs):raise ValueError(private)
        monkeypatch.setattr(type(action.adapter),'project_outputs',project)
    elif failure=='transfer':
        def put(*args,**kwargs):raise RuntimeError(private)
        monkeypatch.setattr(action.service._compute,'put',put)
    else:
        (host.workspace/'queries/items.json').write_text('{"items":[]}')
    write();cli('submit','--path','request.json','--request-id','failed')
    result=cli('wait','failed')['result']
    assert result['state']=='failed' and 'predictions' not in result and 'outputs' not in result
    assert private not in json.dumps(result) and str(host.run_dir) not in json.dumps(result)
    if failure=='before-allocation':
        assert result['usage'] is None and result['resource_receipts']==[] and not host.gateway._live
    else:
        assert result['usage']['wall_s'] is not None
        assert len(result['resource_receipts'])==1
        assert result['resource_receipts'][0]['role']=='infer'
        assert all(live.rec.state.terminal for live in host.gateway._live.values())
    persisted=json.loads((action.jobs.root/'failed/state.json').read_text())
    assert persisted['usage']==result['usage'] and persisted['resource_receipts']==result['resource_receipts']
    events=[json.loads(line) for line in host.trajectory_journal().path.read_text().splitlines()]
    finished=next(event for event in events if event.get('event')=='inference_finished')
    # Monitor omits unknown/null fields; omission must never become zero.
    assert finished.get('usage',{}).get('wall_s')==(result['usage'] or {}).get('wall_s')
    if failure!='before-allocation':
        released=next(event for event in events if event.get('event')=='inference_resource_released')
        assert released['lease_id']==result['resource_receipts'][0]['lease']
        assert released['usage']['wall_s']==result['usage']['wall_s']


def test_compute_refusal_tells_the_agent_why_its_inference_failed(inference_entry,batch):
    host,action,cli,write=inference_entry
    budget=host.gateway.budget
    budget._leases=budget.spec.lease_count
    write();cli('submit','--path','request.json','--request-id','no-budget')
    result=cli('wait','no-budget')['result']
    assert result['state']=='failed'
    assert result['failure_detail']=={'compute_refused':'budget','reason':'budget exhausted','retryable':False}

@pytest.mark.parametrize('feedback',['code','stderr_tail'])
def test_command_failure_text_is_kept_on_host_and_shown_only_when_configured(inference_entry,batch,feedback):
    host,action,cli,write=inference_entry
    _,_,_,_,package=batch
    action.failure_feedback=feedback
    (package/'vllm/__init__.py').write_text('raise RuntimeError("engine could not load the checkpoint")')
    write();cli('submit','--path','request.json','--request-id','broken')
    result=cli('wait','broken')['result']
    assert result['state']=='failed'
    private=json.loads((action.jobs.root/'broken/private_failure.json').read_text())
    assert 'engine could not load the checkpoint' in private['stderr_tail'] and private['exit_code']!=0
    if feedback=='stderr_tail':
        assert 'engine could not load the checkpoint' in result['failure_detail']['stderr_tail']
    else:
        assert 'failure_detail' not in result
    with pytest.raises(ValueError,match='failure_feedback'):
        InferenceAction(adapter=action.adapter,service=action.service,artifacts=host.artifacts,catalog=action.catalog,
            workroot=host.workspace,run_dir=host.run_dir/'control/other',journal=host.trajectory_journal(),
            startup_authority={},failure_feedback='full')
