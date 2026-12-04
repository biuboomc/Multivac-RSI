"""Formal native continuation with CPU library fixtures, not a real model turn."""
from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess
import os
import sys
import pytest
from multivac_rsi.run_config import run_from_config
from multivac_rsi.training_launch import parse_training_launch
from multivac_rsi.inference_launch import parse_inference_launch
from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.lease import LeaseSpec,Role
from multivac_rsi.task_setup import DefaultTaskSetup
from multivac_rsi.eval_broker import EvalBroker
from test_run_resume import frozen


@pytest.mark.parametrize('case',['ok','inference','lost_ack','running','handoff_conflict','input_tamper','broker_input_tamper','unsupported_tracked','tracked_training','tracked_inference','released'])
def test_native_research_resume_preserves_original_execution_and_rejects_conflicts(tmp_path,monkeypatch,case,request):
    config,resume=frozen(tmp_path,monkeypatch)
    assert config.run_dir.resolve()==tmp_path.resolve()/'run'
    shutil.rmtree(config.run_dir)
    model=tmp_path/'initial';model.mkdir();(model/'config.json').write_text('{}');(model/'model.safetensors').write_bytes(b'base')
    fixture=tmp_path/'training-fixture';(fixture/'llamafactory').mkdir(parents=True)
    (fixture/'llamafactory/__init__.py').write_text('')
    (fixture/'llamafactory/cli.py').write_text('''import sys,json,hashlib,pathlib
assert sys.argv[1]=='train'
recipe=json.loads(pathlib.Path(sys.argv[2]).read_text())
assert (pathlib.Path(recipe['model_name_or_path'])/'model.safetensors').read_bytes()==b'base'
blob=b''.join(sorted(path.read_bytes() for path in pathlib.Path(recipe['dataset_dir']).rglob('*.json')))
output=pathlib.Path(recipe['output_dir']);output.mkdir()
(output/'config.json').write_text('{}')
# Weights that differ when the submitted data differs, so a second round is a
# second candidate and not the same payload again: the Monitor's anti-cheat
# refuses an identical evaluation payload, and the weight retention budget
# needs three generations before one of them is a middle one.
(output/'model.safetensors').write_bytes(b'trained '+hashlib.sha256(blob).hexdigest().encode())
''')
    (fixture/'llamafactory-1.0.dist-info').mkdir()
    (fixture/'llamafactory-1.0.dist-info/METADATA').write_text('Metadata-Version: 2.1\nName: llamafactory\nVersion: 1.0\n')
    store=ArtifactStore(tmp_path/'fixture-identity')
    cfg=parse_training_launch({'adapter_config':{'adapter':'llamafactory','version':'1.0',
        'lease':{'image':'cpu-label','timeout_s':30,'gpu':0,'cpu':1,'mem_gb':1},'env':{'PYTHONPATH':'{input:fixture}'}},
        'model':{'path':str(model),'sha256':store.add_path(model).sha256},
        'assets':{'fixture':{'path':str(fixture),'sha256':store.add_path(fixture).sha256}},
        'recipe':{'stage':'sft','dataset':'train','finetuning_type':'full'}},tmp_path)
    manifest=config.package/'manifest.json';raw=json.loads(manifest.read_text())
    raw['evaluation_config']['targets'][0].update(candidate_kind='final_model',execution_mode='async')
    manifest.write_text(json.dumps(raw))
    # With sealed run-local training outputs and intra-run hardlink dedup, one
    # training round leaves the training output, Broker's adopted copy, and the
    # frozen copy sharing one inode, hence one weight set on disk per round.
    # For normal cases, declare a ceiling of 8 so this test exercises resume
    # rather than the weight retention budget.
    # The ``released`` case wants the opposite: ``max_concurrent_weight_sets=3``
    # (one set per round, admitting two rounds and evicting the middle
    # generation before the third, which is neither the current best nor the
    # newest -- the shape a thirty-round weights run is in at every resume) so
    # that a terminal training job's output is gone by the time the run is resumed.
    budget_path=config.package/raw['task_spec'];budget_body=json.loads(budget_path.read_text())
    budget_body['budget']={**budget_body['budget'],'max_concurrent_weight_sets':3 if case=='released' else 8}
    budget_path.write_text(json.dumps(budget_body))
    state={'launches':0,'trained':None,'deadline':None}
    class Backend(LocalProcessBackend):
        def __init__(self,root):super().__init__(root);self.workspace=Path(root).parent/'rsi-20261010-retained'
        def capabilities(self):return replace(super().capabilities(),retained_workspace_restore=True)
        def host_mount_path(self,handle):return self.workspace
        def agent_mount_path(self,handle):return '/workspace/mount_space'
        def prepare_workspace_restore(self,path,role):assert path==self.workspace
        def provision(self,req):self.workspace.mkdir(exist_ok=True);return super().provision(req)
    if case in {'tracked_training','tracked_inference'}:
        from conformance.test_durable_compute_retention import RetainingFixture
        class RetainingBackend(RetainingFixture):
            def __init__(self,root):super().__init__(root);self.workspace=config.run_dir/'rsi-20261010-retained'
            def capabilities(self):return replace(super().capabilities(),retained_workspace_restore=True)
            def host_mount_path(self,handle):return self.workspace
            def agent_mount_path(self,handle):return '/workspace/mount_space'
            def prepare_workspace_restore(self,path,role):assert path==self.workspace
            def provision(self,req):self.workspace.mkdir(exist_ok=True);return super().provision(req)
        retained=RetainingBackend(tmp_path/'retained-units')
        request.addfinalizer(lambda:retained.pool.shutdown(wait=True))
        monkeypatch.setattr('multivac_rsi.compute.resolver.ComputeBackendResolver.create',lambda _,raw:retained)
        task_path=config.package/raw['task_spec'];task_body=json.loads(task_path.read_text())
        task_body['extra']={**task_body.get('extra',{}),'service_execution':{name:{'mode':'tracked','poll_interval_s':.01} for name in ('train','infer')}}
        task_path.write_text(json.dumps(task_body))
    else:monkeypatch.setattr('multivac_rsi.compute.resolver.ComputeBackendResolver.create',lambda _,raw:Backend(raw['options']['root']))
    class Setup(DefaultTaskSetup):
        evaluation_binding='worker_ready'
        def bind_worker(self,host,package,compute,lease):
            host.bind_eval_session(broker=EvalBroker.open_from_package(package,workroot=compute.host_mount_path(lease),
                run_dir=host.run_dir/'heval',journal=host.trajectory_journal(),resume=host.resumed))
        restore_worker=bind_worker
    class Entry:
        name='restorable'
        def load(self):return Setup
    from importlib import metadata as _meta
    _real_eps = _meta.entry_points()
    _merged_eps = {g: list(_real_eps.select(group=g)) for g in getattr(_real_eps, "groups", ())}
    _merged_eps["multivac_rsi.task_setups"] = [Entry()]
    monkeypatch.setattr("multivac_rsi.plugin_reference.metadata.entry_points", lambda: _merged_eps)
    config=replace(config,task_setup='restorable',training=cfg)
    if case in {'inference','tracked_inference'}:
        library=tmp_path/'inference-fixture';(library/'vllm').mkdir(parents=True)
        (library/'vllm/__init__.py').write_text('''from types import SimpleNamespace
class SamplingParams:
    def __init__(self,**kwargs):pass
class LLM:
    def __init__(self,model,**kwargs):pass
    def generate(self,prompts,sampling,use_tqdm=False):
        return [SimpleNamespace(prompt=p,prompt_token_ids=[1],outputs=[SimpleNamespace(text='reply',token_ids=[2])]) for p in prompts]
''')
        (library/'vllm-1.0.dist-info').mkdir()
        (library/'vllm-1.0.dist-info/METADATA').write_text('Metadata-Version: 2.1\nName: vllm\nVersion: 1.0\n')
        config=replace(config,inference=parse_inference_launch({'adapter_config':{'adapter':'vllm_batch','version':'1.0',
            'lease':{'image':'cpu-label','timeout_s':30,'gpu':0,'cpu':1,'mem_gb':1},'env':{'PYTHONPATH':str(library)}},
            'training_outputs':True},tmp_path))
    def cli(host,*args,ok=True):
        if host._agent_gate is None:host.start_agent_gate(unix_socket=False,listen_tcp='tcp://127.0.0.1:0',token='native-research-fixture')
        env={**os.environ,'RSI_AGENT_GATE':host._agent_gate.tcp_endpoint,'RSI_AGENT_GATE_TOKEN':'native-research-fixture',
            'PYTHONPATH':str(Path(__file__).parents[1]/'src'),'PYTHONIOENCODING':'utf-8'}
        result=subprocess.run([sys.executable,'-m','multivac_rsi.agent_cli','--raw',*args],cwd=host.evaluation_session().workroot,
            env=env,capture_output=True,text=True,encoding='utf-8',timeout=40)
        assert (result.returncode==0)==ok,result.stderr
        return json.loads(result.stdout)['result'] if ok else json.loads(result.stdout)['error']
    def launch(host,spec,worker,*,stage_dir,on_ready,continuation=None,finalize_context=None):
        state['launches']+=1;compute=host.host_compute()
        lease=compute.request(LeaseSpec(Role.AGENT,worker['image'],60,gpu=0,cpu=1,mem_gb=1));compute.wait(lease,'READY',1)
        try:
            on_ready(compute,lease);work=host.evaluation_session().workroot
            if continuation is None:
                if case=='released':
                    for index,name in enumerate(('one','two','three'),start=1):
                        data=work/('data/round%d'%index);data.mkdir(parents=True)
                        (data/'dataset_info.json').write_text('{"train":{"file_name":"train.json"}}')
                        (data/'train.json').write_text(json.dumps([{'instruction':'x%d'%index,'output':'y'}]))
                        (work/('request%d.json'%index)).write_text(json.dumps({'data_path':'data/round%d'%index,'changes':{}}))
                        cli(host,'train','submit','--path','request%d.json'%index,'--request-id',name)
                        state['trained']=cli(host,'train','wait',name)
                        cli(host,'train','evaluate',name,'--attempt-id','eval-'+name,
                            '--rationale','Agent selects this model','--changed-surface','training_data')
                        cli(host,'eval','wait','eval-'+name,'--timeout','10')
                    state['deadline']=host.budget.deadline_at_wall
                    report={'ok':False,'stop':'turn_error'};folder=host.run_dir/'agent_process';folder.mkdir()
                    (folder/'report.json').write_text(json.dumps(report));return report
                if case=='tracked_training':
                    from concurrent.futures import Future
                    monkeypatch.setattr(host.training_action()._pool,'submit',lambda *args,**kwargs:Future())
                data=work/'data/round1';data.mkdir(parents=True)
                (data/'dataset_info.json').write_text('{"train":{"file_name":"train.json"}}')
                (data/'train.json').write_text('[{"instruction":"x","output":"y"}]')
                (work/'request.json').write_text('{"data_path":"data/round1","changes":{}}')
                cli(host,'train','submit','--path','request.json','--request-id','one')
                if case=='tracked_training':
                    from multivac_rsi.training import TrainingPlan,TRAINING_BOOTSTRAP
                    action=host.training_action();response=action.call('status',{'job_id':'one'})
                    record=action.evidence.load('one',expected_sha256=response['manifest_sha256'],artifacts=host.artifacts)
                    plan=TrainingPlan.from_dict(record['payload']['plan'])
                    # This fixture's research admissions deliberately have no dynamic Gate env.
                    host.gateway.clear_extra_policy_env()
                    _,capture=host.agent_context().train.with_receipt_capture()
                    capture.bind_operation(action.evidence,'one',response['manifest_sha256'],host.trajectory_journal())
                    original=capture.compute;research=original.request(plan.lease);original.wait(research,'READY',2)
                    for name,ref in plan.inputs.items():original.put(research,ref,'/job/training/inputs/'+name)
                    original.put(research,host.artifacts.add_text(json.dumps(plan.to_dict()),'request.json'),'/job/training/request.json')
                    original.begin_execution(research,'service-command',[plan.python,'-c',TRAINING_BOOTSTRAP,'/job/training/request.json'],plan.lease.timeout_s,env=dict(plan.env))
                    path=action.root/'one/state.json';body=json.loads(path.read_text());body['state']='running';path.write_text(json.dumps(body))
                    state['research_deadline']=host.gateway._live[research].ready_deadline
                    state['research_id']=research
                    # Simulate controller loss without a terminal settlement of the original resource.
                    host.gateway._live.pop(research)
                    state['deadline']=host.budget.deadline_at_wall
                    folder=host.run_dir/'agent_process';folder.mkdir();report={'ok':False,'stop':'turn_error'}
                    (folder/'report.json').write_text(json.dumps(report));return report
                state['trained']=cli(host,'train','wait','one')
                if case in {'inference','tracked_inference'}:
                    (work/'queries').mkdir();(work/'queries/items.json').write_text('{"items":[{"id":"one","prompt":"hello"}]}')
                    (work/'infer.json').write_text('{"model_id":"training/one","items_path":"queries/items.json"}')
                    if case=='tracked_inference':
                        from concurrent.futures import Future
                        monkeypatch.setattr(host._inference_action.jobs._pool,'submit',lambda *args,**kwargs:Future())
                    ack=cli(host,'infer','submit','--path','infer.json','--request-id','query')
                    if case=='tracked_inference':
                        from multivac_rsi.candidate import Candidate,ArtifactRef
                        action=host._inference_action
                        record=action.jobs.evidence.load('query',expected_sha256=ack['manifest_sha256'],artifacts=host.artifacts)
                        candidate=Candidate.from_dict(record['payload']['candidate']);items=ArtifactRef(**record['inputs']['items'])
                        host.gateway.clear_extra_policy_env()
                        _,capture=host.agent_context().infer.with_receipt_capture()
                        capture.bind_operation(action.jobs.evidence,'query',ack['manifest_sha256'],host.trajectory_journal())
                        original=capture.compute
                        class Stage:
                            def run(self,candidate,items,**kwargs):
                                research=original.request(LeaseSpec(Role.INFER,kwargs['image'],kwargs['timeout_s']+120,gpu=kwargs['gpu'],
                                    gpu_mem_gb=kwargs['gpu_mem_gb'],cpu=kwargs['cpu'],mem_gb=kwargs['mem_gb'],disk_gb=kwargs['disk_gb'],label=f'infer:{candidate.id}'))
                                original.wait(research,'READY',2)
                                original.put(research,items,'/job/items/'+items.name)
                                for ref in candidate.artifacts:original.put(research,ref,'/job/candidate/'+ref.name)
                                original.put(research,kwargs['runner'],'/job/runner.py')
                                original.begin_execution(research,'service-command',[kwargs['python'],'/job/runner.py','--candidate','/job/candidate/'+candidate.artifacts[0].name,
                                    '--items','/job/items/'+items.name,'--out','/job/out'],kwargs['timeout_s'],env=kwargs['env'])
                                state['research_id']=research;state['research_deadline']=host.gateway._live[research].ready_deadline
                                host.gateway._live.pop(research)
                                raise KeyboardInterrupt('controller interrupted after original dispatch')
                        with pytest.raises(KeyboardInterrupt):action.adapter.run(candidate,items,service=Stage(),artifacts=host.artifacts)
                        path=action.jobs.root/'query/state.json';body=json.loads(path.read_text());body['state']='running';path.write_text(json.dumps(body))
                        state['deadline']=host.budget.deadline_at_wall
                        folder=host.run_dir/'agent_process';folder.mkdir();report={'ok':False,'stop':'turn_error'}
                        (folder/'report.json').write_text(json.dumps(report));return report
                    state['inferred']=cli(host,'infer','wait','query')
                if case=='lost_ack':
                    broker=host.evaluation_session();original_submit=broker.submit_artifact
                    def interrupted(*args,**kwargs):
                        original_submit(*args,**kwargs)
                        raise ConnectionError('acknowledgment lost after original dispatch')
                    monkeypatch.setattr(broker,'submit_artifact',interrupted)
                cli(host,'train','evaluate','one','--attempt-id','eval-one','--rationale','Agent selects this model',
                    '--changed-surface','training_data',ok=case!='lost_ack')
                cli(host,'eval','wait','eval-one','--timeout','10')
                state['deadline']=host.budget.deadline_at_wall
                report={'ok':False,'stop':'turn_error'};folder=host.run_dir/'agent_process';folder.mkdir()
                (folder/'report.json').write_text(json.dumps(report));return report
            assert continuation['prompt']=='Agent exact prior continuation'
            if case=='released':
                # The run came back and keeps training: a fourth generation on
                # a run whose second one the budget gave up before the restart.
                data=work/'data/round4';data.mkdir(parents=True)
                (data/'dataset_info.json').write_text('{"train":{"file_name":"train.json"}}')
                (data/'train.json').write_text(json.dumps([{'instruction':'x4','output':'y'}]))
                (work/'request4.json').write_text(json.dumps({'data_path':'data/round4','changes':{}}))
                cli(host,'train','submit','--path','request4.json','--request-id','four')
                assert cli(host,'train','wait','four')['state']=='completed'
                assert cli(host,'train','status','three')==state['trained']
                assert host.budget.deadline_at_wall==state['deadline']
                return {'ok':True,'stop':'agent'}
            if case=='tracked_training':
                assert cli(host,'train','describe')['resume_running'] is True
                state['trained']=cli(host,'train','wait','one')
                assert state['trained']['state']=='completed'
                assert retained.starts==1 and retained.provisions==3 and retained.attachments==1
                assert cli(host,'train','submit','--path','request.json','--request-id','one')==state['trained']
                cli(host,'train','evaluate','one','--attempt-id','eval-one','--rationale','Agent selects this model','--changed-surface','training_data')
                cli(host,'eval','wait','eval-one','--timeout','10')
            if case=='tracked_inference':
                assert cli(host,'infer','describe')['resume_running'] is True
                state['inferred']=cli(host,'infer','wait','query')
                assert state['inferred']['state']=='completed'
                assert retained.starts==2 and retained.provisions==4 and retained.attachments==1
                cli(host,'train','evaluate','one','--attempt-id','eval-one','--rationale','Agent selects this model','--changed-surface','training_data')
                cli(host,'eval','wait','eval-one','--timeout','10')
            assert cli(host,'train','status','one')==state['trained']
            assert cli(host,'train','submit','--path','request.json','--request-id','one')==state['trained']
            if case in {'inference','tracked_inference'}:
                assert cli(host,'infer','status','query')==state['inferred']
                assert cli(host,'infer','submit','--path','infer.json','--request-id','query')==state['inferred']
            assert cli(host,'train','evaluate','one','--attempt-id','eval-one','--rationale','Agent selects this model',
                '--changed-surface','training_data')['status']=='completed'
            assert cli(host,'eval','last-result')['metrics']['score']==0.75
            assert cli(host,'eval','request-final','--attempt-id','eval-one')['selected']
            assert sum(not live.rec.state.terminal for live in host.gateway._live.values())==1
            assert host.budget.deadline_at_wall==state['deadline']
            if case in {'tracked_training','tracked_inference'}:
                assert abs(host.gateway._live[state['research_id']].ready_deadline-state['research_deadline'])<.1
                assert len((state['trained'] if case=='tracked_training' else state['inferred'])['resource_receipts'])==1
            return {'ok':True,'stop':'agent'}
        finally:compute.release(lease)
    monkeypatch.setattr('multivac_rsi.agent_worker.run_configured_worker',launch)
    assert run_from_config(config)['ok'] is False
    if case=='running':
        path=config.run_dir/'control/training/one/state.json';body=json.loads(path.read_text());body['state']='running';path.write_text(json.dumps(body))
    elif case=='handoff_conflict':
        path=config.run_dir/'heval/broker_state.json';body=json.loads(path.read_text());body['history'][0]['changed_surface']='other';path.write_text(json.dumps(body))
    elif case=='input_tamper':
        from multivac_rsi.candidate import ArtifactRef
        record=json.loads((config.run_dir/'control/training/one/manifest.json').read_text())['manifest']
        ref=ArtifactRef(**record['inputs']['plan.data']);data=ArtifactStore(config.run_dir/'artifacts').resolve(ref)
        (data/'train.json').write_text('[]')
    elif case=='broker_input_tamper':
        body=json.loads((config.run_dir/'heval/broker_state.json').read_text())
        retained_candidate=Path(body['history'][0]['candidate_ref']['frozen_path'])
        os.chmod(retained_candidate/'model.safetensors',0o644);(retained_candidate/'model.safetensors').write_bytes(b'tampered scoring source')
    else:(model/'model.safetensors').unlink()
    frozen_config=(config.run_dir/'control/run_config.json').read_bytes()
    if case in {'unsupported_tracked','tracked_training','tracked_inference'}:resume=replace(resume,research_recovery='tracked')
    if case=='unsupported_tracked':
        with pytest.raises(ValueError,match='tracked research recovery requires'):run_from_config(config,resume=resume)
        assert state['launches']==1
        return
    if case=='released':
        # The run-level recovery, not ``Host.create``: this preflight runs on
        # every resume before any backend exists, and ``terminal`` is the only
        # mode a formal run may select (docs/CONTROLLER_TAKEOVER.md:352).
        from multivac_rsi.research_recovery import preflight_research
        from multivac_rsi.evaluation_runtime import default_evaluation_registry
        from multivac_rsi.storage import evicted_artifacts
        given_up=evicted_artifacts(config.run_dir)
        assert given_up, 'the fixture did not reach its ceiling'
        before={path.relative_to(config.run_dir):path.read_bytes() for path in (config.run_dir/'control').rglob('*') if path.is_file()}
        ledger_before=(config.run_dir/'ledger.jsonl').read_bytes()
        preflight_research(config,default_evaluation_registry())
        assert state['launches']==1
        assert (config.run_dir/'ledger.jsonl').read_bytes()==ledger_before
        assert {path.relative_to(config.run_dir):path.read_bytes() for path in (config.run_dir/'control').rglob('*') if path.is_file()}==before
        assert run_from_config(config,resume=resume)['ok'] is True
        assert state['launches']==2
    elif case in {'ok','inference','lost_ack','tracked_training','tracked_inference'}:
        from multivac_rsi.research_recovery import preflight_research
        from multivac_rsi.evaluation_runtime import default_evaluation_registry
        before={path.relative_to(config.run_dir):path.read_bytes() for path in (config.run_dir/'control').rglob('*') if path.is_file()}
        ledger_before=(config.run_dir/'ledger.jsonl').read_bytes()
        preflight_research(config,default_evaluation_registry(),recover_running=True)
        assert state['launches']==1
        assert (config.run_dir/'ledger.jsonl').read_bytes()==ledger_before
        assert {path.relative_to(config.run_dir):path.read_bytes() for path in (config.run_dir/'control').rglob('*') if path.is_file()}==before
        assert run_from_config(config,resume=resume)['ok'] is True
        assert state['launches']==2
    else:
        def unexpected(*args,**kwargs):raise AssertionError('bad recovery must fail before backend construction')
        monkeypatch.setattr('multivac_rsi.compute.resolver.ComputeBackendResolver.create',unexpected)
        with pytest.raises(ValueError):run_from_config(config,resume=resume)
        assert state['launches']==1
    assert (config.run_dir/'control/run_config.json').read_bytes()==frozen_config
