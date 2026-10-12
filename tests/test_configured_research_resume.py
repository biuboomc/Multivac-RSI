"""Formal native continuation with CPU library fixtures, not a real model turn."""
from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess
import os
import sys
import pytest
from rsiplat.run_config import run_from_config
from rsiplat.training_launch import parse_training_launch
from rsiplat.inference_launch import parse_inference_launch
from rsiplat.artifacts import ArtifactStore
from rsiplat.compute.backends.local import LocalProcessBackend
from rsiplat.compute.lease import LeaseSpec,Role
from rsiplat.task_setup import DefaultTaskSetup
from rsiplat.eval_broker import EvalBroker
from test_run_resume import frozen


@pytest.mark.parametrize('case',['ok','inference','lost_ack','running','handoff_conflict','input_tamper','broker_input_tamper'])
def test_native_research_resume_preserves_original_execution_and_rejects_conflicts(tmp_path,monkeypatch,case):
    config,resume=frozen(tmp_path,monkeypatch)
    assert config.run_dir.resolve()==tmp_path.resolve()/'run'
    shutil.rmtree(config.run_dir)
    model=tmp_path/'initial';model.mkdir();(model/'config.json').write_text('{}');(model/'model.safetensors').write_bytes(b'base')
    fixture=tmp_path/'training-fixture';(fixture/'llamafactory').mkdir(parents=True)
    (fixture/'llamafactory/__init__.py').write_text('')
    (fixture/'llamafactory/cli.py').write_text('''import sys,json,pathlib
assert sys.argv[1]=='train'
recipe=json.loads(pathlib.Path(sys.argv[2]).read_text())
assert (pathlib.Path(recipe['model_name_or_path'])/'model.safetensors').read_bytes()==b'base'
output=pathlib.Path(recipe['output_dir']);output.mkdir()
(output/'config.json').write_text('{}');(output/'model.safetensors').write_bytes(b'trained')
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
    state={'launches':0,'trained':None,'deadline':None}
    class Backend(LocalProcessBackend):
        def __init__(self,root):super().__init__(root);self.workspace=Path(root).parent/'rsi-20261010-retained'
        def capabilities(self):return replace(super().capabilities(),retained_workspace_restore=True)
        def host_mount_path(self,handle):return self.workspace
        def agent_mount_path(self,handle):return '/workspace/mount_space'
        def prepare_workspace_restore(self,path,role):assert path==self.workspace
        def provision(self,req):self.workspace.mkdir(exist_ok=True);return super().provision(req)
    monkeypatch.setattr('rsiplat.compute.resolver.ComputeBackendResolver.create',lambda _,raw:Backend(raw['options']['root']))
    class Setup(DefaultTaskSetup):
        evaluation_binding='worker_ready'
        def bind_worker(self,host,package,compute,lease):
            host.bind_eval_session(broker=EvalBroker.open_from_package(package,workroot=compute.host_mount_path(lease),
                run_dir=host.run_dir/'heval',journal=host.trajectory_journal(),resume=host.resumed))
        restore_worker=bind_worker
    class Entry:
        name='restorable'
        def load(self):return Setup
    monkeypatch.setattr('rsiplat.run_config.metadata.entry_points',lambda:{'rsiplat.task_setups':[Entry()]})
    config=replace(config,task_setup='restorable',training=cfg)
    if case=='inference':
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
        result=subprocess.run([sys.executable,'-m','rsiplat.agent_cli','--raw',*args],cwd=host.evaluation_session().workroot,
            env=env,capture_output=True,text=True,encoding='utf-8',timeout=40)
        assert (result.returncode==0)==ok,result.stderr
        return json.loads(result.stdout)['result'] if ok else json.loads(result.stdout)['error']
    def launch(host,spec,worker,*,stage_dir,on_ready,continuation=None):
        state['launches']+=1;compute=host.host_compute()
        lease=compute.request(LeaseSpec(Role.AGENT,worker['image'],60,gpu=0,cpu=1,mem_gb=1));compute.wait(lease,'READY',1)
        try:
            on_ready(compute,lease);work=host.evaluation_session().workroot
            if continuation is None:
                data=work/'data/round1';data.mkdir(parents=True)
                (data/'dataset_info.json').write_text('{"train":{"file_name":"train.json"}}')
                (data/'train.json').write_text('[{"instruction":"x","output":"y"}]')
                (work/'request.json').write_text('{"data_path":"data/round1","changes":{}}')
                cli(host,'train','submit','--path','request.json','--request-id','one')
                state['trained']=cli(host,'train','wait','one')
                if case=='inference':
                    (work/'queries').mkdir();(work/'queries/items.json').write_text('{"items":[{"id":"one","prompt":"hello"}]}')
                    (work/'infer.json').write_text('{"model_id":"training/one","items_path":"queries/items.json"}')
                    cli(host,'infer','submit','--path','infer.json','--request-id','query')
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
            assert cli(host,'train','status','one')==state['trained']
            assert cli(host,'train','submit','--path','request.json','--request-id','one')==state['trained']
            if case=='inference':
                assert cli(host,'infer','status','query')==state['inferred']
                assert cli(host,'infer','submit','--path','infer.json','--request-id','query')==state['inferred']
            assert cli(host,'train','evaluate','one','--attempt-id','eval-one','--rationale','Agent selects this model',
                '--changed-surface','training_data')['status']=='completed'
            assert cli(host,'eval','last-result')['metrics']['score']==0.75
            assert cli(host,'eval','request-final','--attempt-id','eval-one')['selected']
            assert len(host.gateway._live)==1 and host.budget.deadline_at_wall==state['deadline']
            return {'ok':True,'stop':'agent'}
        finally:compute.release(lease)
    monkeypatch.setattr('rsiplat.agent_worker.run_configured_worker',launch)
    assert run_from_config(config)['ok'] is False
    if case=='running':
        path=config.run_dir/'control/training/one/state.json';body=json.loads(path.read_text());body['state']='running';path.write_text(json.dumps(body))
    elif case=='handoff_conflict':
        path=config.run_dir/'heval/broker_state.json';body=json.loads(path.read_text());body['history'][0]['changed_surface']='other';path.write_text(json.dumps(body))
    elif case=='input_tamper':
        from rsiplat.candidate import ArtifactRef
        record=json.loads((config.run_dir/'control/training/one/manifest.json').read_text())['manifest']
        ref=ArtifactRef(**record['inputs']['plan.data']);data=ArtifactStore(config.run_dir/'artifacts').resolve(ref)
        (data/'train.json').write_text('[]')
    elif case=='broker_input_tamper':
        body=json.loads((config.run_dir/'heval/broker_state.json').read_text())
        retained_candidate=Path(body['history'][0]['candidate_ref']['frozen_path'])
        (retained_candidate/'model.safetensors').write_bytes(b'tampered scoring source')
    else:(model/'model.safetensors').unlink()
    frozen_config=(config.run_dir/'control/run_config.json').read_bytes()
    if case in {'ok','inference','lost_ack'}:
        from rsiplat.research_recovery import preflight_research
        from rsiplat.evaluation_runtime import default_evaluation_registry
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
        monkeypatch.setattr('rsiplat.compute.resolver.ComputeBackendResolver.create',unexpected)
        with pytest.raises(ValueError):run_from_config(config,resume=resume)
        assert state['launches']==1
    assert (config.run_dir/'control/run_config.json').read_bytes()==frozen_config
