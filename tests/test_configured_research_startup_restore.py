"""Configured service factories reopen retained sources after original files vanish."""
import json
import shutil
import sys
import pytest
from multivac_rsi.host import Host
from multivac_rsi.eval_broker import EvalBroker
from multivac_rsi.adapters import AdapterRegistry
from multivac_rsi.training_launch import parse_training_launch,bind_configured_training
from multivac_rsi.inference_launch import parse_inference_launch,bind_configured_inference
from test_configured_training import prepared
from test_vllm_batch_adapter import batch
from test_eval_broker_adapter import _external_package
from test_terminal_operation_recovery import cli_for


@pytest.mark.parametrize('kind',['training','inference'])
def test_configured_cold_restore_uses_retained_startup_and_original_job(prepared,batch,tmp_path,kind):
    old,_,refs,_=prepared
    _,_,items,inference_config,_=batch
    target={'adapter':'command','candidate_kind':'code','suite':'startup-protocol','modality':'llm','feedback':'aggregate',
        'backend_api_version':'multivac_rsi.evaluation_backend.v1','execution_mode':'async',
        'metrics':[{'id':'score','direction':'maximize'}],
        'evaluator_runtime':{'fingerprint':'fixed','command':[sys.executable,'-c','print(0)']}}
    package=_external_package(target)
    old.bind_eval_session(broker=EvalBroker.open_from_package(package,workroot=old.workspace,run_dir=old.run_dir/'heval'))
    source=old.artifacts.resolve(refs['model'])
    if kind=='training':
        cfg=parse_training_launch({'adapter_config':{'adapter':'llamafactory','version':'1.0',
            'lease':{'image':'cpu-label','timeout_s':30,'gpu':0,'cpu':1,'mem_gb':1},'env':{'PYTHONPATH':'{input:fixture}'}},
            'model':{'path':str(source),'sha256':refs['model'].sha256},
            'assets':{'fixture':{'path':str(old.artifacts.resolve(refs['fixture'])),'sha256':refs['fixture'].sha256}},
            'recipe':{'stage':'sft','dataset':'train','finetuning_type':'full'}},tmp_path)
        bind=bind_configured_training;action=bind(old,cfg,AdapterRegistry())
        shutil.copytree(old.artifacts.resolve(refs['data']),old.workspace/'data/round1')
        request={'data_path':'data/round1','changes':{}};namespace='train'
    else:
        cfg=parse_inference_launch({'adapter_config':inference_config,
            'models':{'initial':{'path':str(source),'sha256':refs['model'].sha256}}},tmp_path)
        bind=bind_configured_inference;action=bind(old,cfg,AdapterRegistry())
        (old.workspace/'queries').mkdir();(old.workspace/'queries/items.json').write_text(old.artifacts.read_text(items))
        request={'model_id':'initial','items_path':'queries/items.json'};namespace='infer'
        candidate_id=action.catalog.resolve('initial').id
    (old.workspace/'request.json').write_text(json.dumps(request))
    cli=cli_for(old,namespace);cli('submit','--path','request.json','--request-id','one')
    result=cli('wait','one');assert result['state']=='completed'
    old.close()
    # Only the explicitly created pytest fixture source is removed.
    (source/'model.safetensors').unlink()
    resumed=Host.create(old.task,old.backend,old.run_dir,resume=True)
    try:
        resumed.bind_eval_session(broker=EvalBroker.open_from_package(package,workroot=resumed.workspace,
            run_dir=resumed.run_dir/'heval',resume=True))
        restored=bind(resumed,cfg,AdapterRegistry());native=cli_for(resumed,namespace)
        assert native('status','one')==result
        assert native('submit','--path','request.json','--request-id','one')==result
        assert not resumed.gateway._live
        if kind=='inference':assert restored.catalog.resolve('initial').id==candidate_id
        else:assert restored.model.id==action.model.id
    finally:resumed.close()
