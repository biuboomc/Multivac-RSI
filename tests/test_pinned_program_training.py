"""A Host-pinned training program runs on Agent data; its source cannot be swapped."""
from dataclasses import replace
import hashlib,sys
import pytest
from conftest import make_task
from multivac_rsi.host import Host
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.training import TrainingPlan
from multivac_rsi.training_runtime import training_adapter_from_config


PROGRAM='''import argparse,json,pathlib
p=argparse.ArgumentParser()
for name in ('--model','--data','--recipe','--output'):p.add_argument(name)
a=p.parse_args()
assert (pathlib.Path(a.model)/'model.safetensors').read_bytes()==b'initial'
rows=pathlib.Path(a.data,'train.jsonl').read_text().splitlines()
steps=json.loads(pathlib.Path(a.recipe).read_text())['max_steps']
out=pathlib.Path(a.output);out.mkdir(parents=True)
(out/'config.json').write_text('{}');(out/'model.safetensors').write_text(f'{len(rows)}:{steps}')
'''


@pytest.fixture
def pinned_task(tmp_path):
    task=make_task(strict=False,train_gpu=0,extra={'service_only_roles':['train']})
    host=Host.create(task,LocalProcessBackend(tmp_path/'units'),tmp_path/'run')
    base=tmp_path/'model';base.mkdir();(base/'config.json').write_text('{}');(base/'model.safetensors').write_bytes(b'initial')
    program=tmp_path/'trusted'/'train.py';program.parent.mkdir();program.write_text(PROGRAM)
    data=host.workspace/'data';data.mkdir();(data/'train.jsonl').write_text('{"messages":[]}\n{"messages":[]}\n')
    cfg={'adapter':'pinned_program','algorithm':'lora_sft','program':str(program),
        'program_sha256':hashlib.sha256(PROGRAM.encode()).hexdigest(),'python':sys.executable,
        'lease':{'image':'cpu-label','gpu':0,'cpu':1,'mem_gb':1,'timeout_s':30},
        'data_required_files':['train.jsonl'],'required_output_files':['config.json'],'nonempty_output_globs':['*.safetensors']}
    try:yield host,host.artifacts.add_path(base),data,program,cfg
    finally:host.close()


def test_pinned_program_trains_on_agent_data(pinned_task):
    host,model,data,_,cfg=pinned_task
    adapter=training_adapter_from_config(cfg)
    plan=adapter.prepare(model=model,data=host.artifacts.add_path(data),recipe={'max_steps':3},artifacts=host.artifacts)
    assert TrainingPlan.from_dict(plan.to_dict())==plan and plan.metadata['program_sha256']==cfg['program_sha256']
    result=adapter.train(plan,service=host.agent_context().train,artifacts=host.artifacts)
    assert result.ok and (host.artifacts.resolve(result.candidate.artifacts[0])/'model.safetensors').read_text()=='2:3'


def test_program_drift_and_swapped_program_are_refused(pinned_task):
    host,model,data,program,cfg=pinned_task
    adapter=training_adapter_from_config(cfg)
    plan=adapter.prepare(model=model,data=host.artifacts.add_path(data),recipe={'max_steps':1},artifacts=host.artifacts)
    swapped=host.artifacts.add_text(PROGRAM+'\n# agent edit\n','train.py')
    forged=replace(plan,inputs={**plan.inputs,'program':swapped})
    with pytest.raises(ValueError,match='sha256'):
        adapter.validate_plan(forged,artifacts=host.artifacts)
    program.write_text(PROGRAM+'\n')
    with pytest.raises(ValueError,match='sha256'):
        training_adapter_from_config(cfg)


def test_data_contract_and_configuration_are_checked(pinned_task):
    host,model,data,_,cfg=pinned_task
    (data/'train.jsonl').unlink();(data/'other.jsonl').write_text('{}\n')
    adapter=training_adapter_from_config(cfg)
    with pytest.raises(Exception,match='train.jsonl'):
        adapter.prepare(model=model,data=host.artifacts.add_path(data),recipe={},artifacts=host.artifacts)
    for bad in ({'unexpected':1},{'arguments':['--model','{model}','--output','{output}']},
                {'arguments':['{input:program}','{model}','{data}','{output}']},{'program':'relative.py'}):
        with pytest.raises(ValueError):
            training_adapter_from_config({**cfg,**bad})
    with pytest.raises(ValueError,match='role'):
        training_adapter_from_config({**cfg,'lease':{**cfg['lease'],'role':'infer'}})


COMPAT_PROGRAM=PROGRAM+'''import importlib.util,os
assert os.environ['TRITON_CACHE_MANAGER']=='triton_same_directory:SameDirectoryFileCacheManager'
assert importlib.util.find_spec('triton_same_directory') is not None
'''


def test_same_directory_triton_cache_travels_as_a_frozen_input(pinned_task):
    host,model,data,program,cfg=pinned_task
    program.write_text(COMPAT_PROGRAM)
    cfg={**cfg,'program_sha256':hashlib.sha256(COMPAT_PROGRAM.encode()).hexdigest(),'triton_cache_manager':'same_directory'}
    adapter=training_adapter_from_config(cfg)
    plan=adapter.prepare(model=model,data=host.artifacts.add_path(data),recipe={'max_steps':1},artifacts=host.artifacts)
    assert plan.inputs['triton_compat'].is_dir and plan.env['PYTHONPATH']=='{input:triton_compat}'
    result=adapter.train(plan,service=host.agent_context().train,artifacts=host.artifacts)
    assert result.ok
    with pytest.raises(ValueError,match='inputs differ'):
        adapter.validate_plan(replace(plan,inputs={k:v for k,v in plan.inputs.items() if k!='triton_compat'}),artifacts=host.artifacts)
    with pytest.raises(ValueError):
        training_adapter_from_config({**cfg,'triton_cache_manager':'shared'})
