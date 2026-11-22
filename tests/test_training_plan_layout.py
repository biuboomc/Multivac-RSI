"""Actual CPU execution of native-layout plans; no model performance claim."""
from dataclasses import replace
import pytest
from test_python_method_training import method_task
from multivac_rsi.training_runtime import training_adapter_from_config
from multivac_rsi.training import TrainingPlan


def test_configured_input_and_output_paths_reach_method_and_freeze_identity(method_task):
    host,model,bundle,cfg=method_task
    paths={'model':'/job/native/model','data':'/job/native/method','recipe':'/job/native/recipe.json'}
    adapter=training_adapter_from_config({**cfg,'input_paths':paths,'output_path':'/job/results'})
    plan=adapter.prepare(model=model,data=host.artifacts.add_path(bundle),recipe={'steps':2},artifacts=host.artifacts)
    assert TrainingPlan.from_dict(plan.to_dict())==plan and plan.to_dict()['schema_version']=='multivac_rsi.training_plan.v3'
    paths['model']='/job/replaced'
    assert plan.input_path('model')=='/job/native/model'
    assert plan.output_artifact_path=='/job/results/final_model'
    default=training_adapter_from_config(cfg).prepare(model=model,data=plan.inputs['data'],recipe={'steps':2},artifacts=host.artifacts)
    assert plan.sha256!=default.sha256
    assert plan.command==default.command
    with pytest.raises(ValueError,match='configured execution'):adapter.validate_plan(default,artifacts=host.artifacts)
    result=adapter.train(plan,service=host.agent_context().train,artifacts=host.artifacts)
    assert result.ok and (host.artifacts.resolve(result.candidate.artifacts[0])/'model.safetensors').read_text()=='3'


@pytest.mark.parametrize('empty',[False,True])
def test_file_output_contract_collects_frozen_file_or_refuses_empty_output(method_task,empty):
    host,model,bundle,cfg=method_task
    (bundle/'run.py').write_text('''import argparse,pathlib
p=argparse.ArgumentParser();p.add_argument('--model');p.add_argument('--recipe');p.add_argument('--output');a=p.parse_args()
assert (pathlib.Path(a.model)/'model.safetensors').read_bytes()==b'initial'
pathlib.Path(a.output).write_bytes(PAYLOAD)
'''.replace('PAYLOAD',"b''" if empty else "b'protocol archive'"))
    adapter=training_adapter_from_config({**cfg,'output_path':'/job/export/archive.bin','output_subdir':'',
        'output_type':'file','required_output_files':[],'nonempty_output_globs':[]})
    plan=adapter.prepare(model=model,data=host.artifacts.add_path(bundle),recipe={},artifacts=host.artifacts)
    if empty:
        with pytest.raises(ValueError,match='nonempty file'):adapter.train(plan,service=host.agent_context().train,artifacts=host.artifacts)
    else:
        result=adapter.train(plan,service=host.agent_context().train,artifacts=host.artifacts)
        assert result.ok and not result.candidate.artifacts[0].is_dir
        assert host.artifacts.resolve(result.candidate.artifacts[0]).read_bytes()==b'protocol archive'
    assert all(live.rec.state.terminal for live in host.gateway._live.values())


@pytest.mark.parametrize('change',[{'input_paths':{'model':'/private/model'}},
    {'input_paths':{'model':'/job/../escape'}},{'input_paths':{'unknown':'/job/a'}},
    {'input_paths':{'model':'/job/training/output'}},
    {'input_paths':{'model':'/job/same','data':'/job/same/child'}},
    {'output_path':'/job/training/config/output'}, {'output_type':'unknown'}])
def test_paths_cannot_escape_or_overlap_control_inputs_and_output(method_task,change):
    host,model,bundle,cfg=method_task
    with pytest.raises(ValueError):
        adapter=training_adapter_from_config({**cfg,**change})
        adapter.prepare(model=model,data=host.artifacts.add_path(bundle),recipe={},artifacts=host.artifacts)
    assert not host.gateway._live


def test_prior_schema_is_rejected_without_conversion(method_task):
    host,model,bundle,cfg=method_task
    plan=training_adapter_from_config(cfg).prepare(model=model,data=host.artifacts.add_path(bundle),recipe={},artifacts=host.artifacts)
    document=plan.to_dict();document['schema_version']='multivac_rsi.training_plan.v2'
    with pytest.raises(ValueError,match='schema differs'):TrainingPlan.from_dict(document)


def test_native_input_identity_is_checked_after_method_execution(method_task):
    host,model,bundle,cfg=method_task
    (bundle/'run.py').write_text('''import argparse,pathlib
p=argparse.ArgumentParser();p.add_argument('--model');p.add_argument('--recipe');p.add_argument('--output');a=p.parse_args()
(pathlib.Path(a.model)/'model.safetensors').write_bytes(b'mutated input')
out=pathlib.Path(a.output);out.mkdir();(out/'config.json').write_text('{}');(out/'model.safetensors').write_bytes(b'output')
''')
    adapter=training_adapter_from_config({**cfg,'input_paths':{'model':'/job/native/model'},'output_path':'/job/native-output'})
    plan=adapter.prepare(model=model,data=host.artifacts.add_path(bundle),recipe={},artifacts=host.artifacts)
    result=adapter.train(plan,service=host.agent_context().train,artifacts=host.artifacts)
    assert not result.ok and 'training input identity differs' in result.exec.stderr
    assert result.receipt.lease and all(live.rec.state.terminal for live in host.gateway._live.values())


@pytest.mark.parametrize('setup_fails',[False,True])
def test_trusted_preparation_has_staged_inputs_and_failure_releases(method_task,setup_fails):
    host,model,bundle,cfg=method_task
    adapter=training_adapter_from_config(cfg)
    plan=adapter.prepare(model=model,data=host.artifacts.add_path(bundle),recipe={'steps':1},artifacts=host.artifacts)
    seen=[]
    def prepare(*,plan,lease,compute):
        staged=host.artifacts.resolve(compute.get(lease,plan.input_path('model')))
        assert (staged/'model.safetensors').read_bytes()==b'initial'
        assert not host.gateway._live[lease].rec.state.terminal
        seen.append(plan.sha256)
        if setup_fails:raise RuntimeError('required protected preparation failed')
    original=host.agent_context().train
    service=original.with_plan_preparation(prepare)
    assert original._plan_preparation is None
    if setup_fails:
        with pytest.raises(RuntimeError,match='protected preparation'):
            adapter.train(plan,service=service,artifacts=host.artifacts)
    else:
        assert adapter.train(plan,service=service,artifacts=host.artifacts).ok
    assert seen==[plan.sha256] and all(live.rec.state.terminal for live in host.gateway._live.values())
