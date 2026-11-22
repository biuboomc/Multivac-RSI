"""Protocol tests only: these do not import lm_eval or call a model."""
import json
import sys

import pytest

from multivac_rsi_evals_frameworks.lm_eval_harness import LmEvalHarnessAdapter, LmEvalRuntimeError
from multivac_rsi.monitor import payload_digest


def target(**options):
    return {'adapter':'lm_eval_harness','suite':'demo','split':'test',
            'evaluator_runtime':{'fingerprint':'lm-eval@sha256:'+'a'*64,**options}}


def argv(adapter, configured, tmp_path, candidate='/models/model'):
    return adapter._argv(candidate=candidate,target_path=tmp_path/'target.json',
                         results_path=tmp_path/'results.json',run_dir=tmp_path,target=configured)


def test_json_model_binding_preserves_complex_paths_and_arguments(tmp_path):
    configured=target(model='vllm',model_args={'dtype':'auto','engine_args':{'value':'a,b'}})
    adapter=LmEvalHarnessAdapter.from_target(configured)
    configured['evaluator_runtime']['model_args']['engine_args']['value']='mutated'
    candidate='/models/a,b/{suite}/"quoted"'
    command=argv(adapter,configured,tmp_path,candidate)
    assert json.loads(command[command.index('--model_args')+1])=={
        'pretrained':candidate,'dtype':'auto','engine_args':{'value':'a,b'}}
    assert command[command.index('--model')+1]=='vllm'


def test_samples_generation_template_and_seeds_are_forwarded(tmp_path):
    configured=target(samples={'demo':[23,7]},gen_kwargs={'until':['a,b','\n'],'temperature':0},
        apply_chat_template='default',fewshot_as_multiturn=True,num_fewshot=1,
        seed='23,None,23,23',batch_size='auto:2',device='cpu',system_instruction='Use {candidate}')
    command=argv(LmEvalHarnessAdapter.from_target(configured),configured,tmp_path)
    assert json.loads(command[command.index('--samples')+1])=={'demo':[23,7]}
    assert json.loads(command[command.index('--gen_kwargs')+1])['until']==['a,b','\n']
    assert command[command.index('--apply_chat_template')+1]=='default'
    assert '--fewshot_as_multiturn' in command
    assert command[command.index('--system_instruction')+1]=='Use {candidate}'


@pytest.mark.parametrize('options',[
    {'limti':2},{'model_args':[]},{'model_args':{'pretrained':'other'}},
    {'model_args':{'temperature':float('nan')}},{'gen_kwargs':['x']},
    {'samples':{'demo':[1,1]}},{'samples':{'demo':[True]}},
    {'samples':{'demo':[-1]}},{'samples':{'demo':[]}},
    {'samples':{'demo':[0]},'limit':2},{'samples':'indices.json'},
    {'limit':0},{'limit':1.5},{'limit':True},{'limit':float('inf')},
    {'num_fewshot':False},{'num_fewshot':-1},{'batch_size':0},{'batch_size':'auto:0'},
    {'seed':True},{'seed':'1,2'},{'seed':'a'},
    {'fewshot_as_multiturn':'false'},{'fewshot_as_multiturn':True},
    {'apply_chat_template':3},{'log_samples':'false'},
    {'include_path':'/tasks'},{'include_path_sha256':'a'*64},{'python':False},
    {'timeout_s':0},{'timeout_s':False},{'env':{'VALUE':1}},
])
def test_invalid_native_configuration_refused_before_execution(options):
    with pytest.raises(LmEvalRuntimeError):LmEvalHarnessAdapter.from_target(target(**options))


def scorer(tmp_path, *, effective=2, mutation=None):
    model=tmp_path/'model';model.mkdir();(model/'weights').write_bytes(b'weights')
    raw={'results':{'demo':{'acc,none':.5}},'configs':{'demo':{'test_split':'test'}},
         'n-samples':{'demo':{'effective':effective}}}
    script='import json,sys,pathlib;'
    if mutation:script+=f'pathlib.Path({str(mutation)!r}).write_text("mutated");'
    script+=f'json.dump({raw!r},open(sys.argv[1],"w"))'
    return model,(sys.executable,'-c',script,'{results}')


def test_explicit_sample_count_checked_and_selection_retained(tmp_path):
    model,command=scorer(tmp_path)
    adapter=LmEvalHarnessAdapter('lm-eval@sha256:'+'a'*64,command,native_cli=True,
                                selected_samples={'demo':[23,7]})
    receipt=adapter.score(model,target(),run_dir=tmp_path/'valid')
    assert receipt.metadata['requested_samples']['demo']==[23,7]
    adapter.selected_samples={'demo':[1]}
    with pytest.raises(LmEvalRuntimeError,match='sample count'):
        adapter.score(model,target(),run_dir=tmp_path/'invalid')
    assert adapter.receipt() is None
    assert not (tmp_path/'invalid/receipt.json').exists()


@pytest.mark.parametrize('effective',[None,True,1])
def test_invalid_effective_count_cannot_issue_receipt(tmp_path,effective):
    model,command=scorer(tmp_path,effective=effective)
    adapter=LmEvalHarnessAdapter('lm-eval@sha256:'+'a'*64,command,native_cli=True,
                                selected_samples={'demo':[23,7]})
    with pytest.raises(LmEvalRuntimeError,match='sample count'):
        adapter.score(model,target(),run_dir=tmp_path/'invalid')


def test_custom_task_directory_identity_checked_before_and_after_scoring(tmp_path):
    tasks=tmp_path/'tasks';tasks.mkdir();definition=tasks/'demo.yaml';definition.write_text('task: demo')
    digest=payload_digest(kind='final_model',answers={},path=tasks)
    configured=target(include_path=str(tasks),include_path_sha256=digest)
    adapter=LmEvalHarnessAdapter.from_target(configured)
    model,command=scorer(tmp_path)
    adapter.command=command
    receipt=adapter.score(model,configured,run_dir=tmp_path/'valid')
    assert receipt.metadata['custom_task_source_sha256']==digest
    raw="{'results':{'demo':{'acc,none':.5}},'configs':{'demo':{'test_split':'test'}}}"
    adapter.command=(sys.executable,'-c',f'import pathlib,json,sys;pathlib.Path(sys.argv[2]).write_text("changed");json.dump({raw},open(sys.argv[1],"w"))','{results}',str(definition))
    with pytest.raises(LmEvalRuntimeError,match='task source'):
        adapter.score(model,configured,run_dir=tmp_path/'mutated')
    assert adapter.receipt() is None
    assert not (tmp_path/'mutated/receipt.json').exists()
    with pytest.raises(LmEvalRuntimeError,match='task source'):
        adapter.score(model,configured,run_dir=tmp_path/'already-mutated')
    assert not (tmp_path/'already-mutated').exists()
