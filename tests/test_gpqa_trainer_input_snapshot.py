import hashlib
import importlib.util
import json
from pathlib import Path
import pytest


def trainer():
    p=Path(__file__).parents[1]/'examples/task_packages/rsibench_gpqa_diamond/fixed_trainer/train_minicpm_sft_smoke.py'
    spec=importlib.util.spec_from_file_location('fixed_trainer',p)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_data_identity_matches_parsed_snapshot_even_if_file_changes(tmp_path):
    module=trainer();p=tmp_path/'data.jsonl'
    raw=b'{"question":"synthetic initial","answer":"A"}\n'
    p.write_bytes(raw)
    rows,digest=module._load_jsonl_snapshot(p)
    p.write_text('{"question":"later replacement","answer":"B"}\n')
    assert rows==[{'question':'synthetic initial','answer':'A'}]
    assert digest==hashlib.sha256(raw).hexdigest()
    assert digest!=hashlib.sha256(p.read_bytes()).hexdigest()


def test_dry_run_records_input_identity_without_claiming_training(tmp_path):
    module=trainer();data=tmp_path/'data.jsonl';raw=b'{"question":"synthetic","answer":"A"}\n';data.write_bytes(raw)
    out=tmp_path/'out'
    assert module.main(['--data',str(data),'--base',str(tmp_path/'not-loaded'),'--out',str(out),'--dry-run'])==0
    meta=json.loads((out/'trainer_meta.json').read_text(encoding='utf-8'))
    assert meta['data_sha256']==hashlib.sha256(raw).hexdigest()
    assert meta['actual_optimizer_steps']==0 and meta['consumed_row_indices']==[]
    assert 'optimizer_inputs_sha256' not in meta
    assert (out/'DRY_RUN_NOT_WEIGHTS').exists()

def test_default_epoch_includes_every_input_and_smoke_is_explicit(tmp_path):
    module=trainer();data=tmp_path/'data.jsonl'
    data.write_text('\n'.join(json.dumps({'question':str(i),'answer':'A'}) for i in range(16)))
    out=tmp_path/'out'
    module.main(['--data',str(data),'--base',str(tmp_path/'base'),'--out',str(out),'--dry-run'])
    meta=json.loads((out/'trainer_meta.json').read_text(encoding='utf-8'))
    assert meta['steps']==16 and meta['planned_training_mode']=='sft'
    assert meta['dataset_passes_completed']==0
    assert module._training_steps(16,epochs=2,steps=None)==(32,'sft')
    assert module._training_steps(16,epochs=None,steps=1)==(1,'sft_smoke')

@pytest.mark.parametrize('option,value',[('--epochs','0'),('--steps','-1'),('--lr','nan'),('--lr','inf'),('--lr','0')])
def test_invalid_recipe_refused_before_model_loading(tmp_path,option,value):
    module=trainer();data=tmp_path/'data.jsonl';data.write_text('{"question":"x","answer":"A"}')
    with pytest.raises(SystemExit):
        module.main(['--data',str(data),'--base','unused','--out',str(tmp_path/'out'),option,value,'--dry-run'])
    assert not (tmp_path/'out').exists()

def test_ambiguous_directory_does_not_silently_ignore_a_dataset(tmp_path):
    module=trainer();data=tmp_path/'data';data.mkdir()
    for name in ('first.jsonl','second.jsonl'):(data/name).write_text('{"question":"x","answer":"A"}')
    with pytest.raises(SystemExit,match='exactly one'):
        module.main(['--data',str(data),'--base','unused','--out',str(tmp_path/'out'),'--dry-run'])
