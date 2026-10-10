import hashlib
import importlib.util
import json
from pathlib import Path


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
