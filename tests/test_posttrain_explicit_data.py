"""Input contract checks without importing GPU libraries or starting training."""
import hashlib,importlib.util,json
from pathlib import Path
import pytest

def trainer():
    path=Path(__file__).parents[1]/'scripts/posttrain_minicpm_sft.py'
    spec=importlib.util.spec_from_file_location('posttrain_helper',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def test_input_snapshot_retains_every_row_and_matches_parsed_bytes(tmp_path):
    module=trainer();path=tmp_path/'data.jsonl'
    raw=b'{"prompt":"one","answer":"1"}\n{"prompt":"two","answer":"2"}\n'
    path.write_bytes(raw);rows,digest=module.data_snapshot(path)
    path.write_text('{"prompt":"changed","answer":"3"}')
    assert len(rows)==2 and rows[1]['prompt']=='two'
    assert digest==hashlib.sha256(raw).hexdigest()

@pytest.mark.parametrize('content',['', '{}','{"prompt":"x","answer":""}','{"prompt":42,"answer":"a"}','[]'])
def test_invalid_data_refused_without_model_loading(tmp_path,content):
    module=trainer();data=tmp_path/'data.jsonl';data.write_text(content)
    with pytest.raises(SystemExit):module.main(['--model-source','unused','--out',str(tmp_path/'model'),'--data',str(data)])
    assert not (tmp_path/'model').exists()

def test_missing_input_never_selects_builtin_arithmetic(tmp_path):
    module=trainer()
    with pytest.raises(ValueError,match='explicit auxiliary'):module.rows(None)
    with pytest.raises(SystemExit):module.main(['--model-source','unused','--out',str(tmp_path/'model')])
    assert not (tmp_path/'model').exists()
