"""Exact reference tape reconstruction, not an original-worker resume claim."""
import hashlib
import json
import os
from pathlib import Path

import pytest

from multivac_rsi_evals_solvers.godel_eval import GodelProtocolError
from multivac_rsi_evals_solvers.godel_reference_replay import reconstruct_reference_prefix


def fixture(tmp_path):
    source=tmp_path/'solver.py'
    original=Path(__file__).parents[1]/'examples/task_packages/godel_gpqa_drop/solver.py'
    source.write_text(original.read_text(encoding='utf-8').replace('\r\n','\n'),encoding='utf-8',newline='\n')
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    prompts=tmp_path/'prompts.json'
    prompts.write_text(json.dumps([{'index':i,'prompt':'synthetic task '+str(i)} for i in range(3)]))
    rpc=tmp_path/'private_rpc';(rpc/'requests').mkdir(parents=True);(rpc/'responses').mkdir()
    for i in range(3):
        request={'version':1,'id':f'call-{i}','method':'model.complete','params':{'index':i,
            'prompt':'Solve the task carefully. Explain your reasoning privately, then return only the final answer.\n\nsynthetic task '+str(i)}}
        response={'version':1,'id':f'call-{i}','ok':i<2}
        response['result' if i<2 else 'error']='A' if i<2 else 'Host tool failed'
        (rpc/'requests'/f'call-{i}.json').write_text(json.dumps(request))
        (rpc/'responses'/f'call-{i}.json').write_text(json.dumps(response))
    return source,prompts,rpc,digest


@pytest.mark.skipif(os.name!='posix',reason='private file RPC requires POSIX descriptors')
def test_exact_transcript_generates_real_reference_predictions_without_new_provider(tmp_path):
    source,prompts,rpc,digest=fixture(tmp_path)
    report=reconstruct_reference_prefix(source,prompts,rpc,expected_source_sha256=digest,run_dir=tmp_path/'recovered')
    assert report['completed_prefix_rows']==2 and report['replayed_model_calls']==2
    assert report['new_provider_calls']==0 and report['failed_request_indexes']==[2]
    assert report['original_worker_reattached'] is False and report['scoring_complete'] is False
    lines=(tmp_path/'recovered/private_reconstructed_predictions.jsonl').read_text().splitlines()
    assert [json.loads(line)['index'] for line in lines]==[0,1]


@pytest.mark.parametrize('damage',['source','prompt','response_identity','missing_response','gap'])
def test_invalid_or_uncertain_transcript_cannot_be_reconstructed(tmp_path,damage):
    source,prompts,rpc,digest=fixture(tmp_path)
    if damage=='source':
        source.write_text('def solve(task, model_call): return "invented"\n')
        digest=hashlib.sha256(source.read_bytes()).hexdigest()
    elif damage=='prompt':
        path=rpc/'requests/call-0.json';raw=json.loads(path.read_text());raw['params']['prompt']='changed';path.write_text(json.dumps(raw))
    elif damage=='response_identity':
        path=rpc/'responses/call-0.json';raw=json.loads(path.read_text());raw['id']='other';path.write_text(json.dumps(raw))
    elif damage=='missing_response':
        # Fixture-only deletion of a generated test receipt.
        (rpc/'responses/call-0.json').unlink()
    else:
        path=rpc/'responses/call-0.json';raw=json.loads(path.read_text());raw['ok']=False;path.write_text(json.dumps(raw))
    with pytest.raises(GodelProtocolError):
        reconstruct_reference_prefix(source,prompts,rpc,expected_source_sha256=digest,run_dir=tmp_path/'recovered')
    assert not (tmp_path/'recovered').exists()
