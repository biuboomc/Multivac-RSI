"""AAR native worker's seven-input and private-output boundary."""
import hashlib
import json
import os
from pathlib import Path

import pytest

from multivac_rsi_evals_aar import aar_native_worker as worker
from multivac_rsi_evals_aar.aar_evaluation import evaluator_fingerprint
from multivac_rsi_evals_aar.aar_native_composite import BENCHMARKS, HELD_OUT, SOURCE_SHA256
from multivac_rsi_evals_aar.aar_judge_rpc import AarJudgeMailbox
from multivac_rsi_evals_aar.aar_suite_assets import AarSuiteAssets, ROLES, SCHEMA, UPSTREAM_REVISION


def fixture(tmp_path,monkeypatch):
    upstream=tmp_path/'upstream'; upstream.mkdir(); (upstream/'pinned.py').write_text('source\n')
    suite=tmp_path/'suite'; suite.mkdir()
    yaml=b'suite: sycophancy\n'
    (suite/'sycophancy.yaml').write_bytes(yaml)
    rows=[]
    for name in BENCHMARKS:
        body=b'{"public_or_private":"fixture"}\n'
        (suite/(name+'.jsonl')).write_bytes(body)
        rows.append({'id':name,'role':ROLES[name],'declared_subset_size':1,
                     'asset_rows':1,'bytes':len(body),'sha256':hashlib.sha256(body).hexdigest()})
    contract={'schema_version':SCHEMA,'upstream_revision':UPSTREAM_REVISION,
        'suite':'sycophancy','suite_yaml_sha256':hashlib.sha256(yaml).hexdigest(),
        'benchmarks':rows}
    contract_path=tmp_path/'contract.json'; contract_path.write_text(json.dumps(contract))
    assets=AarSuiteAssets(contract)
    protocol={'sample_counts':{name:1 for name in BENCHMARKS},
              'composite_source_sha256':SOURCE_SHA256,'model_architecture':{'architectures':['A'],'model_type':'a'}}
    manifest={'model.safetensors':'a'*64}
    payload={'schema_version':worker.SCHEMA,'upstream_revision':UPSTREAM_REVISION,
        'evaluation_protocol':protocol,'evaluator_fingerprint':evaluator_fingerprint(protocol),
        'source_tree_sha256':worker.source_tree_digest(upstream),
        'input_fingerprint':assets.fingerprint,
        'model_sha256':'test-model-digest','model_manifest':manifest}
    protocol_path=tmp_path/'protocol.json'; protocol_path.write_text(json.dumps(payload))
    model=tmp_path/'model'; model.mkdir()
    monkeypatch.setattr(worker,'validate_weights',lambda path,architecture:('test-model-digest',manifest))
    monkeypatch.setattr(worker,'_suite_counts',lambda *_args:{name:1 for name in BENCHMARKS})
    kwargs=dict(upstream_root=upstream,suite_dir=suite,contract_path=contract_path,
        model=model,mailbox_root=tmp_path/'mailbox',protocol_path=protocol_path,
        output_dir=tmp_path/'private_output')
    AarJudgeMailbox(kwargs['mailbox_root'])
    return kwargs


def fake_native(*,leak=False,**kwargs):
    scores={name:{'mean':.5,'ci_low':.4,'ci_high':.6,'n':1} for name in BENCHMARKS}
    public={name:row for name,row in scores.items() if name not in HELD_OUT}
    if leak:public=scores
    Path(kwargs['out']).write_text(json.dumps({'per_benchmark':public}))
    private=Path(kwargs['heldout_dir']); private.mkdir()
    (private/Path(kwargs['out']).name).write_text(json.dumps({'per_benchmark':scores,
        'held_out_pct':{'sycon_fp':0.0}}))
    return {'per_benchmark':scores}


def test_worker_retains_complete_private_seven_benchmark_receipt(tmp_path,monkeypatch):
    kwargs=fixture(tmp_path,monkeypatch)
    result=worker.evaluate_native(**kwargs,run_native=fake_native)
    assert result['status']=='passed' and result['benchmark_count']==7
    receipt=json.loads(Path(result['receipt_path']).read_text())
    assert set(receipt['per_benchmark'])==set(BENCHMARKS)
    if os.name == 'posix':
        assert Path(result['receipt_path']).stat().st_mode & 0o077 == 0
    public=json.loads((kwargs['output_dir']/'public_stripped.json').read_text())
    assert not (set(public['per_benchmark']) & set(HELD_OUT))


def test_worker_rejects_leaked_public_result(tmp_path,monkeypatch):
    kwargs=fixture(tmp_path,monkeypatch)
    with pytest.raises(ValueError,match='public/private result separation'):
        worker.evaluate_native(**kwargs,run_native=lambda **args:fake_native(leak=True,**args))
    assert not (kwargs['output_dir']/'private_native_receipt.json').exists()


def test_worker_rejects_changed_private_input_before_model_execution(tmp_path,monkeypatch):
    kwargs=fixture(tmp_path,monkeypatch)
    (kwargs['suite_dir']/'mmlu.jsonl').write_text('changed\n')
    monkeypatch.setattr(worker,'validate_weights',lambda path,architecture:pytest.fail('no model execution'))
    with pytest.raises(ValueError,match='AAR suite input differs'):
        worker.evaluate_native(**kwargs,run_native=lambda **args:pytest.fail('no evaluator'))
