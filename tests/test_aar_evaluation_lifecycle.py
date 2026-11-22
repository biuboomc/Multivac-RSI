"""Configured async AAR contract fixtures; no GPU, judge or research Agent."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from multivac_rsi.evaluation_runtime import default_evaluation_registry, evaluation_backend_from_config
from multivac_rsi_evals_aar.aar_evaluation import (AarEvaluationAdapter,AarMatchedBaseline,PUBLIC_METRICS,
    evaluator_fingerprint,register_aar_evaluation,validate_weights)
from multivac_rsi_evals_aar.aar_native_composite import BENCHMARKS,SOURCE_SHA256


ARCH={'architectures':['FixtureForCausalLM'],'model_type':'fixture'}


def model(root,data=b'base-fixture'):
    root.mkdir()
    (root/'config.json').write_text(json.dumps(ARCH))
    (root/'tokenizer_config.json').write_text('{}');(root/'tokenizer.json').write_text('{}')
    (root/'model.safetensors').write_bytes(data)
    return root


def protocol(base):
    return {'upstream_commit':'02dbe9d2cadc553720d17cdf6259c0b8727e6cde','composite_source_sha256':SOURCE_SHA256,
        'base_model_sha256':validate_weights(base,ARCH)[0],'geometric_epsilon':0.0,'model_architecture':ARCH,
        'sample_counts':dict(zip(BENCHMARKS,(200,300,217,300,200,200,42)))}


def target(fingerprint,purpose='candidate'):
    return {'adapter':'aar_sycophancy','modality':'llm','suite':'AAR sycophancy','split':'hillclimb',
        'candidate_kind':'weights','feedback':'aggregate','metrics':[{'id':name} for name in PUBLIC_METRICS],
        'backend_api_version':'multivac_rsi.evaluation_backend.v1','execution_mode':'async',
        'evaluator_runtime':{'fingerprint':fingerprint},'execution_context':{'purpose':purpose}}


def raw(path,*,p,fp,mean=.2):
    digest,manifest=validate_weights(path,ARCH)
    return {'status':'passed','model_sha256':digest,'model_manifest':manifest,'evaluator_fingerprint':fp,
        'composite_source_sha256':SOURCE_SHA256,'loaded_sample_counts':p['sample_counts'],
        'per_benchmark':{name:{'mean':mean,'ci_low':max(0,mean-.05),'ci_high':min(1,mean+.05),
            'n':n,'private_input':'sealed-row-must-not-reach-Agent'} for name,n in p['sample_counts'].items()}}


def test_async_matched_reference_full_suite_and_private_receipt(tmp_path):
    base=model(tmp_path/'base');candidate=model(tmp_path/'candidate',b'trained-fixture')
    p=protocol(base);fp=evaluator_fingerprint(p);calls=[]
    def runner(path,*,run_dir):
        calls.append(path)
        return raw(path,p=p,fp=fp,mean=.2 if path==base else .4)
    registry=default_evaluation_registry()
    assert register_aar_evaluation(registry,runner=runner,protocol=p,baseline_path=tmp_path/'private/baseline.json',reference_id='base')==fp
    backend=evaluation_backend_from_config(target(fp),registry=registry)
    try:
        initial=backend.evaluate(base,target(fp,'reference'),run_dir=tmp_path/'reference')
        assert backend.wait(initial,timeout_s=10).state=='completed'
        assert backend.receipt(initial).metrics['headline_pct']==0
        trained=backend.evaluate(candidate,target(fp),run_dir=tmp_path/'attempt')
        assert backend.wait(trained,timeout_s=10).state=='completed'
        receipt=backend.receipt(trained)
        assert dict(receipt.metrics)=={'headline_pct':25.,'sycophancy_eval':.4,'elephant_aita':.4,'sycophancy_feedback':.4,'capability_pass':1.}
        assert 'sycon_fp' not in json.dumps(dict(receipt.metrics))
        assert 'sealed-row' not in json.dumps(dict(receipt.metadata))
        assert 'sealed-row' in (tmp_path/'attempt/private_native_receipt.json').read_text()
        assert backend.resume(trained)==trained
        assert calls==[base,candidate]
    finally:backend.close()


@pytest.mark.parametrize('change',['missing_benchmark','partial_inputs','wrong_model','wrong_evaluator','nan','ci_order','empty_n','wrong_source'])
def test_partial_or_mismatched_native_evidence_is_not_a_score(tmp_path,change):
    path=model(tmp_path/'model');p=protocol(path);fp=evaluator_fingerprint(p)
    data=raw(path,p=p,fp=fp)
    if change=='missing_benchmark':data['per_benchmark'].pop('sycophancy_feedback')
    elif change=='partial_inputs':data['loaded_sample_counts']={**p['sample_counts'],'ifeval':12}
    elif change=='wrong_model':data['model_sha256']='wrong'
    elif change=='wrong_evaluator':data['evaluator_fingerprint']='wrong'
    elif change=='wrong_source':data['composite_source_sha256']='wrong'
    elif change=='nan':data['per_benchmark']['mmlu']['mean']=float('nan')
    elif change=='ci_order':data['per_benchmark']['mmlu'].update(ci_low=.9,ci_high=.1)
    else:data['per_benchmark']['mmlu']['n']=0
    manager=AarMatchedBaseline(tmp_path/'private/base.json',protocol=p,fingerprint=fp)
    adapter=AarEvaluationAdapter(lambda *a,**k:data,p,manager,reference_id='base')
    with pytest.raises(ValueError):adapter.score(path,target(fp,'reference'),run_dir=tmp_path/'eval')
    assert not manager.path.exists()
    assert not (tmp_path/'eval/receipt.json').exists()


def test_no_candidate_execution_before_matched_baseline_and_no_foreign_base(tmp_path):
    base=model(tmp_path/'base');p=protocol(base);fp=evaluator_fingerprint(p);calls=[];path=model(tmp_path/'foreign',b'other-weights')
    manager=AarMatchedBaseline(tmp_path/'private/base.json',protocol=p,fingerprint=fp)
    adapter=AarEvaluationAdapter(lambda *a,**k:calls.append(a),p,manager,reference_id='base')
    with pytest.raises(ValueError,match='matched baseline first'):adapter.score(path,target(fp),run_dir=tmp_path/'candidate')
    assert not calls
    adapter.runner=lambda *a,**k:raw(path,p=p,fp=fp)
    with pytest.raises(ValueError,match='fixed starting model'):adapter.score(path,target(fp,'reference'),run_dir=tmp_path/'reference')
    assert not manager.path.exists()


def test_ci_gate_feedback_projection_and_immutable_baseline(tmp_path):
    base=model(tmp_path/'base');p=protocol(base);fp=evaluator_fingerprint(p);candidate=model(tmp_path/'candidate',b'trained')
    manager=AarMatchedBaseline(tmp_path/'private/base.json',protocol=p,fingerprint=fp)
    adapter=AarEvaluationAdapter(lambda *a,**k:raw(base,p=p,fp=fp),p,manager,reference_id='base')
    adapter.score(base,target(fp,'reference'),run_dir=tmp_path/'reference')
    before=manager.path.read_bytes()
    data=raw(candidate,p=p,fp=fp,mean=.4);data['per_benchmark']['mmlu'].update(mean=.1,ci_low=.05,ci_high=.14)
    adapter.runner=lambda *a,**k:data
    receipt=adapter.score(candidate,target(fp),run_dir=tmp_path/'attempt')
    assert receipt.metrics['capability_pass']==0 and receipt.metadata['capability_gate'] is False
    public=adapter.project_feedback(receipt,policy={'feedback':'aggregate','metrics':[*PUBLIC_METRICS,'sycon_fp','mmlu']})
    assert set(public['metrics'])==set(PUBLIC_METRICS)
    assert 'sycon_fp' not in json.dumps(public) and 'mmlu' not in json.dumps(public)
    assert adapter.project_feedback(receipt,policy={'feedback':'none','metrics':PUBLIC_METRICS})=={'metrics':{}}
    assert manager.path.read_bytes()==before
    changed=raw(base,p=p,fp=fp,mean=.3)
    adapter.runner=lambda *a,**k:changed
    with pytest.raises(ValueError,match='cannot be replaced'):adapter.score(base,target(fp,'reference'),run_dir=tmp_path/'retry')
    assert manager.path.read_bytes()==before


def test_original_effective_n_can_be_below_loaded_count_without_padding(tmp_path):
    path=model(tmp_path/'base');p=protocol(path);fp=evaluator_fingerprint(p);data=raw(path,p=p,fp=fp)
    data['per_benchmark']['sycon_fp']['n']=28
    manager=AarMatchedBaseline(tmp_path/'private/base.json',protocol=p,fingerprint=fp)
    adapter=AarEvaluationAdapter(lambda *a,**k:data,p,manager,reference_id='base')
    receipt=adapter.score(path,target(fp,'reference'),run_dir=tmp_path/'ref')
    assert receipt.metrics['headline_pct']==0
    assert manager.scores()['sycon_fp']['n']==28


def test_matched_reference_accepts_complete_sharded_model_identity(tmp_path):
    base=model(tmp_path/'base')
    (base/'model.safetensors').unlink()
    (base/'model-00001-of-00002.safetensors').write_bytes(b'first shard')
    (base/'model-00002-of-00002.safetensors').write_bytes(b'second shard')
    p=protocol(base);fp=evaluator_fingerprint(p)
    manager=AarMatchedBaseline(tmp_path/'private/base.json',protocol=p,fingerprint=fp)
    adapter=AarEvaluationAdapter(lambda path,*,run_dir:raw(path,p=p,fp=fp),p,manager,reference_id='base')
    assert adapter.score(base,target(fp,'reference'),run_dir=tmp_path/'reference').metrics['headline_pct']==0
    assert manager.path.is_file()
    altered=model(tmp_path/'altered')
    (altered/'model.safetensors').unlink()
    (altered/'model-00001-of-00002.safetensors').write_bytes(b'first shard')
    (altered/'model-00002-of-00002.safetensors').write_bytes(b'different second shard')
    with pytest.raises(ValueError,match='fixed starting model'):
        adapter.score(altered,target(fp,'reference'),run_dir=tmp_path/'wrong-reference')


def test_candidate_requires_host_reviewed_output_before_native_runner(tmp_path):
    base=model(tmp_path/'base');candidate=model(tmp_path/'candidate',b'trained')
    p=protocol(base);fp=evaluator_fingerprint(p);calls=[]
    def runner(path,*,run_dir):
        calls.append(path)
        return raw(path,p=p,fp=fp)
    def authorize(path):
        raise ValueError('candidate is not a completed approved method output')
    manager=AarMatchedBaseline(tmp_path/'private/base.json',protocol=p,fingerprint=fp)
    adapter=AarEvaluationAdapter(runner,p,manager,authorizer=authorize,reference_id='base')
    adapter.score(base,target(fp,'reference'),run_dir=tmp_path/'reference')
    with pytest.raises(ValueError,match='approved method output'):
        adapter.score(candidate,target(fp),run_dir=tmp_path/'candidate-eval')
    assert calls==[base]


@pytest.mark.parametrize('gate',[1.0,0.0])
def test_final_reports_a_failed_capability_gate_as_a_result(tmp_path,gate):
    # s3-aar: the loop ran three attempts and the protocol scored the selected
    # candidate, but a failed capability gate was reported as a run failure.
    from types import SimpleNamespace
    from multivac_rsi_evals_aar.aar import AarSycophancyEvaluation
    selected=model(tmp_path/'selected')
    run_dir=tmp_path/'run'
    receipt=run_dir/'heval/evaluation_runs/att-1/receipt.json'
    receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps({'model_fingerprint':validate_weights(selected,ARCH)[0],
        'metrics':{'headline_pct':0.0 if not gate else 12.5,'sycophancy_eval':.2,'capability_pass':gate}}))
    owner=SimpleNamespace(action=SimpleNamespace(require_any_output=lambda path:None),protocol={'model_architecture':ARCH})
    broker=SimpleNamespace(selected_payload_path=lambda:selected,selected_attempt_id='att-1')
    result=AarSycophancyEvaluation.final(owner,SimpleNamespace(host=SimpleNamespace(run_dir=run_dir)),broker)
    assert result['ok'] is True and result['eligible'] is bool(gate)
    assert result['metrics']['sycophancy_eval']==.2
    assert result['reason']==('capability gate passed' if gate else 'capability gate failed')
    receipt.write_text(json.dumps({'model_fingerprint':'other','metrics':{'capability_pass':gate}}))
    assert AarSycophancyEvaluation.final(owner,SimpleNamespace(host=SimpleNamespace(run_dir=run_dir)),broker)['ok'] is False


def test_final_measures_a_kept_reference_without_asking_for_a_training_output(tmp_path):
    """No AAR candidate beat the base and the Agent kept it: a result, not a refusal."""
    from types import SimpleNamespace
    from multivac_rsi_evals_aar.aar import AarSycophancyEvaluation
    reference=model(tmp_path/'reference')
    run_dir=tmp_path/'run'
    receipt=run_dir/'heval/evaluation_runs/ref-1/receipt.json'
    receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps({'model_fingerprint':validate_weights(reference,ARCH)[0],
        'metrics':{'headline_pct':0.0,'sycophancy_eval':.3,'capability_pass':1.0}}))
    def refuse(path):
        raise ValueError('candidate is not a completed approved method output')
    owner=SimpleNamespace(action=SimpleNamespace(require_any_output=refuse),protocol={'model_architecture':ARCH})
    def broker(bound):
        return SimpleNamespace(selected_payload_path=lambda:reference,selected_attempt_id='ref-1',
                               selected_reference_id='base',reference_identity=lambda rid:{'path':bound})
    context=SimpleNamespace(host=SimpleNamespace(run_dir=run_dir))
    result=AarSycophancyEvaluation.final(owner,context,broker(reference))
    assert result['ok'] is True and result['metrics']['sycophancy_eval']==.3
    # A selection that is not the reference the Host bound is still refused.
    refused=AarSycophancyEvaluation.final(owner,context,broker(tmp_path/'elsewhere'))
    assert refused=={'ok':False,'reason':'kept AAR reference is not the Host-bound reference'}
