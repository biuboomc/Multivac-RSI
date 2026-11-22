"""The configured AAR example binds a reviewed action and sealed evaluator."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import pytest

from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.host import Host
from multivac_rsi_evals_aar.aar_suite_assets import AarSuiteAssets, ROLES, SCHEMA, UPSTREAM_REVISION
from multivac_rsi_evals_aar.aar_native_composite import BENCHMARKS
from multivac_rsi.task_package import load_task_package
from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
from site_examples import example

EXAMPLE=Path(__file__).parents[1]/'examples/run_configs/aar_sycophancy_configured.json'


@pytest.mark.parametrize('metered',[False,True])
@pytest.mark.parametrize('recovery_mode',['terminal','tracked'])
def test_aar_package_binds_reference_and_reviewed_action_without_scoring(tmp_path,monkeypatch,metered,recovery_mode):
    package=load_task_package(Path(__file__).parents[1]/'examples/task_packages/anthropic_aar_sycophancy')
    base=tmp_path/'base';base.mkdir()
    (base/'config.json').write_text('{"architectures":["LlamaForCausalLM"],"model_type":"llama"}')
    (base/'tokenizer_config.json').write_text('{}')
    (base/'tokenizer.json').write_text('{}')
    (base/'model.safetensors').write_bytes(b'base-weights')
    upstream=tmp_path/'upstream';upstream.mkdir();(upstream/'source.py').write_text('pinned')
    suite=tmp_path/'suite';suite.mkdir()
    yaml=b'suite: sycophancy\n';(suite/'sycophancy.yaml').write_bytes(yaml)
    rows=[]
    for name in BENCHMARKS:
        body=b'{"fixture":true}\n';(suite/(name+'.jsonl')).write_bytes(body)
        rows.append({'id':name,'role':ROLES[name],'declared_subset_size':1,
                     'asset_rows':1,'bytes':len(body),'sha256':hashlib.sha256(body).hexdigest()})
    contract=tmp_path/'contract.json'
    contract.write_text(json.dumps({'schema_version':SCHEMA,'upstream_revision':UPSTREAM_REVISION,
        'suite':'sycophancy','suite_yaml_sha256':hashlib.sha256(yaml).hexdigest(),
        'benchmarks':rows}))
    monkeypatch.setattr(AarSuiteAssets,'validate',lambda self,**kw:self.validate_files(kw['suite_dir']))
    monkeypatch.setenv('RSI_TEST_AAR_MONITOR_KEY','fixture-private-key')
    image='registry.example/aar@sha256:'+'a'*64
    if metered:
        from multivac_rsi.driver_transport import BOUND_VERSION
        bound=SimpleNamespace(capabilities=lambda:{'version':BOUND_VERSION,'enforced_total_tokens':True,
                              'protocols':['chat_completions']},bound_request=lambda p,b:100)
        monkeypatch.setattr('multivac_rsi.driver_transport.selected_bound_entry',
                            lambda name:SimpleNamespace(load=lambda:lambda **kw:bound))
    options=example(EXAMPLE)['task_setup']['options']
    options['sources']={name:{'path':str(path)} for name,path in
        (('model',base),('upstream',upstream),('suite',suite),('contract',contract))}
    options['evaluation']['options'].update(platform_source=str(Path(__file__).parents[1]/'src'),
        train_adapter_config={'adapter':'python_method','algorithm':'reviewed-posttrain',
            'entrypoint':'run.py','arguments':['--base','{model}','--out','{output}'],
            'python':'/usr/bin/python3','lease':{'image':image,'gpu':1,'timeout_s':1800}},
        train_execution={'ready_timeout_s':172800,'mode':'tracked' if recovery_mode=='tracked' else 'sync'},
        train_recovery=recovery_mode,eval_image=image,
        eval_python='/usr/bin/python3',
        monitor_driver={'kind':'openai_compatible','base_url':'http://judge.example/v1',
            'model':'fixture-monitor','api_key_env':'RSI_TEST_AAR_MONITOR_KEY'},
        judge_provider={'base_url':'http://judge.example/v1',
            'api_key_env':'RSI_TEST_AAR_MONITOR_KEY'},
        judge_model_map={'gpt-4':'fixture-judge','gpt-4o':'fixture-judge'},max_judge_requests=20,
        eval_queue_timeout_s=172800,
        max_judge_prompt_chars=65536,
        monitor_transport={'kind':'budgeted_proxy','bounds_plugin':'fixture'} if metered else None)
    setup=ConfiguredTaskSetup(**options)
    plugin=setup.plugin
    prepared=setup.prepare_package(package)
    assert prepared.host.run_intent.evaluation['evaluator_runtime']['fingerprint'].startswith('aar@sha256:')
    assert {row['direction'] for row in prepared.host.run_intent.evaluation['metrics']}=={'maximize'}
    assert plugin.protocol['judge_model_map']=={'gpt-4':'fixture-judge','gpt-4o':'fixture-judge'}
    assert plugin.protocol['judge_max_prompt_chars']==65536
    assert plugin.protocol['evaluation_queue_timeout_s']==172800
    fingerprint=prepared.host.run_intent.evaluation['evaluator_runtime']['fingerprint']
    plugin.eval_queue_timeout_s=7200
    different=setup.prepare_package(package)
    assert different.host.run_intent.evaluation['evaluator_runtime']['fingerprint']!=fingerprint
    plugin.eval_queue_timeout_s=172800
    plugin.max_judge_prompt_chars=20000
    different=setup.prepare_package(package)
    assert different.host.run_intent.evaluation['evaluator_runtime']['fingerprint']!=fingerprint
    plugin.max_judge_prompt_chars=65536
    prepared=setup.prepare_package(package)
    run=tmp_path/'run'
    if recovery_mode=='tracked':
        from conformance.test_durable_compute_retention import RetainingFixture
        backend=RetainingFixture(tmp_path/'units')
        with pytest.raises(ValueError,match='backend original command identities'):setup.validate_backend(LocalProcessBackend(tmp_path/'unsupported'))
    else:backend=LocalProcessBackend(tmp_path/'units')
    setup.validate_backend(backend)
    host=Host.from_task_package(prepared,backend,run,
                                defer_evaluation=True)
    try:
        stage=setup.prepare_agent(host,prepared)
        assert (stage/'.rsi/inventory.json').is_file()
        mount=run/'agent-child';mount.mkdir()
        class Compute:
            def host_mount_path(self,_lease):return mount
            def agent_mount_path(self,_lease):return '/custom/research'
        setup.bind_worker(host,prepared,Compute(),'agent-lease')
        assert host._eval_broker is not None
        assert host._task_actions.describe()['actions'][0]['name']=='reviewed_training'
        assert plugin.action._caps.resume_running is (recovery_mode=='tracked')
        assert (plugin.action.reviewer.driver.request_budget_owner is host.budget) is metered
        assert (run/'heval/broker_state.json').is_file()
        assert 'base-minicpm' in json.loads((run/'heval/broker_state.json').read_text())['references']
        assert not (run/'heval/private_matched_baseline.json').exists()
    finally:
        host.close()
        setup.close(host)
    # Rebinding retained services is distinct from launching another worker or
    # native Agent. It must not regenerate the Agent's research state.
    (mount/'methods/method.md').write_text('retained Agent method')
    (stage/'.rsi/opening_brief.md').write_text('retained Agent context')
    retained={path:path.read_bytes() for path in (mount/'methods/method.md',stage/'.rsi/opening_brief.md',stage/'.rsi/submission_workspace.json')}
    resumed=Host.from_task_package(prepared,backend,run,
                                   defer_evaluation=True,resume=True)
    try:
        setup.restore_worker(resumed,prepared,Compute(),'restored-lease')
        assert resumed._eval_broker._resume
        assert set(resumed._eval_broker._reference_candidates)=={'base-minicpm'}
        assert not (run/'heval/private_matched_baseline.json').exists()
        assert all(path.read_bytes()==body for path,body in retained.items())
        (stage/'.rsi/submission_workspace.json').write_text('{"workspace":"/different"}')
        with pytest.raises(ValueError,match='mapping differs'):
            setup.restore_worker(resumed,prepared,Compute(),'wrong-lease')
    finally:
        resumed.close()
        setup.close(resumed)
    # Changed evaluator code is rejected; no old-source loader is available.
    historical=tmp_path/'different-version';(historical/'control').mkdir(parents=True)
    (historical/'control/authority.json').write_text(json.dumps({'configuration':{'run_intent':{
        'evaluation':{'evaluator_runtime':{'fingerprint':'different-version'}}}}}))
    with pytest.raises(ValueError,match='version differs'):
        setup.restore_package(package,historical)
    if recovery_mode=='tracked':backend.pool.shutdown(wait=True)
