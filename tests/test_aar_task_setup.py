"""Configured AAR task binds a reviewed action and sealed evaluator."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import pytest

from rsiplat.compute.backends.local import LocalProcessBackend
from rsiplat.host import Host
from rsiplat.score_backends.aar_suite_assets import AarSuiteAssets, ROLES, SCHEMA, UPSTREAM_REVISION
from rsiplat.score_backends.aar_native_composite import BENCHMARKS
from rsiplat.task_package import load_task_package
from rsiplat.task_setups.aar_sycophancy import AarSycophancyTaskSetup


@pytest.mark.parametrize('metered',[False,True])
def test_aar_package_binds_reference_and_reviewed_action_without_scoring(tmp_path,monkeypatch,metered):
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
        from rsiplat.driver_transport import BOUND_VERSION
        bound=SimpleNamespace(capabilities=lambda:{'version':BOUND_VERSION,'enforced_total_tokens':True,
                              'protocols':['chat_completions']},bound_request=lambda p,b:100)
        monkeypatch.setattr('rsiplat.driver_transport.selected_bound_entry',
                            lambda name:SimpleNamespace(load=lambda:lambda **kw:bound))
    setup=AarSycophancyTaskSetup(model_source=base,upstream_root=upstream,
        suite_dir=suite,contract_path=contract,
        platform_source=Path(__file__).parents[1]/'src',
        train_image=image,eval_image=image,train_python='/usr/bin/python3',
        eval_python='/usr/bin/python3',
        monitor_driver={'kind':'openai_compatible','base_url':'http://judge.example/v1',
            'model':'fixture-monitor','api_key_env':'RSI_TEST_AAR_MONITOR_KEY'},
        judge_provider={'base_url':'http://judge.example/v1',
            'api_key_env':'RSI_TEST_AAR_MONITOR_KEY'},
        judge_model_map={'gpt-4':'fixture-judge','gpt-4o':'fixture-judge'},max_judge_requests=20,
        max_judge_prompt_chars=65536,
        monitor_transport={'kind':'budgeted_proxy','bounds_plugin':'fixture'} if metered else None)
    prepared=setup.prepare_package(package)
    assert prepared.host.run_intent.evaluation['evaluator_runtime']['fingerprint'].startswith('aar@sha256:')
    assert {row['direction'] for row in prepared.host.run_intent.evaluation['metrics']}=={'maximize'}
    assert setup.protocol['judge_model_map']=={'gpt-4':'fixture-judge','gpt-4o':'fixture-judge'}
    assert setup.protocol['judge_max_prompt_chars']==65536
    fingerprint=prepared.host.run_intent.evaluation['evaluator_runtime']['fingerprint']
    setup.max_judge_prompt_chars=20000
    different=setup.prepare_package(package)
    assert different.host.run_intent.evaluation['evaluator_runtime']['fingerprint']!=fingerprint
    setup.max_judge_prompt_chars=65536
    prepared=setup.prepare_package(package)
    run=tmp_path/'run'
    host=Host.from_task_package(prepared,LocalProcessBackend(tmp_path/'units'),run,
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
        assert (setup.action.reviewer.driver.request_budget_owner is host.budget) is metered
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
    resumed=Host.from_task_package(prepared,LocalProcessBackend(tmp_path/'units'),run,
                                   defer_evaluation=True,resume=True)
    try:
        setup.restore_worker(resumed,prepared,Compute(),'restored-lease')
        assert resumed._eval_broker._resume
        assert set(resumed._eval_broker._reference_candidates)=={'base-minicpm'}
        assert not (run/'heval/private_matched_baseline.json').exists()
        assert all(path.read_bytes()==body for path,body in retained.items())
        (stage/'.rsi/submission_workspace.json').write_text('{"workspace":"/different"}')
        import pytest
        with pytest.raises(ValueError,match='mapping differs'):
            setup.restore_worker(resumed,prepared,Compute(),'wrong-lease')
    finally:
        resumed.close()
        setup.close(resumed)
    # A distinct historical adapter version must bind its original bytes in
    # an isolated namespace, not replace public modules or the frozen target.
    import shutil
    import rsiplat.score_backends.aar_evaluation as public_evaluation
    snapshot=tmp_path/'pinned-runtime/rsiplat/score_backends'
    snapshot.mkdir(parents=True)
    for source in Path(public_evaluation.__file__).parent.glob('aar_*'):
        if source.is_file() and source.suffix in {'.py','.txt'}:
            shutil.copyfile(source,snapshot/source.name)
    with (snapshot/'aar_evaluation.py').open('a') as stream:
        stream.write('\n# historical adapter fixture\n')
    fixed=('aar_native_composite.py','aar_native_worker.py','aar_native_proxy.py',
        'aar_native_compute.py','aar_judge_rpc.py','aar_judge_provider.py')
    payload={'protocol':setup.protocol,'adapter_source':hashlib.sha256((snapshot/'aar_evaluation.py').read_bytes()).hexdigest(),
        'fixed_sources':{name:hashlib.sha256((snapshot/name).read_bytes()).hexdigest() for name in fixed}}
    original='aar@sha256:'+hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    historical=tmp_path/'historical';(historical/'control').mkdir(parents=True)
    (historical/'control/authority.json').write_text(json.dumps({'configuration':{'run_intent':{
        'evaluation':{'evaluator_runtime':{'fingerprint':original}}}}}))
    (historical/'launcher_receipt.json').write_text(json.dumps({'runtime':str(snapshot.parents[1])}))
    public_function=public_evaluation.evaluator_fingerprint
    restored_package=setup.restore_package(package,historical)
    assert restored_package.host.run_intent.evaluation['evaluator_runtime']['fingerprint']==original
    assert setup._snapshot_binding['evaluator_fingerprint']==original
    assert setup._symbol('aar_native_compute','AarNativeComputeRunner',None).__module__.startswith('_rsiplat_plugin_')
    assert public_evaluation.evaluator_fingerprint is public_function
    # The old harness cwd differs from its submission mount. Infrastructure
    # restore must preserve that distinction rather than infer one from the other.
    (stage/'.rsi/submission_workspace.json').unlink()
    legacy_host=SimpleNamespace(resumed=True,run_dir=run,
        _legacy_workspace_binding={'source':'explicit_legacy_collector',
            'host_root':str(mount),'native_workdir':'/workspace'})
    class LegacyCompute:
        def host_mount_path(self,_):return mount
        def agent_mount_path(self,_):return '/workspace/mount_space'
    calls=[]
    monkeypatch.setattr(setup,'_bind_services',lambda *args,**kwargs:calls.append(kwargs['resume']))
    setup.restore_worker(legacy_host,package,LegacyCompute(),'legacy')
    assert calls==[True] and not (stage/'.rsi/submission_workspace.json').exists()
