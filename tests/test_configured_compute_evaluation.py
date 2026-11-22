"""Actual CPU lease/transfer/process/output tests, no container or model claims."""
import json
from pathlib import Path

import pytest

from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.backend import BackendObservationError
from multivac_rsi.evaluation_backend import EvaluationExecutionError
from multivac_rsi.evaluation_execution import execution_config, _identity, runtime_source_identity
from multivac_rsi.evaluation_runtime import evaluation_adapter_from_config, evaluation_backend_from_config, EvaluationRuntimeContext
from multivac_rsi.adapters import ComputeClientAdapter, ArtifactStoreAdapter
from multivac_rsi.host import Host
from test_eval_broker_adapter import _external_package


def configured(tmp_path, *, library=False, fail=False, mutate=False):
    script=tmp_path/'scorer.py'
    if library:
        source='''import json,pathlib,sys
candidate,result=map(pathlib.Path,sys.argv[1:])
assert (candidate/'weights').read_bytes()==b'weights'
result.write_text(json.dumps({'results':{'demo':{'acc,none':.75}},'configs':{'demo':{'test_split':'test'}}}))
'''
    else:
        source='''import json,pathlib,sys
candidate,target,receipt=map(pathlib.Path,sys.argv[1:])
body=json.loads(target.read_text())
assert candidate.read_text()=='candidate'
assert not ('runtime_context' in body or 'execution' in body['evaluator_runtime'])
receipt.write_text(json.dumps({'metrics':{'score':.75}}))
'''
    if fail:source='raise RuntimeError("private worker diagnostic")'
    if mutate:source+='\ncandidate.write_text("mutated")\n'
    script.write_text(source,encoding='utf-8')
    runtime={'fingerprint':'lm-eval@sha256:'+'a'*64 if library else 'command-protocol',
        'timeout_s':10,'command':['python3','{asset:scorer}','{candidate}',
            *(['{results}'] if library else ['{target}','{receipt}'])],
        'execution':{'transport':'compute','lease':{'image':'cpu-protocol-label','timeout_s':30,'gpu':0,'cpu':1,'mem_gb':1},
            # A plugin adapter ships its own package beside multivac_rsi, pinned by the same digest.
            **({'runtime_packages':['multivac_rsi_evals_frameworks']} if library else {}),
            'runtime_source_sha256':runtime_source_identity(['multivac_rsi_evals_frameworks'] if library else []),
            'ready_timeout_s':30,'assets':{'scorer':{'source':str(script),'sha256':_identity(script)}}}}
    return {'adapter':'lm_eval_harness' if library else 'command','candidate_kind':'final_model' if library else 'code',
        'suite':'demo','modality':'llm','split':'test','feedback':'aggregate',
        'execution_mode':'async','backend_api_version':'multivac_rsi.evaluation_backend.v1',
        'metrics':[{'id':'demo.acc,none' if library else 'score','direction':'maximize'}],
        'evaluator_runtime':runtime}


def open_host(tmp_path,target):
    return Host.from_task_package(_external_package(target),LocalProcessBackend(tmp_path/'units'),tmp_path/'run')


@pytest.mark.parametrize('library',[False,True])
def test_configured_transport_executes_in_leased_workspace_and_restores_receipt(tmp_path,library):
    target=configured(tmp_path,library=library)
    host=open_host(tmp_path,target)
    try:
        if library:
            candidate=host.workspace/'model';candidate.mkdir();(candidate/'weights').write_bytes(b'weights')
        else:
            candidate=host.workspace/'candidate';candidate.write_text('candidate')
        broker=host.evaluation_session()
        ack=broker.submit_attempt({'kind':target['candidate_kind'],'path':candidate.name,'async':True})
        observed=broker.wait_attempt({'attempt_id':ack['attempt_id'],'timeout_s':30})
        assert observed['status']=='completed',observed
        assert broker.last_result()['metrics']=={target['metrics'][0]['id']:.75}
        assert all(live.rec.state.terminal for live in host.gateway._live.values())
        handle=broker._pending_evaluations[ack['attempt_id']]['handle']
        backend=broker.evaluation_backend
        receipt=backend.receipt(handle)
        execution=receipt.metadata['execution']
        assert execution['requested_image']=='cpu-protocol-label'
        assert execution['usage']['wall_s']>0
        assert backend.usage(handle)['wall_s']==execution['usage']['wall_s']
        assert backend.usage(handle)['tokens'] is None
        assert len(execution['runtime_source_sha256'])==64
        assert Path(receipt.artifact).is_file()
        events=host.trajectory_journal().path.read_text()
        assert 'evaluation_compute_released' in events
        assert 'private worker diagnostic' not in events
        context=EvaluationRuntimeContext(ComputeClientAdapter(host.host_compute()),ArtifactStoreAdapter(host.artifacts),
                                         host.trajectory_journal(),host.run_dir)
        restored=evaluation_backend_from_config(target,runtime_context=context)
        try:
            assert restored.resume(handle)==handle
            assert restored.usage(handle)==backend.usage(handle)
            assert len(host.gateway._live)==1
        finally:restored.close()
    finally:host.close()


@pytest.mark.parametrize('variant',['process-failure','candidate-mutation','asset-mutation'])
def test_failed_compute_scoring_has_no_receipt_and_releases_resource(tmp_path,variant):
    target=configured(tmp_path,fail=variant=='process-failure',mutate=variant=='candidate-mutation')
    if variant=='asset-mutation':
        asset=target['evaluator_runtime']['execution']['assets']['scorer']
        script=Path(asset['source'])
        script.write_text(script.read_text()+'\npathlib.Path(__file__).write_text("changed")\n')
        asset['sha256']=_identity(script)
    host=open_host(tmp_path,target)
    try:
        candidate=host.workspace/'candidate';candidate.write_text('candidate')
        broker=host.evaluation_session()
        ack=broker.submit_attempt({'kind':'code','path':'candidate','async':True})
        assert broker.wait_attempt({'attempt_id':ack['attempt_id'],'timeout_s':30})['status']=='failed'
        assert all(live.rec.state.terminal for live in host.gateway._live.values())
        handle=broker._pending_evaluations[ack['attempt_id']]['handle']
        assert broker.evaluation_backend.receipt(handle) is None
        assert broker.evaluation_backend.usage(handle)['wall_s']>0
        assert candidate.read_text()=='candidate'
        assert (handle.run_dir/'compute_usage.json').exists()
    finally:host.close()


def test_compute_transport_without_context_refuses_before_resource_creation(tmp_path):
    with pytest.raises(ValueError,match='Host runtime_context'):
        evaluation_backend_from_config(configured(tmp_path))


@pytest.mark.parametrize('change',[
    {'transport':'local'}, {'unexpected':True}, {'ready_timeout_s':False}, {'python':''},
    {'plugins':[['bad']]}, {'plugins':['training/name']}, {'assets':{'../unsafe':{}}},
])
def test_invalid_execution_configuration_refused(change):
    base={'transport':'compute','lease':{'image':'label','timeout_s':30},'runtime_source_sha256':'a'*64}
    with pytest.raises(ValueError):execution_config({**base,**change})


@pytest.mark.parametrize('change',[{'role':'worker'},{'gpu':True},{'cpu':float('nan')},{'network':'open'}])
def test_lease_cannot_change_fixed_eval_role_or_supply_policy(change):
    with pytest.raises(ValueError):execution_config({'transport':'compute','lease':{'image':'label','timeout_s':30,**change},
                                                  'runtime_source_sha256':'a'*64})


def test_changed_fixed_asset_refused_before_lease(tmp_path):
    target=configured(tmp_path)
    host=open_host(tmp_path,target)
    try:
        context=EvaluationRuntimeContext(ComputeClientAdapter(host.host_compute()),ArtifactStoreAdapter(host.artifacts),
                                         host.trajectory_journal(),host.run_dir)
        adapter=evaluation_adapter_from_config(target,runtime_context=context)
        candidate=host.workspace/'candidate';candidate.write_text('candidate')
        Path(target['evaluator_runtime']['execution']['assets']['scorer']['source']).write_text('changed')
        with pytest.raises(EvaluationExecutionError,match='asset identity'):
            adapter.score(candidate,target,run_dir=tmp_path/'direct')
        assert not host.gateway._live
    finally:host.close()


def test_native_cli_configuration_uses_worker_paths_and_declared_samples(tmp_path):
    target=configured(tmp_path,library=True)
    package=tmp_path/'cli-fixture';(package/'lm_eval').mkdir(parents=True)
    (package/'lm_eval/__init__.py').write_text('')
    (package/'lm_eval/__main__.py').write_text('''import json,pathlib,sys
args=sys.argv[1:]
def option(name):return args[args.index(name)+1]
model=json.loads(option('--model_args'))
assert (pathlib.Path(model['pretrained'])/'weights').read_bytes()==b'weights'
assert json.loads(option('--samples'))=={'demo':[23,7]}
output=pathlib.Path(option('--output_path'));output.mkdir(parents=True)
(output/'results_fixture.json').write_text(json.dumps({'results':{'demo':{'acc,none':.75}},
    'configs':{'demo':{'test_split':'test'}},'n-samples':{'demo':{'effective':2}}}))
''',encoding='utf-8')
    runtime=target['evaluator_runtime'];runtime.pop('command')
    runtime.update({'python':'python3','env':{'PYTHONPATH':'{asset:cli}'},'samples':{'demo':[23,7]}})
    runtime['execution']['assets']={'cli':{'source':str(package),'sha256':_identity(package)}}
    host=open_host(tmp_path,target)
    try:
        model=host.workspace/'model';model.mkdir();(model/'weights').write_bytes(b'weights')
        broker=host.evaluation_session()
        ack=broker.submit_attempt({'kind':'final_model','path':'model','async':True})
        assert broker.wait_attempt({'attempt_id':ack['attempt_id'],'timeout_s':30})['status']=='completed'
        handle=broker._pending_evaluations[ack['attempt_id']]['handle']
        receipt=broker.evaluation_backend.receipt(handle)
        assert receipt.metadata['actual_splits']=={'demo':'test'}
        assert list(receipt.metadata['requested_samples']['demo'])==[23,7]
        assert len(host.gateway._live)==1
        assert all(live.rec.state.terminal for live in host.gateway._live.values())
    finally:host.close()


def test_release_failure_cannot_publish_a_successful_receipt(tmp_path,monkeypatch):
    target=configured(tmp_path)
    host=open_host(tmp_path,target)
    try:
        context=EvaluationRuntimeContext(ComputeClientAdapter(host.host_compute()),ArtifactStoreAdapter(host.artifacts),
                                         host.trajectory_journal(),host.run_dir)
        adapter=evaluation_adapter_from_config(target,runtime_context=context)
        release=context.compute.release
        def failed(handle):
            release(handle)
            raise RuntimeError('private release diagnostic')
        monkeypatch.setattr(context.compute,'release',failed)
        candidate=host.workspace/'candidate';candidate.write_text('candidate')
        with pytest.raises(EvaluationExecutionError,match='release failed'):
            adapter.score(candidate,target,run_dir=tmp_path/'direct')
        assert adapter.receipt() is None
        assert all(live.rec.state.terminal for live in host.gateway._live.values())
    finally:host.close()


@pytest.mark.parametrize('error',[TimeoutError,BackendObservationError])
def test_readiness_observation_failure_reuses_original_resource(tmp_path,monkeypatch,error):
    target=configured(tmp_path)
    host=open_host(tmp_path,target)
    try:
        context=EvaluationRuntimeContext(ComputeClientAdapter(host.host_compute()),ArtifactStoreAdapter(host.artifacts),
                                         host.trajectory_journal(),host.run_dir)
        adapter=evaluation_adapter_from_config(target,runtime_context=context)
        wait=context.compute.wait;observed=[]
        def flaky(handle,*args):
            observed.append(handle)
            if len(observed)==1:raise error('observation failed')
            return wait(handle,*args)
        monkeypatch.setattr(context.compute,'wait',flaky)
        candidate=host.workspace/'candidate';candidate.write_text('candidate')
        assert adapter.score(candidate,target,run_dir=tmp_path/'direct').metrics['score']==.75
        assert len(observed)==2 and observed[0]==observed[1]
        assert len(host.gateway._live)==1
    finally:host.close()


def test_explicit_readiness_deadline_releases_without_scoring(tmp_path,monkeypatch):
    target=configured(tmp_path)
    target['evaluator_runtime']['execution']['ready_timeout_s']=1
    host=open_host(tmp_path,target)
    try:
        context=EvaluationRuntimeContext(ComputeClientAdapter(host.host_compute()),ArtifactStoreAdapter(host.artifacts),
                                         host.trajectory_journal(),host.run_dir)
        adapter=evaluation_adapter_from_config(target,runtime_context=context)
        def unavailable(*args):raise TimeoutError('not observed')
        monkeypatch.setattr(context.compute,'wait',unavailable)
        candidate=host.workspace/'candidate';candidate.write_text('candidate')
        with pytest.raises(EvaluationExecutionError,match='readiness deadline'):
            adapter.score(candidate,target,run_dir=tmp_path/'direct')
        assert adapter.receipt() is None
        assert len(host.gateway._live)==1
        assert all(live.rec.state.terminal for live in host.gateway._live.values())
    finally:host.close()


ENV_PROBE='''import importlib.util,json,os,pathlib,sys
candidate,target,receipt=map(pathlib.Path,sys.argv[1:])
job=candidate.parent
seen={name:os.environ.get(name) for name in ('TRITON_CACHE_MANAGER','TRITON_CACHE_DIR','PYTHONPATH')}
assert seen['TRITON_CACHE_MANAGER']=='multivac_rsi.runtime_adapters.triton_atomic:SameDirectoryFileCacheManager',seen
cache=pathlib.Path(seen['TRITON_CACHE_DIR'])
assert cache.is_dir() and cache.resolve().is_relative_to(job.resolve()),seen
assert str(job/'runtime') in seen['PYTHONPATH'].split(os.pathsep),seen
# The manager Triton will import by that name resolves from the job's runtime copy.
spec=importlib.util.find_spec('multivac_rsi.runtime_adapters.triton_atomic')
assert spec is not None and pathlib.Path(spec.origin).resolve().is_relative_to((job/'runtime').resolve()),spec
receipt.write_text(json.dumps({'metrics':{'score':.75}}))
'''


def test_a_scorer_the_lease_starts_gets_the_runtime_and_the_triton_workaround_without_configuring_them(tmp_path):
    """The lm-eval example once had to set TRITON_CACHE_MANAGER, TRITON_CACHE_DIR
    and PYTHONPATH=/job/evaluation/runtime itself, or the lease boundary broke
    Triton's cache and the kernels fell back to CPU. The lease runner provides
    them now; this scorer process configures none of them and checks it got all
    three, with the cache inside its own lease job and the manager importable
    from the transferred runtime."""
    target=configured(tmp_path)
    (tmp_path/'scorer.py').write_text(ENV_PROBE,encoding='utf-8')
    scorer=target['evaluator_runtime']['execution']['assets']['scorer']
    scorer['sha256']=_identity(tmp_path/'scorer.py')
    assert 'env' not in target['evaluator_runtime']
    host=open_host(tmp_path,target)
    try:
        candidate=host.workspace/'candidate';candidate.write_text('candidate')
        broker=host.evaluation_session()
        ack=broker.submit_attempt({'kind':'code','path':'candidate','async':True})
        observed=broker.wait_attempt({'attempt_id':ack['attempt_id'],'timeout_s':30})
        assert observed['status']=='completed',observed
        assert broker.last_result()['metrics']=={'score':.75}
    finally:host.close()


def test_the_evaluation_configuration_still_overrides_each_supplied_variable(tmp_path):
    from multivac_rsi.evaluation_execution import TRITON_CACHE_MANAGER, scorer_environment
    supplied=scorer_environment(tmp_path,{})
    assert supplied=={'TRITON_CACHE_MANAGER':TRITON_CACHE_MANAGER,
                      'TRITON_CACHE_DIR':str(tmp_path/'cache'/'triton'),
                      'PYTHONPATH':str(tmp_path/'runtime')}
    mine={'TRITON_CACHE_MANAGER':'x:Y','TRITON_CACHE_DIR':'/elsewhere','PYTHONPATH':'/a'}
    assert scorer_environment(tmp_path,mine)=={'PYTHONPATH':str(tmp_path/'runtime')+':/a'}
    assert scorer_environment(tmp_path,{**mine,'PYTHONPATH':str(tmp_path/'runtime')})=={}
