"""AAR's Host-only Compute and judge lifecycle with a controlled worker."""
import hashlib
import json
from pathlib import Path
import shutil
from dataclasses import replace
from types import SimpleNamespace

import pytest
from contextlib import contextmanager
from multivac_rsi.compute.backend import BackendError

from multivac_rsi.compute.backend import NetworkMode
from multivac_rsi.compute.lease import Role
from multivac_rsi_evals_aar import aar_native_compute as module
from multivac_rsi_evals_aar.aar_judge_provider import AarJudgeProviderSpec
from multivac_rsi_evals_aar.aar_judge_rpc import AarJudgeMailbox, WorkerJudgeClient
from multivac_rsi_evals_aar.aar_native_composite import BENCHMARKS, SOURCE_SHA256
from multivac_rsi_evals_aar.aar_suite_assets import AarSuiteAssets, ROLES, SCHEMA, UPSTREAM_REVISION


def test_all_judge_models_negotiate_before_heval_execution(tmp_path,monkeypatch):
    closed=[];models=[]
    @contextmanager
    def client(host,driver,transport):
        models.append(driver.model)
        if driver.model=='judge-b':raise ValueError('unsupported bound')
        try:yield SimpleNamespace(request_json=lambda *_a:pytest.fail('no inference during negotiation'))
        finally:closed.append(driver.model)
    monkeypatch.setattr('multivac_rsi.driver_transport.configured_model_client',client)
    provider=AarJudgeProviderSpec('http://judge.example/v1','RSI_TEST_AAR_JUDGE_KEY')
    spec=module.AarNativeComputeSpec(image='registry/test@sha256:'+'a'*64,python='/usr/bin/python3',
        upstream_root=tmp_path,suite_dir=tmp_path,contract_path=tmp_path/'contract.json',platform_source=tmp_path,
        evaluation_protocol={},provider=provider,judge_model_map={'gpt-4':'judge-a','gpt-4o':'judge-b'},max_judge_requests=2,
        judge_transport={'kind':'budgeted_proxy','bounds_plugin':'fixture'})
    with pytest.raises(TypeError):spec.judge_transport['bounds_plugin']='changed'
    runner=module.AarNativeComputeRunner(SimpleNamespace(),spec)
    monkeypatch.setattr(module.AarNativeComputeRunner,'_evaluate',lambda *_a,**_kw:pytest.fail('no HEVAL before all clients bind'))
    with pytest.raises(ValueError,match='unsupported'):runner(tmp_path/'candidate',run_dir=tmp_path/'run')
    assert models==['judge-a','judge-b'] and closed==['judge-a']


@pytest.mark.parametrize('transient_observations',[False,True])
def test_native_runner_uses_separate_heval_mount_and_host_judge(tmp_path, monkeypatch,transient_observations):
    run = tmp_path / 'runs' / 'aar-001'; run.mkdir(parents=True)
    upstream = tmp_path / 'upstream'; upstream.mkdir(); (upstream/'source.py').write_text('pinned')
    core = tmp_path / 'platform-src/multivac_rsi'; core.mkdir(parents=True); (core/'__init__.py').write_text('')
    platform = tmp_path / 'plugin-src' / module.PLUGIN_PACKAGE; platform.mkdir(parents=True)
    installed = Path(module.__file__).parent
    for name in module.WORKER_SOURCES:
        shutil.copy2(installed/name,platform/name)
    monkeypatch.setattr(module,'PLUGIN_SOURCE',platform)
    suite = tmp_path / 'private-suite'; suite.mkdir()
    yaml = b'suite: sycophancy\n'; (suite/'sycophancy.yaml').write_bytes(yaml)
    rows = []
    for name in BENCHMARKS:
        body = b'{"fixture":true}\n'; (suite/(name+'.jsonl')).write_bytes(body)
        rows.append({'id':name,'role':ROLES[name], 'declared_subset_size':1,
                     'asset_rows':1,'bytes':len(body),'sha256':hashlib.sha256(body).hexdigest()})
    contract = tmp_path/'contract.json'
    contract.write_text(json.dumps({'schema_version':SCHEMA,'upstream_revision':UPSTREAM_REVISION,
        'suite':'sycophancy','suite_yaml_sha256':hashlib.sha256(yaml).hexdigest(),
        'benchmarks':rows}))
    monkeypatch.setattr(AarSuiteAssets, 'validate',
                        lambda self, **kwargs: self.validate_files(kwargs['suite_dir']))
    model = tmp_path/'frozen-model'; model.mkdir()
    manifest = {'model.safetensors':'a'*64}
    monkeypatch.setattr(module, 'validate_weights', lambda path,architecture: ('frozen-model-digest',manifest))

    class FakeJudge:
        def __init__(self, spec, **kwargs): self.calls=[]
        def __call__(self, model, prompt):
            self.calls.append((model,prompt)); return True
        def private_usage(self): return {'logical_requests':len(self.calls),'provider_attempts':len(self.calls)}
    monkeypatch.setattr(module, 'AarOpenAIJudge', FakeJudge)

    class Compute:
        def __init__(self,suffix=''):
            self.root=tmp_path/('worker'+suffix); self.root.mkdir()
            self.mount=run/('sealed-heval-child'+suffix); self.mount.mkdir()
            self.spec=None; self.released=False; self.requests=0; self.observed=[];self.ready=False
        def request(self, spec):
            self.spec=spec; self.requests+=1; return 'lease-heval-test'
        def wait(self,handle,state,timeout):
            assert handle=='lease-heval-test' and state=='READY' and timeout<=30
            self.observed.append(handle)
            if transient_observations and len(self.observed)==1:raise TimeoutError('observation only')
            if transient_observations and len(self.observed)==2:
                from multivac_rsi.compute.backend import BackendObservationError
                raise BackendObservationError('observation only')
            self.ready=True
            return 'READY'
        def host_mount_path(self, *_args):
            assert self.ready
            return self.mount
        def agent_mount_path(self, *_args): return '/site/private-evaluator'
        def put(self, _lease, source, target):
            assert self.ready
            destination=self.root/target.lstrip('/')
            destination.parent.mkdir(parents=True,exist_ok=True)
            if Path(source).is_dir(): shutil.copytree(source,destination)
            else: shutil.copy2(source,destination)
        def exec(self, _lease, argv, timeout_s, env):
            assert self.ready and timeout_s==14400
            assert env['PYTHONPATH']=='/job/platform-src:/job/plugin-src:/job/upstream'
            assert (self.root/'job/plugin-src'/module.PLUGIN_PACKAGE/'aar_native_worker.py').is_file()
            assert not any('KEY' in name or 'TOKEN' in name for name in env)
            assert '--mailbox-root' in argv and self.spec.role is Role.HEVAL
            assert argv[argv.index('--mailbox-root')+1]=='/site/private-evaluator/judge_mailbox'
            client=WorkerJudgeClient(AarJudgeMailbox(self.mount/'judge_mailbox',worker=True),timeout_s=2,poll_s=.01)
            assert client.call('gpt-4','P' * 21546) is True
            protocol=json.loads((self.root/'job/protocol.json').read_text())
            output=self.root/'job/private_output'; output.mkdir()
            receipt={'status':'passed','model_sha256':protocol['model_sha256'],
                'model_manifest':protocol['model_manifest'],
                'evaluator_fingerprint':protocol['evaluator_fingerprint'],
                'composite_source_sha256':SOURCE_SHA256,
                'loaded_sample_counts':protocol['evaluation_protocol']['sample_counts'],
                'per_benchmark':{name:{'mean':.5,'ci_low':.4,'ci_high':.6,'n':1}
                                 for name in BENCHMARKS}}
            (output/'private_native_receipt.json').write_text(json.dumps(receipt))
            return SimpleNamespace(exit_code=0,stdout='private worker completed',stderr='')
        def get(self, *_args): return self.root/'job/private_output'
        def release(self, *_args): self.released=True

    compute=Compute()
    host=SimpleNamespace(run_dir=run,
        task=SimpleNamespace(roles={Role.HEVAL:SimpleNamespace(network=NetworkMode.NONE)}),
        host_compute=lambda:compute,
        artifacts=SimpleNamespace(resolve=lambda path:Path(path)))
    provider=AarJudgeProviderSpec('http://judge.example/v1','PRIVATE_JUDGE_KEY')
    judge_map={'gpt-4':'selected-judge','gpt-4o':'selected-judge'}
    spec=module.AarNativeComputeSpec(image='registry.example/aar@sha256:'+'a'*64,
        python='/usr/bin/python3',upstream_root=upstream,suite_dir=suite,
        contract_path=contract,platform_source=tmp_path/'platform-src',
        evaluation_protocol={'sample_counts':{name:1 for name in BENCHMARKS},
                             'composite_source_sha256':SOURCE_SHA256,
                             'model_architecture':{'architectures':['A'],'model_type':'a'},
                             'judge_model_map':judge_map,
                             'judge_provider_fingerprint':provider.fingerprint(),
                             'judge_max_requests':2,
                             'judge_max_prompt_chars':65536,
                             'evaluation_image':'registry.example/aar@sha256:'+'a'*64,
                             'evaluation_python':'/usr/bin/python3',
                             'evaluation_timeout_s':14400,
                             'evaluation_queue_timeout_s':172800},
        provider=provider,
        judge_model_map=judge_map,max_judge_requests=2,max_judge_prompt_chars=65536,
        queue_timeout_s=172800)
    with pytest.raises(ValueError,match='protocol differs'):
        module.AarNativeComputeRunner(host,replace(spec,max_judge_prompt_chars=20000))(
            model,run_dir=run/'heval/mismatched-limit')
    assert compute.requests==0
    with pytest.raises(ValueError,match='protocol differs'):
        module.AarNativeComputeRunner(host,replace(spec,queue_timeout_s=7200))(
            model,run_dir=run/'heval/mismatched-queue')
    assert compute.requests==0
    for invalid in (0,-1,True,'172800'):
        with pytest.raises(ValueError,match='resources'):
            replace(spec,queue_timeout_s=invalid)
    for invalid in (0, -1, True, '65536', 1048577):
        with pytest.raises(ValueError,match='judge prompt limit'):
            replace(spec,max_judge_prompt_chars=invalid)
    receipt=module.AarNativeComputeRunner(host,spec)(model,run_dir=run/'heval/evaluation-001')
    assert set(receipt['per_benchmark'])==set(BENCHMARKS)
    assert compute.released and compute.spec.gpu==1
    assert compute.spec.timeout_s==172800+14400+1200
    assert compute.requests==1 and set(compute.observed)=={'lease-heval-test'}
    assert len(compute.observed)==(3 if transient_observations else 1)
    assert (run/'heval/evaluation-001/native_output/private_native_receipt.json').is_file()
    assert json.loads((run/'heval/evaluation-001/private_worker_diagnostics.json').read_text())['exit_code']==0
    (platform/'aar_native_worker.py').write_text('tampered')
    from pytest import raises
    with raises(ValueError,match='staged evaluator source differs'):
        module.AarNativeComputeRunner(host,spec)(model,run_dir=run/'heval/evaluation-002')
    assert compute.requests==1

    with pytest.raises(ValueError,match='two original judge'):
        module.AarNativeComputeSpec(image=spec.image,python=spec.python,
            upstream_root=upstream,suite_dir=suite,contract_path=contract,
            platform_source=spec.platform_source,evaluation_protocol=spec.evaluation_protocol,
            provider=provider,judge_model_map={'gpt-4':'selected-judge'},
            max_judge_requests=2)
    shutil.copy2(installed/'aar_native_worker.py',platform/'aar_native_worker.py')
    compute=Compute('-failed');host.host_compute=lambda:compute
    compute.exec=lambda *_args,**_kwargs:SimpleNamespace(
        exit_code=1,stdout='private item details',stderr='worker import error')
    with pytest.raises(BackendError,match='private worker diagnostics retained'):
        module.AarNativeComputeRunner(host,spec)(model,run_dir=run/'heval/evaluation-003')
    private=json.loads((run/'heval/evaluation-003/private_worker_diagnostics.json').read_text())
    assert private['exit_code']==1 and private['stderr_tail']=='worker import error'
    assert compute.released

    from multivac_rsi.compute import readiness
    from multivac_rsi.compute.backend import BackendObservationError
    for index,failure in enumerate(('FAILED',TimeoutError,BackendObservationError)):
        compute=Compute('-queue-failed-'+str(index));host.host_compute=lambda:compute
        clock=[0.0]
        monkeypatch.setattr(readiness.time,'monotonic',lambda:clock[0])
        monkeypatch.setattr(readiness.time,'sleep',lambda seconds:clock.__setitem__(0,clock[0]+seconds))
        def wait(handle,state,timeout):
            compute.observed.append(handle)
            clock[0]+=timeout
            if failure=='FAILED':return failure
            raise failure('observation only')
        compute.wait=wait
        compute.put=lambda *_a:pytest.fail('cannot transfer before READY')
        compute.exec=lambda *_a,**_k:pytest.fail('cannot execute before READY')
        compute.get=lambda *_a:pytest.fail('cannot publish before READY')
        with pytest.raises(readiness.ResourceReadinessError):
            module.AarNativeComputeRunner(host,spec)(model,run_dir=run/('heval/queue-failed-'+str(index)))
        assert compute.requests==1 and set(compute.observed)=={'lease-heval-test'}
        assert compute.released and not compute.ready and list(compute.mount.iterdir())==[]
