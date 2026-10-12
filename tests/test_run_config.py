"""Configured startup checks; scripted transport is not Agent-autonomy proof."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import make_task
from rsiplat.compute.lease import Requester
from rsiplat.run_config import RunConfig, _initial_run_dir_available, main, run_from_config
from test_configured_training import prepared


def setup_config(tmp_path):
    package = tmp_path / 'package'
    package.mkdir()
    make_task(strict=False, train_gpu=0).save(package / 'task.json')
    script = tmp_path / 'evaluate.py'
    script.write_text("import json,sys; json.dump({'metrics':{'score':0.75}},open(sys.argv[1],'w'))", encoding='utf-8')
    manifest = {'schema_version':'1.0.0','task_spec':'task.json','opening_brief_text':'Improve a code candidate using evaluation feedback.',
                'evaluation_config':{'config_id':'configured','benchmark':'command-contract','ownership':'agent_owned',
                    'targets':[{'id':'main','adapter':'command','backend_api_version':'rsiplat.evaluation_backend.v1',
                        'modality':'agent','suite':'command-contract','candidate_kind':'code','feedback':'aggregate',
                        'metrics':[{'id':'score','direction':'maximize'}],
                        'evaluator_runtime':{'fingerprint':'test@sha256:command','command':[sys.executable,str(script),'{receipt}']}}]}}
    (package / 'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
    raw = {'schema_version':'rsiplat.run_config.v1','package':'package','run_dir':'run',
           'compute':{'backend':'local','options':{'root':'{run_dir}/units'}},
           'agent':{'transport':'local_process','harness':'dsh','timeout_s':7200,
                    'driver':{'kind':'local_serve','base_url':'http://localhost:8000/v1','model':'controller','timeout_s':7200}}}
    path = tmp_path / 'run.json'
    path.write_text(json.dumps(raw),encoding='utf-8')
    return path, raw


def test_prepared_framework_receipt_is_frozen_into_run_configuration(tmp_path):
    path, raw = setup_config(tmp_path)
    receipt = {'schema_version': 1, 'images': []}
    (tmp_path / 'framework-images.json').write_text(json.dumps(receipt), encoding='utf-8')
    raw['framework_images'] = 'framework-images.json'
    path.write_text(json.dumps(raw), encoding='utf-8')
    config = RunConfig.load(path)
    assert config.to_dict()['framework_images'] == receipt
    (tmp_path / 'framework-images.json').write_text('{}', encoding='utf-8')
    assert config.to_dict()['framework_images'] == receipt


@pytest.mark.parametrize('options', [{}, {'asset': 'asset-path', 'asste': 'private-value'}])
def test_invalid_task_options_fail_before_backend_construction(tmp_path, monkeypatch, options):
    path, raw = setup_config(tmp_path)
    raw['task_setup'] = {'plugin': 'user-task', 'options': options}
    path.write_text(json.dumps(raw))
    def factory(*, asset):
        raise AssertionError('invalid config must not construct task services')
    class Entry:
        name = 'user-task'
        def load(self): return factory
    monkeypatch.setattr('rsiplat.run_config.metadata.entry_points',
                        lambda: {'rsiplat.task_setups': [Entry()]})
    def create(*args, **kwargs):
        raise AssertionError('invalid config must not construct compute backends')
    monkeypatch.setattr('rsiplat.compute.resolver.ComputeBackendResolver.create', create)
    config = RunConfig.load(path)
    # Discovery-only checks deliberately do not import or bind plugin options.
    config.check()
    with pytest.raises(ValueError, match='task_setup options do not match factory') as error:
        run_from_config(config)
    assert 'private-value' not in str(error.value)
    assert not config.run_dir.exists()


def test_opt_in_plugin_check_imports_but_never_constructs(tmp_path, monkeypatch, capsys):
    path, raw = setup_config(tmp_path)
    raw['task_setup'] = {'plugin': 'user-task', 'options': {'asset': 'asset-path'}}
    path.write_text(json.dumps(raw))
    imports = []
    def factory(*, asset):
        raise AssertionError('checks must not construct services or inspect assets')
    class Entry:
        name = 'user-task'
        def load(self):
            imports.append(self.name)
            return factory
    monkeypatch.setattr('rsiplat.run_config.metadata.entry_points',
                        lambda: {'rsiplat.task_setups': [Entry()]})
    assert main([str(path), '--check']) == 0
    assert not imports
    assert main([str(path), '--check-plugins']) == 0
    assert imports == ['user-task']
    assert 'plugin_configuration_check' in capsys.readouterr().out
    assert not (tmp_path/'run').exists()


def test_task_backend_contract_rejects_before_host_or_worker(tmp_path,monkeypatch):
    from rsiplat.task_setup import DefaultTaskSetup
    path,raw=setup_config(tmp_path)
    raw['task_setup']={'plugin':'backend-contract','options':{}}
    path.write_text(json.dumps(raw))
    calls=[]
    class Setup(DefaultTaskSetup):
        def validate_backend(self,backend):
            calls.append('validate')
            raise ValueError('missing original execution attachment')
        def close(self,host):
            assert host is None
            calls.append('close')
    entry=SimpleNamespace(name='backend-contract',load=lambda:Setup)
    monkeypatch.setattr('rsiplat.run_config.metadata.entry_points',lambda:{'rsiplat.task_setups':[entry]})
    monkeypatch.setattr('rsiplat.host.Host.from_task_package',lambda *a,**k:pytest.fail('cannot create Host'))
    monkeypatch.setattr('rsiplat.run_config.run_agent_process',lambda *a,**k:pytest.fail('cannot launch worker'))
    with pytest.raises(ValueError,match='original execution attachment'):run_from_config(RunConfig.load(path))
    assert calls==['validate','close']


@pytest.mark.parametrize('label', ['task_setup', 'driver_service'])
def test_factory_option_checks_accept_user_factories_and_reject_positional_only(label):
    from rsiplat.run_config import _load_configured_factory
    def user_factory(required, /): pass
    entry = SimpleNamespace(load=lambda: user_factory)
    with pytest.raises(ValueError, match='options do not match factory'):
        _load_configured_factory(entry, {'required': 'value'}, label)
    def extensible_factory(*, asset, **extensions): pass
    entry = SimpleNamespace(load=lambda: extensible_factory)
    assert _load_configured_factory(entry, {'asset': 'path', 'user_extension': True}, label) is extensible_factory


def test_driver_failure_drains_authorized_evaluator_before_plugin_resources_close(tmp_path,monkeypatch):
    import threading
    from rsiplat.adapters import AdapterRegistry,EvaluationReceipt
    from rsiplat.evaluation_backend import EvaluationCapabilities,ThreadedEvaluationBackend
    from rsiplat.host import Host
    from rsiplat.task_setup import DefaultTaskSetup
    path,raw=setup_config(tmp_path)
    raw['task_setup']={'plugin':'owned-resources','options':{}}
    path.write_text(json.dumps(raw))
    started,release=threading.Event(),threading.Event()
    state={'resource_alive':True,'events':[]}
    class Setup(DefaultTaskSetup):
        def close(self,host):
            state['resource_alive']=False
            state['events'].append('task_resources_closed')
    class Entry:
        name='owned-resources'
        def load(self):return Setup
    monkeypatch.setattr('rsiplat.run_config.metadata.entry_points',
        lambda:{'rsiplat.task_setups':[Entry()]})
    class Evaluator:
        def score(self,candidate,target,*,run_dir):
            started.set()
            assert release.wait(5)
            if not state['resource_alive']:
                raise RuntimeError('evaluator lease killed by plugin cleanup')
            state['events'].append('scored')
            return EvaluationReceipt('command','test@sha256:command',
                target['execution_context']['candidate_sha256'],{'score':.75})
    registry=AdapterRegistry()
    registry.register('evaluation_backend','command',lambda target:ThreadedEvaluationBackend(
        lambda t:Evaluator(),EvaluationCapabilities(name='command',modalities=frozenset({'agent'}),
            candidate_kinds=frozenset({'code'}))))
    def launch(host,spec):
        (host.workspace/'policy.txt').write_text('fixture policy')
        host._eval_broker.submit_attempt({'kind':'code','path':'policy.txt','async':True},requester=Requester.AGENT)
        assert started.wait(5)
        return {'ok':False,'stop':'turn_error','completed_attempts':0}
    monkeypatch.setattr('rsiplat.run_config.run_agent_process',launch)
    original_close=Host.close
    def finish_external_execution(host):
        release.set()
        original_close(host)
    monkeypatch.setattr(Host,'close',finish_external_execution)
    report=run_from_config(RunConfig.load(path),adapter_registry=registry)
    assert report['ok'] is False
    assert state['events']==['scored','task_resources_closed']
    backend_state,=list((tmp_path/'run/heval/evaluation_runs').glob('*/backend_state.json'))
    assert json.loads(backend_state.read_text())['state']=='completed'


def test_initial_runtime_failure_retains_value_free_diagnostics(tmp_path, monkeypatch):
    path, _ = setup_config(tmp_path)
    secret = 'credential-value-that-must-never-be-exported'
    def failed_launch(host, spec):
        raise ValueError(secret)
    monkeypatch.setattr('rsiplat.run_config.run_agent_process', failed_launch)
    config = RunConfig.load(path)
    with pytest.raises(ValueError, match=secret):
        run_from_config(config)
    diagnostic_path = tmp_path / 'run/control/runtime_failure.json'
    text = diagnostic_path.read_text()
    diagnostic = json.loads(text)
    assert diagnostic['schema_version'] == 'rsiplat.run_failure.v1'
    assert diagnostic['error_type'] == 'ValueError'
    assert diagnostic['worker_ready'] is False
    assert all(set(frame) == {'module', 'function', 'line'} for frame in diagnostic['failure_frames'])
    assert secret not in text
    with pytest.raises(ValueError, match='prior state'):
        run_from_config(config)
    assert diagnostic_path.read_text() == text


def test_diagnostic_write_failure_preserves_primary_error_and_cleanup(tmp_path, monkeypatch):
    from rsiplat.host import Host
    path, _ = setup_config(tmp_path)
    closed = []
    close = Host.close
    def observed_close(host):
        closed.append(host.run_dir)
        close(host)
    def failed_launch(host, spec):
        (host.run_dir/'control/runtime_failure.json').mkdir()
        raise ValueError('primary runtime failure')
    monkeypatch.setattr(Host, 'close', observed_close)
    monkeypatch.setattr('rsiplat.run_config.run_agent_process', failed_launch)
    with pytest.raises(ValueError, match='primary runtime failure'):
        run_from_config(RunConfig.load(path))
    assert closed == [tmp_path/'run']
    assert (tmp_path/'run/control/runtime_failure.json').is_dir()


def test_paths_are_relative_to_config_and_unknown_fields_fail(tmp_path,monkeypatch):
    path, raw = setup_config(tmp_path)
    elsewhere = tmp_path / 'other'
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    config = RunConfig.load(path)
    assert config.package == tmp_path / 'package'
    assert config.backend_options['root'] == str(tmp_path / 'run') + '/units'
    config.check()
    assert not config.run_dir.exists()
    raw['agent']['transprot'] = 'typo'
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError,match='unknown fields'):
        RunConfig.load(path)


def test_startup_freezes_config_runs_real_evaluator_and_does_not_replace_existing_run(tmp_path,monkeypatch):
    path, raw = setup_config(tmp_path)
    config = RunConfig.load(path)
    launches = []
    def launch(host,spec):
        launches.append(spec)
        assert spec.driver.kind == 'local_serve'
        assert host._eval_broker.monitor.journal is host.trajectory_journal()
        (host.workspace / 'solver.py').write_text('print(42)')
        ack = host._eval_broker.submit_attempt({'kind':'code','path':'solver.py'},requester=Requester.AGENT)
        result = host._eval_broker.wait_attempt({'attempt_id':ack['attempt_id'],'timeout_s':5})
        assert result['status'] == 'completed'
        assert host._eval_broker.last_result()['aggregate'] == .75
        host._eval_broker.request_final({'attempt_id':ack['attempt_id']})
        return {'ok':True,'stop':'agent','completed_attempts':1}
    monkeypatch.setattr('rsiplat.run_config.run_agent_process',launch)
    assert run_from_config(config)['ok']
    frozen = (config.run_dir / 'control/run_config.json').read_bytes()
    assert json.loads(frozen)['agent']['transport'] == 'local_process'
    assert launches[0].driver.model == 'controller'
    with pytest.raises(ValueError,match='not empty'):
        run_from_config(config)
    assert len(launches) == 1
    assert (config.run_dir / 'control/run_config.json').read_bytes() == frozen


@pytest.mark.parametrize('transport',['unknown',None])
def test_unsupported_transport_does_not_fall_back(tmp_path,transport):
    path, raw = setup_config(tmp_path)
    raw['agent']['transport'] = transport
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError,match='explicit local_process'):
        RunConfig.load(path)


def test_literal_driver_credentials_are_rejected_and_check_never_resolves_key(tmp_path,monkeypatch,capsys):
    path, raw = setup_config(tmp_path)
    raw['agent']['driver']['api_key_env'] = 'SELECTED_KEY'
    raw['agent']['env'] = {'SELECTED_KEY':'test-secret'}
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError,match='credentials'):
        RunConfig.load(path)
    raw['agent'].pop('env')
    path.write_text(json.dumps(raw))
    monkeypatch.setenv('SELECTED_KEY','test-secret')
    assert main([str(path),'--check']) == 0
    assert 'test-secret' not in capsys.readouterr().out
    assert not (tmp_path / 'run').exists()


def worker_settings():
    return {'image':'registry.example/agent@sha256:' + 'a'*64,
            'resources':{'cpu':8,'mem_gb':128,'disk_gb':40},
            'gate':{'listen':'tcp://0.0.0.0:0','advertise_host':'192.0.2.1'}}


def test_worker_configuration_is_explicit_and_roundtrips(tmp_path):
    path, raw = setup_config(tmp_path)
    raw['agent'].update(transport='compute_worker', worker=worker_settings())
    path.write_text(json.dumps(raw))
    config = RunConfig.load(path)
    config.check()
    assert config.agent['python'] == 'python3'
    assert config.worker['resources']['mem_gb'] == 128
    assert config.worker['tool_gate_transport'] == 'unix_relay'
    path.write_text(json.dumps(config.to_dict()))
    assert RunConfig.load(path).to_dict() == config.to_dict()
    assert not config.run_dir.exists()


def test_explicit_direct_worker_gate_and_unknown_mode(tmp_path):
    path,raw=setup_config(tmp_path)
    worker=worker_settings()
    worker['tool_gate_transport']='direct'
    raw['agent'].update(transport='compute_worker',worker=worker)
    path.write_text(json.dumps(raw))
    assert RunConfig.load(path).worker['tool_gate_transport']=='direct'
    worker['tool_gate_transport']='unsupported'
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError,match='tool_gate_transport'):RunConfig.load(path)


@pytest.mark.parametrize('change', ['image','gpu','gate','workdir','literal_gate_token','resource'])
def test_invalid_worker_settings_fail_without_resources(tmp_path, change):
    path, raw = setup_config(tmp_path)
    worker = worker_settings()
    if change == 'image': worker['image'] = 'floating:tag'
    if change == 'gpu': worker['resources']['gpu'] = 1
    if change == 'gate': worker['gate']['advertise_host'] = '127.0.0.1'
    if change == 'workdir': worker['workdir'] = '../host'
    if change == 'literal_gate_token': worker['gate']['token'] = 'secret'
    if change == 'resource': worker['resources']['cpu'] = False
    raw['agent'].update(transport='compute_worker', worker=worker)
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError): RunConfig.load(path)
    assert not (tmp_path/'run').exists()


def test_selected_task_setup_transforms_before_freeze_and_binds_before_launch(tmp_path,monkeypatch):
    from dataclasses import replace
    from rsiplat.task_setup import DefaultTaskSetup
    path, raw = setup_config(tmp_path)
    raw['agent'].update(transport='compute_worker',worker=worker_settings())
    raw['task_setup'] = {'plugin':'custom','options':{'asset':'public'}}
    path.write_text(json.dumps(raw))
    events = []
    class Setup(DefaultTaskSetup):
        evaluation_binding = 'worker_ready'
        def prepare_package(self,package):
            events.append('prepare_package')
            task = replace(package.task_spec,extra={**package.task_spec.extra,'setup_marker':'prepared'})
            return replace(package,host=replace(package.host,task_spec=task))
        def prepare_agent(self,host,package):
            events.append('prepare_agent')
            assert host._eval_broker is None
            assert host.task.extra['setup_marker'] == 'prepared'
            assert (host.run_dir/'control/authority.json').is_file()
            return host.workspace
        def bind_worker(self,host,package,compute,lease):
            events.append('bind_worker')
            from rsiplat.eval_broker import EvalBroker
            host.bind_eval_session(broker=EvalBroker.open_from_package(package,workroot=host.workspace,
                run_dir=host.run_dir/'heval',journal=host.trajectory_journal()))
            from rsiplat.eval_broker import EvalBrokerError
            with pytest.raises(EvalBrokerError, match='no eval result'):
                host._eval_broker.last_result()
        def close(self,host):
            events.append('close')
        def finalize(self,host,package,report):
            assert report['ok'] is True and report['stop'] == 'agent'
            events.append('finalize')
            return {'ok':True,'selected_protocol':'custom'}
    class Entry:
        name='custom'
        def load(self):
            events.append('load')
            return lambda asset: Setup()
    monkeypatch.setattr('rsiplat.run_config.metadata.entry_points',lambda:{'rsiplat.task_setups':[Entry()]})
    config=RunConfig.load(path)
    config.check()
    assert events == []
    def launch(host,spec,worker,*,stage_dir,on_ready):
        events.append('allocate')
        on_ready(host.host_compute(),'lease-test')
        events.append('agent')
        assert host._eval_broker is not None
        marker=json.loads((host.run_dir/'control/agent_lease_ready.json').read_text())
        assert marker=={'schema_version':'rsiplat.agent_lease_ready.v1',
                        'session_id':spec.session_id,'lease_id':'lease-test',
                        'evaluation_bound':True}
        return {'ok':True,'stop':'agent'}
    monkeypatch.setattr('rsiplat.agent_worker.run_configured_worker',launch)
    assert run_from_config(config)['ok']
    assert events == ['load','prepare_package','prepare_agent','allocate','bind_worker','agent','finalize','close']


def test_default_compute_worker_records_lease_readiness_without_task_mount(tmp_path,monkeypatch):
    path, raw = setup_config(tmp_path)
    raw['agent'].update(transport='compute_worker',worker=worker_settings())
    path.write_text(json.dumps(raw))
    def launch(host,spec,worker,*,stage_dir,on_ready):
        assert not (host.run_dir/'control/agent_lease_ready.json').exists()
        on_ready(host.host_compute(),'lease-default')
        marker=json.loads((host.run_dir/'control/agent_lease_ready.json').read_text())
        assert marker['lease_id']=='lease-default' and marker['evaluation_bound'] is True
        return {'ok':True,'stop':'agent'}
    monkeypatch.setattr('rsiplat.agent_worker.run_configured_worker',launch)
    assert run_from_config(RunConfig.load(path))['ok']


def test_setup_failure_cleans_host_and_retains_configuration(tmp_path,monkeypatch):
    from rsiplat.task_setup import DefaultTaskSetup
    path,raw=setup_config(tmp_path)
    raw['task_setup']={'plugin':'broken'}
    path.write_text(json.dumps(raw))
    closed=[]
    class Broken(DefaultTaskSetup):
        def prepare_agent(self,host,package):
            raise RuntimeError('asset failure')
        def close(self,host):
            closed.append(host)
        def finalize(self,host,package,report):
            raise AssertionError('startup failure must not run finalization')
    class Entry:
        name='broken'
        def load(self): return Broken
    monkeypatch.setattr('rsiplat.run_config.metadata.entry_points',lambda:{'rsiplat.task_setups':[Entry()]})
    with pytest.raises(RuntimeError,match='asset failure'):
        run_from_config(RunConfig.load(path))
    assert len(closed)==1
    assert (tmp_path/'run/control/run_config.json').exists()


@pytest.mark.parametrize('case',['ok','loop','missing_training','model_mismatch','baseline_mismatch'])
def test_configured_gpqa_plugin_binds_public_assets_without_eager_evaluation(tmp_path,monkeypatch,prepared,case):
    from pathlib import Path
    from rsiplat.compute.backends.local import LocalProcessBackend
    from rsiplat.task_setups.rsibench_gpqa import GpqaTaskSetup
    path, raw=setup_config(tmp_path)
    raw['run_dir']='configured-run'
    raw['package']=str(Path(__file__).resolve().parents[1]/'examples/task_packages/rsibench_gpqa_diamond')
    raw['agent'].update(transport='compute_worker',worker=worker_settings())
    original,adapter,refs,_=prepared
    model=original.artifacts.resolve(refs['model'])
    raw['task_setup']={'plugin':'rsibench-gpqa','options':{'model_source':str(model)}}
    raw['training']={'adapter_config':{'adapter':'llamafactory','version':'1.0','lease':{'image':'cpu-label','gpu':0,'cpu':1,'mem_gb':1,'timeout_s':30},
        'env':{'PYTHONPATH':'{input:fixture}'}},'assets':{'fixture':{'path':str(original.artifacts.resolve(refs['fixture'])),'sha256':refs['fixture'].sha256}},
        'model':{'path':str(model),'sha256':refs['model'].sha256},'recipe':{'stage':'sft','finetuning_type':'full','dataset':'train'},'allow_model_evolution':True}
    if case=='loop':
        script=original.artifacts.resolve(refs['fixture'])/'train.py'
        # Reimport explicit fixture code after changing it; never mutate sealed inputs.
        import shutil
        live=tmp_path/'loop-library';shutil.copytree(script.parent,live)
        script=live/'train.py'
        script.write_text(script.read_text().replace("==b'base'",'').replace("b'protocol-produced-weights'",
            "str(len(json.loads((pathlib.Path(recipe['dataset_dir'])/'train.json').read_text()))).encode()"))
        ref=original.artifacts.add_path(live)
        raw['training']['assets']['fixture']={'path':str(live),'sha256':ref.sha256}
        from rsiplat.score_backends.rsibench_gpqa_weights import GpqaWeightsScorer
        calls=[]
        def fixture_score(self,path,profile,*,baseline=False,provenance=None):
            if not baseline:assert provenance['source']=='training'
            calls.append((baseline,len(profile.items)))
            correct=10 if baseline else 10+10*int((path/'model.safetensors').read_text())
            return {item.id:item.answer if index<correct else 'INVALID' for index,item in enumerate(profile.items)}
        monkeypatch.setattr(GpqaWeightsScorer,'__call__',fixture_score)
    path.write_text(json.dumps(raw))
    class Entry:
        name='rsibench-gpqa'
        def load(self): return GpqaTaskSetup
    monkeypatch.setattr('rsiplat.run_config.metadata.entry_points',lambda:{'rsiplat.task_setups':[Entry()]})
    backend=LocalProcessBackend(tmp_path/'units')
    monkeypatch.setattr('rsiplat.compute.backends.get_backend',lambda *args,**kwargs:backend)
    launches=[]
    def launch(host,spec,worker,*,stage_dir,on_ready):
        launches.append(spec)
        assert host._eval_broker is None
        assert host.authority.to_dict()['run_intent']['evaluation']['execution_mode']=='async'
        mount=host.run_dir/'owned-test-mount';mount.mkdir()
        on_ready(SimpleNamespace(host_mount_path=lambda lease:mount,
            agent_mount_path=lambda lease:'/research/custom'),'owned-test-lease')
        view=host._eval_broker.task_view({})
        assert view['baseline']['reference_id']=='pristine_model'
        assert (mount/'self/base/config.json').is_file()
        assert host.training_action().describe()['input_contract']['data']['required_files']==['dataset_info.json']
        assert not (mount/'fixed_trainer').exists()
        assert '/research/custom' in (stage_dir/'.rsi/opening_brief.md').read_text()
        assert not (host.run_dir/'heval/baseline_receipt.json').exists()
        assert not (stage_dir/'eval').exists()
        assert 'request-final' in (stage_dir/'.rsi/opening_brief.md').read_text()
        if case=='loop':
            from rsiplat.agent_gate import AgentGateHandler
            gate=AgentGateHandler(host.agent_context().compute,gateway=host.gateway,
                training_action=host.training_action(),eval_broker=host.evaluation_session())
            def call(op,**body):
                reply=gate.handle({'op':op,**body});assert reply['ok'],reply
                return reply['result']
            assert gate.handle({'op':'lease.request','role':'train','image':'cpu-label','gpu':0,'timeout_s':30})['ok'] is False
            reference=call('eval.submit_reference',reference_id='pristine_model')
            baseline=call('eval.wait',attempt_id=reference['attempt_id'],timeout_s=10)
            assert baseline['status']=='completed'
            previous=baseline['metrics']['accuracy'];scores=[]
            for index in range(1,6):
                dataset=mount/'data'/str(index);dataset.mkdir()
                (dataset/'dataset_info.json').write_text('{"train":{"file_name":"train.json"}}')
                (dataset/'train.json').write_text(json.dumps([{'instruction':f'Synthetic round {index}; prior aggregate {previous}',
                    'output':'Independent answer'} for _ in range(index)]))
                request={'data_path':f'data/{index}','changes':{}}
                if index>1:request['base_job_id']=f'round-{index-1}'
                (mount/'request.json').write_text(json.dumps(request))
                job=f'round-{index}';call('train.submit',path='request.json',request_id=job)
                result=call('train.wait',job_id=job,timeout_s=30);assert result['state']=='completed'
                assert len(result['resource_receipts'])==1
                call('train.evaluate',job_id=job,attempt_id=f'eval-{index}',rationale=f'Agent revised data after aggregate {previous}',changed_surface='training_data')
                status=call('eval.wait',attempt_id=f'eval-{index}',timeout_s=10);assert status['status']=='completed'
                previous=call('eval.last_result')['metrics']['accuracy'];scores.append(previous)
            assert scores==[.2,.3,.4,.5,.6] and calls==[(True,100)]+[(False,100)]*5
            assert len(host.gateway._live)==5 and all(live.rec.state.terminal for live in host.gateway._live.values())
            assert call('eval.request_final',attempt_id='eval-5')['selected']
            assert host.evaluation_session().selected_attempt_id=='eval-5'
            return {'ok':True,'stop':'agent'}
        return {'ok':False,'stop':'test_transport_only'}
    monkeypatch.setattr('rsiplat.agent_worker.run_configured_worker',launch)
    if case=='missing_training':
        raw.pop('training');path.write_text(json.dumps(raw))
    elif case=='model_mismatch':
        raw['task_setup']['options']['model_source']=str(tmp_path/'other-model');path.write_text(json.dumps(raw))
    elif case=='baseline_mismatch':
        raw['training']['model']['sha256']='a'*64;path.write_text(json.dumps(raw))
        with pytest.raises(ValueError,match='baseline copy'):run_from_config(RunConfig.load(path))
        assert len(launches)==1
        assert not (tmp_path/'configured-run/control/training').exists()
        assert not (tmp_path/'configured-run/heval/baseline_receipt.json').exists()
        return
    if case not in {'ok','loop'}:
        def unexpected(*args,**kwargs):raise AssertionError('invalid service binding must precede backend construction')
        monkeypatch.setattr('rsiplat.compute.resolver.ComputeBackendResolver.create',unexpected)
        with pytest.raises(ValueError):run_from_config(RunConfig.load(path))
        assert not launches
        return
    report=run_from_config(RunConfig.load(path))
    assert report['ok'] is (case=='loop') and len(launches)==1


def test_gpqa_example_routes_every_worker_file_into_its_run(tmp_path):
    source = Path(__file__).resolve().parents[1] / 'examples/run_configs/rsibench_gpqa_worker.json'
    raw = json.loads(source.read_text(encoding='utf-8'))
    assert raw['run_dir'].startswith('/mnt/shared-storage-user/account/rsi/runs/')
    import re
    assert re.fullmatch('[0-9a-f]{64}',raw['training']['model']['sha256'])
    RunConfig.load(source)  # Published site receipt replaces the former identity placeholder.
    # Structural checks use explicit fixture values, not alleged real model identities.
    raw['training']['model']['sha256']='a'*64
    raw['package']=str((source.parent/raw['package']).resolve())
    raw['agent']['worker']['runtime_source_root']=str((source.parent/'../..').resolve())
    fixture=tmp_path/'config.json';fixture.write_text(json.dumps(raw))
    config = RunConfig.load(fixture)
    assert config.backend_options['rsi_host_root'] == str(config.run_dir)
    assert Path(config.backend_options['transfer_temp_root']) == config.run_dir / 'transfer_temp'
    assert '/rsi/source/assets/models/' in config.task_setup_options['model_source']


def test_selected_launch_file_and_controller_logs_can_bootstrap_an_empty_run(tmp_path):
    path, raw = setup_config(tmp_path)
    run = tmp_path / 'run'
    run.mkdir()
    raw['run_dir'] = str(run)
    launch = run / 'launch.json'
    launch.write_text(json.dumps(raw), encoding='utf-8')
    for name in ('controller.stdout.log', 'controller.stderr.log'):
        (run / name).write_text('', encoding='utf-8')
    selected = RunConfig.load(launch)
    assert _initial_run_dir_available(selected)
    assert selected.source_path == launch
    # The original external config cannot adopt this directory after it has
    # been prepared for a different launch entrypoint.
    assert not _initial_run_dir_available(RunConfig.load(path))
    (run / 'ledger.jsonl').write_text('prior-run\n', encoding='utf-8')
    assert not _initial_run_dir_available(selected)


def test_only_explicit_plugin_selection_is_imported(tmp_path,monkeypatch):
    path, raw = setup_config(tmp_path)
    called = []
    class Entry:
        group = 'rsiplat.adapters'
        value = 'example:factory'
        def __init__(self,name): self.name=name
        def load(self):
            called.append(self.name)
            return lambda **kwargs: None
    monkeypatch.setattr('rsiplat.run_config.metadata.entry_points',lambda:{'rsiplat.adapters':[Entry('evaluation/selected'),Entry('evaluation/unselected')]})
    raw['plugins'] = {'adapters':['evaluation/selected']}
    path.write_text(json.dumps(raw))
    config = RunConfig.load(path)
    config.check()
    assert called == []
    monkeypatch.setattr('rsiplat.run_config.run_agent_process',lambda host,spec:{'ok':True,'stop':'agent'})
    run_from_config(config)
    assert called == ['evaluation/selected']


def test_missing_or_ambiguous_plugin_fails_before_import(tmp_path,monkeypatch):
    path, raw = setup_config(tmp_path)
    raw['plugins']={'compute':['my-cluster']}
    raw['compute']['backend']='my-cluster'
    path.write_text(json.dumps(raw))
    monkeypatch.setattr('rsiplat.run_config.metadata.entry_points',lambda:{})
    with pytest.raises(ValueError,match='exactly one'):
        RunConfig.load(path).check()
    assert not (tmp_path / 'run').exists()
