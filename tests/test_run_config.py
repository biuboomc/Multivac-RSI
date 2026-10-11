"""Configured startup checks; scripted transport is not Agent-autonomy proof."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import make_task
from rsiplat.compute.lease import Requester
from rsiplat.run_config import RunConfig, _initial_run_dir_available, main, run_from_config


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


def test_configured_gpqa_plugin_binds_public_assets_without_eager_evaluation(tmp_path,monkeypatch):
    from pathlib import Path
    from rsiplat.compute.backends.local import LocalProcessBackend
    from rsiplat.task_setups.rsibench_gpqa import GpqaTaskSetup
    path, raw=setup_config(tmp_path)
    raw['package']=str(Path(__file__).resolve().parents[1]/'examples/task_packages/rsibench_gpqa_diamond')
    raw['agent'].update(transport='compute_worker',worker=worker_settings())
    model=tmp_path/'model'
    model.mkdir()
    (model/'config.json').write_text('{}')
    raw['task_setup']={'plugin':'rsibench-gpqa','options':{'model_source':str(model)}}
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
        assert '/research/custom' in (stage_dir/'.rsi/opening_brief.md').read_text()
        assert not (host.run_dir/'heval/baseline_receipt.json').exists()
        assert not (stage_dir/'eval').exists()
        assert 'request-final' in (stage_dir/'.rsi/opening_brief.md').read_text()
        return {'ok':False,'stop':'test_transport_only'}
    monkeypatch.setattr('rsiplat.agent_worker.run_configured_worker',launch)
    report=run_from_config(RunConfig.load(path))
    assert report['ok'] is False and len(launches)==1


def test_gpqa_example_routes_every_worker_file_into_its_run():
    source = Path(__file__).resolve().parents[1] / 'examples/run_configs/rsibench_gpqa_worker.json'
    raw = json.loads(source.read_text(encoding='utf-8'))
    assert raw['run_dir'].startswith('/mnt/shared-storage-user/account/rsi/runs/')
    config = RunConfig.load(source)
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
