"""Configured startup checks; scripted transport is not Agent-autonomy proof."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import make_task
from multivac_rsi.compute.lease import Requester
from multivac_rsi.run_config import RunConfig, _initial_run_dir_available, main, run_from_config
from test_configured_training import prepared


def setup_config(tmp_path):
    package = tmp_path / 'package'
    package.mkdir()
    make_task(strict=False, train_gpu=0).save(package / 'task.json')
    script = tmp_path / 'evaluate.py'
    script.write_text("import json,sys; json.dump({'metrics':{'score':0.75}},open(sys.argv[1],'w'))", encoding='utf-8')
    manifest = {'schema_version':'1.0.0','task_spec':'task.json','opening_brief_text':'Improve a code candidate using evaluation feedback.',
                'evaluation_config':{'config_id':'configured','benchmark':'command-contract','ownership':'agent_owned',
                    'targets':[{'id':'main','adapter':'command','backend_api_version':'multivac_rsi.evaluation_backend.v1',
                        'modality':'agent','suite':'command-contract','candidate_kind':'code','feedback':'aggregate',
                        'metrics':[{'id':'score','direction':'maximize'}],
                        'evaluator_runtime':{'fingerprint':'test@sha256:command','command':[sys.executable,str(script),'{receipt}']}}]}}
    (package / 'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
    raw = {'schema_version':'multivac_rsi.run_config.v1','package':'package','run_dir':'run',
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
    monkeypatch.setattr('multivac_rsi.plugin_reference.metadata.entry_points',
                        lambda: {'multivac_rsi.task_setups': [Entry()]})
    def create(*args, **kwargs):
        raise AssertionError('invalid config must not construct compute backends')
    monkeypatch.setattr('multivac_rsi.compute.resolver.ComputeBackendResolver.create', create)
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
    monkeypatch.setattr('multivac_rsi.plugin_reference.metadata.entry_points',
                        lambda: {'multivac_rsi.task_setups': [Entry()]})
    assert main([str(path), '--check']) == 0
    assert not imports
    assert main([str(path), '--check-plugins']) == 0
    assert imports == ['user-task']
    assert 'plugin_configuration_check' in capsys.readouterr().out
    assert not (tmp_path/'run').exists()


def test_task_backend_contract_rejects_before_host_or_worker(tmp_path,monkeypatch):
    from multivac_rsi.task_setup import DefaultTaskSetup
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
    monkeypatch.setattr('multivac_rsi.plugin_reference.metadata.entry_points',lambda:{'multivac_rsi.task_setups':[entry]})
    monkeypatch.setattr('multivac_rsi.host.Host.from_task_package',lambda *a,**k:pytest.fail('cannot create Host'))
    monkeypatch.setattr('multivac_rsi.run_config.run_agent_process',lambda *a,**k:pytest.fail('cannot launch worker'))
    with pytest.raises(ValueError,match='original execution attachment'):run_from_config(RunConfig.load(path))
    assert calls==['validate','close']


@pytest.mark.parametrize('label', ['task_setup', 'driver_service'])
def test_factory_option_checks_accept_user_factories_and_reject_positional_only(label):
    from multivac_rsi.run_config import _load_configured_factory
    def user_factory(required, /): pass
    entry = SimpleNamespace(load=lambda: user_factory)
    with pytest.raises(ValueError, match='options do not match factory'):
        _load_configured_factory(entry, {'required': 'value'}, label)
    def extensible_factory(*, asset, **extensions): pass
    entry = SimpleNamespace(load=lambda: extensible_factory)
    assert _load_configured_factory(entry, {'asset': 'path', 'user_extension': True}, label) is extensible_factory


def test_driver_failure_drains_authorized_evaluator_before_plugin_resources_close(tmp_path,monkeypatch):
    import threading
    from multivac_rsi.adapters import AdapterRegistry,EvaluationReceipt
    from multivac_rsi.evaluation_backend import EvaluationCapabilities,ThreadedEvaluationBackend
    from multivac_rsi.host import Host
    from multivac_rsi.task_setup import DefaultTaskSetup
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
    monkeypatch.setattr('multivac_rsi.plugin_reference.metadata.entry_points',
        lambda:{'multivac_rsi.task_setups':[Entry()]})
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
    monkeypatch.setattr('multivac_rsi.run_config.run_agent_process',launch)
    original_stop=Host.stop_unstarted_research
    def finish_external_execution(host):
        # The controller first waits for running evaluations once the Agent session ends.
        release.set()
        return original_stop(host,poll_s=.05)
    monkeypatch.setattr(Host,'stop_unstarted_research',finish_external_execution)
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
    monkeypatch.setattr('multivac_rsi.run_config.run_agent_process', failed_launch)
    config = RunConfig.load(path)
    with pytest.raises(ValueError, match=secret):
        run_from_config(config)
    diagnostic_path = tmp_path / 'run/control/runtime_failure.json'
    text = diagnostic_path.read_text()
    diagnostic = json.loads(text)
    assert diagnostic['schema_version'] == 'multivac_rsi.run_failure.v1'
    assert diagnostic['error_type'] == 'ValueError'
    assert diagnostic['worker_ready'] is False
    assert all(set(frame) == {'module', 'function', 'line'} for frame in diagnostic['failure_frames'])
    assert secret not in text
    with pytest.raises(ValueError, match='prior state'):
        run_from_config(config)
    assert diagnostic_path.read_text() == text


def test_a_structural_failure_names_what_was_missing_without_a_message(tmp_path, monkeypatch):
    """What failed, from the exception's structure rather than from its message.

    ``error_type`` plus a line number is not enough to act on:
    ac001-val-ai4ai-double-20261109a died with ``AttributeError`` at
    ``rjob_rlaunch.exec:1182`` and a class name at a line separates a misspelled
    field from a frozen-dataclass assignment from a missing import not at all.
    The interpreter sets ``name`` and ``obj`` on this exception from the code
    that raised, so the two facts that identify it are available without
    reading ``str(error)`` at all -- which is why the value-free property
    survives rather than being traded away for readability.
    """
    path, _ = setup_config(tmp_path)

    class ConfinedSshChannel:
        pass

    def failed_launch(host, spec):
        ConfinedSshChannel().target

    monkeypatch.setattr('multivac_rsi.run_config.run_agent_process', failed_launch)
    with pytest.raises(AttributeError):
        run_from_config(RunConfig.load(path))
    diagnostic = json.loads((tmp_path / 'run/control/runtime_failure.json')
                            .read_text())
    assert diagnostic['error_type'] == 'AttributeError'
    assert diagnostic['failed_name'] == 'target'
    assert diagnostic['failed_name_on'] == 'ConfinedSshChannel', (
        "the two facts that say which attribute on what, which is the whole "
        "diagnosis the frames alone could not give")


def test_a_hand_raised_message_contributes_nothing_to_the_diagnostics(tmp_path, monkeypatch):
    """The structure is read, never the message -- so a raised secret is absent.

    ``AttributeError('<secret>')`` leaves ``name`` and ``obj`` as None, because
    the interpreter sets them and this one was not raised by a lookup. The same
    exception class that carries a diagnosis when the interpreter raised it
    carries nothing when the message is the only thing in it, which is the
    property: a message the platform cannot vouch for is not recorded whatever
    class it arrives in.
    """
    path, _ = setup_config(tmp_path)
    secret = 'credential-value-that-must-never-be-exported'

    def failed_launch(host, spec):
        raise AttributeError(secret)

    monkeypatch.setattr('multivac_rsi.run_config.run_agent_process', failed_launch)
    with pytest.raises(AttributeError, match=secret):
        run_from_config(RunConfig.load(path))
    text = (tmp_path / 'run/control/runtime_failure.json').read_text()
    assert secret not in text
    diagnostic = json.loads(text)
    assert diagnostic['error_type'] == 'AttributeError'
    assert 'failed_name' not in diagnostic and 'failed_name_on' not in diagnostic


def test_a_structural_name_that_is_not_an_identifier_is_dropped():
    """``name`` is an identifier out of the source, or it is not recorded.

    An ``ImportError`` is the one whose ``name`` a caller can set freely, and
    ``path`` is deliberately never read at all: a filesystem path is the
    deployment's own layout, which is exactly a site value.
    """
    from multivac_rsi.run_config import _failure_detail

    assert _failure_detail(ValueError('anything at all')) == {}
    assert _failure_detail(ImportError('x', name='multivac_rsi.compute')) == {}
    assert _failure_detail(ImportError('x', name='gateway')) == {'failed_name': 'gateway'}
    assert _failure_detail(ImportError('x', name='g' * 65)) == {}
    assert _failure_detail(
        ImportError('x', name='gateway', path='/mnt/site/path/mod.py')
    ) == {'failed_name': 'gateway'}


def test_diagnostic_write_failure_preserves_primary_error_and_cleanup(tmp_path, monkeypatch):
    from multivac_rsi.host import Host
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
    monkeypatch.setattr('multivac_rsi.run_config.run_agent_process', failed_launch)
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
    monkeypatch.setattr('multivac_rsi.run_config.run_agent_process',launch)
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
    from multivac_rsi.task_setup import DefaultTaskSetup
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
            from multivac_rsi.eval_broker import EvalBroker
            host.bind_eval_session(broker=EvalBroker.open_from_package(package,workroot=host.workspace,
                run_dir=host.run_dir/'heval',journal=host.trajectory_journal()))
            from multivac_rsi.eval_broker import EvalBrokerError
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
    monkeypatch.setattr('multivac_rsi.plugin_reference.metadata.entry_points',lambda:{'multivac_rsi.task_setups':[Entry()]})
    config=RunConfig.load(path)
    config.check()
    assert events == []
    def launch(host,spec,worker,*,stage_dir,on_ready,finalize_context=None):
        events.append('allocate')
        on_ready(host.host_compute(),'lease-test')
        events.append('agent')
        assert host._eval_broker is not None
        marker=json.loads((host.run_dir/'control/agent_lease_ready.json').read_text())
        assert marker=={'schema_version':'multivac_rsi.agent_lease_ready.v1',
                        'session_id':spec.session_id,'lease_id':'lease-test',
                        'evaluation_bound':True}
        return {'ok':True,'stop':'agent'}
    monkeypatch.setattr('multivac_rsi.agent_worker.run_configured_worker',launch)
    assert run_from_config(config)['ok']
    assert events == ['load','prepare_package','prepare_agent','allocate','bind_worker','agent','finalize','close']


def test_default_compute_worker_records_lease_readiness_without_task_mount(tmp_path,monkeypatch):
    path, raw = setup_config(tmp_path)
    raw['agent'].update(transport='compute_worker',worker=worker_settings())
    path.write_text(json.dumps(raw))
    def launch(host,spec,worker,*,stage_dir,on_ready,finalize_context=None):
        assert not (host.run_dir/'control/agent_lease_ready.json').exists()
        on_ready(host.host_compute(),'lease-default')
        marker=json.loads((host.run_dir/'control/agent_lease_ready.json').read_text())
        assert marker['lease_id']=='lease-default' and marker['evaluation_bound'] is True
        return {'ok':True,'stop':'agent'}
    monkeypatch.setattr('multivac_rsi.agent_worker.run_configured_worker',launch)
    assert run_from_config(RunConfig.load(path))['ok']


def test_setup_failure_cleans_host_and_retains_configuration(tmp_path,monkeypatch):
    from multivac_rsi.task_setup import DefaultTaskSetup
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
    monkeypatch.setattr('multivac_rsi.plugin_reference.metadata.entry_points',lambda:{'multivac_rsi.task_setups':[Entry()]})
    with pytest.raises(RuntimeError,match='asset failure'):
        run_from_config(RunConfig.load(path))
    assert len(closed)==1
    assert (tmp_path/'run/control/run_config.json').exists()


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
        group = 'multivac_rsi.adapters'
        value = 'example:factory'
        def __init__(self,name): self.name=name
        def load(self):
            called.append(self.name)
            return lambda **kwargs: None
    monkeypatch.setattr('multivac_rsi.plugin_reference.metadata.entry_points',lambda:{'multivac_rsi.adapters':[Entry('evaluation/selected'),Entry('evaluation/unselected')]})
    raw['plugins'] = {'adapters':['evaluation/selected']}
    path.write_text(json.dumps(raw))
    config = RunConfig.load(path)
    config.check()
    assert called == []
    monkeypatch.setattr('multivac_rsi.run_config.run_agent_process',lambda host,spec:{'ok':True,'stop':'agent'})
    run_from_config(config)
    assert called == ['evaluation/selected']


def test_missing_or_ambiguous_plugin_fails_before_import(tmp_path,monkeypatch):
    path, raw = setup_config(tmp_path)
    raw['plugins']={'compute':['my-cluster']}
    raw['compute']['backend']='my-cluster'
    path.write_text(json.dumps(raw))
    monkeypatch.setattr('multivac_rsi.plugin_reference.metadata.entry_points',lambda:{})
    with pytest.raises(ValueError,match='exactly one'):
        RunConfig.load(path).check()
    assert not (tmp_path / 'run').exists()


# ------------------------------------------------- the loop a run config carries
def _rest(declared):
    """The positions `declared` does not name, declared deliberately empty.

    ``loop.positions`` is total, so this is what a configuration that only
    cares about one position still has to say about the other five.
    """
    from multivac_rsi.loop_structure import CYCLE_ORDER, FRAMEWORK_OWNED_POSITION

    return {position.value: (
                {'framework': 'the harness evaluates the candidate'}
                if position is FRAMEWORK_OWNED_POSITION
                else {'nobody': 'this configuration schedules nothing here'})
            for position in CYCLE_ORDER if position.value not in declared}


def _loop(positions=None, **extra):
    raw = {'schema_version': 'multivac_rsi.loop_structure.v1'}
    if positions is not None:
        raw['positions'] = {**positions, **_rest(positions)}
    raw.update(extra)
    return raw


def _mutate(**extra):
    return {'name': 'mutate', 'plugin': 'mutate = package:ops:mutate.run', **extra}


def test_a_configured_run_can_declare_loop_positions(tmp_path):
    """Until the top-level field list was opened only an algorithm package could
    declare positions, so the mechanism was unreachable from an ordinary run."""
    path, raw = setup_config(tmp_path)
    raw['loop'] = _loop({'change': [_mutate(outputs=['candidate'])],
                         'experiment->observe': [
                             {'name': 'gate', 'plugin': 'gate = package:ops:absorb.gate',
                              'inputs': ['candidate'], 'outputs': ['gate']}]})
    path.write_text(json.dumps(raw), encoding='utf-8')
    config = RunConfig.load(path)
    structure = config.loop_structure()
    assert not structure.is_agent_driven
    assert [p.value for p in structure.filled()] == ['change', 'experiment->observe']
    assert structure.at('change')[0].name == 'mutate'
    # The round trip keeps it, so a frozen launch.json replays the same loop.
    path.write_text(json.dumps(config.to_dict()), encoding='utf-8')
    assert RunConfig.load(path).loop_structure().to_dict() == structure.to_dict()


def test_a_run_config_without_a_loop_is_still_agent_driven(tmp_path):
    """A missing `loop` block is a declaration, not an omission inside one.

    `loop.positions` is total, but a configuration with no `loop` at all is not
    refused -- 54 of the 58 committed run configurations have none. It resolves
    to `all_free()`, which *states* that the Agent drives every operator
    position instead of leaving it to be inferred from the absence of a block.
    `is_agent_driven` is unchanged, which is what the host reads.
    """
    from multivac_rsi.loop_structure import FRAMEWORK_OWNED_POSITION, LoopStructure

    path, raw = setup_config(tmp_path)
    config = RunConfig.load(path)
    assert config.loop == {}
    assert 'loop' not in config.to_dict()
    structure = config.loop_structure()
    assert structure == LoopStructure.all_free()
    assert structure.is_agent_driven
    assert structure.is_total
    assert structure.agent_drives('observe')
    assert not structure.agent_drives(FRAMEWORK_OWNED_POSITION)


def test_a_configured_loop_may_name_stages_instead_of_positions(tmp_path):
    """The stage vocabulary stays one translation: the loaded config holds
    positions, because that is what from_stages produced."""
    path, raw = setup_config(tmp_path)
    raw['loop'] = {'schema_version': 'multivac_rsi.loop_structure.v1',
                   'stages': {'select': [{'name': 'select',
                                          'plugin': 'select = package:ops:select.greedy',
                                          'outputs': ['parents']}],
                              'mutate': [_mutate(inputs=['parents'], outputs=['candidate'])]},
                   'positions': _rest({'observe', 'change'})}
    path.write_text(json.dumps(raw), encoding='utf-8')
    from multivac_rsi.loop_structure import CYCLE_ORDER

    config = RunConfig.load(path)
    stored = config.to_dict()['loop']['positions']
    # All six, because the declaration is total and the two vocabularies merge
    # into the one that has a name for every position.
    assert list(stored) == [p.value for p in CYCLE_ORDER]
    assert [name for name, row in stored.items() if isinstance(row, list)] == [
        'observe', 'change']
    assert 'stages' not in config.to_dict()['loop']


@pytest.mark.parametrize('loop,message', [
    ({'schema_version': 'multivac_rsi.loop_structure.v1',
      'positions': {'change': [{'name': 'mutate', 'plugin': 'p = package:ops:m.run'}]},
      'stages': {'mutate': []}}, 'by position or by stage'),
    (_loop({'observe': [{'name': 'analyze', 'plugin': 'a = package:ops:a.run',
                         'inputs': ['rollout'], 'outputs': ['observation']},
                        {'name': 'rollout', 'plugin': 'r = package:ops:r.run',
                         'outputs': ['rollout']}]}),
     'later in the same lap'),
    (_loop({'deploy': []}), 'unknown loop position'),
    (_loop({'change': [{'name': 'mutate', 'plugin': 'p = package:ops:m.run',
                        'retries': 3}]}), 'declares what nothing reads'),
])
def test_a_loop_a_run_cannot_execute_fails_the_configuration(tmp_path, loop, message):
    """The refusal is at load, not at check: a configuration that schedules an
    analysis before the evidence it reads must not produce a run at all."""
    path, raw = setup_config(tmp_path)
    raw['loop'] = loop
    path.write_text(json.dumps(raw), encoding='utf-8')
    with pytest.raises(ValueError, match=message):
        RunConfig.load(path)


def test_check_resolves_the_loops_operations_with_the_other_selections(tmp_path, monkeypatch):
    """An operation whose code nobody can find must fail before a run starts."""
    from multivac_rsi.loop_runner import OPERATION_GROUP
    path, raw = setup_config(tmp_path)
    raw['loop'] = {'schema_version': 'multivac_rsi.loop_structure.v1',
                   'positions': {'change': [{'name': 'mutate',
                                             'plugin': 'mutate = package:ops.py:run',
                                             'outputs': ['candidate']}],
                                 **_rest({'change'})}}
    path.write_text(json.dumps(raw), encoding='utf-8')
    config = RunConfig.load(path)
    with pytest.raises(ValueError, match='mutate'):
        config.check()
    (config.package / 'ops.py').write_text('def run(ctx):\n    return {}\n', encoding='utf-8')
    monkeypatch.setattr('multivac_rsi.plugin_reference.metadata.entry_points', lambda: {})
    assert config.check() is not None
    from multivac_rsi.loop_runner import resolve_operations
    assert sorted(resolve_operations(config.loop_structure(),
                                     package_root=config.package)) == ['mutate']
    assert OPERATION_GROUP == 'multivac_rsi.loop_operations'


def test_a_configuration_failure_reports_where_and_why_with_real_secrets_redacted(tmp_path, monkeypatch, capsys):
    """The swallowed exception left an operator a sentence that named nothing.

    A configuration check fails before a run directory exists, so
    ``control/runtime_failure.json`` and its ``failure_frames`` are never
    written, and the launcher's ``controller.log`` held a type and one generic
    sentence. Four launches went into one such failure and it was misdiagnosed
    three times; AIME26 run b's log never said which credential was missing.

    The frames carry a module, a function and a line. The concrete text is now
    reported too (``error``), because platform code wrote it -- here
    ``plugin_reference.resolve`` naming the selection nobody registered, which
    is the diagnosis -- and every real secret value the controller holds is
    removed from it first (``multivac_rsi.failure_text``). The selected name stands
    in for a credential the configuration echoed: its value is also the value
    of a ``*_TOKEN`` variable, so it is redacted, by value.
    """
    path, raw = setup_config(tmp_path)
    secret = 'credential-value-that-must-never-be-exported'
    monkeypatch.setenv('SOME_SERVICE_TOKEN', secret)
    raw['task_setup'] = {'plugin': secret, 'options': {}}
    path.write_text(json.dumps(raw))
    # No distribution metadata at all: exactly what a git-archive snapshot
    # without src/multivac_rsi.egg-info gives the controller.
    monkeypatch.setattr('multivac_rsi.plugin_reference.metadata.entry_points', lambda: {})
    assert main([str(path)]) == 2
    printed = capsys.readouterr().out
    report = json.loads(printed)
    assert report == {'ok': False, 'error_type': 'ValueError',
                      'failure_frames': report['failure_frames'],
                      # A ValueError carried no status; the key is present and
                      # null so a reader never has to tell "no status" from
                      # "this report predates the field".
                      'http_status': None,
                      'error': 'plugin selection requires exactly one multivac_rsi.task_setups:[REDACTED]; found 0 '
                               '(nothing installed in multivac_rsi.task_setups has that name)',
                      'error_raised_in': 'multivac_rsi.plugin_reference',
                      'message': 'configuration or run startup failed; inspect the selected '
                                 'configuration and retained run evidence'}
    assert all(set(frame) == {'module', 'function', 'line'} for frame in report['failure_frames'])
    modules = [frame['module'] for frame in report['failure_frames']]
    assert 'multivac_rsi.run_config' in modules and modules[-1] == 'multivac_rsi.plugin_reference'
    assert [frame['function'] for frame in report['failure_frames']][-2:] == ['_selected_entries', 'resolve']
    assert all(isinstance(frame['line'], int) for frame in report['failure_frames'])
    assert secret not in printed


def test_frames_in_the_module_run_as_main_are_named_rather_than_dropped():
    """The controller is ``python -m multivac_rsi.run_config``, so this file is __main__.

    A name-prefix test dropped every frame in it, which is every frame that
    says which check refused. Measured against a real snapshot with no
    entry-point metadata, the report named ``plugin_reference.resolve`` and its
    immediate caller and nothing else -- the module doing the selecting was
    missing from its own diagnostic.
    """
    import multivac_rsi.run_config as module_under_test
    from multivac_rsi.run_config import _failure_frames, _platform_module

    class Frame:
        def __init__(self, globals_):
            self.f_globals = globals_

    here = module_under_test.__file__
    assert _platform_module(Frame({"__name__": "__main__", "__file__": here})) == "multivac_rsi.run_config"
    package = str(Path(here).parent / "__init__.py")
    assert _platform_module(Frame({"__name__": "__main__", "__file__": package})) == "multivac_rsi"
    # Anything outside the package stays out, however it was run.
    assert _platform_module(Frame({"__name__": "__main__", "__file__": __file__})) is None
    assert _platform_module(Frame({"__name__": "json.decoder"})) is None
    try:
        raise ValueError("x")
    except ValueError as error:
        assert _failure_frames(error) == []


def test_package_carried_plugin_frames_reach_the_diagnostic():
    """The prefix was restated and restated wrongly, so these frames were dropped.

    ``run_config`` filtered platform frames on ``_multivac_rsi_plugin_`` while
    ``plugin_reference`` names those modules ``multivac_rsi_task_package_``, so a
    failure inside a plugin the task package carries contributed no frame to
    any diagnostic ever written. The prefix now comes from the one module that
    defines it.
    """
    from multivac_rsi.plugin_reference import MODULE_PREFIX
    from multivac_rsi.run_config import _failure_frames
    source = compile('def boom():\n    raise ValueError("x")\n', '<pkgplugin>', 'exec')
    namespace = {'__name__': MODULE_PREFIX + 'fixture_0123456789ab'}
    exec(source, namespace)
    try:
        namespace['boom']()
    except ValueError as error:
        frames = _failure_frames(error)
    assert frames == [{'module': MODULE_PREFIX + 'fixture_0123456789ab',
                       'function': 'boom', 'line': 2}]


def test_static_check_refuses_a_budget_override_that_raises_the_package(tmp_path):
    """v02acc-b4: --check-only accepted wall_s 999999 because check() never looked."""
    from multivac_rsi.task_package import load_task_package
    path, raw = setup_config(tmp_path)
    packaged = load_task_package(tmp_path / 'package').task_spec.budget.wall_s
    raw['task_setup'] = {'plugin': 'user-task', 'options': {'overrides': {'budget': {'wall_s': packaged + 1}}}}
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match='wall_s: the task package allows'):
        RunConfig.load(path).check()


def test_static_check_refuses_evaluation_options_the_plugin_cannot_take():
    """v02bfix-a3-20261112b: check_ok true, then TypeError at controller start."""
    from multivac_rsi.run_config import _check_task_evaluation_options
    with pytest.raises(ValueError, match="evaluator_compute"):
        _check_task_evaluation_options({"evaluation": {"plugin": "layer", "options": {
            "base_config": "x.json", "evaluator_compute": {"options": {}}}}})
    _check_task_evaluation_options({"evaluation": {"plugin": "layer", "options": {"base_config": "x.json"}}})


def test_a_layered_childs_carved_budget_is_not_held_to_its_package(tmp_path):
    """v02bfix-a3-20261113a: the parent's carve (wall_s 259200) was refused for the
    epfl child (package 172800); the carve is bounded by the parent's own budget."""
    from multivac_rsi.task_package import load_task_package
    path, raw = setup_config(tmp_path)
    packaged = load_task_package(tmp_path / 'package').task_spec.budget.wall_s
    raw['task_setup'] = {'plugin': 'user-task', 'options': {'overrides': {'budget': {'wall_s': packaged + 1}}}}
    path.write_text(json.dumps(raw))
    config = RunConfig.load(path)
    with pytest.raises(ValueError, match='wall_s: the task package allows'):
        config.check()
    object.__setattr__(config, 'child_control', {'child_id': 'l001'})
    try:
        config.check()
    except ValueError as error:
        assert 'task package allows' not in str(error)
    except Exception:
        pass


class _AgentReached(Exception):
    """Raised by the stubbed Agent process: startup finished and let it run."""


def test_a_packages_tracked_service_execution_is_refused_with_what_the_backend_lacks(tmp_path, monkeypatch):
    """The startup refusal has to say which role and what the backend lacks.

    That a package asking for tracked commands is refused before anything is
    leased is older than this test: ``Host.create`` checks both roles against
    the backend as it builds (host.py:126-133). What it does not do is say
    anything an operator can act on -- not the role, not the backend, not what
    is missing -- and it duplicates the check that
    ``ServiceExecutionPolicy.validate_backend`` exists to perform, so the two
    can drift apart. This pins the diagnosis on the launch path.

    Both launches below are the same run on the same ``local-process`` backend
    (``tracked_executions=False``, no ``begin_execution``); the only difference
    is the package task spec. So the second launch proves the refusal comes
    from the declared mode and not from anything around it, and the first
    proves a package that declares no mode still reaches its Agent.
    """
    from dataclasses import replace
    path, raw = setup_config(tmp_path)

    def reached(host, spec):
        raise _AgentReached("the Agent process was started")

    monkeypatch.setattr("multivac_rsi.run_config.run_agent_process", reached)
    with pytest.raises(_AgentReached):
        run_from_config(RunConfig.load(path))

    task = make_task(strict=False, train_gpu=0)
    replace(task, extra={**task.extra, "service_execution": {"train": {"mode": "tracked"}}}).save(
        tmp_path / "package" / "task.json")
    raw["run_dir"] = "run-tracked"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError) as refusal:
        run_from_config(RunConfig.load(path))
    message = str(refusal.value)
    # Which task, which role, what the backend is, what it lacks, and the
    # cause an operator can act on.
    assert "service_execution.train" in message and "tracked" in message
    assert "local-process" in message and "tracked_executions=False" in message
    assert "begin_execution" in message and "detached tracking" in message
    assert "task " + make_task(strict=False, train_gpu=0).task_id + " declares" in message
# ------------------------------- a fault in the file the operator named is reported
def test_a_configuration_with_a_syntax_error_says_where_and_what(tmp_path, capsys):
    """`--check` reported `JSONDecodeError` and two frames, and nothing else.

    Not which file, not which line, not what the parser objected to -- for a
    fault in the text the operator had just typed, which was knowable in full.
    """
    from multivac_rsi.run_config import main

    path = tmp_path / "trailing-comma.json"
    path.write_text('{\n  "schema_version": "multivac_rsi.run_config.v1",\n'
                    '  "package": "package",\n}\n', encoding="utf-8")
    assert main([str(path), "--check"]) == 2
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert report["ok"] is False and report["error_type"] == "JSONDecodeError"
    where = report["json_error"]
    assert where["line"] == 4 and where["column"] == 1
    assert "Expecting property name" in where["reason"]
    # A JSONDecodeError does not say which file it was reading, so the inputs
    # this invocation was given are listed beside it.
    assert where["inputs"] == [str(path)]
    # Facts about the file's shape; never a line out of its content.
    assert "schema_version" not in json.dumps(report)


@pytest.mark.parametrize("make, errno_, text", [
    (lambda root: root / "absent.json", 2, "No such file"),
    (lambda root: root, 21, "Is a directory"),
])
def test_a_configuration_that_cannot_be_read_says_which_path_and_why(tmp_path, capsys, make,
                                                                     errno_, text):
    """A mistyped path said `FileNotFoundError` at run_config.load:174 and no more."""
    from multivac_rsi.run_config import main

    path = make(tmp_path)
    assert main([str(path), "--check"]) == 2
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert report["io_error"]["errno"] == errno_
    assert text in report["io_error"]["strerror"]
    # The path is reported because the command line named it.
    assert report["io_error"]["path"] == str(path)


def test_a_path_the_command_line_did_not_name_is_not_reported(tmp_path):
    """`ImportError.path` is withheld because a deployment's layout is a site value.

    The same argument applies here, so ``filename`` is reported only when it is
    one of the paths this invocation was given; an OSError raised from inside a
    deployment contributes its errno and nothing that could be a value.
    """
    from multivac_rsi.run_config import _reading_failure

    class _Args:
        config = tmp_path / "named.json"
        overlay = None
        resume = None

    named = FileNotFoundError(2, "No such file or directory", str(_Args.config))
    assert _reading_failure(named, _Args())["io_error"]["path"] == str(_Args.config)

    inside = PermissionError(13, "Permission denied", "/some/deployment/layout/secretish")
    reported = _reading_failure(inside, _Args())["io_error"]
    assert reported == {"errno": 13, "strerror": "Permission denied"}
    assert "path" not in reported


# ---------------------------------------- which engine a configuration selected
def test_a_check_says_which_harness_the_configuration_selected(tmp_path, capsys):
    """The Agent is a harness and a model; the report named only the model.

    Which engine a run had selected was in neither the check report nor the
    launch summary built from it, so a finished launch could not be read back
    for the half of the Agent that decides how it is driven.
    """
    from multivac_rsi.run_config import main

    path, raw = setup_config(tmp_path)
    assert main([str(path), "--check"]) == 0
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert report["harness"] == "dsh" == raw["agent"]["harness"]
    assert report["driver"]["model"] == "controller"      # the other half, as before

    # Another engine, with the protocol that engine speaks -- which is itself
    # checked, so this cannot be done by changing the harness alone.
    raw["agent"]["harness"] = "codex"
    raw["agent"]["driver"].update(api_protocol="responses",
                                  output_limit_parameter="max_output_tokens")
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert main([str(path), "--check"]) == 0
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert report["harness"] == "codex"


def test_an_omitted_harness_is_refused_rather_than_defaulted(tmp_path, capsys):
    """Measured, because the audit read it the other way.

    `run_config.py` and `task_evaluations/layer.py` both read
    `config.agent.get("harness", "dsh")`, which reads as an omitted engine
    quietly becoming dsh -- the engine whose runtime wheel is the one an
    outsider cannot install. It does not: `AgentProcessSpec.__post_init__`
    refuses an empty or `stub` harness, so load fails before either default is
    reached. This pins that, so a default appearing in the resolved path would
    be caught here rather than inferred from a line of code again.
    """
    from multivac_rsi.run_config import main

    path, raw = setup_config(tmp_path)
    del raw["agent"]["harness"]
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert main([str(path), "--check"]) == 2
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert report["ok"] is False
    assert report["error"] == "autonomous runs require an actual Agent harness"
    assert "harness" not in report


# ------------------------- a run that cannot summarise itself says so and exits so
def _unheld_run(tmp_path):
    """A run directory with the records a result is derived from, claimed by nobody."""
    run = tmp_path / "run"
    (run / "control").mkdir(parents=True)
    return run


def test_a_summary_that_could_not_be_written_reaches_the_last_line_and_the_exit_status(
        tmp_path, monkeypatch, capsys):
    """`_record_run_result` swallowed the write and `main` printed `ok: true`.

    The run's summary is written in the run's own `finally`, after the report
    `main` prints has been built, so the news had nowhere to go: the last line
    a reader saw said the run was fine, and `control/result.json` -- the file
    every reader of a finished run starts from -- was not there.
    """
    from multivac_rsi import run_config

    run = _unheld_run(tmp_path)

    class Config:
        run_dir = run

    monkeypatch.setattr(run_config.RunConfig, "load", classmethod(lambda cls, path, overlay=None: Config()))
    monkeypatch.setattr(run_config, "_install_stop_signals", lambda: None)
    monkeypatch.setattr(run_config, "_ownership_limits", lambda config: None)

    def fails_to_write(run_dir, result, destination=None):
        raise OSError(28, "No space left on device", str(run_dir / "control/result.json"))

    monkeypatch.setattr("multivac_rsi.run_result.stage_result", fails_to_write)

    def run_and_summarise(config, resume=None):
        run_config._record_run_result(config)
        return {"ok": True}

    monkeypatch.setattr(run_config, "run_from_config", run_and_summarise)
    code = run_config.main([str(tmp_path / "launch.json")])
    out, err = capsys.readouterr()

    # The behaviour first: the last line said the run was fine, and the
    # process exited saying so, with no result in the directory it names.
    report = json.loads(out.strip().splitlines()[-1])
    assert "result_file" in report, report
    assert code != 0
    assert code == run_config.RESULT_NOT_WRITTEN_EXIT == 3
    assert report["result_file"]["result_file"] == "not written"
    assert report["result_file"]["reason"] == "the write failed"
    # The reason, not only the class name: a full disk, a read-only directory
    # and an exhausted quota are three different things to do about it.
    assert report["result_file"]["errno"] == 28
    assert "No space left" in report["result_file"]["strerror"]
    # And on stderr as it happened, before main's line.
    assert json.loads(err.strip().splitlines()[-1])["reason"] == "the write failed"
    assert not (run / "control/result.json").exists()


def test_a_run_directory_that_has_gone_is_reported_rather_than_returned_from(tmp_path,
                                                                             monkeypatch, capsys):
    """The one path out of this function that said nothing at all."""
    from multivac_rsi import run_config

    class Config:
        run_dir = tmp_path / "never-there"

    run_config._record_run_result(Config())
    err = capsys.readouterr().err
    assert json.loads(err.strip().splitlines()[-1]) == {
        "result_file": "not written", "reason": "the run directory is gone"}


def test_a_successors_directory_is_reported_without_failing_this_controller(tmp_path, monkeypatch,
                                                                            capsys):
    """Declined is not this controller's failure: the owner writes the summary.

    A second non-zero exit here would be a false alarm about a file that does
    get written, and the declined attempt is in the ownership journal either
    way.
    """
    from multivac_rsi import run_config

    run = _unheld_run(tmp_path)

    class Config:
        run_dir = run

    monkeypatch.setattr(run_config.RunConfig, "load", classmethod(lambda cls, path, overlay=None: Config()))
    monkeypatch.setattr(run_config, "_install_stop_signals", lambda: None)

    def run_and_summarise(config, resume=None):
        run_config._record_run_result(config)   # nobody claimed it, so the write is declined
        return {"ok": True}

    monkeypatch.setattr(run_config, "run_from_config", run_and_summarise)
    code = run_config.main([str(tmp_path / "launch.json")])
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])

    assert code == 0
    assert report["result_file"]["reason"] == "not this controller's directory"
    assert report["result_file"]["reason"] not in run_config.RESULT_NOT_WRITTEN_BY_US
    assert not (run / "control/result.json").exists()


def test_every_way_out_of_the_result_write_is_a_declared_reason():
    """The universe is the function itself, not a list of cases someone recalled.

    Both pins: every reason the function reaches is declared, and every
    declared reason is one the function reaches. Without the second half a
    reason could be retired in the code and left standing in the tuple, and
    `RESULT_NOT_WRITTEN_BY_US` -- which decides the exit status -- would be
    deciding about a path that no longer exists.
    """
    import ast
    import inspect as _inspect

    from multivac_rsi import run_config

    source = _inspect.getsource(run_config._record_run_result)
    tree = ast.parse(_inspect.cleandoc("if True:\n" + source).replace("if True:\n", ""))
    reached = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "_result_not_written"):
            given = node.args[0]
            if isinstance(given, ast.Constant):
                reached.add(given.value)
            elif isinstance(given, ast.IfExp):
                for branch in (given.body, given.orelse):
                    assert isinstance(branch, ast.Constant), ast.dump(branch)
                    reached.add(branch.value)
            else:
                raise AssertionError("a reason that is not a literal: " + ast.dump(given))
    assert reached == set(run_config.RESULT_NOT_WRITTEN_REASONS), sorted(
        reached.symmetric_difference(run_config.RESULT_NOT_WRITTEN_REASONS))
    assert set(run_config.RESULT_NOT_WRITTEN_BY_US) <= reached
    # An undeclared reason is refused at the point of use as well, so a path
    # added without a decision cannot report something this list does not know.
    with pytest.raises(AssertionError, match="undeclared result_file reason"):
        run_config._result_not_written("something nobody declared")


def test_the_staged_summary_is_on_the_disk_before_the_rename(tmp_path, monkeypatch):
    """os.replace is atomic against a reader, not against the machine losing power.

    The rename can reach the disk before the contents it points at, and what is
    left then is a result.json of zero length. What is measured is an fsync *of
    the staged file* and *of the directory the rename happened in*: the
    ownership machinery fsyncs files of its own in the same process, so
    counting fsyncs would pass without either of these two.
    """
    import os as _os

    from multivac_rsi import run_config
    from multivac_rsi.run_takeover import claim_ownership, release_ownership

    run = _unheld_run(tmp_path)
    opened: dict = {}
    real_open, real_fsync, real_replace = _os.open, _os.fsync, _os.replace

    def open_(path, flags, *args, **kwargs):
        handle = real_open(path, flags, *args, **kwargs)
        opened[handle] = str(path)
        return handle

    synced: list = []

    def fsync(handle):
        synced.append(opened.get(handle, "fd:%d" % handle))
        return real_fsync(handle)

    at_the_rename: list = []

    def replace(source, destination):
        at_the_rename.append(list(synced))
        return real_replace(source, destination)

    monkeypatch.setattr(_os, "open", open_)
    monkeypatch.setattr(_os, "fsync", fsync)
    monkeypatch.setattr(_os, "replace", replace)

    class Config:
        run_dir = run

    claim_ownership(run)
    try:
        run_config._record_run_result(Config())
    finally:
        release_ownership(run)

    assert (run / "control/result.json").is_file()
    assert at_the_rename, "the summary was never renamed into place"
    before = at_the_rename[-1]
    staged = [path for path in before if Path(path).name.startswith(".result.json.")]
    assert staged, "the staged file was renamed in unsynced; fsyncs before it: %r" % (before,)
    after = synced[len(before):]
    assert str(run / "control") in after, (
        "the directory the rename happened in was not synced; fsyncs after it: %r" % (after,))


def test_a_failed_sync_of_the_staged_summary_does_not_cost_the_summary(tmp_path, monkeypatch,
                                                                       capsys):
    """The fsync was added for durability and could lose the file it protects.

    Unwrapped, its OSError reached the handler that reports "the write failed"
    and exits 3, while the `finally` removed the staged file -- so `os.replace`
    was never tried, and a `result.json` the parent commit would have written
    is simply not there. The second fsync was wrapped and the first was not,
    which is what said it was an oversight rather than a decision.
    """
    from multivac_rsi import run_config
    from multivac_rsi.run_takeover import claim_ownership, release_ownership

    run = _unheld_run(tmp_path)
    real = run_config._put_on_the_disk

    def sync(path):
        if Path(path).is_file():          # the staged summary, not the directory
            raise OSError(5, "Input/output error", str(path))
        return real(path)

    monkeypatch.setattr(run_config, "_put_on_the_disk", sync)

    class Config:
        run_dir = run

    claim_ownership(run)
    try:
        run_config._record_run_result(Config())
    finally:
        release_ownership(run)

    # The summary is there. That is the whole point.
    assert (run / "control/result.json").is_file()
    lines = [json.loads(line) for line in capsys.readouterr().err.strip().splitlines() if line]
    assert any(line.get("warning") == "result_file_not_synced" and line["errno"] == 5
               for line in lines), lines
    # And it is not reported as unwritten, because it was written.
    assert not any(line.get("result_file") == "not written" for line in lines), lines
    assert not run_config._RESULT_FILE_FAILURE


def test_the_summary_is_derived_and_written_again_before_it_is_given_up_on(tmp_path, monkeypatch,
                                                                           capsys):
    """Deriving a result reads the run's records and writes nothing.

    So a write that failed lost no information -- the file did not land. One
    more attempt is cheap next to what the alternative costs: a layer stack
    judges a lower layer on `state == "completed"`, which a non-zero exit code
    decided, and voided the generation on the absence of a file the stack never
    reads.
    """
    from multivac_rsi import run_config
    from multivac_rsi.run_result import stage_result
    from multivac_rsi.run_takeover import claim_ownership, release_ownership

    run = _unheld_run(tmp_path)
    tries: list = []

    def flaky(run_dir, result, destination=None):
        tries.append(result)
        if len(tries) == 1:
            raise OSError(28, "No space left on device", str(run_dir))
        return stage_result(run_dir, result, destination)

    monkeypatch.setattr("multivac_rsi.run_result.stage_result", flaky)

    class Config:
        run_dir = run

    claim_ownership(run)
    try:
        run_config._record_run_result(Config())
    finally:
        release_ownership(run)

    assert len(tries) == 2, "it did not try again"
    assert (run / "control/result.json").is_file()
    assert not run_config._RESULT_FILE_FAILURE
    lines = [json.loads(line) for line in capsys.readouterr().err.strip().splitlines() if line]
    retried = [line for line in lines if line.get("warning") == "result_file_retried"]
    assert retried and retried[0]["errno"] == 28
    assert not any(line.get("result_file") == "not written" for line in lines), lines


def test_a_summary_that_fails_twice_is_reported_with_how_many_tries(tmp_path, monkeypatch, capsys):
    """And it is still reported, so a persistent failure is not a silent retry loop."""
    from multivac_rsi import run_config

    run = _unheld_run(tmp_path)
    tries: list = []

    def always(run_dir, result, destination=None):
        tries.append(result)
        raise OSError(28, "No space left on device", str(run_dir))

    monkeypatch.setattr("multivac_rsi.run_result.stage_result", always)
    monkeypatch.setattr(run_config, "_ownership_limits", lambda config: None)

    class Config:
        run_dir = run

    run_config._record_run_result(Config())
    assert len(tries) == 2, "it tried more or fewer times than twice"
    news = run_config._RESULT_FILE_FAILURE
    assert news["reason"] == "the write failed" and news["attempts"] == 2
    assert news["errno"] == 28
