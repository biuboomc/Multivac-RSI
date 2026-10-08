"""Configured startup checks; scripted transport is not Agent-autonomy proof."""
import json
import sys
from types import SimpleNamespace

import pytest

from conftest import make_task
from rsiplat.compute.lease import Requester
from rsiplat.run_config import RunConfig, main, run_from_config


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


@pytest.mark.parametrize('transport',['compute_worker',None])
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
