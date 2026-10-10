"""Configured continuation identity checks; no real driver or scheduler calls."""
import hashlib
import io
import json
from pathlib import Path
import tarfile

import pytest

from rsiplat.run_config import RunConfig
from rsiplat.run_resume import RunResume
from test_run_config import setup_config,worker_settings


def frozen(tmp_path,monkeypatch):
    path,raw=setup_config(tmp_path)
    raw['agent'].update(transport='compute_worker',worker=worker_settings(),session_id='retained-session')
    path.write_text(json.dumps(raw));config=RunConfig.load(path)
    control=config.run_dir/'control';control.mkdir(parents=True)
    (control/'run_config.json').write_text(json.dumps(config.to_dict()))
    workspace=config.run_dir/'rsi-20261010-retained';workspace.mkdir()
    (config.run_dir/'rsi_mount.json').write_text(json.dumps({'host_root':str(workspace)}))
    process=config.run_dir/'agent_process';process.mkdir()
    (process/'report.json').write_text(json.dumps({'ok':False,'stop':'turn_error'}))
    source=tmp_path/'runtime/src/rsiplat/runner';source.mkdir(parents=True)
    (source/'dsh_restore_server.mjs').write_text('fixture module')
    records=[{'type':'session','id':'retained-session','version':3,'cwd':'/workspace'},
             {'type':'user/message','seq':0,'data':{'source':{'kind':'user'},'content':[{'type':'text','text':'Agent exact prior continuation'}]}},
             {'type':'turn/start','seq':1},{'type':'turn/end','seq':2}]
    data=('\n'.join(json.dumps(row) for row in records)+'\n').encode()
    relative='sessions/day/retained-session/session.v3.jsonl.zstd'
    manifest={'schema_version':'rsiplat.native_checkpoint.v1','engine':'dsh','session_id':'retained-session',
        'format':'dsh_native_text','session_relative_path':relative,'session_sha256':hashlib.sha256(data).hexdigest(),
        'bytes':len(data),'minimum_seq':3,'cwd':'/workspace'}
    checkpoint=tmp_path/'checkpoint.tar.gz'
    with tarfile.open(checkpoint,'w:gz') as archive:
        for name,blob in [('manifest.json',json.dumps(manifest).encode()),(relative,data)]:
            entry=tarfile.TarInfo(name);entry.size=len(blob);archive.addfile(entry,io.BytesIO(blob))
    monkeypatch.setattr('rsiplat.runner.native_checkpoint._decode',lambda raw,*args:raw)
    monkeypatch.setattr('rsiplat.run_resume._decode',lambda raw,*args:raw)
    return config,RunResume(checkpoint,workspace,tmp_path/'runtime')


@pytest.mark.parametrize('case',['ok','config','workspace','finished','cwd','missing_runtime'])
def test_resume_validates_frozen_identity_and_replays_original_input(tmp_path,monkeypatch,case):
    config,resume=frozen(tmp_path,monkeypatch)
    if case=='config':
        path=config.run_dir/'control/run_config.json';raw=json.loads(path.read_text());raw['agent']['driver']['model']='changed';path.write_text(json.dumps(raw))
    elif case=='workspace':(config.run_dir/'rsi_mount.json').write_text(json.dumps({'host_root':str(tmp_path)}))
    elif case=='finished':(config.run_dir/'agent_process/report.json').write_text('{"ok":true,"stop":"agent"}')
    elif case=='cwd':
        from dataclasses import replace
        config=replace(config,worker={**dict(config.worker),'workdir':'/other'})
        (config.run_dir/'control/run_config.json').write_text(json.dumps(config.to_dict()))
    elif case=='missing_runtime':(resume.runtime_source_root/'src/rsiplat/runner/dsh_restore_server.mjs').unlink()
    if case!='ok':
        with pytest.raises(ValueError):resume.validate(config)
    else:
        verified=resume.validate(config)
        assert verified['prompt']=='Agent exact prior continuation' and verified['input_seq']==0
        assert verified['binding']['minimum_seq']==3
        before=(config.run_dir/'control/run_config.json').read_bytes()
        folder=resume.claim(config,verified)
        assert 'prompt' not in json.loads((folder/'request.json').read_text())
        with pytest.raises(FileExistsError):resume.claim(config,verified)
        assert (config.run_dir/'control/run_config.json').read_bytes()==before


@pytest.mark.parametrize('case',['ok','missing','wrong_workspace','wrong_session','retention','conflicting_marker'])
def test_legacy_workspace_requires_corroborated_explicit_evidence(tmp_path,monkeypatch,case):
    from dataclasses import replace
    config,resume=frozen(tmp_path,monkeypatch)
    verified=resume.validate(config)
    (config.run_dir/'rsi_mount.json').unlink()
    ready=config.run_dir/'control/agent_lease_ready.json'
    ready.write_text(json.dumps({'session_id':'retained-session','lease_id':'original-lease'}))
    collector=config.run_dir.parent/'collector';collector.mkdir()
    evidence=collector/'report.json'
    row={'run':'collector','original_run':config.run_dir.name,'workspace_remount':resume.workspace.name,
        'ok':True,'gpu':0,'new_model_calls':0,'new_evaluations':0,'exit_code':0,
        'session_sha256':verified['binding']['session_sha256'],'minimum_seq':3}
    if case=='wrong_workspace':row['workspace_remount']='other'
    if case=='wrong_session':row['session_sha256']='0'*64
    evidence.write_text(json.dumps(row))
    retained={'source':'legacy_native_file','retained':True,'collector_run':'collector',
        'archive_sha256':verified['checkpoint_sha256'],'session_sha256':verified['binding']['session_sha256'],
        'session_id':'retained-session','minimum_seq':3}
    if case=='retention':retained['collector_run']='other'
    (resume.checkpoint.parent/'retention_receipt.json').write_text(json.dumps(retained))
    if case=='conflicting_marker':(config.run_dir/'rsi_mount.json').write_text(json.dumps({'host_root':str(tmp_path)}))
    resumed=replace(resume,legacy_workspace_evidence=None if case=='missing' else evidence)
    before=ready.read_bytes()
    if case!='ok':
        with pytest.raises(ValueError):resumed.validate(config)
    else:
        binding=resumed.validate(config)['legacy_workspace_binding']
        assert binding['source']=='explicit_legacy_collector' and binding['host_root']==str(resume.workspace)
    assert ready.read_bytes()==before


def test_configured_continuation_restores_budget_feedback_and_selects_without_rescore(tmp_path,monkeypatch):
    from dataclasses import replace
    import shutil
    from rsiplat.compute.backends.local import LocalProcessBackend
    from rsiplat.compute.lease import LeaseSpec,Role
    from rsiplat.eval_broker import EvalBroker
    from rsiplat.run_config import run_from_config
    from rsiplat.task_setup import DefaultTaskSetup
    config,resume=frozen(tmp_path,monkeypatch)
    # Replace the prebuilt metadata-only fixture with a real Host-created run.
    # This removes only this test's temporary tree, not user experiment data.
    assert config.run_dir.resolve()==tmp_path.resolve()/'run'
    shutil.rmtree(config.run_dir)
    state={'evaluations':0,'launches':0,'deadline':None,'tokens':None}
    class Backend(LocalProcessBackend):
        def __init__(self,root):super().__init__(root);self.workspace=Path(root).parent/'rsi-20261010-retained'
        def capabilities(self):return replace(super().capabilities(),retained_workspace_restore=True)
        def host_mount_path(self,handle):return self.workspace
        def agent_mount_path(self,handle):return '/workspace/mount_space'
        def prepare_workspace_restore(self,path,role):assert path==self.workspace
        def provision(self,req):
            self.workspace.mkdir(exist_ok=True)
            return super().provision(req)
    monkeypatch.setattr('rsiplat.compute.resolver.ComputeBackendResolver.create',lambda _,raw:Backend(raw['options']['root']))
    class Setup(DefaultTaskSetup):
        evaluation_binding='worker_ready'
        def bind_worker(self,host,package,compute,lease):
            host.bind_eval_session(broker=EvalBroker.open_from_package(package,workroot=compute.host_mount_path(lease),
                run_dir=host.run_dir/'heval',journal=host.trajectory_journal()))
        def restore_worker(self,host,package,compute,lease):
            assert host.resumed
            host.bind_eval_session(broker=EvalBroker.open_from_package(package,workroot=compute.host_mount_path(lease),
                run_dir=host.run_dir/'heval',journal=host.trajectory_journal(),resume=True))
    class Entry:
        name='restorable'
        def load(self):return Setup
    monkeypatch.setattr('rsiplat.run_config.metadata.entry_points',lambda:{'rsiplat.task_setups':[Entry()]})
    config=replace(config,task_setup='restorable')
    def launch(host,spec,worker,*,stage_dir,on_ready,continuation=None):
        state['launches']+=1
        compute=host.host_compute();lease=compute.request(LeaseSpec(Role.AGENT,worker['image'],60,gpu=0,cpu=1,mem_gb=1))
        compute.wait(lease,'READY',timeout_s=1)
        try:
            on_ready(compute,lease)
            broker=host._eval_broker
            if continuation is None:
                (compute.host_mount_path(lease)/'solver.py').write_text('retained Agent source')
                ack=broker.submit_attempt({'kind':'code','path':'solver.py'})
                broker.wait_attempt({'attempt_id':ack['attempt_id'],'timeout_s':5})
                state['attempt_id']=ack['attempt_id'];state['evaluations']+=1
                host.budget.charge_tokens(23,charge_id='before-interruption')
                state['deadline']=host.budget.deadline_at_wall
                state['tokens']=host.budget.remaining().llm_tokens
                report={'ok':False,'stop':'turn_error'}
                folder=host.run_dir/'agent_process';folder.mkdir()
                (folder/'report.json').write_text(json.dumps(report))
                return report
            assert continuation['prompt']=='Agent exact prior continuation'
            assert host.budget.remaining().llm_tokens==state['tokens']
            assert host.budget.deadline_at_wall==state['deadline']
            assert len(broker._history)==1
            assert broker.last_result()['aggregate']==0.75
            broker.request_final({'attempt_id':state['attempt_id']})
            return {'ok':True,'stop':'agent','completed_attempts':1}
        finally:compute.release(lease)
    monkeypatch.setattr('rsiplat.agent_worker.run_configured_worker',launch)
    assert run_from_config(config)['ok'] is False
    original=(config.run_dir/'control/run_config.json').read_bytes()
    assert run_from_config(config,resume=resume)['ok'] is True
    assert (config.run_dir/'control/run_config.json').read_bytes()==original
    assert state['launches']==2 and state['evaluations']==1
    with pytest.raises(FileExistsError):run_from_config(config,resume=resume)
    assert state['launches']==2


def test_explicit_retry_requires_terminal_preexecution_proof(tmp_path,monkeypatch):
    from dataclasses import replace
    config,resume=frozen(tmp_path,monkeypatch)
    verified=resume.validate(config);first=resume.claim(config,verified)
    retry=replace(resume,retry_preexecution=True)
    with pytest.raises(ValueError,match='terminal retry evidence'):retry.claim(config,verified)
    outcome={'terminal':True,'phase':'runtime_entered','controller_pid':2147483647}
    (first/'outcome.json').write_text(json.dumps(outcome))
    with pytest.raises(ValueError,match='not safe'):retry.claim(config,verified)
    outcome['phase']='failed_before_worker_ready'
    (first/'outcome.json').write_text(json.dumps(outcome))
    (first/'agent_lease_ready.json').write_text('{}')
    with pytest.raises(ValueError,match='not safe'):retry.claim(config,verified)
    (first/'agent_lease_ready.json').unlink()
    second=retry.claim(config,verified)
    assert second.name=='retry-0001' and (first/'request.json').exists()
    with pytest.raises(ValueError,match='terminal retry evidence'):retry.claim(config,verified)
