"""Configured continuation identity checks; no real driver or scheduler calls."""
import hashlib
import io
import json
from pathlib import Path
import tarfile

import pytest

from multivac_rsi.run_config import RunConfig
from multivac_rsi.run_resume import RunResume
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
    source=tmp_path/'runtime/src/multivac_rsi/runner';source.mkdir(parents=True)
    (source/'dsh_restore_server.mjs').write_text('fixture module')
    records=[{'type':'session','id':'retained-session','version':3,'cwd':'/workspace'},
             {'type':'user/message','seq':0,'data':{'source':{'kind':'user'},'content':[{'type':'text','text':'Agent exact prior continuation'}]}},
             {'type':'turn/start','seq':1},{'type':'turn/end','seq':2}]
    data=('\n'.join(json.dumps(row) for row in records)+'\n').encode()
    relative='sessions/day/retained-session/session.v3.jsonl.zstd'
    manifest={'schema_version':'multivac_rsi.native_checkpoint.v1','engine':'dsh','session_id':'retained-session',
        'format':'dsh_native_text','session_relative_path':relative,'session_sha256':hashlib.sha256(data).hexdigest(),
        'bytes':len(data),'minimum_seq':3,'cwd':'/workspace'}
    checkpoint=tmp_path/'checkpoint.tar.gz'
    with tarfile.open(checkpoint,'w:gz') as archive:
        for name,blob in [('manifest.json',json.dumps(manifest).encode()),(relative,data)]:
            entry=tarfile.TarInfo(name);entry.size=len(blob);archive.addfile(entry,io.BytesIO(blob))
    monkeypatch.setattr('multivac_rsi.runner.native_checkpoint._decode',lambda raw,*args:raw)
    monkeypatch.setattr('multivac_rsi.run_resume._decode',lambda raw,*args:raw)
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
    elif case=='missing_runtime':(resume.runtime_source_root/'src/multivac_rsi/runner/dsh_restore_server.mjs').unlink()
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


@pytest.mark.parametrize('mode',['terminal','tracked','unknown',True,[],None])
def test_research_recovery_mode_is_explicit_and_recorded(tmp_path,monkeypatch,mode):
    config,resume=frozen(tmp_path,monkeypatch)
    document={'schema_version':'multivac_rsi.run_resume.v2','mode':'native_checkpoint_new_worker',
        'checkpoint':str(resume.checkpoint),'workspace':str(resume.workspace),
        'runtime_source_root':str(resume.runtime_source_root),'research_recovery':mode}
    path=tmp_path/'resume.json';path.write_text(json.dumps(document))
    if mode not in ('terminal','tracked'):
        with pytest.raises(ValueError,match='research_recovery'):RunResume.load(path)
        return
    loaded=RunResume.load(path)
    assert loaded.research_recovery==mode
    episode=loaded.claim(config,loaded.validate(config))
    assert json.loads((episode/'request.json').read_text())['research_recovery']==mode


def test_configured_continuation_restores_budget_feedback_and_selects_without_rescore(tmp_path,monkeypatch):
    from dataclasses import replace
    import shutil
    from multivac_rsi.compute.backends.local import LocalProcessBackend
    from multivac_rsi.compute.lease import LeaseSpec,Role
    from multivac_rsi.eval_broker import EvalBroker
    from multivac_rsi.run_config import run_from_config
    from multivac_rsi.task_setup import DefaultTaskSetup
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
    monkeypatch.setattr('multivac_rsi.compute.resolver.ComputeBackendResolver.create',lambda _,raw:Backend(raw['options']['root']))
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
    monkeypatch.setattr('multivac_rsi.plugin_reference.metadata.entry_points',lambda:{'multivac_rsi.task_setups':[Entry()]})
    config=replace(config,task_setup='restorable')
    def launch(host,spec,worker,*,stage_dir,on_ready,continuation=None,finalize_context=None):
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
    monkeypatch.setattr('multivac_rsi.agent_worker.run_configured_worker',launch)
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


def successor_fixture(tmp_path,monkeypatch,*,changed_prefix=False):
    from dataclasses import replace
    import shutil
    from multivac_rsi.runner.native_checkpoint import validate_native_checkpoint
    config,resume=frozen(tmp_path,monkeypatch)
    original=resume.validate(config)
    prior=config.run_dir/'operator_recovery/input/native_checkpoint.tar.gz'
    prior.parent.mkdir(parents=True);shutil.copyfile(resume.checkpoint,prior)
    resume=replace(resume,checkpoint=prior)
    verified=resume.validate(config);episode=resume.claim(config,verified)
    (config.run_dir/'monitor_trajectory.jsonl').write_text(json.dumps({
        'event':'run_continuation_requested',**json.loads((episode/'request.json').read_text())}))
    (episode/'agent_lease_ready.json').write_text(json.dumps({'session_id':'retained-session',
        'lease_id':'previous-worker','evaluation_bound':True,'workspace':{'host_root':str(resume.workspace)}}))
    (episode/'outcome.json').write_text(json.dumps({'terminal':True,'phase':'runtime_entered',
        'worker_ready':True,'controller_pid':2147483647}))
    with tarfile.open(prior) as archive:
        manifest=json.load(archive.extractfile('manifest.json'))
        data=archive.extractfile(manifest['session_relative_path']).read()
    rows=[json.loads(line) for line in data.split(b'\n') if line.strip()]
    if changed_prefix: rows[1]['data']['content'][0]['text']='altered prior input'
    rows.extend([{'type':'turn/start','seq':3},{'type':'turn/end','seq':4}])
    data=b'\n'.join(json.dumps(row).encode() for row in rows)+b'\n'
    manifest.update(minimum_seq=5,bytes=len(data),session_sha256=hashlib.sha256(data).hexdigest())
    checkpoint=episode/'agent_process/native_checkpoint/native_checkpoint.tar.gz'
    checkpoint.parent.mkdir(parents=True)
    with tarfile.open(checkpoint,'w:gz') as archive:
        for name,blob in [('manifest.json',json.dumps(manifest).encode()),(manifest['session_relative_path'],data)]:
            entry=tarfile.TarInfo(name);entry.size=len(blob);archive.addfile(entry,io.BytesIO(blob))
    current=validate_native_checkpoint(checkpoint,session_id='retained-session',max_bytes=67108864)
    (checkpoint.parent/'retention_receipt.json').write_text(json.dumps({**current,'retained':True}))
    (episode/'agent_process/report.json').write_text(json.dumps({'ok':False,'stop':'turn_error',
        'session_id':'retained-session','native_checkpoint':{**current,'retained':True}}))
    return config,replace(resume,checkpoint=checkpoint,predecessor_episode=episode),episode


def test_explicit_successor_preserves_root_records_and_original_binding(tmp_path,monkeypatch):
    config,resume,episode=successor_fixture(tmp_path,monkeypatch)
    before={path:path.read_bytes() for path in (config.run_dir/'control').rglob('*.json')}
    verified=resume.validate(config)
    assert verified['binding']['minimum_seq']==5
    assert verified['workspace_binding']['host_root']==str(resume.workspace)
    assert verified['workspace_binding']['source']=='recorded_execution_binding'
    claimed=resume.claim(config,verified)
    assert json.loads((claimed/'request.json').read_text())['predecessor_episode']==str(episode)
    assert all(path.read_bytes()==raw for path,raw in before.items())


@pytest.mark.parametrize('case',['session','workspace','report','outcome','retention','input','monitor','prefix','outside','root_conflict'])
def test_wrong_or_unbound_successor_is_refused(tmp_path,monkeypatch,case):
    from dataclasses import replace
    config,resume,episode=successor_fixture(tmp_path,monkeypatch,changed_prefix=case=='prefix')
    if case in {'session','input'}:
        path=episode/'request.json';data=json.loads(path.read_text())
        data['session_id' if case=='session' else 'prompt_sha256']='wrong';path.write_text(json.dumps(data))
    elif case=='workspace':
        path=episode/'agent_lease_ready.json';data=json.loads(path.read_text());data['workspace']['host_root']=str(tmp_path);path.write_text(json.dumps(data))
    elif case=='report':
        path=episode/'agent_process/report.json';data=json.loads(path.read_text());data['ok']=True;path.write_text(json.dumps(data))
    elif case=='outcome':
        path=episode/'outcome.json';data=json.loads(path.read_text());data['terminal']=False;path.write_text(json.dumps(data))
    elif case=='retention':
        path=resume.checkpoint.parent/'retention_receipt.json';data=json.loads(path.read_text());data['archive_sha256']='wrong';path.write_text(json.dumps(data))
    elif case=='monitor':(config.run_dir/'monitor_trajectory.jsonl').write_text('{}')
    elif case=='outside':resume=replace(resume,predecessor_episode=tmp_path)
    elif case=='root_conflict':(config.run_dir/'rsi_mount.json').write_text(json.dumps({'host_root':str(tmp_path)}))
    with pytest.raises(ValueError):resume.validate(config)


def test_successor_of_successor_keeps_recorded_execution_lineage(tmp_path,monkeypatch):
    from dataclasses import replace
    from multivac_rsi.runner.native_checkpoint import validate_native_checkpoint
    config,first,_=successor_fixture(tmp_path,monkeypatch)
    verified=first.validate(config);episode=first.claim(config,verified)
    request=json.loads((episode/'request.json').read_text())
    with (config.run_dir/'monitor_trajectory.jsonl').open('a') as stream:
        stream.write('\n'+json.dumps({'event':'run_continuation_requested',**request}))
    (episode/'agent_lease_ready.json').write_text(json.dumps({'session_id':'retained-session',
        'lease_id':'next-worker','evaluation_bound':True,'workspace':{'host_root':str(first.workspace)}}))
    (episode/'outcome.json').write_text(json.dumps({'terminal':True,'phase':'runtime_entered',
        'worker_ready':True,'controller_pid':2147483647}))
    with tarfile.open(first.checkpoint) as archive:
        manifest=json.load(archive.extractfile('manifest.json'))
        data=archive.extractfile(manifest['session_relative_path']).read()
    rows=[json.loads(line) for line in data.split(b'\n') if line.strip()]
    rows.extend([{'type':'turn/start','seq':5},{'type':'turn/end','seq':6}])
    data=b'\n'.join(json.dumps(row).encode() for row in rows)+b'\n'
    manifest.update(minimum_seq=7,bytes=len(data),session_sha256=hashlib.sha256(data).hexdigest())
    checkpoint=episode/'agent_process/native_checkpoint/native_checkpoint.tar.gz'
    checkpoint.parent.mkdir(parents=True)
    with tarfile.open(checkpoint,'w:gz') as archive:
        for name,blob in [('manifest.json',json.dumps(manifest).encode()),(manifest['session_relative_path'],data)]:
            entry=tarfile.TarInfo(name);entry.size=len(blob);archive.addfile(entry,io.BytesIO(blob))
    native=validate_native_checkpoint(checkpoint,session_id='retained-session',max_bytes=67108864)
    (checkpoint.parent/'retention_receipt.json').write_text(json.dumps({**native,'retained':True}))
    (episode/'agent_process/report.json').write_text(json.dumps({'ok':False,'stop':'turn_error',
        'session_id':'retained-session','native_checkpoint':{**native,'retained':True}}))
    result=replace(first,checkpoint=checkpoint,predecessor_episode=episode).validate(config)
    assert result['binding']['minimum_seq']==7
    assert result['workspace_binding']['source']=='recorded_execution_binding'
    assert result['workspace_binding']['predecessor_episode']==str(episode)


def test_active_predecessor_is_not_recreated(tmp_path,monkeypatch):
    config,resume,_=successor_fixture(tmp_path,monkeypatch)
    original_is_file=Path.is_file; original_read=Path.read_bytes
    command=Path('/proc/2147483647/cmdline')
    monkeypatch.setattr(Path,'is_file',lambda path:True if path==command else original_is_file(path))
    monkeypatch.setattr(Path,'read_bytes',lambda path:str(config.run_dir).encode() if path==command else original_read(path))
    with pytest.raises(ValueError,match='still active'):resume.validate(config)


def test_linked_predecessor_path_is_refused(tmp_path,monkeypatch):
    from dataclasses import replace
    config,resume,episode=successor_fixture(tmp_path,monkeypatch)
    linked=tmp_path/'linked-episode'
    try:linked.symlink_to(episode,target_is_directory=True)
    except OSError:pytest.skip('symlink creation not supported by this user environment')
    with pytest.raises(ValueError,match='symlink'):
        replace(resume,predecessor_episode=linked).validate(config)
