"""Explicit checkpoint continuation, not live worker reattachment."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tarfile

from multivac_rsi.agent_process import AgentProcessSpec
from multivac_rsi.runner.native_checkpoint import validate_native_checkpoint
from multivac_rsi.runner.trace_evidence import _decode

SCHEMA='multivac_rsi.run_resume.v2'
CONFIGURED_LOOP_MODE='configured_loop'
#: Session endings that were meant: the Agent's own, a stop policy's, the idle bound's
#: (``plateau``), or the broker's reference-failure cap (``reference_failed_repeatedly``, whose count
#: is in the saved state, so a continuation would only be refused again). A native continuation
#: resumes only an Agent that failed, never one of these.
DELIBERATE_ENDINGS = frozenset({'agent', 'attempts', 'wall_time', 'score', 'plateau', 'reference_failed_repeatedly'})


@dataclass(frozen=True)
class RunResume:
    checkpoint: Path | None
    workspace: Path | None
    runtime_source_root: Path | None
    retry_preexecution: bool = False
    predecessor_episode: Path | None = None
    research_recovery: str = 'terminal'

    def __post_init__(self):
        if not isinstance(self.research_recovery,str) or self.research_recovery not in {'terminal','tracked'}:
            raise ValueError('research_recovery must select terminal or tracked')

    @classmethod
    def load(cls,path):
        path=Path(path).resolve();raw=json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(raw,dict) or raw.get('schema_version')!=SCHEMA:
            raise ValueError('invalid run resume manifest')
        mode=raw.get('mode')
        if mode not in {'native_checkpoint_new_worker',CONFIGURED_LOOP_MODE}:
            raise ValueError('resume must explicitly select native checkpoint with a recreated worker')
        optional={'checkpoint','workspace','runtime_source_root','retry_preexecution','predecessor_episode','research_recovery'}
        required={'schema_version','mode'} if mode==CONFIGURED_LOOP_MODE else {'schema_version','mode','checkpoint','workspace','runtime_source_root'}
        if not required<=set(raw) or set(raw)-required-optional:
            raise ValueError('invalid run resume manifest')
        def resolve(key):
            value=raw[key]
            if not isinstance(value,str) or not value.strip():raise ValueError('resume paths are required')
            candidate=path.parent/value
            if candidate.is_symlink():raise ValueError('resume input cannot be a symlink')
            if key=='predecessor_episode' and any(parent.is_symlink() for parent in candidate.parents):
                raise ValueError('predecessor episode cannot traverse a symlink')
            return candidate.resolve(strict=True)
        retry=raw.get('retry_preexecution',False)
        if type(retry) is not bool:raise ValueError('retry_preexecution must be boolean')
        predecessor=resolve('predecessor_episode') if 'predecessor_episode' in raw else None
        ckpt=resolve('checkpoint') if raw.get('checkpoint') is not None else None
        ws=resolve('workspace') if raw.get('workspace') is not None else None
        rt=resolve('runtime_source_root') if raw.get('runtime_source_root') is not None else None
        return cls(ckpt,ws,rt,retry,predecessor,raw.get('research_recovery','terminal'))

    @staticmethod
    def _records(path, verified, max_bytes):
        with tarfile.open(path,'r:gz') as archive:
            raw=archive.extractfile(verified['session_relative_path']).read()
        return [json.loads(line) for line in _decode(raw,'zstd_jsonl',max_bytes).split(b'\n') if line.strip()]

    def _predecessor_workspace_binding(self,config,verified,*,seen=()):
        """Corroborate a successor through explicit retained execution lineage."""
        from dataclasses import replace
        import re
        run=config.run_dir.resolve(); raw_episode=Path(self.predecessor_episode)
        if raw_episode.is_symlink() or any(parent.is_symlink() for parent in raw_episode.parents):
            raise ValueError('predecessor episode cannot traverse a symlink')
        episode=raw_episode.resolve(strict=True)
        relative=episode.relative_to(run/'control/resumes')
        if (len(relative.parts) not in {1,2} or not re.fullmatch('[a-f0-9]{64}',relative.parts[0])
            or len(relative.parts)==2 and not re.fullmatch('retry-[0-9]{4}',relative.parts[1])):
            raise ValueError('invalid predecessor episode layout')
        if episode in seen or len(seen)>=100:
            raise ValueError('predecessor episode lineage is cyclic or exceeds audit limit')
        def read(path):
            if path.is_symlink() or not path.is_file():raise ValueError('predecessor evidence missing or linked')
            return json.loads(path.read_text(encoding='utf-8'))
        request=read(episode/'request.json'); ready=read(episode/'agent_lease_ready.json')
        outcome=read(episode/'outcome.json'); report=read(episode/'agent_process/report.json')
        retention=read(episode/'agent_process/native_checkpoint/retention_receipt.json')
        session=verified['session_id']
        if (request.get('schema_version')!=SCHEMA or request.get('mode')!='native_checkpoint_new_worker'
            or request.get('input_source')!='repeat_last_submitted_native_input'
            or request.get('session_id')!=session or request.get('checkpoint_sha256')!=relative.parts[0]
            or Path(request['workspace']).resolve()!=self.workspace.resolve()):
            raise ValueError('predecessor request identity differs')
        monitor=run/'monitor_trajectory.jsonl'
        if not monitor.is_file() or not any(row.get('event')=='run_continuation_requested'
            and all(row.get(key)==request.get(key) for key in
                ('session_id','mode','checkpoint_sha256','input_seq','prompt_sha256'))
            for row in (json.loads(line) for line in monitor.read_bytes().split(b'\n') if line.strip())):
            raise ValueError('predecessor continuation lacks Monitor binding')
        if (ready.get('session_id')!=session or ready.get('evaluation_bound') is not True
            or not isinstance(ready.get('lease_id'),str) or not ready['lease_id']
            or Path(ready['workspace']['host_root']).resolve()!=self.workspace.resolve()):
            raise ValueError('predecessor worker binding differs')
        if (outcome.get('terminal') is not True or outcome.get('phase')!='runtime_entered'
            or outcome.get('worker_ready') is not True or report.get('session_id')!=session
            or report.get('ok') is not False or report.get('stop') in DELIBERATE_ENDINGS):
            raise ValueError('predecessor episode is not a terminal failed Agent')
        pid=outcome.get('controller_pid')
        if type(pid) is not int or pid<=0:raise ValueError('invalid predecessor controller identity')
        proc=Path('/proc')/str(pid)/'cmdline'
        if proc.is_file() and str(config.run_dir).encode() in proc.read_bytes():
            raise ValueError('predecessor controller is still active')
        expected_checkpoint=episode/'agent_process/native_checkpoint/native_checkpoint.tar.gz'
        if self.checkpoint.is_symlink() or self.checkpoint.resolve()!=expected_checkpoint:
            raise ValueError('checkpoint is not the predecessor retained successor')
        fields=('archive_sha256','session_sha256','session_id','minimum_seq')
        native_report=report.get('native_checkpoint',{})
        if (retention.get('retained') is not True or native_report.get('retained') is not True
            or any(retention.get(key)!=verified[key] for key in fields)
            or any(native_report.get(key)!=verified[key] for key in fields if key!='session_id')):
            raise ValueError('predecessor retained checkpoint differs')
        prior=Path(request['checkpoint'])
        if prior.is_symlink() or not prior.resolve().is_relative_to(run):
            raise ValueError('predecessor input checkpoint must belong to this run')
        prior_verified=validate_native_checkpoint(prior,session_id=session,
            max_bytes=AgentProcessSpec.from_mapping(dict(config.agent)).evidence.max_bytes)
        if prior_verified['archive_sha256']!=request['checkpoint_sha256']:
            raise ValueError('predecessor input archive differs')
        limit=AgentProcessSpec.from_mapping(dict(config.agent)).evidence.max_bytes
        prior_rows=self._records(prior,prior_verified,limit); successor_rows=self._records(self.checkpoint,verified,limit)
        inputs=[row for row in prior_rows if row.get('type')=='user/message'
            and row.get('data',{}).get('source',{}).get('kind')=='user']
        if not inputs:raise ValueError('predecessor input is unbound')
        content=inputs[-1]['data'].get('content')
        if (not isinstance(content,list) or len(content)!=1 or content[0].get('type')!='text'
            or inputs[-1]['seq']!=request.get('input_seq')
            or hashlib.sha256(content[0]['text'].encode()).hexdigest()!=request.get('prompt_sha256')):
            raise ValueError('predecessor request does not repeat its actual input')
        if len(successor_rows)<=len(prior_rows) or successor_rows[:len(prior_rows)]!=prior_rows:
            raise ValueError('successor checkpoint does not extend predecessor input')
        binding=request.get('workspace_binding')
        if request.get('predecessor_episode'):
            ancestor=replace(self,checkpoint=prior,predecessor_episode=Path(request['predecessor_episode']))
            base=ancestor._predecessor_workspace_binding(config,prior_verified,seen=(*seen,episode))
        else:
            marker=run/'rsi_mount.json'
            original=read(marker) if marker.is_file() else read(run/'control/agent_lease_ready.json').get('workspace',{})
            if Path(original['host_root']).resolve()!=self.workspace.resolve():
                raise ValueError('predecessor lineage lacks original workspace binding')
            base={'source':'recorded_execution_binding','host_root':str(self.workspace.resolve()),'native_workdir':verified['cwd']}
        if binding is not None and binding!=base:
            raise ValueError('predecessor request workspace provenance differs')
        return {**base,'predecessor_episode':str(episode),
            'predecessor_request_sha256':hashlib.sha256((episode/'request.json').read_bytes()).hexdigest(),
            'successor_archive_sha256':verified['archive_sha256']}

    def validate(self,config):
        if (self.checkpoint is not None and self.checkpoint.is_symlink()) or (
                self.runtime_source_root is not None and self.runtime_source_root.is_symlink()):
            raise ValueError('resume input cannot be a symlink')
        if (config.run_dir/'control/storage_release.json').exists():
            raise ValueError('run storage was released; it can no longer be resumed')
        saved=config.run_dir/'control/run_config.json'
        if saved.is_symlink() or not saved.is_file() or json.loads(saved.read_text(encoding='utf-8'))!=config.to_dict():
            raise ValueError('resume configuration differs from the frozen run')
        loop_structure=config.loop_structure()
        mixed_mode=config.loop_hosts_agent_positions()
        pure_configured=(not loop_structure.is_agent_driven) and (not mixed_mode)
        terminal=config.run_dir/'agent_process/report.json'
        if pure_configured and not terminal.is_file():
            loop_dir=config.run_dir/'loop'
            ckpt_file=loop_dir/'checkpoint.json'
            summary_file=loop_dir/'summary.json'
            if not (ckpt_file.is_file() or summary_file.is_file()):
                raise ValueError(
                    'a run with a configured loop structure without loop/checkpoint.json or '
                    'loop/summary.json is not resumable; start a new run')
            workspace_binding=None
            if self.workspace is not None:
                if self.workspace.is_symlink() or not self.workspace.is_dir() or self.workspace.resolve().parent!=config.run_dir.resolve():
                    raise ValueError('retained workspace must be a direct run child')
                marker=config.run_dir/'rsi_mount.json'
                if marker.is_file():
                    expected=json.loads(marker.read_text(encoding='utf-8')).get('host_root')
                else:
                    ready_path=config.run_dir/'control/agent_lease_ready.json'
                    expected=json.loads(ready_path.read_text(encoding='utf-8')).get('workspace',{}).get('host_root') if ready_path.is_file() else None
                if expected is not None and (not isinstance(expected,str) or Path(expected).resolve()!=self.workspace.resolve()):
                    raise ValueError('retained workspace differs from recorded execution binding')
                workspace_binding={'source':'recorded_execution_binding','host_root':str(self.workspace.resolve())}
            launcher=config.run_dir/'launcher_receipt.json'
            if launcher.is_file():
                pid=json.loads(launcher.read_text()).get('controller_pid')
                if type(pid) is not int or pid<=0:raise ValueError('invalid predecessor controller identity')
                proc=Path('/proc')/str(pid)/'cmdline'
                if proc.is_file() and str(config.run_dir).encode() in proc.read_bytes():
                    raise ValueError('predecessor controller is still active')
            target=ckpt_file if ckpt_file.is_file() else summary_file
            loop_sha=hashlib.sha256(target.read_bytes()).hexdigest()
            return {'mode':CONFIGURED_LOOP_MODE,'worker_continuation':False,
                    'loop_checkpoint_sha256':loop_sha,'workspace_binding':workspace_binding}
        if self.checkpoint is None or self.workspace is None or self.runtime_source_root is None:
            raise ValueError('resume paths are required')
        if config.transport!='compute_worker':raise ValueError('checkpoint continuation currently requires compute_worker')
        spec=AgentProcessSpec.from_mapping(dict(config.agent))
        if spec.harness!='dsh':raise ValueError('this native checkpoint format requires its DSH adapter')
        verified=validate_native_checkpoint(self.checkpoint,session_id=spec.session_id,max_bytes=spec.evidence.max_bytes)
        if verified['cwd']!=config.worker['workdir']:raise ValueError('native checkpoint working directory differs')
        if self.workspace.is_symlink() or not self.workspace.is_dir() or self.workspace.resolve().parent!=config.run_dir.resolve():
            raise ValueError('retained workspace must be a direct run child')
        marker=config.run_dir/'rsi_mount.json'
        if marker.is_file():
            mapping=json.loads(marker.read_text(encoding='utf-8'));expected=mapping.get('host_root')
        else:
            ready=json.loads((config.run_dir/'control/agent_lease_ready.json').read_text(encoding='utf-8'))
            expected=ready.get('workspace',{}).get('host_root')
        workspace_binding=None
        if expected is not None and (not isinstance(expected,str) or Path(expected).resolve()!=self.workspace.resolve()):
            raise ValueError('retained workspace differs from recorded execution binding')
        if self.predecessor_episode is not None:
            workspace_binding=self._predecessor_workspace_binding(config,verified)
        elif expected is None:
            raise ValueError('retained run lacks recorded workspace binding')
        terminal=config.run_dir/'agent_process/report.json'
        report=json.loads(terminal.read_text(encoding='utf-8'))
        if report.get('ok') is not False or report.get('stop') in DELIBERATE_ENDINGS:
            raise ValueError('native continuation requires a failed predecessor Agent')
        # A terminal Agent does not imply the Host has drained its evaluators.
        launcher=config.run_dir/'launcher_receipt.json'
        if launcher.is_file():
            pid=json.loads(launcher.read_text()).get('controller_pid')
            if type(pid) is not int or pid<=0:raise ValueError('invalid predecessor controller identity')
            proc=Path('/proc')/str(pid)/'cmdline'
            if proc.is_file() and str(config.run_dir).encode() in proc.read_bytes():
                raise ValueError('predecessor controller is still active')
        if not (self.runtime_source_root/'src/multivac_rsi/runner/dsh_restore_server.mjs').is_file():
            raise ValueError('selected runtime lacks the native restoration adapter')
        with tarfile.open(self.checkpoint,'r:gz') as archive:
            raw=archive.extractfile(verified['session_relative_path']).read()
        decoded=_decode(raw,'zstd_jsonl',spec.evidence.max_bytes)
        rows=[json.loads(line) for line in decoded.split(b'\n') if line.strip()]
        messages=[]
        for row in rows:
            data=row.get('data')
            if row.get('type')=='user/message' and isinstance(data,dict) and isinstance(data.get('source'),dict) and data['source'].get('kind')=='user':
                messages.append(row)
        if not messages:raise ValueError('checkpoint lacks a previously submitted Agent input')
        message=messages[-1];content=message['data'].get('content')
        if not isinstance(content,list) or len(content)!=1 or not isinstance(content[0],dict) or content[0].get('type')!='text' or not isinstance(content[0].get('text'),str) or not content[0]['text'].strip():
            raise ValueError('native continuation requires a single original text input')
        prompt=content[0]['text']
        return {'binding':{key:verified[key] for key in ('session_id','session_relative_path','session_sha256','minimum_seq')},
            'checkpoint_sha256':verified['archive_sha256'],'prompt':prompt,'input_seq':message['seq'],
            'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),
            'workspace_binding':workspace_binding or {'source':'recorded_execution_binding','host_root':str(self.workspace.resolve()),'native_workdir':verified['cwd']}}

    def claim(self,config,verified):
        if verified.get('worker_continuation') is False:
            loop_sha=verified['loop_checkpoint_sha256']
            folder=config.run_dir/'control/resumes'/loop_sha
            folder.parent.mkdir(parents=True,exist_ok=True)
            try:
                folder.mkdir(mode=0o700)
            except FileExistsError:
                if not self.retry_preexecution:
                    raise ValueError('this loop checkpoint has already been claimed for resume') from None
                retries=sorted(path for path in folder.glob('retry-[0-9][0-9][0-9][0-9]') if path.is_dir())
                folder=folder/('retry-'+str(len(retries)+1).zfill(4))
                folder.mkdir(mode=0o700)
            document={'schema_version':SCHEMA,'mode':CONFIGURED_LOOP_MODE,
                'loop_checkpoint_sha256':loop_sha,'research_recovery':self.research_recovery}
            if self.workspace is not None:
                document['workspace']=str(self.workspace)
            if verified.get('workspace_binding') is not None:
                document['workspace_binding']=verified['workspace_binding']
            (folder/'request.json').write_text(json.dumps(document,indent=2)+'\n',encoding='utf-8')
            return folder
        folder=config.run_dir/'control/resumes'/verified['checkpoint_sha256']
        folder.parent.mkdir(parents=True,exist_ok=True)
        try:
            folder.mkdir(mode=0o700)  # One continuation without an explicit safe retry.
        except FileExistsError:
            if not self.retry_preexecution:raise
            retries=sorted(path for path in folder.glob('retry-[0-9][0-9][0-9][0-9]') if path.is_dir())
            previous=retries[-1] if retries else folder
            outcome=previous/'outcome.json'
            if not outcome.is_file() or outcome.is_symlink():raise ValueError('previous continuation has no terminal retry evidence')
            state=json.loads(outcome.read_text())
            if state.get('terminal') is not True or state.get('phase')!='failed_before_worker_ready' or (previous/'agent_lease_ready.json').exists():
                raise ValueError('previous continuation is not safe for preexecution retry')
            pid=state.get('controller_pid')
            if type(pid) is not int or pid<=0:raise ValueError('retry predecessor identity is invalid')
            proc=Path('/proc')/str(pid)/'cmdline'
            if proc.is_file() and str(config.run_dir).encode() in proc.read_bytes():raise ValueError('retry predecessor controller is still active')
            folder=folder/('retry-'+str(len(retries)+1).zfill(4))
            folder.mkdir(mode=0o700)
        document={'schema_version':SCHEMA,'mode':'native_checkpoint_new_worker',
            'checkpoint':str(self.checkpoint),'workspace':str(self.workspace),
            'runtime_source_root':str(self.runtime_source_root),'checkpoint_sha256':verified['checkpoint_sha256'],
            'input_source':'repeat_last_submitted_native_input','input_seq':verified['input_seq'],
            'prompt_sha256':verified['prompt_sha256'],'session_id':verified['binding']['session_id']}
        document['successor_native_checkpoint']='required'
        document['retry_preexecution']=self.retry_preexecution
        document['research_recovery']=self.research_recovery
        if self.predecessor_episode is not None:
            document['predecessor_episode']=str(self.predecessor_episode.resolve())
        if verified.get('workspace_binding') is not None:
            document['workspace_binding']=verified['workspace_binding']
        (folder/'request.json').write_text(json.dumps(document,indent=2)+'\n',encoding='utf-8')
        return folder
