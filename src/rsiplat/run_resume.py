"""Explicit checkpoint continuation, not live worker reattachment."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tarfile

from rsiplat.agent_process import AgentProcessSpec
from rsiplat.runner.native_checkpoint import validate_native_checkpoint
from rsiplat.runner.trace_evidence import _decode

SCHEMA='rsiplat.run_resume.v1'


@dataclass(frozen=True)
class RunResume:
    checkpoint: Path
    workspace: Path
    runtime_source_root: Path
    retry_preexecution: bool = False
    legacy_workspace_evidence: Path | None = None

    @classmethod
    def load(cls,path):
        path=Path(path).resolve();raw=json.loads(path.read_text(encoding='utf-8'))
        required={'schema_version','mode','checkpoint','workspace','runtime_source_root'}
        if not isinstance(raw,dict) or not required<=set(raw) or set(raw)-required-{'retry_preexecution','legacy_workspace_evidence'}:
            raise ValueError('invalid run resume manifest')
        if raw['schema_version']!=SCHEMA or raw['mode']!='native_checkpoint_new_worker':
            raise ValueError('resume must explicitly select native checkpoint with a recreated worker')
        def resolve(key):
            value=raw[key]
            if not isinstance(value,str) or not value.strip():raise ValueError('resume paths are required')
            candidate=path.parent/value
            if candidate.is_symlink():raise ValueError('resume input cannot be a symlink')
            return candidate.resolve(strict=True)
        retry=raw.get('retry_preexecution',False)
        if type(retry) is not bool:raise ValueError('retry_preexecution must be boolean')
        evidence=resolve('legacy_workspace_evidence') if 'legacy_workspace_evidence' in raw else None
        return cls(resolve('checkpoint'),resolve('workspace'),resolve('runtime_source_root'),retry,evidence)

    def _legacy_workspace_binding(self,config,verified):
        evidence=self.legacy_workspace_evidence
        if evidence is None:
            raise ValueError('legacy run lacks workspace binding; explicit collector evidence is required')
        evidence=Path(evidence)
        if evidence.is_symlink() or evidence.name!='report.json' or evidence.resolve().parent.parent!=config.run_dir.resolve().parent:
            raise ValueError('legacy workspace evidence must be an independent run receipt')
        if evidence.resolve().parent==config.run_dir.resolve() or evidence.parent.is_symlink():
            raise ValueError('legacy workspace evidence must be an independent run receipt')
        receipt=json.loads(evidence.read_text(encoding='utf-8'))
        expected={'run':evidence.parent.name,'original_run':config.run_dir.name,
            'workspace_remount':self.workspace.name,'ok':True,'gpu':0,
            'new_model_calls':0,'new_evaluations':0,'exit_code':0,
            'session_sha256':verified['session_sha256'],'minimum_seq':verified['minimum_seq']}
        if any(type(receipt.get(key)) is not type(value) or receipt.get(key)!=value for key,value in expected.items()):
            raise ValueError('legacy workspace collector evidence differs')
        retained=self.checkpoint.parent/'retention_receipt.json'
        if retained.is_symlink() or not retained.is_file():
            raise ValueError('legacy workspace checkpoint retention evidence is missing')
        retention=json.loads(retained.read_text(encoding='utf-8'))
        if retention.get('source')!='legacy_native_file' or retention.get('retained') is not True or retention.get('collector_run')!=evidence.parent.name:
            raise ValueError('legacy workspace retention provenance differs')
        if any(retention.get(key)!=verified[key] for key in ('archive_sha256','session_sha256','session_id','minimum_seq')):
            raise ValueError('legacy workspace retained checkpoint differs')
        return {'source':'explicit_legacy_collector','evidence_path':str(evidence.resolve()),
            'evidence_sha256':hashlib.sha256(evidence.read_bytes()).hexdigest(),
            'host_root':str(self.workspace.resolve()),'native_workdir':verified['cwd']}

    def validate(self,config):
        if self.checkpoint.is_symlink() or self.runtime_source_root.is_symlink():raise ValueError('resume input cannot be a symlink')
        if config.transport!='compute_worker':raise ValueError('checkpoint continuation currently requires compute_worker')
        saved=config.run_dir/'control/run_config.json'
        if saved.is_symlink() or not saved.is_file() or json.loads(saved.read_text(encoding='utf-8'))!=config.to_dict():
            raise ValueError('resume configuration differs from the frozen run')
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
        legacy_binding=None
        if expected is None:
            legacy_binding=self._legacy_workspace_binding(config,verified)
        elif not isinstance(expected,str) or Path(expected).resolve()!=self.workspace.resolve():
            raise ValueError('retained workspace differs from recorded execution binding')
        terminal=config.run_dir/'agent_process/report.json'
        report=json.loads(terminal.read_text(encoding='utf-8'))
        if report.get('ok') is not False or report.get('stop') in {'agent','attempts','wall_time'}:
            raise ValueError('native continuation requires a failed predecessor Agent')
        # A terminal Agent does not imply the Host has drained its evaluators.
        launcher=config.run_dir/'launcher_receipt.json'
        if launcher.is_file():
            pid=json.loads(launcher.read_text()).get('controller_pid')
            if type(pid) is not int or pid<=0:raise ValueError('invalid predecessor controller identity')
            proc=Path('/proc')/str(pid)/'cmdline'
            if proc.is_file() and str(config.run_dir).encode() in proc.read_bytes():
                raise ValueError('predecessor controller is still active')
        if not (self.runtime_source_root/'src/rsiplat/runner/dsh_restore_server.mjs').is_file():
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
            'legacy_workspace_binding':legacy_binding}

    def claim(self,config,verified):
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
        if verified.get('legacy_workspace_binding') is not None:
            document['legacy_workspace_binding']=verified['legacy_workspace_binding']
        (folder/'request.json').write_text(json.dumps(document,indent=2)+'\n',encoding='utf-8')
        return folder
