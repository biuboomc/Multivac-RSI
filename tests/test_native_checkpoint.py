"""Raw checkpoint identity/retention; decoder fixture is not real zstd proof."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.agent_cpu import run_agent_cpu_worker
from multivac_rsi.compute.lease import ExecResult
from multivac_rsi.runner.harness import HarnessCapabilities
from multivac_rsi.runner.native_checkpoint import ARCHIVE_REL, RECEIPT_REL, export_native_checkpoint, install_native_checkpoint, validate_native_checkpoint
from multivac_rsi.runner import trace_evidence
from multivac_rsi.runner.trace_evidence import AgentEvidenceSpec, TraceEvidenceError, TraceSource
from multivac_rsi.trace_retention import retain_worker_native_checkpoint


def fixture(root,monkeypatch,case='ok'):
    monkeypatch.setattr('multivac_rsi.runner.native_checkpoint._decode',lambda raw,format,limit:raw)
    profile=root/'profile';path=profile/'sessions/day/one/session.v3.jsonl.zstd'
    path.parent.mkdir(parents=True)
    rows=[{'type':'session','version':3,'id':'one','cwd':'/workspace','delegationDepth':0},
          {'type':'turn/start','seq':0},{'type':'tool/result','seq':1,'data':{'result':'retained research'}},
          {'type':'turn/end','seq':2}]
    if case=='secret':rows[2]['data']['result']='known-private-key'
    elif case=='gap':rows[2]['seq']=99
    elif case=='running':rows.pop()
    elif case=='identity':rows[0]['id']='other'
    elif case=='attachment':rows[2]['data']={'attachment':{'id':'dependency'}}
    path.write_bytes(('\n'.join(json.dumps(row) for row in rows)+'\n').encode())
    harness=SimpleNamespace(capabilities=lambda:HarnessCapabilities('dsh',True,native_checkpoint_export=True),
        trace_sources=lambda sid:(TraceSource(profile,path.relative_to(profile).as_posix(),'native/session.jsonl',format='zstd_jsonl'),))
    return harness,path


@pytest.mark.parametrize('case',['ok','secret','gap','running','identity','attachment'])
def test_exact_private_checkpoint_validates_before_publication(tmp_path,monkeypatch,case):
    harness,path=fixture(tmp_path,monkeypatch,case)
    target=tmp_path/'checkpoint.tar.gz'
    if case!='ok':
        with pytest.raises(TraceEvidenceError):
            export_native_checkpoint(harness,session_id='one',destination=target,max_bytes=65536,secrets=('known-private-key',))
        assert not target.exists()
        return
    receipt=export_native_checkpoint(harness,session_id='one',destination=target,max_bytes=65536)
    verified=validate_native_checkpoint(target,session_id='one',max_bytes=65536)
    assert receipt==verified and receipt['minimum_seq']==3
    spec=install_native_checkpoint(target,profile=tmp_path/'restored',session_id='one',max_bytes=65536)
    assert (tmp_path/'restored'/spec['session_relative_path']).read_bytes()==path.read_bytes()
    with pytest.raises(TraceEvidenceError,match='overwrite'):
        install_native_checkpoint(target,profile=tmp_path/'restored',session_id='one',max_bytes=65536)
    with pytest.raises(TraceEvidenceError,match='identity'):
        validate_native_checkpoint(target,session_id='other',max_bytes=65536)
    if os.name=='posix':assert target.stat().st_mode&0o777==0o600


@pytest.mark.parametrize('missing',[False,True])
def test_native_checkpoint_retained_before_worker_release(tmp_path,monkeypatch,missing):
    work=tmp_path/'worker';work.mkdir()
    if not missing:
        harness,path=fixture(work,monkeypatch)
        receipt=export_native_checkpoint(harness,session_id='one',destination=work/ARCHIVE_REL,max_bytes=65536)
        (work/RECEIPT_REL).write_text(json.dumps(receipt))
    calls=[]
    class Compute:
        @contextmanager
        def lease(self,spec,**kwargs):
            try:yield 'worker'
            finally:calls.append('release')
        def exec(self,*args,**kwargs):return ExecResult(0,json.dumps({'ok':True,'stop':'agent'}),'',1)
        def get(self,lease,path):
            calls.append(Path(path).name)
            if not Path(path).is_file():raise FileNotFoundError()
            return Path(path)
    for name in ('ensure_workspace_git_for_codex_sandbox','ensure_workspace_agents_for_codex_sandbox','_pull_worker_live_env'):
        monkeypatch.setattr('multivac_rsi.agent_cpu.'+name,lambda *args,**kwargs:None)
    spec=AgentEvidenceSpec(native_trace='disabled',native_checkpoint='required',max_bytes=65536)
    result=run_agent_cpu_worker(Compute(),image="registry.example/agent@sha256:"+"a"*64,prompt='task',harness='dsh',workdir=str(work),host_home=tmp_path/'other',
        session_id='one',evidence_dir=tmp_path/'host',native_evidence=spec,artifacts_resolve=lambda path:path)
    assert calls[-1]=='release' and calls.index('native_checkpoint_receipt.json')<calls.index('release')
    retained=json.loads((tmp_path/'host/native_checkpoint/retention_receipt.json').read_text())
    if missing:
        assert not retained['retained'] and result.exit_code!=0
        assert 'checkpoint_capture_error' in result.stdout
    else:
        assert retained['retained'] and result.exit_code==0
        (work/ARCHIVE_REL).unlink()
        validate_native_checkpoint(tmp_path/'host/native_checkpoint/native_checkpoint.tar.gz',session_id='one',max_bytes=65536)


def test_optional_checkpoint_failure_is_separate_from_trace_policy(tmp_path):
    class Missing:
        def get(self,*args):raise FileNotFoundError()
    spec=AgentEvidenceSpec.from_mapping({'native_trace':'required','native_checkpoint':'optional'})
    result=retain_worker_native_checkpoint(Missing(),None,workdir='/workspace',destination=tmp_path/'retained',
        engine='dsh',session_id='one',spec=spec,resolver=lambda path:path)
    assert not result['retained'] and result['mode']=='optional'


def test_zstd_loader_accepts_platform_discovery(monkeypatch):
    sentinel = object()
    calls = []
    monkeypatch.setattr(trace_evidence.ctypes.util, 'find_library', lambda name: 'platform-zstd')

    def load(name):
        calls.append(name)
        if name == 'platform-zstd':
            return sentinel
        raise AssertionError('platform discovery should be tried before fallback sonames')

    monkeypatch.setattr(trace_evidence.ctypes, 'CDLL', load)
    assert trace_evidence._zstd_library() is sentinel
    assert calls == ['platform-zstd']
