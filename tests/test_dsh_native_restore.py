"""Native restore transport contract; scripted services are not real DSH proof."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from multivac_rsi.runner.dsh_restore import native_restore_patch


def checkpoint(tmp_path):
    profile=tmp_path/'profile';path=profile/'sessions/day/owned/session.v3.jsonl.zstd'
    path.parent.mkdir(parents=True);path.write_bytes(b'opaque native checkpoint')
    work=tmp_path/'work';work.mkdir()
    spec={'session_id':'owned','session_relative_path':'sessions/day/owned/session.v3.jsonl.zstd',
          'session_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'minimum_seq':7}
    return profile,work,spec,path


@pytest.mark.parametrize('damage',['none','content','path','session','digest','sequence','receipt','overlay'])
def test_checkpoint_validation_before_sdk_start(tmp_path,damage):
    profile,work,spec,path=checkpoint(tmp_path)
    if damage=='content':path.write_bytes(b'changed')
    elif damage=='path':spec['session_relative_path']='../owned/session.v3.jsonl.zstd'
    elif damage=='session':spec['session_id']='another'
    elif damage=='digest':spec['session_sha256']='broken'
    elif damage=='sequence':spec['minimum_seq']=True
    elif damage=='receipt':
        (work/'.rsi').mkdir();(work/'.rsi/native_resume_receipt.json').write_text('retained')
    elif damage=='overlay':
        patch=native_restore_patch(profile,work,spec);patch.write_text('[]')
    if damage=='none':
        patch=native_restore_patch(profile,work,spec)
        assert native_restore_patch(profile,work,spec)==patch
        rows=json.loads(patch.read_text())
        assert rows[0]=={'id':'sdk-jsonrpc-server','disabled':True}
        assert rows[1]['insert'][0]['config']['sessionId']=='owned'
        assert Path(rows[1]['insert'][0]['name']).read_bytes()==Path(__file__).parents[1].joinpath('src/multivac_rsi/runner/dsh_restore_server.mjs').read_bytes()
    else:
        with pytest.raises(ValueError):native_restore_patch(profile,work,spec)


@pytest.mark.parametrize('case',['ok','missing','active','cwd','sequence','wrong_id','image'])
def test_node_protocol_restores_existing_history_without_create(tmp_path,case):
    node=shutil.which('node')
    if not node:pytest.skip('Node is required to execute the actual JavaScript transport')
    profile,work,spec,path=checkpoint(tmp_path)
    native_restore_patch(profile,work,spec)
    module=Path(__file__).parents[1]/'src/multivac_rsi/runner/dsh_restore_server.mjs'
    fixture=tmp_path/'runtime.mjs'
    fixture.write_text('''import {apply} from MODULE;
import {writeFileSync} from 'node:fs';
const callbacks={}, log=[];
const ctx={
  on:(name,fn)=>{callbacks[name]=fn;return ()=>{};},
  effect:()=>{},
  get:name=>name==='loader'?{await:async()=>{}}:name==='llm'?{resolveCallConfig:async()=>{}}:undefined,
  sessionPersistence:{stat:async()=>CASE==='missing'?undefined:{header:{cwd:CASE==='cwd'?OTHER:CWD}}},
  agents:{get:id=>CASE==='active'?{}:agent,
    create:()=>{throw new Error('must never create');},
    resume:async options=>{log.push(options);return {agent,dispose:async()=>log.push('disposed')};}},
  root:{fiber:{dispose:async()=>writeFileSync(LOG,JSON.stringify(log))}},
};
const agent={id:'owned',session:{id:'owned',seq:CASE==='sequence'?2:7,header:{cwd:CWD}},
  followup:message=>{
    log.push({old_history:['original task','original tool feedback'],message});
    callbacks['session/event'](agent.session,{type:'message/inbox/received',data:{message}});
    callbacks['agent/status']({agent,status:'idle'});
  }};
if(CASE!=='active')ctx.agents.get=id=>log.length?agent:undefined;
apply(ctx,{sessionId:'owned',minimumSeq:7,cwd:CWD,receiptPath:RECEIPT});
'''.replace('MODULE',json.dumps(module.as_uri())).replace('CASE',json.dumps(case)).replace('OTHER',json.dumps(str(tmp_path))).replace('CWD',json.dumps(str(work))).replace('LOG',json.dumps(str(tmp_path/'calls.json'))).replace('RECEIPT',json.dumps(str(work/'.rsi/native_resume_receipt.json'))),encoding='utf-8')
    messages=[{'jsonrpc':'2.0','id':1,'method':'initialize','params':{'cwd':str(work),'provider':'fixture','model':'fixed-driver','maxTokens':65536}},
              {'jsonrpc':'2.0','id':2,'method':'session/prompt','params':{'sessionId':'another' if case=='wrong_id' else 'owned','contentBlocks':[{'type':'image','data':'x'}] if case=='image' else [{'type':'text','text':'Agent continuation'}]}}]
    proc=subprocess.Popen([node,str(fixture)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding='utf-8')
    try:
        def request(row):
            proc.stdin.write(json.dumps(row)+'\n');proc.stdin.flush()
            notifications=[]
            while True:
                line=proc.stdout.readline()
                assert line,proc.stderr.read()
                item=json.loads(line)
                if item.get('id')==row['id']:return item,notifications
                notifications.append(item)
        assert 'result' in request(messages[0])[0]
        reply,events=request(messages[1])
        if case=='ok':
            assert 'result' in reply
            receipt=json.loads((work/'.rsi/native_resume_receipt.json').read_text())
            assert receipt['operation']=='agents.resume' and receipt['restored_seq']==7
            assert receipt['created_new_session'] is False
            assert events and events[0]['params']['event']['data']['message']['content'][0]['text']=='Agent continuation'
        else:
            assert 'error' in reply
            assert not (work/'.rsi/native_resume_receipt.json').exists()
        request({'jsonrpc':'2.0','id':3,'method':'shutdown'})
        assert proc.wait(timeout=5)==0
        calls=json.loads((tmp_path/'calls.json').read_text())
        if case=='ok':
            assert calls[0]['resumeSessionId']=='owned'
            assert calls[1]['old_history']==['original task','original tool feedback']
            assert calls[1]['message']['content']==[{'type':'text','text':'Agent continuation'}]
        elif case in {'missing','active','cwd','wrong_id','image'}:assert calls==[]
    finally:
        if proc.poll() is None:proc.kill();proc.wait()
