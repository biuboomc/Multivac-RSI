"""Abrupt controller exit after CPU release; fresh process finalizes evidence."""
import json
import os
from pathlib import Path
import subprocess
import sys
import pytest


@pytest.mark.parametrize('window',['released','sealed'])
def test_collected_output_finalizes_in_fresh_process_after_abrupt_exit(tmp_path,window):
    repository=Path(__file__).parents[2]
    script=r'''
import json,os,sys
from pathlib import Path
sys.path.insert(0,str(Path(sys.argv[1])/'tests'))
from conftest import make_task
from conformance.test_durable_compute_retention import RetainingFixture
from multivac_rsi.host import Host
from multivac_rsi.operation_evidence import OperationEvidence
from multivac_rsi.operation_record import OperationRecord
from multivac_rsi.service_receipts import ReceiptCapture
from multivac_rsi.service_execution import ServiceExecutionPolicy
from multivac_rsi.compute.lease import LeaseSpec,Role
from multivac_rsi.candidate import ArtifactRef
root=Path(sys.argv[2]);phase=sys.argv[3];window=sys.argv[4]
backend=RetainingFixture(root/'units')
host=Host.create(make_task(strict=False,train_gpu=0),backend,root/'run',resume=phase=='restore')
folder=host.run_dir/'control/operation'
if phase=='start':folder.mkdir()
evidence=OperationEvidence(kind='custom-output',root=folder,authority={'run':host.authority.fingerprint})
if phase=='start':
    source=host.artifacts.add_text('original input','input.txt')
    record=OperationRecord(evidence=evidence,identifier='original',binding='a'*64,
        payload={'request':'Agent-owned fixture'},inputs={'input':source},artifacts=host.artifacts,journal=host.trajectory_journal())
    capture=ReceiptCapture(host.host_compute());record.bind_capture(capture)
    lease=capture.compute.request(LeaseSpec(Role.TRAIN,'cpu',30,gpu=0));capture.compute.wait(lease,'READY',2)
    result=ServiceExecutionPolicy('tracked',.01).execute(capture.compute,lease,['python3','-c',"print('original output')"],10)
    output=host.artifacts.add_text(result.stdout,'output.txt')
    record.record_collection(capture,lease_id=lease,request_id='service-command',payload={'exit_code':0},outputs=[output])
    capture.compute.release(lease)
    if window=='sealed':
        evidence.seal_terminal('original',record.manifest_sha256,
            {'job_id':'original','state':'completed','binding_sha256':record.binding,
                'manifest_sha256':record.manifest_sha256,**capture.project()},[output])
        (folder/'original/record-state-interrupted.tmp').write_text('partial temp')
    (root/'original-counts.json').write_text(json.dumps({'starts':backend.starts,'provisions':backend.provisions}))
    os._exit(17) # no Host.close or graceful task finalization
if window=='sealed':
    record,snapshot=OperationRecord.restore_sealed(evidence=evidence,identifier='original',host=host)
    output=ArtifactRef(**snapshot['terminal']['outputs'][0])
    assert host.artifacts.read_text(output).strip()=='original output'
    record.repair_terminal_state()
else:
    record,capture,snapshot=OperationRecord.restore_collected(evidence=evidence,identifier='original',host=host)
    output=ArtifactRef(**snapshot['collection']['outputs'][0])
    assert host.artifacts.read_text(output).strip()=='original output'
    record.finish(capture,state='completed',outputs=[output],fields={'recovered_after_release':True})
state=evidence.terminal_snapshots(artifacts=host.artifacts,ledger=host.ledger)[0]['state']
(root/'restored-counts.json').write_text(json.dumps({'starts':backend.starts,'provisions':backend.provisions,
    'attachments':backend.attachments,'state':state['state'],'receipts':len(state['resource_receipts'])}))
backend.pool.shutdown(wait=True);host.close()
'''
    env={**os.environ,'PYTHONPATH':str(repository/'src')+os.pathsep+os.environ.get('PYTHONPATH','')}
    args=[sys.executable,'-c',script,str(repository),str(tmp_path)]
    started=subprocess.run([*args,'start',window],cwd=repository,env=env,capture_output=True,text=True,timeout=30)
    assert started.returncode==17,started.stderr
    restored=subprocess.run([*args,'restore',window],cwd=repository,env=env,capture_output=True,text=True,timeout=30)
    assert restored.returncode==0,restored.stderr
    assert json.loads((tmp_path/'original-counts.json').read_text())=={'starts':1,'provisions':1}
    assert json.loads((tmp_path/'restored-counts.json').read_text())=={
        'starts':0,'provisions':0,'attachments':0,'state':'completed','receipts':1}
