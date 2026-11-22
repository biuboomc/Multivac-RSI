"""Reconstruct a fixed reference prefix from exact successful RPC transcripts.

This runs only the platform's known reference program, with no provider
credential or fresh model request. It does not resume the original worker,
grade rows, or replay an uncertain request. Arbitrary Agent code is refused.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

from multivac_rsi_evals_solvers.godel_eval import GodelProtocolError
from multivac_rsi.tool_rpc import FileToolRpcHost

REFERENCE_NORMALIZED_SHA256 = '6d8badc5606257c27b3b86e5acbfe1c3db68f3567860f63da11f750843275b4d'


def reconstruct_reference_prefix(source, prompts_file, private_rpc, *, expected_source_sha256, run_dir):
    source,prompts_file,private_rpc=map(Path,(source,prompts_file,private_rpc))
    raw=source.read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    normalized=source.read_text(encoding='utf-8').replace('\r\n','\n').encode('utf-8')
    if digest!=expected_source_sha256 or hashlib.sha256(normalized).hexdigest()!=REFERENCE_NORMALIZED_SHA256:
        raise GodelProtocolError('transcript reconstruction supports only the unchanged pinned reference')
    inputs=json.loads(prompts_file.read_text(encoding='utf-8'))
    tape={};transcripts=[];failed=[]
    for path in (private_rpc/'requests').glob('*.json'):
        request=json.loads(path.read_text(encoding='utf-8'))
        response_path=private_rpc/'responses'/path.name
        if not response_path.is_file():
            raise GodelProtocolError('RPC transcript lacks a definitive response receipt')
        response=json.loads(response_path.read_text(encoding='utf-8'))
        params=request.get('params',{})
        if (set(request)!={'version','id','method','params'} or request['version']!=1
            or request['id']!=path.stem or request['method']!='model.complete'
            or set(params)!={'index','prompt'} or type(params['index']) is not int
            or not isinstance(params['prompt'],str) or response.get('version')!=1
            or response.get('id')!=request['id'] or type(response.get('ok')) is not bool):
            raise GodelProtocolError('invalid reference RPC transcript identity')
        index=params['index']
        if index<0 or index>=len(inputs) or index in tape or index in failed:
            raise GodelProtocolError('reference transcript has duplicate or invalid row identity')
        transcripts.append((index,path.read_bytes(),response_path.read_bytes()))
        if response['ok']:
            if not isinstance(response.get('result'),str):
                raise GodelProtocolError('reference transcript omitted its model response')
            tape[index]=(params,response['result'])
        else:
            failed.append(index)
    count=0
    while count in tape:count+=1
    if count==0 or set(tape)!=set(range(count)) or any(index<count for index in failed):
        raise GodelProtocolError('reference transcript is not an unambiguous completed prefix')
    rows=inputs[:count]
    if any(set(row)!={'index','prompt'} or row['index']!=index or not isinstance(row['prompt'],str)
        for index,row in enumerate(rows)):
        raise GodelProtocolError('reference prompt inventory is invalid')
    # Verify the exact known reference's prompt transformation before executing.
    for index,row in enumerate(rows):
        expected='Solve the task carefully. Explain your reasoning privately, then return only the final answer.\n\n'+row['prompt']
        if tape[index][0]!={'index':index,'prompt':expected}:
            raise GodelProtocolError('recorded model request differs from the frozen reference')
    run_dir=Path(run_dir);run_dir.mkdir(mode=0o700,parents=True,exist_ok=False)
    run_dir.chmod(0o700)
    prefix=run_dir/'private_prompts.json';prefix.write_text(json.dumps(rows),encoding='utf-8');prefix.chmod(0o600)
    used=[]
    def complete(params):
        index=len(used)
        if index>=count or params!=tape[index][0]:
            raise GodelProtocolError('replay request differs from its exact transcript')
        used.append(index)
        return tape[index][1]
    stop=threading.Event()
    rpc=FileToolRpcHost(run_dir/'queue',run_dir/'private_replay_rpc',{'model.complete':complete},max_calls=count)
    thread=threading.Thread(target=rpc.serve,args=(stop,),daemon=True);thread.start()
    output=run_dir/'private_reconstructed_predictions.jsonl'
    try:
        from multivac_rsi.plugin_trees import package_dir
        worker=Path(__file__).with_name('godel_solver_worker.py')
        result=subprocess.run([sys.executable,'-I',str(worker),'--solver',str(source.resolve()),
            '--inputs',str(prefix.resolve()),'--queue',str((run_dir/'queue').resolve()),
            '--output',str(output.resolve()),'--rpc-timeout','30',
            '--runtime-src',str(package_dir('multivac_rsi').parent)],
            env={'PATH':os.defpath,'LANG':'C.UTF-8','PYTHONDONTWRITEBYTECODE':'1'},
            cwd=run_dir,capture_output=True,text=True,timeout=60)
        for name,text in [('private_stdout.log',result.stdout),('private_stderr.log',result.stderr)]:
            path=run_dir/name;path.write_text(text,encoding='utf-8');path.chmod(0o600)
        if result.returncode or used!=list(range(count)):
            raise GodelProtocolError('reference replay did not consume its exact completed transcript')
        predictions=[json.loads(line) for line in output.read_text(encoding='utf-8').splitlines()]
        if predictions!=[{'index':index,'answer':tape[index][1],'solver_sha256':digest} for index in range(count)]:
            raise GodelProtocolError('reference replay predictions differ from the recorded program execution')
        output.chmod(0o600)
        if source.read_bytes()!=raw:
            raise GodelProtocolError('frozen reference changed during reconstruction')
        transcript_digest=hashlib.sha256(b''.join(request+b'\0'+response+b'\0'
            for _index,request,response in sorted(transcripts))).hexdigest()
        report={'schema_version':'multivac_rsi.godel_reference_prefix_reconstruction.v1',
            'source_sha256':digest,'prompt_inventory_sha256':hashlib.sha256(prompts_file.read_bytes()).hexdigest(),
            'transcript_sha256':transcript_digest,'completed_prefix_rows':count,
            'failed_request_indexes':sorted(failed),'replayed_model_calls':len(used),'new_provider_calls':0,
            'predictions_sha256':hashlib.sha256(output.read_bytes()).hexdigest(),
            'original_worker_reattached':False,'scoring_complete':False,
            'arbitrary_solver_supported':False,'runtime_isolation_acceptance':False}
        path=run_dir/'reconstruction_receipt.json';path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');path.chmod(0o600)
        return report
    finally:
        stop.set();thread.join(timeout=1);rpc.close()
