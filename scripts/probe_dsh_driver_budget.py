"""Actual installed DSH + scoped streaming proxy; scripted provider, no paid API."""
import http.server
import json
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
import uuid

import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--output-root',type=Path,required=True)
parser.add_argument('--sdk-path',type=Path)
parser.add_argument('--fault-mode',choices=['none','truncated'],default='none')
parser.add_argument('--configured-entry',action='store_true',help='Use the normal Host local-process entry and a registered diagnostic bounds plugin')
parser.add_argument('--worker-launch-json',type=Path,help='Reuse reviewed compute/image/gate selection for a separate zero-GPU configured-worker diagnostic')
args=parser.parse_args()
if args.worker_launch_json and not args.configured_entry:parser.error('--worker-launch-json requires --configured-entry')
if args.sdk_path:sys.path.insert(0,str(args.sdk_path.resolve()))
from deepseek_harness import DeepSeekHarness
from multivac_rsi.agent_driver import AgentDriverSpec,OpenAICompatibleDriver
from multivac_rsi.budget import Budget,Ledger,LedgerKind
from multivac_rsi.spec import BudgetSpec
from multivac_rsi.driver_proxy import DriverStreamProxy
from multivac_rsi.runner.engines import _dsh_compatible_provider_patch
from multivac_rsi.runner.harness import HarnessCapabilities
from multivac_rsi.runner.native_checkpoint import export_native_checkpoint,validate_native_checkpoint
from multivac_rsi.runner.trace_evidence import TraceSource
from multivac_rsi.runner.dsh_tool_capabilities import standing_tool_patch

run=args.output_root.resolve()/('sdk-driver-budget-proxy-20261011-'+uuid.uuid4().hex[:10])
workspace=run/'workspace';workspace.mkdir(parents=True)
print(json.dumps({'diagnostic_run':str(run),'configured_entry':args.configured_entry}),flush=True)
profile=workspace/'profile';profile.mkdir()
sid='driver-budget-scripted-probe'
observed={'external_model_calls':0,'gpu_leases':0,'research_acceptance':False,'upstream_requests':0,'allowances':[]}
class Provider(http.server.BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_POST(self):
        body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        observed['upstream_requests']+=1
        number=observed['upstream_requests'];observed['allowances'].append(body.get('max_tokens'))
        if args.fault_mode=='truncated':
            payload=('data: '+json.dumps({'id':'truncated-response','object':'chat.completion.chunk',
                'created':int(time.time()),'model':'scripted-budget-provider',
                'choices':[{'index':0,'delta':{'role':'assistant','content':'partial diagnostic'},'finish_reason':None}],
                'usage':None})+'\n\n').encode()
            self.send_response(200);self.send_header('Content-Type','text/event-stream')
            self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)
            return
        if number>2:
            self.send_response(500);self.end_headers();return
        delta={'role':'assistant','tool_calls':[{'index':0,'id':'scripted-call-'+str(number),'type':'function',
            'function':{'name':'bash','arguments':json.dumps({'command':':','description':'Scripted budget tool-loop probe'})}}]}
        chunks=[]
        for content,finish in ((delta,None),({},'tool_calls')):
            chunks.append({'id':'scripted-response-'+str(number),'object':'chat.completion.chunk',
                'created':int(time.time()),'model':'scripted-budget-provider',
                'choices':[{'index':0,'delta':content,'finish_reason':finish}],
                'usage':{'prompt_tokens':32,'completion_tokens':32,'total_tokens':64}})
        payload=b''.join(('data: '+json.dumps(chunk)+'\n\n').encode() for chunk in chunks)+b'data: [DONE]\n\n'
        self.send_response(200);self.send_header('Content-Type','text/event-stream')
        self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)
server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Provider)
threading.Thread(target=server.serve_forever,daemon=True).start()
if args.configured_entry:
    from probe_configured_driver_entry import run_configured_probe
    try:
        report=run_configured_probe(run,server,observed,args)
    finally:
        server.shutdown();server.server_close()
    with (run/'report.json').open('x') as stream:json.dump(report,stream,indent=2);stream.write('\n')
    print(json.dumps(report),flush=True)
    raise SystemExit(0 if report['ok'] else 1)
budget=Budget(BudgetSpec(wall_s=180,llm_tokens=128),Ledger(run/'ledger.jsonl'))
driver=OpenAICompatibleDriver(AgentDriverSpec(kind='local_serve',base_url=f'http://127.0.0.1:{server.server_port}/v1',
    model='scripted-budget-provider',timeout_s=60),budget=budget,request_token_bound=lambda path,body:64)
report={'ok':False,'run':run.name,**observed,'stage':'sdk_start'}
try:
    with DriverStreamProxy(driver) as proxy:
        patch=_dsh_compatible_provider_patch(profile,base_url=proxy.base_url,model=driver.spec.model,
            max_tokens=128000,timeout_s=60,output_limit_parameter='max_tokens')
        standing=standing_tool_patch(profile,'disabled')
        with DeepSeekHarness(cwd=str(workspace),dsh_home=str(profile),base_url=proxy.base_url,
                api_key=proxy.api_key,provider='multivac-rsi-compatible',model=driver.spec.model,max_tokens=128000,
                request_timeout_seconds=60,env={'DSH_PERMISSION_MODE':'danger-full-access',
                    'DSH_APPROVAL_POLICY':'never','NO_PROXY':'localhost,127.0.0.1'},
                patches=(str(patch),str(standing))) as harness:
            report['stage']='sdk_run'
            result=harness.run('Run the fixed scripted infrastructure diagnostic.',session_id=sid)
            events=result.events
            if args.fault_mode=='truncated':
                second=harness.run('Continue the scripted infrastructure diagnostic.',session_id=sid)
                events=(*events,*second.events)
                report['second_finish_reason']=second.finish_reason
            (run/'sdk_events.json').write_text(json.dumps(events,indent=2)+'\n')
            report.update(finish_reason=result.finish_reason,event_count=len(events),stage='checkpoint')
        matches=[p for p in (profile/'sessions').rglob('session.v3.jsonl.zstd') if p.parent.name==sid]
        assert len(matches)==1
        source=matches[0]
        facade=SimpleNamespace(capabilities=lambda:HarnessCapabilities('dsh',True),
            trace_sources=lambda _: (TraceSource(profile,source.relative_to(profile).as_posix(),'native/session.jsonl',
                format='zstd_jsonl',kind='native_jsonl'),))
        destination=run/'native_checkpoint.tar.gz'
        captured=export_native_checkpoint(facade,session_id=sid,destination=destination,max_bytes=67108864,
            secrets=(proxy.api_key,))
        verified=validate_native_checkpoint(destination,session_id=sid,max_bytes=67108864,secrets=(proxy.api_key,))
        report['checkpoint']={'valid':True,'archive_sha256':verified['archive_sha256'],'minimum_seq':verified['minimum_seq']}
        report['stage']='verified'
except Exception as error:
    report['error_type']=type(error).__name__
finally:
    server.shutdown();server.server_close()
report.update(observed,remaining_tokens=budget.remaining().llm_tokens,
    settled_requests=len(budget.ledger.of_kind(LedgerKind.LLM)),fault_mode=args.fault_mode)
if args.fault_mode=='truncated':
    report['ok']=bool(report.get('checkpoint',{}).get('valid') and observed['upstream_requests']==1
        and observed['allowances']==[128000] and report['settled_requests']==0 and report['remaining_tokens']==64)
else:
    report['ok']=bool(report.get('checkpoint',{}).get('valid') and observed['upstream_requests']==2
        and observed['allowances']==[128000,128000] and report['settled_requests']==2 and report['remaining_tokens']==0)
with (run/'report.json').open('x') as stream:json.dump(report,stream,indent=2);stream.write('\n')
print(json.dumps(report),flush=True)
