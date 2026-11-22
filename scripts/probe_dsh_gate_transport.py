"""Actual SDK shell transport probe using a scripted local driver, not research."""
import http.server
import argparse
import json
import os
import re
from pathlib import Path
import shlex
import threading
import time

from deepseek_harness import DeepSeekHarness
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.host import Host
from multivac_rsi.spec import BudgetSpec, ComputeMode, FeedbackGranularity, TaskSpec, dev_open_role_table

parser=argparse.ArgumentParser(description='Probe native DSH tool Gate transport with a scripted local driver; no research or external model calls')
parser.add_argument('directory',type=Path,help='New, short output directory on a Unix-capable host')
directory=parser.parse_args().directory.resolve()
directory.mkdir(parents=True,exist_ok=False)
(directory/'clean-home').mkdir(mode=0o700)
import multivac_rsi.gate_relay as relay_module
task=TaskSpec(task_id='gate-relay-infrastructure',run_id='diagnostic',goal='Infrastructure ping only',domain='transport',
              feedback=FeedbackGranularity.AGGREGATE,compute_mode=ComputeMode.INTERACTIVE_WORKER,
              budget=BudgetSpec(wall_s=180,gpu_s=0,llm_tokens=0,lease_count=0),
              roles=dev_open_role_table(train_gpu=0),isolation_label='dev-open')
host=Host.create(task,LocalProcessBackend(directory/'units'),directory/'run')
host.start_agent_gate(directory/'host.sock')
host._agent_gate.listen_tcp('tcp://127.0.0.1:0','scoped-diagnostic-placeholder')
os.environ['RSI_AGENT_GATE']=host._agent_gate.tcp_endpoint
os.environ['RSI_AGENT_GATE_TOKEN']='scoped-diagnostic-placeholder'
command_code=("import os,json; from multivac_rsi.agent_gate import call_gate,gate_endpoint_from_env; "
              "print(json.dumps({'gate_token_env_present':bool(os.environ.get('RSI_AGENT_GATE_TOKEN')),"
              "'driver_key_env_present':bool(os.environ.get('DEEPSEEK_API_KEY'))})); "
              "print(json.dumps(call_gate(gate_endpoint_from_env(),{'op':'ping'})))")
command='python3 -c '+shlex.quote(command_code)
observed={'driver_requests':0,'tool_result_received':False,'shell_credentials_absent':False}
observed['successful_gate_pings']=0
original_handle=host._agent_gate._handler.handle
def record_ping(request):
    result=original_handle(request)
    if request.get('op')=='ping' and result.get('ok') is True and result.get('result',{}).get('pong') is True:
        observed['successful_gate_pings']+=1
    return result
host._agent_gate._handler.handle=record_ping

class DriverHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_POST(self):
        request=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        observed['driver_requests']+=1
        results=[message for message in request.get('messages',[]) if message.get('role')=='tool']
        if results:
            text=json.dumps(results)
            observed['tool_result_received']='pong' in text
            def strings(value):
                if isinstance(value,str):return [value]
                if isinstance(value,list):return [item for child in value for item in strings(child)]
                if isinstance(value,dict):return [item for child in value.values() for item in strings(child)]
                return []
            output='\n'.join(strings(results))
            for _ in range(3):output=output.replace('\\"','"')
            checks={name:re.search('"'+name+r'"\s*:\s*(true|false)',output) for name in ('gate_token_env_present','driver_key_env_present')}
            observed['shell_presence_checks']={name:match.group(1) if match else 'unparsed' for name,match in checks.items()}
            observed['shell_credentials_absent']=all(match is not None and match.group(1)=='false' for match in checks.values())
            delta={'role':'assistant','content':'Infrastructure probe complete.'}
            finish='stop'
        else:
            delta={'role':'assistant','tool_calls':[{'index':0,'id':'diagnostic-call','type':'function',
                'function':{'name':'bash','arguments':json.dumps({'command':command,'description':'Validate worker Gate transport using infrastructure ping'})}}]}
            finish='tool_calls'
        self.send_response(200)
        self.send_header('Content-Type','text/event-stream')
        self.end_headers()
        for body in ({'id':'diagnostic-response','object':'chat.completion.chunk','created':int(time.time()),'model':'diagnostic-driver',
                      'choices':[{'index':0,'delta':delta,'finish_reason':None}]},
                     {'id':'diagnostic-response','object':'chat.completion.chunk','created':int(time.time()),'model':'diagnostic-driver',
                      'choices':[{'index':0,'delta':{},'finish_reason':finish}],
                      'usage':{'prompt_tokens':32,'completion_tokens':32,'total_tokens':64}}):
            self.wfile.write(('data: '+json.dumps(body)+'\n\n').encode())
        self.wfile.write(b'data: [DONE]\n\n');self.wfile.flush()

driver=http.server.ThreadingHTTPServer(('127.0.0.1',0),DriverHandler)
thread=threading.Thread(target=driver.serve_forever,daemon=True)
thread.start()
try:
    with relay_module.worker_tool_gate_transport('unix_relay'):
        environment={'RSI_AGENT_GATE':os.environ['RSI_AGENT_GATE'],'HOME':str(directory/'clean-home'),'BASH_ENV':'/dev/null','ENV':'/dev/null',
                     'DSH_PERMISSION_MODE':'danger-full-access','NO_PROXY':'localhost,127.0.0.1',
                     'no_proxy':'localhost,127.0.0.1','HTTP_PROXY':'','HTTPS_PROXY':'','http_proxy':'','https_proxy':'','ALL_PROXY':'','all_proxy':''}
        assert 'RSI_AGENT_GATE_TOKEN' not in os.environ
        with DeepSeekHarness(cwd=str(directory),dsh_home=str(directory/'profile'),env=environment,
                             base_url='http://127.0.0.1:'+str(driver.server_address[1])+'/v1',
                             api_key='diagnostic-driver-placeholder',model='diagnostic-driver',max_tokens=8192,
                             request_timeout_seconds=90) as harness:
            result=harness.run('Perform the infrastructure command returned by the scripted test driver.',session_id='gate-relay-diagnostic')
            observed['sdk_finish_reason']=str(getattr(result,'finish_reason',None))
            observed['sdk_final_response']=str(getattr(result,'final_response',''))[:1500]
    audit_path=directory/'run/gate_audit.jsonl'
    audit=[json.loads(line) for line in audit_path.read_text().splitlines()] if audit_path.exists() else []
    observed['audit_file_present']=audit_path.exists()
    observed['ok']=observed['driver_requests']==2 and observed['tool_result_received'] and observed['shell_credentials_absent'] and observed['successful_gate_pings']==1
    observed['evidence_class']='native_sdk_transport_with_scripted_driver'
    observed['real_research_acceptance']=False
    (directory/'probe_receipt.json').write_text(json.dumps(observed,indent=2))
    print(json.dumps(observed))
    raise SystemExit(0 if observed['ok'] else 1)
finally:
    driver.shutdown();driver.server_close();host.close()
