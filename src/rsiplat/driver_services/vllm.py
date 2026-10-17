"""Managed vLLM Driver service; model, image, resources and runtime are config.

This supplies one managed Driver to any task, through Host Compute and the
existing budget/identity guard. It does not train, evaluate or select candidates.
Selected as ``driver_service.plugin: managed-vllm``; a self-iteration run
supplies the generation's weights as ``model_source``.
"""
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request

from rsiplat.driver_services.process_identity import LinuxProcessIdentityObserver

# Parsers shipped with the staged platform runtime, selectable by name.
TOOL_PARSER_PLUGINS = {'minicpm5': 'rsiplat/runtime_adapters/minicpm5_tool_parser.py'}


class ManagedVllmService:
    def __init__(self, *, image, model_source, runtime_source_root, context, output_allowance,
                 ttl_s, ready_timeout_s=7200, cpu=8, mem_gb=128, python='/usr/bin/python3.12',
                 port=8000, identity_profile='executable', environment=None, server_args=None,
                 tool_parser=None):
        from rsiplat.agent_cpu import assert_image_digest_pinned
        self.image = assert_image_digest_pinned(image)
        self.model_source = Path(model_source)
        self.runtime = Path(runtime_source_root)
        for value in (context, output_allowance, ttl_s, ready_timeout_s, cpu, mem_gb, port):
            if type(value) is not int or value <= 0:
                raise ValueError('service resources and limits must be positive integers')
        if port > 65535 or not self.model_source.is_dir() or not self.runtime.is_dir():
            raise ValueError('invalid managed service assets or port')
        if identity_profile not in {'executable','lifecycle'}:
            raise ValueError('invalid process identity profile')
        self.context=context; self.output=output_allowance; self.ttl=ttl_s
        self.ready_timeout=ready_timeout_s; self.cpu=cpu; self.mem=mem_gb
        self.python=python; self.port=port; self.identity_profile=identity_profile
        self.environment=dict(environment or {}); self.args=list(server_args or [])
        if any(not isinstance(k,str) or not isinstance(v,str) for k,v in self.environment.items()):
            raise ValueError('service environment must be strings')
        reserved={'--model','--served-model-name','--max-model-len','--port','--host'}
        if tool_parser is not None:
            # A platform-shipped parser is resolved inside the staged runtime;
            # free-form server args cannot select a different one alongside it.
            if tool_parser not in TOOL_PARSER_PLUGINS:
                raise ValueError('unknown platform tool parser')
            reserved|={'--tool-call-parser','--tool-parser-plugin','--enable-auto-tool-choice'}
        self.tool_parser=tool_parser
        if any(not isinstance(a,str) or a.split('=',1)[0] in reserved for a in self.args):
            raise ValueError('server args cannot override service identity or bounds')
        self.lease=None
        self.proxy_environment=None

    def prepare(self, host, driver):
        from rsiplat.agent_cpu import stage_platform_runtime
        from rsiplat.compute.lease import LeaseSpec,Role
        from rsiplat.driver_service import register_driver_service,DriverServiceGuard
        from rsiplat.agent_driver import OpenAICompatibleDriver
        from dataclasses import replace
        if driver.kind!='local_serve' or driver.api_protocol!='chat_completions' or driver.output_limit_parameter!='max_tokens' or driver.api_key_env:
            raise ValueError('this service supports a credential-free local chat Driver')
        self.compute=host.host_compute()
        self.lease=self.compute.request(LeaseSpec(Role.DEPLOY,self.image,self.ttl,gpu=1,cpu=self.cpu,mem_gb=self.mem,label='configured-driver'))
        from rsiplat.compute.readiness import wait_compute_ready
        wait_compute_ready(self.compute,self.lease,self.ready_timeout)
        self.compute.put(self.lease,self.model_source,'/job/model')
        env=stage_platform_runtime(self.compute,self.lease,self.runtime)
        address=self.compute.connect_exec(self.lease,['python3','-c','import socket;print(socket.gethostbyname(socket.gethostname()))'],timeout_s=30)
        if address.exit_code or address.timed_out:
            raise RuntimeError('cannot observe service address')
        environment={'PYTHONPATH':env['PYTHONPATH'],**self.environment}
        argv=['env',*[k+'='+v for k,v in environment.items()],self.python,'-m','vllm.entrypoints.openai.api_server',
              '--model','/job/model','--served-model-name',driver.model,'--host','0.0.0.0','--port',str(self.port),
              '--max-model-len',str(self.context),*self.args]
        if self.tool_parser is not None:
            argv+=['--enable-auto-tool-choice','--tool-call-parser',self.tool_parser,
                   '--tool-parser-plugin',env['PYTHONPATH']+'/'+TOOL_PARSER_PLUGINS[self.tool_parser]]
        endpoint=host.launch_vllm_serve(self.lease,weight_dir='/job/model',public_host=address.stdout.strip(),argv=argv,port=self.port)+'/v1'
        # Host transport must reach the internal service directly even when
        # its control shell inherits a download proxy. Preserve both dialects.
        self.proxy_environment={key:os.environ.get(key) for key in ('NO_PROXY','no_proxy')}
        bypass=','.join(filter(None,[os.environ.get('NO_PROXY',''),os.environ.get('no_proxy',''),address.stdout.strip()]))
        os.environ['NO_PROXY']=bypass
        os.environ['no_proxy']=bypass
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        deadline=time.monotonic()+self.ready_timeout
        while True:
            try:
                models=json.load(opener.open(endpoint+'/models',timeout=5))
                if not any(r['id']==driver.model and r['max_model_len']==self.context for r in models['data']):
                    raise ValueError('unexpected service model metadata')
                break
            except (OSError,ValueError):
                if host.serve_process_alive(self.lease,port=self.port) is False:
                    raise RuntimeError('Driver exited during startup')
                if time.monotonic()>=deadline:
                    raise TimeoutError('Driver did not become ready')
                time.sleep(5)
        pid_file=f'/tmp/vllm-serve-{self.port}.pid'
        observer=LinuxProcessIdentityObserver(self.compute,self.lease,pid_file=pid_file,python=self.python,identity_profile=self.identity_profile)
        identity_before=observer()
        self.compute.put(self.lease,Path(__file__).with_name('vllm_bound_probe.py'),'/job/service_bound_probe.py')
        proof=self.compute.connect_exec(self.lease,[self.python,'/job/service_bound_probe.py',f'http://127.0.0.1:{self.port}',
            driver.model,str(self.context),str(self.output),pid_file,'/job/service_bounds'],timeout_s=300)
        if proof.exit_code or proof.timed_out or observer()!=identity_before:
            raise RuntimeError('fresh Driver bounds verification failed')
        probe=json.loads(proof.stdout.strip().splitlines()[-1])
        if probe.get('ok') is not True:
            raise RuntimeError('Driver proof is not successful')
        binding=register_driver_service(host,name='configured-driver',lease_id=self.lease,base_url=endpoint,model=driver.model,identity_observer=observer)
        if binding.process_identity!=identity_before:
            raise RuntimeError('Driver identity changed before binding')
        # Fixed infrastructure inference follows the same reservation/settlement
        # and process guard as research calls. The negative test has no generation.
        live_driver=replace(driver,base_url=endpoint)
        guard=DriverServiceGuard(host,'configured-driver',live_driver,require_process_identity=True)
        measured=OpenAICompatibleDriver(live_driver,opener=opener.open,budget=host.budget,
            request_token_bound=lambda path,payload:self.context+1,request_context=guard.request)
        measured.request_json('/chat/completions',{'model':driver.model,
            'messages':[{'role':'user','content':'Reply OK.'}],'max_tokens':1})
        usage=measured.usage()
        short_usage={key:usage[key] for key in ('prompt_tokens','completion_tokens')}
        short_usage['total_tokens']=sum(short_usage.values())
        if not 0 < short_usage['completion_tokens'] <= 1:
            raise ValueError('service did not enforce completion allowance')
        replay_usage={}
        for field in ('reasoning_content','reasoning'):
            before=measured.usage()
            measured.request_json('/chat/completions',{'model':driver.model,'messages':[
                {'role':'user','content':'Inspect a tool status, then reply OK.'},
                {'role':'assistant','content':None,field:'Inspect the status before replying.',
                 'tool_calls':[{'id':'fixed-status','type':'function','function':{'name':'status','arguments':'{}'}}]},
                {'role':'tool','tool_call_id':'fixed-status','content':'running'}],
                'tools':[{'type':'function','function':{'name':'status','description':'Return a fixed status',
                          'parameters':{'type':'object','properties':{}}}}],'max_tokens':1})
            delta={key:measured.usage()[key]-before[key] for key in ('prompt_tokens','completion_tokens')}
            delta['total_tokens']=sum(delta.values())
            if not 0 < delta['completion_tokens'] <= 1:
                raise ValueError('service did not enforce replay completion allowance')
            replay_usage[field]=delta
        evidence=host.run_dir/'control/driver_service'
        evidence.mkdir()
        manifest={'schema_version':'rsiplat.vllm_context_bound.v1','base_url':endpoint,'model':driver.model,
            'max_model_len':self.context,'single_sequence_prompt_limit_verified':True,'completion_limit_verified':True,
            'reasoning_text_replay_verified':True,'reasoning_alias_text_replay_verified':True}
        for name in ('implementation','negative_test'):
            artifact=self.compute.get(self.lease,'/job/service_bounds/'+name+'.json')
            path=evidence/(name+'.json')
            path.write_bytes(host.artifacts.resolve(artifact).read_bytes())
            if name=='negative_test':
                negative=json.loads(path.read_text())
                negative['short_usage']=short_usage
                negative['reasoning_replay_usage']=replay_usage
                path.write_text(json.dumps(negative,indent=2)+'\n')
            manifest[name]={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        receipt=evidence/'reviewed_receipt.json'
        receipt.write_text(json.dumps(manifest,indent=2)+'\n')
        host.trajectory_journal().append('driver_service_prepared',lease_id=str(self.lease),model=driver.model,
            infrastructure_tokens=short_usage['total_tokens']+sum(row['total_tokens'] for row in replay_usage.values()),
            gpu=1,cpu=self.cpu,mem_gb=self.mem,identity_profile=self.identity_profile)
        self.endpoint=endpoint
        return {'base_url':endpoint,'service_binding':'configured-driver','bounds_options':
            {'receipt':str(receipt),'receipt_sha256':hashlib.sha256(receipt.read_bytes()).hexdigest()}}

    def served_model(self):
        """The weights and endpoint this service actually serves, after prepare."""
        if self.lease is None or getattr(self,'endpoint',None) is None:
            raise ValueError('managed Driver is not prepared')
        return {'lease_id':self.lease,'weight_dir':str(self.model_source),'serve_url':self.endpoint}

    def close(self, host):
        # Host.close drains fixed evaluations and releases all its own leases.
        # This is safe even after partially failed prepare; no external job exists.
        if self.proxy_environment is not None:
            for key,value in self.proxy_environment.items():
                if value is None:
                    os.environ.pop(key,None)
                else:
                    os.environ[key]=value
            self.proxy_environment=None
