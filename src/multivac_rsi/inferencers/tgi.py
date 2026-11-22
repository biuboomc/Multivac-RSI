"""Configured TGI batch generation on a frozen target checkpoint.

The shape is the vLLM, SGLang, LMDeploy and MLX-LM adapters': one leased INFER
unit, one worker that verifies what it was handed, generates, and writes
``predictions.json``.

**This drives TGI as a batch generator over its own local HTTP server, and it
is not the managed serving contract.** TGI ships no Python API at all -- the
router is Rust and the image's only pip distribution is the shard server -- so
a worker has no in-process engine to call the way the SGLang and MLX-LM
workers do. It starts ``text-generation-launcher`` inside the unit and posts to
it on loopback. That is the same arrangement as those adapters differing only
in how the engine is addressed, which is a property of TGI rather than a
preference. What this does **not** do is exercise
``multivac_rsi.driver_services.contract.ManagedModelService``, the contract TGI
would fit if a run wanted it to serve a Driver; that contract has two
implementations already and neither has ever been launched on this cluster, so
it stays unexercised and a third implementation would not have changed that.

Everything below was read off a running instance of the pinned digest on one
H200 (``adpsmoke-tgiprobe-20261104-150409-49803936``), not from upstream docs:

* ``/generate`` answers ``{"generated_text", "details": {"finish_reason",
  "generated_tokens", "prefill", "seed", "tokens"}}``.
* ``details.prefill`` comes back **empty** with ``details: true`` alone, and --
  measured, not assumed -- it stays empty with ``decoder_input_details: true``
  as well: the fifth smoke run had the router echo both flags back on a request
  it answered in 150ms and returned no prefill, which is why the adapter refused
  the result. The other half is on the launcher, ``--enable-prefill-logprobs``,
  because 3.x chunks prefill by default and keeps the per-token prefill detail
  off unless it is asked for. Both are needed, so the adapter sends the request
  flags and a configuration that wants the alignment check has to pass that
  launcher argument; with no prefill the adapter fails rather than skipping the
  check. An earlier version of this paragraph claimed the request flag alone was
  enough. That was inferred from the shape of the API after a probe which had
  only ever sent ``details: true``, and inferring one flag's behaviour from
  another flag's measurement is how a probe produces a false finding.
* ``/health`` answers **200 with an empty body**, so readiness is a status
  check and nothing is parsed from it. The first probe written here ran
  ``json.loads`` on that empty body, swallowed the error in its retry loop, and
  reported a server that had logged ``Connected`` thirty seconds in as
  unreachable for five and a half minutes. The pod's loopback was never the
  problem -- a separate probe bound ``127.0.0.1`` and reached it with 200.

``sampling.n`` is the adapter's, as in the other three: TGI's ``best_of``
returns one sequence plus alternatives rather than n independent samples, so
the worker issues n requests per item and groups by position. ``n`` above 1
needs ``do_sample`` on, because greedy decoding repeated is one string n times.

``triton_cache_manager: same_directory`` installs the platform's Triton cache
manager, which publishes a compiled file from the directory it will live in. The
units here refuse a cross-directory rename with EXDEV -- Landlock ABI 1 has no
ACCESS_FS_REFER, so a rename is allowed only within one directory -- and Triton
publishes from ``<key>/tmp.pid_<n>_<uuid>/`` into ``<key>/``. Measured twice:
moving the cache to the pod's own disk did not help, because the location was
never the problem. Unlike the SGLang adapter, which exports it through
``os.environ`` because it spawns its own children, this exports it into the
environment handed to the launcher: TGI's shards are started by the Rust router,
which inherits that and nothing else.

``launcher`` is configurable so the contract can be tested without TGI: the
tests point it at a stub that serves the same JSON. It defaults to the path the
pinned image carries.
"""
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping

from multivac_rsi.candidate import CandidateKind
from multivac_rsi.compute.lease import LeaseSpec, Role
from multivac_rsi.config_snapshot import freeze_json, thaw_json
from multivac_rsi.inference import InferenceCapabilities

#: ``/generate`` parameters the adapter owns, because the output protocol or an
#: identity check depends on each of them.
RESERVED_PARAMETERS = frozenset({"details", "decoder_input_details", "max_new_tokens",
                                 "best_of", "seed", "return_full_text"})

_WORKER = '''import argparse,hashlib,json,os,pathlib,subprocess,tempfile,time,urllib.request
from importlib.metadata import version
def identity(path):
    h=hashlib.sha256()
    files=sorted(p for p in path.rglob('*') if p.is_file()) if path.is_dir() else [path]
    for file in files:
        if file.is_symlink():raise RuntimeError('inference input contains a link')
        if path.is_dir():
            relative=file.relative_to(path).as_posix().encode();h.update(len(relative).to_bytes(4,'big')+relative)
        with file.open('rb') as stream:
            for chunk in iter(lambda:stream.read(1048576),b''):h.update(chunk)
    return h.hexdigest()
def verify():
    if identity(model)!=CONFIG['model_sha256'] or identity(items)!=CONFIG['items_sha256']:
        raise RuntimeError('inference input identity differs')
    if {name:version(name) for name in CONFIG['dependencies']}!=CONFIG['dependencies']:
        raise RuntimeError('inference dependency version differs')
parser=argparse.ArgumentParser()
for name in ('candidate','items','out'):parser.add_argument('--'+name,required=True)
args=parser.parse_args()
model=pathlib.Path(args.candidate);items=pathlib.Path(args.items);out=pathlib.Path(args.out)
verify()
from transformers import AutoTokenizer
rows=json.loads(items.read_text(encoding='utf-8'))['items']
sampling=dict(CONFIG['sampling']);count=sampling.pop('n',1);limit=sampling.pop('max_new_tokens')
chat=CONFIG.get('chat')
tokenizer=AutoTokenizer.from_pretrained(str(model))
if chat is None:
    rendered=[row['prompt'] for row in rows]
else:
    rendered=[tokenizer.apply_chat_template([{'role':'user','content':row['prompt']}],tokenize=False,
        add_generation_prompt=True,**(chat.get('template_kwargs') or {})) for row in rows]
encoded=[tokenizer(text,add_special_tokens=False)['input_ids'] for text in rendered]
if any(not ids for ids in encoded):raise RuntimeError('inference prompt tokenized empty')
port=CONFIG['port'];base='http://127.0.0.1:%d'%port
environment=dict(os.environ);environment.update(CONFIG['server_env'])
if CONFIG.get('triton_cache_source'):
    compat=tempfile.mkdtemp(prefix='rsi-compat-')
    pathlib.Path(compat,'triton_same_directory.py').write_text(CONFIG['triton_cache_source'],encoding='utf-8')
    environment['PYTHONPATH']=compat+os.pathsep+environment.get('PYTHONPATH','')
    environment['TRITON_CACHE_MANAGER']='triton_same_directory:SameDirectoryFileCacheManager'
log=open('/tmp/tgi-launcher.log','w')
server=subprocess.Popen([CONFIG['launcher'],'--model-id',str(model),'--port',str(port),
    '--hostname','127.0.0.1',*CONFIG['launcher_args']],env=environment,stdout=log,stderr=subprocess.STDOUT)
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def post(payload,timeout):
    request=urllib.request.Request(base+'/generate',data=json.dumps(payload).encode(),
        headers={'Content-Type':'application/json'})
    with opener.open(request,timeout=timeout) as answer:return json.loads(answer.read())
try:
    ready=False;deadline=time.time()+CONFIG['ready_timeout_s']
    while time.time()<deadline:
        if server.poll() is not None:raise RuntimeError('tgi launcher exited during startup with %r'%server.returncode)
        try:
            # 200 with an EMPTY body; nothing is parsed from it.
            with opener.open(base+'/health',timeout=5) as answer:
                if answer.status==200:ready=True;break
        except Exception:time.sleep(2)
    if not ready:raise RuntimeError('tgi did not become ready')
    predictions=[]
    for index,row in enumerate(rows):
        completions=[]
        for _sample in range(count):
            body=post({'inputs':rendered[index],'parameters':{**sampling,'max_new_tokens':limit,
                'details':True,'decoder_input_details':True}},CONFIG['request_timeout_s'])
            detail=body.get('details') if isinstance(body,dict) else None
            if not isinstance(body.get('generated_text'),str) or not isinstance(detail,dict):
                raise RuntimeError('inference output shape differs')
            prefill=detail.get('prefill')
            if not isinstance(prefill,list) or not prefill:
                raise RuntimeError('tgi returned no prefill; decoder_input_details did not take effect')
            if len(prefill)!=len(encoded[index]):raise RuntimeError('inference prompt alignment differs')
            if type(detail.get('generated_tokens')) is not int:raise RuntimeError('inference token counts are not measured')
            completions.append({'text':body['generated_text'],'tokens':detail['generated_tokens'],
                                'finish_reason':detail.get('finish_reason')})
        predictions.append({'id':row['id'],'outputs':completions,'prompt_tokens':len(encoded[index])})
finally:
    server.terminate()
    try:server.wait(timeout=120)
    except Exception:server.kill()
    log.close()
    print(pathlib.Path('/tmp/tgi-launcher.log').read_text(errors='replace')[-3000:])
verify()
out.mkdir(parents=True,exist_ok=True)
(out/'predictions.json').write_text(json.dumps({'schema_version':'multivac_rsi.tgi_batch.v1',
    'model_sha256':CONFIG['model_sha256'],'items_sha256':CONFIG['items_sha256'],
    'protocol_sha256':CONFIG['protocol_sha256'],'dependency_versions':CONFIG['dependencies'],
    'predictions':predictions},ensure_ascii=False,allow_nan=False),encoding='utf-8')
'''


@dataclass(frozen=True)
class TgiBatchAdapter:
    lease: LeaseSpec
    version: str
    sampling: Mapping[str, object] = field(default_factory=dict)
    dependencies: Mapping[str, str] = field(default_factory=dict)
    python: str = 'python3'
    env: Mapping[str, str] = field(default_factory=dict)
    chat: Mapping[str, object] | None = None
    launcher: str = '/usr/local/bin/text-generation-launcher'
    launcher_args: tuple = ()
    server_env: Mapping[str, str] = field(default_factory=dict)
    port: int = 8080
    ready_timeout_s: int = 1800
    request_timeout_s: int = 600
    triton_cache_manager: str = 'native'

    def __post_init__(self):
        if not isinstance(self.lease,LeaseSpec) or self.lease.role is not Role.INFER:raise ValueError('TGI target inference requires an INFER lease')
        if (any(type(getattr(self.lease,name)) is not int for name in ('timeout_s','gpu','mem_gb','disk_gb'))
                or type(self.lease.cpu) not in (int,float) or not math.isfinite(self.lease.cpu)):
            raise ValueError('inference resource types must be valid numeric quantities')
        if not isinstance(self.version,str) or not self.version.strip():raise ValueError('TGI version must be pinned')
        if not isinstance(self.python,str) or not self.python.strip():raise ValueError('inference interpreter is required')
        if not isinstance(self.launcher,str) or not self.launcher.startswith('/'):raise ValueError('TGI launcher must be an absolute path')
        if self.triton_cache_manager not in ('native','same_directory'):
            raise ValueError('triton_cache_manager must be native or same_directory')
        for name in ('sampling','dependencies','env','server_env'):
            if not isinstance(getattr(self,name),Mapping):raise ValueError(name+' must be an object')
            object.__setattr__(self,name,freeze_json(getattr(self,name)))
        if not isinstance(self.launcher_args,(list,tuple)) or any(not isinstance(a,str) or not a for a in self.launcher_args):
            raise ValueError('TGI launcher arguments must be non-empty strings')
        object.__setattr__(self,'launcher_args',tuple(self.launcher_args))
        # The weights, the address and the host are bound by the contract.
        if {'--model-id','--port','--hostname'}&set(self.launcher_args):
            raise ValueError('TGI model, port and host are bound to the submitted checkpoint and lease')
        pins=thaw_json(self.dependencies)
        if 'text-generation-server' in pins and pins['text-generation-server']!=self.version:
            raise ValueError('TGI version declarations conflict')
        pins['text-generation-server']=self.version
        if any(not isinstance(n,str) or not n.strip() or not isinstance(v,str) or not v.strip() for n,v in pins.items()):
            raise ValueError('inference dependency pins must be explicit strings')
        object.__setattr__(self,'dependencies',freeze_json(pins))
        for name in ('env','server_env'):
            if any(not isinstance(k,str) or not k or not isinstance(v,str) for k,v in getattr(self,name).items()):
                raise ValueError('inference '+name+' must contain strings')
        if self.chat is not None:
            if not isinstance(self.chat,Mapping) or set(self.chat)-{'template_kwargs'} or not isinstance(self.chat.get('template_kwargs',{}),Mapping):
                raise ValueError('chat configures only template_kwargs')
            object.__setattr__(self,'chat',freeze_json(self.chat))
        if any(type(getattr(self,n)) is not int or getattr(self,n)<1 for n in ('port','ready_timeout_s','request_timeout_s')):
            raise ValueError('TGI port and timeouts must be positive integers')
        count=self.sampling.get('n',1)
        if type(count) is not int or count<1:raise ValueError('sampling n must be a positive integer')
        limit=self.sampling.get('max_new_tokens')
        if type(limit) is not int or limit<1:raise ValueError('sampling max_new_tokens must be a positive integer')
        reserved=sorted(RESERVED_PARAMETERS&set(self.sampling)-{'max_new_tokens'})
        if reserved:raise ValueError('TGI parameters bound by this protocol: '+', '.join(reserved))
        if count>1 and self.sampling.get('do_sample') is not True:
            raise ValueError('more than one sample needs do_sample true; TGI decodes greedily by default')
        json.dumps({'sampling':thaw_json(self.sampling)},allow_nan=False)

    def capabilities(self):
        return InferenceCapabilities('tgi',frozenset({'text'}),input_contract={
            'format':'json',
            'schema':{'type':'object','required':['items'],'additionalProperties':False,
                'properties':{'items':{'type':'array','minItems':1,
                    'items':{'type':'object','required':['id','prompt'],'additionalProperties':False,
                        'properties':{'id':{'type':'string','minLength':1},'prompt':{'type':'string'}}}}}},
            'constraints':['All item IDs must be distinct.',
                'Each prompt is sent to /generate as given; no chat template is applied.' if self.chat is None else
                'Each prompt is one user message rendered by the checkpoint chat template with '
                +json.dumps(thaw_json(self.chat).get('template_kwargs',{}),sort_keys=True)+'.',
                'Generation runs against a TGI server the worker starts inside the lease on loopback.'],
            'sampling':thaw_json(self.sampling)})

    def validate_retained_resource(self,spec,candidate):
        from dataclasses import asdict
        configured=self.lease
        expected=LeaseSpec(Role.INFER,configured.image,configured.timeout_s+120,gpu=configured.gpu,
            gpu_mem_gb=configured.gpu_mem_gb,cpu=configured.cpu,mem_gb=configured.mem_gb,disk_gb=configured.disk_gb,label=f'infer:{candidate.id}')
        if dict(spec)!={**asdict(expected),'role':Role.INFER.value}:
            raise ValueError('running inference resource differs from its configured environment')

    def project_outputs(self,result,*,artifacts):
        if not result.ok:raise ValueError('failed inference has no public output')
        return self.project_artifact(result.outputs,artifacts=artifacts)

    def project_artifact(self,outputs,*,artifacts):
        return json.loads((Path(artifacts.resolve(outputs))/'predictions.json').read_text(encoding='utf-8'))

    @property
    def protocol_sha256(self):
        body={'worker':_WORKER,'image':self.lease.image,'version':self.version,
              'sampling':thaw_json(self.sampling),'dependencies':thaw_json(self.dependencies),
              'python':self.python,'env':thaw_json(self.env),'launcher':self.launcher,
              'launcher_args':list(self.launcher_args),'server_env':thaw_json(self.server_env),
              'port':self.port}
        if self.triton_cache_manager!='native':
            body['triton_cache_manager']=self.triton_cache_manager
        if self.chat is not None:  # raw-prompt protocols keep their digest
            body['chat']=thaw_json(self.chat)
        return hashlib.sha256(json.dumps(body,sort_keys=True,allow_nan=False).encode()).hexdigest()

    def validate_inputs(self,candidate,items,*,artifacts):
        if candidate.kind is not CandidateKind.WEIGHTS or len(candidate.artifacts)!=1 or not candidate.artifacts[0].is_dir:
            raise ValueError('TGI requires one full checkpoint directory candidate')
        artifacts.resolve(candidate.artifacts[0])
        payload=json.loads(artifacts.read_text(items))
        rows=payload.get('items') if isinstance(payload,dict) else None
        if (not isinstance(payload,dict) or set(payload)!={'items'} or not isinstance(rows,list) or not rows or any(not isinstance(row,dict) or set(row)!={'id','prompt'}
                or not isinstance(row['id'],str) or not row['id'] or not isinstance(row['prompt'],str) for row in rows)
                or len({row['id'] for row in rows})!=len(rows)):
            raise ValueError('inference items require distinct IDs and text prompts')
        config={'model_sha256':candidate.artifacts[0].sha256,'items_sha256':items.sha256,
                'protocol_sha256':self.protocol_sha256,
                'sampling':thaw_json(self.sampling),'dependencies':thaw_json(self.dependencies),
                'chat':thaw_json(self.chat) if self.chat is not None else None,
                'launcher':self.launcher,'launcher_args':list(self.launcher_args),
                'server_env':thaw_json(self.server_env),'port':self.port,
                'ready_timeout_s':self.ready_timeout_s,'request_timeout_s':self.request_timeout_s}
        if self.triton_cache_manager=='same_directory':
            config={**config,'triton_cache_source':(Path(__file__).parents[1]/'runtime_compat/triton_cache.py').read_text(encoding='utf-8')}
        return config,rows

    def run(self,candidate,items,*,service,artifacts):
        config,rows=self.validate_inputs(candidate,items,artifacts=artifacts)
        source='import json\nCONFIG=json.loads('+repr(json.dumps(config,allow_nan=False))+')\n'+_WORKER
        runner=artifacts.add_text(source,'tgi_batch.py')
        result=service.run(candidate,items,runner=runner,gpu=self.lease.gpu,timeout_s=self.lease.timeout_s,
            image=self.lease.image,cpu=self.lease.cpu,mem_gb=self.lease.mem_gb,disk_gb=self.lease.disk_gb,
            python=self.python,env=thaw_json(self.env),gpu_mem_gb=self.lease.gpu_mem_gb)
        return self.validate_result(result,candidate,items,artifacts=artifacts)

    def validate_result(self,result,candidate,items,*,artifacts):
        config,rows=self.validate_inputs(candidate,items,artifacts=artifacts)
        if result.ok:
            output=json.loads((Path(artifacts.resolve(result.outputs))/'predictions.json').read_text(encoding='utf-8'))
            if (output.get('schema_version')!='multivac_rsi.tgi_batch.v1' or output.get('model_sha256')!=config['model_sha256']
                    or output.get('items_sha256')!=items.sha256 or output.get('protocol_sha256')!=self.protocol_sha256
                    or output.get('dependency_versions')!=thaw_json(self.dependencies)
                    or not isinstance(output.get('predictions'),list) or [row.get('id') for row in output['predictions']]!=[row['id'] for row in rows]):
                raise ValueError('TGI output identity or sample alignment differs')
            for row in output['predictions']:
                values=row.get('outputs')
                if (type(row.get('prompt_tokens')) is not int or row['prompt_tokens']<1
                        or not isinstance(values,list) or len(values)!=self.sampling.get('n',1)
                        or any(not isinstance(value,dict) or not isinstance(value.get('text'),str)
                               or type(value.get('tokens')) is not int or value['tokens']<0
                               or value['tokens']>self.sampling['max_new_tokens'] for value in values)):
                    raise ValueError('TGI output text or measured token counts are invalid')
        return result

    def collect(self,candidate,items,*,service,artifacts,lease,request_id):
        self.validate_inputs(candidate,items,artifacts=artifacts)
        return self.validate_result(service.collect(lease,request_id),candidate,items,artifacts=artifacts)
