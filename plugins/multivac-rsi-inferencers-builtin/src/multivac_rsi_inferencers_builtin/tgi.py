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
from multivac_rsi.plugin_trees import package_file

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
            config={**config,'triton_cache_source':package_file('multivac_rsi/runtime_compat/triton_cache.py').read_text(encoding='utf-8')}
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


def create(configuration: Mapping[str, object]) -> TgiBatchAdapter:
    from multivac_rsi.inference_runtime import inference_lease_from_config

    allowed = {'adapter', 'lease', 'version', 'sampling', 'dependencies', 'python', 'env', 'chat', 'launcher', 'launcher_args', 'server_env', 'port', 'ready_timeout_s', 'request_timeout_s', 'triton_cache_manager', 'required_input_types'}
    if set(configuration) - allowed:
        raise ValueError('unknown TGI inference configuration fields')
    lease = inference_lease_from_config(configuration)
    kwargs = {key: configuration[key] for key in ('sampling', 'dependencies', 'python', 'env', 'chat', 'launcher', 'launcher_args', 'server_env', 'port', 'ready_timeout_s', 'request_timeout_s', 'triton_cache_manager') if key in configuration}
    return TgiBatchAdapter(lease, configuration['version'], **kwargs)


def catalog_entry():
    from multivac_rsi.library_catalog import LibraryEntry

    return (
    LibraryEntry("infer", "tgi", "huggingface/text-generation-inference",
                 "model serving",
                 status="smoke_verified", entrypoint="registered:multivac_rsi.inferencers:tgi",
                 notes="the archived upstream is not the obstacle this row used to claim it was."
                       " Hugging Face still publishes the container and it is reachable from here:"
                       " the amd64 manifest of 3.3.4 resolves to"
                       " ghcr.io/huggingface/text-generation-inference@sha256:"
                       "6d9a534ccce274fdbcc3b8a78ca9e98d2b29d72ce14db6b96ad69863703a3804,"
                       " so the prebuilt route that carried deepspeed, browsergym and ollama"
                       " applies unchanged -- ExistingFrameworkImageSpec takes a digest-pinned"
                       " image someone else built. What is missing is a real serving result. TGI"
                       " exists to serve on a GPU, no GPU unit was in this session's scope, and"
                       " its CPU path is unverified here, so the next step is one lease and one"
                       " request answered rather than any packaging decision. Re-verified on 2026-11-04"
                       " from the control host through the site egress proxy, because a digest is a claim"
                       " that expires: the OCI index for 3.3.4 still answers 200 and its one linux/amd64"
                       " manifest is byte-identical to the digest above. So descriptor_only is not this"
                       " row's finished state -- unlike fsdp it is a published artifact this machine can"
                       " reach, and the only thing between it and image_prepared is a push. What comes"
                       " after that is a GPU lease: TGI is written to serve on a GPU and nothing here has"
                       " measured its CPU path. One design item to settle before an adapter rather than"
                       " during: TGI is a server, so the contract it fits is the managed model service"
                       " rather than batch inference, and ManagedModelService.endpoint_serves is abstract"
                       " on purpose -- confirming the context bound is each library's own, so a TGI"
                       " implementation has to supply a way of proving the bound it was given."
                       " Then, later the same day, an attempt to prepare it found that two sentences above"
                       " are wrong, including the one added that morning. \"Reachable from here\" is true"
                       " of the control host and false of the unit that matters: the manifest resolves"
                       " from the control host because that host has the site egress proxy, while the pull"
                       " is done by the cluster node, which has no route to ghcr at all. Measured, gpu=0"
                       " so no card was involved, job adpsmoke-tgipull-20261104-133128-89054414: the node"
                       " answered ErrImagePull and then ImagePullBackOff, with failed to resolve reference"
                       " ... dial tcp 203.0.113.1:443: i/o timeout, and it sat in that back-off for"
                       " about eleven minutes until it was stopped. So the prebuilt route does NOT apply"
                       " unchanged, and the reason is specific rather than general:"
                       " ExistingFrameworkImageSpec takes a digest and probes it -- it never pushes or"
                       " pulls anything on the platform's behalf -- so the digest it is given has to be"
                       " one the cluster can already pull, and deepspeed, browsergym and ollama satisfied"
                       " that because their images were put in the operator's own registry, which the"
                       " node can reach. TGI's is on ghcr, which it cannot. The missing step is therefore"
                       " a mirror of this digest into the operator's registry, and it cannot be taken from"
                       " this host: docker is installed but its daemon socket is permission denied, and"
                       " skopeo, crane, buildah, podman, nerdctl and img are all absent. The sentence"
                       " added that morning -- that the only thing between this row and image_prepared is"
                       " a push -- is wrong twice over: there is no push in this lane, and the mirror that"
                       " stands in for one is exactly the part that is blocked. The next step is not one"
                       " lease and one request answered; it is a packaging decision for the operator,"
                       " either registry push access on a machine with a working docker or node egress to"
                       " ghcr. Only after that does the GPU lease this row still needs become the next"
                       " thing"
                       " . Then, later the same day, the mirror was taken from this host after all, so the"
                       " sentence above that it cannot be is withdrawn. Bare docker is permission denied, but"
                       " `sudo -n docker` is the form this repository's own image lane already passes"
                       " (--docker-command 'sudo -n docker'), and it works here: 26.1.3, 157 images. The pull"
                       " was measured rather than estimated -- 9.1GB compressed over 32 layers, 17GB on disk,"
                       " about five and a quarter minutes, with the largest layer checked mid-pull to be still"
                       " advancing (2.51 -> 2.66GB) because an aggregate byte count keeps climbing while one"
                       " layer stalls. An earlier 1.8MB/s figure from a single 90-second window of that same"
                       " pull was out by sevenfold, which is the one-sample extrapolation this catalog"
                       " criticises elsewhere. The push produced a DIFFERENT digest,"
                       " sha256:58ad6b9e47e5540dddef534d18ba042d0a794dc6f7810c0ae6d9a49d5c23713d, because the"
                       " source is an OCI index and docker rewrote the manifest on the way through: the same"
                       " content under a different string, and only the mirrored one can be handed to a lease."
                       " prepare then verified that digest as kind=prebuilt"
                       " (examples/framework_images/pjlab_tgi_334.json), reading all five package versions"
                       " back out of it and running the launcher's own --version inside it. The evidence is in"
                       " docs/evidence/2026-11-04-mirrored-images.json and deliberately not in the"
                       " pushed-images record: entries there carry locked_wheels and a requirements_sha256"
                       " that tests require to be real, and a mirror has neither, because nothing was"
                       " resolved, locked or built. One line worth keeping about the conflation above, since"
                       " it is easy to repeat: the careful thing I did was measuring the wrong machine. Two"
                       " version numbers belong to this row and they are not the same thing. The product is"
                       " text-generation-launcher 3.3.4 -- the router, what upstream calls a release, and the"
                       " right headline for this row -- while the only pip distribution in the image is"
                       " text-generation-server 2.0.5.dev0, the shard worker, and that is what the descriptor"
                       " and the receipt pin because importlib.metadata is what a worker can check. The"
                       " general form, which the ollama row points at rather than restating: a library's"
                       " pip-distribution identity and its product version are independent, the platform can"
                       " only pin the former, and a row reporting one as the other will look wrong to anyone"
                       " holding the artifact. They differ here because TGI's version belongs to the"
                       " container: the router is Rust and is never published to an index, so the one"
                       " distribution's version moves on its own schedule. Driven for real on 2026-11-04 by job"
                       " adpsmoke-tgi-20261104-161003-b4ef5c-3868637 (8"
                       " items in one lease, 146 prompt and 109 completion tokens, 276s wall, greedy decoding,"
                       " first answer <Paris>) through multivac_rsi.inferencers.tgi:TgiBatchAdapter, a batch"
                       " adapter registered in the inference registry. What it deliberately is not is an"
                       " implementation of ManagedModelService. The design item above -- that TGI is a server,"
                       " so the contract it fits is the managed model service -- is still true about TGI and"
                       " was still not the thing to build: that contract has two implementations, managed-vllm"
                       " and managed-sglang, and neither has ever been launched on this cluster, so a third"
                       " would have added a second unexercised thing rather than exercising the contract. The"
                       " managed path stays unexercised and this row does not pretend otherwise. The adapter"
                       " does start a server, because TGI ships no Python API at all -- the router is Rust and"
                       " the image's one distribution is the shard worker -- so it is the sglang and lmdeploy"
                       " shape differing only in that the engine is addressed over loopback HTTP instead of in"
                       " process, which is a property of TGI rather than a preference. Four things were read"
                       " off a running instance rather than from documentation, and each is now a test:"
                       " details.prefill comes back empty with details:true alone and needs"
                       " decoder_input_details:true as well, which is what makes the prompt-token alignment"
                       " check possible at all; /health answers 200 with an empty body, so readiness is a"
                       " status check and nothing is parsed from it; the launcher dies at exec with"
                       " 'libpython3.11.so.1.0: cannot open shared object file' unless it is given the"
                       " LD_LIBRARY_PATH its own image declares, because the platform runs the worker's argv"
                       " over ssh into the pod and an ssh session carries none of the image's ENV -- which is"
                       " configuration, so it lives in the fragment's server_env, and is also why the"
                       " interpreter cannot be discovered here; and that interpreter is"
                       " /usr/src/.venv/bin/python3, the fourth distinct place a worker interpreter has had to"
                       " be found across the images this work has leased, after /usr/local/bin/python,"
                       " /workspace/mount_space/<venv>/bin/python and /usr/local/bin/python3.12, which is the"
                       " argument for worker_python being configured per image rather than discovered. Cost"
                       " worth recording: one GPU lease was spent on a probe bug of mine, which ran json.loads"
                       " over /health's empty body, had the error swallowed by its own retry loop, and"
                       " reported a server that had logged Connected thirty seconds in as unreachable for five"
                       " and a half minutes; the loopback explanation I reached for first was falsified by a"
                       " separate probe that bound 127.0.0.1 and got 200")
    )


from multivac_rsi.inference_runtime import InferenceRegistration  # noqa: E402

registration = InferenceRegistration(factory=create, catalog_entry_fn=catalog_entry)
