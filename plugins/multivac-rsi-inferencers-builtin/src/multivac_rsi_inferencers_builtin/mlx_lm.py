"""Configured MLX-LM offline batch generation on a frozen target checkpoint.

The shape is the vLLM and SGLang adapters': one leased INFER unit, one worker
that verifies what it was handed, generates, and writes ``predictions.json``.
Four things differ, and each is a property of MLX-LM on this platform rather
than a preference. Every API fact below was read off the pinned digest this
adapter names (two probe jobs, ``adpsmoke-mlxprobe`` and ``adpsmoke-mlxprobe2``
on 2026-11-04) rather than from upstream documentation or memory.

**The lease carries no GPU, and that is enforced.** This row used to say no
unit here could run MLX at all, because mlx was Apple-silicon only. That
stopped being true -- mlx 0.32.4 publishes manylinux wheels and there is a
Linux-only ``mlx-cpu`` build of the same version, which is what the pinned
image carries -- but what arrived with it is a CPU backend and nothing else:
``mx.default_device()`` inside that digest is ``Device(cpu, 0)``. A GPU in the
lease would therefore be leased, charged and held at idle for the whole run,
which is exactly the waste the operator's power rule exists to stop, so
``__post_init__`` refuses a lease whose ``gpu`` is not 0. No other adapter here
can say that, because every other one is a CUDA library.

**The worker tokenizes and sends ids.** ``stream_generate`` accepts ``str``,
``mlx.core.array`` or ``list[int]``; it is given ids so that the alignment
check is exact rather than approximate, the way the SGLang worker does it. The
last ``GenerationResponse`` of a stream carries ``prompt_tokens``, and the
worker requires it to equal the number of ids that request was given --
measured equal on both probe rows, 25 and 21.

**The counters are cumulative, so the last response is the measurement.**
``stream_generate`` yields one ``GenerationResponse`` per step with the
incremental ``text`` and running ``prompt_tokens`` / ``generation_tokens``
totals, so the worker accumulates the text and reads the counts off the final
response. Nothing is derived by counting pieces, which keeps every number in
``predictions.json`` one the library measured.

**``sampling.n`` is the adapter's.** ``stream_generate`` has no sample count,
so the worker runs a generation per sample and groups them by item, which is
what ``n`` means in the vLLM and SGLang adapters. One thing follows that a
configuration has to know: MLX-LM's default sampler is greedy
(``make_sampler(temp=0.0)``), and ``n`` greedy samples of one prompt are the
same string ``n`` times. ``n > 1`` is only meaningful with a ``temp`` above 0.

``trust_remote_code`` is pinned to ``False`` and reserved. ``mlx_lm.load``
takes it, and a configuration that could switch it on would be able to run
Python out of the candidate's own directory inside the unit -- the candidate
being the thing under test. The sampler arguments this accepts are exactly
``mlx_lm.sample_utils.make_sampler``'s own, read from that release's
signature; an unknown one is refused here rather than silently ignored by
``**kwargs``.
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

#: ``mlx_lm.sample_utils.make_sampler``'s own keywords in the pinned release
#: (0.32.2), read from its signature. ``**kwargs`` on ``stream_generate`` would
#: swallow a misspelling, so the set is stated and checked.
SAMPLER_ARGS = frozenset({"temp", "top_p", "min_p", "min_tokens_to_keep", "top_k",
                          "xtc_probability", "xtc_threshold", "xtc_special_tokens"})

_WORKER = '''import argparse,hashlib,json,pathlib,time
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
import mlx.core as mx
import mlx_lm
from mlx_lm.sample_utils import make_sampler
device=str(mx.default_device())
if 'cpu' not in device:raise RuntimeError('mlx-lm device is not the cpu backend this lease asked for')
rows=json.loads(items.read_text(encoding='utf-8'))['items']
sampling=dict(CONFIG['sampling']);count=sampling.pop('n',1);limit=sampling.pop('max_tokens')
chat=CONFIG.get('chat')
loaded=time.time()
engine,tokenizer=mlx_lm.load(str(model),trust_remote_code=False)
load_seconds=round(time.time()-loaded,2)
if chat is None:
    encoded=[list(tokenizer.encode(row['prompt'])) for row in rows]
else:
    encoded=[list(tokenizer.apply_chat_template([{'role':'user','content':row['prompt']}],
        add_generation_prompt=True,**(chat.get('template_kwargs') or {}))) for row in rows]
if any(not ids for ids in encoded):raise RuntimeError('inference prompt tokenized empty')
sampler=make_sampler(**sampling)
predictions=[]
for index,row in enumerate(rows):
    completions=[]
    for _sample in range(count):
        pieces=[];final=None
        for response in mlx_lm.stream_generate(engine,tokenizer,list(encoded[index]),
                                               max_tokens=limit,sampler=sampler):
            pieces.append(response.text);final=response
        if final is None:raise RuntimeError('inference produced no generation step')
        if final.prompt_tokens!=len(encoded[index]):raise RuntimeError('inference prompt alignment differs')
        if type(final.generation_tokens) is not int:raise RuntimeError('inference token counts are not measured')
        completions.append({'text':''.join(pieces),'tokens':final.generation_tokens,
                            'finish_reason':final.finish_reason})
    predictions.append({'id':row['id'],'outputs':completions,'prompt_tokens':len(encoded[index])})
verify()
out.mkdir(parents=True,exist_ok=True)
(out/'predictions.json').write_text(json.dumps({'schema_version':'multivac_rsi.mlx_lm_batch.v1',
    'model_sha256':CONFIG['model_sha256'],'items_sha256':CONFIG['items_sha256'],
    'protocol_sha256':CONFIG['protocol_sha256'],'dependency_versions':CONFIG['dependencies'],
    'device':device,'load_seconds':load_seconds,
    'predictions':predictions},ensure_ascii=False,allow_nan=False),encoding='utf-8')
'''


@dataclass(frozen=True)
class MlxLmBatchAdapter:
    lease: LeaseSpec
    version: str
    sampling: Mapping[str, object] = field(default_factory=dict)
    dependencies: Mapping[str, str] = field(default_factory=dict)
    python: str = 'python3'
    env: Mapping[str, str] = field(default_factory=dict)
    chat: Mapping[str, object] | None = None

    def __post_init__(self):
        if not isinstance(self.lease,LeaseSpec) or self.lease.role is not Role.INFER:raise ValueError('MLX-LM target inference requires an INFER lease')
        if (any(type(getattr(self.lease,name)) is not int for name in ('timeout_s','gpu','mem_gb','disk_gb'))
                or type(self.lease.cpu) not in (int,float) or not math.isfinite(self.lease.cpu)):
            raise ValueError('inference resource types must be valid numeric quantities')
        # The Linux build of mlx is mlx-cpu and its default device is
        # Device(cpu, 0), so a GPU asked for here would be held at idle for the
        # whole lease. The worker checks the device it really got as well.
        if self.lease.gpu != 0:
            raise ValueError('MLX-LM runs on the cpu backend here, so its lease must ask for no GPU')
        if not isinstance(self.version,str) or not self.version.strip():raise ValueError('MLX-LM version must be pinned')
        if not isinstance(self.python,str) or not self.python.strip():raise ValueError('inference interpreter is required')
        for name in ('sampling','dependencies','env'):
            if not isinstance(getattr(self,name),Mapping):raise ValueError(name+' must be an object')
            object.__setattr__(self,name,freeze_json(getattr(self,name)))
        pins=thaw_json(self.dependencies)
        if 'mlx-lm' in pins and pins['mlx-lm']!=self.version:raise ValueError('MLX-LM version declarations conflict')
        pins['mlx-lm']=self.version
        if any(not isinstance(name,str) or not name.strip() or not isinstance(value,str) or not value.strip() for name,value in pins.items()):
            raise ValueError('inference dependency pins must be explicit strings')
        object.__setattr__(self,'dependencies',freeze_json(pins))
        if any(not isinstance(name,str) or not name or not isinstance(value,str) for name,value in self.env.items()):raise ValueError('inference env must contain strings')
        if self.chat is not None:
            if not isinstance(self.chat,Mapping) or set(self.chat)-{'template_kwargs'} or not isinstance(self.chat.get('template_kwargs',{}),Mapping):
                raise ValueError('chat configures only template_kwargs')
            object.__setattr__(self,'chat',freeze_json(self.chat))
        count=self.sampling.get('n',1)
        if type(count) is not int or count<1:raise ValueError('sampling n must be a positive integer')
        limit=self.sampling.get('max_tokens')
        if type(limit) is not int or limit<1:raise ValueError('sampling max_tokens must be a positive integer')
        # stream_generate takes **kwargs, so an unknown sampler argument would
        # be accepted and ignored rather than reported.
        unknown=sorted(set(self.sampling)-SAMPLER_ARGS-{'n','max_tokens'})
        if unknown:raise ValueError('mlx-lm sampler takes no '+', '.join(unknown))
        if count>1 and not float(self.sampling.get('temp',0.0))>0.0:
            raise ValueError('more than one sample needs a temp above 0; mlx-lm samples greedily by default')
        json.dumps({'sampling':thaw_json(self.sampling)},allow_nan=False)

    def capabilities(self):
        return InferenceCapabilities('mlx_lm',frozenset({'text'}),input_contract={
            'format':'json',
            'schema':{'type':'object','required':['items'],'additionalProperties':False,
                'properties':{'items':{'type':'array','minItems':1,
                    'items':{'type':'object','required':['id','prompt'],'additionalProperties':False,
                        'properties':{'id':{'type':'string','minLength':1},'prompt':{'type':'string'}}}}}},
            'constraints':['All item IDs must be distinct.',
                'Each prompt is tokenized by the checkpoint tokenizer as given; no chat template is applied.' if self.chat is None else
                'Each prompt is one user message rendered by the checkpoint chat template with '
                +json.dumps(thaw_json(self.chat).get('template_kwargs',{}),sort_keys=True)+'.',
                'Generation runs on the mlx cpu backend; the lease carries no GPU.'],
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
              'python':self.python,'env':thaw_json(self.env)}
        if self.chat is not None:  # raw-prompt protocols keep their digest
            body['chat']=thaw_json(self.chat)
        return hashlib.sha256(json.dumps(body,sort_keys=True,allow_nan=False).encode()).hexdigest()

    def validate_inputs(self,candidate,items,*,artifacts):
        if candidate.kind is not CandidateKind.WEIGHTS or len(candidate.artifacts)!=1 or not candidate.artifacts[0].is_dir:
            raise ValueError('MLX-LM requires one full checkpoint directory candidate')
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
                'chat':thaw_json(self.chat) if self.chat is not None else None}
        return config,rows

    def run(self,candidate,items,*,service,artifacts):
        config,rows=self.validate_inputs(candidate,items,artifacts=artifacts)
        source='import json\nCONFIG=json.loads('+repr(json.dumps(config,allow_nan=False))+')\n'+_WORKER
        runner=artifacts.add_text(source,'mlx_lm_batch.py')
        result=service.run(candidate,items,runner=runner,gpu=self.lease.gpu,timeout_s=self.lease.timeout_s,
            image=self.lease.image,cpu=self.lease.cpu,mem_gb=self.lease.mem_gb,disk_gb=self.lease.disk_gb,
            python=self.python,env=thaw_json(self.env),gpu_mem_gb=self.lease.gpu_mem_gb)
        return self.validate_result(result,candidate,items,artifacts=artifacts)

    def validate_result(self,result,candidate,items,*,artifacts):
        config,rows=self.validate_inputs(candidate,items,artifacts=artifacts)
        if result.ok:
            output=json.loads((Path(artifacts.resolve(result.outputs))/'predictions.json').read_text(encoding='utf-8'))
            if (output.get('schema_version')!='multivac_rsi.mlx_lm_batch.v1' or output.get('model_sha256')!=config['model_sha256']
                    or output.get('items_sha256')!=items.sha256 or output.get('protocol_sha256')!=self.protocol_sha256
                    or output.get('dependency_versions')!=thaw_json(self.dependencies)
                    or not isinstance(output.get('predictions'),list) or [row.get('id') for row in output['predictions']]!=[row['id'] for row in rows]):
                raise ValueError('MLX-LM output identity or sample alignment differs')
            if 'cpu' not in str(output.get('device','')):
                raise ValueError('MLX-LM output does not record the cpu backend it was configured for')
            for row in output['predictions']:
                values=row.get('outputs')
                if (type(row.get('prompt_tokens')) is not int or row['prompt_tokens']<1
                        or not isinstance(values,list) or len(values)!=self.sampling.get('n',1)
                        or any(not isinstance(value,dict) or not isinstance(value.get('text'),str)
                               or type(value.get('tokens')) is not int or value['tokens']<0
                               or value['tokens']>self.sampling['max_tokens'] for value in values)):
                    raise ValueError('MLX-LM output text or measured token counts are invalid')
        return result

    def collect(self,candidate,items,*,service,artifacts,lease,request_id):
        self.validate_inputs(candidate,items,artifacts=artifacts)
        return self.validate_result(service.collect(lease,request_id),candidate,items,artifacts=artifacts)


def create(configuration: Mapping[str, object]) -> MlxLmBatchAdapter:
    from multivac_rsi.inference_runtime import inference_lease_from_config

    allowed = {'adapter', 'lease', 'version', 'sampling', 'dependencies', 'python', 'env', 'chat', 'required_input_types'}
    if set(configuration) - allowed:
        raise ValueError('unknown MLX-LM inference configuration fields')
    lease = inference_lease_from_config(configuration)
    kwargs = {key: configuration[key] for key in ('sampling', 'dependencies', 'python', 'env', 'chat') if key in configuration}
    return MlxLmBatchAdapter(lease, configuration['version'], **kwargs)


def catalog_entry():
    from multivac_rsi.library_catalog import LibraryEntry

    return (
    LibraryEntry("infer", "mlx_lm", "ml-explore/mlx-lm",
                 "local inference and fine-tuning, on Apple Silicon and now on Linux too",
                 status="smoke_verified", entrypoint="registered:multivac_rsi.inferencers:mlx_lm",
                 notes="this row used to say no unit here could run it, because mlx was Apple"
                       " silicon only. That stopped being true: mlx 0.32.4 publishes"
                       " manylinux_2_35_x86_64 wheels and there is a Linux-only mlx-cpu build of"
                       " the same version, which mlx-lm reaches through its mlx[cpu] extra -- the"
                       " plain dependency is still Darwin-gated, so installing mlx-lm alone on"
                       " Linux silently leaves mlx out. 0.32.2 is locked to 34 hashed wheels"
                       " against python@sha256:78387bc3 and the image is built, pushed"
                       " digest-pinned and probed. Inside that digest, with no network at all, it"
                       " loaded a real 134,515,008-parameter checkpoint in 0.44s on"
                       " Device(cpu, 0) and generated 48 tokens over two prompts in 11.4s; the"
                       " first completion was correct and the second was arithmetically wrong,"
                       " which is a 135M model being weak rather than mlx failing"
                       " (docs/evidence/2026-10-31-framework-images-pushed.json). A platform"
                       " inference adapter now exists, registered in default_inference_registry beside"
                       " vllm_batch, sglang and lmdeploy and built to the same contract: one INFER"
                       " lease, a worker that checks the candidate and items identities and the"
                       " dependency pins both before and after generating, and a predictions.json whose"
                       " protocol_sha256 covers the worker source. Its API facts were read off this"
                       " pinned digest by two probe jobs rather than from upstream documentation"
                       " (adpsmoke-mlxprobe-20261104-122906-47016727 and"
                       " adpsmoke-mlxprobe2-20261104-123215-35911914, both Succeeded): mlx_lm.load"
                       " takes a path and a trust_remote_code, which the adapter pins off because the"
                       " candidate is the thing under test; TokenizerWrapper really does expose encode"
                       " and apply_chat_template; stream_generate accepts a list of ids and yields one"
                       " GenerationResponse per step whose text is incremental and whose prompt_tokens"
                       " and generation_tokens are cumulative, so the last response is the"
                       " measurement; and make_sampler takes temp, top_p, min_p, min_tokens_to_keep,"
                       " top_k and three xtc arguments and nothing else, which the adapter checks"
                       " because stream_generate's **kwargs would swallow a misspelling. Four things"
                       " are mlx-lm's rather than a preference. The lease must carry gpu 0 and"
                       " __post_init__ refuses anything else: what Linux got is mlx-cpu, the digest's"
                       " own mx.default_device() is Device(cpu, 0), and a card asked for would be"
                       " leased, charged and held at idle for the whole run, so this is the one"
                       " adapter here that cannot take a GPU. The worker tokenizes and sends ids so"
                       " that the alignment check is exact, and requires the library's own"
                       " prompt_tokens to equal the number it sent -- measured equal on both probe"
                       " rows, 25 and 21. The counters being cumulative means no number in the output"
                       " is derived by counting pieces. And sampling.n is the adapter's, because"
                       " stream_generate has no sample count; n above 1 is refused unless temp is"
                       " above 0, since n greedy samples of one prompt are the same string n times."
                       " The second probe also measured what a run will cost: the real 4B Qwen3"
                       " checkpoint (4,022,468,096 parameters) loaded in 4.46s on four CPUs and"
                       " generated 32 tokens over two prompts in 78.02s at a peak of 8.09 GB, so"
                       " roughly 0.4 output tokens/s -- 127x31 came back as 3937, and the second"
                       " prompt came back as an echo of itself, which is a small instruct model on a"
                       " terse instruction. Contract tests are"
                       " tests/test_mlx_lm_batch_adapter.py, with the library stubbed, so they could"
                       " never catch anything that needs mlx itself. On 2026-11-04 the adapter ran end"
                       " to end through the real platform path rather than the worker script by hand:"
                       " scripts/adapter_smoke_platform.py built the compute backend from the site profile,"
                       " registered the checkpoint and the items as artifacts, and called adapter.run with"
                       " the inference service out of host.agent_context(), so the lease, the confined tar"
                       " transfer, the exec and the release are all the platform's own"
                       " (artifacts/adapter-smoke/mlx_lm.json). The unit was a CPU job, gpu=0, 4 CPU, 64"
                       " GB, job adpsmoke-mlx-lm-20261104-130059-8787bb-60834699. The checkpoint is the"
                       " same Qwen3-4B-Instruct-2507 the sglang, lmdeploy and training smokes used,"
                       " 8,060,896,487 bytes, sha256 2c2a34fc. exit 0, the lease released and terminal,"
                       " 554.5s of lease for a 575.4s stage; 8 items at one sample each, 146 prompt tokens"
                       " -- the same 146 the sglang and lmdeploy adapters measured on these items, which"
                       " is a cross-check on the chat template rather than a coincidence -- and 109"
                       " completion tokens, every count a measured integer. All eight answers are right,"
                       " 127x31=3937 among them, and predictions.json records Device(cpu, 0) with a 1.98s"
                       " load. Two of the eight stopped on the 24-token limit rather than an end of text"
                       " (finish_reason length), which is the configured limit and not a defect. Three"
                       " things the run found, none of them in the adapter. The first two were the same"
                       " defect twice over, and both are about leasing from a pool outside the site"
                       " profile's namespace: the backend refuses to guess a worker interpreter when"
                       " bash -lc command -v python3 fails and this image is one where it does"
                       " (docs/CONFIGURED_WORKER_PYTHON.md records the same symptom for the ROLL digest),"
                       " so the smoke driver gained a --worker-python it had never needed; and then,"
                       " keyed interpreter in hand, the run still died one stage in because the backend"
                       " builds the relay's ssh user from ssh_namespace while --namespace only moves the"
                       " submit and the observations, so the pod was addressed in the site's namespace and"
                       " answered Permission denied (publickey). That cost two leases before it was"
                       " instrumented, and the message names a key rather than the namespace. The driver"
                       " now defaults ssh_namespace to the submit namespace; whether the backend itself"
                       " should derive or refuse that pair is left alone deliberately, because"
                       " tests/test_rjob_rlaunch.py constructs the two as different on purpose. Third, 0.4"
                       " output tokens/s on four CPUs is what this costs: the generation dominated the"
                       " lease, not the 8 GB transfer, which is the opposite of every GPU adapter here."
                       " What one run does not show: n>1 and therefore any sampler but greedy, a chat=None"
                       " raw-prompt run, any model family but qwen3, mlx-lm's own batch_generate, and"
                       " anything at all about mlx on Apple Silicon, which is the hardware this library"
                       " exists for and which this deployment does not have")
    )


from multivac_rsi.inference_runtime import InferenceRegistration  # noqa: E402

registration = InferenceRegistration(factory=create, catalog_entry_fn=catalog_entry)
