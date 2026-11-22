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
