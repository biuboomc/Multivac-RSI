"""Configured SGLang offline batch generation on a frozen target checkpoint.

The shape is the vLLM adapter's: one leased INFER unit, one worker that
verifies what it was handed, generates, and writes ``predictions.json``. Three
things differ, and each is a property of SGLang rather than a preference.

The engine is SGLang's in-process ``Engine`` rather than its HTTP server. A
batch request has no serving deployment to address, and ``Engine`` is the same
tokenizer/scheduler/detokenizer trio the server wraps.

The worker tokenizes and sends ``input_ids``. ``Engine.generate`` returns no
prompt text, so there is nothing to compare an echoed prompt against the way
the vLLM worker does; tokenizing here makes the alignment check exact instead,
because SGLang's own ``meta_info['prompt_tokens']`` must then equal the length
of the ids that request was given. ``chat`` renders each item as one user
message through the checkpoint's own chat template with
``chat.template_kwargs`` (for example ``enable_thinking``); without it each
prompt is tokenized as given.

``sampling.n`` is the adapter's, not SGLang's: the worker repeats each item's
ids ``n`` times in one batch and groups the completions back by position, so a
sample count means here what it means in the vLLM adapter. Passing ``n``
through would not have been equivalent -- SGLang's ``parallel_sample_num``
repeats the *whole batch* (``input_ids = input_ids * n``), so its completions
come back sample-major and grouping them by item position would have silently
mixed items up.

``triton_cache_manager: same_directory`` installs Triton's cache manager that
publishes files from the same directory, for units whose filesystem refuses
cross-directory renames (EXDEV).

The worker body is guarded by ``if __name__ == '__main__'``, which is not
style: ``Engine`` starts its scheduler and detokenizer with multiprocessing's
spawn method, and a spawned child re-imports the worker as ``__main__`` before
it runs its target. Unguarded, each child ran this whole worker again -- it
re-hashed the checkpoint and reached the ``Engine`` call -- where
multiprocessing refuses a process started while ``__main__`` is still
importing (``_check_not_importing_main``). Both children died there and the
parent sat in ``pipe_read`` for as long as the lease lasted, reporting no
failure at all. The vLLM adapter next door needs no guard only because every
configuration that selects it sets ``VLLM_ENABLE_V1_MULTIPROCESSING=0`` and
keeps that engine in process; SGLang's ``Engine`` has no such switch, so the
guard has to be in the source. The environment the children do need is passed
the way spawn passes it: the Triton cache manager is exported into
``os.environ`` and ``PYTHONPATH``, not only onto ``sys.path``.
"""
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping

from rsiplat.candidate import CandidateKind
from rsiplat.compute.lease import LeaseSpec, Role
from rsiplat.config_snapshot import freeze_json, thaw_json
from rsiplat.inference import InferenceCapabilities


_WORKER='''import argparse,hashlib,json,pathlib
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
# Engine launches its scheduler and detokenizer with multiprocessing's spawn
# method, and a spawned child re-imports this file as __main__ before running
# its target, so the body below has to be guarded. Unguarded it ran again in
# each child: both re-hashed the checkpoint and reached this Engine call, where
# multiprocessing refused a process started while __main__ was still importing
# (_check_not_importing_main), so both children died and the parent blocked in
# pipe_read for the whole lease without ever reporting a failure.
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('candidate','items','out'):parser.add_argument('--'+name,required=True)
    args=parser.parse_args()
    model=pathlib.Path(args.candidate);items=pathlib.Path(args.items);out=pathlib.Path(args.out)
    verify()
    if CONFIG.get('triton_cache_source'):
        import os,sys,tempfile
        compat=tempfile.mkdtemp(prefix='rsi-compat-')
        pathlib.Path(compat,'triton_same_directory.py').write_text(CONFIG['triton_cache_source'],encoding='utf-8')
        sys.path.insert(0,compat)
        os.environ['PYTHONPATH']=compat+os.pathsep+os.environ.get('PYTHONPATH','')
        os.environ['TRITON_CACHE_MANAGER']='triton_same_directory:SameDirectoryFileCacheManager'
    import sglang
    from transformers import AutoTokenizer
    rows=json.loads(items.read_text(encoding='utf-8'))['items']
    sampling=dict(CONFIG['sampling']);count=sampling.pop('n',1)
    chat=CONFIG.get('chat')
    tokenizer=AutoTokenizer.from_pretrained(str(model))
    if chat is None:
        encoded=[tokenizer(row['prompt'],add_special_tokens=False)['input_ids'] for row in rows]
    else:
        encoded=[tokenizer.apply_chat_template([{'role':'user','content':row['prompt']}],tokenize=True,
            add_generation_prompt=True,**(chat.get('template_kwargs') or {})) for row in rows]
    if any(not ids for ids in encoded):raise RuntimeError('inference prompt tokenized empty')
    engine=sglang.Engine(model_path=str(model),**CONFIG['engine_args'])
    try:
        generated=engine.generate(input_ids=[list(ids) for ids in encoded for _ in range(count)],sampling_params=sampling)
    finally:
        engine.shutdown()
    if not isinstance(generated,list) or len(generated)!=len(rows)*count:raise RuntimeError('inference output count differs')
    predictions=[]
    for index,row in enumerate(rows):
        group=generated[index*count:(index+1)*count]
        if any(not isinstance(item,dict) or not isinstance(item.get('text'),str) or not isinstance(item.get('meta_info'),dict) for item in group):
            raise RuntimeError('inference output shape differs')
        if {item['meta_info'].get('prompt_tokens') for item in group}!={len(encoded[index])}:
            raise RuntimeError('inference prompt alignment differs')
        completions=[{'text':item['text'],'tokens':item['meta_info'].get('completion_tokens')} for item in group]
        if any(type(item['tokens']) is not int for item in completions):raise RuntimeError('inference token counts are not measured')
        predictions.append({'id':row['id'],'outputs':completions,'prompt_tokens':len(encoded[index])})
    verify()
    out.mkdir(parents=True,exist_ok=True)
    (out/'predictions.json').write_text(json.dumps({'schema_version':'rsiplat.sglang_batch.v1',
        'model_sha256':CONFIG['model_sha256'],'items_sha256':CONFIG['items_sha256'],
        'protocol_sha256':CONFIG['protocol_sha256'],'dependency_versions':CONFIG['dependencies'],
        'predictions':predictions},ensure_ascii=False,allow_nan=False),encoding='utf-8')
'''


@dataclass(frozen=True)
class SglangBatchAdapter:
    #: Configuration fields beyond the fixed ones (rsiplat.adapter_plugins).
    CONFIGURATION_FIELDS = ('engine_args', 'sampling', 'dependencies', 'python', 'env', 'chat', 'triton_cache_manager')

    lease: LeaseSpec
    version: str
    engine_args: Mapping[str,object] = field(default_factory=dict)
    sampling: Mapping[str,object] = field(default_factory=dict)
    dependencies: Mapping[str,str] = field(default_factory=dict)
    python: str = 'python3'
    env: Mapping[str,str] = field(default_factory=dict)
    chat: Mapping[str,object] | None = None
    triton_cache_manager: str = 'native'

    def __post_init__(self):
        if not isinstance(self.lease,LeaseSpec) or self.lease.role is not Role.INFER:raise ValueError('SGLang target inference requires an INFER lease')
        if (any(type(getattr(self.lease,name)) is not int for name in ('timeout_s','gpu','mem_gb','disk_gb'))
                or type(self.lease.cpu) not in (int,float) or not math.isfinite(self.lease.cpu)):
            raise ValueError('inference resource types must be valid numeric quantities')
        if not isinstance(self.version,str) or not self.version.strip():raise ValueError('SGLang version must be pinned')
        if not isinstance(self.python,str) or not self.python.strip():raise ValueError('inference interpreter is required')
        for name in ('engine_args','sampling','dependencies','env'):
            if not isinstance(getattr(self,name),Mapping):raise ValueError(name+' must be an object')
            object.__setattr__(self,name,freeze_json(getattr(self,name)))
        if {'model_path','tokenizer_path'}&set(self.engine_args):raise ValueError('SGLang model/tokenizer paths are bound to the submitted checkpoint')
        # skip_tokenizer_init returns token ids instead of text, which this
        # protocol's predictions.json cannot carry.
        if 'skip_tokenizer_init' in self.engine_args:raise ValueError('SGLang tokenizer initialization is bound by the output protocol')
        pins=thaw_json(self.dependencies)
        if 'sglang' in pins and pins['sglang']!=self.version:raise ValueError('SGLang version declarations conflict')
        pins['sglang']=self.version
        if any(not isinstance(name,str) or not name.strip() or not isinstance(value,str) or not value.strip() for name,value in pins.items()):
            raise ValueError('inference dependency pins must be explicit strings')
        object.__setattr__(self,'dependencies',freeze_json(pins))
        if any(not isinstance(name,str) or not name or not isinstance(value,str) for name,value in self.env.items()):raise ValueError('inference env must contain strings')
        if self.triton_cache_manager not in ('native','same_directory'):
            raise ValueError('triton_cache_manager must be native or same_directory')
        if self.chat is not None:
            if not isinstance(self.chat,Mapping) or set(self.chat)-{'template_kwargs'} or not isinstance(self.chat.get('template_kwargs',{}),Mapping):
                raise ValueError('chat configures only template_kwargs')
            object.__setattr__(self,'chat',freeze_json(self.chat))
        count=self.sampling.get('n',1)
        if type(count) is not int or count<1:raise ValueError('sampling n must be a positive integer')
        json.dumps({'engine_args':thaw_json(self.engine_args),'sampling':thaw_json(self.sampling)},allow_nan=False)

    def capabilities(self):
        return InferenceCapabilities('sglang',frozenset({'text'}),input_contract={
            'format':'json',
            'schema':{'type':'object','required':['items'],'additionalProperties':False,
                'properties':{'items':{'type':'array','minItems':1,
                    'items':{'type':'object','required':['id','prompt'],'additionalProperties':False,
                        'properties':{'id':{'type':'string','minLength':1},'prompt':{'type':'string'}}}}}},
            'constraints':['All item IDs must be distinct.',
                'Each prompt is tokenized by the checkpoint tokenizer as given; no chat template is applied.' if self.chat is None else
                'Each prompt is one user message rendered by the checkpoint chat template with '
                +json.dumps(thaw_json(self.chat).get('template_kwargs',{}),sort_keys=True)+'.'],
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
        body={'worker':_WORKER,'image':self.lease.image,'version':self.version,'engine_args':thaw_json(self.engine_args),
              'sampling':thaw_json(self.sampling),'dependencies':thaw_json(self.dependencies),'python':self.python,'env':thaw_json(self.env)}
        if self.chat is not None:  # raw-prompt protocols keep their digest
            body['chat']=thaw_json(self.chat)
        if self.triton_cache_manager!='native':
            body['triton_cache_manager']=self.triton_cache_manager
        return hashlib.sha256(json.dumps(body,sort_keys=True,allow_nan=False).encode()).hexdigest()

    def validate_inputs(self,candidate,items,*,artifacts):
        if candidate.kind is not CandidateKind.WEIGHTS or len(candidate.artifacts)!=1 or not candidate.artifacts[0].is_dir:
            raise ValueError('SGLang requires one full checkpoint directory candidate')
        artifacts.resolve(candidate.artifacts[0])
        payload=json.loads(artifacts.read_text(items))
        rows=payload.get('items') if isinstance(payload,dict) else None
        if (not isinstance(payload,dict) or set(payload)!={'items'} or not isinstance(rows,list) or not rows or any(not isinstance(row,dict) or set(row)!={'id','prompt'}
                or not isinstance(row['id'],str) or not row['id'] or not isinstance(row['prompt'],str) for row in rows)
                or len({row['id'] for row in rows})!=len(rows)):
            raise ValueError('inference items require distinct IDs and text prompts')
        config={'model_sha256':candidate.artifacts[0].sha256,'items_sha256':items.sha256,
                'protocol_sha256':self.protocol_sha256,'engine_args':thaw_json(self.engine_args),
                'sampling':thaw_json(self.sampling),'dependencies':thaw_json(self.dependencies),
                'chat':thaw_json(self.chat) if self.chat is not None else None}
        return config,rows

    def run(self,candidate,items,*,service,artifacts):
        config,rows=self.validate_inputs(candidate,items,artifacts=artifacts)
        if self.triton_cache_manager=='same_directory':
            config={**config,'triton_cache_source':(Path(__file__).parents[1]/'runtime_compat/triton_cache.py').read_text(encoding='utf-8')}
        source='import json\nCONFIG=json.loads('+repr(json.dumps(config,allow_nan=False))+')\n'+_WORKER
        runner=artifacts.add_text(source,'sglang_batch.py')
        result=service.run(candidate,items,runner=runner,gpu=self.lease.gpu,timeout_s=self.lease.timeout_s,
            image=self.lease.image,cpu=self.lease.cpu,mem_gb=self.lease.mem_gb,disk_gb=self.lease.disk_gb,
            python=self.python,env=thaw_json(self.env),gpu_mem_gb=self.lease.gpu_mem_gb)
        return self.validate_result(result,candidate,items,artifacts=artifacts)

    def validate_result(self,result,candidate,items,*,artifacts):
        config,rows=self.validate_inputs(candidate,items,artifacts=artifacts)
        if result.ok:
            output=json.loads((Path(artifacts.resolve(result.outputs))/'predictions.json').read_text(encoding='utf-8'))
            if (output.get('schema_version')!='rsiplat.sglang_batch.v1' or output.get('model_sha256')!=config['model_sha256']
                    or output.get('items_sha256')!=items.sha256 or output.get('protocol_sha256')!=self.protocol_sha256
                    or output.get('dependency_versions')!=thaw_json(self.dependencies)
                    or not isinstance(output.get('predictions'),list) or [row.get('id') for row in output['predictions']]!=[row['id'] for row in rows]):
                raise ValueError('SGLang output identity or sample alignment differs')
            for row in output['predictions']:
                values=row.get('outputs')
                if (type(row.get('prompt_tokens')) is not int or row['prompt_tokens']<1
                        or not isinstance(values,list) or len(values)!=self.sampling.get('n',1)
                        or any(not isinstance(value,dict) or not isinstance(value.get('text'),str)
                               or type(value.get('tokens')) is not int or value['tokens']<0 for value in values)):
                    raise ValueError('SGLang output text or measured token counts are invalid')
        return result

    def collect(self,candidate,items,*,service,artifacts,lease,request_id):
        self.validate_inputs(candidate,items,artifacts=artifacts)
        return self.validate_result(service.collect(lease,request_id),candidate,items,artifacts=artifacts)
