"""Configured vLLM batch generation on a frozen target checkpoint.

Each item's ``prompt`` is the model input as given, unless ``chat`` is
configured: then it is one user message, rendered by the checkpoint's own chat
template with ``chat.template_kwargs`` (for example ``enable_thinking``).
``triton_cache_manager: same_directory`` installs Triton's cache manager that
publishes files from the same directory, for units whose filesystem refuses
cross-directory renames (EXDEV), as the GPQA and AIME evaluators do.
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


_WORKER='''import argparse,hashlib,json,pathlib
from importlib.metadata import version
parser=argparse.ArgumentParser()
for name in ('candidate','items','out'):parser.add_argument('--'+name,required=True)
args=parser.parse_args()
model=pathlib.Path(args.candidate);items=pathlib.Path(args.items);out=pathlib.Path(args.out)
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
verify()
if CONFIG.get('triton_cache_source'):
    import os,sys,tempfile
    compat=tempfile.mkdtemp(prefix='rsi-compat-')
    pathlib.Path(compat,'triton_same_directory.py').write_text(CONFIG['triton_cache_source'],encoding='utf-8')
    sys.path.insert(0,compat)
    os.environ['PYTHONPATH']=compat+os.pathsep+os.environ.get('PYTHONPATH','')
    os.environ['TRITON_CACHE_MANAGER']='triton_same_directory:SameDirectoryFileCacheManager'
from vllm import LLM,SamplingParams
rows=json.loads(items.read_text(encoding='utf-8'))['items']
engine=LLM(model=str(model),**CONFIG['engine_args'])
chat=CONFIG.get('chat')
if chat is None:
    generated=engine.generate([row['prompt'] for row in rows],SamplingParams(**CONFIG['sampling']),use_tqdm=False)
else:
    generated=engine.chat([[{'role':'user','content':row['prompt']}] for row in rows],SamplingParams(**CONFIG['sampling']),
        use_tqdm=False,chat_template_kwargs=chat.get('template_kwargs') or None)
if len(generated)!=len(rows):raise RuntimeError('inference output count differs')
predictions=[]
for row,response in zip(rows,generated):
    if (response.prompt!=row['prompt']) if chat is None else (row['prompt'] not in response.prompt):
        raise RuntimeError('inference prompt alignment differs')
    completions=[{'text':item.text,'tokens':len(item.token_ids)} for item in response.outputs]
    if len(completions)!=CONFIG['sampling'].get('n',1):raise RuntimeError('inference completion count differs')
    predictions.append({'id':row['id'],'outputs':completions,'prompt_tokens':len(response.prompt_token_ids)})
verify()
out.mkdir(parents=True,exist_ok=True)
(out/'predictions.json').write_text(json.dumps({'schema_version':'multivac_rsi.vllm_batch.v1',
    'model_sha256':CONFIG['model_sha256'],'items_sha256':CONFIG['items_sha256'],
    'protocol_sha256':CONFIG['protocol_sha256'],'dependency_versions':CONFIG['dependencies'],
    'predictions':predictions},ensure_ascii=False,allow_nan=False),encoding='utf-8')
'''


@dataclass(frozen=True)
class VllmBatchAdapter:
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
        if not isinstance(self.lease,LeaseSpec) or self.lease.role is not Role.INFER:raise ValueError('vLLM target inference requires an INFER lease')
        if (any(type(getattr(self.lease,name)) is not int for name in ('timeout_s','gpu','mem_gb','disk_gb'))
                or type(self.lease.cpu) not in (int,float) or not math.isfinite(self.lease.cpu)):
            raise ValueError('inference resource types must be valid numeric quantities')
        if not isinstance(self.version,str) or not self.version.strip():raise ValueError('vLLM version must be pinned')
        if not isinstance(self.python,str) or not self.python.strip():raise ValueError('inference interpreter is required')
        for name in ('engine_args','sampling','dependencies','env'):
            if not isinstance(getattr(self,name),Mapping):raise ValueError(name+' must be an object')
            object.__setattr__(self,name,freeze_json(getattr(self,name)))
        if {'model','tokenizer'}&set(self.engine_args):raise ValueError('vLLM model/tokenizer are bound to the submitted checkpoint')
        pins=thaw_json(self.dependencies)
        if 'vllm' in pins and pins['vllm']!=self.version:raise ValueError('vLLM version declarations conflict')
        pins['vllm']=self.version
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
        return InferenceCapabilities('vllm_batch',frozenset({'text'}),input_contract={
            'format':'json',
            'schema':{'type':'object','required':['items'],'additionalProperties':False,
                'properties':{'items':{'type':'array','minItems':1,
                    'items':{'type':'object','required':['id','prompt'],'additionalProperties':False,
                        'properties':{'id':{'type':'string','minLength':1},'prompt':{'type':'string'}}}}}},
            'constraints':['All item IDs must be distinct.',
                'Each prompt is the raw model input; no chat template is applied.' if self.chat is None else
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
            raise ValueError('vLLM requires one full checkpoint directory candidate')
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
            config={**config,'triton_cache_source':package_file('multivac_rsi/runtime_compat/triton_cache.py').read_text(encoding='utf-8')}
        source='import json\nCONFIG=json.loads('+repr(json.dumps(config,allow_nan=False))+')\n'+_WORKER
        runner=artifacts.add_text(source,'vllm_batch.py')
        result=service.run(candidate,items,runner=runner,gpu=self.lease.gpu,timeout_s=self.lease.timeout_s,
            image=self.lease.image,cpu=self.lease.cpu,mem_gb=self.lease.mem_gb,disk_gb=self.lease.disk_gb,
            python=self.python,env=thaw_json(self.env),gpu_mem_gb=self.lease.gpu_mem_gb)
        return self.validate_result(result,candidate,items,artifacts=artifacts)

    def validate_result(self,result,candidate,items,*,artifacts):
        config,rows=self.validate_inputs(candidate,items,artifacts=artifacts)
        if result.ok:
            output=json.loads((Path(artifacts.resolve(result.outputs))/'predictions.json').read_text(encoding='utf-8'))
            if (output.get('schema_version')!='multivac_rsi.vllm_batch.v1' or output.get('model_sha256')!=config['model_sha256']
                    or output.get('items_sha256')!=items.sha256 or output.get('protocol_sha256')!=self.protocol_sha256
                    or output.get('dependency_versions')!=thaw_json(self.dependencies)
                    or not isinstance(output.get('predictions'),list) or [row.get('id') for row in output['predictions']]!=[row['id'] for row in rows]):
                raise ValueError('vLLM output identity or sample alignment differs')
            for row in output['predictions']:
                values=row.get('outputs')
                if (type(row.get('prompt_tokens')) is not int or row['prompt_tokens']<0
                        or not isinstance(values,list) or len(values)!=self.sampling.get('n',1)
                        or any(not isinstance(value,dict) or not isinstance(value.get('text'),str)
                               or type(value.get('tokens')) is not int or value['tokens']<0 for value in values)):
                    raise ValueError('vLLM output text or measured token counts are invalid')
        return result

    def collect(self,candidate,items,*,service,artifacts,lease,request_id):
        self.validate_inputs(candidate,items,artifacts=artifacts)
        return self.validate_result(service.collect(lease,request_id),candidate,items,artifacts=artifacts)


def create(configuration: Mapping[str, object]) -> VllmBatchAdapter:
    from multivac_rsi.inference_runtime import inference_lease_from_config

    allowed = {'adapter', 'lease', 'version', 'engine_args', 'sampling', 'dependencies', 'python', 'env', 'chat', 'triton_cache_manager', 'required_input_types'}
    if set(configuration) - allowed:
        raise ValueError('unknown vLLM inference configuration fields')
    lease = inference_lease_from_config(configuration)
    kwargs = {key: configuration[key] for key in ('engine_args', 'sampling', 'dependencies', 'python', 'env', 'chat', 'triton_cache_manager') if key in configuration}
    return VllmBatchAdapter(lease, configuration['version'], **kwargs)


def catalog_entry():
    from multivac_rsi.library_catalog import LibraryEntry

    return (
    LibraryEntry("infer", "vllm_batch", "vllm-project/vllm",
                 "high-throughput batch generation on a frozen checkpoint",
                 status="implemented", entrypoint="registered:multivac_rsi.inferencers:vllm_batch",
                 notes="0.20.2 pinned prebuilt image verified; loads a checkpoint the training adapter "
                       "produced. The Driver side is a separate service (managed-vllm)")
    )


from multivac_rsi.inference_runtime import InferenceRegistration  # noqa: E402

registration = InferenceRegistration(factory=create, catalog_entry_fn=catalog_entry)
