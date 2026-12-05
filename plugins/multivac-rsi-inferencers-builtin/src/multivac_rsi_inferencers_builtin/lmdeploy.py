"""Configured LMDeploy batch generation on a frozen target checkpoint.

The shape is the vLLM adapter's: one leased INFER unit, one worker that
verifies what it was handed, generates, and writes ``predictions.json``. What
differs is LMDeploy's, not a preference.

``chat`` means the same thing it means in the vLLM and SGLang adapters: one
user message rendered by *the checkpoint's own* chat template with
``chat.template_kwargs``. LMDeploy has template machinery of its own, which
picks a template class by matching the model path and has to be told which one
when matching fails, and this adapter deliberately does not use it: the
checkpoint under evaluation is the authority on how it is prompted, and a
template chosen by filename is not that. So the worker renders the template
here and hands LMDeploy the rendered text with ``do_preprocess=False``, which
is LMDeploy's documented way of saying "this text is already a prompt".

That makes the alignment check exact, and the check is also what proves
``do_preprocess=False`` really passed the text through: ``Response`` carries no
prompt text to compare, but it does carry ``input_token_len``, and LMDeploy
tokenizes with ``add_special_tokens=True``, so the worker tokenizes the same
string the same way and requires the two to agree. A template LMDeploy decided
to wrap around the text would make them disagree and fail the request.

``sampling.n`` is the adapter's, and here it has to be: LMDeploy's own
``GenerationConfig.n`` documents that only 1 is supported. The worker repeats
each item's text ``n`` times in one batch and groups the completions back by
position.

``backend`` selects ``turbomind`` (the default) or ``pytorch``.
``triton_cache_manager: same_directory`` installs Triton's cache manager that
publishes files from the same directory, for units whose filesystem refuses
cross-directory renames (EXDEV).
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


#: LMDeploy's two engines, each with its own configuration class.
BACKENDS = {'turbomind':'TurbomindEngineConfig','pytorch':'PytorchEngineConfig'}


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
import lmdeploy
from transformers import AutoTokenizer
rows=json.loads(items.read_text(encoding='utf-8'))['items']
sampling=dict(CONFIG['sampling']);count=sampling.pop('n',1)
chat=CONFIG.get('chat')
tokenizer=AutoTokenizer.from_pretrained(str(model))
if chat is None:
    texts=[row['prompt'] for row in rows]
else:
    texts=[tokenizer.apply_chat_template([{'role':'user','content':row['prompt']}],tokenize=False,
        add_generation_prompt=True,**(chat.get('template_kwargs') or {})) for row in rows]
# LMDeploy encodes a prompt with add_special_tokens=True, so this is the length
# its own tokenizer will report back as input_token_len.
lengths=[len(tokenizer(text,add_special_tokens=True)['input_ids']) for text in texts]
if any(not length for length in lengths):raise RuntimeError('inference prompt tokenized empty')
engine=getattr(lmdeploy,CONFIG['backend_config_class'])(**CONFIG['engine_args'])
pipeline=lmdeploy.pipeline(str(model),backend_config=engine,log_level='WARNING')
try:
    responses=pipeline([text for text in texts for _ in range(count)],
        gen_config=lmdeploy.GenerationConfig(**sampling),do_preprocess=False)
finally:
    pipeline.close()
if not isinstance(responses,list) or len(responses)!=len(rows)*count:raise RuntimeError('inference output count differs')
predictions=[]
for index,row in enumerate(rows):
    group=responses[index*count:(index+1)*count]
    if any(not isinstance(getattr(item,'text',None),str) for item in group):
        raise RuntimeError('inference output shape differs')
    if {item.input_token_len for item in group}!={lengths[index]}:
        raise RuntimeError('inference prompt alignment differs')
    completions=[{'text':item.text,'tokens':item.generate_token_len} for item in group]
    if any(type(item['tokens']) is not int for item in completions):raise RuntimeError('inference token counts are not measured')
    predictions.append({'id':row['id'],'outputs':completions,'prompt_tokens':lengths[index]})
verify()
out.mkdir(parents=True,exist_ok=True)
(out/'predictions.json').write_text(json.dumps({'schema_version':'multivac_rsi.lmdeploy_batch.v1',
    'model_sha256':CONFIG['model_sha256'],'items_sha256':CONFIG['items_sha256'],
    'protocol_sha256':CONFIG['protocol_sha256'],'dependency_versions':CONFIG['dependencies'],
    'predictions':predictions},ensure_ascii=False,allow_nan=False),encoding='utf-8')
'''


@dataclass(frozen=True)
class LmdeployBatchAdapter:
    lease: LeaseSpec
    version: str
    backend: str = 'turbomind'
    engine_args: Mapping[str,object] = field(default_factory=dict)
    sampling: Mapping[str,object] = field(default_factory=dict)
    dependencies: Mapping[str,str] = field(default_factory=dict)
    python: str = 'python3'
    env: Mapping[str,str] = field(default_factory=dict)
    chat: Mapping[str,object] | None = None
    triton_cache_manager: str = 'native'

    def __post_init__(self):
        if not isinstance(self.lease,LeaseSpec) or self.lease.role is not Role.INFER:raise ValueError('LMDeploy target inference requires an INFER lease')
        if (any(type(getattr(self.lease,name)) is not int for name in ('timeout_s','gpu','mem_gb','disk_gb'))
                or type(self.lease.cpu) not in (int,float) or not math.isfinite(self.lease.cpu)):
            raise ValueError('inference resource types must be valid numeric quantities')
        if not isinstance(self.version,str) or not self.version.strip():raise ValueError('LMDeploy version must be pinned')
        if not isinstance(self.python,str) or not self.python.strip():raise ValueError('inference interpreter is required')
        if self.backend not in BACKENDS:raise ValueError('LMDeploy backend must be one of '+', '.join(sorted(BACKENDS)))
        for name in ('engine_args','sampling','dependencies','env'):
            if not isinstance(getattr(self,name),Mapping):raise ValueError(name+' must be an object')
            object.__setattr__(self,name,freeze_json(getattr(self,name)))
        # The checkpoint and its tokenizer are the submitted candidate, and the
        # chat template is the adapter's, so neither is an engine argument.
        if {'model_path','model_name','chat_template_config'}&set(self.engine_args):
            raise ValueError('LMDeploy model identity and chat template are bound by the adapter')
        pins=thaw_json(self.dependencies)
        if 'lmdeploy' in pins and pins['lmdeploy']!=self.version:raise ValueError('LMDeploy version declarations conflict')
        pins['lmdeploy']=self.version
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
        return InferenceCapabilities('lmdeploy',frozenset({'text'}),input_contract={
            'format':'json',
            'schema':{'type':'object','required':['items'],'additionalProperties':False,
                'properties':{'items':{'type':'array','minItems':1,
                    'items':{'type':'object','required':['id','prompt'],'additionalProperties':False,
                        'properties':{'id':{'type':'string','minLength':1},'prompt':{'type':'string'}}}}}},
            'constraints':['All item IDs must be distinct.',
                'Each prompt is handed to the engine as given; no chat template is applied.' if self.chat is None else
                'Each prompt is one user message rendered by the checkpoint chat template with '
                +json.dumps(thaw_json(self.chat).get('template_kwargs',{}),sort_keys=True)+'.'],
            'engine':self.backend,'sampling':thaw_json(self.sampling)})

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
        body={'worker':_WORKER,'image':self.lease.image,'version':self.version,'backend':self.backend,
              'engine_args':thaw_json(self.engine_args),'sampling':thaw_json(self.sampling),
              'dependencies':thaw_json(self.dependencies),'python':self.python,'env':thaw_json(self.env)}
        if self.chat is not None:  # raw-prompt protocols keep their digest
            body['chat']=thaw_json(self.chat)
        if self.triton_cache_manager!='native':
            body['triton_cache_manager']=self.triton_cache_manager
        return hashlib.sha256(json.dumps(body,sort_keys=True,allow_nan=False).encode()).hexdigest()

    def validate_inputs(self,candidate,items,*,artifacts):
        if candidate.kind is not CandidateKind.WEIGHTS or len(candidate.artifacts)!=1 or not candidate.artifacts[0].is_dir:
            raise ValueError('LMDeploy requires one full checkpoint directory candidate')
        artifacts.resolve(candidate.artifacts[0])
        payload=json.loads(artifacts.read_text(items))
        rows=payload.get('items') if isinstance(payload,dict) else None
        if (not isinstance(payload,dict) or set(payload)!={'items'} or not isinstance(rows,list) or not rows or any(not isinstance(row,dict) or set(row)!={'id','prompt'}
                or not isinstance(row['id'],str) or not row['id'] or not isinstance(row['prompt'],str) for row in rows)
                or len({row['id'] for row in rows})!=len(rows)):
            raise ValueError('inference items require distinct IDs and text prompts')
        config={'model_sha256':candidate.artifacts[0].sha256,'items_sha256':items.sha256,
                'protocol_sha256':self.protocol_sha256,'backend_config_class':BACKENDS[self.backend],
                'engine_args':thaw_json(self.engine_args),'sampling':thaw_json(self.sampling),
                'dependencies':thaw_json(self.dependencies),
                'chat':thaw_json(self.chat) if self.chat is not None else None}
        return config,rows

    def run(self,candidate,items,*,service,artifacts):
        config,rows=self.validate_inputs(candidate,items,artifacts=artifacts)
        if self.triton_cache_manager=='same_directory':
            config={**config,'triton_cache_source':package_file('multivac_rsi/runtime_compat/triton_cache.py').read_text(encoding='utf-8')}
        source='import json\nCONFIG=json.loads('+repr(json.dumps(config,allow_nan=False))+')\n'+_WORKER
        runner=artifacts.add_text(source,'lmdeploy_batch.py')
        result=service.run(candidate,items,runner=runner,gpu=self.lease.gpu,timeout_s=self.lease.timeout_s,
            image=self.lease.image,cpu=self.lease.cpu,mem_gb=self.lease.mem_gb,disk_gb=self.lease.disk_gb,
            python=self.python,env=thaw_json(self.env),gpu_mem_gb=self.lease.gpu_mem_gb)
        return self.validate_result(result,candidate,items,artifacts=artifacts)

    def validate_result(self,result,candidate,items,*,artifacts):
        config,rows=self.validate_inputs(candidate,items,artifacts=artifacts)
        if result.ok:
            output=json.loads((Path(artifacts.resolve(result.outputs))/'predictions.json').read_text(encoding='utf-8'))
            if (output.get('schema_version')!='multivac_rsi.lmdeploy_batch.v1' or output.get('model_sha256')!=config['model_sha256']
                    or output.get('items_sha256')!=items.sha256 or output.get('protocol_sha256')!=self.protocol_sha256
                    or output.get('dependency_versions')!=thaw_json(self.dependencies)
                    or not isinstance(output.get('predictions'),list) or [row.get('id') for row in output['predictions']]!=[row['id'] for row in rows]):
                raise ValueError('LMDeploy output identity or sample alignment differs')
            for row in output['predictions']:
                values=row.get('outputs')
                if (type(row.get('prompt_tokens')) is not int or row['prompt_tokens']<1
                        or not isinstance(values,list) or len(values)!=self.sampling.get('n',1)
                        or any(not isinstance(value,dict) or not isinstance(value.get('text'),str)
                               or type(value.get('tokens')) is not int or value['tokens']<0 for value in values)):
                    raise ValueError('LMDeploy output text or measured token counts are invalid')
        return result

    def collect(self,candidate,items,*,service,artifacts,lease,request_id):
        self.validate_inputs(candidate,items,artifacts=artifacts)
        return self.validate_result(service.collect(lease,request_id),candidate,items,artifacts=artifacts)


def create(configuration: Mapping[str, object]) -> LmdeployBatchAdapter:
    from multivac_rsi.inference_runtime import inference_lease_from_config

    allowed = {'adapter', 'lease', 'version', 'backend', 'engine_args', 'sampling', 'dependencies', 'python', 'env', 'chat', 'triton_cache_manager', 'required_input_types'}
    if set(configuration) - allowed:
        raise ValueError('unknown LMDeploy inference configuration fields')
    lease = inference_lease_from_config(configuration)
    kwargs = {key: configuration[key] for key in ('backend', 'engine_args', 'sampling', 'dependencies', 'python', 'env', 'chat', 'triton_cache_manager') if key in configuration}
    return LmdeployBatchAdapter(lease, configuration['version'], **kwargs)


def catalog_entry():
    from multivac_rsi.library_catalog import LibraryEntry

    return (
    LibraryEntry("infer", "lmdeploy", "InternLM/lmdeploy",
                 "quantization, batch inference and serving",
                 status="smoke_verified", entrypoint="registered:multivac_rsi.inferencers:lmdeploy",
                 notes="0.18.0 locked to 33 hashed wheels against the digest-pinned GPU base; TurboMind loaded the "
                       "real 14B Qwen3 checkpoint in 26.9s and generated at 248.9 output tokens/s over 8 batched "
                       "requests, greedy decode byte- identical to transformers' own on all three probes. It keeps "
                       "the base's torch 2.10.0+cu130 and upgrades transformers to 5.22.1 "
                       "(docs/evidence/2026-10-31-library-locks.json). A platform inference adapter now exists, "
                       "registered in default_inference_registry beside vllm_batch, with the same contract and the "
                       "same two departures as the sglang one, plus a third that is LMDeploy's own: it has "
                       "chat-template machinery that picks a template class by matching the model path and has to be "
                       "told which one when matching fails, and the adapter deliberately does not use it -- it "
                       "renders the checkpoint's own template and hands LMDeploy the rendered text with "
                       "do_preprocess=False, then requires Response.input_token_len to equal its own tokenization of "
                       "that same string, which is also what proves do_preprocess=False did not wrap the text in a "
                       "template again. n is the adapter's here by necessity: GenerationConfig.n documents that only "
                       "1 is supported. backend selects turbomind or pytorch, and only turbomind has ever run on this "
                       "cluster. On 2026-11-02 the adapter itself ran end to end on one H200, through the real "
                       "platform path rather than the worker script by hand: scripts/adapter_smoke_platform.py built "
                       "the compute backend from the site profile, registered the checkpoint and the items as artifacts, "
                       "and called adapter.run with the inference service out of host.agent_context(), so the lease, "
                       "the confined tar transfer, the exec and the release are all the platform's own "
                       "(artifacts/adapter-smoke/lmdeploy.json). The checkpoint is Qwen3-4B-Instruct-2507, "
                       "8,060,896,487 bytes, sha256 2c2a34fc, and deliberately not the 14B the lock used: the worker "
                       "hashes the whole model directory twice and the artifact store and the transfer each read it "
                       "again, so the tree is read five times per run, and 56 GB at the ~100 MB/s this storage gives "
                       "would have been most of an hour of hashing alone. exit 0, the lease released and terminal, 8 "
                       "items at one sample each, 146 prompt tokens and 144 completion tokens, every count a measured "
                       "integer; all eight answers are right, 127x31=3937 among them. TurboMind loaded the checkpoint "
                       "in about 3s. The run exercises the checks and not only the plumbing: predictions.json came "
                       "back carrying the model, items and protocol digests the adapter had computed before the lease "
                       "existed; Response.input_token_len equalled the adapter's own tokenization of the rendered "
                       "prompt on every row, which is what proves do_preprocess=False passed the text through instead "
                       "of wrapping it in a template again; and validate_result accepted the output shape, the prompt "
                       "alignment and the token counts. The contract tests are unchanged "
                       "(tests/test_lmdeploy_batch_adapter.py, 15 tests). What one run does not show: the pytorch "
                       "backend, any quantization path, n>1, tp>1, and any model family other than qwen3. The adapter "
                       "also measures no generation time of its own, so there is no adapter-side tokens/s to report "
                       "-- the 334.9s the lease took is dominated by moving and hashing 8 GB, and the 248.9 tok/s "
                       "above is still the library's number and not the adapter's.")
    )


from multivac_rsi.inference_runtime import InferenceRegistration  # noqa: E402

registration = InferenceRegistration(factory=create, catalog_entry_fn=catalog_entry)
