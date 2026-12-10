"""Configured NVIDIA TensorRT-LLM offline batch generation on a frozen checkpoint.

The shape matches the other offline batch inference adapters (``vllm``,
``sglang``, ``lmdeploy``, ``mlx_lm``, ``tgi``, ``llama_cpp``): one leased
INFER unit, one real-file worker script that verifies candidate, item, and
pinned dependency identities before and after generating, and one
``predictions.json`` output whose ``protocol_sha256`` covers the worker source
and configuration.

Three details belong to TensorRT-LLM itself (measured on this deployment and
recorded in ``library_catalog.py``):

* OpenMPI defaults to UCX on cluster nodes without an InfiniBand UCX endpoint
  (``ucp_ep_create failed: Address not valid``). The worker sets
  ``OMPI_MCA_pml=ob1`` and ``OMPI_MCA_btl=self,vader,tcp`` by default unless
  the caller overrides them in ``env``.
* ``mpi4py.futures`` re-imports ``__main__`` by path, so the worker executes
  its entrypoint under ``if __name__ == '__main__':`` inside the real file
  staged by the inference service rather than top-level code.
* ``trust_remote_code`` is pinned ``False`` on both ``tensorrt_llm.LLM`` and
  ``AutoTokenizer`` because the candidate checkpoint is the object under test.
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

#: Engine arguments owned by the adapter so a configuration cannot point
#: ``tensorrt_llm.LLM`` at different weights or enable remote code execution.
RESERVED_ENGINE_ARGS = frozenset({'model', 'tokenizer', 'trust_remote_code'})

#: Default OpenMPI environment avoiding UCX endpoint failures in confined pods.
DEFAULT_MPI_ENV = {
    'OMPI_MCA_pml': 'ob1',
    'OMPI_MCA_btl': 'self,vader,tcp',
}

_WORKER = '''import argparse,hashlib,json,os,pathlib,time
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

def verify(model,items):
    if identity(model)!=CONFIG['model_sha256'] or identity(items)!=CONFIG['items_sha256']:
        raise RuntimeError('inference input identity differs')
    if {name:version(name) for name in CONFIG['dependencies']}!=CONFIG['dependencies']:
        raise RuntimeError('inference dependency version differs')

def main():
    parser=argparse.ArgumentParser()
    for name in ('candidate','items','out'):parser.add_argument('--'+name,required=True)
    args=parser.parse_args()
    model=pathlib.Path(args.candidate);items=pathlib.Path(args.items);out=pathlib.Path(args.out)
    verify(model,items)
    os.environ.setdefault('OMPI_MCA_pml','ob1')
    os.environ.setdefault('OMPI_MCA_btl','self,vader,tcp')
    if CONFIG['engine_args'].get('tensor_parallel_size',1)==1:os.environ.setdefault('TLLM_WORKER_USE_SINGLE_PROCESS','1')
    os.environ.setdefault('HF_HUB_OFFLINE','1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
    cuda_root=pathlib.Path('/usr/local/cuda')
    if cuda_root.is_dir():
        os.environ.setdefault('CUDA_HOME',str(cuda_root))
        cuda_bin=cuda_root/'bin'
        if cuda_bin.is_dir():
            prev=os.environ.get('PATH','')
            if str(cuda_bin) not in prev.split(os.pathsep):
                os.environ['PATH']=str(cuda_bin)+(os.pathsep+prev if prev else '')
        for env_key,rel in (('TRITON_PTXAS_PATH','bin/ptxas'),('TRITON_CUOBJDUMP_PATH','bin/cuobjdump'),('TRITON_NVDISASM_PATH','bin/nvdisasm'),('TRITON_CUDACRT_PATH','include'),('TRITON_CUDART_PATH','include'),('TRITON_CUPTI_INCLUDE_PATH','include'),('TRITON_CUPTI_LIB_PATH','lib64'),('TRITON_LIBDEVICE_PATH','nvvm/libdevice/libdevice.10.bc')):
            cand=cuda_root/rel
            if cand.exists():os.environ.setdefault(env_key,str(cand))
    cuda_incs=[d for d in ('/usr/local/cuda/targets/x86_64-linux/include','/usr/local/cuda/include') if pathlib.Path(d,'cuda.h').is_file()]
    if cuda_incs:
        for var in ('C_INCLUDE_PATH','CPATH'):
            prev=os.environ.get(var,'')
            os.environ[var]=os.pathsep.join(cuda_incs+([prev] if prev else []))
    if CONFIG.get('triton_cache_source'):
        import sys,tempfile
        compat=tempfile.mkdtemp(prefix='rsi-compat-')
        pathlib.Path(compat,'triton_same_directory.py').write_text(CONFIG['triton_cache_source'],encoding='utf-8')
        sys.path.insert(0,compat)
        os.environ['PYTHONPATH']=compat+os.pathsep+os.environ.get('PYTHONPATH','')
        os.environ['TRITON_CACHE_MANAGER']='triton_same_directory:SameDirectoryFileCacheManager'
        os.environ.setdefault('TRITON_CACHE_DIR',tempfile.mkdtemp(prefix='rsi-triton-'))
    from tensorrt_llm import LLM,SamplingParams
    rows=json.loads(items.read_text(encoding='utf-8'))['items']
    chat=CONFIG.get('chat')
    if chat is None:
        prompts=[row['prompt'] for row in rows]
    else:
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained(str(model),trust_remote_code=False)
        prompts=[tokenizer.apply_chat_template([{'role':'user','content':row['prompt']}],tokenize=False,
            add_generation_prompt=True,**(chat.get('template_kwargs') or {})) for row in rows]
    sampling_cfg=dict(CONFIG['sampling'])
    expected_n=sampling_cfg.get('n',1)
    max_tokens=sampling_cfg['max_tokens']
    loaded=time.time()
    engine=LLM(model=str(model),trust_remote_code=False,**CONFIG['engine_args'])
    load_seconds=round(time.time()-loaded,2)
    try:
        generated=engine.generate(prompts,SamplingParams(**sampling_cfg),use_tqdm=False)
    finally:
        shutdown=getattr(engine,'shutdown',None)
        if callable(shutdown):
            shutdown()
    if len(generated)!=len(rows):raise RuntimeError('inference output count differs')
    predictions=[]
    for row,prompt_text,response in zip(rows,prompts,generated):
        prompt_ids=getattr(response,'prompt_token_ids',None)
        if not isinstance(prompt_ids,(list,tuple)) or len(prompt_ids)<1:
            raise RuntimeError('inference prompt token counts are not measured')
        if getattr(response,'prompt',None) is not None and (
            (response.prompt!=prompt_text) if chat is None else (row['prompt'] not in response.prompt)
        ):
            raise RuntimeError('inference prompt alignment differs')
        completions=[]
        for item in response.outputs:
            tok_ids=getattr(item,'token_ids',None)
            text=getattr(item,'text',None)
            if not isinstance(text,str) or not isinstance(tok_ids,(list,tuple)):
                raise RuntimeError('inference completion text or token ids missing')
            if len(tok_ids)>max_tokens:
                raise RuntimeError('inference completion exceeded max_tokens')
            completions.append({'text':text,'tokens':len(tok_ids),
                                'finish_reason':getattr(item,'finish_reason',None)})
        if len(completions)!=expected_n:raise RuntimeError('inference completion count differs')
        predictions.append({'id':row['id'],'outputs':completions,'prompt_tokens':len(prompt_ids)})
    verify(model,items)
    out.mkdir(parents=True,exist_ok=True)
    (out/'predictions.json').write_text(json.dumps({'schema_version':'multivac_rsi.tensorrt_llm_batch.v1',
        'model_sha256':CONFIG['model_sha256'],'items_sha256':CONFIG['items_sha256'],
        'protocol_sha256':CONFIG['protocol_sha256'],'dependency_versions':CONFIG['dependencies'],
        'load_seconds':load_seconds,'predictions':predictions},ensure_ascii=False,allow_nan=False),encoding='utf-8')

if __name__=='__main__':
    main()
'''


@dataclass(frozen=True)
class TensorrtLlmBatchAdapter:
    lease: LeaseSpec
    version: str
    engine_args: Mapping[str, object] = field(default_factory=dict)
    sampling: Mapping[str, object] = field(default_factory=dict)
    dependencies: Mapping[str, str] = field(default_factory=dict)
    python: str = '/usr/bin/python3'
    env: Mapping[str, str] = field(default_factory=dict)
    chat: Mapping[str, object] | None = None
    triton_cache_manager: str = 'same_directory'

    def __post_init__(self):
        if not isinstance(self.lease, LeaseSpec) or self.lease.role is not Role.INFER:
            raise ValueError('TensorRT-LLM target inference requires an INFER lease')
        if (any(type(getattr(self.lease, name)) is not int for name in ('timeout_s', 'gpu', 'mem_gb', 'disk_gb'))
                or type(self.lease.cpu) not in (int, float) or not math.isfinite(self.lease.cpu)):
            raise ValueError('inference resource types must be valid numeric quantities')
        if self.lease.gpu < 1:
            raise ValueError('TensorRT-LLM target inference requires at least 1 GPU')
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError('TensorRT-LLM version must be pinned')
        if not isinstance(self.python, str) or not self.python.strip():
            raise ValueError('inference interpreter is required')
        for name in ('engine_args', 'sampling', 'dependencies', 'env'):
            if not isinstance(getattr(self, name), Mapping):
                raise ValueError(name + ' must be an object')
            object.__setattr__(self, name, freeze_json(getattr(self, name)))
        reserved = sorted(set(self.engine_args) & RESERVED_ENGINE_ARGS)
        if reserved:
            raise ValueError('TensorRT-LLM engine_args cannot override ' + ', '.join(reserved))
        if 'tensor_parallel_size' in self.engine_args:
            tp = self.engine_args['tensor_parallel_size']
            if type(tp) is not int or tp < 1 or tp > self.lease.gpu:
                raise ValueError('tensor_parallel_size must be a positive integer within lease GPU count')
        pins = thaw_json(self.dependencies)
        if 'tensorrt_llm' in pins and pins['tensorrt_llm'] != self.version:
            raise ValueError('TensorRT-LLM version declarations conflict')
        pins['tensorrt_llm'] = self.version
        if any(not isinstance(name, str) or not name.strip() or not isinstance(value, str) or not value.strip()
               for name, value in pins.items()):
            raise ValueError('inference dependency pins must be explicit strings')
        object.__setattr__(self, 'dependencies', freeze_json(pins))
        tp_effective = self.engine_args.get('tensor_parallel_size', 1)
        default_env = dict(DEFAULT_MPI_ENV)
        if tp_effective == 1:
            default_env['TLLM_WORKER_USE_SINGLE_PROCESS'] = '1'
        env_merged = {**default_env, **thaw_json(self.env)}
        if any(not isinstance(name, str) or not name or not isinstance(value, str)
               for name, value in env_merged.items()):
            raise ValueError('inference env must contain strings')
        object.__setattr__(self, 'env', freeze_json(env_merged))
        if self.chat is not None:
            if (not isinstance(self.chat, Mapping) or set(self.chat) - {'template_kwargs'}
                    or not isinstance(self.chat.get('template_kwargs', {}), Mapping)):
                raise ValueError('chat configures only template_kwargs')
            object.__setattr__(self, 'chat', freeze_json(self.chat))
        count = self.sampling.get('n', 1)
        if type(count) is not int or count < 1:
            raise ValueError('sampling n must be a positive integer')
        limit = self.sampling.get('max_tokens')
        if type(limit) is not int or limit < 1:
            raise ValueError('sampling max_tokens must be a positive integer')
        if count > 1 and not float(self.sampling.get('temperature', 0.0)) > 0.0:
            raise ValueError('more than one sample needs a temperature above 0')
        if self.triton_cache_manager not in {'native', 'same_directory'}:
            raise ValueError('triton_cache_manager must be native or same_directory')
        json.dumps({'engine_args': thaw_json(self.engine_args), 'sampling': thaw_json(self.sampling)}, allow_nan=False)

    def capabilities(self):
        return InferenceCapabilities('tensorrt_llm', frozenset({'text'}), input_contract={
            'format': 'json',
            'schema': {'type': 'object', 'required': ['items'], 'additionalProperties': False,
                       'properties': {'items': {'type': 'array', 'minItems': 1,
                           'items': {'type': 'object', 'required': ['id', 'prompt'], 'additionalProperties': False,
                               'properties': {'id': {'type': 'string', 'minLength': 1},
                                              'prompt': {'type': 'string'}}}}}},
            'constraints': [
                'All item IDs must be distinct.',
                'Each prompt is passed directly to TensorRT-LLM; no chat template is applied.'
                if self.chat is None else
                'Each prompt is one user message rendered by the checkpoint chat template with '
                + json.dumps(thaw_json(self.chat).get('template_kwargs', {}), sort_keys=True) + '.',
                'Generation requires an NVIDIA GPU lease (gpu >= 1).',
            ],
            'engine_args': thaw_json(self.engine_args),
            'sampling': thaw_json(self.sampling),
        })

    def validate_retained_resource(self, spec, candidate):
        from dataclasses import asdict
        configured = self.lease
        expected = LeaseSpec(Role.INFER, configured.image, configured.timeout_s + 120, gpu=configured.gpu,
                             gpu_mem_gb=configured.gpu_mem_gb, cpu=configured.cpu, mem_gb=configured.mem_gb,
                             disk_gb=configured.disk_gb, label=f'infer:{candidate.id}')
        if dict(spec) != {**asdict(expected), 'role': Role.INFER.value}:
            raise ValueError('running inference resource differs from its configured environment')

    def project_outputs(self, result, *, artifacts):
        if not result.ok:
            raise ValueError('failed inference has no public output')
        return self.project_artifact(result.outputs, artifacts=artifacts)

    def project_artifact(self, outputs, *, artifacts):
        return json.loads((Path(artifacts.resolve(outputs)) / 'predictions.json').read_text(encoding='utf-8'))

    @property
    def protocol_sha256(self):
        body = {'worker': _WORKER, 'image': self.lease.image, 'version': self.version,
                'engine_args': thaw_json(self.engine_args), 'sampling': thaw_json(self.sampling),
                'dependencies': thaw_json(self.dependencies), 'python': self.python, 'env': thaw_json(self.env)}
        if self.chat is not None:
            body['chat'] = thaw_json(self.chat)
        if self.triton_cache_manager != 'native':
            body['triton_cache_manager'] = self.triton_cache_manager
        return hashlib.sha256(json.dumps(body, sort_keys=True, allow_nan=False).encode()).hexdigest()

    def validate_inputs(self, candidate, items, *, artifacts):
        if candidate.kind is not CandidateKind.WEIGHTS or len(candidate.artifacts) != 1 or not candidate.artifacts[0].is_dir:
            raise ValueError('TensorRT-LLM requires one full checkpoint directory candidate')
        artifacts.resolve(candidate.artifacts[0])
        payload = json.loads(artifacts.read_text(items))
        rows = payload.get('items') if isinstance(payload, dict) else None
        if (not isinstance(payload, dict) or set(payload) != {'items'} or not isinstance(rows, list) or not rows
                or any(not isinstance(row, dict) or set(row) != {'id', 'prompt'}
                       or not isinstance(row['id'], str) or not row['id']
                       or not isinstance(row['prompt'], str) for row in rows)
                or len({row['id'] for row in rows}) != len(rows)):
            raise ValueError('inference items require distinct IDs and text prompts')
        config = {'model_sha256': candidate.artifacts[0].sha256, 'items_sha256': items.sha256,
                  'protocol_sha256': self.protocol_sha256,
                  'engine_args': thaw_json(self.engine_args), 'sampling': thaw_json(self.sampling),
                  'dependencies': thaw_json(self.dependencies),
                  'chat': thaw_json(self.chat) if self.chat is not None else None,
                  'triton_cache_source': package_file('multivac_rsi/runtime_compat/triton_cache.py').read_text(encoding='utf-8') if self.triton_cache_manager == 'same_directory' else None}
        return config, rows

    def run(self, candidate, items, *, service, artifacts):
        config, _rows = self.validate_inputs(candidate, items, artifacts=artifacts)
        source = 'import json\nCONFIG=json.loads(' + repr(json.dumps(config, allow_nan=False)) + ')\n' + _WORKER
        runner = artifacts.add_text(source, 'tensorrt_llm_batch.py')
        result = service.run(candidate, items, runner=runner, gpu=self.lease.gpu, timeout_s=self.lease.timeout_s,
                             image=self.lease.image, cpu=self.lease.cpu, mem_gb=self.lease.mem_gb,
                             disk_gb=self.lease.disk_gb, python=self.python, env=thaw_json(self.env),
                             gpu_mem_gb=self.lease.gpu_mem_gb)
        return self.validate_result(result, candidate, items, artifacts=artifacts)

    def validate_result(self, result, candidate, items, *, artifacts):
        config, rows = self.validate_inputs(candidate, items, artifacts=artifacts)
        if result.ok:
            output = json.loads((Path(artifacts.resolve(result.outputs)) / 'predictions.json').read_text(encoding='utf-8'))
            if (output.get('schema_version') != 'multivac_rsi.tensorrt_llm_batch.v1'
                    or output.get('model_sha256') != config['model_sha256']
                    or output.get('items_sha256') != items.sha256
                    or output.get('protocol_sha256') != self.protocol_sha256
                    or output.get('dependency_versions') != thaw_json(self.dependencies)
                    or not isinstance(output.get('predictions'), list)
                    or [row.get('id') for row in output['predictions']] != [row['id'] for row in rows]):
                raise ValueError('TensorRT-LLM output identity or sample alignment differs')
            for row in output['predictions']:
                values = row.get('outputs')
                if (type(row.get('prompt_tokens')) is not int or row['prompt_tokens'] < 1
                        or not isinstance(values, list) or len(values) != self.sampling.get('n', 1)
                        or any(not isinstance(value, dict) or not isinstance(value.get('text'), str)
                               or type(value.get('tokens')) is not int or value['tokens'] < 0
                               or value['tokens'] > self.sampling['max_tokens'] for value in values)):
                    raise ValueError('TensorRT-LLM output text or measured token counts are invalid')
        return result

    def collect(self, candidate, items, *, service, artifacts, lease, request_id):
        self.validate_inputs(candidate, items, artifacts=artifacts)
        return self.validate_result(service.collect(lease, request_id), candidate, items, artifacts=artifacts)


def create(configuration: Mapping[str, object]) -> TensorrtLlmBatchAdapter:
    from multivac_rsi.inference_runtime import inference_lease_from_config

    allowed = {'adapter', 'lease', 'version', 'engine_args', 'sampling', 'dependencies',
               'python', 'env', 'chat', 'triton_cache_manager', 'required_input_types'}
    if set(configuration) - allowed:
        raise ValueError('unknown TensorRT-LLM inference configuration fields')
    lease = inference_lease_from_config(configuration)
    kwargs = {key: configuration[key]
              for key in ('engine_args', 'sampling', 'dependencies', 'python', 'env', 'chat', 'triton_cache_manager')
              if key in configuration}
    return TensorrtLlmBatchAdapter(lease, configuration['version'], **kwargs)


def catalog_entry():
    from multivac_rsi.library_catalog import LibraryEntry

    return LibraryEntry(
        "infer",
        "tensorrt_llm",
        "NVIDIA/TensorRT-LLM",
        "compiled inference for NVIDIA GPUs",
        status="adapter_unverified",
        entrypoint="registered:multivac_rsi.inferencers:tensorrt_llm",
        notes="TensorRT-LLM offline batch inference adapter registered under "
              "multivac_rsi.inferencers:tensorrt_llm; sets OpenMPI ob1/tcp defaults, "
              "guards worker execution under __main__ for mpi4py.futures, and verifies "
              "input and dependency hashes before and after generation.",
    )


from multivac_rsi.inference_runtime import InferenceRegistration  # noqa: E402

registration = InferenceRegistration(factory=create, catalog_entry_fn=catalog_entry)
