"""Configured llama.cpp (llama-cpp-python) batch generation on a frozen GGUF model.

The shape matches the other offline batch inference adapters (``vllm``,
``sglang``, ``lmdeploy``, ``mlx_lm``, ``tgi``): one leased INFER unit, one
worker script that verifies the candidate and item identities and pinned
dependency versions before and after generating, and one ``predictions.json``
output whose ``protocol_sha256`` covers the worker source and configuration.

Three details belong to ``llama-cpp-python`` itself rather than preference:

* The model input is a GGUF file -- either a single ``.gguf`` artifact or a
  directory artifact containing exactly one ``.gguf`` file. The worker hashes
  the candidate path before resolving the ``.gguf`` file inside it.
* ``Llama.__init__`` takes ``model_path`` (owned by the adapter) plus engine
  parameters such as ``n_ctx``, ``n_threads``, ``n_gpu_layers``, ``seed``,
  ``n_batch`` and ``chat_format``. When the lease carries ``gpu == 0``,
  ``n_gpu_layers`` must be ``0``; when ``gpu > 0``, the worker verifies
  ``llama_cpp.llama_supports_gpu_offload()`` is ``True`` so a CPU-only wheel
  cannot lease and idle a GPU.
* ``sampling.n`` is handled by the adapter: neither ``Llama.__call__`` nor
  ``Llama.create_chat_completion`` generates multiple independent samples in
  one call. ``n > 1`` requires ``temperature > 0.0`` (otherwise greedy decoding
  repeats the same text ``n`` times), and when ``seed`` is configured it is
  offset by sample index so independent samples do not replay the same seed.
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

#: Engine arguments from ``llama_cpp.Llama.__init__`` that are JSON-serializable
#: and safe for a run configuration to set. ``model_path`` is owned by the
#: adapter; Python-object hooks (``chat_handler``, ``draft_model``,
#: ``tokenizer``) cannot cross the JSON boundary.
ENGINE_ARGS = frozenset({
    'n_gpu_layers', 'split_mode', 'main_gpu', 'tensor_split', 'vocab_only',
    'use_mmap', 'use_mlock', 'kv_overrides', 'seed', 'n_ctx', 'n_batch',
    'n_ubatch', 'n_threads', 'n_threads_batch', 'rope_scaling_type',
    'pooling_type', 'attention_type', 'rope_freq_base', 'rope_freq_scale',
    'yarn_ext_factor', 'yarn_attn_factor', 'yarn_beta_fast', 'yarn_beta_slow',
    'yarn_orig_ctx', 'logits_all', 'embedding', 'offload_kqv', 'flash_attn',
    'op_offload', 'swa_full', 'no_perf', 'last_n_tokens_size', 'numa',
    'chat_format', 'type_k', 'type_v', 'spm_infill', 'verbose',
})

#: Sampling parameters accepted by both ``Llama.__call__`` and
#: ``Llama.create_chat_completion`` (in ``llama-cpp-python 0.3.36``).
#: ``stream``, ``echo``, ``prompt``, ``messages``, ``model`` and ``logprobs``
#: are reserved because the output contract depends on them.
SAMPLING_ARGS = frozenset({
    'temperature', 'top_p', 'min_p', 'typical_p', 'top_k',
    'repeat_penalty', 'frequency_penalty', 'presence_penalty',
    'tfs_z', 'mirostat_mode', 'mirostat_tau', 'mirostat_eta',
    'stop', 'seed',
})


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
def resolve_gguf(path):
    if path.is_file():
        if path.suffix.lower()!='.gguf':raise RuntimeError('llama.cpp candidate file is not a .gguf')
        return path
    found=sorted(p for p in path.rglob('*.gguf') if p.is_file())
    if len(found)!=1:raise RuntimeError('llama.cpp candidate directory must contain exactly one .gguf file')
    return found[0]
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
gguf_file=resolve_gguf(model)
import llama_cpp
gpu_offload=bool(llama_cpp.llama_supports_gpu_offload())
if CONFIG['lease_gpu']>0 and not gpu_offload:
    raise RuntimeError('llama-cpp-python wheel has no GPU offload support for a GPU lease')
engine_args=dict(CONFIG['engine_args'])
engine_args.setdefault('verbose',False)
if CONFIG['lease_gpu']==0:
    engine_args.setdefault('n_gpu_layers',0)
rows=json.loads(items.read_text(encoding='utf-8'))['items']
sampling=dict(CONFIG['sampling']);count=sampling.pop('n',1);limit=sampling.pop('max_tokens')
base_seed=sampling.pop('seed',None)
chat=CONFIG.get('chat')
loaded=time.time()
engine=llama_cpp.Llama(model_path=str(gguf_file),**engine_args)
load_seconds=round(time.time()-loaded,2)
predictions=[]
for row in rows:
    completions=[]
    prompt_tokens=None
    for sample_index in range(count):
        call_kwargs=dict(sampling)
        if base_seed is not None:
            call_kwargs['seed']=base_seed+sample_index
        if chat is None:
            response=engine(row['prompt'],max_tokens=limit,stream=False,**call_kwargs)
            choices=response.get('choices') or []
            if len(choices)!=1:raise RuntimeError('inference output choice count differs')
            text=choices[0].get('text')
            finish_reason=choices[0].get('finish_reason')
        else:
            messages=[]
            system_prompt=chat.get('system_prompt')
            if system_prompt:
                messages.append({'role':'system','content':system_prompt})
            messages.append({'role':'user','content':row['prompt']})
            response=engine.create_chat_completion(messages=messages,max_tokens=limit,stream=False,**call_kwargs)
            choices=response.get('choices') or []
            if len(choices)!=1:raise RuntimeError('inference output choice count differs')
            message=choices[0].get('message') or {}
            text=message.get('content')
            finish_reason=choices[0].get('finish_reason')
        usage=response.get('usage') or {}
        pt=usage.get('prompt_tokens');ct=usage.get('completion_tokens')
        if type(pt) is not int or pt<1 or type(ct) is not int or ct<0 or ct>limit:
            raise RuntimeError('inference token counts are not valid measured integers')
        if not isinstance(text,str):raise RuntimeError('inference completion text is missing')
        if prompt_tokens is None:prompt_tokens=pt
        elif prompt_tokens!=pt:raise RuntimeError('inference prompt token count drifted across samples')
        completions.append({'text':text,'tokens':ct,'finish_reason':finish_reason})
    predictions.append({'id':row['id'],'outputs':completions,'prompt_tokens':prompt_tokens})
verify()
out.mkdir(parents=True,exist_ok=True)
(out/'predictions.json').write_text(json.dumps({'schema_version':'multivac_rsi.llama_cpp_batch.v1',
    'model_sha256':CONFIG['model_sha256'],'items_sha256':CONFIG['items_sha256'],
    'protocol_sha256':CONFIG['protocol_sha256'],'dependency_versions':CONFIG['dependencies'],
    'gpu_offload_supported':gpu_offload,'n_gpu_layers':engine_args.get('n_gpu_layers',0),
    'load_seconds':load_seconds,'predictions':predictions},ensure_ascii=False,allow_nan=False),encoding='utf-8')
'''


@dataclass(frozen=True)
class LlamaCppBatchAdapter:
    lease: LeaseSpec
    version: str
    engine_args: Mapping[str, object] = field(default_factory=dict)
    sampling: Mapping[str, object] = field(default_factory=dict)
    dependencies: Mapping[str, str] = field(default_factory=dict)
    python: str = 'python3'
    env: Mapping[str, str] = field(default_factory=dict)
    chat: Mapping[str, object] | None = None

    def __post_init__(self):
        if not isinstance(self.lease, LeaseSpec) or self.lease.role is not Role.INFER:
            raise ValueError('llama.cpp target inference requires an INFER lease')
        if (any(type(getattr(self.lease, name)) is not int for name in ('timeout_s', 'gpu', 'mem_gb', 'disk_gb'))
                or type(self.lease.cpu) not in (int, float) or not math.isfinite(self.lease.cpu)):
            raise ValueError('inference resource types must be valid numeric quantities')
        if self.lease.gpu < 0:
            raise ValueError('inference lease GPU count must be non-negative')
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError('llama-cpp-python version must be pinned')
        if not isinstance(self.python, str) or not self.python.strip():
            raise ValueError('inference interpreter is required')
        for name in ('engine_args', 'sampling', 'dependencies', 'env'):
            if not isinstance(getattr(self, name), Mapping):
                raise ValueError(name + ' must be an object')
            object.__setattr__(self, name, freeze_json(getattr(self, name)))
        unknown_engine = sorted(set(self.engine_args) - ENGINE_ARGS)
        if unknown_engine:
            raise ValueError('llama.cpp engine takes no ' + ', '.join(unknown_engine))
        n_gpu_layers = self.engine_args.get('n_gpu_layers', 0)
        if type(n_gpu_layers) is not int:
            raise ValueError('n_gpu_layers must be an integer')
        if self.lease.gpu == 0 and n_gpu_layers != 0:
            raise ValueError('n_gpu_layers must be 0 when the lease carries no GPU')
        if 'n_ctx' in self.engine_args:
            n_ctx = self.engine_args['n_ctx']
            if type(n_ctx) is not int or n_ctx < 1:
                raise ValueError('n_ctx must be a positive integer')
        if 'n_threads' in self.engine_args and self.engine_args['n_threads'] is not None:
            n_threads = self.engine_args['n_threads']
            if type(n_threads) is not int or n_threads < 1:
                raise ValueError('n_threads must be a positive integer')
        pins = thaw_json(self.dependencies)
        if 'llama-cpp-python' in pins and pins['llama-cpp-python'] != self.version:
            raise ValueError('llama-cpp-python version declarations conflict')
        pins['llama-cpp-python'] = self.version
        if any(not isinstance(name, str) or not name.strip() or not isinstance(value, str) or not value.strip()
               for name, value in pins.items()):
            raise ValueError('inference dependency pins must be explicit strings')
        object.__setattr__(self, 'dependencies', freeze_json(pins))
        if any(not isinstance(name, str) or not name or not isinstance(value, str)
               for name, value in self.env.items()):
            raise ValueError('inference env must contain strings')
        if self.chat is not None:
            if not isinstance(self.chat, Mapping) or set(self.chat) - {'system_prompt'}:
                raise ValueError('chat configures only optional system_prompt')
            if 'system_prompt' in self.chat and not isinstance(self.chat['system_prompt'], str):
                raise ValueError('chat system_prompt must be a string')
            object.__setattr__(self, 'chat', freeze_json(self.chat))
        count = self.sampling.get('n', 1)
        if type(count) is not int or count < 1:
            raise ValueError('sampling n must be a positive integer')
        limit = self.sampling.get('max_tokens')
        if type(limit) is not int or limit < 1:
            raise ValueError('sampling max_tokens must be a positive integer')
        unknown_sampling = sorted(set(self.sampling) - SAMPLING_ARGS - {'n', 'max_tokens'})
        if unknown_sampling:
            raise ValueError('llama.cpp sampling takes no ' + ', '.join(unknown_sampling))
        if 'seed' in self.sampling and self.sampling['seed'] is not None and type(self.sampling['seed']) is not int:
            raise ValueError('sampling seed must be an integer')
        if count > 1 and not float(self.sampling.get('temperature', 0.0)) > 0.0:
            raise ValueError('more than one sample needs a temperature above 0')
        json.dumps({'engine_args': thaw_json(self.engine_args), 'sampling': thaw_json(self.sampling)}, allow_nan=False)

    def capabilities(self):
        return InferenceCapabilities('llama_cpp', frozenset({'text'}), input_contract={
            'format': 'json',
            'schema': {'type': 'object', 'required': ['items'], 'additionalProperties': False,
                       'properties': {'items': {'type': 'array', 'minItems': 1,
                           'items': {'type': 'object', 'required': ['id', 'prompt'], 'additionalProperties': False,
                               'properties': {'id': {'type': 'string', 'minLength': 1},
                                              'prompt': {'type': 'string'}}}}}},
            'constraints': [
                'All item IDs must be distinct.',
                'Each prompt is passed directly to llama.cpp completion; no chat template is applied.'
                if self.chat is None else
                'Each prompt is one user message rendered by the GGUF chat template via create_chat_completion.',
                'Candidate must be a .gguf file or a directory containing exactly one .gguf file.',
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
                'lease_gpu': self.lease.gpu, 'engine_args': thaw_json(self.engine_args),
                'sampling': thaw_json(self.sampling), 'dependencies': thaw_json(self.dependencies),
                'python': self.python, 'env': thaw_json(self.env)}
        if self.chat is not None:
            body['chat'] = thaw_json(self.chat)
        return hashlib.sha256(json.dumps(body, sort_keys=True, allow_nan=False).encode()).hexdigest()

    def validate_inputs(self, candidate, items, *, artifacts):
        if candidate.kind is not CandidateKind.WEIGHTS or len(candidate.artifacts) != 1:
            raise ValueError('llama.cpp requires one GGUF weights candidate artifact')
        resolved = Path(artifacts.resolve(candidate.artifacts[0]))
        if resolved.is_file():
            if resolved.suffix.lower() != '.gguf':
                raise ValueError('llama.cpp candidate file must have a .gguf suffix')
        elif resolved.is_dir():
            ggufs = sorted(p for p in resolved.rglob('*.gguf') if p.is_file())
            if len(ggufs) != 1:
                raise ValueError('llama.cpp candidate directory must contain exactly one .gguf file')
        else:
            raise ValueError('llama.cpp candidate path must be a .gguf file or directory')
        payload = json.loads(artifacts.read_text(items))
        rows = payload.get('items') if isinstance(payload, dict) else None
        if (not isinstance(payload, dict) or set(payload) != {'items'} or not isinstance(rows, list) or not rows
                or any(not isinstance(row, dict) or set(row) != {'id', 'prompt'}
                       or not isinstance(row['id'], str) or not row['id']
                       or not isinstance(row['prompt'], str) for row in rows)
                or len({row['id'] for row in rows}) != len(rows)):
            raise ValueError('inference items require distinct IDs and text prompts')
        config = {'model_sha256': candidate.artifacts[0].sha256, 'items_sha256': items.sha256,
                  'protocol_sha256': self.protocol_sha256, 'lease_gpu': self.lease.gpu,
                  'engine_args': thaw_json(self.engine_args), 'sampling': thaw_json(self.sampling),
                  'dependencies': thaw_json(self.dependencies),
                  'chat': thaw_json(self.chat) if self.chat is not None else None}
        return config, rows

    def run(self, candidate, items, *, service, artifacts):
        config, _rows = self.validate_inputs(candidate, items, artifacts=artifacts)
        source = 'import json\nCONFIG=json.loads(' + repr(json.dumps(config, allow_nan=False)) + ')\n' + _WORKER
        runner = artifacts.add_text(source, 'llama_cpp_batch.py')
        result = service.run(candidate, items, runner=runner, gpu=self.lease.gpu, timeout_s=self.lease.timeout_s,
                             image=self.lease.image, cpu=self.lease.cpu, mem_gb=self.lease.mem_gb,
                             disk_gb=self.lease.disk_gb, python=self.python, env=thaw_json(self.env),
                             gpu_mem_gb=self.lease.gpu_mem_gb)
        return self.validate_result(result, candidate, items, artifacts=artifacts)

    def validate_result(self, result, candidate, items, *, artifacts):
        config, rows = self.validate_inputs(candidate, items, artifacts=artifacts)
        if result.ok:
            output = json.loads((Path(artifacts.resolve(result.outputs)) / 'predictions.json').read_text(encoding='utf-8'))
            if (output.get('schema_version') != 'multivac_rsi.llama_cpp_batch.v1'
                    or output.get('model_sha256') != config['model_sha256']
                    or output.get('items_sha256') != items.sha256
                    or output.get('protocol_sha256') != self.protocol_sha256
                    or output.get('dependency_versions') != thaw_json(self.dependencies)
                    or not isinstance(output.get('predictions'), list)
                    or [row.get('id') for row in output['predictions']] != [row['id'] for row in rows]):
                raise ValueError('llama.cpp output identity or sample alignment differs')
            if self.lease.gpu > 0 and output.get('gpu_offload_supported') is not True:
                raise ValueError('llama.cpp GPU lease did not verify GPU offload support')
            for row in output['predictions']:
                values = row.get('outputs')
                if (type(row.get('prompt_tokens')) is not int or row['prompt_tokens'] < 1
                        or not isinstance(values, list) or len(values) != self.sampling.get('n', 1)
                        or any(not isinstance(value, dict) or not isinstance(value.get('text'), str)
                               or type(value.get('tokens')) is not int or value['tokens'] < 0
                               or value['tokens'] > self.sampling['max_tokens'] for value in values)):
                    raise ValueError('llama.cpp output text or measured token counts are invalid')
        return result

    def collect(self, candidate, items, *, service, artifacts, lease, request_id):
        self.validate_inputs(candidate, items, artifacts=artifacts)
        return self.validate_result(service.collect(lease, request_id), candidate, items, artifacts=artifacts)


def create(configuration: Mapping[str, object]) -> LlamaCppBatchAdapter:
    from multivac_rsi.inference_runtime import inference_lease_from_config

    allowed = {'adapter', 'lease', 'version', 'engine_args', 'sampling', 'dependencies',
               'python', 'env', 'chat', 'required_input_types'}
    if set(configuration) - allowed:
        raise ValueError('unknown llama.cpp inference configuration fields')
    lease = inference_lease_from_config(configuration)
    kwargs = {key: configuration[key]
              for key in ('engine_args', 'sampling', 'dependencies', 'python', 'env', 'chat')
              if key in configuration}
    return LlamaCppBatchAdapter(lease, configuration['version'], **kwargs)


def catalog_entry():
    from multivac_rsi.library_catalog import LibraryEntry

    return LibraryEntry(
        "infer",
        "llama_cpp",
        "ggml-org/llama.cpp",
        "lightweight GGUF and quantized inference",
        status="adapter_unverified",
        entrypoint="registered:multivac_rsi.inferencers:llama_cpp",
        notes="llama-cpp-python offline batch inference adapter registered under "
              "multivac_rsi.inferencers:llama_cpp; accepts a single .gguf file or "
              "directory containing one .gguf file, verifies input/dependency hashes "
              "before and after generation, and runs on CPU leases when gpu=0.",
    )


from multivac_rsi.inference_runtime import InferenceRegistration  # noqa: E402

registration = InferenceRegistration(factory=create, catalog_entry_fn=catalog_entry)
