"""NVIDIA Megatron-LM / megatron-core distributed training adapter.

``megatron-core`` ships as a Python library with no built-in CLI, so this
adapter binds a validated JSON recipe and executes an inline ``megatron.core``
training program (spawning ``torch.distributed.run`` when ``world_size > 1``
and running in-process rendezvous when ``world_size == 1``).

Before any GPU is leased, ``prepare()`` validates the distributed parallelism
topology (``tensor_model_parallel_size``, ``pipeline_model_parallel_size``,
``context_parallel_size``, ``sequence_parallel``, and divisibility against
allocated GPUs and model dimensions), the model directory (either an existing
Megatron checkpoint with ``latest_checkpointed_iteration.txt`` or an HF-style
``config.json``), and the JSONL dataset.

The worker initializes ``megatron.core.parallel_state``, constructs a
``GPTModel`` from either the transformer-engine-free local layer spec
(``get_gpt_layer_local_spec``) or the Transformer Engine spec, optionally loads
a parent Megatron checkpoint, trains on the bound dataset, and writes a
loadable Megatron checkpoint directory (``latest_checkpointed_iteration.txt``,
``iter_<step:07d>/mp_rank_<tp:02d>/model_optim_rng.pt``, ``config.json``, and
``trainer_state.json``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import tempfile
from typing import Mapping

from multivac_rsi.candidate import ArtifactRef
from multivac_rsi.compute.lease import LeaseSpec, Role
from multivac_rsi.config_snapshot import freeze_json, thaw_json
from multivac_rsi.training import TrainingCapabilities, TrainingInputError, TrainingPlan

_MANAGED = ('load', 'save', 'data_path', 'output_dir', 'model_dir')
_DATASET_PATH = '/job/training/inputs/dataset.jsonl'
_ALGORITHMS = frozenset({'pretrain', 'sft'})
_LAYER_SPECS = ('local', 'transformer_engine')
_DTYPES = ('float32', 'bfloat16', 'float16')
_COMPAT_INPUT = 'triton_compat'
_TRITON_COMPAT_REF = 'multivac_rsi/runtime_compat/triton_cache.py'

_OFFLINE = {
    'HF_HUB_OFFLINE': '1',
    'TRANSFORMERS_OFFLINE': '1',
    'HF_HUB_DISABLE_TELEMETRY': '1',
}

_WORKER = r'''import inspect, json, os, pathlib, shutil, socket, sys, time
import torch
import torch.distributed as dist

recipe_path = pathlib.Path(sys.argv[1])
output_dir = pathlib.Path(sys.argv[2])
output_dir.mkdir(parents=True, exist_ok=True)
recipe = json.loads(recipe_path.read_text(encoding="utf-8"))

model_dir = pathlib.Path(recipe["model_dir"])
data_path = pathlib.Path(recipe["data_path"])
algorithm = recipe.get("algorithm", "pretrain")
tp = int(recipe.get("tensor_model_parallel_size", 1))
pp = int(recipe.get("pipeline_model_parallel_size", 1))
cp = int(recipe.get("context_parallel_size", 1))
sp = bool(recipe.get("sequence_parallel", False))
layer_spec_kind = recipe.get("layer_spec", "local")
dtype_name = recipe.get("dtype", "float32")
max_steps = int(recipe.get("max_steps", 1))
micro_batch_size = int(recipe.get("micro_batch_size", 1))
seq_length = int(recipe.get("seq_length", 128))
learning_rate = float(recipe.get("learning_rate", 1e-3))
seed = int(recipe.get("seed", 42))

def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]

use_cuda = torch.cuda.is_available() and os.environ.get("MEGATRON_FORCE_CPU") != "1"
backend = "nccl" if use_cuda else "gloo"

if "RANK" not in os.environ:
    os.environ["RANK"] = "0"
    os.environ["LOCAL_RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(_free_port())

rank = int(os.environ["RANK"])
local_rank = int(os.environ.get("LOCAL_RANK", "0"))
world_size = int(os.environ["WORLD_SIZE"])

if use_cuda:
    torch.cuda.set_device(local_rank)
device = torch.device(f"cuda:{local_rank}" if use_cuda else "cpu")

if not dist.is_initialized():
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)

from megatron.core import parallel_state
from megatron.core.models.gpt import GPTModel
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.transformer.transformer_config import TransformerConfig

mp_kwargs = {
    "tensor_model_parallel_size": tp,
    "pipeline_model_parallel_size": pp,
}
sig_mp = inspect.signature(parallel_state.initialize_model_parallel)
if "context_parallel_size" in sig_mp.parameters:
    mp_kwargs["context_parallel_size"] = cp
parallel_state.initialize_model_parallel(**mp_kwargs)

torch.manual_seed(seed + rank)
if use_cuda:
    torch.cuda.manual_seed_all(seed + rank)
    try:
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
        model_parallel_cuda_manual_seed(seed)
    except Exception:
        pass

model_cfg = {}
if (model_dir / "config.json").is_file():
    model_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))

num_layers = int(recipe.get("num_layers", model_cfg.get("num_hidden_layers", model_cfg.get("n_layer", 2))))
hidden_size = int(recipe.get("hidden_size", model_cfg.get("hidden_size", model_cfg.get("n_embd", 128))))
num_heads = int(recipe.get("num_attention_heads", model_cfg.get("num_attention_heads", model_cfg.get("n_head", 2))))
vocab_size = int(recipe.get("vocab_size", model_cfg.get("vocab_size", 1024)))
# Pad vocab_size to a multiple of tp * 8 when needed for tensor parallel embedding.
vocab_align = max(tp, 1)
if vocab_size % vocab_align != 0:
    vocab_size = ((vocab_size + vocab_align - 1) // vocab_align) * vocab_align

dtype_map = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
torch_dtype = dtype_map[dtype_name]

tf_kwargs = {
    "num_layers": num_layers,
    "hidden_size": hidden_size,
    "num_attention_heads": num_heads,
    "use_cpu_initialization": not use_cuda,
    "tensor_model_parallel_size": tp,
    "pipeline_model_parallel_size": pp,
    "sequence_parallel": sp,
    "bf16": dtype_name == "bfloat16",
    "fp16": dtype_name == "float16",
    "pipeline_dtype": torch_dtype,
    "params_dtype": torch_dtype,
}
sig_tf = inspect.signature(TransformerConfig.__init__)
if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_tf.parameters.values()):
    tf_kwargs = {k: v for k, v in tf_kwargs.items() if k in sig_tf.parameters}
tf_config = TransformerConfig(**tf_kwargs)

if layer_spec_kind == "transformer_engine":
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
    layer_spec = get_gpt_layer_with_transformer_engine_spec()
else:
    layer_spec = get_gpt_layer_local_spec()

gpt_kwargs = {
    "config": tf_config,
    "transformer_layer_spec": layer_spec,
    "vocab_size": vocab_size,
    "max_sequence_length": seq_length,
    "pre_process": parallel_state.is_pipeline_first_stage(),
    "post_process": parallel_state.is_pipeline_last_stage(),
}
sig_gpt = inspect.signature(GPTModel.__init__)
if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_gpt.parameters.values()):
    gpt_kwargs = {k: v for k, v in gpt_kwargs.items() if k in sig_gpt.parameters}
model = GPTModel(**gpt_kwargs).to(device=device, dtype=torch_dtype)

start_iter = 0
tracker = model_dir / "latest_checkpointed_iteration.txt"
if tracker.is_file():
    raw_iter = tracker.read_text(encoding="utf-8").strip()
    if raw_iter.isdigit():
        start_iter = int(raw_iter)
        tp_rank = parallel_state.get_tensor_model_parallel_rank()
        ckpt_file = model_dir / f"iter_{start_iter:07d}" / f"mp_rank_{tp_rank:02d}" / "model_optim_rng.pt"
        if ckpt_file.is_file():
            payload = torch.load(ckpt_file, map_location=device, weights_only=False)
            state = payload.get("model", payload) if isinstance(payload, dict) else payload
            model.load_state_dict(state, strict=False)

tokenizer = None
try:
    from transformers import AutoTokenizer
    if any((model_dir / name).is_file() for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json")):
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
except Exception:
    tokenizer = None

rows = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines() if line.strip()]

def _row_to_ids(row):
    if "input_ids" in row and isinstance(row["input_ids"], list):
        ids = [int(x) % vocab_size for x in row["input_ids"]]
    elif "tokens" in row and isinstance(row["tokens"], list):
        ids = [int(x) % vocab_size for x in row["tokens"]]
    else:
        if "text" in row and isinstance(row["text"], str):
            text = row["text"]
        elif "messages" in row or "conversations" in row:
            msgs = row.get("messages") or row.get("conversations")
            text = "\n".join(f"{m.get('role') or m.get('from') or 'user'}: {m.get('content') or m.get('value') or ''}" for m in msgs)
        elif "instruction" in row and "output" in row:
            inp = row.get("input") or ""
            text = f"{row['instruction']}\n{inp}\n{row['output']}" if inp else f"{row['instruction']}\n{row['output']}"
        else:
            text = json.dumps(row, ensure_ascii=False)
        if tokenizer is not None:
            ids = [int(x) % vocab_size for x in tokenizer.encode(text, add_special_tokens=True)]
        else:
            ids = [int(b) % vocab_size for b in text.encode("utf-8")]
    if len(ids) < 2:
        ids = (ids + [0, 1])[:2]
    if len(ids) < seq_length + 1:
        reps = (seq_length + 1 + len(ids) - 1) // len(ids)
        ids = (ids * reps)[:seq_length + 1]
    else:
        ids = ids[:seq_length + 1]
    return ids

encoded = [_row_to_ids(r) for r in rows]

model.train()
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate,
                              weight_decay=float(recipe.get("weight_decay", 0.0)))

causal_mask = torch.triu(torch.ones((1, 1, seq_length, seq_length), device=device, dtype=torch.bool), diagonal=1)
position_ids = torch.arange(seq_length, device=device, dtype=torch.long).unsqueeze(0).expand(micro_batch_size, -1)

t0 = time.monotonic()
log_history = []
total_tokens = 0
idx = 0
for step in range(1, max_steps + 1):
    batch = [encoded[(idx + i) % len(encoded)] for i in range(micro_batch_size)]
    idx = (idx + micro_batch_size) % len(encoded)
    batch_tensor = torch.tensor(batch, device=device, dtype=torch.long)
    input_ids = batch_tensor[:, :-1].contiguous()
    labels = batch_tensor[:, 1:].contiguous()
    optimizer.zero_grad(set_to_none=True)
    out = model(input_ids=input_ids, position_ids=position_ids, attention_mask=causal_mask, labels=labels)
    loss = out.float().mean() if out.ndim > 0 else out.float()
    loss.backward()
    if world_size > 1 and parallel_state.get_data_parallel_world_size() > 1:
        dp_group = parallel_state.get_data_parallel_group()
        dp_size = parallel_state.get_data_parallel_world_size()
        for param in model.parameters():
            if param.grad is not None:
                dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, group=dp_group)
                param.grad.div_(dp_size)
    torch.nn.utils.clip_grad_norm_(model.parameters(), float(recipe.get("max_grad_norm", 1.0)))
    optimizer.step()
    loss_val = float(loss.detach().item())
    total_tokens += micro_batch_size * seq_length
    log_history.append({"step": start_iter + step, "loss": round(loss_val, 6)})
    if rank == 0:
        print(f"megatron_lm step={start_iter + step}/{start_iter + max_steps} loss={loss_val:.6f}", flush=True)

train_runtime = max(time.monotonic() - t0, 1e-6)
final_iter = start_iter + max_steps

tp_rank = parallel_state.get_tensor_model_parallel_rank()
pp_rank = parallel_state.get_pipeline_model_parallel_rank()
dp_rank = parallel_state.get_data_parallel_rank()
if dp_rank == 0:
    rank_dir_name = f"mp_rank_{tp_rank:02d}" if pp == 1 else f"mp_rank_{tp_rank:02d}_{pp_rank:03d}"
    ckpt_dir = output_dir / f"iter_{final_iter:07d}" / rank_dir_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "iteration": final_iter,
        "model": {k: (v.detach().cpu() if hasattr(v, "detach") else v) for k, v in model.state_dict().items() if not k.endswith("_extra_state")},
        "parallel_state": {
            "tensor_model_parallel_size": tp,
            "pipeline_model_parallel_size": pp,
            "context_parallel_size": cp,
            "data_parallel_size": parallel_state.get_data_parallel_world_size(),
            "tensor_model_parallel_rank": tp_rank,
            "pipeline_model_parallel_rank": pp_rank,
        },
    }, ckpt_dir / "model_optim_rng.pt")

if world_size > 1:
    dist.barrier()

if rank == 0:
    (output_dir / "latest_checkpointed_iteration.txt").write_text(f"{final_iter}\n", encoding="utf-8")
    out_cfg = {
        "model_type": model_cfg.get("model_type", "gpt"),
        "num_hidden_layers": num_layers,
        "hidden_size": hidden_size,
        "num_attention_heads": num_heads,
        "vocab_size": vocab_size,
        "max_position_embeddings": seq_length,
        "megatron_layer_spec": layer_spec_kind,
    }
    (output_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt"):
        src = model_dir / fname
        if src.is_file():
            shutil.copy2(src, output_dir / fname)
    losses = [e["loss"] for e in log_history]
    state_payload = {
        "global_step": final_iter,
        "steps_run": max_steps,
        "log_history": log_history,
        "train_runtime": round(train_runtime, 4),
        "train_tokens": total_tokens,
        "train_tokens_per_second": round(total_tokens / train_runtime, 2),
        "train_loss": round(sum(losses) / len(losses), 6) if losses else None,
        "algorithm": algorithm,
        "parallel_state": {
            "tensor_model_parallel_size": tp,
            "pipeline_model_parallel_size": pp,
            "context_parallel_size": cp,
            "data_parallel_size": parallel_state.get_data_parallel_world_size(),
            "sequence_parallel": sp,
        },
    }
    (output_dir / "trainer_state.json").write_text(json.dumps(state_payload, indent=2) + "\n", encoding="utf-8")
    for base, dirs, files in os.walk(output_dir, followlinks=False):
        for name in dirs + files:
            candidate = pathlib.Path(base, name)
            if candidate.is_symlink():
                print("removed output link " + str(candidate.relative_to(output_dir)), flush=True)
                candidate.unlink()

parallel_state.destroy_model_parallel()
if dist.is_initialized():
    dist.destroy_process_group()
'''

_LAUNCHER = (
    'import json,os,pathlib,subprocess,sys\n'
    'recipe_path,output_dir=sys.argv[1],sys.argv[2]\n'
    'worker_src=' + repr(_WORKER) + '\n'
    'recipe=json.loads(pathlib.Path(recipe_path).read_text(encoding="utf-8"))\n'
    'nproc=int(recipe.get("_nproc_per_node",1))\n'
    'if nproc>1 and "RANK" not in os.environ:\n'
    '    worker=pathlib.Path.cwd() / "megatron_worker.py"\n'
    '    worker.parent.mkdir(parents=True,exist_ok=True)\n'
    '    worker.write_text(worker_src,encoding="utf-8")\n'
    '    cmd=[sys.executable,"-m","torch.distributed.run","--standalone","--nproc_per_node",str(nproc),str(worker),recipe_path,output_dir]\n'
    '    sys.exit(subprocess.run(cmd,check=False).returncode)\n'
    'ns={"__name__":"__main__"}\n'
    'sys.argv=["megatron_worker.py",recipe_path,output_dir]\n'
    'exec(compile(worker_src,"megatron_worker.py","exec"),ns)\n'
)


def _first_record(path: Path):
    with path.open(encoding='utf-8') as stream:
        line = next((line for line in stream if line.strip()), None)
    return None if line is None else json.loads(line)


def _check_local_dataset(path: Path) -> None:
    try:
        record = _first_record(path)
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise TrainingInputError('Megatron-LM dataset file must be JSON Lines, one JSON object per line') from None
    if not isinstance(record, Mapping):
        raise TrainingInputError('Megatron-LM dataset file must hold at least one JSON object record')
    if any(k in record for k in ('text', 'input_ids', 'tokens', 'messages', 'conversations')):
        return
    if 'instruction' in record and 'output' in record:
        return
    raise TrainingInputError(
        'Megatron-LM dataset records must contain text, input_ids, tokens, '
        'messages/conversations, or instruction+output'
    )


def _pos_int(recipe: Mapping[str, object], key: str, default: int) -> int:
    val = recipe.get(key, default)
    if type(val) is not int or val < 1:
        raise TrainingInputError(f'Megatron-LM recipe {key!r} must be a positive integer')
    return val


@dataclass(frozen=True)
class MegatronLmAdapter:
    lease: LeaseSpec
    version: str
    dependencies: Mapping[str, str] = field(default_factory=dict)
    python: str = 'python3'
    command: tuple[str, ...] | None = None
    env: Mapping[str, str] = field(default_factory=dict)
    triton_cache_manager: str = 'native'

    def __post_init__(self):
        if self.triton_cache_manager not in ('native', 'same_directory'):
            raise ValueError('triton_cache_manager must be native or same_directory')
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError('Megatron-LM (megatron-core) version must be pinned')
        if not isinstance(self.lease, LeaseSpec) or self.lease.role is not Role.TRAIN:
            raise ValueError('Megatron-LM requires a TRAIN resource request')
        pins = dict(self.dependencies)
        if 'megatron-core' in pins and pins['megatron-core'] != self.version:
            raise ValueError('megatron-core version declarations conflict')
        pins['megatron-core'] = self.version
        object.__setattr__(self, 'dependencies', freeze_json(pins))
        environment = dict(self.env)
        for name, value in _OFFLINE.items():
            if environment.get(name, value) != value:
                raise ValueError(f'Megatron-LM pins {name}={value} so offline units do not hit the Hub')
            environment[name] = value
        object.__setattr__(self, 'env', freeze_json(environment))
        object.__setattr__(
            self,
            'command',
            tuple(self.command) if self.command is not None else (self.python, '-c', _LAUNCHER, '{config:recipe}', '{output}'),
        )
        if '{config:recipe}' not in self.command:
            raise ValueError('Megatron-LM command must bind the prepared recipe')

    @property
    def plan_env(self):
        if self.triton_cache_manager == 'native':
            return self.env
        configured = str(thaw_json(self.env).get('PYTHONPATH') or '').strip()
        compat = '{input:' + _COMPAT_INPUT + '}'
        environment = {
            **thaw_json(self.env),
            'PYTHONPATH': compat if not configured else compat + ':' + configured,
            'TRITON_CACHE_MANAGER': 'triton_same_directory:SameDirectoryFileCacheManager',
        }
        return freeze_json(environment)

    @property
    def input_names(self) -> set[str]:
        names = {'model', 'data', 'recipe'}
        if self.triton_cache_manager != 'native':
            names.add(_COMPAT_INPUT)
        return names

    def capabilities(self) -> TrainingCapabilities:
        return TrainingCapabilities(
            'megatron_lm',
            _ALGORITHMS,
            candidate_kinds=frozenset({'weights', 'final_model'}),
            input_contract={
                'model': {
                    'type': 'directory',
                    'format': 'megatron-checkpoint-or-hf-config',
                    'required_files': ['latest_checkpointed_iteration.txt OR config.json'],
                },
                'data': {
                    'type': 'file',
                    'format': 'json-lines',
                    'records': 'text, input_ids, tokens, messages/conversations, or instruction+output',
                },
                'managed_recipe_fields': list(_MANAGED),
                'recipe': {
                    'algorithm': 'pretrain (default) or sft',
                    'tensor_model_parallel_size': 'positive int dividing world_size',
                    'pipeline_model_parallel_size': 'positive int dividing world_size',
                    'context_parallel_size': 'positive int dividing world_size',
                    'sequence_parallel': 'boolean; requires tensor_model_parallel_size > 1',
                    'layer_spec': 'local (default, TE-free) or transformer_engine',
                    'dtype': 'float32 (default), bfloat16, or float16',
                },
                'output': {'format': 'megatron-checkpoint'},
            },
        )

    def sequence_length_from_recipe(self, recipe: Mapping[str, object]):
        if not isinstance(recipe, Mapping):
            return None
        return recipe.get('seq_length')

    def prepare(self, *, model: ArtifactRef, data: ArtifactRef, recipe: Mapping[str, object], artifacts) -> TrainingPlan:
        if not isinstance(model, ArtifactRef) or not model.is_dir:
            raise ValueError('Megatron-LM requires a model directory artifact')
        if not isinstance(data, ArtifactRef):
            raise ValueError('Megatron-LM requires a dataset file artifact')
        if data.is_dir:
            raise TrainingInputError('Megatron-LM expects a single JSON Lines dataset file, not a directory')
        model_dir = Path(artifacts.resolve(model))
        has_tracker = (model_dir / 'latest_checkpointed_iteration.txt').is_file()
        has_config = (model_dir / 'config.json').is_file()
        if not has_tracker and not has_config:
            raise TrainingInputError(
                'Megatron-LM model directory must contain latest_checkpointed_iteration.txt or config.json'
            )
        data_file = Path(artifacts.resolve(data))
        if not isinstance(recipe, Mapping):
            raise ValueError('Megatron-LM recipe must be a mapping')
        prepared = thaw_json(freeze_json(recipe))
        if set(prepared) & set(_MANAGED):
            raise TrainingInputError('model, data, load, save and output paths are bound by the adapter')
        if '_nproc_per_node' in prepared:
            raise TrainingInputError('_nproc_per_node is managed by the adapter')
        algorithm = prepared.get('algorithm', 'pretrain')
        if not isinstance(algorithm, str) or algorithm not in _ALGORITHMS:
            raise TrainingInputError('Megatron-LM algorithm must be one of: ' + ', '.join(sorted(_ALGORITHMS)))
        tp = _pos_int(prepared, 'tensor_model_parallel_size', 1)
        pp = _pos_int(prepared, 'pipeline_model_parallel_size', 1)
        cp = _pos_int(prepared, 'context_parallel_size', 1)
        sp = prepared.get('sequence_parallel', False)
        if type(sp) is not bool:
            raise TrainingInputError('Megatron-LM sequence_parallel must be boolean')
        if sp and tp < 2:
            raise TrainingInputError('Megatron-LM sequence_parallel requires tensor_model_parallel_size > 1')
        world_size = max(1, int(self.lease.gpu))
        model_parallel_world = tp * pp * cp
        if model_parallel_world > world_size or world_size % model_parallel_world != 0:
            raise TrainingInputError(
                f'Megatron-LM parallelism TP({tp}) * PP({pp}) * CP({cp}) = {model_parallel_world} '
                f'must divide allocated world_size ({world_size})'
            )
        dp = world_size // model_parallel_world
        layer_spec = prepared.get('layer_spec', 'local')
        if layer_spec not in _LAYER_SPECS:
            raise TrainingInputError('Megatron-LM layer_spec must be ' + ' or '.join(_LAYER_SPECS))
        dtype = prepared.get('dtype', 'float32')
        if dtype not in _DTYPES:
            raise TrainingInputError('Megatron-LM dtype must be one of: ' + ', '.join(_DTYPES))
        _pos_int(prepared, 'max_steps', 1)
        _pos_int(prepared, 'micro_batch_size', 1)
        seq_len = _pos_int(prepared, 'seq_length', 128)
        if seq_len < 8:
            raise TrainingInputError('Megatron-LM seq_length must be >= 8')
        lr = prepared.get('learning_rate', 1e-3)
        if type(lr) not in (int, float) or float(lr) <= 0.0:
            raise TrainingInputError('Megatron-LM learning_rate must be a positive number')
        model_cfg = json.loads((model_dir / 'config.json').read_text(encoding='utf-8')) if has_config else {}
        num_layers = _pos_int(prepared, 'num_layers', int(model_cfg.get('num_hidden_layers', model_cfg.get('n_layer', 2))))
        hidden_size = _pos_int(prepared, 'hidden_size', int(model_cfg.get('hidden_size', model_cfg.get('n_embd', 128))))
        num_heads = _pos_int(prepared, 'num_attention_heads', int(model_cfg.get('num_attention_heads', model_cfg.get('n_head', 2))))
        if hidden_size % num_heads != 0:
            raise TrainingInputError(f'Megatron-LM hidden_size ({hidden_size}) must be divisible by num_attention_heads ({num_heads})')
        if num_heads % tp != 0:
            raise TrainingInputError(f'Megatron-LM num_attention_heads ({num_heads}) must be divisible by TP ({tp})')
        if num_layers % pp != 0:
            raise TrainingInputError(f'Megatron-LM num_layers ({num_layers}) must be divisible by PP ({pp})')
        _check_local_dataset(data_file)
        prepared.update({
            'algorithm': algorithm,
            'tensor_model_parallel_size': tp,
            'pipeline_model_parallel_size': pp,
            'context_parallel_size': cp,
            'sequence_parallel': sp,
            'layer_spec': layer_spec,
            'dtype': dtype,
            'model_dir': '{input:model}',
            'load': '{input:model}',
            'data_path': '{input:data}',
            'save': '{output}',
            'output_dir': '{output}',
            '_nproc_per_node': world_size,
        })
        ref = artifacts.add_bytes(json.dumps(prepared, sort_keys=True, ensure_ascii=False).encode('utf-8'), 'recipe.json')
        inputs: dict[str, ArtifactRef] = {'model': model, 'data': data, 'recipe': ref}
        if self.triton_cache_manager != 'native':
            with tempfile.TemporaryDirectory(prefix='megatron-triton-compat-') as folder:
                from multivac_rsi.plugin_trees import package_file
                compat = Path(folder)
                (compat / 'triton_same_directory.py').write_bytes(package_file(_TRITON_COMPAT_REF).read_bytes())
                inputs[_COMPAT_INPUT] = artifacts.add_path(compat, _COMPAT_INPUT)
        metadata: dict[str, object] = {
            'recipe_sha256': ref.sha256,
            'output_format': 'megatron-checkpoint',
            'layer_spec': layer_spec,
            'parallel_topology': {
                'world_size': world_size,
                'tensor_model_parallel_size': tp,
                'pipeline_model_parallel_size': pp,
                'context_parallel_size': cp,
                'data_parallel_size': dp,
                'sequence_parallel': sp,
            },
        }
        return TrainingPlan(
            'megatron_lm',
            algorithm,
            inputs,
            self.command,
            self.lease,
            json_inputs=('recipe',),
            python=self.python,
            env=self.plan_env,
            dependencies=self.dependencies,
            input_paths={'data': _DATASET_PATH},
            metadata=metadata,
        )

    def validate_plan(self, plan: TrainingPlan, *, artifacts) -> None:
        if (not isinstance(plan, TrainingPlan) or plan.adapter != self.capabilities().name
                or plan.algorithm not in self.capabilities().algorithms):
            raise ValueError('training plan differs from the selected Megatron-LM adapter')
        if (plan.lease != self.lease or plan.command != self.command
                or dict(plan.dependencies) != dict(self.dependencies)
                or plan.python != self.python or dict(plan.env) != dict(self.plan_env)
                or plan.json_inputs != ('recipe',) or plan.output_subdir
                or dict(plan.input_paths) != {'data': _DATASET_PATH}
                or plan.output_path != '/job/training/output' or plan.output_type != 'directory'):
            raise ValueError('training execution differs from the selected Megatron-LM environment')
        if not self.input_names <= set(plan.inputs) or not plan.inputs['model'].is_dir or plan.inputs['data'].is_dir:
            raise ValueError('training plan lacks its bound model directory, dataset file, or recipe')
        body = json.loads(artifacts.read_text(plan.inputs['recipe']))
        if not isinstance(body, dict):
            raise ValueError('training recipe must be an object')
        expected = {
            'model_dir': '{input:model}',
            'load': '{input:model}',
            'data_path': '{input:data}',
            'save': '{output}',
            'output_dir': '{output}',
        }
        if any(body.get(k) != v for k, v in expected.items()):
            raise ValueError('training recipe managed paths were rebound')
        if body.get('algorithm') != plan.algorithm or plan.metadata.get('output_format') != 'megatron-checkpoint':
            raise ValueError('training recipe differs from declared algorithm or output format')
        world_size = max(1, int(self.lease.gpu))
        if body.get('_nproc_per_node') != world_size:
            raise ValueError('training recipe _nproc_per_node disagrees with lease GPU count')

    def validate_result(self, result, *, artifacts, plan: TrainingPlan | None = None):
        if result.ok:
            root = Path(artifacts.resolve(result.candidate.artifacts[0]))
            tracker = root / 'latest_checkpointed_iteration.txt'
            if not tracker.is_file():
                raise ValueError('Megatron-LM output lacks latest_checkpointed_iteration.txt')
            raw = tracker.read_text(encoding='utf-8').strip()
            if not raw.isdigit() or int(raw) < 1:
                raise ValueError('Megatron-LM latest_checkpointed_iteration.txt must contain a positive integer')
            step = int(raw)
            iter_dir = root / f'iter_{step:07d}'
            if not iter_dir.is_dir():
                raise ValueError(f'Megatron-LM output lacks checkpoint directory iter_{step:07d}')
            weights = [p for p in iter_dir.glob('mp_rank_*/model_optim_rng.pt') if p.is_file() and p.stat().st_size > 0]
            if not weights:
                raise ValueError(f'Megatron-LM checkpoint iter_{step:07d} contains no non-empty model_optim_rng.pt')
            state_file = root / 'trainer_state.json'
            if state_file.is_file():
                state = json.loads(state_file.read_text(encoding='utf-8'))
                if int(state.get('global_step', 0)) < 1:
                    raise ValueError('Megatron-LM trainer_state.json reports global_step < 1')
        return result

    def validate_authorized_recipe(self, plan: TrainingPlan, expected: Mapping[str, object], *, artifacts) -> None:
        recipe = json.loads(artifacts.read_text(plan.inputs['recipe']))
        ignored = set(_MANAGED) | {'_nproc_per_node'}
        norm_recipe = {k: v for k, v in recipe.items() if k not in ignored}
        norm_expected = dict(expected)
        for key, default in (
            ('algorithm', 'pretrain'),
            ('tensor_model_parallel_size', 1),
            ('pipeline_model_parallel_size', 1),
            ('context_parallel_size', 1),
            ('sequence_parallel', False),
            ('layer_spec', 'local'),
            ('dtype', 'float32'),
        ):
            norm_expected.setdefault(key, default)
        if norm_recipe != norm_expected:
            raise ValueError('running Megatron-LM training recipe differs from authorized changes')

    def train(self, plan: TrainingPlan, *, service, artifacts, parent=None):
        self.validate_plan(plan, artifacts=artifacts)
        return self.validate_result(service.run_plan(plan, parent=parent), artifacts=artifacts, plan=plan)

    def collect(self, plan: TrainingPlan, *, service, artifacts, lease, request_id, parent=None):
        self.validate_plan(plan, artifacts=artifacts)
        return self.validate_result(
            service.collect_plan(plan, lease, request_id, parent=parent),
            artifacts=artifacts,
            plan=plan,
        )


def create(configuration: Mapping[str, object]) -> MegatronLmAdapter:
    allowed = {
        'adapter', 'lease', 'version', 'dependencies', 'python', 'command', 'env',
        'required_algorithms', 'triton_cache_manager',
    }
    if set(configuration) - allowed:
        raise ValueError('unknown Megatron-LM configuration fields')
    lease = configuration.get('lease')
    if not isinstance(lease, Mapping) or 'role' in lease:
        raise ValueError('training lease contains resource fields; role is fixed')
    kwargs = {
        name: configuration[name]
        for name in ('dependencies', 'python', 'command', 'env', 'triton_cache_manager')
        if name in configuration
    }
    return MegatronLmAdapter(LeaseSpec(role=Role.TRAIN, **lease), configuration['version'], **kwargs)


def catalog_entry():
    from multivac_rsi.library_catalog import LibraryEntry

    return LibraryEntry(
        'train',
        'megatron_lm',
        'NVIDIA/Megatron-LM',
        'large-scale pretraining with model and pipeline parallelism',
        status='adapter_unverified',
        entrypoint='registered:multivac_rsi.trainers:megatron_lm',
        notes='megatron-core distributed GPTModel adapter with validated TP/PP/CP/SP topology and checkpoint verification.',
    )


from multivac_rsi.training_runtime import TrainerRegistration  # noqa: E402

registration = TrainerRegistration(factory=create, catalog_entry_fn=catalog_entry)
