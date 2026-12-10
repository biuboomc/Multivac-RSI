"""Lightning-AI LitGPT training adapter (finetune_lora, finetune_full, pretrain).

Supports both LitGPT's native CLI (``python -m litgpt finetune_lora`` /
``finetune_full`` / ``pretrain``) and direct ``lightning.Fabric`` +
``litgpt.model.GPT`` / ``litgpt.lora.GPT`` execution (selected via
``execution_mode``: ``cli`` or ``fabric``).

Before leasing a GPU, ``prepare()`` validates:
- the model checkpoint directory (native LitGPT ``model_config.yaml`` +
  ``lit_model.pth`` or HuggingFace ``config.json`` + weights for offline
  conversion inside the worker without mutating the verified input);
- the JSON/JSONL dataset file;
- batch size divisibility (``global_batch_size % micro_batch_size == 0``),
  sequence length, precision, and LoRA hyperparameters.

Output validation verifies ``final/`` (or latest ``step-*``) contains
``model_config.yaml`` plus ``lit_model.pth.lora`` for LoRA runs or
``lit_model.pth`` for full fine-tuning / pretraining, and strips any output
symlinks before confined artifact collection.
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

_MANAGED = ('checkpoint_dir', 'out_dir', 'data_path', 'output_dir')
_DATASET_PATH = '/job/training/inputs/dataset.jsonl'
_ALGORITHMS = frozenset({'finetune_lora', 'finetune_full', 'pretrain', 'sft'})
_MODES = ('finetune_lora', 'finetune_full', 'pretrain')
_EXECUTION_MODES = ('cli', 'fabric')
_PRECISIONS = ('bf16-true', 'bf16-mixed', '16-mixed', '16-true', '32-true')
_OUTPUT_FORMATS = {
    'finetune_lora': 'litgpt-lora',
    'finetune_full': 'litgpt-full-model',
    'pretrain': 'litgpt-full-model',
}
_COMPAT_INPUT = 'triton_compat'
_TRITON_COMPAT_REF = 'multivac_rsi/runtime_compat/triton_cache.py'

_OFFLINE = {
    'HF_HUB_OFFLINE': '1',
    'TRANSFORMERS_OFFLINE': '1',
    'HF_HUB_DISABLE_TELEMETRY': '1',
}

_RUN = r'''import inspect, json, os, pathlib, shutil, subprocess, sys, time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

recipe_path = pathlib.Path(sys.argv[1])
output_dir = pathlib.Path(sys.argv[2])
output_dir.mkdir(parents=True, exist_ok=True)
recipe = json.loads(recipe_path.read_text(encoding="utf-8"))

mode = recipe["mode"]
exec_mode = recipe["execution_mode"]
ckpt_src = pathlib.Path(recipe["checkpoint_dir"])
data_src = pathlib.Path(recipe["data_path"])
max_steps = int(recipe.get("max_steps", 1))
micro_bs = int(recipe.get("micro_batch_size", 1))
global_bs = int(recipe.get("global_batch_size", micro_bs))
max_seq_length = int(recipe.get("max_seq_length", 128))
lr = float(recipe.get("learning_rate", 3e-4))
precision = str(recipe.get("precision", "bf16-true"))
seed = int(recipe.get("seed", 42))
lora_r = int(recipe.get("lora_r", 8))
lora_alpha = int(recipe.get("lora_alpha", 16))
lora_dropout = float(recipe.get("lora_dropout", 0.05))

def _load_rows(path):
    raw = path.read_text(encoding="utf-8").strip()
    if raw.startswith("["):
        return json.loads(raw)
    return [json.loads(line) for line in raw.splitlines() if line.strip()]

rows = _load_rows(data_src)

def _to_alpaca(row):
    if "instruction" in row and "output" in row:
        return {"instruction": str(row["instruction"]),
                "input": str(row.get("input", "")),
                "output": str(row["output"])}
    if "messages" in row or "conversations" in row:
        msgs = row.get("messages") or row.get("conversations")
        prompt_parts = []
        answer = ""
        for m in msgs:
            role = (m.get("role") or m.get("from") or "user").lower()
            text = str(m.get("content") or m.get("value") or "")
            if role in ("assistant", "gpt", "model"):
                answer = text
            else:
                prompt_parts.append(text)
        return {"instruction": "\n".join(prompt_parts) or "Continue:", "input": "", "output": answer}
    if "prompt" in row and "completion" in row:
        return {"instruction": str(row["prompt"]), "input": "", "output": str(row["completion"])}
    if "text" in row:
        text = str(row["text"])
        mid = max(1, len(text) // 2)
        return {"instruction": text[:mid], "input": "", "output": text[mid:]}
    raise ValueError("Unsupported LitGPT dataset row format")

def _strip_symlinks(root):
    for base, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            candidate = pathlib.Path(base, name)
            if candidate.is_symlink():
                print("removed output link " + str(candidate.relative_to(root)), flush=True)
                candidate.unlink()

scratch = pathlib.Path.cwd() / "litgpt_work"
scratch.mkdir(parents=True, exist_ok=True)
work_ckpt = ckpt_src

if not (ckpt_src / "model_config.yaml").is_file() and (ckpt_src / "config.json").is_file() and exec_mode == "cli":
    converted = scratch / "converted_ckpt"
    if converted.exists():
        shutil.rmtree(converted)
    shutil.copytree(ckpt_src, converted)
    conv_cmd = [sys.executable, "-m", "litgpt", "convert_from_huggingface", str(converted)]
    if recipe.get("model_name"):
        conv_cmd += ["--model_name", str(recipe["model_name"])]
    rc = subprocess.run(conv_cmd, check=False).returncode
    if rc != 0:
        sys.exit(rc)
    work_ckpt = converted

t0 = time.monotonic()

if exec_mode == "cli":
    if mode in ("finetune_lora", "finetune_full"):
        alpaca_rows = [_to_alpaca(r) for r in rows]
        if len(alpaca_rows) < 2:
            alpaca_rows = alpaca_rows * 2
        json_file = scratch / "train_alpaca.json"
        json_file.write_text(json.dumps(alpaca_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        cmd = [
            sys.executable, "-m", "litgpt", mode, str(work_ckpt),
            "--data", "JSON",
            "--data.json_path", str(json_file),
            "--data.val_split_fraction", str(recipe.get("val_split_fraction", 0.1)),
            "--out_dir", str(output_dir),
            "--precision", precision,
            "--devices", str(int(recipe.get("devices", 1))),
            "--seed", str(seed),
            "--train.max_steps", str(max_steps),
            "--train.micro_batch_size", str(micro_bs),
            "--train.global_batch_size", str(global_bs),
            "--train.max_seq_length", str(max_seq_length),
            "--train.lr_warmup_steps", str(int(recipe.get("lr_warmup_steps", 0))),
            "--eval.max_iters", str(int(recipe.get("eval_max_iters", 1))),
            "--eval.initial_validation", "false",
            "--eval.final_validation", str(bool(recipe.get("final_validation", False))).lower(),
            "--optimizer", "AdamW",
            "--optimizer.lr", str(lr),
        ]
        if mode == "finetune_lora":
            cmd += [
                "--lora_r", str(lora_r),
                "--lora_alpha", str(lora_alpha),
                "--lora_dropout", str(lora_dropout),
                "--lora_query", str(bool(recipe.get("lora_query", True))).lower(),
                "--lora_key", str(bool(recipe.get("lora_key", False))).lower(),
                "--lora_value", str(bool(recipe.get("lora_value", True))).lower(),
                "--lora_projection", str(bool(recipe.get("lora_projection", False))).lower(),
                "--lora_mlp", str(bool(recipe.get("lora_mlp", False))).lower(),
                "--lora_head", str(bool(recipe.get("lora_head", False))).lower(),
            ]
        extra = recipe.get("extra_args")
        if isinstance(extra, list):
            cmd.extend(str(a) for a in extra)
    else:
        text_dir = scratch / "text_files"
        text_dir.mkdir(parents=True, exist_ok=True)
        lines = []
        for r in rows:
            if "text" in r:
                lines.append(str(r["text"]))
            else:
                a = _to_alpaca(r)
                lines.append(f"{a['instruction']} {a['input']} {a['output']}".strip())
        (text_dir / "train.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        cmd = [
            sys.executable, "-m", "litgpt", "pretrain",
            str(recipe.get("model_name", "pythia-14m")),
            "--out_dir", str(output_dir),
            "--precision", precision,
            "--devices", str(int(recipe.get("devices", 1))),
            "--seed", str(seed),
            "--train.max_tokens", str(int(recipe.get("max_tokens", max_steps * global_bs * max_seq_length))),
            "--train.micro_batch_size", str(micro_bs),
            "--train.global_batch_size", str(global_bs),
            "--train.max_seq_length", str(max_seq_length),
            "--data", "TextFiles",
            "--data.train_data_path", str(text_dir),
            "--tokenizer_dir", str(work_ckpt),
        ]
        extra = recipe.get("extra_args")
        if isinstance(extra, list):
            cmd.extend(str(a) for a in extra)
    rc = subprocess.run(cmd, check=False).returncode
    if rc != 0:
        sys.exit(rc)
    train_runtime = round(time.monotonic() - t0, 4)
    state_payload = {
        "global_step": max_steps,
        "train_runtime": train_runtime,
        "mode": mode,
        "execution_mode": exec_mode,
    }
    (output_dir / "trainer_state.json").write_text(json.dumps(state_payload, indent=2) + "\n", encoding="utf-8")
    _strip_symlinks(output_dir)
    sys.exit(0)

# Direct lightning.Fabric + litgpt.model.GPT / litgpt.lora.GPT execution path.
import torch
import lightning as L
import yaml
from litgpt.config import Config as LitConfig

use_cuda = torch.cuda.is_available() and os.environ.get("LITGPT_FORCE_CPU") != "1"
accelerator = "cuda" if use_cuda else "cpu"
effective_precision = precision if use_cuda else ("32-true" if "16" in precision else precision)
fabric = L.Fabric(accelerator=accelerator, devices=int(recipe.get("devices", 1)), precision=effective_precision)
fabric.seed_everything(seed)

if (work_ckpt / "model_config.yaml").is_file():
    raw_cfg = yaml.safe_load((work_ckpt / "model_config.yaml").read_text(encoding="utf-8")) or {}
    if mode == "finetune_lora":
        from litgpt.lora import Config as LoraConfig, GPT as LoraGPT, lora_filter, mark_only_lora_as_trainable
        raw_cfg.update({
            "lora_r": lora_r, "lora_alpha": lora_alpha, "lora_dropout": lora_dropout,
            "lora_query": bool(recipe.get("lora_query", True)),
            "lora_key": bool(recipe.get("lora_key", False)),
            "lora_value": bool(recipe.get("lora_value", True)),
            "lora_projection": bool(recipe.get("lora_projection", False)),
            "lora_mlp": bool(recipe.get("lora_mlp", False)),
            "lora_head": bool(recipe.get("lora_head", False)),
        })
        valid_fields = set(inspect.signature(LoraConfig.__init__).parameters)
        cfg = LoraConfig(**{k: v for k, v in raw_cfg.items() if k in valid_fields})
        model = LoraGPT(cfg)
    else:
        from litgpt.model import GPT
        valid_fields = set(inspect.signature(LitConfig.__init__).parameters)
        cfg = LitConfig(**{k: v for k, v in raw_cfg.items() if k in valid_fields})
        model = GPT(cfg)
    if (work_ckpt / "lit_model.pth").is_file():
        sd = torch.load(work_ckpt / "lit_model.pth", map_location="cpu", weights_only=False)
        model.load_state_dict(sd, strict=(mode != "finetune_lora"))
else:
    hf_cfg = json.loads((work_ckpt / "config.json").read_text(encoding="utf-8")) if (work_ckpt / "config.json").is_file() else {}
    model_name = recipe.get("model_name")
    base_kwargs = {}
    if model_name:
        base_cfg = LitConfig.from_name(str(model_name))
        base_kwargs = {k: getattr(base_cfg, k) for k in inspect.signature(LitConfig.__init__).parameters if hasattr(base_cfg, k)}
    else:
        vocab_size = int(recipe.get("vocab_size", hf_cfg.get("vocab_size", 512)))
        n_embd = int(recipe.get("n_embd", hf_cfg.get("hidden_size", hf_cfg.get("n_embd", 128))))
        n_head = int(recipe.get("n_head", hf_cfg.get("num_attention_heads", hf_cfg.get("n_head", 2))))
        n_layer = int(recipe.get("n_layer", hf_cfg.get("num_hidden_layers", hf_cfg.get("n_layer", 2))))
        base_kwargs = {
            "name": "custom-litgpt",
            "vocab_size": vocab_size,
            "padded_vocab_size": ((vocab_size + 63) // 64) * 64,
            "n_layer": n_layer,
            "n_head": n_head,
            "n_embd": n_embd,
            "block_size": max(max_seq_length, 64),
        }
    if mode == "finetune_lora":
        from litgpt.lora import Config as LoraConfig, GPT as LoraGPT, lora_filter, mark_only_lora_as_trainable
        base_kwargs.update({
            "lora_r": lora_r, "lora_alpha": lora_alpha, "lora_dropout": lora_dropout,
            "lora_query": bool(recipe.get("lora_query", True)),
            "lora_key": bool(recipe.get("lora_key", False)),
            "lora_value": bool(recipe.get("lora_value", True)),
            "lora_projection": bool(recipe.get("lora_projection", False)),
            "lora_mlp": bool(recipe.get("lora_mlp", False)),
            "lora_head": bool(recipe.get("lora_head", False)),
        })
        valid_fields = set(inspect.signature(LoraConfig.__init__).parameters)
        cfg = LoraConfig(**{k: v for k, v in base_kwargs.items() if k in valid_fields})
        model = LoraGPT(cfg)
    else:
        from litgpt.model import GPT
        valid_fields = set(inspect.signature(LitConfig.__init__).parameters)
        cfg = LitConfig(**{k: v for k, v in base_kwargs.items() if k in valid_fields})
        model = GPT(cfg)

if mode == "finetune_lora":
    mark_only_lora_as_trainable(model)

if hasattr(model, "max_seq_length"):
    model.max_seq_length = min(max_seq_length, int(getattr(cfg, "block_size", max_seq_length)))
seq_len = min(max_seq_length, int(getattr(cfg, "block_size", max_seq_length)))
vocab_sz = int(getattr(cfg, "padded_vocab_size", getattr(cfg, "vocab_size", 512)))

tokenizer = None
try:
    from litgpt.tokenizer import Tokenizer as LitTokenizer
    if (work_ckpt / "tokenizer.json").is_file() or (work_ckpt / "tokenizer.model").is_file():
        tokenizer = LitTokenizer(work_ckpt)
except Exception:
    tokenizer = None

def _encode_row(row):
    if "input_ids" in row and isinstance(row["input_ids"], list):
        ids = [int(x) % vocab_sz for x in row["input_ids"]]
    else:
        a = _to_alpaca(row)
        text = f"{a['instruction']}\n{a['input']}\n{a['output']}" if a["input"] else f"{a['instruction']}\n{a['output']}"
        if tokenizer is not None:
            ids = [int(x) % vocab_sz for x in tokenizer.encode(text).tolist()]
        else:
            ids = [int(b) % vocab_sz for b in text.encode("utf-8")]
    if len(ids) < 2:
        ids = (ids + [0, 1])[:2]
    if len(ids) < seq_len + 1:
        reps = (seq_len + 1 + len(ids) - 1) // len(ids)
        ids = (ids * reps)[:seq_len + 1]
    else:
        ids = ids[:seq_len + 1]
    return ids

encoded = [_encode_row(r) for r in rows]
trainable = [p for p in model.parameters() if p.requires_grad]
if not trainable:
    raise RuntimeError("LitGPT model has no trainable parameters")
optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=float(recipe.get("weight_decay", 0.0)))
model, optimizer = fabric.setup(model, optimizer)
model.train()

grad_accum = max(1, global_bs // micro_bs)
log_history = []
total_tokens = 0
idx = 0
for step in range(1, max_steps + 1):
    optimizer.zero_grad(set_to_none=True)
    step_loss = 0.0
    for _ in range(grad_accum):
        batch = [encoded[(idx + i) % len(encoded)] for i in range(micro_bs)]
        idx = (idx + micro_bs) % len(encoded)
        t = torch.tensor(batch, device=fabric.device, dtype=torch.long)
        x, y = t[:, :-1].contiguous(), t[:, 1:].contiguous()
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)) / grad_accum
        fabric.backward(loss)
        step_loss += float(loss.detach().item())
        total_tokens += micro_bs * seq_len
    fabric.clip_gradients(model, optimizer, max_norm=float(recipe.get("max_grad_norm", 1.0)))
    optimizer.step()
    log_history.append({"step": step, "loss": round(step_loss, 6)})
    print(f"litgpt step={step}/{max_steps} loss={step_loss:.6f}", flush=True)

train_runtime = max(time.monotonic() - t0, 1e-6)
final_dir = output_dir / "final"
final_dir.mkdir(parents=True, exist_ok=True)

raw_model = getattr(model, "_forward_module", model)
if mode == "finetune_lora":
    lora_state = {k: v.detach().cpu() for k, v in raw_model.state_dict().items() if lora_filter(k, v)}
    torch.save({"model": lora_state}, final_dir / "lit_model.pth.lora")
else:
    full_state = {k: v.detach().cpu() for k, v in raw_model.state_dict().items()}
    torch.save(full_state, final_dir / "lit_model.pth")

cfg_dict = {}
for field_name in inspect.signature(LitConfig.__init__).parameters:
    if hasattr(cfg, field_name):
        val = getattr(cfg, field_name)
        if isinstance(val, (str, int, float, bool, list, dict, type(None))):
            cfg_dict[field_name] = val
(final_dir / "model_config.yaml").write_text(yaml.safe_dump(cfg_dict, sort_keys=True), encoding="utf-8")

for fname in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json", "generation_config.json"):
    src = work_ckpt / fname
    if src.is_file():
        shutil.copy2(src, final_dir / fname)

losses = [e["loss"] for e in log_history]
state_payload = {
    "global_step": max_steps,
    "log_history": log_history,
    "train_runtime": round(train_runtime, 4),
    "train_tokens": total_tokens,
    "train_tokens_per_second": round(total_tokens / train_runtime, 2),
    "train_loss": round(sum(losses) / len(losses), 6) if losses else None,
    "mode": mode,
    "execution_mode": exec_mode,
}
(output_dir / "trainer_state.json").write_text(json.dumps(state_payload, indent=2) + "\n", encoding="utf-8")
_strip_symlinks(output_dir)
'''


def _first_record(path: Path):
    text = path.read_text(encoding='utf-8').strip()
    if not text:
        return None
    if text.startswith('['):
        rows = json.loads(text)
        return rows[0] if isinstance(rows, list) and rows else None
    line = next((line for line in text.splitlines() if line.strip()), None)
    return None if line is None else json.loads(line)


def _check_local_dataset(path: Path) -> None:
    try:
        record = _first_record(path)
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise TrainingInputError('LitGPT dataset file must be JSON or JSON Lines') from None
    if not isinstance(record, Mapping):
        raise TrainingInputError('LitGPT dataset file must hold at least one JSON object record')
    if 'instruction' in record and 'output' in record:
        return
    if any(k in record for k in ('messages', 'conversations', 'text', 'input_ids')):
        return
    if 'prompt' in record and 'completion' in record:
        return
    raise TrainingInputError(
        'LitGPT dataset records must contain instruction+output, messages/conversations, '
        'prompt+completion, text, or input_ids'
    )


def _resolve_mode(algorithm: str, recipe: Mapping[str, object]) -> str:
    if algorithm == 'sft':
        tuning = recipe.get('finetuning_type', 'lora')
        if tuning == 'lora':
            return 'finetune_lora'
        if tuning == 'full':
            return 'finetune_full'
        raise TrainingInputError('LitGPT finetuning_type for algorithm sft must be lora or full')
    if 'finetuning_type' in recipe:
        expected = 'lora' if algorithm == 'finetune_lora' else 'full'
        if recipe['finetuning_type'] != expected:
            raise TrainingInputError(f'LitGPT algorithm {algorithm!r} conflicts with finetuning_type={recipe["finetuning_type"]!r}')
    return algorithm


def _pos_int(recipe: Mapping[str, object], key: str, default: int) -> int:
    val = recipe.get(key, default)
    if type(val) is not int or val < 1:
        raise TrainingInputError(f'LitGPT recipe {key!r} must be a positive integer')
    return val


def _find_checkpoint_dir(root: Path) -> Path:
    final_dir = root / 'final'
    if final_dir.is_dir():
        return final_dir
    steps = sorted((p for p in root.glob('step-*') if p.is_dir()), key=lambda p: p.name)
    if steps:
        return steps[-1]
    return root


@dataclass(frozen=True)
class LitGptAdapter:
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
            raise ValueError('LitGPT version must be pinned')
        if not isinstance(self.lease, LeaseSpec) or self.lease.role is not Role.TRAIN:
            raise ValueError('LitGPT requires a TRAIN resource request')
        pins = dict(self.dependencies)
        if 'litgpt' in pins and pins['litgpt'] != self.version:
            raise ValueError('LitGPT version declarations conflict')
        pins['litgpt'] = self.version
        object.__setattr__(self, 'dependencies', freeze_json(pins))
        environment = dict(self.env)
        for name, value in _OFFLINE.items():
            if environment.get(name, value) != value:
                raise ValueError(f'LitGPT pins {name}={value} so offline units do not hit the Hub')
            environment[name] = value
        object.__setattr__(self, 'env', freeze_json(environment))
        object.__setattr__(
            self,
            'command',
            tuple(self.command) if self.command is not None else (self.python, '-c', _RUN, '{config:recipe}', '{output}'),
        )
        if '{config:recipe}' not in self.command:
            raise ValueError('LitGPT command must bind the prepared recipe')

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
            'litgpt',
            _ALGORITHMS,
            candidate_kinds=frozenset({'weights', 'final_model'}),
            input_contract={
                'model': {
                    'type': 'directory',
                    'format': 'litgpt-checkpoint-or-hf-model',
                    'required_files': ['model_config.yaml OR config.json'],
                },
                'data': {
                    'type': 'file',
                    'format': 'json-or-json-lines',
                    'records': 'instruction+output, messages/conversations, prompt+completion, text, or input_ids',
                },
                'managed_recipe_fields': list(_MANAGED),
                'recipe': {
                    'algorithm': 'finetune_lora, finetune_full, pretrain, or sft',
                    'execution_mode': 'cli (default for finetune_*) or fabric (default for pretrain)',
                    'precision': ', '.join(_PRECISIONS),
                },
                'output': {'mode': list(_MODES), 'format': dict(_OUTPUT_FORMATS)},
            },
        )

    def sequence_length_from_recipe(self, recipe: Mapping[str, object]):
        if not isinstance(recipe, Mapping):
            return None
        return recipe.get('max_seq_length')

    def prepare(self, *, model: ArtifactRef, data: ArtifactRef, recipe: Mapping[str, object], artifacts) -> TrainingPlan:
        if not isinstance(model, ArtifactRef) or not model.is_dir:
            raise ValueError('LitGPT requires a model directory artifact')
        if not isinstance(data, ArtifactRef):
            raise ValueError('LitGPT requires a dataset file artifact')
        if data.is_dir:
            raise TrainingInputError('LitGPT expects a single JSON/JSONL dataset file, not a directory')
        model_dir = Path(artifacts.resolve(model))
        has_lit_cfg = (model_dir / 'model_config.yaml').is_file()
        has_hf_cfg = (model_dir / 'config.json').is_file()
        if not has_lit_cfg and not has_hf_cfg:
            raise TrainingInputError('LitGPT model directory must contain model_config.yaml or config.json')
        data_file = Path(artifacts.resolve(data))
        if not isinstance(recipe, Mapping):
            raise ValueError('LitGPT recipe must be a mapping')
        prepared = thaw_json(freeze_json(recipe))
        if set(prepared) & set(_MANAGED):
            raise TrainingInputError('checkpoint_dir, data_path, out_dir and output_dir are bound by the adapter')
        algorithm = prepared.get('algorithm', 'finetune_lora')
        if not isinstance(algorithm, str) or algorithm not in _ALGORITHMS:
            raise TrainingInputError('LitGPT algorithm must be one of: ' + ', '.join(sorted(_ALGORITHMS)))
        mode = _resolve_mode(algorithm, prepared)
        if mode in ('finetune_lora', 'finetune_full'):
            has_weights = (
                (model_dir / 'lit_model.pth').is_file()
                or any(model_dir.glob('model*.safetensors'))
                or any(model_dir.glob('pytorch_model*.bin'))
            )
            if not has_weights:
                raise TrainingInputError(
                    f'LitGPT {mode} requires checkpoint weights (lit_model.pth or HF safetensors/bin) in model directory'
                )
        default_exec = 'fabric' if mode == 'pretrain' else 'cli'
        exec_mode = prepared.get('execution_mode', default_exec)
        if exec_mode not in _EXECUTION_MODES:
            raise TrainingInputError('LitGPT execution_mode must be ' + ' or '.join(_EXECUTION_MODES))
        precision = prepared.get('precision', 'bf16-true')
        if precision not in _PRECISIONS:
            raise TrainingInputError('LitGPT precision must be one of: ' + ', '.join(_PRECISIONS))
        _pos_int(prepared, 'max_steps', 1)
        micro_bs = _pos_int(prepared, 'micro_batch_size', 1)
        global_bs = _pos_int(prepared, 'global_batch_size', micro_bs)
        if global_bs < micro_bs or global_bs % micro_bs != 0:
            raise TrainingInputError(
                f'LitGPT global_batch_size ({global_bs}) must be a multiple of micro_batch_size ({micro_bs})'
            )
        seq_len = _pos_int(prepared, 'max_seq_length', 128)
        if seq_len < 8:
            raise TrainingInputError('LitGPT max_seq_length must be >= 8')
        if mode == 'finetune_lora':
            _pos_int(prepared, 'lora_r', 8)
            if 'lora_alpha' in prepared and (type(prepared['lora_alpha']) not in (int, float) or prepared['lora_alpha'] <= 0):
                raise TrainingInputError('LitGPT lora_alpha must be a positive number')
            if 'lora_dropout' in prepared and (type(prepared['lora_dropout']) not in (int, float)
                                               or not 0.0 <= float(prepared['lora_dropout']) < 1.0):
                raise TrainingInputError('LitGPT lora_dropout must be in [0.0, 1.0)')
        devices = _pos_int(prepared, 'devices', max(1, int(self.lease.gpu)))
        if self.lease.gpu > 0 and devices > self.lease.gpu:
            raise TrainingInputError(f'LitGPT devices ({devices}) exceeds lease GPU count ({self.lease.gpu})')
        _check_local_dataset(data_file)
        prepared.update({
            'algorithm': algorithm,
            'mode': mode,
            'execution_mode': exec_mode,
            'precision': precision,
            'devices': devices,
            'checkpoint_dir': '{input:model}',
            'data_path': '{input:data}',
            'out_dir': '{output}',
            'output_dir': '{output}',
        })
        ref = artifacts.add_bytes(json.dumps(prepared, sort_keys=True, ensure_ascii=False).encode('utf-8'), 'recipe.json')
        inputs: dict[str, ArtifactRef] = {'model': model, 'data': data, 'recipe': ref}
        if self.triton_cache_manager != 'native':
            with tempfile.TemporaryDirectory(prefix='litgpt-triton-compat-') as folder:
                from multivac_rsi.plugin_trees import package_file
                compat = Path(folder)
                (compat / 'triton_same_directory.py').write_bytes(package_file(_TRITON_COMPAT_REF).read_bytes())
                inputs[_COMPAT_INPUT] = artifacts.add_path(compat, _COMPAT_INPUT)
        metadata: dict[str, object] = {
            'recipe_sha256': ref.sha256,
            'mode': mode,
            'execution_mode': exec_mode,
            'output_format': _OUTPUT_FORMATS[mode],
        }
        return TrainingPlan(
            'litgpt',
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
            raise ValueError('training plan differs from the selected LitGPT adapter')
        if (plan.lease != self.lease or plan.command != self.command
                or dict(plan.dependencies) != dict(self.dependencies)
                or plan.python != self.python or dict(plan.env) != dict(self.plan_env)
                or plan.json_inputs != ('recipe',) or plan.output_subdir
                or dict(plan.input_paths) != {'data': _DATASET_PATH}
                or plan.output_path != '/job/training/output' or plan.output_type != 'directory'):
            raise ValueError('training execution differs from the selected LitGPT environment')
        if not self.input_names <= set(plan.inputs) or not plan.inputs['model'].is_dir or plan.inputs['data'].is_dir:
            raise ValueError('training plan lacks its bound model directory, dataset file, or recipe')
        body = json.loads(artifacts.read_text(plan.inputs['recipe']))
        if not isinstance(body, dict):
            raise ValueError('training recipe must be an object')
        expected = {
            'checkpoint_dir': '{input:model}',
            'data_path': '{input:data}',
            'out_dir': '{output}',
            'output_dir': '{output}',
        }
        if any(body.get(k) != v for k, v in expected.items()):
            raise ValueError('training recipe managed paths were rebound')
        mode = body.get('mode')
        if (body.get('algorithm') != plan.algorithm or mode not in _MODES
                or plan.metadata.get('output_format') != _OUTPUT_FORMATS[mode]):
            raise ValueError('training recipe differs from declared algorithm or output format')

    def validate_result(self, result, *, artifacts, plan: TrainingPlan | None = None):
        if result.ok:
            root = Path(artifacts.resolve(result.candidate.artifacts[0]))
            ckpt_dir = _find_checkpoint_dir(root)
            mode = str(dict(plan.metadata).get('mode', 'finetune_lora')) if plan is not None else (
                'finetune_lora' if (ckpt_dir / 'lit_model.pth.lora').is_file() else 'finetune_full'
            )
            if not (ckpt_dir / 'model_config.yaml').is_file():
                raise ValueError('LitGPT output lacks model_config.yaml in checkpoint directory')
            if mode == 'finetune_lora':
                lora_file = ckpt_dir / 'lit_model.pth.lora'
                if not lora_file.is_file() or lora_file.stat().st_size == 0:
                    raise ValueError('LitGPT LoRA output lacks non-empty lit_model.pth.lora')
            else:
                model_file = ckpt_dir / 'lit_model.pth'
                if not model_file.is_file() or model_file.stat().st_size == 0:
                    raise ValueError('LitGPT full/pretrain output lacks non-empty lit_model.pth')
        return result

    def validate_authorized_recipe(self, plan: TrainingPlan, expected: Mapping[str, object], *, artifacts) -> None:
        recipe = json.loads(artifacts.read_text(plan.inputs['recipe']))
        ignored = set(_MANAGED) | {'mode'}
        norm_recipe = {k: v for k, v in recipe.items() if k not in ignored}
        norm_expected = dict(expected)
        algo = norm_expected.setdefault('algorithm', 'finetune_lora')
        mode = _resolve_mode(algo, norm_expected)
        norm_expected.setdefault('execution_mode', 'fabric' if mode == 'pretrain' else 'cli')
        norm_expected.setdefault('precision', 'bf16-true')
        norm_expected.setdefault('devices', max(1, int(self.lease.gpu)))
        if norm_recipe != norm_expected:
            raise ValueError('running LitGPT training recipe differs from authorized changes')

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


def create(configuration: Mapping[str, object]) -> LitGptAdapter:
    allowed = {
        'adapter', 'lease', 'version', 'dependencies', 'python', 'command', 'env',
        'required_algorithms', 'triton_cache_manager',
    }
    if set(configuration) - allowed:
        raise ValueError('unknown LitGPT configuration fields')
    lease = configuration.get('lease')
    if not isinstance(lease, Mapping) or 'role' in lease:
        raise ValueError('training lease contains resource fields; role is fixed')
    kwargs = {
        name: configuration[name]
        for name in ('dependencies', 'python', 'command', 'env', 'triton_cache_manager')
        if name in configuration
    }
    return LitGptAdapter(LeaseSpec(role=Role.TRAIN, **lease), configuration['version'], **kwargs)


def catalog_entry():
    from multivac_rsi.library_catalog import LibraryEntry

    return LibraryEntry(
        'train',
        'litgpt',
        'Lightning-AI/litgpt',
        'pretraining, fine-tuning and deployment recipes',
        status='adapter_unverified',
        entrypoint='registered:multivac_rsi.trainers:litgpt',
        notes='LitGPT adapter supporting finetune_lora, finetune_full, and pretrain via CLI or Lightning Fabric.',
    )


from multivac_rsi.training_runtime import TrainerRegistration  # noqa: E402

registration = TrainerRegistration(factory=create, catalog_entry_fn=catalog_entry)
