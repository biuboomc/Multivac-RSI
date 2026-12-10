"""Unsloth SFT/DPO recipe adapter; dependencies belong in the selected image.

Unsloth ships no CLI of its own: its entry point is ``unsloth.FastLanguageModel``,
which must be imported before ``transformers``, ``trl`` and ``peft`` so its
model and trainer patches take effect. The adapter therefore binds one JSON
recipe document through the training bootstrap and drives ``FastLanguageModel``
through a small inline prelude.

``finetuning_type`` selects the output contract:

- ``lora`` (default) attaches a PEFT LoRA adapter (or continues from a bound
  parent adapter via ``adapter_name_or_path = "{input:<asset>}"``) and writes
  ``adapter_config.json`` plus ``adapter_model.safetensors`` / ``.bin`` at the
  root of ``{output}`` without full model weights.
- ``full`` fine-tunes all weights and writes ``config.json`` plus
  ``model*.safetensors`` / ``pytorch_model*.bin`` at the root of ``{output}``.

``trainer_backend`` selects how optimization runs once ``FastLanguageModel`` has
loaded the checkpoint: ``trl`` uses ``trl.SFTTrainer`` / ``trl.DPOTrainer`` and
``torch`` runs a deterministic AdamW loop directly over the Unsloth-loaded
model. Both paths write ``trainer_state.json`` with per-step losses, save the
model/adapter and tokenizer at ``{output}``, and strip any symlinks from the
output tree so confined artifact collection never trips on unsafe tar members.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import tempfile
from typing import Mapping

from multivac_rsi.candidate import ArtifactRef
from multivac_rsi.compute.lease import LeaseSpec, Role
from multivac_rsi.config_snapshot import freeze_json, thaw_json
from multivac_rsi.training import TrainingCapabilities, TrainingInputError, TrainingPlan

#: Managed recipe keys bound by the adapter; setting them in a user recipe is refused.
_MANAGED = ('model_name_or_path', 'dataset_path', 'output_dir', 'push_to_hub')

#: Where the JSON Lines dataset file is bound inside the worker.
_DATASET_PATH = '/job/training/inputs/dataset.jsonl'

#: Output formats declared in plan metadata.
_OUTPUT_FORMATS = {'full': 'hf-full-model', 'lora': 'peft-adapter'}
_FINETUNING_TYPES = ('full', 'lora')
_TRAINER_BACKENDS = ('trl', 'torch')
_ALGORITHMS = frozenset({'sft', 'dpo'})
_ADAPTER_FIELD = 'adapter_name_or_path'
_INPUT_REF = re.compile(r'\{input:[A-Za-z0-9][A-Za-z0-9_-]{0,63}\}')
_COMPAT_INPUT = 'triton_compat'
_TRITON_COMPAT_REF = 'multivac_rsi/runtime_compat/triton_cache.py'

#: Environment pins enforced so an offline unit never stalls on a Hub lookup or telemetry call.
_OFFLINE = {
    'HF_HUB_OFFLINE': '1',
    'TRANSFORMERS_OFFLINE': '1',
    'HF_HUB_DISABLE_TELEMETRY': '1',
    'UNSLOTH_DISABLE_STATISTICS': '1',
}

#: Inline worker prelude. Imports ``unsloth`` first, loads the checkpoint via
#: ``FastLanguageModel``, trains (``trl`` or ``torch``), saves the checkpoint,
#: writes ``trainer_state.json``, and strips any output symlinks.
_RUN = r'''import inspect, json, os, pathlib, sys, time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("UNSLOTH_DISABLE_STATISTICS", "1")

# Unsloth must be imported before transformers / trl / peft.
import unsloth  # noqa: F401
from unsloth import FastLanguageModel

import torch

recipe_path = pathlib.Path(sys.argv[1])
output_dir = pathlib.Path(sys.argv[2])
output_dir.mkdir(parents=True, exist_ok=True)
recipe = json.loads(recipe_path.read_text(encoding="utf-8"))

stage = recipe.get("stage", "sft")
finetuning_type = recipe.get("finetuning_type", "lora")
trainer_backend = recipe.get("trainer_backend", "trl")
model_path = recipe["model_name_or_path"]
dataset_path = pathlib.Path(recipe["dataset_path"])
max_seq_length = int(recipe.get("max_seq_length", 2048))
load_in_4bit = bool(recipe.get("load_in_4bit", False))
seed = int(recipe.get("seed", 42))
learning_rate = float(recipe.get("learning_rate", 2e-4 if finetuning_type == "lora" else 2e-5))
max_steps = int(recipe.get("max_steps", 1))
batch_size = int(recipe.get("per_device_train_batch_size", 1))
grad_accum = int(recipe.get("gradient_accumulation_steps", 1))
text_field = str(recipe.get("dataset_text_field", "text"))

dtype_name = recipe.get("dtype")
dtype_map = {"bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
             "float16": torch.float16, "fp16": torch.float16,
             "float32": torch.float32, "fp32": torch.float32, None: None}
dtype = dtype_map.get(dtype_name, None)

torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

load_kwargs = {
    "model_name": model_path,
    "max_seq_length": max_seq_length,
    "dtype": dtype,
    "load_in_4bit": load_in_4bit,
}
sig_from_pretrained = inspect.signature(FastLanguageModel.from_pretrained)
if "local_files_only" in sig_from_pretrained.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_from_pretrained.parameters.values()):
    load_kwargs["local_files_only"] = True

model, tokenizer = FastLanguageModel.from_pretrained(**load_kwargs)
if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
    tokenizer.pad_token = tokenizer.eos_token

parent_adapter = recipe.get("adapter_name_or_path")
if finetuning_type == "lora":
    if parent_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, parent_adapter, is_trainable=True)
    else:
        target_modules = recipe.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"])
        peft_kwargs = {
            "r": int(recipe.get("lora_r", 8)),
            "lora_alpha": int(recipe.get("lora_alpha", 16)),
            "lora_dropout": float(recipe.get("lora_dropout", 0.0)),
            "target_modules": target_modules,
            "bias": str(recipe.get("lora_bias", "none")),
            "use_gradient_checkpointing": recipe.get("use_gradient_checkpointing", False),
            "random_state": seed,
        }
        sig_peft = inspect.signature(FastLanguageModel.get_peft_model)
        if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_peft.parameters.values()):
            peft_kwargs = {k: v for k, v in peft_kwargs.items() if k in sig_peft.parameters}
        model = FastLanguageModel.get_peft_model(model, **peft_kwargs)

rows = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]

def _format_text(row):
    if text_field in row and isinstance(row[text_field], str):
        return row[text_field]
    if "messages" in row or "conversations" in row:
        msgs = row.get("messages") or row.get("conversations")
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            try:
                return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            except Exception:
                pass
        parts = []
        for msg in msgs:
            role = msg.get("role") or msg.get("from") or "user"
            content = msg.get("content") or msg.get("value") or ""
            parts.append(f"{role}: {content}")
        return "\n".join(parts)
    if "instruction" in row and "output" in row:
        inp = row.get("input") or ""
        prefix = f"{row['instruction']}\n{inp}\n" if inp else f"{row['instruction']}\n"
        return prefix + str(row["output"])
    if "prompt" in row and "completion" in row:
        return str(row["prompt"]) + str(row["completion"])
    raise ValueError("Unsupported dataset row schema for SFT")

t0 = time.monotonic()
log_history = []
global_step = 0

if trainer_backend == "trl":
    from datasets import Dataset
    if stage == "sft":
        from trl import SFTConfig, SFTTrainer
        texts = [{"text": _format_text(r)} for r in rows]
        dataset = Dataset.from_list(texts)
        cfg_kwargs = {
            "output_dir": str(output_dir),
            "max_steps": max_steps,
            "per_device_train_batch_size": batch_size,
            "gradient_accumulation_steps": grad_accum,
            "learning_rate": learning_rate,
            "logging_steps": int(recipe.get("logging_steps", 1)),
            "save_strategy": "no",
            "report_to": "none",
            "seed": seed,
            "bf16": bool(recipe.get("bf16", dtype == torch.bfloat16)),
            "fp16": bool(recipe.get("fp16", dtype == torch.float16)),
            "dataloader_num_workers": int(recipe.get("dataloader_num_workers", 0)),
            "dataset_text_field": "text",
            "max_length": max_seq_length,
            "max_seq_length": max_seq_length,
            "packing": False,
        }
        sig_cfg = inspect.signature(SFTConfig.__init__)
        if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_cfg.parameters.values()):
            cfg_kwargs = {k: v for k, v in cfg_kwargs.items() if k in sig_cfg.parameters}
        sft_config = SFTConfig(**cfg_kwargs)
        tr_kwargs = {"model": model, "train_dataset": dataset, "args": sft_config}
        sig_tr = inspect.signature(SFTTrainer.__init__)
        if "processing_class" in sig_tr.parameters:
            tr_kwargs["processing_class"] = tokenizer
        elif "tokenizer" in sig_tr.parameters:
            tr_kwargs["tokenizer"] = tokenizer
        trainer = SFTTrainer(**tr_kwargs)
    else:
        from trl import DPOConfig, DPOTrainer
        dataset = Dataset.from_list(rows)
        cfg_kwargs = {
            "output_dir": str(output_dir),
            "max_steps": max_steps,
            "per_device_train_batch_size": batch_size,
            "gradient_accumulation_steps": grad_accum,
            "learning_rate": learning_rate,
            "logging_steps": int(recipe.get("logging_steps", 1)),
            "save_strategy": "no",
            "report_to": "none",
            "seed": seed,
            "bf16": bool(recipe.get("bf16", dtype == torch.bfloat16)),
            "fp16": bool(recipe.get("fp16", dtype == torch.float16)),
            "max_length": max_seq_length,
            "beta": float(recipe.get("beta", 0.1)),
        }
        sig_cfg = inspect.signature(DPOConfig.__init__)
        if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_cfg.parameters.values()):
            cfg_kwargs = {k: v for k, v in cfg_kwargs.items() if k in sig_cfg.parameters}
        dpo_config = DPOConfig(**cfg_kwargs)
        tr_kwargs = {"model": model, "ref_model": None, "train_dataset": dataset, "args": dpo_config}
        sig_tr = inspect.signature(DPOTrainer.__init__)
        if "processing_class" in sig_tr.parameters:
            tr_kwargs["processing_class"] = tokenizer
        elif "tokenizer" in sig_tr.parameters:
            tr_kwargs["tokenizer"] = tokenizer
        trainer = DPOTrainer(**tr_kwargs)
    trainer.train()
    state = getattr(trainer, "state", None)
    global_step = int(getattr(state, "global_step", max_steps))
    log_history = list(getattr(state, "log_history", []))
else:
    device = next(iter(model.parameters())).device
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("Unsloth model has no trainable parameters")
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate,
                                  weight_decay=float(recipe.get("weight_decay", 0.0)))
    idx = 0
    for step in range(1, max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            batch_rows = [rows[(idx + i) % len(rows)] for i in range(batch_size)]
            idx = (idx + batch_size) % len(rows)
            if stage == "dpo":
                beta = float(recipe.get("beta", 0.1))
                chosen_texts = [str(r.get("prompt", "")) + str(r["chosen"]) for r in batch_rows]
                rejected_texts = [str(r.get("prompt", "")) + str(r["rejected"]) for r in batch_rows]
                c_enc = tokenizer(chosen_texts, return_tensors="pt", padding=True,
                                  truncation=True, max_length=max_seq_length).to(device)
                r_enc = tokenizer(rejected_texts, return_tensors="pt", padding=True,
                                  truncation=True, max_length=max_seq_length).to(device)
                c_out = model(**c_enc, labels=c_enc["input_ids"])
                r_out = model(**r_enc, labels=r_enc["input_ids"])
                loss = -torch.nn.functional.logsigmoid(beta * (r_out.loss - c_out.loss)) / grad_accum
            else:
                texts = [_format_text(r) for r in batch_rows]
                enc = tokenizer(texts, return_tensors="pt", padding=True,
                                truncation=True, max_length=max_seq_length).to(device)
                labels = enc["input_ids"].clone()
                pad_id = getattr(tokenizer, "pad_token_id", None)
                if pad_id is not None and "attention_mask" in enc:
                    labels[enc["attention_mask"] == 0] = -100
                out = model(**enc, labels=labels)
                loss = out.loss / grad_accum
            loss.backward()
            step_loss += float(loss.detach().item())
        torch.nn.utils.clip_grad_norm_(trainable, float(recipe.get("max_grad_norm", 1.0)))
        optimizer.step()
        global_step = step
        log_history.append({"step": step, "loss": round(step_loss, 6)})
        print(f"unsloth step={step}/{max_steps} loss={step_loss:.6f}", flush=True)

train_runtime = round(time.monotonic() - t0, 4)
model.save_pretrained(str(output_dir))
if hasattr(tokenizer, "save_pretrained"):
    tokenizer.save_pretrained(str(output_dir))

losses = [entry["loss"] for entry in log_history if isinstance(entry, dict) and "loss" in entry]
state_payload = {
    "global_step": global_step,
    "log_history": log_history,
    "train_runtime": train_runtime,
    "train_loss": round(sum(losses) / len(losses), 6) if losses else None,
    "stage": stage,
    "finetuning_type": finetuning_type,
    "trainer_backend": trainer_backend,
}
(output_dir / "trainer_state.json").write_text(
    json.dumps(state_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
)

for base, dirs, files in os.walk(output_dir, followlinks=False):
    for name in dirs + files:
        candidate = pathlib.Path(base, name)
        if candidate.is_symlink():
            print("removed output link " + str(candidate.relative_to(output_dir)), flush=True)
            candidate.unlink()
'''


def _without_empty_lineage(recipe: Mapping[str, object]) -> dict[str, object]:
    """Return a copy of recipe without an empty parent-adapter lineage field."""
    return {k: v for k, v in recipe.items() if not (k == _ADAPTER_FIELD and not v)}


def _tuning_of(plan: TrainingPlan | None, path: Path) -> str:
    if plan is not None:
        return str(dict(plan.metadata).get('finetuning_type', 'lora'))
    return 'lora' if (path / 'adapter_config.json').is_file() else 'full'


def _first_record(path: Path):
    with path.open(encoding='utf-8') as stream:
        line = next((line for line in stream if line.strip()), None)
    return None if line is None else json.loads(line)


def _check_local_dataset(path: Path, *, stage: str, text_field: str) -> None:
    """Validate the first record of the JSONL dataset before leasing a GPU."""
    try:
        record = _first_record(path)
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise TrainingInputError('Unsloth dataset file must be JSON Lines, one JSON object per line') from None
    if not isinstance(record, Mapping):
        raise TrainingInputError('Unsloth dataset file must hold at least one JSON object record')
    if stage == 'dpo':
        if 'chosen' in record and 'rejected' in record:
            return
        raise TrainingInputError('Unsloth DPO dataset records must include "chosen" and "rejected" fields')
    if text_field in record and isinstance(record[text_field], str):
        return
    if any(k in record for k in ('messages', 'conversations')):
        return
    if 'instruction' in record and 'output' in record:
        return
    if 'prompt' in record and 'completion' in record:
        return
    raise TrainingInputError(
        f'Unsloth SFT dataset records satisfy none of the supported shapes: '
        f'{text_field!r}, messages/conversations, instruction+output, or prompt+completion'
    )


def _validate_positive_int(recipe: Mapping[str, object], key: str) -> None:
    if key in recipe:
        val = recipe[key]
        if type(val) is not int or val < 1:
            raise TrainingInputError(f'Unsloth recipe {key!r} must be a positive integer')


@dataclass(frozen=True)
class UnslothAdapter:
    lease: LeaseSpec
    version: str
    dependencies: Mapping[str, str] = field(default_factory=dict)
    python: str = 'python3'
    command: tuple[str, ...] | None = None
    env: Mapping[str, str] = field(default_factory=dict)
    triton_cache_manager: str = 'native'
    max_dropped_fraction: float | None = None

    def __post_init__(self):
        if self.triton_cache_manager not in ('native', 'same_directory'):
            raise ValueError('triton_cache_manager must be native or same_directory')
        if self.max_dropped_fraction is not None:
            if (type(self.max_dropped_fraction) not in (int, float)
                    or not 0.0 <= float(self.max_dropped_fraction) <= 1.0):
                raise ValueError('max_dropped_fraction must be a fraction between 0 and 1')
            object.__setattr__(self, 'max_dropped_fraction', float(self.max_dropped_fraction))
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError('Unsloth version must be pinned')
        if not isinstance(self.lease, LeaseSpec) or self.lease.role is not Role.TRAIN:
            raise ValueError('Unsloth requires a TRAIN resource request')
        pins = dict(self.dependencies)
        if 'unsloth' in pins and pins['unsloth'] != self.version:
            raise ValueError('Unsloth version declarations conflict')
        pins['unsloth'] = self.version
        object.__setattr__(self, 'dependencies', freeze_json(pins))
        environment = dict(self.env)
        for name, value in _OFFLINE.items():
            if environment.get(name, value) != value:
                raise ValueError(f'Unsloth pins {name}={value} so offline units do not hit the Hub')
            environment[name] = value
        object.__setattr__(self, 'env', freeze_json(environment))
        object.__setattr__(
            self,
            'command',
            tuple(self.command) if self.command is not None else (self.python, '-c', _RUN, '{config:recipe}', '{output}'),
        )
        if '{config:recipe}' not in self.command:
            raise ValueError('Unsloth command must bind the prepared recipe')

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
            'unsloth',
            _ALGORITHMS,
            candidate_kinds=frozenset({'weights', 'final_model'}),
            input_contract={
                'model': {'type': 'directory', 'format': 'huggingface-full-model', 'required_files': ['config.json']},
                'data': {
                    'type': 'file',
                    'format': 'json-lines',
                    'records': 'SFT: messages/conversations, instruction+output, prompt+completion, or text; '
                               'DPO: chosen+rejected',
                },
                'managed_recipe_fields': list(_MANAGED),
                'recipe': {
                    'stage': 'sft (default) or dpo',
                    'finetuning_type': 'lora (default, writes PEFT adapter) or full (writes HF checkpoint)',
                    'trainer_backend': 'trl (default, SFTTrainer/DPOTrainer) or torch (FastLanguageModel AdamW loop)',
                    _ADAPTER_FIELD: 'optional parent adapter bound as {input:<asset>} for LoRA continuation',
                },
                'output': {'finetuning_type': list(_FINETUNING_TYPES), 'format': dict(_OUTPUT_FORMATS)},
            },
        )

    def sequence_length_from_recipe(self, recipe: Mapping[str, object]):
        if not isinstance(recipe, Mapping):
            return None
        return recipe.get('max_seq_length', recipe.get('max_length'))

    def _length_filter(self, recipe: Mapping[str, object]):
        if self.max_dropped_fraction is None:
            return None
        length = self.sequence_length_from_recipe(recipe)
        if type(length) is not int or length < 1:
            return None
        return {
            'dataset_input': 'data',
            'tokenizer_input': 'model',
            'max_length': length,
            'text_field': str(recipe.get('dataset_text_field', 'text')),
            'max_dropped_fraction': self.max_dropped_fraction,
        }

    def prepare(self, *, model: ArtifactRef, data: ArtifactRef, recipe: Mapping[str, object], artifacts) -> TrainingPlan:
        if not isinstance(model, ArtifactRef) or not model.is_dir:
            raise ValueError('Unsloth requires a model directory artifact')
        if not isinstance(data, ArtifactRef):
            raise ValueError('Unsloth requires a dataset file artifact')
        if data.is_dir:
            raise TrainingInputError('Unsloth expects a single JSON Lines dataset file, not a directory')
        model_dir = Path(artifacts.resolve(model))
        if not (model_dir / 'config.json').is_file():
            raise TrainingInputError('Unsloth model directory must contain config.json')
        data_file = Path(artifacts.resolve(data))
        if not isinstance(recipe, Mapping):
            raise ValueError('Unsloth recipe must be a mapping')
        prepared = thaw_json(freeze_json(recipe))
        if set(prepared) & set(_MANAGED):
            raise TrainingInputError('model, data, output paths and push_to_hub are bound by the adapter')
        stage = prepared.get('stage', 'sft')
        if not isinstance(stage, str) or stage not in _ALGORITHMS:
            raise TrainingInputError('Unsloth stage must be one of: ' + ', '.join(sorted(_ALGORITHMS)))
        tuning = prepared.get('finetuning_type', 'lora')
        if tuning not in _FINETUNING_TYPES:
            raise TrainingInputError('Unsloth finetuning_type must be ' + ' or '.join(_FINETUNING_TYPES))
        backend = prepared.get('trainer_backend', 'trl')
        if backend not in _TRAINER_BACKENDS:
            raise TrainingInputError('Unsloth trainer_backend must be ' + ' or '.join(_TRAINER_BACKENDS))
        for key in ('max_seq_length', 'max_steps', 'per_device_train_batch_size', 'gradient_accumulation_steps'):
            _validate_positive_int(prepared, key)
        if 'load_in_4bit' in prepared and type(prepared['load_in_4bit']) is not bool:
            raise TrainingInputError('Unsloth load_in_4bit must be boolean')
        if tuning == 'lora':
            _validate_positive_int(prepared, 'lora_r')
            if 'lora_alpha' in prepared and (type(prepared['lora_alpha']) not in (int, float) or prepared['lora_alpha'] <= 0):
                raise TrainingInputError('Unsloth lora_alpha must be a positive number')
            if 'lora_dropout' in prepared and (type(prepared['lora_dropout']) not in (int, float)
                                               or not 0.0 <= float(prepared['lora_dropout']) < 1.0):
                raise TrainingInputError('Unsloth lora_dropout must be in [0.0, 1.0)')
            if 'target_modules' in prepared:
                tm = prepared['target_modules']
                if tm != 'all-linear' and (not isinstance(tm, list) or not tm or any(not isinstance(x, str) or not x for x in tm)):
                    raise TrainingInputError('Unsloth target_modules must be "all-linear" or a non-empty list of strings')
        lineage = prepared.get(_ADAPTER_FIELD)
        if lineage is not None:
            if not isinstance(lineage, str):
                raise TrainingInputError(f'{_ADAPTER_FIELD} must be a bound input reference "{{input:<asset>}}" or empty')
            if not lineage:
                prepared.pop(_ADAPTER_FIELD, None)
                lineage = None
            elif tuning != 'lora':
                raise TrainingInputError(f'{_ADAPTER_FIELD} is only valid when finetuning_type is lora')
            elif not _INPUT_REF.fullmatch(lineage):
                raise TrainingInputError(f'{_ADAPTER_FIELD} must reference a bound training input "{{input:<asset>}}"')
        text_field = prepared.get('dataset_text_field', 'text')
        if not isinstance(text_field, str) or not text_field:
            raise TrainingInputError('Unsloth dataset_text_field must be a non-empty string')
        _check_local_dataset(data_file, stage=stage, text_field=text_field)
        prepared.update({
            'stage': stage,
            'finetuning_type': tuning,
            'trainer_backend': backend,
            'model_name_or_path': '{input:model}',
            'dataset_path': '{input:data}',
            'output_dir': '{output}',
            'push_to_hub': False,
        })
        ref = artifacts.add_bytes(json.dumps(prepared, sort_keys=True, ensure_ascii=False).encode('utf-8'), 'recipe.json')
        inputs: dict[str, ArtifactRef] = {'model': model, 'data': data, 'recipe': ref}
        if self.triton_cache_manager != 'native':
            with tempfile.TemporaryDirectory(prefix='unsloth-triton-compat-') as folder:
                from multivac_rsi.plugin_trees import package_file
                compat = Path(folder)
                (compat / 'triton_same_directory.py').write_bytes(package_file(_TRITON_COMPAT_REF).read_bytes())
                inputs[_COMPAT_INPUT] = artifacts.add_path(compat, _COMPAT_INPUT)
        metadata: dict[str, object] = {
            'recipe_sha256': ref.sha256,
            'finetuning_type': tuning,
            'trainer_backend': backend,
            'output_format': _OUTPUT_FORMATS[tuning],
            'adapter_input': lineage,
        }
        return TrainingPlan(
            'unsloth',
            stage,
            inputs,
            self.command,
            self.lease,
            json_inputs=('recipe',),
            python=self.python,
            env=self.plan_env,
            dependencies=self.dependencies,
            input_paths={'data': _DATASET_PATH},
            length_filter=self._length_filter(prepared),
            metadata=metadata,
        )

    def validate_plan(self, plan: TrainingPlan, *, artifacts) -> None:
        if (not isinstance(plan, TrainingPlan) or plan.adapter != self.capabilities().name
                or plan.algorithm not in self.capabilities().algorithms):
            raise ValueError('training plan differs from the selected Unsloth adapter')
        if (plan.lease != self.lease or plan.command != self.command
                or dict(plan.dependencies) != dict(self.dependencies)
                or plan.python != self.python or dict(plan.env) != dict(self.plan_env)
                or plan.json_inputs != ('recipe',) or plan.output_subdir
                or dict(plan.input_paths) != {'data': _DATASET_PATH}
                or plan.output_path != '/job/training/output' or plan.output_type != 'directory'):
            raise ValueError('training execution differs from the selected Unsloth environment')
        if not self.input_names <= set(plan.inputs) or not plan.inputs['model'].is_dir or plan.inputs['data'].is_dir:
            raise ValueError('training plan lacks its bound model directory, dataset file, or recipe')
        body = json.loads(artifacts.read_text(plan.inputs['recipe']))
        if not isinstance(body, dict):
            raise ValueError('training recipe must be an object')
        expected = {
            'model_name_or_path': '{input:model}',
            'dataset_path': '{input:data}',
            'output_dir': '{output}',
            'push_to_hub': False,
        }
        if any(type(body.get(k)) is not type(v) or body.get(k) != v for k, v in expected.items()):
            raise ValueError('training recipe managed paths or flags were rebound')
        tuning = body.get('finetuning_type')
        if (body.get('stage') != plan.algorithm or tuning not in _FINETUNING_TYPES
                or plan.metadata.get('output_format') != _OUTPUT_FORMATS[tuning]):
            raise ValueError('training recipe differs from declared algorithm or output format')
        lineage = body.get(_ADAPTER_FIELD)
        if lineage is not None and (
            tuning != 'lora' or not _INPUT_REF.fullmatch(str(lineage))
            or str(lineage)[len('{input:'):-1] not in plan.inputs
        ):
            raise ValueError('training recipe continues from an adapter that is not a bound input')
        if plan.metadata.get('adapter_input') != lineage:
            raise ValueError('training plan and recipe disagree about parent adapter lineage')
        if thaw_json(plan.length_filter) != self._length_filter(body):
            raise ValueError('training sequence-length filter differs from the selected environment')

    def validate_result(self, result, *, artifacts, plan: TrainingPlan | None = None):
        if result.ok:
            root = Path(artifacts.resolve(result.candidate.artifacts[0]))
            tuning = _tuning_of(plan, root)
            if tuning == 'lora':
                adapter_weights = [*root.glob('adapter_model.safetensors'), *root.glob('adapter_model.bin')]
                if not (root / 'adapter_config.json').is_file() or not any(
                        p.is_file() and p.stat().st_size > 0 for p in adapter_weights):
                    raise ValueError('Unsloth LoRA output is not a PEFT adapter: adapter_config.json '
                                     'and adapter weights must be written at the output root')
                if any(root.glob('model*.safetensors')) or any(root.glob('pytorch_model*.bin')):
                    raise ValueError('Unsloth LoRA output unexpectedly contains full model weights')
            else:
                weights = [*root.glob('model*.safetensors'), *root.glob('pytorch_model*.bin')]
                if not (root / 'config.json').is_file() or not any(
                        p.is_file() and p.stat().st_size > 0 for p in weights):
                    raise ValueError('Unsloth full output is not a saved HuggingFace model checkpoint')
        return result

    def validate_authorized_recipe(self, plan: TrainingPlan, expected: Mapping[str, object], *, artifacts) -> None:
        recipe = json.loads(artifacts.read_text(plan.inputs['recipe']))
        ignored = set(_MANAGED)
        norm_recipe = _without_empty_lineage({k: v for k, v in recipe.items() if k not in ignored})
        norm_expected = _without_empty_lineage(dict(expected))
        for default_key, default_val in (('stage', 'sft'), ('finetuning_type', 'lora'), ('trainer_backend', 'trl')):
            norm_expected.setdefault(default_key, default_val)
        if norm_recipe != norm_expected:
            raise ValueError('running Unsloth training recipe differs from authorized changes')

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


def create(configuration: Mapping[str, object]) -> UnslothAdapter:
    allowed = {
        'adapter', 'lease', 'version', 'dependencies', 'python', 'command', 'env',
        'required_algorithms', 'triton_cache_manager', 'max_dropped_fraction',
    }
    if set(configuration) - allowed:
        raise ValueError('unknown Unsloth configuration fields')
    lease = configuration.get('lease')
    if not isinstance(lease, Mapping) or 'role' in lease:
        raise ValueError('training lease contains resource fields; role is fixed')
    kwargs = {
        name: configuration[name]
        for name in ('dependencies', 'python', 'command', 'env', 'triton_cache_manager', 'max_dropped_fraction')
        if name in configuration
    }
    return UnslothAdapter(LeaseSpec(role=Role.TRAIN, **lease), configuration['version'], **kwargs)


def catalog_entry():
    from multivac_rsi.library_catalog import LibraryEntry

    return LibraryEntry(
        'train',
        'unsloth',
        'unslothai/unsloth',
        'memory- and speed-oriented fine-tuning and post-training',
        status='adapter_unverified',
        entrypoint='registered:multivac_rsi.trainers:unsloth',
        notes='FastLanguageModel SFT/DPO adapter supporting LoRA/full output contracts and parent adapter lineage.',
    )


from multivac_rsi.training_runtime import TrainerRegistration  # noqa: E402

registration = TrainerRegistration(factory=create, catalog_entry_fn=catalog_entry)
