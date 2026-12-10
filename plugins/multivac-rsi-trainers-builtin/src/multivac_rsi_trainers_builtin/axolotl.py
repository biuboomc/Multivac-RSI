"""Axolotl YAML/JSON config-driven training adapter (SFT, LoRA/QLoRA, DPO/ORPO).

Axolotl trains from a declarative YAML/JSON configuration file via
``python -m axolotl.cli.train <config.yaml>`` (or ``accelerate launch -m
axolotl.cli.train <config.yaml>`` when ``launcher="accelerate"``). Because the
training bootstrap expands ``{input:model}``, ``{input:data}`` and ``{output}``
inside the worker, this adapter binds a validated JSON recipe document and
materializes the resolved Axolotl YAML config inside the worker's writable
directory before invoking ``axolotl.cli.train``.

``adapter`` (or ``finetuning_type``) selects the output contract:

- ``lora`` / ``qlora`` writes a PEFT adapter (``adapter_config.json`` plus
  ``adapter_model.safetensors`` / ``.bin``) without full weights, and supports
  parent adapter continuation via ``lora_model_dir = "{input:<asset>}"``.
- ``full`` (no adapter) writes a full HuggingFace checkpoint (``config.json``
  plus ``model*.safetensors`` / ``pytorch_model*.bin``).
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

_MANAGED = ('base_model', 'output_dir', 'datasets', 'dataset_prepared_path', 'hub_model_id', 'push_to_hub')
_DATASET_PATH = '/job/training/inputs/dataset.jsonl'
_ALGORITHMS = frozenset({'sft', 'dpo', 'orpo'})
_FINETUNING_TYPES = ('full', 'lora', 'qlora')
_OUTPUT_FORMATS = {'full': 'hf-full-model', 'lora': 'peft-adapter', 'qlora': 'peft-adapter'}
_LAUNCHERS = ('python', 'accelerate')
_ADAPTER_FIELD = 'lora_model_dir'
_INPUT_REF = re.compile(r'\{input:[A-Za-z0-9][A-Za-z0-9_-]{0,63}\}')
_COMPAT_INPUT = 'triton_compat'
_TRITON_COMPAT_REF = 'multivac_rsi/runtime_compat/triton_cache.py'

_OFFLINE = {
    'HF_HUB_OFFLINE': '1',
    'TRANSFORMERS_OFFLINE': '1',
    'HF_HUB_DISABLE_TELEMETRY': '1',
    'WANDB_DISABLED': 'true',
    'WANDB_MODE': 'disabled',
    'AXOLOTL_DO_NOT_TRACK': '1',
}

_RUN = r'''import json, os, pathlib, shutil, subprocess, sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("AXOLOTL_DO_NOT_TRACK", "1")

recipe_path = pathlib.Path(sys.argv[1])
output_dir = pathlib.Path(sys.argv[2])
output_dir.mkdir(parents=True, exist_ok=True)
recipe = json.loads(recipe_path.read_text(encoding="utf-8"))

launcher = recipe.pop("_launcher", "python")
algorithm = recipe.pop("_algorithm", "sft")
finetuning_type = recipe.pop("_finetuning_type", "lora")
dataset_path = recipe.pop("_dataset_path")
dataset_type = recipe.pop("_dataset_type", "alpaca")

work_dir = pathlib.Path.cwd() / "axolotl_work"
work_dir.mkdir(parents=True, exist_ok=True)
prepared_dir = work_dir / "prepared_data"

ax_cfg = dict(recipe)
ax_cfg["output_dir"] = str(output_dir)
ax_cfg["dataset_prepared_path"] = str(prepared_dir)
ax_cfg["push_to_hub"] = False
ax_cfg.setdefault("val_set_size", 0.0)
ax_cfg.setdefault("save_safetensors", True)
ax_cfg.setdefault("local_files_only", True)

ds_entry = {"path": str(dataset_path), "type": dataset_type, "ds_type": "json"}
ax_cfg["datasets"] = [ds_entry]

if algorithm in ("dpo", "orpo"):
    ax_cfg["rl"] = algorithm
else:
    ax_cfg.pop("rl", None)

if finetuning_type == "full":
    ax_cfg.pop("adapter", None)
    ax_cfg.pop("lora_model_dir", None)
else:
    ax_cfg["adapter"] = finetuning_type
    if finetuning_type == "qlora":
        ax_cfg.setdefault("load_in_4bit", True)

cfg_file = work_dir / "axolotl_config.yaml"
try:
    import yaml
    cfg_file.write_text(yaml.safe_dump(ax_cfg, sort_keys=True), encoding="utf-8")
except ImportError:
    cfg_file.write_text(json.dumps(ax_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

if launcher == "accelerate":
    accel = shutil.which("accelerate")
    if accel:
        cmd = [accel, "launch", "-m", "axolotl.cli.train", str(cfg_file)]
    else:
        cmd = [sys.executable, "-m", "accelerate.commands.launch", "-m", "axolotl.cli.train", str(cfg_file)]
else:
    cmd = [sys.executable, "-m", "axolotl.cli.train", str(cfg_file)]

rc = subprocess.run(cmd, check=False).returncode

for base, dirs, files in os.walk(output_dir, followlinks=False):
    for name in dirs + files:
        candidate = pathlib.Path(base, name)
        if candidate.is_symlink():
            print("removed output link " + str(candidate.relative_to(output_dir)), flush=True)
            candidate.unlink()

sys.exit(rc)
'''


def _without_empty_lineage(recipe: Mapping[str, object]) -> dict[str, object]:
    return {k: v for k, v in recipe.items() if not (k == _ADAPTER_FIELD and not v)}


def _first_record(path: Path):
    text = path.read_text(encoding='utf-8').strip()
    if not text:
        return None
    if text.startswith('['):
        rows = json.loads(text)
        return rows[0] if isinstance(rows, list) and rows else None
    line = next((line for line in text.splitlines() if line.strip()), None)
    return None if line is None else json.loads(line)


def _infer_dataset_type(record: Mapping[str, object], algorithm: str) -> str:
    if algorithm in ('dpo', 'orpo'):
        return 'chatml.intel'
    if 'messages' in record or 'conversations' in record:
        return 'chat_template'
    if 'instruction' in record and 'output' in record:
        return 'alpaca'
    if 'text' in record:
        return 'completion'
    return 'alpaca'


def _check_local_dataset(path: Path, *, algorithm: str, dataset_type: str | None) -> str:
    try:
        record = _first_record(path)
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise TrainingInputError('Axolotl dataset file must be JSON or JSON Lines') from None
    if not isinstance(record, Mapping):
        raise TrainingInputError('Axolotl dataset file must hold at least one JSON object record')
    if algorithm in ('dpo', 'orpo'):
        if 'chosen' in record and 'rejected' in record:
            return dataset_type or 'chatml.intel'
        raise TrainingInputError(f'Axolotl {algorithm} dataset records must include "chosen" and "rejected" fields')
    if any(k in record for k in ('messages', 'conversations', 'text')) or ('instruction' in record and 'output' in record):
        return dataset_type or _infer_dataset_type(record, algorithm)
    raise TrainingInputError(
        'Axolotl SFT dataset records must contain messages/conversations, instruction+output, or text'
    )


def _pos_int(recipe: Mapping[str, object], key: str) -> None:
    if key in recipe:
        val = recipe[key]
        if type(val) is not int or val < 1:
            raise TrainingInputError(f'Axolotl recipe {key!r} must be a positive integer')


def _resolve_tuning(recipe: Mapping[str, object]) -> str:
    if 'finetuning_type' in recipe and 'adapter' in recipe:
        ft = recipe['finetuning_type']
        ad = recipe['adapter']
        if (ft == 'full' and ad not in (None, '', 'full')) or (ft != 'full' and ad != ft):
            raise TrainingInputError('Axolotl recipe finetuning_type and adapter conflict')
    raw = recipe.get('finetuning_type', recipe.get('adapter', 'lora'))
    if raw is None or raw == '':
        return 'full'
    if raw not in _FINETUNING_TYPES:
        raise TrainingInputError('Axolotl finetuning_type/adapter must be one of: ' + ', '.join(_FINETUNING_TYPES))
    return str(raw)


def _resolve_algorithm(recipe: Mapping[str, object]) -> str:
    rl = recipe.get('rl')
    algo = recipe.get('algorithm')
    if rl is not None and algo is not None and rl != algo:
        raise TrainingInputError('Axolotl recipe algorithm and rl fields conflict')
    chosen = algo if algo is not None else (rl if rl is not None else 'sft')
    if not isinstance(chosen, str) or chosen not in _ALGORITHMS:
        raise TrainingInputError('Axolotl algorithm must be one of: ' + ', '.join(sorted(_ALGORITHMS)))
    return chosen


def _find_saved_dir(root: Path, tuning: str) -> Path:
    if tuning in ('lora', 'qlora'):
        if (root / 'adapter_config.json').is_file():
            return root
    else:
        if (root / 'config.json').is_file() and (
            any(root.glob('model*.safetensors')) or any(root.glob('pytorch_model*.bin'))
        ):
            return root
    ckpts = sorted((p for p in root.glob('checkpoint-*') if p.is_dir()),
                   key=lambda p: int(p.name.split('-')[-1]) if p.name.split('-')[-1].isdigit() else -1)
    return ckpts[-1] if ckpts else root


@dataclass(frozen=True)
class AxolotlAdapter:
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
            raise ValueError('Axolotl version must be pinned')
        if not isinstance(self.lease, LeaseSpec) or self.lease.role is not Role.TRAIN:
            raise ValueError('Axolotl requires a TRAIN resource request')
        pins = dict(self.dependencies)
        if 'axolotl' in pins and pins['axolotl'] != self.version:
            raise ValueError('Axolotl version declarations conflict')
        pins['axolotl'] = self.version
        object.__setattr__(self, 'dependencies', freeze_json(pins))
        environment = dict(self.env)
        for name, value in _OFFLINE.items():
            if environment.get(name, value) != value:
                raise ValueError(f'Axolotl pins {name}={value} so offline units do not hit network services')
            environment[name] = value
        object.__setattr__(self, 'env', freeze_json(environment))
        object.__setattr__(
            self,
            'command',
            tuple(self.command) if self.command is not None else (self.python, '-c', _RUN, '{config:recipe}', '{output}'),
        )
        if '{config:recipe}' not in self.command:
            raise ValueError('Axolotl command must bind the prepared recipe')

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
            'axolotl',
            _ALGORITHMS,
            candidate_kinds=frozenset({'weights', 'final_model'}),
            input_contract={
                'model': {'type': 'directory', 'format': 'huggingface-full-model', 'required_files': ['config.json']},
                'data': {
                    'type': 'file',
                    'format': 'json-or-json-lines',
                    'records': 'SFT: messages/conversations, instruction+output, or text; DPO/ORPO: chosen+rejected',
                },
                'managed_recipe_fields': list(_MANAGED),
                'recipe': {
                    'algorithm': 'sft (default), dpo, or orpo',
                    'finetuning_type': 'lora (default), qlora, or full',
                    'launcher': 'python (default, python -m axolotl.cli.train) or accelerate',
                    _ADAPTER_FIELD: 'optional parent adapter bound as {input:<asset>} for LoRA/QLoRA continuation',
                },
                'output': {'finetuning_type': list(_FINETUNING_TYPES), 'format': dict(_OUTPUT_FORMATS)},
            },
        )

    def sequence_length_from_recipe(self, recipe: Mapping[str, object]):
        if not isinstance(recipe, Mapping):
            return None
        return recipe.get('sequence_len')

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
            'text_field': 'text',
            'max_dropped_fraction': self.max_dropped_fraction,
        }

    def prepare(self, *, model: ArtifactRef, data: ArtifactRef, recipe: Mapping[str, object], artifacts) -> TrainingPlan:
        if not isinstance(model, ArtifactRef) or not model.is_dir:
            raise ValueError('Axolotl requires a model directory artifact')
        if not isinstance(data, ArtifactRef):
            raise ValueError('Axolotl requires a dataset file artifact')
        if data.is_dir:
            raise TrainingInputError('Axolotl expects a single JSON/JSONL dataset file, not a directory')
        model_dir = Path(artifacts.resolve(model))
        if not (model_dir / 'config.json').is_file():
            raise TrainingInputError('Axolotl model directory must contain config.json')
        data_file = Path(artifacts.resolve(data))
        if not isinstance(recipe, Mapping):
            raise ValueError('Axolotl recipe must be a mapping')
        prepared = thaw_json(freeze_json(recipe))
        if set(prepared) & set(_MANAGED):
            raise TrainingInputError('base_model, output_dir, datasets, dataset_prepared_path and hub fields are bound by the adapter')
        if any(k.startswith('_') for k in prepared):
            raise TrainingInputError('Axolotl internal keys starting with "_" are reserved by the adapter')
        algorithm = _resolve_algorithm(prepared)
        tuning = _resolve_tuning(prepared)
        launcher = prepared.pop('launcher', 'python')
        if launcher not in _LAUNCHERS:
            raise TrainingInputError('Axolotl launcher must be ' + ' or '.join(_LAUNCHERS))
        dataset_type = prepared.pop('dataset_type', None)
        if dataset_type is not None and (not isinstance(dataset_type, str) or not dataset_type.strip()):
            raise TrainingInputError('Axolotl dataset_type must be a non-empty string')
        resolved_ds_type = _check_local_dataset(data_file, algorithm=algorithm, dataset_type=dataset_type)
        for key in ('sequence_len', 'micro_batch_size', 'gradient_accumulation_steps', 'max_steps'):
            _pos_int(prepared, key)
        if 'sequence_len' in prepared and prepared['sequence_len'] < 8:
            raise TrainingInputError('Axolotl sequence_len must be >= 8')
        if tuning in ('lora', 'qlora'):
            _pos_int(prepared, 'lora_r')
            if 'lora_alpha' in prepared and (type(prepared['lora_alpha']) not in (int, float) or prepared['lora_alpha'] <= 0):
                raise TrainingInputError('Axolotl lora_alpha must be positive')
            if 'lora_dropout' in prepared and (type(prepared['lora_dropout']) not in (int, float)
                                               or not 0.0 <= float(prepared['lora_dropout']) < 1.0):
                raise TrainingInputError('Axolotl lora_dropout must be in [0.0, 1.0)')
        lineage = prepared.get(_ADAPTER_FIELD)
        if lineage is not None:
            if not isinstance(lineage, str):
                raise TrainingInputError(f'{_ADAPTER_FIELD} must be a bound input reference "{{input:<asset>}}" or empty')
            if not lineage:
                prepared.pop(_ADAPTER_FIELD, None)
                lineage = None
            elif tuning == 'full':
                raise TrainingInputError(f'{_ADAPTER_FIELD} is only valid when finetuning_type is lora or qlora')
            elif not _INPUT_REF.fullmatch(lineage):
                raise TrainingInputError(f'{_ADAPTER_FIELD} must reference a bound training input "{{input:<asset>}}"')
        prepared.pop('algorithm', None)
        prepared.pop('finetuning_type', None)
        prepared.update({
            'base_model': '{input:model}',
            'output_dir': '{output}',
            'push_to_hub': False,
            '_algorithm': algorithm,
            '_finetuning_type': tuning,
            '_launcher': launcher,
            '_dataset_path': '{input:data}',
            '_dataset_type': resolved_ds_type,
        })
        ref = artifacts.add_bytes(json.dumps(prepared, sort_keys=True, ensure_ascii=False).encode('utf-8'), 'recipe.json')
        inputs: dict[str, ArtifactRef] = {'model': model, 'data': data, 'recipe': ref}
        if self.triton_cache_manager != 'native':
            with tempfile.TemporaryDirectory(prefix='axolotl-triton-compat-') as folder:
                from multivac_rsi.plugin_trees import package_file
                compat = Path(folder)
                (compat / 'triton_same_directory.py').write_bytes(package_file(_TRITON_COMPAT_REF).read_bytes())
                inputs[_COMPAT_INPUT] = artifacts.add_path(compat, _COMPAT_INPUT)
        metadata: dict[str, object] = {
            'recipe_sha256': ref.sha256,
            'finetuning_type': tuning,
            'launcher': launcher,
            'dataset_type': resolved_ds_type,
            'output_format': _OUTPUT_FORMATS[tuning],
            'adapter_input': lineage,
        }
        return TrainingPlan(
            'axolotl',
            algorithm,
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
            raise ValueError('training plan differs from the selected Axolotl adapter')
        if (plan.lease != self.lease or plan.command != self.command
                or dict(plan.dependencies) != dict(self.dependencies)
                or plan.python != self.python or dict(plan.env) != dict(self.plan_env)
                or plan.json_inputs != ('recipe',) or plan.output_subdir
                or dict(plan.input_paths) != {'data': _DATASET_PATH}
                or plan.output_path != '/job/training/output' or plan.output_type != 'directory'):
            raise ValueError('training execution differs from the selected Axolotl environment')
        if not self.input_names <= set(plan.inputs) or not plan.inputs['model'].is_dir or plan.inputs['data'].is_dir:
            raise ValueError('training plan lacks its bound model directory, dataset file, or recipe')
        body = json.loads(artifacts.read_text(plan.inputs['recipe']))
        if not isinstance(body, dict):
            raise ValueError('training recipe must be an object')
        expected = {
            'base_model': '{input:model}',
            'output_dir': '{output}',
            'push_to_hub': False,
            '_dataset_path': '{input:data}',
        }
        if any(type(body.get(k)) is not type(v) or body.get(k) != v for k, v in expected.items()):
            raise ValueError('training recipe managed paths or flags were rebound')
        tuning = body.get('_finetuning_type')
        if (body.get('_algorithm') != plan.algorithm or tuning not in _FINETUNING_TYPES
                or plan.metadata.get('output_format') != _OUTPUT_FORMATS[tuning]):
            raise ValueError('training recipe differs from declared algorithm or output format')
        lineage = body.get(_ADAPTER_FIELD)
        if lineage is not None and (
            tuning == 'full' or not _INPUT_REF.fullmatch(str(lineage))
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
            tuning = str(dict(plan.metadata).get('finetuning_type', 'lora')) if plan is not None else (
                'lora' if (root / 'adapter_config.json').is_file() else 'full'
            )
            saved = _find_saved_dir(root, tuning)
            if tuning in ('lora', 'qlora'):
                adapter_weights = [*saved.glob('adapter_model.safetensors'), *saved.glob('adapter_model.bin')]
                if not (saved / 'adapter_config.json').is_file() or not any(
                        p.is_file() and p.stat().st_size > 0 for p in adapter_weights):
                    raise ValueError('Axolotl LoRA/QLoRA output is not a PEFT adapter: '
                                     'adapter_config.json and adapter weights are required')
                if any(saved.glob('model*.safetensors')) or any(saved.glob('pytorch_model*.bin')):
                    raise ValueError('Axolotl LoRA output unexpectedly contains full model weights')
            else:
                weights = [*saved.glob('model*.safetensors'), *saved.glob('pytorch_model*.bin')]
                if not (saved / 'config.json').is_file() or not any(
                        p.is_file() and p.stat().st_size > 0 for p in weights):
                    raise ValueError('Axolotl full output is not a saved HuggingFace model checkpoint')
        return result

    def validate_authorized_recipe(self, plan: TrainingPlan, expected: Mapping[str, object], *, artifacts) -> None:
        recipe = json.loads(artifacts.read_text(plan.inputs['recipe']))
        ignored = set(_MANAGED) | {'_algorithm', '_finetuning_type', '_launcher', '_dataset_path', '_dataset_type'}
        norm_recipe = _without_empty_lineage({k: v for k, v in recipe.items() if k not in ignored})
        norm_expected = _without_empty_lineage({
            k: v for k, v in dict(expected).items()
            if k not in ('algorithm', 'finetuning_type', 'launcher', 'dataset_type')
        })
        if norm_recipe != norm_expected:
            raise ValueError('running Axolotl training recipe differs from authorized changes')
        if _resolve_algorithm(expected) != recipe.get('_algorithm'):
            raise ValueError('running Axolotl algorithm differs from authorized changes')
        if _resolve_tuning(expected) != recipe.get('_finetuning_type'):
            raise ValueError('running Axolotl finetuning_type differs from authorized changes')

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


def create(configuration: Mapping[str, object]) -> AxolotlAdapter:
    allowed = {
        'adapter', 'lease', 'version', 'dependencies', 'python', 'command', 'env',
        'required_algorithms', 'triton_cache_manager', 'max_dropped_fraction',
    }
    if set(configuration) - allowed:
        raise ValueError('unknown Axolotl configuration fields')
    lease = configuration.get('lease')
    if not isinstance(lease, Mapping) or 'role' in lease:
        raise ValueError('training lease contains resource fields; role is fixed')
    kwargs = {
        name: configuration[name]
        for name in ('dependencies', 'python', 'command', 'env', 'triton_cache_manager', 'max_dropped_fraction')
        if name in configuration
    }
    return AxolotlAdapter(LeaseSpec(role=Role.TRAIN, **lease), configuration['version'], **kwargs)


def catalog_entry():
    from multivac_rsi.library_catalog import LibraryEntry

    return LibraryEntry(
        'train',
        'axolotl',
        'axolotl-ai-cloud/axolotl',
        'SFT, LoRA and preference training from config files',
        status='adapter_unverified',
        entrypoint='registered:multivac_rsi.trainers:axolotl',
        notes='YAML/JSON config-driven SFT, LoRA/QLoRA, DPO/ORPO adapter via axolotl.cli.train with parent adapter lineage.',
    )


from multivac_rsi.training_runtime import TrainerRegistration  # noqa: E402

registration = TrainerRegistration(factory=create, catalog_entry_fn=catalog_entry)
