"""LlamaFactory recipe adapter; dependencies belong in the selected image.

``finetuning_type`` selects what the output is. ``full`` writes a whole
checkpoint. ``lora`` writes a PEFT adapter -- ``adapter_config.json`` plus
``adapter_model.safetensors`` -- and nothing else, which is what a run that
iterates a fixed base model promotes between generations.

A LoRA run may also continue from an adapter it is given, through
LlamaFactory's own ``adapter_name_or_path``. The platform does not invent a
path for it: the recipe names a bound training input
(``{input:<asset>}``), so the adapter travels as a digest-verified asset like
every other input, and an empty value means "train from the bare base". That
is how one configuration serves generation 0, which has no parent adapter, and
generation k+1, which continues from generation k's.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Mapping

from multivac_rsi.candidate import ArtifactRef
from multivac_rsi.compute.lease import LeaseSpec, Role
from multivac_rsi.config_snapshot import freeze_json, thaw_json
from multivac_rsi.training import TrainingCapabilities, TrainingInputError, TrainingPlan

import re

#: What each tuning type's output is, in the plan metadata every reader uses.
_OUTPUT_FORMATS={'full':'hf-full-model','lora':'peft-adapter'}

#: A recipe value that names one of the plan's own bound inputs.
_INPUT_REF=re.compile(r'\{input:[A-Za-z0-9][A-Za-z0-9_-]{0,63}\}')


def _without_empty_lineage(recipe):
    """A recipe without an adapter field that names nothing."""
    return {key:value for key,value in recipe.items() if not (key==_ADAPTER_FIELD and not value)}


def _tuning_of(plan,path):
    """Which output contract a result is held to.

    The plan says it, because the recipe that ran is what decides; a caller
    that has no plan to hand falls back to what the output itself looks like,
    which is the same question asked less precisely.
    """
    if plan is not None:
        return dict(plan.metadata).get('finetuning_type','full')
    return 'lora' if (Path(path)/'adapter_config.json').is_file() else 'full'


# LlamaFactory's default column names per formatting.
_DEFAULT_COLUMNS={'alpaca':('instruction','output'),'sharegpt':('conversations',)}

#: The tuning types this adapter has a validated output contract for.
_FINETUNING_TYPES=('full','lora')

#: LlamaFactory's own field for the adapter a run continues from. The platform
#: binds it to a training input rather than to a filesystem path.
_ADAPTER_FIELD='adapter_name_or_path'


def _first_record(path:Path):
    with path.open(encoding='utf-8') as stream:
        if path.suffix=='.jsonl':
            line=next((line for line in stream if line.strip()),None)
            return None if line is None else json.loads(line)
        rows=json.load(stream)
    return rows[0] if isinstance(rows,list) and rows else None


def _check_local_dataset(root:Path,name:str,entry)->None:
    """Refuse an entry LlamaFactory cannot load before a GPU is leased."""
    if not isinstance(entry,Mapping) or not isinstance(entry.get('file_name'),str) or not entry['file_name']:
        raise TrainingInputError(f'dataset_info.json entry {name!r} must be an object with "file_name", '
                                 'a file in the data directory')
    relative=Path(entry['file_name'])
    if relative.is_absolute() or '..' in relative.parts or not (root/relative).is_file():
        raise TrainingInputError(f'dataset_info.json entry {name!r} file_name {entry["file_name"]!r} '
                                 'is not a file in the data directory')
    formatting=entry.get('formatting','alpaca')
    if formatting not in _DEFAULT_COLUMNS:
        raise TrainingInputError(f'dataset_info.json entry {name!r} formatting must be alpaca or sharegpt')
    columns=entry.get('columns',{})
    if not isinstance(columns,Mapping):
        raise TrainingInputError(f'dataset_info.json entry {name!r} columns must be an object')
    if formatting=='alpaca':
        required=(columns.get('prompt','instruction'),columns.get('response','output'))
    else:
        required=(columns.get('messages','conversations'),)
    try:
        record=_first_record(root/relative)
    except (UnicodeDecodeError,json.JSONDecodeError):
        raise TrainingInputError(f'dataset {name!r} file must be JSON or JSON Lines') from None
    if not isinstance(record,Mapping):
        raise TrainingInputError(f'dataset {name!r} file must hold at least one JSON object record')
    absent=[column for column in required if column not in record]
    if absent:
        raise TrainingInputError(f'dataset {name!r} records lack the {formatting} columns '+', '.join(map(repr,absent))
                                 +'; rename the fields or map them with "columns" in dataset_info.json')

@dataclass(frozen=True)
class LlamaFactoryAdapter:
    lease: LeaseSpec
    version: str
    dependencies: Mapping[str,str] = field(default_factory=dict)
    python: str = 'python3'
    command: tuple[str,...] | None = None
    env: Mapping[str,str] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.version,str) or not self.version.strip():raise ValueError('LlamaFactory version must be pinned')
        if not isinstance(self.lease,LeaseSpec) or self.lease.role is not Role.TRAIN:raise ValueError('LlamaFactory requires a TRAIN resource request')
        pins=dict(self.dependencies)
        if 'llamafactory' in pins and pins['llamafactory']!=self.version:raise ValueError('LlamaFactory version declarations conflict')
        pins['llamafactory']=self.version
        object.__setattr__(self,'dependencies',freeze_json(pins))
        object.__setattr__(self,'env',freeze_json(self.env))
        object.__setattr__(self,'command',tuple(self.command) if self.command is not None else
                           (self.python,'-m','llamafactory.cli','train','{config:recipe}'))
        if '{config:recipe}' not in self.command:raise ValueError('LlamaFactory command must bind the prepared recipe')

    def capabilities(self):
        # Full fine-tuning and LoRA, each with its own validated output
        # contract. Async restoration is still not advertised.
        return TrainingCapabilities('llamafactory',frozenset({'sft','dpo'}),candidate_kinds=frozenset({'weights','final_model'}),
            input_contract={'model':{'type':'directory','format':'huggingface-full-model'},
                'data':{'type':'directory','required_files':['dataset_info.json'],
                    'registry':'recipe.dataset names must exist in dataset_info.json',
                    'documentation':'https://llamafactory.readthedocs.io/en/latest/getting_started/data_preparation.html'},
                'managed_recipe_fields':['model_name_or_path','dataset_dir','output_dir','do_train','overwrite_output_dir'],
                'recipe':{'finetuning_type':'full writes a checkpoint; lora writes a PEFT adapter',
                    _ADAPTER_FIELD:'a LoRA run continues from the adapter this bound input holds, '
                                   'written as {input:<training asset>}; empty trains from the base model'},
                'output':{'finetuning_type':list(_FINETUNING_TYPES),
                    'format':{'full':'huggingface-full-model','lora':'peft-adapter'}}})

    def prepare(self,*,model: ArtifactRef,data: ArtifactRef,recipe: Mapping[str,object],artifacts):
        if not isinstance(model,ArtifactRef) or not model.is_dir or not isinstance(data,ArtifactRef) or not data.is_dir:
            raise ValueError('LlamaFactory requires model and dataset directory artifacts')
        artifacts.resolve(model);dataset=Path(artifacts.resolve(data))
        info=dataset/'dataset_info.json'
        if not info.is_file():raise TrainingInputError('the data directory must include dataset_info.json')
        if not isinstance(recipe,Mapping):raise ValueError('LlamaFactory recipe must be an object')
        prepared=thaw_json(freeze_json(recipe))
        managed={'model_name_or_path','dataset_dir','output_dir','do_train','overwrite_output_dir'}
        if set(prepared)&managed:raise TrainingInputError('model, data and output paths are bound by the adapter')
        algorithm=prepared.get('stage')
        if not isinstance(algorithm,str) or algorithm not in self.capabilities().algorithms:raise ValueError('LlamaFactory algorithm is not declared')
        tuning=prepared.get('finetuning_type')
        if tuning not in _FINETUNING_TYPES:
            raise ValueError('LlamaFactory finetuning_type must be '+' or '.join(_FINETUNING_TYPES))
        lineage=prepared.get(_ADAPTER_FIELD)
        if lineage is not None:
            if not isinstance(lineage,str):
                raise TrainingInputError(_ADAPTER_FIELD+' must name a bound training input')
            if not lineage:
                # An empty value is a generation with nothing to continue from.
                prepared.pop(_ADAPTER_FIELD)
            elif tuning!='lora':
                raise TrainingInputError(_ADAPTER_FIELD+' continues a LoRA run; finetuning_type must be lora')
            elif not _INPUT_REF.fullmatch(lineage):
                raise TrainingInputError(_ADAPTER_FIELD+' must be written as {input:<training asset>}, so the '
                                        'adapter travels as a digest-verified training input')
        names=prepared.get('dataset')
        if not isinstance(names,str) or not names.strip():raise TrainingInputError('recipe dataset names are required')
        try:declared=json.loads(info.read_text(encoding='utf-8'))
        except (UnicodeDecodeError,json.JSONDecodeError):raise TrainingInputError('dataset_info.json must be a JSON object') from None
        if not isinstance(declared,dict):raise TrainingInputError('dataset_info.json must be a JSON object')
        missing=[name.strip() for name in names.split(',') if name.strip() not in declared]
        if missing:
            raise TrainingInputError('dataset_info.json must have a top-level entry for each recipe dataset; missing: '
                                     +', '.join(missing))
        for name in (name.strip() for name in names.split(',') if name.strip()):
            _check_local_dataset(dataset,name,declared[name])
        prepared.update({'model_name_or_path':'{input:model}','dataset_dir':'{input:data}',
                         'output_dir':'{output}','do_train':True,'overwrite_output_dir':False})
        document=json.dumps(prepared,ensure_ascii=False,allow_nan=False)
        ref=artifacts.add_text(document,'llamafactory_recipe.json')
        return TrainingPlan('llamafactory',algorithm,{'model':model,'data':data,'recipe':ref},self.command,self.lease,
            json_inputs=('recipe',),python=self.python,env=self.env,dependencies=self.dependencies,
            metadata={'recipe_sha256':ref.sha256,'output_format':_OUTPUT_FORMATS[tuning],
                      'finetuning_type':tuning,'adapter_input':prepared.get(_ADAPTER_FIELD)})

    def validate_plan(self,plan,*,artifacts):
        if not isinstance(plan,TrainingPlan) or plan.adapter!=self.capabilities().name or plan.algorithm not in self.capabilities().algorithms:
            raise ValueError('training plan differs from the selected LlamaFactory adapter')
        if (plan.lease!=self.lease or plan.command!=self.command or dict(plan.dependencies)!=dict(self.dependencies)
                or plan.python!=self.python or dict(plan.env)!=dict(self.env) or plan.json_inputs!=('recipe',) or plan.output_subdir
                or plan.input_paths or plan.output_path!='/job/training/output' or plan.output_type!='directory'):
            raise ValueError('training execution differs from the selected environment')
        if not {'model','data','recipe'}<=set(plan.inputs) or not plan.inputs['model'].is_dir or not plan.inputs['data'].is_dir:
            raise ValueError('training plan lacks its bound model, dataset or recipe')
        body=json.loads(artifacts.read_text(plan.inputs['recipe']))
        if not isinstance(body,dict):raise ValueError('training recipe must be an object')
        expected={'model_name_or_path':'{input:model}','dataset_dir':'{input:data}',
                  'output_dir':'{output}','do_train':True,'overwrite_output_dir':False}
        if any(type(body.get(key)) is not type(value) or body.get(key)!=value for key,value in expected.items()):
            raise ValueError('training recipe managed paths or flags were rebound')
        tuning=body.get('finetuning_type')
        if body.get('stage')!=plan.algorithm or tuning not in _FINETUNING_TYPES or (
                plan.metadata.get('output_format')!=_OUTPUT_FORMATS[tuning]):
            raise ValueError('training recipe differs from declared algorithm or output format')
        lineage=body.get(_ADAPTER_FIELD)
        if lineage is not None and (tuning!='lora' or not _INPUT_REF.fullmatch(str(lineage))
                                    or str(lineage)[len('{input:'):-1] not in plan.inputs):
            raise ValueError('training recipe continues from an adapter that is not a bound input')
        if plan.metadata.get('adapter_input')!=lineage:
            raise ValueError('training plan and recipe disagree about the adapter it continues from')
        registry=json.loads((Path(artifacts.resolve(plan.inputs['data']))/'dataset_info.json').read_text(encoding='utf-8'))
        names=body.get('dataset')
        if not isinstance(names,str) or not names.strip() or not isinstance(registry,dict) or any(name.strip() not in registry for name in names.split(',')):
            raise ValueError('training recipe datasets differ from the frozen registry')
    def validate_result(self,result,*,artifacts,plan=None):
        if result.ok:
            path=Path(artifacts.resolve(result.candidate.artifacts[0]))
            if _tuning_of(plan,path)=='lora':
                if not (path/'adapter_config.json').is_file() or not any(
                        item.is_file() and item.stat().st_size>0
                        for item in [*path.glob('adapter_model.safetensors'),*path.glob('adapter_model.bin')]):
                    raise ValueError('LlamaFactory LoRA output is not a PEFT adapter: adapter_config.json '
                                     'and adapter weights are written at the root of the output directory')
                if any(path.glob('model*.safetensors')) or any(path.glob('pytorch_model*.bin')):
                    raise ValueError('LlamaFactory LoRA output also holds full weights')
            else:
                weights=[*path.glob('model*.safetensors'),*path.glob('pytorch_model*.bin')]
                if not (path/'config.json').is_file() or not any(item.is_file() and item.stat().st_size>0 for item in weights):
                    raise ValueError('LlamaFactory output is not a full model checkpoint')
        return result

    def validate_authorized_recipe(self,plan,expected,*,artifacts):
        recipe=json.loads(artifacts.read_text(plan.inputs['recipe']))
        managed={'model_name_or_path','dataset_dir','output_dir','do_train','overwrite_output_dir'}
        # An empty "continue from this adapter" is dropped before the recipe is
        # written, so an authorized recipe that states one is the same recipe.
        if _without_empty_lineage({key:value for key,value in recipe.items() if key not in managed})!=_without_empty_lineage(expected):
            raise ValueError('running training recipe differs from authorized changes')

    def train(self,plan,*,service,artifacts,parent=None):
        self.validate_plan(plan,artifacts=artifacts)
        return self.validate_result(service.run_plan(plan,parent=parent),artifacts=artifacts,plan=plan)

    def collect(self,plan,*,service,artifacts,lease,request_id,parent=None):
        self.validate_plan(plan,artifacts=artifacts)
        return self.validate_result(service.collect_plan(plan,lease,request_id,parent=parent),
                                    artifacts=artifacts,plan=plan)


def create(configuration: Mapping[str, object]) -> LlamaFactoryAdapter:
    allowed = {"adapter", "lease", "version", "dependencies", "python", "command", "env", "required_algorithms"}
    if set(configuration) - allowed:
        raise ValueError("unknown LlamaFactory configuration fields")
    lease = configuration.get("lease")
    if not isinstance(lease, Mapping) or "role" in lease:
        raise ValueError("training lease contains resource fields; role is fixed")
    kwargs = {name: configuration[name] for name in ("dependencies", "python", "command", "env") if name in configuration}
    return LlamaFactoryAdapter(LeaseSpec(role=Role.TRAIN, **lease), configuration["version"], **kwargs)


def catalog_entry():
    from multivac_rsi.library_catalog import LibraryEntry

    return (
    LibraryEntry("train", "llamafactory", "hiyouga/LLaMA-Factory",
                 "configured SFT, LoRA and preference alignment",
                 status="implemented", entrypoint="registered:multivac_rsi.trainers:llamafactory",
                 notes="0.9.3 image prepared from the pinned ROLL base with 24 hash-locked wheels; "
                       "one SFT step on a tiny offline model verified")
    )


from multivac_rsi.training_runtime import TrainerRegistration  # noqa: E402

registration = TrainerRegistration(factory=create, catalog_entry_fn=catalog_entry)
