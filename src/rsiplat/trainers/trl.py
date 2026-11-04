"""TRL SFT recipe adapter; dependencies belong in the selected image.

The shape is the ms-swift adapter's, because TRL takes the same kind of input:
``trl sft --config <file>`` is a real entry point. ``trl.cli:main`` is the
distribution's only console script, it dispatches to ``trl.scripts.sft``, and
``TrlParser.parse_args_and_config`` pops ``--config``, reads the file with
``yaml.safe_load`` and spreads its keys across the four dataclasses the script
takes.

The command calls that entry point through ``python -c`` rather than
``python -m trl.cli``, because ``trl.cli`` is a package with no ``__main__``:
``python -m trl.cli`` fails with "is a package and cannot be directly
executed". The console script ``trl`` would work, but its path is the image's
to choose, and the plan already carries the interpreter. So the prelude
imports ``trl.cli.main`` and exits with what it returns -- ``main`` returns an
int, and dropping it would turn a failed subcommand into exit 0.

``TrlParser.parse_args_and_config`` pops ``--config``, reads the file with
``yaml.safe_load`` and spreads its keys across the four dataclasses the script
takes (``ScriptArguments``, ``SFTConfig``, ``ModelConfig``,
``DatasetMixtureConfig``). So the recipe is one flat document the adapter
writes and binds, not an argument vector assembled per request.

The document the platform writes is JSON, and that is not a mismatch: JSON is
a subset of YAML, so ``yaml.safe_load`` accepts what the training bootstrap's
``json_inputs`` path expansion produces. Using the bootstrap's own expansion is
the point -- ``{input:model}``, ``{input:data}`` and ``{output}`` are rebound
inside the unit, where the real paths exist, rather than guessed here.

Five things are TRL's own and are checked here rather than discovered on a
leased unit.

The dataset is a *file*, not a directory, and it is bound with a ``.jsonl``
suffix. ``trl.scripts.sft.main`` hands ``dataset_name`` straight to
``datasets.load_dataset``, which picks its builder from the path's extension;
by a directory path it would infer a dataset repository instead. One JSON Lines
file is also the shape the library lock measured.

``datasets`` -- ``DatasetMixtureConfig``'s field, not the distribution -- is
refused. When it is set, ``main`` calls ``get_dataset`` and ignores
``dataset_name`` entirely, with a warning rather than an error, so a recipe
that set it would train on a mixture resolved from the Hub while the bound,
hash-verified dataset input went unread.

What counts as a usable row is TRL's decision, not a guess. ``SFTTrainer``
accepts a conversational row (``messages``, or ``prompt`` with ``completion``),
a prompt-completion row, or a plain-text row under ``dataset_text_field``,
which defaults to ``text``. ``_check_local_dataset`` refuses a first record
that satisfies none of those, before a unit is leased.

``push_to_hub`` is managed to false. It is the one SFTConfig field whose
default behaviour reaches the network from inside the unit, after training has
already succeeded, and a unit has no credentials for it.

``HF_HUB_OFFLINE`` is pinned to ``1`` in the plan environment, for the same
reason and one step earlier: ``datasets.load_dataset`` and
``from_pretrained`` both fall back to a Hub lookup when a local path does not
resolve the way they expect, and a unit with no egress waits out its timeout
instead of failing with the real reason. A configuration that sets it to
anything else is a conflict and is refused rather than silently overridden.

The output is at the root of ``{output}``, not in ``checkpoint-<step>``:
``main`` ends with ``trainer.save_model(training_args.output_dir)``.
``validate_result`` reads that back, and which files it requires follows
whether the recipe asked for PEFT -- ``get_peft_config(model_args)`` returns a
LoRA configuration only when ``use_peft`` is set, and a PEFT run saves an
adapter where a full fine-tune saves a model. Any ``checkpoint-<step>``
directory the Trainer's own save schedule also wrote is left alone; it is
inside the collected tree either way.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Mapping

from rsiplat.candidate import ArtifactRef
from rsiplat.compute.lease import LeaseSpec, Role
from rsiplat.config_snapshot import freeze_json, thaw_json
from rsiplat.training import TrainingCapabilities, TrainingInputError, TrainingPlan


#: Recipe fields the adapter binds; a recipe that sets one is refused.
_MANAGED = ('model_name_or_path', 'dataset_name', 'output_dir', 'push_to_hub')

#: Refused outright: TRL reads this instead of the bound dataset, and warns
#: rather than failing, so the verified input would simply go unused.
_REFUSED = ('datasets',)

#: Where the dataset is bound. The suffix is load-bearing: datasets.load_dataset
#: selects its builder from the extension.
_DATASET_PATH = '/job/training/inputs/dataset.jsonl'

#: Pinned in the plan environment so no code path inside the unit waits on a
#: Hub lookup it cannot complete.
_OFFLINE = {'HF_HUB_OFFLINE': '1'}

#: SFTTrainer's own accepted row shapes. ``dataset_text_field`` renames the
#: last one, so the recipe's value is read rather than assumed.
_COMPLETION = ('completion',)

#: Calls TRL's own console-script entry point. ``trl.cli`` is a package with no
#: ``__main__``, so ``python -m trl.cli`` cannot run it, and ``main`` returns
#: the subcommand's status rather than raising, so it has to be propagated.
_RUN = '''import sys
from trl.cli import main
sys.exit(main(['sft','--config',sys.argv[1]]))
'''


def _first_record(path: Path):
    with path.open(encoding='utf-8') as stream:
        line = next((line for line in stream if line.strip()), None)
    return None if line is None else json.loads(line)


def _check_local_dataset(path: Path, text_field: str) -> None:
    """Refuse a dataset SFTTrainer cannot read before a unit is leased."""
    try:
        record = _first_record(path)
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise TrainingInputError('the dataset file must be JSON Lines, one JSON object per line') from None
    if not isinstance(record, Mapping):
        raise TrainingInputError('the dataset file must hold at least one JSON object record')
    if 'messages' in record:
        return
    if 'prompt' in record and any(column in record for column in _COMPLETION):
        return
    if text_field in record:
        return
    raise TrainingInputError(
        'dataset records satisfy none of the shapes TRL recognizes: a messages field; '
        'or prompt with ' + ', '.join(_COMPLETION) + '; or the language-modelling column '
        + repr(text_field) + ' that dataset_text_field names')


@dataclass(frozen=True)
class TrlSftAdapter:
    lease: LeaseSpec
    version: str
    dependencies: Mapping[str,str] = field(default_factory=dict)
    python: str = 'python3'
    command: tuple[str,...] | None = None
    env: Mapping[str,str] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.version,str) or not self.version.strip():raise ValueError('TRL version must be pinned')
        if not isinstance(self.lease,LeaseSpec) or self.lease.role is not Role.TRAIN:raise ValueError('TRL requires a TRAIN resource request')
        pins=dict(self.dependencies)
        if 'trl' in pins and pins['trl']!=self.version:raise ValueError('TRL version declarations conflict')
        pins['trl']=self.version
        object.__setattr__(self,'dependencies',freeze_json(pins))
        environment=dict(self.env)
        for name,value in _OFFLINE.items():
            if environment.get(name,value)!=value:
                raise ValueError('TRL pins '+name+'='+value+' so no path inside the unit waits on a Hub lookup')
            environment[name]=value
        object.__setattr__(self,'env',freeze_json(environment))
        object.__setattr__(self,'command',tuple(self.command) if self.command is not None else
                           (self.python,'-c',_RUN,'{config:recipe}'))
        if '{config:recipe}' not in self.command:raise ValueError('TRL command must bind the prepared recipe')

    def capabilities(self):
        # `trl sft` only. TRL's DPO, GRPO, KTO, RLOO and reward trainers are
        # separate subcommands with their own configuration dataclasses, and
        # the library lock imported them without running one.
        return TrainingCapabilities('trl',frozenset({'sft'}),candidate_kinds=frozenset({'weights','final_model'}),
            input_contract={'model':{'type':'directory','format':'huggingface-full-model'},
                'data':{'type':'file','format':'json-lines',
                    'records':'one of: a messages field; or prompt with completion; or the column '
                              'dataset_text_field names, which defaults to text',
                    'split':'datasets.load_dataset on one data file yields a single train split, so '
                            'dataset_train_split must stay train',
                    'documentation':'https://huggingface.co/docs/trl/en/dataset_formats'},
                'managed_recipe_fields':list(_MANAGED),
                'refused_recipe_fields':list(_REFUSED),
                'recipe':{'peft':'use_peft selects a LoRA run; get_peft_config reads it',
                    'evaluation':'eval_strategy other than no needs a test split this one file cannot carry'},
                'environment':dict(_OFFLINE),
                'output':{'location':'the root of the output directory, from trainer.save_model',
                    'format':'huggingface-full-model unless use_peft is set, otherwise a PEFT adapter'}})

    def _text_field(self,recipe):
        value=recipe.get('dataset_text_field','text')
        if not isinstance(value,str) or not value:
            raise TrainingInputError('dataset_text_field must be a column name')
        return value

    def _output_is_full_model(self,recipe):
        return not bool(recipe.get('use_peft'))

    def prepare(self,*,model: ArtifactRef,data: ArtifactRef,recipe: Mapping[str,object],artifacts):
        if not isinstance(model,ArtifactRef) or not model.is_dir:
            raise ValueError('TRL requires a model directory artifact')
        if not isinstance(data,ArtifactRef) or data.is_dir:
            raise TrainingInputError('TRL takes one JSON Lines dataset file, not a directory')
        artifacts.resolve(model)
        if not isinstance(recipe,Mapping):raise ValueError('TRL recipe must be an object')
        prepared=thaw_json(freeze_json(recipe))
        if set(prepared)&set(_MANAGED):raise TrainingInputError('model, dataset, output and hub fields are bound by the adapter')
        if set(prepared)&set(_REFUSED):
            raise TrainingInputError('the datasets field makes TRL ignore the bound dataset input; '
                                     'name the rows in the dataset file instead')
        # TrlParser pops `env` from the config and exports every key in it, so
        # a recipe could otherwise set environment the plan never declared.
        if 'env' in prepared:
            raise TrainingInputError("TRL's config reader exports the recipe's env keys into the "
                                     'training process; declare environment in the adapter '
                                     'configuration, where the plan records it')
        split=prepared.get('dataset_train_split','train')
        if split!='train':
            raise TrainingInputError('one dataset file loads as a single train split, so '
                                     'dataset_train_split cannot be '+repr(split))
        _check_local_dataset(Path(artifacts.resolve(data)),self._text_field(prepared))
        prepared.update({'model_name_or_path':'{input:model}','dataset_name':'{input:data}',
                         'output_dir':'{output}','push_to_hub':False})
        document=json.dumps(prepared,ensure_ascii=False,allow_nan=False)
        ref=artifacts.add_text(document,'trl_recipe.json')
        return TrainingPlan('trl','sft',{'model':model,'data':data,'recipe':ref},self.command,self.lease,
            json_inputs=('recipe',),python=self.python,env=self.env,dependencies=self.dependencies,
            input_paths={'data':_DATASET_PATH},
            metadata={'recipe_sha256':ref.sha256,
                      'output_format':'hf-full-model' if self._output_is_full_model(prepared) else 'peft-adapter'})

    def validate_plan(self,plan,*,artifacts):
        if not isinstance(plan,TrainingPlan) or plan.adapter!=self.capabilities().name or plan.algorithm not in self.capabilities().algorithms:
            raise ValueError('training plan differs from the selected TRL adapter')
        if (plan.lease!=self.lease or plan.command!=self.command or dict(plan.dependencies)!=dict(self.dependencies)
                or plan.python!=self.python or dict(plan.env)!=dict(self.env) or plan.json_inputs!=('recipe',) or plan.output_subdir
                or dict(plan.input_paths)!={'data':_DATASET_PATH} or plan.output_path!='/job/training/output'
                or plan.output_type!='directory'):
            raise ValueError('training execution differs from the selected environment')
        if (not {'model','data','recipe'}<=set(plan.inputs) or not plan.inputs['model'].is_dir
                or plan.inputs['data'].is_dir):
            raise ValueError('training plan lacks its bound model, dataset file or recipe')
        body=json.loads(artifacts.read_text(plan.inputs['recipe']))
        if not isinstance(body,dict):raise ValueError('training recipe must be an object')
        expected={'model_name_or_path':'{input:model}','dataset_name':'{input:data}',
                  'output_dir':'{output}','push_to_hub':False}
        if any(type(body.get(key)) is not type(value) or body.get(key)!=value for key,value in expected.items()):
            raise ValueError('training recipe managed paths or flags were rebound')
        if set(body)&set(_REFUSED) or 'env' in body:
            raise ValueError('training recipe reintroduced a refused field')
        if plan.metadata.get('output_format')!=('hf-full-model' if self._output_is_full_model(body) else 'peft-adapter'):
            raise ValueError('training recipe PEFT selection differs from the declared output format')

    def validate_result(self,result,*,artifacts):
        if result.ok:
            root=Path(artifacts.resolve(result.candidate.artifacts[0]))
            peft=(root/'adapter_config.json').is_file()
            if peft:
                weights=[*root.glob('adapter_model.safetensors'),*root.glob('adapter_model.bin')]
                if not any(item.is_file() and item.stat().st_size>0 for item in weights):
                    raise ValueError('TRL PEFT output has an adapter_config.json and no adapter weights')
            else:
                weights=[*root.glob('model*.safetensors'),*root.glob('pytorch_model*.bin')]
                if not (root/'config.json').is_file() or not any(item.is_file() and item.stat().st_size>0 for item in weights):
                    raise ValueError('TRL output is not a saved model: trainer.save_model writes '
                                     'config.json and weights at the root of the output directory')
        return result

    def validate_authorized_recipe(self,plan,expected,*,artifacts):
        recipe=json.loads(artifacts.read_text(plan.inputs['recipe']))
        if {key:value for key,value in recipe.items() if key not in _MANAGED}!=expected:
            raise ValueError('running training recipe differs from authorized changes')

    def train(self,plan,*,service,artifacts,parent=None):
        self.validate_plan(plan,artifacts=artifacts)
        return self.validate_result(service.run_plan(plan,parent=parent),artifacts=artifacts)

    def collect(self,plan,*,service,artifacts,lease,request_id,parent=None):
        self.validate_plan(plan,artifacts=artifacts)
        return self.validate_result(service.collect_plan(plan,lease,request_id,parent=parent),artifacts=artifacts)
