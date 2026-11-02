"""ms-swift SFT recipe adapter; dependencies belong in the selected image.

The shape is the LlamaFactory adapter's, because ms-swift takes the same kind
of input: ``swift sft <config.json>`` is a real entry point -- ``swift.cli.main``
reads a first positional argument ending in ``.json`` and turns every key into
``--key value`` before dispatching -- so the recipe is one JSON document the
adapter writes and binds, not an argument vector assembled per request.

Three things are ms-swift's own and are checked here rather than discovered on
a GPU.

The dataset is a *file*, not a directory. ms-swift does accept a directory, but
by that path it hands the directory to ``datasets.load_dataset`` and renames
any ``dataset_infos.json`` it finds inside it, which mutates a verified input
and would fail the executor's own post-run identity check. A single JSON Lines
file is also the path the library lock measured. The adapter binds it at
``/job/training/inputs/dataset.jsonl``, with that extension, because ms-swift
decides how to read a local dataset from its suffix.

What counts as a usable row is ms-swift's decision, not a guess:
``AutoPreprocessor`` picks ``MessagesPreprocessor`` when a row has
``conversation``, ``conversations`` or ``messages``, ``AlpacaPreprocessor``
when it has both ``instruction`` and ``input``, and otherwise
``ResponsePreprocessor``, which needs one of its query keys and one of its
response keys. ``_check_local_dataset`` refuses a first record that satisfies
none of those, before a unit is leased.

``add_version`` is managed. Left at its default, ms-swift appends a
``v<n>-<timestamp>`` directory to ``output_dir``, so the checkpoint would land
at a path chosen by a clock; the adapter pins it to ``false`` and the
checkpoint is ``<output>/checkpoint-<step>``. ``validate_result`` reads that
back, and which files it requires there follows ``tuner_type``: a full
fine-tune writes a model, and every other tuner writes a PEFT adapter.

The command is not ``swift sft`` on its own, and that is the fourth thing
ms-swift's own behaviour forces. Every time it saves, ms-swift points
``<output_dir>/last-checkpoint`` at the checkpoint it just wrote, with no
argument to turn it off (``swift/trainers/mixin.py`` calls
``_update_last_checkpoint_symlink`` from ``_save_checkpoint`` unconditionally;
``create_checkpoint_symlink`` is a different, additional feature). A unit
cannot hand a link back: the confined download tars the output tree and
refuses any member that is not a regular file or a directory, so an
``ms_swift`` run that had trained for its six steps and written its adapter
lost the whole output to ``artifact download cannot contain unsafe members``.
So the configured command is ``python -c <prelude> {output} {config:recipe}``:
the prelude runs ``swift.cli.main sft`` on that recipe, then removes any
symlink under the output and says which, and exits with the training
command's own status. The link points at a sibling inside the tree and
carries nothing the tree does not already carry, so removing it loses no
evidence -- ``validate_result`` finds the checkpoint by sorting the directory
either way. A configuration that supplies its own ``command`` takes that
responsibility back along with it.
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
_MANAGED = ('model', 'dataset', 'output_dir', 'add_version')

#: Where the dataset is bound. The suffix is load-bearing: ms-swift reads a
#: local dataset according to its extension.
_DATASET_PATH = '/job/training/inputs/dataset.jsonl'

#: ms-swift's own AutoPreprocessor decision, in the order it applies it.
_MESSAGE_COLUMNS = ('conversation', 'conversations', 'messages')
_QUERY_COLUMNS = ('query', 'prompt', 'input', 'instruction', 'question', 'problem')
_RESPONSE_COLUMNS = ('response', 'answer', 'output', 'targets', 'target', 'answer_key',
                     'answers', 'solution', 'text', 'completion', 'content')


#: Runs the SFT command, then takes the links out of the output. ``{output}``
#: and ``{config:recipe}`` are bound by the training bootstrap, which
#: substitutes only whole argv elements, so both are passed as their own.
_RUN = '''import os,pathlib,subprocess,sys
output=pathlib.Path(sys.argv[1]);recipe=sys.argv[2]
output.mkdir(parents=True,exist_ok=True)
code=subprocess.run([sys.executable,'-m','swift.cli.main','sft',recipe],check=False).returncode
for base,directories,files in os.walk(output,followlinks=False):
    for name in directories+files:
        path=pathlib.Path(base,name)
        if path.is_symlink():
            print('removed output link '+str(path.relative_to(output)),flush=True);path.unlink()
sys.exit(code)
'''


def _first_record(path: Path):
    with path.open(encoding='utf-8') as stream:
        line = next((line for line in stream if line.strip()), None)
    return None if line is None else json.loads(line)


def _check_local_dataset(path: Path) -> None:
    """Refuse a dataset ms-swift cannot preprocess before a GPU is leased."""
    try:
        record = _first_record(path)
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise TrainingInputError('the dataset file must be JSON Lines, one JSON object per line') from None
    if not isinstance(record, Mapping):
        raise TrainingInputError('the dataset file must hold at least one JSON object record')
    if any(column in record for column in _MESSAGE_COLUMNS):
        return
    if 'instruction' in record and 'input' in record:
        return
    if any(column in record for column in _QUERY_COLUMNS) and any(column in record for column in _RESPONSE_COLUMNS):
        return
    raise TrainingInputError(
        'dataset records satisfy none of the three shapes ms-swift recognizes: a '
        + ' / '.join(_MESSAGE_COLUMNS) + ' field; or both instruction and input; or one of '
        + ', '.join(_QUERY_COLUMNS) + ' with one of ' + ', '.join(_RESPONSE_COLUMNS))


@dataclass(frozen=True)
class MsSwiftAdapter:
    #: Configuration fields beyond the fixed ones (rsiplat.adapter_plugins).
    CONFIGURATION_FIELDS = ('dependencies', 'python', 'command', 'env')

    lease: LeaseSpec
    version: str
    dependencies: Mapping[str,str] = field(default_factory=dict)
    python: str = 'python3'
    command: tuple[str,...] | None = None
    env: Mapping[str,str] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.version,str) or not self.version.strip():raise ValueError('ms-swift version must be pinned')
        if not isinstance(self.lease,LeaseSpec) or self.lease.role is not Role.TRAIN:raise ValueError('ms-swift requires a TRAIN resource request')
        pins=dict(self.dependencies)
        # The distribution is ms-swift; the import name is swift.
        if 'ms-swift' in pins and pins['ms-swift']!=self.version:raise ValueError('ms-swift version declarations conflict')
        pins['ms-swift']=self.version
        object.__setattr__(self,'dependencies',freeze_json(pins))
        object.__setattr__(self,'env',freeze_json(self.env))
        object.__setattr__(self,'command',tuple(self.command) if self.command is not None else
                           (self.python,'-c',_RUN,'{output}','{config:recipe}'))
        if '{config:recipe}' not in self.command:raise ValueError('ms-swift command must bind the prepared recipe')

    def capabilities(self):
        # `swift sft` only. ms-swift's preference and RL trainers are a
        # different route (`swift rlhf`), and none of them has been run here.
        return TrainingCapabilities('ms_swift',frozenset({'sft'}),candidate_kinds=frozenset({'weights','final_model'}),
            input_contract={'model':{'type':'directory','format':'huggingface-full-model'},
                'data':{'type':'file','format':'json-lines',
                    'records':'one of: a conversation/conversations/messages field; or both instruction and '
                              'input; or one query column with one response column',
                    'documentation':'https://swift.readthedocs.io/en/latest/Customization/Custom-dataset.html'},
                'managed_recipe_fields':list(_MANAGED),
                'recipe':{'tuner':'tuner_type selects the tuner; 4.6.0 removed train_type',
                    'naming':'model_type and template usually have to be named: ms-swift refuses to guess them '
                             'for a checkpoint it cannot match by directory name',
                    'validation':'split_dataset_ratio carves a validation split out of the one dataset file'},
                'output':{'checkpoint':'<output>/checkpoint-<step>',
                    'format':'huggingface-full-model when tuner_type is full, otherwise a PEFT adapter'}})

    def _output_is_full_model(self,recipe):
        return recipe.get('tuner_type')=='full'

    def prepare(self,*,model: ArtifactRef,data: ArtifactRef,recipe: Mapping[str,object],artifacts):
        if not isinstance(model,ArtifactRef) or not model.is_dir:
            raise ValueError('ms-swift requires a model directory artifact')
        if not isinstance(data,ArtifactRef) or data.is_dir:
            raise TrainingInputError('ms-swift takes one JSON Lines dataset file, not a directory')
        artifacts.resolve(model)
        if not isinstance(recipe,Mapping):raise ValueError('ms-swift recipe must be an object')
        prepared=thaw_json(freeze_json(recipe))
        if set(prepared)&set(_MANAGED):raise TrainingInputError('model, dataset, output and versioning paths are bound by the adapter')
        _check_local_dataset(Path(artifacts.resolve(data)))
        prepared.update({'model':'{input:model}','dataset':'{input:data}','output_dir':'{output}','add_version':False})
        document=json.dumps(prepared,ensure_ascii=False,allow_nan=False)
        ref=artifacts.add_text(document,'ms_swift_recipe.json')
        return TrainingPlan('ms_swift','sft',{'model':model,'data':data,'recipe':ref},self.command,self.lease,
            json_inputs=('recipe',),python=self.python,env=self.env,dependencies=self.dependencies,
            input_paths={'data':_DATASET_PATH},
            metadata={'recipe_sha256':ref.sha256,
                      'output_format':'hf-full-model' if self._output_is_full_model(prepared) else 'peft-adapter'})

    def validate_plan(self,plan,*,artifacts):
        if not isinstance(plan,TrainingPlan) or plan.adapter!=self.capabilities().name or plan.algorithm not in self.capabilities().algorithms:
            raise ValueError('training plan differs from the selected ms-swift adapter')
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
        expected={'model':'{input:model}','dataset':'{input:data}','output_dir':'{output}','add_version':False}
        if any(type(body.get(key)) is not type(value) or body.get(key)!=value for key,value in expected.items()):
            raise ValueError('training recipe managed paths or flags were rebound')
        if plan.metadata.get('output_format')!=('hf-full-model' if self._output_is_full_model(body) else 'peft-adapter'):
            raise ValueError('training recipe tuner differs from the declared output format')

    def validate_result(self,result,*,artifacts):
        if result.ok:
            root=Path(artifacts.resolve(result.candidate.artifacts[0]))
            body=None
            # args.json is ms-swift's own record of what it ran, written beside
            # the checkpoints; the tuner it names is what decides the shape.
            arguments=root/'args.json'
            if arguments.is_file():
                try:body=json.loads(arguments.read_text(encoding='utf-8'))
                except (UnicodeDecodeError,json.JSONDecodeError):body=None
            checkpoints=sorted(path for path in root.glob('checkpoint-*') if path.is_dir())
            if not checkpoints:
                raise ValueError('ms-swift output has no checkpoint-<step> directory')
            saved=checkpoints[-1]
            if isinstance(body,dict) and self._output_is_full_model(body):
                weights=[*saved.glob('model*.safetensors'),*saved.glob('pytorch_model*.bin')]
                if not (saved/'config.json').is_file() or not any(item.is_file() and item.stat().st_size>0 for item in weights):
                    raise ValueError('ms-swift full fine-tune output is not a model checkpoint')
            else:
                weights=[*saved.glob('adapter_model.safetensors'),*saved.glob('adapter_model.bin')]
                if not (saved/'adapter_config.json').is_file() or not any(item.is_file() and item.stat().st_size>0 for item in weights):
                    raise ValueError('ms-swift output is not a tuner checkpoint')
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
