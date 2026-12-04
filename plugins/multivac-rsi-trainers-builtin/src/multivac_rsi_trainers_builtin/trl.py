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

The dataset is a *directory*, not a file, and that is the one thing here that
had to be measured on a real unit rather than read. ``trl.scripts.sft.main``
hands ``dataset_name`` straight to ``datasets.load_dataset``, and ``datasets``
5.1.0 refuses a path to a single data file -- ``FileNotFoundError: Couldn't
find any data file at <path>`` -- whichever extension or name it carries, while
a directory holding that same file loads as one ``train`` split. The first
version of this adapter bound the file, the way the ms-swift adapter has to,
and the smoke trained nothing: it leased an H200, transferred the real 4B
checkpoint, ran the command and died in ``load_dataset`` before the model was
touched (``artifacts/adapter-smoke/trl.json``). So the directory is bound at
the executor's own default path and ``datasets`` infers the ``json`` builder
and the split from what is inside it.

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
import tempfile
from typing import Mapping

from multivac_rsi.candidate import ArtifactRef
from multivac_rsi.compute.lease import LeaseSpec, Role
from multivac_rsi.config_snapshot import freeze_json, thaw_json
from multivac_rsi.training import TrainingCapabilities, TrainingInputError, TrainingPlan


#: Recipe fields the adapter binds; a recipe that sets one is refused.
_MANAGED = ('model_name_or_path', 'dataset_name', 'output_dir', 'push_to_hub')

#: Refused outright. The first reads a dataset of its own instead of the bound
#: one, warning rather than failing, so the verified input would simply go
#: unused. The rest share one property: each changes **what one sample's length
#: is**, or what ``max_length`` means -- and the platform's filter measures the
#: length itself, with this unit's tokenizer and chat template, to decide what
#: is dropped and counted. A field that moves the length without moving the
#: measurement turns "dropped: 0" into a sentence about a different dataset.
#:
#: * ``chat_template_path``: makes TRL tokenize with a template file the
#:   filter did not measure with. (``assistant_only_loss`` IS supported: the
#:   filter measures with a ``{% generation %}`` template or TRL's
#:   ``get_training_chat_template()`` when enabled.)
#: * ``packing``: ``max_length`` becomes the packed chunk length, so the number
#:   the filter compares against stops being one sample's bound.
#: * ``skip_prepare_dataset``: the rows reach the trainer already tokenized, so
#:   what the filter measured and what TRL trains on are no longer the same
#:   thing.
#: * ``eos_token``: TRL appends EOS *before* truncating (non-conversational
#:   rows), so a row measured at exactly ``max_length`` loses its EOS. Narrow --
#:   it needs that one value -- and reachable today, because
#:   ``aisle_color_001_self_weights`` sets ``max_length`` to exactly its floor.
#:   The measurement fix (count +1 on the text and prompt+completion paths) is
#:   the real answer; refusing a *custom* EOS keeps a second variable out of it
#:   meanwhile.
_REFUSED = ('datasets', 'chat_template_path', 'packing',
            'skip_prepare_dataset', 'eos_token', 'chat_template_resolvers')

#: One clause each, so a refusal says which field and why rather than naming a
#: list. An author who set one of these wanted something; the clause is what
#: tells them whether to drop it or to add the measurement it needs.
_REFUSED_WHY = {
    'datasets': 'TRL would ignore the bound dataset input and read this instead, warning '
                'rather than failing, so the verified input would go unread',
    'chat_template_path': 'the samples would be tokenized with a template the filter did not '
                          'measure with',
    'packing': 'max_length becomes the packed chunk length, so it stops being one sample\'s bound',
    'skip_prepare_dataset': 'the rows reach the trainer already tokenized, so what was measured and '
                            'what is trained on are no longer the same thing',
    'eos_token': 'TRL appends EOS before truncating, so a row measured at exactly max_length loses '
                 'its EOS; the filter counts no drop for it',
    'chat_template_resolvers': 'chat template resolvers are fixed by the adapter, not supplied in the recipe',
}

#: Extensions ``datasets`` has a packaged builder for and this adapter checks a
#: record out of. A directory may hold several; the first by name is read.
_DATA_SUFFIXES = ('.jsonl', '.json')

#: Pinned in the plan environment so no code path inside the unit waits on a
#: Hub lookup it cannot complete.
_OFFLINE = {'HF_HUB_OFFLINE': '1'}

#: The platform's own Triton cache manager, shipped to the unit as a frozen
#: input the way multivac_rsi.trainers.pinned_program ships it. A Landlock ABI 1
#: worker refuses a rename between two directories inside the same writable
#: root, and Triton's cache writes into a per-process temp directory and then
#: renames into the cache directory, so a real SFT step on this cluster dies at
#: `OSError: [Errno 18] Invalid cross-device link` inside
#: triton/runtime/cache.py -- after the dataset has loaded and the model is on
#: the device, with the progress bar at 0/6. That is what the trl smoke hit.
_TRITON_COMPAT_REF = 'multivac_rsi/runtime_compat/triton_cache.py'
#: Shipped as ``sitecustomize.py`` in the compat input, so that it runs at the
#: start of every interpreter inside the unit -- including the one
#: ``accelerate`` starts, which is where the training really happens. See its
#: own docstring for the measurement that made this necessary.
_FLA_COMPAT_REF = 'multivac_rsi/runtime_compat/fla_device.py'
#: One directory on ``PYTHONPATH`` carries both compat modules, and it ships on
#: every run rather than only when the Triton cache manager is not native: the
#: fla shim in it has nothing to do with the cache manager, and the process it
#: has to reach is the one ``accelerate`` starts.
#:
#: One input rather than two because the two modules are one ``sitecustomize``
#: and one cache manager, and a stable input list is easier to read in a plan.
#: Two would now work: the training bootstrap substitutes bindings inside an
#: env value (``multivac_rsi.training`` ``expand_env``), so ``'{input:a}:{input:b}'``
#: expands. It does not do that anywhere else, which is why this is the only
#: place a binding stands beside other text.
_COMPAT_INPUT = 'compat'

#: SFTTrainer's own accepted row shapes. ``dataset_text_field`` renames the
#: last one, so the recipe's value is read rather than assumed.
_COMPLETION = ('completion',)

#: Calls TRL's own console-script entry point. ``trl.cli`` is a package with no
#: ``__main__``, so ``python -m trl.cli`` cannot run it, and ``main`` returns
#: the subcommand's status rather than raising, so it has to be propagated.
#:
#: The program opens with one compatibility shim, and arms the one that runs
#: in the process that actually trains.
#:
#: ``trl sft`` does not train here. Read off TRL 1.17.1's own source in the
#: training image on 2026-11-19: ``trl.cli.main`` dispatches to
#: ``TrainingCommand.run``, which calls
#: ``cli.accelerate_launcher.launch_training_script`` ->  accelerate's
#: ``launch_command`` -> ``simple_launcher``, and that is
#: ``subprocess.Popen(cmd, env=current_env)``. So the prelude below patches
#: *this* process, and ``RSI_TRL_FLA_SHIM`` tells the ``sitecustomize`` shipped
#: in the compat input to patch the child, which is the one whose backward pass
#: would otherwise die. Both are idempotent and both leave an existing
#: ``torch.cpu.device`` alone.
#:
#: flash-linear-attention 0.4.1
#: binds ``device_torch_lib = getattr(torch, device)`` *before* its own
#: ``device = 'cuda' if device == 'cpu' else device`` correction runs, so that
#: attribute stays ``torch.cpu``; its ``custom_device_ctx`` then calls
#: ``torch.cpu.device(index)``, and torch 2.10 removed that name while
#: ``torch.cuda.device`` remains. Every backward pass through a
#: gated-delta-rule layer dies with ``AttributeError: module 'torch.cpu' has no
#: attribute 'device'``. Measured on one H200 in the TRL+PEFT image on
#: 2026-11-19: Qwen3.8-27B loads, a LoRA adapter attaches, the dataset decodes,
#: the adapter saves and reloads, and the first training step fails there. The
#: Qwen3.5 family is hybrid -- of 64 layers only 16 are full self-attention and
#: the rest are linear-attention layers through fla -- so this is the main path
#: for that family, not a corner.
#:
#: It lives here rather than in the Triton compat input because that input only
#: ships when ``triton_cache_manager != 'native'`` while this defect is
#: independent of the cache manager, and here it also cannot be shadowed by a
#: ``sitecustomize`` the image happens to carry. An existing
#: ``torch.cpu.device`` is left alone, so a torch that restores the name wins.
#:
#: Delete the shim once the image carries fla newer than 0.4.1 with that
#: binding fixed, or a torch that defines ``torch.cpu.device`` again.
_RUN = '''import os
import sys
os.environ['RSI_TRL_FLA_SHIM'] = '1'
import torch
_cpu = getattr(torch, 'cpu', None)
if _cpu is not None and not hasattr(_cpu, 'device'):
    _cpu.device = torch.cuda.device
from trl.cli import main
sys.exit(main(['sft','--config',sys.argv[1]]))
'''


def _first_record(path: Path):
    with path.open(encoding='utf-8') as stream:
        if path.suffix == '.jsonl':
            line = next((line for line in stream if line.strip()), None)
            return None if line is None else json.loads(line)
        rows = json.load(stream)
    return rows[0] if isinstance(rows, list) and rows else rows


def _data_files(root: Path) -> list[Path]:
    return sorted(path for path in root.iterdir()
                  if path.is_file() and path.suffix in _DATA_SUFFIXES)


def _validate_local_image_entry(raw: object, root: Path, root_res: Path, *, where: str) -> None:
    if isinstance(raw, Mapping):
        ref = None
        for key in ('path', 'image', 'url'):
            val = raw.get(key)
            if isinstance(val, str):
                ref = val
                break
        if ref is None:
            if 'bytes' in raw:
                return
            raise TrainingInputError(where + ' mapping must carry a path, image, or url string')
    elif isinstance(raw, str):
        ref = raw
    else:
        raise TrainingInputError(where + ' must be an image path string or mapping')
    if not ref.strip():
        raise TrainingInputError(where + ' cannot be empty')
    if ref.startswith(('http://', 'https://', 'data:')):
        return
    raw_path = Path(ref)
    if raw_path.is_absolute():
        raise TrainingInputError(where + ' must be a relative path inside the dataset directory, not ' + repr(ref))
    if '..' in raw_path.parts:
        raise TrainingInputError(where + ' escapes the dataset directory: ' + repr(ref))
    if root.is_symlink():
        raise TrainingInputError('dataset root cannot be a symlink')
    cur = root
    for component in raw_path.parts:
        if component in ('', '.'):
            continue
        if component == '..':
            raise TrainingInputError(where + ' escapes the dataset directory: ' + repr(ref))
        cur = cur / component
        if cur.is_symlink():
            raise TrainingInputError(where + ' traverses a symlink inside the dataset directory: ' + repr(ref))
    resolved = cur.resolve()
    if not resolved.is_relative_to(root_res) or resolved == root_res:
        raise TrainingInputError(where + ' resolves outside the dataset directory: ' + repr(ref))
    if not resolved.is_file():
        raise TrainingInputError(where + ' references a missing file: ' + repr(ref))


def _check_inline_image_parts(value: object, root: Path, root_res: Path) -> None:
    if isinstance(value, Mapping):
        is_img = (str(value.get('type') or '').startswith('image')
                  or 'image' in value or 'image_url' in value)
        if is_img:
            for key in ('image', 'path', 'image_url'):
                if value.get(key) is not None:
                    _validate_local_image_entry(value[key], root, root_res, where='inline image')
        for child in value.values():
            if isinstance(child, (list, tuple, Mapping)):
                _check_inline_image_parts(child, root, root_res)
    elif isinstance(value, (list, tuple)):
        for item in value:
            if isinstance(item, (list, tuple, Mapping)):
                _check_inline_image_parts(item, root, root_res)


def _check_local_dataset(root: Path, text_field: str) -> None:
    """Refuse a dataset SFTTrainer cannot read before a unit is leased."""
    files = _data_files(root)
    if not files:
        raise TrainingInputError(
            'the data directory must hold at least one ' + ' or '.join(_DATA_SUFFIXES)
            + ' file; datasets.load_dataset infers its builder and its split from what is '
            'inside the directory, and refuses a path to a single file')
    try:
        record = _first_record(files[0])
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise TrainingInputError('dataset ' + files[0].name
                                 + ' must be JSON or JSON Lines, one JSON object per record') from None
    if not isinstance(record, Mapping):
        raise TrainingInputError('the dataset file must hold at least one JSON object record')
    has_shape = (
        'messages' in record
        or ('prompt' in record and any(column in record for column in _COMPLETION))
        or text_field in record
    )
    if not has_shape:
        raise TrainingInputError(
            'dataset records satisfy none of the shapes TRL recognizes: a messages field; '
            'or prompt with ' + ', '.join(_COMPLETION) + '; or the language-modelling column '
            + repr(text_field) + ' that dataset_text_field names')
    root_res = root.resolve()
    if 'images' in record and record['images'] is not None:
        images = record['images']
        if not isinstance(images, list):
            raise TrainingInputError('dataset record images field must be a list of image paths or mappings')
        for item in images:
            _validate_local_image_entry(item, root, root_res, where='images entry')
    if 'image' in record and record['image'] is not None:
        _validate_local_image_entry(record['image'], root, root_res, where='image entry')
    for field_name in ('messages', 'prompt', 'completion', text_field):
        if field_name in record:
            _check_inline_image_parts(record[field_name], root, root_res)


@dataclass(frozen=True)
class TrlSftAdapter:
    lease: LeaseSpec
    version: str
    dependencies: Mapping[str,str] = field(default_factory=dict)
    python: str = 'python3'
    command: tuple[str,...] | None = None
    env: Mapping[str,str] = field(default_factory=dict)
    triton_cache_manager: str = 'native'
    #: How much of the dataset may be dropped for not fitting the recipe's
    #: ``max_length`` before the job refuses to train. Zero -- any drop at all
    #: is a refusal -- because a recipe whose sequence length is derived from
    #: what the evaluation allows should have nothing to drop, so a drop is a
    #: fact about the submitted data rather than routine trimming.
    #: What a sample that does not fit the sequence length means for the
    #: job: ``0.0`` refuses it, anything higher drops that fraction and
    #: continues. ``None`` is "the configuration has not said", which is
    #: refused rather than resolved -- see ``_length_filter``.
    max_dropped_fraction: float | None = None

    def __post_init__(self):
        if self.triton_cache_manager not in ('native','same_directory'):
            raise ValueError('triton_cache_manager must be native or same_directory')
        if self.max_dropped_fraction is not None:
            if (type(self.max_dropped_fraction) not in (int,float)
                    or not 0.0<=float(self.max_dropped_fraction)<=1.0):
                raise ValueError('max_dropped_fraction is a fraction between 0 and 1')
            object.__setattr__(self,'max_dropped_fraction',float(self.max_dropped_fraction))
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

    @property
    def plan_env(self):
        # The compat input ships unconditionally, because the fla shim in it has
        # nothing to do with the Triton cache manager: it is on PYTHONPATH so
        # that its ``sitecustomize`` runs in the process accelerate starts.
        #
        # So every run of this adapter now sets PYTHONPATH, including the ones
        # that used to leave it alone. The bootstrap updates a copy of the
        # unit's environment, so this *replaces* a PYTHONPATH the image set for
        # itself rather than adding to it. An image that needs its own entries
        # has to say so in the configuration's env, which is then kept behind
        # ours.
        configured = str(thaw_json(self.env).get('PYTHONPATH') or '').strip()
        # Ours first: the sitecustomize in it has to be the one ``site`` finds,
        # and it chains to whatever other one is further along the path.
        compat = '{input:'+_COMPAT_INPUT+'}'
        environment = {**thaw_json(self.env),
                       'PYTHONPATH':compat if not configured else compat+':'+configured}
        if self.triton_cache_manager != 'native':
            # Same mechanism as the pinned-program adapter: the compat module
            # travels as a frozen input and publishes every Triton cache artifact
            # in one directory, so no rename crosses a directory boundary.
            environment['TRITON_CACHE_MANAGER'] = 'triton_same_directory:SameDirectoryFileCacheManager'
        return freeze_json(environment)

    @property
    def input_names(self):
        return {'model','data','recipe',_COMPAT_INPUT}

    def capabilities(self):
        # `trl sft` only. TRL's DPO, GRPO, KTO, RLOO and reward trainers are
        # separate subcommands with their own configuration dataclasses, and
        # the library lock imported them without running one.
        return TrainingCapabilities('trl',frozenset({'sft'}),candidate_kinds=frozenset({'weights','final_model'}),
            input_contract={'model':{'type':'directory','format':'huggingface-full-model'},
                'data':{'type':'directory','format':'json-lines',
                    'required_files':'at least one .jsonl or .json file; datasets.load_dataset '
                                     'refuses a path to a single data file and reads a directory',
                    'records':'one of: a messages field; or prompt with completion; or the column '
                              'dataset_text_field names, which defaults to text',
                    'multimodal':'vision-language rows may carry top-level images (list of relative '
                                 'paths or image mappings) or image (single relative path/mapping) '
                                 'paired with {"type": "image"} placeholders in messages or '
                                 'prompt/completion, or inline {"type": "image", "image": "<rel_path>"} '
                                 'parts; sibling image directories such as images/ are carried into '
                                 'the filtered dataset and measured via the vision processor against '
                                 'max_length',
                    'split':'a directory of data files loads as one train split, so '
                            'dataset_train_split must stay train',
                    'documentation':'https://huggingface.co/docs/trl/en/dataset_formats'},
                'managed_recipe_fields':list(_MANAGED),
                'refused_recipe_fields':list(_REFUSED),
                'recipe':{'peft':'use_peft selects a LoRA run; get_peft_config reads it',
                    'assistant_only_loss':'boolean; when true, length filtering measures with a '
                                          '{% generation %} training chat template via the tokenizer '
                                          'or trl.trainer.sft_trainer.get_training_chat_template',
                    'evaluation':'eval_strategy other than no needs a test split this one file cannot carry'},
                'environment':dict(_OFFLINE),
                'triton_cache':self.triton_cache_manager,
                'output':{'location':'the root of the output directory, from trainer.save_model',
                    'format':'huggingface-full-model unless use_peft is set, otherwise a PEFT adapter'}})

    def _text_field(self,recipe):
        value=recipe.get('dataset_text_field','text')
        if not isinstance(value,str) or not value:
            raise TrainingInputError('dataset_text_field must be a column name')
        return value

    def _output_is_full_model(self,recipe):
        return not bool(recipe.get('use_peft'))

    def _length_filter(self,recipe):
        """The sequence-length filter this recipe implies, or None.

        A recipe with no ``max_length`` states no sequence length, and there is
        then nothing to measure a sample against: SFTTrainer's own default
        applies and this adapter does not guess at it. A recipe that does state
        one gets every row measured with the unit's tokenizer and chat template
        before the trainer starts.
        """
        if 'max_length' not in recipe:
            # Refused, not defaulted. "SFTTrainer's own default applies" is a
            # true sentence about a configuration that trains with silent
            # truncation, which is the thing this filter exists to prevent --
            # so a recipe that leaves the length to the library is the one
            # configuration that most needs to be stopped, not the one that
            # needs no filter. Every committed trl path states it already.
            raise TrainingInputError(
                'a trl recipe has to state max_length: without it SFTTrainer truncates at its '
                'own default, truncation removes the end of the sequence, which is the part '
                'being learned, and nothing in the run reports it')
        value=recipe['max_length']
        if type(value) is not int or value<=0:
            # Stated but unusable. 65536.0 is a number in JSON and not a
            # sequence length, and the old behaviour here -- no filter, no
            # complaint -- meant a recipe that looked as if it bounded its
            # samples was trained with TRL's silent truncation instead. A
            # configuration error, refused where configurations are read.
            raise TrainingInputError(
                'max_length states this recipe\'s sequence length, so it must be a positive '
                'integer; ' + repr(value) + ' leaves the trainer truncating at its own default '
                'with nothing measuring the samples against it')
        if self.max_dropped_fraction is None:
            # The two answers are not interchangeable and the platform cannot
            # pick between them. 0.0 fails the job on the first sample that
            # does not fit: right when a drop means the submission is
            # malformed. A positive fraction drops those samples, counts them
            # in the receipt and trains on the rest: right when a drop is
            # expected and the remainder is still the dataset. Defaulting to
            # either one answers a question about this run's data that only its
            # configuration knows, and the old default (0.0) quietly answered
            # "fail" on every committed path while what was asked for was
            # "drop and count".
            raise TrainingInputError(
                'this trl configuration states max_length ' + str(value) + ' but not '
                'max_dropped_fraction, so it has not said what a sample that does not fit '
                'means: 0.0 refuses the job, a positive fraction drops that share of the '
                'samples, counts them in the receipt and trains on the rest')
        if 'assistant_only_loss' in recipe and type(recipe['assistant_only_loss']) is not bool:
            raise TrainingInputError('assistant_only_loss must be a boolean')
        spec = {'dataset_input':'data','tokenizer_input':'model','max_length':value,
                'text_field':self._text_field(recipe),
                'max_dropped_fraction':self.max_dropped_fraction}
        if recipe.get('assistant_only_loss') is True:
            spec['assistant_only_loss'] = True
            spec['chat_template_resolvers'] = [
                'trl.trainer.sft_trainer:get_training_chat_template',
                'trl:get_training_chat_template',
            ]
        return spec

    def prepare(self,*,model: ArtifactRef,data: ArtifactRef,recipe: Mapping[str,object],artifacts):
        if not isinstance(model,ArtifactRef) or not model.is_dir:
            raise ValueError('TRL requires a model directory artifact')
        if not isinstance(data,ArtifactRef) or not data.is_dir:
            raise TrainingInputError('TRL takes a dataset directory, not a single file: '
                                     'datasets.load_dataset refuses a path to one data file')
        artifacts.resolve(model)
        if not isinstance(recipe,Mapping):raise ValueError('TRL recipe must be an object')
        prepared=thaw_json(freeze_json(recipe))
        if set(prepared)&set(_MANAGED):raise TrainingInputError('model, dataset, output and hub fields are bound by the adapter')
        refused=sorted(set(prepared)&set(_REFUSED))
        if refused:
            raise TrainingInputError(
                'this trl recipe sets '+', '.join(refused)+', which this adapter refuses: '
                +'; '.join(_REFUSED_WHY[name] for name in refused)
                +'. Refused rather than ignored: the platform measures every sample against '
                 'max_length with this unit\'s tokenizer and chat template to decide what is '
                 'dropped and counted, so a field that moves a sample\'s length without moving '
                 'that measurement turns the drop count into a statement about another dataset')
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
        inputs={'model':model,'data':data,'recipe':ref}
        with tempfile.TemporaryDirectory() as staging:
            compat=Path(staging)/_COMPAT_INPUT
            compat.mkdir()
            # ``site`` imports this by name at the start of every interpreter
            # in the unit; it chains to the image's own sitecustomize and only
            # touches torch when the program armed it.
            from multivac_rsi.plugin_trees import package_file
            (compat/'sitecustomize.py').write_bytes(package_file(_FLA_COMPAT_REF).read_bytes())
            if self.triton_cache_manager != 'native':
                (compat/'triton_same_directory.py').write_bytes(package_file(_TRITON_COMPAT_REF).read_bytes())
            inputs[_COMPAT_INPUT]=artifacts.add_path(compat,_COMPAT_INPUT)
        return TrainingPlan('trl','sft',inputs,self.command,self.lease,
            json_inputs=('recipe',),python=self.python,env=self.plan_env,dependencies=self.dependencies,
            length_filter=self._length_filter(prepared),
            metadata={'recipe_sha256':ref.sha256,
                      'output_format':'hf-full-model' if self._output_is_full_model(prepared) else 'peft-adapter'})

    def validate_plan(self,plan,*,artifacts):
        if not isinstance(plan,TrainingPlan) or plan.adapter!=self.capabilities().name or plan.algorithm not in self.capabilities().algorithms:
            raise ValueError('training plan differs from the selected TRL adapter')
        if (plan.lease!=self.lease or plan.command!=self.command or dict(plan.dependencies)!=dict(self.dependencies)
                or plan.python!=self.python or dict(plan.env)!=dict(self.plan_env) or plan.json_inputs!=('recipe',) or plan.output_subdir
                or plan.input_paths or plan.output_path!='/job/training/output'
                or plan.output_type!='directory'):
            raise ValueError('training execution differs from the selected environment')
        # A subset rather than an exact set: the contract tests inject one more
        # frozen input to put a stubbed library on PYTHONPATH, which is how
        # every training adapter here is exercised on a real lease.
        if (not self.input_names<=set(plan.inputs) or not plan.inputs['model'].is_dir
                or not plan.inputs['data'].is_dir):
            raise ValueError('training plan lacks its bound model, dataset directory, recipe '
                             'or Triton compatibility module')
        body=json.loads(artifacts.read_text(plan.inputs['recipe']))
        if not isinstance(body,dict):raise ValueError('training recipe must be an object')
        expected={'model_name_or_path':'{input:model}','dataset_name':'{input:data}',
                  'output_dir':'{output}','push_to_hub':False}
        if any(type(body.get(key)) is not type(value) or body.get(key)!=value for key,value in expected.items()):
            raise ValueError('training recipe managed paths or flags were rebound')
        if set(body)&set(_REFUSED) or 'env' in body:
            raise ValueError('training recipe reintroduced a refused field')
        if thaw_json(plan.length_filter) != self._length_filter(body):
            raise ValueError('training sequence-length filter differs from the selected environment')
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


def create(configuration: Mapping[str, object]) -> TrlSftAdapter:
    allowed = {
        "adapter", "lease", "version", "dependencies", "python", "command", "env",
        "required_algorithms", "triton_cache_manager", "max_dropped_fraction",
    }
    if set(configuration) - allowed:
        raise ValueError("unknown TRL configuration fields")
    lease = configuration.get("lease")
    if not isinstance(lease, Mapping) or "role" in lease:
        raise ValueError("training lease contains resource fields; role is fixed")
    kwargs = {
        name: configuration[name]
        for name in ("dependencies", "python", "command", "env", "triton_cache_manager", "max_dropped_fraction")
        if name in configuration
    }
    return TrlSftAdapter(LeaseSpec(role=Role.TRAIN, **lease), configuration["version"], **kwargs)


def catalog_entry():
    from multivac_rsi.library_catalog import LibraryEntry

    return (
    LibraryEntry("train", "trl", "huggingface/trl",
                 "post-training components: SFT, DPO, GRPO",
                 status="smoke_verified", entrypoint="registered:multivac_rsi.trainers:trl",
                 notes="1.17.1 locked to 54 hashed wheels against python@sha256:78387bc3 with"
                       " torch==2.9.1+cpu; an SFTTrainer run with no network at all took a"
                       " 134,515,008-parameter model through twelve supervised steps, loss"
                       " 5.1235 to 2.2891 and token accuracy 0.41 to 0.64 in 17.55s"
                       " (docs/evidence/2026-10-31-library-locks.json)"
                       ". Image built and pushed by digest to the operator's own repository on"
                       " 2026-10-31, and prepare read every one of its package versions back out"
                       " of the pushed image before accepting it"
                       " (docs/evidence/2026-10-31-framework-images-pushed.json); still no platform"
                       " adapter, so no run configuration can select it by name"
                       " An adapter now exists, multivac_rsi.trainers.trl:TrlSftAdapter, registered in default_training_r"
                       "egistry beside llamafactory and ms-swift and built to the same contract, because TRL takes t"
                       "he same kind of input: trl sft --config <file> is a real entry point, TrlParser reads the fi"
                       "le with yaml.safe_load and spreads its keys over the four dataclasses the sft script takes, "
                       "so the recipe is one flat document the adapter writes and binds. It binds model_name_or_path"
                       ", dataset_name, output_dir and push_to_hub, pins HF_HUB_OFFLINE in the plan environment, and"
                       " refuses three things that are TRL own: the DatasetMixtureConfig datasets field, because mai"
                       "n prefers it over dataset_name and only warns, so a recipe that set it would train on a Hub "
                       "mixture while the hash-verified dataset input went unread; a recipe env key, because TrlPars"
                       "er pops env and exports every key in it; and a dataset_train_split other than train, because"
                       " one data file loads as a single split. validate_result reads the output root rather than a "
                       "checkpoint directory, because main ends with trainer.save_model(output_dir). tests/test_trl_"
                       "training.py covers it, 24 tests on real CPU leases with the library stubbed."
                       " On 2026-11-04 the adapter itself ran end to end on one H200 through the real platform path:"
                       " scripts/adapter_smoke_platform.py built the compute backend from the site profile, registered "
                       "the checkpoint and the dataset directory as artifacts, called adapter.prepare and then adapt"
                       "er.train with the training service out of host.agent_context(), so the lease, the confined t"
                       "ransfer, the frozen training bootstrap, the output download and the release are all the plat"
                       "form's own (artifacts/adapter-smoke/trl.json, job adpsmoke-trl-20261104-132919-dabd36-601522"
                       "89). The checkpoint is Qwen3-4B-Instruct-2507, 8,060,896,487 bytes, sha256 2c2a34fc, the sam"
                       "e one the ms-swift smoke used. exit 0, the lease released and terminal, 328.6s wall for the "
                       "whole stage, and TRL's own report is six steps in a 2.824s train_runtime at 2.125 steps/s wi"
                       "th train_loss 4.873. The collected output is at the ROOT of the output directory, not in a c"
                       "heckpoint directory, because trl.scripts.sft.main ends with trainer.save_model(output_dir): "
                       "adapter_config.json naming peft 0.21.2, lora_alpha 16, r 8 over q/k/v/o, beside a 23,631,240"
                       "-byte adapter_model.safetensors of 288 tensors and 5,898,240 parameters -- a rank-8 LoRA ove"
                       "r 36 layers, which is what the recipe asked for and what validate_result required. The loss "
                       "over those six steps goes 4.741, 4.378, 4.775, 3.782, 5.544, 6.018: that is noise on 24 rows"
                       ", not learning, exactly as ms-swift's own six steps were. Two defects had to be fixed first "
                       "and neither could have been found without a real run, because the contract tests stub the li"
                       "brary. The dataset was bound as one JSON Lines file, the way ms-swift has to have it, and da"
                       "tasets 5.1.0 refuses a path to a single data file -- all four combinations were then measure"
                       "d in the image: a file path fails and a directory holding that same file loads as one train "
                       "split, under either name -- so the first attempt leased a card, transferred 8 GB of checkpoi"
                       "nt and died in load_dataset before the model was touched. The second attempt got the model o"
                       "nto the device and the progress bar to 0/6 and died in triton/runtime/cache.py with Invalid "
                       "cross-device link, the Landlock ABI 1 rename behaviour this platform already carries a fix f"
                       "or; the adapter now takes the same triton_cache_manager option pinned_program has. What one "
                       "run does not show is most of why TRL would be chosen: DPO, GRPO, KTO, RLOO and the reward tr"
                       "ainer are separate subcommands with their own configuration dataclasses and none was run, th"
                       "ere is no multi-device or deepspeed path here, the 2026-10-31 CPU image and its torch 2.9.1+"
                       "cpu were not what ran -- this is a new GPU-base image that also had to pull numpy to 2.5.4, "
                       "because trl's pyarrow 26.0.1 checks for numpy>=2.0 at import and the base carries 1.26.4 -- "
                       "and no inference adapter here consumes a PEFT adapter directory yet, so the candidate this p"
                       "roduces cannot be fed to one.")
    )


from multivac_rsi.training_runtime import TrainerRegistration  # noqa: E402

registration = TrainerRegistration(factory=create, catalog_entry_fn=catalog_entry)
