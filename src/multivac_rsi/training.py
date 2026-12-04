"""Library-independent, immutable training plans and adapter contracts."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import math
import inspect
from typing import Any, Mapping, Protocol
import re
from pathlib import PurePosixPath
from types import MappingProxyType

from multivac_rsi.candidate import ArtifactRef
from multivac_rsi.compute.lease import LeaseSpec, Role
from multivac_rsi.config_snapshot import freeze_json, thaw_json
from multivac_rsi import legacy_identifiers


def _training_path(value):
    if not isinstance(value,str) or any(char in value for char in ('\\','\x00','\n','\r')):
        raise ValueError('training paths must be canonical directories inside /job')
    path=PurePosixPath(value)
    if not value.startswith('/job/') or str(path)!=value or '..' in path.parts:
        raise ValueError('training paths must be canonical paths inside /job')
    return path


class TrainingInputError(ValueError):
    """The Agent's data or recipe does not satisfy the adapter input contract.

    Messages describe only the Agent's own submission, so the training service
    returns them to the Agent; other adapter failures stay Host-private.
    """


@dataclass(frozen=True)
class TrainingCapabilities:
    name: str
    algorithms: frozenset[str]
    asynchronous: bool = False
    resume_running: bool = False
    candidate_kinds: frozenset[str] = frozenset({'weights'})
    input_contract: Mapping[str,object] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.input_contract,Mapping):raise ValueError('training input contract must be an object')
        object.__setattr__(self,'input_contract',freeze_json(self.input_contract))
        if not isinstance(self.name,str) or not self.name.strip():raise ValueError('training adapter name is required')
        if isinstance(self.algorithms,str) or not self.algorithms or any(not isinstance(name,str) or not name.strip() for name in self.algorithms):
            raise ValueError('training algorithms must be a nonempty collection of names')
        object.__setattr__(self,'algorithms',frozenset(self.algorithms))
        if isinstance(self.candidate_kinds,str) or not self.candidate_kinds or any(not isinstance(name,str) or not name.strip() for name in self.candidate_kinds):
            raise ValueError('training candidate kinds must be a nonempty collection of names')
        object.__setattr__(self,'candidate_kinds',frozenset(self.candidate_kinds))
        if type(self.asynchronous) is not bool or type(self.resume_running) is not bool:
            raise ValueError('training lifecycle flags must be boolean')


@dataclass(frozen=True)
class TrainingPlan:
    adapter: str
    algorithm: str
    inputs: Mapping[str,ArtifactRef]
    command: tuple[str,...]
    lease: LeaseSpec
    json_inputs: tuple[str,...] = ()
    python: str = 'python3'
    env: Mapping[str,str] = field(default_factory=dict)
    dependencies: Mapping[str,str] = field(default_factory=dict)
    metadata: Mapping[str,object] = field(default_factory=dict)
    output_subdir: str = ''
    input_paths: Mapping[str,str] = field(default_factory=dict)
    output_path: str = '/job/training/output'
    output_type: str = 'directory'
    #: Optional. When present, the bootstrap measures every dataset row with
    #: the unit's own tokenizer and chat template before the trainer starts,
    #: drops the rows that do not fit the trainer's sequence length -- rather
    #: than letting it truncate them, which removes the end of a sequence --
    #: and records the count. Absent, nothing is measured and nothing changes,
    #: which is every adapter that does not declare it.
    #:
    #: ``{'dataset_input': name, 'tokenizer_input': name, 'max_length': int,
    #: 'text_field': str, 'max_dropped_fraction': float}``.
    #:
    #: **Declaring it is the adapter's duty, not the platform's.** The platform
    #: cannot derive it: the recipe key that states a sequence length is part
    #: of each library's own vocabulary -- ``max_length`` in one library,
    #: ``cutoff_len`` in another, and so on -- and a platform that guessed
    #: at which key meant it would either miss one or refuse a recipe for
    #: naming a field it knows nothing about. So an adapter whose recipe
    #: vocabulary states a sequence length is the thing that must declare this,
    #: and an adapter that does not declare it leaves its samples unmeasured.
    #: Nothing here binds ``max_length`` to a serving context either: most runs
    #: serve nothing, and where both exist the relation belongs to that
    #: evaluation's own configuration and tests.
    length_filter: Mapping[str,object] | None = None
    executor_sha256: str = field(init=False)

    def __post_init__(self):
        if self.output_subdir:
            from multivac_rsi.workspace_inputs import workspace_relative
            if str(workspace_relative(self.output_subdir))!=self.output_subdir:
                raise ValueError('training output_subdir must be a canonical relative path')
        elif not isinstance(self.output_subdir,str):raise ValueError('training output_subdir must be a string')
        for name in ('adapter','algorithm','python'):
            if not isinstance(getattr(self,name),str) or not getattr(self,name).strip():raise ValueError(name+' is required')
        if not isinstance(self.lease,LeaseSpec) or self.lease.role is not Role.TRAIN:
            raise ValueError('training plan must use a typed TRAIN lease')
        if (any(type(getattr(self.lease,name)) is not int for name in ('timeout_s','gpu','mem_gb','disk_gb'))
                or type(self.lease.cpu) not in (int,float) or not math.isfinite(self.lease.cpu)
                or not isinstance(self.lease.image,str) or not self.lease.image.strip()):
            raise ValueError('training resources must have valid numeric types')
        if not isinstance(self.inputs,Mapping) or not self.inputs:
            raise ValueError('training inputs must be named artifact references')
        for name,ref in self.inputs.items():
            if not isinstance(name,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}',name) or not isinstance(ref,ArtifactRef):
                raise ValueError('training inputs require safe names and typed references')
            if (not isinstance(ref.id,str) or not ref.id or not isinstance(ref.sha256,str)
                    or not re.fullmatch(r'[a-f0-9]{64}',ref.sha256) or type(ref.size_bytes) is not int
                    or ref.size_bytes<0 or type(ref.is_dir) is not bool):
                raise ValueError('training artifact reference fields are invalid')
        if not isinstance(self.input_paths,Mapping) or not set(self.input_paths)<=set(self.inputs):
            raise ValueError('training input paths must select declared inputs')
        if not isinstance(self.output_type,str) or self.output_type not in {'directory','file'}:
            raise ValueError('training output type must be directory or file')
        paths=[_training_path(self.input_paths.get(name,'/job/training/inputs/'+name)) for name in self.inputs]
        paths.append(_training_path(self.output_path))
        reserved=[PurePosixPath('/job/training/request.json'),PurePosixPath('/job/training/config'),
                  PurePosixPath(_FILTERED_DIR),PurePosixPath(_FILTER_NOTE)]
        def overlaps(first,second):return first==second or first in second.parents or second in first.parents
        if (any(overlaps(first,second) for index,first in enumerate(paths) for second in paths[index+1:])
            or any(overlaps(path,guard) for path in paths for guard in reserved)):
            raise ValueError('training input/output paths overlap each other or executor control files')
        object.__setattr__(self,'input_paths',freeze_json(self.input_paths))
        if isinstance(self.command,str) or not self.command or any(not isinstance(item,str) or not item for item in self.command):
            raise ValueError('training command must be a nonempty argv sequence')
        if isinstance(self.json_inputs,str) or len(set(self.json_inputs))!=len(self.json_inputs) or any(name not in self.inputs or self.inputs[name].is_dir for name in self.json_inputs):
            raise ValueError('json_inputs must select distinct file inputs')
        for name in ('env','dependencies'):
            value=getattr(self,name)
            if not isinstance(value,Mapping) or any(not isinstance(key,str) or not key.strip() or not isinstance(item,str)
                    or name=='dependencies' and not item.strip() for key,item in value.items()):
                raise ValueError(name+' must map names to explicit strings')
            object.__setattr__(self,name,freeze_json(value))
        object.__setattr__(self,'inputs',MappingProxyType(dict(self.inputs)))
        object.__setattr__(self,'command',tuple(self.command))
        object.__setattr__(self,'json_inputs',tuple(self.json_inputs))
        if not isinstance(self.metadata,Mapping):raise ValueError('training metadata must be an object')
        object.__setattr__(self,'metadata',freeze_json(self.metadata))
        if self.length_filter is not None:
            spec=self.length_filter
            if not isinstance(spec,Mapping) or set(spec)-_FILTER_FIELDS or not _FILTER_REQUIRED<=set(spec):
                raise ValueError('training length_filter takes '+', '.join(sorted(_FILTER_FIELDS)))
            for name in ('dataset_input','tokenizer_input'):
                if spec[name] not in self.inputs or not self.inputs[spec[name]].is_dir:
                    raise ValueError('training length_filter must name declared directory inputs')
            if type(spec['max_length']) is not int or spec['max_length']<=0:
                raise ValueError('training length_filter max_length must be a positive integer')
            fraction=spec.get('max_dropped_fraction')
            if fraction is None:
                raise ValueError('training length_filter must state max_dropped_fraction')
            if type(fraction) not in (int,float) or not math.isfinite(fraction) or not 0.0<=fraction<=1.0:
                raise ValueError('training length_filter max_dropped_fraction is a fraction')
            if 'text_field' in spec and (not isinstance(spec['text_field'],str) or not spec['text_field'].strip()):
                raise ValueError('training length_filter text_field must be a column name')
            if 'assistant_only_loss' in spec and type(spec['assistant_only_loss']) is not bool:
                raise ValueError('training length_filter assistant_only_loss must be a boolean')
            if 'chat_template_resolvers' in spec:
                _validate_chat_template_resolvers(spec['chat_template_resolvers'])
            object.__setattr__(self,'length_filter',freeze_json(spec))
        object.__setattr__(self,'executor_sha256',hashlib.sha256(TRAINING_BOOTSTRAP.encode()).hexdigest())
        json.dumps(self.to_dict(),allow_nan=False)

    def input_refs(self):return dict(self.inputs)

    def input_path(self,name):return self.input_paths.get(name,'/job/training/inputs/'+name)

    @property
    def output_artifact_path(self):return self.output_path+('/'+self.output_subdir if self.output_subdir else '')

    def to_dict(self):
        lease=asdict(self.lease);lease['role']=self.lease.role.value
        return {'schema_version':'multivac_rsi.training_plan.v3','adapter':self.adapter,'algorithm':self.algorithm,
            'inputs':{key:asdict(value) for key,value in self.inputs.items()},'command':list(self.command),'lease':lease,'json_inputs':list(self.json_inputs),
            'python':self.python,'env':thaw_json(self.env),'dependencies':thaw_json(self.dependencies),
            'metadata':thaw_json(self.metadata),'output_subdir':self.output_subdir,'executor_sha256':self.executor_sha256,
            'input_paths':thaw_json(self.input_paths),'output_path':self.output_path,'output_type':self.output_type,
            'length_filter':thaw_json(self.length_filter) if self.length_filter is not None else None}

    @property
    def sha256(self):
        return hashlib.sha256(json.dumps(self.to_dict(),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

    @classmethod
    def from_dict(cls,value):
        required={'schema_version','adapter','algorithm','inputs','command','lease','json_inputs','python','env','dependencies','metadata','output_subdir','executor_sha256','input_paths','output_path','output_type'}
        # ``length_filter`` is optional in a retained plan rather than
        # required: a plan written before it existed is still a plan of this
        # shape, and it is already refused one line further down by its
        # executor digest, which is the one reason that needs explaining.
        if (not isinstance(value,Mapping) or set(value)-{'length_filter'}!=required
                or legacy_identifiers.current(value['schema_version'])!='multivac_rsi.training_plan.v3'):
            raise ValueError('retained training plan schema differs')
        lease=dict(value['lease']);lease['role']=Role(lease['role'])
        plan=cls(adapter=value['adapter'],algorithm=value['algorithm'],
            inputs={name:ArtifactRef(**ref) for name,ref in value['inputs'].items()},command=tuple(value['command']),
            lease=LeaseSpec(**lease),json_inputs=tuple(value['json_inputs']),python=value['python'],env=value['env'],
            dependencies=value['dependencies'],metadata=value['metadata'],output_subdir=value['output_subdir'],
            input_paths=value['input_paths'],output_path=value['output_path'],output_type=value['output_type'],
            length_filter=value.get('length_filter'))
        if plan.executor_sha256!=value['executor_sha256']:raise ValueError('retained training executor differs')
        return plan


class TrainingAdapter(Protocol):
    def capabilities(self) -> TrainingCapabilities: ...
    def prepare(self, *, model: ArtifactRef, data: ArtifactRef, recipe: Mapping[str,object], artifacts: object) -> TrainingPlan: ...
    def train(self, plan: TrainingPlan, *, service: object, artifacts: object, parent: object | None = None) -> object: ...


def _pointer(value):
    if (not isinstance(value,str) or not value.startswith('/') or value=='/'
            or re.search(r'~(?![01])',value) or any(not token for token in value[1:].split('/'))):
        raise ValueError('recipe fields must use nonempty canonical JSON pointers')
    return tuple(token.replace('~1','/').replace('~0','~') for token in value[1:].split('/'))


@dataclass(frozen=True)
class TrainingRecipePolicy:
    """Startup authority, independent of the trainer's parameter vocabulary."""
    base_recipe: Mapping[str,object]
    mutable_fields: tuple[str,...] = ()

    def __post_init__(self):
        if not isinstance(self.base_recipe,Mapping):raise ValueError('base recipe must be an object')
        if (not isinstance(self.mutable_fields,(list,tuple)) or any(not isinstance(item,str) for item in self.mutable_fields)
                or len(set(self.mutable_fields))!=len(self.mutable_fields)):
            raise ValueError('mutable recipe fields must be a distinct list')
        for pointer in self.mutable_fields:_pointer(pointer)
        object.__setattr__(self,'base_recipe',freeze_json(self.base_recipe))
        object.__setattr__(self,'mutable_fields',tuple(self.mutable_fields))
        json.dumps(thaw_json(self.base_recipe),allow_nan=False)

    @property
    def sha256(self):
        body={'base_recipe':thaw_json(self.base_recipe),'mutable_fields':sorted(self.mutable_fields)}
        return hashlib.sha256(json.dumps(body,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

    def apply(self,changes):
        if not isinstance(changes,Mapping):raise ValueError('recipe changes must map JSON pointers to values')
        requested=[(_pointer(pointer),value) for pointer,value in changes.items()]
        permitted=[_pointer(pointer) for pointer in self.mutable_fields]
        for path,_ in requested:
            if not any(path[:len(scope)]==scope for scope in permitted):
                raise PermissionError('recipe field is outside configured modification scope')
        paths=[path for path,_ in requested]
        if any(left!=right and left[:len(right)]==right for left in paths for right in paths):
            raise ValueError('recipe changes cannot replace both a parent and its child')
        result=thaw_json(self.base_recipe)
        for path,value in requested:
            current=result
            for key in path[:-1]:
                if key not in current or not isinstance(current[key],dict):
                    raise ValueError('recipe change parent must be an existing object')
                current=current[key]
            current[path[-1]]=thaw_json(freeze_json(value))
        json.dumps(result,allow_nan=False)
        return result


#: What one training sample has to hold: the prompt the evaluation may hand the
#: model, plus the completion it may generate.
#:
#: Deliberately *not* the served context. ``max_context`` is what a multi-turn
#: session accumulates to over many exchanges, while one training sample is one
#: prompt and one reply -- and a 27B model cannot be trained at 131072 on a
#: single H200 (the logits alone are 40-80 GiB), so a floor set at the context
#: was a floor no run on this hardware could satisfy.
TRAINING_BOUND_BLOCK='training_sequence_bound'
PROMPT_HEADROOM_KEY='prompt_headroom_tokens'
OUTPUT_CAP_KEY='output_cap_tokens'
#: Free text, ignored here. The prompt headroom is the one number in this block
#: that nothing can verify, so the reason it was chosen belongs beside it; the
#: committed configurations already use ``note`` for exactly this.
BOUND_NOTE_KEY='note'
#: The execution values the declared numbers were computed under, checked against
#: what the evaluation currently says. See :func:`evaluation_training_bound`.
BOUND_ASSUMES_KEY='assumes'

def read_positive_int_path(options: Mapping[str, Any], path: tuple[str, ...]) -> tuple[int, str] | None:
    """Read a positive integer token cap at ``path`` in ``options``, returning ``(cap, dotted_path)`` or ``None``."""
    if not isinstance(options, Mapping) or not path:
        return None
    value = _dig(options, path)
    if not _token_count(value):
        return None
    return (value, '.'.join(path))


def _resolve_enforced_cap_plugin(evaluation: Mapping[str, Any], options: Mapping[str, Any],
                                 *, plugin=None, package_root=None):
    """Resolve the evaluation plugin (or class hook) and options for ``enforced_output_cap``."""
    if plugin is not None:
        return plugin, options
    plugin_name = evaluation.get('plugin')
    if not isinstance(plugin_name, str) or not plugin_name.strip():
        return None, options
    from multivac_rsi.task_evaluation import load_task_evaluation, resolve_task_evaluation
    try:
        entry, resolved_options = resolve_task_evaluation(plugin_name, options, package_root=package_root)
    except (ValueError, OSError):
        return None, options
    factory = entry.load()
    if isinstance(factory, type):
        static_attr = inspect.getattr_static(factory, 'enforced_output_cap', None)
        if isinstance(static_attr, (classmethod, staticmethod)):
            return factory, resolved_options
        if static_attr is not None:
            return load_task_evaluation(plugin_name, options, package_root=package_root), resolved_options
        return None, resolved_options
    if callable(getattr(factory, 'enforced_output_cap', None)):
        return factory, resolved_options
    if callable(factory):
        return load_task_evaluation(plugin_name, options, package_root=package_root), resolved_options
    return None, resolved_options


def _read_plugin_enforced_cap(plugin, options: Mapping[str, Any]) -> tuple[int, str] | None:
    """Call and fail-closed-validate ``plugin.enforced_output_cap(options)``."""
    if plugin is None:
        return None
    hook = getattr(plugin, 'enforced_output_cap', None)
    if hook is None:
        return None
    if not callable(hook):
        raise TypeError('enforced_output_cap must be callable')
    result = hook(options)
    if result is None:
        return None
    if not isinstance(result, tuple) or len(result) != 2:
        raise ValueError('enforced_output_cap must return None or (positive_int, non_empty_str)')
    cap, from_where = result
    if not _token_count(cap):
        raise ValueError('enforced_output_cap cap must be a positive integer')
    if not isinstance(from_where, str) or not from_where.strip():
        raise ValueError('enforced_output_cap source description must be a non-empty string')
    return (cap, from_where.strip())


def _dig(options,path):
    """One value out of nested mappings, or None where the path does not exist."""
    node=options
    for key in path:
        node=node.get(key) if isinstance(node,Mapping) else None
    return node


def _token_count(value):
    """A token count is a positive int. ``65536.0`` is a number, not a count."""
    return type(value) is int and value>0


def _checked_assumptions(block,options):
    """The execution values the declared numbers were computed under.

    For an evaluation whose prompt grows with its own output cap, the headroom
    and the cap are not independent: OSWorld spends
    ``(history_steps + 1) * model_max_tokens`` on replies, the ones in the
    history included, so doubling the cap moves the floor by four times that
    and not by the cap alone. A headroom computed under one cap is not a
    headroom under another, and nothing in the two numbers themselves shows
    which one it was.

    So a block states what it assumed and that is compared with what the
    evaluation says now -- or it states ``{"coupled": false, "reason": ...}``,
    which says in writing that no field of this evaluation enters its numbers.
    One of the two is required: leaving the key out read like the decline and
    meant either it or an unconsidered question. The right fix is for a plugin to state its own floor
    -- OSWorld already computes one in ``runner.step_token_floor`` -- and that
    is the registered follow-up; this makes the assumption visible and
    falsifiable in the meantime, instead of leaving a number that is correct
    for one arm and silently wrong for another.
    """
    if BOUND_ASSUMES_KEY not in block:
        # Required, because silence read exactly like the decline below while
        # meaning either it or "nobody considered the question" -- and the
        # second is the one an arm change makes stale. Both answers are short
        # to write and only one of them is true of any given evaluation.
        raise TrainingInputError(
            TRAINING_BOUND_BLOCK+' has to state '+BOUND_ASSUMES_KEY+': either the evaluation values '
            'these numbers were computed under, each one a field of this evaluation, or '
            '{"coupled": false, "reason": ...} saying in writing that no field of this evaluation '
            'enters them. Without it a headroom that is right for one arm reads the same as one '
            'that is right for every arm')
    assumed=block[BOUND_ASSUMES_KEY]
    if isinstance(assumed,Mapping) and 'coupled' in assumed:
        # The written decline. Its reason is the whole content: a block that
        # declines has nothing for the platform to check, so what it leaves
        # behind is an argument a reader can disagree with.
        if (assumed.get('coupled') is not False or set(assumed)-{'coupled','reason'}
                or not isinstance(assumed.get('reason'),str) or len(assumed['reason'].strip())<40):
            raise TrainingInputError(
                TRAINING_BOUND_BLOCK+'.'+BOUND_ASSUMES_KEY+' declines with {"coupled": false, '
                '"reason": ...} and nothing else, where the reason says why no field of this '
                'evaluation enters these numbers -- in a sentence, since there is nothing else '
                'left for a reader to check')
        return {'coupled':False,'reason':assumed['reason'].strip()}
    if not isinstance(assumed,Mapping) or not assumed:
        raise TrainingInputError(TRAINING_BOUND_BLOCK+'.'+BOUND_ASSUMES_KEY+' is a non-empty '
                                 'object of the evaluation values these numbers were computed '
                                 'under, each one a field of this evaluation')
    for key in sorted(assumed):
        expected=assumed[key]
        path=tuple(part for part in str(key).split('.') if part)
        if not path:
            raise TrainingInputError(TRAINING_BOUND_BLOCK+'.'+BOUND_ASSUMES_KEY
                                     +' names a field with an empty name')
        actual=_dig(options,path)
        if actual is None:
            raise TrainingInputError(
                TRAINING_BOUND_BLOCK+'.'+BOUND_ASSUMES_KEY+' names '+str(key)+', which this '
                'evaluation does not state, so there is nothing to compare the assumption with')
        if actual!=expected:
            raise TrainingInputError(
                TRAINING_BOUND_BLOCK+'.'+BOUND_ASSUMES_KEY+' says '+str(key)+' is '+repr(expected)
                +' and this evaluation now says '+repr(actual)+'. The declared prompt headroom '
                'was computed under the first, so it is not the headroom under the second: for an '
                'evaluation whose prompt grows with its own output allowance these two numbers '
                'are not independent, and the headroom has to be recomputed rather than carried '
                'across')
    return assumed


def evaluation_training_bound(evaluation, *, plugin=None, package_root=None):
    """What one training sample of this evaluation has to hold.

    ``evaluation`` is the run's evaluation declaration -- ``{'plugin',
    'options', 'training_sequence_bound'}``. The bound sits *beside* the
    plugin's options rather than inside them: ``load_task_evaluation`` hands
    the options to the plugin's factory as keyword arguments, so a bound
    declared in there would have to be a parameter of every evaluation plugin.
    The enforced completion cap is still read out of ``options``, where the
    evaluation itself states it.

    Returns ``{'floor', 'prompt_headroom_tokens', 'output_cap_tokens',
    'output_cap_from'}``, where ``floor`` is the sum: a sample has to hold the
    prompt the evaluation may send plus the completion it may generate.

    Raised, never defaulted, when either number is missing. A guard that passes
    when it cannot find its own bound does nothing on exactly the
    configurations nobody has thought about.

    The prompt headroom is a number the configuration states about itself, and
    nothing here can check that it covers the prompts the evaluation really
    sends -- so the filter's drop count is the only evidence after the fact. A
    high dropped fraction means the declared headroom was too small.
    """
    if not isinstance(evaluation,Mapping):
        raise TrainingInputError('this run declares no evaluation, so nothing states the prompt '
                                 'headroom or the output cap one training sample has to hold')
    options=evaluation.get('options')
    options=options if isinstance(options,Mapping) else {}
    block=evaluation.get(TRAINING_BOUND_BLOCK)
    if not isinstance(block,Mapping):
        raise TrainingInputError(
            'this evaluation does not declare '+TRAINING_BOUND_BLOCK+', so nothing states what one '
            'training sample has to hold; declare {"'+PROMPT_HEADROOM_KEY+'": <tokens>} there (and "'
            +OUTPUT_CAP_KEY+'" only when the evaluation states no completion cap of its own), or '
            'state in writing that this run does not need the bound '
            '(training.sequence_length_floor {"applies": false, "reason": ...})')
    unknown=set(block)-{PROMPT_HEADROOM_KEY,OUTPUT_CAP_KEY,BOUND_NOTE_KEY,BOUND_ASSUMES_KEY}
    if unknown:
        raise TrainingInputError(TRAINING_BOUND_BLOCK+' takes '+PROMPT_HEADROOM_KEY+', '
                                 +OUTPUT_CAP_KEY+', '+BOUND_ASSUMES_KEY+' and '+BOUND_NOTE_KEY
                                 +' only, not '+', '.join(sorted(unknown)))
    assumed=_checked_assumptions(block,options)
    headroom=block.get(PROMPT_HEADROOM_KEY)
    if not _token_count(headroom):
        raise TrainingInputError(
            TRAINING_BOUND_BLOCK+'.'+PROMPT_HEADROOM_KEY+' has to be a positive integer of tokens: '
            'it is how much of one training sample the prompt may take, and nothing here can '
            'derive it from the evaluation')
    declared=block.get(OUTPUT_CAP_KEY)
    if OUTPUT_CAP_KEY in block and not _token_count(declared):
        raise TrainingInputError(TRAINING_BOUND_BLOCK+'.'+OUTPUT_CAP_KEY+' has to be a positive '
                                 'integer of tokens when it is stated at all')
    resolved_plugin,hook_options=_resolve_enforced_cap_plugin(
        evaluation,options,plugin=plugin,package_root=package_root)
    enforced=_read_plugin_enforced_cap(resolved_plugin,hook_options)
    if enforced is not None:
        cap,from_where=enforced
        if _token_count(declared) and declared!=cap:
            raise TrainingInputError(
                TRAINING_BOUND_BLOCK+'.'+OUTPUT_CAP_KEY+' says '+str(declared)+' but '+from_where+' says '
                +str(cap)+' -- so the declared number is one nothing reads; drop it, or make them agree')
    elif _token_count(declared):
        from_where=(TRAINING_BOUND_BLOCK+'.'+OUTPUT_CAP_KEY
                    +' (declared here; this evaluation states no completion cap of its own)')
        cap=declared
    else:
        raise TrainingInputError(
            'this evaluation states no completion cap, so '
            +TRAINING_BOUND_BLOCK+'.'+OUTPUT_CAP_KEY+' has to state it')
    out={'floor':headroom+cap,'prompt_headroom_tokens':headroom,'output_cap_tokens':cap,
         'output_cap_from':from_where}
    if assumed:
        out['assumes']=dict(assumed)
    return out


def check_training_sequence_length(recipe,*,bound,where='',adapter=None):
    """``max_length`` has to hold one whole sample: prompt headroom + output cap.

    A lower bound, not a target. The Agent may raise its own sequence length and
    the filter then measures against the number it raised it to, which is
    correct -- nothing is truncated at the length that will be used. Lowering it
    is the problem: a sample the evaluation produces then does not fit, the
    filter drops it, and under a nonzero drop threshold the run trains on
    whatever is left. The samples that go are the longest ones, which are the
    hard ones, so a subject that can lower this bound can quietly remove the
    part of its own measurement it does least well on. The count in the receipt
    records that it happened; it does not stop it happening -- which is why this
    is checked before a lease rather than read off a receipt afterwards.
    """
    if not isinstance(bound,Mapping) or not _token_count(bound.get('floor')):
        raise TrainingInputError('the training sequence bound has to carry a positive floor; '
                                 'evaluation_training_bound builds it')
    floor=bound['floor']
    hook=getattr(adapter,'sequence_length_from_recipe',None) if adapter is not None else None
    if callable(hook):
        value=hook(recipe)
    else:
        value=recipe.get('max_length') if isinstance(recipe,Mapping) else None
    if type(value) is not int or value<=0:
        raise TrainingInputError(
            (where+': ' if where else '')+'max_length has to be a positive integer to be compared '
            'with the '+str(floor)+' tokens one sample of this evaluation has to hold')
    if value<floor:
        raise TrainingInputError(
            (where+': ' if where else '')+'max_length '+str(value)+' is below the '+str(floor)
            +' tokens one sample has to hold ('+str(bound['prompt_headroom_tokens'])
            +' prompt headroom + '+str(bound['output_cap_tokens'])+' output cap, taken from '
            +str(bound['output_cap_from'])+'), so every sample longer than '+str(value)
            +' would be dropped before training -- the longest ones, which are the hard ones. '
            'Training length is a floor the evaluation sets: raise it, or lower what the '
            'evaluation allows')
    return value


def prepare_training_request(adapter,*,policy,changes,model,data,artifacts,sequence_bound=None):
    """Compile Agent changes against startup authority, not a replacement recipe."""
    if not isinstance(policy,TrainingRecipePolicy):raise TypeError('training requires a typed recipe policy')
    recipe=policy.apply(changes)
    if sequence_bound is not None:
        hook=getattr(adapter,'sequence_length_from_recipe',None)
        has_length=(hook(recipe) is not None) if callable(hook) else ('max_length' in recipe)
        if has_length:
            # The same function the launch check calls. This path is the one an
            # Agent's own change takes -- mutable_fields is applied here, at
            # submission time, and never passes through the launch check -- so
            # without this the bound held only for the value the run started with.
            check_training_sequence_length(recipe,bound=sequence_bound,
                                           where='the requested recipe',adapter=adapter)
    plan=adapter.prepare(model=model,data=data,recipe=recipe,artifacts=artifacts)
    if not isinstance(plan,TrainingPlan):raise TypeError('training adapter must return a typed plan')
    capabilities=adapter.capabilities()
    if not isinstance(capabilities,TrainingCapabilities) or plan.adapter!=capabilities.name or plan.algorithm not in capabilities.algorithms:
        raise ValueError('prepared training plan differs from declared capabilities')
    return replace(plan,metadata={**thaw_json(plan.metadata),'recipe_policy_sha256':policy.sha256,
                                 'recipe_changes':thaw_json(freeze_json(changes)),
                                 'requested_model_sha256':model.sha256,'requested_data_sha256':data.sha256})


#: Where the filter writes, inside the unit. Reserved against plan inputs so
#: no adapter can bind an input over them.
_FILTERED_DIR='/job/training/filtered'
_FILTER_NOTE='/job/training/length_filter.json'
#: ``TrainingPlan.length_filter``'s accepted keys.
_FILTER_REQUIRED=frozenset({'dataset_input','tokenizer_input','max_length'})
_FILTER_FIELDS=_FILTER_REQUIRED|{'text_field','max_dropped_fraction','assistant_only_loss','chat_template_resolvers'}
_CHAT_TEMPLATE_RESOLVER_RE=re.compile(r'^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*$')

def _validate_chat_template_resolvers(resolvers):
    if not isinstance(resolvers,(list,tuple)):
        raise ValueError('training length_filter chat_template_resolvers must be a sequence of module:attribute strings')
    for item in resolvers:
        if not isinstance(item,str) or _CHAT_TEMPLATE_RESOLVER_RE.fullmatch(item) is None:
            raise ValueError('training length_filter chat_template_resolvers entries must match module:attribute')
    return tuple(resolvers)

#: The sequence-length filter, as a program rather than as more of the
#: bootstrap: it has to import transformers, load a tokenizer and sometimes an
#: image processor, and that does not belong in the compact executor every
#: adapter shares. It is embedded into the bootstrap below as a JSON-encoded
#: literal, so the escaping is the encoder's business and not a reader's, and
#: it runs in the unit under the plan's own interpreter.
LENGTH_FILTER_SOURCE='''"""Drop the training samples that do not fit the recipe's sequence length.

This runs inside the training unit, with the unit's own tokenizer, chat
template and image processor, because that is the only place where "how long is
this sample" has an answer. The number depends on the checkpoint's tokenizer,
on the chat template the trainer applies, and -- for a sample carrying images
-- on the image processor: one 1920x1080 screenshot of a desktop trajectory is
some thousands of tokens on its own.

A trainer handed a sample longer than its sequence length truncates it, and
truncation removes the end of the sequence, which is the part being learned.
Nothing reports it: the loss on a truncated prefix looks like a loss. So a
sample that does not fit is dropped and counted here instead, and the count,
the longest sample seen and which rows went are written to a note the job's
receipt carries.

The dataset input is never modified. When nothing is dropped the trainer reads
the verified input itself; only when something is dropped is a filtered copy
written, and the note says so, so the bootstrap can rebind the dataset path to
it. Rows are removed whole -- never edited, never reordered.

The copy keeps the directory's shape: one output file per input file, under the
same name. ``datasets.load_dataset`` reads a directory and infers its splits
from the files in it, so a copy that concatenated them would turn a dataset of
``train.jsonl`` and ``validation.jsonl`` into a single train split holding the
validation rows -- and it would do that only once something was dropped, which
is the hardest version of that bug to notice. A filter added so that nothing is
truncated must not be the thing that trains on held-out data.

Measured as the trainer measures it, by row shape, so the three shapes here are
the three SFTTrainer accepts: a messages row, a prompt-and-completion row, and
a plain-text row under the column dataset_text_field names.
"""
import copy
import hashlib
import importlib
import io
import json
import pathlib
import re
import sys
from pathlib import Path

SUFFIXES = (".jsonl", ".json")
_CHAT_TEMPLATE_RESOLVER_RE = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*(?:\\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*$"
)


def validate_chat_template_resolvers(resolvers):
    if not isinstance(resolvers, (list, tuple)):
        fail("chat_template_resolvers must be a sequence of module:attribute strings")
    for item in resolvers:
        if not isinstance(item, str) or _CHAT_TEMPLATE_RESOLVER_RE.fullmatch(item) is None:
            fail("chat_template_resolvers entry must match module:attribute")
    return tuple(resolvers)


#: Exit 3 is "the data does not fit the configured length" -- the one refusal
#: that is about the data rather than about this program's ability to measure
#: it. Everything else exits 4, so the caller can say which happened instead of
#: reporting every failure as a length problem.
EXIT_DOES_NOT_FIT = 3
EXIT_CANNOT_MEASURE = 4


def fail(message, code=EXIT_CANNOT_MEASURE):
    sys.stderr.write("length filter: " + message + chr(10))
    raise SystemExit(code)


def records(path):
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    body = json.loads(text)
    return body if isinstance(body, list) else [body]


def flat(ids):
    """One row's ids, whatever nesting the tokenizer or processor returned.

    A mapping is refused rather than flattened. ``list()`` of a mapping is its
    *keys*, so a BatchEncoding handed to this function used to measure as 2 --
    ``input_ids`` and ``attention_mask`` -- for a row of any length at all.
    Every row then fitted, nothing was dropped, and the note said so: the
    filter reported that it had measured the data while it had measured
    nothing. The caller has to name the key it wants; there is no sensible
    default for "the ids" of a mapping that also carries a mask.
    """
    if hasattr(ids, "keys"):
        fail("the tokenizer returned a mapping where ids were expected, so the caller did "
             "not name a key; this is a bug in the filter, not in the data")
    while isinstance(ids, (list, tuple)) and ids and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    if not isinstance(ids, (list, tuple)):
        ids = list(ids)
    return ids


#: Used when the tokenizer will not say how long its longest piece is.
FALLBACK_CHARS_PER_TOKEN = 512

#: The fewest tokens one image can become, when the processor's own
#: configuration does not say. An image contributes at least its own content
#: token and one boundary marker, so two is a figure no real processor goes
#: below -- and what this floor catches is a count that is tiny and constant
#: for every row, which two per image already catches.
FALLBACK_TOKENS_PER_IMAGE = 2


def text_chars(value):
    """Roughly how much text a content value holds, for the floor below."""
    if isinstance(value, str):
        return len(value)
    if isinstance(value, dict):
        return sum(text_chars(part) for key, part in value.items()
                   if key in ("text", "content", "value") and isinstance(part, (str, list, dict)))
    if isinstance(value, (list, tuple)):
        return sum(text_chars(part) for part in value)
    return 0


def row_chars(record, text_field):
    """The row's own character count, by the same shapes ``Measure.row`` reads."""
    if "messages" in record:
        return text_chars(record["messages"])
    if "prompt" in record and "completion" in record:
        return text_chars(record["prompt"]) + text_chars(record["completion"])
    if text_field in record:
        return text_chars(record[text_field])
    return 0


def count_images(value):
    """How many image parts a content value carries.

    The companion to ``text_chars``, which scores an image 0 -- correctly, it
    counts characters -- and so cannot contribute anything to a floor for the
    rows this filter exists for.
    """
    if isinstance(value, dict):
        if (str(value.get("type") or "").startswith("image")
                or "image" in value or "image_url" in value):
            return 1
        return sum(count_images(part) for part in value.values()
                   if isinstance(part, (list, dict)))
    if isinstance(value, (list, tuple)):
        return sum(count_images(part) for part in value)
    return 0


def _extract_image_ref(raw):
    if isinstance(raw, dict):
        for key in ("path", "image", "url"):
            val = raw.get(key)
            if isinstance(val, str):
                return val
        return None
    if isinstance(raw, str):
        return raw
    return None


def _top_level_images(record):
    if "images" in record and record["images"] is not None:
        raw = record["images"]
        if not isinstance(raw, (list, tuple)):
            fail("dataset row 'images' field must be a list")
        return list(raw)
    if "image" in record and record["image"] is not None:
        return [record["image"]]
    return []


def _resolve_dataset_image(raw, dataset_root):
    if isinstance(raw, dict) and "bytes" in raw and _extract_image_ref(raw) is None:
        return raw
    if not isinstance(raw, (str, dict)) and hasattr(raw, "convert") and hasattr(raw, "size"):
        return raw
    ref = _extract_image_ref(raw)
    if ref is None or not isinstance(ref, str) or not ref.strip():
        fail("dataset image reference must be a non-empty path string or mapping")
    if ref.startswith(("http://", "https://", "data:")):
        return ref
    if dataset_root is None:
        fail("cannot resolve local image path without a dataset root: " + repr(ref))
    root_res = dataset_root.resolve()
    if dataset_root.is_symlink():
        fail("dataset root cannot be a symlink")
    raw_path = Path(ref)
    if raw_path.is_absolute():
        fail("local image path must be relative to the dataset directory: " + repr(ref))
    if ".." in raw_path.parts:
        fail("image path traverses outside dataset directory: " + repr(ref))
    cur = dataset_root
    for component in raw_path.parts:
        if component in ("", "."):
            continue
        if component == "..":
            fail("image path traverses outside dataset directory: " + repr(ref))
        cur = cur / component
        if cur.is_symlink():
            fail("image path traverses a symlink inside dataset directory: " + repr(ref))
    resolved = cur.resolve()
    if not resolved.is_relative_to(root_res) or resolved == root_res:
        fail("image path resolves outside dataset directory: " + repr(ref))
    if not resolved.is_file():
        fail("referenced local image file does not exist: " + repr(ref))
    return str(resolved)


def _load_pil_image(item):
    try:
        from PIL import Image
    except Exception as error:
        fail("PIL is required to measure multimodal image rows: " + str(error)[:200])
    if isinstance(item, dict) and "bytes" in item and _extract_image_ref(item) is None:
        with Image.open(io.BytesIO(item["bytes"])) as img:
            return img.convert("RGB")
    if hasattr(item, "convert") and hasattr(item, "size"):
        return item.convert("RGB")
    if not isinstance(item, str) or item.startswith(("http://", "https://", "data:")):
        fail("cannot open non-local image for token measurement: " + repr(item))
    with Image.open(item) as img:
        return img.convert("RGB")


def row_images(record, text_field):
    """The row's own image count, by the same shapes ``Measure.row`` reads."""
    top_count = len(_top_level_images(record))
    in_msg = 0
    if "messages" in record:
        in_msg = count_images(record["messages"])
    elif "prompt" in record and "completion" in record:
        in_msg = count_images(record["prompt"]) + count_images(record["completion"])
    elif text_field in record:
        in_msg = count_images(record[text_field])
    return max(in_msg, top_count)


def carries_image(messages, row_top_images=None):
    if row_top_images:
        return True
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and (str(part.get("type") or "").startswith("image")
                                               or "image" in part or "image_url" in part):
                    return True
    return False


class Measure:
    """The token count the trainer will see, by the row's own shape."""

    def __init__(self, path, *, assistant_only_loss=False, chat_template_resolvers=()):
        self.chat_template_resolvers = validate_chat_template_resolvers(chat_template_resolvers)
        try:
            from transformers import AutoProcessor, AutoTokenizer
        except Exception as error:
            fail("transformers is not importable in this unit: " + str(error)[:200])
        self._auto_processor = AutoProcessor
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(path)
        except Exception as error:
            # Importable but unusable is the same situation as not importable:
            # nothing can be measured. Uncaught, this left a traceback and exit
            # 1, which the caller could only report as an unexplained failure.
            fail("the tokenizer at " + str(path) + " would not load, so no sample can be "
                 "measured: " + type(error).__name__ + ": " + str(error)[:200])
        self.path = path
        self.assistant_only_loss = bool(assistant_only_loss)
        self._training_templates = {}
        self._processor = None
        self._tokens_per_image = None
        self._tokens_per_image_from = None
        self.chars_per_token = self._chars_per_token()

    def _chars_per_token(self):
        """The most characters one of this tokenizer's tokens can stand for.

        Derived, because the first version of this guessed 64 and was wrong:
        this checkpoint turns 10000 spaces into 79 tokens, 126.6 characters
        each, so a row with a long whitespace run -- an indented code block, a
        padded table, an accessibility tree -- would have been refused as
        unmeasured. The bound no input can beat is the longest entry in the
        vocabulary: the alphabet is byte-level, one vocabulary character per
        input byte, so a piece of N characters covers at most N bytes and
        therefore at most N characters.

        Doubled, deliberately. The thing this floor catches is a return shape
        the filter does not read, which produces a count that is both tiny and
        constant -- two tokens for a row of any size -- so a factor of two
        costs nothing against it, while a bound that sits exactly on the worst
        real case fails a real job the first time a tokenizer reports its
        vocabulary a little differently.
        """
        pieces = []
        for source in ("get_vocab", "get_added_vocab"):
            try:
                pieces.extend(getattr(self.tokenizer, source)())
            except Exception:
                continue
        # A special token can be the longest entry of all, and an added token
        # is in the vocabulary a run actually tokenizes with, so a bound drawn
        # from the base vocabulary alone would be one this tokenizer can beat.
        try:
            pieces.extend(str(token) for token in (self.tokenizer.all_special_tokens or ()))
        except Exception:
            pass
        try:
            longest = max(len(str(piece)) for piece in pieces)
        except ValueError:
            return FALLBACK_CHARS_PER_TOKEN
        if not longest or longest < 1:
            return FALLBACK_CHARS_PER_TOKEN
        return 2 * longest

    @property
    def tokens_per_image(self):
        """Resolved on first use: a text-only dataset never loads a processor."""
        if self._tokens_per_image is None:
            self._tokens_per_image, self._tokens_per_image_from = self._derive_tokens_per_image()
        return self._tokens_per_image

    def image_floor(self):
        """The per-image floor and where it came from, or None if no row had an image.

        It is in the note because the fallback is silent and is the weaker of
        the two bounds: somebody comparing one job's dropped count with
        another's cannot otherwise tell which of them was in force.
        """
        if self._tokens_per_image is None:
            return None
        return {"tokens_per_image": self._tokens_per_image,
                "tokens_per_image_from": self._tokens_per_image_from}

    def _derive_tokens_per_image(self):
        """The fewest tokens this processor can turn one image into.

        Derived from the processor's own smallest pixel budget where it states
        one: an image is resized to at least ``min_pixels``, which is at least
        ``min_pixels / (patch_size ** 2 * merge_size ** 2)`` patch positions,
        and each position becomes a token. Derived rather than fixed because a
        constant here is a guess about a model, and the characters-per-token
        bound in this same file already made that mistake once.
        """
        image = getattr(self.processor, "image_processor", None) or self.processor
        try:
            min_pixels = int(getattr(image, "min_pixels"))
            patch = int(getattr(image, "patch_size"))
            merge = int(getattr(image, "merge_size", 1) or 1)
            derived = min_pixels // (patch * patch * merge * merge)
        except Exception as error:
            # Named rather than swallowed: which of the two bounds was in force
            # is part of what the count in the note means.
            return FALLBACK_TOKENS_PER_IMAGE, "fallback, no usable pixel budget: " + repr(error)
        if derived < FALLBACK_TOKENS_PER_IMAGE:
            return FALLBACK_TOKENS_PER_IMAGE, ("fallback, the processor's own bound of "
                                               + str(derived) + " is below it")
        return derived, "derived from min_pixels // (patch_size ** 2 * merge_size ** 2)"

    @property
    def processor(self):
        if self._processor is None:
            # Only loaded when a row actually carries an image: a text-only
            # dataset must not need a vision processor to be measurable.
            try:
                self._processor = self._auto_processor.from_pretrained(self.path)
            except Exception as error:
                fail("a dataset row carries an image and the processor at " + str(self.path)
                     + " would not load, so that row cannot be measured: "
                     + type(error).__name__ + ": " + str(error)[:200])
        return self._processor

    def text(self, value):
        return len(flat(self.tokenizer(str(value), add_special_tokens=True)["input_ids"]))

    def _training_chat_template(self, target):
        key = id(target)
        if key in self._training_templates:
            return self._training_templates[key]
        for obj in (target, getattr(target, "tokenizer", None)):
            tpl = getattr(obj, "chat_template", None) if obj is not None else None
            if isinstance(tpl, str) and re.search(r"\\{%-?\\s*generation\\b", tpl):
                self._training_templates[key] = tpl
                return tpl
        for resolver_spec in self.chat_template_resolvers:
            if not isinstance(resolver_spec, str) or _CHAT_TEMPLATE_RESOLVER_RE.fullmatch(resolver_spec) is None:
                fail("chat_template_resolvers entry must match module:attribute")
            mod_name, _, attr_name = resolver_spec.partition(":")
            try:
                mod = importlib.import_module(mod_name)
                getter = getattr(mod, attr_name)
            except Exception:
                continue
            if not callable(getter):
                continue
            for obj in (target, getattr(target, "tokenizer", None)):
                if obj is None:
                    continue
                try:
                    tpl = getter(obj)
                except Exception:
                    tpl = None
                if isinstance(tpl, str) and tpl.strip():
                    self._training_templates[key] = tpl
                    return tpl
        fail("assistant_only_loss=True requires a chat_template with {% generation %} markers "
             "or a configured chat_template_resolver, neither of which succeeded")

    def conversation(self, messages, *, row_top_images=None, dataset_root=None):
        if carries_image(messages, row_top_images=row_top_images):
            # The processor expands each image into its own token span; a count
            # taken without it would be short by thousands of tokens per
            # screenshot, which is the whole reason this file exists.
            hydrated = copy.deepcopy(list(messages))
            top_list = list(row_top_images or ())
            resolved_top = []
            for item in top_list:
                if dataset_root is not None and isinstance(item, (str, dict)):
                    if isinstance(item, dict) and "bytes" in item and _extract_image_ref(item) is None:
                        resolved_top.append(item)
                    else:
                        resolved_top.append(_resolve_dataset_image(item, dataset_root))
                elif isinstance(item, str) and not item.startswith(("http://", "https://", "data:")):
                    resolved_top.append(_resolve_dataset_image(item, dataset_root))
                else:
                    resolved_top.append(item)
            top_idx = 0
            collected_refs = []
            for message in hydrated:
                if not isinstance(message, dict):
                    continue
                content = message.get("content")
                if not isinstance(content, list):
                    continue
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    is_img = (str(part.get("type") or "").startswith("image")
                              or "image" in part or "image_url" in part)
                    if not is_img:
                        continue
                    inline = part.get("image")
                    if inline is None:
                        inline = part.get("path")
                    if inline is None and "image_url" in part:
                        inline = part.get("image_url")
                    if inline is not None:
                        is_raw_bytes = isinstance(inline, dict) and "bytes" in inline and _extract_image_ref(inline) is None
                        is_pil = not isinstance(inline, (str, dict)) and hasattr(inline, "convert") and hasattr(inline, "size")
                        if is_raw_bytes or is_pil:
                            collected_refs.append(inline)
                        elif isinstance(inline, (str, dict)):
                            ref_str = _extract_image_ref(inline)
                            if ref_str is not None and ref_str.startswith(("http://", "https://", "data:")):
                                collected_refs.append(ref_str)
                            elif dataset_root is not None or (isinstance(ref_str, str) and not Path(ref_str).is_absolute()):
                                resolved = _resolve_dataset_image(inline, dataset_root)
                                part["image"] = resolved
                                part.pop("path", None)
                                part.pop("image_url", None)
                                collected_refs.append(resolved)
                            else:
                                collected_refs.append(inline)
                        else:
                            fail("inline image value must be a path string, mapping, or image object")
                    elif resolved_top:
                        if top_idx >= len(resolved_top):
                            fail("message has more image placeholders than top-level images")
                        chosen = resolved_top[top_idx]
                        top_idx += 1
                        part["image"] = chosen
                        part.pop("path", None)
                        part.pop("image_url", None)
                        collected_refs.append(chosen)
            if top_idx < len(resolved_top):
                remaining = resolved_top[top_idx:]
                target_msg = next((m for m in hydrated if isinstance(m, dict) and m.get("role") == "user"), None)
                if target_msg is None:
                    target_msg = next((m for m in hydrated if isinstance(m, dict)), None)
                if target_msg is not None:
                    extra_parts = [{"type": "image", "image": item} for item in remaining]
                    existing_content = target_msg.get("content")
                    if isinstance(existing_content, list):
                        target_msg["content"] = extra_parts + existing_content
                    elif isinstance(existing_content, str):
                        target_msg["content"] = extra_parts + [{"type": "text", "text": existing_content}]
                    else:
                        target_msg["content"] = extra_parts
                collected_refs.extend(remaining)

            kwargs = {"tokenize": True, "return_dict": True, "add_generation_prompt": False}
            render_kwargs = {"tokenize": False, "add_generation_prompt": False}
            if self.assistant_only_loss:
                tpl = self._training_chat_template(self.processor)
                kwargs["chat_template"] = tpl
                render_kwargs["chat_template"] = tpl

            try:
                out = self.processor.apply_chat_template(hydrated, **kwargs)
                return len(flat(out["input_ids"]))
            except Exception as first_error:
                pil_refs = []
                for ref in collected_refs:
                    if isinstance(ref, str) and not ref.startswith(("http://", "https://", "data:")):
                        if dataset_root is not None and not Path(ref).resolve().is_relative_to(dataset_root.resolve()):
                            _resolve_dataset_image(ref, dataset_root)
                    pil_refs.append(_load_pil_image(ref))
                try:
                    rendered = self.processor.apply_chat_template(hydrated, **render_kwargs)
                    out = self.processor(text=rendered, images=pil_refs)
                    return len(flat(out["input_ids"]))
                except Exception:
                    try:
                        pil_hydrated = copy.deepcopy(hydrated)
                        pil_idx = 0
                        for message in pil_hydrated:
                            if not isinstance(message, dict) or not isinstance(message.get("content"), list):
                                continue
                            for part in message["content"]:
                                if isinstance(part, dict) and (str(part.get("type") or "").startswith("image")
                                                               or "image" in part or "image_url" in part):
                                    if pil_idx < len(pil_refs):
                                        part["image"] = pil_refs[pil_idx]
                                        pil_idx += 1
                        out = self.processor.apply_chat_template(pil_hydrated, **kwargs)
                        return len(flat(out["input_ids"]))
                    except Exception as fallback_error:
                        fail("could not measure multimodal row with processor: "
                             + type(first_error).__name__ + ": " + str(first_error)[:120]
                             + "; fallback failed with " + type(fallback_error).__name__
                             + ": " + str(fallback_error)[:120])
        # ``return_dict=True`` so the shape is this program's choice and not
        # the installed version's default. transformers 4 returns a bare list
        # of ids from ``apply_chat_template``; asking for the mapping and
        # naming ``input_ids`` reads the same under either, and under anything
        # later that changes the default again. The image branch above has
        # always done this; the text branch did not, which is where the counts
        # came from.
        kwargs = {"tokenize": True, "return_dict": True, "add_generation_prompt": False}
        if self.assistant_only_loss:
            kwargs["chat_template"] = self._training_chat_template(self.tokenizer)
        out = self.tokenizer.apply_chat_template(messages, **kwargs)
        return len(flat(out["input_ids"]))

    def row(self, record, text_field, dataset_root=None):
        tokens = self._row(record, text_field, dataset_root=dataset_root)
        chars = row_chars(record, text_field)
        images = row_images(record, text_field)
        text_floor = max(1 if chars else 0, -(-chars // self.chars_per_token))
        floor, detail = text_floor, ("at most " + str(self.chars_per_token)
                                     + " characters a token for this tokenizer")
        if images:
            # The images are the reason this file exists, and the character
            # count says nothing about them: an OSWorld row is eight characters
            # and three screenshots, so a floor drawn from text alone is 1 and
            # a tokenizer returning a constant two tokens cleared it -- on
            # exactly the rows this filter was written for. Each image becomes
            # its own span, so the floor counts them.
            floor = text_floor + images * self.tokens_per_image
            detail += ", plus " + str(self.tokens_per_image) + " a token for each image"
        if tokens < floor:
            # Not a short row: a row of this much content cannot tokenize to
            # this few tokens under any vocabulary, so what came back is not a
            # count. Refused rather than used, because a filter that measures
            # wrongly and says it measured is worse than no filter: every row
            # fits, nothing is dropped, and the receipt asserts the data was
            # checked.
            fail("measured " + str(tokens) + " token(s) for a row carrying " + str(chars)
                 + " characters and " + str(images) + " image(s), which is below the floor of "
                 + str(floor) + " (" + detail + ")"
                 + "; the tokenizer's return shape is not what this filter reads, so no "
                 "sample has actually been measured")
        return tokens

    def _row(self, record, text_field, dataset_root=None):
        top_images = _top_level_images(record)
        if "messages" in record:
            return self.conversation(
                record["messages"],
                row_top_images=top_images or None,
                dataset_root=dataset_root,
            )
        if "prompt" in record and "completion" in record:
            prompt, completion = record["prompt"], record["completion"]
            if isinstance(prompt, list) or isinstance(completion, list):
                turns = list(
                    prompt if isinstance(prompt, list)
                    else [{"role": "user", "content": prompt}] if top_images
                    else [prompt]
                )
                turns += list(
                    completion if isinstance(completion, list)
                    else [{"role": "assistant", "content": completion}] if top_images
                    else [completion]
                )
                return self.conversation(
                    turns,
                    row_top_images=top_images or None,
                    dataset_root=dataset_root,
                )
            if top_images:
                turns = [
                    {"role": "user", "content": [*({"type": "image"} for _ in top_images),
                                                 {"type": "text", "text": str(prompt)}]},
                    {"role": "assistant", "content": [{"type": "text", "text": str(completion)}]},
                ]
                return self.conversation(
                    turns,
                    row_top_images=top_images,
                    dataset_root=dataset_root,
                )
            return self.text(prompt) + self.text(completion)
        if text_field in record:
            if top_images:
                turns = [
                    {"role": "user", "content": [*({"type": "image"} for _ in top_images),
                                                 {"type": "text", "text": str(record[text_field])}]}
                ]
                return self.conversation(
                    turns,
                    row_top_images=top_images,
                    dataset_root=dataset_root,
                )
            return self.text(record[text_field])
        fail("a dataset row satisfies none of the shapes the trainer accepts")


def main():
    if len(sys.argv) != 6:
        fail("argv is spec, dataset, filtered, note, tokenizer")
    spec = json.loads(sys.argv[1])
    dataset, filtered, note = Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    tokenizer_path = sys.argv[5]
    max_length = int(spec["max_length"])
    text_field = str(spec.get("text_field") or "text")
    threshold = float(spec.get("max_dropped_fraction") or 0.0)
    if max_length <= 0:
        fail("max_length must be positive")
    if not 0.0 <= threshold <= 1.0:
        fail("max_dropped_fraction is a fraction between 0 and 1")

    # ``iterdir``, not ``rglob``: this is the set of files the adapter checked
    # before the lease (the adapter's directory data check) and the set
    # ``datasets.load_dataset`` reads from a directory. Walking into
    # subdirectories would measure files the trainer never sees and, worse,
    # write a flat copy of a nested tree.
    files = sorted(path for path in dataset.iterdir()
                   if path.is_file() and path.suffix in SUFFIXES)
    if not files:
        fail("the dataset directory holds no " + " or ".join(SUFFIXES) + " file")

    resolvers = spec.get("chat_template_resolvers", ())
    if "chat_template_resolvers" in spec:
        validate_chat_template_resolvers(resolvers)
    measure = Measure(
        tokenizer_path,
        assistant_only_loss=bool(spec.get("assistant_only_loss")),
        chat_template_resolvers=resolvers,
    )
    per_file, dropped, longest, total = {}, [], 0, 0
    for path in files:
        keeping = []
        for index, record in enumerate(records(path)):
            if not isinstance(record, dict):
                fail("a dataset row is not a JSON object")
            length = measure.row(record, text_field, dataset_root=dataset)
            longest = max(longest, length)
            total += 1
            if length > max_length:
                dropped.append({"file": path.name, "row": index, "tokens": length})
            else:
                keeping.append(record)
        per_file[path.name] = keeping

    kept = [record for rows in per_file.values() for record in rows]
    if not total:
        fail("the dataset holds no rows")
    fraction = len(dropped) / total
    # Per file as well as overall, because a file is a split: with
    # train.jsonl wholly over length and validation.jsonl untouched, the
    # dataset-wide fraction stays under the threshold while the train split
    # the recipe names stops existing. A threshold an operator set to mean
    # "this much of my data may go" cannot mean "all of one split may go".
    seen = {name: sum(1 for item in dropped if item["file"] == name) for name in per_file}
    per_file_fraction = {name: (seen[name] / (seen[name] + len(rows)) if seen[name] + len(rows) else 0.0)
                         for name, rows in per_file.items()}
    body = {"max_length": max_length, "samples": total, "kept": len(kept),
            # The bound this run measured against, so a reader does not have to
            # re-derive it from a checkpoint to know what the floor was.
            "max_chars_per_token": measure.chars_per_token,
            # Only when some row carried one, and with its provenance beside
            # it: see ``Measure.image_floor``.
            **(measure.image_floor() or {}),
            "files": {name: len(rows) for name, rows in sorted(per_file.items())},
            "dropped_per_file": {name: seen[name] for name in sorted(seen) if seen[name]},
            "dropped_fraction_per_file": {name: per_file_fraction[name]
                                          for name in sorted(per_file_fraction)
                                          if per_file_fraction[name]},
            "longest_sample_tokens": longest, "max_dropped_fraction": threshold,
            "dropped_over_length": {"count": len(dropped), "fraction": fraction,
                                    # Enough to find them, bounded so a wholly
                                    # over-length dataset cannot fill a receipt.
                                    "rows": dropped[:64],
                                    "longest_dropped_tokens": max((item["tokens"] for item in dropped),
                                                                  default=0)},
            # Set below, where the copy is actually written: a note that said
            # the dataset was rebound without a path to rebind it to would be a
            # note that cannot be acted on.
            "rebound": False}
    if dropped:
        filtered.mkdir(parents=True, exist_ok=True)
        written, digest, carried = {}, hashlib.sha256(), []
        for name, rows in sorted(per_file.items()):
            if not rows:
                # An empty file would load as an empty split; leaving it out
                # keeps the directory loadable, and the note says it went.
                continue
            # One file in, one file out, same name: the split structure is the
            # dataset's, not this filter's to rearrange.
            target = filtered / pathlib.Path(name).name
            if target.suffix == ".json":
                # Read as a document, written back as one. Writing JSON Lines
                # under a .json name changes what the file is while keeping its
                # name, which is the same class of mistake as concatenating the
                # splits: the loader decides by content and nobody said so.
                payload = json.dumps(rows, ensure_ascii=False, allow_nan=False, indent=1) + chr(10)
            else:
                payload = chr(10).join(json.dumps(record, ensure_ascii=False, allow_nan=False)
                                       for record in rows) + chr(10)
            target.write_text(payload, encoding="utf-8")
            written[name] = len(rows)
            digest.update(name.encode("utf-8"))
            digest.update(payload.encode("utf-8"))
        for entry in sorted(dataset.iterdir()):
            if entry.name in per_file:
                continue
            # Everything the dataset holds besides the files this filter
            # rewrote: an images/ directory whose paths are relative to the
            # dataset root, a README, a loading script. The rebound dataset is
            # this directory, so anything not carried across simply stops
            # existing for the trainer -- and only once something is dropped,
            # which is the same invisible-until-it-matters shape as the splits.
            # Linked rather than copied: an image set can be large, and the
            # trainer reads it from the same unit.
            link = filtered / entry.name
            if link.exists() or link.is_symlink():
                continue
            try:
                link.symlink_to(entry.resolve())
            except OSError as error:
                fail("cannot carry " + entry.name + " into the filtered dataset: " + str(error)[:120])
            carried.append(entry.name)
            # In the digest too. ``filtered_sha256`` summarises the directory
            # the trainer is rebound to, and a carried entry is part of that
            # directory; leaving it out made the digest describe less than what
            # is read. The entry's bytes are the dataset input's own, pinned by
            # that input's digest upstream and deliberately linked rather than
            # copied, so what is added here is the directory's membership --
            # which entries were carried -- and not a second copy of an image
            # set.
            digest.update(entry.name.encode("utf-8"))
            digest.update(b"dir" if entry.is_dir() else b"file")
        if carried:
            body["carried_over"] = sorted(carried)
        body["emptied_files"] = sorted(name for name, rows in per_file.items() if not rows)
        if written:
            # Only now is there something to train on. Nothing is failed here:
            # a dataset with nothing left fails below, after the note is
            # written, because the count is what explains the refusal.
            body["filtered_path"] = str(filtered)
            body["filtered_files"] = written
            body["filtered_sha256"] = digest.hexdigest()
            body["rebound"] = True
    note.write_text(json.dumps(body, ensure_ascii=False, allow_nan=False, indent=1),
                    encoding="utf-8")

    over = sorted(name for name, value in per_file_fraction.items() if value > threshold)
    if fraction > threshold or over:
        # Written first, then refused: the count is what explains the refusal,
        # and a job that trained on a silently shrunken set would report a
        # number nobody could compare with anything.
        detail = ("" if not over else
                  ". Per file, over the threshold in " + ", ".join(
                      name + " (" + str(seen[name]) + " of " + str(seen[name] + len(per_file[name]))
                      + ")" for name in over) + ", and a file is a split")
        fail("dropped " + str(len(dropped)) + " of " + str(total) + " samples for being longer than "
             + str(max_length) + " tokens (longest " + str(longest) + "), above the configured "
             "max_dropped_fraction " + str(threshold) + detail + ". Raise the recipe's sequence "
             "length or build samples that fit it; the trainer would have truncated these, and "
             "truncation removes the end of the sequence", EXIT_DOES_NOT_FIT)
    if not kept:
        fail("every sample was dropped", EXIT_DOES_NOT_FIT)


main()
'''


# The bootstrap is framework-independent. It checks artifact identities, binds
# logical paths inside the unit and launches one configured training command.
#
# ``filter_source`` is the one placeholder: the real program is substituted in
# below, which is also what ``executor_sha256`` ends up covering.
_BOOTSTRAP_TEMPLATE='''import hashlib,json,os,pathlib,re,subprocess,sys
filter_source=''
FILTERED_DIR='';FILTER_NOTE=''
request=pathlib.Path(sys.argv[1]).resolve();root=request.parent
plan=json.loads(request.read_text(encoding='utf-8'))
if plan.get('schema_version')!='multivac_rsi.training_plan.v3':raise RuntimeError('training plan schema differs')
def bound_path(logical):return root.parent/pathlib.PurePosixPath(logical).relative_to('/job')
def input_path(name):return bound_path(plan['input_paths'].get(name,'/job/training/inputs/'+name))
def identity(path):
    h=hashlib.sha256()
    files=sorted(p for p in path.rglob('*') if p.is_file()) if path.is_dir() else [path]
    for file in files:
        if file.is_symlink():raise RuntimeError('training input link')
        if path.is_dir():
            relative=file.relative_to(path).as_posix().encode();h.update(len(relative).to_bytes(4,'big')+relative)
        with file.open('rb') as stream:
            for chunk in iter(lambda:stream.read(1048576),b''):h.update(chunk)
    return h.hexdigest()
def verify():
    for name,ref in plan['inputs'].items():
        path=input_path(name)
        for parent in path.parents:
            if parent==root.parent:break
            if parent.is_symlink():raise RuntimeError('training input parent link')
        if any(p.is_symlink() for p in [path,*path.rglob('*')]):raise RuntimeError('training input link')
        if identity(path)!=ref['sha256']:raise RuntimeError('training input identity differs')
verify()
bindings={'{output}':str(bound_path(plan['output_path']))}
for name in plan['inputs']:bindings['{input:'+name+'}']=str(input_path(name))
for name in plan['json_inputs']:bindings['{config:'+name+'}']=str(root/'config'/(name+'.json'))
def expand(value):
    if isinstance(value,str):
        if value in bindings:return bindings[value]
        if value.startswith(('{input:','{config:')):raise RuntimeError('unknown training path binding')
        return value
    if isinstance(value,list):return [expand(v) for v in value]
    if isinstance(value,dict):return {k:expand(v) for k,v in value.items()}
    return value
# One variable holds a binding beside other text: PYTHONPATH is a path list,
# and a platform directory has to go in front of whatever the configuration put
# there. Every other value is bound whole or not at all, because everywhere
# else the text is not ours: a recipe's prompt template may hold {output} as a
# brace field rather than a path -- a framework template may join
# instruction, input and output as brace fields -- and an env value may carry
# one for the same reason. Substituting inside those rewrote text that used to
# come through untouched, which is the defect this function was written to fix
# in the first place, one scope smaller.
SUBSTRING_ENV=('PYTHONPATH',)
def expand_env(name,value):
    text=str(value)
    if text in bindings:return bindings[text]
    if name in SUBSTRING_ENV:
        for token,bound in bindings.items():
            if token in text:text=text.replace(token,bound)
    if text.startswith(('{input:','{config:')):raise RuntimeError('unknown training path binding')
    return text
def environment():
    out=os.environ.copy();out.update({k:expand_env(k,v) for k,v in plan['env'].items()});out['PYTHONDONTWRITEBYTECODE']='1';return out
env=environment()
# Before the recipe is written, because the recipe is what names the dataset:
# a filter that dropped rows leaves the kept ones in its own directory and the
# dataset binding points there instead. Nothing is dropped and nothing is
# rebound unless the plan asked for this.
spec=plan.get('length_filter')
if spec:
    data='{input:'+spec['dataset_input']+'}';model='{input:'+spec['tokenizer_input']+'}'
    kept=str(bound_path(FILTERED_DIR));note=bound_path(FILTER_NOTE)
    scan=subprocess.run([plan['python'],'-c',filter_source,json.dumps(spec),bindings[data],kept,str(note),bindings[model]],
                        cwd=root,env=env,capture_output=True,text=True,check=False)
    sys.stderr.write(scan.stderr[-8192:])
    if scan.returncode:
        # Exit 3 is the filter saying the data does not fit; anything else is
        # the filter saying it could not measure the data -- transformers
        # missing from the unit, a row of no recognised shape, a tokenizer
        # whose return shape this program does not read. Reporting both as a
        # length problem sent the reader looking at their sequence length for a
        # failure that had nothing to do with it.
        detail=[line for line in scan.stderr.strip().splitlines() if line.strip()]
        detail=detail[-1][:400] if detail else 'no detail on stderr'
        if scan.returncode==3:
            raise RuntimeError('training data does not fit the configured sequence length: '+detail)
        raise RuntimeError('the training data could not be measured against the configured '
                           'sequence length, so nothing was checked: '+detail)
    if json.loads(note.read_text(encoding='utf-8')).get('rebound'):
        # A directory, and the filter writes one file into it per file it read,
        # under the same name. That is not tidiness: ``datasets.load_dataset``
        # infers a directory's splits from the files in it, so a filtered copy
        # that concatenated them would hand the trainer a directory holding one
        # file -- read as a single ``train`` split, with the held-out rows
        # inside it. Nothing downstream can see that. Every layer receives a
        # legal object: the binding is a directory, the load succeeds, the run
        # trains, it converges, it scores. There is no layer with an
        # opportunity to object, and the job exits zero. This is the general
        # shape to watch for -- a defect that happens by a shape being
        # silently reinterpreted (a directory read as one split, a filename
        # taken for a meaning) is invisible to every check downstream of it,
        # because nothing it passes is malformed. Binding one constant
        # directory looks clean, and looking clean is how it survived. What
        # keeps it correct is the per-file write at the other end, in
        # LENGTH_FILTER_SOURCE, not anything here.
        bindings[data]=kept
        # Rebuilt from the new bindings, not left holding the unfiltered path.
        # An adapter that passes its dataset through the environment rather
        # than through its recipe would otherwise have trained on the rows the
        # filter dropped, while the note beside it said rebound.
        env=environment()
(root/'config').mkdir(exist_ok=True)
for name in plan['json_inputs']:
    value=json.loads(input_path(name).read_text(encoding='utf-8'))
    (root/'config'/(name+'.json')).write_text(json.dumps(expand(value),ensure_ascii=False,allow_nan=False),encoding='utf-8')
probe='import json,sys;from importlib.metadata import version;print(json.dumps({name:version(name) for name in json.loads(sys.argv[1])}))'
def versions():
    result=subprocess.run([plan['python'],'-c',probe,json.dumps(list(plan['dependencies']))],cwd=root,env=env,capture_output=True,text=True,check=False)
    if result.returncode:raise RuntimeError('training dependency probe failed')
    return json.loads(result.stdout)
observed=versions()
if observed!=plan['dependencies']:raise RuntimeError('training dependency version differs')
result=subprocess.run(expand(plan['command']),cwd=root,env=env,check=False)
if result.returncode:sys.exit(result.returncode)
verify()
if versions()!=observed:raise RuntimeError('training dependency version changed')
'''

#: The executor as it actually runs, with the filter program embedded. This is
#: what ``TrainingPlan.executor_sha256`` is the digest of.
TRAINING_BOOTSTRAP=_BOOTSTRAP_TEMPLATE.replace(
    "filter_source=''",'filter_source='+json.dumps(LENGTH_FILTER_SOURCE),1).replace(
    "FILTERED_DIR='';FILTER_NOTE=''",
    'FILTERED_DIR='+json.dumps(_FILTERED_DIR)+';FILTER_NOTE='+json.dumps(_FILTER_NOTE),1)
