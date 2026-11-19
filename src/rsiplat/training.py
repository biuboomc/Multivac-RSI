"""Library-independent, immutable training plans and adapter contracts."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import math
from typing import Mapping, Protocol
import re
from pathlib import PurePosixPath
from types import MappingProxyType

from rsiplat.candidate import ArtifactRef
from rsiplat.compute.lease import LeaseSpec, Role
from rsiplat.config_snapshot import freeze_json, thaw_json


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
    executor_sha256: str = field(init=False)

    def __post_init__(self):
        if self.output_subdir:
            from rsiplat.workspace_inputs import workspace_relative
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
        reserved=[PurePosixPath('/job/training/request.json'),PurePosixPath('/job/training/config')]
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
        object.__setattr__(self,'executor_sha256',hashlib.sha256(TRAINING_BOOTSTRAP.encode()).hexdigest())
        json.dumps(self.to_dict(),allow_nan=False)

    def input_refs(self):return dict(self.inputs)

    def input_path(self,name):return self.input_paths.get(name,'/job/training/inputs/'+name)

    @property
    def output_artifact_path(self):return self.output_path+('/'+self.output_subdir if self.output_subdir else '')

    def to_dict(self):
        lease=asdict(self.lease);lease['role']=self.lease.role.value
        return {'schema_version':'rsiplat.training_plan.v3','adapter':self.adapter,'algorithm':self.algorithm,
            'inputs':{key:asdict(value) for key,value in self.inputs.items()},'command':list(self.command),'lease':lease,'json_inputs':list(self.json_inputs),
            'python':self.python,'env':thaw_json(self.env),'dependencies':thaw_json(self.dependencies),
            'metadata':thaw_json(self.metadata),'output_subdir':self.output_subdir,'executor_sha256':self.executor_sha256,
            'input_paths':thaw_json(self.input_paths),'output_path':self.output_path,'output_type':self.output_type}

    @property
    def sha256(self):
        return hashlib.sha256(json.dumps(self.to_dict(),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

    @classmethod
    def from_dict(cls,value):
        required={'schema_version','adapter','algorithm','inputs','command','lease','json_inputs','python','env','dependencies','metadata','output_subdir','executor_sha256','input_paths','output_path','output_type'}
        if not isinstance(value,Mapping) or set(value)!=required or value['schema_version']!='rsiplat.training_plan.v3':
            raise ValueError('retained training plan schema differs')
        lease=dict(value['lease']);lease['role']=Role(lease['role'])
        plan=cls(adapter=value['adapter'],algorithm=value['algorithm'],
            inputs={name:ArtifactRef(**ref) for name,ref in value['inputs'].items()},command=tuple(value['command']),
            lease=LeaseSpec(**lease),json_inputs=tuple(value['json_inputs']),python=value['python'],env=value['env'],
            dependencies=value['dependencies'],metadata=value['metadata'],output_subdir=value['output_subdir'],
            input_paths=value['input_paths'],output_path=value['output_path'],output_type=value['output_type'])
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


def prepare_training_request(adapter,*,policy,changes,model,data,artifacts):
    """Compile Agent changes against startup authority, not a replacement recipe."""
    if not isinstance(policy,TrainingRecipePolicy):raise TypeError('training requires a typed recipe policy')
    plan=adapter.prepare(model=model,data=data,recipe=policy.apply(changes),artifacts=artifacts)
    if not isinstance(plan,TrainingPlan):raise TypeError('training adapter must return a typed plan')
    capabilities=adapter.capabilities()
    if not isinstance(capabilities,TrainingCapabilities) or plan.adapter!=capabilities.name or plan.algorithm not in capabilities.algorithms:
        raise ValueError('prepared training plan differs from declared capabilities')
    return replace(plan,metadata={**thaw_json(plan.metadata),'recipe_policy_sha256':policy.sha256,
                                 'recipe_changes':thaw_json(freeze_json(changes)),
                                 'requested_model_sha256':model.sha256,'requested_data_sha256':data.sha256})


# The bootstrap is framework-independent. It checks artifact identities, binds
# logical paths inside the unit and launches one configured training command.
TRAINING_BOOTSTRAP='''import hashlib,json,os,pathlib,re,subprocess,sys
request=pathlib.Path(sys.argv[1]).resolve();root=request.parent
plan=json.loads(request.read_text(encoding='utf-8'))
if plan.get('schema_version')!='rsiplat.training_plan.v3':raise RuntimeError('training plan schema differs')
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
# Environment values are the one place a binding stands beside other text:
# PYTHONPATH is a list, and a platform directory has to go in front of whatever
# the configuration put there. Nowhere else, because everywhere else the text
# is not ours: a recipe's prompt template may hold {output} as a brace field
# rather than a path -- an llamafactory template joins instruction, input and
# output as brace fields -- and a command element may be program text or JSON
# with braces in it. Those must come through untouched.
def expand_env(value):
    text=str(value)
    if text in bindings:return bindings[text]
    for token,bound in bindings.items():
        if token in text:text=text.replace(token,bound)
    if text.startswith(('{input:','{config:')):raise RuntimeError('unknown training path binding')
    return text
(root/'config').mkdir(exist_ok=True)
for name in plan['json_inputs']:
    value=json.loads(input_path(name).read_text(encoding='utf-8'))
    (root/'config'/(name+'.json')).write_text(json.dumps(expand(value),ensure_ascii=False,allow_nan=False),encoding='utf-8')
env=os.environ.copy();env.update({k:expand_env(v) for k,v in plan['env'].items()});env['PYTHONDONTWRITEBYTECODE']='1'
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
