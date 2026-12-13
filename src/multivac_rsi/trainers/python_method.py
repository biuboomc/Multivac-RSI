"""Configured editable Python method bundles; no benchmark or ML framework policy."""
from dataclasses import dataclass,field
import json
from pathlib import Path
from collections.abc import Mapping
from multivac_rsi.candidate import ArtifactRef
from multivac_rsi.config_snapshot import freeze_json,thaw_json
from multivac_rsi.compute.lease import LeaseSpec,Role
from multivac_rsi.training import TrainingCapabilities,TrainingPlan
from multivac_rsi.workspace_inputs import workspace_relative
from multivac_rsi.task_actions import TaskActionError


METHOD_RUNNER='''import json,os,pathlib,runpy,sys
bundle,model,recipe,output=map(pathlib.Path,sys.argv[1:5])
entrypoint=pathlib.Path(sys.argv[5]);subdir=sys.argv[6]
entry=(bundle/entrypoint).resolve()
if not entry.is_relative_to(bundle.resolve()) or not entry.is_file():raise RuntimeError('method entrypoint missing or outside bundle')
destination=output/subdir if subdir else output
destination.parent.mkdir(parents=True,exist_ok=True)
os.environ['RSI_TRAINING_BUNDLE']=str(bundle)
sys.path.insert(0,str(bundle))
bindings={'{model}':str(model),'{recipe}':str(recipe),'{output}':str(destination),'{bundle}':str(bundle)}
arguments=json.loads(sys.argv[7])
sys.argv=[str(entry),*[bindings.get(value,value) for value in arguments]]
runpy.run_path(str(entry),run_name='__main__')
'''


def _relative(value,*,glob=False):
    if not isinstance(value,str) or not value:
        raise ValueError('method contract paths must be canonical workspace-relative paths')
    try:relative=workspace_relative(value)
    except TaskActionError as error:raise ValueError('method contract path escapes its declared root') from error
    if str(relative)!=value:raise ValueError('method contract paths must be canonical workspace-relative paths')
    if not glob and any(char in value for char in '*?[]'):raise ValueError('method file paths cannot be patterns')
    return value


@dataclass(frozen=True)
class PythonMethodAdapter:
    lease: LeaseSpec
    algorithm: str
    entrypoint: str
    output_subdir: str = ''
    required_output_files: tuple[str,...] = ()
    nonempty_output_globs: tuple[str,...] = ()
    python: str = 'python3'
    dependencies: Mapping[str,str] = field(default_factory=dict)
    env: Mapping[str,str] = field(default_factory=dict)
    arguments: tuple[str,...] = ('--model','{model}','--recipe','{recipe}','--output','{output}')
    input_paths: Mapping[str,str] = field(default_factory=dict)
    output_path: str = '/job/training/output'
    output_type: str = 'directory'

    def __post_init__(self):
        if not isinstance(self.lease,LeaseSpec) or self.lease.role is not Role.TRAIN:raise ValueError('method training requires a TRAIN lease')
        if not isinstance(self.algorithm,str) or not self.algorithm.strip():raise ValueError('method algorithm must be declared')
        if not isinstance(self.python,str) or not self.python.strip():raise ValueError('method interpreter must be declared')
        _relative(self.entrypoint)
        if (not isinstance(self.arguments,(list,tuple)) or not self.arguments
            or any(not isinstance(value,str) or not value or '\x00' in value for value in self.arguments)):
            raise ValueError('method arguments must be a nonempty argv list')
        bindings={'{model}','{recipe}','{output}','{bundle}'}
        if any(('{' in value or '}' in value) and value not in bindings for value in self.arguments):
            raise ValueError('method arguments contain an unknown or partial path binding')
        if not {'{model}','{output}'}<=set(self.arguments):
            raise ValueError('method arguments must bind the model and output')
        object.__setattr__(self,'arguments',tuple(self.arguments))
        if not isinstance(self.input_paths,Mapping) or not set(self.input_paths)<={'model','data','recipe'}:
            raise ValueError('method input paths must select model, data or recipe')
        from multivac_rsi.training import _training_path
        for value in self.input_paths.values():_training_path(value)
        _training_path(self.output_path)
        if not isinstance(self.output_type,str) or self.output_type not in {'directory','file'}:
            raise ValueError('method output type must be directory or file')
        if self.output_type=='file' and (self.required_output_files or self.nonempty_output_globs):
            raise ValueError('file method outputs cannot declare directory members')
        object.__setattr__(self,'input_paths',freeze_json(self.input_paths))
        if self.output_subdir:_relative(self.output_subdir)
        elif not isinstance(self.output_subdir,str):raise ValueError('method output_subdir must be a string')
        for field_name in ('required_output_files','nonempty_output_globs'):
            values=getattr(self,field_name)
            if not isinstance(values,(list,tuple)) or any(not isinstance(value,str) for value in values) or len(set(values))!=len(values):raise ValueError('method output requirements must be distinct lists')
            for value in values:_relative(value,glob=field_name=='nonempty_output_globs')
            object.__setattr__(self,field_name,tuple(values))
        for name in ('env','dependencies'):
            value=getattr(self,name)
            if not isinstance(value,Mapping) or any(not isinstance(key,str) or not key or not isinstance(item,str) or name=='dependencies' and not item for key,item in value.items()):
                raise ValueError('method environment and dependencies require explicit string values')
            object.__setattr__(self,name,freeze_json(value))

    @property
    def command(self):
        return (self.python,'-c',METHOD_RUNNER,'{input:data}','{input:model}','{config:recipe}','{output}',self.entrypoint,self.output_subdir or '.',json.dumps(list(self.arguments)))

    def capabilities(self):
        return TrainingCapabilities('python_method',frozenset({self.algorithm}),candidate_kinds=frozenset({'weights','final_model'}),
            input_contract={'model':{'type':'artifact'},'data':{'type':'directory','entrypoint':self.entrypoint,
                'editable':'code and auxiliary data inside the declared bundle root'},
                'arguments':list(self.arguments),'argument_bindings':['{model}','{recipe}','{output}','{bundle}'],
                'bundle_env':'RSI_TRAINING_BUNDLE',
                'output':{'subdirectory':self.output_subdir,'required_files':list(self.required_output_files),
                    'nonempty_globs':list(self.nonempty_output_globs),'path':self.output_path,'type':self.output_type},
                'input_paths':thaw_json(self.input_paths)})

    def prepare(self,*,model,data,recipe,artifacts):
        if not isinstance(model,ArtifactRef) or not isinstance(data,ArtifactRef) or not data.is_dir:
            raise ValueError('method inputs require a model artifact and method bundle directory')
        artifacts.resolve(model);bundle=Path(artifacts.resolve(data))
        if not (bundle/self.entrypoint).is_file():raise ValueError('method bundle lacks its configured entrypoint')
        if not isinstance(recipe,Mapping):raise ValueError('method recipe must be an object')
        ref=artifacts.add_text(json.dumps(thaw_json(freeze_json(recipe)),allow_nan=False),'method_recipe.json')
        return TrainingPlan('python_method',self.algorithm,{'model':model,'data':data,'recipe':ref},self.command,self.lease,
            json_inputs=('recipe',),python=self.python,env=self.env,dependencies=self.dependencies,
            output_subdir=self.output_subdir,input_paths=self.input_paths,output_path=self.output_path,output_type=self.output_type)

    def validate_plan(self,plan,*,artifacts):
        if (not isinstance(plan,TrainingPlan) or plan.adapter!='python_method' or plan.algorithm!=self.algorithm
            or plan.lease!=self.lease or plan.command!=self.command or plan.json_inputs!=('recipe',)
            or plan.python!=self.python or plan.output_subdir!=self.output_subdir
            or dict(plan.input_paths)!=dict(self.input_paths) or plan.output_path!=self.output_path or plan.output_type!=self.output_type
            or dict(plan.env)!=dict(self.env) or dict(plan.dependencies)!=dict(self.dependencies)):
            raise ValueError('method plan differs from configured execution')
        if not {'model','data','recipe'}<=set(plan.inputs) or not plan.inputs['data'].is_dir:raise ValueError('method plan inputs differ')
        for ref in plan.inputs.values():artifacts.resolve(ref)
        if not (Path(artifacts.resolve(plan.inputs['data']))/self.entrypoint).is_file():raise ValueError('method entrypoint missing')
        if not isinstance(json.loads(artifacts.read_text(plan.inputs['recipe'])),dict):raise ValueError('method recipe must be an object')

    def validate_authorized_recipe(self,plan,expected,*,artifacts):
        if json.loads(artifacts.read_text(plan.inputs['recipe']))!=expected:raise ValueError('method recipe differs from authorized changes')

    def _validation_hint(self,root: Path) -> str:
        entries=sorted(item.name + ('/' if item.is_dir() else '') for item in root.iterdir())
        shown=entries[:10]
        extra=' ...' if len(entries)>10 else ''
        hint=f'found top-level entries {shown}{extra}'
        if self.output_subdir and (root/self.output_subdir).is_dir():
            hint += (
                f'; detected nested {self.output_subdir}/ subdirectory -- '
                f'--output already resolves to {self.output_subdir}, so save files directly into --output'
            )
        return hint

    def validate_result(self,result,*,artifacts):
        if result.ok and self.output_type=='directory':
            root=Path(artifacts.resolve(result.candidate.artifacts[0]))
            missing=[name for name in self.required_output_files if not (root/name).is_file()]
            if missing:
                raise ValueError(f'method output lacks required files: missing {missing}; {self._validation_hint(root)}')
            for pattern in self.nonempty_output_globs:
                if not any(path.is_file() and path.stat().st_size>0 for path in root.glob(pattern)):
                    raise ValueError(f'method output lacks required nonempty artifacts matching {pattern!r}; {self._validation_hint(root)}')
        return result

    def train(self,plan,*,service,artifacts,parent=None):
        self.validate_plan(plan,artifacts=artifacts)
        return self.validate_result(service.run_plan(plan,parent=parent),artifacts=artifacts)

    def collect(self,plan,*,service,artifacts,lease,request_id,parent=None):
        self.validate_plan(plan,artifacts=artifacts)
        return self.validate_result(service.collect_plan(plan,lease,request_id,parent=parent),artifacts=artifacts)
