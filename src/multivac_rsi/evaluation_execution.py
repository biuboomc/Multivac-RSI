"""Configured compute transport for synchronous evaluation plugins.

This layer owns resource execution, not research decisions or library commands.
Workers receive a frozen candidate/configuration, never the Host runtime context.
"""
from dataclasses import asdict, replace
import hashlib
import json
import os
import math
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
import re
import shutil
import uuid

from multivac_rsi.adapters import EvaluationReceipt
from multivac_rsi.candidate import ArtifactRef
from multivac_rsi.config_snapshot import freeze_json, thaw_json
from multivac_rsi.compute.lease import LeaseSpec, Role
from multivac_rsi.compute.readiness import wait_compute_ready, ResourceReadinessError
from multivac_rsi.evaluation_backend import EvaluationExecutionError, validate_evaluation_receipt, validate_evaluation_usage
from multivac_rsi.monitor import payload_digest


def _identity(path):
    path=Path(path)
    if not path.exists() or path.is_symlink():
        raise ValueError('execution input must be an existing regular file or directory')
    items=[path,*path.rglob('*')] if path.is_dir() else [path]
    if any(item.is_symlink() or not (item.is_file() or item.is_dir()) for item in items):
        raise ValueError('execution input contains an unsupported file type')
    return payload_digest(kind='code',answers={},path=path)


def runtime_source_identity(packages=()):
    """Identity of the runtime transferred to workers, excluding bytecode caches.

    The runtime is ``multivac_rsi`` plus the top-level ``packages`` a plugin names
    (:func:`multivac_rsi.plugin_trees.runtime_packages`), each at ``<package>/`` --
    the layout the worker receives it in, so this is the digest
    ``payload_digest`` computes over that directory. A plugin's own code
    reaches the worker this way, pinned beside the platform's, and never
    because a distribution happens to be installed in the worker's image.
    """
    from multivac_rsi.plugin_trees import package_files, runtime_packages
    files=[]
    for package in ('multivac_rsi',*runtime_packages(list(packages))):
        files.extend((PurePosixPath(package)/relative,path) for relative,path in package_files(package))
    digest=hashlib.sha256()
    first=True
    for relative,path in sorted(files):
        if not first:digest.update(b'\0')
        first=False
        digest.update(relative.as_posix().encode());digest.update(b'\0')
        with path.open('rb') as stream:
            for chunk in iter(lambda:stream.read(1<<20),b''):digest.update(chunk)
    return digest.hexdigest()


def execution_config(value):
    if not isinstance(value,Mapping):raise ValueError('evaluation execution must be an object')
    if set(value)-{'transport','lease','python','ready_timeout_s','assets','plugins','runtime_packages',
                   'runtime_source_sha256'}:
        raise ValueError('unknown evaluation execution fields')
    if value.get('transport')!='compute':raise ValueError('execution.transport must be compute')
    lease=value.get('lease')
    if not isinstance(lease,Mapping) or set(lease)-{'role','image','timeout_s','gpu','gpu_mem_gb','cpu','mem_gb','disk_gb','label'}:
        raise ValueError('execution.lease must contain only resource fields')
    lease=dict(lease)
    if lease.get('role','heval')!='heval':raise ValueError('fixed evaluation execution requires the heval role')
    lease['role']='heval'
    for key in ('timeout_s','gpu','gpu_mem_gb','mem_gb','disk_gb'):
        if key in lease and lease[key] is not None and type(lease[key]) is not int:
            raise ValueError('execution lease integer resources must be integers')
    if 'cpu' in lease and (type(lease['cpu']) not in (int,float) or not math.isfinite(lease['cpu'])):
        raise ValueError('execution lease cpu must be numeric')
    if not isinstance(lease.get('image'),str) or not lease['image'].strip():
        raise ValueError('execution lease image is required')
    # Use the existing resource contract instead of a library-specific shape.
    LeaseSpec(**{**lease,'role':Role.HEVAL})
    python=value.get('python','python3')
    ready=value.get('ready_timeout_s',3600)
    if not isinstance(python,str) or not python.strip() or type(ready) is not int or ready<=0:
        raise ValueError('execution python and ready_timeout_s are invalid')
    assets=value.get('assets',{})
    if not isinstance(assets,Mapping):raise ValueError('execution assets must be an object')
    for name,asset in assets.items():
        if (not isinstance(name,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}',name)
                or not isinstance(asset,Mapping) or set(asset)!={'source','sha256'}
                or not isinstance(asset['source'],str) or not asset['source'].strip()
                or not isinstance(asset['sha256'],str) or not re.fullmatch(r'[a-f0-9]{64}',asset['sha256'])):
            raise ValueError('execution assets require names, source paths and sha256 identities')
    plugins=value.get('plugins',[])
    if (not isinstance(plugins,(list,tuple))
            or any(not isinstance(name,str) or not name.startswith('evaluation/') or not name[11:] or '=' in name
                   for name in plugins)
            or len(set(plugins))!=len(plugins)):
        raise ValueError('execution plugins must be distinct evaluation/name entry points')
    from multivac_rsi.plugin_trees import runtime_packages
    packages=list(runtime_packages(list(value.get('runtime_packages',[]))))
    digest=value.get('runtime_source_sha256')
    if not isinstance(digest,str) or not re.fullmatch(r'[a-f0-9]{64}',digest):
        raise ValueError('execution runtime_source_sha256 must be a sha256 identity')
    return freeze_json({**value,'lease':lease,'python':python,'ready_timeout_s':ready,'assets':assets,'plugins':plugins,
                        'runtime_packages':packages})


_BOOTSTRAP = '''import hashlib,json,os,pathlib,sys
request=pathlib.Path(sys.argv[1]).resolve()
root=request.parent
body=json.loads(request.read_text(encoding='utf-8'))
runtime=root/'runtime'
h=hashlib.sha256();first=True
for item in sorted(runtime.rglob('*')):
    if item.is_symlink():raise RuntimeError('runtime source contains a link')
    if not item.is_file():continue
    if not first:h.update(b'\\0')
    first=False;h.update(item.relative_to(runtime).as_posix().encode());h.update(b'\\0')
    with item.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1048576),b''):h.update(chunk)
if h.hexdigest()!=body['runtime_source_sha256']:raise RuntimeError('runtime source identity differs')
sys.dont_write_bytecode=True
os.environ['PYTHONDONTWRITEBYTECODE']='1'
sys.path.insert(0,str(root/'runtime'))
from multivac_rsi.evaluation_execution import run_worker_evaluation
run_worker_evaluation(body,root)
'''


def _expand_bindings(value,paths):
    if isinstance(value,str):
        if value in paths:return paths[value]
        match=re.fullmatch(r'(\{asset:[A-Za-z0-9_-]+\})([@/].*)',value)
        if match and match[1] in paths:
            if match[2].startswith('/') and ('..' in PurePosixPath(match[2]).parts or '\\' in match[2]):
                raise ValueError('evaluation asset suffix must stay within the bound asset')
            return paths[match[1]]+match[2]
        if value.startswith('{asset:'):raise ValueError('unknown evaluation asset binding')
        return value
    if isinstance(value,list):return [_expand_bindings(item,paths) for item in value]
    if isinstance(value,dict):return {key:_expand_bindings(item,paths) for key,item in value.items()}
    return value


#: Triton's cache manager for a scorer under the lease boundary. Landlock ABI 1
#: refuses a rename across directories, which is how Triton's own manager
#: publishes a compiled kernel; the kernels then fall back to CPU and a scorer
#: such as lm-eval crashes. This one publishes within the destination's own
#: directory and changes nothing else (multivac_rsi/runtime_adapters/triton_atomic.py).
TRITON_CACHE_MANAGER='multivac_rsi.runtime_adapters.triton_atomic:SameDirectoryFileCacheManager'


def scorer_environment(root,environ):
    """The variables every scorer process the evaluation lease starts inherits.

    A configuration should not have to know the lease's internal paths or the
    Triton workaround, so the lease runner supplies them: the job's runtime
    (multivac_rsi and the plugin's packages) importable, the same-directory cache
    manager, and a per-lease Triton cache directory. A name the environment
    already sets is left alone, and the evaluation's own env is applied by
    the adapter on top of this, so the configuration still overrides each one.
    """
    root=Path(root)
    runtime=str(root/'runtime')
    out={}
    if not environ.get('TRITON_CACHE_MANAGER'):out['TRITON_CACHE_MANAGER']=TRITON_CACHE_MANAGER
    if not environ.get('TRITON_CACHE_DIR'):out['TRITON_CACHE_DIR']=str(root/'cache'/'triton')
    paths=[entry for entry in str(environ.get('PYTHONPATH','')).split(os.pathsep) if entry]
    if runtime not in paths:out['PYTHONPATH']=os.pathsep.join([runtime,*paths])
    return out


def run_worker_evaluation(body,root):
    """Called only inside the leased environment; has no scheduler/Host object."""
    from multivac_rsi.evaluation_runtime import default_evaluation_registry, evaluation_adapter_from_config
    target=body['target']
    paths={'{candidate}':str(root/'candidate')}
    for name in body['assets']:paths['{asset:'+name+'}']=str(root/'assets'/name)
    target=_expand_bindings(target,paths)
    inputs={root/'candidate':body['candidate_sha256'],root/'runtime':body['runtime_source_sha256']}
    inputs.update({root/'assets'/name:asset['sha256'] for name,asset in body['assets'].items()})
    def verify():
        if any(_identity(path)!=expected for path,expected in inputs.items()):
            raise ValueError('evaluation execution input identity changed')
    verify()
    supplied=scorer_environment(root,os.environ)
    if 'TRITON_CACHE_DIR' in supplied:Path(supplied['TRITON_CACHE_DIR']).mkdir(parents=True,exist_ok=True)
    os.environ.update(supplied)
    # A worker has no distribution metadata: the adapter its request names is
    # registered from the reference the controller resolved, and its code is
    # in the digest-pinned runtime beside multivac_rsi.
    from multivac_rsi.evaluation_runtime import register_adapter_reference
    registry=default_evaluation_registry(discover=False)
    if body.get('adapter_reference'):
        register_adapter_reference(registry,target['adapter'],body['adapter_reference'])
    if body['plugins']:
        from importlib import metadata
        installed=list(metadata.entry_points().select(group='multivac_rsi.adapters'))
        selected=[]
        for name in body['plugins']:
            matches=[entry for entry in installed if entry.name.replace('.','/',1)==name]
            if len(matches)!=1:raise ValueError('worker evaluation plugin unavailable or ambiguous')
            selected.extend(matches)
        registry.load_entry_points(entries=selected)
    adapter=evaluation_adapter_from_config(target,registry=registry)
    output=root/'output'
    output.mkdir(parents=True,exist_ok=True)
    receipt=adapter.score(root/'candidate',target,run_dir=output)
    receipt=validate_evaluation_receipt(receipt,target,candidate_sha256=body['candidate_sha256'])
    verify()
    raw={'adapter':receipt.adapter,'evaluator_fingerprint':receipt.evaluator_fingerprint,
         'model_fingerprint':receipt.model_fingerprint,'metrics':dict(receipt.metrics),
         'metadata':thaw_json(receipt.metadata)}
    (output/'worker_receipt.json').write_text(json.dumps(raw,ensure_ascii=False,allow_nan=False),encoding='utf-8')


class ComputeEvaluationAdapter:
    def __init__(self,adapter,target,execution,context):
        if context is None:raise ValueError('compute evaluation requires a Host runtime_context')
        self.adapter,self.name=adapter,adapter.name
        self.target=freeze_json(target)
        self.execution=execution_config(execution)
        from multivac_rsi.evaluation_runtime import adapter_package, adapter_reference
        name=str(target.get('adapter') or '')
        self.adapter_reference=adapter_reference(name)
        package=adapter_package(name)
        if package!='multivac_rsi' and package not in self.execution['runtime_packages']:
            raise ValueError('evaluation adapter '+name+' lives in package '+package
                             +', which execution.runtime_packages does not carry to the worker')
        if runtime_source_identity(self.execution['runtime_packages'])!=self.execution['runtime_source_sha256']:
            raise ValueError('evaluation execution runtime source differs from configured identity')
        if getattr(adapter,'timeout_s',7200)>self.execution['lease']['timeout_s']:
            raise ValueError('evaluation execution lease timeout cannot be shorter than scorer timeout')
        self.context=context
        self._last=None
        self._usage={}

    def prepare(self,target,*,run_dir):
        Path(run_dir).mkdir(parents=True,exist_ok=True)
        return Path(run_dir)

    def score(self,candidate,target,*,run_dir):
        self._last=None
        self._usage={}
        expected=thaw_json(self.target);actual=thaw_json(freeze_json(target))
        expected.pop('execution_context',None);actual.pop('execution_context',None)
        if actual!=expected:
            raise EvaluationExecutionError('evaluation execution protocol differs from configured authority',kind='evaluator')
        run=Path(run_dir);run.mkdir(parents=True,exist_ok=True)
        stage=run/('compute_stage_'+uuid.uuid4().hex)
        stage.mkdir()
        context=self.context
        digest=_identity(candidate)
        declared=target.get('execution_context',{}).get('candidate_sha256')
        if declared is not None and declared!=digest:
            raise EvaluationExecutionError('candidate identity differs before transfer',kind='candidate')
        assets=thaw_json(self.execution['assets'])
        for value in assets.values():
            if _identity(value['source'])!=value['sha256']:
                raise EvaluationExecutionError('fixed execution asset identity differs',kind='evaluator')
        from multivac_rsi.plugin_trees import package_dir
        runtime=stage/'runtime'
        for package in ('multivac_rsi',*self.execution['runtime_packages']):
            shutil.copytree(package_dir(package),runtime/package,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        runtime_digest=_identity(runtime)
        expected=self.execution['runtime_source_sha256']
        if expected!=runtime_digest:
            raise EvaluationExecutionError('execution runtime source identity differs',kind='evaluator')
        worker_target=thaw_json(freeze_json(target))
        worker_target['evaluator_runtime'].pop('execution',None)
        worker_target.setdefault('execution_context',{})['candidate_sha256']=digest
        body={'target':worker_target,'candidate_sha256':digest,'runtime_source_sha256':runtime_digest,
              'assets':assets,'plugins':thaw_json(self.execution['plugins']),
              'adapter_reference':self.adapter_reference}
        manifest=stage/'request.json';manifest.write_text(json.dumps(body,ensure_ascii=False,allow_nan=False),encoding='utf-8')
        handle=None
        receipt=None
        try:
            handle=context.compute.lease(thaw_json(self.execution['lease']))
            try:wait_compute_ready(context.compute,handle,self.execution['ready_timeout_s'])
            except ResourceReadinessError as error:
                raise EvaluationExecutionError(str(error),kind='infrastructure') from error
            root='/job/evaluation'
            context.compute.put(handle,str(stage/'runtime'),root+'/runtime')
            context.compute.put(handle,str(candidate),root+'/candidate')
            context.compute.put(handle,str(manifest),root+'/request.json')
            for name,value in assets.items():context.compute.put(handle,value['source'],root+'/assets/'+name)
            result=context.compute.exec(handle,[self.execution['python'],'-c',_BOOTSTRAP,root+'/request.json'],
                timeout_s=self.execution['lease']['timeout_s'])
            (run/'compute_execution.json').write_text(json.dumps(asdict(result),ensure_ascii=False,indent=2),encoding='utf-8')
            if result.exit_code!=0 or result.timed_out:
                raise EvaluationExecutionError('worker evaluation did not complete',kind='evaluator')
            artifact=context.compute.get(handle,root+'/output')
            if isinstance(artifact,ArtifactRef):
                source=context.artifacts.restore(json.dumps(asdict(artifact)),destination=run/'compute_output')
            elif isinstance(artifact,str):
                source=context.artifacts.restore(artifact,destination=run/'compute_output')
            else:
                raise EvaluationExecutionError('compute download must return an artifact reference',kind='infrastructure')
            source=Path(source)
            raw=json.loads((source/'worker_receipt.json').read_text(encoding='utf-8'))
            receipt=EvaluationReceipt(**raw,artifact=str(source/'worker_receipt.json'))
            receipt=validate_evaluation_receipt(receipt,target,candidate_sha256=digest)
            if _identity(candidate)!=digest or any(_identity(value['source'])!=value['sha256'] for value in assets.values()):
                raise EvaluationExecutionError('execution inputs changed during scoring',kind='evaluator')
        finally:
            if handle is not None:
                try:context.compute.release(handle)
                except Exception as error:
                    raise EvaluationExecutionError('evaluation resource release failed',kind='infrastructure') from error
                usage=thaw_json(validate_evaluation_usage(context.compute.usage(handle)))
                self._usage=usage
                evidence={'lease_id':str(handle),'requested_image':self.execution['lease']['image'],
                          'candidate_sha256':digest,'runtime_source_sha256':runtime_digest,'usage':usage}
                (run/'compute_usage.json').write_text(json.dumps(evidence,indent=2,allow_nan=False),encoding='utf-8')
                context.journal.append('evaluation_compute_released',**evidence)
        receipt=replace(receipt,metadata={**thaw_json(receipt.metadata),'execution':evidence})
        self._last=validate_evaluation_receipt(receipt,target,candidate_sha256=digest)
        return self._last

    def receipt(self):return self._last

    def usage(self):return dict(self._usage)

    def project_feedback(self,receipt,*,policy):
        return self.adapter.project_feedback(receipt,policy=policy)


def configured_scoring_adapter(factory,target,runtime_context=None):
    runtime=target.get('evaluator_runtime',{})
    execution=runtime.get('execution')
    if execution is None:return factory(target)
    execution_config(execution)
    configured=thaw_json(freeze_json(target))
    configured['evaluator_runtime'].pop('execution')
    paths={'{asset:'+name+'}':asset['source'] for name,asset in execution['assets'].items()} if 'assets' in execution else {}
    configured=_expand_bindings(configured,paths)
    return ComputeEvaluationAdapter(factory(configured),target,execution,runtime_context)
