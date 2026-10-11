"""Configured compute transport for synchronous evaluation plugins.

This layer owns resource execution, not research decisions or library commands.
Workers receive a frozen candidate/configuration, never the Host runtime context.
"""
from dataclasses import asdict, replace
import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
import re
import shutil
import time
import uuid

from rsiplat.adapters import EvaluationReceipt
from rsiplat.candidate import ArtifactRef
from rsiplat.config_snapshot import freeze_json, thaw_json
from rsiplat.compute.lease import LeaseSpec, Role
from rsiplat.compute.backend import BackendObservationError
from rsiplat.evaluation_backend import EvaluationExecutionError, validate_evaluation_receipt, validate_evaluation_usage
from rsiplat.monitor import payload_digest


def _identity(path):
    path=Path(path)
    if not path.exists() or path.is_symlink():
        raise ValueError('execution input must be an existing regular file or directory')
    items=[path,*path.rglob('*')] if path.is_dir() else [path]
    if any(item.is_symlink() or not (item.is_file() or item.is_dir()) for item in items):
        raise ValueError('execution input contains an unsupported file type')
    return payload_digest(kind='code',answers={},path=path)


def runtime_source_identity():
    """Identity of the package transferred to workers, excluding bytecode caches."""
    root=Path(__file__).parent
    digest=hashlib.sha256()
    first=True
    for path in sorted(root.rglob('*')):
        relative=path.relative_to(root)
        if '__pycache__' in relative.parts or path.suffix=='.pyc':continue
        if path.is_symlink():raise ValueError('runtime package must not contain links')
        if not path.is_file():continue
        if not first:digest.update(b'\0')
        first=False
        digest.update(relative.as_posix().encode());digest.update(b'\0')
        with path.open('rb') as stream:
            for chunk in iter(lambda:stream.read(1<<20),b''):digest.update(chunk)
    return digest.hexdigest()


def execution_config(value):
    if not isinstance(value,Mapping):raise ValueError('evaluation execution must be an object')
    if set(value)-{'transport','lease','python','ready_timeout_s','assets','plugins','runtime_source_sha256'}:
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
            or any(not isinstance(name,str) or not name.startswith('evaluation/') or not name[11:] for name in plugins)
            or len(set(plugins))!=len(plugins)):
        raise ValueError('execution plugins must be distinct evaluation/name entry points')
    digest=value.get('runtime_source_sha256')
    if not isinstance(digest,str) or not re.fullmatch(r'[a-f0-9]{64}',digest):
        raise ValueError('execution runtime_source_sha256 must be a sha256 identity')
    return freeze_json({**value,'lease':lease,'python':python,'ready_timeout_s':ready,'assets':assets,'plugins':plugins})


_BOOTSTRAP = '''import hashlib,json,os,pathlib,sys
request=pathlib.Path(sys.argv[1]).resolve()
root=request.parent
body=json.loads(request.read_text(encoding='utf-8'))
runtime=root/'runtime'/'rsiplat'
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
from rsiplat.evaluation_execution import run_worker_evaluation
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


def _wait_ready(compute,handle,deadline_s):
    deadline=time.monotonic()+deadline_s
    while True:
        remaining=deadline-time.monotonic()
        if remaining<=0:
            raise EvaluationExecutionError('configured resource readiness deadline exceeded',kind='infrastructure')
        try:
            observed=compute.wait(handle,'READY',min(30,remaining))
        except (TimeoutError,BackendObservationError):
            # This observation does not end the allocation or create a new one.
            time.sleep(min(.05,max(0,deadline-time.monotonic())))
            continue
        if getattr(observed,'value',observed)!='READY':
            raise EvaluationExecutionError('evaluation resource did not reach READY',kind='infrastructure')
        return observed


def run_worker_evaluation(body,root):
    """Called only inside the leased environment; has no scheduler/Host object."""
    from rsiplat.evaluation_runtime import default_evaluation_registry, evaluation_adapter_from_config
    target=body['target']
    paths={'{candidate}':str(root/'candidate')}
    for name in body['assets']:paths['{asset:'+name+'}']=str(root/'assets'/name)
    target=_expand_bindings(target,paths)
    inputs={root/'candidate':body['candidate_sha256'],root/'runtime'/'rsiplat':body['runtime_source_sha256']}
    inputs.update({root/'assets'/name:asset['sha256'] for name,asset in body['assets'].items()})
    def verify():
        if any(_identity(path)!=expected for path,expected in inputs.items()):
            raise ValueError('evaluation execution input identity changed')
    verify()
    registry=default_evaluation_registry()
    if body['plugins']:
        from importlib import metadata
        installed=list(metadata.entry_points().select(group='rsiplat.adapters'))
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
        if runtime_source_identity()!=self.execution['runtime_source_sha256']:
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
        runtime=stage/'runtime'/'rsiplat'
        shutil.copytree(Path(__file__).parent,runtime,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        runtime_digest=_identity(runtime)
        expected=self.execution['runtime_source_sha256']
        if expected!=runtime_digest:
            raise EvaluationExecutionError('execution runtime source identity differs',kind='evaluator')
        worker_target=thaw_json(freeze_json(target))
        worker_target['evaluator_runtime'].pop('execution',None)
        worker_target.setdefault('execution_context',{})['candidate_sha256']=digest
        body={'target':worker_target,'candidate_sha256':digest,'runtime_source_sha256':runtime_digest,
              'assets':assets,'plugins':thaw_json(self.execution['plugins'])}
        manifest=stage/'request.json';manifest.write_text(json.dumps(body,ensure_ascii=False,allow_nan=False),encoding='utf-8')
        handle=None
        receipt=None
        try:
            handle=context.compute.lease(thaw_json(self.execution['lease']))
            _wait_ready(context.compute,handle,self.execution['ready_timeout_s'])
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
