"""Compose registered evaluators; no benchmark, model or scheduler semantics."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Mapping

from rsiplat.adapters import EvaluationReceipt
from rsiplat.config_snapshot import thaw_json
from rsiplat.evaluation_backend import EvaluationExecutionError
from rsiplat.monitor import payload_digest


def group_fingerprint(targets) -> str:
    manifest={'implementation':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'targets':thaw_json(targets),'metric_names':'target_id/metric_id','execution':'sequential'}
    return 'evaluation-group@sha256:'+hashlib.sha256(json.dumps(manifest,sort_keys=True,
        separators=(',',':'),allow_nan=False).encode()).hexdigest()


def configured_group(target: Mapping[str, object]) -> list[dict]:
    runtime=target.get('evaluator_runtime',{})
    children=thaw_json(runtime.get('targets'))
    if not isinstance(children,list) or len(children)<2 or not all(isinstance(t,dict) for t in children):
        raise ValueError('evaluation group requires at least two target configurations')
    ids=[t.get('id') for t in children]
    if any(not isinstance(i,str) or not i for i in ids) or len(set(ids))!=len(ids):
        raise ValueError('evaluation group target IDs must be unique nonempty strings')
    names=[]
    for child in children:
        if child.get('candidate_kind')!=target.get('candidate_kind'):
            raise ValueError('evaluation group targets must accept the same candidate kind')
        if child.get('feedback','aggregate') not in {'aggregate','none'}:
            raise ValueError('evaluation group supports aggregate or none feedback')
        if not child.get('evaluator_runtime',{}).get('fingerprint'):
            raise ValueError('each evaluation group target requires its own protocol fingerprint')
        metrics=child.get('metrics')
        if not isinstance(metrics,list) or not metrics or not all(isinstance(m,dict) and isinstance(m.get('id'),str) and m['id'] for m in metrics):
            raise ValueError('evaluation group requires declared component metrics')
        names.extend(child['id']+'/'+m['id'] for m in metrics)
    if len(set(names))!=len(names):
        raise ValueError('evaluation group metric namespaces collide')
    if runtime.get('fingerprint')!=group_fingerprint(children):
        raise ValueError('evaluation group protocol fingerprint mismatch')
    return children


class GroupEvaluationAdapter:
    name='evaluation_group'

    def __init__(self,target,registry,runtime_context=None):
        self.children=configured_group(target)
        self.registry=registry;self.runtime_context=runtime_context;self._receipt=None
        self.fingerprint=target['evaluator_runtime']['fingerprint']
        from rsiplat.evaluation_runtime import evaluation_backend_from_config
        for child in self.children:
            backend=evaluation_backend_from_config(child,registry=registry,runtime_context=runtime_context)
            close=getattr(backend,'close',None)
            if callable(close):close()

    def prepare(self,target,*,run_dir):
        configured_group(target)
        return Path(run_dir)

    def score(self,candidate,target,*,run_dir):
        from rsiplat.evaluation_runtime import evaluation_backend_from_config
        children=configured_group(target)
        if target['evaluator_runtime']['fingerprint']!=self.fingerprint:
            raise EvaluationExecutionError('group adapter protocol changed',kind='evaluator')
        context=thaw_json(target.get('execution_context',{}))
        digest=context.get('candidate_sha256')
        if not isinstance(digest,str) or not digest:
            raise EvaluationExecutionError('group requires a frozen candidate identity',kind='evaluator')
        path=Path(candidate)
        def check_candidate():
            if not path.exists() or payload_digest(kind=str(target['candidate_kind']),answers={},path=path)!=digest:
                raise EvaluationExecutionError('group frozen candidate content changed',kind='evaluator')
        check_candidate()
        metrics={};receipts=[]
        for index,child in enumerate(children):
            child={**child,'execution_context':context}
            backend=evaluation_backend_from_config(child,registry=self.registry,runtime_context=self.runtime_context)
            try:
                # Index-based paths keep user target IDs out of filesystem traversal.
                component_dir=Path(run_dir)/'components'/str(index)
                handle=backend.evaluate(candidate,child,run_dir=component_dir)
                while True:
                    status=backend.wait(handle,timeout_s=30)
                    if status.state in {'completed','failed','cancelled'}:break
                if status.state!='completed':
                    failure=status.failure
                    raise EvaluationExecutionError('component evaluation did not complete',
                        kind=failure.kind if failure else 'unknown',retryable=False)
                receipt=backend.receipt(handle)
                if receipt is None or receipt.model_fingerprint!=digest:
                    raise EvaluationExecutionError('component candidate identity mismatch',kind='evaluator')
                if receipt.evaluator_fingerprint!=child['evaluator_runtime']['fingerprint']:
                    raise EvaluationExecutionError('component protocol identity mismatch',kind='evaluator')
                check_candidate()
                for goal in child['metrics']:
                    value=receipt.metrics.get(goal['id'])
                    if isinstance(value,bool) or not isinstance(value,(float,int)) or not math.isfinite(value):
                        raise EvaluationExecutionError('missing or invalid component metric',kind='evaluator')
                    metrics[child['id']+'/'+goal['id']]=float(value)
                receipts.append({'target_id':child['id'],'handle':{'id':handle.id,'backend':handle.backend,
                    'run_dir':str(handle.run_dir)},'evaluator_fingerprint':receipt.evaluator_fingerprint,
                    'model_fingerprint':receipt.model_fingerprint,'metrics':dict(receipt.metrics),
                    'artifact':receipt.artifact,'metadata':thaw_json(receipt.metadata),'usage':thaw_json(backend.usage(handle))})
            finally:
                close=getattr(backend,'close',None)
                if callable(close):close()
        manifest=Path(run_dir)/'group_receipts.json'
        manifest.write_text(json.dumps(receipts,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        self._receipt=EvaluationReceipt(self.name,target['evaluator_runtime']['fingerprint'],digest,metrics,
            artifact=str(manifest),metadata={'component_count':len(receipts),'private_component_receipts':str(manifest)})
        return self._receipt

    def receipt(self):return self._receipt

    def project_feedback(self,receipt,*,policy):
        allowed=set(policy.get('metrics',()))
        return {'metrics':{k:v for k,v in receipt.metrics.items() if k in allowed}}
