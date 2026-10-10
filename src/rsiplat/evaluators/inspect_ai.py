"""Inspect AI native task bridge; task implementation stays Host-owned.

Trusted task factories accept a candidate path, e.g. a policy prompt file.
Candidate code is never imported by this bridge. Tasks requiring code execution
must supply their own isolated environment through a Compute-backed plugin.
"""
from __future__ import annotations

import hashlib
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import sys
from rsiplat.evaluation_runtime import CommandEvaluationAdapter, EvaluationRuntimeError
from rsiplat.monitor import payload_digest


def protocol_fingerprint(target):
    runtime=dict(target['evaluator_runtime'])
    task_file=Path(runtime['task'].split('@',1)[0])
    if task_file.is_symlink() or not task_file.is_file():
        raise ValueError('Inspect task must be a trusted regular file')
    if 'candidate' in runtime.get('task_args',{}):
        raise ValueError('Inspect candidate is bound by the platform')
    identity={key:runtime.get(key) for key in
        ('version','task_args','model','model_args','base_url','generation','timeout_s')}
    identity.update({'suite':target['suite'],'split':target.get('split'),
        'task_entry':runtime['task'].partition('@')[2],
        'task_sha256':hashlib.sha256(task_file.read_bytes()).hexdigest(),
        'bridge_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'protected_assets':{name:hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for name,path in runtime.get('protected_assets',{}).items()}})
    return 'inspect-ai@sha256:'+hashlib.sha256(json.dumps(identity,
        sort_keys=True,allow_nan=False).encode()).hexdigest()


def candidate_digest(candidate):
    path=Path(candidate)
    if path.is_symlink() or not path.is_file():
        raise ValueError('Inspect policy candidate must be a regular file')
    return payload_digest(kind='code',answers={},path=path)


class InspectAiAdapter(CommandEvaluationAdapter):
    @classmethod
    def from_target(cls,target):
        runtime=target['evaluator_runtime']
        if runtime.get('fingerprint')!=protocol_fingerprint(target):
            raise ValueError('Inspect evaluator protocol fingerprint differs')
        if [metric['id'] for metric in target['metrics']]==[]:
            raise ValueError('Inspect target must select native metrics')
        timeout=runtime.get('timeout_s',7200)
        if type(timeout) is not int or timeout<1:
            raise ValueError('Inspect timeout must be a positive integer')
        return cls(name='inspect_ai',evaluator_fingerprint=runtime['fingerprint'],
            command=(str(runtime.get('python') or sys.executable),'-m',
                'rsiplat.evaluators.inspect_ai','--candidate','{candidate}',
                '--target','{target}','--receipt','{receipt}'),
            timeout_s=timeout)

    def score(self,candidate,target,*,run_dir):
        self._last_receipt=None
        digest=candidate_digest(candidate)
        if target.get('execution_context',{}).get('candidate_sha256')!=digest:
            raise ValueError('Inspect candidate differs from frozen submission')
        if protocol_fingerprint(target)!=self.evaluator_fingerprint:
            raise ValueError('Inspect protected protocol changed')
        result=super().score(candidate,target,run_dir=run_dir)
        try:
            if (result.model_fingerprint!=digest or candidate_digest(candidate)!=digest
                or result.evaluator_fingerprint!=self.evaluator_fingerprint
                or protocol_fingerprint(target)!=self.evaluator_fingerprint):
                raise ValueError('Inspect candidate or evaluator changed during scoring')
            required={row['id'] for row in target['metrics']}
            if not required <= result.metrics.keys() or not all(
                math.isfinite(result.metrics[key]) for key in required):
                raise ValueError('Inspect result lacks selected finite native metrics')
            raw=json.loads((Path(run_dir)/'receipt.json').read_text(encoding='utf-8'))
            metadata=raw.get('metadata',{})
            result=replace(result,metadata={**result.metadata,**{key:metadata[key] for key in
                ('library_version','completed_samples','native_tool_messages','test_model_override')
                if key in metadata}})
            self._last_receipt=result
            return result
        except Exception:
            self._last_receipt=None
            raise


def native_receipt(candidate,target,*,run_dir,model_override=None):
    """Execute the library; model_override is for explicitly labelled tests."""
    import inspect_ai
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import GenerateConfig, get_model
    runtime=target['evaluator_runtime']
    fingerprint=protocol_fingerprint(target)
    if runtime['fingerprint']!=fingerprint or inspect_ai.__version__!=runtime['version']:
        raise ValueError('Inspect implementation or library version differs')
    digest=candidate_digest(candidate)
    if target.get('execution_context',{}).get('candidate_sha256')!=digest:
        raise ValueError('Inspect candidate differs from frozen submission')
    model=model_override
    if model is None:
        key_name=runtime.get('api_key_env')
        key=os.environ.get(key_name) if key_name else None
        if key_name and not key:
            raise ValueError('Inspect target model credential is unavailable')
        model=get_model(runtime['model'],base_url=runtime.get('base_url'),api_key=key,
            config=GenerateConfig(**runtime.get('generation',{})),
            **runtime.get('model_args',{}))
    logs=inspect_eval(runtime['task'],model=model,
        task_args=dict(runtime.get('task_args',{}),candidate=str(Path(candidate).resolve())),
        log_dir=str(Path(run_dir)/'private_native_logs'),log_format='json',
        display='none',retry_on_error=0,fail_on_error=True,max_samples=1)
    if len(logs)!=1 or logs[0].status!='success':
        raise EvaluationRuntimeError('Inspect native task did not complete successfully')
    log=logs[0]
    if (log.eval.task!=target['suite'] or log.eval.task_args.get('candidate')!=str(Path(candidate).resolve())
        or (target.get('split') and (log.eval.metadata or {}).get('split')!=target['split'])):
        raise ValueError('Inspect executed task or split differs from selected protocol')
    if log.results is None or log.results.completed_samples!=log.results.total_samples:
        raise ValueError('Inspect task has incomplete sample results')
    metrics={f'{scorer.name}.{name}':float(metric.value)
        for scorer in log.results.scores for name,metric in scorer.metrics.items()}
    if candidate_digest(candidate)!=digest or protocol_fingerprint(target)!=fingerprint:
        raise ValueError('Inspect candidate or protected inputs changed during evaluation')
    tool_messages=sum(message.role=='tool' for sample in log.samples or [] for message in sample.messages)
    return {'adapter':'inspect_ai','evaluator_fingerprint':fingerprint,
        'model_fingerprint':digest,'metrics':metrics,
        'metadata':{'library_version':inspect_ai.__version__,
            'completed_samples':log.results.completed_samples,
            'native_tool_messages':tool_messages,'test_model_override':model_override is not None}}


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--candidate',required=True)
    parser.add_argument('--target',required=True)
    parser.add_argument('--receipt',required=True)
    args=parser.parse_args()
    receipt_path=Path(args.receipt)
    receipt=native_receipt(args.candidate,json.loads(Path(args.target).read_text(encoding='utf-8')),
        run_dir=receipt_path.parent)
    with receipt_path.open('x',encoding='utf-8') as output:
        json.dump(receipt,output,sort_keys=True,allow_nan=False);output.write('\n')


if __name__=='__main__':
    main()
