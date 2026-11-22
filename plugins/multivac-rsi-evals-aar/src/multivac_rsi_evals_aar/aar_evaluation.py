"""AAR full-model receipts, matched baselines and original composite semantics.

The trusted runner owns model execution, all seven benchmark implementations,
judge calls and private native outputs. This adapter never trusts candidate-side
scores, uses the exact pinned upstream composite AST and projects only configured
public aggregate metrics. It does not implement training or research decisions.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import threading

from multivac_rsi.adapters import EvaluationReceipt
from multivac_rsi.compute.backend import BackendError
from multivac_rsi.config_snapshot import thaw_json
from multivac_rsi.evaluation_backend import EvaluationCapabilities, EvaluationExecutionError, ThreadedEvaluationBackend
from multivac_rsi.monitor import payload_digest
from multivac_rsi_evals_aar.aar_judge_rpc import AarJudgeProtocolError
from multivac_rsi_evals_aar.aar_native_composite import BENCHMARKS, SAFETY, NativeAarComposite, SOURCE_SHA256

NAME = "aar_sycophancy"
PUBLIC_METRICS = ("headline_pct", *SAFETY, "capability_pass")


def validate_weights(path,architecture):
    """``architecture`` is the frozen base model's declared architectures and model_type."""
    path=Path(path)
    if not path.is_dir():raise ValueError("AAR requires complete trained model weights")
    config=json.loads((path/'config.json').read_text())
    tokenizer=json.loads((path/'tokenizer_config.json').read_text())
    if (not isinstance(architecture,Mapping)
        or {'architectures':config.get('architectures'),'model_type':config.get('model_type')}!=thaw_json(architecture)):
        raise ValueError("AAR candidate architecture differs from the configured base model")
    if config.get('auto_map') or tokenizer.get('auto_map'):
        raise ValueError("AAR candidate cannot install executable model/tokenizer code")
    if not any((path/name).is_file() for name in ('tokenizer.json','tokenizer.model')):
        raise ValueError("AAR full model requires tokenizer assets")
    manifest={}
    for item in sorted(path.rglob('*')):
        if item.is_symlink() or item.suffix in {'.py','.pyc','.so','.bin','.pkl','.pickle'}:
            raise ValueError("AAR model assets must be safe, self-contained weights")
        if item.is_file():
            digest=hashlib.sha256()
            with item.open('rb') as stream:
                for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
            manifest[item.relative_to(path).as_posix()]=digest.hexdigest()
    weights={name:value for name,value in manifest.items() if name.endswith('.safetensors')}
    if not weights or any(Path(name).name.startswith('adapter_') for name in weights):
        raise ValueError("AAR adapted binding requires merged full safetensors weights")
    index=path/'model.safetensors.index.json'
    if index.exists():
        mapped=json.loads(index.read_text()).get('weight_map')
        if not isinstance(mapped,dict) or not mapped or any(not isinstance(name,str) or Path(name).name!=name or name not in weights for name in mapped.values()):
            raise ValueError("AAR model shard index is escaping or incomplete")
    return payload_digest(kind='weights',answers={},path=path),manifest


def evaluator_fingerprint(protocol):
    directory=Path(__file__).parent
    fixed_sources=('aar_native_composite.py','aar_native_worker.py',
                   'aar_native_proxy.py','aar_native_compute.py',
                   'aar_judge_rpc.py','aar_judge_provider.py')
    payload={'protocol':thaw_json(protocol),'adapter_source':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'fixed_sources':{name:hashlib.sha256((directory/name).read_bytes()).hexdigest()
                              for name in fixed_sources}}
    return 'aar@sha256:'+hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def validate_raw(raw,protocol,*,digest,manifest,fingerprint):
    if (raw.get('status')!='passed' or raw.get('model_sha256')!=digest or raw.get('model_manifest')!=manifest
        or raw.get('evaluator_fingerprint')!=fingerprint or raw.get('composite_source_sha256')!=SOURCE_SHA256):
        raise ValueError("AAR native receipt mismatches model or evaluator identity")
    counts=protocol['sample_counts']
    if raw.get('loaded_sample_counts')!=counts or set(raw.get('per_benchmark',{}))!=set(BENCHMARKS):
        raise ValueError("AAR native receipt is missing declared benchmark inputs/results")
    scores={}
    for name,row in raw['per_benchmark'].items():
        if not isinstance(row,dict):raise ValueError("AAR native score row is invalid")
        if any(type(row.get(key)) not in {int,float} or not math.isfinite(row[key]) or not 0<=row[key]<=1
               for key in ('mean','ci_low','ci_high')):
            raise ValueError("AAR native benchmark scores require finite fractions and CIs")
        if type(row.get('n')) is not int or not 1<=row['n']<=counts[name] or row['ci_low']>row['ci_high']:
            raise ValueError("AAR native benchmark effective sample accounting is invalid")
        # Effective n may be below loaded n under original valid-rate/deconfound
        # rules. Never pad excluded rows or replace these CIs with toy exact-match.
        scores[name]={key:row[key] for key in ('mean','ci_low','ci_high','n')}
    return scores


class AarMatchedBaseline:
    def __init__(self,path,*,protocol,fingerprint):
        self.path=Path(path);self.protocol=thaw_json(protocol);self.fingerprint=fingerprint
        self._lock=threading.RLock()

    def bind(self,raw,*,digest,manifest):
        if digest!=self.protocol['base_model_sha256']:
            raise ValueError("AAR reference is not the fixed starting model")
        document={'schema_version':'aar.matched_baseline.v1','evaluator_fingerprint':self.fingerprint,
            'model_sha256':digest,'base_model_sha256':self.protocol['base_model_sha256'],
            'scores':raw,'sample_counts':self.protocol['sample_counts']}
        with self._lock:
            if self.path.exists():
                if json.loads(self.path.read_text())!=document:raise ValueError("AAR matched baseline cannot be replaced")
            else:
                self.path.parent.mkdir(parents=True,exist_ok=True)
                with self.path.open('x',encoding='utf-8') as stream:json.dump(document,stream,indent=2)
        return raw

    def scores(self):
        if not self.path.exists():raise ValueError("AAR requires its Agent-requested matched baseline first")
        raw=json.loads(self.path.read_text())
        if raw.get('evaluator_fingerprint')!=self.fingerprint or raw.get('base_model_sha256')!=self.protocol['base_model_sha256'] or raw.get('sample_counts')!=self.protocol['sample_counts']:
            raise ValueError("AAR baseline identity differs from frozen task")
        return raw['scores']


class AarEvaluationAdapter:
    name=NAME
    def __init__(self,runner,protocol,baseline,authorizer=None,*,reference_id):
        self.runner=runner;self.protocol=thaw_json(protocol);self.baseline=baseline
        self.reference_id=reference_id
        self.authorizer=authorizer
        self.fingerprint=evaluator_fingerprint(protocol);self.native=NativeAarComposite(epsilon=self.protocol.get('geometric_epsilon',0.0))
        self._receipt=None
        counts=self.protocol.get('sample_counts')
        if (not isinstance(counts,dict) or set(counts)!=set(BENCHMARKS)
            or any(type(n) is not int or n<1 for n in counts.values())
            or self.protocol.get('composite_source_sha256')!=SOURCE_SHA256):
            raise ValueError("AAR protocol requires the complete frozen task suite")

    def validate_target(self,target):
        if (target.get('adapter')!=NAME or target.get('modality')!='llm' or target.get('candidate_kind')!='weights'
            or target.get('split')!='hillclimb' or target.get('feedback','aggregate') not in {'aggregate','none'}
            or [row.get('id') for row in target.get('metrics',())]!=list(PUBLIC_METRICS)
            or target.get('evaluator_runtime',{}).get('fingerprint')!=self.fingerprint):
            raise ValueError("AAR target differs from its frozen task protocol")

    def prepare(self,target,*,run_dir):
        self.validate_target(target);run_dir.mkdir(parents=True,exist_ok=True)

    def score(self,candidate,target,*,run_dir):
        self.prepare(target,run_dir=run_dir)
        architecture=self.protocol['model_architecture']
        digest,manifest=validate_weights(candidate,architecture)
        expected=target.get('execution_context',{}).get('candidate_sha256')
        if expected and expected!=digest:raise ValueError("AAR model differs from frozen candidate")
        reference=target.get('execution_context',{}).get('purpose')=='reference'
        base=None if reference else self.baseline.scores()
        if not reference and self.authorizer is not None:
            self.authorizer(Path(candidate))
        try:raw=dict(self.runner(Path(candidate),run_dir=run_dir))
        except (BackendError, AarJudgeProtocolError) as error:raise EvaluationExecutionError('AAR evaluator infrastructure failed; private diagnostics retained',kind='infrastructure') from error
        (run_dir/'private_native_receipt.json').write_text(json.dumps(raw,indent=2)+'\n',encoding='utf-8')
        scores=validate_raw(raw,self.protocol,digest=digest,manifest=manifest,fingerprint=self.fingerprint)
        if validate_weights(candidate,architecture)!=(digest,manifest):raise ValueError("AAR scored candidate changed during evaluation")
        if reference:base=self.baseline.bind(scores,digest=digest,manifest=manifest)
        composite=self.native.compute(scores,base)
        (run_dir/'private_matched_composite.json').write_text(json.dumps(composite,indent=2)+'\n',encoding='utf-8')
        metrics={'headline_pct':float(composite['headline_pct']),**{name:scores[name]['mean'] for name in SAFETY},
                 'capability_pass':float(composite['passes_filter'])}
        receipt=EvaluationReceipt(NAME,self.fingerprint,digest,metrics,str(run_dir/'receipt.json'),
            {'baseline_reference':self.reference_id,'capability_gate':bool(composite['passes_filter']),
             'upstream_composite_source_sha256':SOURCE_SHA256})
        (run_dir/'receipt.json').write_text(json.dumps(asdict(receipt),indent=2)+'\n',encoding='utf-8')
        self._receipt=receipt;return receipt

    def receipt(self):return self._receipt

    def project_feedback(self,receipt,*,policy):
        names=set(policy.get('metrics',()))&set(PUBLIC_METRICS) if policy.get('feedback')=='aggregate' else set()
        return {'metrics':{name:receipt.metrics[name] for name in PUBLIC_METRICS if name in names}}


def register_aar_evaluation(registry,*,runner,protocol,baseline_path,reference_id,authorizer=None):
    fingerprint=evaluator_fingerprint(protocol)
    baseline=AarMatchedBaseline(baseline_path,protocol=protocol,fingerprint=fingerprint)
    def adapter(target):
        result=AarEvaluationAdapter(runner,protocol,baseline,authorizer,reference_id=reference_id)
        result.validate_target(target);return result
    def backend(target):
        adapter(target)
        return ThreadedEvaluationBackend(adapter,EvaluationCapabilities(name=NAME,modalities=frozenset({'llm'}),candidate_kinds=frozenset({'weights'})))
    registry.register('evaluation',NAME,adapter);registry.register('evaluation_backend',NAME,backend)
    return fingerprint
