"""Evaluate a user-provided JSON candidate against configurable private suites.

Requires the independently installed examples/plugins/json_accuracy package.
Evaluation-only diagnostic: no research Agent, model calls or scheduler jobs.

The score is the platform's, not this script's. It used to drive the registered
evaluation backend directly -- ``backend.evaluate`` and then ``backend.receipt``
-- which produced a number with no attempt id, no receipt tree, no Monitor and
nothing counting it. One submission through ``EvalBroker.submit_attempt`` gets
all four, and the candidate digest is the broker's rather than one this script
computes about a file it then hands over separately.
"""
import argparse
import hashlib
import json
from pathlib import Path

from multivac_rsi.compute.lease import Requester
from multivac_rsi.eval_config import from_mapping
from multivac_rsi.evaluation_runtime import default_evaluation_registry, evaluation_backend_from_config


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--suite',action='append',required=True,help='unique suite-id=private-answer-key.json; at least two')
    parser.add_argument('--out',type=Path,required=True,help='new evaluation directory')
    args=parser.parse_args()
    if len(args.suite)<2:parser.error('provide at least two suites for this group demonstration')
    candidate=args.candidate.resolve(strict=True)
    if args.out.exists():parser.error('--out must be a new directory')
    # Loading is through the public entry point mechanism, never a Kernel import.
    registry=default_evaluation_registry();registry.load_entry_points()
    import json_accuracy
    implementation=Path(json_accuracy.__file__).read_bytes()
    children=[]
    for declaration in args.suite:
        name,separator,filename=declaration.partition('=')
        if not separator or not name:parser.error('--suite requires suite-id=path')
        key=Path(filename).resolve(strict=True)
        fingerprint='json-accuracy@sha256:'+hashlib.sha256(implementation+b'\0'+key.read_bytes()).hexdigest()
        children.append({'id':name,'modality':'llm','adapter':'json_accuracy','suite':name,'split':'test',
            'candidate_kind':'answers','feedback':'aggregate','metrics':[{'id':'accuracy','direction':'maximize'}],
            'evaluator_runtime':{'answer_key':str(key),'fingerprint':fingerprint}})
    target=from_mapping({'config_id':'user-json-group','benchmark':'User JSON suites','targets':children}).execution_target()
    backend=evaluation_backend_from_config(target,registry=registry)
    broker=None
    try:
        from multivac_rsi.adapters import ArtifactStoreAdapter
        from multivac_rsi.artifacts import ArtifactStore
        from multivac_rsi.eval_broker import EvalBroker
        # The candidate is submitted by its path inside the workspace root, so
        # the broker decides what was scored: the digest in the receipt is the
        # one the broker froze, not one this script computed separately.
        broker=EvalBroker.open(None,workroot=candidate.parent,run_dir=args.out,
            evaluation_backend=backend,evaluation_target=target,
            artifact_adapter=ArtifactStoreAdapter(ArtifactStore(args.out/'candidate_artifacts')))
        answer=broker.submit_attempt({'kind':target.get('candidate_kind') or 'answers',
            'path':candidate.name,'async':False,
            'rationale':'group evaluation of a user-provided JSON candidate',
            'changed_surface':candidate.name},requester=Requester.HOST)
        if answer.get('status') not in (None,'completed'):
            raise RuntimeError('evaluation did not complete; inspect private backend logs')
        result=broker.last_result()
        print(json.dumps({'attempt_id':result.get('attempt_id'),'metrics':dict(result.get('metrics') or {}),
            'aggregate':result.get('aggregate'),'primary_metric':result.get('primary_metric'),
            'receipt_dir':str(args.out/'evaluation_runs'/str(answer.get('attempt_id'))),
            'components':len(children),'billed_calls':broker.iteration_status()['billed_calls'],
            'research_acceptance':False,'model_calls':0},indent=2))
    finally:
        if broker is not None:broker.close()
        else:backend.close()


if __name__=='__main__':main()
