"""Evaluate a user-provided JSON candidate against configurable private suites.

Requires the independently installed examples/plugins/json_accuracy package.
Evaluation-only diagnostic: no research Agent, model calls or scheduler jobs.
"""
import argparse
import hashlib
import json
from pathlib import Path

from rsiplat.eval_config import from_mapping
from rsiplat.evaluation_runtime import default_evaluation_registry,evaluation_backend_from_config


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
    target['execution_context']={'candidate_sha256':hashlib.sha256(candidate.read_bytes()).hexdigest()}
    backend=evaluation_backend_from_config(target,registry=registry)
    try:
        handle=backend.evaluate(candidate,target,run_dir=args.out)
        while True:
            state=backend.wait(handle,timeout_s=30)
            if state.state in {'completed','failed','cancelled'}:break
        if state.state!='completed':raise RuntimeError('evaluation failed; inspect private backend logs')
        receipt=backend.receipt(handle)
        print(json.dumps({'metrics':dict(receipt.metrics),'candidate_sha256':receipt.model_fingerprint,
            'evaluator_fingerprint':receipt.evaluator_fingerprint,'components':len(children),
            'research_acceptance':False,'model_calls':0},indent=2))
    finally:backend.close()


if __name__=='__main__':main()
