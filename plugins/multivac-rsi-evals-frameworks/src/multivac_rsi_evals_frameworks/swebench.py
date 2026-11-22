"""SWE-bench grading over a frozen set of predictions and their test logs.

SWE-bench exists to run a container per instance, apply a model patch, run the
repository's own tests and read the result. This adapter is **only the last of
those**, and that is deliberate: the grading path needs no container and no
GPU, so it is the part of the library a run on this platform can actually use.
Producing the logs is the run's business -- it is the work the candidate did --
and turning logs into a number is this library's, through the 57 log parsers it
registers and the resolution rule it defines.

So the division is:

``candidate``
    what the run produced: for each instance, the ``model_patch`` and the raw
    test output, wrapped in SWE-bench's own ``>>>>> Start Test Output`` /
    ``>>>>> End Test Output`` markers, which is what ``get_logs_eval`` looks
    for before handing the body to the repository's parser.

``evaluator_runtime.dataset`` / ``split``
    where the gold ``FAIL_TO_PASS`` and ``PASS_TO_PASS`` lists come from.

**A candidate never carries the gold lists.** It would otherwise be grading
itself: the whole claim of a resolved instance is that tests the candidate was
not shown now pass. The worker reads the lists from the dataset and refuses an
instance the dataset does not have, and the contract test holds that a
candidate field named like a gold list is rejected rather than ignored.

``instances_path`` names a local JSON file of dataset rows instead, for a unit
with no network: the shape is the dataset's own, and the fingerprint covers
the path, so two runs that grade against different files are not comparable
and the platform can see that they are not.

The library is never imported by this module. ``evaluator_runtime.python`` is
the interpreter that has SWE-bench -- its prepared image supplies it, 77
hashed wheels against the digest-pinned base -- and the worker below is handed
to that interpreter with ``-c``. That keeps this bridge importable on a Host
that has none of it, and it is why the worker re-checks the dependency
versions itself rather than trusting the configuration that named them.

Read out of swebench 5.0.2 rather than assumed:

``get_eval_report(test_spec, prediction, test_log_path, include_tests_status)``
returns ``{instance_id: {patch_is_None, patch_exists,
patch_successfully_applied, resolved, infra_failure, tests_status}}``. A
prediction whose ``model_patch`` is ``None`` returns early with
``patch_is_None`` and is **not** an error: a run that produced no patch for an
instance scores zero on it, which is a result and not a fault. A log it cannot
parse sets ``infra_failure`` when ``classify_logs`` blames the environment,
and ``resolved`` stays ``False`` either way -- so this adapter reports the
count of each beside the rate, because a resolved rate of 0.0 means something
different when half the logs were unparseable.

``get_logs_eval`` indexes ``PARSER_REGISTRY`` directly, so a dataset row whose
``log_parser`` is absent or unknown raises a bare ``KeyError`` from inside the
library -- found by driving it, with ``'pytest'`` instead of the registered
``'parse_log_pytest'``. The worker checks the name first and says which it is.

``TestSpec`` carries fields this path never reads -- ``image``,
``eval_script_list``, ``image_assets`` -- because it is the dataclass the
container path also uses. The worker fills them with the empty values their
types allow, and does not pretend to have an image it will not run.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Mapping

from multivac_rsi.config_snapshot import thaw_json
from multivac_rsi.evaluation_runtime import CommandEvaluationAdapter, EvaluationRuntimeError

#: The metrics the worker always reports. A target may declare any subset.
REPORTED = (
    "resolved_rate", "resolved_count", "instances_scored",
    "fail_to_pass_rate", "pass_to_pass_rate",
    "patch_missing_count", "unparseable_count", "infra_failure_count",
)

#: Configuration this bridge reads. Anything else is a configuration error.
_RUNTIME_FIELDS = frozenset({
    "version", "dependencies", "python", "command", "fingerprint", "timeout_s", "env",
    "dataset", "split", "instances_path"})

#: What a candidate instance may carry. The gold lists are deliberately absent.
_PREDICTION_FIELDS = {"instance_id", "model_name_or_path", "model_patch", "test_log"}

#: Naming any of these in a candidate would be the candidate grading itself.
_GOLD_FIELDS = {"FAIL_TO_PASS", "PASS_TO_PASS", "fail_to_pass", "pass_to_pass"}


class SwebenchConfigurationError(ValueError):
    """The configuration cannot be executed as written."""


def protocol_fingerprint(target) -> str:
    """Everything that decides the number, hashed; nothing that does not."""
    runtime = thaw_json(target["evaluator_runtime"])
    unknown = set(runtime) - _RUNTIME_FIELDS
    if unknown:
        raise SwebenchConfigurationError(
            "unknown swebench evaluator_runtime fields: " + ", ".join(sorted(unknown)))
    if not isinstance(runtime.get("version"), str) or not runtime["version"].strip():
        raise SwebenchConfigurationError("swebench version must be explicitly pinned")
    dataset, local = runtime.get("dataset"), runtime.get("instances_path")
    if bool(dataset) == bool(local):
        raise SwebenchConfigurationError(
            "name exactly one source of the gold lists: dataset (with split) or instances_path")
    if dataset is not None and (not isinstance(dataset, str) or not dataset.strip()):
        raise SwebenchConfigurationError("dataset must be a nonempty string")
    if local is not None and (not isinstance(local, str) or not local.strip()):
        raise SwebenchConfigurationError("instances_path must be a nonempty string")
    split = runtime.get("split", "test")
    if not isinstance(split, str) or not split.strip():
        raise SwebenchConfigurationError("split must be a nonempty string")
    dependencies = runtime.get("dependencies", {})
    if not isinstance(dependencies, dict) or any(
            not isinstance(name, str) or not name.strip()
            or not isinstance(value, str) or not value.strip()
            for name, value in dependencies.items()):
        raise SwebenchConfigurationError(
            "swebench dependency pins must map package names to versions")
    # The split is part of the identity even when a local file supplies the
    # rows, because the file is a copy of one and a reader has to know which.
    material = json.dumps({"version": runtime["version"], "dataset": dataset,
                           "split": split, "instances_path": local,
                           "dependencies": dict(sorted(dependencies.items()))},
                          sort_keys=True, ensure_ascii=False)
    return "swebench-grading-" + hashlib.sha256(material.encode("utf-8")).hexdigest()[:32]


def candidate_digest(candidate) -> str:
    return hashlib.sha256(Path(candidate).read_bytes()).hexdigest()


def read_predictions(path) -> list:
    """The candidate, checked before an interpreter that has the library runs.

    Refused here rather than in the worker so a malformed candidate fails on
    the Host with a message about the candidate, not inside an image with a
    traceback from someone else's library.
    """
    body = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(body, Mapping):
        raise EvaluationRuntimeError("a swebench candidate is an object with instances")
    rows = body.get("instances")
    if not isinstance(rows, list) or not rows:
        raise EvaluationRuntimeError("a swebench candidate names at least one instance")
    seen = set()
    for row in rows:
        if not isinstance(row, Mapping):
            raise EvaluationRuntimeError("each swebench instance is an object")
        gold = _GOLD_FIELDS.intersection(row)
        if gold:
            raise EvaluationRuntimeError(
                "a candidate may not carry the gold lists (" + ", ".join(sorted(gold))
                + "); they come from the dataset, or the candidate grades itself")
        unknown = set(row) - _PREDICTION_FIELDS
        if unknown:
            raise EvaluationRuntimeError(
                "unknown swebench instance fields: " + ", ".join(sorted(unknown)))
        identifier = row.get("instance_id")
        if not isinstance(identifier, str) or not identifier.strip():
            raise EvaluationRuntimeError("each swebench instance names its instance_id")
        if identifier in seen:
            raise EvaluationRuntimeError("swebench instance repeated: " + identifier)
        seen.add(identifier)
        if "model_patch" in row and row["model_patch"] is not None \
                and not isinstance(row["model_patch"], str):
            raise EvaluationRuntimeError(
                "model_patch is the patch text, or null for an instance with no patch")
        log = row.get("test_log")
        if not isinstance(log, str):
            raise EvaluationRuntimeError(
                "each swebench instance carries test_log, the raw test output")
    return rows


_WORKER = r'''
import json,sys
from importlib.metadata import version
def main():
    target=json.loads(open(sys.argv[1],encoding='utf-8').read())
    rows=json.loads(open(sys.argv[2],encoding='utf-8').read())['instances']
    receipt_path=sys.argv[3]
    runtime=target['evaluator_runtime']
    pins=runtime.get('dependencies') or {}
    observed={name:version(name) for name in pins}
    if observed!=pins:
        raise RuntimeError('swebench dependency version differs: '+json.dumps(observed,sort_keys=True))
    from swebench.harness.grading import (get_eval_report,compute_fail_to_pass,
                                          compute_pass_to_pass)
    from swebench.harness.log_parsers import PARSER_REGISTRY
    from swebench.types import TestSpec
    if runtime.get('instances_path'):
        gold_rows=json.loads(open(runtime['instances_path'],encoding='utf-8').read())
        if isinstance(gold_rows,dict): gold_rows=gold_rows['instances']
    else:
        from datasets import load_dataset
        gold_rows=list(load_dataset(runtime['dataset'],split=runtime.get('split','test')))
    gold={row['instance_id']:row for row in gold_rows}
    import tempfile,os
    out=[]
    for row in rows:
        identifier=row['instance_id']
        if identifier not in gold:
            raise RuntimeError('the dataset has no instance '+identifier)
        source=gold[identifier]
        parser=source.get('log_parser','')
        if parser not in PARSER_REGISTRY:
            # get_logs_eval indexes the registry directly, so an unknown name
            # is a bare KeyError from inside the library. A dataset row names
            # its repository's parser; one that does not cannot be graded.
            raise RuntimeError('instance '+identifier+' names log_parser '+repr(parser)
                               +', which swebench does not register; it has '
                               +str(len(PARSER_REGISTRY))+' including parse_log_pytest')
        def listed(value):
            return json.loads(value) if isinstance(value,str) else list(value)
        spec=TestSpec(instance_id=identifier,image='',eval_script_list=[],
                      repo=source.get('repo',''),version=str(source.get('version','')),
                      FAIL_TO_PASS=listed(source['FAIL_TO_PASS']),
                      PASS_TO_PASS=listed(source['PASS_TO_PASS']),
                      log_parser=parser,
                      eval_type=source.get('eval_type',''))
        handle,log_path=tempfile.mkstemp(suffix='.log'); os.close(handle)
        open(log_path,'w',encoding='utf-8').write(row['test_log'])
        prediction={'instance_id':identifier,
                    'model_name_or_path':row.get('model_name_or_path','candidate'),
                    'model_patch':row.get('model_patch')}
        report=get_eval_report(spec,prediction,log_path,True)[identifier]
        os.unlink(log_path)
        status=report.get('tests_status')
        out.append({'instance_id':identifier,'resolved':bool(report.get('resolved')),
                    'patch_is_None':bool(report.get('patch_is_None')),
                    'patch_applied':bool(report.get('patch_successfully_applied')),
                    'infra_failure':bool(report.get('infra_failure')),
                    'infra_failure_reason':report.get('infra_failure_reason'),
                    'fail_to_pass':compute_fail_to_pass(status) if status else None,
                    'pass_to_pass':compute_pass_to_pass(status) if status else None,
                    'tests_status':status})
    scored=len(out)
    graded=[r for r in out if r['fail_to_pass'] is not None]
    def mean(key):
        return sum(r[key] for r in graded)/len(graded) if graded else 0.0
    body={'evaluator_fingerprint':runtime['fingerprint'],
          'model_fingerprint':target.get('execution_context',{}).get('candidate_sha256'),
          'metrics':{'resolved_rate':sum(1 for r in out if r['resolved'])/scored,
                     'resolved_count':float(sum(1 for r in out if r['resolved'])),
                     'instances_scored':float(scored),
                     'fail_to_pass_rate':mean('fail_to_pass'),
                     'pass_to_pass_rate':mean('pass_to_pass'),
                     'patch_missing_count':float(sum(1 for r in out if r['patch_is_None'])),
                     'unparseable_count':float(sum(1 for r in out
                                                   if not r['patch_is_None'] and not r['patch_applied'])),
                     'infra_failure_count':float(sum(1 for r in out if r['infra_failure']))},
          'instances':out,
          'gold_source':runtime.get('instances_path') or
                        {'dataset':runtime.get('dataset'),'split':runtime.get('split','test')},
          'dependency_versions':observed}
    open(receipt_path,'w',encoding='utf-8').write(
        json.dumps(body,ensure_ascii=False,allow_nan=False,indent=1)+chr(10))
if __name__=='__main__':
    main()
'''


class SwebenchAdapter(CommandEvaluationAdapter):
    """SWE-bench's grading path over logs a run already produced."""

    @classmethod
    def from_target(cls, target: Mapping[str, object]) -> "SwebenchAdapter":
        runtime = target.get("evaluator_runtime")
        if not isinstance(runtime, Mapping):
            raise EvaluationRuntimeError("target.evaluator_runtime is required")
        expected = protocol_fingerprint(target)
        if runtime.get("fingerprint") != expected:
            raise EvaluationRuntimeError("swebench evaluator protocol fingerprint differs")
        declared = [metric["id"] for metric in target.get("metrics", ())
                    if isinstance(metric, Mapping) and metric.get("id")]
        if not declared:
            raise EvaluationRuntimeError("swebench target must select metrics")
        unknown = [name for name in declared if name not in REPORTED]
        if unknown:
            raise EvaluationRuntimeError("swebench reports " + ", ".join(REPORTED)
                                         + "; target asks for " + ", ".join(sorted(unknown)))
        timeout = runtime.get("timeout_s", 1800)
        if type(timeout) is not int or timeout < 1:
            raise EvaluationRuntimeError("swebench timeout must be a positive integer")
        environment = runtime.get("env", {})
        if not isinstance(environment, Mapping) or any(
                not isinstance(key, str) or not key or not isinstance(value, str)
                for key, value in environment.items()):
            raise EvaluationRuntimeError("env must map nonempty names to strings")
        command = runtime.get("command")
        if command is None:
            command = (str(runtime.get("python") or sys.executable), "-c", _WORKER,
                       "{target}", "{candidate}", "{receipt}")
        return cls(name="swebench", evaluator_fingerprint=expected,
                   command=tuple(str(token) for token in command),
                   timeout_s=timeout,
                   env={str(key): str(value) for key, value in environment.items()})

    def score(self, candidate, target, *, run_dir):
        digest = candidate_digest(candidate)
        frozen = target.get("execution_context", {}).get("candidate_sha256")
        if frozen is not None and frozen != digest:
            raise EvaluationRuntimeError("swebench predictions differ from the frozen submission")
        if protocol_fingerprint(target) != self.evaluator_fingerprint:
            raise EvaluationRuntimeError("swebench protected protocol changed")
        read_predictions(candidate)
        return super().score(candidate, target, run_dir=run_dir)


__all__ = ["SwebenchAdapter", "SwebenchConfigurationError", "REPORTED",
           "candidate_digest", "protocol_fingerprint", "read_predictions"]
