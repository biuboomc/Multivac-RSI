"""DeepEval LLM-judged metrics over a frozen set of cases.

What this scores is not a checkpoint. DeepEval's metrics judge answers: each
case is an input and the answer some candidate produced for it, and the metric
asks a judge model how good that answer is. So the candidate here is the frozen
file holding those cases, the way the Inspect bridge's candidate is a frozen
policy file, and the "real model" the result depends on is the judge endpoint
rather than anything on local disk.

The library is never imported by this module. ``evaluator_runtime.python`` is
the interpreter that has DeepEval -- its prepared image supplies it -- and the
worker below is handed to that interpreter with ``-c``. That keeps this bridge
importable on a Host whose Python has none of DeepEval's 66 wheels, and it is
why the worker re-checks the dependency versions itself rather than trusting
the configuration that named them.

Three refusals are worth naming, because each is something a configuration
could otherwise get wrong quietly.

``api_key`` is refused outright: the target is written to ``run_dir`` as
``evaluation_target.json``, so a key placed in it would be a key on disk in the
run tree. The configuration names an environment variable instead, and the
worker fails if it is empty.

``threshold`` is the metric's own, and it is part of the protocol fingerprint.
Moving it changes which answers count as passing, so it cannot move without
the fingerprint moving with it.

The judge's ``model`` and ``base_url`` are in the fingerprint for the same
reason. A score from one judge is not a score from another, and a receipt that
did not say which judge produced it would be unreadable a week later.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Mapping

from multivac_rsi.config_snapshot import thaw_json
from multivac_rsi.evaluation_runtime import CommandEvaluationAdapter, EvaluationRuntimeError
from multivac_rsi.monitor import payload_digest

#: The metrics the worker always reports. A target may declare any subset.
REPORTED = ("answer_relevancy_mean", "answer_relevancy_min",
            "answer_relevancy_pass_rate", "cases_scored")

#: Configuration this bridge reads. Anything else is a configuration error.
_RUNTIME_FIELDS = frozenset({
    "version", "dependencies", "python", "command", "fingerprint", "timeout_s", "env",
    "metric", "threshold", "model", "base_url", "api_key_env", "generation", "include_reason"})

#: DeepEval metric classes this bridge knows how to drive. Each one scores a
#: case from an input and an answer alone; the metrics that also need retrieval
#: context are a different input contract and are not offered here.
METRICS = {"answer_relevancy": "AnswerRelevancyMetric"}


class DeepEvalConfigurationError(ValueError):
    """The configuration cannot be executed as written."""


def protocol_fingerprint(target) -> str:
    runtime = thaw_json(target["evaluator_runtime"])
    # Before the unknown-field check, so the one field most likely to be wrong
    # is told why rather than being lumped in with a typo.
    if "api_key" in runtime:
        raise DeepEvalConfigurationError(
            "the judge key is named by api_key_env, never written into the target: "
            "the target is written to the run directory")
    unknown = set(runtime) - _RUNTIME_FIELDS
    if unknown:
        raise DeepEvalConfigurationError(
            "unknown deepeval evaluator_runtime fields: " + ", ".join(sorted(unknown)))
    if not isinstance(runtime.get("version"), str) or not runtime["version"].strip():
        raise DeepEvalConfigurationError("deepeval version must be explicitly pinned")
    if not isinstance(runtime.get("api_key_env"), str) or not runtime["api_key_env"].strip():
        raise DeepEvalConfigurationError("api_key_env must name the environment variable holding the judge key")
    metric = runtime.get("metric", "answer_relevancy")
    if metric not in METRICS:
        raise DeepEvalConfigurationError("deepeval metric must be one of " + ", ".join(sorted(METRICS)))
    for name in ("model", "base_url"):
        if not isinstance(runtime.get(name), str) or not runtime[name].strip():
            raise DeepEvalConfigurationError("the judge " + name + " is required")
    threshold = runtime.get("threshold", 0.5)
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0.0 <= threshold <= 1.0:
        raise DeepEvalConfigurationError("threshold must be a number between 0 and 1")
    dependencies = runtime.get("dependencies", {})
    if not isinstance(dependencies, dict) or any(
            not isinstance(name, str) or not name.strip()
            or not isinstance(value, str) or not value.strip()
            for name, value in dependencies.items()):
        raise DeepEvalConfigurationError("deepeval dependency pins must map package names to version strings")
    generation = runtime.get("generation", {})
    if not isinstance(generation, dict):
        raise DeepEvalConfigurationError("generation must be an object of judge generation keyword arguments")
    identity = {key: runtime.get(key) for key in
                ("version", "dependencies", "metric", "threshold", "model", "base_url",
                 "generation", "include_reason")}
    identity.update({"suite": target["suite"], "split": target.get("split"),
                     "bridge_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    return "deepeval@sha256:" + hashlib.sha256(
        json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()


def candidate_digest(candidate) -> str:
    path = Path(candidate)
    if path.is_symlink() or not path.is_file():
        raise DeepEvalConfigurationError("deepeval cases must be a frozen regular file")
    return payload_digest(kind="code", answers={}, path=path)


def read_cases(path) -> list:
    """The cases a candidate file holds, in the one shape this bridge accepts."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        raise DeepEvalConfigurationError("deepeval cases must be a JSON document") from None
    cases = payload.get("cases") if isinstance(payload, Mapping) else None
    if (not isinstance(payload, Mapping) or set(payload) != {"cases"} or not isinstance(cases, list)
            or not cases
            or any(not isinstance(case, Mapping) or set(case) != {"id", "input", "actual_output"}
                   or not isinstance(case.get("id"), str) or not case["id"]
                   or not isinstance(case.get("input"), str) or not case["input"].strip()
                   or not isinstance(case.get("actual_output"), str) for case in cases)
            or len({case["id"] for case in cases}) != len(cases)):
        raise DeepEvalConfigurationError(
            "deepeval cases must be {'cases': [{'id', 'input', 'actual_output'}, ...]} "
            "with distinct ids and nonempty inputs")
    return cases


_WORKER = '''import json,os,statistics,sys
from importlib.metadata import version
def main():
    target=json.loads(open(sys.argv[1],encoding='utf-8').read())
    cases=json.loads(open(sys.argv[2],encoding='utf-8').read())['cases']
    receipt_path=sys.argv[3]
    runtime=target['evaluator_runtime']
    pins=runtime.get('dependencies') or {}
    observed={name:version(name) for name in pins}
    if observed!=pins:
        raise RuntimeError('deepeval dependency version differs: '+json.dumps(observed,sort_keys=True))
    key=os.environ.get(runtime['api_key_env'],'')
    if not key.strip():
        raise RuntimeError('the judge key environment variable '+runtime['api_key_env']+' is empty')
    import deepeval.metrics as metrics_module
    from deepeval.models import OpenAIModel
    from deepeval.test_case import LLMTestCase
    judge=OpenAIModel(model=runtime['model'],base_url=runtime['base_url'],api_key=key,
                      generation_kwargs=dict(runtime.get('generation') or {}))
    threshold=runtime.get('threshold',0.5)
    metric_class=getattr(metrics_module,runtime['metric_class'])
    scored=[]
    for case in cases:
        metric=metric_class(threshold=threshold,model=judge,async_mode=False,
                            include_reason=bool(runtime.get('include_reason',True)))
        metric.measure(LLMTestCase(input=case['input'],actual_output=case['actual_output']))
        score=metric.score
        if isinstance(score,bool) or not isinstance(score,(int,float)) or not 0.0<=float(score)<=1.0:
            raise RuntimeError('deepeval returned no usable score for '+case['id']+': '+repr(score))
        scored.append({'id':case['id'],'score':float(score),
                       'passed':bool(getattr(metric,'success',float(score)>=threshold)),
                       'reason':getattr(metric,'reason',None)})
    values=[row['score'] for row in scored]
    body={'evaluator_fingerprint':runtime['fingerprint'],
          'model_fingerprint':target.get('execution_context',{}).get('candidate_sha256'),
          'metrics':{'answer_relevancy_mean':statistics.fmean(values),
                     'answer_relevancy_min':min(values),
                     'answer_relevancy_pass_rate':sum(1 for row in scored if row['passed'])/len(scored),
                     'cases_scored':float(len(scored))},
          'cases':scored,
          'judge':{'model':runtime['model'],'base_url':runtime['base_url'],'threshold':threshold},
          'dependency_versions':observed}
    open(receipt_path,'w',encoding='utf-8').write(json.dumps(body,ensure_ascii=False,allow_nan=False,indent=1)+chr(10))
if __name__=='__main__':
    main()
'''


class DeepEvalAdapter(CommandEvaluationAdapter):
    """DeepEval driven over a frozen case file, judged by a configured endpoint."""

    @classmethod
    def from_target(cls, target: Mapping[str, object]) -> "DeepEvalAdapter":
        runtime = target.get("evaluator_runtime")
        if not isinstance(runtime, Mapping):
            raise EvaluationRuntimeError("target.evaluator_runtime is required")
        expected = protocol_fingerprint(target)
        if runtime.get("fingerprint") != expected:
            raise EvaluationRuntimeError("deepeval evaluator protocol fingerprint differs")
        declared = [metric["id"] for metric in target.get("metrics", ())
                    if isinstance(metric, Mapping) and metric.get("id")]
        if not declared:
            raise EvaluationRuntimeError("deepeval target must select metrics")
        unknown = [name for name in declared if name not in REPORTED]
        if unknown:
            raise EvaluationRuntimeError("deepeval reports " + ", ".join(REPORTED)
                                         + "; target asks for " + ", ".join(sorted(unknown)))
        timeout = runtime.get("timeout_s", 1800)
        if type(timeout) is not int or timeout < 1:
            raise EvaluationRuntimeError("deepeval timeout must be a positive integer")
        environment = runtime.get("env", {})
        if not isinstance(environment, Mapping) or any(
                not isinstance(key, str) or not key or not isinstance(value, str)
                for key, value in environment.items()):
            raise EvaluationRuntimeError("env must map nonempty names to strings")
        command = runtime.get("command")
        if command is None:
            command = (str(runtime.get("python") or sys.executable), "-c", _WORKER,
                       "{target}", "{candidate}", "{receipt}")
        return cls(name="deepeval", evaluator_fingerprint=expected,
                   command=tuple(str(token) for token in command),
                   timeout_s=timeout,
                   env={str(key): str(value) for key, value in environment.items()})

    def prepare(self, target: Mapping[str, object], *, run_dir: Path) -> Path:
        """Write the target the worker reads, with the metric class resolved.

        The worker is given a class name rather than importing by the
        configuration's own string, so a target cannot name an arbitrary
        attribute of ``deepeval.metrics``.
        """
        prepared = dict(thaw_json(target))
        runtime = dict(prepared["evaluator_runtime"])
        runtime["metric_class"] = METRICS[runtime.get("metric", "answer_relevancy")]
        prepared["evaluator_runtime"] = runtime
        return super().prepare(prepared, run_dir=run_dir)

    def score(self, candidate, target, *, run_dir):
        digest = candidate_digest(candidate)
        frozen = target.get("execution_context", {}).get("candidate_sha256")
        if frozen is not None and frozen != digest:
            raise EvaluationRuntimeError("deepeval cases differ from the frozen submission")
        if protocol_fingerprint(target) != self.evaluator_fingerprint:
            raise EvaluationRuntimeError("deepeval protected protocol changed")
        read_cases(candidate)
        for name in (target["evaluator_runtime"].get("api_key_env"),):
            if not os.environ.get(str(name), "").strip():
                raise EvaluationRuntimeError(
                    "the judge key environment variable " + str(name) + " is not set on the Host")
        return super().score(candidate, target, run_dir=run_dir)
