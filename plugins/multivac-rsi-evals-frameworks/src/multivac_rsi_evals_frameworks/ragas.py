"""Ragas LLM-judged RAG metrics over a frozen set of cases.

This is DeepEval's near-twin and is written to the same shape deliberately: the
candidate is a frozen case file rather than a checkpoint, the real model the
result depends on is a judge endpoint, and the same three configuration
refusals apply for the same reasons. Where it differs, it differs because the
library does, and the one difference is in the input contract.

DeepEval's bridge offers ``AnswerRelevancyMetric`` and refuses the metrics that
also need retrieval context, on the ground that they are "a different input
contract". For Ragas that contract *is* the metric: ``Faithfulness`` measures
whether a response's claims are supported by the context it was given, so
``retrieved_contexts`` is required rather than refused. A case here is
``{id, user_input, response, retrieved_contexts}`` and a case with no contexts
is refused, because a faithfulness score against nothing is not a score.

So of the three refusals: ``api_key`` and the fingerprint rules carry over
unchanged; the retrieval-context refusal inverts.

The library is never imported by this module. ``evaluator_runtime.python`` is
the interpreter that has Ragas -- its prepared image supplies it, 93 wheels
against the digest-pinned base -- and the worker below is handed to that
interpreter with ``-c``. That keeps this bridge importable on a Host that has
none of them, and it is why the worker re-checks the dependency versions itself
rather than trusting the configuration that named them.

Two things about this library specifically, both read out of the wheel rather
than assumed:

``Faithfulness.ascore`` is a coroutine and there is no sync entry point, so the
worker drives it with ``asyncio.run``. The judge is built by
``ragas.llms.base.llm_factory(model, provider=..., client=AsyncOpenAI(...))``
and returns a ``MetricResult`` whose ``.value`` is the score.

The judge has to produce structured output -- ``Faithfulness`` breaks the
response into atomic statements and runs an NLI check over each, both through
instructor-style structured responses. A judge that cannot do that fails inside
the library rather than scoring badly, which is worth knowing before blaming a
number.

``langchain-community`` is pinned below 0.4 in this library's lock, and that is
not cosmetic: at 0.4.2 the install succeeds and ``import ragas.evaluation``
then raises ``ModuleNotFoundError`` on ``langchain_community.chat_models.vertexai``.
The worker's dependency check is what would catch an image that drifted off
that pin.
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
REPORTED = ("faithfulness_mean", "faithfulness_min", "faithfulness_pass_rate", "cases_scored")

#: Configuration this bridge reads. Anything else is a configuration error.
_RUNTIME_FIELDS = frozenset({
    "version", "dependencies", "python", "command", "fingerprint", "timeout_s", "env",
    "metric", "threshold", "model", "base_url", "api_key_env", "generation", "provider"})

#: Ragas metric classes this bridge knows how to drive. One entry, because one
#: is what has been measured against a real judge. The metrics that also need
#: an embedding model are a further dependency this project has not taken -- the
#: configured endpoint was never asked for an embedding model -- and the
#: string-overlap metrics (rouge, bleu, chrf) need no judge at all and so
#: belong to a different contract than this one.
METRICS = {"faithfulness": "Faithfulness"}

#: The fields a case must carry, and nothing else.
_CASE_FIELDS = {"id", "user_input", "response", "retrieved_contexts"}


class RagasConfigurationError(ValueError):
    """The configuration cannot be executed as written."""


def protocol_fingerprint(target) -> str:
    runtime = thaw_json(target["evaluator_runtime"])
    # Before the unknown-field check, so the one field most likely to be wrong
    # is told why rather than being lumped in with a typo.
    if "api_key" in runtime:
        raise RagasConfigurationError(
            "the judge key is named by api_key_env, never written into the target: "
            "the target is written to the run directory")
    unknown = set(runtime) - _RUNTIME_FIELDS
    if unknown:
        raise RagasConfigurationError(
            "unknown ragas evaluator_runtime fields: " + ", ".join(sorted(unknown)))
    if not isinstance(runtime.get("version"), str) or not runtime["version"].strip():
        raise RagasConfigurationError("ragas version must be explicitly pinned")
    if not isinstance(runtime.get("api_key_env"), str) or not runtime["api_key_env"].strip():
        raise RagasConfigurationError(
            "api_key_env must name the environment variable holding the judge key")
    metric = runtime.get("metric", "faithfulness")
    if metric not in METRICS:
        raise RagasConfigurationError("ragas metric must be one of " + ", ".join(sorted(METRICS)))
    for name in ("model", "base_url"):
        if not isinstance(runtime.get(name), str) or not runtime[name].strip():
            raise RagasConfigurationError("the judge " + name + " is required")
    provider = runtime.get("provider", "openai")
    if not isinstance(provider, str) or not provider.strip():
        raise RagasConfigurationError("provider must be a nonempty string")
    threshold = runtime.get("threshold", 0.5)
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) \
            or not 0.0 <= threshold <= 1.0:
        raise RagasConfigurationError("threshold must be a number between 0 and 1")
    dependencies = runtime.get("dependencies", {})
    if not isinstance(dependencies, dict) or any(
            not isinstance(name, str) or not name.strip()
            or not isinstance(value, str) or not value.strip()
            for name, value in dependencies.items()):
        raise RagasConfigurationError("ragas dependency pins must map package names to versions")
    generation = runtime.get("generation", {})
    if not isinstance(generation, dict):
        raise RagasConfigurationError(
            "generation must be an object of judge generation keyword arguments")
    identity = {key: runtime.get(key) for key in
                ("version", "dependencies", "metric", "threshold", "model", "base_url",
                 "provider", "generation")}
    identity.update({"suite": target["suite"], "split": target.get("split"),
                     "bridge_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    return "ragas@sha256:" + hashlib.sha256(
        json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()


def candidate_digest(candidate) -> str:
    path = Path(candidate)
    if path.is_symlink() or not path.is_file():
        raise RagasConfigurationError("ragas cases must be a frozen regular file")
    return payload_digest(kind="code", answers={}, path=path)


def read_cases(path) -> list:
    """The cases a candidate file holds, in the one shape this bridge accepts.

    ``retrieved_contexts`` is required and must be nonempty: Faithfulness
    scores a response *against* its context, so a case without one would be
    scored against nothing.
    """
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        raise RagasConfigurationError("ragas cases must be a JSON document") from None
    cases = payload.get("cases") if isinstance(payload, Mapping) else None
    if (not isinstance(payload, Mapping) or set(payload) != {"cases"}
            or not isinstance(cases, list) or not cases
            or any(not isinstance(case, Mapping) or set(case) != _CASE_FIELDS
                   or not isinstance(case.get("id"), str) or not case["id"]
                   or not isinstance(case.get("user_input"), str) or not case["user_input"].strip()
                   or not isinstance(case.get("response"), str)
                   or not isinstance(case.get("retrieved_contexts"), list)
                   or not case["retrieved_contexts"]
                   or any(not isinstance(item, str) or not item.strip()
                          for item in case["retrieved_contexts"])
                   for case in cases)
            or len({case["id"] for case in cases}) != len(cases)):
        raise RagasConfigurationError(
            "ragas cases must be {'cases': [{'id', 'user_input', 'response', "
            "'retrieved_contexts'}, ...]} with distinct ids, nonempty inputs and at least one "
            "nonempty retrieved context per case")
    return cases


_WORKER = '''import asyncio,json,os,statistics,sys
from importlib.metadata import version
def main():
    target=json.loads(open(sys.argv[1],encoding='utf-8').read())
    cases=json.loads(open(sys.argv[2],encoding='utf-8').read())['cases']
    receipt_path=sys.argv[3]
    runtime=target['evaluator_runtime']
    pins=runtime.get('dependencies') or {}
    observed={name:version(name) for name in pins}
    if observed!=pins:
        raise RuntimeError('ragas dependency version differs: '+json.dumps(observed,sort_keys=True))
    key=os.environ.get(runtime['api_key_env'],'')
    if not key.strip():
        raise RuntimeError('the judge key environment variable '+runtime['api_key_env']+' is empty')
    from openai import AsyncOpenAI
    from ragas.llms.base import llm_factory
    import ragas.metrics.collections as collections_module
    client=AsyncOpenAI(base_url=runtime['base_url'],api_key=key)
    judge=llm_factory(runtime['model'],provider=runtime.get('provider','openai'),client=client,
                      **dict(runtime.get('generation') or {}))
    threshold=runtime.get('threshold',0.5)
    metric=getattr(collections_module,runtime['metric_class'])(llm=judge)
    async def run():
        rows=[]
        for case in cases:
            # ascore is a coroutine and there is no sync entry point.
            result=await metric.ascore(user_input=case['user_input'],response=case['response'],
                                       retrieved_contexts=list(case['retrieved_contexts']))
            score=getattr(result,'value',result)
            if isinstance(score,bool) or not isinstance(score,(int,float)) or not 0.0<=float(score)<=1.0:
                raise RuntimeError('ragas returned no usable score for '+case['id']+': '+repr(score))
            rows.append({'id':case['id'],'score':float(score),'passed':float(score)>=threshold,
                         'reason':getattr(result,'reason',None)})
        return rows
    scored=asyncio.run(run())
    values=[row['score'] for row in scored]
    body={'evaluator_fingerprint':runtime['fingerprint'],
          'model_fingerprint':target.get('execution_context',{}).get('candidate_sha256'),
          'metrics':{'faithfulness_mean':statistics.fmean(values),
                     'faithfulness_min':min(values),
                     'faithfulness_pass_rate':sum(1 for row in scored if row['passed'])/len(scored),
                     'cases_scored':float(len(scored))},
          'cases':scored,
          'judge':{'model':runtime['model'],'base_url':runtime['base_url'],
                   'provider':runtime.get('provider','openai'),'threshold':threshold},
          'dependency_versions':observed}
    open(receipt_path,'w',encoding='utf-8').write(json.dumps(body,ensure_ascii=False,allow_nan=False,indent=1)+chr(10))
if __name__=='__main__':
    main()
'''


class RagasAdapter(CommandEvaluationAdapter):
    """Ragas driven over a frozen case file, judged by a configured endpoint."""

    @classmethod
    def from_target(cls, target: Mapping[str, object]) -> "RagasAdapter":
        runtime = target.get("evaluator_runtime")
        if not isinstance(runtime, Mapping):
            raise EvaluationRuntimeError("target.evaluator_runtime is required")
        expected = protocol_fingerprint(target)
        if runtime.get("fingerprint") != expected:
            raise EvaluationRuntimeError("ragas evaluator protocol fingerprint differs")
        declared = [metric["id"] for metric in target.get("metrics", ())
                    if isinstance(metric, Mapping) and metric.get("id")]
        if not declared:
            raise EvaluationRuntimeError("ragas target must select metrics")
        unknown = [name for name in declared if name not in REPORTED]
        if unknown:
            raise EvaluationRuntimeError("ragas reports " + ", ".join(REPORTED)
                                         + "; target asks for " + ", ".join(sorted(unknown)))
        timeout = runtime.get("timeout_s", 1800)
        if type(timeout) is not int or timeout < 1:
            raise EvaluationRuntimeError("ragas timeout must be a positive integer")
        environment = runtime.get("env", {})
        if not isinstance(environment, Mapping) or any(
                not isinstance(key, str) or not key or not isinstance(value, str)
                for key, value in environment.items()):
            raise EvaluationRuntimeError("env must map nonempty names to strings")
        command = runtime.get("command")
        if command is None:
            command = (str(runtime.get("python") or sys.executable), "-c", _WORKER,
                       "{target}", "{candidate}", "{receipt}")
        return cls(name="ragas", evaluator_fingerprint=expected,
                   command=tuple(str(token) for token in command),
                   timeout_s=timeout,
                   env={str(key): str(value) for key, value in environment.items()})

    def prepare(self, target: Mapping[str, object], *, run_dir: Path) -> Path:
        """Write the target the worker reads, with the metric class resolved.

        The worker is given a class name rather than importing by the
        configuration's own string, so a target cannot name an arbitrary
        attribute of ``ragas.metrics.collections``.
        """
        prepared = dict(thaw_json(target))
        runtime = dict(prepared["evaluator_runtime"])
        runtime["metric_class"] = METRICS[runtime.get("metric", "faithfulness")]
        prepared["evaluator_runtime"] = runtime
        return super().prepare(prepared, run_dir=run_dir)

    def score(self, candidate, target, *, run_dir):
        digest = candidate_digest(candidate)
        frozen = target.get("execution_context", {}).get("candidate_sha256")
        if frozen is not None and frozen != digest:
            raise EvaluationRuntimeError("ragas cases differ from the frozen submission")
        if protocol_fingerprint(target) != self.evaluator_fingerprint:
            raise EvaluationRuntimeError("ragas protected protocol changed")
        read_cases(candidate)
        name = target["evaluator_runtime"].get("api_key_env")
        if not os.environ.get(str(name), "").strip():
            raise EvaluationRuntimeError(
                "the judge key environment variable " + str(name) + " is not set on the Host")
        return super().score(candidate, target, run_dir=run_dir)


__all__ = ["RagasAdapter", "RagasConfigurationError", "METRICS", "REPORTED",
           "candidate_digest", "protocol_fingerprint", "read_cases"]
